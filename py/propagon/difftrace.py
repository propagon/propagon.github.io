"""Gradients through the ray tracer (2.8).

:class:`DiffTracer` wraps a :class:`~propagon.raytrace.RayTracer` and returns
paths whose field coefficients, delays, angles and Doppler shifts are PyTorch
tensors with gradients. Every call of :meth:`DiffTracer.trace` runs the full
ray tracer first, so the set of paths always belongs to the current positions,
orientations and object poses (no fixed path set as in
:class:`propagon.ai.DiffChannel` of 2.2). Then each path is rebuilt in PyTorch
from its record (which faces, edges, tiles and walls it meets):

* **Geometry.** The interaction points are refined by one Newton step on the
  path length (Fermat's principle) in the local coordinates of their faces
  (two per reflection) and edges (one per diffraction); scattering tiles are
  fixed points of their surface. The ray tracer already gives the stationary
  points, so the step changes nothing in value, but its derivative is the exact
  derivative of the stationary points (implicit function theorem). Gradients
  therefore include how reflection and diffraction points slide when anything
  moves.
* **Physics.** Every interaction the ray tracer models: line of sight,
  specular reflection (half-space Fresnel or layered slab, roughness, the
  ``sqrt(1 - S^2)`` loss), refraction through walls (slab transmission),
  edge diffraction (UTD with the Luebbers lossy-wedge coefficients), diffuse
  scattering (Lambertian, directive or backscattering pattern, cross
  polarization), and every mixed path (R-D, D-R, R-D-R, R-S, S-R, R-S-R).

Gradients flow with respect to

* transmitter and receiver positions and velocities,
* the pose (position, yaw/pitch/roll) and the velocity and angular velocity of
  every :class:`~propagon.objects.SceneObject`,
* per material: relative permittivity, conductivity, slab thickness, surface
  roughness, scattering coefficient, the scattering pattern exponents and the
  cross-polarization share,
* antenna arrays (:class:`DiffArray`): orientation, element positions,
  polarization slants, pattern parameters (TR 38.901 element) or any pattern
  written in PyTorch, and precoders.

:func:`diff_radio_map` gives differentiable radio maps (path gain, received
power, SINR) on any :class:`~propagon.radiomap.MapSurface`.

What has no gradient: whether a path exists (visibility is a yes/no choice;
the next trace finds the new path set), the choice of scattering tiles, and the
random phases of diffusely scattered rays. Layered walls (``Material.layers``)
keep their layer properties fixed; single-layer materials learn
``eps_r``, ``sigma`` and ``thickness``. Paths of the legacy ``penetration=True``
model keep their loss fixed.

PyTorch is imported when a :class:`DiffTracer` is made.
"""
from __future__ import annotations


import numpy as np

from .geometry import SPEED_OF_LIGHT, rotation_matrix
from .raytrace import (
    GROUND,
    INTER_DIFFRACTION,
    INTER_REFLECTION,
    KIND_PENETRATION,
    Paths,
    RayTracer,
    transition_function,
)

__all__ = ["DiffTracer", "DiffPaths", "DiffArray", "DiffRadioMap", "diff_radio_map", "rotation"]

EPS0 = 8.8541878128e-12


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise ImportError("propagon.difftrace needs PyTorch: pip install torch") from e
    return torch


# --------------------------------------------------------------------------- #
# Small differentiable building blocks
# --------------------------------------------------------------------------- #

def _as(x, dtype, device=None):
    """A tensor of ``dtype`` from a tensor (keeps its graph) or array-like."""
    torch = _torch()
    if torch.is_tensor(x):
        return x.to(dtype=dtype, device=device) if device is not None else x.to(dtype=dtype)
    return torch.as_tensor(np.asarray(x, float), dtype=dtype, device=device)


def _dot(a, b):
    return (a * b).sum(-1)


def _cross(a, b):
    torch = _torch()
    a, b = torch.broadcast_tensors(a, b)
    return torch.linalg.cross(a, b, dim=-1)


def _norm(v):
    return (v * v).sum(-1).clamp_min(1e-300).sqrt()


def _unit(v):
    return v / _norm(v)[..., None]


def _angles(v):
    """Zenith and azimuth of vectors ``(..., 3)`` (atan2 forms: finite gradients)."""
    torch = _torch()
    rho = (v[..., 0] ** 2 + v[..., 1] ** 2).clamp_min(1e-300).sqrt()
    return torch.atan2(rho, v[..., 2]), torch.atan2(v[..., 1], v[..., 0])


def _theta_hat(th, ph):
    torch = _torch()
    ct = torch.cos(th)
    return torch.stack([ct * torch.cos(ph), ct * torch.sin(ph), -torch.sin(th)], -1)


def _phi_hat(ph):
    torch = _torch()
    return torch.stack([-torch.sin(ph), torch.cos(ph), torch.zeros_like(ph)], -1)


def rotation(yaw, pitch, roll):
    """TR 38.901 rotation matrices (local to global) from angles in degrees
    (tensors), the PyTorch twin of :func:`propagon.geometry.rotation_matrix`."""
    torch = _torch()
    a, b, g = (torch.deg2rad(x) for x in torch.broadcast_tensors(yaw, pitch, roll))
    ca, sa, cb, sb, cg, sg = torch.cos(a), torch.sin(a), torch.cos(b), torch.sin(b), torch.cos(g), torch.sin(g)
    r0 = torch.stack([ca * cb, ca * sb * sg - sa * cg, ca * sb * cg + sa * sg], -1)
    r1 = torch.stack([sa * cb, sa * sb * sg + ca * cg, sa * sb * cg - ca * sg], -1)
    r2 = torch.stack([-sb, cb * sg, cb * cg], -1)
    return torch.stack([r0, r1, r2], -2)


def _fresnel(eps, cos_i):
    """Fresnel coefficients (TE, TM) of a half-space (ITU-R P.2040 eq. 31-32)."""
    c = cos_i.abs().clamp(0.0, 1.0).to(eps.dtype)
    root = (eps - (1.0 - c ** 2)).sqrt()
    return (c - root) / (c + root), (eps * c - root) / (eps * c + root)


def _slab(layers, k0, cos_i):
    """``(R_TE, R_TM, T_TE, T_TM)`` of a stack of layers ``[(eps, t), ...]``
    (tensors broadcasting with ``cos_i``), as :func:`propagon.materials.slab_coefficients`."""
    torch = _torch()
    c = cos_i.abs().clamp(1e-9, 1.0)
    cdt = torch.complex128 if c.dtype == torch.float64 else torch.complex64
    s2 = (1.0 - c ** 2).to(cdt)
    out = []
    for pol in ("te", "tm"):
        y0 = (c if pol == "te" else 1.0 / c).to(cdt)
        M11 = torch.ones_like(y0)
        M12 = torch.zeros_like(y0)
        M21 = torch.zeros_like(y0)
        M22 = torch.ones_like(y0)
        for eps, t in layers:
            root = (eps - s2).sqrt()
            root = torch.where(root.imag > 0, -root, root)
            ym = root if pol == "te" else eps / root
            dl = k0 * root * t
            dl = torch.complex(dl.real, dl.imag.clamp(-300.0, 300.0))
            a, b = torch.cos(dl), 1j * torch.sin(dl) / ym
            cc, dd = 1j * ym * torch.sin(dl), torch.cos(dl)
            M11, M12, M21, M22 = (M11 * a + M12 * cc, M11 * b + M12 * dd, M21 * a + M22 * cc, M21 * b + M22 * dd)
        den = y0 * M11 + y0 * y0 * M12 + M21 + y0 * M22
        r = (y0 * M11 + y0 * y0 * M12 - M21 - y0 * M22) / den
        out.append((r if pol == "te" else -r, 2 * y0 / den))
    return out[0][0], out[1][0], out[0][1], out[1][1]


class _Transition:
    """UTD transition function F(X) with its exact derivative."""
    fn = None

    @classmethod
    def get(cls):
        if cls.fn is None:
            torch = _torch()

            class F(torch.autograd.Function):
                @staticmethod
                def forward(ctx, X):
                    x = X.detach().cpu().numpy()
                    val = transition_function(x)
                    xs = np.maximum(x, 1e-12)
                    d = val * (0.5 / xs + 1j) - 1j
                    big = xs > 30.0
                    if np.any(big):                 # derivative of the asymptotic series used there
                        z = xs[big]
                        d[big] = -0.5j / z ** 2 + 1.5 / z ** 3 + 5.625j / z ** 4 - 18.75 / z ** 5
                    T = lambda a: torch.as_tensor(a, dtype=X.dtype, device=X.device)  # noqa: E731
                    ctx.save_for_backward(T(d.real), T(d.imag))
                    return T(val.real), T(val.imag)

                @staticmethod
                def backward(ctx, gr, gi):
                    dr, di = ctx.saved_tensors
                    return gr * dr + gi * di

            cls.fn = F
        return cls.fn


def _transition(X):
    torch = _torch()
    re, im = _Transition.get().apply(X.clamp_min(0.0))
    return torch.complex(re, im)


def _utd(phi, phi_p, n, k, L, sin_b0, r0, rn):
    """Soft and hard UTD coefficients (Kouyoumjian-Pathak, Luebbers), as
    :func:`propagon.raytrace.utd_coefficients`."""
    torch = _torch()
    pre = -np.exp(-0.25j * np.pi) / (2 * n * torch.sqrt(2 * np.pi * k * torch.ones_like(phi)) * sin_b0.clamp_min(1e-9))

    def term(beta, sign):
        sing = (torch.sin((np.pi + sign * beta) / (2 * n))).abs() < 1e-9
        beta = torch.where(sing, beta + 1e-6, beta)
        arg = (np.pi + sign * beta) / (2 * n)
        N = torch.round((beta.detach() + sign * np.pi) / (2 * np.pi * n))
        a = 2 * torch.cos((2 * np.pi * n * N - beta) / 2) ** 2
        return (torch.cos(arg) / torch.sin(arg)) * _transition(k * L * a)

    t1, t2 = term(phi - phi_p, +1), term(phi - phi_p, -1)
    t3, t4 = term(phi + phi_p, -1), term(phi + phi_p, +1)
    return pre * (t1 + t2 + r0[0] * t3 + rn[0] * t4), pre * (t1 + t2 + r0[1] * t3 + rn[1] * t4)


def _reflect_field(M, ki, kr, nn, te, tm):
    """PyTorch twin of :func:`propagon.raytrace._reflect_field`."""
    torch = _torch()
    es = _cross(ki, nn)
    ns = _norm(es)
    alt = _cross(nn, torch.where(nn[:, :1].abs() < 0.9, torch.tensor([1.0, 0, 0], dtype=nn.dtype, device=nn.device),
                                 torch.tensor([0, 1.0, 0], dtype=nn.dtype, device=nn.device)))
    es = torch.where(ns[:, None] > 1e-9, es / ns.clamp_min(1e-15)[:, None], _unit(alt))
    pi_ = _cross(es, ki)
    pr_ = _cross(es, kr)
    c = M.dtype
    esc, pic, prc = es.to(c), pi_.to(c), pr_.to(c)
    Ms = torch.einsum("si,sic->sc", esc, M)
    Mp = torch.einsum("si,sic->sc", pic, M)
    return te[:, None, None] * esc[:, :, None] * Ms[:, None, :] + tm[:, None, None] * prc[:, :, None] * Mp[:, None, :]


def _rotation_between(a, b):
    torch = _torch()
    v = _cross(a, b)
    c = _dot(a, b)
    z = torch.zeros_like(c)
    K = torch.stack([torch.stack([z, -v[:, 2], v[:, 1]], -1),
                     torch.stack([v[:, 2], z, -v[:, 0]], -1),
                     torch.stack([-v[:, 1], v[:, 0], z], -1)], -2)
    f = 1.0 / (1.0 + c).clamp_min(1e-12)
    eye = torch.eye(3, dtype=a.dtype, device=a.device)
    R = eye + K + (K @ K) * f[:, None, None]
    flip = c < -1 + 1e-9
    if bool(flip.any()):
        ax = _unit(_cross(a, torch.where(a[:, :1].abs() < 0.9, torch.tensor([1.0, 0, 0], dtype=a.dtype, device=a.device),
                                         torch.tensor([0, 1.0, 0], dtype=a.dtype, device=a.device))))
        Rf = 2 * ax[:, :, None] * ax[:, None, :] - eye
        R = torch.where(flip[:, None, None], Rf, R)
    return R


_HEMI = None


def _hemi():
    global _HEMI
    if _HEMI is None:
        from .scattering import _hemisphere
        H, w = _hemisphere()
        th = np.linspace(0.0, np.pi / 2, 91)
        ki = np.c_[np.sin(th), np.zeros_like(th), -np.cos(th)]
        kr = ki * np.array([1.0, 1.0, -1.0])
        _HEMI = (H, w, th, H @ kr.T, H @ (-ki).T)        # (n, 91) cosines to the specular / back directions
    return _HEMI


# --------------------------------------------------------------------------- #
# Antennas
# --------------------------------------------------------------------------- #

class DiffArray:
    """A differentiable antenna array built from an :class:`~propagon.AntennaArray`.

    Tensors (set ``requires_grad`` on the ones to learn): ``positions (E, 3)``
    element positions in metres in the antenna frame, ``slants (E,)``
    polarization slants in degrees, and for the TR 38.901 element
    (``element="3gpp"``) ``hpbw_v``, ``hpbw_h`` (degrees), ``sla_v``, ``a_max``
    (dB) and ``g_max`` (dBi). ``pattern``: a function ``(theta, phi) -> power
    gain`` written in PyTorch (local angles in radians) replaces the element.
    ``weights``: the element-to-port matrix (``None``: one port per element)."""

    def __init__(self, array=None, fc: float = 3.5e9, pattern=None, dtype=None, device=None):
        torch = _torch()
        from .antenna import AntennaArray
        array = (array or AntennaArray.omni()).with_fc(fc)
        self.array, self.fc = array, float(fc)
        self.dtype = dtype or torch.float64
        self.cdtype = torch.complex128 if self.dtype == torch.float64 else torch.complex64
        self.device = device
        T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=self.dtype, device=device).clone()  # noqa: E731
        self.positions = T(array.element_positions())
        self.slants = T(array.element_slants())
        self.element = array.element if array._custom_gain is None else "custom"
        self.pattern = pattern
        if pattern is None and array._custom_gain is not None:
            raise ValueError("a custom-gain AntennaArray needs a PyTorch pattern=")
        self.hpbw_v, self.hpbw_h = T(65.0), T(65.0)
        self.sla_v, self.a_max, self.g_max = T(30.0), T(30.0), T(8.0)
        if self.element == "handheld":
            self.hpbw_v, self.hpbw_h, self.sla_v, self.a_max, self.g_max = T(125.0), T(125.0), T(22.5), T(22.5), T(5.3)
        W = array.port_weights()
        self.weights = None if W is None else torch.as_tensor(W, dtype=self.cdtype, device=device)

    @property
    def n_ports(self) -> int:
        return self.positions.shape[0] if self.weights is None else self.weights.shape[1]

    def gain_local(self, theta, phi):
        torch = _torch()
        if self.pattern is not None:
            return self.pattern(theta, phi)
        if self.element in ("omni", "isotropic"):
            return torch.ones_like(theta)
        if self.element == "dipole":
            return 1.5 * torch.sin(theta) ** 2
        th = torch.rad2deg(theta)
        ph = torch.rad2deg(torch.remainder(phi + np.pi, 2 * np.pi) - np.pi)
        a_v = -torch.minimum(12.0 * ((th - 90.0) / self.hpbw_v) ** 2, self.sla_v)
        a_h = -torch.minimum(12.0 * (ph / self.hpbw_h) ** 2, self.a_max)
        a_db = -torch.minimum(-(a_v + a_h), self.a_max) + self.g_max
        return 10.0 ** (a_db / 10.0)

    def field_gcs(self, dirs, orientation):
        """Element fields ``(F_theta, F_phi)`` ``(..., E)`` towards global unit
        ``dirs (..., 3)`` for ``orientation`` (bearing, downtilt, slant degrees,
        tensor or tuple)."""
        torch = _torch()
        o = _as(orientation, self.dtype, self.device)
        R = rotation(o[0], o[1], o[2])
        dl = dirs @ R                                            # R^T d
        tl, pl = _angles(dl)
        g = self.gain_local(tl, pl).clamp_min(0.0).sqrt()[..., None]
        z = torch.deg2rad(self.slants)
        f_t, f_p = g * torch.cos(z), g * torch.sin(z)
        th_l = _theta_hat(tl, pl) @ R.T
        ph_l = _phi_hat(pl) @ R.T
        tg, pg = _angles(dirs)
        th_g, ph_g = _theta_hat(tg, pg), _phi_hat(pg)
        c_tt, c_pt = _dot(th_l, th_g)[..., None], _dot(ph_l, th_g)[..., None]
        c_tp, c_pp = _dot(th_l, ph_g)[..., None], _dot(ph_l, ph_g)[..., None]
        return f_t * c_tt + f_p * c_pt, f_t * c_tp + f_p * c_pp

    def response(self, dirs, orientation=(0.0, 0.0, 0.0)):
        """Port fields ``(..., 2, ports)`` (theta, phi rows) with element phases."""
        torch = _torch()
        o = _as(orientation, self.dtype, self.device)
        ft, fp = self.field_gcs(dirs, o)
        k = 2 * np.pi * self.fc / SPEED_OF_LIGHT
        R = rotation(o[0], o[1], o[2])
        pos = self.positions @ R.T
        ph = torch.exp(1j * k * (dirs @ pos.T).to(self.cdtype))
        F = torch.stack([ft.to(self.cdtype) * ph, fp.to(self.cdtype) * ph], -2)
        return F if self.weights is None else F @ self.weights


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

class DiffPaths:
    """Differentiable paths of one trace, flattened to ``S`` paths.

    ``rx_index (S,)`` receiver of each path, ``a (S, 2, 2)`` complex field
    transfer (as :attr:`propagon.raytrace.Paths.a`), ``delay (S,)`` s, ``dod``,
    ``doa (S, 3)``, ``doppler (S,)`` Hz, ``points (S, D, 3)`` interaction
    points (NaN padded), and the NumPy ``kind``, ``order``, ``interactions``
    and ``slot`` (the path's index in ``reference``, the :class:`Paths` of the
    ray tracer at the same positions)."""

    def __init__(self, n_rx, fc, rx_index, a, delay, dod, doa, doppler, points, kind, order, interactions, slot,
                 reference):
        self.n_rx, self.fc = n_rx, fc
        self.rx_index, self.a, self.delay, self.dod, self.doa = rx_index, a, delay, dod, doa
        self.doppler, self.points = doppler, points
        self.kind, self.order, self.interactions, self.slot = kind, order, interactions, slot
        self.reference = reference

    @property
    def n_paths(self) -> int:
        return int(self.delay.shape[0])

    def path_gain(self, tx_pol: str = "V"):
        """Power gain of every path for isotropic antennas (``(S,)``)."""
        j = 0 if tx_pol.upper() == "V" else 1
        return self.a[:, 0, j].abs() ** 2 + self.a[:, 1, j].abs() ** 2

    def gain(self, tx_pol: str = "V", coherent: bool = False):
        """Total gain per receiver ``(N,)``: sum of path powers, or with
        ``coherent=True`` the power of the field sum with carrier phases."""
        torch = _torch()
        if coherent:
            j = 0 if tx_pol.upper() == "V" else 1
            ph = torch.exp(-2j * np.pi * self.fc * self.delay.to(self.a.dtype))
            E = torch.zeros((self.n_rx, 2), dtype=self.a.dtype, device=self.a.device)
            E = E.index_add(0, self.rx_index, self.a[:, :, j] * ph[:, None])
            return (E.abs() ** 2).sum(-1)
        g = self.path_gain(tx_pol)
        return torch.zeros(self.n_rx, dtype=g.dtype, device=g.device).index_add(0, self.rx_index, g)

    def gain_db(self, tx_pol: str = "V", coherent: bool = False):
        torch = _torch()
        return 10 * torch.log10(self.gain(tx_pol, coherent).clamp_min(1e-300))

    def padded(self, x, fill=0.0):
        """``(N, P, ...)`` array of a per-path tensor in the slot order of ``reference``."""
        torch = _torch()
        P = self.reference.valid.shape[1]
        out = torch.full((self.n_rx, P) + tuple(x.shape[1:]), fill, dtype=x.dtype, device=x.device)
        sl = torch.as_tensor(self.slot, device=x.device)
        return out.index_put((self.rx_index, sl), x)

    def channel(self, freqs=None, tx_array: DiffArray | None = None, rx_array: DiffArray | None = None,
                tx_orientation=(0.0, 0.0, 0.0), rx_orientation=(0.0, 0.0, 0.0), precoder=None, combiner=None,
                times=None, carrier_phase: bool = True):
        """Frequency response ``H (N, T, F, U, S)``: ``T`` times (default one),
        ``F`` baseband frequencies (Hz, default 0), ``U`` receive and ``S``
        transmit ports (or 1 with ``combiner`` / ``precoder`` vectors). Includes
        antenna fields, element phases, carrier phase and, over ``times``, the
        Doppler rotation of every path (as :meth:`propagon.raytrace.Paths.to_channel`)."""
        torch = _torch()
        c = self.a.dtype
        rdt = self.delay.dtype
        dev = self.a.device
        f = torch.zeros(1, dtype=rdt, device=dev) if freqs is None else torch.as_tensor(freqs, dtype=rdt, device=dev)
        t = torch.zeros(1, dtype=rdt, device=dev) if times is None else torch.as_tensor(times, dtype=rdt, device=dev)
        if tx_array is None:
            Ft = torch.zeros((self.n_paths, 2, 1), dtype=c, device=dev)
            Ft[:, 0, 0] = 1.0
        else:
            Ft = tx_array.response(self.dod, tx_orientation)                    # (S, 2, Pt)
        if rx_array is None:
            Fr = torch.zeros((self.n_paths, 2, 1), dtype=c, device=dev)
            Fr[:, 0, 0] = 1.0
        else:
            Fr = rx_array.response(self.doa, rx_orientation)                    # (S, 2, Pr)
        if precoder is not None:
            Ft = Ft @ torch.as_tensor(precoder, dtype=c, device=dev).reshape(-1, 1)
        if combiner is not None:
            Fr = Fr @ torch.as_tensor(combiner, dtype=c, device=dev).reshape(-1, 1)
        G = torch.einsum("sru,src,sct->sut", Fr, self.a, Ft)                    # (S, U, Ps)
        tau = self.delay
        if carrier_phase:
            G = G * torch.exp(-2j * np.pi * self.fc * tau.to(c))[:, None, None]
        rot = torch.exp(2j * np.pi * (self.doppler[:, None] * t[None, :]).to(c))  # (S, T)
        tau_t = tau[:, None] - self.doppler[:, None] * t[None, :] / self.fc     # (S, T)
        e = torch.exp(-2j * np.pi * (tau_t[:, :, None] * f[None, None, :]).to(c))  # (S, T, F)
        term = G[:, None, None] * (rot[:, :, None] * e)[..., None, None]        # (S, T, F, U, Ps)
        H = torch.zeros((self.n_rx,) + tuple(term.shape[1:]), dtype=c, device=dev)
        return H.index_add(0, self.rx_index, term)


# --------------------------------------------------------------------------- #
# The differentiable tracer
# --------------------------------------------------------------------------- #

class DiffTracer:
    """Differentiable ray tracing on a :class:`~propagon.raytrace.RayTracer`.

    ``rt`` the ray tracer (all its settings are used), ``fc`` carrier (Hz),
    ``dtype`` the real torch dtype (float64 default), ``device`` a torch device.

    Learnable tensors (turn on ``requires_grad`` for the ones to learn; an
    optimizer may update them in place):

    * per material, in the order of ``material_names`` (the scene materials,
      then the ground): ``eps_r``, ``sigma`` (S/m), ``thickness`` (m),
      ``roughness`` (m), ``scattering_coefficient``, ``alpha_r``, ``alpha_i``,
      ``lambda_`` (scattering pattern parameters);
    * ``xpd``: the scattered cross-polarization share;
    * per scene object, in the order of ``object_names``: ``object_position``
      ``(K, 3)``, ``object_orientation`` ``(K, 3)`` (yaw, pitch, roll degrees),
      ``object_velocity`` and ``object_angular_velocity`` ``(K, 3)``.

    :meth:`trace` takes the transmitter and receivers as tensors too. Object
    poses are written into the scene before each trace, so the ray tracer
    always searches the current geometry."""

    def __init__(self, rt: RayTracer, fc: float, dtype=None, device=None):
        torch = _torch()
        self.rt, self.fc = rt, float(fc)
        self.dtype = dtype or torch.float64
        self.cdtype = torch.complex128 if self.dtype == torch.float64 else torch.complex64
        self.device = device
        sc = rt.scene
        if rt.terrain_waves is not None:
            raise ValueError("the differentiable tracer works with rays only: use RayTracer(scene) without terrain_waves")
        if rt.roof_waves or rt.scattering_depth > 1:
            raise ValueError("the differentiable tracer has no paths over several roofs and none that scatter after another bounce: use "
                             "RayTracer(scene) without roof_waves and scattering_depth")
        if sc.volumes or sc.pillars or sc.bodies or sc.tree_map is not None:
            import warnings
            warnings.warn("the differentiable tracer leaves out trees, weather, round pillars and people", stacklevel=2)
        mats = list(sc.materials) + [sc.ground_material]
        if any(m.surface is not None for m in mats):
            import warnings
            warnings.warn("the differentiable tracer treats walls with an inner structure (Material.surface) as plain "
                          "walls: reflections and side beams come out wrong", stacklevel=2)
        self.material_names = [m.name for m in mats]
        self._mats = mats
        T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=self.dtype, device=device).clone()  # noqa: E731
        eps = np.array([m.permittivity(fc, warn=False) for m in mats])
        self.eps_r = T(eps.real)
        self.sigma = T(-eps.imag * 2 * np.pi * fc * EPS0)
        self.thickness = T([m.thickness for m in mats])
        idx = np.r_[np.arange(len(sc.materials)), -1]
        self.roughness = T(rt._sigma(idx))
        S = rt._scat(idx) if rt.use_scattering else np.zeros(len(idx))
        self.scattering_coefficient = T(S)
        kinds, ar, ai, lm = [], [], [], []
        from .scattering import BackscatteringPattern, DirectivePattern
        for m in mats:
            P = rt.scattering_pattern
            if isinstance(P, dict):
                from .scattering import LambertianPattern
                P = P.get(m.name, LambertianPattern())
            if isinstance(P, BackscatteringPattern):
                kinds.append(2), ar.append(P.alpha_r), ai.append(P.alpha_i), lm.append(P.lambda_)
            elif isinstance(P, DirectivePattern):
                kinds.append(1), ar.append(P.alpha_r), ai.append(4.0), lm.append(1.0)
            else:
                kinds.append(0), ar.append(4.0), ai.append(4.0), lm.append(0.75)
        self._pattern_kind = np.array(kinds)
        self.alpha_r, self.alpha_i, self.lambda_ = T(ar), T(ai), T(lm)
        self.xpd = T(rt.scattering_xpd)
        objs = list(sc.objects.values())
        self.object_names = [o.name for o in objs]
        self.object_position = T(np.array([o.position for o in objs]).reshape(-1, 3))
        self.object_orientation = T(np.array([o.orientation for o in objs]).reshape(-1, 3))
        self.object_velocity = T(np.array([o.velocity for o in objs]).reshape(-1, 3))
        self.object_angular_velocity = T(np.array([o.angular_velocity for o in objs]).reshape(-1, 3))
        self.last_paths: Paths | None = None

    # ------------------------------------------------------------------ #
    def parameters(self, *names):
        """Turn on gradients for the named tensors and return them, e.g.
        ``opt = torch.optim.Adam(dt.parameters("eps_r", "sigma"), lr=0.05)``."""
        out = []
        for n in names:
            t = getattr(self, n)
            t.requires_grad_(True)
            out.append(t)
        return out

    def _eps(self):
        return torch_complex(self.eps_r, -self.sigma / (2 * np.pi * self.fc * EPS0))

    # ------------------------------------------------------------------ #
    def _push_objects(self):
        """Write the object pose tensors into the scene (the tracer re-indexes on change)."""
        objs = list(self.rt.scene.objects.values())
        if len(objs) != len(self.object_names):
            raise ValueError("scene objects changed since the DiffTracer was made; make a new one")
        pos = self.object_position.detach().cpu().numpy()
        ori = self.object_orientation.detach().cpu().numpy()
        for o, p, q in zip(objs, pos, ori):
            if not np.array_equal(o.position, p):
                o.position = p
            if not np.array_equal(o.orientation, q):
                o.orientation = q

    def _geometry(self):
        """Faces, edges and tiles as tensors that follow the object pose tensors."""
        torch = _torch()
        rt, sc = self.rt, self.rt.scene
        rt.update()
        dt, dev = self.dtype, self.device
        T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=dt, device=dev)  # noqa: E731
        K = len(self.object_names)
        tri_obj = sc.triangle_objects() if K else np.full(len(rt.tris), -1)
        # rigid delta transforms per object: x -> Rd x + td (identity at the traced pose)
        Rd = [torch.eye(3, dtype=dt, device=dev)]
        td = [torch.zeros(3, dtype=dt, device=dev)]
        objs = list(sc.objects.values())
        for j, o in enumerate(objs):
            R = rotation(*self.object_orientation[j].unbind())
            R0 = T(rotation_matrix(*o.orientation))
            r = R @ R0.T
            Rd.append(r)
            td.append(self.object_position[j] - r @ T(o.position))
        Rd, td = torch.stack(Rd), torch.stack(td)                           # (K+1, 3, 3), (K+1, 3)

        def move_pts(x, ob):
            return torch.einsum("sij,sj->si", Rd[ob + 1], x) + td[ob + 1]

        def move_vec(v, ob):
            return torch.einsum("sij,sj->si", Rd[ob + 1], v)

        F = rt.faces
        nf = len(F.normal)
        face_obj = np.r_[tri_obj[F.tri[:, 0]] if nf else np.zeros(0, int), -1]
        n0 = np.vstack([F.normal.reshape(-1, 3), [[0.0, 0.0, 1.0]]])
        q0 = n0 * np.r_[F.offset, sc.ground_z][:, None]
        fo = torch.as_tensor(face_obj, device=dev)
        fn = move_vec(T(n0), fo)
        fq = move_pts(T(q0), fo)
        g = dict(face_n=fn, face_off=_dot(fn, fq), face_obj=face_obj,
                 face_mat=np.r_[F.material, len(self._mats) - 1].astype(int), ground_face=nf,
                 move_pts=move_pts, move_vec=move_vec)
        E = rt.edges
        if len(E.length):
            nb = len(sc.buildings)
            prism_obj = [j for j, o in enumerate(objs) if o.is_prism]
            eobj = np.array([prism_obj[b - nb] if b >= nb else -1 for b in E.building], int)
            eo = torch.as_tensor(eobj, device=dev)
            g.update(edge_p0=move_pts(T(E.p0), eo), edge_e=move_vec(T(E.e), eo), edge_t0=move_vec(T(E.t0), eo),
                     edge_n0=move_vec(T(E.n0), eo), edge_obj=eobj, edge_p0_ref=E.p0, edge_e_ref=E.e)
        if rt.use_scattering:
            c, area, nrm, mat = rt._tiles()
            tobj = tri_obj[rt._tile_tri] if len(c) else np.zeros(0, int)
            to = torch.as_tensor(tobj, device=dev)
            g.update(tile_c=move_pts(T(c), to), tile_n=move_vec(T(nrm), to), tile_area=T(area),
                     tile_mat=mat.astype(int), tile_obj=tobj)
        return g

    # ------------------------------------------------------------------ #
    def trace(self, tx, rx, tx_velocity=None, rx_velocity=None) -> DiffPaths:
        """Trace from ``tx (3,)`` to ``rx (N, 3)`` (tensors or arrays) and
        rebuild every path in PyTorch. Velocities (m/s, tensors allowed) give
        the Doppler shifts together with the object velocities."""
        torch = _torch()
        dt, dev = self.dtype, self.device
        tx = _as(tx, dt, dev).reshape(3)
        rx = _as(rx, dt, dev).reshape(-1, 3)
        self._push_objects()
        p = self.rt.trace(tx.detach().cpu().numpy(), rx.detach().cpu().numpy(), self.fc)
        self.last_paths = p
        geo = self._geometry()
        vt = torch.zeros(3, dtype=dt, device=dev) if tx_velocity is None else _as(tx_velocity, dt, dev).reshape(3)
        vr = torch.zeros(3, dtype=dt, device=dev) if rx_velocity is None else _as(rx_velocity, dt, dev)
        vr = vr.expand(rx.shape[0], 3)
        return self._rebuild(p, tx, rx, vt, vr, geo)

    # ------------------------------------------------------------------ #
    def _rebuild(self, p: Paths, tx, rx, vt, vr, geo) -> DiffPaths:
        torch = _torch()
        dt, dev, cdt = self.dtype, self.device, self.cdtype
        N = rx.shape[0]
        lam = SPEED_OF_LIGHT / self.fc
        k0 = 2 * np.pi / lam
        ii, jj = np.nonzero(p.valid)
        D = p.points.shape[2] if p.points.ndim == 4 else 0
        inter = p.interactions[ii, jj] if D else np.zeros((len(ii), 0), int)
        order = p.order[ii, jj]
        kind = p.kind[ii, jj]
        sig = [tuple(inter[s, :order[s]]) for s in range(len(ii))]
        groups = {}
        for s, key in enumerate(sig):
            legacy = kind[s] == KIND_PENETRATION and order[s] == 0 and not self.rt.use_refraction
            groups.setdefault((key, bool(legacy)), []).append(s)
        eps = self._eps()
        need_grad = torch.is_grad_enabled()
        parts = []
        for (key, legacy), rows in groups.items():
            rows = np.array(rows)
            parts.append((rows, self._group(p, ii[rows], jj[rows], key, legacy, tx, rx, vt, vr, geo, eps, k0, lam,
                                            need_grad)))
        S = len(ii)
        if S == 0:
            z = torch.zeros(0, dtype=dt, device=dev)
            return DiffPaths(N, self.fc, torch.zeros(0, dtype=torch.long, device=dev),
                             torch.zeros((0, 2, 2), dtype=cdt, device=dev), z, z.reshape(0, 3), z.reshape(0, 3), z,
                             z.reshape(0, max(D, 1), 3), kind, order, inter, jj, p)
        perm = np.concatenate([r for r, _ in parts])
        inv = np.empty(S, int)
        inv[perm] = np.arange(S)
        invt = torch.as_tensor(inv, device=dev)
        cat = lambda k: torch.cat([o[k] for _, o in parts])[invt]  # noqa: E731
        Dm = max(D, 1)
        pts = torch.cat([torch.nn.functional.pad(o["points"], (0, 0, 0, Dm - o["points"].shape[1]), value=float("nan"))
                         for _, o in parts])[invt]
        return DiffPaths(N, self.fc, torch.as_tensor(ii, device=dev), cat("a"), cat("delay"), cat("dod"), cat("doa"),
                         cat("doppler"), pts, kind, order, inter, jj, p)

    # ------------------------------------------------------------------ #
    def _reflection(self, mi, eps, k0, cos_i):
        """TE and TM reflection coefficients of material ``mi`` (the last one is
        the ground) with the wall model of the tracer."""
        if self.rt.wall_model == "slab" and mi != len(self._mats) - 1:
            return _slab(self._slab_layers(mi, eps), k0, cos_i)[:2]
        return _fresnel(eps[mi], cos_i)

    def _slab_layers(self, mi, eps):
        """Layers of material ``mi`` as ``[(eps, t)]`` tensors."""
        m = self._mats[mi]
        if m.layers:
            from .materials import _layer_list
            torch = _torch()
            return [(torch.as_tensor(e, dtype=self.cdtype, device=self.device),
                     torch.as_tensor(t, dtype=self.dtype, device=self.device)) for e, t in _layer_list(m, self.fc)]
        return [(eps[mi], self.thickness[mi])]

    def _pattern(self, mi, ki, ks, n):
        """Normalised scattering pattern of material ``mi`` (scalar index)."""
        torch = _torch()
        kind = self._pattern_kind[mi]
        cos_s = _dot(ks, n)
        if kind == 0:
            return cos_s.clamp_min(0.0) / np.pi
        H, w, th, cr_t, cb_t = _hemi()
        ar, ai, lm = self.alpha_r[mi], self.alpha_i[mi], self.lambda_[mi]
        Hz = torch.as_tensor(H[:, 2], dtype=self.dtype, device=self.device)[:, None]
        cr_t = torch.as_tensor(cr_t, dtype=self.dtype, device=self.device)
        cb_t = torch.as_tensor(cb_t, dtype=self.dtype, device=self.device)

        def shape(cs, cr, cb):
            v = ((1.0 + cr) / 2.0).clamp_min(0.0) ** ar
            if kind == 2:
                v = lm * v + (1.0 - lm) * ((1.0 + cb) / 2.0).clamp_min(0.0) ** ai
            return v * (cs > 0)

        norm = (shape(Hz, cr_t, cb_t)).sum(0) * w                              # (91,)
        cos_i = (-_dot(ki, n)).clamp(0.0, 1.0)
        kr = ki - 2 * _dot(ki, n)[:, None] * n
        val = shape(cos_s.clamp(0.0, 1.0), _dot(ks, kr), _dot(ks, -ki))
        ang = torch.atan2(_norm(_cross(ki, n)), cos_i)
        step = th[1] - th[0]
        x = (ang / step).clamp(0.0, len(th) - 1.0)
        i0 = x.detach().floor().clamp(max=len(th) - 2).long()
        fr = x - i0
        nv = norm[i0] * (1 - fr) + norm[i0 + 1] * fr
        return torch.where(cos_s > 0, val / nv, torch.zeros_like(val))

    def _group(self, p, ii, jj, key, legacy, tx, rx, vt, vr, geo, eps, k0, lam, need_grad):
        torch = _torch()
        dt, dev, cdt = self.dtype, self.device, self.cdtype
        S, m = len(ii), len(key)
        ridx = torch.as_tensor(ii, device=dev)
        rx_ = rx[ridx]
        tx_ = tx.expand(S, 3)
        T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=dt, device=dev)  # noqa: E731
        Pref = p.points[ii, jj, :m] if m else np.zeros((S, 0, 3))
        fids = p.faces[ii, jj, :m] if m else np.zeros((S, 0), int)
        tids = p.tiles[ii, jj, :m] if (m and p.tiles is not None) else np.full((S, m), -1)
        # ---- interaction points: base point and tangent basis per slot ----
        base, a1, a2, used, slot_obj, slot_info = [], [], [], [], [], []
        zero = torch.zeros((S, 3), dtype=dt, device=dev)
        for j, t in enumerate(key):
            if t == INTER_REFLECTION:
                f = np.where(fids[:, j] == GROUND, geo["ground_face"], fids[:, j])
                ft = torch.as_tensor(f, device=dev)
                n = geo["face_n"][ft]
                off = geo["face_off"][ft]
                ob = geo["face_obj"][f]
                B = geo["move_pts"](T(Pref[:, j]), torch.as_tensor(ob, device=dev))
                B = B - (_dot(B, n) - off)[:, None] * n
                h = torch.where(n[:, :1].abs() < 0.9, T([1.0, 0, 0]), T([0, 1.0, 0]))
                u1 = _unit(_cross(n, h))
                base.append(B), a1.append(u1), a2.append(_cross(n, u1))
                used += [True, True]
                slot_obj.append(ob), slot_info.append(dict(face=f, n=n))
            elif t == INTER_DIFFRACTION:
                e = fids[:, j]
                et = torch.as_tensor(e, device=dev)
                s_ref = np.sum((Pref[:, j] - geo["edge_p0_ref"][e]) * geo["edge_e_ref"][e], 1)
                ev = geo["edge_e"][et]
                B = geo["edge_p0"][et] + T(s_ref)[:, None] * ev
                base.append(B), a1.append(ev), a2.append(zero)
                used += [True, False]
                slot_obj.append(geo["edge_obj"][e]), slot_info.append(dict(edge=e, et=et))
            else:                                                      # scattering tile
                ti = tids[:, j]
                tt = torch.as_tensor(ti, device=dev)
                base.append(geo["tile_c"][tt]), a1.append(zero), a2.append(zero)
                used += [False, False]
                slot_obj.append(geo["tile_obj"][ti]), slot_info.append(dict(tile=ti, tt=tt))
        if m and need_grad:
            # one Newton step on the path length: exact derivatives of the stationary points
            with torch.enable_grad():
                z = torch.zeros((S, 2 * m), dtype=dt, device=dev, requires_grad=True)
                pts = [base[j] + z[:, 2 * j:2 * j + 1] * a1[j] + z[:, 2 * j + 1:2 * j + 2] * a2[j] for j in range(m)]
                ch = [tx_] + pts + [rx_]
                L = sum(_norm(ch[i + 1] - ch[i]) for i in range(m + 1))
                gz = torch.autograd.grad(L.sum(), z, create_graph=True)[0]
                rowsH = []
                for k in range(2 * m):
                    if used[k]:
                        hk = torch.autograd.grad(gz[:, k].sum(), z, create_graph=True, allow_unused=True)[0]
                        rowsH.append(hk if hk is not None else torch.zeros_like(z))
                    else:
                        rowsH.append(torch.zeros_like(z))
                H = torch.stack(rowsH, 1)
                un = T([0.0 if u else 1.0 for u in used])
                H = H + torch.diag(un)[None]
                gz = gz * (1 - un)[None]
                dz = -torch.linalg.solve(H, gz[..., None])[..., 0]
            pts = [base[j] + dz[:, 2 * j:2 * j + 1] * a1[j] + dz[:, 2 * j + 1:2 * j + 2] * a2[j] for j in range(m)]
        else:
            pts = list(base)
        chain = torch.stack([tx_] + pts + [rx_], 1)                          # (S, m+2, 3)
        seg = chain[:, 1:] - chain[:, :-1]
        lens = _norm(seg)
        kdir = seg / lens[..., None]
        L = lens.sum(1)
        th, ph = _angles(kdir[:, 0])
        M = torch.stack([_theta_hat(th, ph), _phi_hat(ph)], -1).to(cdt)       # (S, 3, 2)
        cross = p.crossings[ii, jj] if p.crossings is not None else None
        special = any(t != INTER_REFLECTION for t in key)
        if legacy:
            # legacy penetration loss model: free space times the traced loss (fixed)
            ref = p.a[ii, jj]
            d = p.rx[ii] - p.tx
            Lr = np.linalg.norm(d, axis=1)
            ratio = np.abs(ref[:, 0, 0]) / (lam / (4 * np.pi * Lr))
            M = M * T(ratio).to(cdt)[:, None, None]
        for j in range(m + 1):
            if cross is not None and j < cross.shape[1]:
                for r in range(cross.shape[2]):
                    f = cross[:, j, r]
                    if not np.any(f >= 0):
                        continue
                    fsafe = np.maximum(f, 0)
                    n = geo["face_n"][torch.as_tensor(fsafe, device=dev)]
                    k = kdir[:, j]
                    cos_i = _dot(k, n).abs()
                    tte = torch.ones(S, dtype=cdt, device=dev)
                    ttm = torch.ones(S, dtype=cdt, device=dev)
                    mats = geo["face_mat"][fsafe]
                    for mu in np.unique(mats[f >= 0]):
                        w = torch.as_tensor((mats == mu) & (f >= 0), device=dev)
                        _, _, a_, b_ = _slab(self._slab_layers(mu, eps), k0, cos_i)
                        tte = torch.where(w, a_, tte)
                        ttm = torch.where(w, b_, ttm)
                    sel = torch.as_tensor(f >= 0, device=dev)
                    M = torch.where(sel[:, None, None], _reflect_field(M, k, k, n, tte, ttm), M)
            if j == m:
                break
            t = key[j]
            ki, ko = kdir[:, j], kdir[:, j + 1]
            sp = lens[:, :j + 1].sum(1)                     # unfolded distances before / after
            so = lens[:, j + 1:].sum(1)
            if t == INTER_REFLECTION:
                info = slot_info[j]
                n = info["n"]
                mats = geo["face_mat"][info["face"]]
                cos_i = _dot(ki, n).abs()
                te = torch.zeros(S, dtype=cdt, device=dev)
                tm = torch.zeros(S, dtype=cdt, device=dev)
                for mu in np.unique(mats):
                    w = torch.as_tensor(mats == mu, device=dev)
                    a_, b_ = self._reflection(mu, eps, k0, cos_i)
                    te, tm = torch.where(w, a_, te), torch.where(w, b_, tm)
                mt = torch.as_tensor(mats, device=dev)
                rough = torch.exp(-2 * (k0 * self.roughness[mt] * cos_i) ** 2) * \
                    (1 - self.scattering_coefficient[mt] ** 2).clamp_min(0.0).sqrt()
                M = _reflect_field(M, ki, ko, n, te * rough, tm * rough)
            elif t == INTER_DIFFRACTION:
                info = slot_info[j]
                e, et = info["edge"], info["et"]
                E = self.rt.edges
                ev, t0, n0 = geo["edge_e"][et], geo["edge_t0"][et], geo["edge_n0"][et]
                nw = T(E.n[e])

                def ang(v):
                    u = v - _dot(v, ev)[:, None] * ev
                    return torch.remainder(torch.atan2(_dot(u, n0), _dot(u, t0)), 2 * np.pi)

                phi_p, phi = ang(-ki), ang(ko)
                lim = nw * np.pi
                sin_b0 = _norm(_cross(ki, ev))
                Lp = so * sp / (so + sp) * sin_b0 ** 2
                m0 = torch.as_tensor(E.mat0[e], device=dev)
                mn = torch.as_tensor(E.matn[e], device=dev)
                r0 = _fresnel(eps[m0], torch.sin(torch.minimum(phi, phi_p)).abs())
                rn = _fresnel(eps[mn], torch.sin(lim - torch.maximum(phi, phi_p)).abs())
                Ds, Dh = _utd(phi + 1e-7, phi_p, nw, k0, Lp, sin_b0, r0, rn)
                phi_i = -_unit(_cross(ev, ki))
                beta_i = _cross(phi_i, ki)
                phi_o = _unit(_cross(ev, ko))
                beta_o = _cross(phi_o, ko)
                Mb = torch.einsum("si,sic->sc", beta_i.to(cdt), M)
                Mf = torch.einsum("si,sic->sc", phi_i.to(cdt), M)
                spread = lam / (4 * np.pi * sp) * (sp / (so * (so + sp))).sqrt()
                M = -(Ds[:, None, None] * beta_o.to(cdt)[:, :, None] * Mb[:, None, :]
                      + Dh[:, None, None] * phi_o.to(cdt)[:, :, None] * Mf[:, None, :]) * spread.to(cdt)[:, None, None]
            else:
                info = slot_info[j]
                ti, tt = info["tile"], info["tt"]
                nrm = geo["tile_n"][tt]
                n_side = nrm * torch.sign(_dot(-ki, nrm)).detach()[:, None]
                mats = geo["tile_mat"][ti]
                cos_i = _dot(ki, n_side).abs()
                fpat = torch.zeros(S, dtype=dt, device=dev)
                te = torch.zeros(S, dtype=dt, device=dev)
                tm = torch.zeros(S, dtype=dt, device=dev)
                for mu in np.unique(mats):
                    w = torch.as_tensor(mats == mu, device=dev)
                    fpat = torch.where(w, self._pattern(int(mu), ki, ko, n_side), fpat)
                    a_, b_ = self._reflection(mu, eps, k0, cos_i)
                    te, tm = torch.where(w, a_.abs(), te), torch.where(w, b_.abs(), tm)
                M = _reflect_field(M, ki, ki, n_side, te.to(cdt), tm.to(cdt))   # S^2 of the reflected power
                mt = torch.as_tensor(mats, device=dev)
                amp = lam / (4 * np.pi * sp * so) * self.scattering_coefficient[mt] * \
                    (geo["tile_area"][tt] * cos_i * fpat).clamp_min(0.0).sqrt()
                sph = torch.as_tensor(p.scatter_phase[ii, jj], dtype=cdt, device=dev)
                Mr = torch.einsum("sij,sjc->sic", _rotation_between(ki, ko).to(cdt), M)
                K = self.xpd
                out = Mr * (amp.to(cdt) * sph[:, 0])[:, None, None]
                if bool(K.detach() > 0) or K.requires_grad:
                    Mx = torch.linalg.cross(ko.to(cdt)[:, :, None].expand_as(Mr), Mr, dim=1)
                    Kc = K.clamp_min(1e-30)
                    out = (1 - Kc).sqrt() * out + Kc.sqrt() * Mx * (amp.to(cdt) * sph[:, 1])[:, None, None]
                M = out
        doa = -kdir[:, -1]
        tr, pr_ = _angles(doa)
        Rb = torch.stack([_theta_hat(tr, pr_), _phi_hat(pr_)], 1).to(cdt)      # (S, 2, 3)
        A = torch.einsum("sri,sic->src", Rb, M)
        if not special:
            A = A * (lam / (4 * np.pi * L)).to(cdt)[:, None, None]
        # ---- Doppler (2.6 formula, with velocity tensors) ----
        f = _dot(kdir[:, 0], vt) + _dot(doa, vr[ridx])
        for j in range(m):
            ob = np.asarray(slot_obj[j])
            if not np.any(ob >= 0):
                continue
            obt = torch.as_tensor(np.maximum(ob, 0), device=dev)
            V = self.object_velocity[obt] + _cross(self.object_angular_velocity[obt], pts[j] - self.object_position[obt])
            term = _dot(V, kdir[:, j + 1] - kdir[:, j])
            f = f + torch.where(torch.as_tensor(ob >= 0, device=dev), term, torch.zeros_like(term))
        return dict(a=A, delay=L / SPEED_OF_LIGHT, dod=kdir[:, 0], doa=doa, doppler=f / lam,
                    points=chain[:, 1:-1])


def torch_complex(re, im):
    """Complex PyTorch tensor from its real and imaginary parts (keeps gradients of both)."""
    torch = _torch()
    return torch.complex(re, im)


# --------------------------------------------------------------------------- #
# Radio maps
# --------------------------------------------------------------------------- #

class DiffRadioMap:
    """Differentiable radio map: ``path_gain (S, B, M)`` tensor of ``S``
    transmitters with ``B`` precoders each on the ``M`` cells of ``surface``."""

    def __init__(self, surface, beam_gain, fc, bandwidth=20e6, noise_figure_db=7.0):
        self.surface, self.beam_gain, self.fc = surface, beam_gain, fc
        self.bandwidth, self.noise_figure_db = bandwidth, noise_figure_db

    def path_gain(self, softmax_temperature: float | None = None):
        """``(S, M)``: best beam per cell (max; or a soft maximum with
        ``softmax_temperature`` in dB for smoother gradients)."""
        torch = _torch()
        g = self.beam_gain
        if softmax_temperature is None:
            return g.max(1).values
        db = 10 * torch.log10(g.clamp_min(1e-300))
        w = torch.softmax(db / softmax_temperature, 1)
        return (w * g).sum(1)

    def rss_dbm(self, power_dbm=46.0, **kw):
        torch = _torch()
        return power_dbm + 10 * torch.log10(self.path_gain(**kw).clamp_min(1e-300))

    def sinr_db(self, power_dbm=46.0, **kw):
        """``(M,)`` SINR of the strongest transmitter against the others and noise."""
        torch = _torch()
        p = 10 ** ((torch.as_tensor(power_dbm, dtype=self.beam_gain.dtype) - 30) / 10) * self.path_gain(**kw)
        noise = 10 ** ((-174 + 10 * np.log10(self.bandwidth) + self.noise_figure_db - 30) / 10)
        best = p.max(0).values
        return 10 * torch.log10(best / (p.sum(0) - best + noise))


def diff_radio_map(dt: DiffTracer, tx_positions, surface, antennas=None, orientations=None, precoders=None,
                   rx_array: DiffArray | None = None, coherent: bool = False, bandwidth: float = 20e6,
                   noise_figure_db: float = 7.0) -> DiffRadioMap:
    """Differentiable twin of :func:`propagon.radiomap.radio_map`.

    ``tx_positions (S, 3)`` tensor; ``antennas``: one :class:`DiffArray` for
    all transmitters, a list, or ``None`` (isotropic, theta polarised);
    ``orientations (S, 3)`` degrees (bearing, downtilt, slant; tensor);
    ``precoders``: ``None`` (first port), one ``(ports,)`` or ``(B, ports)``
    tensor for all, or a list per transmitter; precoders are normalised to
    unit power. ``rx_array``: one-port receive antenna (``None``: both
    polarizations isotropically). Gains are means over each cell's samples."""
    torch = _torch()
    dtp, dev, cdt = dt.dtype, dt.device, dt.cdtype
    txp = _as(tx_positions, dtp, dev).reshape(-1, 3)
    S = txp.shape[0]
    ants = antennas if isinstance(antennas, (list, tuple)) else [antennas] * S
    if orientations is None:
        orientations = torch.zeros((S, 3), dtype=dtp, device=dev)
    ori = _as(orientations, dtp, dev).reshape(S, 3)
    precs = precoders if isinstance(precoders, (list, tuple)) else [precoders] * S
    M = surface.n
    pts = surface.points if surface.samples is None else surface.samples.reshape(-1, 3)
    K = 1 if surface.samples is None else surface.samples.shape[1]
    sel = np.repeat(surface.valid, K)
    rx = torch.as_tensor(pts[sel], dtype=dtp, device=dev)
    out = []
    B = max(1 if (w is None or w.ndim == 1) else w.shape[0] for w in precs)
    for s in range(S):
        P = dt.trace(txp[s], rx)
        if ants[s] is None:
            F = torch.zeros((P.n_paths, 2, 1), dtype=cdt, device=dev)
            F[:, 0, 0] = 1.0
            Tw = F[None]
        else:
            F = ants[s].response(P.dod, ori[s])                                # (P, 2, ports)
            W = precs[s]
            if W is None:
                Tw = F[None, ..., :1]
            else:
                W = torch.as_tensor(W, dtype=cdt, device=dev)
                W = W.reshape(-1, W.shape[-1])
                W = W / W.abs().pow(2).sum(1, keepdim=True).sqrt().clamp_min(1e-30)
                Tw = torch.einsum("pjq,bq->bpj", F, W)[..., None]             # (b, P, 2, 1)
        E = torch.einsum("pij,bpjk->bpi", P.a, Tw)                             # (b, P, 2)
        if rx_array is not None:
            Fr = rx_array.response(P.doa)[..., 0]                              # (P, 2)
            y = (E * Fr[None]).sum(-1, keepdim=True)
        else:
            y = E
        nb = y.shape[0]
        if coherent:
            ph = torch.exp(-2j * np.pi * dt.fc * P.delay.to(cdt))
            acc = torch.zeros((nb, rx.shape[0], y.shape[-1]), dtype=cdt, device=dev)
            acc = acc.index_add(1, P.rx_index, y * ph[None, :, None])
            g = (acc.abs() ** 2).sum(-1)
        else:
            g = torch.zeros((nb, rx.shape[0]), dtype=dtp, device=dev).index_add(1, P.rx_index,
                                                                                (y.abs() ** 2).sum(-1))
        full = torch.zeros((nb, len(pts)), dtype=dtp, device=dev)
        full[:, torch.as_tensor(sel, device=dev)] = g
        gm = full.reshape(nb, M, K).mean(-1)
        if nb < B:
            gm = torch.cat([gm, torch.zeros((B - nb, M), dtype=dtp, device=dev)])
        out.append(gm)
    return DiffRadioMap(surface, torch.stack(out), dt.fc, bandwidth, noise_figure_db)
