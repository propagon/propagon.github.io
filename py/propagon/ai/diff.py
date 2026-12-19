"""Differentiable channel (Propagon 3.0, module 2).

:class:`DiffChannel` recomputes the line-of-sight and specular-reflection
paths of a :class:`~propagon.raytrace.RayTracer` in PyTorch, so the channel
is a differentiable function of

* the transmitter and receiver positions,
* the complex permittivity of every material (relative permittivity and
  conductivity, as in ITU-R P.2040),
* the antenna element positions (array geometry) and the bearing and
  downtilt of a TR 38.901 sector element,

through the image method, the Fresnel coefficients (ITU-R P.2040 eq. 31-32),
the polarization matrices, free-space spreading and the OFDM frequency
response. The *set* of paths (which faces each path hits) comes from the
ray tracer and is held fixed while gradients flow, as in other
differentiable ray tracers: visibility is a discrete choice and has no
gradient; :meth:`DiffChannel.retrace` refreshes it after large moves.

Diffraction, diffuse scattering and penetration are not part of the
differentiable model (``include`` lists the path kinds that are);
:meth:`DiffChannel.check` compares the result with the ray tracer.

Inverse problems built on it: :func:`locate` (find a receiver from a
measured channel) and :func:`calibrate_materials` (fit permittivities).
"""
from __future__ import annotations

import math

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from ..raytrace import GROUND, KIND_LOS, KIND_REFLECTION, RayTracer

EPS0 = 8.8541878128e-12


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise ImportError("the differentiable channel needs PyTorch: pip install 'propagon[torch]'") from e
    return torch


# --------------------------------------------------------------------------- #
# Differentiable building blocks (torch)
# --------------------------------------------------------------------------- #
def _angles(v):
    torch = _torch()
    r = torch.linalg.norm(v, dim=-1).clamp_min(1e-30)
    th = torch.arccos((v[..., 2] / r).clamp(-1 + 1e-15, 1 - 1e-15))
    ph = torch.atan2(v[..., 1], v[..., 0])
    return th, ph


def _theta_hat(th, ph):
    torch = _torch()
    ct = torch.cos(th)
    return torch.stack([ct * torch.cos(ph), ct * torch.sin(ph), -torch.sin(th)], -1)


def _phi_hat(ph):
    torch = _torch()
    return torch.stack([-torch.sin(ph), torch.cos(ph), torch.zeros_like(ph)], -1)


def fresnel(eps, cos_i):
    """Torch Fresnel coefficients ``(TE, TM)`` of a half-space (ITU-R P.2040
    eq. 31-32), differentiable in ``eps`` (complex) and ``cos_i``."""
    torch = _torch()
    c = cos_i.abs().clamp(0.0, 1.0).to(eps.dtype)
    root = torch.sqrt(eps - (1.0 - c ** 2))
    te = (c - root) / (c + root)
    tm = (eps * c - root) / (eps * c + root)
    return te, tm


def permittivity(eps_r, sigma, fc):
    """Complex relative permittivity eps_r - j sigma / (2 pi f eps0) (torch)."""
    torch = _torch()
    return torch.complex(eps_r, -sigma / (2 * math.pi * fc * EPS0))


def element_3gpp(directions, bearing_deg, downtilt_deg):
    """Amplitude of the TR 38.901 Table 7.3-1 element (8 dBi, 65 deg, 30 dB)
    towards GCS unit ``directions`` (..., 3) for a boresight at
    (``bearing_deg``, ``downtilt_deg``) (torch; differentiable in both)."""
    torch = _torch()
    b = torch.deg2rad(torch.as_tensor(bearing_deg, dtype=directions.dtype))
    t = torch.deg2rad(torch.as_tensor(downtilt_deg, dtype=directions.dtype))
    x, y, z = directions[..., 0], directions[..., 1], directions[..., 2]
    # rotate into the local frame: undo bearing (about z), then downtilt (about y)
    xl = torch.cos(b) * x + torch.sin(b) * y
    yl = -torch.sin(b) * x + torch.cos(b) * y
    xr = torch.cos(t) * xl - torch.sin(t) * z
    zr = torch.sin(t) * xl + torch.cos(t) * z
    th = torch.rad2deg(torch.arccos(zr.clamp(-1 + 1e-12, 1 - 1e-12)))
    ph = torch.rad2deg(torch.atan2(yl, xr))
    soft = lambda v: -torch.minimum(v, torch.full_like(v, 30.0))   # noqa: E731
    av = soft(12 * ((th - 90) / 65) ** 2)
    ah = soft(12 * (ph / 65) ** 2)
    a_db = -torch.minimum(-(av + ah), torch.full_like(av, 30.0)) + 8.0
    return 10 ** (a_db / 20)


# --------------------------------------------------------------------------- #
class DiffChannel:
    """Differentiable LOS + specular-reflection channel on a ray tracer's scene.

    ``rt``: a :class:`~propagon.raytrace.RayTracer` (its ``max_depth``,
    ``ground`` and ``roughness`` settings are used). ``tx`` (3,), ``rx``
    (N, 3), ``fc`` (Hz). ``dtype`` is the real torch dtype (float64 default).

    Learnable tensors (``requires_grad`` on as needed): ``tx``, ``rx``,
    ``eps_r`` and ``sigma`` (one per material, ``material_names`` gives the
    order; the ground is the last entry)."""

    def __init__(self, rt: RayTracer, tx, rx, fc: float, dtype=None, device=None):
        torch = _torch()
        self.rt, self.fc = rt, float(fc)
        self.dtype = dtype or torch.float64
        self.cdtype = torch.complex128 if self.dtype == torch.float64 else torch.complex64
        self.device = device
        sc = rt.scene
        mats = list(sc.materials) + [sc.ground_material]
        self.material_names = [m.name for m in mats]
        eps = np.array([m.permittivity(fc, warn=False) for m in mats])
        T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=self.dtype, device=device)  # noqa: E731
        self.eps_r = T(eps.real).clone()
        self.sigma = T(-eps.imag * 2 * np.pi * fc * EPS0).clone()
        n_f = len(rt.faces.normal)
        normal = np.vstack([rt.faces.normal.reshape(-1, 3), [[0.0, 0.0, 1.0]]])
        offset = np.r_[rt.faces.offset, sc.ground_z]
        fmat = np.r_[rt.faces.material, len(mats) - 1].astype(int)
        self._normal, self._offset = T(normal), T(offset)
        self._fmat = torch.as_tensor(fmat, device=device)
        self._ground_idx = n_f
        mat_idx = np.r_[np.arange(len(sc.materials)), -1]
        rough = rt._sigma(mat_idx) if len(mat_idx) else np.zeros(0)
        self._rough = T(rough)
        self._scat = T(np.sqrt(1 - rt._scat(mat_idx) ** 2))
        self.tx = T(tx).reshape(3).clone()
        self.rx = T(np.atleast_2d(rx)).clone()
        self.retrace()

    # ------------------------------------------------------------------ #
    def retrace(self):
        """Find the path set (face sequences) at the current positions."""
        torch = _torch()
        tx = self.tx.detach().cpu().numpy()
        rx = self.rx.detach().cpu().numpy()
        p = self.rt.trace(tx, rx, self.fc)
        self.reference = p
        keep = p.valid & np.isin(p.kind, (KIND_LOS, KIND_REFLECTION))
        groups = {}
        for i, j in zip(*np.nonzero(keep)):
            m = int(p.order[i, j])
            seq = tuple(int(f) if f != GROUND else self._ground_idx for f in p.faces[i, j, :m])
            groups.setdefault(m, []).append((i, seq))
        self._groups = {m: (torch.as_tensor([g[0] for g in v], dtype=torch.long, device=self.device),
                            torch.as_tensor([g[1] for g in v], dtype=torch.long, device=self.device).reshape(len(v), m))
                        for m, v in sorted(groups.items())}
        self.n_paths = int(keep.sum())
        return self

    # ------------------------------------------------------------------ #
    def paths(self, tx=None, rx=None, eps_r=None, sigma=None) -> dict:
        """Path records as torch tensors: ``rx`` index (P,), polarization
        matrix ``a`` (P, 2, 2) (rows rx theta/phi, columns tx theta/phi),
        ``delay`` (P,) s, ``dod`` and ``doa`` (P, 3), ``order`` (P,)."""
        torch = _torch()
        tx = self.tx if tx is None else tx
        rx = self.rx if rx is None else rx
        eps = permittivity(self.eps_r if eps_r is None else eps_r, self.sigma if sigma is None else sigma, self.fc)
        lam = SPEED_OF_LIGHT / self.fc
        k0 = 2 * math.pi / lam
        out = {k: [] for k in ("rx", "a", "delay", "dod", "doa", "order")}
        for m, (ridx, seq) in self._groups.items():
            S = len(ridx)
            n = self._normal[seq]                      # (S, m, 3)
            off = self._offset[seq]                    # (S, m)
            I = [tx.expand(S, 3)]
            for j in range(m):
                Ij = I[-1]
                I.append(Ij - 2 * ((Ij * n[:, j]).sum(-1) - off[:, j])[:, None] * n[:, j])
            target = rx[ridx]
            pts = [None] * m
            for j in range(m - 1, -1, -1):
                d = target - I[j + 1]
                t = (off[:, j] - (I[j + 1] * n[:, j]).sum(-1)) / (d * n[:, j]).sum(-1)
                pts[j] = I[j + 1] + t[:, None] * d
                target = pts[j]
            chain = torch.stack([tx.expand(S, 3)] + pts + [rx[ridx]], 1)
            seg = chain[:, 1:] - chain[:, :-1]
            lens = torch.linalg.norm(seg, dim=-1)
            kdir = seg / lens[..., None]
            L = lens.sum(1)
            th, ph = _angles(kdir[:, 0])
            M = torch.stack([_theta_hat(th, ph), _phi_hat(ph)], -1).to(self.cdtype)     # (S, 3, 2)
            for j in range(m):
                ki, kr, nn = kdir[:, j], kdir[:, j + 1], n[:, j]
                cos_i = (ki * nn).sum(-1).abs()
                es = torch.linalg.cross(ki, nn)
                ns = torch.linalg.norm(es, dim=-1, keepdim=True)
                alt = torch.linalg.cross(nn, torch.where(nn[:, :1].abs() < 0.9,
                                                         torch.tensor([1.0, 0, 0], dtype=self.dtype, device=self.device),
                                                         torch.tensor([0, 1.0, 0], dtype=self.dtype, device=self.device)))
                es = torch.where(ns > 1e-9, es / ns.clamp_min(1e-15), alt / torch.linalg.norm(alt, dim=-1, keepdim=True))
                pi_ = torch.linalg.cross(es, ki)
                pr = torch.linalg.cross(es, kr)
                mi = self._fmat[seq[:, j]]
                te, tm = fresnel(eps[mi], cos_i)
                rough = torch.exp(-2 * (k0 * self._rough[mi] * cos_i) ** 2) * self._scat[mi]
                te, tm = te * rough, tm * rough
                esc, pic, prc = es.to(self.cdtype), pi_.to(self.cdtype), pr.to(self.cdtype)
                Ms = torch.einsum("si,sic->sc", esc, M)
                Mp = torch.einsum("si,sic->sc", pic, M)
                M = te[:, None, None] * esc[:, :, None] * Ms[:, None, :] + tm[:, None, None] * prc[:, :, None] * Mp[:, None, :]
            doa = -kdir[:, -1]
            tr, pr_ = _angles(doa)
            Rb = torch.stack([_theta_hat(tr, pr_), _phi_hat(pr_)], 1).to(self.cdtype)  # (S, 2, 3)
            A = torch.einsum("sri,sic->src", Rb, M) * (lam / (4 * math.pi * L))[:, None, None]
            out["rx"].append(ridx)
            out["a"].append(A)
            out["delay"].append(L / SPEED_OF_LIGHT)
            out["dod"].append(kdir[:, 0])
            out["doa"].append(doa)
            out["order"].append(torch.full((S,), m, device=self.device))
        if not out["rx"]:
            z = torch.zeros(0, dtype=self.dtype, device=self.device)
            return dict(rx=torch.zeros(0, dtype=torch.long), a=torch.zeros((0, 2, 2), dtype=self.cdtype),
                        delay=z, dod=z.reshape(0, 3), doa=z.reshape(0, 3), order=torch.zeros(0, dtype=torch.long))
        return {k: torch.cat(v) for k, v in out.items()}

    # ------------------------------------------------------------------ #
    def frequency_response(self, freqs, tx=None, rx=None, eps_r=None, sigma=None, tx_array=None,
                           rx_array=None, tx_pattern=None, tx_pol=(1.0, 0.0), rx_pol=(1.0, 0.0),
                           excess_delay: bool = False, per_path: bool = False):
        """OFDM channel ``H`` (N_rx, F, n_rx_elements, n_tx_elements), complex torch.

        ``freqs``: baseband frequencies (Hz) relative to ``fc``. ``tx_array`` /
        ``rx_array``: element positions (E, 3) in metres, global axes (torch or
        NumPy; default one element at the node). ``tx_pattern``: ``None``
        (isotropic) or ``(bearing_deg, downtilt_deg)`` for the TR 38.901
        sector element (tensors to learn them). ``tx_pol`` / ``rx_pol``: field
        weights on (theta, phi), default vertical. ``excess_delay`` removes
        the earliest delay of each receiver. ``per_path=True`` returns the
        response of every path (P, F, Er, Et) and the receiver index of each
        path instead of their sum."""
        torch = _torch()
        p = self.paths(tx, rx, eps_r, sigma)
        f = torch.as_tensor(np.asarray(freqs, float) if not torch.is_tensor(freqs) else freqs,
                            dtype=self.dtype, device=self.device)
        k = 2 * math.pi * self.fc / SPEED_OF_LIGHT
        ut = torch.as_tensor(tx_pol, dtype=self.cdtype, device=self.device)
        ur = torch.as_tensor(rx_pol, dtype=self.cdtype, device=self.device)
        g = torch.einsum("r,src,c->s", ur, p["a"], ut)                     # (P,)
        if tx_pattern is not None:
            g = g * element_3gpp(p["dod"], tx_pattern[0], tx_pattern[1]).to(self.cdtype)
        ta = self._arr(tx_array)
        ra = self._arr(rx_array)
        ph_t = torch.exp(1j * k * (p["dod"] @ ta.T).to(self.cdtype))      # (P, Et)
        ph_r = torch.exp(1j * k * (p["doa"] @ ra.T).to(self.cdtype))      # (P, Er)
        tau = p["delay"]
        N = (self.rx if rx is None else rx).shape[0]
        if excess_delay:
            tmin = torch.full((N,), float("inf"), dtype=self.dtype, device=self.device)
            tmin = tmin.scatter_reduce(0, p["rx"], tau, reduce="amin")
            tau = tau - tmin[p["rx"]]
        g = g * torch.exp(-2j * math.pi * self.fc * p["delay"].to(self.cdtype))   # carrier phase
        e = torch.exp(-2j * math.pi * f[None, :].to(self.cdtype) * tau[:, None].to(self.cdtype))   # (P, F)
        term = g[:, None, None, None] * e[:, :, None, None] * ph_r[:, None, :, None] * ph_t[:, None, None, :]
        if per_path:
            return term, p["rx"]
        H = torch.zeros((N,) + term.shape[1:], dtype=self.cdtype, device=self.device)
        return H.index_add(0, p["rx"], term)

    def _arr(self, a):
        torch = _torch()
        if a is None:
            return torch.zeros((1, 3), dtype=self.dtype, device=self.device)
        return a if torch.is_tensor(a) else torch.as_tensor(np.asarray(a, float), dtype=self.dtype, device=self.device)

    # ------------------------------------------------------------------ #
    def check(self) -> dict:
        """Largest relative difference of the path gains and largest delay
        difference against the ray tracer for the modelled path kinds."""
        p = self.paths()
        ref = self.reference
        keep = ref.valid & np.isin(ref.kind, (KIND_LOS, KIND_REFLECTION))
        ra = ref.a[keep]
        rd = ref.delay[keep]
        # same ordering: group by order, then by rx and path slot (as retrace built them)
        order = np.argsort(ref.order[keep], kind="stable")
        a = p["a"].detach().cpu().numpy()
        d = p["delay"].detach().cpu().numpy()
        err_a = np.abs(a - ra[order]).max() / max(np.abs(ra).max(), 1e-300) if len(a) else 0.0
        err_d = np.abs(d - rd[order]).max() if len(d) else 0.0
        return dict(n_paths=len(a), rel_err_a=float(err_a), max_delay_err_s=float(err_d))


# --------------------------------------------------------------------------- #
# Inverse problems
# --------------------------------------------------------------------------- #
def delay_profile(H, n_fft: int | None = None):
    """|h(tau)|^2 of frequency responses ``H`` (..., F, ...) along axis 1
    (torch); a smooth target for position fitting."""
    torch = _torch()
    F = H.shape[1]
    n = n_fft or 4 * F
    h = torch.fft.ifft(H, n=n, dim=1)
    return (h.abs() ** 2).sum(dim=tuple(range(2, H.ndim)))


def _adam(params, loss_fn, steps, lr):
    torch = _torch()
    opt = torch.optim.Adam(params, lr=lr)
    hist = []
    for _ in range(int(steps)):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
        hist.append(float(loss.detach()))
    return hist


def locate(rt: RayTracer, tx, H_meas, freqs, fc: float, rx0, steps: int = 200, lr: float = 0.1,
           retrace_every: int = 50, z_fixed: bool = True, tx_array=None, rx_array=None,
           search_radius: float = 0.0, search_step: float = 1.0, n_starts: int = 3,
           coherent: str = "never") -> dict:
    """Find a receiver position from its measured frequency response by
    gradient descent through :class:`DiffChannel`.

    ``H_meas`` (F, Er, Et) complex (NumPy or torch) at baseband ``freqs``;
    ``rx0`` (3,) the starting guess. The loss compares normalised delay
    profiles, which are smooth over about c / bandwidth, so the start should
    be within a few multiples of that, or give ``search_radius`` (m) for a
    grid search (spacing ``search_step``) around ``rx0`` before the descent.
    The descent then runs from the ``n_starts`` best grid points and keeps
    the one with the lowest final (unsmoothed) loss.

    ``coherent``: how the model's delay profile is formed. ``"never"``
    (default) adds the paths' profiles in power, so the loss does not swing
    with the carrier phase of paths that share a delay tap (it moves on the
    centimetre scale and traps the descent); the price is a small bias where
    paths overlap. ``"always"`` uses the coherent sum throughout,
    ``"final"`` only in the last block. Returns the found position, the
    loss history, the track of the estimate and the final loss."""
    torch = _torch()
    rx0 = np.asarray(rx0, float)
    dc = DiffChannel(rt, tx, rx0[None], fc)
    Hm = torch.as_tensor(np.asarray(H_meas), dtype=dc.cdtype) if not torch.is_tensor(H_meas) else H_meas.to(dc.cdtype)
    target = delay_profile(Hm[None])[0]
    target = target / target.sum()

    fr = np.asarray(freqs, float)
    tap_m = SPEED_OF_LIGHT / (4 * len(fr) * abs(fr[1] - fr[0])) if len(fr) > 1 else 1.0
    kern = {}

    def smooth(x, width_m):
        if width_m <= 0:
            return x
        if width_m not in kern:
            n = x.shape[-1]
            k = np.arange(n)
            k = np.minimum(k, n - k) * tap_m
            g = np.exp(-0.5 * (k / width_m) ** 2)
            kern[width_m] = torch.fft.fft(torch.as_tensor(g / g.sum(), dtype=dc.dtype))
        return torch.fft.ifft(torch.fft.fft(x) * kern[width_m]).real

    if coherent not in ("always", "final", "never"):
        raise ValueError("coherent must be 'always', 'final' or 'never'")
    state = dict(width=0.0, coh=coherent == "always")

    def pdp_loss(r):
        if state.get("coh", True):
            H = dc.frequency_response(freqs, rx=r, tx_array=tx_array, rx_array=rx_array)
            pdp = delay_profile(H)[0]
        else:
            Hp, _ = dc.frequency_response(freqs, rx=r, tx_array=tx_array, rx_array=rx_array, per_path=True)
            pdp = delay_profile(Hp, n_fft=4 * Hp.shape[1]).sum(0) if Hp.shape[0] else torch.zeros(4 * len(fr), dtype=dc.dtype)
        if not bool(pdp.sum() > 0):
            return None
        pdp = smooth(pdp / pdp.sum(), state["width"])
        tg = smooth(target, state["width"])
        return ((pdp - tg) ** 2).sum() / (tg ** 2).sum()

    starts = [rx0]
    if search_radius > 0:
        state["width"] = search_step
        g = np.arange(-search_radius, search_radius + 1e-9, search_step)
        found = []
        with torch.no_grad():
            for dx in g:
                for dy in g:
                    cand = rx0 + np.array([dx, dy, 0.0])
                    dc.rx = torch.as_tensor(cand[None], dtype=dc.dtype)
                    dc.retrace()
                    if dc.n_paths == 0:
                        continue
                    v = pdp_loss(dc.rx)
                    if v is not None:
                        found.append((float(v), cand))
        found.sort(key=lambda t: t[0])
        starts = [c for _, c in found[:max(1, int(n_starts))]] or [rx0]

    def descend(r0):
        dc.rx = torch.as_tensor(np.asarray(r0, float)[None], dtype=dc.dtype)
        dc.retrace()
        if dc.n_paths == 0:
            return None
        xy = dc.rx[0, :2].clone().requires_grad_(True)
        z = dc.rx[0, 2:].clone().requires_grad_(not z_fixed)
        track = []

        def loss_fn():
            r = torch.cat([xy, z])[None]
            track.append(r.detach().cpu().numpy()[0].copy())
            v = pdp_loss(r)
            return v if v is not None else (xy * 0).sum() + 1e3

        params = [xy] + ([z] if not z_fixed else [])
        hist = []
        widths = [search_step, search_step / 3, 0.0] if search_radius > 0 else [0.0]
        blocks = list(range(0, int(steps), max(1, int(retrace_every))))
        for b, s in enumerate(blocks):
            n = min(int(retrace_every), int(steps) - s)
            state["width"] = widths[min(len(widths) - 1, b * len(widths) // max(len(blocks), 1))]
            state["coh"] = coherent == "always" or (coherent == "final" and b == len(blocks) - 1)
            hist += _adam(params, loss_fn, n, lr)
            dc.rx = torch.cat([xy, z]).detach()[None].clone()
            dc.retrace()
            if dc.n_paths == 0:
                break
        pos = torch.cat([xy, z]).detach().cpu().numpy()
        state["width"] = 0.0
        state["coh"] = coherent != "never"
        with torch.no_grad():
            final = pdp_loss(dc.rx) if dc.n_paths else None
        final = float(final) if final is not None else np.inf
        return dict(position=pos, start=np.asarray(r0, float), loss=np.array(hist), track=np.array(track),
                    n_paths=dc.n_paths, final_loss=final)

    runs = [r for r in (descend(s0) for s0 in starts) if r is not None]
    if not runs:
        raise ValueError("no LOS or reflected path reaches the starting position")
    best = min(runs, key=lambda r: r["final_loss"])
    best["n_starts"] = len(runs)
    return best


def calibrate_materials(rt: RayTracer, tx, rx, H_meas, freqs, fc: float, materials=None,
                        steps: int = 300, lr: float = 0.05, fit_sigma: bool = True) -> dict:
    """Fit relative permittivity (and conductivity) of the named
    ``materials`` (default: all) so the modelled frequency responses match
    ``H_meas`` (N, F, Er, Et) at known ``tx`` and ``rx`` positions. The fit
    works on log eps_r and log sigma so both stay positive."""
    torch = _torch()
    dc = DiffChannel(rt, tx, rx, fc)
    names = materials or dc.material_names
    sel = torch.tensor([dc.material_names.index(n) for n in names])
    Hm = torch.as_tensor(np.asarray(H_meas), dtype=dc.cdtype) if not torch.is_tensor(H_meas) else H_meas.to(dc.cdtype)
    scale = Hm.abs().pow(2).mean()
    le = dc.eps_r[sel].log().clone().requires_grad_(True)
    ls = dc.sigma[sel].clamp_min(1e-6).log().clone().requires_grad_(fit_sigma)
    start = dict(eps_r=dc.eps_r[sel].numpy().copy(), sigma=dc.sigma[sel].numpy().copy())

    def full():
        e = dc.eps_r.clone()
        s = dc.sigma.clone()
        e[sel] = le.exp()
        s[sel] = ls.exp()
        return e, s

    def loss_fn():
        e, s = full()
        H = dc.frequency_response(freqs, eps_r=e, sigma=s)
        return (H - Hm).abs().pow(2).mean() / scale

    hist = _adam([le] + ([ls] if fit_sigma else []), loss_fn, steps, lr)
    return dict(materials=list(names), eps_r=le.detach().exp().numpy(), sigma=ls.detach().exp().numpy(),
                start=start, loss=np.array(hist))
