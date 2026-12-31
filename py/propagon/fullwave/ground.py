"""Antennas close to layered ground.

An antenna that lies on the ground, or stands less than a few wavelengths above
it, does not send a ray that reflects. Part of its wave runs along the surface,
part travels inside the ground, meets buried layers and comes back. This module
computes the whole field of such an antenna above flat layers, exactly::

    soil = fw.LayeredGround([(3.0 - 0.01j, 5.0), (6.0 - 0.05j, None)])        # 5 m of dust on rock
    E, H = soil.field(8e6, source=(0, 0, 0.05), moment=(1, 0, 0), points=rx)   # a short wire on the ground
    soil.gain(435e6, tx, rx)                                                   # between two small upright antennas

The field above the ground is the free-space field plus an integral over plane
waves, each reflected by the whole stack (Sommerfeld's integrals). The integrals
run just above the real axis past all surface and guided waves, then in steps of
half an oscillation that are extrapolated (Sidi's W algorithm). Checks: a
perfect mirror to 8 digits, exchange of transmitter and receiver to 14 digits,
the Apollo 17 measurements of 1972 between 1 and 16 MHz (``tools/check_planets.py``).

Ground with layers can also be a material of a scene, see
:meth:`LayeredGround.material`. Time convention ``exp(+j w t)``, so losses are a
negative imaginary part. Heights ``z > 0`` are above the ground.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from ..geometry import SPEED_OF_LIGHT

__all__ = ["LayeredGround", "GroundSurface", "bessel_j012"]

MU0 = 4e-7 * np.pi
_NAMES = ("S0", "S2", "P0", "P2", "P1", "Pz", "hS0", "hS2", "hS1", "hP0", "hP2", "hP1")


def bessel_j012(x):
    """Bessel functions ``J0, J1, J2`` of complex numbers with a positive real part."""
    x = np.asarray(x, complex)
    J0, J1 = np.empty_like(x), np.empty_like(x)
    small = np.abs(x) < 11.0
    if small.any():
        y = x[small]
        q, t0, t1 = -(y / 2) ** 2, np.ones_like(y), y / 2
        a, b = t0.copy(), t1.copy()
        for k in range(1, 3 + int(2.2 * np.abs(y).max()) + 12):
            t0, t1 = t0 * q / (k * k), t1 * q / (k * (k + 1))
            a += t0
            b += t1
        J0[small], J1[small] = a, b
    if not small.all():
        y = x[~small]
        z, amp, terms = 1 / (8 * y), np.sqrt(2 / (np.pi * y)), 18 if np.abs(y).min() < 25 else 9
        c, s = np.cos(y - np.pi / 4), np.sin(y - np.pi / 4)
        for nu, out in ((0, J0), (1, J1)):
            P, Q, t = np.ones_like(y), np.zeros_like(y), np.ones_like(y)
            for k in range(1, terms + 1):                              # Hankel's asymptotic series
                t = t * ((4 * nu * nu - (2 * k - 1) ** 2) / k) * z
                sign = 1 if k % 4 in (0, 1) else -1
                if k % 2:
                    Q += sign * t
                else:
                    P += sign * t
            out[~small] = amp * (P * c - Q * s) if nu == 0 else amp * (P * s + Q * c)
    tiny = np.abs(x) < 1e-3
    return J0, J1, np.where(tiny, x * x / 8, 2 * J1 / np.where(tiny, 1, x) - J0)


def _root(z):
    """Square root whose wave decays: imaginary part never positive."""
    r = np.sqrt(np.asarray(z, complex))
    return np.where(r.imag > 0, -r, r)


def _reflection(kappa, k, stack):
    """Reflection of plane waves with horizontal wavenumber ``kappa`` by the
    ``stack`` (thickness, permittivity, half-width of the change below each layer):
    ``R`` of the electric field across the plane of incidence, ``R`` of the
    magnetic field across it (upright polarization), vertical wavenumber."""
    thickness, eps, ramp = stack
    k2 = kappa * kappa
    below = _root(k * k * eps[-1] - k2)
    a = b = 0.0                                                        # reflection at the top of the medium below, from what lies deeper
    for i in range(len(thickness) - 1, -1, -1):
        q = _root(k * k * eps[i] - k2)
        s, p = below / q, below / q * (eps[i] / eps[i + 1])
        rs, rp = (1 - s) / (1 + s), (1 - p) / (1 + p)
        if ramp[i] > 0:                                                # a gradual change reflects less, the more waves it spans
            w = ramp[i]
            up, down = 2j * q * w, -2j * below * w
            up = np.minimum(up.real, 60.0) + 1j * up.imag
            f = (np.expm1(up) / (2j * q) - np.expm1(down) / (2j * below)) / (2 * w)
            rs, rp = rs * f, rp * f
        phase = np.exp(-2j * q * thickness[i])
        a, b = (rs + a) / (1 + rs * a) * phase, (rp + b) / (1 + rp * b) * phase
        below = q
    q = _root(k * k - k2)
    s, p = below * (1 - a) / (1 + a), below / eps[0] * (1 - b) / (1 + b)
    return (q - s) / (q + s), (q - p) / (q + p), q


def _weights(kappa, k, Z, Rs, Rp, q):
    """The eight smooth factors in front of the Bessel functions."""
    e = np.exp(-1j * q * Z)
    s, p = Rs * e, Rp * e
    return np.stack([kappa / q * s, kappa * q / k ** 2 * p, kappa ** 2 / k ** 2 * p, kappa ** 3 / (q * k ** 2) * p,
                     kappa * s, kappa ** 2 / q * s, kappa * p, kappa ** 2 / q * p])


#: which factor goes with which Bessel function, in the order of ``_NAMES``
_PAIRS = ((0, 0), (0, 2), (1, 0), (1, 2), (2, 1), (3, 0), (4, 0), (4, 2), (5, 1), (6, 0), (6, 2), (7, 1))


def _tail(k, Z, rho, start, stack, panels=18, order=8):
    """Rest of the integrals beyond ``start (n_rho,)``: panels of half an oscillation, extrapolated."""
    x, w = np.polynomial.legendre.leggauss(order)
    step = np.pi / np.maximum(rho, 0.25 * Z)
    edge = start[:, None] + step[:, None] * np.arange(panels + 1)
    kap = (edge[:, :-1, None] + step[:, None, None] * (x + 1) / 2)                 # (rho, panel, node)
    # the coefficients are smooth in 1/kappa: a Chebyshev series saves the many layers
    lo = 1 / (edge[:, 0].min() * (1 - 1e-9))
    n = 48
    c = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    u = np.maximum(lo * (c + 1) / 2, 1e-12 * lo)
    Rs, Rp, _ = _reflection(1 / u + 0j, k, stack)
    basis = np.cos(np.outer(np.arange(n), np.pi * (np.arange(n) + 0.5) / n)) * 2 / n
    basis[0] /= 2
    cs, cp = basis @ Rs, basis @ Rp
    t = 2 / (kap * lo) - 1
    cheb = np.polynomial.chebyshev.chebval
    q = _root(k * k - kap * kap)
    f = _weights(kap, k, Z, cheb(t, cs), cheb(t, cp), q) * (step[:, None, None] / 2 * w)
    J = bessel_j012(kap * rho[:, None, None])
    part = np.stack([np.sum(f[a] * J[b], -1) for a, b in _PAIRS])                  # (12, rho, panel)
    S = np.cumsum(part, -1)
    out = S[..., -1].copy()
    xi, om = edge[:, 1:-1], part[..., 1:]                                          # Sidi's W algorithm
    ok = np.abs(om).min(-1) > 1e-13 * (np.abs(S).max(-1) + 1e-300)
    with np.errstate(all="ignore"):                                                # high antennas: nothing is left to extrapolate
        M, N = S[..., :-1] / np.where(om == 0, 1, om), 1 / np.where(om == 0, 1, om)
        for level in range(1, panels - 1):
            d = 1 / xi[:, level:] - 1 / xi[:, :-level]
            M, N = (M[..., 1:] - M[..., :-1]) / d, (N[..., 1:] - N[..., :-1]) / d
        w_out = M[..., 0] / N[..., 0]
    good = ok & np.isfinite(w_out) & (np.abs(w_out - out) < 3 * np.abs(om[..., -1]) + 1e-12 * np.abs(out))
    return np.where(good, w_out, out)


def _path(k, Z, far, nmax, order=8, dense=1.0):
    """Nodes, weights and end of the way through the plane of horizontal wavenumbers for distances up to ``far``.

    It runs above the points ``k`` and ``k sqrt(eps)``, where the waves graze the ground. High antennas
    get nothing from the waves that fade out before the second one. A panel holds half a turn of the phase
    along the ground and in height; the latter turns fastest next to ``k``.
    """
    end = min(1.12 * k * nmax, float(np.hypot(k, 45.0 / max(Z, 1e-9)))) + 1.5 / max(far, 1 / k)
    knee, lift = max(0.95 * end, 0.5 * (k + end)), min(0.3 * k, 1.5 / max(far, 1e-9))
    t, u = np.linspace(0, np.pi / 2, 600), np.linspace(0, np.arccosh(end / k), 300)[1:]
    kap = np.r_[k * np.sin(t), k * np.cosh(u)]
    turns = (kap * max(far, 1 / k) + k * Z * np.r_[1 - np.cos(t), 1 + np.sinh(u)]) / np.pi + 9 * kap / end
    edge = np.interp(np.linspace(0, turns[-1], int(np.ceil(dense * turns[-1])) + 1), turns, kap)
    edge = np.union1d(edge, [0.5 * k, knee])
    edge = edge + 1j * lift * np.interp(edge, [0, 0.5 * k, knee, end], [0, 1, 1, 0])
    x, w = np.polynomial.legendre.leggauss(order)
    step = np.diff(edge)[:, None]
    return (edge[:-1, None] + step * (x + 1) / 2).ravel(), (step * w / 2).ravel(), end


def _integrals(k, Z, rho, stack, **path):
    """Twelve integrals ``(12, n)`` over plane waves for horizontal distances ``rho`` and height sum ``Z``."""
    rho = np.asarray(rho, float)
    out = np.empty((12, len(rho)), complex)
    nmax = max(1.0, float(np.sqrt(np.asarray(stack[1])).real.max()))
    left = np.arange(len(rho))
    while len(left):                                                               # distances within a factor of 2 share a path
        far = rho[left].max()
        sel = left[rho[left] >= far / 2] if far > 0.05 / k else left
        left = np.setdiff1d(left, sel)
        kap, W, end = _path(k, Z, far, nmax, **path)
        acc = np.zeros((12, len(sel)), complex)
        block = max(1, 400_000 // len(sel))
        for a in range(0, len(kap), block):
            kp = kap[a:a + block]
            Rs, Rp, q = _reflection(kp, k, stack)
            f = _weights(kp, k, Z, Rs, Rp, q) * W[a:a + block]
            J = bessel_j012(np.outer(rho[sel], kp))
            for m, (i, j) in enumerate(_PAIRS):
                acc[m] += J[j] @ f[i]
        out[:, sel] = acc + _tail(k, Z, rho[sel], np.full(len(sel), end), stack)
    return out


def _free_field(k, D, p):
    """Exact fields of a short electric current ``p`` (A m) at offsets ``D (n, 3)`` in empty space."""
    R = np.linalg.norm(D, axis=1)
    n, x = D / R[:, None], 1 / (k * R)
    g = np.exp(-1j * k * R) / (4 * np.pi * R)
    E = -1j * k * SPEED_OF_LIGHT * MU0 * ((g * (1 - 1j * x - x * x))[:, None] * p
                                          + (g * (-1 + 3j * x + 3 * x * x) * (n @ p))[:, None] * n)
    return E, (1j * k * g * (1 - 1j * x))[:, None] * np.cross(p, n)


@dataclasses.dataclass
class LayeredGround:
    """Flat ground made of layers.

    ``layers``: ``(material, thickness in m)`` from the top down; the thickness of
    the last one is ``None`` (it has no end). A material is a complex relative
    permittivity (``3 - 0.01j``), a name or :class:`~propagon.materials.Material`,
    or a function of the frequency in Hz. ``ramp``: half the depth in m over which the
    ground changes from each layer to the next (default: sharp borders).
    """
    layers: list
    name: str = "layered ground"
    ramp: object = None

    def __post_init__(self):
        lay = [(m, t) for m, t in self.layers]
        if not lay:
            raise ValueError("the ground needs at least one layer")
        if any(t is None for _, t in lay[:-1]) or any(t is not None and t <= 0 for _, t in lay):
            raise ValueError("every layer but the last needs a thickness above zero")
        if lay[-1][1] is not None:
            lay.append((lay[-1][0], None))
        self.layers = lay
        self.ramp = np.zeros(len(lay) - 1) if self.ramp is None else np.asarray(self.ramp, float)
        if self.ramp.shape != (len(lay) - 1,) or np.any(self.ramp < 0):
            raise ValueError("ramp needs one number for every border between two layers")

    @classmethod
    def from_profile(cls, eps, depth: float, layers: int = 24, name: str = "graded ground", below=()):
        """Ground that changes smoothly: ``eps(z)`` (``z`` in m below the surface,
        an array; complex numbers, or a list of functions of the frequency in Hz)
        down to ``depth``, constant below. The layers get thicker with depth and
        change gradually from one to the next, which is right for long and short
        waves. ``below``: ``(depth in m, material)`` of solid ground further down."""
        node = depth * (np.arange(layers + 1) / layers) ** 1.6
        e = eps(node)
        if not (isinstance(e, list) and callable(e[0])):
            e = [complex(v) for v in np.broadcast_to(np.asarray(e, complex), node.shape)]
        half = np.diff(node) / 2
        thick = np.r_[half[0], half[1:] + half[:-1]]
        stack, ramp, at = [(v, float(t)) for v, t in zip(e, thick)], list(half), depth - half[-1]
        for z, material in below:
            if z <= at + half[-1]:
                raise ValueError("solid ground must start below the graded part")
            stack.append((e[-1] if len(stack) == layers else last, float(z - at)))
            ramp.append(0.0)
            at, last = z, material
        return cls(stack + [(last if below else e[-1], None)], name, ramp)

    @property
    def thickness(self):
        return np.array([t for _, t in self.layers[:-1]], float)

    def _stack(self, fc):
        return self.thickness, self.permittivity(fc), self.ramp

    def permittivity(self, fc: float):
        """Complex relative permittivity of every layer at ``fc`` (Hz)."""
        from ..materials import Material, get_material
        out = []
        for m, _ in self.layers:
            if isinstance(m, (str, Material)):
                m = get_material(m).permittivity(fc, warn=False)
            elif callable(m):
                m = m(fc)
            out.append(complex(m))
        if any(e.imag > 0 for e in out):
            raise ValueError("losses are a negative imaginary part (exp(+j w t))")
        return np.array(out)

    def reflection(self, fc: float, grazing_deg):
        """Reflection coefficients ``(R_TE, R_TM)`` for plane waves that meet the
        ground at these angles above it (degrees); signs as in ITU-R P.2040."""
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        c = k * np.cos(np.radians(np.asarray(grazing_deg, float))) + 0j
        Rs, Rp, _ = _reflection(c, k, self._stack(fc))
        return Rs, Rp

    def impedance(self, fc: float, grazing_deg=0.0):
        """Surface impedance over 377 ohm for upright polarization, and surface
        admittance times 377 ohm for level polarization, for waves at this angle."""
        s = np.sin(np.radians(np.maximum(np.asarray(grazing_deg, float), 1e-3)))
        Rs, Rp = self.reflection(fc, np.degrees(np.arcsin(s)))
        return s * (1 - Rp) / (1 + Rp), s * (1 - Rs) / (1 + Rs)

    # ---- fields -----------------------------------------------------------------
    def field(self, fc: float, source, moment, points, free: bool = True):
        """Electric (V/m) and magnetic (A/m) field ``(n, 3)`` at ``points`` of a
        short wire with current times length ``moment`` (A m, 3 numbers) at
        ``source``. ``source (m, 3)`` and ``moment (m, 3)`` add up several of them.
        ``free=False`` leaves out the direct wave."""
        src, mom = np.atleast_2d(np.asarray(source, float)), np.atleast_2d(np.asarray(moment, complex))
        pts = np.atleast_2d(np.asarray(points, float))
        if np.any(pts[:, 2] <= 0) or np.any(src[:, 2] <= 0):
            raise ValueError("source and points must be above the ground (z > 0)")
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        stack = self._stack(fc)
        D = pts[None] - src[:, None]                                               # (m, n, 3)
        rho = np.hypot(D[..., 0], D[..., 1])
        Z = np.round(pts[None, :, 2] + src[:, None, 2], 9)
        Iall = np.empty((12,) + rho.shape, complex)
        for z in np.unique(Z):
            sel = Z == z
            r, inv = np.unique(np.round(rho[sel], 9), return_inverse=True)
            Iall[:, sel] = _integrals(k, float(z), r, stack)[:, inv.ravel()]
        u = np.stack([D[..., 0], D[..., 1]], -1) / np.maximum(rho, 1e-300)[..., None]
        u = np.where(rho[..., None] < 1e-9, [1.0, 0.0], u)
        ur, uf = np.concatenate([u, 0 * u[..., :1]], -1), np.stack([-u[..., 1], u[..., 0], 0 * rho], -1)
        pr, pf, pz = np.einsum("mnk,mk->mn", ur, mom), np.einsum("mnk,mk->mn", uf, mom), np.broadcast_to(mom[:, 2:], rho.shape)
        g = dict(zip(_NAMES, Iall))
        w = k * SPEED_OF_LIGHT
        ce, ch, ez = -w * MU0 / (8 * np.pi), -1 / (8 * np.pi), np.array([0, 0, 1.0])
        E = ce * ((pr * (g["S0"] + g["S2"] - g["P0"] + g["P2"]) + 2j * pz * g["P1"])[..., None] * ur
                  + (pf * (g["S0"] - g["S2"] - g["P0"] - g["P2"]))[..., None] * uf
                  + (-2j * pr * g["P1"] + 2 * pz * g["Pz"])[..., None] * ez)
        H = ch * ((pf * (g["hP0"] + g["hP2"] - g["hS0"] + g["hS2"]))[..., None] * ur
                  + (pr * (g["hS0"] + g["hS2"] - g["hP0"] + g["hP2"]) + 2j * pz * g["hP1"])[..., None] * uf
                  + (-2j * pf * g["hS1"])[..., None] * ez)
        E, H = E.sum(0), H.sum(0)
        if free:
            for d, p in zip(D, mom):
                e, h = _free_field(k, d, p)
                E, H = E + e, H + h
        return E, H

    def wire_field(self, fc: float, length: float, height: float, points, azimuth_deg: float = 0.0, nodes: int = 7):
        """Fields at ``points`` of a level wire over the origin with the current of a
        half-wave antenna (1 A in the middle, zero at both ends)."""
        x, w = np.polynomial.legendre.leggauss(nodes)
        a = np.radians(azimuth_deg)
        axis = np.array([np.cos(a), np.sin(a), 0.0])
        src = np.outer(x * length / 2, axis) + [0, 0, height]
        return self.field(fc, src, np.outer(np.cos(np.pi * x / 2) * w * length / 2, axis), points)

    def gain(self, fc: float, tx, rx, tx_axis=(0, 0, 1), rx_axis=(0, 0, 1)):
        """Complex gain between two short antennas along ``tx_axis`` and
        ``rx_axis``: ``20 log10|gain|`` is the path gain between antennas without
        gain (isotropic) that have the same polarization, as in the ray tracer."""
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        axis = np.asarray(tx_axis, float) / np.linalg.norm(tx_axis)
        E, _ = self.field(fc, tx, axis, rx)
        r = np.asarray(rx_axis, float) / np.linalg.norm(rx_axis)
        # a unit field of a dipole at distance d is w mu0/(4 pi d); isotropic antennas receive lam/(4 pi d)
        return E @ r / (-1j * k * SPEED_OF_LIGHT * MU0 / (4 * np.pi)) * (SPEED_OF_LIGHT / fc) / (4 * np.pi)

    # ---- ray tracer --------------------------------------------------------------
    def material(self, name: str | None = None, register: bool = True):
        """This ground as a material of a scene: every reflected ray uses the
        coefficients of the whole stack for its angle."""
        from ..materials import EPS0, Material, get_material, register_material
        name = name or self.name
        top = self.layers[0][0]
        if isinstance(top, (str, Material)):
            base = get_material(top)
        else:
            e = complex(top(1e9) if callable(top) else top)
            base = Material(name, e.real, 0.0, max(-e.imag, 0.0) * 2 * np.pi * 1e9 * EPS0, 1.0)
        m = dataclasses.replace(base, name=name, surface=GroundSurface(self), source=base.source or "layered ground")
        return register_material(m) or m if register else m


class GroundSurface:
    """What layered ground does to rays (used by the ray tracer)."""

    orders = False
    always = True                                                     # also with wall_model="half-space"

    class _Cell:
        period, thickness = (None, None), 0.0

    cell = _Cell()

    def __init__(self, ground: LayeredGround):
        self.ground = ground

    def frame(self, normal):
        z = np.atleast_2d(normal)
        up = np.where(np.abs(z[:, 2:]) > 0.9, [[0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0]])
        up = up - np.sum(up * z, 1, keepdims=True) * z
        up = up / np.linalg.norm(up, axis=1, keepdims=True)
        return np.stack([np.cross(up, z), up, z], 1)

    def apply(self, M, ki, normal, fc, side="reflected", order=(0, 0), along=None):
        """Field vectors ``M (S, 3, C)`` of waves along ``ki (S, 3)`` after the ground."""
        if side != "reflected":
            return np.zeros_like(M), ki
        n = np.where(np.sum(ki * normal, 1, keepdims=True) > 0, -normal, normal)
        c = np.clip(-np.sum(ki * n, 1), 1e-9, 1.0)
        te, tm = self.ground.reflection(fc, np.degrees(np.arcsin(c)))
        kr = ki + 2 * c[:, None] * n
        s = np.cross(ki, n)
        flat = np.linalg.norm(s, axis=1) < 1e-9
        if flat.any():
            s[flat] = np.cross(np.where(np.abs(n[flat, :1]) > 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]]), n[flat])
        s = s / np.linalg.norm(s, axis=1, keepdims=True)
        pi, pr = np.cross(s, ki), np.cross(s, kr)
        return (te[:, None, None] * s[:, :, None] * np.einsum("si,sic->sc", s, M)[:, None]
                + tm[:, None, None] * pr[:, :, None] * np.einsum("si,sic->sc", pi, M)[:, None]), kr
