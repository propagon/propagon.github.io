"""Round pillars: waves that creep around a smooth surface.

A wave that grazes a round pillar, a mast, a tank or a person does not stop at
the horizon of the surface. It creeps along it, loses energy all the way
round, and leaves again as a ray. A ray tracer that models the pillar as a
polygon replaces this by the diffraction of corners that are not there. Here
the pillar is smooth:

>>> scene.add_pillar("mast", center=(12, 3), radius=0.4, height=20)            # metal by default
>>> rt.trace(tx, rx, fc)                                                       # with the paths around it

The fields are those of the uniform geometrical theory of diffraction for
smooth convex surfaces (Pathak, Burnside and Marhefka, "A uniform GTD analysis
of the diffraction of electromagnetic waves by a smooth convex surface", IEEE
Trans. Antennas Propag. 28(5), 1980). They are continuous through the shadow
boundary, where a plain ray model jumps from everything to nothing:

* a receiver in the light gets the direct wave and the one reflected by the
  round surface;
* a receiver in the shadow gets one creeping wave from each side.

The Fock-type integrals behind them are evaluated for any surface impedance
(:func:`fock_integral`), so concrete pillars and people work as well as metal
ones. :func:`cylinder_field` is the exact series for a circular cylinder, used
to check them.

Valid when the radius is larger than about half a wavelength and the antennas
are more than a wavelength away from the surface. For a slanted ray on a
pillar that is not metal the small exchange between the polarizations is left
out.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry import SPEED_OF_LIGHT, phi_hat, theta_hat

__all__ = ["Pillar", "fock_integral", "fock_field", "pillar_field", "cylinder_field", "around_pillars", "KIND_CREEPING"]

KIND_CREEPING = 9            # Paths.kind of a path that creeps around a pillar


# --------------------------------------------------------------------------- #
# Airy functions and Fock-type integrals
# --------------------------------------------------------------------------- #

def _airy(z):
    """``Ai`` and its derivative for complex ``z`` with ``|arg z| <= 2 pi / 3`` (or small)."""
    z = np.asarray(z, complex)
    out, der = np.empty(z.shape, complex), np.empty(z.shape, complex)
    size = np.abs(z)
    small = size < 5.0
    x = z[small]
    if x.size:                                                   # Maclaurin series, until the terms no longer matter
        x2, r3, n, term = x * x, float(size[small].max()) ** 3, 0, 1.0
        x3 = x2 * x
        f, g = np.ones_like(x), x.copy()
        fs, gs, fd, gd = f.copy(), g.copy(), np.zeros_like(x), np.ones_like(x)
        while term > 1e-17 or n < 3:
            n += 1
            term *= r3 / ((3 * n - 1) * (3 * n))
            fd += f * x2 / (3 * n - 1)
            gd += g * x2 / (3 * n)
            f = f * x3 / ((3 * n - 1) * (3 * n))
            g = g * x3 / ((3 * n) * (3 * n + 1))
            fs += f
            gs += g
        c1, c2 = 0.355028053887817239, 0.258819403792806798      # Ai(0), -Ai'(0)
        out[small], der[small] = c1 * fs - c2 * gs, c1 * fd - c2 * gd
    x = z[~small]
    if x.size:                                                   # asymptotic series
        root = np.sqrt(x)
        s, fourth = 2 / 3 * x * root, np.sqrt(root)
        u, a, b, p, q = 1.0, np.ones_like(x), np.ones_like(x), -1 / s, np.ones_like(x)
        for k in range(1, 14):
            u = u * (6 * k - 5) * (6 * k - 3) * (6 * k - 1) / (216 * k * (2 * k - 1))
            q = q * p
            a += u * q
            b -= u * (6 * k + 1) / (6 * k - 1) * q
        e = np.exp(-s) / (2 * np.sqrt(np.pi))
        out[~small], der[~small] = e / fourth * a, -e * fourth * b
    return out, der


def _miller(t):
    """``W1, W1', W2, W2'``: the Airy functions of outgoing waves, ``W1 - W2 = 2 j sqrt(pi) Ai``."""
    r = np.exp(2j * np.pi / 3)
    c = 2 * np.sqrt(np.pi) * np.exp(1j * np.pi / 6)
    a, da = _airy(t * r)
    b, db = _airy(t * np.conj(r))
    return c * a, c * r * da, np.conj(c) * b, np.conj(c * r) * db


_NODES = {}


def _nodes():
    """Quadrature points of both halves of the contour with their Airy functions."""
    if "right" not in _NODES:
        x, w = np.polynomial.legendre.leggauss(24)
        ends = np.array([0, 1, 2.5, 4.5, 7, 10, 14, 19.0])
        s = np.concatenate([(a + b) / 2 + (b - a) / 2 * x for a, b in zip(ends[:-1], ends[1:])])
        ws = np.concatenate([(b - a) / 2 * w for a, b in zip(ends[:-1], ends[1:])])
        m = s < 7
        turn = np.exp(1j * np.pi / 6)                            # the lower half leaves the real axis: it decays there
        ai, dai = _airy(s[m])
        left = _miller(-s * turn)
        _NODES["right"] = (s[m], ws[m], np.sqrt(np.pi) * ai, np.sqrt(np.pi) * dai) + _miller(s[m])[2:]
        _NODES["left"] = (-s * turn, ws * turn, left[0] / 2j, left[1] / 2j) + left[2:]
    return _NODES["right"], _NODES["left"]


def fock_integral(xi, q=0.0):
    """Regular part of the generalised Fock integral, ``p* exp(-j pi/4)``:

    ``exp(-j pi/4) / sqrt(pi) int Q V / Q W2 exp(-j xi t) dt + exp(-j pi/4) / (2 sqrt(pi) xi)``
    with ``Q = d/dt - q``. ``xi``: Fock parameter, positive in the shadow and
    negative in the light. ``q``: 0 for a metal surface with the magnetic
    field along the cylinder (hard), ``np.inf`` with the electric field along it
    (soft), ``-j m Lambda`` for an impedance surface."""
    xi, q = np.broadcast_arrays(np.asarray(xi, float), np.asarray(q, complex))
    out = np.zeros(xi.shape, complex)
    hard = np.isfinite(q)
    c = np.where(hard, 1.0, 0.0)[..., None]                      # Q = c d/dt - d
    d = np.where(hard, np.where(hard, q, 0), -1.0)[..., None]
    for t, w, v, dv, w2, d2 in _nodes():
        out = out + np.sum((c * dv - d * v) / (c * d2 - d * w2) * np.exp(-1j * xi[..., None] * t) * w, -1)
    return out * np.exp(-0.25j * np.pi) / np.sqrt(np.pi)


def _field_nodes():
    """Quadrature points of both halves of the contour of :func:`fock_field`: between the poles and the real axis, and below it."""
    if "field" not in _NODES:
        x, w = np.polynomial.legendre.leggauss(16)
        ends = np.array([0, 1, 2.5, 4.5, 7, 10, 14, 20.0])
        s = np.concatenate([(p + r) / 2 + (r - p) / 2 * x for p, r in zip(ends[:-1], ends[1:])])
        ws = np.concatenate([(r - p) / 2 * w for p, r in zip(ends[:-1], ends[1:])])
        turn, out = np.exp(1j * np.pi / 6), []
        for t, wt, left in ((s / turn, ws / turn, False), (-s * turn, ws * turn, True)):
            w1, d1, w2, d2 = _miller(t)
            v, dv = (w1 / 2j, d1 / 2j) if left else tuple(np.sqrt(np.pi) * f for f in _airy(t))
            out.append((t, wt, left, v, dv, w2, d2))
        _NODES["field"] = out
    return _NODES["field"]


def fock_field(xi, a, b, q=0.0, order=0.0, m=np.inf, slopes: bool = False):
    """Field near a smooth convex surface for any heights of the source and the observer above it (Fock's attenuation function),
    relative to the free field and to the phase of the way over the surface: along the tangents and the arc between them.

    ``xi (N,)``: Fock parameter of the arc, negative in the light. ``a, b (N,)``: ``m l / rho`` with the length ``l`` of the
    tangent from the source and from the observer, ``np.inf`` far away (then ``b`` or ``a`` alone counts). ``q``: as in
    :func:`fock_integral`. Needs ``xi + a + b > 0``.

    The theory is the limit of large bodies. ``order`` and ``m = (k rho / 2)^(1/3)`` bring in the next term: waves go
    around the body with the wavenumber ``k (1 + t / (2 m^2))`` instead of ``k``, and the field has ``order`` factors of it: 1 for
    every end close to the surface whose electric field is along the normal, and 1/2 for the way that waves spread sideways.

    ``slopes``: also ``(3, N)``, how fast the logarithm of the field at the points themselves changes with ``a``, with ``b`` and with
    ``X = xi + a + b``, each with the other two fixed and without the spreading ``1 / sqrt(X)``."""
    xi, a, b, q, order, m = np.broadcast_arrays(*(np.atleast_1d(x) for x in (xi, a, b, np.asarray(q, complex), order, m)))
    lo, hi = np.minimum(a, b).astype(float), np.maximum(a, b).astype(float)
    far, X = np.isinf(hi), xi + lo + np.where(np.isinf(hi), 0, hi)
    heights, pos = np.unique(np.r_[lo, hi[~far]], return_inverse=True)
    pos = pos.reshape(-1)
    il, ih = pos[:len(lo)], np.zeros(len(lo), int)
    ih[~far] = pos[len(lo):]
    skins, iq = np.unique(q, return_inverse=True)
    iq = iq.reshape(-1)
    hard = np.isfinite(skins)
    c, d = np.where(hard, 1.0, 0.0)[:, None], np.where(hard, np.where(hard, skins, 0), -1.0)[:, None]          # Q = c d/dt - d
    small = np.isfinite(m) & (order != 0)
    out, more = np.zeros(len(xi), complex), np.zeros((3, len(xi)), complex)
    for t, w, left, v, dv, w2, d2 in _field_nodes():
        R = (c * dv - d * v) / (c * d2 - d * w2)
        z = t - heights[:, None] ** 2
        f1, df1, f2, df2 = _miller(z)
        f, df = f1 / 2j, df1 / 2j
        if not left:
            near = z.real > 0
            ai, dai = _airy(np.where(near, z, 1.0))
            f, df = (np.where(near, np.sqrt(np.pi) * g, h) for g, h in ((ai, (f1 - f2) / 2j), (dai, (df1 - df2) / 2j)))
        wave = np.exp(-1j * X[:, None] * t)
        if small.any():
            wave[small] *= (1 + t / (2 * m[small][:, None] ** 2)) ** order[small][:, None]
        low, high = f[il] - R[iq] * f2[il], np.where(far[:, None], 1, f2[ih])
        out += (wave * low * high) @ w
        if slopes:
            more[0] += (wave * (df[il] - R[iq] * df2[il]) * high) @ w * -2 * lo
            more[1] += np.where(far, 0, (wave * low * df2[ih]) @ w * -2 * np.where(far, 0, hi))
            more[2] += (wave * low * high * -1j * t) @ w
    turn = np.where(far, 1, np.sqrt(np.maximum(X, 1e-9)) * np.exp(0.25j * np.pi))
    V = out * turn / np.sqrt(np.pi) * np.exp(2j / 3 * (lo ** 3 + np.where(far, 0, hi) ** 3))
    if not slopes:
        return V
    rate = more / np.where(out == 0, 1, out)
    rate[0], rate[1] = rate[0] + 2j * lo ** 2, rate[1] + 2j * np.where(far, 0, hi) ** 2
    return V, np.where(a <= b, rate, rate[[1, 0, 2]])


# --------------------------------------------------------------------------- #
# the pillar
# --------------------------------------------------------------------------- #

@dataclass
class Pillar:
    """Upright pillar with a circular or elliptic section.

    ``center (2,)`` of its axis; ``radius`` in metres, or the two half axes ``(a, b)``;
    ``height`` above ``base``; ``material``: a name or
    :class:`~propagon.materials.Material`; ``heading`` (degrees) of the first
    half axis; ``velocity`` (m/s) of a moving one."""

    center: np.ndarray
    radius: float | tuple = 0.3
    height: float = 3.0
    base: float = 0.0
    material: object = "itu-metal"
    heading: float = 0.0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    name: str = "pillar"

    def __post_init__(self):
        from ..materials import get_material
        self.center = np.asarray(self.center, float).reshape(-1)[:2].copy()
        self.velocity = np.asarray(self.velocity, float) * np.ones(3)
        self.axes = np.broadcast_to(np.asarray(self.radius, float), (2,)).copy()
        if np.any(self.axes <= 0):
            raise ValueError("the radius must be positive")
        self.material = get_material(self.material) if isinstance(self.material, str) else self.material
        # arc length and Fock parameter along the rim (over the eccentric angle)
        t = np.linspace(0, 2 * np.pi, 1441)
        a, b = self.axes
        g = np.hypot(a * np.sin(t), b * np.cos(t))
        rho = g ** 3 / (a * b)
        cum = lambda f: np.r_[0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(t))]       # noqa: E731
        self._t, self._arc, self._xi = t, cum(g), cum(g * rho ** (-2 / 3))

    @property
    def is_metal(self) -> bool:
        return "metal" in getattr(self.material, "name", "")

    def local(self, p):
        """Horizontal coordinates ``(..., 2)`` in the frame of the half axes."""
        h = np.radians(self.heading)
        d = np.asarray(p, float)[..., :2] - self.center
        return np.stack([d[..., 0] * np.cos(h) + d[..., 1] * np.sin(h), -d[..., 0] * np.sin(h) + d[..., 1] * np.cos(h)], -1)

    def point(self, t):
        """Point of the rim at the eccentric angle ``t``, in scene coordinates ``(..., 2)``."""
        h = np.radians(self.heading)
        x, y = self.axes[0] * np.cos(t), self.axes[1] * np.sin(t)
        return self.center + np.stack([x * np.cos(h) - y * np.sin(h), x * np.sin(h) + y * np.cos(h)], -1)

    def curvature_radius(self, t):
        a, b = self.axes
        return np.hypot(a * np.sin(t), b * np.cos(t)) ** 3 / (a * b)

    def inside(self, p):
        """Whether horizontal positions are inside the section."""
        return np.sum((self.local(p) / self.axes) ** 2, -1) < 1

    # -------------------------------------------------- in a scene
    @property
    def moving(self) -> bool:
        return bool(np.any(self.velocity != 0))

    def step(self, dt: float):
        """Move along the velocity for ``dt`` seconds."""
        self.center = self.center + self.velocity[:2] * dt

    def point_velocity(self, points) -> np.ndarray:
        return np.broadcast_to(self.velocity, np.atleast_2d(points).shape)

    def holds(self, points):
        """Which points ``(N, 3)`` lie on the round surface."""
        p = np.atleast_2d(np.asarray(points, float))
        r = np.sqrt(np.sum((self.local(p) / self.axes) ** 2, -1))
        return (np.abs(r - 1) * self.axes.min() < 1e-4) & (p[:, 2] > self.base - 1e-6) & (p[:, 2] < self.base + self.height + 1e-6)

    def reaches(self, z, ground=None):
        """Whether the pillar, or with ``ground`` its image too, has the height ``z``."""
        z = z if ground is None else ground + np.abs(z - ground)
        return (z > self.base) & (z < self.base + self.height)

    def crosses(self, a, b):
        """Which straight segments ``a -> b (S, 3)`` pass through the pillar."""
        a, b = np.broadcast_arrays(np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float)))
        u, w = self.local(a) / self.axes, (self.local(b) - self.local(a)) / self.axes
        A, B, C = np.sum(w * w, 1), np.sum(u * w, 1), np.sum(u * u, 1) - 1
        disc = B ** 2 - A * C
        up = np.maximum(A, 1e-300)
        r = np.sqrt(np.maximum(disc, 0))
        t0, t1 = np.where(A > 1e-18, (-B - r) / up, 0), np.where(A > 1e-18, (-B + r) / up, 1)        # inside the section
        hit = (disc > 1e-12 * np.maximum(A, 1e-18)) | ((A <= 1e-18) & (C < 0))
        dz = b[:, 2] - a[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            z0, z1 = (self.base - a[:, 2]) / dz, (self.base + self.height - a[:, 2]) / dz
        level = np.abs(dz) < 1e-12
        between = (a[:, 2] > self.base) & (a[:, 2] < self.base + self.height)
        s0, s1 = np.where(level, np.where(between, 0, 2), np.minimum(z0, z1)), np.where(level, np.where(between, 1, -1), np.maximum(z0, z1))
        return hit & (np.minimum(np.minimum(t1, s1), 1) > np.maximum(np.maximum(t0, s0), 0) + 1e-12)

    def piece(self) -> dict:
        """The body of the pillar for :class:`propagon.pieces.Pieces`."""
        from ..pieces import piece
        h = np.radians(self.heading)
        e = np.array([[np.cos(h), np.sin(h), 0], [-np.sin(h), np.cos(h), 0]]) / self.axes[:, None]
        c = np.r_[self.center, self.base + self.height / 2]
        return piece(c, e.T @ e, 1.0, [(0, 0, 1, self.base + self.height), (0, 0, -1, -self.base)],
                     (c, float(np.hypot(self.axes.max(), self.height / 2))))

    def _along(self, table, t0, t1):
        """Difference of a cumulated table from ``t0`` to ``t1 >= t0``."""
        f = lambda t: np.interp(np.mod(t, 2 * np.pi), self._t, table) + np.floor(t / (2 * np.pi)) * table[-1]      # noqa: E731
        return f(t1) - f(t0)

    def impedance(self, fc, cos_i=0.0):
        """``Lambda`` of the surface (soft, hard) for the incidence cosine ``cos_i``:
        ``du/dn = j k Lambda u``."""
        c = np.asarray(cos_i, float)
        if self.is_metal:
            return np.full(c.shape, np.inf + 0j), np.zeros(c.shape, complex)
        eps = complex(self.material.permittivity(fc, warn=False))
        root = np.sqrt(eps - 1 + c ** 2)
        return root, root / eps


def _q(m, Lambda):
    """Impedance parameter of the Fock integrals; ``np.inf`` where the field vanishes on the surface."""
    zero = ~np.isfinite(Lambda)
    return np.where(zero, np.inf, -1j * m * np.where(zero, 0, Lambda))


def pillar_field(pillar: Pillar, source, observer, fc: float, ground: float | None = None):
    """Waves around one pillar between points ``source``, ``observer (S, 3)``.
    ``ground``: height of a ground plane when ``source`` is the image below it
    of the real one; the pillar then has an image too.

    A list of dicts, one for the reflected wave and one for each side: ``ok
    (S,)``, ``f (S, 2)`` the soft (electric field vertical) and hard factor, so
    that the field is that of the free path ``exp(-j k R) / R`` with ``R`` replaced by the
    path length and multiplied by ``f``; ``length``, ``points (S, 2, 3)``,
    ``out`` and ``into (S, 3)`` the directions at the source and at the observer,
    ``side`` 0 for the reflection and +1 or -1 for the creeping waves
    (anticlockwise, clockwise). Also ``lit (S,)``: whether the direct wave arrives."""
    from ..raytrace import transition_function
    S, P = np.atleast_2d(np.asarray(source, float)), np.atleast_2d(np.asarray(observer, float))
    S, P = np.broadcast_arrays(S, P)
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    s, p = pillar.local(S) / pillar.axes, pillar.local(P) / pillar.axes            # the ellipse becomes a circle
    rs, rp = np.linalg.norm(s, axis=1), np.linalg.norm(p, axis=1)
    ok = (rs > 1 + 1e-9) & (rp > 1 + 1e-9)
    fs, fp = np.arctan2(s[:, 1], s[:, 0]), np.arctan2(p[:, 1], p[:, 0])
    gs, gp = np.arccos(np.clip(1 / np.maximum(rs, 1e-12), -1, 1)), np.arccos(np.clip(1 / np.maximum(rp, 1e-12), -1, 1))
    turn = np.mod(fp - fs, 2 * np.pi)
    around = {1: turn - gs - gp, -1: 2 * np.pi - turn - gs - gp}                  # eccentric angle spent on the surface
    lit = ok & ((around[1] <= 0) | (around[-1] <= 0))
    pre = np.exp(-0.25j * np.pi) / (2 * np.sqrt(np.pi))
    near = np.where(turn <= np.pi, turn, turn - 2 * np.pi)                        # the part of the rim that both ends see
    seen = np.maximum(fs - gs, fs + near - gp), np.minimum(fs + gs, fs + near + gp)
    out = [_reflected(pillar, S, P, k, fc, lit, seen, pre, ground)]
    for side, dt in around.items():
        go = ok & (dt > 0)
        t1 = fs + side * gs
        t2 = t1 + side * np.maximum(dt, 0)
        lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
        q1, q2 = pillar.point(t1), pillar.point(t2)
        l1, l2 = np.linalg.norm(q1 - S[:, :2], axis=1), np.linalg.norm(P[:, :2] - q2, axis=1)
        arc = pillar._along(pillar._arc, lo, hi)
        flat = l1 + arc + l2
        dz = P[:, 2] - S[:, 2]
        L = np.hypot(flat, dz)
        sina = flat / L                                                          # k sin a: the horizontal wavenumber
        kt = k * sina
        z1, z2 = S[:, 2] + dz * l1 / flat, S[:, 2] + dz * (l1 + arc) / flat
        for z in (z1, z2):
            go = go & pillar.reaches(z, ground)
        r1, r2 = pillar.curvature_radius(t1), pillar.curvature_radius(t2)
        m1, m2 = np.cbrt(kt * r1 / 2), np.cbrt(kt * r2 / 2)
        xi = np.maximum(np.cbrt(kt / 2) * pillar._along(pillar._xi, lo, hi), 1e-6)
        X = kt * l1 * l2 / (l1 + l2) * xi ** 2 / (2 * m1 * m2)
        F = transition_function(X)
        f = []
        for Lam in pillar.impedance(fc):
            q = _q(np.sqrt(m1 * m2) / sina, Lam)
            D = -np.sqrt(m1 * m2 * 2 / kt) * (fock_integral(xi, q) - pre * F / xi)
            f.append(D * np.sqrt(sina / (l1 * l2 * L)) * L)
        up = np.stack([flat, flat, dz], -1) / L[:, None]                         # slope of the whole path
        e1, e2 = (q1 - S[:, :2]) / l1[:, None], (P[:, :2] - q2) / l2[:, None]
        out.append(dict(ok=go, side=side, f=np.stack(f, 1), length=L, points=np.stack([np.c_[q1, z1], np.c_[q2, z2]], 1),
                        out=np.c_[e1, e1[:, :1] * 0 + 1] * np.c_[up[:, :1], up[:, :1], up[:, 2:]],
                        into=np.c_[e2, e2[:, :1] * 0 + 1] * np.c_[up[:, :1], up[:, :1], up[:, 2:]], arc=arc, xi=xi))
    return out, lit


def _reflected(pillar, S, P, k, fc, lit, seen, pre, ground):
    """The wave reflected by the round surface, exact in form up to grazing
    incidence. Its point makes the path shortest on the rim that both ends see."""
    from ..raytrace import transition_function
    n, a = len(S), pillar.axes
    s, p = pillar.local(S), pillar.local(P)

    lo, hi = np.where(lit, seen[0], 0), np.where(lit, seen[1], 0)
    t = 0.5 * (lo + hi)
    for _ in range(60):                                                          # Newton steps, halving where they leave the rim
        c, d = np.cos(t), np.sin(t)
        r, along = np.stack([a[0] * c, a[1] * d], -1), np.stack([-a[0] * d, a[1] * c], -1)
        slope, bend = np.zeros(n), np.zeros(n)
        for end in (s, p):
            v = r - end
            far = np.maximum(np.sqrt(np.sum(v * v, 1)), 1e-12)
            up = np.sum(along * v, 1) / far
            slope += up
            bend += (np.sum(along * along, 1) - up ** 2 - np.sum(r * v, 1)) / far
        lo, hi = np.where(slope < 0, t, lo), np.where(slope > 0, t, hi)
        step = t - slope / np.where(bend > 0, bend, np.inf)
        new = np.where((bend > 0) & (step >= lo) & (step <= hi), step, 0.5 * (lo + hi))
        done = np.all(np.abs(new - t) < 1e-13)
        t = new
        if done:
            break
    q = pillar.point(t)
    l1, l2 = np.linalg.norm(q - S[:, :2], axis=1), np.linalg.norm(P[:, :2] - q, axis=1)
    e1, e2 = (q - S[:, :2]) / np.maximum(l1, 1e-12)[:, None], (P[:, :2] - q) / np.maximum(l2, 1e-12)[:, None]
    h = np.radians(pillar.heading)
    nx, ny = np.cos(t) / a[0], np.sin(t) / a[1]
    nn = np.stack([nx * np.cos(h) - ny * np.sin(h), nx * np.sin(h) + ny * np.cos(h)], -1) / np.hypot(nx, ny)[:, None]
    cos_h = np.clip(-np.sum(e1 * nn, 1), 1e-7, 1)                                # horizontal incidence angle
    dz = P[:, 2] - S[:, 2]
    flat = np.maximum(l1 + l2, 1e-12)
    L = np.hypot(flat, dz)
    sina = flat / L
    kt = k * sina
    z = S[:, 2] + dz * l1 / flat
    ok = lit & pillar.reaches(z, ground)
    rho = pillar.curvature_radius(t)
    m = np.cbrt(kt * rho / 2)
    xi = -2 * m * cos_h
    X = 2 * kt * l1 * l2 / flat * cos_h ** 2
    F = transition_function(X)
    caustic = 1 / (1 / np.maximum(l1, 1e-12) + 2 / (rho * cos_h))
    spread = np.sqrt(caustic / (caustic + l2) / np.maximum(l1, 1e-12)) * np.sqrt(sina / L) * L
    deep = xi < -7
    f = []
    for j, Lam in enumerate(pillar.impedance(fc, cos_h * sina)):
        go = np.where(np.isfinite(Lam), (cos_h * sina - np.where(np.isfinite(Lam), Lam, 0)) / (cos_h * sina + np.where(np.isfinite(Lam), Lam, 1)), -1.0)
        x = np.maximum(xi, -7.5)
        # q for the horizontal wave: du/dn = j k Lambda u = j kt (Lambda / sin a) u
        R = -np.sqrt(-4 / x + 0j) * np.exp(-1j * x ** 3 / 12) * (fock_integral(x, _q(m / sina, Lam)) - pre * F / x)
        f.append(np.where(deep, go, R) * spread)
    c = np.stack([flat, flat, dz], -1) / L[:, None]
    q3 = np.c_[q, z]
    return dict(ok=ok, side=0, f=np.stack(f, 1), length=L, points=np.stack([q3, q3], 1), out=np.c_[e1, np.ones(n)] * c,
                into=np.c_[e2, np.ones(n)] * c, arc=np.zeros(n), xi=xi, normal=nn)


# --------------------------------------------------------------------------- #
# in the ray tracer
# --------------------------------------------------------------------------- #

def around_pillars(rt, tx, rx, fc, recs):
    """The path records of :class:`~propagon.raytrace.RayTracer` with the round pillars of its scene.

    Every pillar adds the wave it reflects and the waves that creep around it between
    the transmitter and each receiver. Traced paths that a pillar blocks go around it on both
    sides: the wave before and after it is taken as that of the unfolded, straight path, so
    its other reflection points stay where they were."""
    from ..pieces import Pieces
    pillars = list(rt.scene.pillars.values())
    bodies, past = Pieces([p.piece() for p in pillars]), []
    for i, p in enumerate(pillars):
        recs = [q for r in recs for q in _bend(p, tx, rx, r, fc)]
        past += _direct(rt, i, p, bodies, tx, rx, fc)
        if rt.use_ground and rt.use_reflection:
            past += _direct(rt, i, p, bodies, tx, rx, fc, bounce=True)
    return recs + past


def _direct(rt, number, pillar, bodies, tx, rx, fc, bounce=False):
    """Waves from the transmitter past one pillar to the receivers, also (``bounce``)
    with a reflection on the ground on the way. They end at all other ``bodies``."""
    from ..raytrace import GROUND
    zg = rt.scene.ground_z
    above = rx[:, 2] >= zg - 1e-6
    src = tx if not bounce else np.array([tx[0], tx[1], 2 * zg - tx[2]])
    parts, _ = pillar_field(pillar, src[None], rx, fc, zg if bounce else None)
    out = []
    up = np.array([1.0, 1.0, -1.0])

    def free(a, b):
        L = np.linalg.norm(b - a, axis=1)
        which, t0, t1 = bodies.hits(a, (b - a) / np.maximum(L, 1e-12)[:, None], L)
        return ~rt._blocked(a, b) & ~((t1 > t0) & (which != number)).any(1)
    for w in parts:
        i = np.nonzero(w["ok"] & above & (np.abs(w["f"]).max(1) > 1e-6))[0]
        if not len(i):
            continue
        a, b, L = np.repeat(tx[None], len(i), 0), rx[i], w["length"][i]
        q1, q2 = w["points"][i, 0].copy(), w["points"][i, 1].copy()
        dod, into, f = w["out"][i], w["into"][i], w["f"][i]
        code = 1 if w["side"] == 0 else 2
        pts, inter = [q1] if code == 1 else [q1, q2], [code] * (1 if code == 1 else 2)
        if bounce:
            # the image lies below the plane: mirror what comes before the bounce
            dod = dod * up
            first, last = q1[:, 2] > zg, q2[:, 2] < zg                          # bounce before the pillar, after it
            g = np.empty_like(q1)
            for on, p, q in ((first, np.repeat(src[None], len(i), 0), q1), (~first & last, q2, b), (~first & ~last, q1, q2)):
                t = (zg - p[on, 2]) / (q[on, 2] - p[on, 2])
                g[on] = p[on] + t[:, None] * (q[on] - p[on])
            q1[:, 2], q2[:, 2] = zg + np.abs(q1[:, 2] - zg), zg + np.abs(q2[:, 2] - zg)
            kr = np.where(first[:, None], w["out"][i], into)                    # direction after the bounce
            ki = kr * up
            th, ph = np.arccos(np.clip(ki[:, 2], -1, 1)), np.arctan2(ki[:, 1], ki[:, 0])
            R = rt._reflect_at(np.stack([theta_hat(th, ph), phi_hat(ph)], -1).astype(complex), ki, kr, np.full(len(i), GROUND), fc)
            f = f * np.stack([np.sum(theta_hat(np.pi - th, ph) * R[:, :, 0], 1), np.sum(phi_hat(ph) * R[:, :, 1], 1)], 1)
            clear = np.where(first, free(a, g) & free(g, q1), free(a, q1)) & np.where(last & ~first, free(q2, g) & free(g, b), free(q2, b))
            # points in their order along the path
            m = 2 if code == 1 else 3
            P, K = np.empty((len(i), m, 3)), np.full((len(i), m), code)
            slot = np.where(first, 0, np.where(last, m - 1, 1))
            for s_ in range(m):
                here = slot == s_
                P[here, s_], K[here, s_] = g[here], 1
                rest = [x for x in range(m) if x != s_]
                for x, q in zip(rest, pts):
                    P[here, x] = q[here]
            faces = np.where(np.arange(m)[None] == slot[:, None], GROUND, -1)
        else:
            clear = free(a, q1) & free(q2, b)
            P, K = np.stack(pts, 1), np.tile(inter, (len(i), 1))
            faces = np.full(K.shape, -1)
        if not clear.any():
            continue
        A = f[:, :, None] * np.array([[1.0, 0], [0, -1.0]]) * (SPEED_OF_LIGHT / fc / (4 * np.pi * L))[:, None, None]
        rec = dict(rx=i, a=A.astype(complex), delay=L / SPEED_OF_LIGHT, dod=dod, doa=-into,
                   kind=np.full(len(i), 1 if code == 1 else KIND_CREEPING), order=np.full(len(i), K.shape[1]), points=P, faces=faces,
                   inter=K, ntrans=np.zeros(len(i), int))
        out.append({key: v[clear] for key, v in rec.items()})
    return out


def _bend(pillar, tx, rx, r, fc):
    """One record of paths without those that the pillar blocks, and new ones around it."""
    from ..raytrace import GROUND
    if r is None or not len(r["rx"]):
        return []
    n, m = len(r["rx"]), r["points"].shape[1]
    order = np.asarray(r["order"], int)
    kinds = np.asarray(r["kind"])
    inter = r.get("inter")
    if inter is None:
        code = {2: 2, 4: 3}.get(int(kinds[0]), 1)
        inter = np.full((n, m), code)
    V = np.concatenate([np.repeat(tx[None, None], n, 0), r["points"], np.full((n, 1, 3), np.nan)], 1)
    V[np.arange(n), order + 1] = rx[r["rx"]]
    d = V[:, 1:] - V[:, :-1]
    length = np.linalg.norm(d, axis=2)
    blocked = np.zeros(n, bool)
    out = []
    for j in range(m + 1):
        i = np.nonzero(order >= j)[0]
        if not len(i):
            continue
        hit = pillar.crosses(V[i, j], V[i, j + 1])
        first = hit & ~blocked[i]
        blocked[i] |= hit
        i = i[first]
        i = i[(order[i] > 1) | ((order[i] == 1) & (r["faces"][i, 0] != GROUND))] if m else i[:0]
        if not len(i):                                                           # the direct path and its ground bounce: see _direct
            continue
        # unfold the mirror reflections before and after this segment
        before, after = np.zeros(len(i)), np.zeros(len(i))
        go = np.ones(len(i), bool)
        for q in range(j, 0, -1):
            go = go & (inter[i, q - 1] == 1)
            before += np.where(go, length[i, q - 1], 0)
        go = np.ones(len(i), bool)
        for q in range(j, m):
            go = go & (order[i] > q) & (inter[i, q] == 1)
            after += np.where(go, np.nan_to_num(length[i, q + 1]), 0)
        u = d[i, j] / length[i, j][:, None]
        s, o = V[i, j] - before[:, None] * u, V[i, j + 1] + after[:, None] * u
        free = np.linalg.norm(o - s, axis=1)
        parts, _ = pillar_field(pillar, s, o, fc)
        for w in parts[1:]:
            q1, q2 = w["points"][:, 0], w["points"][:, 1]
            t1, t2 = np.sum((q1 - V[i, j]) * u, 1), np.sum((q2 - V[i, j]) * u, 1)
            ok = w["ok"] & (t1 > 0) & (t2 < length[i, j]) & (np.abs(w["f"]).max(1) > 1e-6)
            g = np.nonzero(ok)[0]
            if not len(g):
                continue
            e = i[g]
            f = w["f"][g] * (free[g] / w["length"][g])[:, None]
            last, start = order[e] == j, j == 0
            a = np.where((last | (not start))[:, None, None], r["a"][e] * f[:, :, None], r["a"][e] * f[:, None])
            new = {key: np.asarray(val)[e] for key, val in r.items() if key not in ("points", "faces", "inter", "cross", "tiles")}
            new.update(a=a, delay=r["delay"][e] + (w["length"][g] - free[g]) / SPEED_OF_LIGHT, kind=np.full(len(e), KIND_CREEPING),
                       order=order[e] + 2, dod=w["out"][g] if start else r["dod"][e],
                       doa=np.where(last[:, None], -w["into"][g], r["doa"][e]),
                       points=np.concatenate([r["points"][e, :j], q1[g, None], q2[g, None], r["points"][e, j:]], 1),
                       faces=np.concatenate([r["faces"][e, :j], np.full((len(e), 2), -1), r["faces"][e, j:]], 1),
                       inter=np.concatenate([inter[e, :j], np.full((len(e), 2), 2), inter[e, j:]], 1),
                       ntrans=np.asarray(r.get("ntrans", np.zeros(n, int)))[e])
            out.append(new)
    keep = ~blocked
    if keep.all():
        return [r] + out
    if keep.any():
        out.insert(0, {key: np.asarray(val)[keep] for key, val in r.items()})
    return out


# --------------------------------------------------------------------------- #
# exact circular cylinder
# --------------------------------------------------------------------------- #

def cylinder_field(radius: float, source, observer, wavelength: float, pol: str = "soft", eps_r=None) -> np.ndarray:
    """Exact field of a line source next to a circular cylinder on the z axis,
    relative to the free field at the observer.

    ``source (2,)``, ``observer (N, 2)`` in metres; ``pol``: ``"soft"``
    (electric field along the cylinder) or ``"hard"`` (magnetic field along it);
    ``eps_r``: complex relative permittivity (``None``: metal). Needs SciPy."""
    from scipy.special import h2vp, hankel2, jv, jvp, jve
    k = 2 * np.pi / wavelength
    s, o = np.asarray(source, float), np.atleast_2d(np.asarray(observer, float))
    x, rs, ro = k * radius, np.linalg.norm(s), np.linalg.norm(o, axis=1)
    phi = np.arctan2(o[:, 1], o[:, 0]) - np.arctan2(s[1], s[0])
    n = np.arange(int(np.ceil(x + 9 * np.cbrt(x) + 12)))
    J, H = jv(n, x), hankel2(n, x)
    Jd, Hd = jvp(n, x), h2vp(n, x)
    if eps_r is None:
        C = J / H if pol == "soft" else Jd / Hd
    else:
        root = np.sqrt(complex(eps_r))
        root = root if root.imag <= 0 else -root
        y = root * x
        ratio = 0.5 * (jve(n - 1, y) - jve(n + 1, y)) / jve(n, y)                # J_n'(y) / J_n(y)
        g = root * ratio if pol == "soft" else ratio / root
        C = (Jd - g * J) / (Hd - g * H)
    e = np.where(n == 0, 1, 2)
    u = -np.einsum("n,n,n,on,on->o", e, C, hankel2(n, k * rs), hankel2(n[None], k * ro[:, None]), np.cos(n[None] * phi[:, None]))
    free = hankel2(0, k * np.linalg.norm(o - s, axis=1))
    return (free + u) / free
