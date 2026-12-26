"""Waves over farm land: hills with trees, hedges and houses on them.

:class:`~propagon.fullwave.overland.TerrainWave` solves for bare ground. On farm land the wave also meets what
stands on it, and a phone or a car is lower than most of that: over 10 km of road in Denmark bare hills take 9 dB less
than measured. Here the wave passes through and over the land cover::

    from propagon import fullwave as fw
    land = [fw.Cover(300, 304, 6.0), fw.Cover(900, 1100, 15.0), fw.Cover(1500, 1510, 7.0, "house")]
    w = fw.LandWave(x, z, 970e6, height=10, cover=land)             # a mast of 10 m at x = 0
    w.loss_db([500, 1300, 1600], 1.5)                               # extra loss over empty space

The method is the parabolic equation: the field on a vertical line is carried forward step by step. A step is a rational
function of the exact one-way operator (Collins), good for waves up to 40 degrees from the ground. The heights are counted from the
ground, which is straight between two points of the profile; where its slope changes, the wave turns against it (Beilis and
Tappert). Ground, both polarizations and the round planet are those of ``TerrainWave``, and both agree on bare hills. Trees
and houses are regions that weaken the wave.

What it leaves out: waves that come back, waves that go around a house or a wood sideways, and the light that leaves and
branches scatter out of the way. Slopes steeper than about 15 degrees and antennas lower than half a wavelength need ``TerrainWave``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from ..kernels import HAVE_NUMBA
from .ground import LayeredGround

__all__ = ["Cover", "LandWave", "cover_from_heights"]

if HAVE_NUMBA:
    from numba import njit


def tree_loss_db(fc: float) -> float:
    """Loss in dB per metre of trees in leaf: Weissberger's fit to measurements from 0.23 to 95 GHz for groves up to
    14 m deep, 0.45 f^0.284 with f in GHz."""
    return 0.45 * (fc / 1e9) ** 0.284


HOUSE_LOSS_DB = 2.0             # dB per metre: 20 dB through a house 10 m deep


@dataclass
class Cover:
    """Something that stands on the ground from ``start`` to ``end`` (m along the profile) and is ``height`` m high.

    ``kind``: ``"trees"`` (also hedges and woods; :func:`tree_loss_db`), ``"house"`` (2 dB per metre), a medium of
    :mod:`propagon.volumes` such as ``"oak"``, whose loss is that of the direct wave alone, or a loss in dB per metre.
    ``base``: height of its lower side, such as the first branches."""
    start: float
    end: float
    height: float
    kind: object = "trees"
    base: float = 0.0

    def loss_db_per_m(self, fc: float, pol: str = "vertical") -> float:
        if isinstance(self.kind, (int, float)):
            return float(self.kind)
        if self.kind == "trees":
            return tree_loss_db(fc)
        if self.kind == "house":
            return HOUSE_LOSS_DB
        from ..volumes import get_medium
        return float(get_medium(self.kind).loss_db(fc, "V" if pol == "vertical" else "H"))


def cover_from_heights(x, heights, kind="trees", least: float = 2.0) -> list:
    """Land cover from the heights (m) of what stands at the places ``x`` along the profile, such as those of
    :func:`propagon.terrain.fetch_tree_heights`. Heights are rounded to metres; what is lower than ``least`` is left out."""
    x, h = np.asarray(x, float), np.nan_to_num(np.asarray(heights, float))
    if x.shape != h.shape or x.ndim != 1 or len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("x and heights need the same length, and x must increase")
    edge = np.r_[x[0], (x[1:] + x[:-1]) / 2, x[-1]]
    h = np.where(h >= least, np.maximum(np.round(h), 1.0), 0.0)
    cut = np.r_[0, np.flatnonzero(np.diff(h)) + 1, len(h)]
    return [Cover(float(edge[a]), float(edge[b]), float(h[a]), kind) for a, b in zip(cut[:-1], cut[1:]) if h[a] > 0]


# ---- one step -------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _fractions(sigma: float, terms: int):
    """``a, b`` with ``prod((1 + a X) / (1 + b X)) = exp(-j sigma (sqrt(1 + X) - 1))`` up to the order ``2 terms - 1``.

    One factor has no ``X`` above, thus waves that do not travel fade out."""
    n = 2 * terms
    root = [1.0]                                                              # series of sqrt(1 + X) - 1, then of the exponential
    for i in range(1, n + 1):
        root.append(root[-1] * (1.5 - i) / i)
    g = -1j * sigma * np.array([0.0] + root[1:])
    c = np.zeros(n, complex)
    c[0] = 1
    for i in range(1, n):
        c[i] = sum(j * g[j] * c[i - j] for j in range(1, i + 1)) / i
    A = np.array([[c[terms + i - j] if terms + i - j >= 0 else 0 for j in range(1, terms + 1)] for i in range(terms)])
    q = np.r_[1, np.linalg.solve(A, -c[terms:2 * terms])]
    p = np.array([sum(q[j] * c[i - j] for j in range(i + 1)) for i in range(terms)])
    b = -1 / np.roots(q[::-1])
    a = np.r_[-1 / np.roots(p[::-1]), 0]
    return a, b


def _step_error(sigma, terms, sin2):
    a, b = _fractions(sigma, terms)
    X = -np.linspace(0, sin2, 24)
    want = np.exp(-1j * sigma * (np.sqrt(1 + X) - 1))
    beyond = -np.geomspace(1, 200, 60)                                        # nothing may grow
    grow = np.abs(np.prod((1 + a[:, None] * beyond) / (1 + b[:, None] * beyond), 0)).max()
    return max(np.abs(np.prod((1 + a[:, None] * X) / (1 + b[:, None] * X), 0) - want).max(), 1.0 if grow > 1.0 else 0.0)


@lru_cache(maxsize=16)
def _best_step(sin2: float, tolerance: float, longest: float):
    """Step (times the wave number) and number of fractions with the least work per metre."""
    best = None
    for terms in range(2, 8):
        for sigma in np.geomspace(1, 60, 40):
            if sigma <= longest and _step_error(float(sigma), terms, sin2) < tolerance * sigma / 20:
                if best is None or terms / sigma < best[1] / best[0]:
                    best = (float(sigma), terms)
    return best or (min(1.0, longest), 3)


def _solve(low, diag, up, d):
    """Tridiagonal systems by cyclic reduction (NumPy only)."""
    a, b, c, d = low.copy(), diag.copy(), up.copy(), d.copy()
    n, s = len(b), 1
    a[0] = c[-1] = 0
    while s < n:
        lo, hi = -a[s:] / b[:-s], -c[:-s] / b[s:]
        b2, d2, a2, c2 = b.copy(), d.copy(), np.zeros_like(a), np.zeros_like(c)
        b2[s:] += lo * c[:-s]
        d2[s:] += lo * d[:-s]
        a2[s:] = lo * a[:-s]
        b2[:-s] += hi * a[s:]
        d2[:-s] += hi * d[s:]
        c2[:-s] = hi * c[s:]
        a, b, c, d, s = a2, b2, c2, d2, 2 * s
    return d / b


def _advance_numpy(u, V, m, wall, a, b):
    """Carry the field ``u`` over one step. ``V``: permittivity minus one, ``m``: 1 / (k h)^2, ``wall``: 2 h du/dz / u on the ground."""
    n = len(u)
    for ai, bi in zip(a, b):
        w = (1 + ai * V) * u / 12
        t = ai * m * u
        s = w + t
        rhs = 10 * w - 2 * t
        rhs[1:] += s[:-1]
        rhs[:-1] += s[1:]
        rhs[0] += s[1] - wall * s[0]
        e = (1 + bi * V) / 12
        off = e + bi * m
        diag = 10 * e - 2 * bi * m
        diag[0] -= wall * off[0]
        up = np.r_[off[1:], 0]
        up[0] *= 2
        u = _solve(np.r_[0, off[:-1]], diag, up, rhs)
    return u[:n]


if HAVE_NUMBA:
    @njit(cache=True, nogil=True, error_model="numpy")
    def _advance_numba(u, V, m, wall, a, b):
        n = len(u)
        g, d = np.empty(n, np.complex128), np.empty(n, np.complex128)
        for i in range(len(a)):
            A, B, bm = a[i], b[i], b[i] * m
            am = A * m
            last = (1 + A * V[0]) * u[0] / 12 + am * u[0]                      # what the point below gives
            here = last
            e = (1 + B * V[0]) / 12
            below = e + bm
            v = (1 + A * V[1]) * u[1] / 12 + am * u[1]
            q = 10 * e - 2 * bm - wall * below
            r = 10 * (1 + A * V[0]) * u[0] / 12 - 2 * am * u[0] + 2 * v - wall * here
            e1 = (1 + B * V[1]) / 12
            g[0], d[0] = 2 * (e1 + bm) / q, r / q
            here = v
            for j in range(1, n):
                e = e1
                off = e + bm
                w = (1 + A * V[j]) * u[j] / 12
                if j + 1 < n:
                    v = (1 + A * V[j + 1]) * u[j + 1] / 12 + am * u[j + 1]
                    e1 = (1 + B * V[j + 1]) / 12
                    up = e1 + bm
                else:
                    v, up = 0j, 0j
                r = 10 * w - 2 * am * u[j] + last + v
                q = 1 / (10 * e - 2 * bm - below * g[j - 1])
                g[j], d[j] = up * q, (r - below * d[j - 1]) * q
                last, here, below = here, v, off
            u[n - 1] = d[n - 1]
            for j in range(n - 2, -1, -1):
                u[j] = d[j] - g[j] * u[j + 1]
        return u


class LandWave:
    """The field of an antenna ``height`` m over a profile ``x, z`` (m) with land cover, at the frequency ``fc`` (Hz).

    ``cover``: a list of :class:`Cover`; ``ground``: a material, a :class:`~propagon.fullwave.ground.LayeredGround` or a list
    ``[(start, ground), ...]``; ``radius``: radius of the planet in m, 8.5e6 for the Earth with its usual air (default:
    flat); ``position``: where the antenna stands along the profile. ``angle``: steepest waves that count, in degrees;
    ``top``: how high over the ground the field is followed, in m (default from the hills and the frequency)."""

    def __init__(self, x, z, fc: float, height: float, ground="medium-dry-ground", cover=(), radius: float | None = None,
                 position: float = 0.0, angle: float = 40.0, top: float | None = None):
        x, z = np.asarray(x, float), np.asarray(z, float)
        if x.ndim != 1 or x.shape != z.shape or len(x) < 2 or np.any(np.diff(x) <= 0):
            raise ValueError("x and z need the same length, and x must increase")
        if not x[0] <= position < x[-1]:
            raise ValueError("the antenna must stand on the profile")
        self.fc, self.height, self.ground, self.radius, self.position = float(fc), float(height), ground, radius, float(position)
        self.wavelength = SPEED_OF_LIGHT / self.fc
        self.k = 2 * np.pi / self.wavelength
        if self.height < 0.5 * self.wavelength:
            raise ValueError("the antenna must be at least half a wavelength high; see propagon.fullwave.ground for lower ones")
        self.cover = sorted(cover, key=lambda c: c.start)
        for c in self.cover:
            if c.end <= c.start or c.height <= c.base:
                raise ValueError("land cover needs start < end and base < height")
        self._x, self._z = x, z
        self.angle = float(angle)
        self.start = self.position + max(1.5 * self.height / math.tan(math.radians(self.angle)), 3 * self.wavelength)
        if self.start >= x[-1]:
            raise ValueError("the profile ends too close to the antenna")
        drop = z - (x - self.position) ** 2 / (2 * radius) if radius else z
        ahead = x >= self.position
        rise = drop[ahead].max() - np.minimum.accumulate(drop[ahead][::-1]).min()
        zone = 1.5 * math.sqrt(self.wavelength * (x[-1] - self.position))
        tall = max([c.height for c in self.cover], default=0.0)
        self.top = float(top) if top else max(self.height, tall) + rise + zone + 20 * self.wavelength

    def surface(self, x):
        """Height of the ground at ``x``."""
        return np.interp(x, self._x, self._z)

    def _segments(self, end):
        """Ends and slopes of the straight pieces of ground up to ``end``; long ones are divided on a round planet."""
        x = np.unique(np.r_[self.start, self._x[(self._x > self.start) & (self._x < end)], end])
        if self.radius:
            n = np.maximum(np.ceil(np.diff(x) / 100.0), 1).astype(int)
            x = np.unique(np.concatenate([np.linspace(a, b, m + 1) for a, b, m in zip(x[:-1], x[1:], n)]))
        z = self.surface(x)
        if self.radius:
            z = z - (x - self.position) ** 2 / (2 * self.radius)
        return x, np.diff(z) / np.diff(x)

    def _wall(self, at, slope, pol):
        """Impedance (upright) or admittance (level polarization) of the ground for the wave that arrives at ``at``."""
        zones = self.ground if isinstance(self.ground, list) else [(-np.inf, self.ground)]
        i = max(int(np.searchsorted([s for s, _ in zones], at, side="right")) - 1, 0)
        up = math.atan2(self.height + self._level(self.position) - self._level(at), at - self.position) + math.atan(slope)
        deg = float(np.clip(math.degrees(up), 0.25, 90.0))
        key = (i, round(4 * deg), pol)
        if key not in self._walls:
            g = zones[i][1]
            g = g if isinstance(g, LayeredGround) else LayeredGround([(g, None)])
            self._walls[key] = complex(np.ravel(g.impedance(self.fc, np.array([round(4 * deg) / 4]))[0 if pol == "vertical" else 1])[0])
        return self._walls[key]

    def _stand(self, c, z, pol):
        """The lowest grid point inside a piece of land cover, and what it adds to the permittivity from there up."""
        h = z[1]
        first, last = max(int(round(c.base / h)), 0), min(int(math.ceil(c.height / h + 0.5)), len(z))
        z = z[first:last]
        inside = np.clip((c.height - z) / h + 0.5, 0, 1) - (np.clip((c.base - z) / h + 0.5, 0, 1) if c.base > 0 else 0.0)
        return c, first, -2j * c.loss_db_per_m(self.fc, pol) * math.log(10) / 20 / self.k * inside

    def _level(self, x):
        z = self.surface(x)
        return float(z - (x - self.position) ** 2 / (2 * self.radius) if self.radius else z)

    def _march(self, xr, hr, pol):
        """The field times ``sqrt(x) exp(jkx)`` of a source with the field ``exp(-jkr) / r``, at the places in order of ``xr``."""
        k, h = self.k, self.wavelength / 6
        self._walls = {}
        edge, slopes = self._segments(float(xr[-1]))
        soft = max(0.7 * self.top, 15 * self.wavelength)                      # the upper part swallows what goes up
        n = int(math.ceil((self.top + soft) / h)) + 1
        z = np.arange(n) * h
        sky = -1j * min(36 / (k * soft), 0.3) * np.clip((z - self.top) / soft, 0, 1) ** 3
        sin2 = math.sin(math.radians(self.angle)) ** 2
        advance = _advance_numba if HAVE_NUMBA else _advance_numpy
        sigma, terms = _best_step(round(sin2, 3), 2e-3, max(1.0, min(60.0, 2 * k)))    # steps up to 2 m
        # the wave of the antenna and its mirror image at the start
        x0, here = self.start - self.position, self._level(self.start)
        source = self.height + self._level(self.position) - here
        slope = slopes[0]
        u = np.zeros(n, complex)
        for side, zs in ((1, source), (-1, -source)):
            r = np.hypot(x0, z - zs)
            fade = np.cos(0.5 * np.pi * np.clip((np.abs(z - zs) / r - 0.75 * math.sin(math.radians(min(1.3 * self.angle, 75)))) * 5, 0, 1)) ** 2
            f = np.exp(-1j * k * (r - x0)) / r * math.sqrt(x0) * fade
            if side < 0:
                s = np.maximum((z - zs) / r, 1e-6)
                y = self._wall(self.start, slope, pol)
                f *= (s - y) / (s + y)
            u += f
        u = u * np.exp(1j * k * math.sin(math.atan(slope)) * z)
        waiting, standing = [c for c in self.cover[::-1] if c.end > self.start], []
        out, i, x = np.empty(len(xr), complex), 0, self.start
        phase = 0.0                                                             # of the level wave, along the ground
        grid = np.arange(4)
        for a, b, s in zip(edge[:-1], edge[1:], slopes):
            beta = math.atan(s)
            if s != slope:
                u = u * np.exp(1j * k * (math.sin(beta) - math.sin(math.atan(slope))) * z)
                slope = s
            c = math.cos(beta)
            steps = max(int(math.ceil((b - a) * k / sigma)), 1)
            dx = (b - a) / steps
            A, B = _fractions(k * dx, terms)
            wall = 2 * h * 1j * k * c * self._wall((a + b) / 2, s, pol)
            m = 1 / (c ** 3 * (k * h) ** 2)
            for j in range(steps):
                x1 = a + (j + 1) * dx
                while waiting and waiting[-1].start < x1:
                    standing.append(self._stand(waiting.pop(), z, pol))
                V = sky
                if standing:
                    V = sky.copy()
                    for part, first, high in standing:
                        V[first:first + len(high)] += (min(part.end, x1) - max(part.start, x)) / dx * high
                    standing = [p for p in standing if p[0].end > x1]
                before = u
                u = advance(u.copy(), V, m, wall, A, B)
                now = phase + k * dx * (1 / c - 1)
                while i < len(xr) and xr[i] <= x1 + 1e-9:
                    w = float(np.clip((xr[i] - x) / dx, 0, 1))
                    q = hr[i] / h
                    l0 = int(np.clip(math.floor(q) - 1, 0, n - 4))
                    t = q - l0 - grid
                    L = np.array([np.prod([t[o] / (g - o) for o in range(4) if o != g]) for g in range(4)])
                    f = ((1 - w) * before[l0:l0 + 4] * np.exp(-1j * phase) + w * u[l0:l0 + 4] * np.exp(-1j * now)) @ L
                    out[i] = f * np.exp(-1j * k * math.sin(beta) * hr[i])
                    i += 1
                x, phase = x1, now
        return out

    def field(self, x, height, pol: str = "vertical", above: str = "ground"):
        """Complex field at distance ``x`` and ``height`` over the field at the same place in empty space, as in
        :meth:`TerrainWave.field`. All places are answered in one pass: ask for many at once."""
        if pol not in ("vertical", "horizontal"):
            raise ValueError("pol must be 'vertical' or 'horizontal'")
        x, h = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(height, float)))
        shape, x, h = x.shape, x.ravel(), h.ravel()
        if np.any(x > self._x[-1] + 1e-6) or np.any(x <= self.start):
            raise ValueError(f"the place must be more than {self.start - self.position:.1f} m from the antenna and on the profile")
        if above != "ground":
            h = h - self.surface(x)
        if np.any(h < 0) or np.any(h > self.top):
            raise ValueError(f"the place must be between the ground and {self.top:.0f} m above it; see top")
        order = np.argsort(x, kind="stable")
        out = np.empty(len(x), complex)
        out[order] = self._march(x[order], h[order], pol)
        d = x - self.position
        z = self.surface(x) + h
        if self.radius:
            z = z - d ** 2 / (2 * self.radius)
        r = np.hypot(d, z - self.surface(self.position) - self.height)
        return (out * r / np.sqrt(d) * np.exp(1j * self.k * (r - d))).reshape(shape)

    def loss_db(self, x, height, pol: str = "vertical", above: str = "ground"):
        """Extra loss in dB over free space."""
        return -20 * np.log10(np.maximum(np.abs(self.field(x, height, pol, above)), 1e-15))

    def path_gain_db(self, x, height, pol: str = "vertical", above: str = "ground"):
        """Path gain in dB between antennas without gain."""
        x = np.atleast_1d(np.asarray(x, float))
        h = np.asarray(height, float) - (0.0 if above == "ground" else self.surface(x))
        z = self.surface(x) + h - ((x - self.position) ** 2 / (2 * self.radius) if self.radius else 0.0)
        r = np.hypot(x - self.position, z - self.surface(self.position) - self.height)
        return 20 * np.log10(self.wavelength / (4 * np.pi * r)) - self.loss_db(x, height, pol, above)
