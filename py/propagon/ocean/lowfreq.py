"""Sound of low frequency: the parabolic wave equation, for water that is only some tens of wavelengths deep.

::

    sea = ocean.Sea(1500.0, 100, "fine sand")       # speed of sound in m/s, depth in m
    low = ocean.LowFrequency(sea, fc=100, source=30)
    low.loss_db([1000, 5000], [20, 40, 60])         # dB over 1 m, (depths, distances)

Rays fail where the water is not much deeper than a wavelength is long. This solver follows the whole wave outwards from the source in small steps, in
the water and in the seabed, over a bottom that rises and falls. It uses the rational steps of Collins (J. Acoust. Soc. Am. 93, 1736, 1993) with his
starting field (ibid. 92, 2069, 1992) and keeps ``p / sqrt(rho c)`` where the bottom changes (Collins and Westwood, ibid. 89, 1068, 1991).

Limits: waves that travel away from the source only, no shear waves in the ground, a flat sea surface, one slice.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["LowFrequency"]


def _rational(fn_series, n, zero=-3.0):
    """Numerator (degree n - 1) and denominator (degree n) of the fraction with this Taylor series, zero at ``zero``: waves that cannot travel die."""
    c = fn_series
    a, b, row = np.zeros((2 * n, 2 * n), complex), np.zeros(2 * n, complex), 0            # unknown: numerator p0..p(n-1), denominator q1..qn
    for m in range(2 * n - 1):
        if m < n:
            a[row, m] = 1
        for j in range(1, n + 1):
            if m - j >= 0:
                a[row, n + j - 1] = -c[m - j]
        b[row] = c[m]
        row += 1
    a[row, :n] = zero ** np.arange(n)
    x = np.linalg.solve(a, b)
    return x[:n], np.concatenate([[1], x[n:]])


def _series(k, dr, power, n):
    """Taylor series in x of (1 + x)^power * exp(-j k dr (sqrt(1 + x) - 1)), from its differential equation."""
    half = np.array([1.0 if m == 0 else 0.0 for m in range(n)], complex)
    c = 1.0
    for m in range(1, n):                                                                # sqrt(1 + x)
        c *= (0.5 - m + 1) / m
        half[m] = c
    g = -1j * k * dr * half
    e = np.zeros(n, complex)
    e[0] = 1.0
    for m in range(1, n):
        e[m] = sum(j * g[j] * e[m - j] for j in range(1, m + 1)) / m
    b, c = np.zeros(n), 1.0
    b[0] = 1.0
    for m in range(1, n):
        c *= (power - m + 1) / m
        b[m] = c
    return np.array([np.dot(b[:m + 1], e[m::-1]) for m in range(n)])


def _solve(low, mid, up, rhs):
    """Tridiagonal systems with many right sides (rows, sides)."""
    n = len(mid)
    d, x = mid.astype(complex).copy(), rhs.astype(complex).copy()
    for i in range(1, n):
        f = low[i] / d[i - 1]
        d[i] -= f * up[i - 1]
        x[i] -= f * x[i - 1]
    x[-1] /= d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (x[i] - up[i] * x[i + 1]) / d[i]
    return x


def _solve_one(low, mid, up, rhs):
    """The same for one right side, with plain numbers, which is faster than arrays of one."""
    low, up, d, x = low.tolist(), up.tolist(), mid.tolist(), rhs.tolist()
    for i in range(1, len(d)):
        f = low[i] / d[i - 1]
        d[i] -= f * up[i - 1]
        x[i] -= f * x[i - 1]
    x[-1] /= d[-1]
    for i in range(len(d) - 2, -1, -1):
        x[i] = (x[i] - up[i] * x[i + 1]) / d[i]
    return np.array(x)


class LowFrequency:
    """The wave of a source at the depth ``source`` in m with one frequency ``fc`` in Hz, in a :class:`propagon.ocean.Sea`.

    ``dz``, ``dr``: steps down and along in m (default: a 20th of the wavelength and 1 wavelength); ``ground``: thickness of seabed computed, in m,
    whose lower half swallows the wave."""

    def __init__(self, sea, fc: float, source: float, dz: float | None = None, dr: float | None = None, ground: float | None = None, terms: int = 5):
        self.sea, self.fc, self.source = sea, float(fc), float(source)
        if not 0 < source < sea.depth(0.0):
            raise ValueError("the source is not in the water")
        lam = sea.surface_speed / fc
        ground = max(12 * lam, 0.3 * sea.max_depth) if ground is None else ground
        total = sea.max_depth + ground
        dz = lam / 20 if dz is None else dz
        n = int(math.ceil(total / dz))
        if n > 4000:
            raise ValueError(f"{sea.max_depth / lam:.0f} wavelengths of water are too many for this solver: use Sea.paths or Sea.loss_map")
        self.dz = total / n
        self.z = self.dz * np.arange(1, n)                                                # pressure is 0 at the surface and at the end
        self.dr, self.terms, self.total = lam if dr is None else dr, terms, total
        self.c0 = float(np.min(sea._c))
        self.k0 = 2 * math.pi * fc / self.c0

    def _medium(self, r):
        """Operator (rho d/dz 1/rho d/dz + k^2) / k0^2 - 1 as three diagonals, and sqrt(rho c)."""
        sea, z = self.sea, self.z
        floor = float(sea.depth(r))
        c = sea.sound_speed(np.minimum(z, sea.max_depth), r)
        cb, b = float(sea.sound_speed(min(floor, sea.max_depth), r)), sea.bottom
        wet = np.clip((floor - z) / self.dz + 0.5, 0, 1)                                  # share of the water in every cell
        alpha = sea.columns[0].absorption(self.fc, np.minimum(z, sea.max_depth)) / 1e3 / 8.686
        end = self.total - 0.5 * (self.total - sea.max_depth)
        soak = 5.0 * np.clip((z - end) / (self.total - end), 0, 1) ** 2                   # dB per wavelength, grows downwards
        k_w = 2 * np.pi * self.fc / c - 1j * alpha
        k_b = 2 * np.pi * self.fc / (cb * b.speed) * (1 - 1j * (b.attenuation + soak) / (40 * math.pi / math.log(10)))
        k2 = wet * k_w ** 2 + (1 - wet) * k_b ** 2
        rho = 1 / (wet + (1 - wet) / b.density)
        k2 = np.where((wet > 0) & (wet < 1), (wet * k_w ** 2 + (1 - wet) * k_b ** 2 / b.density) * rho, k2)
        edge = np.concatenate([[z[0] - self.dz / 2], z + self.dz / 2])                    # 1/rho between the points, mean over the cell
        wet_e = np.clip((floor - (edge - self.dz / 2)) / self.dz, 0, 1)
        inv = 1 / (wet_e + (1 - wet_e) * b.density)
        f = rho / (self.k0 * self.dz) ** 2
        speed = np.where(wet > 0.5, c, cb * b.speed)
        return f * inv[:-1], -f * (inv[:-1] + inv[1:]) + k2 / self.k0 ** 2 - 1, f * inv[1:], np.sqrt(rho * speed)

    def _step(self, dr, power=0.0, terms=None):
        """Roots and scale of the rational step."""
        n = terms or self.terms
        p, q = _rational(_series(self.k0, dr, power, 2 * n), n)
        return np.roots(p[::-1]), np.roots(q[::-1]), p[-1] / q[-1]

    def _apply(self, medium, step, m):
        """The step on one field, or on every column of a matrix."""
        lo, mid, up, _ = medium
        zeros, poles, scale = step
        one = m.ndim == 1
        m = m * scale
        for i, pole in enumerate(poles):
            if i < len(zeros):                                                            # (X - root)
                if one:
                    m = (mid - zeros[i]) * m + np.concatenate([[0], lo[1:] * m[:-1]]) + np.concatenate([up[:-1] * m[1:], [0]])
                else:
                    none = np.zeros((1, m.shape[1]))
                    m = (mid - zeros[i])[:, None] * m + np.concatenate([none, lo[1:, None] * m[:-1]]) + np.concatenate([up[:-1, None] * m[1:], none])
            m = (_solve_one if one else _solve)(lo, mid - pole, up, m)
        return m

    def field(self, distances, depths):
        """Complex pressure over that at 1 m (depths, distances)."""
        x, z = np.atleast_1d(np.asarray(distances, float)), np.atleast_1d(np.asarray(depths, float))
        if (np.diff(x) <= 0).any() or x[0] <= 0:
            raise ValueError("the distances must grow and be over 0")
        r = min(self.dr, x[0])
        med = self._medium(0.0)
        delta = np.zeros(len(self.z))                                                     # a point source between two points
        i = int(np.clip(self.source / self.dz - 1, 0, len(self.z) - 2))
        w = self.source / self.dz - 1 - i
        delta[i], delta[i + 1] = (1 - w) / self.dz, w / self.dz
        u = self._apply(med, self._step(r, -0.25, 6), delta.astype(complex)) * np.sqrt(2 * np.pi / self.k0) * np.exp(-1j * self.k0 * r)
        out = np.zeros((len(z), len(x)), complex)
        # where the bottom stays the same for many steps, one matrix does them all
        flat = np.ptp(self.sea.bz) < 1e-9 and len(self.sea.water_x) == 1
        full_step, matrix, used = self._step(self.dr), None, 0
        floor, home = float(self.sea.depth(r)), r
        full = np.concatenate([[0.0], self.z, [self.total]])
        change = self.dz if not flat else np.inf
        k = 0
        while k < len(x):
            if x[k] - r < 1e-9 * x[k]:
                here = np.concatenate([[0], u, [0]])
                out[:, k] = (np.interp(z, full, here.real) + 1j * np.interp(z, full, here.imag)) / math.sqrt(r)
                k += 1
                continue
            step = self.dr
            if x[k] - r < self.dr * (1 - 1e-9):                                            # a short step beside the grid, only for this output
                part = self._apply(med, self._step(x[k] - r, terms=3), u) * np.exp(-1j * self.k0 * (x[k] - r))
                here = np.concatenate([[0], part, [0]])
                out[:, k] = (np.interp(z, full, here.real) + 1j * np.interp(z, full, here.imag)) / math.sqrt(x[k])
                k += 1
                continue
            if not flat and (abs(float(self.sea.depth(r + step / 2)) - floor) > change or (len(self.sea.water_x) > 1 and r - home > 20 * self.dr)):
                new = self._medium(r + step / 2)
                u = u * new[3] / med[3]
                med, floor, home = new, float(self.sea.depth(r + step / 2)), r
                matrix, used = None, 0
            if matrix is None and used >= 15:
                matrix = self._apply(med, full_step, np.eye(len(u), dtype=complex))
            u = (matrix @ u if matrix is not None else self._apply(med, full_step, u)) * np.exp(-1j * self.k0 * step)
            used += 1
            r += step
        return out

    def loss_db(self, distances, depths):
        """Transmission loss in dB relative to 1 m (depths, distances)."""
        return -20 * np.log10(np.abs(self.field(distances, depths)) + 1e-15)
