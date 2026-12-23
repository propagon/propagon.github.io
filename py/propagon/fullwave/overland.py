"""Waves over real ground: hills, craters and the curve of a planet.

Rays need flat pieces of ground and sharp edges. Real ground has neither: the
wave reflects from slopes that bend, slides over round crests, and reaches the
shadow behind them. This module solves the wave equation on the slice of
terrain between two antennas, for any frequency and any slope::

    w = fw.TerrainWave(x, z, 2.4e9, height=10, ground="medium-dry-ground")   # a mast of 10 m at x = 0
    w.loss_db(2000.0, 1.5)                                  # extra loss over empty space, 2 km away at 1.5 m
    w.field([500, 1000], [1.5, 1.5], pol="horizontal")      # complex field over that in empty space
    w.picture(x_cells, z_cells)                             # the field above the hills

The unknown is the field on the ground. Green's theorem gives an integral
equation for it, and because the wave runs forward over terrain, it is solved in
one pass from the mast outward, like Hufford's classic equation. The step along
the ground follows the angles at which waves arrive and leave: some tenths of a
wavelength in front of a cliff, hundreds of wavelengths on a plain. 20 km of
lunar highlands at 1.8 GHz take seconds.

What it includes: reflection, shadows, several crests, focusing in bowls, the
round planet (``radius``), layered ground, both polarizations. What it leaves
out: waves that come back from slopes behind the receiver, and waves that go
around a hill sideways. Antennas should stand at least half a wavelength above
the ground; for lower ones see :mod:`~propagon.fullwave.ground`.

Checks (``tools/check_planets.py``): exact solutions for a sphere, a wedge and a
flat plane, and a full solution in all directions for rugged ground.
"""
from __future__ import annotations

import math

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from ..kernels import HAVE_NUMBA
from .ground import LayeredGround

__all__ = ["TerrainWave", "smooth_profile"]

_A0 = [1.0]                                       # Hankel's series for orders 0 and 1: a_k = prod((4 nu^2 - (2 j - 1)^2)) / (k! 8^k)
_A1 = [1.0]
for _k in range(1, 11):
    _A0.append(_A0[-1] * -((2 * _k - 1) ** 2) / (8.0 * _k))
    _A1.append(_A1[-1] * (4 - (2 * _k - 1) ** 2) / (8.0 * _k))
_A0, _A1 = np.array(_A0), np.array(_A1)
_EULER = 0.5772156649015329


def _hankel(x):
    """``H0(x) exp(jx)`` and ``H1(x) exp(jx)`` (second kind) for real ``x > 0``."""
    x = np.asarray(x, float)
    h0, h1 = np.empty(x.shape, complex), np.empty(x.shape, complex)
    big = x >= 8.0
    if big.any():
        t = -1j / x[big]                                                      # P - jQ = sum a_k (-j / x)^k
        a, b = np.zeros_like(t), np.zeros_like(t)
        for c0, c1 in zip(_A0[::-1], _A1[::-1]):
            a, b = a * t + c0, b * t + c1
        amp = np.sqrt(2 / (np.pi * x[big])) * np.exp(0.25j * np.pi)
        h0[big], h1[big] = amp * a, 1j * amp * b
    if not big.all():
        y = np.maximum(x[~big], 1e-12)
        q, L = -y * y / 4, np.log(y / 2)
        t0, t1, H = np.ones_like(y), y / 2, 0.0
        j0, j1, s0, s1 = t0.copy(), t1.copy(), np.zeros_like(y), t1 * (1 - 2 * _EULER)
        for k in range(1, 32):
            H += 1.0 / k
            t0, t1 = t0 * q / (k * k), t1 * q / (k * (k + 1))
            j0, j1 = j0 + t0, j1 + t1
            s0, s1 = s0 - t0 * H, s1 + t1 * (2 * H + 1.0 / (k + 1) - 2 * _EULER)
        y0 = 2 / np.pi * ((L + _EULER) * j0 + s0)
        y1 = -2 / (np.pi * y) + 2 / np.pi * L * j1 - s1 / np.pi
        e = np.exp(1j * y)
        h0[~big], h1[~big] = (j0 - 1j * y0) * e, (j1 - 1j * y1) * e
    return h0, h1


def _along(x):
    """``int_0^x H0(t) exp(jt) dt`` and the same with one more factor ``t``: a panel
    seen from further along the same line."""
    x = np.maximum(np.asarray(x, float), 1e-12)
    h0, h1 = _hankel(x)
    return x * (h0 - 1j * h1) - 2 / np.pi, (x * h1 + x * x * (h0 - 1j * h1)) / 3 - 2j / (3 * np.pi)


def smooth_profile(x, z):
    """Slopes of a smooth curve through the points: ``height(q), slope(q), bend(q)``.

    Cubic pieces with Akima's slopes, which do not overshoot next to a crest."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    if len(x) < 3:
        x, z = np.linspace(x[0], x[-1], 5), np.interp(np.linspace(x[0], x[-1], 5), x, z)
    d = np.diff(z) / np.diff(x)
    e = np.r_[3 * d[0] - 2 * d[1], 2 * d[0] - d[1], d, 2 * d[-1] - d[-2], 3 * d[-1] - 2 * d[-2]]
    w1, w2 = np.abs(e[3:] - e[2:-1]) + np.abs(e[3:] + e[2:-1]) / 2, np.abs(e[1:-2] - e[:-3]) + np.abs(e[1:-2] + e[:-3]) / 2
    s = w1 + w2
    m = np.where(s > 1e-12, (w1 * e[1:-2] + w2 * e[2:-1]) / np.where(s > 1e-12, s, 1), (e[1:-2] + e[2:-1]) / 2)
    h = np.diff(x)
    c2, c3 = (3 * d - 2 * m[:-1] - m[1:]) / h, (m[:-1] + m[1:] - 2 * d) / h ** 2

    def at(q):
        q = np.asarray(q, float)
        i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(h) - 1)
        t = q - x[i]
        return (z[i] + t * (m[i] + t * (c2[i] + t * c3[i])), m[i] + t * (2 * c2[i] + 3 * t * c3[i]), 2 * c2[i] + 6 * t * c3[i])
    return at


# ---- the sum over the ground ----------------------------------------------------------
# The field on the ground times exp(jks), called U, turns at a rate given by the direction of the
# arriving wave; what is left after that turn is a parabola on each panel. The distance and the
# direction to the point also change across a panel (to second order).

if HAVE_NUMBA:
    from numba import njit, prange
    _fast = njit(cache=True, fastmath=True)
else:
    def _fast(f):
        return f


@_fast
def _horizon(X, Z):
    """Elevation angle of the highest ground before each point: the last edge of the
    convex hull over the points so far."""
    out, hull, top = np.full(len(X), -0.5 * math.pi), np.zeros(len(X), np.int64), 0
    for i in range(1, len(X)):
        while top > 0:
            a, b = hull[top - 1], hull[top]
            if (Z[a] - Z[i]) * (X[i] - X[b]) < (Z[b] - Z[i]) * (X[i] - X[a]):
                break
            top -= 1
        out[i] = math.atan2(Z[hull[top]] - Z[i], X[i] - X[hull[top]])
        top += 1
        hull[top] = i
    return out


@_fast
def _h01(x):
    """The two functions of :func:`_hankel` for one number."""
    if x >= 8.0:
        t = -1j / x
        if x > 200.0:
            a = 1.0 + t * (-0.125 + t * 0.0703125)
            b = 1.0 + t * (0.375 - t * 0.1171875)
        else:
            a, b = 0j, 0j
            for i in range(10, -1, -1):
                a = a * t + _A0[i]
                b = b * t + _A1[i]
        amp = math.sqrt(1.0 / (math.pi * x)) * (1 + 1j)
        return amp * a, 1j * amp * b
    y = max(x, 1e-12)
    q, L = -y * y / 4, math.log(y / 2)
    t0, t1, H = 1.0, y / 2, 0.0
    j0, j1, s0, s1 = t0, t1, 0.0, t1 * (1 - 2 * _EULER)
    for i in range(1, 32):
        H += 1.0 / i
        t0 *= q / (i * i)
        t1 *= q / (i * (i + 1))
        j0 += t0
        j1 += t1
        s0 -= t0 * H
        s1 += t1 * (2 * H + 1.0 / (i + 1) - 2 * _EULER)
    y0 = 2 / math.pi * ((L + _EULER) * j0 + s0)
    y1 = -2 / (math.pi * y) + 2 / math.pi * L * j1 - s1 / math.pi
    e = complex(math.cos(y), math.sin(y))
    return complex(j0, -y0) * e, complex(j1, -y1) * e


@_fast
def _turned(x, g, h0, h1):
    """``int_0^x t^n H0(t) exp(jt) exp(-jgt) dt`` and ``int_0^x t^(n + 1) H1(t) exp(jt) exp(-jgt) dt`` for ``n`` = 0, 1, 2
    and ``g x`` below about 3. ``h0, h1``: :func:`_hankel` of ``x``. For numbers and arrays."""
    f, u, p = x * (h1 + 1j * h0), x * h1, 1.0
    A, B = -1j * f - 2 / math.pi, 0j                                              # the same without exp(-jgt), for t^m H0 and t^m H1
    c, c1, c2, c3 = 1.0 + 0j, 0j, 0j, 0j                                          # series of exp(-jgt)
    r0, r1, r2, q0, q1, q2 = A, 0j, 0j, 0j, 0j, 0j
    for m in range(1, 18):
        c3, c2, c1 = c2, c1, c
        c = c * (-1j * g) / m
        n = m - 1
        B = (x * p * f - 1j * (n + 2) * (p * u - (2j / math.pi if n == 0 else 0j)) + 1j * n * (n + 2) * B) / (2 * n + 3)
        p = p * x
        A = (p * f - m * B) / (1j * (m + 1))
        r0, r1, r2 = r0 + c * A, r1 + c1 * A, r2 + c2 * A
        q0, q1, q2 = q0 + c1 * B, q1 + c2 * B, q2 + c3 * B
    return r0, r1, r2, q0, q1, q2


@_fast
def _parabolas(t1, t2, r0, r1, r2):
    """From the integrals of ``1, t, t^2`` those of the three parabolas that are 1 at one of ``0, t1, t2`` and 0 at the others."""
    return r0 + (r2 - (t1 + t2) * r1) / (t1 * t2), (r2 - t2 * r1) / (t1 * (t1 - t2)), (r2 - t1 * r1) / (t2 * (t2 - t1))


@_fast
def _last(k, X, Z, NX, NZ, bend, s, ds, turn, imp, i, w):
    """The ground from the previous panel up to point ``i``, with a parabola (after its turn) through the fields
    at ``i``, ``i - 1`` and ``i - 2``: their weights ``w (2, 3)``. A straight line here would limit the whole solution."""
    j, h = i - 1, i - 2
    dx, dz, t1, t2, g = X[i] - X[j], Z[i] - Z[j], k * (s[i] - s[j]), k * (s[i] - s[h]), 0.5 * (turn[i] + turn[j]) / k
    R, R2, half, end = math.sqrt(dx * dx + dz * dz), math.sqrt((X[i] - X[h]) ** 2 + (Z[i] - Z[h]) ** 2), 0.5 * k * ds[i], t1 + 0.5 * k * ds[j]
    h0, h1 = _h01(half)
    _, _, _, o0, o1, o2 = _turned(half, g, h0, h1)
    h0, h1 = _h01(end)
    r0, r1, r2, q0, q1, q2 = _turned(end, g, h0, h1)
    own, other = -0.125j / k * bend[i], 0.25j * (NX[j] * dx + NZ[j] * dz) / (R * t1)              # the bend of the ground at the point and before it
    a, b = g * t1 - k * (R + s[j]), g * t2 - k * (R2 + s[h])
    f = (1.0 + 0j, complex(math.cos(a), math.sin(a)), complex(math.cos(b), math.sin(b)))
    flat, near, far = _parabolas(t1, t2, r0, r1, r2), _parabolas(t1, t2, o0, o1, o2), _parabolas(t1, t2, q0, q1, q2)
    for m in range(3):
        tilt = own * near[m] + other * (far[m] - near[m])
        w[0, m], w[1, m] = f[m] * (0.25 * flat[m] * imp[0, i - m] + tilt), f[m] * (0.25 * flat[m] * imp[1, i - m] + tilt)


def _nearest(k, X, Z, NX, NZ, bend, s, ds, turn, imp):
    """:func:`_last` for all points at once: ``(3, 2, N)``."""
    turned, parabolas = (getattr(f, "py_func", f) for f in (_turned, _parabolas))
    i, j, h = slice(2, None), slice(1, -1), slice(0, -2)
    dx, dz, t1, t2, g = X[i] - X[j], Z[i] - Z[j], k * (s[i] - s[j]), k * (s[i] - s[h]), 0.5 * (turn[i] + turn[j]) / k
    R, R2, half, end = np.hypot(dx, dz), np.hypot(X[i] - X[h], Z[i] - Z[h]), 0.5 * k * ds[i], t1 + 0.5 * k * ds[j]
    near, all_ = turned(half, g, *_hankel(half)), turned(end, g, *_hankel(end))
    own, other = -0.125j / k * bend[i], 0.25j * (NX[j] * dx + NZ[j] * dz) / (R * t1)
    f = 1.0, np.exp(1j * (g * t1 - k * (R + s[j]))), np.exp(1j * (g * t2 - k * (R2 + s[h])))
    flat, near, far = parabolas(t1, t2, *all_[:3]), parabolas(t1, t2, *near[3:]), parabolas(t1, t2, *all_[3:])
    out = np.zeros((3, 2, len(X)), complex)
    for m, at in enumerate((i, j, h)):
        out[m][:, i] = f[m] * (0.25 * flat[m] * imp[:, at] + own * near[m] + other * (far[m] - near[m]))
    return out


@_fast
def _bow(s, ds, turn, U, V, W, j):
    """The parabola ``U + V t + W t^2`` (``t`` from -1 to 1) on panel ``j`` from its neighbours."""
    a, b, c = s[j] - s[j - 1], s[j + 1] - s[j], turn[j]
    ea, eb = complex(math.cos(c * a), math.sin(c * a)), complex(math.cos(c * b), -math.sin(c * b))
    for p in range(2):
        before, after = (U[p, j] - U[p, j - 1] * ea) / a, (U[p, j + 1] * eb - U[p, j]) / b
        V[p, j] = (b * before + a * after) / (a + b) * ds[j] / 2
        W[p, j] = (after - before) / (a + b) * ds[j] * ds[j] / 4


def _moments(a):
    """Means of ``1, t, t^2`` times ``exp(jat)`` over -1..1 (the second without its j)."""
    small, a2 = np.abs(a) < 0.3, a * a
    b, sin, cos = np.where(small, 1.0, a), np.sin(a), np.cos(a)
    m0 = np.where(small, 1 - a2 / 6 * (1 - a2 / 20), sin / b)
    m1 = np.where(small, a / 3 * (1 - a2 / 10 * (1 - a2 / 28)), (sin - a * cos) / (b * b))
    return m0, m1, np.where(small, 1 / 3 - a2 / 10 * (1 - a2 / 16.8), m0 - 2 * m1 / b)


def _shares(k, dx, dz, along, NX, NZ, bend, s, ds, turn, imp):
    """How much each panel (column) adds at points further on (rows), for the three
    numbers ``U, V, W`` of its parabola and both polarizations: ``(2, 3, M, n)``."""
    R, half = np.sqrt(dx * dx + dz * dz), 0.5 * ds
    h0, h1 = _hankel(k * R)
    cos_a, rise = (NZ * dx - NX * dz) / R, -(NX * dx + NZ * dz) / R              # n' . (r' - r) / R
    m0, m1, m2 = _moments(half * (k * (1 - cos_a) - turn))
    g = 0.25 * k * ds * np.exp(-1j * k * (R + s))
    grow, veer = half * cos_a / R, 0.5j * k * half ** 2 * ((1 - cos_a ** 2) / R - bend * rise)
    tip = half * cos_a * (rise / R - bend)                                       # how much n' . (r' - r) / R changes
    f = np.stack([m0 - 0.5j * grow * m1 + (0.375 * grow ** 2 - veer) * m2, 0.5 * grow * m2 - 1j * m1, m2 + 0j])
    h1 = -1j * g * h1
    bent = h1 * rise * f
    bent[0] += h1 * tip * (0.5 * grow * m2 - 1j * m1)
    bent[1] += h1 * tip * m2
    f *= g * h0
    row, col = np.nonzero((along < 4 * ds) & (R < 5 * ds))
    if len(row):                                                                 # next to the point: exact mean and slope of the kernel
        t, d, v = along[row, col], ds[col], veer[row, col]
        (F1, G1), (F0, G0) = _along(k * (t + d / 2)), _along(k * (t - d / 2))
        mean = (F1 - F0) / (k * d)
        lean = 6 / d * (t * mean - (G1 - G0) / (k * k * d))
        a = -0.5 * d * turn[col]
        (n0, n1, n2), bow = _moments(a), 0.375 * grow[row, col] ** 2 * h0[row, col]                  # and its bow
        f[:, row, col] = g[row, col] * np.stack([mean * (n0 - v * n2) - 1j * lean * n1 + bow * (n2 - n0 / 3),
                                                 lean * n2 - 1j * mean * n1 - 1j * bow * a * (4 / 45 - 0.0127 * a * a),
                                                 mean * n2 + bow * (4 / 45 - 0.0381 * a * a)])
    return np.stack([imp[0] * f + bent, imp[1] * f + bent])


def _sum(k, dx, dz, along, NX, NZ, bend, s, ds, turn, imp, U, V, W, weight=1.0):
    """Sum over panels (columns) at points further on (rows)."""
    K = _shares(k, dx, dz, along, NX, NZ, bend, s, ds, turn, imp)
    return np.stack([((K[p, 0] * U[p] + K[p, 1] * V[p] + K[p, 2] * W[p]) * weight).sum(1) for p in (0, 1)])


def _reals(U, V, W):
    """Real and imaginary parts of the three numbers of every panel, upright and level."""
    return np.stack([part for p in (0, 1) for f in (U, V, W) for part in (f[p].real, f[p].imag)])


def _distant(k, x, z, geo, I, P, weight=None):
    """:func:`_sum` for points ``x, z (M,)`` more than four wavelengths from all panels, with real numbers only."""
    X, Z, NX, NZ, bend, s, ds, turn = geo
    dx, dz, half = x[:, None] - X, z[:, None] - Z, 0.5 * ds
    R = np.maximum(np.sqrt(dx * dx + dz * dz), 8 / k)                            # nearer panels come with weight 0
    y = 1 / R
    c, rise = (NZ * dx - NX * dz) * y, (NX * dx + NZ * dz) * -y
    a = half * (k * (1 - c) - turn)
    if np.abs(a).max() < 1.7:
        q = a * a
        m0 = 1 + q * (-1 / 6 + q * (1 / 120 + q * (-1 / 5040 + q * (1 / 362880 - q / 39916800))))
        m1 = a * (1 / 3 + q * (-1 / 30 + q * (1 / 840 + q * (-1 / 45360 + q * (1 / 3991680 - q / 518918400)))))
        m2 = 1 / 3 + q * (-1 / 10 + q * (1 / 168 + q * (-1 / 6480 + q * (1 / 443520 - q / 47174400))))
    else:
        m0, m1, m2 = _moments(a)
    t = y / k                                                                    # Hankel's series
    q = t * t
    h0, g0 = 1 - q * (_A0[2] - q * _A0[4]), -t * (_A0[1] - q * (_A0[3] - q * _A0[5]))
    h1, g1 = 1 - q * (_A1[2] - q * _A1[4]), -t * (_A1[1] - q * (_A1[3] - q * _A1[5]))
    phase, amp = k * (R + s), 0.25 * k * ds * np.sqrt(t / np.pi)
    if weight is not None:
        amp *= weight
    co, si = np.cos(phase), np.sin(phase)
    gr, gi = amp * (co + si), amp * (co - si)
    grow, veer, tip = 0.5 * half * c * y, 0.5 * k * half * half * ((1 - c * c) * y - bend * rise), half * c * (rise * y - bend)
    more, out = 1.5 * grow * grow, []
    for p, (zr, zi) in enumerate(((I[0], I[1]), (I[2], I[3]))):
        u0, u1, v0, v1, w0, w1 = P[6 * p:6 * p + 6]
        lr, li = v0 + grow * u0, v1 + grow * u1
        fr = u0 * m0 + li * m1 + (w0 + grow * v0 + more * u0 + veer * u1) * m2
        fi = u1 * m0 - lr * m1 + (w1 + grow * v1 + more * u1 - veer * u0) * m2
        er, ei = rise * fr + tip * (lr * m2 + u1 * m1), rise * fi + tip * (li * m2 - u0 * m1)
        ar, ai = zr * h0 - zi * g0, zr * g0 + zi * h0
        tr, ti = h1 * er - g1 * ei + ar * fr - ai * fi, h1 * ei + g1 * er + ar * fi + ai * fr
        out.append(np.einsum("ij,ij->i", gr, tr) - np.einsum("ij,ij->i", gi, ti) + 1j * (np.einsum("ij,ij->i", gr, ti) + np.einsum("ij,ij->i", gi, tr)))
    return np.array(out)


def _march_numpy(k, X, Z, NX, NZ, bend, s, ds, turn, inc, imp, diag, start, first, block=128):
    """Field on the ground, panel by panel from the mast outward: ``U, V, W (2, N)``."""
    N, e = len(X), np.exp(1j * k * s)
    U, V, W = start * e, np.zeros((2, N), complex), np.zeros((2, N), complex)
    U[:, first:] = 0
    geo, I = np.stack([X, Z, NX, NZ, bend, s, ds, turn]), np.stack([imp[0].real, imp[0].imag, imp[1].real, imp[1].imag])
    gap = np.diff(s)                                                             # turns of the field from panel to panel
    ahead, behind = np.exp(1j * turn[1:] * gap), np.exp(-1j * turn[:-1] * gap)

    def bow(j):
        a, b = gap[j - 1], gap[j]
        before, after = (U[:, j] - U[:, j - 1] * ahead[j - 1]) / a, (U[:, j + 1] * behind[j] - U[:, j]) / b
        V[:, j] = (b * before + a * after) / (a + b) * ds[j] / 2
        W[:, j] = (after - before) / (a + b) * ds[j] * ds[j] / 4
    for j in range(1, first - 1):
        bow(j)
    own, last, older = _nearest(k, X, Z, NX, NZ, bend, s, ds, turn, imp)
    for a in range(first, N, block):
        b, old = min(a + block, N), a - 1                                        # panels before a - 1 have both neighbours
        away = min(int(np.searchsorted(X[:old], X[a] - 25.0 / k)), old)
        known, P = np.zeros((2, b - a), complex), _reals(U[:, :old], V[:, :old], W[:, :old])
        for c in range(0, away, 512):                                            # pieces that fit in the cache
            j = slice(c, min(c + 512, away))
            for i in range(a, b, 32):
                i = slice(i, min(i + 32, b))
                known[:, i.start - a:i.stop - a] += _distant(k, X[i], Z[i], geo[:, j], I[:, j], P[:, j])

        def pairs(i, j):
            return (k, X[i, None] - X[None, j], Z[i, None] - Z[None, j], s[i, None] - s[None, j], NX[j], NZ[j], bend[j], s[j], ds[j], turn[j], imp[:, j])
        i, j = slice(a, b), slice(away, old)
        if away < old:
            known += _sum(*pairs(i, j), U[:, j], V[:, j], W[:, j])
        with np.errstate(all="ignore"):                                          # only the panels before each point are used
            K = _shares(*pairs(i, slice(old, b)))
        for i in range(a, b):
            total = known[:, i - a]
            if i - 1 > old:
                j, share = slice(old, i - 1), K[:, :, i - a, :i - 1 - old]
                total = total + [share[p, 0] @ U[p, j] + share[p, 1] @ V[p, j] + share[p, 2] @ W[p, j] for p in (0, 1)]
            U[:, i] = (inc[:, i] - total - last[:, i] * U[:, i - 1] - older[:, i] * U[:, i - 2]) / (diag[:, i] + own[:, i]) * e[i]
            bow(i - 1)
    return U, V, W


def _between(U, s, turn, j, q):
    """Cubic interpolation of the field on the ground at ``q`` in panel ``j``."""
    a = np.clip(np.where(q >= s[j], j - 1, j - 2), 0, len(s) - 4)
    out = 0
    for m in range(4):
        w = 1.0
        for n in range(4):
            if n != m:
                w = w * (q - s[a + n]) / (s[a + m] - s[a + n])
        out = out + w * U[:, a + m] * np.exp(1j * turn[j] * (q - s[a + m]))
    return out


if HAVE_NUMBA:
    @_fast
    def _pair(k, dx, dz, along, NX, NZ, bend, s, ds, turn, imp0, imp1, u0, v0, w0, u1, v1, w1):
        """One panel at one point, for the two polarizations: one term of :func:`_sum`."""
        R, half = math.sqrt(dx * dx + dz * dz), 0.5 * ds
        c, rise = (NZ * dx - NX * dz) / R, -(NX * dx + NZ * dz) / R
        near = along > 0 and along < 4 * ds and R < 5 * ds
        a = half * ((0.0 if near else k * (1 - c)) - turn)
        if abs(a) < 0.3:
            a2 = a * a
            m0, m1, m2 = 1 - a2 / 6 * (1 - a2 / 20), a / 3 * (1 - a2 / 10 * (1 - a2 / 28)), 1 / 3 - a2 / 10 * (1 - a2 / 16.8)
        else:
            m0 = math.sin(a) / a
            m1 = (m0 - math.cos(a)) / a
            m2 = m0 - 2 * m1 / a
        h0, h1 = _h01(k * R)
        ph = k * (R + s)
        g = 0.25 * k * ds * complex(math.cos(ph), -math.sin(ph))
        grow, veer = half * c / R, 0.5j * k * half * half * ((1 - c * c) / R - bend * rise)
        tip, more = half * c * (rise / R - bend), 0.375 * grow * grow - veer
        s0, s1 = v0 + 0.5 * grow * u0, v1 + 0.5 * grow * u1
        f0 = u0 * m0 - 1j * s0 * m1 + (w0 + 0.5 * grow * v0 + more * u0) * m2
        f1 = u1 * m0 - 1j * s1 * m1 + (w1 + 0.5 * grow * v1 + more * u1) * m2
        b0 = -1j * h1 * (rise * f0 + tip * (s0 * m2 - 1j * u0 * m1))
        b1 = -1j * h1 * (rise * f1 + tip * (s1 * m2 - 1j * u1 * m1))
        if near:                                                                  # exact mean and slope of the kernel
            hi, lo = k * (along + half), k * (along - half)
            p0, p1 = _h01(hi)
            q0, q1 = _h01(lo)
            F1, F0 = hi * (p0 - 1j * p1), lo * (q0 - 1j * q1)
            mean = (F1 - F0) / (k * ds)
            lean = 6 / ds * (along * mean - (hi * p1 + hi * F1 - lo * q1 - lo * F0) / (3 * k * k * ds))
            bow, n2, n3, n4 = 0.375 * grow * grow * h0, m2 - m0 / 3, a * (4 / 45 - 0.0127 * a * a), 4 / 45 - 0.0381 * a * a       # and its bow
            return (g * (b0 + imp0 * (mean * (u0 * m0 - 1j * v0 * m1 + (w0 - veer * u0) * m2) + lean * (v0 * m2 - 1j * u0 * m1)
                                      + bow * (u0 * n2 - 1j * v0 * n3 + w0 * n4))),
                    g * (b1 + imp1 * (mean * (u1 * m0 - 1j * v1 * m1 + (w1 - veer * u1) * m2) + lean * (v1 * m2 - 1j * u1 * m1)
                                      + bow * (u1 * n2 - 1j * v1 * n3 + w1 * n4))))
        return g * (b0 + imp0 * h0 * f0), g * (b1 + imp1 * h0 * f1)

    @njit(cache=True, fastmath=True, error_model="numpy")
    def _sweep(k, x, z, first, count, geo, I, P, weight):
        """:func:`_sum` for one point more than four wavelengths from all panels, written
        so that the compiler can work on several panels at a time."""
        X, Z, NX, NZ, bend, s, ds, turn = geo[0], geo[1], geo[2], geo[3], geo[4], geo[5], geo[6], geo[7]
        ar, ai, br, bi = I[0], I[1], I[2], I[3]
        u0, u1, v0, v1, w0, w1 = P[0], P[1], P[2], P[3], P[4], P[5]                 # real and imaginary parts, upright
        p0, p1, q0, q1, o0, o1 = P[6], P[7], P[8], P[9], P[10], P[11]               # and level
        A2, A4, A1, A3, A5 = _A0[2], _A0[4], _A0[1], _A0[3], _A0[5]
        B2, B4, B1, B3, B5 = _A1[2], _A1[4], _A1[1], _A1[3], _A1[5]
        s0, s1, s2, s3 = 0.0, 0.0, 0.0, 0.0
        for m in range(count):
            j = np.uint64(first + m)
            dx, dz = x - X[j], z - Z[j]
            R = math.sqrt(dx * dx + dz * dz)
            y = 1.0 / R
            c, rise, half = (NZ[j] * dx - NX[j] * dz) * y, -(NX[j] * dx + NZ[j] * dz) * y, 0.5 * ds[j]
            a = half * (k * (1 - c) - turn[j])
            a2 = a * a
            t = a / (2 * math.pi)                                                 # sine and cosine of a, then the three means
            t = (t - np.floor(t + 0.5)) * math.pi
            tt = t * t
            sn = t * (1 + tt * (-1 / 6 + tt * (1 / 120 + tt * (-1 / 5040 + tt * (1 / 362880 + tt * (-1 / 39916800 + tt / 6227020800))))))
            cs = 1 + tt * (-0.5 + tt * (1 / 24 + tt * (-1 / 720 + tt * (1 / 40320 + tt * (-1 / 3628800 + tt * (1 / 479001600 - tt / 87178291200))))))
            si, co = 2 * sn * cs, cs * cs - sn * sn
            safe = a if a2 > 0.36 else 1.0
            e0 = si / safe
            e1 = (e0 - co) / safe
            m0 = e0 if a2 > 0.36 else 1 + a2 * (-1 / 6 + a2 * (1 / 120 + a2 * (-1 / 5040 + a2 / 362880)))
            m1 = e1 if a2 > 0.36 else a * (1 / 3 + a2 * (-1 / 30 + a2 * (1 / 840 + a2 * (-1 / 45360 + a2 / 3991680))))
            m2 = e0 - 2 * e1 / safe if a2 > 0.36 else 1 / 3 + a2 * (-1 / 10 + a2 * (1 / 168 + a2 * (-1 / 6480 + a2 / 443520)))
            t = y / k                                                             # Hankel's series
            tt = t * t
            h0, g0 = 1 - tt * (A2 - tt * A4), -t * (A1 - tt * (A3 - tt * A5))
            h1, g1 = 1 - tt * (B2 - tt * B4), -t * (B1 - tt * (B3 - tt * B5))
            amp = 0.25 * k * ds[j] * math.sqrt(t / math.pi) * weight[j]
            t = k * (R + s[j]) / (2 * math.pi)                                    # exp(-jk(R + s)) (1 + j)
            t = (t - np.floor(t + 0.5)) * math.pi
            tt = t * t
            sn = t * (1 + tt * (-1 / 6 + tt * (1 / 120 + tt * (-1 / 5040 + tt * (1 / 362880 + tt * (-1 / 39916800 + tt / 6227020800))))))
            cs = 1 + tt * (-0.5 + tt * (1 / 24 + tt * (-1 / 720 + tt * (1 / 40320 + tt * (-1 / 3628800 + tt * (1 / 479001600 - tt / 87178291200))))))
            si, co = 2 * sn * cs, cs * cs - sn * sn
            gr, gi = amp * (co + si), amp * (co - si)
            grow, veer, tip = 0.5 * half * c * y, 0.5 * k * half * half * ((1 - c * c) * y - bend[j] * rise), half * c * (rise * y - bend[j])
            more = 1.5 * grow * grow
            # upright
            lr, li = v0[j] + grow * u0[j], v1[j] + grow * u1[j]
            fr = u0[j] * m0 + li * m1 + (w0[j] + grow * v0[j] + more * u0[j] + veer * u1[j]) * m2
            fi = u1[j] * m0 - lr * m1 + (w1[j] + grow * v1[j] + more * u1[j] - veer * u0[j]) * m2
            er, ei = rise * fr + tip * (lr * m2 + u1[j] * m1), rise * fi + tip * (li * m2 - u0[j] * m1)
            zr, zi = ar[j] * h0 - ai[j] * g0, ar[j] * g0 + ai[j] * h0
            tr, ti = h1 * er - g1 * ei + zr * fr - zi * fi, h1 * ei + g1 * er + zr * fi + zi * fr
            s0 += gr * tr - gi * ti
            s1 += gr * ti + gi * tr
            # level
            lr, li = q0[j] + grow * p0[j], q1[j] + grow * p1[j]
            fr = p0[j] * m0 + li * m1 + (o0[j] + grow * q0[j] + more * p0[j] + veer * p1[j]) * m2
            fi = p1[j] * m0 - lr * m1 + (o1[j] + grow * q1[j] + more * p1[j] - veer * p0[j]) * m2
            er, ei = rise * fr + tip * (lr * m2 + p1[j] * m1), rise * fi + tip * (li * m2 - p0[j] * m1)
            zr, zi = br[j] * h0 - bi[j] * g0, br[j] * g0 + bi[j] * h0
            tr, ti = h1 * er - g1 * ei + zr * fr - zi * fi, h1 * ei + g1 * er + zr * fi + zi * fr
            s2 += gr * tr - gi * ti
            s3 += gr * ti + gi * tr
        return complex(s0, s1), complex(s2, s3)

    @njit(cache=True, fastmath=True)
    def _parts(U, V, W, P, j):
        for p in range(2):
            for m, f in ((0, U), (2, V), (4, W)):
                P[6 * p + m, j], P[6 * p + m + 1, j] = f[p, j].real, f[p, j].imag

    @njit(cache=True, parallel=True, fastmath=True)
    def _march_numba(k, X, Z, NX, NZ, bend, s, ds, turn, inc, imp, diag, start, first, block):
        N = len(X)
        U, V, W = np.zeros((2, N), np.complex128), np.zeros((2, N), np.complex128), np.zeros((2, N), np.complex128)
        geo, P, I, ones = np.empty((8, N)), np.zeros((12, N)), np.empty((4, N)), np.ones(N)
        for j in range(N):
            geo[0, j], geo[1, j], geo[2, j], geo[3, j], geo[4, j], geo[5, j], geo[6, j], geo[7, j] = X[j], Z[j], NX[j], NZ[j], bend[j], s[j], ds[j], turn[j]
            I[0, j], I[1, j], I[2, j], I[3, j] = imp[0, j].real, imp[0, j].imag, imp[1, j].real, imp[1, j].imag
        for i in range(first):
            t = complex(math.cos(k * s[i]), math.sin(k * s[i]))
            U[0, i], U[1, i] = start[0, i] * t, start[1, i] * t
        for i in range(first):
            if 0 < i < first - 1:
                _bow(s, ds, turn, U, V, W, i)
            _parts(U, V, W, P, i)
        group, chunk, away, w = 16, 1024, 25.0 / k, np.empty((2, 3), np.complex128)
        for a in range(first, N, block):
            b, old = min(a + block, N), a - 1                                     # panels before a - 1 have both neighbours
            known = np.zeros((2, b - a), np.complex128)
            for t in prange((b - a + group - 1) // group):
                i0, i1 = a + t * group, min(a + (t + 1) * group, b)
                for c in range(0, old, chunk):                                    # few panels at a time stay in the cache
                    end = min(c + chunk, old)
                    for i in range(i0, i1):
                        near = end
                        while near > c and X[i] - X[near - 1] < away:
                            near -= 1
                        u, v = _sweep(k, X[i], Z[i], c, near - c, geo, I, P, ones)
                        for j in range(near, end):
                            p, q = _pair(k, X[i] - X[j], Z[i] - Z[j], s[i] - s[j], NX[j], NZ[j], bend[j], s[j], ds[j], turn[j], imp[0, j], imp[1, j],
                                         U[0, j], V[0, j], W[0, j], U[1, j], V[1, j], W[1, j])
                            u += p
                            v += q
                        known[0, i - a] += u
                        known[1, i - a] += v
            for i in range(a, b):
                u, v = known[0, i - a], known[1, i - a]
                for j in range(old, i - 1):
                    p, q = _pair(k, X[i] - X[j], Z[i] - Z[j], s[i] - s[j], NX[j], NZ[j], bend[j], s[j], ds[j], turn[j], imp[0, j], imp[1, j],
                                 U[0, j], V[0, j], W[0, j], U[1, j], V[1, j], W[1, j])
                    u += p
                    v += q
                _last(k, X, Z, NX, NZ, bend, s, ds, turn, imp, i, w)
                t = complex(math.cos(k * s[i]), math.sin(k * s[i]))
                U[0, i] = (inc[0, i] - u - w[0, 1] * U[0, i - 1] - w[0, 2] * U[0, i - 2]) / (diag[0, i] + w[0, 0]) * t
                U[1, i] = (inc[1, i] - v - w[1, 1] * U[1, i - 1] - w[1, 2] * U[1, i - 2]) / (diag[1, i] + w[1, 0]) * t
                _bow(s, ds, turn, U, V, W, i - 1)
                _parts(U, V, W, P, i - 1)
        return U, V, W

    @njit(cache=True, parallel=True, fastmath=True)
    def _radiate_numba(k, X, Z, NX, NZ, bend, s, ds, r1, turn, imp, U, V, W, xr, zr, reach, foot, taper, fine):
        """Sum over the ground for points in the air; long panels are divided."""
        N, M = len(X), len(xr)
        out = np.zeros((2, M), np.complex128)
        geo, P, I = np.empty((8, N)), np.zeros((12, N)), np.empty((4, N))
        for j in range(N):
            geo[0, j], geo[1, j], geo[2, j], geo[3, j], geo[4, j], geo[5, j], geo[6, j], geo[7, j] = X[j], Z[j], NX[j], NZ[j], bend[j], s[j], ds[j], turn[j]
            I[0, j], I[1, j], I[2, j], I[3, j] = imp[0, j].real, imp[0, j].imag, imp[1, j].real, imp[1, j].imag
            _parts(U, V, W, P, j)
        for m in prange(M):
            end, last = foot[m] + taper, 0
            weight, pieces = np.empty(N), np.empty(N, np.int64)
            for j in range(N):
                lo = s[j] - ds[j] / 2
                if lo >= end:
                    break
                last = j + 1
                dx, dz = xr[m] - X[j], zr[m] - Z[j]
                R = math.sqrt(dx * dx + dz * dz) + 1e-300
                veer = ds[j] * abs(NX[j] * dx + NZ[j] * dz) / R / max(R - ds[j] / 2, 1e-3 * ds[j])     # change of direction over the panel
                n = int(math.ceil(k * ds[j] * min(veer, 2.0) / fine))
                if R < 2 * ds[j]:
                    n = max(n, int(math.ceil(4 * ds[j] / max(R - ds[j] / 2, 0.1 / k))))
                pieces[j] = min(max(n, 4 if lo + ds[j] > foot[m] else 1), 4000)
                weight[j] = math.sqrt(reach[m] / (r1[j] + R)) if reach[m] > 0 else 1.0
                if pieces[j] == 1 and k * R > 25.0:
                    pieces[j] = 0
            spread = weight.copy()
            for j in range(last):
                if pieces[j] > 0:
                    weight[j] = 0.0
            u, v = _sweep(k, xr[m], zr[m], 0, last, geo, I, P, weight)
            for j in range(last):
                n = pieces[j]
                if n == 0:
                    continue
                if n == 1:
                    p, w = _pair(k, xr[m] - X[j], zr[m] - Z[j], 0.0, NX[j], NZ[j], bend[j], s[j], ds[j], turn[j], imp[0, j], imp[1, j],
                                 U[0, j], V[0, j], W[0, j], U[1, j], V[1, j], W[1, j])
                    u += p * spread[j]
                    v += w * spread[j]
                    continue
                lo = s[j] - ds[j] / 2
                h, tx, tz, b = ds[j] / n, NZ[j], -NX[j], bend[j]
                for q in range(n):
                    t = lo + (q + 0.5) * h - s[j]
                    at = s[j] + t
                    if at >= end:
                        break
                    win = math.cos(0.5 * math.pi * (at - foot[m]) / taper) ** 2 if at > foot[m] else 1.0
                    a = min(max(j - 1 if t >= 0 else j - 2, 0), N - 4)                 # cubic interpolation, as in _between
                    f0, f1 = 0j, 0j
                    for c in range(a, a + 4):
                        w0 = 1.0
                        for d in range(a, a + 4):
                            if d != c:
                                w0 *= (at - s[d]) / (s[c] - s[d])
                        ph = turn[j] * (at - s[c])
                        e = w0 * complex(math.cos(ph), math.sin(ph))
                        f0 += e * U[0, c]
                        f1 += e * U[1, c]
                    e = win * complex(math.cos(turn[j] * t), math.sin(turn[j] * t)) / n
                    o = 2 * t / ds[j]
                    ca, sa, drop = 1 - 0.5 * (b * t) ** 2, b * t, b * t * t / 2            # the ground bends
                    p, w = _pair(k, xr[m] - X[j] - tx * t + NX[j] * drop, zr[m] - Z[j] - tz * t + NZ[j] * drop, 0.0,
                                 NX[j] * ca + tx * sa, NZ[j] * ca + tz * sa, b, at, h, turn[j], imp[0, j], imp[1, j],
                                 f0 * win, (V[0, j] + 2 * W[0, j] * o) * e, W[0, j] / n * e,
                                 f1 * win, (V[1, j] + 2 * W[1, j] * o) * e, W[1, j] / n * e)
                    u += p * spread[j]
                    v += w * spread[j]
            out[0, m], out[1, m] = u, v
        return out


class TerrainWave:
    """The wave of one antenna over a slice of ground.

    ``x, z``: distances (m, increasing) and heights of the ground above the level
    surface. The antenna stands at ``x = position`` (default 0), ``height`` metres
    above the ground. ``ground``: a :class:`~propagon.fullwave.ground.LayeredGround`,
    a material (name or object), a complex permittivity, or a list ``[(from_x,
    ground), ...]`` when it changes along the way. ``radius``: radius of the planet
    in m (``None``: flat); with air, multiply it by the usual factor (4/3 on Earth).
    ``smooth=False`` keeps the corners between the points of the profile.
    ``detail``: size of the pieces of ground in periods of the interference on it. With
    the default, places that lose 60 dB more than in free space are right to about 1 dB,
    and those that lose 70 dB to about 3 dB. ``0.075`` reaches 10 dB further, ``0.2``
    (for fast maps) 10 dB less. ``elements``: ``(height, weight)`` of several sources
    around the antenna's middle, for an upright array. ``length``: solve only up to
    this distance.
    ``roughness``: standard deviation in m of the height of stones and ripples too
    small for the profile; they weaken the wave that the ground mirrors (Rayleigh).
    """

    def __init__(self, x, z, fc: float, height: float, ground="medium-dry-ground", radius: float | None = None,
                 position: float = 0.0, smooth: bool = True, detail: float = 0.15, elements=((0.0, 1.0),), length: float | None = None,
                 roughness: float = 0.0):
        self.fc, self.height = float(fc), float(height)
        self.k = 2 * np.pi * self.fc / SPEED_OF_LIGHT
        self.wavelength = SPEED_OF_LIGHT / self.fc
        self.radius, self.position, self.detail = radius, float(position), float(detail)
        self.elements, self.roughness = tuple(elements), float(roughness)
        x, z = np.asarray(x, float), np.asarray(z, float)
        if x.ndim != 1 or x.shape != z.shape or len(x) < 2 or np.any(np.diff(x) <= 0):
            raise ValueError("x and z are lists of the same length, x increasing")
        if not x[0] <= position < x[-1]:
            raise ValueError("the antenna must stand on the profile")
        if height <= 0:
            raise ValueError("the antenna must be above the ground")
        self.end = min(x[-1], position + length) if length else x[-1]
        self._x, self._z, self.smooth = x, z, smooth
        self._curve = smooth_profile(x, z) if smooth else self._corners(x, z)
        self.ground = ground
        self._panels()
        self._solve()

    # ---- geometry -----------------------------------------------------------------
    @staticmethod
    def _corners(x, z):
        m = np.diff(z) / np.diff(x)

        def at(q):
            i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(m) - 1)
            return z[i] + m[i] * (q - x[i]), m[i], 0 * m[i]
        return at

    def _plane(self, x, z):
        """Flat coordinates of a place ``x`` along a round planet and ``z`` above its level."""
        x, z = np.asarray(x, float) - self.position, np.asarray(z, float)
        if not self.radius:
            return x, z
        a = x / self.radius
        return (self.radius + z) * np.sin(a), z * np.cos(a) - 2 * self.radius * np.sin(a / 2) ** 2

    def surface(self, x):
        """Height of the smoothed ground at ``x``."""
        return self._curve(np.asarray(x, float))[0]

    def _panels(self):
        lam, p = self.wavelength, self.position
        before = min(p - self._x[0], 4 * lam + 1.0 * self.height) if self._x[0] < p else 0.0
        a, b = p - max(before, 4 * lam), self.end
        # angles between the ground and the lowest and highest waves, at the points of the profile and between them
        nodes = self._x[(self._x > a) & (self._x < b)]
        q = np.unique(np.r_[a, b, nodes, (nodes[1:] + nodes[:-1]) / 2, np.linspace(a, b, 401), p + np.geomspace(0.02, 30, 60) * self.height])
        q = q[(q >= a) & (q <= b)]
        z, m, c = self._ends(q)
        X, Z = self._plane(q, z)
        xs, zs = self._plane(p, float(self.surface(p)) + self.height)
        tilt = np.arctan(m) - (((q - p) / self.radius) if self.radius else 0.0)
        back = np.maximum(_horizon(X, Z), np.arctan2(zs - Z, np.maximum(np.abs(X - xs), 1e-9)))
        ahead = _horizon(-X[::-1], Z[::-1])[::-1]
        up_b, up_f = np.clip(back + tilt, 0, np.pi / 2), np.clip(ahead - tilt, 0, np.pi / 2)
        up_b = np.where(q < p, np.pi - np.clip(np.arctan2(zs - Z, np.abs(X - xs)) - tilt, 0, np.pi / 2), up_b)
        rate = (1 - np.cos(up_b)) + (1 - np.cos(up_f))
        width = self.detail * lam / np.maximum(rate, 1e-12)
        dist = np.hypot(X - xs, Z - zs)
        width = np.minimum(width, 0.4 * self.detail * dist)
        rho = (1 + m * m) ** 1.5 / np.maximum(np.abs(c) + (1 / self.radius if self.radius else 0.0), 1e-12)
        width = np.minimum(width, 0.53 * self.detail * (lam * rho ** 2 / np.pi) ** (1 / 3))
        rough = np.ptp(self._z) > 1e-6 * (b - a)
        if rough:
            gap = np.interp(q, (self._x[1:] + self._x[:-1]) / 2, np.diff(self._x))
            width = np.minimum(width, 0.5 * gap)
        sharp = self._x[1:-1][np.abs(np.diff(np.arctan(np.diff(self._z) / np.diff(self._x)))) > 0.05] if not self.smooth else np.zeros(0)
        sharp = sharp[(sharp > a) & (sharp < b)]                                    # corners: short panels next to them
        if len(sharp):
            i = np.clip(np.searchsorted(sharp, q), 1, len(sharp) - 1) if len(sharp) > 1 else np.zeros(len(q), int)
            width = np.minimum(width, 0.2 * np.minimum(np.abs(q - sharp[i]), np.abs(q - sharp[i - 1])))
        width = np.maximum(width, 0.05 * lam)
        for i in range(1, len(q)):                                                 # neighbours differ by little
            width[i] = min(width[i], width[i - 1] + self.detail / 3 * (q[i] - q[i - 1]))
        for i in range(len(q) - 2, -1, -1):
            width[i] = min(width[i], width[i + 1] + self.detail / 3 * (q[i + 1] - q[i]))
        arc = np.sqrt(1 + m * m)
        dens = np.r_[0, np.cumsum(0.5 * (arc[1:] / width[1:] + arc[:-1] / width[:-1]) * np.diff(q))]
        N = max(int(np.ceil(dens[-1])), 8)
        edge = np.interp(np.linspace(0, dens[-1], N + 1), dens, q)
        if len(sharp):                                                             # and panel ends on them
            near = np.searchsorted(edge, sharp)
            near -= sharp - edge[near - 1] < edge[near] - sharp
            edge[near] = sharp
        g, w = np.array([-np.sqrt(0.6), 0, np.sqrt(0.6)]), np.array([5, 8, 5]) / 18
        half = np.diff(edge) / 2
        zz, mm, _ = self._ends((edge[1:] + edge[:-1])[:, None] / 2 + half[:, None] * g)
        self.ds = 2 * half * (np.sqrt(1 + mm ** 2) @ w)                             # length along the ground
        if self.radius:
            self.ds = self.ds * (1 + zz.mean(1) / self.radius)
        self.edge = np.r_[0, np.cumsum(self.ds)]
        self.s = (self.edge[1:] + self.edge[:-1]) / 2
        self.x = (edge[1:] + edge[:-1]) / 2
        z, m, c = self._ends(self.x)
        self.z = z
        self.X, self.Z = self._plane(self.x, z)
        self.tilt = np.arctan(m) - ((self.x - p) / self.radius if self.radius else 0.0)
        self.NX, self.NZ = -np.sin(self.tilt), np.cos(self.tilt)
        self.bend = -c / (1 + m * m) ** 1.5 + (1 / self.radius if self.radius else 0.0)
        self.source = (float(xs), float(zs))
        self.arrive = np.interp(self.x, q, up_b)
        self.r1 = np.hypot(self.X - xs, self.Z - zs)
        self.panels = N

    def _ends(self, q):
        """The curve, continued level beyond its ends."""
        z, m, c = self._curve(np.clip(q, self._x[0], self._x[-1]))
        out = (q < self._x[0]) | (q > self._x[-1])
        return z, np.where(out, 0.0, m), np.where(out, 0.0, c)

    def _impedance(self):
        """Surface impedance for upright and admittance for level polarization on every panel."""
        zones = self.ground if isinstance(self.ground, list) else [(-np.inf, self.ground)]
        out = np.empty((2, self.panels), complex)
        start = [z[0] for z in zones]
        which = np.clip(np.searchsorted(start, self.x, side="right") - 1, 0, len(zones) - 1)
        for i, (_, g) in enumerate(zones):
            if not isinstance(g, LayeredGround):
                g = LayeredGround([(g, None)])
            sel = which == i
            if sel.any():
                deg = np.linspace(0.02, 90, 46)
                v, h = g.impedance(self.fc, deg)
                if self.roughness > 0:                                             # the mirrored wave loses exp(-2 (k sigma sin)^2)
                    up = np.sin(np.radians(deg))
                    weak = np.exp(-2 * (self.k * self.roughness * up) ** 2)
                    v, h = (up * (y + up - (up - y) * weak) / (y + up + (up - y) * weak) for y in (v, h))
                a = np.degrees(np.clip(np.minimum(self.arrive[sel], np.pi - self.arrive[sel]), np.radians(0.02), np.pi / 2))
                for row, y in zip(out, (v, h)):
                    row[sel] = np.interp(a, deg, y.real) + 1j * np.interp(a, deg, y.imag)
        return out

    def _send(self, X, Z):
        """The antenna's field in the slice, without ground."""
        out = 0
        for dz, weight in self.elements:
            r = np.hypot(X - self.source[0], Z - self.source[1] - dz)
            out = out + weight * _hankel(self.k * r)[0] * np.exp(-1j * self.k * r)
        return out

    # ---- solution -----------------------------------------------------------------
    def _solve(self):
        k = self.k
        self.imp = self._impedance()
        inc = np.stack([self._send(self.X, self.Z)] * 2)
        # behind the mast the wave runs away from the receiver: its local reflection is enough there
        first = max(int(np.searchsorted(self.x, self.position)), 2)
        dx, dz = self.X[:first] - self.source[0], self.Z[:first] - self.source[1]
        down = np.maximum(-(self.NX[:first] * dx + self.NZ[:first] * dz) / self.r1[:first], 0)
        window = np.sin(0.5 * np.pi * np.clip(self.edge[1:first + 1] / max(self.edge[first], 1e-9), 0, 1)) ** 2
        start = np.zeros((2, self.panels), complex)
        start[:, :first] = 2 * down / (down + self.imp[:, :first]) * inc[:, :first] * window
        up = np.clip(self.arrive, 1e-9, np.pi - 1e-9)
        self.turn = k * (1 - np.cos(up))                                         # how fast the field times exp(jks) turns
        ahead = 2 / np.pi * up / np.sin(up)                                      # the ground just beyond each point
        diag = 0.5 + self.imp * ahead / 4
        march = _march_numba if HAVE_NUMBA else _march_numpy
        self._U, self._V, self._W = march(k, self.X, self.Z, self.NX, self.NZ, self.bend, self.s, self.ds, self.turn, inc, self.imp, diag, start, first, 128)

    def _radiate_numpy(self, xr, zr, reach, foot, taper, fine):
        """The same sum as the compiled one: far panels for many points at once, the others one point at a time."""
        k, s, ds, out = self.k, self.s, self.ds, np.zeros((2, len(xr)), complex)
        TX, TZ, start = self.NZ, -self.NX, s - ds / 2
        geo, I = np.stack([self.X, self.Z, self.NX, self.NZ, self.bend, s, ds, self.turn]), np.stack([q for p in self.imp for q in (p.real, p.imag)])
        P, order, left = _reals(self._U, self._V, self._W), np.argsort(foot, kind="stable"), {}
        for a in range(0, len(xr), 32):
            m = order[a:a + 32]
            count, rest = int(np.searchsorted(start, foot[m].max() + taper)), []
            for c in range(0, count, 512):
                j = slice(c, min(c + 512, count))
                dx, dz, d = xr[m, None] - self.X[j], zr[m, None] - self.Z[j], ds[j]
                R = np.sqrt(dx * dx + dz * dz)
                far = (k * R > 25) & (R > 2 * d) & (s[j] + d / 2 <= foot[m, None]) & (k * d * d * np.abs(self.NX[j] * dx + self.NZ[j] * dz) <= fine * R * (R - d / 2))
                weight = np.where(far, np.where(reach[m, None] > 0, np.sqrt(reach[m, None] / (self.r1[j] + R)), 1.0), 0.0)
                out[:, m] += _distant(k, xr[m], zr[m], geo[:, j], I[:, j], P[:, j], weight)
                rest.append(~far & (start[j] < foot[m, None] + taper))
            left.update(zip(m.tolist(), (np.nonzero(q)[0] for q in np.concatenate(rest, 1))))
        for m, use in left.items():
            end = foot[m] + taper
            if not len(use):
                continue
            d, dx, dz = ds[use], xr[m] - self.X[use], zr[m] - self.Z[use]
            R = np.hypot(dx, dz) + 1e-300
            veer = d * np.abs(self.NX[use] * dx + self.NZ[use] * dz) / R / np.maximum(R - d / 2, 1e-3 * d)
            n = np.ceil(k * d * np.minimum(veer, 2.0) / fine)
            n = np.where(R < 2 * d, np.maximum(n, np.ceil(4 * d / np.maximum(R - d / 2, 0.1 / k))), n)
            n = np.clip(np.where(s[use] + d / 2 > foot[m], np.maximum(n, 4), n), 1, 4000).astype(int)
            spread = np.sqrt(reach[m] / (self.r1[use] + R)) if reach[m] > 0 else np.ones(len(use))
            j, parts, spread = np.repeat(use, n), np.repeat(n, n), np.repeat(spread, n)
            h = ds[j] / parts
            t = (np.arange(len(j)) - np.repeat(np.cumsum(n) - n, n) + 0.5) * h - ds[j] / 2
            keep = (s[j] + t < end) | (parts == 1)
            j, parts, spread, h, t = j[keep], parts[keep], spread[keep], h[keep], t[keep]
            o, b, at, one = 2 * t / ds[j], self.bend[j], s[j] + t, parts == 1
            win = np.where((at > foot[m]) & ~one, np.cos(0.5 * np.pi * np.clip((at - foot[m]) / taper, 0, 1)) ** 2, 1.0)
            f = np.where(one, self._U[:, j], _between(self._U, s, self.turn, j, at)) * win
            e = win * np.exp(1j * self.turn[j] * t) / parts
            ca, sa, drop = 1 - 0.5 * (b * t) ** 2, b * t, b * t * t / 2                    # the ground bends
            out[:, m] += _sum(k, (xr[m] - self.X[j] - TX[j] * t + self.NX[j] * drop)[None], (zr[m] - self.Z[j] - TZ[j] * t + self.NZ[j] * drop)[None],
                              np.full((1, len(j)), np.inf), self.NX[j] * ca + TX[j] * sa, self.NZ[j] * ca + TZ[j] * sa, b, at, h, self.turn[j],
                              self.imp[:, j], f, (self._V[:, j] + 2 * self._W[:, j] * o) * e, self._W[:, j] / parts * e, spread)[:, 0]
        return out

    def field(self, x, height, pol: str = "vertical", above: str = "ground"):
        """Complex field at distance ``x`` and ``height`` over the field at the same
        place in empty space (1: free space, 0: nothing arrives). ``above="level"``
        measures the height from the level surface instead of the ground. Upright
        polarization compares the magnetic field across the slice, level the electric."""
        x, h = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(height, float)))
        shape, x, h = x.shape, x.ravel(), h.ravel()
        if np.any(x > self._x[-1] + 1e-6) or np.any(x <= self.position):
            raise ValueError("the place must be between the antenna and the end of the profile")
        z = h + self.surface(x) if above == "ground" else h
        out = self._radiate(x, z)[{"vertical": 0, "horizontal": 1}[pol]]
        return out.reshape(shape)

    def _radiate(self, x, z):
        xr, zr = self._plane(x, z)
        foot, taper = np.interp(x, self.x, self.s), 4 * self.wavelength           # the ground beyond the point fades out
        return self._collect(xr, zr, self.visible(x, z), foot, taper)

    def beyond(self, x, z):
        """Field over that in empty space at places far above or beyond the end of the profile, such as a satellite:
        ``(2, N)``, upright and level polarization. ``x, z``: straight coordinates in m, ``z`` up at the antenna,
        with heights counted as those of the profile. The last fifth of the ground fades out."""
        x, z = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float)))
        taper = 0.2 * float(self.s[-1] - np.interp(self.position, self.x, self.s))
        rise = np.arctan2(z - self.source[1], x - self.source[0])
        return self._collect(x.astype(float), z.astype(float), rise > self.horizon, np.full(x.shape, self.edge[-1] - taper), taper)

    def sky(self, elevation, pol: str = "vertical"):
        """Field sent to the sky at ``elevation`` degrees above the level of the antenna, over that of the antenna
        alone: hills on the horizon and waves off the ground shape the pattern. Works for ground that reaches a few times further than
        ``height / tan(elevation)``."""
        e, far = np.radians(np.atleast_1d(np.asarray(elevation, float))), 1e4 * (self.end - self.position)
        out = self.beyond(self.source[0] + far * np.cos(e), self.source[1] + far * np.sin(e))[{"vertical": 0, "horizontal": 1}[pol]]
        return out.reshape(np.shape(elevation))

    @property
    def horizon(self) -> float:
        """Elevation angle in radians of the highest ground ahead, seen from the antenna."""
        ahead = self.x > self.position
        return float(np.max(np.arctan2(self.Z[ahead] - self.source[1], self.X[ahead] - self.source[0])))

    def _collect(self, xr, zr, seen, foot, taper):
        """Field over free space at places given in plane coordinates, with the ground up to ``foot + taper``."""
        r0 = np.hypot(xr - self.source[0], zr - self.source[1])
        # waves spread sideways with the length of their way; behind a crest all ways are as long as the direct one
        reach = np.where(seen, r0, 0.0)
        if HAVE_NUMBA:
            back = _radiate_numba(self.k, self.X, self.Z, self.NX, self.NZ, self.bend, self.s, self.ds, self.r1, self.turn, self.imp, self._U, self._V,
                                  self._W, np.ascontiguousarray(xr), np.ascontiguousarray(zr), reach, np.ascontiguousarray(foot), taper, 0.7)
        else:
            back = self._radiate_numpy(xr, zr, reach, foot, taper, 0.7)
        alone = sum(weight for _, weight in self.elements) * _hankel(self.k * r0)[0] * np.exp(-1j * self.k * r0)
        return (self._send(xr, zr) - back) / alone

    def visible(self, x, z):
        """Whether the antenna sees the places ``x`` at the heights ``z`` above the level surface."""
        x, z = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float)))
        X, Z = self._plane(x, z)
        ahead = self.x > self.position
        up = np.maximum.accumulate((self.Z[ahead] - self.source[1]) / (self.X[ahead] - self.source[0]))
        i = np.searchsorted(self.x[ahead], x) - 1
        return (i < 0) | (Z - self.source[1] >= up[np.maximum(i, 0)] * (X - self.source[0]))           # at and behind the mast nothing is hidden

    def loss_db(self, x, height, pol: str = "vertical", above: str = "ground"):
        """Extra loss in dB over free space."""
        return -20 * np.log10(np.maximum(np.abs(self.field(x, height, pol, above)), 1e-15))

    def path_gain_db(self, x, height, pol: str = "vertical", above: str = "ground"):
        """Path gain in dB between antennas without gain."""
        x = np.atleast_1d(np.asarray(x, float))
        z = np.asarray(height, float) + (self.surface(x) if above == "ground" else 0.0)
        X, Z = self._plane(x, z)
        r0 = np.hypot(X - self.source[0], Z - self.source[1])
        return 20 * np.log10(self.wavelength / (4 * np.pi * r0)) - self.loss_db(x, height, pol, above)

    def picture(self, x, z, pol: str = "vertical"):
        """Field over free space on a grid ``(len(z), len(x))``; ``z`` above the
        level surface. NaN inside the ground."""
        x, z = np.asarray(x, float), np.asarray(z, float)
        XX, ZZ = np.meshgrid(x, z)
        ok = ZZ > self.surface(XX) + 0.02 * self.wavelength
        out = np.full(XX.shape, np.nan, complex)
        out[ok] = self._radiate(XX[ok], ZZ[ok])[{"vertical": 0, "horizontal": 1}[pol]]
        return out
