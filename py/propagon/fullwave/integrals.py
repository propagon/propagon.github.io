"""Integrals of the free-space Green's function over flat triangles.

``G = exp(-j k R) / (4 pi R)`` with the time convention ``exp(j w t)``. For a
source triangle ``T'`` and an observation point ``r`` the solver needs

* ``g0 = int G dS'``,
* ``g1 = int G r' dS'`` and
* ``gg = int grad G dS'`` (gradient with respect to ``r``).

Far away, a three-point rule is enough. Close by, the static part
``1 / (4 pi R)`` is integrated in closed form (Wilton et al., "Potential
integrals for uniform and linear source distributions on polygonal and
polyhedral domains", IEEE Trans. Antennas Propag. 32(3), 1984) and only the
smooth remainder is integrated numerically.
"""
from __future__ import annotations

import numpy as np

__all__ = ["RULES", "triangle_points", "inner_far", "inner_near", "static_integrals"]


def _perm(w, a, b):
    return [(w, (a, b, b)), (w, (b, a, b)), (w, (b, b, a))]


# symmetric Gauss rules on the triangle (Dunavant 1985): weights sum to one
_a7, _b7 = (6 - np.sqrt(15)) / 21, (6 + np.sqrt(15)) / 21
_w7a, _w7b = (155 - np.sqrt(15)) / 1200, (155 + np.sqrt(15)) / 1200
_R = {
    1: [(1.0, (1 / 3, 1 / 3, 1 / 3))],
    3: _perm(1 / 3, 2 / 3, 1 / 6),
    7: [(9 / 40, (1 / 3, 1 / 3, 1 / 3))] + _perm(_w7a, 1 - 2 * _a7, _a7) + _perm(_w7b, 1 - 2 * _b7, _b7),
}
#: quadrature rules: number of points -> (weights, barycentric coordinates)
RULES = {n: (np.array([w for w, _ in r]), np.array([p for _, p in r])) for n, r in _R.items()}


def triangle_points(T, n: int):
    """Points ``(Q, n, 3)`` and weights ``(n,)`` (sum one) of the ``n``-point rule on triangles ``T (Q, 3, 3)``."""
    w, lam = RULES[n]
    return np.einsum("ma,qac->qmc", lam, T), w


def inner_far(r, T, area, k, n: int = 3, gradient: bool = False):
    """``g0 (M, Q)``, ``g1 (M, Q, 3)`` and ``gg (M, Q, 3)`` (or ``None``) by
    plain quadrature, for every point ``r (M, 3)`` and triangle ``T (Q, 3, 3)``."""
    M, Q = len(r), len(T)
    g0 = np.zeros((M, Q), complex)
    g1 = np.zeros((M, Q, 3), complex)
    gg = np.zeros((M, Q, 3), complex) if gradient else None
    pts, w = triangle_points(T, n)
    for m in range(n):
        p = pts[:, m]
        d = r[:, None, :] - p[None]
        R = np.sqrt(np.einsum("mqc,mqc->mq", d, d))
        R = np.where(R == 0, 1.0, R)                       # such pairs are redone by inner_near
        G = np.exp(-1j * k * R) * (w[m] * area / (4 * np.pi)) / R
        g0 += G
        g1 += G[..., None] * p[None]
        if gradient:
            gg -= (G * (1 + 1j * k * R) / R ** 2)[..., None] * d
    return g0, g1, gg


def static_integrals(r, T):
    """Closed-form ``int 1/R``, ``int (rho' - rho)/R`` and ``grad int 1/R``.

    ``r (..., 3)`` and ``T (..., 3, 3)`` broadcast over the leading axes;
    ``rho`` is the projection of ``r`` on the plane of the triangle. Returns
    ``(I0, I1, Ig, rho)``; on the triangle itself the gradient is its
    principal value."""
    v = T
    nv = np.cross(v[..., 1, :] - v[..., 0, :], v[..., 2, :] - v[..., 0, :])
    a2 = np.linalg.norm(nv, axis=-1, keepdims=True)
    nv = nv / a2
    d = np.sum(nv * (r - v[..., 0, :]), -1)
    d = np.where(np.abs(d) < 1e-9 * np.sqrt(a2[..., 0]), 0.0, d)
    rho = r - d[..., None] * nv
    ad = np.abs(d)
    shape = np.broadcast_shapes(r.shape, nv.shape)
    I0 = np.zeros(shape[:-1])
    I1 = np.zeros(shape)
    It = np.zeros(shape)
    beta = np.zeros(shape[:-1])
    for i in range(3):
        a, b = v[..., i, :], v[..., (i + 1) % 3, :]
        e = b - a
        le = np.linalg.norm(e, axis=-1, keepdims=True)
        lh = e / le
        u = np.cross(lh, nv)
        lm = np.sum((a - rho) * lh, -1)
        lp = np.sum((b - rho) * lh, -1)
        P = np.sum((a - rho) * u, -1)
        P = np.where(np.abs(P) < 1e-12 * le[..., 0], 0.0, P)
        R02 = P ** 2 + d ** 2
        Rm, Rp = np.sqrt(R02 + lm ** 2), np.sqrt(R02 + lp ** 2)
        flip = lp + lm < 0                               # the form without cancellation
        num = np.where(flip, Rm - lm, Rp + lp)
        den = np.where(flip, Rp - lp, Rm + lm)
        tiny = 1e-14 * le[..., 0]
        f = np.log(np.maximum(num, tiny) / np.maximum(den, tiny))
        with np.errstate(divide="ignore", invalid="ignore"):
            bt = np.arctan(P * lp / (R02 + ad * Rp)) - np.arctan(P * lm / (R02 + ad * Rm))
        bt = np.where(P == 0, 0.0, bt)
        beta += bt
        I0 += P * f
        I1 += 0.5 * u * (R02 * f + lp * Rp - lm * Rm)[..., None]
        It -= u * f[..., None]
    I0 -= ad * beta
    return I0, I1, It - nv * (np.sign(d) * beta)[..., None], rho


def inner_near(r, T, area, k, n: int = 7, gradient: bool = False):
    """As :func:`inner_far` with the static part in closed form, for paired
    points and triangles: ``r (P, M, 3)``, ``T (P, 3, 3)``; returns arrays
    ``(P, M)``, ``(P, M, 3)``, ``(P, M, 3)``."""
    I0, I1, Ig, rho = static_integrals(r, T[:, None])
    c = 1 / (4 * np.pi)
    g0 = I0 * c + 0j
    g1 = (I1 + rho * I0[..., None]) * c + 0j
    gg = Ig * c + 0j if gradient else None
    pts, w = triangle_points(T, n)
    for m in range(n):
        p = pts[:, None, m]
        d = r - p
        R = np.sqrt(np.sum(d * d, -1))
        x = k * R
        small = np.abs(x) < 1e-3
        Rs = np.where(R < 1e-300, 1.0, R)
        xs = np.where(small, 1.0, x)
        e = np.exp(-1j * xs)
        s = np.where(small, k * (-1j - x / 2 + 1j * x * x / 6), (e - 1) * k / xs)      # (exp(-jkR) - 1) / R
        W = w[m] * area[:, None] * c
        g0 += W * s
        g1 += (W * s)[..., None] * p
        if gradient:                                     # -[(1 + jkR) exp(-jkR) - 1] / R^3
            q = np.where(small, -(k * k) * (0.5 - 1j * x / 3) / Rs, -((1 + 1j * xs) * e - 1) / Rs ** 3)
            gg += np.where(R < 1e-300, 0, W * q)[..., None] * d
    return g0, g1, gg
