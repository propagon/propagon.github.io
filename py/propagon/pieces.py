"""Straight ways through many simple bodies at once.

A piece is the convex set of points ``x`` with ``(x - c) G (x - c) <= s`` and
``n x <= h`` for a few planes: an ellipsoid, a cylinder, a cone, a box, a prism.
:class:`Pieces` finds which of them a ray meets and where it enters and leaves.
Spheres around the pieces sort out most of them first, so that rays through a forest of
hundreds of trees stay quick. Used by :mod:`propagon.volumes` and
:mod:`propagon.fullwave.creeping`.
"""
from __future__ import annotations

import numpy as np

__all__ = ["Pieces", "piece"]


def piece(center=(0.0, 0.0, 0.0), G=None, s: float = 1.0, planes=(), ball=None) -> dict:
    """One convex piece. ``G``: three numbers on the diagonal or a ``(3, 3)`` matrix;
    ``planes``: rows ``(nx, ny, nz, h)``; ``ball``: center and radius of a sphere around the piece,
    ``None`` for one without end."""
    G = np.zeros(3) if G is None else np.asarray(G, float)
    return dict(c=np.asarray(center, float), G=np.diag(G) if G.ndim == 1 else G, s=float(s), planes=np.asarray(planes, float).reshape(-1, 4),
                ball=ball)


class Pieces:
    """Several pieces, each moved by its ``shift (3,)``."""

    def __init__(self, pieces, shifts=None):
        M = len(pieces)
        shifts = np.zeros((M, 3)) if shifts is None else np.asarray(shifts, float).reshape(M, 3)
        self.n_pieces = M
        self.c = np.array([p["c"] for p in pieces]).reshape(-1, 3) + shifts
        self.G = np.array([p["G"] for p in pieces]).reshape(-1, 3, 3)
        self.s = np.array([p["s"] for p in pieces])
        self.round = np.any(self.G != 0, axis=(1, 2))
        q = max([len(p["planes"]) for p in pieces] + [1])
        self.n, self.h = np.zeros((M, q, 3)), np.ones((M, q))
        for i, p in enumerate(pieces):
            m = len(p["planes"])
            self.n[i, :m], self.h[i, :m] = p["planes"][:, :3], p["planes"][:, 3] + p["planes"][:, :3] @ shifts[i]
        endless = [p["ball"] is None for p in pieces]
        self.center = np.array([np.zeros(3) if e else np.asarray(p["ball"][0], float) for e, p in zip(endless, pieces)]).reshape(-1, 3) + shifts
        self.radius = np.array([np.inf if e else float(p["ball"][1]) for e, p in zip(endless, pieces)])

    def hits(self, o, d, length):
        """The pieces that the rays ``o + t d``, ``0 <= t <= length (R,)``, meet: which
        ones, where the rays enter and where they leave them, each ``(R, K)``. ``K`` is the largest number
        on one ray; entry and exit are both 0 in the columns that a ray does not need."""
        o, d, length = np.asarray(o, float), np.asarray(d, float), np.asarray(length, float)
        R, M = len(o), self.n_pieces
        size = max(1, 3_000_000 // max(M, 1))
        found = [self._some(o[k:k + size], d[k:k + size], length[k:k + size], k) for k in range(0, R, size)] if M else []
        i, j, t0, t1 = (np.concatenate(x) for x in zip(*found)) if found else (np.zeros(0, int),) * 4
        count = np.bincount(i, minlength=R)
        K = max(int(count.max(initial=0)), 1)
        place = np.arange(len(i)) - np.repeat(np.cumsum(count) - count, count)
        col, a, b = np.zeros((R, K), int), np.zeros((R, K)), np.zeros((R, K))
        col[i, place], a[i, place], b[i, place] = j, t0, t1
        return col, a, b

    def _some(self, o, d, length, first):
        R, M = len(o), self.n_pieces
        if M > 4:
            mid = self.center[np.isfinite(self.radius)].mean(0) if np.isfinite(self.radius).any() else np.zeros(3)
            c, x = self.center - mid, o - mid                                # small numbers for the differences of squares
            along = d @ c.T - np.einsum("ri,ri->r", x, d)[:, None]
            miss = -2 * (x @ c.T)
            miss += np.einsum("ri,ri->r", x, x)[:, None] + np.einsum("mi,mi->m", c, c)
            miss -= along ** 2
            r = self.radius
            near = (miss <= r ** 2 * (1 + 1e-9) + 1e-9) & (along > -r) & (along < length[:, None] + r)
            i, j = np.nonzero(near | np.isinf(r))
        else:
            i, j = np.repeat(np.arange(R), M), np.tile(np.arange(M), R)
        t0, t1 = self.ways(o[i], d[i], length[i], j)
        on = t1 > t0
        return i[on] + first, j[on], t0[on], t1[on]

    def ways(self, o, d, length, j):
        """Entry and exit of ray ``k`` in the piece ``j[k]``; the exit is not behind the entry
        where the ray misses it."""
        t0, t1 = np.zeros(len(j)), np.array(length, float)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            n = self.n[j]
            den = np.einsum("kqi,ki->kq", n, d)
            num = self.h[j] - np.einsum("kqi,ki->kq", n, o)
            t = num / den
            t1 = np.minimum(t1, np.where(den > 1e-12, t, np.inf).min(1))
            t0 = np.maximum(t0, np.where(den < -1e-12, t, -np.inf).max(1))
            t1 = np.where(((np.abs(den) <= 1e-12) & (num < 0)).any(1), -1.0, t1)
            q = np.nonzero(self.round[j])[0]
            if len(q):
                G, x, v = self.G[j[q]], o[q] - self.c[j[q]], d[q]
                Gv = np.einsum("kab,kb->ka", G, v)
                A, B = np.einsum("ka,ka->k", v, Gv), np.einsum("ka,ka->k", x, Gv)
                C = np.einsum("ka,kab,kb->k", x, G, x) - self.s[j[q]]
                D = B ** 2 - A * C
                w = np.sqrt(np.maximum(D, 0))
                lo, hi = (-B - w) / A, (-B + w) / A
                a, b = t0[q], t1[q]
                flat, up = np.abs(A) < 1e-14, A >= 1e-14                      # along the axis of a cylinder; the usual case
                a = np.where(up, np.maximum(a, lo), a)
                b = np.where(up, np.where(D > 0, np.minimum(b, hi), -1.0), b)
                b = np.where(flat & (C > 0), -1.0, b)
                steep, down = (A <= -1e-14) & (D > 0), v[:, 2] < 0            # steeper than a cone: outside of the two roots
                a = np.where(steep & down, np.maximum(a, np.maximum(lo, hi)), a)
                b = np.where(steep & ~down, np.minimum(b, np.minimum(lo, hi)), b)
                t0[q], t1[q] = a, b
        return t0, t1

    def depth(self, a, b):
        """Metres ``(R,)`` of the straight ways from ``a`` to ``b`` inside the pieces."""
        L = np.linalg.norm(b - a, axis=1)
        _, t0, t1 = self.hits(a, (b - a) / np.maximum(L, 1e-12)[:, None], L)
        return (t1 - t0).sum(1)
