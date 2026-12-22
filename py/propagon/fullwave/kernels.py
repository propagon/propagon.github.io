"""Compiled matrix filling (optional, needs numba: ``pip install propagon[fast]``).

Same quadrature as the NumPy path in :mod:`propagon.fullwave.mom`, one
triangle pair at a time on all cores. ``PROPAGON_NUMBA=0`` turns it off.
"""
from __future__ import annotations

import math

import numpy as np

from ..kernels import HAVE_NUMBA

__all__ = ["HAVE_NUMBA", "far_rows"]

if HAVE_NUMBA:
    from numba import njit, prange

    @njit(cache=True, parallel=True, fastmath=True)
    def far_rows(a, TA, lenA, bA, ptsB, TB, lenB, areaB, kr, ki, wantL, wantK, col, sgn, start, N, skip, sfirst,
                 outL, outK):
        """Rows ``(3 P, N)`` of ``L`` and ``K`` for a block of test triangles.

        ``a (P, 3, 3)`` test points (weights 1/3), ``bA (P, 3, 3, 3)`` test
        vectors ``[point, edge]`` of ``K``; ``ptsB (Q, 3, 3)`` source points.
        ``start``/``col``/``sgn``: the RWG functions of every (triangle, edge);
        ``skip[sfirst[p]:sfirst[p + 1]]``: sorted sources left to the near rule."""
        P, Q = a.shape[0], TB.shape[0]
        c4 = 1.0 / (4.0 * math.pi)
        jk = complex(-ki, kr)                              # j k with k = kr + j ki
        ijk = 4.0 / jk
        for p in prange(P):
            LV = np.zeros((3, 3), np.complex128)
            KV = np.zeros((3, 3), np.complex128)
            D = np.zeros((3, 3), np.complex128)
            cc = np.zeros(3, np.complex128)
            ptr, end = sfirst[p], sfirst[p + 1]
            for q in range(Q):
                if ptr < end and skip[ptr] == q:
                    ptr += 1
                    continue
                s = X0 = X1 = X2 = Y0 = Y1 = Y2 = t = 0j
                if wantK:
                    for i in range(3):
                        cc[i] = 0j
                        for c in range(3):
                            D[i, c] = 0j
                wq = areaB[q] * c4 / 9.0
                for m in range(3):
                    ax, ay, az = a[p, m, 0], a[p, m, 1], a[p, m, 2]
                    g = h0 = h1 = h2 = I0 = I1 = I2 = 0j
                    for u in range(3):
                        px, py, pz = ptsB[q, u, 0], ptsB[q, u, 1], ptsB[q, u, 2]
                        dx, dy, dz = ax - px, ay - py, az - pz
                        R2 = dx * dx + dy * dy + dz * dz
                        R = math.sqrt(R2)
                        e = wq * math.exp(ki * R) / R
                        G = complex(e * math.cos(kr * R), -e * math.sin(kr * R))
                        g += G
                        h0 += G * px
                        h1 += G * py
                        h2 += G * pz
                        if wantK:
                            f = -G * (1.0 + jk * R) / R2
                            I0 += f * dx
                            I1 += f * dy
                            I2 += f * dz
                    if wantL:
                        s += g
                        X0 += h0
                        X1 += h1
                        X2 += h2
                        Y0 += g * ax
                        Y1 += g * ay
                        Y2 += g * az
                        t += ax * h0 + ay * h1 + az * h2
                    if wantK:
                        for i in range(3):
                            bx, by, bz = bA[p, m, i, 0], bA[p, m, i, 1], bA[p, m, i, 2]
                            cx, cy, cz = by * I2 - bz * I1, bz * I0 - bx * I2, bx * I1 - by * I0      # b x I
                            D[i, 0] += cx
                            D[i, 1] += cy
                            D[i, 2] += cz
                            cc[i] += ax * cx + ay * cy + az * cz                                     # a . (b x I)
                for i in range(3):
                    v0, v1, v2 = TA[p, i, 0], TA[p, i, 1], TA[p, i, 2]
                    li = lenA[p, i] * 0.5
                    vx = v0 * X0 + v1 * X1 + v2 * X2
                    for j in range(3):
                        w0, w1, w2 = TB[q, j, 0], TB[q, j, 1], TB[q, j, 2]
                        sc = li * lenB[q, j] / (2.0 * areaB[q])
                        r = 3 * q + j
                        if wantL:
                            A = t - vx - (w0 * Y0 + w1 * Y1 + w2 * Y2) + s * (v0 * w0 + v1 * w1 + v2 * w2)
                            z = sc * (jk * A + ijk * s)
                            for n in range(start[r], start[r + 1]):
                                outL[3 * p + i, col[n]] += sgn[n] * z
                        if wantK:
                            z = sc * (cc[i] - (D[i, 0] * w0 + D[i, 1] * w1 + D[i, 2] * w2))
                            for n in range(start[r], start[r + 1]):
                                outK[3 * p + i, col[n]] += sgn[n] * z
