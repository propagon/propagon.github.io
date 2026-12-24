"""Compiled matrix filling (optional, needs numba: ``pip install propagon[fast]``).

Same quadrature as the NumPy path in :mod:`propagon.fullwave.mom`, one
triangle pair at a time on all cores. ``PROPAGON_NUMBA=0`` turns it off.
"""
from __future__ import annotations

import cmath
import math

import numpy as np

from ..kernels import HAVE_NUMBA

__all__ = ["HAVE_NUMBA", "far_rows", "near_blocks", "close_blocks", "convolve_x", "spread", "interpolate", "far_sum", "facet_sum",
           "edge_sum"]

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

    @njit(cache=True, fastmath=True)
    def _pair(out, r, s, TA, TB, la, lb, n, g, I0, I1, I2, jk, c, weight):
        """Add one test point ``r`` and one source point ``s`` to a block:
        ``(1 - c) (jk f . f' + 4 / jk) g - c (f x n) . (I x f')`` with a weight ``c`` for each test edge."""
        for i in range(3):
            cc, ce = c[i], 1.0 - c[i]
            ax, ay, az = r[0] - TA[i, 0], r[1] - TA[i, 1], r[2] - TA[i, 2]
            nx = ay * n[2] - az * n[1]
            ny = az * n[0] - ax * n[2]
            nz = ax * n[1] - ay * n[0]
            for j in range(3):
                bx, by, bz = s[0] - TB[j, 0], s[1] - TB[j, 1], s[2] - TB[j, 2]
                z = ce * g * (jk * (ax * bx + ay * by + az * bz) + 4.0 / jk)
                z -= cc * (nx * (I1 * bz - I2 * by) + ny * (I2 * bx - I0 * bz) + nz * (I0 * by - I1 * bx))
                out[i, j] += z * la[i] * lb[j] * weight

    @njit(cache=True, parallel=True, fastmath=True)
    def near_blocks(ii, jj, close, a, b, TA, TB, ln, nA, c, base, w, base2, w2, tG, tD, k):
        """Blocks ``(pairs, 3, 3)`` of close triangle pairs for
        :class:`propagon.fullwave.fast.FastOperator`: the plain three-point rule
        (left out where ``close``) minus what the grid gives.

        ``a``, ``b (F, 3, 3)`` test and source points; ``base``, ``w`` their grid
        points and weights; ``c (F, 3)`` weight of the magnetic part for every
        test edge; ``tG``, ``tD`` the grid's Green's function and gradient factor
        by offset."""
        P, n, m0 = len(ii), w.shape[2], tG.shape[0] - 1
        out = np.zeros((P, 3, 3), np.complex128)
        nd = 2 * n - 1
        jk = 1j * k
        full = 2 * m0 + 1                                  # flat tables for offsets of both signs, contiguous along z
        T0, T1, T2, T3 = np.empty(full ** 3), np.empty(full ** 3), np.empty(full ** 3), np.empty(full ** 3)
        for x in prange(full):
            for y in range(full):
                for z in range(full):
                    g, d = tG[abs(x - m0), abs(y - m0), abs(z - m0)], tD[abs(x - m0), abs(y - m0), abs(z - m0)]
                    h = (x * full + y) * full + z
                    T0[h], T1[h], T2[h], T3[h] = g.real, g.imag, d.real, d.imag
        c4 = 1.0 / (4.0 * math.pi)
        for e in prange(P):
            i, j = ii[e], jj[e]
            corr = np.zeros((3, nd))
            cz, czo = corr[2], np.zeros(nd)
            for m in range(3):
                p = 3 * i + m
                for u in range(3):
                    q = 3 * j + u
                    for d in range(3):
                        for x in range(nd):
                            corr[d, x] = 0.0
                        for x in range(n):
                            for y in range(n):
                                corr[d, x - y + n - 1] += w[p, d, x] * w2[q, d, y]
                    o0, o1, o2 = (base[p, 0] - base2[q, 0] - (n - 1), base[p, 1] - base2[q, 1] - (n - 1), base[p, 2] - base2[q, 2] - (n - 1))
                    for z in range(nd):
                        czo[z] = corr[2, z] * (o2 + z)
                    gr = gi = i0r = i0i = i1r = i1i = i2r = i2i = 0.0
                    for x in range(nd):
                        ox = o0 + x
                        for y in range(nd):
                            oy = o1 + y
                            f = corr[0, x] * corr[1, y]
                            s0 = s1 = s2 = s3 = s4 = s5 = 0.0
                            at = np.uint64(((ox + m0) * full + oy + m0) * full + o2 + m0)       # unsigned: no check for negative numbers
                            for z in range(nd):
                                h = at + np.uint64(z)
                                v, o = cz[z], czo[z]
                                s0 += v * T0[h]
                                s1 += v * T1[h]
                                s2 += v * T2[h]
                                s3 += v * T3[h]
                                s4 += o * T2[h]
                                s5 += o * T3[h]
                            gr += f * s0
                            gi += f * s1
                            i0r += f * ox * s2
                            i0i += f * ox * s3
                            i1r += f * oy * s2
                            i1i += f * oy * s3
                            i2r += f * s4
                            i2i += f * s5
                    g = -complex(gr, gi)
                    I0, I1, I2 = -complex(i0r, i0i), -complex(i1r, i1i), -complex(i2r, i2i)
                    if not close[e]:
                        dx, dy, dz = a[i, m, 0] - b[j, u, 0], a[i, m, 1] - b[j, u, 1], a[i, m, 2] - b[j, u, 2]
                        R2 = dx * dx + dy * dy + dz * dz
                        R = math.sqrt(R2)
                        G = c4 / R * complex(math.cos(k * R), -math.sin(k * R))
                        g += G
                        f1 = -G * (1.0 + jk * R) / R2
                        I0 += f1 * dx
                        I1 += f1 * dy
                        I2 += f1 * dz
                    _pair(out[e], a[i, m], b[j, u], TA[i], TB[j], ln[i], ln[j], nA[i], g, I0, I1, I2, jk, c[i], 1.0 / 36.0)
        return out

    @njit(cache=True, parallel=True, fastmath=True)
    def close_blocks(out, at, ii, jj, a, wa, b, wb, TA, TB, areaB, ln, nA, c, k):
        """Add the blocks of touching and nearly touching pairs ``at`` to ``out``: the
        static part of the inner integral in closed form (see
        :func:`propagon.fullwave.integrals.static_integrals`), the rest by the
        points ``b`` with weights ``wb``."""
        c4 = 1.0 / (4.0 * math.pi)
        jk = 1j * k
        for h in prange(len(at)):
            e = at[h]
            i, j = ii[e], jj[e]
            v = TB[j]
            ex, ey, ez = v[1, 0] - v[0, 0], v[1, 1] - v[0, 1], v[1, 2] - v[0, 2]
            fx, fy, fz = v[2, 0] - v[0, 0], v[2, 1] - v[0, 1], v[2, 2] - v[0, 2]
            n0, n1, n2 = ey * fz - ez * fy, ez * fx - ex * fz, ex * fy - ey * fx
            a2 = math.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
            n0, n1, n2 = n0 / a2, n1 / a2, n2 / a2
            tol = 1e-9 * math.sqrt(a2)
            for m in range(a.shape[1]):
                r0, r1, r2 = a[i, m, 0], a[i, m, 1], a[i, m, 2]
                d = n0 * (r0 - v[0, 0]) + n1 * (r1 - v[0, 1]) + n2 * (r2 - v[0, 2])
                if abs(d) < tol:
                    d = 0.0
                q0, q1, q2, ad = r0 - d * n0, r1 - d * n1, r2 - d * n2, abs(d)
                I = beta = 0.0
                J0 = J1 = J2 = K0 = K1 = K2 = 0.0
                for s in range(3):
                    A, B = v[s], v[(s + 1) % 3]
                    lx, ly, lz = B[0] - A[0], B[1] - A[1], B[2] - A[2]
                    le = math.sqrt(lx * lx + ly * ly + lz * lz)
                    lx, ly, lz = lx / le, ly / le, lz / le
                    ux, uy, uz = ly * n2 - lz * n1, lz * n0 - lx * n2, lx * n1 - ly * n0
                    gx, gy, gz = A[0] - q0, A[1] - q1, A[2] - q2
                    lm = gx * lx + gy * ly + gz * lz
                    lp = lm + le
                    p = gx * ux + gy * uy + gz * uz
                    if abs(p) < 1e-12 * le:
                        p = 0.0
                    R02 = p * p + d * d
                    Rm, Rp = math.sqrt(R02 + lm * lm), math.sqrt(R02 + lp * lp)
                    if lp + lm < 0:
                        num, den = Rm - lm, Rp - lp
                    else:
                        num, den = Rp + lp, Rm + lm
                    tiny = 1e-14 * le
                    f = math.log(max(num, tiny) / max(den, tiny))
                    if p != 0.0:
                        beta += math.atan2(p * lp, R02 + ad * Rp) - math.atan2(p * lm, R02 + ad * Rm)
                    I += p * f
                    t = 0.5 * (R02 * f + lp * Rp - lm * Rm)
                    J0 += ux * t
                    J1 += uy * t
                    J2 += uz * t
                    K0 -= ux * f
                    K1 -= uy * f
                    K2 -= uz * f
                I -= ad * beta
                t = beta if d > 0 else (-beta if d < 0 else 0.0)
                g0 = complex(I * c4, 0.0)                    # int G, int G r', int grad G
                h0, h1, h2 = complex((J0 + q0 * I) * c4), complex((J1 + q1 * I) * c4), complex((J2 + q2 * I) * c4)
                G0, G1, G2 = complex((K0 - n0 * t) * c4), complex((K1 - n1 * t) * c4), complex((K2 - n2 * t) * c4)
                for u in range(b.shape[1]):
                    s0, s1, s2 = b[j, u, 0], b[j, u, 1], b[j, u, 2]
                    dx, dy, dz = r0 - s0, r1 - s1, r2 - s2
                    R = math.sqrt(dx * dx + dy * dy + dz * dz)
                    x = k * R
                    W = wb[u] * areaB[j] * c4
                    if x < 1e-3:
                        z = W * k * complex(-x / 2, -1.0 + x * x / 6)
                        y = 0j if R < 1e-300 else -W * k * k * complex(0.5, -x / 3) / R
                    else:
                        E = complex(math.cos(x), -math.sin(x))
                        z = W * (E - 1.0) / R
                        y = -W * (complex(1.0, x) * E - 1.0) / (R * R * R)
                    g0 += z
                    h0 += z * s0
                    h1 += z * s1
                    h2 += z * s2
                    G0 += y * dx
                    G1 += y * dy
                    G2 += y * dz
                w0 = wa[m] * 0.25 / areaB[j]
                for p1 in range(3):
                    cc, ce = c[i, p1], 1.0 - c[i, p1]
                    ax, ay, az = r0 - TA[i, p1, 0], r1 - TA[i, p1, 1], r2 - TA[i, p1, 2]
                    mx = ay * nA[i, 2] - az * nA[i, 1]
                    my = az * nA[i, 0] - ax * nA[i, 2]
                    mz = ax * nA[i, 1] - ay * nA[i, 0]
                    for s in range(3):
                        # int G (r' - v), grad G x (r' - v) with r' = r - (r - r'): grad G is along r - r'
                        bx, by, bz = r0 - v[s, 0], r1 - v[s, 1], r2 - v[s, 2]
                        z = ce * (jk * (ax * (h0 - g0 * v[s, 0]) + ay * (h1 - g0 * v[s, 1]) + az * (h2 - g0 * v[s, 2])) + 4.0 / jk * g0)
                        z -= cc * (mx * (G1 * bz - G2 * by) + my * (G2 * bx - G0 * bz) + mz * (G0 * by - G1 * bx))
                        out[e, p1, s] += z * ln[i, p1] * ln[j, s] * w0

    @njit(cache=True, parallel=True, fastmath=True)
    def convolve_x(f, G, X, Y, Z, out, curl):
        """Products with the transformed kernels: ``f (4, K, nx, ny, nz)`` to ``out (4 or 7, K, ...)``."""
        _, K, nx, ny, nz = f.shape
        for x in prange(nx):
            for m in range(K):
                for y in range(ny):
                    for z in range(nz):
                        g = G[x, y, z]
                        a, b, c, q = f[0, m, x, y, z], f[1, m, x, y, z], f[2, m, x, y, z], f[3, m, x, y, z]
                        out[0, m, x, y, z] = a * g
                        out[1, m, x, y, z] = b * g
                        out[2, m, x, y, z] = c * g
                        out[3, m, x, y, z] = q * g
                        if curl:
                            u, v, w = X[x, y, z], Y[x, y, z], Z[x, y, z]
                            out[4, m, x, y, z] = v * c - w * b
                            out[5, m, x, y, z] = w * a - u * c
                            out[6, m, x, y, z] = u * b - v * a

    @njit(cache=True, parallel=True, fastmath=True)
    def spread(grid, base, w, src):
        """Add point sources ``src (C, P)`` to the grids ``(C, nx, ny, nz)``."""
        n = w.shape[2]
        for c in prange(grid.shape[0]):
            for p in range(base.shape[0]):
                bx, by, bz, v = base[p, 0], base[p, 1], base[p, 2], src[c, p]
                for i in range(n):
                    for j in range(n):
                        f = v * np.float32(w[p, 0, i] * w[p, 1, j])
                        for m in range(n):
                            grid[c, bx + i, by + j, bz + m] += f * np.float32(w[p, 2, m])

    @njit(cache=True, parallel=True, fastmath=True)
    def interpolate(out, base, w, grid):
        """Values ``out (C, P)`` of the grids at the points."""
        n = w.shape[2]
        for c in prange(grid.shape[0]):
            for p in range(base.shape[0]):
                bx, by, bz = base[p, 0], base[p, 1], base[p, 2]
                s = 0j
                for i in range(n):
                    for j in range(n):
                        t = 0j
                        for m in range(n):
                            t += grid[c, bx + i, by + j, bz + m] * w[p, 2, m]
                        s += t * (w[p, 0, i] * w[p, 1, j])
                out[c, p] = s

    @njit(cache=True, parallel=True, fastmath=True)
    def far_sum(d, p, cur, k):
        """``sum_p cur (P, 3, K) exp(j k d . p)`` for directions ``d (D, 3)``: ``(D, 3, K)``."""
        D, P, K = d.shape[0], p.shape[0], cur.shape[2]
        out = np.zeros((D, 3, K), np.complex128)
        for i in prange(D):
            acc = np.zeros((3, K), np.complex128)
            for q in range(P):
                x = k * (d[i, 0] * p[q, 0] + d[i, 1] * p[q, 1] + d[i, 2] * p[q, 2])
                e = complex(math.cos(x), math.sin(x))
                for c in range(3):
                    for m in range(K):
                        acc[c, m] += e * cur[q, c, m]
            out[i] = acc
        return out

    @njit(cache=True, parallel=True, fastmath=True)
    def facet_sum(s, c, r0, e1, e2, d, J, k):
        """Radiation integral of flat triangles, ``(D, 3, K)`` for directions ``s (D, 3)``.

        ``c (F, 3)`` centres, ``r0`` first corner from the centre, ``e1``, ``e2``
        sides; the current is ``J (F, 3, K) exp(-j k d . (r - c))``. ``J`` is
        multiplied by twice the area."""
        D, F, K = s.shape[0], c.shape[0], J.shape[2]
        out = np.zeros((D, 3, K), np.complex128)
        for i in prange(D):
            acc = np.zeros((3, K), np.complex128)
            for f in range(F):
                x = k * (s[i, 0] * c[f, 0] + s[i, 1] * c[f, 1] + s[i, 2] * c[f, 2])
                q0, q1, q2 = k * (s[i, 0] - d[f, 0]), k * (s[i, 1] - d[f, 1]), k * (s[i, 2] - d[f, 2])
                x += q0 * r0[f, 0] + q1 * r0[f, 1] + q2 * r0[f, 2]
                a = q0 * e1[f, 0] + q1 * e1[f, 1] + q2 * e1[f, 2]
                b = q0 * e2[f, 0] + q1 * e2[f, 1] + q2 * e2[f, 2]
                if abs(a) < 1e-4:                          # as in radar._tri_integral
                    a = 1e-4
                if abs(b) < 1.37e-4:
                    b = 1.37e-4
                if abs(a - b) < 1e-4:
                    b = a + 1.91e-4
                ea, eb = complex(math.cos(a), math.sin(a)), complex(math.cos(b), math.sin(b))
                g = -((ea - eb) / (a - b) - (ea - 1.0) / a) / b * complex(math.cos(x), math.sin(x))
                for u in range(3):
                    for m in range(K):
                        acc[u, m] += g * J[f, u, m]
            out[i] = acc
        return out

    @njit(cache=True, parallel=True)
    def edge_sum(s, mid, half, d, x, n, N, E, H, k):
        """Radiation of the edge currents, ``(D, 3, K)`` for directions ``s (D, 3)``.

        ``mid``, ``half (W, 3)`` middle and half side of each piece of an edge,
        ``d`` the ray that arrives there, ``x``, ``n (W, 2, 3)`` its two faces,
        ``E``, ``H (W, 3, K)`` the incident fields. Same formulas as
        ``edges._face``."""
        D, W, K = s.shape[0], mid.shape[0], E.shape[2]
        t = np.empty((W, 2, 3))
        q = np.empty((W, 2, 6))                            # cb, sb, sb2, p0, cos p0, sin p0
        et, ht = np.zeros((W, 2, K), np.complex128), np.zeros((W, 2, K), np.complex128)
        for w in range(W):
            for c in range(2):
                a, b = x[w, c], n[w, c]
                t[w, c, 0] = a[1] * b[2] - a[2] * b[1]
                t[w, c, 1] = a[2] * b[0] - a[0] * b[2]
                t[w, c, 2] = a[0] * b[1] - a[1] * b[0]
                cb = dx = dn = 0.0
                for u in range(3):
                    cb += d[w, u] * t[w, c, u]
                    dx += d[w, u] * a[u]
                    dn += d[w, u] * b[u]
                    for m in range(K):
                        et[w, c, m] += t[w, c, u] * E[w, u, m]
                        ht[w, c, m] += t[w, c, u] * H[w, u, m]
                sb2 = max(1 - cb * cb, 1e-14)
                p0 = math.atan2(-dn, -dx) % (2 * math.pi)
                q[w, c, 0], q[w, c, 1], q[w, c, 2], q[w, c, 3] = cb, math.sqrt(sb2), sb2, p0
                q[w, c, 4], q[w, c, 5] = math.cos(p0), math.sin(p0)
        out = np.zeros((D, 3, K), np.complex128)
        for i in prange(D):
            acc = np.zeros((3, K), np.complex128)
            for w in range(W):
                pm = ph = pd = L2 = 0.0
                for u in range(3):
                    pm += s[i, u] * mid[w, u]
                    ph += s[i, u] * half[w, u]
                    pd += d[w, u] * half[w, u]
                    L2 += half[w, u] * half[w, u]
                v = k * (ph - pd)
                g = 2 * math.sqrt(L2) * (math.sin(v) / v if abs(v) > 1e-8 else 1.0)
                a0 = complex(g * math.cos(k * pm), g * math.sin(k * pm))
                Nw = N[w]
                for c in range(2):
                    cb, sb, sb2, p0, cp, sp = q[w, c, 0], q[w, c, 1], q[w, c, 2], q[w, c, 3], q[w, c, 4], q[w, c, 5]
                    sx = st = 0.0
                    for u in range(3):
                        sx += s[i, u] * x[w, c, u]
                        st += s[i, u] * t[w, c, u]
                    mu = (sb * sx + cb * st - cb * cb) / sb2
                    if abs(cp + mu) < 1e-5:                # PO and the exact term are both infinite here
                        p0 += -3e-5 if p0 > math.pi / 2 else 3e-5
                        cp, sp = math.cos(p0), math.sin(p0)
                    al = cmath.acos(complex(mu, 1e-13))
                    sa = cmath.sin(al)
                    if abs(sa) < 1e-7:
                        al += 1e-7
                        sa = cmath.sin(al)
                    be = (math.pi - al) / Nw
                    ex = 1.0 / (Nw * (math.cos(p0 / Nw) - cmath.cos(be)))
                    X, rim, Te = ex * cmath.sin(be) / sa, 1.0 / Nw, ex * math.sin(p0 / Nw)
                    if p0 < math.pi:
                        po = 1.0 / (cp + mu)
                        X, rim, Te = X - po, rim - 1.0, Te - po * sp
                    Xh, Th, Te = a0 * X / sb, a0 * cb / sb2 * (mu * X - rim), a0 * Te / sb2
                    for m in range(K):
                        fx, ft = Xh * ht[w, c, m], Th * ht[w, c, m] + Te * et[w, c, m]
                        for u in range(3):
                            acc[u, m] += fx * x[w, c, u] + ft * t[w, c, u]
            out[i] = acc
        return out
