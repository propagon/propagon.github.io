"""Compiled BVH ray queries (2.13.1).

With `numba <https://numba.pydata.org>`_ installed (``pip install
propagon[fast]``), :class:`propagon.rtcore.BVH` answers closest-hit and
any-hit queries on the NumPy backend with these kernels: one ray per loop
iteration, a small traversal stack per ray, all CPU cores. They give the same
answers as the array (wavefront) traversal, which stays in use for the torch
and CuPy backends, in the browser, and when numba is missing. Set the
environment variable ``PROPAGON_NUMBA=0`` to turn them off.
"""
from __future__ import annotations

import math
import os

import numpy as np

try:
    if os.environ.get("PROPAGON_NUMBA", "1") == "0":
        raise ImportError("turned off by PROPAGON_NUMBA=0")
    from numba import get_num_threads, njit, prange, set_num_threads
    HAVE_NUMBA = True
except Exception:                       # pragma: no cover - no numba
    HAVE_NUMBA = False


def bvh_arrays(bvh):
    """The arrays the kernels read from a :class:`~propagon.rtcore.BVH`."""
    return (np.ascontiguousarray(bvh.lo), np.ascontiguousarray(bvh.hi),
            np.ascontiguousarray(bvh.child[:, 0]), np.ascontiguousarray(bvh.child[:, 1]),
            np.ascontiguousarray(bvh.leaf), np.ascontiguousarray(bvh.leaf_tris),
            np.ascontiguousarray(bvh.v0), np.ascontiguousarray(bvh.e1), np.ascontiguousarray(bvh.e2))


class threads_for:
    """``with threads_for(n):`` one thread for few rays (6.0). Waking the others
    takes longer than the rays, up to 15 ms when a BLAS library keeps threads
    of its own spinning."""

    FEW = 5000

    def __init__(self, n: int):
        self.few = n < self.FEW

    def __enter__(self):
        if self.few:
            self.before = get_num_threads()
            set_num_threads(1)

    def __exit__(self, *a):
        if self.few:
            set_num_threads(self.before)


if HAVE_NUMBA:
    @njit(cache=True, fastmath=False, inline="always")
    def _box(ox, oy, oz, ix, iy, iz, lo, hi, n, tmin, tmax):
        t1 = (lo[n, 0] - ox) * ix
        t2 = (hi[n, 0] - ox) * ix
        tn, tf = min(t1, t2), max(t1, t2)
        t1 = (lo[n, 1] - oy) * iy
        t2 = (hi[n, 1] - oy) * iy
        tn, tf = max(tn, min(t1, t2)), min(tf, max(t1, t2))
        t1 = (lo[n, 2] - oz) * iz
        t2 = (hi[n, 2] - oz) * iz
        tn, tf = max(tn, min(t1, t2)), min(tf, max(t1, t2))
        if tf >= max(tn, tmin) and tn <= tmax:
            return max(tn, tmin)
        return 1e300

    @njit(cache=True, fastmath=False)
    def _closest(ox, oy, oz, dx, dy, dz, tmin, tmax, lo, hi, c0, c1, leaf, lt, v0, e1, e2, stack):
        """Closest hit of one ray: (t, triangle) with t in (tmin, tmax)."""
        ix = 1.0 / dx if dx != 0.0 else 1e300
        iy = 1.0 / dy if dy != 0.0 else 1e300
        iz = 1.0 / dz if dz != 0.0 else 1e300
        best = tmax
        bi = -1
        sp = 0
        stack[0] = 0
        sp = 1
        L = lt.shape[1]
        while sp > 0:
            sp -= 1
            n = stack[sp]
            if _box(ox, oy, oz, ix, iy, iz, lo, hi, n, tmin, best) >= 1e299:
                continue
            lf = leaf[n]
            if lf >= 0:
                for k in range(L):
                    tri = lt[lf, k]
                    if tri < 0:
                        break
                    ax, ay, az = e1[tri, 0], e1[tri, 1], e1[tri, 2]
                    bx, by, bz = e2[tri, 0], e2[tri, 1], e2[tri, 2]
                    px, py, pz = dy * bz - dz * by, dz * bx - dx * bz, dx * by - dy * bx
                    det = ax * px + ay * py + az * pz
                    if abs(det) <= 1e-14:
                        continue
                    inv = 1.0 / det
                    tx_, ty_, tz_ = ox - v0[tri, 0], oy - v0[tri, 1], oz - v0[tri, 2]
                    u = (tx_ * px + ty_ * py + tz_ * pz) * inv
                    if u < 0.0 or u > 1.0:
                        continue
                    qx, qy, qz = ty_ * az - tz_ * ay, tz_ * ax - tx_ * az, tx_ * ay - ty_ * ax
                    v = (dx * qx + dy * qy + dz * qz) * inv
                    if v < 0.0 or u + v > 1.0:
                        continue
                    t = (bx * qx + by * qy + bz * qz) * inv
                    if t > tmin and t < best:
                        best = t
                        bi = tri
            else:
                a, b = c0[n], c1[n]
                ta = _box(ox, oy, oz, ix, iy, iz, lo, hi, a, tmin, best)
                tb = _box(ox, oy, oz, ix, iy, iz, lo, hi, b, tmin, best)
                if ta < tb:
                    if tb < 1e299:
                        stack[sp] = b
                        sp += 1
                    if ta < 1e299:
                        stack[sp] = a
                        sp += 1
                else:
                    if ta < 1e299:
                        stack[sp] = a
                        sp += 1
                    if tb < 1e299:
                        stack[sp] = b
                        sp += 1
        return best, bi

    @njit(cache=True, fastmath=False)
    def _anyhit(ox, oy, oz, dx, dy, dz, tmin, tmax, lo, hi, c0, c1, leaf, lt, v0, e1, e2, stack):
        ix = 1.0 / dx if dx != 0.0 else 1e300
        iy = 1.0 / dy if dy != 0.0 else 1e300
        iz = 1.0 / dz if dz != 0.0 else 1e300
        stack[0] = 0
        sp = 1
        L = lt.shape[1]
        while sp > 0:
            sp -= 1
            n = stack[sp]
            if _box(ox, oy, oz, ix, iy, iz, lo, hi, n, tmin, tmax) >= 1e299:
                continue
            lf = leaf[n]
            if lf >= 0:
                for k in range(L):
                    tri = lt[lf, k]
                    if tri < 0:
                        break
                    ax, ay, az = e1[tri, 0], e1[tri, 1], e1[tri, 2]
                    bx, by, bz = e2[tri, 0], e2[tri, 1], e2[tri, 2]
                    px, py, pz = dy * bz - dz * by, dz * bx - dx * bz, dx * by - dy * bx
                    det = ax * px + ay * py + az * pz
                    if abs(det) <= 1e-14:
                        continue
                    inv = 1.0 / det
                    tx_, ty_, tz_ = ox - v0[tri, 0], oy - v0[tri, 1], oz - v0[tri, 2]
                    u = (tx_ * px + ty_ * py + tz_ * pz) * inv
                    if u < 0.0 or u > 1.0:
                        continue
                    qx, qy, qz = ty_ * az - tz_ * ay, tz_ * ax - tx_ * az, tx_ * ay - ty_ * ax
                    v = (dx * qx + dy * qy + dz * qz) * inv
                    if v < 0.0 or u + v > 1.0:
                        continue
                    t = (bx * qx + by * qy + bz * qz) * inv
                    if t > tmin and t < tmax:
                        return True
            else:
                stack[sp] = c0[n]
                sp += 1
                stack[sp] = c1[n]
                sp += 1
        return False

    @njit(parallel=True, cache=True)
    def closest_hit_kernel(O, D, tmin, tmax, lo, hi, c0, c1, leaf, lt, v0, e1, e2):
        N = O.shape[0]
        T = np.empty(N)
        I = np.empty(N, np.int64)
        for r in prange(N):
            stack = np.empty(128, np.int64)
            t, i = _closest(O[r, 0], O[r, 1], O[r, 2], D[r, 0], D[r, 1], D[r, 2], tmin[r], tmax[r],
                            lo, hi, c0, c1, leaf, lt, v0, e1, e2, stack)
            T[r] = t
            I[r] = i
        return T, I

    @njit(parallel=True, cache=True)
    def any_hit_kernel(O, D, tmin, tmax, lo, hi, c0, c1, leaf, lt, v0, e1, e2):
        N = O.shape[0]
        H = np.zeros(N, np.bool_)
        for r in prange(N):
            stack = np.empty(128, np.int64)
            H[r] = _anyhit(O[r, 0], O[r, 1], O[r, 2], D[r, 0], D[r, 1], D[r, 2], tmin[r], tmax[r],
                           lo, hi, c0, c1, leaf, lt, v0, e1, e2, stack)
        return H


    # ------------------------------------------------------------------ #
    # Mixed reflection-diffraction candidates (RayTracer._mixed_paths)
    # ------------------------------------------------------------------ #
    @njit(cache=True, inline="always")
    def _plane(f, fnorm, foff, ground_z, GROUND):
        if f == GROUND:
            return 0.0, 0.0, 1.0, ground_z
        return fnorm[f, 0], fnorm[f, 1], fnorm[f, 2], foff[f]

    @njit(cache=True)
    def _on_face(f, px, py, pz, flo, fhi, ftri, tris, GROUND):
        if f == GROUND:
            return True
        if (px < flo[f, 0] - 1e-4 or py < flo[f, 1] - 1e-4 or pz < flo[f, 2] - 1e-4
                or px > fhi[f, 0] + 1e-4 or py > fhi[f, 1] + 1e-4 or pz > fhi[f, 2] + 1e-4):
            return False
        for k in range(ftri.shape[1]):
            t = ftri[f, k]
            if t < 0:                       # the triangles of a face come first in its row
                break
            ax, ay, az = tris[t, 0, 0], tris[t, 0, 1], tris[t, 0, 2]
            v1x, v1y, v1z = tris[t, 1, 0] - ax, tris[t, 1, 1] - ay, tris[t, 1, 2] - az
            v2x, v2y, v2z = tris[t, 2, 0] - ax, tris[t, 2, 1] - ay, tris[t, 2, 2] - az
            wx, wy, wz = px - ax, py - ay, pz - az
            d00 = v1x * v1x + v1y * v1y + v1z * v1z
            d01 = v1x * v2x + v1y * v2y + v1z * v2z
            d11 = v2x * v2x + v2y * v2y + v2z * v2z
            d20 = wx * v1x + wy * v1y + wz * v1z
            d21 = wx * v2x + wy * v2y + wz * v2z
            den = d00 * d11 - d01 * d01
            if abs(den) <= 1e-18:
                continue
            v = (d11 * d20 - d01 * d21) / den
            u = (d00 * d21 - d01 * d20) / den
            if v >= -1e-6 and u >= -1e-6 and u + v <= 1 + 1e-6:
                return True
        return False

    @njit(cache=True)
    def _seg_ok(ax, ay, az, bx, by, bz, f, fnorm, foff, flo, fhi, ftri, tris, ground_z, GROUND):
        nx_, ny_, nz_, off = _plane(f, fnorm, foff, ground_z, GROUND)
        dx, dy, dz = bx - ax, by - ay, bz - az
        den = dx * nx_ + dy * ny_ + dz * nz_
        if den == 0.0:
            return False
        t = (off - (ax * nx_ + ay * ny_ + az * nz_)) / den
        if not (t > 1e-9 and t < 1 - 1e-9):
            return False
        return _on_face(f, ax + t * dx, ay + t * dy, az + t * dz, flo, fhi, ftri, tris, GROUND)

    @njit(cache=True, inline="always")
    def _mirror(px, py, pz, f, fnorm, foff, ground_z, GROUND, NO_FACE):
        if f == NO_FACE:
            return px, py, pz
        nx_, ny_, nz_, off = _plane(f, fnorm, foff, ground_z, GROUND)
        s = 2.0 * (px * nx_ + py * ny_ + pz * nz_ - off)
        return px - s * nx_, py - s * ny_, pz - s * nz_

    @njit(cache=True, inline="always")
    def _wedge_angle(vx, vy, vz, x, ev, n0, t0):
        s = vx * ev[x, 0] + vy * ev[x, 1] + vz * ev[x, 2]
        ux, uy, uz = vx - s * ev[x, 0], vy - s * ev[x, 1], vz - s * ev[x, 2]
        a = math.atan2(ux * n0[x, 0] + uy * n0[x, 1] + uz * n0[x, 2], ux * t0[x, 0] + uy * t0[x, 1] + uz * t0[x, 2])
        if a < 0.0:
            a += 2.0 * math.pi
        return a

    @njit(cache=True)
    def _edge_pair_ok(tx, rxp, f, x, g, fnorm, foff, flo, fhi, ftri, tris, p0, ev, Le, n0, t0, nw,
                      lit_region, ground_z, GROUND, NO_FACE):
        sx, sy, sz = _mirror(tx[0], tx[1], tx[2], f, fnorm, foff, ground_z, GROUND, NO_FACE)
        dx, dy, dz = _mirror(rxp[0], rxp[1], rxp[2], g, fnorm, foff, ground_z, GROUND, NO_FACE)
        ax, ay, az = sx - p0[x, 0], sy - p0[x, 1], sz - p0[x, 2]
        s1 = ax * ev[x, 0] + ay * ev[x, 1] + az * ev[x, 2]
        qx, qy, qz = ax - s1 * ev[x, 0], ay - s1 * ev[x, 1], az - s1 * ev[x, 2]
        r1 = math.sqrt(qx * qx + qy * qy + qz * qz)
        wx, wy, wz = dx - p0[x, 0], dy - p0[x, 1], dz - p0[x, 2]
        s2 = wx * ev[x, 0] + wy * ev[x, 1] + wz * ev[x, 2]
        qx, qy, qz = wx - s2 * ev[x, 0], wy - s2 * ev[x, 1], wz - s2 * ev[x, 2]
        r2 = math.sqrt(qx * qx + qy * qy + qz * qz)
        sq = s1 + (s2 - s1) * r1 / max(r1 + r2, 1e-12)
        if not (sq > 1e-3 and sq < Le[x] - 1e-3 and r1 > 1e-3 and r2 > 1e-3):
            return False
        Qx, Qy, Qz = p0[x, 0] + sq * ev[x, 0], p0[x, 1] + sq * ev[x, 1], p0[x, 2] + sq * ev[x, 2]
        php = _wedge_angle(sx - Qx, sy - Qy, sz - Qz, x, ev, n0, t0)
        ph = _wedge_angle(dx - Qx, dy - Qy, dz - Qz, x, ev, n0, t0)
        lim = nw[x] * math.pi
        if php > lim or ph > lim:
            return False
        if not lit_region and abs(ph - php) < math.pi:
            return False
        if f != NO_FACE and not _seg_ok(sx, sy, sz, Qx, Qy, Qz, f, fnorm, foff, flo, fhi, ftri, tris, ground_z, GROUND):
            return False
        if g != NO_FACE and not _seg_ok(Qx, Qy, Qz, dx, dy, dz, g, fnorm, foff, flo, fhi, ftri, tris, ground_z, GROUND):
            return False
        return True

    @njit(parallel=True, cache=True)
    def edge_pairs_kernel(tx, rx, cands, per_rx, fnorm, foff, flo, fhi, ftri, tris, p0, ev, Le, n0, t0, nw,
                          lit_region, ground_z, GROUND, NO_FACE):
        """Pre-filter of (candidate, receiver) pairs for edge paths: ``(K, N)``
        mask, or ``(K, 1)`` for per-receiver rows ``(f, x, g, receiver)``."""
        K = cands.shape[0]
        N = 1 if per_rx else rx.shape[0]
        out = np.zeros((K, N), np.bool_)
        for k in prange(K):
            f, x, g = cands[k, 0], cands[k, 1], cands[k, 2]
            for r in range(N):
                ri = cands[k, 3] if per_rx else r
                out[k, r] = _edge_pair_ok(tx, rx[ri], f, x, g, fnorm, foff, flo, fhi, ftri, tris, p0, ev, Le,
                                          n0, t0, nw, lit_region, ground_z, GROUND, NO_FACE)
        return out

    # ------------------------------------------------------------------ #
    # Geometry of whole city areas
    # ------------------------------------------------------------------ #
    @njit(parallel=True, cache=True)
    def inside_face_kernel(f, P, flo, fhi, ftri, tris, GROUND):
        """Point ``P[i]`` lies on face ``f[i]`` (:meth:`RayTracer._inside_face`)."""
        M = f.shape[0]
        out = np.zeros(M, np.bool_)
        for i in prange(M):
            out[i] = _on_face(f[i], P[i, 0], P[i, 1], P[i, 2], flo, fhi, ftri, tris, GROUND)
        return out

    @njit(parallel=True, cache=True)
    def toward_faces_kernel(image, n, off, lo, hi, rx):
        """``(K, N)`` mask of :meth:`RayTracer._toward_faces`: the line from ``image[k]``
        to ``rx[r]`` crosses plane ``k`` between the two and inside the box ``lo[k], hi[k]``."""
        K, N = image.shape[0], rx.shape[0]
        out = np.zeros((K, N), np.bool_)
        for k in prange(K):
            ax, ay, az = image[k, 0], image[k, 1], image[k, 2]
            nx_, ny_, nz_ = n[k, 0], n[k, 1], n[k, 2]
            h = ax * nx_ + ay * ny_ + az * nz_
            up = off[k] - h
            for r in range(N):
                den = nx_ * rx[r, 0] + ny_ * rx[r, 1] + nz_ * rx[r, 2] - h
                if den == 0.0:
                    continue
                t = up / den
                if not (t > 0.0 and t < 1.0):
                    continue
                p = ax + t * (rx[r, 0] - ax)
                if not (p >= lo[k, 0] and p <= hi[k, 0]):
                    continue
                p = ay + t * (rx[r, 1] - ay)
                if not (p >= lo[k, 1] and p <= hi[k, 1]):
                    continue
                p = az + t * (rx[r, 2] - az)
                out[k, r] = p >= lo[k, 2] and p <= hi[k, 2]
        return out

    @njit(parallel=True, cache=True)
    def near_edges_kernel(tx, rx, ids, p0, ev, Le, n0, t0, nw):
        """``(edge, receiver)`` pairs that single diffraction can join, a mask
        ``(K, N)``. A little wider (1e-9) than the exact test, which follows in NumPy
        for the pairs that pass and alone decides."""
        K, N = ids.shape[0], rx.shape[0]
        out = np.zeros((K, N), np.bool_)
        slack, turn = 1e-9, 2.0 * math.pi
        for k in prange(K):
            x = ids[k]
            ex, ey, ez = ev[x, 0], ev[x, 1], ev[x, 2]
            ax, ay, az = tx[0] - p0[x, 0], tx[1] - p0[x, 1], tx[2] - p0[x, 2]
            s1 = ax * ex + ay * ey + az * ez
            qx, qy, qz = ax - s1 * ex, ay - s1 * ey, az - s1 * ez
            r1 = math.sqrt(qx * qx + qy * qy + qz * qz)
            if not r1 > 1e-3 - slack:
                continue
            lim = nw[x] * math.pi + slack
            a = _wedge_angle(qx, qy, qz, x, ev, n0, t0)
            if a > lim and a < turn - slack:
                continue
            for r in range(N):
                wx, wy, wz = rx[r, 0] - p0[x, 0], rx[r, 1] - p0[x, 1], rx[r, 2] - p0[x, 2]
                s2 = wx * ex + wy * ey + wz * ez
                qx, qy, qz = wx - s2 * ex, wy - s2 * ey, wz - s2 * ez
                r2 = math.sqrt(qx * qx + qy * qy + qz * qz)
                sq = s1 + (s2 - s1) * r1 / max(r1 + r2, 1e-12)
                if not (sq > 1e-3 - slack and sq < Le[x] - 1e-3 + slack and r2 > 1e-3 - slack):
                    continue
                a = _wedge_angle(qx, qy, qz, x, ev, n0, t0)
                out[k, r] = a <= lim or a >= turn - slack
        return out

    @njit(parallel=True, cache=True)
    def draw_tiles_kernel(rx, off, ct, n_tx, dens, K):
        """The systematic sampling of :meth:`RayTracer._draw_tiles`, one receiver per
        iteration, with the same operations in the same order as the array code:
        ``(drawn tiles (N, K), weights (N, K), number of different tiles (N,))``."""
        N, T = rx.shape[0], ct.shape[0]
        tiles = np.empty((N, K), np.int64)
        weight = np.empty((N, K))
        count = np.zeros(N, np.int64)
        for r in prange(N):
            est, cdf = np.empty(T), np.empty(T)
            total, last = 0.0, -1
            for i in range(T):
                wx, wy, wz = rx[r, 0] - ct[i, 0], rx[r, 1] - ct[i, 1], rx[r, 2] - ct[i, 2]
                e = 0.0
                c = wx * n_tx[i, 0] + wy * n_tx[i, 1] + wz * n_tx[i, 2]
                if c > 0.0:
                    d = max(math.sqrt(wx * wx + wy * wy + wz * wz), 1e-9)
                    c = c / d
                    if c > 1e-3:
                        e = dens[i] * c / (d * d)
                est[i] = e
                total += e
                cdf[i] = total
                if e > 0.0:
                    last = i
            if not total > 0.0:
                continue
            m, i, before = 0, 0, -1
            for k in range(K):
                q = (off[r] + k) / K * total
                while i < T and cdf[i] <= q:
                    i += 1
                t = min(i, last)
                if t == before:
                    weight[r, m - 1] += 1.0
                else:
                    tiles[r, m], weight[r, m] = t, 1.0
                    m += 1
                    before = t
            for j in range(m):
                weight[r, j] = weight[r, j] / (K * est[tiles[r, j]] / total)
            count[r] = m
        return tiles, weight, count

    @njit(parallel=True, cache=True)
    def coplanar_kernel(first, last, order, normal, lo, hi, gap):
        """Pairs ``(f, g < f)`` of :meth:`RayTracer._coplanar_faces` among the candidates
        ``order[first[f]:last[f]]``: once to count them, once to write them down."""
        F = len(first)
        count = np.zeros(F + 1, np.int64)
        out = np.empty((0, 2), np.int64)
        for write in (False, True):
            if write:
                count = np.cumsum(count)
                out = np.empty((count[-1], 2), np.int64)
            for f in prange(F):
                m = 0
                for i in range(first[f], last[f]):
                    g = order[i]
                    if g >= f:
                        continue
                    if (lo[f, 0] > hi[g, 0] + gap or hi[f, 0] < lo[g, 0] - gap or lo[f, 1] > hi[g, 1] + gap
                            or hi[f, 1] < lo[g, 1] - gap or lo[f, 2] > hi[g, 2] + gap or hi[f, 2] < lo[g, 2] - gap):
                        continue
                    if abs(normal[f, 0] * normal[g, 0] + normal[f, 1] * normal[g, 1] + normal[f, 2] * normal[g, 2]) > 1 - 1e-6:
                        if write:
                            out[count[f] + m, 0], out[count[f] + m, 1] = f, g
                        m += 1
                if not write:
                    count[f + 1] = m
        return out

if HAVE_NUMBA:
    @njit(cache=True, parallel=True)
    def tree_map_kernel(a, b, top, low, x0, y0, step, near):
        """:meth:`propagon.treemap.TreeMap.crossed`."""
        N, inside, edge = len(a), np.zeros(len(a)), np.full(len(a), -np.inf)
        for m in prange(N):
            dx, dy, dz = b[m, 0] - a[m, 0], b[m, 1] - a[m, 1], b[m, 2] - a[m, 2]
            flat = math.hypot(dx, dy)
            length = math.sqrt(flat * flat + dz * dz)
            n = max(1, int(math.ceil(flat / (0.5 * step))))
            metres, best = 0.0, -np.inf
            for q in range(n):
                t = (q + 0.5) / n
                i, j = int(math.floor((a[m, 1] + dy * t - y0) / step + 0.5)), int(math.floor((a[m, 0] + dx * t - x0) / step + 0.5))
                if i < 0 or j < 0 or i >= top.shape[0] or j >= top.shape[1] or not math.isfinite(top[i, j]):
                    continue
                z = a[m, 2] + dz * t
                if z < top[i, j] and z > low[i, j]:
                    metres += length / n
                d1, d2 = t * length, (1 - t) * length
                if min(d1, d2) * flat >= near * length and length > 0:
                    w = (top[i, j] - z) * flat / length * math.sqrt(2 * length / (d1 * d2))
                    if w > best:
                        best = w
            inside[m], edge[m] = metres, best
        return inside, edge
