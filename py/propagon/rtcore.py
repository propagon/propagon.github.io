"""Ray-casting core of the ray tracer: a bounding volume hierarchy (BVH) over the
scene triangles and wavefront traversal on the compute backend (2.4).

The tracer asks two questions millions of times: *is this segment blocked?*
(any hit) and *what does this ray hit first?* (closest hit). Testing every ray
against every building box costs ``rays x buildings``; a BVH cuts it to about
``rays x log(triangles)``.

Build
-----
:class:`BVH` sorts the triangles into a binary tree of axis-aligned boxes, top
down, splitting each node at the median centroid of its longest axis until a
leaf holds at most ``leaf_size`` triangles. The tree is stored as flat arrays
(node boxes, two child indices, a leaf index) so it can live on a GPU.

Traversal
---------
Rays are not followed one at a time. All rays advance together through the tree
one level per step ("wavefront" traversal): the frontier is a list of
``(ray, node)`` pairs; each step tests all pairs against their node boxes in one
array operation, replaces surviving inner nodes by their two children and tests
the triangles of surviving leaves (Moller-Trumbore). Closest-hit queries keep the
nearest distance found so far per ray (a scatter-minimum) and drop pairs whose
box starts behind it. Each step is a handful of large array operations, which is
what NumPy, PyTorch (CUDA, Apple MPS or CPU) and CuPy all run well; the same
code runs on all three (see :func:`propagon.set_backend`).

Rays are processed in chunks so the frontier stays within the backend's
``max_elements``. Results match the brute-force tests of 2.3 exactly (same hits
and distances, ties aside): the BVH only removes tests that cannot hit.
"""

from __future__ import annotations

import numpy as np

from .backend import Backend, get_backend

__all__ = ["BVH"]


# --------------------------------------------------------------------------- #
# Array helpers that work on NumPy, PyTorch and CuPy
# --------------------------------------------------------------------------- #

class _Ops:
    def __init__(self, be: Backend):
        self.be = be
        self.torch = be.name == "torch"
        self.xp = be.xp
        if self.torch:
            import torch
            self._t = torch

    def f(self, a):
        """Float array on the device in the working precision."""
        return self.be.asarray(a)

    def i(self, a):
        a = np.asarray(a, dtype=np.int64)
        if self.torch:
            return self._t.as_tensor(a, device=self.be.device)
        return self.xp.asarray(a)

    def b(self, a):
        a = np.asarray(a, dtype=bool)
        if self.torch:
            return self._t.as_tensor(a, device=self.be.device)
        return self.xp.asarray(a)

    def arange(self, n):
        if self.torch:
            return self._t.arange(n, device=self.be.device)
        return self.xp.arange(n)

    def full(self, n, v, like_float=True):
        if self.torch:
            dt = self.be.fdtype if like_float else self._t.int64
            return self._t.full((n,), v, dtype=dt, device=self.be.device)
        return self.xp.full(n, v, dtype=self.be.fdtype if like_float else np.int64)

    def zeros_bool(self, n):
        if self.torch:
            return self._t.zeros(n, dtype=self._t.bool, device=self.be.device)
        return self.xp.zeros(n, dtype=bool)

    def nz(self, m):
        if self.torch:
            return self._t.nonzero(m).reshape(-1)
        return self.xp.nonzero(m)[0]

    def cat(self, parts):
        if self.torch:
            return self._t.cat(parts)
        return self.xp.concatenate(parts)

    def amax(self, x, axis):
        return x.amax(axis) if self.torch else x.max(axis)

    def amin(self, x, axis):
        return x.amin(axis) if self.torch else x.min(axis)

    def minimum(self, a, b):
        return self._t.minimum(a, b) if self.torch else self.xp.minimum(a, b)

    def maximum(self, a, b):
        return self._t.maximum(a, b) if self.torch else self.xp.maximum(a, b)

    def scatter_min(self, target, idx, val):
        """``target[idx] = min(target[idx], val)`` with repeated indices."""
        if self.torch:
            target.scatter_reduce_(0, idx, val, reduce="amin")
        elif self.be.name == "cupy":
            import cupyx
            cupyx.scatter_min(target, idx, val)
        else:
            np.minimum.at(target, idx, val)

    def where(self, m, a, b):
        if self.torch:
            return self._t.where(m, a, self._t.as_tensor(b, dtype=a.dtype, device=a.device))
        return self.xp.where(m, a, b)

    def numpy(self, a):
        return self.be.to_numpy(a)


def _cross(a, b):
    """Cross product on the last axis (backend independent)."""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx


def _dot3(a, c):
    return a[..., 0] * c[0] + a[..., 1] * c[1] + a[..., 2] * c[2]


# --------------------------------------------------------------------------- #
# The tree
# --------------------------------------------------------------------------- #

def _use_kernels(be: Backend | None = None):
    """Compiled kernels (numba), unless turned off. With a backend: only where its rays run on the
    CPU in double precision, NumPy or PyTorch."""
    from .kernels import HAVE_NUMBA
    return HAVE_NUMBA and USE_KERNELS and (be is None or be.name == "numpy" or (
        be.name == "torch" and str(be.device).startswith("cpu") and be.precision == "double"))


USE_KERNELS = True          # set False to force the array traversal on the CPU


class BVH:
    """Bounding volume hierarchy over triangles ``(T, 3, 3)``.

    Triangle indices in all results refer to the input order. ``leaf_size`` is
    the most triangles per leaf (default 8).
    """

    def __init__(self, triangles, leaf_size: int = 8):
        tris = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
        self.n_triangles = len(tris)
        self.leaf_size = int(max(1, leaf_size))
        self.v0 = tris[:, 0] if len(tris) else np.zeros((0, 3))
        self.e1 = tris[:, 1] - tris[:, 0] if len(tris) else np.zeros((0, 3))
        self.e2 = tris[:, 2] - tris[:, 0] if len(tris) else np.zeros((0, 3))
        self._build(tris)
        self._dev = {}

    # ------------------------------------------------------------------ #
    def _build(self, tris):
        T = len(tris)
        if T == 0:
            self.lo = np.zeros((0, 3))
            self.hi = np.zeros((0, 3))
            self.child = np.zeros((0, 2), np.int64)
            self.leaf = np.zeros(0, np.int64)
            self.leaf_tris = np.zeros((0, self.leaf_size), np.int64)
            self.depth = 0
            return
        tlo, thi = tris.min(1), tris.max(1)
        cen = 0.5 * (tlo + thi)
        lo, hi, child, leaf, leaf_rows = [], [], [], [], []
        # iterative top-down build; each stack entry: (node id, triangle ids, depth)
        lo.append(None), hi.append(None), child.append([-1, -1]), leaf.append(-1)
        stack = [(0, np.arange(T), 0)]
        depth = 0
        L = self.leaf_size
        while stack:
            nid, ids, dep = stack.pop()
            depth = max(depth, dep)
            lo[nid] = tlo[ids].min(0)
            hi[nid] = thi[ids].max(0)
            if len(ids) <= L:
                leaf[nid] = len(leaf_rows)
                row = np.full(L, -1, np.int64)
                row[:len(ids)] = ids
                leaf_rows.append(row)
                continue
            c = cen[ids]
            ext = c.max(0) - c.min(0)
            ax = int(np.argmax(ext))
            if ext[ax] <= 0:                       # identical centroids: split by count
                order = np.arange(len(ids))
            else:
                order = np.argsort(c[:, ax], kind="stable")
            half = len(ids) // 2
            left, right = ids[order[:half]], ids[order[half:]]
            kids = []
            for part in (left, right):
                lo.append(None), hi.append(None), child.append([-1, -1]), leaf.append(-1)
                kids.append(len(lo) - 1)
                stack.append((kids[-1], part, dep + 1))
            child[nid] = kids
        self.lo = np.array(lo, float) - 1e-6
        self.hi = np.array(hi, float) + 1e-6
        self.child = np.array(child, np.int64)
        self.leaf = np.array(leaf, np.int64)
        self.leaf_tris = np.array(leaf_rows, np.int64)
        self.depth = depth

    @property
    def n_nodes(self):
        return len(self.leaf)

    def _arrays(self, be: Backend):
        key = (be.name, str(be.device), be.precision)
        if key not in self._dev:
            op = _Ops(be)
            lt = self.leaf_tris
            safe = np.maximum(lt, 0)
            self._dev[key] = dict(
                lo=op.f(self.lo), hi=op.f(self.hi), c0=op.i(self.child[:, 0]), c1=op.i(self.child[:, 1]),
                leaf=op.i(self.leaf), lt=op.i(lt),
                # per-leaf triangle data (NL, L, 3), padded entries are degenerate (invalid)
                v0=op.f(self.v0[safe]), e1=op.f(self.e1[safe]), e2=op.f(self.e2[safe]), valid=op.b(lt >= 0))
        return self._dev[key]

    # ------------------------------------------------------------------ #
    def _traverse(self, o, d, tmin, tmax, closest: bool, be: Backend | None = None):
        """Shared wavefront traversal. ``o, d (N, 3)`` NumPy; ray points
        ``o + t d`` with ``t`` in ``(tmin, tmax)``. Returns ``hit (N,) bool`` (any
        hit) or ``(t (N,), tri (N,))`` (closest hit)."""
        be = be or get_backend()
        op = _Ops(be)
        N = len(o)
        if closest:
            t_out = np.full(N, np.inf)
            i_out = np.full(N, -1, np.int64)
        else:
            h_out = np.zeros(N, bool)
        if N == 0 or self.n_triangles == 0:
            return (t_out, i_out) if closest else h_out
        if _use_kernels(be):
            from . import kernels
            K = self._dev.get("numba")
            if K is None:
                K = self._dev["numba"] = kernels.bvh_arrays(self)
            args = (np.ascontiguousarray(o, float), np.ascontiguousarray(d, float),
                    np.ascontiguousarray(tmin, float), np.ascontiguousarray(tmax, float)) + K
            with kernels.threads_for(N):
                if not closest:
                    return kernels.any_hit_kernel(*args)
                t, i = kernels.closest_hit_kernel(*args)
            found = i >= 0
            return np.where(found, t, np.inf), np.where(found, i, -1)
        A = self._arrays(be)
        L = self.leaf_size
        # rays per chunk: the frontier holds a few pairs per ray and level
        rows = int(max(1024, be.max_elements // (16 * L)))
        if be.name == "numpy" or be.name == "torch" and str(be.device).startswith("cpu"):
            rows = min(rows, 4096)                   # on a CPU the work arrays then stay in its cache
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_all = 1.0 / np.where(d == 0, 1e-300, d)
        for s in range(0, N, rows):
            sl = slice(s, min(N, s + rows))
            n = sl.stop - sl.start
            O = op.f(o[sl])
            D = op.f(d[sl])
            INV = op.f(inv_all[sl])
            T0 = op.f(tmin[sl])
            T1 = op.f(tmax[sl])
            if closest:
                best = op.f(np.asarray(tmax[sl], float).copy())
                bidx = op.full(n, -1, like_float=False)
            else:
                hit = op.zeros_bool(n)
            ray = op.arange(n)
            node = op.i(np.zeros(n, np.int64))
            while ray.shape[0]:
                inv = INV[ray]
                orr = O[ray]
                p1 = (A["lo"][node] - orr) * inv
                p2 = (A["hi"][node] - orr) * inv
                tn = op.amax(op.minimum(p1, p2), -1)
                tf = op.amin(op.maximum(p1, p2), -1)
                lim = best[ray] if closest else T1[ray]
                keep = (tf >= op.maximum(tn, T0[ray])) & (tn <= lim)
                if not closest:
                    keep = keep & ~hit[ray]
                ray, node = ray[keep], node[keep]
                if not ray.shape[0]:
                    break
                lf = A["leaf"][node]
                isleaf = lf >= 0
                if bool(isleaf.any()):
                    li = op.nz(isleaf)
                    r, lid = ray[li], lf[li]
                    v0, e1, e2, ok = A["v0"][lid], A["e1"][lid], A["e2"][lid], A["valid"][lid]
                    dd = D[r][:, None, :]
                    pv = _cross(dd, e2)
                    det = e1[..., 0] * pv[0] + e1[..., 1] * pv[1] + e1[..., 2] * pv[2]
                    ok = ok & (abs(det) > 1e-14)
                    one = det * 0 + 1
                    invdet = (ok * 1.0) / (det * ok + (one - ok * 1.0))
                    tv = O[r][:, None, :] - v0
                    u = (tv[..., 0] * pv[0] + tv[..., 1] * pv[1] + tv[..., 2] * pv[2]) * invdet
                    qv = _cross(tv, e1)
                    v = (dd[..., 0] * qv[0] + dd[..., 1] * qv[1] + dd[..., 2] * qv[2]) * invdet
                    t = (e2[..., 0] * qv[0] + e2[..., 1] * qv[1] + e2[..., 2] * qv[2]) * invdet
                    t0r = T0[r][:, None]
                    t1r = (best[r] if closest else T1[r])[:, None]
                    h = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > t0r) & (t < t1r)
                    if closest:
                        tt = op.where(h, t, 3e38)
                        tmin_pair = op.amin(tt, -1)
                        good = tmin_pair < 1e38
                        if bool(good.any()):
                            gi = op.nz(good)
                            rr, tp = r[gi], tmin_pair[gi]
                            op.scatter_min(best, rr, tp)
                            # the pair(s) that produced the new minimum write their triangle
                            win = op.nz(tp <= best[rr])
                            if win.shape[0]:
                                kk = (tt[gi[win]] <= tp[win][:, None])
                                col = (kk * 1).argmax(-1)
                                tri = A["lt"][lid[gi[win]], col]
                                bidx[rr[win]] = tri
                    else:
                        hp = h.any(-1)
                        if bool(hp.any()):
                            hit[r[op.nz(hp)]] = True
                    inner = op.nz(~isleaf)
                    ray, node = ray[inner], node[inner]
                if not ray.shape[0]:
                    break
                ray = op.cat([ray, ray])
                node = op.cat([A["c0"][node], A["c1"][node]])
            if closest:
                bt = op.numpy(best).astype(float)
                bi = op.numpy(bidx).astype(np.int64)
                found = bi >= 0
                t_out[sl] = np.where(found, bt, np.inf)
                i_out[sl] = np.where(found, bi, -1)
            else:
                h_out[sl] = op.numpy(hit).astype(bool)
        return (t_out, i_out) if closest else h_out

    def any_hit(self, a, b, margin: float = 1e-3, be: Backend | None = None) -> np.ndarray:
        """True where the open segment ``a -> b`` (``margin`` metres trimmed at
        both ends) crosses a triangle."""
        a = np.atleast_2d(np.asarray(a, float))
        b = np.atleast_2d(np.asarray(b, float))
        a, b = np.broadcast_arrays(a, b)
        d = b - a
        Lg = np.linalg.norm(d, axis=1)
        tmin = np.minimum(margin / np.maximum(Lg, 1e-12), 0.49)
        return self._traverse(a, d, tmin, 1.0 - tmin, closest=False, be=be)

    def closest_hit(self, origins, directions, t_max=None, min_distance: float = 1e-3,
                    be: Backend | None = None):
        """Nearest hit of rays ``origins + t directions``: ``(t, triangle)``,
        ``t = inf`` and ``-1`` for misses. ``t`` is in units of ``|direction|``;
        hits closer than ``min_distance`` metres are ignored."""
        o = np.atleast_2d(np.asarray(origins, float))
        d = np.atleast_2d(np.asarray(directions, float))
        o, d = np.broadcast_arrays(o, d)
        N = len(o)
        tmax = np.full(N, np.inf) if t_max is None else np.broadcast_to(np.asarray(t_max, float), (N,)).copy()
        tmax = np.where(np.isfinite(tmax), tmax, 1e30)
        tmin = min_distance / np.maximum(np.linalg.norm(d, axis=1), 1e-12)
        t, i = self._traverse(o, d, tmin, tmax, closest=True, be=be)
        return t, i
