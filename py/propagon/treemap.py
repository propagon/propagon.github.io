"""The trees of a whole town, from a map of their heights.

:meth:`Scene.add_tree <propagon.scene.Scene.add_tree>` describes one crown in detail. A town has thousands of trees, and
all that is known of them is how high they are. :meth:`Scene.set_tree_map <propagon.scene.Scene.set_tree_map>` takes such a map,
:meth:`Scene.fetch_tree_map <propagon.scene.Scene.fetch_tree_map>` gets the open one of Meta and the World Resources Institute, which
covers the Earth::

    scene, attribution = propagon.atlas.city_scene(51.5305, -0.134, 500)
    scene.fetch_tree_map()
    paths = propagon.RayTracer(scene).trace(tx, rx, 2.6e9)

Each straight piece of a path that passes through leaves loses power. Two waves are added, as Recommendation ITU-R P.833 does: the one
through the leaves, weakened by Weissberger's fit to measurements, and the one that bends over the crowns, as over a knife edge.
What the leaves scatter, and trunks, are left out.
"""
from __future__ import annotations

import numpy as np

from .geometry import wavelength

NEAR = 2.0                # crowns nearer than this to the end of a piece do not count as an edge to bend over (m)


def leaf_loss_db(depth, fc: float) -> np.ndarray:
    """Loss in dB of ``depth`` metres of trees in leaf (Weissberger 1982, 0.23 to 95 GHz, up to 400 m): 0.45 f^0.284 d up to
    14 m and 1.33 f^0.284 d^0.588 beyond, with f in GHz."""
    d, q = np.asarray(depth, float), (fc / 1e9) ** 0.284
    return np.where(d <= 14.0, 0.45 * q * d, 1.33 * q * np.maximum(d, 14.0) ** 0.588)


def edge_loss_db(nu) -> np.ndarray:
    """Loss in dB of a knife edge (Recommendation ITU-R P.526, for ``nu`` above -0.78; no loss below)."""
    v = np.maximum(np.asarray(nu, float), -0.78) - 0.1
    return np.where(np.asarray(nu, float) > -0.78, np.maximum(6.9 + 20 * np.log10(np.sqrt(v * v + 1) + v), 0.0), 0.0)


class TreeMap:
    """Heights of trees on an even grid: ``top[i, j]`` and ``low[i, j]`` are the upper and lower end of the leaves (m, in the
    coordinates of the scene) at ``(x0 + j step, y0 + i step)``, ``top`` is -inf where no tree stands."""

    def __init__(self, top, low, x0: float, y0: float, step: float, medium=None):
        self.top, self.low = np.ascontiguousarray(top, np.float32), np.ascontiguousarray(low, np.float32)
        self.x0, self.y0, self.step = float(x0), float(y0), float(step)
        if self.top.shape != self.low.shape or self.top.ndim != 2 or not self.step > 0:
            raise ValueError("top and low are tables of the same size, step is a length")
        from .volumes import get_medium
        self.medium = None if medium is None else get_medium(medium)
        self.medium_name = medium if isinstance(medium, str) else None      # what a file keeps of it

    @property
    def cover(self) -> float:
        """Share of the map under trees."""
        return float(np.isfinite(self.top).mean()) if self.top.size else 0.0

    def crossed(self, a, b) -> tuple:
        """For the straight pieces ``a -> b (N, 3)``: metres inside leaves, and how far the crowns reach above the piece, as the
        Fresnel number of the highest one times the root of the wavelength (-inf without a crown)."""
        a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
        from . import kernels
        if kernels.HAVE_NUMBA:
            with kernels.threads_for(100 * len(a)):
                return kernels.tree_map_kernel(np.ascontiguousarray(a), np.ascontiguousarray(b), self.top, self.low, self.x0, self.y0, self.step, NEAR)
        inside, edge = np.zeros(len(a)), np.full(len(a), -np.inf)
        flat = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
        length = np.linalg.norm(b - a, axis=1)
        n = np.maximum(1, np.ceil(flat / (0.5 * self.step))).astype(int)
        at = 0
        while at < len(a):                                                   # pieces of a million samples
            to = max(at + 1, int(np.searchsorted(np.cumsum(n[at:]), 1_000_000)) + at)
            k = np.repeat(np.arange(at, to), n[at:to])
            t = (np.arange(len(k)) - np.repeat(np.cumsum(n[at:to]) - n[at:to], n[at:to]) + 0.5) / n[k]
            i, j = (np.floor((a[k, c] + (b[k, c] - a[k, c]) * t - o) / self.step + 0.5).astype(int) for c, o in ((1, self.y0), (0, self.x0)))
            on = np.flatnonzero((i >= 0) & (j >= 0) & (i < self.top.shape[0]) & (j < self.top.shape[1]))
            on = on[np.isfinite(self.top[i[on], j[on]])]
            k, t, top, low = k[on], t[on], self.top[i[on], j[on]].astype(float), self.low[i[on], j[on]].astype(float)
            z = a[k, 2] + (b[k, 2] - a[k, 2]) * t
            leaves = (z < top) & (z > low)
            np.add.at(inside, k[leaves], (length / n)[k[leaves]])
            d1, d2 = t * length[k], (1 - t) * length[k]
            far = (np.minimum(d1, d2) * flat[k] >= NEAR * length[k]) & (length[k] > 0)
            k, d1, d2 = k[far], d1[far], d2[far]
            np.maximum.at(edge, k, (top - z)[far] * flat[k] / length[k] * np.sqrt(2 * length[k] / (d1 * d2)))
            at = to
        return inside, edge

    def loss_db(self, a, b, fc: float) -> np.ndarray:
        """Loss in dB of the straight pieces ``a -> b (N, 3)`` at the carrier ``fc``."""
        return self._loss(*self.crossed(a, b), fc)

    def _loss(self, inside, edge, fc):
        leaves = leaf_loss_db(inside, fc) if self.medium is None else inside * float(self.medium.loss_db(fc, "V"))
        with np.errstate(invalid="ignore"):
            over = np.where(np.isfinite(edge), 10 ** (-edge_loss_db(np.maximum(edge, -1e6) / np.sqrt(wavelength(fc))) / 10), 0.0)
        return np.where(inside > 0, np.maximum(-10 * np.log10(np.minimum(10 ** (-leaves / 10) + over, 1.0)), 0.0), 0.0)


def _near_buildings(scene, x, y, clear: float) -> np.ndarray:
    """Cells of the grid less than ``clear`` metres away from the outline of a building, or inside it."""
    from .scene import points_in_polygon
    out = np.zeros((len(y), len(x)), bool)
    for q in scene.buildings:
        p = np.asarray(q.footprint, float)
        (j0, i0), (j1, i1) = ((np.searchsorted(x, c[0]), np.searchsorted(y, c[1])) for c in (p.min(0) - clear, p.max(0) + clear))
        if i1 <= i0 or j1 <= j0:
            continue
        X, Y = np.meshgrid(x[j0:j1], y[i0:i1])
        at = np.c_[X.ravel(), Y.ravel()]
        near = points_in_polygon(at, p)
        left = np.flatnonzero(~near)
        if clear > 0 and len(left):
            e = np.roll(p, -1, axis=0) - p
            v = at[left][:, None] - p[None]
            t = np.clip(np.einsum("ijk,jk->ij", v, e) / np.maximum((e * e).sum(1), 1e-12), 0, 1)
            near[left] = (np.linalg.norm(v - t[..., None] * e, axis=2) < clear).any(1)
        out[i0:i1, j0:j1] |= near.reshape(X.shape)
    return out


def tree_map(scene, heights, x, y, base: float = 2.5, least: float = 3.0, clear: float = 3.0, medium=None) -> TreeMap:
    """The :class:`TreeMap` of a scene from heights above the ground (see :meth:`Scene.set_tree_map <propagon.scene.Scene.set_tree_map>`)."""
    h, x, y = np.nan_to_num(np.asarray(heights, float)), np.asarray(x, float), np.asarray(y, float)
    if h.shape != (len(y), len(x)) or len(x) < 2 or len(y) < 2:
        raise ValueError("heights has shape (len(y), len(x)), with at least two places each way")
    step = (x[-1] - x[0]) / (len(x) - 1)
    if not step > 0 or np.abs(np.diff(x) - step).max() > 1e-3 * step or np.abs(np.diff(y) - step).max() > 1e-3 * step:
        raise ValueError("x and y rise in steps of the same length")
    ground = np.full(h.shape, scene.ground_z) if scene.terrain is None else scene.terrain.height(*np.meshgrid(x, y))
    trees = (h >= least) & (h > base) & ~_near_buildings(scene, x, y, clear)
    return TreeMap(np.where(trees, ground + h, -np.inf), ground + base, x[0], y[0], step, medium)


def through_trees(rt, tx, rx, fc, recs):
    """The path records of a ray tracer with the loss of the tree map of its scene on every straight piece."""
    trees = rt.scene.tree_map
    recs = [r for r in recs if r is not None and len(r["rx"])]
    A, B, own = [], [], []
    for q, r in enumerate(recs):
        n = len(r["rx"])
        P = np.asarray(r["points"], float).reshape(n, -1, 3)
        here, last = np.repeat(np.asarray(tx, float)[None], n, 0), np.isfinite(P[..., 0]).sum(1)
        for j in range(P.shape[1] + 1):
            w = np.flatnonzero(last >= j)
            to = np.where((last[w] == j)[:, None], rx[r["rx"][w]], P[w, min(j, P.shape[1] - 1)] if P.shape[1] else 0.0)
            A.append(here[w])
            B.append(to)
            own.append((q, w))
            here[w] = to
    if not A:
        return recs
    inside, edge = rt._keep("trees", trees.crossed, np.concatenate(A), np.concatenate(B))
    loss = trees._loss(inside, edge, fc)
    total, at = [np.zeros(len(r["rx"])) for r in recs], 0
    for q, w in own:
        total[q][w] += loss[at:at + len(w)]
        at += len(w)
    return [dict(r, a=r["a"] * 10 ** (-t / 20)[:, None, None]) if t.any() else r for r, t in zip(recs, total)]
