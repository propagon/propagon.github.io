"""Dominant-path model: loss along the single strongest path through a plan.

Between two points most of the energy often arrives along one route, through
the doors of a corridor or around the corners of a few streets. The model
finds that route in a horizontal plan of walls and charges

``PL = PL(1 m) + 10 n log10(d) + sum of wall losses + sum of corner losses``

with ``d`` the length of the route, a fixed loss for every wall it crosses and
a loss proportional to the angle it turns at every corner. Reflections are
not followed, which makes the model fast and little sensitive to errors in
the map. It is a planning model: calibrate ``exponent`` and ``corner_loss``
with measurements when there are any.

The best route is not a plain shortest path because distance enters through a
logarithm. It is found as D. Applegate, A. Archer, D. S. Johnson, E.
Nikolova, M. Thorup and G. Yang do in "Wireless coverage prediction via
parametric shortest paths" (MobiHoc 2018, arXiv:1805.06420): shortest paths
for the linear cost ``loss + lambda d`` at a geometric series of ``lambda``,
of which the best is kept. With the default ratio of 1.5 the error of the
search itself stays below 0.2 dB. Typical wall and corner losses in
:data:`WALL_LOSS` and :data:`CORNER_LOSS` are the values that paper quotes
from the measurements of Plets et al."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

__all__ = ["DominantPathModel", "DominantPaths", "WALL_LOSS", "CORNER_LOSS"]

#: Loss [dB] of one crossing (thin walls, and two thick ones).
WALL_LOSS = {"glass": 2.0, "layered-drywall": 2.0, "wood": 6.0, "brick": 7.0, "concrete": 10.0,
             "thick-glass": 4.0, "thick-concrete": 15.0}
#: Corner loss [dB per 90 degrees of turn].
CORNER_LOSS = {"layered-drywall": 5.0, "concrete": 17.5}


@dataclass
class DominantPaths:
    """Result for ``N`` receivers: total ``loss`` [dB], route ``length`` [m],
    ``wall_loss`` and ``corner_loss`` [dB] on the way, and the ``routes`` as
    (K, 2) point lists (``None`` without a route)."""

    loss: np.ndarray
    length: np.ndarray
    wall_loss: np.ndarray
    corner_loss: np.ndarray
    routes: list

    @property
    def n_corners(self):
        return np.array([0 if r is None else len(r) - 2 for r in self.routes])


class DominantPathModel:
    """Dominant-path prediction in a plan of straight walls.

    ``walls`` (W, 2, 2) wall end points [m], ``wall_loss`` [dB] per crossing
    (number, array or name of :data:`WALL_LOSS`; ``inf`` cannot be crossed),
    ``corner_loss`` [dB/90 deg], ``exponent`` the path loss exponent.
    :meth:`from_scene` builds the plan from the buildings of a map."""

    def __init__(self, walls, wall_loss=np.inf, corner_loss: float = 17.5, exponent: float = 2.0,
                 ratio: float = 1.5):
        self.walls = np.asarray(walls, float).reshape(-1, 2, 2)
        if isinstance(wall_loss, str):
            wall_loss = WALL_LOSS[wall_loss]
        elif np.ndim(wall_loss) and len(wall_loss) and isinstance(wall_loss[0], str):
            wall_loss = [WALL_LOSS[w] for w in wall_loss]
        self.wall_loss = np.broadcast_to(np.asarray(wall_loss, float), (len(self.walls),)).copy()
        if isinstance(corner_loss, str):
            corner_loss = CORNER_LOSS[corner_loss]
        if np.any(self.wall_loss < 0) or corner_loss < 0 or exponent <= 0 or ratio <= 1:
            raise ValueError("losses must not be negative, exponent must be positive and ratio above 1")
        self.corner_loss, self.exponent, self.ratio = float(corner_loss), float(exponent), float(ratio)
        self.corners = self._corner_points()
        self._links = None

    @classmethod
    def from_scene(cls, scene, z: float = 1.5, wall_loss=np.inf, **kw) -> "DominantPathModel":
        """Plan of the buildings of a :class:`propagon.scene.Scene` that stand
        at height ``z`` [m]. Routes stay in that plane: paths over roofs are
        not found, so this suits street-level antennas."""
        w = []
        for b in scene.buildings:
            if b.base <= z < b.top:
                p = np.asarray(b.footprint, float)
                w.append(np.stack([p, np.roll(p, -1, axis=0)], axis=1))
        return cls(np.concatenate(w) if w else np.zeros((0, 2, 2)), wall_loss, **kw)

    # ------------------------------------------------------------------ plan
    def _corner_points(self, eps: float = 0.01):
        """One node next to each wall end round which a route can bend: in
        the middle of the free angle, if that is wider than 180 degrees."""
        ends = {}
        for a, b in self.walls:
            for p, q in ((a, b), (b, a)):
                ends.setdefault((round(p[0], 3), round(p[1], 3)), []).append(math.atan2(q[1] - p[1], q[0] - p[0]))
        out = []
        for (x, y), ang in ends.items():
            ang = sorted(ang)
            gaps = [(ang[(i + 1) % len(ang)] - a) % (2 * math.pi) or 2 * math.pi for i, a in enumerate(ang)]
            i = int(np.argmax(gaps))
            if gaps[i] > math.pi + 1e-6:
                m = ang[i] + gaps[i] / 2
                out.append((x + eps * math.cos(m), y + eps * math.sin(m)))
        return np.array(out).reshape(-1, 2)

    def crossing_loss(self, a, b, chunk: int = 4_000_000):
        """Sum of wall losses [dB] on the straight lines ``a -> b`` ((N, 2) each)."""
        a, b = np.broadcast_arrays(np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float)))
        out = np.zeros(len(a))
        W = len(self.walls)
        if not W:
            return out
        p, r = self.walls[:, 0], self.walls[:, 1] - self.walls[:, 0]
        step = max(1, chunk // W)
        for s in range(0, len(a), step):
            o, d = a[s:s + step, None], (b - a)[s:s + step, None]
            den = d[..., 0] * r[:, 1] - d[..., 1] * r[:, 0]
            w = p - o
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (w[..., 0] * r[:, 1] - w[..., 1] * r[:, 0]) / den
                u = (w[..., 0] * d[..., 1] - w[..., 1] * d[..., 0]) / den
                hit = (den != 0) & (t > 0) & (t < 1) & (u >= 0) & (u < 1)
            out[s:s + step] = np.where(hit, self.wall_loss, 0.0).sum(1)
        return out

    def _graph(self):
        """Usable corner-to-corner links: target, length, loss and heading per corner."""
        if self._links is None:
            C, n = self.corners, len(self.corners)
            i, j = np.triu_indices(n, 1)
            los = self.crossing_loss(C[i], C[j]) if n > 1 else np.zeros(0)
            ok = np.isfinite(los)
            i, j, los = i[ok], j[ok], los[ok]
            I, J, L = np.r_[i, j], np.r_[j, i], np.r_[los, los]
            v = C[J] - C[I]
            order = np.argsort(I, kind="stable")
            I, J, L, v = I[order], J[order], L[order], v[order]
            cut = np.searchsorted(I, np.arange(n + 1))
            d, h = np.hypot(v[:, 0], v[:, 1]), np.arctan2(v[:, 1], v[:, 0])
            self._links = [(J[a:b], d[a:b], L[a:b], h[a:b]) for a, b in zip(cut[:-1], cut[1:])]
        return self._links

    # ------------------------------------------------------------------ search
    def _turn(self, h1, h0):
        return self.corner_loss * np.abs((h1 - h0 + np.pi) % (2 * np.pi) - np.pi) / (np.pi / 2)

    def _search(self, tx, lam):
        """Best arrivals at every corner for cost ``loss + lam d``: per corner a
        list of (cost, heading, length, walls, turns, previous corner, index)."""
        C, links = self.corners, self._graph()
        n = len(C)
        arr = [[] for _ in range(n)]
        v = C - tx
        w0 = self.crossing_loss(tx, C)
        heap = []
        for k in np.nonzero(np.isfinite(w0))[0]:
            d = math.hypot(*v[k])
            heap.append((w0[k] + lam * d, int(k), math.atan2(v[k, 1], v[k, 0]), d, float(w0[k]), 0.0, -1, -1))
        heapq.heapify(heap)
        label = [np.full(len(x[0]), np.inf) for x in links]      # best cost of each outgoing link
        while heap:
            c, k, h, d, w, t, pk, pi = heapq.heappop(heap)
            # another arrival that can turn into this heading at no greater cost makes this one useless
            if any(c >= a[0] + self._turn(h, a[1]) - 1e-12 for a in arr[k]):
                continue
            arr[k].append((c, h, d, w, t, pk, pi))
            me = len(arr[k]) - 1
            J, dj, wj, hj = links[k]
            turn = self._turn(hj, h)
            cost = c + turn + wj + lam * dj
            for m in np.nonzero(cost < label[k] - 1e-12)[0]:
                label[k][m] = cost[m]
                heapq.heappush(heap, (float(cost[m]), int(J[m]), float(hj[m]), d + float(dj[m]), w + float(wj[m]),
                                      t + float(turn[m]), k, me))
        return arr

    def predict(self, tx, rx, fc: float) -> DominantPaths:
        """Loss from ``tx`` (2,) or (3,) to the receivers ``rx`` (N, 2) or (N, 3).
        Heights only lengthen the route."""
        tx = np.asarray(tx, float)
        rx = np.atleast_2d(np.asarray(rx, float))
        dz = (rx[:, 2] if rx.shape[1] > 2 else np.zeros(len(rx))) - (tx[2] if len(tx) > 2 else 0.0)
        if rx.shape[1] < 3 or len(tx) < 3:
            dz = np.zeros(len(rx))
        p, q = tx[:2], rx[:, :2]
        N, n = len(q), len(self.corners)
        alpha = 10 * self.exponent / math.log(10)
        flat = np.hypot(*(q - p).T)
        length = np.hypot(flat, dz)
        walls, turns = self.crossing_loss(p, q), np.zeros(N)

        def cost(d, loss):
            return loss + alpha * np.log(np.maximum(d, 1.0))
        best = cost(length, walls)
        routes = [np.stack([p, x]) if np.isfinite(b) else None for x, b in zip(q, best)]
        if n and N:
            wr = np.stack([self.crossing_loss(c, q) for c in self.corners])                       # (n, N)
            vr = q[None] - self.corners[:, None]
            dr, hr = np.hypot(vr[..., 0], vr[..., 1]), np.arctan2(vr[..., 1], vr[..., 0])
            lo = max(1.0, float(flat.min()))
            span = np.concatenate([self.corners, q, p[None]])
            hi = 4 * float(np.hypot(*np.ptp(span, axis=0))) + lo
            for lam in alpha / np.geomspace(lo, hi, int(math.ceil(math.log(hi / lo) / math.log(self.ratio))) + 1):
                arr = self._search(p, lam)
                flatarr = [(k, i, a) for k, lst in enumerate(arr) for i, a in enumerate(lst)]
                if not flatarr:
                    break
                for s in range(0, len(flatarr), 256):
                    part = flatarr[s:s + 256]
                    k = np.array([x[0] for x in part])
                    _, h, d, w, t = (np.array([x[2][m] for x in part])[:, None] for m in range(5))
                    D = np.hypot(d + dr[k], dz)
                    T = t + self._turn(hr[k], h)
                    Wl = w + wr[k]
                    tot = cost(D, Wl + T)
                    j = np.argmin(tot, axis=0)
                    c = tot[j, np.arange(N)]
                    for r in np.nonzero(c < best - 1e-9)[0]:
                        b = j[r]
                        best[r], length[r], walls[r], turns[r] = c[r], D[b, r], Wl[b, r], T[b, r]
                        route, node, idx = [q[r]], part[b][0], part[b][1]
                        while node >= 0:
                            route.append(self.corners[node])
                            node, idx = arr[node][idx][5:7]
                        routes[r] = np.array([p] + route[::-1])
        fs1 = 20 * math.log10(4 * math.pi * fc / 299792458.0)
        lost = ~np.isfinite(best)
        length[lost], turns[lost] = np.nan, np.nan
        return DominantPaths(best + fs1, length, walls, turns, routes)

    def coverage(self, tx, x, y, fc: float, z: float | None = None, scene=None) -> np.ndarray:
        """Loss map [dB] (len(y), len(x)); NaN inside the buildings of ``scene``."""
        X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
        pts = np.c_[X.ravel(), Y.ravel()]
        out = np.full(len(pts), np.nan)
        use = np.ones(len(pts), bool)
        if scene is not None:
            use = scene.inside(np.c_[pts, np.full(len(pts), 1.5 if z is None else z)]) < 0
        if z is not None:
            pts = np.c_[pts, np.full(len(pts), float(z))]
        out[use] = self.predict(tx, pts[use], fc).loss
        return out.reshape(X.shape)
