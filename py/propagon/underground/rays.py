"""Rays across a tunnel of any shape, for the field close to the antenna.

Far from the antenna a few hundred modes carry the field. Close to it, or at high frequencies, waves cross the tunnel at
steeper angles than those of any mode one can afford to compute, and rays describe them well. In a tunnel that does not
change along its length the way of a ray across the tunnel does not depend on how far it travels along it: it runs like a
ball on a billiard table with the shape of the cross-section. :class:`Billiard` finds these ways once for each pair of
points across the tunnel, with the focusing by curved walls, and :meth:`Billiard.field` puts them to use at any distance.

The mean level agrees with all modes of round and arched tunnels within about 0.5 dB. Where every ray meets again, with both
antennas on the axis of a full round pipe, single places can be off by up to 8 dB.
"""
from __future__ import annotations

import numpy as np

__all__ = ["Billiard", "Outline"]


class Outline:
    """The walls around a :class:`~propagon.underground.Shape` as rays meet them. Parts: 0 floor, 1 left and 2 right upright
    wall, 3 curved wall, 4 flat roof, 5 + i box i."""

    def __init__(self, shape):
        self.shape = s = shape
        if s.kind == "rectangle":
            self._walls, self._arc = s.height, None
        elif s.kind == "arch":
            self._walls, self._arc = s.wall, (s.width / 2, s.height - s.wall, s.wall)
        else:
            self._walls, self._arc = 0.0, (s._axis, s._full / 2, s._full / 2 - s.floor)
        self._flat = s.kind != "ellipse" or s.floor > 0                # whether there is a flat floor

    def _step(self, p, d):
        """Next point on the wall: distance, inner normal, curvature, and which part of the wall it is."""
        n = len(p)
        far, part = np.full(n, np.inf), np.zeros(n, int)
        normal, bend = np.zeros((n, 2)), np.zeros(n)

        def take(t, ok, which, ny, nz, curvature=0.0):
            speed = d[:, 0] * ny + d[:, 1] * nz
            use = ok & (t * speed < 1e-8) & (t < far) & (speed < 0)    # in a corner the next wall is 0 m away, or behind by a rounding
            far[use], part[use] = np.maximum(t[use], 0.0), which
            normal[use, 0], normal[use, 1] = np.broadcast_to(ny, n)[use], np.broadcast_to(nz, n)[use]
            bend[use] = np.broadcast_to(curvature, n)[use]
        s = self.shape
        with np.errstate(divide="ignore", invalid="ignore"):
            if self._arc:
                a, b, zc = self._arc
                u, v, du, dv = p[:, 0] / a, (p[:, 1] - zc) / b, d[:, 0] / a, d[:, 1] / b
                A, B, C = du * du + dv * dv, u * du + v * dv, u * u + v * v - 1
                t = (-B + np.sqrt(np.maximum(B * B - A * C, 0.0))) / A
                cu, cv = u + t * du, v + t * dv                        # cosine and sine along the ellipse
                size = np.hypot(cu / a, cv / b)
                take(t, (cv * b + zc >= self._walls - 1e-9) & (B * B > A * C), 3, -cu / a / size, -cv / b / size, 1 / (a * a * b * b * size ** 3))
            if s.kind == "rectangle":
                take((s.height - p[:, 1]) / d[:, 1], d[:, 1] > 0, 4, 0.0, -1.0)
            if self._walls:
                for side, which in ((1.0, 1), (-1.0, 2)):
                    t = (side * s.width / 2 - p[:, 0]) / d[:, 0]
                    z = p[:, 1] + t * d[:, 1]
                    take(t, (side * d[:, 0] > 0) & (z <= self._walls + 1e-9) & (z >= -1e-9), which, -side, 0.0)
            if self._flat:
                t = -p[:, 1] / d[:, 1]
                take(t, (d[:, 1] < 0) & (np.abs(p[:, 0] + t * d[:, 0]) <= s.width / 2 * (1 + 1e-9)), 0, 0.0, 1.0)
        return far, normal, bend, part

    def hit(self, p, d):
        """Where rays from the points ``p (2, n)`` meet a wall or a box: distance in lengths of ``d (2, n)``, inner normal, part."""
        far, normal, _, part = self._step(p.T, d.T)
        normal = normal.T
        with np.errstate(divide="ignore", invalid="ignore"):
            for i, b in enumerate(self.shape.boxes):
                for ny, nz, t in ((0.0, 1.0, (b.height - p[1]) / d[1]), (1.0, 0.0, (b.y + b.width / 2 - p[0]) / d[0]),
                                  (-1.0, 0.0, (b.y - b.width / 2 - p[0]) / d[0])):
                    y, z = p[0] + t * d[0], p[1] + t * d[1]
                    speed = d[0] * ny + d[1] * nz
                    use = (t * speed < 1e-8) & (t < far) & (speed < 0) & (z <= b.height + 1e-9) & (np.abs(y - b.y) <= b.width / 2 + 1e-9)
                    far, part = np.where(use, np.maximum(t, 0.0), far), np.where(use, 5 + i, part)
                    normal = np.where(use, np.array([[ny], [nz]]), normal)
        return far, normal, part


class Billiard(Outline):
    """Ways from the point ``(y0, z0)`` of a :class:`~propagon.underground.Shape` to others, over up to ``bounces``
    reflections. ``fan``: how many directions are tried."""

    def __init__(self, shape, y0: float, z0: float, bounces: int = 14, fan: int = 3000):
        if shape.boxes:
            raise ValueError("rays are for tunnels without boxes")
        super().__init__(shape)
        self.start, self.bounces = (float(y0), float(z0)), int(bounces)
        # Neighbouring rays belong together if they met the same walls in the same order. At a corner of 90 degrees the order
        # does not matter, only how often each wall was met; and an arch goes over into its upright walls without a kink.
        self._count = {"rectangle": np.array([1, 100, 10 ** 4, 0, 10 ** 6]), "arch": np.array([1, 100, 100, 100, 0])}.get(shape.kind)
        self._angles = (np.arange(fan) + 0.5) * 2 * np.pi / fan
        self._fan = self._trace(self._angles)

    def _trace(self, angle, bounces=None):
        """Follow rays: lists over the straight parts of point, direction, length, way so far, width of the bundle and its
        growth, and lists over the bounces of normal, steepness and part of the wall."""
        n, bounces = len(angle), self.bounces if bounces is None else bounces
        p, d = np.tile(self.start, (n, 1)).astype(float), np.c_[np.cos(angle), np.sin(angle)]
        way, wide, grow, turns, order = np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n, int), np.zeros(n, np.int64)
        legs, hits = [], []
        for i in range(bounces + 1):
            far, normal, bend, part = self._step(p, d)
            lost = ~np.isfinite(far)
            far = np.where(lost, 0.0, far)
            legs.append((p, d, far, way, wide, grow, turns, np.where(lost, -1, order)))
            if i == bounces:
                break
            end = wide + grow * far
            turns = turns + ((wide * end < 0) & (wide != 0))           # the bundle passed a focus
            steep = np.clip(-(d * normal).sum(1), 1e-9, 1.0)
            hits.append((normal, steep, part))
            p, way, wide = p + far[:, None] * d, way + far, end
            d = d + 2 * steep[:, None] * normal
            grow = grow - 2 * bend / steep * end
            order = np.where(lost, -1, order + self._count[part] if self._count is not None else order * 6 + part + 1)
        return legs, hits

    def ways(self, y, z):
        """All ways to the points: a dictionary of arrays over the ways, sorted by point."""
        y, z = np.atleast_1d(np.asarray(y, float)), np.atleast_1d(np.asarray(z, float))
        step = self._angles[1] - self._angles[0]
        who, leg, angle, sort, slope = ([np.zeros(0, int)] for _ in range(5))
        legs = self._fan[0]
        for i, (p, d, far, _, wide_, grow_, _, order) in enumerate(legs):
            if i == 0:                                                 # the straight way, always open in these shapes
                continue
            q, e, r = np.r_[np.arange(len(p)), 0], np.r_[d, d[:1]], np.r_[p, p[:1]]
            for j in range(0, len(y), 200):
                dy, dz = y[j:j + 200, None] - r[:, 0], z[j:j + 200, None] - r[:, 1]
                off, along = e[:, 0] * dz - e[:, 1] * dy, e[:, 0] * dy + e[:, 1] * dz
                there = (along > 0) & (along < far[q] + 1e-9)
                a, b = off[:, :-1], off[:, 1:]
                ok = (a * b <= 0) & (a != b) & (there[:, :-1] | there[:, 1:]) & (order[q[:-1]] == order[q[1:]]) & (order[q[:-1]] >= 0)
                m, c = np.nonzero(ok)
                who.append(m + j)
                leg.append(np.full(len(m), i))
                angle.append(self._angles[c] + step * a[m, c] / (a[m, c] - b[m, c]))
                sort.append(order[c])
                w = [l + g * along[m, c + e] for e, l, g in ((0, wide_[c], grow_[c]), (1, wide_[q[c + 1]], grow_[q[c + 1]]))]
                slope.append((w[1] - w[0]) / step)
        who, leg, angle, sort, slope = (np.concatenate(v) for v in (who, leg, angle, sort, slope))
        first, row = angle.copy(), np.arange(len(angle))

        def follow(angle):
            L, H = self._trace(angle, int(leg.max(initial=0)))
            pick = [np.stack([l[c] for l in L])[leg, row] for c in range(8)]
            p, d = pick[0], pick[1]
            dy, dz = y[who] - p[:, 0], z[who] - p[:, 1]
            along = d[:, 0] * dy + d[:, 1] * dz
            return d[:, 0] * dz - d[:, 1] * dy, along, pick, H, pick[4] + pick[5] * along
        off, along, pick, H, wide = follow(angle)                      # one step towards the exact direction is enough
        move = np.clip(off * (-1.0) ** leg / np.where(np.abs(wide) < 1e-6, np.inf, wide), -step, step)
        angle = angle + move
        off, along, pick, H, wide = follow(angle)
        good = (np.abs(angle - first) < 1.5 * step) & (along > 0) & (along <= pick[2] + 1e-6) & (pick[7] == sort) & (np.abs(off) < 2e-3)
        # two neighbours can lead to the same way
        key = np.lexsort((angle, leg, who))
        same = np.zeros(len(key), bool)
        if len(key) > 1:
            k0, k1 = key[:-1], key[1:]
            same[k1] = (who[k0] == who[k1]) & (leg[k0] == leg[k1]) & (np.abs(angle[k0] - angle[k1]) < 1e-7) & good[k0]
        i = key[(good & ~same)[key]]
        # On the axis of a round pipe every direction leads to the same point. There each way stands for its share of the circle.
        room = np.full(len(i), np.pi)
        if len(i) > 1:
            t, group = angle[i], who[i] * 100 + leg[i]
            begin = np.nonzero(np.r_[True, group[1:] != group[:-1]])[0]
            for a, b in zip(begin, np.r_[begin[1:], len(i)]):
                if b - a > 50:
                    room[a:b] = np.minimum((np.r_[t[a + 1:b], t[a] + 2 * np.pi] - np.r_[t[b - 1] - 2 * np.pi, t[a:b - 1]]) / 2, np.pi)
        turns = pick[6] + ((pick[4] * wide < 0) & (pick[4] != 0))
        all_, n = np.arange(len(y)), len(y)
        straight = np.hypot(y - self.start[0], z - self.start[1])
        out = dict(who=np.r_[all_, who[i]], leg=np.r_[0 * all_, leg[i]], length=np.r_[straight, (pick[3] + along)[i]],
                   wide=np.r_[straight, np.abs(wide[i])], slope=np.r_[0 * straight, np.abs(slope[i])], turns=np.r_[0 * all_, turns[i]],
                   room=np.r_[0 * straight + np.pi, room])
        for name, c in (("normal", 0), ("steep", 1), ("part", 2)):
            h = np.stack([hit[c][i] for hit in H], 1) if H else np.zeros((0, 0))
            out[name] = np.concatenate([np.zeros((n,) + h.shape[1:], h.dtype), h])
        sort = np.argsort(out["who"], kind="stable")
        out = {name: v[sort] for name, v in out.items()}
        out["first"] = np.searchsorted(out["who"], np.arange(n + 1))
        return out

    @staticmethod
    def field(ways, which, x, k, direction, mirror, weight=None):
        """Field ``(n, 2)`` (across, up) at the distances ``x`` along the tunnel and the points number ``which`` of ``ways``,
        for a small antenna whose field has this ``direction``. ``mirror(sine, floor)`` gives the reflection of the field that
        stands upright on the wall and of the field along it; ``weight(sine)``: share of waves of this steepness to count."""
        out = np.zeros((len(x), 2), complex)
        count = np.diff(ways["first"])[which]
        cut = np.r_[0, np.cumsum(count)]
        start = 0
        while start < len(x):
            stop = max(int(np.searchsorted(cut, cut[start] + 400_000, side="right")) - 1, start + 1)
            n = count[start:stop]
            i = np.repeat(np.arange(start, stop), n)
            w = np.arange(cut[stop] - cut[start]) - np.repeat(cut[start:stop] - cut[start], n) + np.repeat(ways["first"][which[start:stop]], n)
            s = ways["length"][w]
            D = np.hypot(x[i], s)
            sine = s / D
            a = np.exp(-1j * k * D) / (2 * k * D) if weight is None else weight(sine) * np.exp(-1j * k * D) / (2 * k * D)
            keep = np.nonzero(a)[0]
            i, w, s, D, sine, a = i[keep], w[keep], s[keep], D[keep], sine[keep], a[keep]
            # Where a wall focuses, waves do not let a bundle of rays get as narrow as rays would: at a focus line the field is
            # that of the Airy function, and at a focus point no more than what all directions of the circle bring together.
            kt, room = np.maximum(k * sine, 1e-9), ways["room"][w]
            least = np.maximum(1.59 * (ways["slope"][w] ** 2 / kt) ** (1 / 3), 2 * np.pi / (kt * room ** 2))
            least = np.where(room < np.pi, least, np.minimum(least, s))        # this limits a focus and weakens no other wave
            direct = ways["leg"][w] == 0
            a = a * np.where(direct, 1.0, np.sqrt(s / np.maximum(np.maximum(ways["wide"][w], least), 1e-9))) * 1j ** ways["turns"][w]
            E = np.outer(a, np.asarray(direction, float))
            for b in range(ways["steep"].shape[1]):
                m = np.nonzero(ways["leg"][w] > b)[0]
                if not len(m):
                    break
                q = w[m]
                nrm = ways["normal"][q, b]
                g, floor = sine[m] * ways["steep"][q, b], ways["part"][q, b] == 0
                up, along = np.empty(len(m), complex), np.empty(len(m), complex)
                for f in (False, True):
                    t = floor == f
                    up[t], along[t] = mirror(g[t], f)
                e = E[m]
                en, et = e[:, 0] * nrm[:, 0] + e[:, 1] * nrm[:, 1], e[:, 1] * nrm[:, 0] - e[:, 0] * nrm[:, 1]
                en, et = en * up, et * along
                E[m] = np.c_[en * nrm[:, 0] - et * nrm[:, 1], en * nrm[:, 1] + et * nrm[:, 0]]
            for c in range(2):
                out[:, c] += np.bincount(i, E[:, c].real, len(x)) + 1j * np.bincount(i, E[:, c].imag, len(x))
            start = stop
        return out
