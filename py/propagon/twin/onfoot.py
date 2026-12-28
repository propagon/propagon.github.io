"""People on foot (9.3.1): the phones of a :class:`~propagon.twin.PracticeNetwork`.

They walk on the pavements of the streets and over open ground. They cross a
street only at its junctions, on the crosswalks, and wait there until no vehicle
is coming; vehicles wait for those who are on one (:class:`~propagon.multimodal.Traffic`).
Where a site has no streets, all open ground is theirs.
"""
from __future__ import annotations

import math

import numpy as np

from ..scene import points_in_polygon

__all__ = ["People"]

_LOOK = 0.5                 # s: how often they look where they go. In between, everybody walks straight on
_PIECE = 25.0               # m: they can leave a pavement for open ground, or join it, about this often
_PATIENCE = 20.0            # s: somebody who cannot cross for so long goes another way


class _Person:
    """``way``: the places on the way, from the last one passed. ``at``: metres from there, at most ``stop``."""

    __slots__ = ("way", "at", "stop", "speed", "waits", "zone")

    def __init__(self, place, speed):
        self.way, self.at, self.stop, self.speed, self.waits, self.zone = [place], 0.0, math.inf, speed, 0.0, None


class People:
    """``count`` people who walk through the open ground of ``site`` inside ``area``.

    ``streets``: the :class:`~propagon.multimodal.StreetNetwork` whose roads they
    keep off, and ``walkways`` its pavements and crosswalks. ``traffic``: the
    vehicles there, which were made with the same walkways."""

    def __init__(self, count: int, site, area, rng, streets=None, walkways=None, traffic=None, speed: float = 1.4):
        self.site, self.area, self.rng, self.traffic = site, area, rng, traffic
        self._place(streets, walkways)
        self.look()
        start = [k for k, to in enumerate(self.next) if to and k not in self._busy]
        self.all = [_Person(int(rng.choice(start)), speed) for _ in range(count)]
        for k, m in enumerate(self.all):
            self._plan(k, m)

    # ------------------------------------------------------------------ #
    # Where one can walk
    # ------------------------------------------------------------------ #

    def _place(self, streets, walkways, n: int = 160):
        """The places ``at`` and the straight ways between them, all but the buildings considered."""
        (x0, x1), (y0, y1) = self.area
        s, rng = self.site.scene, self.rng
        at, ways, room, zone, over, roads, corners, self._busy = np.zeros((0, 2)), [np.zeros((0, 2), int)], [], [], [], None, [], set()
        if streets is not None and streets.streets:
            roads = (np.concatenate([x.line[:-1] for x in streets.streets]), np.concatenate([x.line[1:] for x in streets.streets]),
                     np.concatenate([np.full(len(x.line) - 1, x.half_width) for x in streets.streets]))
        if walkways is not None and walkways.edges:
            corners = [c for c in walkways.corners.values() if len(c) > 2]
            at, self._busy = np.array(walkways.pts), set(getattr(walkways, "busy", ()))
            ways = [np.array([e[:2] for e in walkways.edges])]
            across = np.array([e[4] is not None for e in walkways.edges])
            zone = [-1 if z is None else z for z in getattr(walkways, "zone", [None] * len(across))]
            ok = across | ~self._on_road(at[ways[0][:, 0]], at[ways[0][:, 1]], roads, 0.25)      # a pavement can lie on another road
            ok &= ((at >= (x0, y0)) & (at <= (x1, y1))).all(1)[ways[0]].all(1)
            ways, zone, room, over = [ways[0][ok]], [z for z, g in zip(zone, ok) if g], [0.4] * int(ok.sum()), across[ok]
        paved = len(at)
        # open ground: places at random, and the ways between those that are close to each other
        pts = np.zeros((0, 2))
        for _ in range(60):
            p = np.c_[rng.uniform(x0, x1, 4 * n), rng.uniform(y0, y1, 4 * n)]
            ok = np.ones(len(p), bool)
            if s.n_buildings:
                ok &= s.inside(np.c_[p, np.full(len(p), self._z())]) < 0
            if roads is not None:
                ok &= ~self._on_road(p, p, roads, 1.0) & ~_on_median(p, *roads, walkways.median if walkways else 0.0)
                for c in corners:
                    ok &= ~points_in_polygon(p, c)
            pts = np.r_[pts, p[ok]]
            if len(pts) >= n:
                break
        pts = pts[:n]
        at = np.r_[at, pts]
        d = np.linalg.norm(pts[:, None] - at[None], axis=-1)
        far = 60.0 if paved else 0.35 * max(x1 - x0, y1 - y0) + 1
        i, j = np.nonzero(d < np.r_[np.full(paved, 35.0), np.full(len(pts), far)])
        used = np.zeros(len(at), bool)
        used[np.unique(ways[0])] = True
        used[paved:] = True
        ok = (paved + i > j) & used[j]
        a, b = paved + i[ok], j[ok]
        ok = ~self._on_road(at[a], at[b], roads, 0.5)
        for c in corners:                                   # nor through the middle of a junction
            ok[ok] = ~_cross(at[a[ok]], at[b[ok]], c, np.roll(c, -1, 0)).any(1)
        a, b = a[ok], b[ok]
        if self.traffic is not None and len(a):             # nor where a vehicle cuts a corner
            ok = self.traffic.clear_of_vehicles(np.stack([at[a], at[b]], 1), 0.4)
            a, b = a[ok], b[ok]
        self.at = at
        self.ways = np.concatenate([*ways, np.c_[a, b]])
        self.room = np.r_[room, np.full(len(a), 1.0)]
        self.zones = np.r_[zone, np.full(len(a), -1)].astype(int)
        self.across = np.r_[over, np.zeros(len(a))].astype(bool)
        self._paved = paved

    def _z(self) -> float:
        return self.site.settings["ground_z"] + 1.0

    @staticmethod
    def _on_road(p, q, roads, aside: float) -> np.ndarray:
        """Whether the straight ways from ``p`` to ``q`` come closer than ``aside`` to a road."""
        out = np.zeros(len(p), bool)
        if roads is not None:
            a, b, half = roads
            for k in range(0, len(p), 2000):
                out[k:k + 2000] = (_apart(p[k:k + 2000], q[k:k + 2000], a, b) < half + aside).any(1)
        return out

    def look(self):
        """See which ways are open between the buildings as they are now. Who is on
        one that is not, goes on from the nearest place with a way. Where nothing
        is open any more, it stays as it was (``ValueError``)."""
        s = self.site.scene
        if s.objects:                                       # vehicles are not in the way for long
            still = self.site.copy()
            still.things["object"] = {}
            s = still.scene
        (a, b), z, ok = self.ways.T, self._z(), np.ones(len(self.ways), bool)
        if s.n_buildings:
            ok = (s.inside(np.c_[self.at, np.full(len(self.at), z)]) < 0)[self.ways].all(1)
        if s.n_triangles and len(ok):
            p, q = self.at[a], self.at[b]
            side = q - p
            side = np.c_[-side[:, 1], side[:, 0]] / np.maximum(np.linalg.norm(side, axis=1), 1e-9)[:, None] * self.room[:, None]
            for k in (-1, 0, 1):                            # with room to both sides
                u, v = p[ok] + k * side[ok], q[ok] + k * side[ok]
                ok[ok] = np.reshape(s.is_los(np.c_[u, np.full(len(u), z)], np.c_[v, np.full(len(v), z)]), -1) if ok.any() else True
        while True:                                         # without crosswalks that lead nowhere
            nowhere = ok & self.across & (np.bincount(self.ways[ok].ravel(), minlength=len(self.at))[self.ways] < 2).any(1)
            if not nowhere.any():
                break
            ok &= ~nowhere
        to = [[] for _ in self.at]
        for i, j in zip(a[ok].tolist(), b[ok].tolist()):
            to[i].append(j)
            to[j].append(i)
        parts = _parts(to)
        if not parts:
            raise ValueError("there is no way through the area")
        paved = [p for p in parts if min(p) < self._paved]
        keep = set().union(*(paved or [max(parts, key=len)]))         # nobody in a courtyard without a way out
        self.next = [x if k in keep else [] for k, x in enumerate(to)]
        self.zone = {way: z for i, j, z in zip(a[ok].tolist(), b[ok].tolist(), self.zones[ok].tolist()) if z >= 0 for way in ((i, j), (j, i))}
        for k, m in enumerate(getattr(self, "all", ())):
            way = m.way
            if len(way) > 1 and way[1] in self.next[way[0]]:
                n = next((i for i in range(1, len(way) - 1) if way[i + 1] not in self.next[way[i]]), len(way) - 1)
                m.way = way[:n + 1]
            else:
                p = self._point(m, m.at)[0]
                open_ = [i for i, to in enumerate(self.next) if to and i not in self._busy]
                m.way, m.at = [open_[int(np.argmin(np.linalg.norm(self.at[open_] - p, axis=1)))]], 0.0
                self._off(k, m)
            self._plan(k, m)

    # ------------------------------------------------------------------ #
    # Walking
    # ------------------------------------------------------------------ #

    def _length(self, a, b) -> float:
        return math.dist(self.at[a], self.at[b])

    def _on(self, a, before, but=None) -> int:
        """The next place from ``a``, rather onwards than back."""
        to = [b for b in self.next[a] if b not in (before, but)] or [b for b in self.next[a] if b != but] or self.next[a]
        w = self.at[to] - self.at[a]
        c = np.zeros(len(to))
        if before is not None and before != a:
            v = self.at[a] - self.at[before]
            c = w @ v / np.maximum(np.linalg.norm(w, axis=1) * np.linalg.norm(v), 1e-9)
        p = np.exp(3 * c) * [1.0 if max(a, b) < self._paved else 0.3 for b in to]        # mostly on the pavements
        return int(self.rng.choice(to, p=p / p.sum()))

    def _off(self, k, m):
        if m.zone is not None:
            if self.traffic is not None:
                self.traffic.step_off(m.zone, k)
            m.zone = None

    def _plan(self, k, m):
        """The way of the next half second, and how far it is free."""
        m.stop, i, d = math.inf, 0, -m.at
        while d <= m.speed * _LOOK:
            if i + 1 == len(m.way):
                m.way.append(self._on(m.way[i], m.way[i - 1] if i else None))
            a, b = m.way[i], m.way[i + 1]
            z = self.zone.get((a, b))
            if z is not None and z != m.zone and self.traffic is not None:
                if m.zone is not None or not self.traffic.step_on(z, k):
                    m.stop = m.at + d
                    break
                m.zone = z
            d += self._length(a, b)
            i += 1

    def step(self):
        """Half a second goes by."""
        for k, m in enumerate(self.all):
            to = min(m.at + m.speed * _LOOK, m.stop)
            m.waits = m.waits + _LOOK if to - m.at < 1e-6 else 0.0
            m.at = to
            while len(m.way) > 1:
                length = self._length(*m.way[:2])
                if m.at < length - 1e-9:
                    break
                m.at = max(0.0, m.at - length)
                a = m.way.pop(0)
                if len(m.way) == 1:
                    m.way.append(self._on(m.way[0], a))
                if m.zone is not None and self.zone.get((m.way[0], m.way[1])) != m.zone:
                    self._off(k, m)
            if m.waits > _PATIENCE and m.at == 0.0 and m.zone is None:
                m.way, m.waits = [m.way[0], self._on(m.way[0], None, m.way[1])], 0.0
            self._plan(k, m)

    def _point(self, m, s):
        """The place ``s`` metres along somebody's way, and the direction there."""
        for a, b in zip(m.way[:-1], m.way[1:]):
            length = self._length(a, b)
            if s <= length or b == m.way[-1]:
                u = (self.at[b] - self.at[a]) / max(length, 1e-9)
                return self.at[a] + min(s, length) * u, u
            s -= length
        return self.at[m.way[0]], np.zeros(2)

    def where(self, later: float = 0.0) -> tuple:
        """Positions and velocities ``(N, 2)`` of everybody, ``later`` seconds
        (less than half a one) after the last :meth:`step`."""
        pos, vel = np.zeros((len(self.all), 2)), np.zeros((len(self.all), 2))
        for k, m in enumerate(self.all):
            s = min(m.at + m.speed * later, m.stop)
            pos[k], u = self._point(m, s)
            if s < m.stop:
                vel[k] = m.speed * u
        return pos, vel


def _parts(to) -> list:
    """The connected parts, of two or more places, where one can go on from place ``k`` to those in ``to[k]``."""
    out, seen = [], set()
    for k, ways in enumerate(to):
        if ways and k not in seen:
            part, todo = [], [k]
            seen.add(k)
            while todo:
                a = todo.pop()
                part.append(a)
                for b in to[a]:
                    if b not in seen:
                        seen.add(b)
                        todo.append(b)
            out.append(part)
    return out


def _on_median(p, a, b, half, width: float) -> np.ndarray:
    """Whether the places ``p (K, 2)`` are on a strip narrower than ``width`` between two of the roads."""
    d = b - a
    t = np.clip(np.sum((p[:, None] - a) * d, -1) / np.maximum(np.sum(d * d, -1), 1e-12), 0, 1)
    v = a + t[..., None] * d - p[:, None]                   # to the nearest point of each
    r = np.maximum(np.linalg.norm(v, axis=-1), 1e-9)
    far, u = np.maximum(r - half, 0.0), v / r[..., None]
    out = np.zeros(len(p), bool)
    for k in np.flatnonzero((far < width).sum(1) > 1):
        n = np.flatnonzero(far[k] < width)
        out[k] = np.any((u[k, n] @ u[k, n].T < -0.5) & (far[k, n][:, None] + far[k, n] < width))
    return out


def _cross(p, q, a, b) -> np.ndarray:
    """``(K, S)``: whether the lines from ``p`` to ``q`` run across those from ``a`` to ``b`` (touching is not enough)."""
    def side(o, e, x):
        return (e[..., 0] - o[..., 0]) * (x[..., 1] - o[..., 1]) - (e[..., 1] - o[..., 1]) * (x[..., 0] - o[..., 0])
    p, q, a, b = p[:, None], q[:, None], a[None], b[None]
    return (side(p, q, a) * side(p, q, b) < -1e-9) & (side(a, b, p) * side(a, b, q) < -1e-9)


def _apart(p, q, a, b) -> np.ndarray:
    """``(K, S)``: distances between the straight lines from ``p`` to ``q (K, 2)`` and from ``a`` to ``b (S, 2)``."""
    def to(x, o, e):
        d = e - o
        t = np.clip(np.sum((x - o) * d, -1) / np.maximum(np.sum(d * d, -1), 1e-12), 0, 1)
        return np.linalg.norm(x - o - t[..., None] * d, axis=-1)
    P, Q, A, B = p[:, None], q[:, None], a[None], b[None]
    best = np.minimum(np.minimum(to(P, A, B), to(Q, A, B)), np.minimum(to(A, P, Q), to(B, P, Q)))
    return np.where(_cross(p, q, a, b), 0.0, best)
