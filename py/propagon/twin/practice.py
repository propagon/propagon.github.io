"""A stand-in for a real network (6.0), to try a live twin without one.

:class:`PracticeNetwork` is a feed like any other: phones walk through the site
and report what they receive, and vehicles drive on its streets. The network
behind it is not the one the twin knows: every cell is a little stronger or
weaker than its data sheet, the streets add shadowing that no map shows, phones
differ and levels fade. And you can change it behind the twin's back
(:meth:`PracticeNetwork.change`), to see whether the twin notices.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from .document import SiteModel
from .feed import Report, Track
from .live import LiveTwin

__all__ = ["PracticeNetwork"]


class _Shadow:
    """Shadowing with an exponential-like correlation: a sum of random waves."""

    def __init__(self, sd, distance, rng, waves=300):
        # wave numbers of the two-dimensional exponential autocorrelation
        k = np.sqrt((1 - rng.random(waves)) ** -2.0 - 1) / distance
        a = rng.uniform(0, 2 * np.pi, waves)
        self.k = np.c_[k * np.cos(a), k * np.sin(a)]
        self.phase = rng.uniform(0, 2 * np.pi, waves)
        self.amp = sd * math.sqrt(2 / waves)

    def __call__(self, xy):
        return self.amp * np.cos(np.asarray(xy)[:, :2] @ self.k.T + self.phase).sum(1)


# a vehicle keeps at least this far from every wall (m), starts to drive this long before
# the network does (s), and has a track at least after so many steps of the traffic
_ASIDE, _WARM, _EVERY = 1.0, 30.0, 5
_MIX = {"car": 0.5, "van": 0.2, "bus": 0.2, "truck": 0.1}


def _through(net, area):
    """The part of a street network inside ``area``, without the streets that
    end in the middle of it: vehicles come and go at its edge only."""
    from ..multimodal.streets import StreetNetwork
    (x0, x1), (y0, y1) = area
    net = net.clip((x0, x1), (y0, y1)).largest_component()
    keep, streets = None, net.streets
    while streets and (keep is None or len(keep) < len(streets)):
        streets = streets if keep is None else keep
        n = np.bincount([i for s in streets for i in (s.a, s.b)], minlength=len(net.nodes))
        dead = (n == 1) & (np.abs(net.nodes - ((x0 + x1) / 2, (y0 + y1) / 2)) < ((x1 - x0) / 2 - 5, (y1 - y0) / 2 - 5)).all(1)
        keep = [s for s in streets if not dead[s.a] and not dead[s.b]]
    return StreetNetwork(net.nodes, keep, net.drive_on, net.attribution) if keep else net


class PracticeNetwork:
    """Phones and vehicles in a copy of ``site``, reporting as a real network would.

    ``phones`` walk (1.4 m/s) and report every ``interval`` seconds.
    ``vehicles`` drive on ``streets`` (a :class:`~propagon.multimodal.StreetNetwork`):
    by default those of the site, or else streets found between its buildings
    (:func:`~propagon.multimodal.find_streets`). They keep to their lane and a
    metre away from every wall (:class:`~propagon.multimodal.Traffic`), and
    their tracks come every half second, the last one never older than a tenth.
    ``cell_sd_db``: how far cells are from their data sheet; ``shadow_sd_db``
    and ``shadow_distance``: shadowing without line of sight (a quarter of its
    variance with); ``fading_db``: error of a single level; ``phone_sd_db``:
    differences between phones; ``best``: cells per report; ``weakest_dbm``:
    what a phone still hears. Its clock starts at 0."""

    start = 0.0

    def __init__(self, site, phones: int = 20, vehicles: int = 0, area=None, interval: float = 2.0, seed: int = 0,
                 cell_sd_db: float = 3.0, shadow_sd_db: float = 6.0, shadow_distance: float = 40.0,
                 fading_db: float = 2.0, phone_sd_db: float = 1.5, best: int = 8, weakest_dbm: float = -125.0,
                 max_depth: int = 2, streets=None):
        self.rng = np.random.default_rng(seed)
        self.site = (site if isinstance(site, SiteModel) else SiteModel.load(site)).copy()
        for o in list(self.site.things["object"]):
            self.site.remove("object", o)
        self._twin = LiveTwin(self.site, max_depth=max_depth)
        self.tracer = self._twin.tracer
        self.area = area or self._twin.area()
        self.interval, self.best, self.weakest = float(interval), int(best), float(weakest_dbm)
        self.fading_db, self.shadow = float(fading_db), (float(shadow_sd_db), float(shadow_distance))
        self.offsets = {c: float(self.rng.normal(0, cell_sd_db)) for c in self.site.things["cell"]}
        self._shadow = {}
        self._nodes, self._next = self._ways()
        self._walkers = []
        for i in range(phones):
            a = int(self.rng.integers(len(self._nodes)))
            self._walkers.append(dict(name=f"phone {i + 1}", a=a, b=self._go(a, a), at=0.0, speed=1.4,
                                      bias=float(self.rng.normal(0, phone_sd_db))))
            self.rng.integers(5)                            # not used: older versions drew it, and a seed keeps its walks
        self.traffic = self._drive(vehicles, streets, seed) if vehicles else None
        self.now, self._due, self._began = None, None, 0.0
        self._steps, self._here, self._new = -1, set(), []  # of the traffic; the vehicles there; tracks since the last round
        self._built = self.site.scene._static_version

    def _look(self):
        """When somebody has built a house or torn one down, everybody looks for another way."""
        scene = self.site.scene
        if scene._static_version == self._built:
            return
        self._built = scene._static_version
        if self.traffic is not None:
            self.traffic.rebuild(scene)
        near = self._near(self._nodes)
        if not any(near):
            return
        left = sorted(self._part(near))
        self._next = [[b for b in to if b in left] for to in near]
        for m in self._walkers:
            if m["b"] not in self._next[m["a"]]:            # on from the nearest place with a way
                a, b = self._nodes[m["a"]], self._nodes[m["b"]]
                p = a + m["at"] / max(float(np.linalg.norm(b - a)), 1e-9) * (b - a)
                m["a"] = left[int(np.argmin(np.linalg.norm(self._nodes[left] - p, axis=1)))]
                m["b"], m["at"] = self._go(m["a"], m["a"]), 0.0

    def _drive(self, vehicles, streets, seed):
        """The traffic on the streets; ``None`` where no vehicle has room."""
        from ..multimodal.streets import find_streets
        from ..multimodal.traffic import Traffic
        scene, why = self.site.scene, "there is no street"

        def traffic(net, margin=_ASIDE):
            t = Traffic(_through(net, self.area), vehicles, seed=seed, mix=_MIX, scene=scene, signals=False, margin=margin)
            t.advance(_WARM)
            return t
        if streets is not None:
            return traffic(streets)
        for look in (lambda: self.site.streets, lambda: find_streets(scene, self.area)):
            for margin in (_ASIDE, 0.3):                    # closer to the walls where the streets are narrow
                try:
                    net = look()
                    if net is not None:
                        return traffic(net, margin)
                except ValueError as e:
                    why = e
        warnings.warn(f"no vehicles in the practice network: {why}", stacklevel=3)
        return None

    def _tracks(self, t) -> list:
        """Drive on to ``t``. Returns the tracks on the way there, with those who left."""
        if self.traffic is None:
            return []
        self._look()
        h, g, out = self.traffic.step, self.site.settings["ground_z"], []
        end = math.floor((t - self._began) / h + 1e-6)      # whole steps, or the traffic would depend on how often somebody asks
        while self._steps < end:
            self._steps = min(end, (self._steps // _EVERY + 1) * _EVERY)
            self.traffic.advance(_WARM + self._steps * h)
            at, here = self._began + self._steps * h, set()
            for u in self.traffic.users:
                a, name = math.radians(u.heading), f"{u.kind} {int(u.name.split()[-1]) + 1}"
                here.add(name)
                out.append(Track(at, name, (u.x, u.y, g), (u.speed * math.cos(a), u.speed * math.sin(a), 0.0),
                                 u.heading, u.kind))
            out += [Track(at, n, gone=True) for n in sorted(self._here - here)]
            self._here = here
        self._new += out
        return out

    def _ways(self, n: int = 160):
        """Places in the open and the straight walks between them."""
        (x0, x1), (y0, y1) = self.area
        s, rng = self.site.scene, self.rng
        z = self.site.settings["ground_z"] + 1.0
        pts = np.zeros((0, 3))
        for _ in range(60):
            p = np.c_[rng.uniform(x0, x1, 4 * n), rng.uniform(y0, y1, 4 * n), np.full(4 * n, z)]
            if s.n_buildings:
                p = p[s.inside(p) < 0]
            pts = np.r_[pts, p]
            if len(pts) >= n:
                break
        if len(pts) < 2:
            raise ValueError("there is no open ground in the area")
        near = self._near(pts[:n])
        best = self._part(near)                             # stay in the largest connected part
        if len(best) < 2:
            raise ValueError("there is no way through the area")
        new = {a: k for k, a in enumerate(best)}
        return pts[best], [[new[b] for b in near[a]] for a in best]

    def _near(self, pts) -> list:
        """For every place those that one can walk to straight on."""
        (x0, x1), (y0, y1) = self.area
        s = self.site.scene
        if s.objects:                                       # vehicles are not in the way for long
            still = self.site.copy()
            still.things["object"] = {}
            s = still.scene
        d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        i, j = np.nonzero(np.triu(d < 0.35 * max(x1 - x0, y1 - y0) + 1, 1))
        side = pts[j] - pts[i]
        side = np.c_[-side[:, 1], side[:, 0], np.zeros(len(i))] / np.maximum(d[i, j], 1e-9)[:, None] * 1.5
        ok = np.ones(len(i), bool)
        for k in (-1, 0, 1):                                # with room to both sides
            ok &= s.is_los(pts[i] + k * side, pts[j] + k * side) if s.n_triangles else True
        near = [[] for _ in pts]
        for a, b in zip(i[ok].tolist(), j[ok].tolist()):
            near[a].append(b)
            near[b].append(a)
        return near

    @staticmethod
    def _part(near) -> list:
        """The largest connected part of the places."""
        best, seen = [], set()
        for k in range(len(near)):
            if k not in seen:
                part, todo = [], [k]
                seen.add(k)
                while todo:
                    a = todo.pop()
                    part.append(a)
                    for b in near[a]:
                        if b not in seen:
                            seen.add(b)
                            todo.append(b)
                best = max(best, part, key=len)
        return best

    def _go(self, a, before):
        """The next place from ``a``, rather onwards than back."""
        to = [b for b in self._next[a] if b != before] or self._next[a]
        if before != a:
            v = self._nodes[a] - self._nodes[before]
            w = self._nodes[to] - self._nodes[a]
            c = w @ v / np.maximum(np.linalg.norm(w, axis=1) * np.linalg.norm(v), 1e-9)
            p = np.exp(3 * c)
            return int(self.rng.choice(to, p=p / p.sum()))
        return int(self.rng.choice(to))

    def change(self, cell: str, **value):
        """Change a cell of the real network, and tell nobody:
        ``change("north-1", azimuth_deg=150)``, ``change("north-2", on=False)``."""
        self.site.set("cell", cell, **value)

    def levels(self, points) -> np.ndarray:
        """The true mean levels ``(C, N)`` at ``points``, dBm (without fading)."""
        t = self._twin
        P = t._points(points)
        cells = self.site.cells
        level, los, *_ = t._model(P, cells)
        for i, c in enumerate(cells):
            if c not in self._shadow:
                self._shadow[c] = _Shadow(*self.shadow, np.random.default_rng(sum(map(ord, c)) * 7919 + 1))
            level[i] += self.offsets.setdefault(c, 0.0) + self._shadow[c](P) * np.where(los[i], 0.5, 1.0)
            if not self.site.things["cell"][c]["on"]:
                level[i] = -np.inf
        return level

    def poll(self, now: float) -> list:
        """Everything that was reported until ``now``."""
        out = []
        if self.now is None:
            self.now = self._due = self._began = now
        while self._due <= now:
            out += self._tracks(self._due) + self._round(self._due)
            self._due += self.interval
        return out + self._tracks(now)

    def _round(self, t) -> list:
        dt = t - self.now
        self.now = t
        self._look()
        pos, vel = [], []
        for m in self._walkers:
            m["at"] += m["speed"] * dt
            while True:
                a, b = self._nodes[m["a"]], self._nodes[m["b"]]
                length = float(np.linalg.norm(b - a))
                if m["at"] < length:
                    break
                m["at"] -= length
                m["a"], m["b"] = m["b"], self._go(m["b"], m["a"])
            u = (b - a) / length
            pos.append((a + m["at"] * u)[:2])
            vel.append((m["speed"] * u)[:2])
        self._twin._move(self._new, t)
        self._twin.now, self._new = t, []
        if not pos:
            return []
        level = self.levels(np.array(pos))
        names = list(self.site.things["cell"])
        out = []
        for j, m in enumerate(self._walkers):
            x = level[:, j] + m["bias"] + self.rng.normal(0, self.fading_db, len(names))
            order = [i for i in np.argsort(-x) if x[i] > self.weakest][:self.best]
            if order:
                out.append(Report(t, m["name"], {names[i]: round(float(x[i]), 1) for i in order}, tuple(pos[j]),
                                  tuple(vel[j]), names[order[0]]))
        return out
