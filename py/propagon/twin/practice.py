"""A stand-in for a real network (6.0), to try a live twin without one.

:class:`PracticeNetwork` is a feed like any other: phones walk and vehicles
drive through the site and report what they receive. The network behind it is
not the one the twin knows: every cell is a little stronger or weaker than its
data sheet, the streets add shadowing that no map shows, phones differ and
levels fade. And you can change it behind the twin's back
(:meth:`PracticeNetwork.change`), to see whether the twin notices.
"""
from __future__ import annotations

import math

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


class PracticeNetwork:
    """Phones and vehicles in a copy of ``site``, reporting as a real network would.

    ``phones`` walk (1.4 m/s) and report every ``interval`` seconds;
    ``vehicles`` drive (8 to 14 m/s) and send their tracks at the same pace.
    ``cell_sd_db``: how far cells are from their data sheet; ``shadow_sd_db``
    and ``shadow_distance``: shadowing without line of sight (a quarter of its
    variance with); ``fading_db``: error of a single level; ``phone_sd_db``:
    differences between phones; ``best``: cells per report; ``weakest_dbm``:
    what a phone still hears. Its clock starts at 0."""

    start = 0.0

    def __init__(self, site, phones: int = 20, vehicles: int = 0, area=None, interval: float = 2.0, seed: int = 0,
                 cell_sd_db: float = 3.0, shadow_sd_db: float = 6.0, shadow_distance: float = 40.0,
                 fading_db: float = 2.0, phone_sd_db: float = 1.5, best: int = 8, weakest_dbm: float = -125.0,
                 max_depth: int = 2):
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
        self._movers = []
        for i in range(phones + vehicles):
            a = int(self.rng.integers(len(self._nodes)))
            b = self._go(a, a)
            car = i >= phones
            self._movers.append(dict(
                name=f"car {i - phones + 1}" if car else f"phone {i + 1}", car=car, a=a, b=b, at=0.0,
                speed=float(self.rng.uniform(8, 14)) if car else 1.4, bias=float(self.rng.normal(0, phone_sd_db)),
                kind=str(self.rng.choice(["car", "car", "van", "bus", "truck"]))))
        self.now, self._due = None, None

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
        pts = pts[:n]
        d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        i, j = np.nonzero(np.triu(d < 0.35 * max(x1 - x0, y1 - y0) + 1, 1))
        side = pts[j] - pts[i]
        side = np.c_[-side[:, 1], side[:, 0], np.zeros(len(i))] / np.maximum(d[i, j], 1e-9)[:, None] * 1.5
        ok = np.ones(len(i), bool)
        for k in (-1, 0, 1):                                # wide enough for a car
            ok &= s.is_los(pts[i] + k * side, pts[j] + k * side) if s.n_triangles else True
        near = {k: [] for k in range(len(pts))}
        for a, b in zip(i[ok], j[ok]):
            near[int(a)].append(int(b))
            near[int(b)].append(int(a))
        # stay in the largest connected part
        best, seen = [], set()
        for k in near:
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
        if len(best) < 2:
            raise ValueError("there is no way through the area")
        new = {a: k for k, a in enumerate(best)}
        return pts[best], [[new[b] for b in near[a]] for a in best]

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
            self.now, self._due = now, now
        while self._due <= now:
            out += self._round(self._due)
            self._due += self.interval
        return out

    def _round(self, t) -> list:
        dt = t - self.now
        self.now = t
        tracks, who, pos, vel = [], [], [], []
        for m in self._movers:
            m["at"] += m["speed"] * dt
            while True:
                a, b = self._nodes[m["a"]], self._nodes[m["b"]]
                length = float(np.linalg.norm(b - a))
                if m["at"] < length:
                    break
                m["at"] -= length
                m["a"], m["b"] = m["b"], self._go(m["b"], m["a"])
            u = (b - a) / length
            p, v = a + m["at"] * u, m["speed"] * u
            if m["car"]:
                g = self.site.settings["ground_z"]
                tracks.append(Track(t, m["name"], (p[0], p[1], g), tuple(v), kind=m["kind"]))
            else:
                who.append(m)
                pos.append(p[:2])
                vel.append(v[:2])
        self._twin._move(tracks, t)
        self._twin.now = t
        if not who:
            return tracks
        level = self.levels(np.array(pos))
        names = list(self.site.things["cell"])
        out = []
        for j, m in enumerate(who):
            x = level[:, j] + m["bias"] + self.rng.normal(0, self.fading_db, len(names))
            order = [i for i in np.argsort(-x) if x[i] > self.weakest][:self.best]
            if order:
                out.append(Report(t, m["name"], {names[i]: round(float(x[i]), 1) for i in order}, tuple(pos[j]),
                                  tuple(vel[j]), names[order[0]]))
        return tracks + out
