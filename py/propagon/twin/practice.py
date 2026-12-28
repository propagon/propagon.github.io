"""A stand-in for a real network (6.0), to try a live twin without one.

:class:`PracticeNetwork` is a feed like any other: people with phones walk through
the site and report what they receive, and vehicles drive on its streets. The network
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
from .onfoot import _LOOK, _PIECE, People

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
# the network does (s) and drives in steps of so many seconds; every so many steps there is
# a track of it, and people look where they go
_ASIDE, _WARM, _STEP = 1.0, 30.0, 0.1
_EVERY = round(_LOOK / _STEP)
_MIX = {"car": 0.5, "van": 0.2, "bus": 0.2, "truck": 0.1}


def _inside(net, area):
    """The streets in ``area`` with its junctions as they are, and the numbers of the
    nodes where a street ends in the middle of it: vehicles come and go at its edge only."""
    middle, half = np.mean(area, axis=1), np.diff(area, axis=1)[:, 0] / 2
    ends = net.nodes[(net.degree == 1) & (np.abs(net.nodes - middle) < half - 5).all(1)]
    net = net.clip(*area, junctions=True)
    d = np.linalg.norm(net.nodes[:, None] - ends, axis=-1)
    return net, np.flatnonzero((net.degree == 1) & (d < 1).any(1)).tolist()


class PracticeNetwork:
    """Phones and vehicles in a copy of ``site``, reporting as a real network would.

    ``phones`` are carried by people who walk (1.4 m/s) on pavements and over open
    ground, and report every ``interval`` seconds. They cross a street only at its
    junctions, on the crosswalks. ``vehicles`` drive on ``streets`` (a
    :class:`~propagon.multimodal.StreetNetwork`): by default those of the site, or
    else streets found between its buildings (:func:`~propagon.multimodal.find_streets`).
    They keep to their lane and a metre away from every wall, and wait for people on
    a crosswalk as those wait for them (:class:`~propagon.multimodal.Traffic`). Their
    tracks come every half second, the last one never older than a tenth.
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
        self.traffic, net, walkways = self._streets(vehicles, streets, seed)
        self.people = People(phones, self.site, self.area, np.random.default_rng(self.rng.integers(2 ** 32)), net, walkways, self.traffic)
        self._bias = [float(self.rng.normal(0, phone_sd_db)) for _ in range(phones)]
        self.now, self._due, self._began = None, None, 0.0
        self._steps, self._here, self._new = -1, set(), []  # of the traffic; the vehicles there; tracks since the last round
        self._built = self.site.scene._static_version

    def _look(self):
        """When somebody has built a house or torn one down, everybody looks for another way."""
        scene = self.site.scene
        if scene._static_version != self._built:
            self._built = scene._static_version
            if self.traffic is not None:
                self.traffic.rebuild(scene)
            try:
                self.people.look()
            except ValueError:                              # no way is left: they go on as if nothing was
                pass

    def _streets(self, vehicles, streets, seed) -> tuple:
        """The traffic (``None`` without vehicles, or where none has room), the streets and their walkways."""
        from ..multimodal.streets import find_streets
        from ..multimodal.traffic import Traffic, _Walkways
        scene, why = self.site.scene, "there is no street"

        def walkways(net):
            return _Walkways(net, piece=_PIECE, lateral=False)

        def traffic(whole, margin=_ASIDE):
            net, dead = _inside(whole, self.area)
            for closed in (dead, ()):                       # vehicles come and go in the middle of the area only if nothing else is left
                ways = walkways(net)
                try:
                    t = Traffic(net, vehicles, seed=seed, mix=_MIX, scene=scene, signals=False, margin=margin, closed=closed, walkways=ways)
                    break
                except ValueError:
                    if not closed:
                        raise
            t.advance(_WARM)
            return t, whole, ways
        if vehicles and streets is not None:
            return traffic(streets)
        for look in (lambda: self.site.streets, lambda: find_streets(scene, self.area)) if vehicles else ():
            for margin in (_ASIDE, 0.3):                    # closer to the walls where the streets are narrow
                try:
                    net = look()
                    if net is not None:
                        return traffic(net, margin)
                except ValueError as e:
                    why = e
        if vehicles:
            warnings.warn(f"no vehicles in the practice network: {why}", stacklevel=3)
        net = self.site.streets if streets is None else streets
        return None, net, None if net is None else walkways(_inside(net, self.area)[0])

    def _tracks(self, t) -> list:
        """Everybody moves on to ``t``. Returns the tracks of the vehicles on the way there, with those who left."""
        self._look()
        g, out = self.site.settings["ground_z"], []
        end = math.floor((t - self._began) / _STEP + 1e-6)  # whole steps, or it would depend on how often somebody asks
        while self._steps < end:
            self._steps = min(end, (self._steps // _EVERY + 1) * _EVERY)
            at, here = self._began + self._steps * _STEP, set()
            if self.traffic is not None:
                self.traffic.advance(_WARM + self._steps * _STEP)
            if self._steps and self._steps % _EVERY == 0:
                self.people.step()
            if self.traffic is None:
                continue
            for u in self.traffic.users:
                a, name = math.radians(u.heading), f"{u.kind} {int(u.name.split()[-1]) + 1}"
                here.add(name)
                out.append(Track(at, name, (u.x, u.y, g), (u.speed * math.cos(a), u.speed * math.sin(a), 0.0),
                                 u.heading, u.kind))
            out += [Track(at, n, gone=True) for n in sorted(self._here - here)]
            self._here = here
        self._new += out
        return out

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
        self.now = t
        steps = math.floor((t - self._began) / _STEP + 1e-6)
        pos, vel = self.people.where(t - self._began - steps // _EVERY * _EVERY * _STEP)
        self._twin._move(self._new, t)
        self._twin.now, self._new = t, []
        if not len(pos):
            return []
        level = self.levels(pos)
        names = list(self.site.things["cell"])
        out = []
        for j, bias in enumerate(self._bias):
            x = level[:, j] + bias + self.rng.normal(0, self.fading_db, len(names))
            order = [i for i in np.argsort(-x) if x[i] > self.weakest][:self.best]
            if order:
                out.append(Report(t, f"phone {j + 1}", {names[i]: round(float(x[i]), 1) for i in order}, tuple(pos[j]),
                                  tuple(vel[j]), names[order[0]]))
        return out
