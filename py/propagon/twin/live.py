"""A twin that keeps up with its network (6.0).

:class:`LiveTwin` joins the parts: a site (:class:`~propagon.twin.SiteModel`),
the paths in it (:class:`~propagon.twin.LiveTracer`), what the network reports
(feeds) and one :class:`~propagon.twin.Follower` per cell that learns where the
prediction is off. Each :meth:`~LiveTwin.step`

1. moves the vehicles (from their tracks, and by their speed in between, but
   never through a wall),
2. traces the paths of the phones that reported,
3. compares prediction and measurement and learns the difference,
4. notices when a cell no longer behaves as the twin knows it: silent, louder
   or weaker, turned or tilted. It says so (:class:`Event`) and corrects itself.

At any time the twin answers for any place: levels with their uncertainty,
serving cell, SINR and data rate (:meth:`~LiveTwin.predict`,
:meth:`~LiveTwin.map`); what a change would do before anybody climbs the mast
(:meth:`~LiveTwin.what_if`); and how the network would serve its users, with
the schedulers of Propagon System on the twin's own channels
(:meth:`~LiveTwin.simulate`).
"""
from __future__ import annotations

import math
import time as _time
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from ..scene import points_in_polygon
from .diffuse import Diffuse
from .document import OBJECT_KINDS, SiteModel
from .feed import Report, Track
from .follow import FollowConfig, Follower
from .livetracer import LiveTracer

__all__ = ["LiveTwin", "Event", "Prediction", "WhatIf"]

_SCS = 30e3
_SIZES: dict = {}                                           # of the kinds of vehicles


@dataclass
class Event:
    """Something the twin noticed. ``kind``: ``"silent"``, ``"back"``, ``"power"``,
    ``"azimuth"`` or ``"tilt"``; ``since`` when it began, as far as the
    measurements tell; ``old`` and ``new`` the value in the twin; ``change`` the
    difference (dB or degrees; an azimuth goes from 170 to -170 by +20);
    ``corrected`` whether the twin took the change over. While more
    measurements of a change come in, the twin makes its event more precise."""
    time: float
    kind: str
    cell: str
    text: str
    since: float | None = None
    old: float | None = None
    new: float | None = None
    evidence: float = 0.0
    corrected: bool = True
    change: float | None = None


@dataclass
class Prediction:
    """What the twin expects at ``N`` points. ``level (C, N)``: RSRP in dBm by
    cell (``-inf``: off), ``sd (C, N)`` its standard deviation in dB, ``los
    (C, N)``, ``serving (N,)`` index into ``cells`` (-1: none), ``sinr_db (N,)``,
    ``rate_bps (N,)`` what one user alone would get, ``indoor (N,)`` points
    inside a building (their values are ``nan``)."""
    cells: list
    points: np.ndarray
    level: np.ndarray
    sd: np.ndarray
    los: np.ndarray
    serving: np.ndarray
    sinr_db: np.ndarray
    rate_bps: np.ndarray
    indoor: np.ndarray
    shape: tuple | None = None

    @property
    def best_level(self) -> np.ndarray:
        x = np.where(np.isnan(self.level), -np.inf, self.level).max(0, initial=-np.inf)
        return np.where(self.indoor, np.nan, x)

    def grid(self, values) -> np.ndarray:
        """Values per point as ``(ny, nx)``, for a prediction made by :meth:`LiveTwin.map`."""
        return np.asarray(values).reshape(self.shape)

    def summary(self, level_dbm: float = -100.0) -> dict:
        """Share of the outdoor points with a level above ``level_dbm``, median
        and weakest-5 % SINR and rate, and the share of points per cell."""
        ok = ~self.indoor
        if not ok.any():
            return dict(points=0)
        s, r = self.sinr_db[ok], self.rate_bps[ok]
        return dict(points=int(ok.sum()), covered=float(np.mean(self.best_level[ok] >= level_dbm)),
                    sinr_p5=float(np.percentile(s, 5)), sinr_p50=float(np.percentile(s, 50)),
                    rate_p5=float(np.percentile(r, 5)), rate_p50=float(np.percentile(r, 50)), rate_mean=float(r.mean()),
                    share={c: float(np.mean(self.serving[ok] == i)) for i, c in enumerate(self.cells)})


@dataclass
class WhatIf:
    """The same points before and after a change. ``gain_db`` is the change of
    the SINR per point; :meth:`table` lists the figures of both."""
    before: Prediction
    after: Prediction
    ops: list = field(default_factory=list)

    @property
    def gain_db(self) -> np.ndarray:
        return self.after.sinr_db - self.before.sinr_db

    def table(self, level_dbm: float = -100.0) -> dict:
        a, b = self.before.summary(level_dbm), self.after.summary(level_dbm)
        return {k: (a[k], b[k]) for k in a if k not in ("share", "points")}


class _Phone:
    """How much a phone reads above or below others (dB): a running estimate."""

    def __init__(self, sd):
        self.mean, self.var, self.seen = 0.0, sd ** 2, 0.0

    def update(self, innovations, variances, sd, spread: float = 0.05):
        var = min(self.var + spread ** 2, sd ** 2)
        w = 1 / var + np.sum(1 / variances)
        self.mean = (self.mean / var + np.sum(innovations / variances)) / w
        self.var = 1 / w


class LiveTwin:
    """A live digital twin of ``site``.

    Parameters
    ----------
    site : the :class:`~propagon.twin.SiteModel` (or a file it can load). The
        twin changes it: vehicles move, and cells are corrected.
    feeds : objects with ``poll(now)`` that return :class:`Report` and
        :class:`Track` items (:class:`~propagon.twin.Replay`,
        :class:`~propagon.twin.Inbox`, or your own).
    follow : what the followers expect (:class:`~propagon.twin.FollowConfig`).
    correct : take over the changes of cells that the twin notices.
    phone_height : metres above the ground for reports without a height.
    phone_sd_db : how much phones differ in what they read.
    load : how busy the interfering cells are, 0 to 1 (a number, or a dict by
        cell; the network's own figures from E2 go in here).
    track_time : vehicles that nobody has reported for so long (s) are taken out.
    phone_time : phones that have been quiet for so long (s) are no longer shown.
    diffuse_db : the ray tracer finds no path to every corner. Below its paths
        lies a weak background, this many dB under the TR 38.901 street-canyon
        path loss without line of sight (:class:`~propagon.twin.diffuse.Diffuse`).
    The other arguments go to :class:`~propagon.twin.LiveTracer`.

    With numba (``pip install "propagon[fast]"``) a step takes about a quarter of
    the time.

    >>> twin = LiveTwin("site.json", feeds=[Replay("monday.jsonl")])
    >>> twin.run(speed=10)                          # ten times as fast as it was
    >>> twin.map(spacing=10).summary()
    """

    def __init__(self, site, feeds=(), follow: FollowConfig | None = None, correct: bool = True,
                 phone_height: float = 1.5, phone_sd_db: float = 2.0, load=1.0, noise_figure_db: float = 7.0,
                 track_time: float = 10.0, phone_time: float = 60.0, diffuse_db: float = 10.0, max_depth: int = 2,
                 **tracer):
        self.site = site if isinstance(site, SiteModel) else SiteModel.load(site)
        self.feeds = list(feeds) if isinstance(feeds, (list, tuple)) else [feeds]
        self.follow = follow or FollowConfig()
        self.correct = bool(correct)
        self.phone_height, self.phone_sd_db = float(phone_height), float(phone_sd_db)
        self.load, self.noise_figure_db = load, float(noise_figure_db)
        self.track_time, self.phone_time, self.diffuse_db = float(track_time), float(phone_time), float(diffuse_db)
        self._tracer_kw = dict(max_depth=max_depth, **tracer)
        self.tracer = LiveTracer(self.site.scene, **self._tracer_kw)
        self.now = None
        self.events: list[Event] = []
        self.followers: dict[str, Follower] = {}
        self.phones: dict[str, _Phone] = {}
        self.last_reports: dict[str, Report] = {}
        self._items: list = []                              # what the last step brought
        self.stats = dict(steps=0, reports=0, used=0, seconds=0.0)
        self.errors = deque(maxlen=5000)                    # (time, cell, measured - predicted before learning, its sd)
        self._recent: dict[str, deque] = {}                 # per cell: paths of the newest measurements
        self._untested: dict[str, int] = {}
        self._missed: dict[str, deque] = {}
        self._silent: set[str] = set()                      # reported as silent, and not heard since
        self._fresh: dict[str, dict] = {}                   # cells found changed just now: event, values before and after, measurements since
        self.revised = 0                                    # how often a change got a better explanation
        self._tracked: dict[str, float] = {}
        self._walls = None
        self._rate = self._diffuse = None

    # ------------------------------------------------------------------ levels
    @property
    def n_prb(self) -> int:
        """Resource blocks of the carrier at 30 kHz spacing, a tenth of it kept as guard."""
        return max(1, int(self.site.settings["bandwidth"] * 0.9 // (12 * _SCS)))

    def _per_re(self) -> float:
        """Total power to power per resource element, dB."""
        return -10 * np.log10(12 * self.n_prb)

    def _masts(self, cells):
        pos = [tuple(c.position) for c in cells.values()]
        masts = sorted(set(pos))
        return np.array(masts).reshape(-1, 3), [masts.index(p) for p in pos]

    @property
    def diffuse(self) -> Diffuse:
        """The weak level where the ray tracer finds nothing."""
        d, fc = self._diffuse, self.site.settings["fc"]
        if d is None or (d.fc, d.below_db) != (fc, self.diffuse_db):
            d = self._diffuse = Diffuse(fc, self.diffuse_db)
        return d

    def _gain(self, cell, paths, points, background, fc):
        """Path gain with the cell's antenna, dB ``(N,)``."""
        g = paths.path_gain() * np.where(paths.valid, 10 ** (cell.antenna_gain_db(paths.dod, fc) / 10), 0.0)
        return 10 * np.log10(g.sum(1) + 10 ** (background / 10) * self.diffuse.antenna_gain(cell, points))

    def _model(self, points, cells, tracer=None, group="phones"):
        """The model alone: ``level, los (C, N)`` and the paths per mast."""
        fc = self.site.settings["fc"]
        masts, mast_of = self._masts(cells)
        paths = (tracer or self.tracer).trace_many(masts, points, fc, group=group) if len(masts) else []
        back = [self.diffuse.path_gain_db(m, points) for m in masts]
        los = [p.los() for p in paths]
        level = np.zeros((len(cells), len(points)))
        for i, (c, m) in enumerate(zip(cells.values(), mast_of)):
            level[i] = c.power_dbm + self._per_re() + self._gain(c, paths[m], points, back[m], fc)
        return level, np.array([los[m] for m in mast_of]).reshape(len(cells), len(points)), paths, back, mast_of

    def _points(self, points):
        p = np.atleast_2d(np.asarray(points, float))
        if p.shape[1] == 2:
            p = np.c_[p, np.full(len(p), self.site.settings["ground_z"] + self.phone_height)]
        return p

    def predict(self, points, live: bool = True, group: str = "points", _site=None, _tracer=None) -> Prediction:
        """What to expect at ``points`` (N, 2) in the street or (N, 3).
        ``live=False``: the model alone, without what was learned."""
        site = _site or self.site
        P = self._points(points)
        cells = site.cells
        names = list(cells)
        indoor = site.scene.inside(P) >= 0 if site.scene.n_buildings else np.zeros(len(P), bool)
        if indoor.any():                                    # nothing to work out inside the walls
            out = ~indoor
            q = self._outdoor(names, P[out], cells, site, live, _tracer, group)
            full = [np.full((len(names), len(P)), v) for v in (np.nan, np.nan, False)]
            for f, x in zip(full, q):
                f[:, out] = x
            return self._quality(names, P, *full[:2], full[2].astype(bool), indoor)
        return self._quality(names, P, *self._outdoor(names, P, cells, site, live, _tracer, group), indoor)

    def _outdoor(self, names, P, cells, site, live, tracer, group):
        level, los, *_ = self._model(P, cells, tracer, group)
        sd = np.where(los, self.follow.local_los_db, self.follow.local_db)
        sd = np.sqrt(sd ** 2 + self.follow.offset_db ** 2)
        if live and self.now is not None:
            for i, c in enumerate(names):
                if c in self.followers:
                    add, sd[i] = self.followers[c].predict(P[:, :2], self.now, los[i])
                    level[i] += add
        off = np.array([not site.things["cell"][c]["on"] for c in names], bool)
        level[off] = -np.inf
        return level, sd, los

    def _quality(self, names, P, level, sd, los, indoor) -> Prediction:
        N = len(P)
        x = np.where(np.isfinite(level), level, -np.inf)
        some = np.isfinite(x).any(0) if len(names) else np.zeros(N, bool)
        serving = np.where(some, x.argmax(0) if len(names) else 0, -1)
        load = np.array([self.load.get(c, 1.0) if isinstance(self.load, dict) else self.load for c in names], float)
        p = 10 ** (x / 10)
        s = np.where(some, p[serving, np.arange(N)], 0.0) if len(names) else np.zeros(N)
        other = (p * load[:, None]).sum(0) - (s * load[serving] if len(names) else 0)
        noise = 10 ** ((-173.98 + 10 * np.log10(_SCS) + self.noise_figure_db) / 10)
        with np.errstate(divide="ignore"):
            sinr = 10 * np.log10(s / (np.maximum(other, 0) + noise))
        rate = self.rate(sinr)
        sinr, rate = np.where(indoor, np.nan, sinr), np.where(indoor, np.nan, rate)
        return Prediction(names, P, level, sd, los, np.where(indoor, -1, serving), sinr, rate, indoor)

    def rate(self, sinr_db) -> np.ndarray:
        """Throughput (bit/s) of one user with the whole carrier, one layer and
        the MCS that suits the SINR, from Propagon Link's block-error curves."""
        n = min(self.n_prb, 273)
        if self._rate is None or self._rate[0] != n:
            from ..link.abstraction import system_abstraction
            ab = system_abstraction(table=2)
            x = np.arange(-12.0, 40.5, 0.5)
            y = np.zeros(len(x))
            for m in ab.mcs:
                tb = ab.tbs(m.index, n)
                if tb:
                    ok = 1 - np.asarray(ab.bler(10 ** (x / 10), m.index, tb, ab.n_re(n)), float)
                    y = np.maximum(y, np.where(ok >= 0.5, ok, 0) * tb / 0.5e-3)
            self._rate = n, x, y
        _, x, y = self._rate
        s = np.asarray(sinr_db, float)
        return np.interp(np.where(np.isfinite(s), s, -99.0), x, y, left=0.0) * (self.n_prb / n)

    def area(self, margin: float = 150.0):
        """((x0, x1), (y0, y1)): ``margin`` metres around the cells, but not
        beyond the buildings (unless less than ``margin`` would be left)."""
        lo, hi = self.tracer.bounds()                       # vehicles aside, or the map would start over with each of their moves
        c = np.array([v["position"] for v in self.site.things["cell"].values()], float).reshape(-1, 3)
        if len(c):
            a, b = c[:, :2].min(0) - margin, c[:, :2].max(0) + margin
            in_a, in_b = np.maximum(a, lo[:2]), np.minimum(b, hi[:2])
            wide = in_b - in_a >= margin
            a, b = np.where(wide, in_a, a), np.where(wide, in_b, b)
        else:
            a, b = lo[:2], hi[:2]
        return (float(a[0]), float(b[0])), (float(a[1]), float(b[1]))

    def _grid(self, area, spacing, most: int = 40_000):
        (x0, x1), (y0, y1) = area or self.area()
        nx, ny = (max(1, int(np.floor((b - a) / spacing))) for a, b in ((x0, x1), (y0, y1)))
        if nx * ny > most:
            raise ValueError(f"{nx * ny} points; use a wider spacing or a smaller area (at most {most})")
        x, y = x0 + (np.arange(nx) + 0.5) * spacing, y0 + (np.arange(ny) + 0.5) * spacing
        X, Y = np.meshgrid(x, y)
        return np.c_[X.ravel(), Y.ravel()], (ny, nx), x, y

    def map(self, area=None, spacing: float = 10.0, live: bool = True) -> Prediction:
        """The prediction on a street-level grid (default: around the cells).
        The first map traces every point; later ones only what moved."""
        P, shape, *_ = self._grid(area, spacing)
        return replace(self.predict(P, live, group="map"), shape=shape)

    def look(self, point, cell: str | None = None, live: bool = True, most: int = 24) -> dict:
        """What a phone at ``point`` (x, y) or (x, y, z) would receive, and by
        which ways: ``prediction`` (:class:`Prediction` of that one point),
        ``model`` (the levels without what was learned), ``cell`` (the one
        asked for, or the strongest) and its ``paths``, the strongest ``most``
        of them: ``kind``, ``level`` (dBm, as ``Prediction.level``), ``delay``
        (s), ``doppler`` (Hz) and ``points``, from the antenna to the phone."""
        from ..raytrace import KIND_NAMES
        P = self._points(point)
        p = self.predict(P, live, group="look")
        cells = self.site.cells
        if cell is not None and cell not in cells:
            raise ValueError(f"there is no cell {cell!r}")
        out = dict(prediction=p, model=self.predict(P, False, group="look").level[:, 0], cell=cell, paths=[])
        if p.indoor[0] or not cells:
            return out
        i = list(cells).index(cell) if cell else int(p.serving[0])
        if i < 0:
            return out
        out["cell"], c = list(cells)[i], list(cells.values())[i]
        fc = self.site.settings["fc"]
        t = self.tracer.trace(c.position, P, fc, group="look")
        v = np.flatnonzero(t.valid[0])
        g = 10 * np.log10(np.maximum(t.path_gain()[0, v], 1e-30)) + c.antenna_gain_db(t.dod[0, v], fc)
        for g_, j in sorted(zip(g + c.power_dbm + self._per_re(), v), reverse=True)[:most]:
            x = t.points[0, j]
            out["paths"].append(dict(kind=KIND_NAMES[int(t.kind[0, j])], level=float(g_), delay=float(t.delay[0, j]),
                                     doppler=float(t.doppler[0, j]) if t.doppler is not None else 0.0,
                                     points=np.r_[[c.position], x[np.isfinite(x).all(1)], P]))
        return out

    # ------------------------------------------------------------------ time
    def step(self, now: float | None = None) -> list[Event]:
        """Take in what the feeds have until ``now`` (seconds; default: the
        computer's clock) and bring the twin up to date. Returns what it noticed."""
        t0 = _time.perf_counter()
        now = _time.time() if now is None else float(now)
        items = self._items = [x for f in self.feeds for x in f.poll(now)]
        self._move([x for x in items if isinstance(x, Track)], now)
        self.now = now
        reports = [x for x in items if isinstance(x, Report)]
        events = self._learn(reports)
        self.events += events
        self.last_reports = {n: r for n, r in self.last_reports.items() if now - r.time <= self.phone_time}
        self.stats["steps"] += 1
        if reports:
            self.stats["seconds"] = _time.perf_counter() - t0
        return events

    def run(self, until: float | None = None, interval: float = 1.0, speed: float | None = None, on_step=None):
        """Step every ``interval`` seconds of the twin's time. With ``speed``
        it keeps to that many times real time; without, it goes as fast as it can.
        Ends at ``until``, or when all recordings are over."""
        starts = [f.start for f in self.feeds if getattr(f, "start", None) is not None]
        t = self.now + interval if self.now is not None else (min(starts) if starts else _time.time())
        wall, begin = _time.perf_counter(), t
        while until is None or t <= until:
            ev = self.step(t)
            if on_step:
                on_step(self, ev)
            if until is None and all(getattr(f, "done", False) for f in self.feeds):
                break
            t += interval
            if speed:
                _time.sleep(max(0.0, wall + (t - begin) / speed - _time.perf_counter()))
        return self

    def _move(self, tracks, now):
        dt = 0.0 if self.now is None else max(0.0, now - self.now)
        newest = {}
        for tr in tracks:
            if tr.name not in newest or tr.time >= newest[tr.name].time:
                newest[tr.name] = tr
        things, scene = self.site.things["object"], self.site.scene
        gone = [n for n, tr in newest.items() if tr.gone and n in self._tracked]
        gone += [n for n, seen in self._tracked.items() if now - seen > self.track_time and n not in newest]
        ops = [dict(op="remove", what="object", id=n) for n in gone if n in things]
        for n in gone:
            self._tracked.pop(n, None)
        for n, tr in newest.items():
            if tr.gone:
                continue
            late = min(max(0.0, now - tr.time), self.track_time)
            kind = things[n]["kind"] if n in things else tr.kind if tr.kind in OBJECT_KINDS else "car"
            x, speed = self._ahead(tr.position, tr.velocity, late, kind, things.get(n, {}).get("size"))
            v = dict(position=x, velocity=speed)
            if tr.heading is not None:
                v["heading"] = tr.heading
            if n not in things:
                ops.append(dict(op="add", what="object", id=n, value=dict(v, kind=kind)))
            else:
                ops.append(dict(op="set", what="object", id=n, value=v))
            self._tracked[n] = tr.time
        # between reports, vehicles go on as they were
        if dt:
            for n, o in things.items():
                if n not in newest and n not in gone and any(o["velocity"]):
                    o["position"], o["velocity"] = self._ahead(o["position"], o["velocity"], dt, o["kind"], o["size"])
                    if n in scene.objects:
                        scene.objects[n].position, scene.objects[n].velocity = o["position"], o["velocity"]
        for op in ops:
            try:
                self.site.apply(op, undoable=False)
            except ValueError:                              # a name that a building has, say
                self._tracked.pop(op["id"], None)

    def _ahead(self, position, velocity, seconds, kind, size=None):
        """Position and velocity of a vehicle that went straight on for some
        ``seconds``. Where a building is in its way, it waits in front of the
        wall for its next track."""
        there, velocity = [a + seconds * b for a, b in zip(position, velocity)], list(velocity)
        far = seconds * math.hypot(*velocity[:2])
        if far <= 0 or not self.site.scene.n_buildings:
            return there, velocity
        scene = self.site.scene
        if self._walls is None or self._walls[0] is not scene or self._walls[1] != scene._static_version:
            box = np.array([[*b.footprint.min(0), b.base, *b.footprint.max(0), b.top] for b in scene.buildings])
            self._walls = (scene, scene._static_version, box)
        length, _, height = size or self._size(kind)
        p, u = np.array(position[:2]), np.array(velocity[:2]) * seconds / far
        q, box = p + (far + length / 2) * u, self._walls[2]
        low, high = np.r_[np.minimum(p, q), position[2]], np.r_[np.maximum(p, q), position[2] + height]
        free = far + length / 2
        for k in np.flatnonzero((box[:, :3] < high).all(1) & (box[:, 3:] > low).all(1)):
            a = scene.buildings[k].footprint
            if points_in_polygon(p[None], a)[0]:            # it was reported in there: the map or the position is wrong
                continue
            a, e = a - p, np.roll(a, -1, 0) - a
            c = u[0] * e[:, 1] - u[1] * e[:, 0]             # where its way crosses the walls
            with np.errstate(divide="ignore", invalid="ignore"):
                s, w = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / c, (a[:, 0] * u[1] - a[:, 1] * u[0]) / c
            free = min([free, *s[(s > 0) & (w >= 0) & (w <= 1)]])
        if free >= far + length / 2:
            return there, velocity
        s = max(0.0, free - length / 2 - 0.3)
        return [float(p[0] + s * u[0]), float(p[1] + s * u[1]), position[2]], [0.0, 0.0, 0.0]

    @staticmethod
    def _size(kind) -> tuple:
        """Length, width and height of a kind of vehicle (m)."""
        if kind not in _SIZES:
            o = OBJECT_KINDS[kind]()
            _SIZES[kind] = (*np.ptp(o.footprint, axis=0), o.height)
        return _SIZES[kind]

    # ------------------------------------------------------------------ learning
    def _learn(self, reports) -> list[Event]:
        self.stats["reports"] += len(reports)
        cells = self.site.cells
        names = list(cells)
        for r in reports:
            self.last_reports[r.phone] = r
        reports = [r for r in reports if r.position is not None and any(c in cells for c in r.levels)]
        if reports and self.site.scene.n_buildings:         # a phone inside a wall is a wrong position
            P = np.array([self._points([r.position])[0] for r in reports])
            reports = [r for r, i in zip(reports, self.site.scene.inside(P)) if i < 0]
        if not reports:
            return []
        self.stats["used"] += len(reports)
        P = np.array([self._points([r.position])[0] for r in reports])
        level, los, paths, back, mast_of = self._model(P, cells)
        y = np.array([[r.levels.get(c, np.nan) for r in reports] for c in names])
        add, sd = np.zeros(level.shape), np.zeros(level.shape)
        for i, c in enumerate(names):
            f = self.followers.setdefault(c, Follower(self.follow))
            add[i], sd[i] = f.predict(P[:, :2], self.now, los[i])
        expected = level + add
        noise = self.follow.noise_db
        # how this phone reads, from all its cells together
        bias = np.zeros(len(reports))
        for j, r in enumerate(reports):
            ph = self.phones.setdefault(r.phone, _Phone(self.phone_sd_db))
            ph.seen = r.time
            e, m = y[:, j] - expected[:, j], np.isfinite(y[:, j])
            for i in np.flatnonzero(m):
                self.errors.append((r.time, names[i], e[i] - ph.mean, float(np.hypot(sd[i, j], noise))))
            if m.sum() >= 2 and self.phone_sd_db > 0:
                ph.update(np.clip(e[m], -15, 15), sd[m, j] ** 2 + noise ** 2, self.phone_sd_db)
            bias[j] = ph.mean
        t = np.array([r.time for r in reports])
        for i, c in enumerate(names):
            m = np.flatnonzero(np.isfinite(y[i]))
            if not len(m):
                continue
            self.followers[c].add(t[m], P[m, :2], y[i, m] - bias[m] - level[i, m], los[i, m])
            q = self._recent.setdefault(c, deque(maxlen=2 * self.follow.window))
            p = paths[mast_of[i]]
            for j in m:
                v = p.valid[j]
                q.append((p.dod[j, v], p.path_gain()[j, v] if len(m) < 3 else None, p, j, back[mast_of[i]][j]))
            self._untested[c] = self._untested.get(c, 0) + len(m)
            if c in self._fresh:
                self._fresh[c]["n"] += len(m)
        events = self._silence(reports, names, y, expected, sd)
        for c in names:
            if self._untested.get(c, 0) >= 8 and self.site.things["cell"][c]["on"]:
                self._untested[c] = 0
                e = self._changed(c, cells[c])
                if e is not None:
                    events.append(e)
        return events

    def _silence(self, reports, names, y, expected, sd) -> list[Event]:
        """Cells that phones should hear and do not, and cells that are back."""
        out = []
        for i, c in enumerate(names):
            on = self.site.things["cell"][c]["on"]
            heard = np.isfinite(y[i])
            if not on or c in self._silent:
                if heard.any():
                    self._silent.discard(c)
                    j = int(np.flatnonzero(heard)[0])
                    out.append(self._take(c, "back", "on", False, True, reports[j].time, 0.0, f"{c} is back on the air"))
                continue
            q = self._missed.setdefault(c, deque(maxlen=12))
            for j, r in enumerate(reports):
                if heard[j]:
                    q.clear()
                elif len(r.levels) >= 2 and expected[i, j] - min(r.levels.values()) > 2 * sd[i, j] + 6:
                    q.append((r.time, r.phone))
            if len(q) >= 8:
                out.append(self._take(c, "silent", "on", True, False, q[0][0], float(len(q)),
                                      f"{c} is silent: {len(q)} reports in a row lack it where it should be strong"))
                q.clear()
                self._silent.add(c)
        return out

    def _take(self, cell, kind, what, old, new, since, evidence, text, change=None) -> Event:
        if self.correct:
            self.site.apply(dict(op="set", what="cell", id=cell, value={what: new}), undoable=False)
        return Event(self.now, kind, cell, text, since, float(old), float(new), float(evidence), self.correct, change)

    def _explanations(self, cell, origin, q) -> dict:
        """What the levels (dB, against ``cell``) would be at the recent
        measurements ``q``, had ``origin`` been turned or tilted, or sent more or
        less: ``{what: (values, D (V, W))}``."""
        fc, W = self.site.settings["fc"], len(q)
        n = np.array([len(x[0]) for x in q])
        D = np.concatenate([x[0] for x in q]) if n.sum() else np.zeros((0, 3))
        G = np.concatenate([x[1] if x[1] is not None else x[2].path_gain()[x[3], x[2].valid[x[3]]] for x in q]) \
            if n.sum() else np.zeros(0)
        at = np.repeat(np.arange(W), n)
        floor, places = 10 ** (np.array([x[4] for x in q]) / 10), np.array([x[2].rx[x[3]] for x in q])

        def level(c):
            return c.power_dbm + 10 * np.log10(np.bincount(at, G * 10 ** (c.antenna_gain_db(D, fc) / 10), W)
                                               + floor * self.diffuse.antenna_gain(c, places))
        now, out, a = level(cell), {}, origin.antenna
        dB = np.arange(-40.0, 40.5, 0.5)
        out["power"] = dB, level(origin) - now + dB[:, None]
        if a is not None and not (a.element == "omni" and a.rows * a.cols == 1):
            az = np.array([v for v in range(-175, 181, 5) if v])
            out["azimuth"] = az, np.array([level(replace(origin, azimuth_deg=origin.azimuth_deg + v)) for v in az]) - now
            tl = np.array([v for v in range(-14, 15) if v and -20 <= origin.downtilt_deg + v <= 40])
            out["tilt"] = tl, np.array([level(replace(origin, downtilt_deg=origin.downtilt_deg + v)) for v in tl]) - now
        return out

    def _changed(self, name, cell) -> Event | None:
        """Ask the follower whether the cell changed, with every other direction
        of its antenna as an explanation. A change that was found just now is
        looked at again first: more measurements may explain it better."""
        f, q = self.followers[name], list(self._recent[name])
        fresh = self._fresh.get(name)
        if fresh is not None:
            now = {k: self.site.things["cell"][name][k] for k in fresh["old"]}
            k = min(fresh["n"], len(q), len(f))
            if now != fresh["set"] or k < fresh["n"] or k > 2 * self.follow.window:
                del self._fresh[name]                       # somebody changed the cell, or it is long ago
            else:
                others = self._explanations(cell, replace(cell, **fresh["old"]), q[-k:])
                cost = {w: (1.0 if w == "power" else 1.5) * np.log(k) for w in others}
                gains = {w: f.gain(D) - cost[w] for w, (_, D) in others.items()}
                what = max(gains, key=lambda w: gains[w].max())
                j = int(np.argmax(gains[what]))
                better = gains[what][j] + cost[fresh["event"].kind]
                if better > 6:
                    self._correct(name, what, float(others[what][0][j]), others[what][1][j], k, better, fresh)
                    return None
        W = min(len(q), len(f), self.follow.window)
        if W < 8 or len(f) < 2 * 8:
            return None
        shifts = {}
        found = f.test(lambda: shifts.update(self._explanations(cell, cell, q[-W:])) or
                       {w: x for w, x in shifts.items() if w != "power"})
        if found is None:
            return None
        if found.what == "power":
            change = np.full(found.n, found.change)
        else:
            values, D = shifts[found.what]
            change = D[int(np.argmin(np.abs(values - found.change)))][W - found.n:]
        return self._correct(name, found.what, found.change, change, found.n, found.evidence, since=found.since)

    def _correct(self, name, what, change, levels, n, evidence, fresh=None, since=None) -> Event | None:
        """Take over that ``name`` changed, which made its last ``n`` levels go
        up by ``levels``: a new event, or a better explanation of ``fresh``."""
        key, unit, field_ = dict(power=("power_dbm", "dB", "power"), azimuth=("azimuth_deg", "degrees", "antenna direction"),
                                 tilt=("downtilt_deg", "degrees", "downtilt"))[what]
        f, v = self.followers[name], self.site.things["cell"][name]
        origin = fresh["old"] if fresh else {k: v[k] for k in ("power_dbm", "azimuth_deg", "downtilt_deg")}
        old = origin[key]
        new = old + change
        if what == "azimuth":
            new = (new + 180) % 360 - 180
        text = f"{name}: {field_} changed by about {change:+.0f} {unit}"
        if not self.correct:
            f.forget()                                      # or the same change is found again and again
            self._recent[name].clear()
            return Event(self.now, what, name, text, since, float(old), float(new), float(evidence), False, float(change))
        f.shift(levels, n)
        now = dict(origin, **{key: float(new)})
        self.site.apply(dict(op="set", what="cell", id=name, value=now), undoable=False)
        if fresh:                                           # the same change, now better known
            e = fresh["event"]
            e.kind, e.old, e.new, e.change, e.text, e.evidence = what, float(old), float(new), float(change), text, e.evidence + float(evidence)
            fresh["set"] = now
            self.revised += 1
            return None
        e = Event(self.now, what, name, text, since, float(old), float(new), float(evidence), True, float(change))
        self._fresh[name] = dict(event=e, old=origin, set=now, n=n)
        return e

    def accuracy(self, last: int | None = None) -> dict:
        """How well the twin foresaw the measurements, before it learned from
        them: RMS error (dB), median, and the share within one and two of the
        standard deviations it gave (68 % and 95 % if they are right)."""
        e = list(self.errors)[-(last or len(self.errors)):]
        if not e:
            return dict(n=0)
        d, s = np.array([x[2] for x in e]), np.array([x[3] for x in e])
        return dict(n=len(d), rms_db=float(np.sqrt(np.mean(d ** 2))), median_db=float(np.median(d)),
                    within_1sd=float(np.mean(np.abs(d) <= s)), within_2sd=float(np.mean(np.abs(d) <= 2 * s)))

    # ------------------------------------------------------------------ the future
    def what_if(self, *ops, area=None, spacing: float = 10.0, points=None) -> WhatIf:
        """What would ``ops`` (operations of :meth:`SiteModel.apply`) change?
        Compares the same map, or ``points``, before and after. The twin stays as it is.
        What was learned about a cell stays true for it; a new cell is predicted
        by the model alone."""
        P, shape = (self._points(points), None) if points is not None else self._grid(area, spacing)[:2]
        group = "points" if points is not None else "map"
        before = replace(self.predict(P, group=group), shape=shape)
        other = self.site.copy()
        done = other.apply(*ops)
        tracer = None
        if any(o.get("what") != "cell" for o in done):
            tracer = LiveTracer(other.scene, **self._tracer_kw)
        else:
            other._scene = self.site.scene                  # the same streets: nothing to trace again
        after = replace(self.predict(P, group=group, _site=other, _tracer=tracer), shape=shape)
        return WhatIf(before, after, done)

    def simulate(self, users, n_slots: int = 200, traffic=None, velocity=None, seed: int = 0, **kw):
        """Serve ``users`` (N, 2) or (N, 3) with the schedulers, link adaptation
        and HARQ of Propagon System, on the twin's channels as they are now,
        corrected by what it learned. Returns a
        :class:`~propagon.system.SimulationResult`; ``kw`` goes to
        :class:`~propagon.system.SystemSimulation`."""
        from ..system import Network, SystemSimulation
        from ..system.rtnet import RTNetworkChannel, rt_link_budget, rt_users
        P = self._points(users)
        cells = {k: c for k, c in self.site.cells.items() if self.site.things["cell"][k]["on"]}
        if not cells:
            raise ValueError("no cell is on")
        net = Network.from_sites(list(cells.values()), fc=self.site.settings["fc"], bandwidth=self.site.settings["bandwidth"])
        ues = rt_users(positions=P, speed_kmh=0.0 if velocity is None else 3.6 * np.linalg.norm(np.atleast_2d(velocity), axis=1),
                       noise_figure_db=self.noise_figure_db)
        lb = rt_link_budget(net, ues, tracer=self.tracer, velocity=velocity if velocity is not None else np.zeros((len(P), 3)),
                            seed=seed)
        fix = np.zeros((len(P), len(cells)))
        if self.now is not None:
            for i, c in enumerate(cells):
                if c in self.followers:
                    fix[:, i] = self.followers[c].predict(P[:, :2], self.now, lb.los[:, i])[0]
        lb.coupling_db += fix
        lb.rx_dbm += fix
        lb.serving[:] = np.argmax(lb.rx_dbm, 1)

        class Channel(RTNetworkChannel):
            def _coefs(self, u, c):
                C, tau, nu = super()._coefs(u, c)
                return C * 10 ** (fix[u, c] / 20), tau, nu
        return SystemSimulation(lb, traffic, n_slots=n_slots, seed=seed, channel=Channel(lb), **kw).run()

    def state(self) -> dict:
        """The moment as plain values, for a display."""
        return dict(now=self.now, objects={n: dict(position=o["position"], heading=o["heading"], kind=o["kind"], size=o["size"])
                                           for n, o in self.site.things["object"].items()},
                    phones={n: dict(position=r.position, serving=r.serving or max(r.levels, key=r.levels.get, default=None),
                                    time=r.time, levels=r.levels) for n, r in self.last_reports.items() if r.position},
                    cells={n: dict(on=v["on"], offset=self.followers[n].offset(self.now) if n in self.followers else None,
                                   measurements=len(self.followers.get(n, ()))) for n, v in self.site.things["cell"].items()},
                    accuracy=self.accuracy(1000), stats=dict(self.stats), version=self.site.version)


