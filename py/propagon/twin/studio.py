"""The studio (6.0): a 3D scene editor and a live view of the twin, in the browser.

>>> from propagon.twin import LiveTwin, Studio
>>> Studio(LiveTwin("site.json", feeds=inbox)).serve()        # opens the browser

or from the command line::

    propagon edit city.osm                       # draw buildings, place and aim cells
    propagon twin site.json --udp 9000           # follow a network that sends its reports
    propagon twin site.json --replay day.jsonl --speed 10
    propagon twin site.json --practice 20        # no network at hand: a stand-in

:class:`Studio` answers the calls of the page (``data/studio.js``) with plain
values: :meth:`Studio.call` is the only thing the page needs. :meth:`Studio.serve`
puts it behind a small web server on this computer that needs no internet and
that nobody else can use; the website runs the same page on the same class
inside the browser.
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import secrets
import sys
import tempfile
import threading
import time as _time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

import numpy as np

from ..backend import set_backend
from .document import OBJECT_KINDS, SiteModel
from .feed import Inbox, Recorder, Replay, Track, _read_lines
from .live import LiveTwin

__all__ = ["Studio"]

# a computer that cannot keep up works this long at a time (s); its speed is measured over so much of the network's time (s)
_PIECE, _LATELY = 0.3, 10.0
_CALLS = ("hello", "site", "apply", "undo", "redo", "open", "new", "save", "document", "state", "run", "map", "look",
          "what_if", "simulate", "reports", "connect", "practice", "practice_change")
_SPACINGS = (2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 1000)


def _b64(a, dtype="<f4") -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype).tobytes()).decode()


def _plain(x):
    """Numbers that JSON has: no numpy types, ``None`` for what is not finite."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def _ways(items) -> dict:
    """Where phones (``"p phone 1"``) and vehicles (``"o car 2"``) were, by their
    reports and tracks: ``[time, x, y, vx, vy, heading]`` each, in order."""
    out = {}
    for x in sorted(items, key=lambda x: x.time):
        if x.position is not None and not getattr(x, "gone", False):
            key, h = ("o " + x.name, x.heading) if isinstance(x, Track) else ("p " + x.phone, 0.0)
            v = x.velocity or (0.0, 0.0)
            out.setdefault(key, []).append([round(x.time, 3), *(round(float(q), 2) for q in (*x.position[:2], *v[:2])), h])
    return out


class Studio:
    """What the studio's page can ask for.

    Parameters
    ----------
    twin : a :class:`~propagon.twin.LiveTwin`, or a site
        (:class:`~propagon.twin.SiteModel` or a file it can load) to edit
        without a network. ``None``: an empty site.
    path : where :meth:`save` writes the site (default: the file it was loaded
        from, unless that is a map).
    speed : how many seconds of the twin pass in one real second.
    record : a file for everything that a practice network reports
        (:class:`~propagon.twin.Recorder`).

    ``progress`` tells how far the map in the works is (0 to 1, or ``None``).
    threaded : the twin runs in a thread of its own. ``False``: it moves on
        whenever the page asks for its :meth:`state` (in a browser without threads).
    """

    def __init__(self, twin=None, path=None, speed: float = 1.0, threaded: bool = True, pause: float = 0.5, record=None):
        if twin is None:
            twin = SiteModel()
        self.twin = twin if isinstance(twin, LiveTwin) else LiveTwin(twin)
        path = path or self.twin.site.file
        self.path = Path(path) if path else None
        self.net, self.record = None, record                # the practice network, when there is one
        self.speed, self.pause, self.threaded = float(speed), float(pause), bool(threaded)
        self.running, self.edits, self.error = False, 0, None
        self._lock, self._waiting = threading.RLock(), 0
        self._thread = self._stop = self._last = None
        self.progress = self._server = None
        self._asked = _time.perf_counter()                  # when the page last asked for the state
        self._ways = deque(maxlen=30)                       # when the last steps ended, and who was where: a page that is late gets every place
        self._work, self._owed = (0.0, 0.0), 0.0            # seconds of work lately, and how many of the network they brought; those still to come
        self._snapshot = self._look_around()

    # ------------------------------------------------------------------ plumbing
    def call(self, name: str, args: dict | None = None) -> dict:
        """Answer a call of the page: ``{"ok": value}`` or ``{"error": text}``."""
        if name not in _CALLS:
            return dict(error=f"there is no {name!r}")
        return self._answer(lambda: getattr(self, name)(**(args or {})))

    @staticmethod
    def _answer(f) -> dict:
        try:
            return dict(ok=_plain(f()))
        except (ValueError, TypeError, OSError) as e:
            return dict(error=str(e) or type(e).__name__)
        except Exception as e:                              # a mistake of ours: the page says so, the terminal has the details
            traceback.print_exc()
            return dict(error=f"{type(e).__name__}: {e}")

    def call_json(self, name: str, args: str = "{}") -> str:
        """:meth:`call` with JSON texts, for a page that runs Python inside the browser."""
        return json.dumps(self.call(name, json.loads(args)), allow_nan=False)

    async def call_async(self, name: str, args: str = "{}") -> str:
        """:meth:`call_json` where there are no threads: other calls get their
        turn between the parts of a map."""
        if name != "map":
            return self.call_json(name, args)
        steps, answer = None, {}

        def go():
            nonlocal steps
            steps = steps or self._map(**json.loads(args))
            return next(steps)
        while "error" not in answer and answer.get("ok") is None:
            await asyncio.sleep(0)
            answer = self._answer(go)
        return json.dumps(answer, allow_nan=False)

    class _Turn:
        """The twin for one call: the clock waits, and lets calls go first."""

        def __init__(self, studio):
            self.s = studio

        def __enter__(self):
            self.s._waiting += 1
            self.s._lock.acquire()
            self.s._waiting -= 1

        def __exit__(self, *a):
            self.s._lock.release()

    def _turn(self):
        return Studio._Turn(self)

    # ------------------------------------------------------------------ the document
    def hello(self) -> dict:
        """What there is: shapes, materials and what this studio can do."""
        from .. import __version__
        from ..materials import MATERIALS
        from ..sceneio import _PALETTE, _color
        kinds = {}
        for k, make in OBJECT_KINDS.items():
            if k != "box":
                t = make(k).world_triangles().reshape(-1, 3)
                kinds[k] = [float(x) for x in t.max(0) - t.min(0)]
        return dict(version=__version__, kinds=kinds, server=self._server is not None,
                    materials={m: [round(float(x), 3) for x in _PALETTE.get("itu-" + m.removeprefix("itu-"), None)
                                   or _color(MATERIALS[m], "building")] for m in MATERIALS})

    def _document(self) -> dict:
        """The site without the vehicles that a feed brought."""
        d = self.twin.site.to_dict()
        things = {k: v for k, v in d.pop("object", {}).items() if k not in self.twin._tracked}
        return dict(d, object=things) if things else d

    def site(self) -> dict:
        """The whole document, and the kerbs and crosswalks of its streets."""
        with self._turn():
            s = self.twin.site
            net = s.streets
            drawn = dict(kerbs=net.kerbs(), crosswalks=net.crosswalks()) if net is not None else dict(kerbs=[], crosswalks=[])
            return dict(doc=self._document(), edits=self.edits, undo=bool(s._undo), redo=bool(s._redo),
                        file=self.path.name if self.path else None,
                        **{k: [np.round(x, 2) for x in v] for k, v in drawn.items()})

    def _edited(self, ops) -> dict:
        self.edits += 1
        if self.net is not None:                            # a change that everybody knows of happens in both
            for o in ops:
                try:
                    if o.get("what") != "object":
                        self.net.site.apply(o, undoable=False)
                except ValueError:
                    pass
        self._snapshot = self._look_around()
        s = self.twin.site
        return dict(ops=ops, edits=self.edits, undo=bool(s._undo), redo=bool(s._redo))

    def apply(self, ops: list) -> dict:
        """Operations of :meth:`SiteModel.apply`, all or none."""
        with self._turn():
            return self._edited(self.twin.site.apply(*ops))

    def undo(self) -> dict:
        with self._turn():
            return self._edited(self.twin.site.undo())

    def redo(self) -> dict:
        with self._turn():
            return self._edited(self.twin.site.redo())

    def _take(self, site) -> dict:
        t = self.twin
        self.run(False)
        self._hang_up()
        with self._turn():
            self.net = None
            self.twin = LiveTwin(site, follow=t.follow, correct=t.correct, phone_height=t.phone_height,
                                 phone_sd_db=t.phone_sd_db, load=t.load, noise_figure_db=t.noise_figure_db,
                                 track_time=t.track_time, phone_time=t.phone_time, diffuse_db=t.diffuse_db, **t._tracer_kw)
            self.path, self.edits, self._last = site.file, self.edits + 1, None
            self._ways.clear()
            self._snapshot = self._look_around()
        return self.site()

    def new(self, city: bool = False) -> dict:
        """An empty site, or a small made-up city with two masts."""
        s = SiteModel(name="new site")
        if city:
            from ..antenna import AntennaArray
            from ..coverage import Site
            from ..scene import city_grid
            a = AntennaArray(8, 1, element="3gpp", electrical_tilt=90.0)
            cells = Site.tri_sector([-80, 0, 32], 43, a, name="west") + Site.tri_sector([80, 0, 32], 43, a, name="east")
            s = SiteModel.from_scene(city_grid(4, 4, height=(12, 28), seed=1), cells, name="sample city")
        return self._take(s)

    def open(self, name: str, data: str) -> dict:
        """A file from the page (``data`` in base64): a site, OpenStreetMap,
        GeoJSON, glTF, Mitsuba, OBJ, PLY or STL."""
        with tempfile.TemporaryDirectory(prefix="propagon-") as d:
            f = Path(d) / (Path(str(name).replace("\\", "/")).name or "site.json")
            f.write_bytes(base64.b64decode(data))
            site = SiteModel.load(f)
        site.file = None
        return self._take(site)

    def load(self, site) -> dict:
        """Open a :class:`~propagon.twin.SiteModel` or a file of this computer (not
        a call of the page): a site, which :meth:`save` then writes back, or a map."""
        return self._take(site if isinstance(site, SiteModel) else SiteModel.load(site))

    def save_as(self, path) -> dict:
        """:meth:`save` to another file and from now on to that one (not a call of the page)."""
        self.path = Path(path)
        return self.save()

    def save(self) -> dict:
        """Write the site to its file; without one the page saves :meth:`document` itself."""
        if self.path is None:
            return dict(saved=None)
        with self._turn():
            text = self.document()["text"]
        tmp = self.path.with_name(self.path.name + ".part")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.path)
        return dict(saved=str(self.path))

    def document(self) -> dict:
        """The site as the text of its file. Vehicles that a feed brought are left out."""
        with self._turn():
            d = self._document()
            return dict(name=(d["settings"]["name"] or "site") + ".json", text=json.dumps(d, separators=(",", ":")))

    # ------------------------------------------------------------------ the clock
    @property
    def live(self) -> bool:
        """Whether there is a network to follow."""
        return bool(self.twin.feeds)

    def _wall_clock(self) -> bool:
        return any(isinstance(getattr(f, "feed", f), Inbox) for f in self.twin.feeds)

    def _advance(self) -> bool:
        """Bring the twin up to date; ``False`` when a recording is over. A computer
        that cannot keep up with ``speed`` goes on in small pieces, as fast as it can.
        With all that it missed at once, everybody would stand for seconds and then jump."""
        t, wall, ahead = self.twin, _time.perf_counter(), 0.0
        if self._wall_clock():
            now = _time.time()
        elif t.now is None:
            starts = [f.start for f in t.feeds if getattr(f, "start", None) is not None]
            now = min(starts) if starts else 0.0
        else:
            past, self._owed = (self.pause, 0.0) if self._last is None else (min(wall - self._last, 10.0), self._owed)
            ahead, (work, passed) = self._owed + self.speed * past, self._work
            piece = _PIECE * passed / max(work, 1e-9) if passed else 2.0
            ahead, self._owed = min(ahead, piece), min(max(ahead - piece, 0.0), self.speed)      # what is lost is lost
            now = t.now + ahead
        self._last = wall
        t.step(now)
        self._ways.append((now, _ways(t._items)))
        self._snapshot = self._look_around()
        if ahead:
            k = math.exp(-ahead / _LATELY)
            self._work = (k * self._work[0] + _time.perf_counter() - wall, k * self._work[1] + ahead)
        return not (t.feeds and all(getattr(f, "done", False) for f in t.feeds))

    def _busy(self) -> bool:
        """Whether so much of the time goes into work that the pauses between the steps must be short."""
        return self.speed * self._work[0] > 0.35 * self._work[1] and not self._wall_clock()

    def _loop(self, stop):
        while not stop.is_set():
            t0 = _time.perf_counter()
            if self.net is not None and t0 - self._asked > 20:  # a practice network plays for somebody who looks
                self._last = None
                stop.wait(0.2)
                continue
            try:
                with self._lock:
                    going = self._advance()
            except Exception as e:                          # the display says so; the server lives on
                self.error, going = f"{type(e).__name__}: {e}", False
            if not going:
                self.running = False
                self._snapshot = dict(self._snapshot, running=False, error=self.error)
                return
            stop.wait(0.05 if self._busy() else max(0.01, self.pause - (_time.perf_counter() - t0)))
            while self._waiting and not stop.is_set():
                _time.sleep(0.002)

    def run(self, on: bool = True, speed: float | None = None) -> dict:
        """Start or stop the twin's clock, or change its speed."""
        if speed is not None:
            if not 0 < float(speed) <= 1000:
                raise ValueError("speed is a number from 0 to 1000")
            self.speed = float(speed)
        if on and not self.live:
            raise ValueError("there is no network to follow")
        if bool(on) != self.running:
            self.running, self.error, self._last = bool(on), None, None
            if self.threaded:
                if on:
                    self._stop = threading.Event()
                    self._thread = threading.Thread(target=self._loop, args=(self._stop,), daemon=True)
                    self._thread.start()
                elif self._stop is not None:
                    self._stop.set()
                    if self._thread is not threading.current_thread():
                        self._thread.join()
        with self._turn():
            self._snapshot = self._look_around()
        return self._snapshot

    def _look_around(self) -> dict:
        """The moment as plain values: made once per step, then only read."""
        t = self.twin
        now = t.now
        cells = {}
        for n, v in t.site.things["cell"].items():
            f = t.followers.get(n)
            o = f.offset(now) if f is not None and now is not None and len(f) else (None, None)
            cells[n] = dict(v, offset=o[0], offset_sd=o[1], measurements=len(f) if f is not None else 0,
                            silent=n in t._silent)
        phones = [[n, r.position[0], r.position[1], *((r.velocity or (0, 0))[:2]),
                   r.serving or max(r.levels, key=r.levels.get, default=None), max(r.levels.values(), default=None),
                   round(now - r.time, 2)] for n, r in t.last_reports.items() if r.position and now is not None]
        things = [[n, v["kind"], *v["position"], v["heading"], *v["velocity"][:2], v["size"], n in t._tracked]
                  for n, v in t.site.things["object"].items()]
        a = t.accuracy(400)
        if a["n"]:
            a["expected_db"] = float(np.sqrt(np.mean([e[3] ** 2 for e in list(t.errors)[-400:]])))
        s = dict(now=now, wall=self._wall_clock(), running=self.running, live=self.live, speed=self.speed, edits=self.edits,
                 cells=cells, phones=phones, objects=things, accuracy=a, events=len(t.events), revised=t.revised, stats=dict(t.stats),
                 error=self.error, watching=not t.correct, feed=self._feed())
        if self.net is not None:
            s["practice"] = {n: {k: v[k] for k in ("on", "power_dbm", "azimuth_deg", "downtilt_deg")}
                             for n, v in self.net.site.things["cell"].items()}
        return _plain(s)

    def _feed(self) -> dict | None:
        """Where the reports come from, for the page."""
        if not self.live:
            return None
        f = self.twin.feeds[0]
        f = getattr(f, "feed", f)                           # behind a recorder
        if f is self.net:
            return dict(kind="practice")
        if isinstance(f, Inbox):
            return dict(kind="program" if f.port is None else "port", port=f.port, taken=f.received, unread=f.dropped)
        return dict(kind="recording" if isinstance(f, Replay) else "program", over=bool(getattr(f, "done", False)))

    def state(self, events: int = 0, revised: int = 0, since: float | None = None) -> dict:
        """The twin now, with everything it noticed after the first ``events``
        events (all of them when one was made more precise since ``revised``),
        and in ``ways`` where phones and vehicles were after the time ``since``.
        ``reach``: the speed that this computer could do without a pause, and ``hurry``:
        ask again soon, as the twin only goes on when asked and needs most of the time."""
        self._asked = _time.perf_counter()
        if not self.threaded and self.running:
            going = self._advance()
            if not going:
                self.running = False
                self._snapshot = self._look_around()
        s, t = self._snapshot, self.twin
        if s["revised"] != revised:
            events = 0
        new = [dict(i=i, time=e.time, kind=e.kind, cell=e.cell, text=e.text, since=e.since, old=e.old, new=e.new,
                    change=e.change, corrected=e.corrected) for i, e in enumerate(t.events[:s["events"]]) if i >= events]
        ways = {}
        for w in [w for at, w in list(self._ways) if at > since] if since is not None and s["now"] is not None else ():
            for k, places in w.items():
                for p in places:
                    if since < p[0] <= s["now"] + 1e-3:
                        ways.setdefault(k, []).append(p)
        return dict(s, new_events=new, ways=ways, progress=self.progress, hurry=not self.threaded and self._busy(),
                    reach=self._work[1] / self._work[0] if self._work[0] else None)

    # ------------------------------------------------------------------ questions
    def _spacing(self, points: int):
        (x0, x1), (y0, y1) = self.twin.area()
        for d in _SPACINGS:
            if (x1 - x0) * (y1 - y0) / d ** 2 <= points:
                return float(d)
        return float(_SPACINGS[-1])

    def map(self, points: int = 2500, live: bool = True, cell: str | None = None, spacing: float | None = None) -> dict:
        """The map in the street with at most ``points`` points, worked out part
        by part, so that the twin and its editor stay awake. ``old`` is true
        when somebody changed the site meanwhile: ask again."""
        for m in self._map(points, live, cell, spacing):
            pass
        return m

    def _map(self, points: int = 2500, live: bool = True, cell: str | None = None, spacing: float | None = None):
        """The parts of :meth:`map`: ``None`` after each, and the map at the end."""
        with self._turn():
            edits, t = self.edits, self.twin
            if not t.site.things["cell"]:
                yield dict(empty=True, edits=edits)
                return
            d = float(spacing) if spacing else self._spacing(max(16, min(int(points), 40_000)))
            P, (ny, nx), x, y = t._grid(None, d)
        parts, size, group = [], 400 if self.threaded else 100, f"map {d:g}"
        try:
            for a in range(0, len(P), size):
                self.progress = a / len(P)
                with self._turn():
                    if self.edits == edits and self.twin is t:
                        parts.append(t.predict(P[a:a + size], live, group=f"{group} {a}"))
                    else:
                        parts = None
                if parts is None:
                    break
                yield None
        finally:
            self.progress = None
        if parts is None:
            yield dict(old=True, edits=self.edits)
            return
        names = parts[0].cells
        level, sd = np.concatenate([p.level for p in parts], 1), np.concatenate([p.sd for p in parts], 1)
        serving, indoor = np.concatenate([p.serving for p in parts]), np.concatenate([p.indoor for p in parts])
        whole = parts[0].__class__(names, P, level, sd, np.concatenate([p.los for p in parts], 1), serving,
                                   np.concatenate([p.sinr_db for p in parts]), np.concatenate([p.rate_bps for p in parts]),
                                   indoor, (ny, nx))
        yield dict(self._grid_values(whole, x[0], y[0], d, cell), edits=edits, time=t.now, summary=whole.summary())

    @staticmethod
    def _grid_values(p, x0, y0, spacing, cell=None) -> dict:
        i = p.cells.index(cell) if cell in p.cells else None
        best = np.where(p.serving >= 0, p.serving, 0)
        level = p.best_level if i is None else np.where(p.indoor, np.nan, p.level[i])
        sd = p.sd[best, np.arange(len(best))] if i is None else p.sd[i]
        return dict(nx=p.shape[1], ny=p.shape[0], x0=float(x0), y0=float(y0), spacing=float(spacing), cells=p.cells, cell=cell,
                    level=_b64(np.where(np.isfinite(level), level, np.nan)), sinr=_b64(np.where(np.isfinite(p.sinr_db), p.sinr_db, np.nan)),
                    rate=_b64(p.rate_bps / 1e6), sd=_b64(np.where(p.indoor, np.nan, sd)), serving=_b64(p.serving, "<i2"))

    def look(self, point: list | None = None, cell: str | None = None, live: bool = True, phone: str | None = None) -> dict:
        """What a phone at ``point`` would get, and by which ways
        (:meth:`LiveTwin.look`). With ``phone``, the place of its last report,
        and next to every level the one that it measured there."""
        with self._turn():
            seen = self.twin.last_reports.get(phone) if phone else None
            if seen is not None and seen.position is not None:
                point = seen.position
            if point is None:
                raise ValueError(f"{phone} has not reported a position" if phone else "which place?")
            r = self.twin.look(point, cell, live)
        p, heard = r["prediction"], seen.levels if seen is not None else {}
        rows = [dict(cell=c, level=p.level[i, 0], model=r["model"][i], sd=p.sd[i, 0], los=p.los[i, 0], measured=heard.get(c))
                for i, c in enumerate(p.cells)]
        rows.sort(key=lambda q: -q["level"] if np.isfinite(q["level"]) else 1e9)
        return dict(point=p.points[0], indoor=p.indoor[0], cell=r["cell"], levels=rows, sinr=p.sinr_db[0],
                    rate=p.rate_bps[0] / 1e6, paths=r["paths"])

    def what_if(self, ops: list, points: int = 1200) -> dict:
        """What would ``ops`` change? The figures before and after, and both maps."""
        with self._turn():
            if not self.twin.site.things["cell"] and not any(o.get("what") == "cell" for o in ops):
                raise ValueError("there is no cell yet")
            d = self._spacing(max(16, min(int(points), 10_000)))
            _, _, x, y = self.twin._grid(None, d)
            w = self.twin.what_if(*ops, spacing=d)
        return dict(table=w.table(), gain=_b64(w.gain_db), after=self._grid_values(w.after, x[0], y[0], d),
                    before=self._grid_values(w.before, x[0], y[0], d))

    def simulate(self, seconds: float = 0.1) -> dict:
        """Serve the phones that are there now with the schedulers of Propagon
        System, everybody downloading as much as possible."""
        with self._turn():
            r = [(n, x.position[:2]) for n, x in self.twin.last_reports.items() if x.position]
            if not r:
                raise ValueError("there is no phone yet")
            slots = int(min(max(float(seconds), 0.02), 2.0) / 0.5e-3)
            s = self.twin.simulate([p for _, p in r], n_slots=slots)
        u = s.throughput_bps() / 1e6
        return dict(users=[dict(name=n, mbps=v) for (n, _), v in zip(r, u)], median=float(np.median(u)),
                    p5=float(np.percentile(u, 5)), total=float(u.sum()), seconds=slots * 0.5e-3)

    # ------------------------------------------------------------------ feeds
    def reports(self, lines) -> dict:
        """Reports and tracks from outside (JSON objects, or text with one per line)."""
        box = next((f for f in self.twin.feeds if hasattr(f, "put")), None)
        if box is None:
            raise ValueError("this twin does not take reports; start it with an Inbox")
        items = [x for x in lines.splitlines() if x.strip()] if isinstance(lines, str) else list(lines)
        return dict(taken=box.put(*items), of=len(items))

    def _hang_up(self):
        for f in self.twin.feeds:
            if hasattr(f, "close"):
                f.close()

    def _follow(self, make) -> dict:
        """Follow the network that ``make(site, tracer)`` returns (``None``: nobody any
        more). What was learned from an earlier one is forgotten."""
        self.run(False)
        self._hang_up()
        with self._turn():
            t = self.twin
            t.feeds, self.net = [], None
            t.tracer.ask(None)
            for n in list(t._tracked):
                if n in t.site.things["object"]:
                    t.site.apply(dict(op="remove", what="object", id=n), undoable=False)
            self._snapshot = self._look_around()
            feed = make(t.site, t.tracer)
            feeds = [] if feed is None else [feed if self.record is None else Recorder(feed, self.record)]
            self.twin = LiveTwin(t.site, feeds, t.follow, t.correct, t.phone_height, t.phone_sd_db, t.load,
                                 t.noise_figure_db, t.track_time, t.phone_time, t.diffuse_db, **t._tracer_kw)
            self.twin.tracer = t.tracer                     # the same scene, and what is known of it
            self._last, self._asked = None, _time.perf_counter()
            self._ways.clear()
        return self.run(bool(feeds))

    def _needs_a_cell(self):
        if not self.twin.site.things["cell"]:
            raise ValueError("place a cell first")

    def connect(self, recording: str | None = None, port: int | None = None) -> dict:
        """Follow a real network: the text of a ``recording`` with one JSON object
        per line, or what arrives on a UDP ``port`` of this computer (0: any
        free one). Without either, the twin follows nobody any more."""
        if recording is None and port is None:
            return self._follow(lambda site, tracer: None)
        self._needs_a_cell()
        if recording is not None:
            items = _read_lines(recording.splitlines(), "the recording")
            if not items:
                raise ValueError("this recording is empty")
            return self._follow(lambda site, tracer: Replay(items))
        box, port = Inbox(), int(port)
        if not 0 <= port <= 65535:
            raise ValueError("a port is a number from 1 to 65535")

        def listen(site, tracer):
            try:
                box.listen(port)
            except OSError as e:
                raise ValueError(f"port {port} cannot be used: {e.strerror or e}") from e
            return box
        return self._follow(listen)

    def practice(self, phones: int = 20, vehicles: int = 6, seed: int = 0) -> dict:
        """Follow a stand-in network (:class:`~propagon.twin.PracticeNetwork`) in a copy of this site."""
        from .practice import PracticeNetwork
        self._needs_a_cell()

        def network(site, tracer):
            self.net = PracticeNetwork(site, int(min(max(phones, 1), 500)), int(min(max(vehicles, 0), 200)), seed=int(seed),
                                       max_depth=self.twin._tracer_kw["max_depth"])
            self.net.tracer.take_over(tracer)
            tracer.ask(self.net.tracer)                     # the phones are at the same places in both
            return self.net
        return self._follow(network)

    def practice_change(self, cell: str, value: dict) -> dict:
        """Change a cell of the stand-in network behind the twin's back."""
        if self.net is None:
            raise ValueError("there is no practice network")
        with self._turn():
            self.net.change(cell, **value)
            self._snapshot = self._look_around()
        return self._snapshot["practice"]

    # ------------------------------------------------------------------ the server
    def serve(self, port: int = 0, browser: bool = True, block: bool = True) -> str:
        """Open the studio in the browser. The server listens on this computer
        only (127.0.0.1, any free ``port``) and answers nobody without the
        secret in its address, which this returns (or prints, with ``block``,
        and then runs until Ctrl+C)."""
        srv = ThreadingHTTPServer(("127.0.0.1", int(port)), _Handler)
        srv.daemon_threads = True
        srv.studio, srv.token = self, secrets.token_urlsafe(18)
        self._server = srv
        url = f"http://127.0.0.1:{srv.server_address[1]}/?t={srv.token}"
        if self.live and not self.running:
            self.run(True)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        if browser:
            import webbrowser
            webbrowser.open(url)
        if block:
            print(f"Propagon studio: {url}\nCtrl+C ends it.", flush=True)
            try:
                while self._server is srv:
                    _time.sleep(0.5)
            except KeyboardInterrupt:
                self.close()
        return url

    def close(self):
        """Stop the clock and the server."""
        self.run(False)
        srv, self._server = self._server, None
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        self._hang_up()


_FILES = {"studio.css": "text/css", "view3d.js": "text/javascript", "studio.js": "text/javascript"}


def page_file(name: str) -> str:
    """A file of the studio's page: ``studio.html``, ``studio.css``, ``view3d.js`` or ``studio.js``."""
    return resources.files("propagon.twin").joinpath("data", name).read_text(encoding="utf-8")


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, kind: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; "
                                                    "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _own_host(self) -> bool:
        """Another name that leads here is an attack (DNS rebinding)."""
        return self.headers.get("Host") == "127.0.0.1:%d" % self.server.server_address[1]

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if not self._own_host():
            return self._send(403, b"{}")
        if path == "/":
            if not secrets.compare_digest(query.encode(), b"t=" + self.server.token.encode()):
                return self._send(403, b"This page needs the address that Propagon printed.", "text/plain")
            return self._send(200, page_file("studio.html").replace("{{token}}", self.server.token).encode(), "text/html")
        name = path.lstrip("/")
        if name not in _FILES:
            return self._send(404, b"{}")
        self._send(200, page_file(name).encode(), _FILES[name])

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            size = -1
        if not 0 <= size <= 200_000_000:
            self.close_connection = True
            return self._send(413, b'{"error": "too large"}')
        body = self.rfile.read(size)
        if not self._own_host() or not secrets.compare_digest((self.headers.get("X-Propagon-Token") or "").encode(),
                                                              self.server.token.encode()):
            return self._send(403, b'{"error": "not allowed"}')
        try:
            args = json.loads(body or b"{}")
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            return self._send(400, b'{"error": "this is not a JSON object"}')
        out = self.server.studio.call(self.path.removeprefix("/api/"), args)
        self._send(200, json.dumps(out, allow_nan=False).encode())


# ------------------------------------------------------------------ command line
def add_parsers(sub):
    """The commands ``propagon edit`` and ``propagon twin``."""
    e = sub.add_parser("edit", help="open the 3D scene editor")
    t = sub.add_parser("twin", help="follow a live network with a digital twin")
    e.add_argument("site", nargs="?", help="a site (.json) or a map: .osm, .geojson, .glb, .obj, .ply, ... (default: an empty site)")
    t.add_argument("site", help="a site (.json), as the editor saves it")
    t.add_argument("--replay", metavar="FILE", help="play recorded reports (one JSON object per line)")
    t.add_argument("--udp", type=int, metavar="PORT", help="take reports on this UDP port (JSON lines)")
    t.add_argument("--listen", default="127.0.0.1", metavar="ADDRESS", help="address for --udp (default: this computer only)")
    t.add_argument("--practice", type=int, metavar="PHONES", help="follow a stand-in network with so many phones")
    t.add_argument("--vehicles", type=int, default=6, help="vehicles of the stand-in network")
    t.add_argument("--speed", type=float, default=1.0, help="how much faster than real time a recording runs")
    t.add_argument("--record", metavar="FILE", help="write down everything that arrives")
    t.add_argument("--watch", action="store_true", help="only report changes of cells, do not take them over")
    for p in (e, t):
        p.add_argument("--port", type=int, default=0, help="port of the page (default: any free one)")
        p.add_argument("--no-browser", action="store_true", help="only print the address")
        p.add_argument("--backend", choices=["numpy", "torch", "cupy"], help="what the ray tracer computes with: "
                       "numpy (default) on the processor, torch or cupy on a GPU")


def run_command(a) -> int:
    """Carry out ``propagon edit`` or ``propagon twin``."""
    try:
        if a.backend:
            set_backend(a.backend)
        _studio(a).serve(a.port, not a.no_browser)
    except (OSError, ValueError, ImportError) as e:         # a wrong name, a broken file, a port that is taken
        print(f"propagon {a.cmd}: {e}", file=sys.stderr)
        return 2
    return 0


def _studio(a) -> Studio:
    if a.cmd == "edit":
        s = Studio(a.site)
    else:
        feeds = [Replay(a.replay)] if a.replay else []
        if not a.replay and a.practice is None:
            feeds.append(Inbox())
            if a.udp is not None:
                print(f"taking reports on UDP port {feeds[0].listen(a.udp, a.listen)}")
        if a.record:
            feeds = [Recorder(f, a.record) for f in feeds]
        s = Studio(LiveTwin(a.site, feeds, correct=not a.watch), speed=a.speed, record=a.record)
        if a.practice is not None:
            s.practice(a.practice, a.vehicles)
    return s
