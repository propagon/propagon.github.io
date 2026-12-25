"""What the network sees, as it happens (6.0): measurement reports of phones
and the tracks of vehicles, from files, network sockets or real 3GPP messages.

* :class:`Report`: the levels one phone measured, where and when;
* :class:`Track`: where a vehicle or another object is, and how it moves;
* :func:`report_from_rrc`: a report from the bytes of an RRC MeasurementReport
  (TS 38.331) with the position that the phone put in it (TS 37.355);
  :func:`report_to_rrc` is the inverse;
* :class:`Replay` plays a recording in real time or faster;
  :class:`Inbox` takes reports from anywhere (its :meth:`~Inbox.listen` opens
  a UDP port); both have ``poll(now)``, which is all that
  :class:`~propagon.twin.LiveTwin` needs;
* :func:`read_reports`, :func:`write_reports`: one JSON object per line.
"""
from __future__ import annotations

import json
import math
import socket
import threading
import time as _time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from importlib import resources
from pathlib import Path

import numpy as np

__all__ = ["Report", "Track", "Replay", "Inbox", "Recorder", "read_reports", "write_reports", "report_from_rrc",
           "report_to_rrc", "parse_item"]


_FAR = 1e7          # m, and m/s: nothing of a site is farther away


def _time_of(t) -> float:
    t = float(t)
    if not abs(t) < 1e12:                                   # also NaN
        raise ValueError("time is a number of seconds")
    return t


@dataclass
class Report:
    """The levels a phone measured: ``levels`` maps a cell name to its RSRP
    (dBm). ``position`` is in metres in the scene's frame (x east, y north, z
    up); two numbers mean "in the street, at phone height". ``serving`` names
    the serving cell, ``velocity`` is in m/s."""
    time: float
    phone: str
    levels: dict
    position: tuple | None = None
    velocity: tuple | None = None
    serving: str | None = None

    def __post_init__(self):
        self.time, self.phone = _time_of(self.time), str(self.phone)
        self.levels = {str(k): float(v) for k, v in self.levels.items() if v is not None and abs(float(v)) <= 1000}
        for k in ("position", "velocity"):
            v = getattr(self, k)
            if v is not None:
                v = tuple(float(x) for x in v)
                if len(v) not in (2, 3) or not all(abs(x) <= _FAR for x in v):
                    raise ValueError(f"{k} has two or three numbers, at most 10,000 km")
                setattr(self, k, v)


@dataclass
class Track:
    """Where an object is at ``time``: a new ``name`` appears in the scene as a
    ``kind`` (``"car"``, ``"van"``, ``"bus"``, ``"truck"``, ``"drone"``),
    ``gone=True`` takes it out. ``heading`` in degrees from east,
    counter-clockwise; without it, that of the velocity."""
    time: float
    name: str
    position: tuple = (0.0, 0.0, 0.0)
    velocity: tuple = (0.0, 0.0, 0.0)
    heading: float | None = None
    kind: str = "car"
    gone: bool = False

    def __post_init__(self):
        self.time, self.name = _time_of(self.time), str(self.name)
        if not isinstance(self.kind, str):
            raise ValueError("kind is a word")
        for k in ("position", "velocity"):
            v = tuple(float(x) for x in getattr(self, k))
            if len(v) not in (2, 3) or not all(abs(x) <= _FAR for x in v):
                raise ValueError(f"{k} has two or three numbers, at most 10,000 km")
            setattr(self, k, v + (0.0,) * (3 - len(v)))
        if self.heading is None:
            v = self.velocity
            self.heading = math.degrees(math.atan2(v[1], v[0])) if math.hypot(v[0], v[1]) > 0.1 else None
        elif not math.isfinite(float(self.heading)):
            raise ValueError("heading is a finite number")


def parse_item(d) -> Report | Track:
    """A :class:`Report` or :class:`Track` from a dict or JSON text (an object
    with ``levels`` is a report)."""
    if isinstance(d, (Report, Track)):
        return d
    if isinstance(d, (str, bytes)):
        d = json.loads(d)
    if not isinstance(d, dict):
        raise ValueError("a report or a track is a JSON object")
    kind = Report if "levels" in d else Track
    known = {k: v for k, v in d.items() if k in kind.__dataclass_fields__}
    known.setdefault("time", _time.time())
    try:
        return kind(**known)
    except TypeError as e:
        raise ValueError(f"not a {kind.__name__.lower()}: {e}") from None


def _plain(x) -> str:
    return json.dumps({k: v for k, v in asdict(x).items() if v is not None and v is not False}, separators=(",", ":"))


def read_reports(path) -> list:
    """The reports and tracks of a file with one JSON object per line, by time."""
    with open(path, encoding="utf-8") as f:
        return _read_lines(f, Path(path).name)


def _read_lines(lines, name: str) -> list:
    out = []
    for i, line in enumerate(lines, 1):
        if line.strip():
            try:
                out.append(parse_item(line))
            except (ValueError, TypeError, AttributeError) as e:
                raise ValueError(f"{name}, line {i}: {e}") from e
    return sorted(out, key=lambda r: r.time)


def write_reports(items, path) -> Path:
    path = Path(path)
    path.write_text("".join(_plain(r) + "\n" for r in items), encoding="utf-8")
    return path


class Replay:
    """A recording as a feed: ``poll(now)`` gives what happened since the last
    call. ``now`` is the twin's clock, which starts with the recording; a twin
    that runs at ten times real time plays it ten times as fast."""

    def __init__(self, items, loop: bool = False):
        self.items = read_reports(items) if isinstance(items, (str, Path)) else sorted(items, key=lambda r: r.time)
        self.loop, self._next = bool(loop), 0

    @property
    def start(self) -> float | None:
        return self.items[0].time if self.items else None

    @property
    def done(self) -> bool:
        return self._next >= len(self.items) and not self.loop

    def poll(self, now: float) -> list:
        out = []
        while self._next < len(self.items) and self.items[self._next].time <= now:
            out.append(self.items[self._next])
            self._next += 1
        if self.loop and self.items and self._next >= len(self.items):
            shift = self.items[-1].time - self.items[0].time + 1e-3
            self.items = [replace(r, time=r.time + shift) for r in self.items]        # the same day again, later
            self._next = 0
        return out


class Recorder:
    """A feed that writes down what another feed brings, one JSON object per
    line at the end of the file, to play it again with :class:`Replay`."""

    def __init__(self, feed, path):
        self.feed, self.path = feed, Path(path)
        self._file = open(self.path, "a", encoding="utf-8")

    def __getattr__(self, name):                            # start, done, put, ...
        return getattr(self.__dict__["feed"], name)

    def poll(self, now=None) -> list:
        items = self.feed.poll(now)
        self._file.writelines(_plain(x) + "\n" for x in items)
        self._file.flush()
        return items

    def close(self):
        self._file.close()
        if hasattr(self.feed, "close"):
            self.feed.close()


class Inbox:
    """A feed for reports that come from outside: :meth:`put` from any thread,
    or :meth:`listen` on a UDP ``port``. ``poll`` empties it. ``dropped`` counts
    what could not be read or did not fit in ``limit``."""

    def __init__(self, limit: int = 100_000):
        self.limit, self.dropped, self.received = int(limit), 0, 0
        self._items, self._lock = [], threading.Lock()
        self._socket = self._thread = self.port = None

    def put(self, *items) -> int:
        """Add reports or tracks (objects, dicts or JSON text); the number taken."""
        ok = []
        for x in items:
            try:
                ok.append(parse_item(x))
            except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
                self.dropped += 1
        with self._lock:
            room = max(0, self.limit - len(self._items))
            self._items += ok[:room]
            self.dropped += len(ok) - len(ok[:room])
            self.received += len(ok[:room])
        return len(ok[:room])

    def poll(self, now: float | None = None) -> list:
        with self._lock:
            out, self._items = self._items, []
        return sorted(out, key=lambda r: r.time)

    def listen(self, port: int = 0, host: str = "127.0.0.1") -> int:
        """Take datagrams with JSON lines on a UDP port (0: any free one);
        returns the port. Only this computer can send unless ``host`` says otherwise."""
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind((host, port))
        except OSError:                                     # another program has it
            s.close()
            raise
        s.settimeout(0.2)
        self._socket, self.port = s, s.getsockname()[1]

        def run():
            while self._socket is s:
                try:
                    data, _ = s.recvfrom(65535)
                except TimeoutError:
                    continue
                except OSError:
                    return
                self.put(*(x for x in data.split(b"\n") if x.strip()))
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return self.port

    def close(self):
        s, self._socket, self.port = self._socket, None, None
        if s is not None:
            self._thread.join()                             # the port is free only when nobody waits at it (0.2 s)
            s.close()


# ------------------------------------------------------------------ 3GPP messages
@lru_cache(1)
def _lpp():
    from ..stack.asn1 import Asn1
    return Asn1(json.loads(resources.files("propagon.twin").joinpath("data/lpp_location.json").read_text("utf-8")))


def _read_location(data: bytes) -> tuple:
    """(latitude, longitude) in degrees from LocationCoordinates of TS 37.355,
    coded as TS 23.032 says."""
    (_, v), = _lpp().decode("LocationCoordinates", data).items()
    fine = next((k[len("degreesLatitude"):] for k in v if k.startswith("degreesLatitude-")), None)
    if fine is not None:
        return v["degreesLatitude" + fine] * 90 / 2 ** 31, v["degreesLongitude" + fine] * 180 / 2 ** 31
    if "degreesLatitude" not in v:
        raise ValueError("this shape of location is not a point")
    sign = -1 if v["latitudeSign"] == "south" else 1
    # the numbers are rounded down: the middle of the range
    return sign * (v["degreesLatitude"] + 0.5) * 90 / 2 ** 23, (v["degreesLongitude"] + 0.5) * 360 / 2 ** 24


def report_from_rrc(message: bytes, cells: dict, time: float, phone: str = "", origin=None, position=None) -> Report:
    """A :class:`Report` from an RRC MeasurementReport.

    ``message``: the bytes on the UL-DCCH (TS 38.331), as a base station or a
    trace has them. ``cells``: the cell name for each physical cell identity.
    The message has no clock and no name of the phone, so ``time`` and
    ``phone`` come from the caller. The position is the one the phone reported
    (``CommonLocationInfo``, when the network asked for it), converted with the
    scene's ``origin`` (latitude, longitude), or ``position``. Levels are the
    middle of the reported 1 dB steps; cells that are not in ``cells`` are left out."""
    from ..scene import enu_from_latlon
    from ..stack.rrc import read_message, rsrp_dbm
    name, v, _ = read_message("UL-DCCH", message)
    if name != "measurementReport":
        raise ValueError(f"this message is a {name}, not a measurementReport")
    m = v["measResults"]
    serving, levels = None, {}
    listed = [s["measResultServingCell"] for s in m["measResultServingMOList"]]
    for i, x in enumerate(listed + m.get("measResultNeighCells", {}).get("measResultListNR", [])):
        cell = cells.get(x.get("physCellId"))
        results = x["measResult"]["cellResults"]
        level = (results.get("resultsSSB-Cell") or results.get("resultsCSI-RS-Cell") or {}).get("rsrp")
        if cell is None or level is None:
            continue
        levels[cell] = rsrp_dbm(level)
        if i == 0:
            serving = cell
    velocity = None
    info = _location_info(m)
    if info and position is None and "locationCoordinate-r16" in info and origin is not None:
        x, y = enu_from_latlon(*_read_location(info["locationCoordinate-r16"]), origin)
        position = (float(x), float(y))
    if info and "velocityEstimate-r16" in info:
        (_, u), = _lpp().decode("Velocity", info["velocityEstimate-r16"]).items()
        a, s = math.radians(u["bearing"]), u["horizontalSpeed"] / 3.6           # clockwise from north, km/h
        velocity = (s * math.sin(a), s * math.cos(a))
    return Report(time, phone, levels, position, velocity, serving)


def _location_info(m: dict) -> dict | None:
    for k, v in m.items():
        if k.startswith("locationInfo"):
            return v.get("commonLocationInfo-r16")
    return None


def report_to_rrc(report: Report, cells: dict, origin=None, identity: int = 1) -> bytes:
    """The RRC MeasurementReport that a phone would send for ``report`` (the
    inverse of :func:`report_from_rrc`). The serving cell is ``report.serving``
    or the strongest one; at most the eight strongest others fit in a report."""
    from ..scene import latlon_from_enu
    from ..stack.rrc import rrc_message, rsrp_index
    pci = {v: k for k, v in cells.items()}
    known = sorted((c for c in report.levels if c in pci), key=lambda c: -report.levels[c])
    if not known:
        raise ValueError("the report has no level of a cell in cells")
    first = report.serving if report.serving in known else known[0]

    def result(c):
        return {"physCellId": pci[c], "measResult": {"cellResults": {"resultsSSB-Cell": {
            "rsrp": rsrp_index(report.levels[c])}}}}
    m = {"measId": identity, "measResultServingMOList": [{"servCellId": 0, "measResultServingCell": result(first)}]}
    near = [result(c) for c in known if c != first][:8]
    if near:
        m["measResultNeighCells"] = {"measResultListNR": near}
    info = {}
    if report.position is not None and origin is not None:
        lat, lon = (float(np.ravel(x)[0]) for x in latlon_from_enu(report.position[0], report.position[1], origin))
        info["locationCoordinate-r16"] = _lpp().encode("LocationCoordinates", {"ellipsoidPoint": {
            "latitudeSign": "south" if lat < 0 else "north", "degreesLatitude": min(int(abs(lat) * 2 ** 23 / 90), 2 ** 23 - 1),
            "degreesLongitude": min(math.floor(lon * 2 ** 24 / 360), 2 ** 23 - 1)}})
    if report.velocity is not None:
        vx, vy = report.velocity[:2]
        info["velocityEstimate-r16"] = _lpp().encode("Velocity", {"horizontalVelocity": {
            "bearing": int(round(math.degrees(math.atan2(vx, vy)))) % 360,
            "horizontalSpeed": min(int(round(math.hypot(vx, vy) * 3.6)), 2047)}})
    if info:
        m["locationInfo-r16"] = {"commonLocationInfo-r16": info}
    return rrc_message("UL-DCCH", "measurementReport", {"measResults": m})
