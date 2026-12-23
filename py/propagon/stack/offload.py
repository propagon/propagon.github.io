"""Tasks that a phone shares with a server: it sends a picture and gets back
what is in it, or it computes the first layers of a neural network itself and
sends what comes out of them (TR 22.874 Clause 5.1)."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .apps import App, TlsSession, _Stream
from .compute import Processor
from .payloads import rtp_packet
from .tables import edge_tables

__all__ = ["Offload", "Split", "network_splits"]


@dataclass(frozen=True)
class Split:
    """One way to share a task: the phone does ``device`` operations and sends
    ``size`` bytes, and the server does ``server`` operations. With ``size``
    0 the phone does everything."""
    name: str
    device: float
    size: float
    server: float


def _layers(name: str) -> dict:
    """Multiply-accumulate operations of the parts of a neural network, by the
    layer at their end: size of the filters x inputs x filters x size of the
    output."""
    if name == "VGG-16":                                              # configuration D in Table 1 of arXiv 1409.1556
        parts, side, k = {}, 224, 3
        for i, (n, filters) in enumerate(((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))):
            parts[f"pool{i + 1}"] = side**2 * 9 * filters * (k + (n - 1) * filters)
            side, k = side // 2, filters
        parts["end"] = 7 * 7 * 512 * 4096 + 4096 * 4096 + 4096 * 1000
        return parts
    # Krizhevsky, Sutskever and Hinton (2012): layers 2, 4 and 5 see half of the layer before
    return {"pool1": 55**2 * 11**2 * 3 * 96, "pool2": 27**2 * 5**2 * 48 * 256,
            "pool5": 13**2 * 3**2 * (256 * 384 + 192 * 384 + 192 * 256),
            "end": 6 * 6 * 256 * 4096 + 4096 * 4096 + 4096 * 1000}


def network_splits(name: str = "AlexNet") -> list:
    """The ways to share the recognition of one picture by a neural network,
    ``"AlexNet"`` or ``"VGG-16"``, between a phone and a server, as list of
    :class:`Split`: the ``"server"`` does everything, the phone goes up to
    layer ``"pool1"``, ``"pool2"`` ..., or the ``"phone"`` does everything.

    The bytes that go up are those of TR 22.874 Tables 5.1.1-1 and 5.1.1-2.
    The operations are multiply-accumulate operations (MAC), counted from the
    sizes of the layers: 0.72 billion for AlexNet and 15.5 billion for
    VGG-16, as in Clause 5.1.1."""
    tables = edge_tables()["splits"]
    if name not in tables:
        raise ValueError(f"the tables have {' and '.join(tables)}")
    parts = _layers(name)
    total, out = float(sum(parts.values())), []
    for where, mbyte, _ in tables[name]:
        if where.startswith("Cloud"):
            out.append(Split("server", 0.0, 1e6 * mbyte, total))
        elif where.startswith("Device"):
            out.append(Split("phone", total, 0.0, 0.0))
        else:
            layer = where.split()[1]
            done = float(sum(v for k, v in parts.items() if k != "end" and k <= layer))
            out.append(Split(layer, done, 1e6 * mbyte, total - done))
    return out


@dataclass(kw_only=True)
class Offload(App):
    """The phone makes a task every ``period`` seconds, such as a picture in
    which something has to be found, and shares it with a server.

    A task has ``size`` bytes and needs ``work`` operations, and its
    ``result`` has as many bytes; it is worth something only within
    ``deadline`` (s). ``splits``: the ways to do it, a list of :class:`Split`,
    by default ``"server"`` (all bytes go up) and ``"phone"``. ``use``: the
    name of one of them, or ``"auto"``. ``device``: the :class:`Processor` of
    the phone; ``computer``: that of the server, unless an
    :class:`EdgeNetwork` has computers at its sites.

    ``transport``: ``"tls"`` for one connection that stays open, ``"udp"``
    for a burst of packets with ``payload`` bytes each, where a task is lost
    with one of them (and given up after 1 s); ``random``: tasks come at
    random times, ``period`` seconds apart on average; ``count``: how many;
    ``window``: a new one is skipped when so many are under way.

    With ``"auto"`` the phone takes the way with the shortest expected time
    (Propagon's own rule). It knows how much its own processor has to do, and
    learns the rest from the last answers, in which the server tells when the
    first and the last byte came and how long the task waited and took. While
    it knows nothing, and after ``again`` seconds without news, one task goes
    the way with the fewest bytes, as a trial. Small transfers look slower
    than larger ones, and TCP gets faster with every task: a way with at least
    twice as many bytes, if it is expected to take at most four times as long
    as the best one, gets up to three tasks in a row, until one of them takes
    twice as long as the best way.

    ``rows``: one dictionary per task with the way (``split``, None if it was
    skipped) and the times (s) when it was ``made``, ``sent``, had
    ``arrived`` with the last byte, was ``started`` and ``computed`` at the
    server and ``done``, with the result at the phone; NaN where that did not
    happen."""
    size: float = 100e3
    work: float = 1e9
    result: int = 200
    period: float = 0.1
    deadline: float = 0.1
    splits: list | None = None
    use: str = "server"
    device: Processor = field(default_factory=lambda: Processor(1e10))
    computer: Processor | None = None
    transport: str = "tls"
    payload: int = 1200
    random: bool = False
    count: float = math.inf
    window: float = math.inf
    again: float = 2.0
    kind = "offload"

    def begin(self):
        ways = self.splits or [Split("server", 0.0, self.size, self.work), Split("phone", self.work, 0.0, 0.0)]
        self._ways = {s.name: s for s in ways}
        if self.use != "auto" and self.use not in self._ways:
            raise ValueError(f"use is 'auto' or one of {', '.join(self._ways)}")
        if self.transport not in ("tls", "udp"):
            raise ValueError("transport is 'tls' or 'udp'")
        self._rng = np.random.default_rng([self.seed, self.user, 0x0FF])
        self._chip = self.gateway.computer(self.device)
        self.rows, self._going = [], set()                            # numbers of the tasks under way
        self._link, self._held = None, []                             # the way to the server, tasks that wait for it
        self._base = self._heard = self._tried = None
        self._span = self._bytes = self._wait = self._pace = 0.0
        self._most, self._trial = 0.0, None                           # bytes of the largest trial; [way, tasks, delay]
        if self.use == "auto" or self._ways[self.use].size:
            self.look_up(self._found)
        self._task()

    # -- the way to the server ------------------------------------------------------
    def _found(self):
        """The address of the server is known."""
        if self.transport == "udp":
            self._ready(_Burst(self))
        else:
            s = TlsSession(self, lambda: self._ready(s))

    def _ready(self, link):
        self._link, held, self._held = link, self._held, []
        self._heard = self._tried = None                              # nothing is known about this server
        for row, s in held:
            self._send(row, s)

    def nearer(self):
        """New tasks go to the new server as soon as there is a connection."""
        if self._link is not None:
            self.look_up(self._found)

    # -- one task ---------------------------------------------------------------------
    def _task(self):
        if len(self.rows) >= self.count:
            return
        row = dict(number=len(self.rows), split=None, made=self.now, **dict.fromkeys(
            ("sent", "first", "arrived", "started", "computed", "done"), math.nan))
        self.rows.append(row)
        if len(self._going) < self.window:
            self._going.add(row["number"])
            s = self._choose()
            row["split"] = s.name
            if s.device:
                self._chip.submit(s.device, lambda: self._send(row, s))
            else:
                self._send(row, s)
        self.later(self._rng.exponential(self.period) if self.random else self.period, self._task)

    def _send(self, row, s: Split):
        if not s.size:
            self._going.discard(row["number"])
            row["done"] = self.now
        elif self._link is None:
            self._held.append((row, s))
        else:
            link, row["sent"] = self._link, self.now
            link.send("UL", s.size, lambda: self._arrived(row, s, link), lambda: row.update(first=self.now))
            if self.transport == "udp":
                self.later(1.0, lambda: self._going.discard(row["number"]))

    def _arrived(self, row, s, link):
        row["arrived"] = self.now
        row["started"] = self.compute(s.server, lambda: self._computed(row, s, link), link.host)[1]

    def _computed(self, row, s, link):
        row["computed"] = self.now
        link.send("DL", self.result, lambda: self._back(row, s, link))

    def _back(self, row, s, link):
        self._going.discard(row["number"])
        row["done"] = now = self.now
        if link is not self._link:
            return                                                    # from a server that is no longer in use
        span, there = row["arrived"] - row["first"], row["computed"] - row["arrived"]
        base, wait = now - row["sent"] - there - span, row["started"] - row["arrived"]
        old = 0.7 if self._heard is not None else 0.0                 # weight of what was known before
        self._base = old * (self._base or 0.0) + (1 - old) * base
        self._wait = old * self._wait + (1 - old) * wait
        self._span, self._bytes = old * self._span + span, old * self._bytes + s.size
        if s.server:
            self._pace = (row["computed"] - row["started"]) / s.server
        self._heard, self._most = now, max(self._most, s.size)
        if self._trial and self._trial[0] is s:
            self._trial[2] = now - row["made"]

    # -- which way ------------------------------------------------------------------------
    def expected(self, s: Split) -> float:
        """Time that the phone expects a task to take now (s)."""
        t = self._chip.waiting + self.device.time(s.device) if s.device else 0.0
        if s.size:
            t += self._base + self._span / self._bytes * s.size + self._wait + self._pace * s.server
        return t

    def _choose(self) -> Split:
        if self.use != "auto":
            return self._ways[self.use]
        far = [s for s in self._ways.values() if s.size]
        near = [s for s in self._ways.values() if not s.size]
        least = min(far, key=lambda s: s.size) if far else None
        if far and self._link is not None and (self._tried is None or self.now - max(
                self._tried, self._heard or 0.0) > self.again):
            self._tried, self._most, self._trial = self.now, 0.0, None
            return least
        if self._heard is None or self._link is None or not self._most:
            return near[0] if near else least
        best = min(self._ways.values(), key=self.expected)
        limit, trial = self.expected(best), self._trial
        if trial and trial[1] < 3 and trial[2] is not None and trial[2] < 2 * limit:
            trial[1:] = trial[1] + 1, None
            return trial[0]
        larger = [s for s in far if s.size >= 2 * self._most and self.expected(s) < 4 * limit]
        if larger:
            best = min(larger, key=self.expected)
            self._most, self._trial = best.size, [best, 1, None]
        return best

    # -- results ------------------------------------------------------------------------------
    def finish(self, t_end):
        self.ended = t_end

    def _times(self, t0: float, t1: float) -> dict:
        """The rows between ``t0`` and ``t1`` as arrays, without those that
        may still have come in time after the end."""
        late = self.ended - (self.deadline if self.deadline < math.inf else 1.0)
        rows = [r for r in self.rows if t0 <= r["made"] < t1 and (r["made"] <= late or r["done"] == r["done"])]
        return {k: np.array([r[k] for r in rows], None if k == "split" else float)
                for k in ("split", "made", "sent", "arrived", "started", "computed", "done")}

    def delays(self, t0: float = 0.0, t1: float = math.inf) -> np.ndarray:
        """Time from the start of every task until the phone had the result
        (s), NaN if it never had it, for the tasks made between ``t0`` and
        ``t1``."""
        r = self._times(t0, t1)
        return r["done"] - r["made"]

    def quality(self, t0: float = 0.0, t1: float = math.inf) -> dict:
        """The tasks made between ``t0`` and ``t1``: how many (``tasks``), the
        share ``in_time``, ``mean``, ``median`` and ``p95`` of the delay (s),
        and the ``use`` of every way (shares)."""
        r = self._times(t0, t1)
        d = r["done"] - r["made"]
        ok = np.isfinite(d)
        names = [s for s in r["split"] if s is not None]
        out = dict(tasks=len(d), in_time=float(np.mean(ok & (np.nan_to_num(d, nan=np.inf) <= self.deadline)))
                   if len(d) else math.nan)
        for k, f in (("mean", np.mean), ("median", np.median), ("p95", lambda x: np.percentile(x, 95))):
            out[k] = float(f(d[ok])) if ok.any() else math.nan
        return out | dict(use={s: names.count(s) / len(names) for s in self._ways if s in names})

    def parts(self, t0: float = 0.0, t1: float = math.inf) -> dict:
        """Where the time goes on average (s), for the tasks that a server had
        a part in: at the ``phone``, on the way ``up``, waiting in the
        ``queue``, at the ``server`` and on the way ``down``."""
        r = self._times(t0, t1)
        ok = np.isfinite(r["done"]) & np.isfinite(r["sent"])
        steps = ("made", "sent", "arrived", "started", "computed", "done")
        return {k: float(np.mean((r[b] - r[a])[ok])) if ok.any() else math.nan
                for k, a, b in zip(("phone", "up", "queue", "server", "down"), steps, steps[1:])}

    def summary(self):
        return self.quality()


class _Burst:
    """A task or its result as a burst of RTP packets; with the methods of a
    :class:`TlsSession` that :class:`Offload` needs."""
    port = 5008

    def __init__(self, app: Offload):
        self.app, self.host = app, app.server
        self._streams = {"UL": _Stream(), "DL": _Stream()}
        self._bursts = {"UL": deque(), "DL": deque()}
        self._source = app.phone.port()                               # tells this burst from those to another server
        app.phone.udp[self._source] = lambda a, p, data: self._got("DL", data)
        ways = app.server.udp.setdefault(self.port, _Doors())
        ways[self._source] = lambda data: self._got("UL", data)

    def send(self, way: str, size: float, done, first=None):
        app, st = self.app, self._streams[way]
        n = max(-(-int(size) // app.payload), 1)
        burst = [n, done, first]
        left = int(size)
        for _ in range(n):
            part, left = min(left, app.payload), left - app.payload
            data = rtp_packet(part, len(st.sent), int(90000 * app.now), 0x3000 + (way == "UL"), marker=left <= 0)
            st.sent.append(app.now)
            st.got.append(math.nan)
            st.what.append(burst)
            if way == "UL":
                app.phone.send_udp(self._source, self.host.address, self.port, data)
            else:
                self.host.send_udp(self.port, app.phone.address, self._source, data)

    def _got(self, way: str, data: bytes):
        st = self._streams[way]
        burst = st.what[st.arrived(data, self.app.now)]
        if burst[2] is not None:
            burst[2]()
            burst[2] = None
        burst[0] -= 1
        if burst[0] == 0:
            burst[1]()


class _Doors(dict):
    """Bursts that share a port of a server, by the port of the phone."""

    def __call__(self, address: int, port: int, data: bytes):
        self[port](data)
