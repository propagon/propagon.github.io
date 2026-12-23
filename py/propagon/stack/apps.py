"""Applications on the phones, packet by packet.

An :class:`App` belongs to a user of a simulation and talks to a server of
its own. Give a list of them to :class:`ProtocolBench`,
:class:`StackSimulation` or :class:`DriveTest`; everything they send are real
IP packets that cross the protocol stack, the radio, the core network and the
Internet (:class:`propagon.stack.Internet`), and TCP reacts to what happens
to them.

* :class:`Download`, :class:`Upload`: one file over TCP;
* :class:`WebPage`: name lookup, TCP and TLS handshakes, a page and what is
  embedded in it, over HTTP/2 or HTTP/1.1;
* :class:`Video`: streaming with an adaptive bit rate;
* :class:`Call`: a telephone call with a jitter buffer;
* :class:`Game`: a game that runs in the cloud;
* :class:`Ping`: echo requests.

The simulation runs copies of the apps. They hold the results:
``result.apps["web"].load_time``.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .internet import RESOLVER, Internet
from .payloads import dns_query, dns_read, rtp_packet, tls_client_hello, tls_records, tls_server_hello
from .quality import CODECS, JitterBuffer, burst_ratio, call_quality, gaming_quality, web_quality
from .tcp import TcpConfig

__all__ = ["App", "Call", "Download", "Game", "Ping", "TlsSession", "Upload", "Video", "WebPage", "web_page"]


@dataclass(kw_only=True)
class App:
    """An application on the phone of ``user`` that starts at ``start`` (s).

    ``name``: for the results, by default the kind of the app; ``qos``: 5QI,
    :class:`FiveQI` or :class:`BearerConfig` of its packets in both
    directions; apps with the same value share a bearer. ``internet``: the
    way to its server, by default that of the simulation; ``tcp``:
    :class:`TcpConfig` of its connections, at both ends; ``seed``: of its
    random numbers. ``peer``: another device that takes the place of the
    server, over a direct link (:class:`propagon.stack.Sidelink` only).

    To write another one, make a subclass with a method ``begin``. It is
    called at ``start`` and finds the time and a timer in ``clock``, and the
    :class:`Host` objects ``phone`` and ``server``; ``finish(t_end)`` is
    called at the end, and ``nearer()`` when the network offers a better
    server. ``counts`` has the packets that were sent, that arrived and that
    were dropped, by direction, ``sessions`` the :class:`TlsSession` objects
    by the port of the phone, and ``changes`` the :class:`ServerChange`
    objects of an :class:`EdgeNetwork`."""
    user: int = 0
    start: float = 0.0
    name: str | None = None
    qos: object = 9
    internet: Internet | None = None
    tcp: TcpConfig | None = None
    seed: int = 0
    peer: int | None = None
    kind = "app"
    computer = None                                                   # the Processor of its server

    def begin(self):
        """The user starts the app."""
        raise NotImplementedError

    def finish(self, t_end: float):
        """The simulation has ended."""

    def nearer(self):
        """The network has told the phone that there is a better server now.
        The app looks it up and takes it for everything that is new;
        connections that are open stay with the old one."""
        self.look_up(lambda: None)

    def summary(self) -> dict:
        """The main results."""
        return {}

    def loss(self, d: str) -> float:
        """Share of the packets of direction ``d`` that the radio network has
        dropped."""
        c = self.counts[d]
        return c["dropped"] / c["sent"] if c["sent"] else 0.0

    # -- tools for the apps ------------------------------------------------
    @property
    def now(self) -> float:
        return self.clock.now

    def later(self, delay: float, action):
        """Call ``action`` after ``delay`` seconds."""
        self.clock.at(self.now + delay, action)

    def look_up(self, then):
        """Ask the name server of the operator for the address of the server,
        again every 2 s without an answer (RFC 1035 Section 4.2.1), then
        call ``then``."""
        port, open_ = self.phone.port(), [True]

        def answer(_, __, data):
            if open_:
                open_.clear()
                self.server = self.hosts[dns_read(data)[2]]
                then()

        def ask():
            if open_:
                self.phone.send_udp(port, RESOLVER, 53, dns_query(port, self.host))
                self.later(2.0, ask)
        self.phone.udp[port] = answer
        ask()

    def compute(self, work: float, done, host=None) -> tuple:
        """The server, or another ``host`` of the app, works on ``work``
        operations and then calls ``done``. Returns when the task came, when
        its turn begins and when it ends (s)."""
        return self.gateway.paths[self.name].submit(host or self.server, work, done)


class TlsSession:
    """A TCP connection with TLS 1.3 between the phone and the server of an
    ``app``; ``ready`` is called at the phone when the first request can be
    sent, two round trips after the start. ``certificate``: bytes that the
    server sends to prove who it is (depends on the site, typically 2 to
    5 kbytes). ``times``: when it was ``asked`` for, and when it was
    ``open`` (TCP) and ``secure`` (TLS); ``host``: the server's
    :class:`Host`."""

    def __init__(self, app: App, ready, certificate: int = 3000):
        self.app, self.ready, self.certificate, self.host = app, ready, certificate, app.server
        self.times = dict(asked=app.now)
        self._marks = {"UL": deque(), "DL": deque()}                  # (position in the stream, action)
        self._got, self._sent = {"UL": 0, "DL": 0}, {"UL": 0, "DL": 0}
        self.server = None
        self.phone = app.phone.connect(app.server.address, 443, app.tcp, on_open=self._opened,
                                       on_data=lambda b: self._arrived("DL", len(b)))
        app.sessions[self.phone.local[1]] = self
        app.server.listen(443, lambda end: app.sessions[end.remote[1]]._accept(end), app.tcp)

    def _accept(self, end):
        self.server, end.on_data = end, lambda b: self._arrived("UL", len(b))

    def _opened(self):
        self.times["open"] = self.app.now
        self._write("UL", [tls_client_hello(self.app.host)], self._answer)

    def _answer(self):
        self._write("DL", [tls_server_hello(), *tls_records(self.certificate)], self._secured)

    def _secured(self):
        self.times["secure"] = self.app.now
        self._write("UL", [b"\x14\3\3\0\1\1", *tls_records(36)])      # change cipher spec, Finished with SHA-256
        self.ready()

    def _write(self, way: str, parts, done=None, first=None):
        start = self._sent[way]
        self._sent[way] += sum(p if isinstance(p, int) else len(p) for p in parts)
        if first is not None:
            self._marks[way].append((start + 1, first))
        if done is not None:
            self._marks[way].append((self._sent[way], done))
        (self.phone if way == "UL" else self.server).write(*parts)

    def _arrived(self, way: str, n: int):
        self._got[way] += n
        marks = self._marks[way]
        while marks and marks[0][0] <= self._got[way]:
            marks.popleft()[1]()

    def send(self, way: str, size: int, done=None, first=None):
        """``size`` bytes go to the server (``"UL"``) or to the phone
        (``"DL"``). ``first`` and ``done`` are called there when the first and
        the last byte have arrived."""
        self._write(way, list(tls_records(int(size))), done, first)

    def fetch(self, request: int, response: int, done, first=None, wait: float = 0.0):
        """The phone sends a request; the server thinks for ``wait`` seconds
        and answers."""
        def answer():
            self.send("DL", response, done, first)
        self.send("UL", request, (lambda: self.app.later(wait, answer)) if wait > 0 else answer)


# ------------------------------------------------------------------ files
@dataclass(kw_only=True)
class Download(App):
    """One file from the server over one TCP connection, without TLS.
    ``size``: bytes (default: until the simulation ends); ``until``: the
    sender stops at this time (s) even if there is more, as in a speed test.

    ``finished`` (s), ``arrivals``: (time, bytes) at the receiver, ``sender``
    and ``receiver``: the :class:`TcpEndpoint` objects."""
    size: float = math.inf
    until: float = math.inf
    kind = "download"
    way = "DL"

    def begin(self):
        self.finished, self.arrivals, self.received = None, [], 0
        self.sender = self.receiver = None
        self._size = self.size
        self.server.listen(80, self._accept, self.tcp)
        up = self.way == "UL"
        self.near = self.phone.connect(self.server.address, 80, self.tcp, on_data=None if up else self._data,
                                       on_open=lambda: self.near.write(100) if not up else self._send(self.near))
        self.sender, self.receiver = (self.near, None) if up else (None, self.near)
        if self.until < math.inf:
            self.later(self.until - self.start, self._stop)

    def _accept(self, end):
        if self.way == "UL":
            self.receiver, end.on_data = end, self._data
        else:
            self.sender, end.on_data = end, lambda _: self._send(end)

    def _send(self, end):
        end.on_data = lambda _: None
        if self.now < self.until:
            end.write(int(min(self.size, 1 << 50)))

    def _stop(self):
        if self.finished is None and self.sender is not None:
            self.sender.drop()
            self._size = self.sender.stream.end
            self._look()

    def _data(self, data):
        self.received += len(data)
        self.arrivals.append((self.now, len(data)))
        self._look()

    def _look(self):
        if self.received >= self._size and self.finished is None:
            self.finished = self.now
            self.sender.close()

    def goodput(self, t0: float | None = None, t1: float | None = None) -> float:
        """Mean rate (bit/s) at which the file arrived between ``t0`` and
        ``t1`` (default: from the start to the last byte)."""
        t = np.array([a[0] for a in self.arrivals])
        n = np.array([a[1] for a in self.arrivals])
        t0 = self.start if t0 is None else t0
        t1 = (self.finished or self.ended) if t1 is None else t1
        return float(8 * n[(t > t0) & (t <= t1)].sum() / (t1 - t0)) if len(t) and t1 > t0 else 0.0

    def rate(self, step: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        """Times (s) and the rate (bit/s) in intervals of ``step`` seconds."""
        edges = np.arange(self.start, self.ended + step, step)
        got, _ = np.histogram([a[0] for a in self.arrivals], edges, weights=[a[1] for a in self.arrivals])
        return edges[:-1] + step / 2, 8 * got / step

    def finish(self, t_end):
        self.ended = t_end

    def summary(self):
        s = self.sender
        return dict(goodput_mbps=self.goodput() / 1e6, finished=self.finished,
                    rtt_ms=None if s is None or s.srtt is None else 1e3 * s.srtt,
                    retransmissions=0 if s is None else s.stats["retransmissions"])


@dataclass(kw_only=True)
class Upload(Download):
    """One file to the server; as :class:`Download`."""
    kind = "upload"
    way = "UL"


# -------------------------------------------------------------------- web
def web_page(seed=0) -> tuple[int, list]:
    """Bytes of the main object and of the embedded objects of a web page,
    drawn from the web browsing model of the 3GPP evaluations (R1-070674):
    small pages by today's standard, about 56 kbytes on average."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    def lognormal(mu, sigma, low, high):
        while True:
            x = rng.lognormal(mu, sigma)
            if low <= x <= high:
                return int(round(x))
    main = lognormal(8.37, 1.37, 100, 2e6)
    n = int(round(min(2.0 * (1 - rng.random()) ** (-1 / 1.1), 55.0) - 2.0))
    return main, [lognormal(6.17, 2.36, 50, 2e6) for _ in range(n)]


@dataclass(kw_only=True)
class WebPage(App):
    """A browser that opens ``pages`` web pages of one site, with a
    ``reading`` time (mean, s) in between.

    ``main``: bytes of the page itself, ``objects``: bytes of what is embedded
    in it; without them every page is drawn by :func:`web_page`. ``http``: 2
    (all objects over one connection) or 1 (one after the other on up to six
    connections). ``parsing``: time until the browser knows what is embedded
    (s; the 3GPP model has a mean of 0.13 s); ``request``: bytes of a request;
    ``thinking``: time the server needs for the main object (s);
    ``patience``: the longest waiting time a user expects, for
    :func:`web_quality`.

    ``loads``: loading time of every page (s, NaN when it did not finish),
    from the click to the last byte; ``rows``: what happened to every object,
    as times after the click."""
    main: int | None = None
    objects: list | None = None
    http: int = 2
    pages: int = 1
    reading: float = 30.0
    parsing: float = 0.13
    request: int = 400
    thinking: float = 0.0
    patience: float = 6.0
    kind = "web"

    def begin(self):
        if self.http not in (1, 2):
            raise ValueError("http is 1 or 2")
        self._rng = np.random.default_rng([self.seed, self.user, 0x3EB])
        self.loads, self.rows = [], []
        self._sessions: list = []
        self._free: list = []
        self._queue: deque = deque()
        self._old = False                                             # the connections lead to an old server
        self._click()

    def nearer(self):
        """The next page comes from the new server, over new connections."""
        self._old = True

    def _click(self):
        if self._old:
            self._sessions, self._free, self._old = [], [], False
        main, objects = web_page(self._rng) if self.main is None else (self.main, [])
        self._objects = list(self.objects) if self.objects is not None else objects
        self._t0, self._left = self.now, 1 + len(self._objects)
        self.loads.append(math.nan)
        self._want("page", main)
        if self._sessions:
            self._serve(self._free.pop(0) if self.http == 1 else self._sessions[0])
        else:
            self.look_up(self._found)

    def _want(self, name: str, size: int):
        row = dict(page=len(self.loads), object=name, size=int(size), wanted=self.now - self._t0, found=None, open=None,
                   secure=None, request=None, first=None, done=None)
        self.rows.append(row)
        self._queue.append(row)

    def _found(self):
        self.rows[-1]["found"] = self.now - self._t0
        self._connect()

    def _connect(self):
        s = TlsSession(self, lambda: self._ready(s))
        self._sessions.append(s)

    def _ready(self, s):
        if self._queue:
            self._queue[0].update({k: s.times[k] - self._t0 for k in ("open", "secure")})
        self._serve(s)

    def _serve(self, s):
        """An idle connection takes the next object, or all of them."""
        if not self._queue:
            self._free.append(s)
        while self._queue:
            self._get(s, self._queue.popleft())
            if self.http == 1:
                break

    def _get(self, s, row):
        row["request"] = self.now - self._t0
        s.fetch(self.request, row["size"], lambda: self._done(s, row),
                lambda: row.update(first=self.now - self._t0), self.thinking if row["object"] == "page" else 0.0)

    def _done(self, s, row):
        row["done"] = self.now - self._t0
        self._left -= 1
        if row["object"] == "page" and self._objects:
            self.later(self.parsing, self._parsed)
        if self.http == 1:
            self._serve(s)
        if self._left == 0:
            self.loads[-1] = row["done"]
            if len(self.loads) < self.pages:
                self.later(self._rng.exponential(self.reading), self._click)

    def _parsed(self):
        for i, n in enumerate(self._objects):
            self._want(f"object {i + 1}", n)
        if self.http == 2:
            return self._serve(self._sessions[0])
        free, self._free = self._free, []
        for s in free:
            self._serve(s)
        for _ in range(min(len(self._queue), 6 - len(self._sessions))):
            self._connect()

    @property
    def load_time(self) -> float:
        """Mean loading time of the pages that finished (s)."""
        t = [x for x in self.loads if x == x]
        return float(np.mean(t)) if t else math.nan

    @property
    def mos(self) -> float:
        """Mean opinion score of the pages (ITU-T G.1030); 1 for a page that
        did not finish."""
        return float(np.mean([web_quality(x, self.patience) if x == x else 1.0 for x in self.loads]))

    def summary(self):
        return dict(pages=len(self.loads), load_time=self.load_time, mos=self.mos)


# ------------------------------------------------------------------ video
@dataclass(kw_only=True)
class Video(App):
    """Video streaming: the player loads ``segment`` seconds after another over
    TLS, in the best quality that the connection carries.

    ``ladder``: the qualities, (name, bit/s) or just bit/s, by default from
    the typical rates of TR 26.925 Clause 5.1 for HEVC. ``ahead``: the player stops
    loading with this much in store (s); ``enough``: it starts to play, and
    goes on after a stall, with this much; ``safety``: it takes the best
    quality below this share of the mean (harmonic) speed of the last five
    segments, and one step less while less than two segments are in store
    (Propagon's own rule); ``length``: of the video (s).

    Results in the terms of TS 26.247 Clause 10.2: ``startup``, the initial
    playout delay (s), ``stalls``: (start, length) and ``segments``: one
    dictionary per segment."""
    ladder: tuple = (("720p", 2e6), ("720p", 3e6), ("1080p", 5e6), ("1080p", 7e6), ("4K", 12e6), ("4K", 16e6))
    segment: float = 4.0
    ahead: float = 30.0
    enough: float = 4.0
    safety: float = 0.8
    length: float = math.inf
    request: int = 400
    kind = "video"

    def begin(self):
        self.ladder = tuple((f"{x / 1e6:g} Mbit/s", x) if np.isscalar(x) else x for x in self.ladder)
        self.segments, self.plays, self.stalls, self.startup = [], [], [], None
        self._stored, self._level = 0.0, 0                            # seconds of video loaded, quality
        self.look_up(self._connect)

    def _connect(self):                                               # the list of qualities and segments comes first
        self._session = TlsSession(self, lambda: self._session.fetch(self.request, 2000, self._next))

    def nearer(self):
        """A connection to the new server opens next to the old one, and the
        segments after that come over it."""
        def connect():
            new = TlsSession(self, lambda: setattr(self, "_session", new))
        self.look_up(connect)

    def played(self, t: float) -> float:
        """Seconds of video that were shown until ``t``."""
        return sum(min(b, t) - a for a, b in self.plays if a < t)

    def _choose(self) -> int:
        fast = [s["speed"] for s in self.segments[-5:]]
        if not fast:
            return 0
        speed = self.safety * len(fast) / sum(1 / x for x in fast)
        best = max([i for i, (_, r) in enumerate(self.ladder) if r <= speed], default=0)
        if self._stored - self.played(self.now) < 2 * self.segment:
            best = max(best - 1, 0)
        return best

    def _next(self):
        if self._stored >= self.length:
            return
        i, asked = self._choose(), self.now
        name, rate = self.ladder[i]
        size = int(rate * min(self.segment, self.length - self._stored) / 8)
        self._session.fetch(self.request, size, lambda: self._loaded(name, rate, size, asked))

    def _loaded(self, name, rate, size, asked):
        now = self.now
        speed = 8 * size / (now - asked)
        self.segments.append(dict(name=name, rate=rate, size=size, asked=asked, done=now, speed=speed))
        dry = self.plays and self.plays[-1][1] <= now                 # ran out of video before this segment came
        self._stored = min(self._stored + self.segment, self.length)
        store = self._stored - self.played(now)
        if self.plays and not dry:
            self.plays[-1][1] = now + store
        elif store >= min(self.enough, self.ahead, self.length - self.played(now)) - 1e-9:
            if self.plays:
                self.stalls.append((self.plays[-1][1], now - self.plays[-1][1]))
            else:
                self.startup = now - self.start
            self.plays.append([now, now + store])
        self.later(max(store + self.segment - self.ahead, 0.0), self._next)

    def finish(self, t_end):
        self.ended = t_end
        if self.plays and self.plays[-1][1] < t_end and self.played(t_end) < self.length - 1e-9:
            self.stalls.append((self.plays[-1][1], t_end - self.plays[-1][1]))

    def buffer(self, times) -> np.ndarray:
        """Seconds of video in store at every one of ``times``."""
        done = np.array([s["done"] for s in self.segments])
        have = np.minimum(np.arange(1, len(done) + 1) * self.segment, self.length)
        t = np.atleast_1d(np.asarray(times, float))
        k = np.searchsorted(done, t, side="right")
        return np.r_[0.0, have][k] - np.array([self.played(x) for x in t])

    @property
    def average_rate(self) -> float:
        """Mean bit rate of the segments (bit/s)."""
        return float(np.mean([s["rate"] for s in self.segments])) if self.segments else 0.0

    @property
    def switches(self) -> int:
        """How often the quality changed."""
        r = [s["rate"] for s in self.segments]
        return sum(a != b for a, b in zip(r, r[1:]))

    def summary(self):
        return dict(startup=self.startup, stalls=len(self.stalls), stalled=float(sum(x for _, x in self.stalls)),
                    average_mbps=self.average_rate / 1e6, switches=self.switches, segments=len(self.segments))


# ------------------------------------------------------------------ calls
class _Stream:
    """RTP packets of one direction: when they were sent and have arrived."""

    def __init__(self):
        self.sent: list = []
        self.got: list = []
        self.what: list = []                                          # speech, or which picture the packet belongs to

    def arrived(self, data: bytes, now: float) -> int:
        """Note a packet; returns its index."""
        n = data[2] << 8 | data[3]
        last = len(self.sent) - 1
        i = last - ((last - n) & 0xFFFF)                              # the latest with this sequence number
        if self.got[i] != self.got[i]:
            self.got[i] = now
        return i


@dataclass(kw_only=True)
class Call(App):
    """A telephone call. Both sides talk and pause in turn as in the voice
    model of the 3GPP evaluations (R1-070674): after every frame the state
    changes with probability ``change``. A packet leaves every 20 ms while
    somebody talks and every 160 ms in a pause.

    ``codec``: a name in :data:`CODECS`; ``length`` (s); ``jitter``: the
    :class:`JitterBuffer` of the listener; ``users``: their sensitivity to
    delay, for :func:`call_quality`. The other side is at the server."""
    qos: object = 1
    codec: str = "EVS 13.2"
    length: float = math.inf
    change: float = 0.01
    jitter: JitterBuffer | None = None
    users: str = "default"
    kind = "call"

    def begin(self):
        self._codec = CODECS[self.codec]
        self._end = self.start + self.length
        self.streams = {"DL": _Stream(), "UL": _Stream()}
        self.phone.udp[5004] = lambda a, p, data: self.streams["DL"].arrived(data, self.now)
        self.server.udp[5004] = lambda a, p, data: self.streams["UL"].arrived(data, self.now)
        for k, way in enumerate(("DL", "UL")):
            rng = np.random.default_rng([self.seed, self.user, k, 0xCA11])
            self._frame(way, rng, 0, bool(rng.random() < 0.5), 0)

    def _frame(self, way: str, rng, k: int, talks: bool, pause: int):
        """Frame ``k``; ``pause``: frames since the talking stopped."""
        if self.now >= self._end:
            return
        s, c = self.streams[way], self._codec
        if talks or pause % 8 == 0:
            n = c.payload if talks else c.sid
            starts = talks and (not s.what or not s.what[-1])
            data = rtp_packet(n, len(s.sent), 320 * k, 0x1000 + (way == "UL"), marker=starts)
            s.sent.append(self.now)
            s.got.append(math.nan)
            s.what.append(talks)
            a, b = (self.server, self.phone) if way == "DL" else (self.phone, self.server)
            a.send_udp(5004, b.address, 5004, data)
        turn = bool(rng.random() < self.change)
        self.later(c.frame, lambda: self._frame(way, rng, k + 1, talks ^ turn, 0 if turn else pause + 1))

    def finish(self, t_end):
        self.ended = t_end

    def heard(self, way: str = "DL") -> dict:
        """What the listener gets: ``sent``, ``arrived`` and ``played`` (s,
        NaN: never) of every packet, and whether it was ``speech``."""
        s = self.streams[way]
        sent, got = np.array(s.sent), np.array(s.got)
        keep = np.isfinite(got) | (sent < self.ended - 0.5)           # still on the way when the simulation ended
        sent, got = sent[keep], got[keep]
        play = (self.jitter or JitterBuffer()).play(sent, got)
        with np.errstate(invalid="ignore"):
            late = got > play
        return dict(sent=sent, arrived=got, played=np.where(np.isfinite(got) & ~late, play, np.nan), planned=play,
                    speech=np.array(s.what, bool)[keep], late=late)

    def quality(self, way: str = "DL", t0: float = 0.0, t1: float = math.inf) -> dict:
        """The call for the listener at the end of direction ``way``, between
        ``t0`` and ``t1``: ``delay`` from mouth to ear (s), ``lost`` and
        ``late`` (shares of the speech), rating ``r`` and ``mos`` of the
        E-model."""
        h = self.heard(way)
        k = h["speech"] & np.isfinite(h["planned"]) & (h["sent"] >= t0) & (h["sent"] < t1)
        if not k.any():
            return dict(delay=math.nan, lost=math.nan, late=math.nan, r=math.nan, mos=math.nan)
        lost, late = np.isnan(h["arrived"][k]), h["late"][k]
        delay = float(np.mean((h["planned"] - h["sent"])[k])) + self._codec.delay
        q = call_quality(delay, float(np.mean(lost | late)), self._codec, burst_ratio(lost | late), self.users)
        return dict(delay=delay, lost=float(lost.mean()), late=float(late.mean()), r=q["r"], mos=q["mos"])

    def summary(self):
        return {way: self.quality(way) for way in ("DL", "UL")}


# ------------------------------------------------------------------ games
@dataclass(kw_only=True)
class Game(App):
    """A game that runs in the cloud: the server sends the pictures as a video
    stream over RTP, the phone what the player does.

    ``rate`` (bit/s), ``frame_rate`` and ``size`` (pixels) of the video; the
    sizes of the pictures vary by 10.5 % (TR 38.838 Clause 5.1.1). ``payload``:
    media bytes in a packet; ``inputs`` per second with ``input_bytes`` each
    (TR 38.838 Clause 5.2: 100 bytes every 4 ms); ``length`` (s). A picture is
    shown when all its packets are there, unless a later one was shown
    before."""
    qos: object = 7
    rate: float = 20e6
    frame_rate: float = 60.0
    size: tuple = (1920, 1080)
    payload: int = 1200
    inputs: float = 250.0
    input_bytes: int = 100
    length: float = math.inf
    kind = "game"

    def begin(self):
        self._rng = np.random.default_rng([self.seed, self.user, 0x6A3E])
        self._end = self.start + self.length
        self.streams = {"DL": _Stream(), "UL": _Stream()}
        self.frames: list = []                                        # [sent, missing packets, complete at, shown]
        self._last = -1
        self.phone.udp[5006] = self._picture
        self.server.udp[5006] = lambda a, p, data: self.streams["UL"].arrived(data, self.now)
        self._frame()
        self._input()

    def _send(self, way: str, n: int, what: int, marker: bool = False):
        s = self.streams[way]
        a, b = (self.server, self.phone) if way == "DL" else (self.phone, self.server)
        data = rtp_packet(n, len(s.sent), int(90000 * (self.now - self.start)), 0x2000 + (way == "UL"), marker=marker)
        s.sent.append(self.now)
        s.got.append(math.nan)
        s.what.append(what)
        a.send_udp(5006, b.address, 5006, data)

    def _frame(self):
        if self.now >= self._end:
            return
        mean, f = self.rate / self.frame_rate / 8, 0.0
        while not 0.5 <= f <= 1.5:
            f = self._rng.normal(1.0, 0.105)
        left, i = int(round(mean * f)), len(self.frames)
        self.frames.append([self.now, -(-left // self.payload), math.nan, False])
        while left > 0:
            self._send("DL", min(left, self.payload), i, left <= self.payload)
            left -= self.payload
        self.later(1 / self.frame_rate, self._frame)

    def _input(self):
        if self.now < self._end:
            self._send("UL", self.input_bytes, 0)
            self.later(1 / self.inputs, self._input)

    def _picture(self, address, port, data):
        s = self.streams["DL"]
        i = s.what[s.arrived(data, self.now)]
        f = self.frames[i]
        f[1] -= 1
        if f[1] == 0:
            f[2] = self.now
            if i > self._last:
                f[3], self._last = True, i

    def finish(self, t_end):
        self.ended = t_end

    def quality(self, t0: float = 0.0, t1: float = math.inf, **game) -> dict:
        """The game between ``t0`` and ``t1``: ``shown`` pictures per second,
        ``up`` and ``down``, the mean delay (s) of inputs and of whole
        pictures, and rating ``r`` and ``mos`` of G.1072; ``game``: what is
        known of it, for :func:`gaming_quality`."""
        t1 = min(t1, self.ended - 0.5)                                # what comes later may still be on the way
        f = [x for x in self.frames if t0 <= x[0] < t1]
        down = [x[2] - x[0] for x in f if x[3]]
        s = self.streams["UL"]
        up = [b - a for a, b in zip(s.sent, s.got) if t0 <= a < t1 and b == b]
        if not (down and up):
            return dict(shown=0.0, up=math.nan, down=math.nan, r=0.0, mos=1.3)
        shown = len(down) / len(f) * self.frame_rate
        up, down = float(np.mean(up)), float(np.mean(down))
        q = gaming_quality(self.rate, up + down, self.frame_rate, shown, size=self.size, **game)
        return dict(shown=shown, up=up, down=down, r=q["r"], mos=q["mos"])

    def summary(self):
        return self.quality()


# ------------------------------------------------------------------- ping
@dataclass(kw_only=True)
class Ping(App):
    """Echo requests from the phone, one every ``interval`` seconds, with
    ``size`` bytes of data. ``rtt``: round-trip times (s, NaN without an
    answer)."""
    interval: float = 0.2
    size: int = 56
    count: float = math.inf
    kind = "ping"

    def begin(self):
        self.sent, self.rtt = [], []
        self.phone.on_echo = self._answer
        self._ask()

    def _ask(self):
        if len(self.sent) < self.count:
            self.phone.ping(self.server.address, 1, len(self.sent), self.size)
            self.sent.append(self.now)
            self.rtt.append(math.nan)
            self.later(self.interval, self._ask)

    def _answer(self, ident: int, number: int):
        self.rtt[number] = self.now - self.sent[number]

    def summary(self):
        r = np.array(self.rtt)
        ok = np.isfinite(r)
        return dict(sent=len(r), answered=int(ok.sum()), **{
            f"{k}_ms": float(f(r[ok]) * 1e3) if ok.any() else math.nan
            for k, f in (("min", np.min), ("median", np.median), ("max", np.max))})
