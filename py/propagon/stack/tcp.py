"""TCP (RFC 9293), one end of a connection, segment by segment.

:class:`TcpEndpoint` exchanges real IPv4/TCP packets with its peer: another
endpoint in the simulation, or a real one (``tools/check_linux_tcp.py`` lets
it talk to the Linux kernel). It has what the stacks of today's phones and
servers have:

* options: maximum segment size, window scale and time stamps (RFC 7323),
  selective acknowledgements (RFC 2018) with duplicate reports (RFC 2883);
* loss detection by time and tail loss probes (RACK-TLP, RFC 8985), the
  retransmission timer of RFC 6298, proportional rate reduction (RFC 6937);
* undoing a reduction that was a mistake, because the packets were only
  late (the time stamps or the duplicate reports tell, as in RFC 3522 and
  RFC 3708);
* pacing, delivery rate measurements, and congestion marks: classic
  (RFC 3168) or for every packet (RFC 8257);
* the congestion control of :mod:`propagon.stack.congestion`.

Not implemented: urgent data, keep-alive, fast open, authentication,
simultaneous open, and the accurate ECN feedback of RFC 9768.
"""
from __future__ import annotations

import heapq
import math
from bisect import bisect_right
from collections import OrderedDict, deque
from dataclasses import dataclass, field

from .congestion import AckSample, CongestionControl, make_congestion
from .ip import ACK, CE, CWR, ECE, ECT0, ECT1, FIN, PSH, RST, SYN, IpPacket, ip_address, tcp_packet

__all__ = ["TcpConfig", "TcpEndpoint"]

_MASK = 0xFFFFFFFF
_EPS = 1e-9


@dataclass
class TcpConfig:
    """Settings of a connection end; the defaults are those of Linux.

    ``congestion``: name, class or factory of the congestion control and
    ``options`` its arguments; ``mss``: largest segment this end wants to
    receive, headers not counted (bytes); ``receive_buffer`` (bytes);
    ``initial_window``: segments (RFC 6928); ``min_rto``: the variance term
    of the retransmission timeout is at least this (s), ``max_rto``: its
    largest value; ``first_rto``: before the first measurement;
    ``ack_every``: segments per acknowledgement, which waits at most
    ``ack_delay`` (s); the first ``quick_acks`` segments are acknowledged at
    once; ``ecn``: offer explicit congestion notification even if the
    congestion control does not ask for it; ``trace``: keep the history of
    the window."""
    congestion: object = "cubic"
    options: dict = field(default_factory=dict)
    mss: int = 1460
    receive_buffer: int = 6 << 20
    initial_window: int = 10
    min_rto: float = 0.2
    max_rto: float = 120.0
    first_rto: float = 1.0
    ack_every: int = 2
    ack_delay: float = 0.04
    quick_acks: int = 16
    ecn: bool = False
    trace: bool = False


class _Segment:
    """A segment that was sent and is not acknowledged yet."""
    __slots__ = ("seq", "end", "fin", "sent", "turn", "tries", "sacked", "lost", "delivered", "delivered_at", "start",
                 "idle")

    def __init__(self, seq: int, end: int, fin: bool = False):
        self.seq, self.end, self.fin = seq, end, fin
        self.sent, self.turn, self.tries, self.sacked, self.lost = 0.0, 0, 0, False, False
        self.delivered, self.delivered_at, self.start, self.idle = 0, 0.0, 0.0, False


class _Stream:
    """The bytes that the application has written, by their position. A
    number instead of bytes stands for that many zeros."""

    def __init__(self):
        self.parts: deque = deque()                                   # (first position, data or None, length)
        self.end = 0

    def write(self, data):
        n = data if isinstance(data, int) else len(data)
        if n > 0:
            if isinstance(data, int) and self.parts and self.parts[-1][1] is None:
                a, _, k = self.parts.pop()
                self.parts.append((a, None, k + n))
            else:
                self.parts.append((self.end, None if isinstance(data, int) else bytes(data), n))
            self.end += n

    def read(self, a: int, b: int) -> bytes:
        out = b""
        for start, data, n in self.parts:
            if start >= b:
                break
            if start + n > a:
                lo, hi = max(a, start) - start, min(b, start + n) - start
                piece = bytes(hi - lo) if data is None else data[lo:hi]
                if hi - lo == b - a:
                    return piece
                out += piece
        return out

    def free(self, upto: int):
        while self.parts and self.parts[0][0] + self.parts[0][2] <= upto:
            self.parts.popleft()

    def cut(self, end: int):
        while self.parts and self.parts[-1][0] >= end:
            self.parts.pop()
        if self.parts:
            a, data, n = self.parts.pop()
            n = min(n, end - a)
            self.parts.append((a, data if data is None else data[:n], n))
        self.end = min(self.end, end)


class TcpEndpoint:
    """One end of a TCP connection.

    ``clock``: has the time ``now`` (s) and ``at(time, action)``;
    ``output``: called with every packet to send; ``local`` and ``remote``:
    (address, port), the address as text or as a number. ``on_open()``,
    ``on_data(bytes)`` and ``on_close()`` tell the application that the
    connection is open, that data arrived in order, and that the peer has
    closed its direction. ``number``: initial sequence number.

    The application calls :meth:`connect` or :meth:`listen`, :meth:`write`
    and :meth:`close`; the network calls :meth:`receive`. ``stats`` counts
    what happened; ``srtt``, ``min_rtt``, ``cc.cwnd`` and ``delivered`` can be
    read at any time."""

    def __init__(self, clock, output, local: tuple, remote: tuple, config: TcpConfig | None = None, on_open=None,
                 on_data=None, on_close=None, number: int = 0):
        self.clock, self.output = clock, output
        self.local, self.remote = ((ip_address(address), port) for address, port in (local, remote))
        self.cfg = cfg = config or TcpConfig()
        ignore = lambda *_: None                                      # noqa: E731
        self.on_open, self.on_data, self.on_close = on_open or ignore, on_data or ignore, on_close or ignore
        self.cc: CongestionControl = make_congestion(cfg.congestion, window=cfg.initial_window, **cfg.options)
        self.state = "CLOSED"
        # sender; sequence numbers are counted without wrapping
        self.iss = number & _MASK
        self.una = self.nxt = self.iss
        self.window, self.scale = 0, 0                                # of the peer
        self.mss = 536
        self.stream = _Stream()
        self._closing = self._fin_sent = self._answers = False
        self._segs: deque = deque()                                   # sent, by sequence number
        self._at: dict[int, _Segment] = {}                            # their first sequence number -> segment
        self._order: OrderedDict = OrderedDict()                      # neither delivered nor lost, by sending time
        self._sacked: list = []                                       # ranges reported by the receiver
        self._lost_at: list = []                                      # heap of lost segments
        self.n_sacked = self.n_lost = 0
        # what is known about the path
        self.srtt: float | None = None
        self.rttvar, self.min_rtt, self.rto = 0.0, math.inf, cfg.first_rto
        self._dev, self._dev_max, self._rtt_end = 0.0, 0.0, self.iss
        self._rtts: deque = deque()                                   # (time, RTT), rising: minimum of 5 minutes
        self.delivered, self._delivered_at, self._start, self._idle = 0, 0.0, 0.0, 0
        # loss recovery
        self.phase, self._point = "open", self.iss                    # "cwr", "recovery" or "loss" until the point
        self._prr = (0.0, 0, 0)                                       # window before, delivered and sent since
        self._round_end = self.iss
        self._usage = [self.iss, True, 0]                             # end of the round, window-limited, most in flight
        self._turn = 0                                                # transmissions so far; times may be equal
        self._rack = [0, 0.0]                                         # turn of the latest sent that was delivered, RTT
        self._fack, self._reordering = self.iss, False
        self._dsack_round, self._mult, self._persist = None, 1, 16
        self._probe_end, self._probe_again, self._probe_ok = None, False, True
        self._undo_from: int | None = None
        self._undo_left, self._undo_time, self._again_end = -1, 0.0, self.iss
        # pacing and timers
        self._release, self._quantum, self._last_sent = 0.0, 0, 0.0
        self._timers: dict[str, float] = {}
        self._wake = math.inf
        # receiver
        self.rcv = 0
        self._early: dict[int, bytes] = {}
        self._blocks: list = []                                       # ranges that wait, the latest first
        self._fin_at: int | None = None
        self._unacked, self._quick = 0, cfg.quick_acks
        self._stamp, self._last_ack = 0, 0
        self._ecn: str | None = None
        self._echo = self._ce = self._cwr = False
        self.stats = dict(sent=0, received=0, retransmissions=0, probes=0, timeouts=0, recoveries=0, undone=0, marked=0,
                          duplicates=0, acks=0, bytes_sent=0, bytes_received=0)
        self.trace: list | None = [] if cfg.trace else None

    # ------------------------------------------------------------ application
    def listen(self):
        """Wait for a connection request."""
        self.state = "LISTEN"

    def connect(self):
        """Ask the peer for a connection."""
        self.state = "SYN-SENT"
        self._syn()

    def write(self, *data):
        """Send ``data``: bytes, or a number of bytes that are zero. Several
        pieces follow each other without a gap."""
        if self._closing:
            raise ValueError("the connection is closed for writing")
        for x in data:
            self.stream.write(x)
        self._push()

    def close(self):
        """No more data after what was written. A connection that is not open
        yet is given up (RFC 9293 Section 3.10.4)."""
        self._closing = True
        if self.state in ("CLOSED", "LISTEN", "SYN-SENT"):
            self.state = "CLOSED"
            self._timers.clear()
        self._push()

    def drop(self):
        """Forget what was written and not sent yet."""
        self.stream.cut(self.stream.end - self.unsent)

    @property
    def unsent(self) -> int:
        """Bytes that were written and not sent yet."""
        return self.stream.end - (self.nxt - self.iss - 1 - self._fin_sent)

    @property
    def acknowledged(self) -> int:
        """Bytes of the application that the peer has confirmed."""
        return min(max(self.una - self.iss - 1, 0), self.stream.end)

    @property
    def in_flight(self) -> int:
        """Segments on the way."""
        return len(self._segs) - self.n_sacked - self.n_lost

    # ----------------------------------------------------------------- packets
    def _ts(self, t: float) -> int:
        """The clock of the time stamps: milliseconds."""
        return int(t * 1000 + 1e-6) + 1

    def _emit(self, flags: int, seq: int, payload: bytes = b"", **kw):
        cfg, now = self.cfg, self.clock.now
        room = max(cfg.receive_buffer - sum(b - a for a, b in self._blocks), 0)
        syn = flags & SYN
        if self._ecn and not syn and (self._echo if self._ecn == "classic" else self._ce):
            flags |= ECE
        self.output(tcp_packet(
            *self.local, *self.remote, seq, self.rcv if flags & ACK else 0, flags,
            min(room, 65535) if syn else min(room >> self._shift, 65535), payload,
            stamps=(self._ts(now) & _MASK, self._stamp), ident=self.stats["sent"], **kw))
        self.stats["sent"] += 1
        if flags & ACK:
            self._unacked, self._last_ack = 0, self.rcv
            self._timers.pop("ack", None)

    @property
    def _shift(self) -> int:
        return max(0, min(14, self.cfg.receive_buffer.bit_length() - 16))

    def _syn(self):
        answer = self.state == "SYN-RECEIVED"
        flags = SYN | ACK if answer else SYN
        wants = self.cc.ecn or self.cfg.ecn
        if wants and not answer:
            flags |= ECE | CWR
        elif self._ecn:
            flags |= ECE
        self._emit(flags, self.iss, mss=self.cfg.mss, scale=self._shift, sack_ok=True)
        if self.nxt == self.iss:
            self.nxt = self.iss + 1
            self._start = self.clock.now
        else:
            self.stats["retransmissions"] += 1
        self._set("rto", self.clock.now + self.rto)

    def _ack(self, dsack: tuple | None = None):
        self.stats["acks"] += 1
        blocks = ([dsack] if dsack else []) + [tuple(b) for b in self._blocks]
        self._emit(ACK, self.nxt, sack=blocks[:3])

    def receive(self, p: IpPacket):
        """A packet for this connection has arrived."""
        self.stats["received"] += 1
        if self.state in ("CLOSED", "LISTEN", "SYN-SENT"):
            return self._handshake(p)
        now, seq = self.clock.now, self.rcv + _signed(p.seq - self.rcv)
        if p.flags & RST:
            if seq == self.rcv:
                self._stop()
                self.on_close()
            return
        if p.flags & SYN:                                             # the answer to our SYN got lost, or ours
            if self.state == "SYN-RECEIVED":
                self._syn()
            else:
                self._ack()
            return
        size = len(p.payload) + (p.flags & FIN)
        if p.stamps:
            if _signed(p.stamps[0] - self._stamp) < 0 and size:       # an old duplicate (RFC 7323 Section 5)
                self.stats["duplicates"] += 1
                return self._ack()
            if seq <= self._last_ack and _signed(p.stamps[0] - self._stamp) > 0:
                self._stamp = p.stamps[0]
        if self.state == "SYN-RECEIVED" and p.flags & ACK and self.una + _signed(p.ack - self.una) > self.iss:
            self.una, self.window = self.iss + 1, p.window << self.scale
            self._opened()
            self.on_open()
        if p.flags & ACK and self.una + _signed(p.ack - self.una) <= self.nxt:
            self._acknowledge(p, now)
        if size:
            self._data(p, seq, now)
        elif seq < self.rcv:                                          # a probe of a closed window
            self._ack()
        self._push()

    # --------------------------------------------------------------- open, close
    def _handshake(self, p: IpPacket):
        if self.state == "LISTEN" and p.flags & SYN and not p.flags & ACK:
            self.state = "SYN-RECEIVED"
        elif self.state == "SYN-SENT" and p.flags & SYN and p.flags & ACK and p.ack == (self.iss + 1) & _MASK:
            self.state = "ESTABLISHED"
        elif self.state == "SYN-SENT" and p.flags & RST and p.flags & ACK and p.ack == (self.iss + 1) & _MASK:
            self._stop()
            return self.on_close()
        else:
            return None
        self.rcv = self._last_ack = p.seq + 1
        self.mss = min(p.mss or 536, self.cfg.mss) - (12 if p.stamps else 0)
        self.scale, self.window = p.scale or 0, p.window
        self._stamp = p.stamps[0] if p.stamps else 0
        want = self.cc.ecn or ("classic" if self.cfg.ecn else None)
        offered = p.flags & (ECE | CWR) == (ECE | CWR if self.state == "SYN-RECEIVED" else ECE)
        self._ecn = (want or "classic") if offered and (want or self.state == "SYN-RECEIVED") else None
        if self.state == "SYN-RECEIVED":
            self.rto = self.cfg.first_rto
            return self._syn()
        self.una = self.nxt
        self._opened()
        self._ack()
        self.on_open()
        self._push()
        return None

    def _opened(self):
        now = self.clock.now
        self.state = "ESTABLISHED"
        self._timers.pop("rto", None)
        if not self.stats["retransmissions"]:
            self._measure(now - self._start, now)
        else:                                                         # RFC 5681: one segment after a lost SYN
            self.rto = self.cfg.first_rto
            if self.stats["retransmissions"] > 1:
                self.cc.cwnd = 1.0
        self._point = self._round_end = self._usage[0] = self._fack = self.una
        self._start = self._delivered_at = self._last_sent = now
        self.cc.start(now, self.srtt)

    def _finished(self):
        """The next state after our FIN was sent or acknowledged, or the
        peer's has come. ``_answers``: the peer closed first."""
        ours = self._fin_sent and self.una == self.nxt
        theirs = self._fin_at is not None and self.rcv > self._fin_at
        if theirs and self._fin_sent:
            self.state = ("CLOSED" if ours else "LAST-ACK") if self._answers else "TIME-WAIT" if ours else "CLOSING"
            if ours:
                self._timers.clear()
        elif theirs:
            self.state, self._answers = "CLOSE-WAIT", True
        elif self._fin_sent:
            self.state = "FIN-WAIT-2" if ours else "FIN-WAIT-1"

    def _stop(self):
        self.state = "CLOSED"
        self._timers.clear()

    # ------------------------------------------------------------------ receiver
    def _data(self, p: IpPacket, seq: int, now: float):
        data, fin = p.payload, p.flags & FIN
        end = seq + len(data)
        if self._ecn == "classic":
            self._echo = p.ecn == CE or (self._echo and not p.flags & CWR)
        elif self._ecn and (p.ecn == CE) != self._ce:                 # RFC 8257 Section 3.2
            if self._unacked:
                self._ack()
            self._ce = p.ecn == CE
            self._quick = max(self._quick, 1)
        if fin:
            self._fin_at = end
        self.stats["marked"] += p.ecn == CE
        old, last = self.rcv, end + bool(fin)
        if last <= old:                                               # nothing new: tell the sender
            self.stats["duplicates"] += 1
            return self._ack(dsack=(seq, last))
        if seq > old:
            again = any(a <= seq and last <= b for a, b in self._blocks)
            if not again:
                if data:
                    self._early[seq] = data
                self._store(seq, last)
            return self._ack(dsack=(seq, last) if again else None)
        if seq < old:
            data = data[old - seq:]
        self.rcv = end
        ready = [data]
        while self._early:
            x = self._early.pop(self.rcv, None)
            if x is None:                                             # pieces that were cut in another way
                k = next((k for k, y in self._early.items() if k < self.rcv), None)
                if k is None:
                    break
                x = self._early.pop(k)[self.rcv - k:]
            self.rcv += len(x)
            ready.append(x)
        filled = bool(self._blocks)
        if filled:
            self._blocks = [b for b in self._blocks if b[1] > self.rcv]
        n = sum(map(len, ready))
        self.stats["bytes_received"] += n
        closed = self._fin_at is not None and self.rcv >= self._fin_at
        if closed:
            self.rcv = self._fin_at + 1
        self._unacked += 1
        if self._quick > 0 or self._unacked >= self.cfg.ack_every or filled or closed:
            self._quick -= self._quick > 0
            self._ack()
        else:
            self._timers.setdefault("ack", now + self.cfg.ack_delay)
            self._arm()
        if n:
            self.on_data(b"".join(ready) if len(ready) > 1 else ready[0])
        if closed:
            self._finished()
            self.on_close()
        return None

    def _store(self, a: int, b: int):
        """Join a range that came early with its neighbours; it becomes the
        first block of the report (RFC 2018 Section 4)."""
        rest = []
        for x in self._blocks:
            if x[1] < a or x[0] > b:
                rest.append(x)
            else:
                a, b = min(a, x[0]), max(b, x[1])
        self._blocks = [[a, b]] + rest

    # -------------------------------------------------------------------- sender
    def _ready(self) -> int:
        """Bytes of the next new segment, 0 if none may be sent now."""
        n = min(self.mss, self.unsent)
        if n <= 0:
            return 0
        room = self.una + self.window - self.nxt
        if room >= n:
            return n
        if not self._segs and "persist" not in self._timers:          # the window is closed: probe it
            self._set("persist", self.clock.now + self.rto)
        return 0

    def _push(self):
        """Send what the windows and the pacing allow: lost segments first,
        then new data."""
        if self.state not in ("ESTABLISHED", "CLOSE-WAIT", "FIN-WAIT-1", "CLOSING", "LAST-ACK"):
            return
        now, cc, limited, sent = self.clock.now, self.cc, False, 0
        while True:
            again = self._first_lost()
            n = 0 if again else self._ready()
            fin = not again and not n and self._closing and not self._fin_sent and self.unsent == 0
            if not (again or n or fin):
                if self.in_flight < cc.cwnd and self.unsent <= 0:     # the application has nothing more to send
                    self._idle = max(self.delivered + self.in_flight, 1)
                break
            if not self._segs and not sent and now > self._last_sent:
                cc.idle(now, now - self._last_sent, self.rto)
            if self.in_flight >= int(cc.cwnd) and not fin:
                limited = True
                break
            if cc.rate:
                if now >= self._release - _EPS:
                    self._quantum, self._release = max(int(cc.rate / 1024), 1 if cc.rate < 100 else 2), now
                if self._quantum <= 0:
                    self._timers["pace"] = self._release
                    break
                self._quantum -= 1
                self._release += 1.0 / cc.rate
            if again:
                self._transmit(again)
            else:
                s = _Segment(self.nxt, self.nxt + n + fin, fin)
                self._segs.append(s)
                self._at[s.seq] = s
                self.nxt = s.end
                self._transmit(s)
                if fin:
                    self._fin_sent = True
                    self._finished()
            sent += 1
        limited |= self.in_flight >= int(cc.cwnd)
        if sent or limited:                                           # does the window limit the sender?
            u = self._usage
            if self.una >= u[0] or limited or (not u[1] and len(self._segs) > u[2]):
                self._usage = [self.nxt, limited, len(self._segs)]
        if sent:
            self._schedule(False)
        self._arm()

    def _first_lost(self) -> _Segment | None:
        h = self._lost_at
        while h:
            s = self._at.get(h[0])
            if s is not None and s.lost:
                return s
            heapq.heappop(h)
        return None

    def _transmit(self, s: _Segment):
        """Send a segment for the first time or again."""
        now = self.clock.now
        again, s.tries = s.tries > 0, s.tries + 1
        if len(self._segs) == 1 and not again:                        # nothing else is on the way
            self._start = self._delivered_at = now
        s.start, s.delivered_at, s.delivered, s.idle = self._start, self._delivered_at, self.delivered, self._idle > 0
        if again:
            if s.lost:
                s.lost = False
                self.n_lost -= 1
            self.stats["retransmissions"] += 1
            self._undo_left = max(self._undo_left, 0) + 1
            self._undo_time, self._again_end = self._undo_time or now, max(self._again_end, s.end)
        self._prr = (self._prr[0], self._prr[1], self._prr[2] + 1)
        self._turn += 1
        s.sent = self._last_sent = now
        s.turn = self._turn
        self._order.pop(s.seq, None)
        self._order[s.seq] = s
        a = s.seq - self.iss - 1
        data = self.stream.read(a, a + s.end - s.seq - s.fin)
        flags = ACK | (FIN if s.fin else 0) | (PSH if data and a + len(data) >= self.stream.end else 0)
        ecn = 0
        if self._ecn and data and (not again or self._ecn == "l4s"):
            ecn = ECT0 if self._ecn == "classic" else ECT1
            if self._cwr:
                flags, self._cwr = flags | CWR, False
        self.stats["bytes_sent"] += len(data)
        self._emit(flags, s.seq, data, ecn=ecn)

    # ---------------------------------------------------------- acknowledgements
    def _acknowledge(self, p: IpPacket, now: float):
        ack, una = self.una + _signed(p.ack - self.una), self.una
        before, cc = self.in_flight, self.cc
        if ack >= una:
            opened = p.window << self.scale
            if opened > self.window:
                self._timers.pop("persist", None)
            self.window = opened
        new: list = []
        if ack > una:
            self._advance(ack, new)
        dsack = self._select(p.sack, ack, new) if p.sack else False
        if ack == una and not new and not dsack:
            if not p.payload and self._probe_again and self._probe_end == ack and not p.sack:
                self._probe_end = None                                # both copies of the probe arrived
            return
        echo = bool(p.flags & ECE) and self._ecn is not None
        sample = self._delivery(new, p, now)
        self._probe_answer(ack, dsack, now)
        round_ = ack > self._round_end
        if round_:
            self._round_end = self.nxt
        lost = self._detect(now, dsack)
        self._recover(ack, una, lost, echo, dsack, p, now)
        sample.now, sample.before, sample.in_flight, sample.new_round = now, before, self.in_flight, round_
        sample.srtt, sample.delivered, sample.lost, sample.state = self.srtt, self.delivered, lost, self.phase
        u = self._usage
        sample.limited = u[1] or (cc.slow_start and cc.cwnd < 2 * u[2])
        sample.advanced = ack > una or self._reordering
        if echo and self._ecn == "l4s":
            sample.marked = sample.acked
        if self.phase in ("recovery", "cwr") and not cc.own_recovery:
            self._reduce_window(sample.acked, ack > una, lost)
            cc._pace(self.srtt)
        elif new:
            cc.on_ack(sample)
        if cc.quiet:
            self._idle = max(self.delivered + self.in_flight, 1)
        if ack > una:
            self.stream.free(ack - self.iss - 1)
            if self._fin_sent and ack == self.nxt:
                self._finished()
        self._schedule()
        if self.trace is not None:
            self.trace.append((now, cc.cwnd, self.in_flight, self.srtt, self.delivered, self.phase))

    def _advance(self, ack: int, new: list):
        """Everything before ``ack`` has arrived."""
        segs = self._segs
        while segs and segs[0].end <= ack:
            s = segs.popleft()
            del self._at[s.seq]
            if s.sacked:
                self.n_sacked -= 1
            else:
                self._gone(s, new)
        self.una = ack
        r = self._sacked
        while r and r[0][1] <= ack:
            r.pop(0)

    def _gone(self, s: _Segment, new: list):
        if s.lost:
            s.lost = False
            self.n_lost -= 1
        self._order.pop(s.seq, None)
        new.append(s)

    def _select(self, blocks, ack: int, new: list) -> bool:
        """Selective acknowledgements; returns whether the first block
        reports a duplicate (RFC 2883)."""
        blocks = [(self.una + _signed(a - self.una), self.una + _signed(b - self.una)) for a, b in blocks]
        a, b = blocks[0]
        dsack = a < ack or (len(blocks) > 1 and blocks[1][0] <= a and b <= blocks[1][1])
        if dsack and self._undo_from is not None and self._undo_left > 0 and b > self._undo_from:
            self._undo_left -= 1
        r = self._sacked
        for a, b in blocks[1:] if dsack else blocks:
            if not ack <= a < b <= self.nxt:
                continue
            i = bisect_right(r, [a, math.inf]) - 1                    # the last range that starts at a or before
            if i >= 0 and r[i][1] >= b:
                continue
            if i < 0 or r[i][1] < a:
                i += 1
            j, lo = i, a
            holes = []
            while j < len(r) and r[j][0] <= b:
                if lo < r[j][0]:
                    holes.append((lo, r[j][0]))
                lo = max(lo, r[j][1])
                j += 1
            if lo < b:
                holes.append((lo, b))
            r[i:j] = [[min(a, r[i][0]) if j > i else a, max(b, r[j - 1][1]) if j > i else b]]
            for x, y in holes:
                s = self._at.get(x)
                while s is not None and s.end <= y:
                    if not s.sacked:
                        self._gone(s, new)
                        s.sacked = True
                        self.n_sacked += 1
                    s = self._at.get(s.end)
        return dsack

    def _measure(self, rtt: float, now: float, low: float | None = None):
        """A round-trip time (RFC 6298). There is one for every
        acknowledgement, and RFC 7323 Appendix G warns that the variance is
        forgotten too fast then. As in Linux, the smoothed deviation follows
        every measurement, and the variance is its largest value of a round
        trip, which fades by a quarter per round. ``low``: the value for the
        smallest round-trip time, without the waiting time of a delayed
        acknowledgement."""
        least = self.cfg.min_rto / 4
        if self.srtt is None:
            self.srtt, self._dev = rtt, rtt / 2
            self.rttvar = self._dev_max = max(self._dev, least)
        else:
            d = rtt - self.srtt
            more = abs(d) - self._dev
            self._dev += more / (32 if d < 0 < more else 4)           # a shorter delay is no reason to wait longer
            self.srtt += d / 8
            self._dev_max = max(self._dev_max, self._dev)
            self.rttvar = max(self.rttvar, self._dev_max)
            if self.una > self._rtt_end:
                self.rttvar += (self._dev_max - self.rttvar) / 4
                self._rtt_end, self._dev_max = self.nxt, least
        self.rto = min(self.srtt + max(4 * self.rttvar, self.cfg.min_rto), self.cfg.max_rto)
        q, low = self._rtts, low or rtt
        while q and q[-1][1] >= low:
            q.pop()
        q.append((now, low))
        while q[0][0] < now - 300.0:
            q.popleft()
        self.min_rtt = q[0][1]

    def _delivery(self, new: list, p: IpPacket, now: float) -> AckSample:
        """Round-trip time and delivery rate from the segments that were
        delivered now."""
        out = AckSample(now, len(new))
        if not new:
            return out
        self.delivered += len(new)
        self._delivered_at = now
        if self.delivered > self._idle:
            self._idle = 0
        fresh = [s for s in new if s.tries == 1]
        if fresh:
            old, last = min(s.sent for s in fresh), max(s.sent for s in fresh)
            out.rtt = now - last
            self._measure(now - old, now, out.rtt)
            self._probe_ok = True
        elif p.stamps and p.stamps[1] and new[0].end <= self.una:     # only repeated ones: the time stamp tells
            self._measure(max((self._ts(now) - p.stamps[1] & _MASK) / 1000.0, 1e-4), now)
            self._probe_ok = True
        s = max(new, key=lambda s: s.turn)
        self._start = s.sent
        t = max(s.sent - s.start, now - s.delivered_at)
        if t >= self.min_rtt - _EPS and t > 0:
            out.rate, out.idle, out.at_send = (self.delivered - s.delivered) / t, s.idle, s.delivered
        # RACK, steps 2 and 3 of RFC 8985 Section 6.2
        rack, echoed = self._rack, p.stamps[1] if p.stamps else None
        for s in sorted(new, key=lambda s: s.turn) if len(new) > 1 else new:
            if s.end > self._fack:
                self._fack = s.end
            elif s.end < self._fack and s.tries == 1:
                self._reordering = True
            rtt = now - s.sent
            if s.tries > 1 and (rtt < self.min_rtt - _EPS or (
                    echoed and not s.sacked and _signed(echoed - self._ts(s.sent)) < 0)):
                continue                                              # may be the first copy
            rack[1] = rtt
            rack[0] = max(rack[0], s.turn)
        return out

    # ------------------------------------------------------------- loss recovery
    def _patience(self, dsack: bool) -> float:
        """How long a segment may be late before it counts as lost
        (RFC 8985 Section 6.2, step 4)."""
        if self._dsack_round is not None and self.una >= self._dsack_round:
            self._dsack_round = None
        if self._dsack_round is None and dsack:
            self._dsack_round, self._persist = self.nxt, 16
            self._mult += 1
        if not self._reordering and (self.phase in ("recovery", "loss") or self.n_sacked >= 3):
            return 0.0
        rtt = self.min_rtt if self.min_rtt < math.inf else 0.0
        return min(self._mult * rtt / 4, self.srtt or 0.0)

    def _detect(self, now: float, dsack: bool = False) -> int:
        """Mark the segments as lost that were sent well before one that has
        arrived; returns their number."""
        wait, late, rack = self._patience(dsack), [], self._rack
        left = 0.0
        for s in self._order.values():
            if s.turn >= rack[0]:
                break
            left = s.sent + rack[1] + wait - now
            if left <= _EPS:
                late.append(s)
        for s in late:
            self._lose(s)
        if left > _EPS:
            self._timers.pop("probe", None)
            self._timers["reorder"] = now + left
        else:
            self._timers.pop("reorder", None)
        return len(late)

    def _lose(self, s: _Segment):
        s.lost = True
        self.n_lost += 1
        del self._order[s.seq]
        heapq.heappush(self._lost_at, s.seq)

    def _begin(self, phase: str, now: float, reduce: bool = True, ecn: bool = False):
        """Start to reduce the window until all that is on the way now is
        acknowledged."""
        self.phase, self._point = phase, self.nxt
        if reduce:
            self._prr = (max(self.cc.cwnd, 1.0), 0, 0)
            if not ecn:                                               # repeated segments may still be on the way
                self._undo_from, self._undo_left = self.una, sum(s.tries > 1 for s in self._order.values()) or -1
            self.cc.reduce(now, ecn)

    def _recover(self, ack: int, una: int, lost: int, echo: bool, dsack: bool, p: IpPacket, now: float):
        """The state machine of loss recovery."""
        if self.phase in ("recovery", "loss") and self._undo_from is not None and self._undo_time:
            late = ack > una and p.stamps and _signed(p.stamps[1] - self._ts(self._undo_time)) < 0 and p.stamps[1]
            if late or (dsack and self._undo_left == 0):              # the first copies were only late
                self.stats["undone"] += 1
                self.cc.undo(now)
                for s in [s for s in self._segs if s.lost]:
                    s.lost = False
                    self.n_lost -= 1
                    self._order[s.seq] = s
                self._order = OrderedDict(sorted(self._order.items(), key=lambda x: x[1].turn))
                self.phase, self._undo_from = "open", None
        if self.phase != "open" and ack >= self._point + (self.phase == "cwr"):          # CWR must reach the receiver
            if self.phase == "recovery":
                self._persist -= 1
                if self._persist <= 0:
                    self._mult = 1
            if self.phase in ("recovery", "cwr") and not self.cc.own_recovery and self.cc.ssthresh < math.inf:
                self.cc.cwnd = self.cc.ssthresh
            self.phase, self._undo_from = "open", None
        if self.phase in ("open", "cwr") and ack >= self._again_end:  # nothing that was repeated is on the way
            self._undo_time = 0.0
        if lost and self.phase in ("open", "cwr"):
            self.stats["recoveries"] += 1
            self._begin("recovery", now, self.phase == "open")
        elif echo and self._ecn == "classic" and self.phase == "open":
            self._begin("cwr", now, ecn=True)
            self._cwr = True

    def _reduce_window(self, delivered: int, advanced: bool, lost: int):
        """Proportional rate reduction (RFC 6937 Section 3). The
        conservative bound holds while losses go on."""
        cc = self.cc
        prior, got, out = self._prr
        got += delivered
        self._prr = (prior, got, out)
        pipe, goal = self.in_flight, cc.ssthresh
        if pipe > goal:
            n = math.ceil(got * goal / prior) - out
        else:
            limit = max(got - out, delivered) + 1 if advanced and not lost else got - out
            n = min(goal - pipe, limit)
        cc.cwnd = pipe + max(n, 0 if out else 1)

    # -------------------------------------------------------------------- timers
    def _set(self, kind: str, time: float):
        self._timers[kind] = time
        self._arm()

    def _arm(self):
        t = min(self._timers.values(), default=math.inf)
        if t < self._wake - 1e-12:
            self._wake = t
            self.clock.at(t, lambda: self._tick(t))

    def _tick(self, t: float):
        if t != self._wake:
            return                                                    # replaced by an earlier one
        self._wake = math.inf
        now = self.clock.now
        for kind in [k for k, x in self._timers.items() if x <= now + _EPS]:
            if self._timers.pop(kind, None) is not None:
                getattr(self, f"_on_{kind}")(now)
        self._arm()

    def _schedule(self, restart: bool = True):
        """Choose the timer that watches over the segments on the way: the
        reordering timer, a loss probe, or the retransmission timer, which
        only an acknowledgement starts again (``restart``)."""
        T = self._timers
        if "reorder" in T and self._segs:
            T.pop("rto", None)
            return
        rto = T.pop("rto", None)
        T.pop("reorder", None)
        T.pop("probe", None)
        if not self._segs:
            return
        now = self.clock.now
        if self.phase in ("open", "cwr") and not self.n_sacked and self._probe_end is None:
            wait = 2 * self.srtt + (0.2 if len(self._segs) == 1 else 0.002) if self.srtt else 1.0
            T["probe"] = now + min(wait, self.rto)
        else:
            T["rto"] = now + self.rto if restart or rto is None else rto

    def _on_ack(self, now: float):
        self._ack()

    def _on_pace(self, now: float):
        self._push()

    def _on_reorder(self, now: float):
        lost = self._detect(now)
        if lost and self.phase in ("open", "cwr"):
            self.stats["recoveries"] += 1
            self._begin("recovery", now, self.phase == "open")
            if not self.cc.own_recovery:
                self._reduce_window(0, False, lost)
        self._schedule()
        self._push()

    def _on_probe(self, now: float):
        """Tail loss probe (RFC 8985 Section 7.3): new data if there are
        any, otherwise the last segment again."""
        if self._segs and self._probe_end is None and self._probe_ok:
            self._probe_ok = False
            self.stats["probes"] += 1
            n = self._ready()
            if n:
                s = _Segment(self.nxt, self.nxt + n)
                self._segs.append(s)
                self._at[s.seq] = s
                self.nxt = s.end
            else:
                s = self._segs[-1]
            self._probe_again, self._probe_end = not n, self.nxt
            self._transmit(s)
        for k in ("probe", "reorder"):
            self._timers.pop(k, None)
        if self._segs:
            self._timers["rto"] = now + self.rto

    def _probe_answer(self, ack: int, dsack: bool, now: float):
        """Did the probe repair a loss that nobody has noticed? (RFC 8985
        Section 7.4.2)"""
        if self._probe_end is None or ack < self._probe_end:
            return
        if not self._probe_again or dsack:
            self._probe_end = None
        elif ack > self._probe_end:
            self._probe_end = None
            if self.phase == "open":
                self.cc.reduce(now)
                if not self.cc.own_recovery:
                    self.cc.cwnd = self.cc.ssthresh

    def _on_rto(self, now: float):
        """The retransmission timer (RFC 6298 Section 5, RFC 8985
        Section 6.3)."""
        self.stats["timeouts"] += 1
        self.rto = min(2 * self.rto, self.cfg.max_rto)
        if self.state in ("SYN-SENT", "SYN-RECEIVED"):
            return self._syn()
        if not self._segs:
            return None
        if self.phase in ("open", "loss") and not (self.phase == "loss" and self._segs[0].tries > 1):
            self._begin("loss", now)
        self.phase, self._point = "loss", self.nxt
        head, wait = self._segs[0], self._rack[1] + self._patience(False)
        for s in list(self._order.values()):
            if s is head or s.sent + wait <= now + _EPS:
                self._lose(s)
        self._probe_end = None
        self.cc.timeout(now)
        self.cc.cwnd = max(self.cc.cwnd, self.in_flight + 1.0)
        self._timers.pop("reorder", None)
        self._release = min(self._release, now)
        self._timers["rto"] = now + self.rto
        self._push()
        return None

    def _on_persist(self, now: float):
        """Probe a closed window with a segment that needs an answer."""
        self.rto = min(2 * self.rto, self.cfg.max_rto)
        if self.window <= 0 or self._ready() == 0:
            self._emit(ACK, self.una - 1)
            self._timers["persist"] = now + self.rto
        self._push()


def _signed(x: int) -> int:
    """A difference of sequence numbers as a number from -2^31 to 2^31 - 1."""
    return ((x + 0x80000000) & _MASK) - 0x80000000
