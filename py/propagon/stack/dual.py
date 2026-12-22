"""Dual connectivity: phones that use two base stations at once (TS 37.340
V19.4.0).

Both base stations have a radio, a MAC and an RLC entity of their own for the
phone, and they need not even have the same numerology. The PDCP entity of a
bearer is in the first one, the master node. It splits the packets of the
bearer over both ways, or sends every packet both ways, and the phone does the
same in the uplink (:class:`Splitter`, TS 38.323). What belongs to the second
base station, the secondary node, travels between the two in GTP-U tunnels
(:mod:`propagon.stack.nru`), and the secondary node says how much it wants.

:class:`DualConnectivity` runs two radios, such as two
:class:`propagon.stack.ProtocolBench`, on one clock. The second one is there
all the time, or the network adds, changes and releases it as the phone
moves (:mod:`propagon.stack.scg`).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import count as counter

from .bearers import UserStack, radio_bearers
from .driver import StackDriver, StackResult
from .internet import Wire
from .ip import udp_packet
from .mac import LCID, UplinkView
from .nru import GTP_PORT, DeliveryStatus, UserData, gtp_packet, read_gtp
from .pcap import _write
from .pdcp import PdcpEntity
from .rlc import RlcConfig
from .rrc import signalling_bearer

__all__ = ["BearerPath", "DualConnectivity", "DualResult", "Splitter", "XnLink", "write_xn_pcap"]

MASTER, SECONDARY = 0, 1
_WAY = {"master": MASTER, "secondary": SECONDARY}
_NODES = (0x0A010001, 0x0A010002)                                     # 10.1.0.1 and 10.1.0.2
_UDP_IP = 28                                                          # bytes of the outer headers


@dataclass
class BearerPath:
    """The ways that a data radio bearer takes.

    ``mode``: ``"split"``: every packet goes one of the two ways,
    ``"duplicate"``: every packet goes both ways, ``"master"`` or
    ``"secondary"``: only one is used; ``primary``: ``"master"`` or
    ``"secondary"`` (primaryPath of TS 38.331), the way of PDCP control PDUs
    and, in the uplink, of all data while less than ``threshold`` bytes wait
    (ul-DataSplitThreshold). With the default the acknowledgments of a
    download stay on the primary way, so that a second way that breaks does
    not stop the download as well. 3GPP leaves the downlink to the network:
    here the way that is not the primary one is used when it is faster, that
    is when the master node would need longer for all that waits than the next
    packet needs to the phone on the second way. ``threshold=inf``: only the
    primary way in both directions, until it fails. ``rlc``: :class:`RlcConfig`
    of the second way, by default that of the first; ``t_reordering``: of
    both PDCP entities (s), by default that of the bearer and the time that
    a packet may need to the secondary node and in its queue (with
    ``"duplicate"`` only to the secondary node)."""
    mode: str = "split"
    primary: str = "master"
    threshold: float = 25_600
    rlc: RlcConfig | None = None
    t_reordering: float | None = None

    def __post_init__(self):
        if self.mode not in ("split", "duplicate", "master", "secondary"):
            raise ValueError("mode is 'split', 'duplicate', 'master' or 'secondary'")
        if self.primary not in _WAY:
            raise ValueError("primary is 'master' or 'secondary'")

    @property
    def ways(self) -> tuple:
        """Which of the two ways the bearer has."""
        return (self.mode != "secondary", self.mode != "master")


@dataclass
class XnLink:
    """The link between the two base stations and the rules of the flow over
    it, which 3GPP leaves to the network.

    ``delay``: one way (s); ``rate`` (bit/s), ``jitter`` and ``loss``: as
    for :class:`propagon.stack.Wire`. The secondary node reports at most
    every ``report`` seconds. It asks for ``first`` bytes at the start and
    then for as much as its radio takes until the next data can arrive
    (:attr:`loop`), which is ``hold`` seconds longer than it has to be; for
    twice as much when its queue ran empty although there was more; and for
    ``most`` bytes at most. When no transport block to or from a phone got
    through for ``outage`` seconds although some were sent, the secondary
    node reports a radio link outage, so that the first way sends what is
    stuck there. It then looks every 10 ms whether the phone hears it again.
    A radio link can also be so weak that a block gets through only now and
    then: when a PDU still waits at the secondary node after :attr:`limit`,
    it goes the first way, with all before it that the phone has not
    confirmed. The secondary node keeps its copies, and nothing new goes
    there until it has sent them.
    ``capture``: keep all packets for :func:`write_xn_pcap`."""
    delay: float = 0.005
    rate: float = math.inf
    jitter: float = 0.0
    loss: float = 0.0
    report: float = 0.005
    hold: float = 0.010
    first: int = 100_000
    most: int = 10_000_000
    outage: float = 0.05
    capture: bool = False

    @property
    def loop(self) -> float:
        """Time from one report until the data that follow it are sent (s)."""
        return 2 * self.delay + self.report + self.hold

    @property
    def limit(self) -> float:
        """How long a PDU may be on its way to the radio of the secondary node
        (s), twice as long as it takes when all is well."""
        return max(3 * self.loop, 0.05)


class _Speed:
    """How many bytes per second a way takes, measured while data wait for
    it; ``rate`` is None until there was something to measure."""

    def __init__(self):
        self.rate: float | None = None
        self.taken, self.since, self.dry = 0, 0.0, True

    def took(self, size: int, left: int):
        """``size`` bytes were taken, ``left`` bytes still wait."""
        self.taken += size
        self.dry = self.dry or not left

    def read(self, now: float, left: int, least: float = 0.005):
        """Take the time since the last call into account, if it was at least
        ``least`` seconds."""
        dt = now - self.since
        if dt < least:
            return
        if not self.dry:
            r = self.taken / dt
            self.rate = r if self.rate is None else self.rate + (r - self.rate) * min(dt / 0.1, 1.0)
        self.since, self.taken, self.dry = now, 0, not left


# ------------------------------------------------------- one bearer, two ways
class _Port:
    """What the RLC entity of one way sees: it stands where a bearer with one
    way has its PDCP entity."""

    def __init__(self, split: "Splitter", way: int):
        self.split, self.way = split, way
        self.copies: dict = {}                                        # COUNT -> (PDU, arrival), sent the other way
        self.copied = 0
        self.born: float | None = None
        self.stats: dict = {}

    def next_pdu(self, now: float) -> bytes | None:
        return self.split.next_pdu(self.way, now)

    def _drop(self, count: int):
        x = self.copies.pop(count, None)
        if x is not None:
            self.copied -= len(x[0])

    def waiting(self) -> bool:
        s = self.split
        return bool(self.copies) or (s.may(self.way) and s.pdcp.waiting(s.controls(self.way)))

    def data_volume(self) -> int:
        """Bytes waiting for this way (TS 38.323 Clause 5.6)."""
        s = self.split
        return self.copied + (s.pdcp.data_volume(s.controls(self.way)) if s.may(self.way) else 0)

    def room(self) -> int:
        """The same with room for the headers."""
        n, s = self.copied + 6 * len(self.copies), self.split
        return n + s.pdcp.room(s.controls(self.way)) if s.may(self.way) else n

    def head_time(self) -> float | None:
        """Arrival time of the oldest packet that waits, or None."""
        t = self.split.pdcp.head_time() if self.split.may(self.way) else None
        first = next(iter(self.copies.values()), None)
        return t if first is None or first[1] is None else first[1] if t is None else min(t, first[1])

    def busy(self) -> bool:
        return self.waiting()

    def tick(self, now: float) -> list:
        return []

    def held(self) -> list:
        return []

    def acknowledge(self, pdu: bytes):
        self.split.pdcp.acknowledge(pdu)


class Splitter:
    """The transmitting side of a bearer with two ways (TS 38.323 Clauses
    5.2.1, 5.5, 5.6 and 5.11): one PDCP entity, from which the RLC entities
    of both ways take PDUs through ``ports``. ``rlc``: the two RLC entities,
    or None. ``duplicate``: packets go both ways; ``open``: the ways that
    work. ``stats``: PDUs and bytes given to every way."""

    def __init__(self, pdcp: PdcpEntity, path: BearerPath):
        self.pdcp, self.path = pdcp, path
        self.primary = _WAY[path.mode if path.mode in _WAY else path.primary]
        self.duplicate = path.mode == "duplicate"
        self.open = list(path.ways)
        self.ports = (_Port(self, MASTER), _Port(self, SECONDARY))
        self.rlc: list = [None, None]
        self.sent: tuple = ({}, {})                                   # COUNTs given to a way and not confirmed yet
        self.speed = _Speed()                                         # of the first way
        self.stats = dict(pdus=[0, 0], bytes=[0, 0], copies=0, recovered=0, rescued=0)
        self.on_confirmed = None                                      # called with the COUNT of a delivered PDU
        pdcp.on_confirmed = self._confirmed

    @property
    def main(self) -> int:
        """The primary way, or the other one while its radio link is
        down."""
        return self.primary if self.open[self.primary] else 1 - self.primary

    def volume(self) -> int:
        """Data that wait for their first transmission, in PDCP and in both
        RLC entities."""
        return self.pdcp.data_volume() + sum(r.fresh() for r in self.rlc if r is not None)

    def may(self, way: int) -> bool:
        """May the next data PDU go this way?"""
        if not self.open[way]:
            return False
        return self.duplicate or way == self.main or self.volume() >= self.path.threshold

    def controls(self, way: int) -> bool:
        """May the next control PDU go this way? With duplication they only
        take the primary one."""
        return self.may(way) and (way == self.main or not self.duplicate)

    def next_pdu(self, way: int, now: float) -> bytes | None:
        """The next PDU for the RLC entity of one way, or None."""
        p, port, other = self.pdcp, self.ports[way], self.ports[1 - way]
        port.born = None
        if p.control and self.controls(way):
            return p.control.popleft()
        x, wait = None, p.cfg.discard_timer
        while port.copies and x is None:
            c = next(iter(port.copies))
            pdu, port.born = port.copies[c]
            port._drop(c)
            if port.born is None or now < port.born + wait - 1e-9:
                x = c, pdu
        if x is None:
            x = p.next_data(now) if self.may(way) else None
            if x is None:
                return None
            port.born = p.born
            if self.duplicate and self.open[1 - way]:
                other.copies[x[0]] = x[1], p.born
                other.copied += len(x[1])
                self.stats["copies"] += 1
        if p.acknowledged:
            self.sent[way][x[0]] = None
        self.stats["pdus"][way] += 1
        self.stats["bytes"][way] += len(x[1])
        if way == MASTER:
            self.speed.took(len(x[1]), port.data_volume())
        return x[1]

    def _confirmed(self, count: int):
        """The receiver has a PDU: nobody needs a copy any more."""
        for way in (MASTER, SECONDARY):
            self.sent[way].pop(count, None)
            self.ports[way]._drop(count)
        if self.on_confirmed is not None:
            self.on_confirmed(count)

    def set_duplication(self, on: bool):
        """Begin or end to send every packet both ways. At the end the way
        that is not the primary one forgets its copies (Clause 5.11.2)."""
        self.duplicate = on
        if not on:
            port = self.ports[1 - self.main]
            port.copies.clear()
            port.copied = 0

    def close(self, way: int, recover: bool = True):
        """The radio link of one way has failed or ends. PDUs whose delivery
        it has not confirmed go the other way, at once or only with
        :meth:`recover`."""
        self.open[way] = False
        port = self.ports[way]
        port.copies.clear()
        port.copied = 0
        if recover:
            self.recover(way)

    def rescue(self, count: int) -> bool:
        """A PDU is stuck on the second way: a copy goes the first one, if
        that is open."""
        port, pdu = self.ports[MASTER], self.pdcp.unacked.get(count)
        if pdu is None or not self.open[MASTER] or self.duplicate or count in port.copies:
            return False
        port.copies[count] = pdu, None
        port.copied += len(pdu)
        self.stats["rescued"] += 1
        return True

    def recover(self, way: int):
        """PDCP data recovery (Clause 5.5): send again what was given to one
        way and is not confirmed."""
        lost = [c for c in self.sent[way] if c in self.pdcp.unacked]
        self.stats["recovered"] += len(lost)
        self.pdcp.recover(lost)
        self.sent[way].clear()

    def reopen(self, way: int):
        """The radio link works again."""
        self.open[way] = self.path.ways[way]

    def configure(self, path: BearerPath):
        """New rules; the ways stay open or closed."""
        self.path, self.duplicate = path, path.mode == "duplicate"
        self.primary = _WAY[path.mode if path.mode in _WAY else path.primary]


# ------------------------------------------------------- between the base stations
class _Feed:
    """The master node's end of the tunnel of a bearer: sends PDUs as long as
    the secondary node wants more (TS 38.425 Clause 5.4.2). ``flying``: COUNT
    of the PDUs that were sent and not reported -> bytes; ``again``: the same
    for PDUs sent a second time, by the number of their packet; ``since``:
    (time, COUNT) of those that the other radio has not sent yet; ``stuck``:
    those that took too long and go the first way, too."""

    def __init__(self, clock, split: Splitter, send, xn: XnLink, wake):
        self.clock, self.split, self.send, self.xn, self.want = clock, split, send, xn, xn.first
        self.wake, self.since, self.stuck, self._guarded = wake, deque(), set(), False
        self.patience, self._watched = max(2 * xn.loop, 0.05), False
        self.rate: float | None = None                                # bytes per second that the other radio takes
        self.flying: dict = {}
        self.again: dict = {}
        self.numbers: dict = {}                                       # packet number -> COUNT
        self.born: dict = {}                                          # COUNT -> arrival, with a discard timer
        self.number = self.bytes = 0
        self.ahead, self.heard = 0, 0.0                               # bytes not yet reported as sent, last report
        self.highest = -1
        self.drop: list = []                                          # COUNTs that nobody needs any more
        self.keeps = split.pdcp.acknowledged                          # reports count from what the phone has
        self.link = "up"                                              # the second way: "up", "down" or "back"
        self.stats = dict(packets=0, reports=0, lost=0, discarded=0)
        split.on_confirmed = self._confirmed

    def _confirmed(self, count: int):
        """The phone has a PDU. When it came the other way, the secondary
        node need not send its copy, except when it was stuck: such copies
        show when the radio link gets better."""
        if count in self.flying and count not in self.stuck:
            self.drop.append(count)

    def _guard(self):
        """Look again when the PDU that has waited longest at the secondary
        node should have been sent."""
        if self.since and not self._guarded:
            self._guarded = True
            self.clock.at(self.since[0][0] + self.xn.limit, self._late)

    def _late(self):
        """Has a PDU waited too long there? Then it goes the first way, with
        all before it that the phone has not confirmed."""
        now, self._guarded, last = self.clock.now, False, -1
        while self.since and now >= self.since[0][0] + self.xn.limit - 1e-9:
            last = self.since.popleft()[1]
        self.stuck.update([c for c in self.flying if c <= last and c not in self.stuck and self.split.rescue(c)])
        self._guard()
        self.pump(now)
        self.wake()

    def _sooner(self, now: float) -> bool:
        """Is the next PDU with the phone on the second way before the first
        way has sent all that waits? The secondary node goes on to send while
        its report and the PDU are on their way."""
        s, d = self.split, self.xn.delay
        if s.duplicate or s.main == SECONDARY:
            return True
        if s.speed.rate is None:
            return False
        if self.rate:
            d = max(d, self.ahead / self.rate - d - (now - self.heard))
        return s.volume() > s.speed.rate * d

    def pump(self, now: float):
        """Send what the secondary node wants."""
        port, wait = self.split.ports[SECONDARY], self.split.pdcp.cfg.discard_timer
        self.split.speed.read(now, self.split.ports[MASTER].data_volume())
        while self.born:
            c, t = next(iter(self.born.items()))
            if now < t + wait - 1e-9:
                break
            del self.born[c]
            self.drop.append(c)
        while self.bytes < self.want and not self.stuck and port.waiting() and self._sooner(now):
            pdu = port.next_pdu(now)
            if pdu is None:
                break
            c = self._count(self.split.pdcp._sn(pdu)) if pdu[0] & 0x80 else None
            f = UserData(self.number, more=port.waiting(), discard=self._blocks(), again=c is not None
                         and c <= self.highest)
            if c is not None:
                self.numbers[self.number] = c
                if f.again:
                    self.again[self.number] = len(pdu)
                else:
                    self.flying[c], self.highest = len(pdu), c
                    if self.keeps:
                        self.since.append((now, c))
                        self._guard()
                    if wait < math.inf and port.born is not None:
                        self.born[c] = port.born
                self.bytes += len(pdu)
                self.ahead += len(pdu)
            self._packet(f, pdu)
            self._watch(now)
        if self.drop:
            self._packet(UserData(self.number, more=port.waiting(), discard=self._blocks()), b"")

    def _watch(self, now: float):
        """Ask for a report when none came for a while: the last packet, or
        the report about it, may have been lost."""
        if not self._watched and (self.flying or self.again):
            self._watched = True
            self.clock.at(max(now, self.heard) + self.patience, self._ask)

    def _ask(self):
        now, self._watched = self.clock.now, False
        if (self.flying or self.again) and now >= self.heard + self.patience - 1e-9:
            self._packet(UserData(self.number, poll=True, more=self.split.ports[SECONDARY].waiting()), b"")
        self._watch(now)

    def _packet(self, f: UserData, pdu: bytes):
        self.number = (self.number + 1) & 0xFFFFFF
        self.stats["packets"] += 1
        self.send(pdu, f)

    def _blocks(self) -> list:
        """The PDUs to discard as (first SN, number) blocks."""
        out: list = []
        for c in sorted(self.drop):
            if out and out[-1][0] + out[-1][1] == c and out[-1][1] < 255:
                out[-1][1] += 1
            else:
                out.append([c, 1])
        self.stats["discarded"] += len(self.drop)
        self.drop = []
        mask = (1 << self.split.pdcp.cfg.sn_bits) - 1
        return [(c & mask, n) for c, n in out[:255]]

    def _count(self, sn: int) -> int:
        """The COUNT of a PDU near the newest one."""
        n = 1 << self.split.pdcp.cfg.sn_bits
        ref = max(self.highest, 0)
        return max(ref + ((sn - ref + n // 2) % n - n // 2), sn)

    def report(self, f: DeliveryStatus, now: float):
        """A report of the secondary node arrived."""
        self.stats["reports"] += 1
        self.want, self.rate, self.heard = f.buffer, f.rate or self.rate, now
        p = self.split.pdcp
        for a, b in f.lost:                                           # first: later PDUs count as "in sequence" too
            lost = [self.numbers.pop(n) for n in range(a, b + 1) if n in self.numbers]
            self.stats["lost"] += len(lost)
            for n in range(a, b + 1):
                self.bytes -= self.again.pop(n, 0)
            for c in lost:
                self._gone(c)
            if self.keeps:
                p.recover(lost)
        if self.keeps:
            up = -1 if f.delivered is None else self._count(f.delivered)
            got = [c for c in self.flying if c <= up]
            for a, b in f.beyond:
                got += [c for c in range(self._count(a), self._count(b) + 1) if c in self.flying]
        else:
            up = -1 if f.sent is None else self._count(f.sent)
            got = [c for c in self.flying if c <= up]
        for c in got:
            self._gone(c)
            if self.keeps:
                p.confirm(c)
        x = f.delivered_again if self.keeps else f.sent_again
        if x is not None and self.again:
            c = self._count(x)
            last = max((n for n in self.again if self.numbers.get(n) == c), default=-1)
            for n in [n for n in self.again if n <= last]:
                self.bytes -= self.again.pop(n)
                if self.keeps:
                    p.confirm(self.numbers.pop(n))
        up = -1 if f.sent is None else self._count(f.sent)
        self.ahead = sum(n for c, n in self.flying.items() if c > up) + sum(self.again.values())
        while self.since and self.since[0][1] <= up:
            self.since.popleft()
        self.stuck = {c for c in self.stuck if c > up}
        if (f.cause == 1 and self.link != "down") or (f.cause == 2 and self.link == "up"):
            self.interrupt()                                          # also when only the end of an outage is reported
        if f.cause == 2 and self.link == "down":
            self.split.reopen(SECONDARY)
            self.link = "back"
        elif f.cause is None and self.link == "back":                 # the last repetition is over
            self.link = "up"
        self.pump(now)

    def interrupt(self):
        """The second way does not work for now: what is on it goes the
        first one."""
        self.link = "down"
        self.split.close(SECONDARY)
        self.forget()

    def _gone(self, count: int):
        self.bytes -= self.flying.pop(count, 0)
        self.born.pop(count, None)
        self.stuck.discard(count)

    def forget(self):
        """Nothing that was sent will be reported any more."""
        self.flying.clear()
        self.again.clear()
        self.numbers.clear()
        self.born.clear()
        self.since.clear()
        self.stuck.clear()
        self.bytes, self.ahead, self.drop = 0, 0, []


class _Relay:
    """The secondary node's end of the tunnel of a bearer: the PDUs that wait
    for the RLC entity, and the reports about them. It stands where a bearer
    with one way has its PDCP entity."""
    acknowledged = False

    def __init__(self, clock, xn: XnLink, sn_bits: int, keeps: bool, up, report):
        self.clock, self.xn, self.keeps = clock, xn, keeps
        self.sn_bits = sn_bits
        self.up, self.send = up, report                               # uplink PDUs and reports go to the master node
        self.queue: deque = deque()                                   # (entry, PDU, arrival)
        self.queued = self.flying = 0                                 # bytes that wait, and in the RLC entity
        self.entries: dict = {}                                       # SN -> entry [SN, delivered, bytes, state]
        self.order: tuple = (deque(), deque())                        # new PDUs, PDUs sent again
        self.sent: list = [None, None]
        self.done: list = [None, None]
        self.next = 0
        self.lost: list = []                                          # [first, last, reports that will still say so]
        self.polled: tuple | None = None
        self.more = self._due = False
        self.speed, self.want = _Speed(), xn.first
        self.last = 0.0
        self.born: float | None = None
        self.stats: dict = {}
        self.cause, self._says = 0, 0                                 # radio link outage or resume, reports about it
        self.down = self.cut = False                                  # cut: the queue was emptied by the master node

    # -- the PDCP entity's place ----------------------------------------------
    def next_pdu(self, now: float) -> bytes | None:
        while self.queue:
            e, pdu, self.born = self.queue.popleft()
            if e is not None and e[3] == "dropped":
                continue
            self.queued -= len(pdu)
            self.speed.took(len(pdu), self.queued)
            if e is not None:
                e[3] = "sent"
                self.sent[e[4]] = e[0]
                if self.keeps:
                    self.flying += e[2]
            self._soon()
            return pdu
        return None

    def waiting(self) -> bool:
        return self.queued > 0

    def busy(self) -> bool:
        return self.queued > 0

    def data_volume(self) -> int:
        return self.queued

    def room(self) -> int:
        return self.queued + 6 * len(self.queue)

    def head_time(self) -> float | None:
        return self.queue[0][2] if self.queued else None

    def tick(self, now: float) -> list:
        return []

    def held(self) -> list:
        return []

    def receive(self, pdu: bytes, now: float) -> list:
        self.up(pdu)
        return []

    def acknowledge(self, pdu: bytes):
        """The phone has a PDU."""
        e = self.entries.get(self._sn(pdu)) if pdu[0] & 0x80 else None
        if e is not None and not e[1]:
            e[1] = True
            self.flying -= e[2]
            self._soon()

    def _sn(self, pdu: bytes) -> int:
        return (pdu[0] & 0x0F) << 8 | pdu[1] if self.sn_bits == 12 else (pdu[0] & 3) << 16 | pdu[1] << 8 | pdu[2]

    # -- the tunnel -------------------------------------------------------------
    def arrive(self, f: UserData, pdu: bytes):
        """A packet from the master node."""
        now = self.clock.now
        if f.number != self.next:
            self.lost.append([self.next, (f.number - 1) & 0xFFFFFF, 3])                 # a report may get lost, too
            self._soon()
        self.next = (f.number + 1) & 0xFFFFFF
        if f.poll:
            self.polled = f.number, now
            self._soon()
        self.more = f.more
        mask = (1 << self.sn_bits) - 1
        for sn, n in f.discard:
            for i in range(n):
                self._discard((sn + i) & mask)
        if self.down or not pdu:
            return
        e = None
        if pdu[0] & 0x80:
            e = [self._sn(pdu), False, len(pdu), "waits", int(f.again)]
            self.entries[e[0]] = e
            self.order[e[4]].append(e)
        self.queue.append((e, pdu, now))
        self.queued += len(pdu)
        self.cut = False

    def _discard(self, sn: int):
        """The phone has a PDU already, or it is too late for it."""
        e = self.entries.get(sn)
        if e is not None and e[3] == "waits":
            e[1], e[3] = True, "dropped"
            self.queued -= e[2]
            self.cut = not self.queued
            self._soon()

    def _soon(self):
        """There is something to report."""
        if not self._due:
            self._due = True
            self.clock.at(max(self.clock.now, self.last + self.xn.report), self._report)

    def _wanted(self, now: float) -> int:
        """Bytes that the master node may have on the way, counted from the
        last PDU of the report (see :class:`XnLink`), with those that the RLC
        entity holds."""
        x, v = self.xn, self.speed
        if v.dry:
            if self.more and not self.cut:
                self.want *= 2 ** min((now - v.since) / x.loop, 1.0)
            v.read(now, self.queued, 0.0)
        else:
            v.read(now, self.queued)
            if v.rate is not None:
                self.want = v.rate * x.loop
        self.want = min(max(self.want, 3000.0), x.most)
        return int(self.want) + self.flying

    def _report(self):
        now, self._due = self.clock.now, False
        self.last = now
        for k, q in enumerate(self.order):
            while q and (q[0][1] if self.keeps else q[0][3] != "waits"):
                e = q.popleft()
                self.done[k] = e[0]
                if self.entries.get(e[0]) is e:
                    del self.entries[e[0]]
        f = DeliveryStatus(0 if self.down else self._wanted(now), sent=self.sent[0], sent_again=self.sent[1],
                           lost=[(a, b) for a, b, _ in self.lost[:255]], cause=self.cause if self._says else None)
        self._says = max(self._says - 1, 0)
        if self.polled is not None:
            f.polled, f.held, self.polled = self.polled[0], now - self.polled[1], None
        if self.speed.rate:
            f.rate = min(int(self.speed.rate), 0xFFFFFFFF)
        if self.keeps:
            f.delivered, f.delivered_again, f.beyond = self.done[0], self.done[1], self._beyond()
        elif self.done[0] is not None:                                # discarded ones count as sent
            f.sent = self.done[0]
        self.lost = [[a, b, k - (i < 255)] for i, (a, b, k) in enumerate(self.lost) if k > 1 or i >= 255]
        self.send(f)
        if self._says:                                                # this report may get lost
            self._soon()

    def _beyond(self) -> list:
        """What the phone has behind a gap: (first, last) SNs of PDUs that
        were sent one after the other."""
        out, mask = [], (1 << self.sn_bits) - 1
        for e in self.order[0]:
            if not e[1]:
                continue
            if out and (out[-1][1] + 1) & mask == e[0]:
                out[-1][1] = e[0]
            elif len(out) < 255:
                out.append([e[0], e[0]])
        return [tuple(x) for x in out]

    def outage(self, down: bool):
        """The radio link of the phone has failed, or works again; the next
        three reports say so."""
        self.down, self.cause, self._says = down, 1 if down else 2, 3
        if down:
            self.queue.clear()
            self.entries.clear()
            self.order[0].clear()
            self.order[1].clear()
            self.queued = self.flying = 0
        else:
            self.speed, self.want = _Speed(), self.xn.first
        self._soon()


# --------------------------------------------------------------------- two radios
class _First(StackDriver):
    """The protocol stacks at the master node, with PDCP and all above."""

    def __init__(self, pair: "DualConnectivity", *a, **kw):
        self.pair = pair
        super().__init__(*a, **kw)

    def _enters(self, u, d, flow, packet, arrival):
        super()._enters(u, d, flow, packet, arrival)
        self.pair._wake(u)

    def _wanted(self, u, t):
        for feed in self.pair.feeds[u].values():
            feed.pump(t)
        return super()._wanted(u, t)

    def _received(self, way, u, pdu, order):
        super()._received(way, u, pdu, order)
        self.pair._wake(u)

    def next_event(self) -> float:
        return self.pair._next_event()


class Follower:
    """What the protocol stacks at the secondary node, RLC and MAC, have in
    common: they share the clock and the events of the first driver."""

    def __init__(self, pair: "DualConnectivity", first: _First, *a, **kw):
        self.pair, self.leader = pair, first
        super().__init__(None, None, first.n_users, *a[3:], **kw)
        self.bearers = first.bearers

    now = property(lambda self: self.leader.now, lambda self, t: setattr(self.leader, "now", t))

    def _make_stack(self, u, mac, sdap):
        return UserStack(self.leader.bearers, None, mac, connect=False)

    def at(self, time, action):
        self.leader.at(time, action)

    def _until(self, t):
        self.leader._until(t)

    def _attempt(self, d, u, segs, t_end, ok):
        super()._attempt(d, u, segs, t_end, ok)
        if segs[2] == self.epoch[u]:
            self.pair._tried(u, t_end, ok)

    def _delivered(self, d, u, segs, t_done):
        self.leader.at(t_done + self.rx_delay, lambda: self._decoded(d, u, segs))

    def _decoded(self, d, u, segs):
        if segs[2] == self.epoch[u]:                                  # the radio link has not failed since then
            self._received(d, u, segs[0], segs[1])
            self.pair._wake(u)

    def next_event(self) -> float:
        return self.pair._next_event()


class _Second(Follower, StackDriver):
    """The protocol stacks at a secondary node that is there all the time."""


class _Phone(_Port):
    """The second way at the phone: what it receives goes to the PDCP entity
    that both ways share."""

    def receive(self, pdu: bytes, now: float) -> list:
        self.arrived(pdu, now)
        return []


@dataclass
class DualConnectivity:
    """Phones that are connected to two base stations.

    ``master`` and ``secondary``: the two radios, each a
    :class:`propagon.stack.ProtocolBench` or a
    :class:`propagon.stack.DriveTest`, of the same length with the same
    number of users; the traffic, the apps and everything else that is above
    PDCP belong to the first. ``path``: the :class:`BearerPath` of the
    bearers, one for all or by 5QI (bearers without one use only the
    master node); ``xn``: :class:`XnLink`, the link between the two;
    ``actions``: (time in s, function) pairs, every function is called at its
    time with this object, for example to call :meth:`duplicate` or
    :meth:`outage`.

    The phones are connected to the master node from the start and stay
    there (``control=None``). Without ``control`` they also have the second
    base station all the time. With a :class:`ControlConfig` there, the
    network adds one of its cells when a phone reports it (event A4),
    changes it (A3) and releases it (A2, or when the radio link fails), with
    RRC messages on SRB1 of the master node; see
    :mod:`propagon.stack.scg`. Bearers with the mode ``"secondary"`` then use
    the master node as long as there is no other."""
    master: object
    secondary: object
    path: object = field(default_factory=BearerPath)
    xn: XnLink = field(default_factory=XnLink)
    actions: list = field(default_factory=list)

    def __post_init__(self):
        a, b = self.master, self.secondary
        if a.n_users != b.n_users or abs(a.duration - b.duration) > 1e-9:
            raise ValueError("both radios need the same number of users and the same duration")
        if b.traffic is not None or b.apps:
            raise ValueError("the traffic and the apps belong to the first radio")
        if a.control is not None:
            raise ValueError("phones are connected to the master node from the start, give it control=None")

    # -- set up -----------------------------------------------------------------
    def _path(self, b) -> BearerPath:
        return self.path if isinstance(self.path, BearerPath) else self.path.get(b.qos.value, BearerPath("master"))

    def _connect(self):
        """Give the bearers their second way."""
        first = self.first
        self.splits: list = [{"DL": {}, "UL": {}} for _ in first.stacks]
        self.feeds: list = [{} for _ in first.stacks]
        self.relays: list = [{} for _ in first.stacks]
        self.log: list = []
        x, seed = self.xn, 0 if self.master.seed is None else self.master.seed
        self.wires = tuple(Wire(first, self._crossed, x.delay, x.jitter, x.loss, x.rate, seed=[seed, 77, k])
                           for k in range(2))
        self._ident = counter(1)
        self._tunnels: dict = {}                                      # endpoint -> function (frame, PDU)
        self._fails: list = [None] * len(first.stacks)                # when a block failed, none got through since
        self._mute = [False] * len(first.stacks)                      # the secondary node has reported an outage
        for u, s in enumerate(first.stacks):
            s.element = partial(self._element, u)
            if self.controlled:
                for end in ("DL", "UL"):
                    s.configure(end, signalling_bearer(1))
                s.control = partial(self._signal, u)
                continue
            for b, path in self.plan():
                for end in ("DL", "UL"):
                    self.add(u, end, b, path)

    @property
    def controlled(self) -> bool:
        """Does the network add and release the second base station?"""
        return self.secondary.control is not None

    def plan(self) -> list:
        """(bearer as the secondary node has it, :class:`BearerPath` with a
        time for reordering) for every bearer with two ways."""
        out, x = [], self.xn
        for b, own in zip(radio_bearers(self.first.bearers), self.first.bearers):
            path = self._path(own)
            if not path.ways[SECONDARY]:
                continue
            wait = path.t_reordering
            if wait is None:
                wait = b.pdcp.t_reordering + x.delay + (0.0 if path.mode == "duplicate" else x.hold + x.report)
            path = replace(path, t_reordering=wait)
            if self.controlled and path.mode == "secondary":
                path = replace(path, mode="split", primary="secondary", threshold=math.inf)
            out.append((replace(b, rlc=path.rlc or b.rlc), path))
        return out

    # -- the second way of a bearer -----------------------------------------------
    def add(self, u: int, end: str, b, path: BearerPath, on_failure=None, ready: bool = True):
        """One end of a bearer, ``"DL"`` (network) or ``"UL"`` (phone), gets
        its second way. ``on_failure``: as for
        :meth:`propagon.stack.UserStack.configure`; ``ready``: it can be used
        at once, not only after :meth:`go_on`."""
        s, k = self.first.stacks[u], b.lcid
        p, r = s.pdcp[end][k], s.rlc[end][k]
        if end == "DL" and path.threshold < math.inf:
            path = replace(path, threshold=0.0)
        p.cfg = replace(p.cfg, t_reordering=path.t_reordering)
        split = self.splits[u][end].get(k)
        if split is None:
            split = self.splits[u][end][k] = Splitter(p, path)
            split.rlc[MASTER], r.source = r, split.ports[MASTER]
            (self._tunnel if end == "DL" else self._antenna)(u, b, split)
        else:
            split.configure(path)
        if end == "UL":
            self.second.stacks[u].configure("UL", b, on_failure=on_failure, upper=split.ports[SECONDARY])
            split.rlc[SECONDARY] = self.second.stacks[u].rlc["UL"][k]
        else:
            self.second.stacks[u].configure("DL", b, on_failure=on_failure, upper=self.relays[u][k])
        if not ready:
            split.open[SECONDARY] = False
            if end == "DL":
                self.feeds[u][k].link, self.relays[u][k].down = "down", True

    def _tunnel(self, u: int, b, split: Splitter):
        """The downlink of a bearer: a queue in the secondary node, and the
        tunnel to it."""
        k, first = b.lcid, self.first
        down, up = 2 * (u << 8 | k), 2 * (u << 8 | k) + 1             # tunnel endpoints
        feed = self.feeds[u][k] = _Feed(first, split, partial(self._cross, SECONDARY, down), self.xn,
                                                partial(self._wake, u))
        relay = self.relays[u][k] = _Relay(first, self.xn, split.pdcp.cfg.sn_bits, b.rlc.mode == "AM",
                                           lambda pdu: self._cross(MASTER, up, pdu, None),
                                           lambda f: self._cross(MASTER, up, b"", f))

        def at_secondary(f, pdu):
            relay.arrive(f, pdu)
            self._wake(u)

        def at_master(f, pdu):
            if f is not None:
                feed.report(f, first.now)
            if pdu:
                self._arrived(u, "UL", k, pdu, first.now)
            self._wake(u)
        self._tunnels[down], self._tunnels[up] = at_secondary, at_master

    def _antenna(self, u: int, b, split: Splitter):
        """The phone's end of the second way of a bearer."""
        port = _Phone(split, SECONDARY)
        port.arrived = partial(self._arrived, u, "DL", b.lcid)
        split.ports = (split.ports[MASTER], port)

    def drop(self, u: int, end: str, paths: dict):
        """One end of all bearers of a phone loses its second way.
        ``paths``: name of a bearer -> its new :class:`BearerPath`, of which
        the time for reordering counts."""
        t = self.second.stacks[u]
        self.interrupt(u, end)
        t.release(end, list(t.rlc[end]), self.first.now)
        for k, split in self.splits[u][end].items():
            split.rlc[SECONDARY] = None
            split.pdcp.cfg = replace(split.pdcp.cfg, t_reordering=paths[f"DRB{k - 3}"].t_reordering)

    def interrupt(self, u: int, end: str, recover: bool = True):
        """One end stops to use the second way of a phone, whose RLC entities
        begin anew. ``recover``: what it has not confirmed goes the first
        way, and the phone says what it has (statusReportRequired)."""
        for r in self.second.stacks[u].rlc[end].values():
            r.reestablish()
        if end == "UL":
            for split in self.splits[u]["UL"].values():
                split.close(SECONDARY, recover)
                if recover and split.pdcp.acknowledged:
                    split.pdcp.send_status_report()
        else:
            for k, feed in self.feeds[u].items():
                feed.interrupt()
                self.relays[u][k].outage(True)
            self._fails[u], self._mute[u] = None, False
        self._wake(u)

    def hold(self, u: int):
        """The phone is about to leave the second way: the master node sends
        nothing new to the secondary node, and it tells the phone what it
        has, which the phone then need not send again."""
        for feed in self.feeds[u].values():
            feed.link = "down"
            feed.split.close(SECONDARY, recover=False)
            if feed.split.pdcp.acknowledged:
                feed.split.pdcp.send_status_report()
        self._wake(u)

    def go_on(self, u: int, end: str):
        """One end can use the second way of a phone (again)."""
        if end == "UL":
            for split in self.splits[u]["UL"].values():
                split.reopen(SECONDARY)
        else:
            for relay in self.relays[u].values():
                relay.outage(False)
        self._wake(u)

    def _signal(self, u: int, d: str, lcid: int, message: bytes, now: float):
        """A message on the signalling bearer of the master node."""
        self.second.links[u].control(d, lcid, message, now)

    # -- while it runs ----------------------------------------------------------------
    def _wake(self, u: int):
        self.first._busy.add(u)
        self.second._busy.add(u)

    def _arrived(self, u: int, d: str, lcid: int, pdu: bytes, now: float):
        """A PDU of direction ``d`` that came the second way reaches the PDCP
        entity."""
        s = self.first.stacks[u]
        p = s.pdcp["UL" if d == "DL" else "DL"][lcid]
        s._up(d, lcid, p.receive(pdu, now), now)
        self._wake(u)

    def _cross(self, to: int, tunnel: int, pdu: bytes, frame):
        """Send a packet to the other base station."""
        p = udp_packet(_NODES[1 - to], GTP_PORT, _NODES[to], GTP_PORT, gtp_packet(tunnel, pdu, frame),
                       ident=next(self._ident) & 0xFFFF)
        if self.xn.capture:
            self.log.append((self.first.now, p))
        self.wires[to].send(p)

    def _crossed(self, packet: bytes):
        tunnel, pdu, frame = read_gtp(packet[_UDP_IP:])
        self._tunnels[tunnel](frame, pdu)

    def _next_event(self) -> float:
        if not (self.first._quiet() and self.second._quiet()) or any(
                r.waiting[d] for r in (self.master, self.secondary) for d in ("DL", "UL")):
            return 0.0
        return StackDriver.next_event(self.first)

    def _element(self, u: int, d: str, lcid: int, body: bytes, now: float):
        """A MAC control element arrived."""
        if d == "DL" and lcid == LCID.DUPLICATION:
            for i, k in enumerate(self._duplicated(u)):
                self.splits[u]["UL"][k].set_duplication(bool(body[0] >> i & 1))
            self._wake(u)

    def _duplicated(self, u: int) -> list:
        """The bearers that can be duplicated, as the control element counts
        them."""
        return [k for k, s in sorted(self.splits[u]["UL"].items()) if s.path.mode in ("split", "duplicate")]

    def duplicate(self, user: int, five_qi: int | None = None, on: bool = True):
        """Begin or end to send every packet of a phone both ways, on all its
        bearers with two ways or on that of one 5QI. The network does so at
        once in the downlink and tells the phone with a MAC control element
        (TS 38.321 Clause 6.1.3.11)."""
        bits, now = 0, self.first.now
        for i, k in enumerate(self._duplicated(user)):
            split = self.splits[user]["DL"][k]
            if five_qi is None or self.first.bearers[k - 4].qos.value == five_qi:
                split.set_duplication(on)
                self.feeds[user][k].pump(now)
            bits |= split.duplicate << i
        self.first.stacks[user].elements.append((LCID.DUPLICATION, bytes([bits])))
        self._wake(user)

    def _tried(self, u: int, t: float, ok: bool):
        """The secondary node learns with every transport block whether its
        radio link to a phone works. When it does not, it reports an outage
        (TS 38.425 Clause 5.4.2.1) and looks for the phone from time to
        time."""
        if self._mute[u]:
            return
        if ok:
            self._fails[u] = None
        elif self._fails[u] is None:
            self._fails[u] = t
        elif t - self._fails[u] >= self.xn.outage:
            self._mute[u] = token = object()
            for relay in self.relays[u].values():
                relay.outage(True)
            if self.controlled:
                self.second.links[u].network.unreachable()

            def look():
                if self._mute[u] is not token:
                    return
                if self.secondary.reaches(u):
                    self._fails[u], self._mute[u] = None, False
                    self.go_on(u, "DL")
                    if self.controlled:
                        self.second.links[u].network.unreachable(False)
                else:
                    self.first.at(self.first.now + 0.010, look)
            self.first.at(t + 0.010, look)

    def outage(self, user: int, down: bool = True):
        """The radio link between a phone and the secondary node has failed,
        or works again: the phone stops to use it at once, and the secondary
        node tells the master node."""
        if self.controlled:
            raise ValueError("the radio decides when a controlled second base station is there")
        self._fails[user], self._mute[user] = None, False
        t = self.second.stacks[user]
        for k, relay in self.relays[user].items():
            for d in ("DL", "UL"):
                t.rlc[d][k].reestablish()
            relay.outage(down)
            split = self.splits[user]["UL"][k]
            (split.close if down else split.reopen)(SECONDARY)
        if down:
            self.second.epoch[user] += 1                              # what HARQ still holds is void
            self.second.views[user], self.second._events[user] = UplinkView(self.second.sr_grant), []
            t.ue_mac.reset()
        self._wake(user)

    def run(self) -> "DualResult":
        """Simulate both radios on one clock."""
        a, b = self.master, self.secondary
        from .scg import ScgDriver
        self.first = a._stacks(partial(_First, self))
        self.second = b._stacks(partial(ScgDriver if self.controlled else _Second, self, self.first))
        self._connect()
        slots, inf = (a._slots(self.first), b._slots(self.second)), math.inf
        times = [next(s, inf) for s in slots]
        for when, what in self.actions:
            self.first.at(when, lambda what=what: what(self))
        while min(times) < inf:
            k = int(times[1] < times[0])
            times[k] = next(slots[k], inf)
        r = b._result(self.second, b._finish(self.second))
        own = a._result(self.first, a._finish(self.first))
        return DualResult(own.driver, own.duration, own.use, pair=self, own=own, second=r)


@dataclass
class DualResult(StackResult):
    """What phones with two base stations did: a :class:`StackResult` of the
    apps and the traffic, with ``use`` for the master node. ``pair``: the
    :class:`DualConnectivity`; ``own`` and ``second``: what the radios of the
    master and of the secondary node would return alone, each a
    :class:`StackResult` or :class:`propagon.stack.DriveResult`. The messages
    and moves of a controlled second base station are those of ``second``."""
    pair: DualConnectivity | None = None
    own: StackResult | None = None
    second: StackResult | None = None

    def _control(self):
        return self.second._control()

    def ways(self, user: int | None = None) -> dict:
        """Bytes of PDCP PDUs that went every way, by direction."""
        out = {}
        for d in ("DL", "UL"):
            n = [0, 0]
            for u, s in enumerate(self.driver.stacks):
                if user is not None and u != user:
                    continue
                for k, r in s.rlc[d].items():
                    split = self.pair.splits[u][d].get(k)
                    x = split.stats["bytes"] if split is not None else [r.stats["tx_bytes"], 0]
                    n = [n[0] + x[0], n[1] + x[1]]
            out[d] = dict(master=n[0], secondary=n[1])
        return out

    def xn(self) -> dict:
        """What crossed the link between the base stations: packets and bytes
        with all headers, to the secondary and to the master node, and what
        the ends of the tunnels counted."""
        p = self.pair
        out = {"to secondary": dict(p.wires[SECONDARY].stats), "to master": dict(p.wires[MASTER].stats)}
        t: dict = {}
        for feeds in p.feeds:
            for f in feeds.values():
                for k, v in f.stats.items():
                    t[k] = t.get(k, 0) + v
        return dict(out, tunnels=t)

    def summary(self) -> dict:
        return dict(super().summary(), second_use=self.second.use, ways=self.ways(), xn=self.xn())


def write_xn_pcap(path, result: DualResult) -> int:
    """Write the packets between the two base stations to a pcap file, for a
    run with ``XnLink(capture=True)``. Wireshark decodes the tunnels and the
    frames in them. Returns the number of packets."""
    if not result.pair.log:
        raise ValueError("run with XnLink(capture=True)")
    return _write(path, result.pair.log, 101)
