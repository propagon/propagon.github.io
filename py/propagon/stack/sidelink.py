"""Devices that talk to each other directly: a simulation of the NR sidelink,
slot by slot.

There is no base station. Every device finds its resources by itself
(Mode 2, :mod:`propagon.stack.mode2`): it reads the control messages of the
others, leaves out what they have reserved, picks at random among the rest
and announces its next transmissions in turn. Two devices can still pick the
same resource, a device that sends cannot listen, and far away the signal is
too weak: the simulation counts who gets what, when, and why not.

* :class:`Messages`: what the devices send: to everybody, to a group or to
  one other device, with or without confirmations;
* :class:`Sidelink`: the simulation, with the radio of
  :mod:`propagon.stack.v2x`;
* :class:`SidelinkRun`: its results, with the measures of TR 37.885 V15.3.0
  Clause 6.1.6.

    >>> r = Sidelink(HighwayChannel(), Messages(size=300, period=0.1)).run(3.0)
    >>> r.prr_at(310)

Apps can run between two devices as well (:mod:`propagon.stack.peer`):

    >>> Sidelink(DeviceChannel([0, 40]), apps=[Download(size=5e6, user=0, peer=1)])

Every transmission carries real control information, whose bits set its size
and its chance to be read. Not simulated: synchronization signals, the set-up
of keys between devices, power control, sleeping devices with partial
sensing, and devices that coordinate their choices.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .internet import EventClock
from .mode2 import Candidates, LoadMeter, SensingLog, free_resources, reselection_counter, selection_window
from .pc5 import ResourcePool, Sci1, Sci2, TxSettings, zone_distance, zone_id
from .peer import PeerConfig, _Radio
from .tables import pqi, sl_tables
from .v2x import (Air, DeviceChannel, HighwayChannel, SidelinkRadio, block_error, control_error, effective_sinr,
                  mcs)

__all__ = ["Messages", "Sidelink", "SidelinkRun", "Sent"]

REASONS = ("received", "own transmission", "interference", "weak signal", "not sent")
_EVM = {2: "QPSK", 4: "16QAM", 6: "64QAM", 8: "256QAM"}
_GROUP = 0x500000                                                     # Layer-2 identities of groups
_SDU_HEAD = 2 + 1                                                     # PDCP with a 12-bit SN, RLC with a 6-bit SN


# ----------------------------------------------------------------- what is sent
@dataclass(kw_only=True)
class Messages:
    """Messages that devices send again and again.

    ``size``: bytes, one number or several; ``share``: their probabilities
    (None: all alike); ``pattern``: they come in turn, from a random one on.
    ``period``: time between two messages (s), to which an exponentially
    distributed time with the mean ``random`` is added. ``senders``: the share
    of the devices that send (0 to 1), a list of their numbers, or None: all.

    ``cast``: ``"broadcast"`` (for everybody), ``"groupcast"`` or
    ``"unicast"``. ``groups``: lists of devices; each one sends to the others
    of its list, or in a unicast the first one to the second. ``within``:
    instead of groups, a unicast goes to one device drawn at the start among
    those within this distance (m), a groupcast to all that are within it.

    ``feedback``: None (every message is sent ``attempts`` times),
    ``"ack"`` (every receiver confirms, the sender repeats until all have it)
    or ``"nack"`` (receivers within ``range_m`` complain when they miss it);
    the pool needs a feedback channel for it.

    ``priority``: 1 (most urgent) to 8, ``budget``: time in which a message
    must have been sent (s), by default its period; ``qos``: a PC5 QoS
    identifier that gives both. ``repeat``: reserve the same resources for the
    next messages (default: when the time between them is constant and one of
    the periods of the pool); ``attempts``: transmissions of a message at
    most, by default as in :class:`TxSettings`. Devices begin at random times
    between ``start`` and ``start + spread`` (s), so that everyone has heard
    those that were there before."""
    size: object = 300
    share: tuple | None = None
    pattern: bool = False
    period: float = 0.1
    random: float = 0.0
    senders: object = None
    cast: str = "broadcast"
    groups: tuple | None = None
    within: float | None = None
    feedback: str | None = None
    range_m: int = 320
    qos: int | None = None
    priority: int | None = None
    budget: float | None = None
    repeat: bool | None = None
    attempts: int | None = None
    start: float = 0.0
    spread: float = 1.0
    name: str = "messages"

    def __post_init__(self):
        if self.cast not in ("broadcast", "groupcast", "unicast") or self.feedback not in (None, "ack", "nack"):
            raise ValueError('cast: "broadcast", "groupcast" or "unicast"; feedback: None, "ack" or "nack"')
        if self.cast == "broadcast" and self.feedback or self.cast == "unicast" and self.feedback == "nack":
            raise ValueError("a broadcast has no feedback, and in a unicast the receiver confirms everything")
        if self.cast != "broadcast" and self.groups is None and self.within is None:
            raise ValueError("say who receives: groups, or within a distance")
        if self.feedback == "ack" and self.cast == "groupcast" and self.groups is None:
            raise ValueError("only the members of a group that is known can all confirm")
        q = pqi(self.qos) if self.qos is not None else None
        if self.priority is None:
            self.priority = q.priority if q else 3
        if self.budget is None:
            self.budget = q.pdb_s if q else self.period
        self.sizes = np.atleast_1d(np.asarray(self.size, int))

    @classmethod
    def study(cls, model: str, **changes) -> "Messages":
        """A traffic model of TR 37.885 Clause 6.1.5: ``"periodic 1"`` to
        ``"periodic 3"``, ``"aperiodic 1"`` or ``"aperiodic 2"``; the budget
        is its latency."""
        t = sl_tables()["traffic"][model]
        base = dict(size=tuple(t["sizes"]), share=t.get("share"), pattern=t.get("pattern", False),
                    period=t["interval_ms"] / 1e3, random=t["random_ms"] / 1e3, budget=t["latency_ms"] / 1e3,
                    name=model)
        return cls(**{**base, **changes})


class _Packet:
    __slots__ = ("stream", "born", "size", "last", "left", "rest", "arrived", "distance", "cause", "meant", "sent")


class _Stream:
    """The messages of one device."""
    link = None                                                       # it is not part of a connection

    def __init__(self, sim, kind: Messages, device: int, number: int, members=(), target=None):
        self.sim, self.kind, self.device, self.number = sim, kind, device, number
        self.priority, self.cast, self.feedback = kind.priority, kind.cast, kind.feedback
        self.settings, self.attempts = sim.settings, kind.attempts or sim.settings.attempts
        self.members, self.target = members, target
        self.grant = None
        self.queue: deque = deque()
        self.rng = np.random.default_rng([*sim.seed, 5, number])
        self._turn = int(self.rng.integers(len(kind.sizes)))
        ms = 1e3 * kind.period
        fits = kind.random == 0 and round(ms) in sim.pool.periods_ms and abs(ms - round(ms)) < 1e-9
        if kind.repeat and not fits:
            raise ValueError(f"the pool has no reservation period of {ms:g} ms")
        self.period_ms = round(ms) if fits and kind.repeat is not False else 0
        if self.cast == "broadcast":
            self.destination = 0xFFFFFF
        else:
            self.destination = target if target is not None else _GROUP + number if not members else _GROUP + members[0]
        first = kind.start + float(self.rng.random()) * max(kind.spread, kind.period + kind.random)
        sim.clock.at(first, self._arrive)

    def _size(self) -> int:
        k, s = self.kind, self.kind.sizes
        if k.pattern:
            self._turn += 1
            return int(s[self._turn % len(s)])
        return int(s[0] if len(s) == 1 else self.rng.choice(s, p=k.share))

    def _arrive(self):
        sim, k = self.sim, self.kind
        p, now = _Packet(), sim.clock.now
        p.stream, p.born, p.size = self, now, self._size()
        p.left = p.size + _SDU_HEAD - 1                                # what RLC has to carry
        p.last = sim.index(now + k.budget - sim.pool.slot_s + 1e-9) - 1      # the last slot that ends in time
        p.distance = sim.channel.distance[self.device].astype(np.float32)
        p.meant = self.receivers()
        p.rest = None
        p.arrived, p.cause, p.sent = None, None, math.inf
        sim.packets.append(p)
        self.queue.append(p)
        wait = k.period + (self.rng.exponential(k.random) if k.random else 0.0)
        sim.clock.at(now + wait, self._arrive)
        sim.request(self, p)

    def receivers(self) -> np.ndarray:
        """Who the messages are for now."""
        n, u = self.sim.channel.n, self.device
        if self.cast == "broadcast":
            return np.delete(np.arange(n), u)
        if self.target is not None:
            return np.array([self.target])
        if self.members:
            return np.array([m for m in self.members if m != u])
        d = self.sim.channel.distance[u].copy()
        d[u] = math.inf
        return np.flatnonzero(d <= self.kind.within)

    # -- called by the MAC layer --------------------------------------------------
    @staticmethod
    def meant(content) -> np.ndarray:
        """The receivers of a block."""
        return content[0][0].meant

    def rank(self, content) -> int:
        """The priority of a block."""
        return self.priority

    def top(self, length: int) -> int:
        """The highest MCS that may be used."""
        return self.settings.mcs[1]

    def again(self, block) -> bool:
        """Another attempt, beyond those for which there are resources?"""
        return False

    def repeat(self, length: int):
        """A block that takes the place of a new one."""

    def _expire(self, slot: int):
        while self.queue and self.queue[0].last < slot:
            self.queue.popleft()

    @staticmethod
    def _room(n: int) -> int:
        """Bytes of a MAC PDU for an SDU of ``n`` bytes."""
        return n + (2 if n < 256 else 3)

    def largest(self) -> int:
        """Bytes that a transport block needs for the largest message."""
        return 4 + self._room(int(self.kind.sizes.max()) + _SDU_HEAD)

    def need(self, packet) -> int:
        """Bytes that a transport block needs for this message."""
        return 4 + self._room(packet.left + 1)

    def waiting(self, slot: int, length: int = 0) -> int:
        """Bytes of a transport block that takes all messages."""
        self._expire(slot)
        return 4 + sum(self._room(p.left + 1) for p in self.queue) if self.queue else 0

    def fill(self, size: int, slot: int, t: float) -> list:
        """The next messages for a transport block of ``size`` bytes, as
        [(message, bytes)]; one that is too long for any block is cut."""
        room, out = size - 4, []
        while self.queue:
            p = self.queue[0]
            if out and not np.array_equal(p.meant, out[0][0].meant):
                break
            head = 1 if p.left == p.size + _SDU_HEAD - 1 else 3        # a later segment has an offset of 16 bits
            if self._room(p.left + head) <= room:
                n = p.left
                self.queue.popleft()
            elif not out and self.need(p) > self.sim.biggest:
                n = room - head - (2 if room < 259 else 3)
            else:
                break
            out.append((p, n))
            p.left -= n
            room -= self._room(n + head)
            if p.rest is None:
                p.rest = np.full(len(p.meant), p.size + _SDU_HEAD - 1)
                p.arrived = np.full(len(p.meant), np.inf, np.float32)
                p.cause = np.full(len(p.meant), 4, np.uint8)
                p.sent = t
        return out

    def deliver(self, content, who, t: float):
        """The receivers at the places ``who`` have decoded the block."""
        for p, n in content:
            p.rest[who] -= n
            done = who[(p.rest[who] <= 0)]
            p.arrived[done] = t
            p.cause[done] = 0

    def lost(self, content, who, cause):
        """The block is given up; ``who`` did not get it, for ``cause``."""
        for p, _ in content:
            p.cause[who] = cause


class _Block:
    """A transport block on its way."""
    __slots__ = ("flow", "content", "size", "index", "table", "length", "to", "got", "luck", "sinr", "clean", "coded",
                 "versions", "deaf", "done", "sent", "process", "ndi", "nacks", "zone", "open", "priority", "question")


class _Grant:
    """Resources that a device has chosen: ``resources`` [(slot, first
    sub-channel)] of one block, which repeat every ``step`` slots for ``left``
    blocks; ``known``: those that a control message has announced."""

    def __init__(self, number, flow, resources, length, last, priority, step=0, period_ms=0, left=1, repeats=1,
                 block=None):
        self.number, self.flow, self.resources, self.length, self.last = number, flow, resources, length, last
        self.priority, self.step, self.period_ms, self.left, self.repeats = priority, step, period_ms, left, repeats
        self.known: set = set()
        self.block = block
        self.keep = None
        self.unused, self.dead, self.used = 0, False, 0


@dataclass
class Sent:
    """A transmission, for those who want to look at each of them: ``slot``,
    ``time`` (s), ``device``, both stages of the control information
    ``sci1`` and ``sci2``, ``attempt`` (from 0), ``receivers`` and which of
    them have the block after it (``got``), ``bytes`` of the block."""
    slot: int
    time: float
    device: int
    sci1: Sci1
    sci2: Sci2
    attempt: int
    receivers: np.ndarray
    got: np.ndarray
    bytes: int


# ----------------------------------------------------------------- the simulation
class Sidelink:
    """A simulation of devices with direct links.

    ``channel``: a :class:`DeviceChannel` or :class:`HighwayChannel`;
    ``messages``: one :class:`Messages` or a list; ``pool``: the resource
    pool; ``settings``: how devices may use it; ``radio``: their radio.

    ``mode``: ``"sensing"`` or ``"random"``, which picks among all resources
    without listening. ``t1``: slots from the decision to the first possible
    resource; ``t2``: to the last one (None: the whole delay budget).
    ``reevaluate``: shortly before a device announces a resource it checks
    once more whether it is still free. ``versions``: redundancy versions of
    messages that are repeated without feedback; version 3 decodes alone like
    version 0 and brings new parity bits. ``log``: keep every transmission in
    ``result.log``.

    ``apps``: applications between two devices, :class:`propagon.stack.App`
    objects with a ``user`` and a ``peer``. The peer takes the place of the
    server; an app with an ``internet`` of its own, or all of them with
    ``internet``, reach a server behind the peer, which shares its connection.
    ``peers``: how they run their connections (:class:`PeerConfig`);
    ``capture``: devices whose IP packets are kept for
    :func:`propagon.stack.write_ip_pcap` (True: all)."""

    def __init__(self, channel: DeviceChannel | None = None, messages=(), pool: ResourcePool | None = None,
                 settings: TxSettings | None = None, radio: SidelinkRadio | None = None, mode: str = "sensing",
                 t1: int = 2, t2: int | None = None, reevaluate: bool = True, versions: tuple = (0, 3),
                 log: bool = False, seed=0, apps=(), internet=None, peers: PeerConfig | None = None, capture=()):
        if mode not in ("sensing", "random"):
            raise ValueError('mode is "sensing" or "random"')
        self.channel = channel or HighwayChannel(seed=seed)
        if pool is None:
            pool = ResourcePool(psfch_period=1, periods_ms=(0, 2, 5, 10, 20, 50, 100)) if apps else ResourcePool()
        if apps and not pool.psfch_period:
            raise ValueError("apps between devices need a pool with a feedback channel (psfch_period)")
        self.pool, self.settings = pool, settings or TxSettings()
        self.radio, self.mode, self.versions = radio or SidelinkRadio(), mode, versions
        self.t1, self.t2, self.reevaluate = t1, t2, reevaluate
        self.seed = tuple(np.atleast_1d(seed).tolist())
        self.air = Air(self.channel, self.pool, self.radio, seed)
        self.clock = EventClock()
        self.rng = np.random.default_rng([*self.seed, 4])
        p, n, t = self.pool, self.channel.n, sl_tables()
        self._physical = p.slots()
        self._cycle = 10240 << p.mu
        self._t0 = p.period_slots(p.sensing_ms)
        self._proc0, self._proc1 = t["t_proc0"][p.mu], t["t_proc1"][p.mu]
        self._late = t["congestion_slots"][0][p.mu]
        self.sensing = SensingLog(n)
        self.meter = LoadMeter(p, n)
        self._ratios: deque = deque(maxlen=self._late + 1)
        self._plan: dict = {}                                         # slot -> {(grant, resource): grant}
        self._checks: dict = {}                                       # the same, for the check before it
        self._due: dict = {}                                          # slot -> feedback that is expected there
        self._grants: list = [[] for _ in range(n)]
        self._sent: list = [deque() for _ in range(n)]                # slots in which a device could not listen
        self._process = [0] * n                                       # the next HARQ process
        self._used: list = [{} for _ in range(n)]                     # processes in use -> block
        self._ndi = np.zeros((n, 16), int)
        self._numbers = 0
        self.slot = 0
        self.packets: list = []
        self.log: list | None = [] if log else None
        self.stats = dict(blocks=0, transmissions=0, selections=0, reevaluated=0, preempted=0, unused=0, held_back=0,
                          raised_db=0.0, answers=0, unheard=0)
        length = min(self.settings.subchannels[1], p.subchannels)
        self._table = p.tables[0]
        self._dmrs = max(p.dmrs)
        self._sizes: dict = {}
        self._formats: dict = {}
        self.biggest = self._bytes(self.settings.mcs[1], length)
        self._threshold = self.air.feedback_threshold(1 - math.sqrt(0.99))    # 1 % for the pair of ACK and NACK
        self.messages = [messages] if isinstance(messages, Messages) else list(messages)
        self.streams: list = []
        for m in self.messages:
            self._add(m)
        radio = _Radio(self, list(apps), internet, capture, peers or PeerConfig()) if apps else None
        self.gateway, self.links = (radio.gateway, radio.links) if apps else (None, [])
        self._limited = any(s.cr_limit is not None for s in (self.settings, *(x.settings for x in self.links)))

    # -- time ------------------------------------------------------------------
    def time(self, slot: int) -> float:
        """Begin of a slot of the pool (s)."""
        n = len(self._physical)
        return (slot // n * self._cycle + int(self._physical[slot % n])) * self.pool.slot_s

    def index(self, t: float) -> int:
        """First slot of the pool that begins at or after ``t``."""
        k = math.ceil(t / self.pool.slot_s - 1e-6)
        if self.pool.bitmap is None:
            return k
        return k // self._cycle * len(self._physical) + int(np.searchsorted(self._physical, k % self._cycle))

    # -- who sends what ----------------------------------------------------------
    def _add(self, m: Messages):
        n, rng = self.channel.n, np.random.default_rng([*self.seed, 6, len(self.streams)])
        if m.feedback and not self.pool.psfch_period:
            raise ValueError("this pool has no feedback channel (psfch_period)")
        if m.groups is not None:
            pairs = [(g[0], (), g[1]) for g in m.groups] if m.cast == "unicast" else [
                (u, tuple(g), None) for g in m.groups for u in g]
        else:
            who = np.arange(n)
            if m.senders is not None:
                who = np.flatnonzero(rng.random(n) < m.senders) if np.isscalar(m.senders) else np.asarray(m.senders)
            pairs = []
            for u in who.tolist():
                near = np.flatnonzero(self.channel.distance[u] <= (m.within or 0))
                near = near[near != u]
                if m.cast == "unicast" and len(near):
                    pairs.append((u, (), int(rng.choice(near))))
                elif m.cast != "unicast":
                    pairs.append((u, (), None))
        for u, members, target in pairs:
            self.streams.append(_Stream(self, m, int(u), len(self.streams), members, target))

    # -- the choice of resources ---------------------------------------------------
    def _fit(self, flow, size: int, length: int | None = None) -> tuple[int, int]:
        """(sub-channels, MCS) for ``size`` bytes: as few sub-channels as
        possible, and with them the lowest MCS that is enough; what carries
        most when nothing is."""
        s, p = flow.settings, self.pool
        lengths = [length] if length else range(s.subchannels[0], min(s.subchannels[1], p.subchannels) + 1)
        tops = [flow.top(n) for n in lengths]
        for n, top in zip(lengths, tops):
            if self._bytes(top, n) >= size:
                return n, next(i for i in range(s.mcs[0], top + 1) if self._bytes(i, n) >= size)
        return max(zip(lengths, tops), key=lambda x: self._bytes(x[1], x[0]))

    def _bytes(self, index: int, length: int) -> int:
        """Size of a transport block."""
        if (index, length) not in self._sizes:
            self._sizes[index, length] = self.pool.block_bytes(index, length, self._table)
        return self._sizes[index, length]

    def _format(self, index: int, length: int, psfch: bool, bits: int) -> tuple:
        """(bits per symbol, coded bits of the second control stage, coded bits
        of the data) of a transmission."""
        key = index, length, psfch, bits
        if key not in self._formats:
            p, qm = self.pool, mcs(index, self._table)[0]
            self._formats[key] = (qm, 2 * p.sci2_symbols(index, length, self._table, bits, 0, psfch),
                                  qm * p.data_re(index, length, psfch, self._dmrs, self._table, bits))
        return self._formats[key]

    def _gap(self, flow) -> int:
        """Slots from one attempt to the next: with feedback the answer must
        have arrived, and the device needs a slot to think."""
        p = self.pool
        return p.psfch_gap + p.psfch_period + 1 if flow.feedback else 1

    def _candidates(self, flow, priority: int, length: int, last: int, period_ms: int, repeats: int, skip=None,
                    avoid=()) -> Candidates:
        """What a device can choose from in this slot, without the slots in
        ``avoid``."""
        p, u, k = self.pool, flow.device, self.slot
        window = selection_window(p, k, priority, last - k, self.t1, self.t2)
        if self.mode == "random":
            free = np.ones((window[1] - window[0] + 1, p.subchannels - length + 1), bool)
            c = Candidates(window[0], length, free, 0.0, free.size)
        else:
            own = [s for s in self._sent[u] if k - self._t0 <= s < k - self._proc0]
            c = free_resources(p, self.sensing.heard(u, k - self._t0, k - self._proc0), k, window, length,
                               priority, period_ms, repeats, own)
        for g in self._grants[u]:                                     # one transmission at a time
            if g is not skip:
                for s, _ in g.resources:
                    for y in range(s, window[1] + 1, g.step or window[1] + 1):
                        if y >= window[0]:
                            c.free[y - window[0]] = False
        for s in avoid:
            if window[0] <= s <= window[1]:
                c.free[s - window[0]] = False
        return c

    def request(self, flow, packet):
        """A message waits: keep the reserved resources if they come in time
        and are large enough, otherwise choose new ones."""
        g = flow.grant
        if g is not None:
            first = g.resources[0][0] + (g.step if g.block is not None or g.resources[0][0] < self.slot else 0)
            goes_on = g.block is None or g.left > 1 or g.keep
            if goes_on and first <= packet.last and (
                    min(flow.need(packet), self.biggest) <= self._bytes(self.settings.mcs[1], g.length)):
                return
            if g.block is None:
                self._release(g)
            else:                                                     # its last block goes on
                g.left, g.keep, flow.grant = 1, False, None
        size = max(flow.need(packet), flow.largest() if flow.period_ms else 0)
        while size > 0:
            self.select(flow, min(size, self.biggest), packet.last, flow.period_ms)
            size -= self.biggest - 8

    def select(self, flow, size: int, last: int, period_ms: int = 0, block=None, avoid=()):
        """Choose resources for a block of ``size`` bytes that must be sent
        until slot ``last``, or for one more attempt of ``block``."""
        p, k = self.pool, self.slot
        step = p.period_slots(period_ms) if period_ms else 0
        if step:
            last = min(last, k + max(step, self.t1))
        if last < k + self.t1:
            return None
        length = self._fit(flow, size)[0] if block is None else block.length
        priority = flow.priority if block is None else block.priority
        left = reselection_counter(period_ms, self.rng) if step else 1
        c = self._candidates(flow, priority, length, last, period_ms, 10 * left if step else 1, avoid=avoid)
        chosen = c.draw(self.rng, flow.attempts, self._gap(flow))
        if not chosen:
            return None
        self.stats["selections"] += 1
        self.stats["raised_db"] += c.raised_db
        self._numbers += 1
        g = _Grant(self._numbers, flow, chosen, length, last, priority, step, period_ms, left,
                   10 * left if step else 1, block)
        self._grants[flow.device].append(g)
        if step:
            flow.grant = g
        self._book(g)
        return g

    def _book(self, g):
        for i, (s, _) in enumerate(g.resources):
            if s > self.slot:
                self._plan.setdefault(s, {})[g.number, i] = g
                if self.reevaluate and self.mode == "sensing" and s - self._proc1 > self.slot:
                    self._checks.setdefault(s - self._proc1, {})[g.number, i] = g

    def _release(self, g):
        g.dead = True
        self._grants[g.flow.device].remove(g)
        if g.flow.grant is g:
            g.flow.grant = None

    def _check(self, g, i: int):
        """Shortly before the ``i``-th resource: is what this control message
        will announce for the first time still free (re-evaluation), and does
        a more urgent message claim the resource (pre-emption)?"""
        res, p = g.resources, self.pool
        if g.dead or i >= len(res) or res[i][0] != self.slot + self._proc1 or (g.block is not None and g.block.done):
            return
        ahead = [r for r in res[i:i + p.max_reserve] if r[0] - res[i][0] <= 31]
        fresh = [r for r in ahead if r not in g.known]
        contested = res[i] in g.known and p.preemption is not None
        if not fresh and not contested:
            return
        c = self._candidates(g.flow, g.priority, g.length, g.last, g.period_ms, g.repeats, skip=g)
        bad = [r for r in fresh if r not in c]
        self.stats["reevaluated"] += len(bad)
        if contested and res[i] not in c:
            other, own = c.claimed(res[i]), g.priority
            if other < own and (p.preemption == 0 or other < p.preemption):
                bad.append(res[i])
                self.stats["preempted"] += 1
        if not bad:
            return
        if i:
            c.free[:max(res[i - 1][0] + 1 - c.first, 0)] = False      # what has been sent stays the past
        new = c.draw(self.rng, len(bad), self._gap(g.flow), [r for r in res if r not in bad])
        if len(new) == len(res):
            g.resources = new
            self._book(g)

    # -- sending ---------------------------------------------------------------------
    def _build(self, g, k: int, t: float):
        """A new transport block for the first resource of a grant."""
        flow, u = g.flow, g.flow.device
        need, used = flow.waiting(k), self._used[u]
        if not need or len(used) == 16:
            return None
        length, index = self._fit(flow, need, g.length)
        size = self._bytes(index, length)
        content = flow.fill(size, k, t)
        if not content:
            return None
        b = _Block()
        b.flow, b.content, b.size, b.index, b.table, b.length = flow, content, size, index, self._table, length
        b.to = flow.meant(content)
        n = len(b.to)
        b.got, b.deaf, b.luck = np.zeros(n, bool), np.ones(n, bool), self.rng.random(n)
        b.sinr, b.clean, b.coded, b.versions = [], [], [], []
        b.done, b.sent, b.nacks, b.open = n == 0, 0, 0, 0
        b.priority, b.question = flow.rank(content), False
        b.process = next(q for q in (*range(self._process[u], 16), *range(16)) if q not in used)
        self._process[u] = (b.process + 1) % 16
        if not b.done:
            used[b.process] = b
        self._ndi[u, b.process] ^= 1
        b.ndi = int(self._ndi[u, b.process])
        b.zone = None
        if flow.feedback == "nack":
            ch, ranges = self.channel, self.pool.ranges
            ok = [i for i, r in enumerate(ranges) if r == flow.kind.range_m] or [
                min((i for i, r in enumerate(ranges) if r >= flow.kind.range_m), default=len(ranges) - 1)]
            b.zone = (zone_id(float(ch.x[u]), float(ch.y[u]), self.pool.zone_m), ok[0])
        self.stats["blocks"] += 1
        return b

    def _version(self, b) -> int:
        """Redundancy version of the next attempt: after a complaint new
        parity bits, without an answer something that decodes alone."""
        if b.flow.feedback and b.nacks:
            return (0, 2, 3, 1)[b.nacks % 4]
        return self.versions[b.sent % len(self.versions)]

    def _allowed(self, g) -> bool:
        """Congestion control: may the device use this much more?"""
        s, u = g.flow.settings, g.flow.device
        if s.cr_limit is None or not self._ratios:
            return True
        more = g.length / (self.pool.subchannels * self.meter.span)
        return self.meter.occupancy(u, self.slot, g.priority) + more <= s.limit(float(self._ratios[0][u]))

    def _transmit(self, k: int, t: float, plan: dict):
        p, out, ended, busy = self.pool, [], [], set()
        for (_, i), g in plan.items():
            if g.dead or i >= len(g.resources) or g.resources[i][0] != k:
                continue
            u, flow = g.flow.device, g.flow
            if i == len(g.resources) - 1:
                ended.append(g)
            ready = g.block is not None and not g.block.done or g.block is None and flow.waiting(k, g.length)
            if not ready or u in busy:
                continue
            if not self._allowed(g):
                self.stats["held_back"] += 1
                continue
            if g.block is None:
                g.block = flow.repeat(g.length) or self._build(g, k, t)
                if g.block is None or g.block.done:
                    continue
                if g.step and g.left == 1:
                    keep = flow.settings.keep
                    g.keep = bool(self.rng.random() <= keep) if keep else False
            b = g.block
            goes_on = g.step and (g.left > 1 or g.keep)
            later = [r for r in g.resources[i + 1:i + p.max_reserve] if r[0] - k <= 31]
            sci = Sci1(b.priority, g.resources[i][1], g.length, tuple((s - k, x) for s, x in later),
                       g.period_ms if goes_on else 0, b.index, b.table, self._dmrs, "2-B" if b.zone else "2-A")
            if flow.link is not None:
                b.question = flow.sends(k, t, b)
            g.known.add(g.resources[i])
            g.known.update(later)
            busy.add(u)
            out.append((g, b, sci))
        rssi = self._receive(k, t, out) if out else None
        for g in ended:
            self._next(g)
        return rssi, busy

    def _receive(self, k: int, t: float, out: list):
        """What everybody gets from the transmissions of this slot."""
        p, n, rng, end = self.pool, self.channel.n, self.rng, t + self.pool.slot_s
        evm = sl_tables()["evm_percent"]
        senders = [g.flow.device for g, _, _ in out]
        psfch = p.has_psfch(k)
        forms = [self._format(b.index, b.length, psfch, 48 if b.zone else 35) for _, b, _ in out]
        r = self.air.slot(t, [(u, s.subchannel, s.length, evm[_EVM[f[0]]])
                              for u, (_, _, s), f in zip(senders, out, forms)])
        loss = self.radio.loss_db[0]
        for i, (g, b, sci) in enumerate(out):
            u, flow, a, z = senders[i], g.flow, sci.subchannel, sci.subchannel + sci.length
            luck = rng.random(n)
            read = luck >= control_error(r.sinr[i, :, a], p.sci1_bits, p.sci1_coded, loss)
            read[senders] = False
            if self.mode == "sensing":
                self.sensing.add(k, sci, r.rsrp_dbm[i], read)
            self._sent[u].append(k)
            self.meter.used(u, k, sci.length, b.priority)
            to, rv, (qm, second, data) = b.to, self._version(b), forms[i]
            x, chance = r.sinr[i][to, a:z], rng.random(len(to))
            heard = read[to] & (chance >= control_error(effective_sinr(x, 2), 48 if b.zone else 35, second, loss))
            if flow.link is not None:
                if not flow.listens(b):
                    heard[:] = False
                elif heard[0]:
                    flow.hears(k, sci, b, r.snr[i][to[0], a:z])
            deaf = np.isin(to, senders)
            b.deaf &= deaf
            b.sinr.append(effective_sinr(x, qm) * heard)
            b.clean.append((r.snr[i][to, a:z], luck[to], chance, deaf, second))
            b.coded.append(data)
            b.versions.append(rv)
            b.sent += 1
            self.stats["transmissions"] += 1
            error = block_error(np.stack(b.sinr, -1), 8 * b.size, b.index, b.table, b.coded, b.versions,
                                self.radio.loss_db[1])
            new = heard & ~b.got & (b.luck >= error)
            b.got |= new
            if new.any():
                flow.deliver(b.content, np.flatnonzero(new), end)
            if self.log is not None:
                cast = "nack only" if flow.feedback == "nack" else flow.cast
                zone = dict(zone=b.zone[0], range_index=b.zone[1]) if b.zone else {}
                sci2 = Sci2(b.process, b.ndi, rv, u & 0xFF, flow.destination & 0xFFFF, bool(flow.feedback), cast,
                            b.question, **zone)
                self.log.append(Sent(k, t, u, sci, sci2, b.sent - 1, to, b.got.copy(), b.size))
            if flow.feedback:
                self._expect(k, sci, b, heard)
        return r.rssi_mw

    def _next(self, g):
        """The last resource of a block is over: go on to the next period or
        give the resources back."""
        b, g.block = g.block, None
        if b is not None and not b.done:
            b.open |= 2                                               # no attempt is left
            if not b.open & 1 and not b.flow.again(b):
                self._close(b)
        if g.dead:
            return
        if not g.step:
            self._release(g)
            return
        if b is None:
            g.unused += 1
            self.stats["unused"] += 1
            idle, most = g.unused * g.step * self.pool.slot_s >= 1.0, g.flow.settings.reselect_after
            if idle or most is not None and g.unused >= most:
                self._release(g)
                return
        else:
            g.unused = 0
            g.left -= 1
            if not g.left:
                if not g.keep:
                    self._release(g)
                    return
                g.left, g.keep = reselection_counter(g.period_ms, self.rng), None
                g.repeats = 10 * g.left
        g.known = {(s + g.step, x) for s, x in g.known} if b is not None else set()
        g.resources = [(s + g.step, x) for s, x in g.resources]
        g.last += g.step
        self._book(g)

    def _close(self, b):
        """Nothing more is sent of this block: why did some not get it?"""
        b.done = True
        self._used[b.flow.device].pop(b.process, None)
        miss = np.flatnonzero(~b.got)
        if len(miss) and b.sent:
            p, (loss, more), clean = self.pool, self.radio.loss_db, []
            for snr, luck, chance, deaf, second in b.clean:           # the same luck without any interference
                x = snr[miss]
                heard = ~deaf[miss] & (luck[miss] >= control_error(x[:, 0], p.sci1_bits, p.sci1_coded, loss)) & (
                    chance[miss] >= control_error(effective_sinr(x, 2), 48 if b.zone else 35, second, loss))
                clean.append(effective_sinr(x, mcs(b.index, b.table)[0]) * heard)
            error = block_error(np.stack(clean, -1), 8 * b.size, b.index, b.table, b.coded, b.versions, more)
            b.flow.lost(b.content, miss, np.where(b.deaf[miss], 1, np.where(b.luck[miss] >= error, 2, 3)))

    # -- feedback ----------------------------------------------------------------------
    def _expect(self, k: int, sci, b, heard):
        """After an attempt with feedback: who answers where."""
        p, u, flow = self.pool, b.flow.device, b.flow
        jobs = []
        if flow.feedback == "nack":
            f = p.feedback(k, sci.subchannel, sci.length, u & 0xFF)
            ch, (zone, r) = self.channel, b.zone
            near = zone_distance(ch.x[b.to], ch.y[b.to], zone, p.zone_m) <= p.ranges[r]
            jobs = [(int(v), f.prb, f.shift, False) for v in b.to[heard & ~b.got & near]]
            ears = [(f.prb, f.shift)]
        else:
            ears = []
            for j, v in enumerate(b.to.tolist()):
                member = flow.members.index(v) if flow.cast == "groupcast" else 0
                f = p.feedback(k, sci.subchannel, sci.length, u & 0xFF, member)
                ears.append((f.prb, f.shift))
                if heard[j]:
                    jobs.append((v, f.prb, f.shift + 6 * int(b.got[j]), bool(b.got[j])))
        b.open |= 1
        self._due.setdefault(f.slot, []).append((b, jobs, ears))

    def _feedback(self, k: int, t: float):
        """The feedback channel at the end of slot ``k``."""
        jobs = self._due.pop(k)
        send, hear = {}, {}
        for b, answers, _ in jobs:
            q, u = b.priority, b.flow.device
            hear[u] = min(hear.get(u, 9), q)
            for v, *_ in answers:
                send.setdefault(v, []).append(q)
        silent = set()                                                # devices that listen instead of answering
        for v in send.keys() & hear.keys():
            q = min(send[v])
            if q > hear[v] or q == hear[v] and self.rng.random() < 0.5:
                silent.add(v)
        sends = []
        for b, answers, _ in jobs:
            for v, prb, shift, _ in answers:
                if v not in silent:
                    sends.append((v, prb, shift, self.radio.power_dbm - 10 * math.log10(len(send[v]))))
        self.stats["answers"] += len(sends)
        for v in {s[0] for s in sends}:
            hear.pop(v, None)
        at = t + self.pool.slot_s * (self.pool.symbols - 2) / 14
        listening = [(b, ears) for b, _, ears in jobs if b.flow.device in hear]
        energy = iter(self.air.answers(at, sends, [
            (b.flow.device, prb, (s,) if b.flow.feedback == "nack" else (s, s + 6))
            for b, ears in listening for prb, s in ears]))
        for b, _, ears in jobs:
            heard = [next(energy) for _ in ears] if b.flow.device in hear else None
            if b.done:                                                # its connection is gone
                continue
            b.open &= ~1
            verdict = self._judge(b, heard)
            if verdict == "ack":
                self._close(b)
            else:
                b.nacks = b.nacks + 1 if verdict == "nack" else 0 if verdict == "absent" else b.nacks
            if b.flow.link is not None:
                b.flow.judged(b, verdict)
            if b.open & 2 and not b.done and not b.flow.again(b):
                self._close(b)

    def _judge(self, b, heard) -> str | None:
        """What the sender concludes from the feedback of an attempt: all have
        it (``"ack"``), someone needs it again (``"nack"``) or did not answer
        (``"absent"``); None when it was answering itself and knows
        nothing."""
        lim = self._threshold
        if heard is None:
            self.stats["unheard"] += 1
            return None
        if b.flow.feedback == "nack":
            return "ack" if heard[0][0] <= lim else "nack"
        if all(e[1] > max(lim, e[0]) for e in heard):
            return "ack"
        return "absent" if any(max(e) <= lim for e in heard) else "nack"

    # -- the run -------------------------------------------------------------------------
    def run(self, duration: float = 3.0, warmup: float | None = None) -> "SidelinkRun":
        """Simulate ``duration`` seconds. Messages count that arrive after
        ``warmup`` (s) and early enough to be sent before the end. By default
        it is 1.5 s, or half of a shorter time: at the beginning the devices
        have not heard each other yet, and collide more often."""
        if warmup is None:
            warmup = min(1.5, duration / 2)
        end, busy, own, next_look = self.index(duration), [], [], 0.0
        while self.slot < end:
            k = self.slot
            t = self.time(k)
            self.channel.advance(t)
            self.clock.run(t)
            for link in self.links:
                link.tick(k, t)
            for (_, i), g in self._checks.pop(k, {}).items():
                self._check(g, i)
            plan = self._plan.pop(k, None)
            rssi, senders = self._transmit(k, t, plan) if plan else (None, ())
            if k in self._due:
                self._feedback(k, t)
            self.meter.slot(k, rssi, senders)
            if self._limited:
                self._ratios.append(self.meter.busy_ratio())
            if t >= next_look:
                next_look += 0.1
                self.sensing.forget(k - self._t0)
                for q in self._sent:
                    while q and q[0] < k - self._t0:
                        q.popleft()
                if t >= warmup:
                    busy.append(self.meter.busy_ratio())
                    own.append([self.meter.occupancy(u, k) for u in range(self.channel.n)])
            self.slot += 1
        if self.gateway is not None:
            self.gateway.finish(duration)
        return SidelinkRun(self, duration, warmup, np.array(busy), np.array(own))


# -------------------------------------------------------------------- the results
class SidelinkRun:
    """What happened to the messages.

    Arrays with one row per message: ``born`` (s), ``sender``, ``size``,
    ``sent`` (first transmission, s), ``name``; with a column per device:
    ``delay`` (s; infinite when it did not arrive, not a number for devices it
    was not meant for), ``distance`` (m, when the message was born) and
    ``cause`` (index in ``REASONS``: received, own transmission,
    interference, weak signal, not sent). ``busy``: channel busy ratio
    and ``used``: channel occupancy ratio [time, device], every 100 ms;
    ``stats``: counters of the simulation; ``log``: the transmissions.
    ``apps``: the applications by name, with their results; ``links``: the
    connections between devices (:class:`propagon.stack.PeerLink`);
    ``gateway``: where the IP packets of the apps are kept, for
    :func:`propagon.stack.write_ip_pcap`."""
    REASONS = REASONS

    def __init__(self, sim: Sidelink, duration: float, warmup: float, busy, used):
        self.sim, self.duration, self.warmup, self.busy, self.used = sim, duration, warmup, busy, used
        self.stats, self.log = sim.stats, sim.log
        self.gateway, self.links = sim.gateway, sim.links
        self.apps = sim.gateway.apps if sim.gateway is not None else {}
        ps = [p for p in sim.packets if p.born >= warmup and p.born + p.stream.kind.budget <= duration - 0.005]
        n, m = len(ps), sim.channel.n
        self.born = np.array([p.born for p in ps])
        self.sender = np.array([p.stream.device for p in ps], int)
        self.size = np.array([p.size for p in ps], int)
        self.sent = np.array([p.sent for p in ps])
        self.name = np.array([p.stream.kind.name for p in ps])
        self._stream = np.array([p.stream.number for p in ps], int)
        self.delay = np.full((n, m), np.nan, np.float32)
        self.cause = np.full((n, m), 255, np.uint8)
        self.distance = np.empty((n, m), np.float32)
        for i, p in enumerate(ps):
            self.distance[i] = p.distance
            self.delay[i, p.meant] = math.inf if p.arrived is None else p.arrived - p.born
            self.cause[i, p.meant] = 4 if p.cause is None else p.cause

    def _rows(self, name):
        return np.ones(len(self.born), bool) if name is None else self.name == name

    def reception(self, edges=None, name: str | None = None) -> tuple:
        """Packet reception ratio of type 1: (edges, ratio, number of cases)
        over the distance from the sender, by default every 20 m up to
        520 m."""
        edges = np.arange(0.0, 521.0, 20.0) if edges is None else np.asarray(edges, float)
        k = self._rows(name)
        meant = self.cause[k] < 255
        d, ok = self.distance[k][meant], self.cause[k][meant] == 0
        n = np.histogram(d, edges)[0]
        got = np.histogram(d[ok], edges)[0]
        return edges, np.divide(got, n, out=np.full(len(n), np.nan), where=n > 0), n

    def prr_at(self, distance: float, name: str | None = None) -> float:
        """Packet reception ratio in the 20 m around ``distance`` as TR 38.885
        counts them (0 to 20 m, 20 to 40 m and so on)."""
        a = 20.0 * (distance // 20)
        return float(self.reception((a, a + 20.0), name)[1][0])

    def ratio(self, within: float = math.inf, name: str | None = None) -> float:
        """Share of the messages that arrived at the devices they were meant
        for (type 2), at most ``within`` metres away."""
        k = self._rows(name)
        c = self.cause[k][(self.cause[k] < 255) & (self.distance[k] <= within)]
        return float((c == 0).mean()) if len(c) else math.nan

    def losses(self, within: float = math.inf, name: str | None = None) -> dict:
        """Share of the messages by what happened to them."""
        k = self._rows(name)
        c = self.cause[k][(self.cause[k] < 255) & (self.distance[k] <= within)]
        return {r: float((c == i).mean()) if len(c) else math.nan for i, r in enumerate(REASONS)}

    def delays(self, within: float = math.inf, name: str | None = None) -> np.ndarray:
        """Times from the birth of a message to its reception (s)."""
        k = self._rows(name)
        d = self.delay[k]
        return d[np.isfinite(d) & (self.distance[k] <= within)]

    def gaps(self, within: float = 320.0, name: str | None = None) -> np.ndarray:
        """Packet inter-reception times (s): from one message that a device
        received from another to the next one, while they are at most
        ``within`` metres apart."""
        out = []
        for s in np.unique(self._stream[self._rows(name)]):
            k = np.flatnonzero(self._stream == s)
            t = self.born[k, None] + self.delay[k]
            near = self.distance[k] <= within
            for v in np.flatnonzero(np.isfinite(t).sum(0) > 1):
                ok = np.isfinite(t[:, v])
                x, d = t[ok, v], near[ok, v]
                out.append(np.diff(x)[d[1:] & d[:-1]])
        return np.concatenate(out) if out else np.zeros(0)

    def summary(self) -> dict:
        """The main numbers."""
        d = self.delays()
        return dict(messages=len(self.born), ratio=self.ratio(), prr_300_320=self.prr_at(310.0),
                    delay_ms=1e3 * float(d.mean()) if len(d) else math.nan,
                    busy=float(self.busy.mean()) if self.busy.size else math.nan, **self.stats)
