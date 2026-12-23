"""Apps between two devices: a connection over a direct link.

An app with a ``peer`` runs between two devices without a base station. Its
packets cross the protocol stack of the sidelink (SDAP, PDCP, RLC and MAC in
the formats for the reference point PC5) and the radio of
:class:`propagon.stack.Sidelink`:

    >>> phones = DeviceChannel([0, 40])
    >>> r = Sidelink(phones, apps=[Download(size=5e6, user=0, peer=1)]).run(4.0)
    >>> r.apps["download"].goodput()

* :class:`PeerConfig`: how two devices run their connection;
* :class:`PeerLink`: the connection. One device opens it with an
  RRCReconfigurationSidelink message, which names the radio bearers; the other
  one sets them up and answers (TS 38.331 V19.5.0 Clause 5.8.9.1). When a
  device gets no answers any more, the connection counts as lost and is set
  up again.

Every block is confirmed on the feedback channel and sent again until it has
arrived. The sender asks now and then for the quality of the channel, the
receiver answers with a control element (Sidelink CSI Reporting, TS 38.321
V19.5.0 Clause 5.22.1.7), and the modulation follows it.

3GPP leaves to the device how it shares its time between sending and
listening. The rules here are Propagon's own: a device leaves out the slots in
which its partner has announced a transmission, never sends in all slots, and
with much to send it reserves slots that repeat after a few milliseconds, which
tells its partner when to answer. When both have chosen the same slots, neither
hears the other: a device that gets no answer in such a slot looks for another
one, in half of the cases, so that not both of them leave.

Left out: how the devices find each other, the messages of the PC5-S protocol
and the keys (TS 24.587, TS 33.536), power control, relays, and resources given
by a base station (Mode 1).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from ..link.adaptation import cqi_thresholds, mcs_thresholds, select_cqi
from .bearers import _OTHER, BearerConfig, RadioBearer, UserStack, bearer_for, radio_bearers
from .internet import Gateway, Internet
from .latency import processing_symbols
from .mac import prioritize
from .pc5 import TxSettings, bearer_message, decode_sl_pdu, encode_sl_pdu, read_bearer_message
from .pdcp import PdcpConfig, PdcpEntity
from .rlc import RlcConfig
from .rrc import read_message, rrc_message
from .sdap import SdapEntity
from .tables import FiveQI, pqi

__all__ = ["PeerConfig", "PeerLink"]

CSI_REPORT = 62                                                       # LCID of the control element
_T400 = (0.1, 0.2, 0.3, 0.4, 0.6, 1.0, 1.5, 2.0)                      # values of sl-t400 (s)
_SILENT = (1, 2, 3, 4, 6, 8, 16, 32)                                  # values of sl-MaxNumConsecutiveDTX
_LEAST = 24                                                           # bytes: about 11 of headers, and some data
_LEVELS = (10, 20, 30, 50, 70, 80)                                    # 5QI priority levels up to these: 2, 3 ... 7


@dataclass(frozen=True)
class PeerConfig:
    """How two devices run their connection.

    ``attempts``: transmissions of a block at most; ``window``: slots within
    which a device looks for a free resource; ``parallel``: blocks on their
    way at the same time, up to 16; ``share``: largest share of the slots in
    which a device sends, two thirds of it while its partner sends much as
    well; ``steady``: with much to send, reserve slots that repeat after a
    short period. Without such a period in the pool the partner cannot know
    when to answer, and a device sends in at most half of the slots.

    ``target``: share of the first attempts that may fail, which the choice of
    the MCS aims at; ``report_every``: time between two questions for the
    quality of the channel (s), ``report_within``: slots in which the partner
    must answer (3 to 160).

    ``lost_after``: answers that may be missing in a row (1, 2, 3, 4, 6, 8, 16
    or 32) until the connection counts as lost; ``t400``: longest wait for the
    answer to the set-up (0.1, 0.2, 0.3, 0.4, 0.6, 1, 1.5 or 2 s); ``again``:
    time after which a lost connection is set up again (s, None: never);
    ``rrc_delay``: time that a device needs to act on a set-up message (s).

    ``settings``: limits for the MCS, the number of sub-channels and the
    congestion control (:class:`TxSettings`), by default those of the
    simulation."""
    attempts: int = 8
    window: int = 8
    parallel: int = 12
    share: float = 0.75
    steady: bool = True
    target: float = 0.1
    report_every: float = 0.02
    report_within: int = 20
    lost_after: int = 32
    t400: float = 1.0
    again: float | None = 1.0
    rrc_delay: float = 0.010
    settings: TxSettings | None = None

    def __post_init__(self):
        if self.t400 not in _T400 or self.lost_after not in _SILENT:
            raise ValueError(f"t400 can be {_T400} s, lost_after {_SILENT}")
        if not (1 <= self.attempts <= 32 and 1 <= self.parallel <= 16 and 0 < self.share <= 1):
            raise ValueError("1 to 32 attempts, 1 to 16 blocks in parallel, a share between 0 and 1")
        if not 3 <= self.report_within <= 160:
            raise ValueError("a report may take 3 to 160 slots")


# ----------------------------------------------------------------- protocol entities
class _Pc5Pdcp(PdcpEntity):
    """PDCP between two devices (TS 38.323 V19.1.0 Clauses 6.2.2.4 to
    6.2.2.7): after the sequence number come 16 bits for the identity of the
    session key, zero without security, and a signalling bearer without keys
    has no MAC-I."""
    always_mac = False

    def __init__(self, config: PdcpConfig, uplink: bool = False, acknowledged: bool = False):
        super().__init__(config, uplink, acknowledged)
        self.header += 2
        self._use(config.security)

    def _head(self, count: int) -> bytes:
        return super()._head(count) + bytes(2)


class _Pc5Sdap(SdapEntity):
    """SDAP between two devices: the same header in both directions, that of
    the uplink (TS 37.324 V19.0.0 Clause 6.2.2.4)."""

    def __init__(self):
        super().__init__(headers=set(), uplink=True)

    def unpack(self, bearer, pdu: bytes) -> tuple:
        if not self.has_header(bearer):
            return None, pdu
        return pdu[0] & 0x3F, (pdu[1:] if pdu[0] & 0x80 else None)


class _PeerStack(UserStack):
    """The protocol entities at both ends of a link. ``"UL"`` is the
    direction from the device whose apps opened it, ``"DL"`` the way back."""
    pdcp_entity = _Pc5Pdcp

    def __init__(self, bearers, deliver, control, element):
        super().__init__(bearers, deliver=deliver, connect=False, control=control, element=element)
        self.sdap = {"DL": _Pc5Sdap(), "UL": _Pc5Sdap()}
        self.ue_mac = None                                            # no buffer reports: nobody gives out resources

    def build(self, d: str, size: int, now: float, source: int, destination: int, ces=()) -> tuple:
        """(MAC PDU of ``size`` bytes, its SDUs)."""
        room = size - 4 - sum(1 + len(body) for _, body in ces)
        sdus, room = prioritize(self.channels[d], room, now)
        self.stats[d.lower() + "_bytes"] += size
        return encode_sl_pdu(size, source, destination, sdus, ces), sdus

    def receive(self, d: str, pdu: bytes, now: float):
        """A MAC PDU of direction ``d`` arrived at the other device."""
        _, _, sdus, ces, _ = decode_sl_pdu(pdu)
        for lcid, body in ces:
            self.element(d, lcid, body, now)
        for lcid, s in sdus:
            self._take(d, lcid, s, now)


def _priority(q: FiveQI) -> int:
    """Priority of the logical channel for a QoS class: the level of a PQI
    goes from 1 to 8 like the priorities of the sidelink; the levels of a 5QI
    (5 to 90) are spread over 2 to 8 by Propagon's own rule."""
    try:
        if pqi(q.value) == q:
            return q.priority
    except ValueError:
        pass
    return next((i for i, level in enumerate(_LEVELS, 2) if q.priority <= level), 8)


# --------------------------------------------------------------------- one direction
class _Load:
    """What a transport block of a link carries."""
    __slots__ = ("pdu", "number", "priority", "bytes")

    def __init__(self, pdu, number, priority, size):
        self.pdu, self.number, self.priority, self.bytes = pdu, number, priority, size


class _PeerFlow:
    """One direction of a link, as the MAC layer of the sidelink sees it."""
    cast, feedback, members = "unicast", "ack", ()
    period_ms, attempts = 0, 1                                        # resources are chosen for one attempt at a time

    def __init__(self, link: "PeerLink", d: str, device: int, target: int):
        self.link, self.d, self.device, self.target, self.sim = link, d, device, target, link.sim
        self.settings, self.grant = link.settings, None
        self._to = np.array([target])
        self._lcid = {b.lcid: b.priority for b in [link.signalling, *link.bearers]}
        p, cfg = self.sim.pool, link.config
        self._mcs = mcs_thresholds(p.tables[0], cfg.target)
        # the lowest MCS is the first with which the largest block has room for more than the headers
        (low, high), widest = self.settings.mcs, min(self.settings.subchannels[1], p.subchannels)
        self._low = next((i for i in range(low, high) if self.sim._bytes(i, widest) >= _LEAST), high)
        self._cqi = cqi_thresholds("table1")
        self._every = max(1, round(cfg.report_every / p.slot_s))
        self.period, self.most = self._steady(p, cfg)
        self.stats = dict(blocks=0, transmissions=0, confirmed=0, refused=0, unanswered=0, lost=0, bytes=0)
        self.trace: list = []
        self.reset()

    @staticmethod
    def _steady(pool, cfg) -> tuple[int, int]:
        """(period in ms, number of grants) that give a device with much to
        send most of its share. At most four grants repeat at the same time
        (TS 38.321 Clause 5.22.1.3.1)."""
        best = (0.0, 0, 0)
        for ms in pool.periods_ms:
            n = pool.period_slots(ms) if ms else 0
            k = min(4, int(cfg.share * n))
            if k and k / n >= 0.25:
                best = max(best, (k / n, ms, k))
        return (best[1], best[2]) if cfg.steady else (0, 0)

    def reset(self):
        """A new connection, or none: forget what is on its way."""
        sim, u = self.sim, self.device
        for g in [g for g in sim._grants[u] if g.flow is self]:
            sim._release(g)
        for b in [b for b in sim._used[u].values() if b.flow is self]:
            b.done = True
            del sim._used[u][b.process]
        self.repeats: deque = deque()                                 # blocks that need another attempt
        self.quality, self.offset = None, 0.0                         # SNR on one sub-channel (dB), its correction
        self.silent = 0                                               # answers missing in a row
        self.asked, self._ask = None, 0                               # (slot, sub-channels) of the open question
        self.report = None                                            # (CQI, last slot) that this device has to tell
        self.at: dict = {}                                            # HARQ process -> slot of its last attempt
        self.taken: set = set()                                       # slots in which the partner will send
        self.heard: deque = deque()                                   # (slot, sub-channels) of the partner

    # -- what the MAC layer asks ------------------------------------------------------
    @property
    def destination(self) -> int:
        return self.link.identity(self.target, self.link.ends[self.d].number)

    @property
    def priority(self) -> int:
        """Of what would be sent now."""
        if self.repeats:
            return self.repeats[0].priority
        if self.report is not None:
            return 1
        now = self.sim.clock.now
        return min((c.priority for c in self.link.stack.channels[self.d] if c.demand(now)), default=8)

    def rank(self, load: _Load) -> int:
        return load.priority

    def meant(self, load) -> np.ndarray:
        return self._to

    def waiting(self, slot: int, length: int = 0) -> int:
        """Bytes of a transport block that takes everything; also when only
        a block with ``length`` sub-channels waits for another attempt."""
        if length and any(b.length == length for b in self.repeats):
            return 1
        n = self.link.stack.demand(self.d, self.sim.clock.now) + (2 if self.report is not None else 0)
        return 4 + n if n else 0

    def fill(self, size: int, slot: int, t: float) -> _Load | None:
        ces, link = [], self.link
        if self.report is not None:
            cqi, last = self.report
            if slot <= last:
                ces = [(CSI_REPORT, bytes([cqi << 3]))]               # rank 1, TS 38.321 Figure 6.1.3.35-1
            self.report = None
        n = link.ends[self.d].number
        pdu, sdus = link.stack.build(self.d, size, t, link.identity(self.device, n), link.identity(self.target, n), ces)
        if not sdus and not ces:
            return None
        self.stats["blocks"] += 1
        self.stats["bytes"] += size
        return _Load(pdu, n, min([self._lcid[lcid] for lcid, _ in sdus] + ([1] if ces else [])), size)

    def top(self, length: int) -> int:
        """Highest MCS for ``length`` sub-channels: the power of the device
        is spread over all of them."""
        low, high = self._low, self.settings.mcs[1]
        if self.quality is None:
            return low
        snr = self.quality + self.offset - 10 * math.log10(length)
        return next((i for i in range(high, low, -1) if self._mcs.get(i, math.inf) <= snr), low)

    def sends(self, k: int, t: float, b) -> bool:
        """A transmission of block ``b``. Does it ask how good the channel is?
        One question at a time, until its answer or its time limit."""
        self.stats["transmissions"] += 1
        self.at[b.process] = k
        if not b.sent:
            self.trace.append((t, b.index, b.length, b.size))
        if k < self._ask:
            return False
        self.asked, self._ask = (k, b.length), k + max(self._every, self.link.config.report_within + 1)
        return True

    def deliver(self, load, who, t: float):
        self.sim.clock.at(t + self.link.rx_delay, lambda: self.link._arrived(self.d, load))

    def lost(self, load, who, cause):
        self.stats["lost"] += 1

    def again(self, b) -> bool:
        """Another attempt for a block without a confirmation?"""
        if b.sent >= self.link.config.attempts:
            return False
        b.open = 0
        self.repeats.append(b)
        return True

    def repeat(self, length: int):
        """A block that uses the next reserved resource in place of a new
        one."""
        for b in self.repeats:
            if b.length == length:
                self.repeats.remove(b)
                return b
        return None

    def listens(self, b) -> bool:
        """Does the partner receive what is sent to this identity?"""
        e, n = self.link.ends[_OTHER[self.d]], b.content.number
        return n > e.number or n == e.number and e.state not in ("idle", "lost")

    def hears(self, k: int, sci, b, snr):
        """The partner has read the control information of a transmission:
        it knows when this device goes on, and measures the channel."""
        back = self.link.flows[_OTHER[self.d]]
        back.heard.append((k, sci.length))
        back.taken.update(k + gap for gap, _ in sci.more)
        if sci.period_ms:
            step = self.sim.pool.period_slots(sci.period_ms)
            back.taken.update(range(k + step, k + self.link.config.window + 4 * step, step))
        if b.question:
            back.report = (select_cqi(10 * np.log10(np.maximum(snr, 1e-9))), k + self.link.config.report_within)

    def judged(self, b, verdict: str | None):
        """The answer to an attempt: ``"ack"``, ``"nack"``, ``"absent"`` or
        None, when this device could not listen."""
        st, cfg = self.stats, self.link.config
        if verdict in ("ack", "nack"):
            st["confirmed" if verdict == "ack" else "refused"] += 1
            self.silent = 0
            if b.sent == 1:
                step = 0.5 * cfg.target / (1 - cfg.target) if verdict == "ack" else -0.5
                self.offset = min(max(self.offset + step, -15.0), 6.0)
        elif verdict == "absent":
            st["unanswered"] += 1
            self.silent += 1
            if self.silent >= cfg.lost_after:
                self.link.fail(self.d, "no answers")
            elif self.silent <= cfg.lost_after // 4 and self.sim.rng.random() < 0.5:
                self._leave(self.at[b.process])                       # with more in a row something is in the way

    def _leave(self, k: int):
        """Give up the resources that repeat and were last used in slot
        ``k``."""
        for g in list(self.sim._grants[self.device]):
            if g.flow is self and g.step and g.block is None and not (g.resources[0][0] - k) % g.step:
                self.sim._release(g)

    # -- the choice of resources ---------------------------------------------------------
    def reported(self, cqi: int):
        """The partner's report about the channel."""
        if self.asked is None:
            return
        low = self._cqi[1] - 3.0                                      # 0: out of range
        self.quality = (self._cqi[cqi] if cqi else low) + 10 * math.log10(self.asked[1])
        self.asked = None

    def _share(self, k: int) -> float:
        """Largest share of the slots that this device may take now."""
        span = 5 * self.link.config.window
        while self.heard and self.heard[0][0] < k - span:
            self.heard.popleft()
        theirs = sum(n for _, n in self.heard) / (span * self.sim.pool.subchannels)
        most = self.link.config.share
        return min(most, max(2 * most / 3, 1 - 2 * theirs))

    def _busy(self, k: int) -> int:
        """Slots of this device in the last window and in the next one."""
        w, u, sim = self.link.config.window, self.device, self.sim
        return sum(s > k - w for s in sim._sent[u]) + sum(
            k < s <= k + w for g in sim._grants[u] for s, _ in g.resources)

    def plan(self, k: int, t: float):
        """Once per slot: look for the resources that are missing."""
        sim, cfg, u = self.sim, self.link.config, self.device
        if self.taken:
            self.taken = {s for s in self.taken if s > k}
        last = k + cfg.window
        grants = [g for g in sim._grants[u] if g.block is None or g.step]
        mine = [g for g in grants if g.flow is self]
        steady = [g for g in mine if g.step]
        for b in list(self.repeats):                                  # they go first, in a reserved slot if possible
            if not any(g.length == b.length for g in steady):
                if self._busy(k) >= 2 * cfg.window * cfg.share or (
                        sim.select(self, b.size, last, block=b, avoid=self.taken) is None):
                    break
                self.repeats.remove(b)
        need = self.waiting(k)
        if not need:
            return
        for g in mine:                                                # what they will take until the window ends
            n = 1 if not g.step else sum(s >= k for s in range(g.resources[0][0], last + 1, g.step))
            need -= n * (sim._bytes(self.top(g.length), g.length) - 8)
        if need <= 0:
            return
        share = self._share(k)
        if self.period:
            most = min(self.most, max(1, int(share * sim.pool.period_slots(self.period))))
            if len(steady) >= most:
                return
            length, index = sim._fit(self, 1 << 20)
            size = sim._bytes(index, length)
            if steady or need > cfg.window // 2 * size:
                if len(sim._used[u]) + len(mine) < cfg.parallel:
                    sim.select(self, size, last, self.period, avoid=self.taken)
                return
        else:
            share = min(share, 0.5)
        while need > 0 and self._busy(k) < 2 * cfg.window * share and len(sim._used[u]) + len(mine) < cfg.parallel:
            g = sim.select(self, min(need, 1 << 20), last, avoid=self.taken)
            if g is None:
                return
            mine.append(g)
            need -= sim._bytes(self.top(g.length), g.length) - 8


# ------------------------------------------------------------------------- the link
class _End:
    """What one device knows of the connection."""

    def __init__(self):
        self.state, self.number = "idle", 0                           # number of the connection
        self.held: deque = deque()                                    # packets that wait for it
        self.deadline = math.inf                                      # T400


class PeerLink:
    """The connection between two ``devices``, the first of which is the
    user of the first app.

    ``log``: what happened, as (time, device, event): ``"opens"``,
    ``"connected"``, ``"lost: ..."`` with the reason; ``signals``: the RRC
    messages, as (time, sender, name, bytes); ``bearers``: the data radio
    bearers; ``stats``: counters by sending device: ``blocks``,
    ``transmissions`` and the answers to them (``confirmed``, ``refused``,
    ``unanswered``), blocks that never arrived (``lost``: given up, or noise
    was taken for a confirmation), and ``bytes`` of the blocks; ``trace``: by
    sending device the first transmission of every block, as (time, MCS,
    sub-channels, bytes)."""

    def __init__(self, sim, first: int, second: int, bearers, flow_bearer, config: PeerConfig):
        self.sim, self.config, self.devices = sim, config, (first, second)
        self.settings = config.settings or replace(sim.settings, reselect_after=sim.settings.reselect_after or 9)
        n1, n2 = processing_symbols(sim.pool.scs_khz)
        sym = sim.pool.slot_s / 14
        self.tx_delay, self.rx_delay = n2 / 2 * sym, n1 / 2 * sym
        rows = radio_bearers(bearers, flow_bearer)
        self.bearers = [replace(r, priority=b.priority if b.priority is not None else _priority(b.qos))
                        for r, b in zip(rows, bearers)]
        round_trip = (config.window + sim.pool.psfch_gap + sim.pool.psfch_period + 1) * sim.pool.slot_s
        self.signalling = RadioBearer("SRB", 3, 3, RlcConfig(
            "AM", 12, t_reassembly=6 * round_trip, t_poll_retransmit=12 * round_trip,
            t_status_prohibit=0.0), PdcpConfig(12, srb=True), 1, sdap=False)
        self.stack = _PeerStack(bearers, self._deliver, self._control, self._element)
        self.stack.on_discard = lambda packet, now: self.on_drop(packet)
        self.ends = {"UL": _End(), "DL": _End()}
        self.flows = {"UL": _PeerFlow(self, "UL", first, second), "DL": _PeerFlow(self, "DL", second, first)}
        self.on_packet = self.on_drop = lambda *_: None
        self.log, self.signals, self.pdus = [], [], None
        self._transaction = 0

    def __repr__(self):
        return f"PeerLink({self.devices[0]} - {self.devices[1]}, {self.state})"

    # -- what the results show -----------------------------------------------------------
    @property
    def state(self) -> str:
        """``"idle"``, ``"connecting"``, ``"connected"`` or ``"lost"``, as the
        first device sees it."""
        return self.ends["UL"].state

    @property
    def stats(self) -> dict:
        return {f.device: f.stats for f in self.flows.values()}

    @property
    def trace(self) -> dict:
        return {f.device: f.trace for f in self.flows.values()}

    @property
    def setup(self) -> float:
        """Time from the start of the first set-up until it was complete
        (s)."""
        start = next((t for t, _, e in self.log if e == "opens"), math.nan)
        who = next((u for _, u, e in self.log if e == "opens"), None)
        return next((t for t, u, e in self.log if u == who and e == "connected"), math.nan) - start

    @staticmethod
    def identity(device: int, number: int) -> int:
        """Layer-2 identity (24 bits) of a device in connection ``number`` of
        this link."""
        return device & 0xFFF | (number & 0xFFF) << 12

    # -- set-up and release --------------------------------------------------------------
    def _note(self, d: str, event: str):
        self.log.append((self.sim.clock.now, self.flows[d].device, event))

    def _clear(self, d: str):
        """Release everything at one end."""
        self.stack.release(d, now=self.sim.clock.now)
        self.flows[d].reset()
        self.ends[d].deadline = math.inf

    def _prepare(self, d: str, number: int, state: str):
        """A new connection at one end, with its signalling bearer (SL-SRB3)."""
        self._clear(d)
        e = self.ends[d]
        e.number, e.state = number, state
        self.stack.configure(d, self.signalling, on_failure=lambda sn: self.fail(d, "too many repeats"))

    def _say(self, d: str, message: bytes):
        now = self.sim.clock.now
        self.signals.append((now, self.flows[d].device, read_message("SCCH", message)[0], message))
        self.stack.pdcp[d][3].submit(message, now)

    def connect(self, d: str = "UL"):
        """Open the connection from one end."""
        number = max(e.number for e in self.ends.values()) + 1
        self._prepare(d, number, "connecting")
        self._note(d, "opens")
        self._transaction = (self._transaction + 1) % 4
        self._say(d, bearer_message(self.bearers, self._transaction, self.config.report_within))
        self.ends[d].deadline = self.sim.clock.now + self.config.t400

    def fail(self, d: str, why: str):
        """One end has lost the connection (Clause 5.8.9.3)."""
        e = self.ends[d]
        if e.state in ("idle", "lost"):
            return
        self._note(d, f"lost: {why}")
        self._clear(d)
        e.state = "lost"
        while e.held:
            self.on_drop(e.held.popleft()[1])
        if self.config.again is not None:
            self.sim.clock.at(self.sim.clock.now + self.config.again, lambda n=e.number: self._retry(d, n))

    def _retry(self, d: str, number: int):
        if self.ends[d].state == "lost" and number == max(e.number for e in self.ends.values()):
            self.connect(d)

    def _connected(self, d: str, bearers):
        """The bearers of one end are ready: let the waiting packets go."""
        e = self.ends[d]
        for b in bearers:
            self.stack.configure(d, b, on_failure=lambda sn: self.fail(d, "too many repeats"))
        e.state, e.deadline = "connected", math.inf
        self._note(d, "connected")
        while e.held:
            self.stack.send(d, *e.held.popleft(), self.sim.clock.now)

    def _control(self, d: str, lcid: int, message: bytes, now: float):
        """A message on the signalling bearer has arrived."""
        me = _OTHER[d]
        e, (name, _, transaction) = self.ends[me], read_message("SCCH", message)
        if name == "rrcReconfigurationSidelink":
            self.sim.clock.at(now + self.config.rrc_delay, lambda n=e.number: self._configure(me, n, message))
        elif name == "rrcReconfigurationCompleteSidelink" and e.state == "connecting" and (
                transaction == self._transaction):
            self._connected(me, self.bearers)

    def _configure(self, d: str, number: int, message: bytes):
        """The device follows the configuration of its partner: formats and
        identities come from the message, timers and priorities are its
        own."""
        if self.ends[d].number != number or self.ends[d].state != "prepared":
            return
        rows, _, transaction = read_bearer_message(message)
        own = {b.identity: b for b in self.bearers}
        out = []
        for r in rows:
            b = own[r.identity]
            out.append(replace(b, lcid=r.lcid, flows=r.flows, sdap=r.sdap,
                               rlc=replace(b.rlc, mode=r.rlc.mode, sn_bits=r.rlc.sn_bits),
                               pdcp=replace(b.pdcp, sn_bits=r.pdcp.sn_bits, out_of_order=r.pdcp.out_of_order)))
        self._say(d, rrc_message("SCCH", "rrcReconfigurationCompleteSidelink", {}, transaction))
        self._connected(d, out)

    # -- data --------------------------------------------------------------------------------
    def send(self, d: str, flow: int, packet: bytes):
        """A packet of an app at one end."""
        e = self.ends[d]
        if e.state == "connected":
            self.stack.send(d, flow, packet, self.sim.clock.now)
        elif e.state == "lost":
            self.on_drop(packet)
        else:
            e.held.append((flow, packet))
            if e.state == "idle" and self.ends[_OTHER[d]].state not in ("connecting", "connected"):
                self.connect(d)

    def _arrived(self, d: str, load: _Load):
        """A transport block was decoded at the other end."""
        end = _OTHER[d]
        e = self.ends[end]
        if load.number > e.number:                                    # the partner has begun a new connection
            f = self.flows[end]
            known = f.report, f.taken, f.heard
            self._prepare(end, load.number, "prepared")
            f.report, f.taken, f.heard = known
        elif load.number < e.number or e.state in ("idle", "lost"):
            return
        if self.pdus is not None:
            self.pdus.append((self.sim.clock.now, self.flows[d].device, load.pdu))
        self.stack.receive(d, load.pdu, self.sim.clock.now)

    def _element(self, d: str, lcid: int, body: bytes, now: float):
        if lcid == CSI_REPORT:
            self.flows[_OTHER[d]].reported(body[0] >> 3 & 15)

    def _deliver(self, d: str, packet: bytes, now: float):
        self.on_packet(d, packet)

    def tick(self, k: int, t: float):
        """Once per slot: timers, then resources."""
        for d, e in self.ends.items():
            if t >= e.deadline:
                self.fail(d, "no answer to the set-up")
        if not self.stack.idle():
            self.stack.tick(t)
        for d, f in self.flows.items():
            if self.ends[d].state != "lost" and self.ends[d].number:
                f.plan(k, t)

    def summary(self) -> dict:
        """The main numbers, by sending device."""
        out = dict(state=self.state, setup_ms=1e3 * self.setup,
                   connections=sum(e == "connected" for _, u, e in self.log if u == self.devices[0]))
        for u, s in self.stats.items():
            n = s["transmissions"]
            out[u] = dict(s, attempts=n / s["blocks"] if s["blocks"] else math.nan,
                          error=s["refused"] / max(s["refused"] + s["confirmed"], 1))
        return out


# --------------------------------------------------------------- apps on direct links
class _Radio:
    """The direct links as the sockets of the apps see them."""

    def __init__(self, sim, apps, internet, capture, config):
        self.sim, self.n_users = sim, sim.channel.n
        groups: dict = {}                                             # pair of devices -> its apps
        for k, a in enumerate(apps):
            if a.peer is None or a.peer == a.user or not 0 <= a.peer < self.n_users:
                raise ValueError(f"{a.name or a.kind}: peer must be another device, 0 to {self.n_users - 1}")
            groups.setdefault(frozenset((a.user, a.peer)), []).append(k)
        self.links, self.routes = [], {}
        p, cfg = sim.pool, config
        harq = 3 * (cfg.window + p.psfch_gap + p.psfch_period + 1) * p.slot_s
        for ks in groups.values():
            first = apps[ks[0]]
            kinds: list = []
            for k in ks:
                if not any(apps[k].qos is q or apps[k].qos == q for q in kinds):
                    kinds.append(apps[k].qos)
            bearers = [q if isinstance(q, BearerConfig) else bearer_for(q[0] if isinstance(q, tuple) else q, harq)
                       for q in kinds]
            which = [next(i for i, q in enumerate(kinds) if apps[k].qos is q or apps[k].qos == q) for k in ks]
            link = PeerLink(sim, first.user, first.peer, bearers, which, cfg)
            self.links.append(link)
            for f, k in enumerate(ks):
                self.routes[k] = (link, f, apps[k].user != first.user)
        self.tx_delay = self.links[0].tx_delay
        self.gateway = Gateway(self, apps, range(len(apps)), internet or Internet(0.0, core_delay=0.0), capture)
        for link in self.links:
            link.on_packet, link.on_drop = self._out, self.gateway.dropped

    @property
    def now(self) -> float:
        return self.sim.clock.now

    def at(self, time: float, action):
        self.sim.clock.at(time, action)

    def _app_packet(self, u: int, d: str, flow: int, packet: bytes, arrival: float):
        link, f, turned = self.routes[flow]
        link.send(_OTHER[d] if turned else d, f, packet)

    def _out(self, d: str, packet: bytes):
        self.gateway.delivered("DL" if packet[12] == 198 else "UL", packet)
