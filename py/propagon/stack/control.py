"""Phones that start without a connection, on a simulated radio.

:class:`ConnectionDriver` is a :class:`propagon.stack.StackDriver` whose
users have to reach the network first. A packet for or from a phone starts
what happens in a real network: paging in the phone's paging occasion, random
access in the next PRACH occasion, the messages of
:mod:`propagon.stack.connection` over the simulated radio, and the packet at
last. Between packets the phone sleeps as its configuration says, and the
network ends connections that are not used.

:class:`Link` joins the two ends of one user's connection control with the
radio; :class:`RadioCell` holds what a cell broadcasts, its random access and
its paging occasions. The resources that broadcast, random access responses,
Msg3 and paging take are not taken from the data.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from .bearers import UserStack, radio_bearers
from .connection import ControlConfig, NetworkRrc, PhoneRrc
from .driver import StackDriver
from .drx import PDCCH, PDSCH, PUCCH, PUSCH, SSB, Drx, PowerModel, PowerResult
from .latency import processing_symbols, tdd_masks
from .mac import LCID, UplinkView, encode_mac_pdu
from .random_access import PrachOccasions, RandomAccess, Rar, RarGrant, encode_rar, msg3_offsets
from .rrc import NrCell, read_message, rrc_message
from .tables import l3_tables

__all__ = ["Connection", "ConnectionDriver", "Link", "Move", "RadioCell", "Signal"]

_FRAME = 0.010
_FIRST_RNTI, _LAST_RNTI = 0x4601, 0xFFEF


@dataclass
class Signal:
    """An RRC message on its way. ``user``; ``direction``; logical
    ``channel`` (``"CCCH"``, ``"DCCH"``, ``"PCCH"``); ``name`` and ``data``
    (bytes) of the message; ``sent``: when it was handed to the lower layers,
    ``received``: when the other end had it (s, None: never)."""
    user: int
    direction: str
    channel: str
    name: str
    data: bytes = field(repr=False)
    sent: float
    received: float | None = None


@dataclass
class Connection:
    """One attempt of a phone to get a connection, and what became of it;
    times in seconds, None: did not happen. ``user``; ``kind``: ``"setup"``
    or ``"resume"``; ``asked``: when the phone started its random access;
    ``preambles``: how many it sent; ``connected``: when it was in connected
    mode; ``first``: the first user packet at one of the two ends;
    ``ended``: when the phone left connected mode or gave up."""
    user: int
    kind: str
    asked: float
    preambles: int = 0
    connected: float | None = None
    first: float | None = None
    ended: float | None = None


@dataclass
class Move:
    """A connection that went on after its radio link had ended, or a second
    base station that was found. ``user``; ``kind``: ``"handover"``,
    ``"reestablishment"``, or for the second base station ``"addition"`` or
    ``"change"``; ``source`` and ``target``: physical cell identities
    (``target`` None: no cell found; ``source`` None: there was none);
    ``left``: when the phone stopped to listen to the source cell (s);
    ``arrived``: when its random access in the target cell succeeded, or
    None; ``last`` and ``first``: the last user packet that one end got
    before and the first one after that, or None."""
    user: int
    kind: str
    source: int
    target: int | None
    left: float
    arrived: float | None = None
    last: float | None = None
    first: float | None = None

    @property
    def interruption(self) -> float | None:
        """Time without a radio link (s)."""
        return None if self.arrived is None else self.arrived - self.left


class RadioCell:
    """A cell of the simulated radio. ``cell``: its :class:`NrCell`;
    ``heard``: the same cell as phones read it from its broadcast, whose two
    messages are ``mib`` and ``sib1``; ``closed``: it accepts no handovers."""

    def __init__(self, driver: "ConnectionDriver", index: int, cell: NrCell):
        self.driver, self.index, self.cell = driver, index, cell
        self.carrier, self.closed = cell.arfcn_dl, False
        self.mib, self.sib1 = cell.mib(), cell.sib1()
        self.heard = NrCell.read(self.sib1, cell.pci, cell.fc)
        self.slot_s = driver.clock.slot_s
        self.symbol = self.slot_s / 14
        fdd = cell.pattern.upper() == "FDD"
        self.ul_symbols = tdd_masks(cell.pattern, cell.special)[1]
        self.occasions = PrachOccasions(cell.access.prach, None if fdd else self.ul_symbols, self.symbol, cell.beams)
        self.n1, self.n2 = processing_symbols(cell.scs_khz)
        self.msg3 = msg3_offsets(cell.scs_khz)                        # (row, slots) of the time allocations
        self.dl, self.ul = driver.clock.dl[index], driver.clock.ul[index]
        self.lead = driver.clock.lead[index]
        self._down = np.flatnonzero(self.dl)
        self.dedicated = deque(range(cell.access.preambles, 64))      # preambles for handovers
        self.expected: dict = {}                                      # dedicated preamble -> Link
        self._rnti = _FIRST_RNTI - 1
        self._sent: dict = {}                                         # PRACH start -> [(Link, RandomAccess, occasion)]
        self._calls: dict = {}                                        # slot -> links to page
        self.paged: dict = {}                                         # slot -> paging message

    def rnti(self) -> int:
        """A free C-RNTI."""
        self._rnti = self._rnti + 1 if self._rnti < _LAST_RNTI else _FIRST_RNTI
        return self._rnti

    # -- slots ------------------------------------------------------------------
    def downlink_slot(self, t: float) -> int:
        """The first downlink slot that starts at ``t`` or later."""
        n = math.ceil(t / self.slot_s - 1e-6)
        while not self.dl[n % len(self.dl)]:
            n += 1
        return n

    def granted_slot(self, t: float) -> int:
        """The first uplink slot whose grant goes out at ``t`` or later."""
        n, P = math.ceil(t / self.slot_s - 1e-6), len(self.ul)
        while not (self.ul[n % P] and (n - self.lead[n % P]) * self.slot_s >= t - 1e-9):
            n += 1
        return n

    def feedback(self, t: float) -> float:
        """End of the HARQ feedback for a downlink block that ended at
        ``t``: one symbol, after the processing time N1."""
        s = math.ceil(t / self.symbol + self.n1 - 1e-6)
        while not self.ul_symbols[s % len(self.ul_symbols)]:
            s += 1
        return (s + 1) * self.symbol

    # -- random access ------------------------------------------------------------
    def preamble(self, link: "Link", ra: RandomAccess, occasion):
        """A phone sends its preamble in ``occasion``. The cell looks at all
        preambles of the occasion once, N2 symbols after its end."""
        key = round(occasion.start * 1e7)
        if key not in self._sent:
            self._sent[key] = []
            self.driver.at(occasion.end + self.n2 * self.symbol, lambda: self._respond(self._sent.pop(key)))
        self._sent[key].append((link, ra, occasion))
        link.mark(int(occasion.start / self.slot_s + 1e-6), PUSCH)

    def _respond(self, entries):
        """Answer the detected preambles with one response per RA-RNTI, in
        the first downlink slot whose grants lead to an uplink slot."""
        d, found = self.driver, {}
        entries = [e for e in entries if e[0].ra is e[1]]             # the others gave up in the meantime
        for link, ra, o in entries:
            if d.happens(link.u, self, "preamble", power=ra.target_power_dbm()):
                found.setdefault(o.rnti, set()).add(ra.preamble)
        if not found:
            return
        if d.meter is not None:
            for k in (k for ks in found.values() for k in ks):
                group = "Ded" if k >= self.cell.access.preambles else "A"
                d.meter.count(self.index, -1, f"RACH.Preamble{group}Cell")
        n, P = self.downlink_slot(d.now), len(self.ul)
        while (row := next((r for r, k in self.msg3 if self.ul[(n + k) % P]), None)) is None:
            n = self.downlink_slot((n + 1) * self.slot_s)
        for ra_rnti, preambles in found.items():
            answers = []
            for k in sorted(preambles):
                link = self.expected.get(k)
                if link is not None:
                    link.network.arrives()
                size = d.control.msg3_bytes if link is None else 2 * d.control.msg3_bytes
                answers.append(Rar(k, 0, RarGrant.for_bytes(size, self.cell.prbs, row), self.rnti()))
            pdu = encode_rar(answers)
            d.at(n * self.slot_s, lambda p=pdu, r=ra_rnti: d.record_pdu(n, "DL", None, 0, p, 2, r))
            who = [(link, ra) for link, ra, o in entries if o.rnti == ra_rnti]
            d.at((n + 1) * self.slot_s - 1e-8, lambda p=pdu, r=ra_rnti, w=who: self._heard(n, p, r, w))

    def _heard(self, n, pdu, ra_rnti, who):
        """The response of slot ``n`` reaches the phones that wait for it."""
        d, got = self.driver, {}
        for link, ra in who:
            if link.ra is ra and d.happens(link.u, self, "response"):
                link.mark(n, PDSCH)
                r = ra.response(pdu, ra_rnti, d.now)
                if r is not None:
                    got.setdefault(r.preamble, []).append((link, ra, r))
        offset = dict(self.msg3)
        for same in got.values():
            for link, ra, r in same:                                  # several phones with one grant disturb each other
                link.may_send(self, ra, r, n + offset[r.grant.time], len(same) == 1)

    # -- paging --------------------------------------------------------------------
    def paging_slot(self, tmsi: int, cycle: float | None, t: float) -> int:
        """First slot from time ``t`` on with the paging occasion of a phone
        (TS 38.304 Clause 7.1); ``cycle``: the phone's own cycle (s)."""
        p = self.cell.paging
        every, frame, i_s = p.occasion(tmsi % 1024, cycle)
        f = int(t / _FRAME + 1e-6)
        f += (frame - f) % every
        while True:
            first, k = round(f * _FRAME / self.slot_s), i_s * self.cell.beams
            P, m = len(self.dl), len(self._down)
            head = int(np.sum(self._down < first % P)) + k            # the k-th downlink slot from there on
            n = first - first % P + head // m * P + int(self._down[head % m])
            if n * self.slot_s >= t - 1e-9:
                return n
            f += every

    def call(self, n: int, link: "Link"):
        """Page a phone in slot ``n``."""
        if n not in self._calls:
            self._calls[n] = []
            self.driver.at(n * self.slot_s, lambda: self._page(n))
        self._calls[n].append(link)

    def _page(self, n: int):
        links = self._calls.pop(n)
        for link in links[32:]:                                       # one message holds 32 records
            self.call(self.paging_slot(link.network.tmsi, link.cycle, self.driver.now + self.slot_s), link)
        links = links[:32]
        pdu = rrc_message("PCCH", "paging", {"pagingRecordList": [{"ue-Identity": x.identity()} for x in links]})
        self.paged = {k: v for k, v in self.paged.items() if k >= n - 1}
        self.paged[n] = pdu
        for x in links:
            x.signals.append(Signal(x.u, "DL", "PCCH", "paging", pdu, self.driver.now))
        self.driver.record_pdu(n, "DL", None, 0, pdu, 1, self.cell.rnti("P-RNTI"))


class Link:
    """One phone between the two ends of its connection control and the
    radio: ``phone`` (:class:`PhoneRrc`) and ``network``
    (:class:`NetworkRrc`).

    ``tuned``: the cell in which the phone listens to an identity of its own;
    ``served``: the cell in which the network schedules the phone; data flow
    when both are the same. ``states``: (time, state) of the phone;
    ``signals``: its messages (:class:`Signal`); ``held``: packets that wait
    for a connection; ``over``: the driver whose radio carries the
    messages."""

    def __init__(self, driver: "ConnectionDriver", u: int, bearers, tmsi: int, k_amf: bytes):
        self.driver, self.u, self.cfg = driver, u, driver.control
        self.over: StackDriver = driver
        self.stack: UserStack = driver.stacks[u]
        self.rng = driver.rng
        self.held = {"DL": deque(), "UL": deque()}
        self.flowing = {"DL": False, "UL": False}
        self.tuned: RadioCell | None = None
        self.served: RadioCell | None = None
        self.ra: RandomAccess | None = None
        self.drx: Drx | None = None
        self.last_data = self.last_seen = 0.0                         # user data; any block at the phone
        self.last_got: float | None = None                            # a user packet that arrived
        self.connections: list = []                                   # Connection objects
        self.moves: list = []                                         # handovers and re-establishments
        self.detour = False                                           # downlink packets still go to the source cell
        self._way = 0.0                                               # when the last of them is in the target cell
        self.states: list = [(0.0, "idle")]
        self.signals: list = []
        self.arrivals: list = []                                      # (time, cell) of every successful random access
        self._message: bytes | None = None                            # for the common control channel
        self._msg3: bytes | None = None
        self._msg4: tuple | None = None                               # answer that the phone has not confirmed
        self._access: RadioCell | None = None
        self._told = False
        self._from = (None, 0)                                        # cell and identity of the message in work
        self._calling = False
        self._camping: object = None
        self._reserved: tuple | None = None
        self._pos = 0                                                 # slots before are in the activity record
        self.ue_id = 0                                                # number in the capture, new with every key
        self.stack.ue_mac.on_sr_failure = self._no_grant
        self.phone, self.network = self._ends(bearers, tmsi, k_amf)
        self._camp()

    def _ends(self, bearers, tmsi: int, k_amf: bytes) -> tuple:
        """The two ends of the connection control."""
        return (PhoneRrc(self, self.cfg, self.best(), tmsi, k_amf, self.rng),
                NetworkRrc(self, self.cfg, bearers, tmsi, k_amf))

    # -- time ------------------------------------------------------------------------
    @property
    def now(self) -> float:
        return self.driver.now

    def after(self, seconds: float, action):
        """Call ``action`` in ``seconds``."""
        self.driver.at(self.now + seconds, action)

    # -- what the phone's receiver does --------------------------------------------------
    def _listening(self, t: float) -> tuple[bool, float]:
        if self.ra is not None or (self.tuned is not None and self.drx is None):
            return True, math.inf
        return (False, math.inf) if self.tuned is None else self.drx.state(t)

    def advance(self, n: int):
        """Record up to slot ``n`` whether the phone listens to the control
        channel."""
        a, slot = self.driver.activity_of(self.u, n), self.driver.clock.slot_s
        while self._pos <= n:
            on, until = self._listening(self._pos * slot)
            stop = n + 1 if until >= (n + 1) * slot else min(max(math.ceil(until / slot - 1e-6), self._pos + 1), n + 1)
            if on:
                a[self._pos:stop] |= self.driver.listening_slots(self.u, self._pos, stop)
            self._pos = stop

    def _touch(self):
        """Before a change: record what was until now."""
        self.advance(math.ceil(self.now / self.driver.clock.slot_s - 1e-6) - 1)

    def heard(self, n: int) -> bool:
        """Did (or does) the phone listen to the control channel in slot
        ``n``, not later than the present one?"""
        self.advance(n)
        return bool(self.driver.activity[self.u, n] & PDCCH)

    def mark(self, n: int, what: int):
        """The phone does ``what`` in slot ``n`` (a bit of the activity)."""
        if n >= 0:
            self.driver.activity_of(self.u, n)[n] |= what

    def sleep(self, config):
        """Sleep cycles from now on (None: always awake while connected)."""
        self._touch()
        self.drx = Drx(config, self.driver.cells[0].cell.scs_khz, self.now) if config else None

    # -- the two ends and the radio ---------------------------------------------------------
    def _tune(self, cell: RadioCell | None):
        """The phone listens to its identity in ``cell`` (None: nowhere).
        Blocks that are still under way are void."""
        if cell is not self.tuned:
            self._touch()
            self.tuned = cell
            self.driver.epoch[self.u] += 1
        self._join()

    def _join(self):
        on = self.tuned is not None and self.tuned is self.served
        self.driver.linked[self.u] = on
        if on:
            self.driver._busy.add(self.u)

    def detach(self):
        """The phone leaves its cell and resets its MAC (TS 38.321 Clause
        5.12). A network that does not know about it notices soon."""
        self._touch()
        self.ra = None
        self._tune(None)
        self.stack.ue_mac.reset()
        if self.drx is not None:
            self.drx.reset(self.now)
        if self.served is not None:
            self.after(0.2, self._missing)

    def _missing(self):
        if self.served is not None and self.tuned is not self.served and self.network.procedure != "handover":
            self.network.exhausted()

    def serve(self, cell: NrCell):
        """The network schedules the phone in ``cell``."""
        self.served = c = self.driver.cell(cell.pci)
        self.driver.group[self.u] = c.index
        self.driver.views[self.u] = UplinkView(self.driver.sr_grant)
        self.driver._events[self.u] = []
        self._msg4 = None
        self.stack.quiet()
        self._join()

    def silence(self):
        """The network stops to schedule the phone."""
        self.served = None
        self._join()

    def leave(self):
        """The network has ended the connection."""
        self.silence()
        self.stack.quiet()
        self.flowing["DL"] = False
        self._free()

    def entered(self, side: str, state: str):
        """One end has changed its state."""
        if side == "UL":
            if state != self.states[-1][1]:
                self.states.append((self.now, state))
            if state == "connected":
                self._camping = None
                self.connections[-1].connected = self.now
            else:
                self._camp()
                if self.connections:
                    self.connections[-1].ended = self.now

    def begins_anew(self):
        """The network sets up a new connection because it does not know the
        one that the phone wanted to go on with."""
        if self.phone.procedure == "resume":
            self.connections[-1].kind = "setup"
        else:
            self.connections[-1].ended = self.now
            self.connections.append(Connection(self.u, "setup", self.now))

    # -- packets -----------------------------------------------------------------------------
    def enters(self, d: str, flow: int, packet: bytes, arrival: float):
        """An IP packet arrives at the sending end."""
        if d == "DL":
            self.last_data = self.now
            self._way = max(self._way, self.now + (self.cfg.xn if self.detour else 0.0))
            if self._way > self.now:                                  # through the source cell; the order stays
                return self.driver.at(self._way, lambda: self._enters(d, flow, packet, arrival))
        self._enters(d, flow, packet, arrival)

    def _enters(self, d: str, flow: int, packet: bytes, arrival: float):
        if self.flowing[d]:
            self.stack.send(d, flow, packet, arrival)
            return
        self.held[d].append((flow, packet, arrival))
        if d == "UL":
            self.phone.connect()
        else:
            self.page()

    def open(self, end: str):
        """The data bearers of one end are ready."""
        self.flowing[end] = True
        while self.held[end]:
            self.stack.send(end, *self.held[end].popleft())
        self.driver._busy.add(self.u)

    def close(self, end: str):
        """New packets wait from now on."""
        self.flowing[end] = False

    def take_back(self, end: str):
        """Packets that wait in the bearers of one end wait for the next
        connection instead."""
        back = []
        for b in (b for b in self.phone.bearers.values() if b.kind == "DRB"):
            p = self.stack.pdcp[end].get(b.lcid)
            for sdu, t in p.queue if p is not None else ():
                back.append((b.flows[0] - 1 if not b.sdap else (sdu[0] & 0x3F) - 1, sdu[1:] if b.sdap else sdu, t))
            if p is not None:
                p.queue.clear()
                p.queued = 0
        self.held[end].extendleft(sorted(back, key=lambda x: -x[2]))

    def waits(self, end: str) -> bool:
        """Do packets wait for a connection at one end? Suspended bearers may
        hold some, too."""
        return bool(self.held[end]) or any(p.queue for lcid, p in self.stack.pdcp[end].items() if lcid >= 4)

    def wake(self):
        """The phone may try to connect (again)."""
        if self.waits("UL"):
            self.after(0.0, self.phone.connect)

    # -- signalling --------------------------------------------------------------------------
    def count(self, name: str, cell: NrCell):
        """One more event ``name`` in a cell, for a :class:`Meter`."""
        if self.driver.meter is not None:
            self.driver.meter.count(self.driver.cell(cell.pci).index, self.u, name)

    def send(self, side: str, name: str, message: bytes, srb: int = 1):
        """Send a message on SRB1 or, for the core network, on SRB2."""
        self.signals.append(Signal(self.u, side, "DCCH", name, message, self.now))
        self.over.stacks[self.u].pdcp[side][srb].submit(message, self.now)
        self.over._busy.add(self.u)

    def control(self, d: str, lcid: int, message: bytes, now: float):
        """A message has arrived."""
        s = next((s for s in reversed(self.signals) if s.received is None and s.direction == d and s.data == message),
                 None)
        if s is not None:
            s.received = now
        if d == "DL":
            self.phone.receive(lcid, message)
        elif lcid:
            self.network.receive(lcid, message)
        else:
            self.network.receive(0, message, cell=self._from[0].cell, rnti=self._from[1])

    def routed(self):
        """The core network sends the data to the cell that serves the phone
        now."""
        self.driver.routed(self.u)

    def rediscover(self, servers):
        """The phone has to look for its servers again: a list of (lowest,
        highest) address, None for all."""
        g = self.driver.gateway
        if g is not None:
            g.rediscover(self.u, [a for a, app in g.servers.items() if app.user == self.u and (
                servers is None or any(low <= a <= high for low, high in servers))])

    def grant_after(self, seconds: float):
        """The network knows when the phone must have its answer ready and
        grants the uplink then, without waiting for a request."""
        d = self.over
        epoch = d.epoch[self.u]

        def grant():
            if d.linked[self.u] and d.epoch[self.u] == epoch:
                d.views[self.u].request(self.now)
                d._busy.add(self.u)

        self.after(seconds, grant)

    # -- random access ------------------------------------------------------------------------
    def access(self, name: str, message: bytes):
        """Random access with a message for the common control channel."""
        self.signals.append(Signal(self.u, "UL", "CCCH", name, message, self.now))
        if name != "rrcReestablishmentRequest":
            self.connections.append(Connection(self.u, self.phone.procedure, self.now))
        self._camping = None
        self.ue_id = self.driver.new_id(self.u)
        self.rekeyed()
        self._start(self.driver.cell(self.phone.cell.pci), message)

    def join(self, target: NrCell, preamble: int | None):
        """Random access in the target cell of a handover."""
        self.ue_id = self.driver.new_id(self.u)
        self.rekeyed()
        self._start(self.driver.cell(target.pci), None, preamble)

    def rekeyed(self):
        """The phone has new keys. They go with its number in the capture,
        because Wireshark knows one set of keys per number."""
        if self.phone.secure:
            self.driver.ue_keys[self.ue_id - 1][1] = copy.copy(self.phone.keys)

    def _no_grant(self):
        """Scheduling requests were not answered (TS 38.321 Clause 5.4.4)."""
        if self.ra is None and self.tuned is not None:
            self._start(self.tuned, None)

    def _start(self, cell: RadioCell, message: bytes | None, preamble: int | None = None):
        self._touch()
        self.ra = RandomAccess(self.phone.cell.access, cell.slot_s, self.now, self.rng, preamble)
        self._access, self._message, self._msg3, self._told = cell, message, None, False
        self._select()

    def _select(self):
        """Send a preamble in the next occasion."""
        ra, cell = self.ra, self._access
        beam = self.driver.beam(self.u, cell)
        o, _ = ra.transmit(cell.occasions.next(max(ra.ready, self.now), beam), beam)
        if self.phone.procedure in ("setup", "resume"):
            self.connections[-1].preambles += 1
        cell.preamble(self, ra, o)
        self._watch()

    def _watch(self):
        """Let the timer of the random access expire."""
        ra, until = self.ra, self.ra.deadline

        def expire():
            if self.ra is ra and ra.deadline == until:
                ra.tick(self.now)
                self._again()

        self.driver.at(until, expire)

    def _again(self):
        ra = self.ra
        if self._message is not None:                                 # a temporary identity is void
            self._tune(None)
        if ra.problem and not self._told:
            self._told = True
            self.phone.access_problem()
        if self.ra is ra:
            self._select()

    def may_send(self, cell: RadioCell, ra: RandomAccess, r: Rar, n: int, alone: bool):
        """A random access response gave the phone the uplink slot ``n``;
        ``alone``: no other phone uses the same grant."""
        if ra.state == "done":                                        # a preamble of its own: the phone has arrived
            self._touch()
            self.ra = None
            self._arrived(cell)
        self.driver.at(n * cell.slot_s, lambda: self._send(cell, ra, r, n, alone, 1))

    def _arrived(self, cell: RadioCell):
        self._reached(cell)
        self._tune(cell)
        self.phone.arrived()

    def _reached(self, cell: RadioCell):
        """Random access has succeeded."""
        self.arrivals.append((self.now, cell.index))
        m = self.moves[-1] if self.moves else None
        if m is not None and m.arrived is None and self.phone.procedure == m.kind:
            m.target, m.arrived = cell.cell.pci, self.now

    def leaves(self, kind: str, target: int | None):
        """The phone leaves its cell for another one, or has lost it."""
        self.moves.append(Move(self.u, kind, self.phone.cell.pci, target, self.now, last=self.last_got))

    def got(self, now: float):
        """A user packet has arrived at one of the two ends."""
        self.last_data = self.last_got = now
        if self.connections[-1].first is None:
            self.connections[-1].first = now
        if self.moves and self.moves[-1].arrived is not None and self.moves[-1].first is None:
            self.moves[-1].first = now

    def _send(self, cell: RadioCell, ra: RandomAccess, r: Rar, n: int, alone: bool, tries: int):
        """Msg3, or the first block after a contention-free random access."""
        d = self.driver
        if (self.tuned if ra.state == "done" else self.ra) is not (cell if ra.state == "done" else ra):
            return
        if self._msg3 is None:
            size = r.grant.bytes(cell.cell.prbs)
            if self._message is not None:
                lcid = LCID.CCCH_48 if len(self._message) == 6 else LCID.CCCH
                self._msg3 = encode_mac_pdu(size, [(lcid, self._message)], uplink=True)
            else:
                own = [] if ra.state == "done" else [(LCID.C_RNTI, self.phone.c_rnti.to_bytes(2, "big"))]
                self._msg3 = self.stack.build("UL", size, self.now, own)[0]
        pdu = self._msg3
        d.record_pdu(n, "UL", self.u, 0, pdu, 3, self.phone.c_rnti if ra.state == "done" else r.tc_rnti)
        self.mark(n, PUSCH)
        end = (n + 1) * cell.slot_s
        if ra.state != "done":
            ra.msg3_sent(end)
            self._watch()
            self._tune(cell)
        if alone and d.happens(self.u, cell, "msg3", grant=r.grant, tries=tries):
            d.at(end + d.rx_delay, lambda: self._reaches(cell, r.tc_rnti, pdu))
        elif tries < d.control.msg3_transmissions:
            m = cell.granted_slot(end + d.rx_delay)
            d.at(m * cell.slot_s, lambda: self._send(cell, ra, r, m, alone, tries + 1))

    def _reaches(self, cell: RadioCell, rnti: int, pdu: bytes):
        """The network has decoded Msg3. It ignores an identity that it does
        not know."""
        known = self.network.expected_rnti, self.network.c_rnti if self.served is cell else None
        if self._message is None and self.phone.c_rnti not in known:
            return
        self._from = (cell, rnti)
        bsr = self.stack.receive("UL", pdu, self.now)
        if self._message is None:                                     # a grant tells the phone that it was heard
            v = self.driver.views[self.u]
            order = v.granted(len(pdu))
            if bsr is not None:
                v.report(order, bsr, self.now)
            v.request(self.now)
        self.driver._busy.add(self.u)

    def element(self, d: str, lcid: int, body: bytes, now: float):
        """A MAC control element has arrived."""
        ra = self.ra
        if d == "DL" and lcid == LCID.CONTENTION_RESOLUTION and ra is not None and ra.state == "contention":
            if self._message is not None and body == self._message[:6]:
                ra.resolved()
                self._touch()
                self.ra, self._msg4, self.phone.c_rnti = None, None, ra.tc_rnti
                self._reached(self.tuned)
            else:
                ra.collided(now)
                self._again()
        elif d == "UL" and lcid == LCID.C_RNTI and int.from_bytes(body, "big") == self.network.expected_rnti:
            self.network.arrives()

    def granted(self):
        """The phone got a grant for new data under its own identity."""
        ra = self.ra
        if ra is not None and ra.state == "contention" and self._message is None:
            ra.resolved()
            self._touch()
            self.ra = None
            self.stack.ue_mac.sr_counter = 0
            self._arrived(self.tuned)

    def answer(self, request: bytes, name: str | None = None, message: bytes | None = None):
        """Msg4: tell the phone that its ``request`` won, with a message on
        the common control channel."""
        if message is not None:
            self.signals.append(Signal(self.u, "DL", "CCCH", name, message, self.now))
        self._msg4 = (request[:6], message)
        self.lost("DL")

    def lost(self, d: str):
        """HARQ gave up a block. Nothing below repeats Msg4, so it is sent
        again until the phone has it."""
        if d == "DL" and self._msg4 is not None:
            self.stack.quiet()
            self.stack.elements.append((LCID.CONTENTION_RESOLUTION, self._msg4[0]))
            if self._msg4[1] is not None:
                self.stack.common(self._msg4[1])
            self.driver._busy.add(self.u)

    def takes(self, pdu: bytes) -> bool:
        """Does the phone take a downlink PDU? While it waits for Msg4 only
        one that names it (TS 38.321 Clause 5.1.5)."""
        waits = self.ra is not None and self.ra.state == "contention" and self._message is not None
        return not waits or pdu[0] & 0x3F == LCID.CONTENTION_RESOLUTION

    # -- handover ------------------------------------------------------------------------------
    def cell(self, pci: int) -> NrCell | None:
        """The neighbour with this identity."""
        c = self.driver.cell(pci)
        return None if c is None else c.cell

    def carrier(self, pci: int) -> int | None:
        """NR-ARFCN of a cell."""
        c = self.driver.cell(pci)
        return None if c is None else c.carrier

    def others(self, cell: NrCell) -> list:
        """Cells on other carriers than ``cell``."""
        f = self.carrier(cell.pci)
        return [c.cell for c in self.driver.cells if c.carrier != f]

    def offsets(self, cell: NrCell) -> dict:
        """Cell individual offsets for phones in ``cell``: physical cell
        identity -> dB, 0 for cells that only have one elsewhere."""
        table = self.driver.offsets
        return {**{p: 0 for row in table.values() for p in row}, **table.get(cell.pci, {})}

    def report_period(self, cell: NrCell) -> float | None:
        """How often phones in ``cell`` report all cells that they hear (s),
        None: never. ``driver.reporting`` can ask for it, or for more."""
        asked = [x for x in (self.cfg.report_period, self.driver.reporting.get(cell.station)) if x]
        return min(asked, default=None)

    def admits(self, cell: NrCell) -> bool:
        """Does a cell accept handovers? Not while it is being closed."""
        return not self.driver.cell(cell.pci).closed

    def choose(self, cells: list, go):
        """The network has to choose one of ``cells``, best first, for the
        phone and to call ``go`` with it. ``driver.adviser`` may do this in
        its place."""
        if self.driver.adviser is None:
            go(cells[0])
        else:
            self.driver.adviser(self.u, cells, go)

    def reserve(self, target: NrCell, dedicated: bool) -> tuple[int, int | None]:
        """An identity in the target cell and, if there is one left, a
        preamble for this phone alone."""
        c = self.driver.cell(target.pci)
        self._free()
        preamble = c.dedicated.popleft() if dedicated and c.dedicated else None
        if preamble is not None:
            c.expected[preamble] = self
            self._reserved = (c, preamble)
        return c.rnti(), preamble

    def _free(self):
        if self._reserved is not None:
            c, preamble = self._reserved
            del c.expected[preamble]
            c.dedicated.append(preamble)
            self._reserved = None

    def settled(self):
        """The handover is complete."""
        self._free()

    def search(self, found):
        """Look for a cell after a failure; ``found`` is called with it. The
        time is what TS 38.133 Clause 6.2.1 allows for a known cell."""
        t = l3_tables()["mobility_ms"]["reestablishment"]
        period = self.phone.cell.ssb_period
        wait = 1e-3 * (t["detection"] + max(t["known"][0], 1e3 * t["known"][1] * period)) + period

        def look():
            if self.phone.procedure == "reestablishment":
                cell = self.best()
                if self.driver.level(self.u, cell.pci) < cell.min_level_dbm:
                    self.after(period, look)
                else:
                    found(cell)

        self.after(self.cfg.phone * wait, look)

    def best(self) -> NrCell:
        """The best cell for a phone without a connection, as it reads its
        broadcast."""
        return self.driver.cells[self.driver.camp(self.u)].heard

    # -- paging ------------------------------------------------------------------------------------
    @property
    def cycle(self) -> float | None:
        """The phone's own paging cycle while it is suspended (s)."""
        c = self.phone.context
        return None if c is None else c["cycle"]

    def identity(self) -> dict:
        """What the network calls the phone by."""
        n = self.network
        if n.state == "inactive":
            return {"fullI-RNTI": n.context["full"]}
        return {"ng-5G-S-TMSI": f"{n.tmsi:048b}"}

    def page(self):
        """Data wait in the network for a phone without a connection: call it
        in its paging occasions until it answers."""
        if self.waits("DL") and not self._calling and self.network.state in ("idle", "inactive"):
            self._calling = True
            self.after(self.cfg.core if self.network.state == "idle" else self.cfg.network, self._call)

    def _call(self):
        cell = self.driver.cell(self.phone.cell.pci)                  # all cells around call it; here it listens
        n = cell.paging_slot(self.network.tmsi, self.cycle, self.now + cell.slot_s)

        def call():
            if self.waits("DL") and self.network.state in ("idle", "inactive"):
                cell.call(n, self)
                self.driver.at((n + 1) * cell.slot_s, self._call)
            else:
                self._calling = False

        self.driver.at((n - 1) * cell.slot_s, call)

    def _camp(self):
        """A phone without a connection measures its cell and looks for a
        paging message once per cycle."""
        token = self._camping = object()

        def plan():
            if self._camping is not token:
                return
            if self.phone.procedure is None:
                self.phone.cell = self.best()
            cell = self.driver.cell(self.phone.cell.pci)
            n = cell.paging_slot(self.phone.tmsi, self.cycle, self.now)
            self.driver.at((n + 1) * cell.slot_s - 1e-8, lambda: look(cell, n))

        def look(cell, n):
            if self._camping is not token:
                return
            period = round(cell.cell.ssb_period / cell.slot_s)
            self.mark((n - 1) // period * period, SSB)                # the last SS/PBCH block before
            pdu = cell.paged.get(n)
            self.mark(n, PDCCH if pdu is None else PDCCH | PDSCH)
            if pdu is not None and self.driver.happens(self.u, cell, "paging"):
                s = next((s for s in reversed(self.signals) if s.data == pdu), None)
                if self.phone.paged(read_message("PCCH", pdu)[1]["pagingRecordList"]) and s is not None:
                    s.received = self.now
            self.after(cell.slot_s, plan)

        self.driver.at(self.driver.now, plan)

    # -- what the radio reports ---------------------------------------------------------------------
    def requested(self):
        """The phone sent a scheduling request in this slot."""
        self.mark(self.driver.n, PUCCH)
        if self.drx is not None:
            self._touch()
            self.drx.awake.add("scheduling request")

    def new_block(self, d: str):
        """A block with new data was scheduled for this slot."""
        n = self.driver.n
        if d == "UL":
            self.granted()
            n -= self.driver.lead(self.u)
        if self.drx is not None:
            self.advance(self.driver.n)
            self.drx.new_transmission(n * self.driver.clock.slot_s + 2 * self.drx.symbol)

    def built(self):
        """The phone has filled an uplink block; a buffer status report in it
        cancels a scheduling request."""
        if self.drx is not None and not self.stack.ue_mac.sr_pending:
            self.drx.awake.discard("scheduling request")

    def transmitted(self, d: str, harq: int, t_end: float, ok: bool):
        """A block was sent (again) and ended at ``t_end``."""
        if self.tuned is None:
            return
        self.last_seen = t_end if ok or d == "UL" else self.last_seen
        if d == "UL":
            self.mark(self.driver.n, PUSCH)
        else:
            self.mark(self.driver.n, PDSCH)
            t_end = self.tuned.feedback(t_end)
            self.mark(math.ceil(t_end / self.driver.clock.slot_s - 1e-6) - 1, PUCCH)
        if self.drx is not None:
            self.advance(self.driver.n)
            self.drx.harq(d, harq, t_end, ok)


class ConnectionDriver(StackDriver):
    """Protocol stacks with connection control. ``control``:
    :class:`ControlConfig`; ``seed``: random access, detection and phone
    identities; the other parameters as for :class:`StackDriver`.

    The radio gives ``cells``, a list of :class:`NrCell`; optionally
    ``camp(user)``: index of the best cell for a phone without a connection,
    ``level(user, cell index)``: its RSRP (dBm), ``beam(user, cell index)``
    and ``chance(user, cell index, what, **how)``: probability that a
    ``"preamble"`` (``power``: its target power, dBm), a ``"response"``, a
    ``"msg3"`` (``grant``: its :class:`RarGrant`, ``tries``: how often it was
    sent) or a ``"paging"`` message gets through. ``links`` has a
    :class:`Link` for every user, ``activity``
    (users, slots) what its phone does in every slot, in the bits of
    :class:`propagon.stack.PowerModel`."""
    link_type: type = Link

    def __init__(self, traffic, flows: dict, n_users: int, control: ControlConfig | None = None, seed=0, **kw):
        self.control = control or ControlConfig()
        self.links: list[Link] = []
        self.rng = np.random.default_rng([0 if seed is None else seed, 0x3831])
        kw.setdefault("mac", self.control.mac)
        super().__init__(traffic, flows, n_users, **kw)
        self.sdap_headers = kw.get("sdap", True)
        self.linked[:] = False
        self.activity = np.zeros((self.n_users, 0), np.uint8)
        self.cells: list[RadioCell] = []
        self.offsets: dict = {}                                       # serving PCI -> {neighbour PCI: dB}
        self.reporting: dict = {}                                     # base station -> how often phones report (s)
        self.adviser = None                                           # who chooses the target cells, see Link.choose
        self.ue_keys: list = []                                       # per number in the capture: [user, KeyChain]

    def _make_stack(self, u: int, mac, sdap: bool) -> UserStack:
        s = UserStack(self.bearers, self.flow_bearer, mac, lambda d, p, t: self._got(u, d, p, t), sdap, connect=False,
                      control=lambda *a: self.links[u].control(*a), element=lambda *a: self.links[u].element(*a))
        return s

    def attach(self, radio) -> dict:
        self.radio = radio
        side = super().attach(radio)
        self.cells = [RadioCell(self, i, c) for i, c in enumerate(radio.cells)]
        self._by_pci = {c.cell.pci: c for c in self.cells}
        if len(self._by_pci) < len(self.cells):
            raise ValueError("every cell needs its own physical cell identity")
        c = self.control
        plan = [replace(b, ciphered=c.ciphering or c.nea == 0, integrity=c.integrity)
                for b in radio_bearers(self.bearers, self.flow_bearer, self.sdap_headers)]
        if self.record:                                               # the capture shows the broadcast once per cell
            for c in self.cells:
                self.record_pdu(0, "DL", None, 0, c.mib, 0, 0)
                self.record_pdu(0, "DL", None, 0, c.sib1, 4, c.cell.rnti("SI-RNTI"))
        for u in range(self.n_users):
            tmsi = 1 << 38 | 1 << 32 | int(self.rng.integers(1 << 32))
            self.links.append(self.link_type(self, u, plan, tmsi, self.rng.bytes(32)))
        return side

    # -- what the radio knows -------------------------------------------------------
    def cell(self, pci: int) -> RadioCell | None:
        return self._by_pci.get(pci)

    def camp(self, u: int) -> int:
        f = getattr(self.radio, "camp", None)
        return int(f(u)) if f else int(self.group[u])

    def level(self, u: int, pci: int) -> float:
        f = getattr(self.radio, "level", None)
        return float(f(u, self._by_pci[pci].index)) if f else math.inf

    def beam(self, u: int, cell: RadioCell) -> int:
        f = getattr(self.radio, "beam", None)
        return int(f(u, cell.index)) if f else 0

    def happens(self, u: int, cell: RadioCell, what: str, **how) -> bool:
        """Does a message outside the data channel get through?"""
        f = getattr(self.radio, "chance", None)
        p = f(u, cell.index, what, **how) if f else 0.9 if what == "msg3" else 0.99
        return bool(self.rng.random() < p)

    def lead(self, u: int) -> int:
        """Slots between the present uplink slot of a user and its grant."""
        lead = self.clock.lead[self.group[u]]
        return int(lead[self.n % len(lead)])

    # -- record -----------------------------------------------------------------------
    def activity_of(self, u: int, n: int) -> np.ndarray:
        """The activity record of a user, long enough for slot ``n``."""
        have = self.activity.shape[1]
        if n >= have:
            more = max(n + 1 - have, have, 4096)
            self.activity = np.concatenate([self.activity, np.zeros((self.n_users, more), np.uint8)], 1)
        return self.activity[u]

    def listening_slots(self, u: int, a: int, b: int) -> np.ndarray:
        """PDCCH for the downlink slots among the slots ``a`` to ``b`` - 1."""
        link = self.links[u]
        cell = link.tuned or link._access or self.cells[0]
        return cell.dl[np.arange(a, b) % len(cell.dl)].astype(np.uint8) * PDCCH

    def record_pdu(self, n: int, d: str, u, harq: int, pdu: bytes, kind: int, rnti: int):
        """Keep a PDU outside the data channel for the capture. ``kind``: 0
        none, 1 P-RNTI, 2 RA-RNTI, 3 C-RNTI, 4 SI-RNTI; ``u`` None: for
        everybody."""
        if self.record and (u is None or u in self.record):
            ue = 0 if u is None else self.links[u].ue_id
            self.log.append((n * self.clock.slot_s, d, u, harq, n, pdu, kind, rnti, ue))

    def _record(self, t, d, u, harq, pdu):
        link = self.links[u]
        rnti = link.phone.c_rnti if link.ra is None or link.ra.tc_rnti is None else link.ra.tc_rnti
        self.log.append((t, d, u, harq, self.n, pdu, 3, rnti, link.ue_id))

    def new_id(self, u: int) -> int:
        """A new number for user ``u`` in the capture."""
        self.ue_keys.append([u, None])
        return len(self.ue_keys)

    # -- slots -----------------------------------------------------------------------------
    def _wanted(self, u: int, t: float) -> float:
        if not self.linked[u] or not self.links[u].heard(self.n):
            return 0.0
        return super()._wanted(u, t)

    def _enters(self, u: int, d: str, flow: int, packet: bytes, arrival: float):
        self.links[u].enters(d, flow, packet, arrival)

    def _uplink_slot(self, t: float):
        super()._uplink_slot(t)
        ul = self.side["UL"].unsent
        for u in np.flatnonzero(ul):
            if not self.linked[u] or (self.grant == "dynamic" and not self.links[u].heard(self.n - self.lead(u))):
                ul[u] = 0.0

    def _may_ask(self, u: int) -> bool:
        return self.links[u].tuned is not None                        # also when the network does not listen any more

    def _requested(self, u: int):
        self.links[u].requested()

    def _fill(self, d: str, u: int, tbs: int, need: np.ndarray, parts: dict | None = None):
        self.links[u].new_block(d)
        out = super()._fill(d, u, tbs, need, parts)
        if d == "UL":
            self.links[u].built()
        return out

    def _attempt(self, d: str, u: int, segs, t_end: float, ok: bool):
        if segs[2] == self.epoch[u]:
            self.links[u].transmitted(d, segs[3], t_end, ok)

    def _listens(self, d: str, u: int) -> bool:
        return bool(self.linked[u]) and self.links[u].heard(self.n - (self.lead(u) if d == "UL" else 0))

    def _lost(self, d: str, u: int, segs):
        if segs[2] == self.epoch[u]:
            self.links[u].lost(d)

    def _received(self, way: str, u: int, pdu: bytes, order):
        if way == "UL" or self.links[u].takes(pdu):
            super()._received(way, u, pdu, order)
        if way == "UL":
            self.links[u].network.check()

    def _got(self, u: int, d: str, packet: bytes, now: float):
        self.links[u].got(now)
        self._deliver(d, packet, now)

    def where(self, u: int) -> int:
        link = self.links[u]
        return self.cell((link.best() if link.phone.state in ("idle", "inactive") else link.phone.cell).pci).index

    def inform(self, u: int, addresses, delay: float = 0.0):
        self.at(self.now + delay, lambda: self.links[u].network.inform(addresses))

    def finish(self, t_end: float):
        super().finish(t_end)
        n = int(round(t_end / self.clock.slot_s))
        for link in self.links:
            link.advance(n - 1)
        self.activity = self.activity[:, :n]

    # -- results --------------------------------------------------------------------------------
    def _of(self, name: str, u: int | None) -> list:
        return [x for link in (self.links if u is None else [self.links[u]]) for x in getattr(link, name)]

    def power(self, u: int, model: PowerModel | None = None) -> PowerResult:
        """Relative power of phone ``u`` over the run."""
        return (model or PowerModel()).evaluate(self.activity[u], self.clock.slot_s)

    def signals(self, u: int | None = None) -> list[Signal]:
        """The RRC messages of one user or of all, in the order of sending."""
        return sorted(self._of("signals", u), key=lambda s: s.sent)

    def connections(self, u: int | None = None) -> list[Connection]:
        """All attempts to connect."""
        return sorted(self._of("connections", u), key=lambda c: c.asked)

    def moves(self, u: int | None = None) -> list[Move]:
        """All handovers and re-establishments."""
        return sorted(self._of("moves", u), key=lambda m: m.left)

    def failures(self, u: int | None = None) -> list[tuple]:
        """(time, user, cause) of everything that went wrong in the phones:
        an expired timer (``"T300"``, ``"T301"``, ``"T310"``, ``"T311"``,
        ``"T319"``), ``"handoverFailure"`` (T304), ``"RLC"`` (no
        acknowledgement), ``"random access"``, ``"integrity"`` or
        ``"no data"``."""
        links = self.links if u is None else [self.links[u]]
        return sorted((t, x.u, why) for x in links for t, why in x.phone.failures)
