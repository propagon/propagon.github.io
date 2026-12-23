"""Protocol bench: the layer 2 stacks of one cell over a simple radio.

The radio has slots, a TDD pattern, resource block groups, a scheduler and
HARQ, but no channel: every user has a fixed number of bits per resource
block group, and transport blocks fail at random with a given probability.
Everything above it (MAC, RLC, PDCP, SDAP) is the real protocol code. This
runs in milliseconds and has known answers; use
:class:`propagon.stack.StackSimulation` for a radio with physics and
:class:`propagon.stack.DriveTest` for phones that move between cells.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..system.scheduler import MaxRate, ProportionalFair, RoundRobin, make_scheduler
from .connection import ControlConfig
from .control import ConnectionDriver
from .driver import QosScheduler, SlotClock, StackDriver, StackResult
from .internet import Internet
from .latency import _PATTERNS, processing_symbols, tdd_masks
from .meter import Meter
from .rrc import NrCell
from .slices import SliceShares

__all__ = ["ProtocolBench"]

_BUILT_IN = (ProportionalFair, RoundRobin, MaxRate, QosScheduler)


@dataclass(eq=False)
class _Block:
    u: int
    rbgs: int
    segs: object
    bits: float
    how: object = None                                                # what the radio wants to know again
    parts: dict | None = None                                         # its groups by slice, where slices have shares
    tx: int = 0
    due: int = 0
    log: object = None                                                # what the meter keeps about it


class SlotRadio:
    """What the simple radios have in common: cells with the same duplex
    pattern, the times of HARQ, and a scheduler that shares the ``rbgs``
    resource block groups of every cell (one number, or one per cell),
    within the limits that ``slices`` sets for network slices. A subclass
    says how many bits a group carries (:meth:`_rates`), how large a
    transport block gets (:meth:`_size`) and whether it is decoded
    (:meth:`_decoded`).

    ``meter``: a :class:`Meter` that counts what the base stations do;
    ``ric``: a controller, an object whose method ``connect(radio)`` is
    called before the first slot (see :mod:`propagon.oran`).

    ``actions``: (time in s, function) pairs; every function is called at its
    time with the radio, for example to switch a cell off or to
    :meth:`relocate` a server. While it runs,
    ``shares`` (:class:`SliceShares`) has the resource shares of the slices,
    ``asleep`` says which cells are switched off, ``turns`` counts the slots
    per direction, and ``used`` and ``avail`` the resource block groups per
    direction and cell."""
    slices: dict | None = None
    actions: tuple = ()
    meter: Meter | None = None
    ric: object = None
    n_cells = 1

    def _timing(self):
        """Slots, symbols and processing times from ``scs_khz``,
        ``capability``, ``pattern`` and ``special``."""
        self.slot_s = 1e-3 / (self.scs_khz / 15)
        self.n1, self.n2 = processing_symbols(self.scs_khz, self.capability)
        self.pat = "F" if self.pattern.upper() == "FDD" else _PATTERNS.get(self.pattern.upper(), self.pattern.upper())
        self.dl_mask, self.ul_mask = tdd_masks(self.pattern, self.special)

    def _delays(self) -> dict:
        """The delays of :class:`StackDriver` that follow from the
        processing times."""
        sym = self.slot_s / 14
        return dict(tx_delay=self.n2 / 2 * sym, rx_delay=self.n1 / 2 * sym, sched_delay=self.n1 / 2 * sym)

    def _symbol(self, ready: float, mask) -> int:
        """First symbol >= ``ready`` of ``mask``."""
        s = math.ceil(ready - 1e-9)
        while not mask[s % len(mask)]:
            s += 1
        return s

    def _slot(self, ready: float, kinds: str) -> int:
        """First slot of ``kinds`` that starts at symbol ``ready`` or later."""
        n = math.ceil(ready / 14 - 1e-9)
        while self.pat[n % len(self.pat)] not in kinds:
            n += 1
        return n

    def _retransmission(self, d: str, n: int) -> int:
        """Slot of the retransmission of a block sent in slot ``n``: the
        receiver's processing time, one symbol of feedback (downlink) or of
        a new grant (uplink), the transmitter's preparation time."""
        end = 14 * n + (self.special[0] if self.pat[n % len(self.pat)] == "S" else 14)
        ctl = self._symbol(end + self.n1, self.ul_mask if d == "DL" else self.dl_mask) + 1
        return self._slot(ctl + self.n2, "DSF" if d == "DL" else "UF")

    def _clock(self, n_cells: int = 1) -> SlotClock:
        P = len(self.pat)
        dl = [ch in "DSF" for ch in self.pat]
        ul = [ch in "UF" for ch in self.pat]
        sym = self.slot_s / 14
        sr, end = [], []
        for p in range(P):
            m = np.flatnonzero(self.ul_mask[14 * p:14 * p + 14])
            sr.append(m.size > 0)
            end.append((int(m[0]) + 1 + self.n1 / 2) * sym if m.size else self.slot_s)
        C = n_cells
        return SlotClock.from_masks(self.slot_s, [dl] * C, [ul] * C, math.ceil((1 + self.n2) / 14), [sr] * C, [end] * C)

    # -- to be provided ---------------------------------------------------------
    def _rates(self, d: str, users: np.ndarray, n: int, share: float) -> np.ndarray:
        """Bits per resource block group for every one of ``users`` in slot
        ``n``, of whose symbols ``share`` can be used."""
        raise NotImplementedError

    def _limits(self, d: str, users: np.ndarray, n: int):
        """Largest number of groups per user, or None."""

    def _size(self, d: str, u: int, k: int, need: float, n: int, share: float) -> tuple:
        """(bits of a transport block of ``k`` groups, what
        :meth:`_decoded` wants to know)."""
        raise NotImplementedError

    def _decoded(self, d: str, block: _Block, n: int) -> bool:
        """Is the block, sent for the ``block.tx``-th time, decoded?"""
        raise NotImplementedError

    def _modulation(self, block: _Block) -> tuple | None:
        """(rank, number of the MCS table, MCS, modulation order) of a
        block, if there are such."""

    def _reception(self, u: int, c: int) -> tuple | None:
        """(RSRP in dBm, SINR in dB) of cell ``c`` at a phone now, if
        there are such."""

    def reaches(self, u: int) -> bool:
        """Does phone ``u`` hear its cell now?"""
        return not self.asleep[self._driver.group[u]]

    def _grant(self, d: str, cand, rate, avg: dict, last: dict, need, free: int, cap) -> np.ndarray:
        """Groups for every candidate when the scheduler shares ``free`` of
        them. ``rate``: bits per group, ``need``: bits that wait, ``cap``:
        largest number of groups or None, all per candidate."""
        if len(cand) == 1 and type(self.sched) in _BUILT_IN:          # nobody to share with: the same result, faster
            r, left, k = float(rate[0]), float(need[0]), 0
            most = free if cap is None else min(free, max(int(cap[0]), 1))
            while left > 0 and k < most:
                left -= r
                k += 1
            return np.array([k])
        K = max(self._most_groups, free)
        alloc = self.sched.allocate(cand, np.repeat(rate[:, None], K, 1), avg[d][cand], last[d][cand], need,
                                    np.arange(K) < free, cap)
        return np.bincount(alloc[alloc >= 0], minlength=len(cand))

    def _share(self, d: str, c: int, cand, rate, avg: dict, last: dict, need, free: int, n: int, held: dict) -> list:
        """(user, number of groups, groups by slice or None) of the new
        blocks of cell ``c`` with ``free`` groups in slot ``n``. ``rate``:
        bits per group of every candidate; ``held``: slice -> groups that
        retransmissions use."""
        cap = self._limits(d, cand, n)
        if not self.shares.table(c, d):
            k = self._grant(d, cand, rate, avg, last, need[cand], free, cap)
            return [(int(u), int(x), None) for u, x in zip(cand, k) if x]
        who, of, bits = [], [], []                                    # one request per user and slice
        for i, u in enumerate(cand):
            for sl, b in self._driver.waiting(d, int(u)).items():
                who.append(i)
                of.append(sl)
                bits.append(8.0 * b)

        def ask(idx: list, groups: int, got) -> list:
            """The scheduler sees one request per user."""
            left = {i: max(bits[i] - got[i] * rate[who[i]], 0.0) for i in idx}
            room = None if cap is None else [max(int(x), 1) for x in cap]
            if room is not None:
                for i, k in enumerate(got):
                    room[who[i]] -= int(k)
            users = [j for j in dict.fromkeys(who[i] for i in idx) if room is None or room[j] > 0]
            if not users:
                return [0] * len(idx)
            wish = np.array([sum(x for i, x in left.items() if who[i] == j) for j in users])
            k = dict(zip(users, self._grant(d, cand[users], rate[users], avg, last, wish, groups,
                                            None if room is None else np.array([room[j] for j in users]))))
            out = []
            for i in idx:
                j = who[i]
                out.append(min(math.ceil(left[i] / rate[j] - 1e-9), int(k.get(j, 0))))
                if out[-1]:
                    k[j] -= out[-1]
            return out

        parts: dict = {}
        for i, sl, k in zip(who, of, self.shares.divide(c, d, self.turns[d], of, free, held, ask)):
            if k:
                parts.setdefault(int(cand[i]), {})[sl] = int(k)
        return [(u, sum(p.values()), p) for u, p in parts.items()]

    # -- run ----------------------------------------------------------------------
    def sleep(self, cell: int, asleep: bool = True):
        """Switch a cell off, or on again."""
        if self.meter is not None and bool(self.asleep[cell]) != bool(asleep):
            self.meter.switched(cell, not asleep)
        self.asleep[cell] = asleep

    def relocate(self, app: str, site):
        """Bring the server of an app to another site of its
        :class:`propagon.stack.EdgeNetwork`, given by its name or number, for
        example to one with less to do (TS 23.548 Clause 6.3.7)."""
        self._driver.gateway.paths[app].relocate(site)

    def _loop(self, drv) -> dict:
        """All slots; returns the share of the groups used by direction."""
        for _ in self._slots(drv):
            pass
        return self._finish(drv)

    def _finish(self, drv) -> dict:
        """After the last slot; returns the share of the groups used by
        direction."""
        t = round(self.duration / self.slot_s) * self.slot_s
        drv.finish(t)
        if self.meter is not None:
            self.meter.finish(t)
        return {d: float(self.used[d].sum() / max(self.avail[d].sum(), 1)) for d in self.used}

    def _slots(self, drv):
        """A generator that simulates one slot after the other; before every
        slot it gives the time at which the slot starts (s)."""
        n_cells = self.n_cells
        self.clock = self._clock(n_cells)
        self.sched = QosScheduler() if self.scheduler == "qos" else make_scheduler(self.scheduler)
        self._driver, U, P, sym = drv, drv.n_users, len(self.pat), self.slot_s / 14
        groups = np.broadcast_to(np.asarray(self.rbgs, int), (n_cells,)).copy()
        self._most_groups = int(groups.max())
        self.shares, self.asleep = SliceShares(groups, self.slices), np.zeros(n_cells, bool)
        self.turns = {"DL": 0, "UL": 0}
        self.used = used = {d: np.zeros(n_cells) for d in ("DL", "UL")}
        self.avail = avail = {d: np.zeros(n_cells) for d in ("DL", "UL")}
        buf = drv.attach(self)
        if self.ric is not None and self.meter is None:
            self.meter = Meter()
        meter = self.meter
        if meter is not None:
            meter.attach(self)
        if self.ric is not None:
            self.ric.connect(self)
        for when, what in self.actions:
            drv.at(when, lambda what=what: what(self))
        avg = {d: np.ones(U) for d in buf}
        last = {d: np.full(U, -1) for d in buf}
        self.waiting = waiting = {"DL": [], "UL": []}                 # blocks to send again
        beta = 1.0 / getattr(self.sched, "window", 100.0)
        ways = [[d for d, on in (("DL", "DSF"), ("UL", "UF")) if kind in on] for kind in self.pat]
        n, N = 0, int(round(self.duration / self.slot_s))
        while n < N:
            yield n * self.slot_s
            t, kind = n * self.slot_s, self.pat[n % P]
            buf["DL"].arrive(t)
            buf["UL"].arrive(t)
            share = self.special[0] / 14 if kind == "S" else 1.0
            end = t + (self.special[0] * sym if kind == "S" else self.slot_s)
            on = np.where(self.asleep, 0, groups)
            for d in ways[n % P]:
                avail[d] += on
                now, free, got, held = [], on.copy(), np.zeros(U), {}
                for b in [b for b in waiting[d] if b.due <= n]:       # retransmissions first
                    c = int(drv.group[b.u])
                    if not buf[d].valid(b.u, b.segs):
                        waiting[d].remove(b)
                    elif b.rbgs <= free[c] and buf[d].listens(b.u):
                        free[c] -= b.rbgs
                        for sl, k in (b.parts or {}).items():
                            held.setdefault(c, {})[sl] = held.get(c, {}).get(sl, 0) + k
                        now.append(b)
                        waiting[d].remove(b)
                self.sched.begin(d)
                need = buf[d].unsent.copy()
                wants = np.flatnonzero(need > 0)
                for c in np.unique(drv.group[wants]) if wants.size else ():
                    if not free[c]:
                        continue
                    cand = wants[drv.group[wants] == c]
                    rate = self._rates(d, cand, n, share)
                    cand, rate = cand[rate > 0], rate[rate > 0]
                    if not cand.size:
                        continue
                    for u, k, parts in self._share(d, int(c), cand, rate, avg, last, need, int(free[c]), n,
                                                   held.pop(int(c), {})):
                        tbs, how = self._size(d, u, k, need[u], n, share)
                        segs, bits = buf[d].fill(u, tbs, need, parts)
                        now.append(_Block(u, k, segs, bits, how, parts))
                        if meter is not None:
                            meter.built(d, now[-1], t)
                        last[d][u] = n
                for c, k in held.items():                             # only retransmissions
                    self.shares.divide(c, d, self.turns[d], [], 0, k, None)
                for b in now:
                    used[d][drv.group[b.u]] += b.rbgs
                    b.tx += 1
                    ok = self._decoded(d, b, n)
                    if meter is not None:
                        meter.sent(d, b, n, end, ok, not ok and b.tx >= self.harq_max_tx)
                    buf[d].attempt(b.u, b.segs, end, ok)
                    if ok:
                        got[b.u] += b.bits
                        buf[d].acked(b.u, b.segs, end)
                    elif b.tx >= self.harq_max_tx:
                        buf[d].failed(b.u, b.segs)
                    else:
                        b.due = self._retransmission(d, n)
                        waiting[d].append(b)
                avg[d] = (1 - beta) * avg[d] + beta * got
                self.turns[d] += 1
            n += 1
            if not (waiting["DL"] or waiting["UL"]):                  # nothing to do until the next event
                stop = int(min(N, drv.next_event() / self.slot_s + 1e-6))
                while n < stop:
                    for d in ways[n % P]:
                        avail[d] += on
                        avg[d] *= 1 - beta
                        self.turns[d] += 1
                    n += 1


@dataclass
class ProtocolBench(SlotRadio):
    """One cell with a scripted radio.

    ``traffic``: :class:`propagon.system.Packets`; ``flows``: flow name ->
    5QI or :class:`BearerConfig`; ``pattern``: ``"FDD"`` or TDD slot letters
    with ``special`` = DL, guard and UL symbols of the S slot (its uplink
    symbols carry HARQ feedback and scheduling requests, no data);
    ``rbgs``: resource block groups of ``rbg_prbs`` blocks; ``dl_bits`` / ``ul_bits``: bits of a
    group in a full slot, one value or one per user; ``bler``: error
    probability of a first transmission, divided by ``retx_gain`` for every
    retransmission; ``capability``: UE processing capability, which sets all
    processing times as in :mod:`propagon.stack.latency`; ``scheduler``:
    ``"pf"``, ``"rr"``, ``"max-rate"``, ``"qos"`` or a scheduler;
    ``slices``: network slice (:class:`Slice`) -> its share of the resource
    blocks (:class:`RrmPolicyRatio`), for the bearers that name a slice;
    ``actions``: (time in s, function) pairs, each function is called with
    the bench at its time, for example to change ``shares`` of the slices or
    to :meth:`block` a phone;
    ``apps``: applications on the phones (:mod:`propagon.stack.apps`), which
    can replace the traffic; ``internet``: the way to their servers;
    ``meter``: a :class:`Meter` for the measurements of the base station;
    ``ric``: a controller that is connected to it (:mod:`propagon.oran`);
    ``stack``: further arguments of :class:`StackDriver`.

    With ``control`` (:class:`ControlConfig`) the users are phones that start
    without a connection (:class:`ConnectionDriver`); ``cell``: the
    :class:`NrCell` they find, by default one with this pattern."""
    traffic: object = None
    flows: dict | None = None
    n_users: int = 1
    duration: float = 1.0
    pattern: str = "DDDSU"
    special: tuple = (11, 1, 2)
    scs_khz: float = 30
    capability: int = 1
    rbgs: int = 17
    dl_bits: object = 5000.0
    ul_bits: object = 2500.0
    bler: float = 0.1
    retx_gain: float = 10.0
    harq_max_tx: int = 4
    scheduler: object = "pf"
    slices: dict | None = None
    seed: int | None = 0
    stack: dict = field(default_factory=dict)
    control: ControlConfig | None = None
    cell: NrCell | None = None
    apps: list = field(default_factory=list)
    internet: Internet | None = None
    actions: list = field(default_factory=list)
    rbg_prbs: int = 16
    meter: Meter | None = None
    ric: object = None

    def __post_init__(self):
        self._timing()
        self.serving = np.zeros(self.n_users, int)
        self.blocked = np.zeros(self.n_users, bool)
        if self.control is not None:
            if self.cell is None:
                self.cell = self._nr_cell({15: 106, 30: 273}.get(self.scs_khz, 66))
            elif (self.cell.pattern, tuple(self.cell.special), self.cell.scs_khz) != (
                    self.pattern, tuple(self.special), self.scs_khz):
                raise ValueError("the cell needs the pattern and subcarrier spacing of the radio")
            self.cells = [self.cell]

    def _nr_cell(self, prbs: int) -> NrCell:
        """A cell with the slots of this radio."""
        fc = 28e9 if self.scs_khz > 60 else 2.14e9 if self.pattern.upper() == "FDD" else 3.5e9
        return NrCell(fc=fc, prbs=prbs, scs_khz=self.scs_khz, pattern=self.pattern, special=self.special)

    def _rates(self, d, users, n, share):
        return share * self._rate[d][users]

    def _size(self, d, u, k, need, n, share):
        return 8 * int(max(min(share * self._rate[d][u] * k, 8 * math.ceil(need / 8)), 24) // 8), None

    def _decoded(self, d, block, n):
        return self._rng.random() >= self.bler / self.retx_gain ** (block.tx - 1) and not self.blocked[block.u]

    def block(self, user: int, blocked: bool = True):
        """Something stands between a phone and the cell, or no longer: they
        do not hear each other. Call it while the bench runs, from
        ``actions``."""
        self.blocked[user] = blocked

    def reaches(self, u):
        return super().reaches(u) and not self.blocked[u]

    def chance(self, u: int, c: int, what: str, **how) -> float:
        """Probability that a message outside the data channel gets
        through."""
        return (0.9 if what == "msg3" else 0.99) if self.reaches(u) else 0.0

    def _stacks(self, make=None) -> StackDriver:
        """The protocol stacks for a run. ``make``: what takes the place of
        :class:`StackDriver` or :class:`ConnectionDriver`."""
        self._rng = np.random.default_rng(self.seed)
        self.blocked[:] = False
        U = self.n_users
        self._rate = {"DL": np.broadcast_to(np.asarray(self.dl_bits, float), (U,)),
                      "UL": np.broadcast_to(np.asarray(self.ul_bits, float), (U,))}
        kw = {**self._delays(), "apps": self.apps, "internet": self.internet, **self.stack}
        if self.control is not None:
            return (make or ConnectionDriver)(self.traffic, self.flows, U, self.control, self.seed, **kw)
        return (make or StackDriver)(self.traffic, self.flows, U, **kw)

    def _result(self, drv, use: dict) -> StackResult:
        return StackResult(drv, round(self.duration / self.slot_s) * self.slot_s, use)

    def run(self) -> StackResult:
        """Simulate ``duration`` seconds."""
        drv = self._stacks()
        return self._result(drv, self._loop(drv))
