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
from .rrc import NrCell

__all__ = ["ProtocolBench"]

_BUILT_IN = (ProportionalFair, RoundRobin, MaxRate, QosScheduler)


@dataclass(eq=False)
class _Block:
    u: int
    rbgs: int
    segs: object
    bits: float
    how: object = None                                                # what the radio wants to know again
    tx: int = 0
    due: int = 0


class SlotRadio:
    """What the simple radios have in common: cells with the same duplex
    pattern, the times of HARQ, and a scheduler that shares the ``rbgs``
    resource block groups of every cell. A subclass says how many bits a
    group carries (:meth:`_rates`), how large a transport block gets
    (:meth:`_size`) and whether it is decoded (:meth:`_decoded`)."""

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

    def _share(self, d: str, cand, rate, avg: dict, last: dict, need, free: int, n: int) -> list:
        """(user, number of groups) of the new blocks of a cell with ``free``
        groups in slot ``n``. ``rate``: bits per group of every candidate."""
        cap = self._limits(d, cand, n)
        if len(cand) == 1 and type(self.sched) in _BUILT_IN:          # nobody to share with: the same result, faster
            r, left, k = float(rate[0]), float(need[cand[0]]), 0
            most = free if cap is None else min(free, max(int(cap[0]), 1))
            while left > 0 and k < most:
                left -= r
                k += 1
            return [(int(cand[0]), k)]
        alloc = self.sched.allocate(cand, np.repeat(rate[:, None], self.rbgs, 1), avg[d][cand], last[d][cand],
                                    need[cand], np.arange(self.rbgs) < free, cap)
        return [(int(cand[i]), int(np.sum(alloc == i))) for i in np.unique(alloc[alloc >= 0])]

    # -- run ----------------------------------------------------------------------
    def _loop(self, drv, n_cells: int = 1) -> dict:
        """All slots; returns the share of the groups used by direction."""
        self.clock = self._clock(n_cells)
        self.sched = QosScheduler() if self.scheduler == "qos" else make_scheduler(self.scheduler)
        buf = drv.attach(self)
        U, K, P, sym = drv.n_users, self.rbgs, len(self.pat), self.slot_s / 14
        avg = {d: np.ones(U) for d in buf}
        last = {d: np.full(U, -1) for d in buf}
        waiting: dict = {"DL": [], "UL": []}
        used, avail = {"DL": 0, "UL": 0}, {"DL": 0, "UL": 0}
        beta = 1.0 / getattr(self.sched, "window", 100.0)
        ways = [[d for d, on in (("DL", "DSF"), ("UL", "UF")) if kind in on] for kind in self.pat]
        n, N = 0, int(round(self.duration / self.slot_s))
        while n < N:
            t, kind = n * self.slot_s, self.pat[n % P]
            buf["DL"].arrive(t)
            buf["UL"].arrive(t)
            share = self.special[0] / 14 if kind == "S" else 1.0
            end = t + (self.special[0] * sym if kind == "S" else self.slot_s)
            for d in ways[n % P]:
                avail[d] += n_cells * K
                now, free, got = [], np.full(n_cells, K), np.zeros(U)
                for b in [b for b in waiting[d] if b.due <= n]:       # retransmissions first
                    if not buf[d].valid(b.u, b.segs):
                        waiting[d].remove(b)
                    elif b.rbgs <= free[drv.group[b.u]] and buf[d].listens(b.u):
                        free[drv.group[b.u]] -= b.rbgs
                        now.append(b)
                        waiting[d].remove(b)
                self.sched.begin(d)
                need = buf[d].unsent.copy()
                wants = np.flatnonzero(need > 0)
                for c in np.unique(drv.group[wants]) if wants.size else ():
                    cand = wants[drv.group[wants] == c]
                    rate = self._rates(d, cand, n, share)
                    cand, rate = cand[rate > 0], rate[rate > 0]
                    if not (cand.size and free[c]):
                        continue
                    for u, k in self._share(d, cand, rate, avg, last, need, int(free[c]), n):
                        tbs, how = self._size(d, u, k, need[u], n, share)
                        segs, bits = buf[d].fill(u, tbs, need)
                        now.append(_Block(u, k, segs, bits, how))
                        last[d][u] = n
                for b in now:
                    used[d] += b.rbgs
                    b.tx += 1
                    ok = self._decoded(d, b, n)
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
            n += 1
            if not (waiting["DL"] or waiting["UL"]):                  # nothing to do until the next event
                stop = int(min(N, drv.next_event() / self.slot_s + 1e-6))
                while n < stop:
                    for d in ways[n % P]:
                        avail[d] += n_cells * K
                        avg[d] *= 1 - beta
                    n += 1
        drv.finish(N * self.slot_s)
        return {d: used[d] / max(avail[d], 1) for d in used}


@dataclass
class ProtocolBench(SlotRadio):
    """One cell with a scripted radio.

    ``traffic``: :class:`propagon.system.Packets`; ``flows``: flow name ->
    5QI or :class:`BearerConfig`; ``pattern``: ``"FDD"`` or TDD slot letters
    with ``special`` = DL, guard and UL symbols of the S slot (its uplink
    symbols carry HARQ feedback and scheduling requests, no data);
    ``rbgs``: resource block groups; ``dl_bits`` / ``ul_bits``: bits of a
    group in a full slot, one value or one per user; ``bler``: error
    probability of a first transmission, divided by ``retx_gain`` for every
    retransmission; ``capability``: UE processing capability, which sets all
    processing times as in :mod:`propagon.stack.latency`; ``scheduler``:
    ``"pf"``, ``"rr"``, ``"max-rate"``, ``"qos"`` or a scheduler;
    ``apps``: applications on the phones (:mod:`propagon.stack.apps`), which
    can replace the traffic; ``internet``: the way to their servers;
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
    seed: int | None = 0
    stack: dict = field(default_factory=dict)
    control: ControlConfig | None = None
    cell: NrCell | None = None
    apps: list = field(default_factory=list)
    internet: Internet | None = None

    def __post_init__(self):
        self._timing()
        self.serving = np.zeros(self.n_users, int)
        if self.control is not None:
            if self.cell is None:
                fc = 28e9 if self.scs_khz > 60 else 2.14e9 if self.pattern.upper() == "FDD" else 3.5e9
                self.cell = NrCell(fc=fc, scs_khz=self.scs_khz, pattern=self.pattern, special=self.special,
                                   prbs={15: 106, 30: 273}.get(self.scs_khz, 66))
            elif (self.cell.pattern, tuple(self.cell.special), self.cell.scs_khz) != (
                    self.pattern, tuple(self.special), self.scs_khz):
                raise ValueError("the cell needs the pattern and subcarrier spacing of the radio")
            self.cells = [self.cell]

    def _rates(self, d, users, n, share):
        return share * self._rate[d][users]

    def _size(self, d, u, k, need, n, share):
        return 8 * int(max(min(share * self._rate[d][u] * k, 8 * math.ceil(need / 8)), 24) // 8), None

    def _decoded(self, d, block, n):
        return self._rng.random() >= self.bler / self.retx_gain ** (block.tx - 1)

    def run(self) -> StackResult:
        """Simulate ``duration`` seconds."""
        self._rng = np.random.default_rng(self.seed)
        U = self.n_users
        self._rate = {"DL": np.broadcast_to(np.asarray(self.dl_bits, float), (U,)),
                      "UL": np.broadcast_to(np.asarray(self.ul_bits, float), (U,))}
        kw = {**self._delays(), "apps": self.apps, "internet": self.internet, **self.stack}
        drv = (StackDriver(self.traffic, self.flows, U, **kw) if self.control is None
               else ConnectionDriver(self.traffic, self.flows, U, self.control, self.seed, **kw))
        use = self._loop(drv)
        return StackResult(drv, round(self.duration / self.slot_s) * self.slot_s, use)
