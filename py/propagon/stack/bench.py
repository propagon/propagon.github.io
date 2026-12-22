"""Protocol bench: the layer 2 stacks of one cell over a simple radio.

The radio has slots, a TDD pattern, resource block groups, a scheduler and
HARQ, but no channel: every user has a fixed number of bits per resource
block group, and transport blocks fail at random with a given probability.
Everything above it (MAC, RLC, PDCP, SDAP) is the real protocol code. This
runs in milliseconds and has known answers; use
:class:`propagon.stack.StackSimulation` for a radio with physics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..system.scheduler import make_scheduler
from .driver import QosScheduler, SlotClock, StackDriver, StackResult
from .latency import _PATTERNS, processing_symbols, tdd_masks

__all__ = ["ProtocolBench"]


@dataclass(eq=False)
class _Block:
    u: int
    rbgs: int
    segs: object
    bits: float
    tx: int = 0
    due: int = 0


@dataclass
class ProtocolBench:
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
    ``stack``: further arguments of :class:`StackDriver`."""
    traffic: object
    flows: dict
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

    def __post_init__(self):
        self.slot_s = 1e-3 / (self.scs_khz / 15)
        self.n1, self.n2 = processing_symbols(self.scs_khz, self.capability)
        self.pat = "F" if self.pattern.upper() == "FDD" else _PATTERNS.get(self.pattern.upper(), self.pattern.upper())
        self.dl_mask, self.ul_mask = tdd_masks(self.pattern, self.special)
        self.serving = np.zeros(self.n_users, int)

    # -- timing -----------------------------------------------------------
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

    def _clock(self) -> SlotClock:
        P = len(self.pat)
        dl = [ch in "DSF" for ch in self.pat]
        ul = [ch in "UF" for ch in self.pat]
        sym = self.slot_s / 14
        sr, end = [], []
        for p in range(P):
            m = np.flatnonzero(self.ul_mask[14 * p:14 * p + 14])
            sr.append(m.size > 0)
            end.append((int(m[0]) + 1 + self.n1 / 2) * sym if m.size else self.slot_s)
        return SlotClock.from_masks(self.slot_s, [dl], [ul], math.ceil((1 + self.n2) / 14), [sr], [end])

    # -- run ----------------------------------------------------------------
    def run(self) -> StackResult:
        """Simulate ``duration`` seconds."""
        rng = np.random.default_rng(self.seed)
        U, K, sym = self.n_users, self.rbgs, self.slot_s / 14
        kw = dict(tx_delay=self.n2 / 2 * sym, rx_delay=self.n1 / 2 * sym, sched_delay=self.n1 / 2 * sym)
        drv = StackDriver(self.traffic, self.flows, U, **{**kw, **self.stack})
        self.clock = self._clock()
        self.sched = QosScheduler() if self.scheduler == "qos" else make_scheduler(self.scheduler)
        buf = drv.attach(self)
        rate = {"DL": np.broadcast_to(np.asarray(self.dl_bits, float), (U,)),
                "UL": np.broadcast_to(np.asarray(self.ul_bits, float), (U,))}
        avg = {d: np.ones(U) for d in buf}
        last = {d: np.full(U, -1) for d in buf}
        waiting: dict = {"DL": [], "UL": []}
        used, avail = {"DL": 0, "UL": 0}, {"DL": 0, "UL": 0}
        beta = 1.0 / getattr(self.sched, "window", 100.0)
        N = int(round(self.duration / self.slot_s))
        for n in range(N):
            t, kind = n * self.slot_s, self.pat[n % len(self.pat)]
            buf["DL"].arrive(t)
            buf["UL"].arrive(t)
            for d, on in (("DL", "DSF"), ("UL", "UF")):
                if kind not in on:
                    continue
                share = self.special[0] / 14 if kind == "S" else 1.0
                avail[d] += K
                now, free = [], K
                for b in [b for b in waiting[d] if b.due <= n]:       # retransmissions first
                    if b.rbgs <= free:
                        free -= b.rbgs
                        now.append(b)
                        waiting[d].remove(b)
                self.sched.begin(d)
                need = buf[d].unsent.copy()
                cand = np.flatnonzero((need > 0) & (rate[d] > 0))
                if cand.size and free:
                    r = np.repeat(share * rate[d][cand, None], K, 1)
                    alloc = self.sched.allocate(cand, r, avg[d][cand], last[d][cand], need[cand], np.arange(K) < free)
                    for i in np.unique(alloc[alloc >= 0]):
                        u, k = int(cand[i]), int(np.sum(alloc == i))
                        tbs = 8 * int(max(min(share * rate[d][u] * k, 8 * math.ceil(need[u] / 8)), 24) // 8)
                        segs, bits = buf[d].fill(u, tbs, need)
                        now.append(_Block(u, k, segs, bits))
                        last[d][u] = n
                got = np.zeros(U)
                end = t + (self.special[0] * sym if kind == "S" else self.slot_s)
                for b in now:
                    used[d] += b.rbgs
                    b.tx += 1
                    if rng.random() >= self.bler / self.retx_gain ** (b.tx - 1):
                        got[b.u] += b.bits
                        buf[d].acked(b.u, b.segs, end)
                    elif b.tx >= self.harq_max_tx:
                        buf[d].failed(b.u, b.segs)
                    else:
                        b.due = self._retransmission(d, n)
                        waiting[d].append(b)
                avg[d] = (1 - beta) * avg[d] + beta * got
        drv.finish(N * self.slot_s)
        return StackResult(drv, N * self.slot_s, {d: used[d] / max(avail[d], 1) for d in used})
