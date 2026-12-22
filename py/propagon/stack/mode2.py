"""How a device finds free resources for a direct link by itself: Mode 2 of
the NR sidelink (TS 38.214 V19.5.0 Clause 8.1.4, TS 38.321 V19.5.0 Clause
5.22.1).

No base station tells the devices when to send. Every device listens, reads
the control information of the others (:class:`Heard`) and leaves out the
resources that they have reserved, unless they are far away:

* :class:`SensingLog`: what every device has heard, for a whole simulation;
* :func:`free_resources`: the resources that a device may take, and by how
  much the limit for the received power had to rise until enough of them
  were left (:class:`Candidates`);
* :meth:`Candidates.draw`: a random choice among them for all attempts of a
  block, so that every later attempt can be announced by an earlier one;
* :func:`reselection_counter`: for how many blocks a device keeps its
  resources;
* :class:`LoadMeter`: how busy the pool is and how much of it a device has
  used, the two numbers of the congestion control (TS 38.215 V19.4.0 Clauses
  5.1.26 and 5.1.27).

Slots are counted in slots of the pool. Partial sensing, for devices that
save power, and the exchange of preferred resources between devices are not
implemented.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .pc5 import ResourcePool, _per_priority
from .tables import sl_tables

__all__ = ["Heard", "SensingLog", "Candidates", "free_resources", "selection_window", "reselection_counter",
           "LoadMeter"]

REACH = 31                                                            # slots that one control message can span
_COLUMNS = ("slot", "subchannel", "length", "priority", "period_ms", "gap1", "start1", "gap2", "start2")


@dataclass
class Heard:
    """Control messages that a device has read, one entry each: ``slot`` where
    the message was, first ``subchannel`` and ``length``, ``priority``,
    ``period_ms`` (0: no repetition), up to two later resources (``gap1``
    slots later from sub-channel ``start1`` on, ``gap2`` / ``start2``; a gap
    of 0: none) and the received power ``rsrp_dbm``."""
    slot: np.ndarray
    subchannel: np.ndarray
    length: np.ndarray
    priority: np.ndarray
    period_ms: np.ndarray
    gap1: np.ndarray
    start1: np.ndarray
    gap2: np.ndarray
    start2: np.ndarray
    rsrp_dbm: np.ndarray

    @classmethod
    def of(cls, rows) -> "Heard":
        """From a list of (slot, :class:`propagon.stack.pc5.Sci1`, received
        power in dBm)."""
        table = [_row(slot, sci) for slot, sci, _ in rows]
        a = np.array(table, int).reshape(-1, len(_COLUMNS))
        return cls(*a.T, np.array([p for _, _, p in rows], float))


def _row(slot: int, sci) -> list:
    more = [x for pair in sci.more for x in pair]
    return [slot, sci.subchannel, sci.length, sci.priority, sci.period_ms, *more, *[0] * (4 - len(more))]


class SensingLog:
    """The control messages of all devices, with the power at which every
    device received them and whether it could read them."""

    def __init__(self, devices: int, room: int = 1024):
        self.n = 0
        self._rows = np.zeros((room, len(_COLUMNS)), np.int64)
        self._rsrp = np.zeros((room, devices), np.float32)
        self._read = np.zeros((room, devices), bool)

    def add(self, slot: int, sci, rsrp_dbm, read):
        """A message in ``slot`` (not before the last one); ``rsrp_dbm`` and
        ``read``: one entry per device."""
        if self.n == len(self._rows):
            for name in ("_rows", "_rsrp", "_read"):
                old = getattr(self, name)
                setattr(self, name, np.concatenate([old, np.zeros_like(old)]))
        self._rows[self.n] = _row(slot, sci)
        self._rsrp[self.n], self._read[self.n] = rsrp_dbm, read
        self.n += 1

    def forget(self, before: int):
        """Drop the messages in front of slot ``before``."""
        k = int(np.searchsorted(self._rows[:self.n, 0], before))
        if k:
            for a in (self._rows, self._rsrp, self._read):
                a[:self.n - k] = a[k:self.n]
            self.n -= k

    def heard(self, device: int, first: int, end: int) -> Heard:
        """What ``device`` has read in the slots ``first`` to ``end`` - 1."""
        a, b = np.searchsorted(self._rows[:self.n, 0], (first, end))
        ok = np.flatnonzero(self._read[a:b, device]) + a
        return Heard(*self._rows[ok].T, self._rsrp[ok, device].astype(float))


@dataclass
class Candidates:
    """The outcome of :func:`free_resources`. ``free[y, s]``: the resource in
    slot ``first`` + y from sub-channel s on, ``length`` sub-channels wide, is
    in the set that the physical layer reports; ``raised_db``: how far the
    power limits went up; ``total``: number of resources looked at."""
    first: int
    length: int
    free: np.ndarray
    raised_db: float
    total: int
    _taken: tuple = field(repr=False, default=())

    @property
    def share(self) -> float:
        """Share of the resources that are free."""
        return float(self.free.sum()) / self.total if self.total else 0.0

    def __contains__(self, resource) -> bool:
        y, s = resource[0] - self.first, resource[1]
        return 0 <= y < len(self.free) and bool(self.free[y, s])

    def claimed(self, resource) -> int:
        """Most urgent priority (1 to 8) with which another device holds this
        resource above the final power limit; 9 when nobody does."""
        if not self._taken:
            return 9
        slot, start, length, excess, priority = self._taken
        s = resource[1]
        hit = (slot == resource[0]) & (start < s + self.length) & (start + length > s) & (excess > self.raised_db)
        return int(priority[hit].min()) if hit.any() else 9

    def draw(self, rng, count: int = 1, gap: int = 1, chosen=()) -> list:
        """``count`` resources at random, in the order of time: [(slot, first
        sub-channel), ...]. Two of them are at least ``gap`` slots apart, and
        each lies within 31 slots of another one, so that a control message
        can announce it. ``chosen``: resources that are kept, the new ones are
        drawn to go with them. The list is shorter when nothing fits."""
        out = list(chosen)
        slots, starts = np.nonzero(self.free)
        slots = slots + self.first
        for _ in range(count):
            ok = np.ones(len(slots), bool)
            if out:
                d = np.abs(slots[:, None] - np.array([t for t, _ in out])[None])
                ok = (d.min(1) >= gap) & (d.min(1) <= REACH)
            k = np.flatnonzero(ok)
            if not len(k):
                break
            i = k[int(rng.integers(len(k)))]
            out.append((int(slots[i]), int(starts[i])))
        return sorted(out)


def selection_window(pool: ResourcePool, now: int, priority: int, budget: int, t1: int = 1,
                     t2: int | None = None) -> tuple[int, int]:
    """(first, last) slot of the selection window of a device that decides in
    slot ``now`` and must have sent within ``budget`` slots. ``t1``: slots
    until the first resource, at most the processing time T_proc,1; ``t2``:
    slots until the last one (None: the whole budget), at least the smallest
    window of the pool for this ``priority``, at most the budget."""
    t1 = min(t1, sl_tables()["t_proc1"][pool.mu])
    if t2 is not None:
        budget = min(max(t2, _per_priority(pool.window, priority) << pool.mu), budget)
    return now + t1, now + max(budget, t1)


def free_resources(pool: ResourcePool, heard: Heard, now: int, window: tuple[int, int], length: int, priority: int,
                   period_ms: float = 0, repeats: int = 1, own=()) -> Candidates:
    """The resources that a device may take, steps 4 to 7 of TS 38.214 Clause
    8.1.4.

    ``heard``: control messages of the sensing window (``pool.sensing_ms``
    before ``now``, without the last slots that are still being processed);
    ``window``: first and last slot of the selection; ``length``: sub-channels
    of a transmission, ``priority`` of the message, ``period_ms``: the device
    wants to repeat its transmissions after this time for ``repeats`` periods;
    ``own``: slots in the sensing window in which the device sent and could
    not listen."""
    first, last = window
    n_y, n_s = last - first + 1, pool.subchannels - length + 1
    total = n_y * n_s
    need = _per_priority(pool.percentage, priority) / 100 * total
    step = pool.period_slots(period_ms) if period_ms else 0
    ms = pool.slot_s * 1e3 if pool.bitmap is None else 10240 / pool.slots_per_cycle
    scale = (last - now) * ms                                         # end of the selection window, T_scal in ms

    def rounds(period, p, slot):
        """Q: how often a message in ``slot`` counts whose period is
        ``period`` ms or ``p`` slots."""
        q = np.where((period < scale) & (now - slot <= p), np.ceil(scale / np.maximum(period, 1)), 1).astype(int)
        return np.where(period > 0, q, 0)

    def back(slot):
        """(y, index) for the slots y of the window from which the device's
        own repetitions would reach ``slot``."""
        if not step or repeats <= 1:
            k = np.flatnonzero((slot >= first) & (slot <= last))
            return slot[k], k
        ys, ks = [], []
        for j in range(min(repeats, max(int(slot.max(initial=first)) - first, 0) // step + 1)):
            y = slot - j * step
            k = np.flatnonzero((y >= first) & (y <= last))
            ys.append(y[k])
            ks.append(k)
        return np.concatenate(ys), np.concatenate(ks)

    # step 5: slots that the device could not watch, with any period that the pool allows
    own = np.asarray(own, int)
    unseen = np.zeros(n_y, bool)
    if len(own):
        for period in {p for p in pool.periods_ms if p}:
            p = pool.period_slots(period)
            q = rounds(period, p, own)
            for k in range(1, int(q.max()) + 1):
                y, _ = back((own + k * p)[q >= k])
                unseen[y - first] = True
        if (n_y - unseen.sum()) * n_s < need:                          # step 5a
            unseen[:] = False

    # step 6: resources that others have reserved, with the excess of their power over the limit
    h = heard
    limit = np.clip([pool.threshold(p, priority) for p in range(1, 9)], -1e4, 1e4)
    excess = h.rsrp_dbm - limit[h.priority - 1]
    kinds, which = np.unique(h.period_ms, return_inverse=True)
    p = np.array([pool.period_slots(x) if x else 0 for x in kinds.tolist()], int)[which]
    q = rounds(h.period_ms, p, h.slot)
    slot, start, row = [], [], []
    for k in range(int(q.max(initial=0)) + 1):
        i = np.flatnonzero(q >= k)
        base = h.slot[i] + k * p[i]
        if k:
            slot.append(base)
            start.append(h.subchannel[i])
            row.append(i)
        for gap, s in ((h.gap1, h.start1), (h.gap2, h.start2)):
            g = gap[i] > 0
            slot.append((base + gap[i])[g])
            start.append(s[i][g])
            row.append(i[g])
    slot, start, row = (np.concatenate(x) if x else np.zeros(0, int) for x in (slot, start, row))
    y, k = back(slot)
    start, row = start[k], row[k]
    over = np.full((n_y, n_s), -np.inf)
    long, power = h.length[row], excess[row]
    for s in range(n_s):
        hit = (start < s + length) & (start + long > s)
        np.maximum.at(over[:, s], y[hit] - first, power[hit])
    over[unseen] = np.inf

    # step 7: raise the limits by 3 dB until enough is left
    raised = 0.0
    m = math.ceil(need - 1e-9)
    if m and (over <= 0).sum() < m:
        level = np.partition(over, m - 1, axis=None)[m - 1]
        raised = 3.0 * math.ceil(level / 3 - 1e-9)
    return Candidates(first, length, over <= raised, raised, total, (y, start, long, power, h.priority[row]))


def reselection_counter(period_ms: float, rng) -> int:
    """For how many periods a device keeps its resources: a random number from
    5 to 15, and more for periods below 100 ms (TS 38.321 Clause
    5.22.1.1)."""
    f = 1 if period_ms >= 100 else math.ceil(100 / max(20, period_ms))
    return int(rng.integers(5 * f, 15 * f + 1))


class LoadMeter:
    """Channel busy ratio and channel occupancy ratio of every device.

    The busy ratio is the share of the sub-channels in which a device received
    more than ``pool.busy_dbm`` during the last 100 ms (or 100 slots); slots in
    which it sent itself are left out. The occupancy ratio is the share of all
    sub-channels that it used itself during the last 1000 ms (or 1000
    slots)."""

    def __init__(self, pool: ResourcePool, devices: int):
        self.pool = pool
        per_ms = 1 / (pool.slot_s * 1e3) if pool.bitmap is None else pool.slots_per_cycle / 10240
        self.window = 100 if pool.cbr_slots else max(round(100 * per_ms), 1)
        self.span = 1000 if pool.cr_slots else max(round(1000 * per_ms), 1)
        self._busy = np.zeros((self.window, devices), np.int16)       # busy sub-channels per slot
        self._watched = np.ones((self.window, devices), bool)
        self._sum, self._seen = np.zeros(devices, int), np.full(devices, self.window)
        self._used: list = [[] for _ in range(devices)]               # (slot, sub-channels, priority)
        self._next = 0
        self._limit_mw = 10 ** (pool.busy_dbm / 10)

    def slot(self, slot: int, power_mw=None, senders=()):
        """Slot ``slot`` is over. ``power_mw``: received power per sub-channel
        and device (mW), an array (sub-channels, devices), None when nobody
        sent; ``senders``: the devices that sent."""
        while self._next <= slot:
            k = self._next % self.window
            now = self._next == slot
            busy = (power_mw > self._limit_mw).sum(0) if now and power_mw is not None else 0
            watched = np.ones(self._busy.shape[1], bool)
            if now and len(senders):
                watched[list(senders)] = False
                busy = np.where(watched, busy, 0)
            self._sum += busy - self._busy[k]
            self._seen += watched.astype(int) - self._watched[k]
            self._busy[k], self._watched[k] = busy, watched
            self._next += 1

    def used(self, device: int, slot: int, subchannels: int, priority: int):
        """``device`` sends on ``subchannels`` in ``slot``."""
        self._used[device].append((slot, subchannels, priority))

    def busy_ratio(self, device: int | None = None):
        """Channel busy ratio of a device (None: of all)."""
        r = self._sum / np.maximum(self._seen * self.pool.subchannels, 1)
        return r if device is None else float(r[device])

    def occupancy(self, device: int, slot: int, priority: int = 1) -> float:
        """Channel occupancy ratio of a device in ``slot``, for its messages of
        this priority and all less urgent ones."""
        u = self._used[device]
        while u and u[0][0] < slot - self.span:
            u.pop(0)
        return sum(n for t, n, p in u if t < slot and p >= priority) / (self.pool.subchannels * self.span)
