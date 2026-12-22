"""Performance measurements of the base stations, as their operators know them:
the counters of TS 28.552 (V19.9.0) and TS 38.314 (V19.0.0), and the ones that
O-RAN adds in ETSI TS 104 300 Clause 7.10.

A :class:`Meter` watches a :class:`propagon.stack.ProtocolBench` or a
:class:`propagon.stack.DriveTest` while it runs and counts. Everything can be
read for a time span, a cell or a whole base station, and most measurements
also for one phone, one network slice and one 5QI; :func:`measurements` lists
them. The controllers of :mod:`propagon.oran` see the network through a meter.

Where the standards leave something open:

* Resource blocks are counted in units of one block and one symbol, as TS
  38.314 does, and averages are taken over the symbols of a direction. A block
  with data of several bearers is split between them by bytes.
* A throughput is measured over bursts: from the first transmission after an
  empty buffer until the last data before the slot that empties it. A burst
  that still runs contributes with every block that has arrived, so a download
  shows up before it ends.
* A bearer has one queue, in PDCP. The delay in the base station
  (``DRB.RlcSduDelayDl``) begins when a packet arrives there.
* Data count as transmitted when HARQ has confirmed them, also on bearers
  with acknowledged mode. Times end with the transmission, not with the
  confirmation.
* Phones and connections are looked at once in every 10 ms, at a moment that
  wanders through this interval, because much traffic is periodic itself.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..system.energy import CommonSignals, PowerModel, energy
from .rlc import decode_header
from .rrc import rsrp_index
from .slices import Slice

__all__ = ["Measurement", "Meter", "measurements", "sinr_index"]

_D = ("DL", "UL")
_QAM = {2: "Qpsk", 4: "16Qam", 6: "64Qam", 8: "256Qam"}               # the subcounters that TS 28.552 has
# What is counted per cell, phone, logical channel (-1: none) and direction
_COLUMNS = ("prb",                                                    # resource blocks x symbols
            "mac", "rlc",                                             # bytes that arrived: MAC SDUs, RLC SDUs
            "burst", "burst_s", "rest",                               # bytes and time of bursts, bytes of last slots
            "air_s", "air",                                           # delay on the air interface: sum, number
            "wait_s", "wait", "join_s", "join",                       # delay before it (DL), in RLC reassembly (UL)
            "pdcp", "sdus", "dropped", "lost",                        # bytes and number of PDCP SDUs
            "sent", "bad", "given_up",                                # transport blocks: all, failed, for the last time
            "busy_s", "bad_s", "again_s",                             # slots with a block, a failed, a repeated one
            "first", "first_bad", *(f"{x}{q}" for q in _QAM for x in ("first", "first_bad")))
_AT = {name: i for i, name in enumerate(_COLUMNS)}


def sinr_index(db: float) -> int:
    """The number that stands for an SINR in a report, 0 to 127 (TS 38.133
    Table 10.1.16.1-1)."""
    return min(max(math.floor(2 * (db + 23)) + 1, 0), 127)


@dataclass(frozen=True)
class Measurement:
    """A performance measurement. ``name`` and ``unit`` as in the standard;
    ``source``: the clause that defines it; ``text``: what it says;
    ``real``: its value is a real number, else an integer; ``phone``: it can
    be taken for one phone; ``bearer``: it can be split by network slice and
    5QI; ``bins``: for a distribution, the value ranges of its up to three
    dimensions (index -> first and last value)."""
    name: str
    unit: str
    source: str
    text: str
    value: object = field(repr=False, compare=False, default=None)
    real: bool = False
    phone: bool = True
    bearer: bool = False
    bins: tuple = ()


@dataclass
class _Snapshot:
    """All counters at one time."""
    time: float
    n: int                                                            # slots so far
    x: dict                                                           # direction -> (rows, columns)
    events: Counter
    avail: dict                                                       # direction -> blocks x symbols per cell
    samples: int


class _Burst:
    """Data of a bearer that are sent without a break."""
    __slots__ = ("epoch", "until")

    def __init__(self, epoch: int, start: float):
        self.epoch, self.until = epoch, start


class _Log:
    """What is in a transport block. ``parts``: per logical channel (row of
    the table, share of the block, MAC bytes, RLC bytes, SDUs that end in it,
    MAC SDUs, burst, does it empty the buffer)."""
    __slots__ = ("epoch", "start", "parts", "row", "cell", "kind", "open")

    def __init__(self, epoch, start, parts, row, cell, kind):
        self.epoch, self.start, self.parts, self.row, self.cell, self.kind = epoch, start, parts, row, cell, kind
        self.open = True


class _Watch:
    """Tells the meter what the RLC entity of a bearer in the network does."""

    def __init__(self, meter: "Meter", u: int, lcid: int):
        self.meter, self.u, self.lcid = meter, u, lcid

    def sent(self, born, now: float):
        """The last part of a new SDU goes to the MAC layer; ``born``: when
        its packet arrived."""
        if born is not None:
            self.meter._add("DL", self.u, self.lcid, wait_s=now - born, wait=1)

    def joined(self, seconds: float):
        """An SDU is complete, so long after its first part."""
        self.meter._add("UL", self.u, self.lcid, join_s=seconds, join=1)

    def lost(self, n: int):
        self.meter._add("UL", self.u, self.lcid, lost=n)


class Meter:
    """The counters of all base stations of a simulation.

    Give it to a :class:`propagon.stack.ProtocolBench` or
    :class:`propagon.stack.DriveTest` as ``meter``. ``period``: the state of
    all counters is kept this often (s), so that :meth:`value` and
    :meth:`series` can look back; ``sampling``: phones are looked at once in
    every such interval (s); ``power``: the power model of a cell
    (:class:`propagon.system.PowerModel`), which gives relative values;
    ``watts``: the power of one unit of that model, which turns them into the
    measurements ``PEE.AvgPower`` and ``PEE.Energy``."""

    def __init__(self, period: float = 0.1, sampling: float = 0.01, power: PowerModel | None = None,
                 watts: float | None = None):
        if not 0 < sampling <= 0.1:
            raise ValueError("TS 38.314 wants a sample at least every 0.1 s")
        self.period, self.sampling = period, sampling
        self.model, self.watts = power or PowerModel(), watts
        self.radio = self.driver = None

    # -- the start of a run ---------------------------------------------------------
    def attach(self, radio):
        """Begin to count; called by the simulation before its first slot."""
        self.radio, self.driver = radio, drv = radio, radio._driver
        drv.meter = self
        C, N = len(radio.asleep), int(round(radio.duration / radio.slot_s))
        self.n_cells, self.slot_s = C, radio.slot_s
        self._group = np.broadcast_to(np.asarray(radio.rbg_prbs, int), (C,))
        self.prbs = self._group * radio.shares.groups                 # resource blocks of every cell
        self._rows: dict = {}                                         # (cell, phone, logical channel) -> row
        self._keys = np.zeros((64, 3), int)
        self._x = {d: np.zeros((64, len(_COLUMNS))) for d in _D}
        self._turn = {d: np.full((64, 3), -1) for d in _D}            # last slot in busy_s, bad_s and again_s
        self.events: Counter = Counter()                              # (cell, phone or -1, name) -> number
        self.slots = {d: np.zeros((N, C), np.uint16) for d in _D}     # resource blocks used in every slot
        # usable symbols in the first slots of the pattern
        per = {"DL": {"D": 14, "F": 14, "S": radio.special[0]}, "UL": {"U": 14, "F": 14}}
        self._symbols = {d: np.array([per[d].get(k, 0) for k in radio.pat]) for d in _D}
        self._until = {d: np.r_[0, np.cumsum(s)] for d, s in self._symbols.items()}
        self._on = [[(0, True)] for _ in range(C)]                    # (slot, switched on)
        self._avail = {d: np.zeros(C) for d in _D}
        self._bursts: dict = {}
        self._flying = {d: [[] for _ in range(drv.n_users)] for d in _D}
        self.samples: list = []                                       # see _sample
        self.kept: list = []
        self._now, self._spans = None, ((None, None), {})             # the last snapshot, what was read last
        for u, s in enumerate(drv.stacks):
            s.meter, s.user = self, u
            for lcid in s.pdcp["DL"]:
                self.watch(u, "DL", lcid)
        drv.at(0.0, self._sample)
        drv.at(0.0, self._keep)

    def watch(self, u: int, end: str, lcid: int):
        """A bearer of phone ``u`` was set up at one end."""
        if end == "DL" and lcid >= 4:
            s, w = self.driver.stacks[u], _Watch(self, u, lcid)
            p, r = s.pdcp[end][lcid], s.rlc[end][lcid]
            r.watch, p.on_lost, dropped = w, w.lost, p.on_discard

            def drop(sdu, now):
                self._add("DL", u, lcid, dropped=1)
                if dropped is not None:
                    dropped(sdu, now)

            p.on_discard = drop

    # -- counting ---------------------------------------------------------------------
    def row(self, cell: int, u: int, lcid: int) -> int:
        """The row of the table for a cell, a phone and a logical channel."""
        k = (cell, u, lcid)
        i = self._rows.get(k)
        if i is None:
            i = self._rows[k] = len(self._rows)
            if i == len(self._keys):
                more = len(self._keys)
                self._keys = np.vstack([self._keys, np.zeros((more, 3), int)])
                for d in _D:
                    self._x[d] = np.vstack([self._x[d], np.zeros((more, len(_COLUMNS)))])
                    self._turn[d] = np.vstack([self._turn[d], np.full((more, 3), -1)])
            self._keys[i] = k
        return i

    def _add(self, d: str, u: int, lcid: int, **what):
        i = self.row(int(self.driver.group[u]), u, lcid)              # may replace the table
        x = self._x[d][i]
        for k, v in what.items():
            x[_AT[k]] += v

    def count(self, cell: int, u: int, name: str, n: int = 1):
        """``n`` more events ``name`` in a cell; ``u``: its phone or -1."""
        self.events[cell, u, name] += n

    def entered(self, u: int, lcid: int, size: int):
        """A downlink SDU of ``size`` bytes entered PDCP."""
        self._add("DL", u, lcid, pdcp=size, sdus=1)

    def left(self, u: int, lcid: int, sdus: list):
        """Uplink SDUs left PDCP."""
        if sdus:
            self._add("UL", u, lcid, pdcp=sum(map(len, sdus)), sdus=len(sdus))

    def _waits(self, d: str, u: int, lcid: int) -> bool:
        """Do SDUs of a bearer, or parts of them, wait at the sending end?"""
        s = self.driver.stacks[u]
        r, p = s.rlc[d].get(lcid), s.pdcp[d].get(lcid)
        return r is not None and (r.holds() or (p is not None and bool(p.control or p.queue)))

    def built(self, d: str, block, t: float):
        """A block with new data was built for the slot that starts at
        ``t``."""
        u, drv = block.u, self.driver
        c, s, epoch = int(drv.group[u]), drv.stacks[u], drv.epoch[u]
        by: dict = {}
        for lcid, pdu in s.content if d == "DL" else s.ue_mac.content:
            r = s.rlc[d].get(lcid)
            size, last = len(pdu), 1
            if r is not None and r.cfg.mode != "TM":
                if r.cfg.mode == "AM" and not pdu[0] & 0x80:          # a STATUS PDU
                    size = last = 0
                else:
                    h = decode_header(pdu, r.cfg.mode, r.cfg.sn_bits)
                    size, last = size - h["size"], int(h["si"] in (0, 2))
            p = by.setdefault(lcid, [0, 0, 0, 0])
            for i, v in enumerate((len(pdu), size, last, 1)):
                p[i] += v
        total, parts = sum(p[0] for p in by.values()), []
        for lcid, (mac, rlc, last, n) in by.items():
            burst = empty = None
            if lcid >= 4 and rlc:
                burst, empty = self._bursts.get((d, u, lcid)), not self._waits(d, u, lcid)
                if burst is None or burst.epoch != epoch:
                    burst = _Burst(epoch, t)
                self._bursts[d, u, lcid] = None if empty else burst
            parts.append((self.row(c, u, lcid), mac / total, mac, rlc, last, n, burst, empty, lcid))
        row = self.row(c, u, -1)
        block.log = log = _Log(epoch, t, parts or [(row, 1.0, 0, 0, 0, 0, None, None, -1)], row, c,
                               self.radio._modulation(block))
        self._flying[d][u] = [x for x in self._flying[d][u] if x.open and x.epoch == epoch] + [log]

    def sent(self, d: str, block, n: int, end: float, ok: bool, over: bool):
        """A block was sent in slot ``n``, which ended at ``end``; ``over``:
        it failed and is given up."""
        log, x, A = block.log, self._x[d], _AT
        prbs = block.rbgs * int(self._group[log.cell])
        self.slots[d][n, log.cell] += prbs
        work = prbs * int(self._symbols[d][n % len(self._symbols[d])])
        row = x[log.row]
        row[A["sent"]] += 1
        row[A["bad"]] += not ok
        row[A["given_up"]] += over
        rank, table, mcs, qm = log.kind or (0, 0, 0, None)
        if rank:
            self.events[log.cell, block.u, (d, rank, table, mcs)] += prbs
        if block.tx == 1:
            for q in ("", qm) if qm in _QAM else ("",):
                row[A[f"first{q}"]] += 1
                row[A[f"first_bad{q}"]] += not ok
        for i in (log.row, self.row(log.cell, -1, -1)):               # slots, once per phone and once per cell
            for j, (name, on) in enumerate((("busy_s", True), ("bad_s", not ok), ("again_s", block.tx > 1))):
                if on and self._turn[d][i, j] != n:
                    self._turn[d][i, j] = n
                    self._x[d][i, A[name]] += self.slot_s
        x = self._x[d]
        got = end + (self.driver.rx_delay if d == "UL" else 0.0)
        for i, share, mac, rlc, last, sdus, burst, empty, _ in log.parts:
            r = x[i]
            r[0] += share * work
            if not ok:
                continue
            r[A["mac"]] += mac
            r[A["rlc"]] += rlc
            many = last if d == "DL" else sdus
            r[A["air_s"]] += many * (got - log.start)
            r[A["air"]] += many
            if burst is None:
                continue
            if empty:
                r[A["rest"]] += rlc
            else:
                r[A["burst"]] += rlc
                if end > burst.until:
                    r[A["burst_s"]] += end - burst.until
                    burst.until = end
        log.open = not (ok or over)

    def switched(self, cell: int, on: bool):
        """A cell was switched on or off."""
        n = self._slot()
        for d in _D:
            self._avail[d][cell] = self._available(d, n)[cell]        # from now on by the last entry of _on
        self._on[cell].append((n, on))

    # -- looking --------------------------------------------------------------------------
    def _slot(self) -> int:
        """Slots that began before now."""
        return math.ceil(self.driver.now / self.slot_s - 1e-6)

    def _usable(self, d: str, n: int) -> int:
        """Symbols of a direction in the first ``n`` slots."""
        s = self._until[d]
        return int(n // (len(s) - 1) * s[-1] + s[n % (len(s) - 1)])

    def _available(self, d: str, n: int) -> np.ndarray:
        """Resource blocks x symbols that every cell had until slot ``n``."""
        since = [self._usable(d, n) - self._usable(d, h[-1][0]) if h[-1][1] else 0 for h in self._on]
        return self._avail[d] + self.prbs * since

    def where(self, u: int) -> tuple[int, str]:
        """(cell, state) of a phone as the network knows it."""
        links = getattr(self.driver, "links", None)
        if links is None:
            return int(self.driver.group[u]), "connected"
        n = links[u].network
        pci = n.context["pci"] if n.state == "inactive" else None if n.cell is None else n.cell.pci
        return (-1 if pci is None else self.driver.cell(pci).index), n.state

    def _sample(self):
        """Look at all phones: which bearers have data, who is connected, and
        how well the phones hear their cells."""
        drv, U = self.driver, self.driver.n_users
        at, state = np.full(U, -1), np.zeros(U, np.int8)
        heard = np.full((2, U), np.nan)
        active: dict = {d: [] for d in _D}
        for u in range(U):
            c, name = self.where(u)
            at[u], state[u] = c, {"connected": 2, "inactive": 1}.get(name, 0)
            if state[u] < 2:
                continue
            for d in _D:
                flying = {p[-1] for x in self._flying[d][u] if x.open and x.epoch == drv.epoch[u] for p in x.parts}
                active[d] += [self.row(c, u, k) for k in drv.stacks[u].rlc[d]
                              if k >= 4 and (k in flying or self._waits(d, u, k))]
            level = self.radio._reception(u, c)
            if level is not None:
                heard[:, u] = rsrp_index(level[0]), sinr_index(level[1])
        self.samples.append((drv.now, at, state, {d: np.array(v, int) for d, v in active.items()}, heard))
        i = len(self.samples)
        drv.at((i + 0.6180339887 * i % 1.0) * self.sampling, self._sample)

    def snapshot(self) -> _Snapshot:
        """The state of all counters now."""
        n, k = self._slot(), len(self._rows)
        if self._now is None or self._now.time != self.driver.now:    # several readers may ask at the same time
            self._now = _Snapshot(self.driver.now, n, {d: x[:k].copy() for d, x in self._x.items()},
                                  self.events.copy(), {d: self._available(d, n) for d in _D}, len(self.samples))
        return self._now

    def used(self, u: int) -> set:
        """The logical channels in which a phone has had data so far."""
        return {k[2] for k, i in self._rows.items() if k[1] == u and k[2] >= 4
                and (self._x["DL"][i, _AT["sdus"]] or self._x["UL"][i, _AT["mac"]])}

    def _keep(self):
        self.kept.append(self.snapshot())
        self.driver.at(self.driver.now + self.period, self._keep)

    def finish(self, t_end: float):
        """The run is over."""
        self.driver.now = t_end
        if not self.kept or self.kept[-1].time < t_end - 1e-9:
            self.kept.append(self.snapshot())

    # -- reading --------------------------------------------------------------------------------
    def _kept(self, t: float) -> _Snapshot:
        s = min(self.kept, key=lambda s: abs(s.time - t))
        if abs(s.time - t) > self.slot_s:
            raise ValueError(f"nothing was kept at {t} s, only every {self.period} s")
        return s

    def between(self, a: _Snapshot, b: _Snapshot, name: str, cell=None, user: int | None = None,
                slice: Slice | int | None = None, five_qi: int | None = None, bins: tuple | None = None):
        """The measurement ``name`` between two snapshots; the other
        arguments as for :meth:`value`."""
        m = measurements().get(name[:-7] if name.endswith("_Filter") else name)
        if m is None:
            raise ValueError(f"unknown measurement {name!r}")
        if (user is not None and not m.phone) or ((slice is not None or five_qi is not None) and not m.bearer) \
                or (bins is not None) != bool(m.bins):
            return None
        if self._spans[0][0] is not a or self._spans[0][1] is not b:
            self._spans = (a, b), {}
        spans, key = self._spans[1], (None if cell is None else tuple(np.atleast_1d(cell)), user, slice, five_qi, bins)
        if key not in spans:
            spans[key] = _Span(self, a, b, cell, user, slice, five_qi, bins)
        return m.value(spans[key])

    def value(self, name: str, start: float = 0.0, stop: float | None = None, cell=None, user: int | None = None,
              slice: Slice | int | None = None, five_qi: int | None = None, bins: tuple | None = None):
        """The measurement ``name`` (see :func:`measurements`) from ``start``
        to ``stop`` (s, multiples of ``period``), in its own unit. ``cell``:
        index or indices, default all; ``user``, ``slice`` and ``five_qi``:
        only for one phone, slice (or all slices of a service type, a number)
        or 5QI; ``bins``: indices of the bins of a distribution. None: there
        is nothing to report."""
        end = self.kept[-1] if stop is None else self._kept(stop)
        return self.between(self._kept(start), end, name, cell, user, slice, five_qi, bins)

    def series(self, name: str, **of) -> tuple[np.ndarray, np.ndarray]:
        """(end of every period in s, the measurement in it); ``of`` as for
        :meth:`value`. NaN: nothing to report."""
        v = [self.between(a, b, name, **of) for a, b in zip(self.kept, self.kept[1:])]
        return np.array([s.time for s in self.kept[1:]]), np.array([np.nan if x is None else x for x in v], float)

    def power(self, cell: int, start: float = 0.0, stop: float | None = None) -> float:
        """Mean power of a cell in the units of the power model (deep sleep:
        1), by TR 38.864 Clause 5.1: with an SS/PBCH block every 20 ms while
        it is switched on, else in deep sleep. In a paired band only the
        downlink counts."""
        r, m = self.radio, self.model
        a, b = int(round(start / self.slot_s)), int(round((self.driver.now if stop is None else stop) / self.slot_s))
        kinds = np.array(["D" if k == "F" else k for k in r.pat])
        total, scs = 0.0, 15e3 * (1e-3 / self.slot_s)
        cells, paired = getattr(r, "cells", None), "F" not in r.pat
        fc = cells[cell].fc if cells else 3.5e9
        for (n0, on), (n1, _) in zip(self._on[cell], self._on[cell][1:] + [(b, None)]):
            n0, n1 = max(n0, a), min(n1, b)
            if n1 <= n0:
                continue
            if not on:
                total += float(m.idle((n1 - n0) * self.slot_s * 1e3)[0])
                continue
            k = np.arange(n0, n1)
            act = dict(dl_prb=self.slots["DL"][n0:n1, [cell]], ul_prb=self.slots["UL"][n0:n1, [cell]] * paired,
                       n_prb=int(self.prbs[cell]), slot_s=self.slot_s, special=[tuple(r.special)])
            period = int(round(0.02 / self.slot_s))
            sig = CommonSignals(n_ssb=1, offset_ms=(-n0 % period) * self.slot_s * 1e3)
            total += energy(act, kinds[k % len(kinds)][:, None], m, sig, fc=fc, scs=scs).total
        return total / max((b - a) * self.slot_s * 1e3, 1e-12)


class _Span:
    """The counters of a selection between two snapshots."""

    def __init__(self, meter, a, b, cell, user, slice, five_qi, bins):
        self.meter, self.a, self.b, self.user, self.bins = meter, a, b, user, bins
        self.cells = np.arange(meter.n_cells) if cell is None else np.atleast_1d(np.asarray(cell, int))
        self.seconds = b.time - a.time
        k = meter._keys[:len(b.x["DL"])]
        ok = np.isin(k[:, 0], self.cells)
        self._cell = np.flatnonzero(ok & (k[:, 1] < 0)) if user is None else np.flatnonzero(ok & (k[:, 1] == user))
        ok &= k[:, 1] >= 0 if user is None else k[:, 1] == user
        if slice is not None or five_qi is not None:
            fits = [(slice is None or slice in (b.slice, b.slice.sst)) and five_qi in (None, b.qos.value)
                    for b in meter.driver.bearers]
            ok &= np.array([False] * 4 + fits)[np.maximum(k[:, 2], 0)]
        self.rows = np.flatnonzero(ok)
        self.data = self.rows[k[self.rows, 2] >= 4]
        self.keys = k

    def _sum(self, d, name, rows):
        i = _AT[name]
        old = rows[rows < len(self.a.x[d])]
        return float(self.b.x[d][rows, i].sum() - self.a.x[d][old, i].sum())

    def all(self, d: str, name: str) -> float:
        """With signalling and empty blocks."""
        return self._sum(d, name, self.rows)

    def user_data(self, d: str, name: str) -> float:
        return self._sum(d, name, self.data)

    def slot_time(self, d: str, name: str) -> float:
        return self._sum(d, name, self._cell)

    def avail(self, d: str) -> float:
        return float((self.b.avail[d] - self.a.avail[d])[self.cells].sum())

    def symbols(self, d: str) -> int:
        return self.meter._usable(d, self.b.n) - self.meter._usable(d, self.a.n)

    def events(self, name) -> int:
        """Number of events ``name``; a name that ends with a dot: of all
        that begin so."""
        def fits(k):
            return k[2] == name or (isinstance(name, str) and name.endswith(".") and isinstance(k[2], str)
                                    and k[2].startswith(name))

        return sum(n - self.a.events.get(k, 0) for k, n in self.b.events.items()
                   if fits(k) and k[0] in self.cells and (self.user is None or k[1] == self.user))

    def _looks(self) -> list:
        return self.meter.samples[self.a.samples:self.b.samples]

    def active(self, d: str) -> list:
        """Phones with data at every sample."""
        rows = set(self.data)
        return [len({self.keys[i, 1] for i in x[3][d] if i in rows}) for x in self._looks()]

    def phones(self, state: int) -> list:
        """Phones in a state at every sample."""
        out = []
        for _, at, s, _, _ in self._looks():
            ok = np.isin(at, self.cells) & (s == state)
            out.append(int(ok.sum() if self.user is None else ok[self.user]))
        return out

    def heard(self, i: int) -> float | None:
        """Mean of the reported numbers for the RSRP (0) or SINR (1)."""
        v = []
        for _, at, s, _, x in self._looks():
            ok = np.isin(at, self.cells) & (s == 2) & np.isfinite(x[i])
            v += list(x[i][ok] if self.user is None else x[i][[self.user]][ok[[self.user]]])
        return float(np.mean(v)) if v else None


# ---------------------------------------------------------------------- the measurements
def _ratio(a: float, b: float, scale: float = 1.0):
    return None if not b else scale * a / b


def _kbit(v: float) -> int:
    return round(8e-3 * v)


def _table() -> dict:
    out: dict = {}

    def add(name, unit, source, text, value, **kw):
        out[name] = Measurement(name, unit, source, text, value, **kw)

    ts, o = "TS 28.552 Clause ", "TS 104 300 Clause "
    way = {"DL": "downlink", "UL": "uplink"}
    for d, x, i in (("DL", "Dl", 0), ("UL", "Ul", 1)):
        w = way[d]
        add(f"RRU.Prb{x}", "%", ts + f"5.1.1.2.{1 + i}", f"used share of the {w} resource blocks",
            lambda s, d=d: math.floor(100 * s.all(d, "prb") / s.avail(d) + 1e-9) if s.avail(d) else None, bearer=True)
        add(f"RRU.PrbUsed{x}", "PRB", ts + f"5.1.1.2.{5 + 2 * i}", f"mean number of {w} resource blocks with user data",
            lambda s, d=d: None if not s.symbols(d) else round(s.user_data(d, "prb") / s.symbols(d)), bearer=True)
        add(f"RRU.PrbAvail{x}", "PRB", ts + f"5.1.1.2.{6 + 2 * i}", f"mean number of {w} resource blocks of the cell",
            lambda s, d=d: None if not s.symbols(d) else round(s.avail(d) / s.symbols(d)), phone=False)
        add(f"RRU.MaxPrbUsed{x}", "PRB", ts + f"5.1.1.2.{9 + i}", f"most {w} resource blocks used in one slot",
            lambda s, d=d: int(s.meter.slots[d][s.a.n:s.b.n, s.cells].sum(1).max(initial=0)), phone=False)
        add(f"DRB.UEThp{x}", "kbit/s", ts + f"5.1.1.3.{1 + 2 * i}", f"{w} throughput of phones while they have data",
            lambda s, d=d: _ratio(s.user_data(d, "burst"), s.user_data(d, "burst_s"), 8e-3) or 0.0, real=True,
            bearer=True)
        add(f"DRB.UEUnresVol{x}", "%", ts + f"5.1.1.3.{5 + i}", f"{w} data sent in the slots that empty a buffer",
            lambda s, d=d: round(100 * (_ratio(s.user_data(d, "rest"), s.user_data(d, "rest") + s.user_data(d, "burst"))
                                        or 0.0)), bearer=True)
        add(f"DRB.PdcpSduVolume{d}", "kbit", ts + f"5.1.2.1.{1 + i}.1",                         # Mbit in TS 28.552
            "data that entered PDCP in the network" if d == "DL" else "data that left PDCP in the network",
            lambda s, d=d: _kbit(s.user_data(d, "pdcp")), bearer=True)
        add(f"DRB.RlcSduTransmittedVolume{d}", "kbit", o + f"7.10.{1 + i}", f"{w} RLC SDU data that arrived",
            lambda s, d=d: _kbit(s.user_data(d, "rlc")), bearer=True)
        add(f"DRB.MacSduTransmittedVolume{d}", "kbit", o + f"7.10.{11 + i}", f"{w} MAC SDU data that arrived",
            lambda s, d=d: _kbit(s.user_data(d, "mac")), bearer=True)
        add(f"DRB.AirIfDelay{x}", "0.1 ms", ts + f"5.1.1.1.{1 + 2 * i}", f"mean {w} delay on the air interface",
            lambda s, d=d: _ratio(s.user_data(d, "air_s"), s.user_data(d, "air"), 1e4), real=True, bearer=True)
        add(f"DRB.MeanActiveUe{x}", "0.1", ts + f"5.1.1.23.{1 + 2 * i}", f"mean number of phones with {w} data",
            lambda s, d=d: None if not (v := s.active(d)) else round(10 * sum(v) / len(v)), bearer=True)
        add(f"DRB.MaxActiveUe{x}", "phones", ts + f"5.1.1.23.{2 + 2 * i}", f"largest number of phones with {w} data",
            lambda s, d=d: max(s.active(d), default=None), bearer=True)
        first, bad = (("TB.TotNbrDlInitial", "TB.IntialErrNbrDl") if d == "DL"                  # the names of TS 28.552
                      else ("TB.TotNbrUlInit", "TB.ErrNbrUlInitial"))
        for q, tail in {"": "", **{k: "." + v for k, v in _QAM.items()}}.items():
            kind = f" with {tail[1:]}" if tail else ""
            add(first + tail, "blocks", ts + f"5.1.1.7.{1 + 5 * i}", f"new {w} transport blocks{kind}",
                lambda s, d=d, q=q: round(s.all(d, f"first{q}")))
            add(bad + tail, "blocks", ts + f"5.1.1.7.{2 + 5 * i}", f"new {w} transport blocks{kind} that failed",
                lambda s, d=d, q=q: round(s.all(d, f"first_bad{q}")))
        for name, col, k, text in ((f"TB.TotNbr{x}.1", "sent", 3, "all transport blocks, repeated ones too"),
                                   (f"TB.ErrTotNbr{x}.1", "bad", 4, "all transport blocks that failed"),
                                   (f"TB.ResidualErrNbr{x}", "given_up", 5, "transport blocks that HARQ gave up")):
            add(name, "blocks", ts + f"5.1.1.7.{k + 5 * i}", f"{w}: {text}",
                lambda s, d=d, col=col: round(s.all(d, col)))
        add("CARR.P" + ("D" if d == "DL" else "U") + "SCHMCSDist", "PRB", ts + f"5.1.1.12.{1 + i}",
            f"resource blocks of {w} transport blocks by rank, MCS table and MCS",
            lambda s, d=d: s.events((d, s.bins[0], s.bins[1], s.bins[2] - 1)),
            bins=({r: (r, r) for r in range(1, 9)}, {t: (t, t) for t in range(1, 5 if d == "DL" else 3)},
                  {m + 1: (m, m) for m in range(32)}))
    add("DRB.RlcSduDelayDl", "0.1 ms", ts + "5.1.3.3.3", "mean time of a packet in the base station",
        lambda s: _ratio(s.user_data("DL", "wait_s"), s.user_data("DL", "wait"), 1e4), real=True, bearer=True)
    add("DRB.RlcDelayUl", "0.1 ms", ts + "5.1.1.1.4", "mean time from the first to the last part of a packet",
        lambda s: _ratio(s.user_data("UL", "join_s"), s.user_data("UL", "join"), 1e4), real=True, bearer=True)
    add("DRB.PdcpPacketDropRateDl", "1e-6", ts + "5.1.3.2.1", "packets that were thrown away before they were sent",
        lambda s: round(_ratio(s.user_data("DL", "dropped"), s.user_data("DL", "sdus"), 1e6) or 0.0), bearer=True)
    add("DRB.PacketLossRateUl", "1e-6", ts + "5.1.3.1.1", "packets that never arrived", bearer=True,
        value=lambda s: round(_ratio(n := s.user_data("UL", "lost"), n + s.user_data("UL", "sdus"), 1e6) or 0.0))
    for name, col, k, text in (("ScheduledTxTimeDl", "busy_s", 1, "a transport block"),
                               ("FailedTxTimeDl", "bad_s", 2, "a transport block that failed"),
                               ("ScheduledReTxTimeDl", "again_s", 3, "a repeated transport block")):
        add(name, "us", o + f"7.10.10.{k}", f"time of the downlink slots with {text}",
            lambda s, col=col: round(1e6 * s.slot_time("DL", col)))
    # connections and handovers
    add("RRC.ConnMean", "phones", ts + "5.1.1.4.1", "mean number of connected phones",
        lambda s: None if not (v := s.phones(2)) else round(sum(v) / len(v)))
    add("RRC.ConnMax", "phones", ts + "5.1.1.4.2", "largest number of connected phones",
        lambda s: max(s.phones(2), default=None))
    add("RRC.InactiveConnMean", "phones", ts + "5.1.1.4.3", "mean number of suspended connections", real=True,
        value=lambda s: None if not (v := s.phones(1)) else sum(v) / len(v))
    add("RRC.InactiveConnMax", "phones", ts + "5.1.1.4.4", "largest number of suspended connections",
        lambda s: max(s.phones(1), default=None))
    for name, k, total, text in (("RRC.ConnEstabAtt", "15.1", ".sum", "requests for a connection"),
                                 ("RRC.ConnEstabSucc", "15.2", ".sum", "connections set up"),
                                 ("RRC.ResumeAtt", "18.1", "", "requests to resume a connection"),
                                 ("RRC.ResumeSucc", "18.2", "", "connections resumed"),
                                 ("RRC.ResumeSuccByFallback", "18.3", None, "new connections after such a request"),
                                 ("RRC.ResumeFallbackToSetupAtt", "18.6", None,
                                  "such requests answered with a new setup")):
        if total is not None:
            add(name + total, "events", ts + "5.1.1." + k, text, lambda s, n=name + ".": s.events(n))
        for c in ("mo-Data", "mt-Access"):
            add(f"{name}.{c}", "events", ts + "5.1.1." + k, f"{text}, cause {c}",
                lambda s, n=f"{name}.{c}": s.events(n))
    for name, k, text in (
            ("RRC.ConnEstabFailCause.NoReply", "15.3", "connections whose setup was not completed"),
            ("RRC.RelWithoutSuspendConfig", "15.4", "connections released without being suspended"),
            ("RRC.ReEstabAtt", "17.1", "requests to re-establish a connection"),
            ("RRC.ReEstabSuccWithUeContext", "17.2", "connections re-established"),
            ("RRC.ReEstabSuccWithoutUeContext", "17.3", "new connections after such a request"),
            ("RRC.ReEstabFallbackToSetupAtt", "17.4", "such requests answered with a new setup"),
            ("MM.HoPrepInterReq", "6.1.1", "handovers asked for at another base station"),
            ("MM.HoPrepInterSucc", "6.1.2", "handovers another base station agreed to"),
            ("MM.HoResAlloInterReq", "6.1.4", "handovers another base station asked for"),
            ("MM.HoResAlloInterSucc", "6.1.5", "handovers of another base station agreed to"),
            ("MM.HoExeInterReq", "6.1.7", "handovers ordered to another base station"),
            ("MM.HoExeInterSucc", "6.1.8", "handovers completed to another base station"),
            ("MM.HoExeInterFail.RrcReestabReq", "6.1.9", "phones that came back during such a handover"),
            ("MM.HoExeInterFail.HoExeSupTimer", "6.1.9", "phones that were lost during such a handover"),
            ("MM.HoExeInterFail.RetrUeCtxtReq", "6.1.9", "phones that turned up elsewhere during such a handover"),
            ("MM.HoExeIntraReq", "6.2.1", "handovers ordered inside the base station"),
            ("MM.HoExeIntraSucc", "6.2.2", "handovers completed inside the base station"),
            ("MM.HoExeIntraFreqReq", "6.5.1", "handovers ordered on the same carrier"),
            ("MM.HoExeIntraFreqSucc", "6.5.2", "handovers completed on the same carrier"),
            ("MM.HoExeInterFreqReq", "6.5.3", "handovers ordered to another carrier"),
            ("MM.HoExeInterFreqSucc", "6.5.4", "handovers completed to another carrier")):
        add(name, "events", ts + "5.1.1." + k, text, lambda s, n=name: s.events(n))
    for name, text in (("RACH.PreambleDedCell", "dedicated"), ("RACH.PreambleACell", "randomly chosen")):
        add(name, "1/s", ts + "5.1.1.20.1", f"received random access preambles per second, {text}",
            lambda s, n=name: round(s.events(n) / s.seconds), phone=False)
    # radio and power
    add("L1M.DL-SS-RSRP.SSB", "0 to 126", o + "7.10.7", "mean reported RSRP of the cell", lambda s: s.heard(0),
        real=True)
    add("L1M.DL-SS-SINR.SSB", "0 to 127", o + "7.10.8", "mean reported SINR of the cell", lambda s: s.heard(1),
        real=True)

    def watts(s):
        m = s.meter
        return None if m.watts is None else m.watts * sum(m.power(int(c), s.a.time, s.b.time) for c in s.cells)

    add("PEE.AvgPower", "W", ts + "5.1.1.19.2.1", "mean power", watts, real=True, phone=False)
    add("PEE.Energy", "kWh", ts + "5.1.1.19.3", "energy", real=True, phone=False,
        value=lambda s: None if (w := watts(s)) is None else w * s.seconds / 3.6e6)
    return out


_ALL: dict = {}


def measurements() -> dict:
    """All measurements that a :class:`Meter` can take, by name
    (:class:`Measurement`)."""
    if not _ALL:
        _ALL.update(_table())
    return _ALL
