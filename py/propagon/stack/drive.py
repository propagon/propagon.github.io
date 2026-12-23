"""Drive test: phones with the whole protocol stack on their way through a
network of cells.

:class:`DriveTest` joins three parts of Propagon: the received powers and
the fading of every cell along a trajectory from
:mod:`propagon.system.mobility`, link adaptation and block errors from a
:class:`propagon.system.LinkAbstraction`, and the protocols of
:class:`propagon.stack.ConnectionDriver`. A phone measures its cells, reports
event A3, gets the handover command as a real RRC message over the radio that
is getting worse, reaches the target cell by random access and goes on with
its data there. When the message comes too late, the radio link fails and the
phone looks for a cell to re-establish the connection.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field, replace
from statistics import NormalDist

import numpy as np

from ..system.abstraction import LinkAbstraction, MIESMAbstraction, rbg_size
from ..system.budget import thermal_noise_dbm
from ..system.mobility import (DT, Handover, Hotspot, MobilitySimulation, RadioLinkMonitoring, TapFading, WrapAround,
                               _l3, _Slot, _sliding_l1)
from ..system.scheduler import OuterLoop
from .bench import SlotRadio
from .connection import ControlConfig
from .control import ConnectionDriver
from .driver import StackDriver, StackResult
from .internet import Internet
from .meter import Meter
from .rrc import NrCell
from .tables import l3_tables

__all__ = ["DriveResult", "DriveTest", "RadioTrace"]


def _db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-30))


@dataclass
class RadioTrace:
    """What a phone receives over time, every 10 ms: from a measurement, a
    ray tracer or a script. ``rsrp_dbm``: (frames, cells) received power per
    resource element; ``sinr_db``: (frames, cells) downlink SINR from each
    cell, or None: from the RSRP, thermal noise and the load of the drive
    test; ``xy``: (frames, 2) position (m), if known."""
    rsrp_dbm: np.ndarray
    sinr_db: np.ndarray | None = None
    xy: np.ndarray | None = None


class _Air:
    """What the cells send, for every frame of 10 ms: ``load`` (frames,
    cells): share of the time in which they transmit, 0 while they are
    switched off; ``on`` (frames, cells): are they switched on? ``steady``:
    nothing changes over time."""

    def __init__(self, load, on, state=None):
        self.load, self.on = load, on
        self._state = {"steady": True} if state is None else state

    @property
    def steady(self) -> bool:
        return self._state["steady"]

    def vary(self):
        self._state["steady"] = False

    def part(self, a: int, b: int) -> "_Air":
        """The cells ``a`` to ``b`` - 1."""
        return _Air(self.load[:, a:b], self.on[:, a:b], self._state)


class _Way:
    """What one phone receives on its way, every 10 ms: ``cells`` that it
    sees, ``level``: their layer 3 filtered RSRP (dBm) every ``every``
    frames, as if no cell was ever switched off. ``air``: :class:`_Air`."""
    noise = 0.0                                                       # per resource element (mW)

    def __init__(self, T: int, ho: Handover, errors, l1, r_every: int, air: _Air):
        w = 1 if ho.error_per_sample else max(1, int(round(ho.l1_window / ho.rsrp_period)))
        self.level, inst = _l3(l1(w, errors, ho.meas_error_db * math.sqrt(w)), ho, r_every, T)
        self.every = int(inst[1] - inst[0]) if len(inst) > 1 else T
        self.air = air
        self._sinr: dict = {}
        self._sum: dict = {}
        self._gain: dict = {}
        self._last: dict = {}

    def _received(self) -> np.ndarray:
        """(branches, frames, cells) received power per resource element
        (mW)."""
        raise NotImplementedError

    def _rivals(self, c: int):
        """The cells on the carrier of cell ``c`` (an index)."""
        return slice(None)

    def _between(self, c: int, a: int, b: int) -> np.ndarray:
        """Downlink SINR (linear) in the frames ``a`` to ``b`` - 1 when cell
        ``c`` serves the phone."""
        p, r = self._received()[:, a:b], self._rivals(c)
        s, load = p[:, :, c], self.air.load[a:b]
        others = np.maximum((p[:, :, r] * load[None, :, r]).sum(2) - s * load[None, :, c], 0.0)
        return (self.air.on[a:b, c] * s / (others + self.noise)).sum(0)

    def _steady(self, c: int) -> np.ndarray:
        """(T,) the same for all frames, with the loads of the start."""
        return self._between(c, 0, len(self.air.load))

    def sinr(self, c: int) -> np.ndarray:
        """(T,) downlink SINR (linear) when cell ``c`` serves the phone."""
        if not self.air.steady:
            return self._between(c, 0, len(self.air.load))
        if c not in self._sinr:
            self._sinr[c] = self._steady(c)
        return self._sinr[c]

    def at(self, c: int, k: int) -> float:
        """Downlink SINR (linear) in frame ``k``."""
        if self.air.steady:
            return float(self.sinr(c)[k])
        if (c, k) not in self._last:
            if len(self._last) > 50:
                self._last.clear()
            self._last[c, k] = float(self._between(c, k, k + 1)[0])
        return self._last[c, k]

    def mean_sinr(self, c: int, first: int, last: int) -> float:
        """Mean over the frames ``first`` to ``last``."""
        if not self.air.steady:
            return float(self._between(c, first, last + 1).mean())
        if c not in self._sum:
            self._sum[c] = np.r_[0.0, np.cumsum(self.sinr(c))]
        return float(self._sum[c][last + 1] - self._sum[c][first]) / (last + 1 - first)


class _TraceWay(_Way):
    """A given :class:`RadioTrace`. ``sent_dbm``: transmitted power per
    resource element of every cell; ``noise_mw``: per resource element;
    ``carrier``: number of the carrier of every cell."""

    def __init__(self, trace: RadioTrace, T: int, ho: Handover, rng, air: _Air, sent_dbm, noise_mw: float, carrier):
        x = np.asarray(trace.rsrp_dbm, float)
        if x.ndim != 2 or x.shape != (T, len(sent_dbm)):
            raise ValueError(f"the trace needs {T} frames of 10 ms for {len(sent_dbm)} cells, it has {x.shape}")
        r = int(round(ho.rsrp_period / DT))
        z = rng.standard_normal(((T + r - 1) // r, x.shape[1]))
        super().__init__(T, ho, z, lambda w, z, scale: _sliding_l1(x[::r], z * scale, w), r, air)
        self.cells = list(range(x.shape[1]))
        self.xy = np.zeros((T, 2)) if trace.xy is None else np.asarray(trace.xy, float)
        self.trace, self.rsrp, self.sent, self.noise = trace, x, sent_dbm, noise_mw
        self.power = 10 ** (x / 10)
        self.carrier = np.asarray(carrier)
        self._same = {f: np.flatnonzero(self.carrier == f) for f in set(carrier)}

    def _received(self):
        return self.power[None]

    def _rivals(self, c):
        return self._same[self.carrier[c]]

    def _between(self, c, a, b):
        given = self.trace.sinr_db
        if given is None:
            return super()._between(c, a, b)
        return self.air.on[a:b, c] * 10 ** (np.asarray(given, float)[a:b, c] / 10)

    def gain(self, c):
        """(T,) channel gain between the phone and cell ``c`` (linear)."""
        if c not in self._gain:
            self._gain[c] = self.power[:, c] / 10 ** (self.sent[c] / 10)
        return self._gain[c]

    def path_loss_db(self, c, k):
        """Path loss that the phone measures (dB)."""
        return float(self.sent[c] - self.rsrp[k, c])


class _ChannelWay(_Way):
    """A trajectory through a :class:`propagon.system.MobilitySimulation`.
    ``layer``: number of the network, for the fast fading and the errors."""

    def __init__(self, sim: MobilitySimulation, u: int, ho: Handover, air: _Air, layer: int = 0):
        T = int(round(sim.duration / DT))
        base = 0 if sim.seed is None else int(sim.seed)               # the random numbers of MobilitySimulation
        more = [layer] if layer else []
        self.xy = sim.mobility.trajectory(sim.speed, T, DT, np.random.default_rng([base, u, 0]))
        self.slot = s = _Slot(sim, self.xy, np.random.default_rng([base, u, 1, *more]))
        self.n_rx = sim.n_rx
        self.cells = [int(c) for c in s.tracked]
        z = np.random.default_rng([base, u, 2, *more]).standard_normal(
            ((T + s.r_every - 1) // s.r_every, len(s.tracked)))
        super().__init__(T, ho, z, s.l1, s.r_every, air)
        self.noise = s.noise_mw
        self._power = None

    def _branches(self, c: int) -> np.ndarray:
        """(antennas, T) received power of cell ``c`` per resource element
        (mW)."""
        s = np.broadcast_to(self.slot.mean_power(c), (self.n_rx, self.slot.T)).copy()
        if c in self.slot.f50:
            a, b = self.slot.spans[c]
            s[:, a:b] *= self.slot.f50[c]
        return s

    def _received(self):
        if self._power is None:
            self._power = np.stack([self._branches(c) for c in range(self.air.load.shape[1])], 2)
        return self._power

    def _steady(self, c):
        load = self.air.load[0]
        if np.ptp(load):
            return super()._steady(c)
        s = self._branches(c)
        others = np.maximum(self.slot.rx_total - self.noise - s, 0.0)
        return (s / (load[0] * others + self.noise)).sum(0)

    def gain(self, c):
        """(T,) channel gain between the phone and cell ``c`` (linear), the
        sum over two receive branches."""
        if c not in self._gain:
            self._gain[c] = self._branches(c).sum(0) / 10 ** (self.slot.p_re[c] / 10)
        return self._gain[c]

    def path_loss_db(self, c, k):
        """Path loss that the phone measures (dB), without fast fading."""
        return float(self.slot.p_re[c] - _db(self.slot.mean_power(c)[k]))


class _Layers:
    """One phone in several networks on carriers of their own. ``ways``: one
    :class:`_Way` per network; ``first``: index of its first cell."""

    def __init__(self, ways: list, first: list):
        self.ways, self.first = ways, first
        self.cells = [f + c for w, f in zip(ways, first) for c in w.cells]
        self.level = np.hstack([w.level for w in ways])
        self.every, self.xy = ways[0].every, ways[0].xy

    def _ask(self, name: str, c: int, *a):
        i = bisect.bisect_right(self.first, c) - 1
        return getattr(self.ways[i], name)(c - self.first[i], *a)

    def sinr(self, c):
        return self._ask("sinr", c)

    def at(self, c, k):
        return self._ask("at", c, k)

    def mean_sinr(self, c, first, last):
        return self._ask("mean_sinr", c, first, last)

    def gain(self, c):
        return self._ask("gain", c)

    def path_loss_db(self, c, k):
        return self._ask("path_loss_db", c, k)


@dataclass
class DriveTest(SlotRadio):
    """Phones with the whole stack in a network of cells.

    ``net``: a :class:`propagon.system.Network`, or a list of them, one for
    every carrier; ``traffic``:
    :class:`propagon.system.Packets`; ``flows``: flow name -> 5QI or
    :class:`BearerConfig`; ``mobility``: a :class:`propagon.system.Path`,
    :class:`propagon.system.WrapAround` (default in a network with
    wrap-around) or :class:`propagon.system.Hotspot` (default elsewhere, a
    circle around the sites) with ``speed_kmh``; ``control``: :class:`ControlConfig`, which
    sets event A3 and all timers (None: phones are connected to their
    strongest cell from the start and stay there); ``cell``: an :class:`NrCell` with what the
    cells of the network have in common (duplex pattern, numerology, random
    access, paging, timers; default: FDD at 15 kHz below 3 GHz, DDDSU at
    30 kHz above), or a list with one for every network, all with the same
    duplex pattern and numerology; every cell gets its own identities, and
    the cells of a site are one base station.

    Radio: ``load``: share of the time in which the other cells transmit, one
    number or one per cell; ``mutual``: a cell transmits more than that when
    the simulated phones need it, so they disturb each other (what a cell
    sent in the last 10 ms counts for the next); ``link``: :class:`propagon.system.LinkAbstraction` for transport block
    sizes and errors; ``csi_delay``: age of the channel state the base
    station works with (s); ``target_bler``: of a first transmission;
    ``p0_dbm`` (per resource block at 15 kHz), ``alpha`` and ``p_max_dbm``:
    uplink power control; ``ul_rise_db``: uplink interference over noise.
    One layer, two receive branches at both ends, the whole band has one
    SINR. Assignments and grants on the control channel get lost with the
    error rates that define the thresholds of radio link monitoring in TS
    38.133: 10 % at ``rlm.q_out_db``, 2 % at ``rlm.q_in_db``.
    ``measurement``: :class:`propagon.system.Handover`, of which the
    L1 and layer 3 periods and the measurement error count; ``rlm``:
    :class:`propagon.system.RadioLinkMonitoring`, of which the thresholds and
    windows count; ``radio``: further arguments of
    :class:`propagon.system.MobilitySimulation` (``fading``,
    ``propagation``, ``tracked``, ``ue_height`` ...). With the same seed the
    phones have the same ways and channels as there. With ``traces`` (a
    :class:`RadioTrace` for every user) ``net`` is the list of the
    :class:`NrCell` in them, and nothing else is simulated.

    ``scheduler``, ``slices``, ``harq_max_tx``, ``capability``, ``apps``,
    ``internet``, ``actions``, ``meter``, ``ric`` and ``stack`` as in
    :class:`ProtocolBench`. :meth:`sleep` switches a cell off while the test
    runs. Not modelled: beams, errors of the uplink control channel
    (scheduling requests, HARQ feedback), uplink interference that follows
    the traffic, and the gaps that a phone may need to measure other
    carriers."""
    net: object
    traffic: object = None
    flows: dict | None = None
    n_users: int = 1
    duration: float = 30.0
    mobility: object = None
    speed_kmh: float = 60.0
    control: ControlConfig | None = field(default_factory=ControlConfig)
    cell: object = None
    load: object = 0.5
    mutual: bool = False
    link: LinkAbstraction | None = None
    csi_delay: float = 0.005
    target_bler: float = 0.1
    p0_dbm: float = -80.0
    alpha: float = 0.8
    p_max_dbm: float = 23.0
    ul_rise_db: float = 3.0
    measurement: Handover | None = None
    rlm: RadioLinkMonitoring | None = None
    capability: int = 1
    scheduler: object = "qos"
    slices: dict | None = None
    harq_max_tx: int = 4
    seed: int | None = 0
    stack: dict = field(default_factory=dict)
    radio: dict = field(default_factory=dict)
    traces: list | None = None
    apps: list = field(default_factory=list)
    internet: Internet | None = None
    actions: list = field(default_factory=list)
    meter: Meter | None = None
    ric: object = None

    def __post_init__(self):
        if self.traces is not None:
            self.cells = list(self.net)
            if len(self.traces) != self.n_users:
                raise ValueError("every user needs a trace")
        else:
            self.nets = list(self.net) if isinstance(self.net, (list, tuple)) else [self.net]
            given = list(self.cell) if isinstance(self.cell, (list, tuple)) else [self.cell] * len(self.nets)
            self.cells, sites = [], {}
            for net, cell in zip(self.nets, given):
                first = net.cells[0]
                if any((c.fc, c.bandwidth) != (first.fc, first.bandwidth) for c in net.cells):
                    raise ValueError("a drive test needs all cells of a network on one carrier")
                cell = cell or self._usual_cell(first)
                for c in net.cells:
                    i, at = len(self.cells), sites.setdefault(tuple(np.round(c.position[:2])), [len(sites), 0])
                    self.cells.append(replace(cell, pci=(cell.pci + i) % 1008,
                                              identity=cell.identity + 16 * at[0] + at[1], fc=first.fc,
                                              ssb_power_dbm=round(c.power_dbm - 10 * math.log10(12 * cell.prbs))))
                    at[1] += 1
        cell = self.cells[0]
        if any((c.scs_khz, c.pattern, tuple(c.special)) != (cell.scs_khz, cell.pattern, tuple(cell.special))
               for c in self.cells):
            raise ValueError("the cells need the same duplex pattern and subcarrier spacing")
        self.scs_khz, self.pattern, self.special = cell.scs_khz, cell.pattern, tuple(cell.special)
        self._timing()
        self.rbg_prbs = np.array([rbg_size(c.prbs) for c in self.cells])
        self.rbgs = np.array([c.prbs for c in self.cells]) // self.rbg_prbs
        ab = self.link or MIESMAbstraction()
        self._ab = {1.0: ab}
        if "S" in self.pat:
            self._ab[self.special[0] / 14] = replace(ab, n_symb=max(1, self.special[0] - 2))
        self._robust = MIESMAbstraction(table=3)                      # QPSK with a very low code rate

    @staticmethod
    def _usual_cell(c) -> NrCell:
        scs, pattern = (15, "FDD") if c.fc < 3e9 else (30, "DDDSU") if c.fc < 24e9 else (120, "DDDSU")
        prbs = 273 if (c.bandwidth, scs) == (100e6, 30) else int(0.9 * c.bandwidth // (12e3 * scs))
        return NrCell(fc=c.fc, scs_khz=scs, pattern=pattern, prbs=min(prbs, 273))

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    # -- the channel ---------------------------------------------------------------
    def _prepare(self):
        c = self.control or ControlConfig()
        self.measurement = replace(self.measurement or Handover(), filter_k=c.filter_k, a3_offset_db=c.offset_db,
                                   hysteresis_db=c.hysteresis_db, ttt=0.0)
        self.rlm = m = self.rlm or RadioLinkMonitoring()
        z = NormalDist().inv_cdf                                      # the control channel, see _heard
        self._slope = (z(0.98) - z(0.90)) / (m.q_in_db - m.q_out_db)
        self._shift = z(0.90) - self._slope * m.q_out_db
        scs, C = self.scs_khz * 1e3, len(self.cells)
        self.frames = T = int(round(self.duration / DT))
        self._base = np.broadcast_to(np.asarray(self.load, float), (C,)).copy()
        self.air = _Air(np.tile(self._base, (T, 1)), np.ones((T, C), bool))
        if self.mutual:
            self.air.vary()
        prb = thermal_noise_dbm(12 * scs, 0.0) + self.ul_rise_db
        if self.traces is not None:
            seed, sent = 0 if self.seed is None else self.seed, [float(c.ssb_power_dbm) for c in self.cells]
            self.ways = [_TraceWay(x, T, self.measurement, np.random.default_rng([seed, u, 2]), self.air, sent,
                                   10 ** (thermal_noise_dbm(scs, 9.0) / 10), [c.arfcn_dl for c in self.cells])
                         for u, x in enumerate(self.traces)]
            self._ul_noise = np.full(C, 10 ** ((prb + 5.0) / 10))
            return
        if self.mobility is None:
            net = self.nets[0]
            xy = np.vstack([n.positions[:, :2] for n in self.nets])
            far = float(np.linalg.norm(xy - xy.mean(0), axis=1).max())
            self.mobility = WrapAround(net) if net.wrap is not None else Hotspot(xy.mean(0), max(far, 100.0))
        sims, first = [], []
        for net in self.nets:
            i = sum(n.n_cells for n in self.nets[:len(first)])
            radio = {"fading": "TDL-C", "subcarrier_spacing": scs, **self.radio}
            if isinstance(radio["fading"], str):                      # SS/PBCH block and the whole band
                radio["fading"] = TapFading(radio["fading"], radio.get("n_rx", 2), scs,
                                            (127, 12 * int(self.rbg_prbs[i] * self.rbgs[i])))
            sims.append(MobilitySimulation(net, self.measurement, self.mobility, speed_kmh=self.speed_kmh,
                                           duration=self.duration, n_ues=self.n_users, rlm=self.rlm, seed=self.seed,
                                           **radio))
            first.append(i)
        parts = [self.air.part(i, i + net.n_cells) for i, net in zip(first, self.nets)]
        self.ways = []
        for u in range(self.n_users):
            w = [_ChannelWay(sim, u, self.measurement, a, j) for j, (sim, a) in enumerate(zip(sims, parts))]
            self.ways.append(w[0] if len(w) == 1 else _Layers(w, first))
        self._ul_noise = np.array([10 ** ((prb + c.noise_figure_db) / 10) for net in self.nets for c in net.cells])

    def sleep(self, cell: int, asleep: bool = True):
        """Switch a cell off, or on again: it sends nothing, not even its
        broadcast, so phones do not find it, and a phone that it serves loses
        its connection."""
        super().sleep(cell, asleep)
        self.air.vary()
        k = self._frame(self.drv.now)
        self.air.on[k:, cell] = not asleep
        self.air.load[k:, cell] = 0.0 if asleep else self._base[cell]

    def _frame(self, t: float) -> int:
        return min(max(int(t / DT + 1e-6), 0), self.frames - 1)

    def _ul_power(self, u: int, c: int, k: int, prbs: float) -> float:
        """Transmit power of a phone per resource block (mW)."""
        p = self.p0_dbm + 10 * math.log10(self.scs_khz / 15) + self.alpha * self.ways[u].path_loss_db(c, k)
        return 10 ** (min(p, self.p_max_dbm - 10 * math.log10(prbs)) / 10)

    def _quality(self, d: str, u: int, c: int, k: int, prbs: float) -> float:
        """SINR (linear) of ``prbs`` resource blocks in frame ``k``."""
        w = self.ways[u]
        if d == "DL":
            return w.at(c, k)
        return self._ul_power(u, c, k, prbs) * float(w.gain(c)[k]) / self._ul_noise[c] * (not self.asleep[c])

    def _heard(self, u: int, c: int, k: int) -> float:
        """Probability that a phone decodes the downlink control channel in
        frame ``k``: a normal distribution over the SINR in dB through the
        two points that define Qout and Qin."""
        x = 10 * math.log10(max(self.ways[u].at(c, k), 1e-30))
        return 0.5 * math.erfc(-(self._slope * x + self._shift) / math.sqrt(2.0))

    # -- what the slot loop asks ----------------------------------------------------
    def _estimate(self, d: str, u: int, n: int, prbs: int) -> float:
        """SINR (dB) that the base station expects."""
        x = self._quality(d, u, int(self.drv.group[u]), self._frame(n * self.slot_s - self.csi_delay), prbs)
        return 10 * math.log10(max(x, 1e-30)) + self._offset[d][u]

    def _mcs(self, ab: LinkAbstraction, prbs: int, x: float, need: float) -> int:
        """The highest MCS that ``x`` (dB) allows, or a lower one that is
        enough for ``need`` bits."""
        ok = ab.thresholds_db(prbs, self.target_bler) <= x
        if not ok.any():
            return 0
        best = int(np.flatnonzero(ok)[-1])
        enough = np.flatnonzero(ok & (ab.tbs_list(prbs) >= need))
        return min(best, int(enough[0])) if enough.size else best

    def _rates(self, d, users, n, share):
        ab, out, c = self._ab[share], np.empty(len(users)), int(self.drv.group[users[0]])
        for i, u in enumerate(users):
            k = int(self.rbgs[c]) if d == "DL" else self._most(int(u), n)
            prbs = k * int(self.rbg_prbs[c])
            m = self._mcs(ab, prbs, self._estimate(d, int(u), n, prbs), math.inf)
            out[i] = ab.tbs_list(prbs)[m] / k
        return out

    def _most(self, u: int, n: int) -> int:
        """Groups that a phone can fill with its power."""
        c, k = int(self.drv.group[u]), self._frame(n * self.slot_s - self.csi_delay)
        p = self.p0_dbm + 10 * math.log10(self.scs_khz / 15) + self.alpha * self.ways[u].path_loss_db(c, k)
        return min(max(int(10 ** ((self.p_max_dbm - p) / 10) / self.rbg_prbs[c]), 1), int(self.rbgs[c]))

    def _limits(self, d, users, n):
        return None if d == "DL" else np.array([self._most(int(u), n) for u in users])

    def _size(self, d, u, k, need, n, share):
        ab, prbs = self._ab[share], k * int(self.rbg_prbs[int(self.drv.group[u])])
        m = self._mcs(ab, prbs, self._estimate(d, u, n, prbs), need)
        bits = int(ab.tbs_list(prbs)[m])
        return bits, [ab, m, bits, prbs, 0.0]

    def _decoded(self, d, block, n):
        ab, m, bits, prbs, _ = how = block.how
        c, k = int(self.drv.group[block.u]), self._frame(n * self.slot_s)
        ok = bool(self._rng.random() < self._heard(block.u, c, k))
        if ok:                                                        # chase combining of what was sent and heard
            how[4] += self._quality(d, block.u, c, k, prbs)
            ok = self._rng.random() >= float(ab.bler(how[4], m, bits, ab.n_re(prbs)))
        if block.tx == 1 and (ok or m > 0):
            self._offset[d][block.u] = self._loop_filter.update(self._offset[d][block.u], ok)
        return ok

    def _modulation(self, block):
        ab, m = block.how[:2]
        return 1, ab.table, m, ab.mcs[m].qm

    def _reception(self, u, c):
        return self.level(u, c), 10 * math.log10(max(self.ways[u].at(c, self._frame(self.drv.now)), 1e-30))

    def reaches(self, u):
        c = int(self.drv.group[u])
        return super().reaches(u) and bool(self._rng.random() < self._heard(u, c, self._frame(self.drv.now)))

    # -- what connection control asks -------------------------------------------------
    def _levels(self, u: int) -> np.ndarray:
        w = self.ways[u]
        return np.where(self.asleep[w.cells], -math.inf,
                        w.level[min(self._frame(self.drv.now) // w.every, len(w.level) - 1)])

    def camp(self, u: int) -> int:
        """The strongest cell of a phone."""
        return self.ways[u].cells[int(np.argmax(self._levels(u)))]

    def level(self, u: int, c: int) -> float:
        """RSRP (dBm) of a cell, as layer 3 of the phone has it."""
        w = self.ways[u]
        return float(self._levels(u)[w.cells.index(c)]) if c in w.cells else -math.inf

    def chance(self, u: int, c: int, what: str, power: float = 0.0, grant=None, tries: int = 1) -> float:
        """Probability that a message outside the data channel gets through.
        Preambles: the 99 % that TS 38.104 asks for when they reach the SNR
        of its tables, else nothing; responses and paging: the control channel
        and a small QPSK block with the lowest code rate; Msg3: the block of
        its grant."""
        k, w = self._frame(self.drv.now), self.ways[u]
        if self.asleep[c]:
            return 0.0
        if what == "preamble":
            prach = self.cells[c].access.prach
            snr = l3_tables()["preamble_snr_db"]
            fmt = prach.format.split("/")[0]
            scs = "1.25" if prach.long else f"{prach.scs_khz:g}"
            asked = snr[scs].get(fmt, max(snr[scs].values()))
            width = 839 * 1.25e3 if prach.long else 139e3 * prach.scs_khz
            p = min(self.p_max_dbm, power + w.path_loss_db(c, k))
            noise = 10 * math.log10(self._ul_noise[c] * width / (12e3 * self.scs_khz))
            return 0.99 * (p + _db(w.gain(c)[k] / 2) - noise >= asked)
        if what == "msg3":
            prbs = grant.frequency // self.cells[c].prbs + 1
            x = tries * self._quality("UL", u, c, k, prbs)
            return 1.0 - float(self._ab[1.0].bler(x, grant.mcs, 8 * grant.bytes(self.cells[c].prbs), 132 * prbs))
        prbs = min(24, self.cells[c].prbs)
        return self._heard(u, c, k) * (1.0 - float(self._robust.bler(w.at(c, k), 0, 104, self._robust.n_re(prbs))))

    # -- the phones measure ---------------------------------------------------------------
    def _count(self, k: int):
        """The use of the resource blocks in frame ``k``, which has ended."""
        for d, use in self.use.items():
            now = np.array([self.used[d], self.avail[d]])
            use[k], self._counted[d] = (now - self._counted[d])[0] / np.maximum((now - self._counted[d])[1], 1), now

    def _measure(self, k: int):
        """Frame ``k``: the load of the cells, radio link monitoring and
        layer 3 measurements."""
        m = self.rlm
        if k:
            self._count(k - 1)
            if self.mutual:
                self.air.load[k] = self.air.on[k] * np.maximum(self._base, self.use["DL"][k - 1])
        for u, link in enumerate(getattr(self.drv, "links", ())):
            w, here = self.ways[u], link.tuned
            self.trace[u, k] = -1 if here is None else here.index
            if here is not self._at[u][0]:
                self._at[u] = (here, k)
                self._offset["DL"][u] = self._offset["UL"][u] = 0.0
            if here is not None and link.phone.state == "connected":
                first = self._at[u][1]
                out = w.mean_sinr(here.index, max(first, k + 1 - int(round(m.out_window / DT))), k)
                into = w.mean_sinr(here.index, max(first, k + 1 - int(round(m.in_window / DT))), k)
                link.phone.monitor(_db(out) < m.q_out_db, _db(into) > m.q_in_db)
            if k % w.every == 0:
                x = w.level[k // w.every]
                link.phone.measure({self.cells[c].pci: float(v) for c, v in zip(w.cells, x)
                                    if v > -math.inf and not self.asleep[c]})
        if k + 1 < self.frames:
            self.drv.at((k + 1) * DT, lambda: self._measure(k + 1))

    # -- run --------------------------------------------------------------------------------
    def _stacks(self, make=None):
        """The channels and the protocol stacks for a run; ``make`` as in
        :class:`propagon.stack.ProtocolBench`."""
        self._prepare()
        self._rng = np.random.default_rng([0 if self.seed is None else self.seed, 0xD21])
        self._loop_filter = OuterLoop(self.target_bler)
        self._offset = {d: np.zeros(self.n_users) for d in ("DL", "UL")}
        self._at = [(None, 0)] * self.n_users
        self.trace = np.full((self.n_users, self.frames), -1, np.int16)
        self.use = {d: np.zeros((self.frames, len(self.cells))) for d in ("DL", "UL")}
        self._counted = {d: np.zeros((2, len(self.cells))) for d in self.use}
        self.serving = np.array([w.cells[int(np.argmax(w.level[0]))] for w in self.ways])
        kw = {**self._delays(), "apps": self.apps, "internet": self.internet, **self.stack}
        if self.control is not None:
            drv = (make or ConnectionDriver)(self.traffic, self.flows, self.n_users, self.control, self.seed, **kw)
        else:
            drv = (make or StackDriver)(self.traffic, self.flows, self.n_users, **kw)
            self.trace[:] = self.serving[:, None]
        self.drv = drv
        drv.at(0.0, lambda: self._measure(0))
        return drv

    def _finish(self, drv) -> dict:
        use = super()._finish(drv)
        self._count(self.frames - 1)
        return use

    def _result(self, drv, use: dict) -> "DriveResult":
        return DriveResult(drv, round(self.duration / self.slot_s) * self.slot_s, use, None, self)

    def run(self) -> "DriveResult":
        """Simulate ``duration`` seconds."""
        drv = self._stacks()
        return self._result(drv, self._loop(drv))


@dataclass
class DriveResult(StackResult):
    """What a :class:`DriveTest` produced, on top of
    :class:`StackResult`. ``test``: the drive test with its cells."""
    test: DriveTest | None = None

    @property
    def times(self) -> np.ndarray:
        """Times of the radio frames (s)."""
        return np.arange(self.test.frames) * DT

    @property
    def serving(self) -> np.ndarray:
        """(users, frames) index of the cell in which each phone has a
        connection, -1 without one."""
        return self.test.trace

    def load(self, direction: str = "DL") -> np.ndarray:
        """(frames, cells) share of its resource blocks that every cell used
        in every radio frame."""
        return self.test.use[direction.upper()]

    @property
    def switched_on(self) -> np.ndarray:
        """(frames, cells) which cells were on."""
        return self.test.air.on

    def way(self, u: int = 0) -> np.ndarray:
        """(frames, 2) position of a phone (m)."""
        return self.test.ways[u].xy

    def sinr_db(self, u: int = 0, cell: int | None = None) -> np.ndarray:
        """(frames,) downlink SINR of a phone (dB) from its serving cell (NaN
        without one) or from ``cell``."""
        w, at = self.test.ways[u], self.test.trace[u]
        if cell is not None:
            return _db(w.sinr(cell))
        out = np.full(self.test.frames, np.nan)
        for c in np.unique(at[at >= 0]):
            out[at == c] = _db(w.sinr(int(c))[at == c])
        return out

    def rsrp_dbm(self, u: int = 0) -> tuple[np.ndarray, dict]:
        """Times (s) and, per cell index, the RSRP (dBm) that layer 3 of a
        phone has measured."""
        w = self.test.ways[u]
        return np.arange(len(w.level)) * w.every * DT, {c: w.level[:, j] for j, c in enumerate(w.cells)}
