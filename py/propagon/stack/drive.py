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
from .driver import StackResult
from .internet import Internet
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


class _Way:
    """What one phone receives on its way, every 10 ms: ``cells`` that it
    sees, ``level``: their layer 3 filtered RSRP (dBm) every ``every``
    frames."""

    def __init__(self, T: int, ho: Handover, errors, l1, r_every: int):
        w = 1 if ho.error_per_sample else max(1, int(round(ho.l1_window / ho.rsrp_period)))
        self.level, inst = _l3(l1(w, errors, ho.meas_error_db * math.sqrt(w)), ho, r_every, T)
        self.every = int(inst[1] - inst[0]) if len(inst) > 1 else T
        self._sinr: dict = {}
        self._sum: dict = {}
        self._gain: dict = {}

    def sinr(self, c: int) -> np.ndarray:
        """(T,) downlink SINR (linear) when cell ``c`` serves the phone."""
        raise NotImplementedError

    def mean_sinr(self, c: int, first: int, last: int) -> float:
        """Mean over the frames ``first`` to ``last``."""
        if c not in self._sum:
            self._sum[c] = np.r_[0.0, np.cumsum(self.sinr(c))]
        return float(self._sum[c][last + 1] - self._sum[c][first]) / (last + 1 - first)


class _TraceWay(_Way):
    """A given :class:`RadioTrace`. ``sent_dbm``: transmitted power per
    resource element of every cell; ``noise_mw``: per resource element."""

    def __init__(self, trace: RadioTrace, T: int, ho: Handover, rng, load: float, sent_dbm, noise_mw: float):
        x = np.asarray(trace.rsrp_dbm, float)
        if x.ndim != 2 or x.shape != (T, len(sent_dbm)):
            raise ValueError(f"the trace needs {T} frames of 10 ms for {len(sent_dbm)} cells, it has {x.shape}")
        r = int(round(ho.rsrp_period / DT))
        z = rng.standard_normal(((T + r - 1) // r, x.shape[1]))
        super().__init__(T, ho, z, lambda w, z, scale: _sliding_l1(x[::r], z * scale, w), r)
        self.cells = list(range(x.shape[1]))
        self.xy = np.zeros((T, 2)) if trace.xy is None else np.asarray(trace.xy, float)
        self.trace, self.rsrp, self.sent, self.load, self.noise = trace, x, sent_dbm, load, noise_mw
        self.power = 10 ** (x / 10)

    def sinr(self, c):
        if c not in self._sinr:
            p, given = self.power[:, c], self.trace.sinr_db
            self._sinr[c] = (p / (self.load * np.maximum(self.power.sum(1) - p, 0.0) + self.noise) if given is None
                             else 10 ** (np.asarray(given, float)[:, c] / 10))
        return self._sinr[c]

    def gain(self, c):
        """(T,) channel gain between the phone and cell ``c`` (linear)."""
        if c not in self._gain:
            self._gain[c] = self.power[:, c] / 10 ** (self.sent[c] / 10)
        return self._gain[c]

    def path_loss_db(self, c, k):
        """Path loss that the phone measures (dB)."""
        return float(self.sent[c] - self.rsrp[k, c])


class _ChannelWay(_Way):
    """A trajectory through a :class:`propagon.system.MobilitySimulation`."""

    def __init__(self, sim: MobilitySimulation, u: int, ho: Handover, load: float):
        T = int(round(sim.duration / DT))
        base = 0 if sim.seed is None else int(sim.seed)               # the random numbers of MobilitySimulation
        self.xy = sim.mobility.trajectory(sim.speed, T, DT, np.random.default_rng([base, u, 0]))
        self.slot = s = _Slot(sim, self.xy, np.random.default_rng([base, u, 1]))
        self.load, self.n_rx = load, sim.n_rx
        self.cells = [int(c) for c in s.tracked]
        z = np.random.default_rng([base, u, 2]).standard_normal(((T + s.r_every - 1) // s.r_every, len(s.tracked)))
        super().__init__(T, ho, z, s.l1, s.r_every)

    def _branches(self, c: int) -> np.ndarray:
        """(antennas, T) received power of cell ``c`` per resource element
        (mW)."""
        s = np.broadcast_to(self.slot.mean_power(c), (self.n_rx, self.slot.T)).copy()
        if c in self.slot.f50:
            a, b = self.slot.spans[c]
            s[:, a:b] *= self.slot.f50[c]
        return s

    def sinr(self, c):
        if c not in self._sinr:
            s, noise = self._branches(c), self.slot.noise_mw
            others = np.maximum(self.slot.rx_total - noise - s, 0.0)
            self._sinr[c] = (s / (self.load * others + noise)).sum(0)
        return self._sinr[c]

    def gain(self, c):
        """(T,) channel gain between the phone and cell ``c`` (linear), the
        sum over two receive branches."""
        if c not in self._gain:
            self._gain[c] = self._branches(c).sum(0) / 10 ** (self.slot.p_re[c] / 10)
        return self._gain[c]

    def path_loss_db(self, c, k):
        """Path loss that the phone measures (dB), without fast fading."""
        return float(self.slot.p_re[c] - _db(self.slot.mean_power(c)[k]))


@dataclass
class DriveTest(SlotRadio):
    """Phones with the whole stack in a network of cells.

    ``net``: a :class:`propagon.system.Network`; ``traffic``:
    :class:`propagon.system.Packets`; ``flows``: flow name -> 5QI or
    :class:`BearerConfig`; ``mobility``: a :class:`propagon.system.Path`,
    :class:`propagon.system.WrapAround` (default in a network with
    wrap-around) or :class:`propagon.system.Hotspot` (default elsewhere, a
    circle around the sites) with ``speed_kmh``; ``control``: :class:`ControlConfig`, which
    sets event A3 and all timers; ``cell``: an :class:`NrCell` with what the
    cells of the network have in common (duplex pattern, numerology, random
    access, paging, timers; default: FDD at 15 kHz below 3 GHz, DDDSU at
    30 kHz above); every cell gets its own identities.

    Radio: ``load``: share of the time in which the other cells transmit;
    ``link``: :class:`propagon.system.LinkAbstraction` for transport block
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

    ``scheduler``, ``harq_max_tx``, ``capability``, ``apps``, ``internet`` and
    ``stack`` as in :class:`ProtocolBench`. Not modelled: beams, errors of the uplink control
    channel (scheduling requests, HARQ feedback), and the load that the
    simulated phones add in other cells."""
    net: object
    traffic: object = None
    flows: dict | None = None
    n_users: int = 1
    duration: float = 30.0
    mobility: object = None
    speed_kmh: float = 60.0
    control: ControlConfig = field(default_factory=ControlConfig)
    cell: NrCell | None = None
    load: float = 0.5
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
    harq_max_tx: int = 4
    seed: int | None = 0
    stack: dict = field(default_factory=dict)
    radio: dict = field(default_factory=dict)
    traces: list | None = None
    apps: list = field(default_factory=list)
    internet: Internet | None = None

    def __post_init__(self):
        if self.traces is not None:
            self.cells = list(self.net)
            cell = self.cells[0]
            if len(self.traces) != self.n_users:
                raise ValueError("every user needs a trace")
            if any((c.fc, c.prbs, c.scs_khz, c.pattern, c.special) != (cell.fc, cell.prbs, cell.scs_khz, cell.pattern,
                                                                       cell.special) for c in self.cells):
                raise ValueError("the cells need the same carrier and duplex pattern")
        else:
            first = self.net.cells[0]
            if any((c.fc, c.bandwidth) != (first.fc, first.bandwidth) for c in self.net.cells):
                raise ValueError("a drive test needs all cells on one carrier")
            cell = self.cell or self._usual_cell(first)
            self.cells = [replace(cell, pci=(cell.pci + i) % 1008, identity=cell.identity + 16 * i, fc=first.fc,
                                  ssb_power_dbm=round(c.power_dbm - 10 * math.log10(12 * cell.prbs)))
                          for i, c in enumerate(self.net.cells)]
        self.scs_khz, self.pattern, self.special = cell.scs_khz, cell.pattern, tuple(cell.special)
        self._timing()
        self.rbg_prbs = rbg_size(cell.prbs)
        self.rbgs = cell.prbs // self.rbg_prbs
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

    # -- the channel ---------------------------------------------------------------
    def _prepare(self):
        c = self.control
        self.measurement = replace(self.measurement or Handover(), filter_k=c.filter_k, a3_offset_db=c.offset_db,
                                   hysteresis_db=c.hysteresis_db, ttt=0.0)
        self.rlm = m = self.rlm or RadioLinkMonitoring()
        z = NormalDist().inv_cdf                                      # the control channel, see _heard
        self._slope = (z(0.98) - z(0.90)) / (m.q_in_db - m.q_out_db)
        self._shift = z(0.90) - self._slope * m.q_out_db
        scs = self.scs_khz * 1e3
        self.frames = int(round(self.duration / DT))
        prb = thermal_noise_dbm(12 * scs, 0.0) + self.ul_rise_db
        if self.traces is not None:
            seed, sent = 0 if self.seed is None else self.seed, [float(c.ssb_power_dbm) for c in self.cells]
            self.ways = [_TraceWay(x, self.frames, self.measurement, np.random.default_rng([seed, u, 2]), self.load,
                                   sent, 10 ** (thermal_noise_dbm(scs, 9.0) / 10)) for u, x in enumerate(self.traces)]
            self._ul_noise = np.full(len(self.cells), 10 ** ((prb + 5.0) / 10))
            return
        radio = {"fading": "TDL-C", "subcarrier_spacing": scs, **self.radio}
        if isinstance(radio["fading"], str):                          # SS/PBCH block and the whole band
            radio["fading"] = TapFading(radio["fading"], radio.get("n_rx", 2), scs,
                                        (127, 12 * self.rbg_prbs * self.rbgs))
        if self.mobility is None:
            xy = self.net.positions[:, :2]
            far = float(np.linalg.norm(xy - xy.mean(0), axis=1).max())
            self.mobility = WrapAround(self.net) if self.net.wrap is not None else Hotspot(xy.mean(0), max(far, 100.0))
        sim = MobilitySimulation(self.net, self.measurement, self.mobility, speed_kmh=self.speed_kmh,
                                 duration=self.duration, n_ues=self.n_users, rlm=self.rlm, seed=self.seed, **radio)
        self.ways = [_ChannelWay(sim, u, self.measurement, self.load) for u in range(self.n_users)]
        self._ul_noise = np.array([10 ** ((prb + c.noise_figure_db) / 10) for c in self.net.cells])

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
            return float(w.sinr(c)[k])
        return self._ul_power(u, c, k, prbs) * float(w.gain(c)[k]) / self._ul_noise[c]

    def _heard(self, u: int, c: int, k: int) -> float:
        """Probability that a phone decodes the downlink control channel in
        frame ``k``: a normal distribution over the SINR in dB through the
        two points that define Qout and Qin."""
        x = 10 * math.log10(max(float(self.ways[u].sinr(c)[k]), 1e-30))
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
        ab, out = self._ab[share], np.empty(len(users))
        for i, u in enumerate(users):
            k = self.rbgs if d == "DL" else self._most(int(u), n)
            m = self._mcs(ab, k * self.rbg_prbs, self._estimate(d, int(u), n, k * self.rbg_prbs), math.inf)
            out[i] = ab.tbs_list(k * self.rbg_prbs)[m] / k
        return out

    def _most(self, u: int, n: int) -> int:
        """Groups that a phone can fill with its power."""
        c, k = int(self.drv.group[u]), self._frame(n * self.slot_s - self.csi_delay)
        p = self.p0_dbm + 10 * math.log10(self.scs_khz / 15) + self.alpha * self.ways[u].path_loss_db(c, k)
        return min(max(int(10 ** ((self.p_max_dbm - p) / 10) / self.rbg_prbs), 1), self.rbgs)

    def _limits(self, d, users, n):
        return None if d == "DL" else np.array([self._most(int(u), n) for u in users])

    def _size(self, d, u, k, need, n, share):
        ab, prbs = self._ab[share], k * self.rbg_prbs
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

    # -- what connection control asks -------------------------------------------------
    def _levels(self, u: int) -> np.ndarray:
        w = self.ways[u]
        return w.level[min(self._frame(self.drv.now) // w.every, len(w.level) - 1)]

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
        return self._heard(u, c, k) * (1.0 - float(self._robust.bler(w.sinr(c)[k], 0, 104, self._robust.n_re(prbs))))

    # -- the phones measure ---------------------------------------------------------------
    def _measure(self, k: int):
        """Frame ``k``: radio link monitoring and layer 3 measurements."""
        m = self.rlm
        for u, link in enumerate(self.drv.links):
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
                link.phone.measure({self.cells[c].pci: float(v) for c, v in zip(w.cells, x) if v > -math.inf})
        if k + 1 < self.frames:
            self.drv.at((k + 1) * DT, lambda: self._measure(k + 1))

    # -- run --------------------------------------------------------------------------------
    def run(self) -> "DriveResult":
        """Simulate ``duration`` seconds."""
        self._prepare()
        self._rng = np.random.default_rng([0 if self.seed is None else self.seed, 0xD21])
        self._loop_filter = OuterLoop(self.target_bler)
        self._offset = {d: np.zeros(self.n_users) for d in ("DL", "UL")}
        self._at = [(None, 0)] * self.n_users
        self.trace = np.full((self.n_users, self.frames), -1, np.int16)
        self.serving = np.array([w.cells[int(np.argmax(w.level[0]))] for w in self.ways])
        self.drv = drv = ConnectionDriver(self.traffic, self.flows, self.n_users, self.control, self.seed,
                                          **{**self._delays(), "apps": self.apps, "internet": self.internet,
                                             **self.stack})
        drv.at(0.0, lambda: self._measure(0))
        use = self._loop(drv, len(self.cells))
        return DriveResult(drv, round(self.duration / self.slot_s) * self.slot_s, use, None, self)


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
