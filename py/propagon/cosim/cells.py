"""Cells for phones that another simulator moves.

:class:`propagon.stack.DriveTest` knows the ways of its phones in advance.
:class:`LiveCells` is the same drive test with phones whose positions arrive
while it runs: every 10 ms the received powers of all cells follow from where
a phone is now, and measurements, handovers and lost connections follow from
these.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from ..stack.drive import DriveTest, RadioTrace, _Way
from ..system.budget import thermal_noise_dbm
from ..system.mobility import DT, NetworkPropagation, TapFading, _sliding_l1

__all__ = ["LiveCells", "RayTracedCells"]


class RayTracedCells:
    """What the cells of ``net`` reach through the paths of ``tracer`` (a
    :class:`propagon.RayTracer`, or a :class:`propagon.Scene`), with the
    antennas of the cells: the ``propagation`` of :class:`LiveCells` or of
    :class:`propagon.system.MobilitySimulation`."""

    def __init__(self, net, tracer):
        from ..raytrace import RayTracer
        self.net, self.tracer = net, tracer if hasattr(tracer, "trace") else RayTracer(tracer)

    def coupling_db(self, xy: np.ndarray, h_ue: float = 1.5) -> np.ndarray:
        """(N, C) coupling gain in dB at the points ``xy``."""
        from ..system.network import UEs
        from ..system.rtnet import rt_link_budget
        xy = np.asarray(xy, float).reshape(-1, 2)
        n, no = len(xy), np.zeros(len(xy), bool)
        ues = UEs(np.c_[xy, np.full(n, float(h_ue))], no, no, no, np.zeros(n), np.ones(n, int),
                  noise_figure_db=self.net.ue_noise_figure_db)
        return rt_link_budget(self.net, ues, tracer=self.tracer).coupling_db


class _Lattice:
    """The gains of ``propagation`` at the points of a square lattice, and
    straight lines (in dB) in between. They are worked out in tiles where
    the phones come: that costs little more than a single place."""
    TILE = 8

    def __init__(self, propagation, step: float):
        self.propagation, self.step, self.tiles = propagation, step, {}

    def coupling_db(self, xy: np.ndarray, h: float) -> np.ndarray:
        n, at = self.TILE, np.asarray(xy, float) / self.step
        corner = np.floor(at).astype(int)
        w, tile = at - corner, corner // n
        inside, out = corner - tile * n, []
        for (a, b), (i, j), (u, v) in zip(tile.tolist(), inside.tolist(), w.tolist()):
            g = self.tiles.get((a, b, h))
            if g is None:
                x, y = np.meshgrid(np.arange(n + 1) + a * n, np.arange(n + 1) + b * n, indexing="ij")
                g = self.propagation.coupling_db(np.c_[x.ravel(), y.ravel()] * self.step, h)
                g = self.tiles[a, b, h] = g.reshape(n + 1, n + 1, -1)
            out.append((1 - u) * ((1 - v) * g[i, j] + v * g[i, j + 1])
                       + u * ((1 - v) * g[i + 1, j] + v * g[i + 1, j + 1]))
        return np.array(out)


class _Pattern:
    """Fast fading as a function of the place: every tap of a cell is a sum of
    plane waves from all sides, so a phone that moves fades with its Doppler
    spread, and one that stands still does not."""

    def __init__(self, fading: TapFading, fc: float, rng, waves: int = 16):
        self.fading = fading
        shape = (fading.n_rx, len(fading.powers), waves)
        angle = 2 * np.pi * (np.arange(waves) + rng.random(shape[:2])[..., None]) / waves
        self.k = 2 * np.pi * fc / SPEED_OF_LIGHT * np.stack([np.cos(angle), np.sin(angle)], -1)
        self.phase = 2 * np.pi * rng.random(shape)

    def gains(self, xy: np.ndarray) -> tuple:
        """(points, antennas) gain (mean 1) in the band of the reference
        signal and in the whole band."""
        g = np.exp(1j * (self.k @ xy.T + self.phase[..., None])).sum(2) / math.sqrt(self.phase.shape[2])
        return tuple((np.abs(a @ g) ** 2).sum(1).T for a in self.fading.factors)


class _LiveWay(_Way):
    """What one phone receives where it was put so far."""

    def __init__(self, test: "LiveCells", u: int):
        T, C, ho = test.frames, len(test.cells), test.measurement
        self.test, self.u, self.air, self.noise = test, u, test.air, test._noise
        self.cells, self.ho = list(range(C)), ho
        self.sample, self.every = round(ho.rsrp_period / DT), round(ho.l3_period / DT)
        self.window = 1 if ho.error_per_sample else max(1, round(ho.l1_window / ho.rsrp_period))
        self.xy = np.zeros((T, 2))
        self.mean_dbm = np.full((T, C), -300.0)                       # without fast fading
        self.power = np.zeros((test._n_rx, T, C))
        self.level = np.full(((T + self.every - 1) // self.every, C), -np.inf)
        self._samples = np.full((0, C), -np.inf)
        self._errors = np.zeros((0, C))
        self._rng = np.random.default_rng([test._base_seed, u, 2])
        self._fields: dict = {}
        self._last: dict = {}
        self.n, self.time, self.at_xyz = 0, 0.0, None                 # frames so far, last position given
        self.last = None                                              # where the last frame found the phone

    # -- positions ------------------------------------------------------------------
    def points(self, t: float, to, n: int) -> np.ndarray:
        """(frames, 3) where the phone is in the frames up to ``n`` when it is
        at ``to`` at time ``t``: on a straight line since the last time."""
        a = np.asarray(to if self.at_xyz is None else self.at_xyz, float)
        b, k = np.asarray(a if to is None else to, float), np.arange(self.n, n) * DT
        w = np.clip((k - self.time) / (t - self.time), 0.0, 1.0) if t > self.time else np.ones(len(k))
        self.time, self.at_xyz = t, b
        return a + w[:, None] * (b - a)

    def fill(self, xyz: np.ndarray, rsrp: np.ndarray):
        """The next frames, with the RSRP of all cells (dBm, without fast
        fading) at the points ``xyz``."""
        a, b, test = self.n, self.n + len(xyz), self.test
        self.xy[a:b], self.mean_dbm[a:b] = xyz[:, :2], rsrp
        p = 10 ** (rsrp / 10)
        self.power[:, a:b] = p
        first = p.copy()                                              # in the band of the reference signal
        if test._fading is not None:
            strong = np.argsort(-rsrp, axis=1, kind="stable")[:, :test._tracked]
            for c in np.unique(strong):
                m = np.flatnonzero((strong == c).any(1))
                if c not in self._fields:
                    self._fields[c] = _Pattern(test._fading, test.cells[c].fc,
                                               np.random.default_rng([test._base_seed, self.u, 1, int(c)]))
                ssb, band = self._fields[c].gains(xyz[m, :2])
                first[m, c] *= ssb.mean(1)
                self.power[:, a + m, c] *= band.T
        for k in range(a, b):
            self._measure(k, first[k - a])
        self.n, self.last = b, xyz[-1]

    def _measure(self, k: int, p: np.ndarray):
        """Layer 1 and layer 3 of the phone, as in
        :class:`propagon.system.MobilitySimulation`."""
        w, ho = self.window, self.ho
        if k % self.sample == 0:
            e = self._rng.standard_normal(len(p)) * ho.meas_error_db * math.sqrt(w)
            self._samples = np.vstack([self._samples, 10 * np.log10(np.maximum(p, 1e-30))])[-w:]
            self._errors = np.vstack([self._errors, e])[-w:]
        if k % self.every == 0:
            x, j = _sliding_l1(self._samples, self._errors, w)[-1], k // self.every
            self.level[j] = x if j == 0 else (1 - ho.filter_a) * self.level[j - 1] + ho.filter_a * x

    # -- what a drive test asks -----------------------------------------------------
    def _received(self):
        return self.power

    def _rivals(self, c):
        return self.test._same[c]

    def gain(self, c):
        return _Gain(self.power[:, :, c], self.test._sent[c])

    def path_loss_db(self, c, k):
        return float(self.test._sent[c] - self.mean_dbm[k, c])


class _Gain:
    """The channel gain of a cell over the frames, worked out when asked."""

    def __init__(self, power, sent_dbm):
        self.power, self.sent = power, 10 ** (sent_dbm / 10)

    def __getitem__(self, k):
        return self.power[:, k].sum(0) / self.sent


@dataclass
class LiveCells(DriveTest):
    """A :class:`propagon.stack.DriveTest` whose phones are where another
    simulator puts them, for :class:`propagon.cosim.CoSimulation`.

    All arguments are those of the drive test, except for ``mobility``,
    ``speed_kmh`` and ``traces``, which have no meaning here. In ``radio``
    count: ``propagation`` (an object with ``coupling_db(xy, height)``, such as
    :class:`RayTracedCells`, one for every network; default: TR 38.901 with
    spatial consistency), ``fading`` (default ``"TDL-C"``; None: none),
    ``n_rx`` and ``tracked`` (number of the strongest cells that fade). Fast
    fading depends on the place: a phone that stands still keeps its
    channel.

    ``step``: the propagation is worked out at the points of a lattice with
    this distance (m), once for each, with straight lines in dB in between;
    0: at every place where a phone is, as for phones that go up or down."""
    step: float = 1.0

    def __post_init__(self):
        if self.traces is not None:
            raise ValueError("the positions of live cells come from outside, not from traces")
        if self.step < 0:
            raise ValueError("step must be positive, or 0")
        super().__post_init__()
        self._first = None

    def _prepare(self):
        if self._first is None:
            raise ValueError("the first positions of the phones are missing")
        C, scs = len(self.cells), self.scs_khz * 1e3
        T = round(self.duration / DT)
        self.traces = [RadioTrace(np.broadcast_to(-200.0, (T, C)))] * self.n_users
        try:
            super()._prepare()                                        # everything but the ways of the phones
        finally:
            self.traces = None
        self.air.vary()
        radio = {"fading": "TDL-C", "n_rx": 2, "tracked": 8, "propagation": None, **self.radio}
        unknown = set(radio) - {"fading", "n_rx", "tracked", "propagation"}
        if unknown:
            raise ValueError(f"live cells do not know {sorted(unknown)}")
        self._base_seed = 0 if self.seed is None else int(self.seed)
        fading = radio["fading"]
        if isinstance(fading, str):
            fading = TapFading(fading, radio["n_rx"], scs, (127, 12 * int(self.rbg_prbs[0] * self.rbgs[0])))
        self._fading, self._tracked = fading, int(radio["tracked"])
        self._n_rx = int(radio["n_rx"]) if fading is None else fading.n_rx
        given = radio["propagation"]
        given = list(given) if isinstance(given, (list, tuple)) else [given] * len(self.nets)
        self._propagation = [p or NetworkPropagation(net, seed=self.seed) for p, net in zip(given, self.nets)]
        self._lattices = [_Lattice(p, self.step) if self.step else p for p in self._propagation]
        of = np.repeat(np.arange(len(self.nets)), [net.n_cells for net in self.nets])
        self._same = [np.flatnonzero(of == i) for i in of]
        cells = [c for net in self.nets for c in net.cells]
        used = [round(0.9 * c.bandwidth / scs) for c in cells]        # subcarriers, as in MobilitySimulation
        self._sent = np.array([c.power_dbm - 10 * math.log10(n) for c, n in zip(cells, used)])
        self._noise = 10 ** (thermal_noise_dbm(scs, self.nets[0].ue_noise_figure_db) / 10)
        prb = thermal_noise_dbm(12 * scs, 0.0) + self.ul_rise_db
        self._ul_noise = np.array([10 ** ((prb + c.noise_figure_db) / 10) for c in cells])
        self.ways = [_LiveWay(self, u) for u in range(self.n_users)]
        self.place(0.0, dict(enumerate(self._first)))

    def begin(self, positions: np.ndarray):
        """(users, 3) positions at time 0 (m)."""
        self._first = np.asarray(positions, float).reshape(self.n_users, 3)

    def place(self, t: float, where: dict | None = None):
        """It is ``t`` (s) now, and the phones in ``where`` (number ->
        position in m) are there; the others have not moved."""
        n, flat, rising = min(int(t / DT + 1e-6) + 1, self.frames), {}, {}
        for u, w in enumerate(self.ways):
            p = w.points(t, (where or {}).get(u), n)
            if not len(p):
                continue
            if w.n and (p == w.last).all():
                w.fill(p, np.repeat(w.mean_dbm[w.n - 1:w.n], len(p), 0))
            else:
                (flat if w.last is None or (p[:, 2] == w.last[2]).all() else rising)[u] = p
        for todo, propagation in ((flat, self._lattices), (rising, self._propagation)):
            if not todo:
                continue
            p = np.vstack(list(todo.values()))
            rsrp = np.empty((len(p), len(self.cells)))
            for h in np.unique(p[:, 2]):
                m = p[:, 2] == h
                rsrp[m] = np.hstack([x.coupling_db(p[m, :2], h) for x in propagation]) + self._sent
            for u, part in todo.items():
                self.ways[u].fill(part, rsrp[:len(part)])
                rsrp = rsrp[len(part):]
