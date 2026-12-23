"""Propagon's channels for another simulator that asks while it runs.

Three kinds, all with the same two methods, ``gains`` for scalar path gains
and ``rays`` for everything that antennas, bandwidth and motion need:

* :class:`RayTracedChannel`: the paths of a :class:`propagon.RayTracer` in a
  scene, also in one whose objects move;
* :class:`StatisticalChannel`: a scenario of :class:`propagon.Simulation`
  (TR 38.901 and all others) with spatial consistency;
* :class:`FunctionChannel`: a function of yours.

The other simulator says where the two ends of a link are now; nothing has to
be known in advance.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..antenna import AntennaArray
from ..geometry import SPEED_OF_LIGHT
from ..layout import Receiver, Track, Transmitter
from .wire import RAY

__all__ = ["FunctionChannel", "LiveChannel", "RayTracedChannel", "StatisticalChannel", "response"]


def _db(x):
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(x)


def _turned(rays: np.ndarray) -> np.ndarray:
    """The same rays from the second end to the first."""
    out = rays.copy()
    out["a"] = np.swapaxes(rays["a"], 1, 2)
    out["dod"], out["doa"] = rays["doa"], rays["dod"]
    return out


def response(rays: np.ndarray, tx: AntennaArray, rx: AntennaArray, fc: float, frequencies=None,
             tx_orientation=(0.0, 0.0, 0.0), rx_orientation=(0.0, 0.0, 0.0)) -> np.ndarray:
    """What two antenna arrays make of ``rays``: (frequencies, receive ports,
    transmit ports), by default at ``fc`` (Hz) alone. The clients in C++ do
    the same with the antennas of their simulator."""
    tx, rx, k = tx.with_fc(fc), rx.with_fc(fc), 2 * np.pi * fc / SPEED_OF_LIGHT
    f = np.atleast_1d(fc if frequencies is None else np.asarray(frequencies, float))
    ends = []
    for arr, turn, u in ((rx, rx_orientation, rays["doa"]), (tx, tx_orientation, rays["dod"])):
        field = np.stack(arr.field_gcs(u, turn), 1)                   # (rays, 2, elements)
        ends.append(field * np.exp(1j * k * u @ arr.positions_gcs(turn).T)[:, None])
    turn = np.exp(-2j * np.pi * (f[:, None] - fc) * rays["delay"])
    h = np.einsum("fr,rau,rab,rbs->fus", turn, ends[0], rays["a"], ends[1], optimize=True)
    w_tx, w_rx = tx.port_weights(), rx.port_weights()
    h = h if w_tx is None else h @ w_tx
    return h if w_rx is None else np.einsum("fus,ua->fas", h, w_rx)


class LiveChannel:
    """What another simulator can ask. ``fc``: carrier frequency (Hz) unless
    the question names another one; ``step`` (m) and ``period`` (s): an answer
    holds while both ends together have moved less than this, and for this
    long; the client may turn the phases of the rays in between."""
    fc, step, period = 3.5e9, 0.0, math.inf

    def gains(self, time: float, fc: float, links: np.ndarray) -> np.ndarray:
        """(links, 2) gain (dB, -inf: nothing arrives) between isotropic
        antennas with vertical polarization, and delay (s) of the first path.
        ``links``: array of ``wire.LINK``."""
        raise NotImplementedError

    def rays(self, time: float, fc: float, link) -> np.ndarray:
        """All rays of one link, an array of ``wire.RAY``."""
        raise ValueError(f"{type(self).__name__} knows path gains only, no rays")


class FunctionChannel(LiveChannel):
    """``function(at_a, at_b, time, fc)`` returns the gain (dB) between two
    positions; the delay is that of the straight line."""

    def __init__(self, function, fc: float = 3.5e9, step: float = 0.0, period: float = math.inf):
        self.function, self.fc, self.step, self.period = function, float(fc), float(step), float(period)

    def gains(self, time, fc, links):
        return np.array([(self.function(a, b, time, fc), math.dist(a, b) / SPEED_OF_LIGHT) for a, b in links["at"]])


class RayTracedChannel(LiveChannel):
    """The paths of ``tracer``, a :class:`propagon.RayTracer` or a
    :class:`propagon.Scene` (traced with ``max_depth=2``).

    ``step``: the paths are traced again when the ends have moved this far
    (m); ``coherent``: scalar gains add the fields of the paths with their
    phases, so they fade over half a wavelength, instead of their powers.
    Objects of the scene that have a velocity move with the time of the other
    simulator, and are looked at again every ``period`` (s, by default 10 ms
    when something moves)."""

    def __init__(self, tracer, fc: float = 3.5e9, step: float = 0.1, coherent: bool = False,
                 period: float | None = None):
        from ..raytrace import RayTracer
        self.tracer = tracer if hasattr(tracer, "trace") else RayTracer(tracer)
        self.fc, self.step, self.coherent = float(fc), float(step), coherent
        moves = any(np.any(o.velocity) for o in self.tracer.scene.objects.values())
        self.period = period or (0.01 if moves else math.inf)
        self._moves, self._time = moves or period is not None, 0.0

    def _go_to(self, time: float):
        if self._moves and time > self._time:
            self.tracer.scene.step(time - self._time)
            self._time = time

    def gains(self, time, fc, links):
        self._go_to(time)
        out = np.empty((len(links), 2))
        first, of = np.unique(links["at"][:, 0], axis=0, return_inverse=True)
        for i, at in enumerate(first):                                # one trace for all links of a transmitter
            m = np.flatnonzero(np.ravel(of) == i)
            p = self.tracer.trace(at, links["at"][m, 1], fc)
            a = np.where(p.valid, p.a[..., 0, 0], 0.0)
            if self.coherent:
                g = np.abs((a * np.exp(-2j * np.pi * fc * np.where(p.valid, p.delay, 0.0))).sum(1)) ** 2
            else:
                g = (np.abs(a) ** 2).sum(1)
            line = np.linalg.norm(links["at"][m, 1] - at, axis=1) / SPEED_OF_LIGHT
            tau = np.where(p.valid, p.delay, np.inf).min(1, initial=np.inf)
            out[m] = np.c_[_db(g), np.where(np.isfinite(tau), tau, line)]
        return out

    def rays(self, time, fc, link):
        self._go_to(time)
        p = self.tracer.trace(link["at"][0], link["at"][1:], fc)
        v = p.valid[0]
        out = np.zeros(int(v.sum()), RAY)
        out["delay"], out["dod"], out["doa"] = p.delay[0, v], p.dod[0, v], p.doa[0, v]
        out["a"] = p.a[0, v] * np.exp(-2j * np.pi * fc * out["delay"])[:, None, None]
        out["doppler"] = 0.0 if p.doppler is None else p.doppler[0, v]
        out["cluster"] = np.arange(len(out))
        return out


class _Draw:
    """The clusters of a link, drawn where its ends were at ``t`` and
    ``r``."""

    def __init__(self, sim, names, t, r):
        self.sim, self.names, self.t, self.r = sim, names, t.copy(), r.copy()
        self._rng, self._clusters = None, None

    def _ends(self, t, r):
        """Two snapshots: where the clusters were drawn, and now."""
        ideal = AntennaArray.omni("VH")                               # receives theta and phi on their own
        rx = Receiver(Track(np.array([self.r, r])), ideal, name=self.names[1])
        if np.array_equal(t, self.t):
            return Transmitter(self.t, ideal, name=self.names[0]), rx
        return Transmitter(array=ideal, name=self.names[0], track=Track(np.array([self.t, t]))), rx

    def _large(self, tx, rx):
        rng = self.sim._link_rng(tx, rx)
        return self.sim.large_scale(tx, rx, rng, np.arange(2)), rng

    def gain_db(self, t, r) -> float:
        return -float(self._large(*self._ends(t, r))[0]["loss_db"][1])

    def rays(self, t, r) -> np.ndarray:
        (tx, rx), idx = self._ends(t, r), np.arange(2)
        ls, rng = self._large(tx, rx)
        if self._clusters is None:
            here = self._ends(self.t, self.r)
            cl = self.sim._clusters(*here, idx, rng, ls)
            geo = self.sim._scatterers(*here, idx, rng, cl)
            self._path = cl.ray_group.ravel()
            single = np.arange(cl.aod.size).reshape(cl.aod.shape)     # every ray is a path of its own
            self._clusters = replace(cl, ray_group=single, n_paths=cl.aod.size), geo
        cl, geo = self._clusters
        c = self.sim._coefficients(tx, rx, idx, rng, ls, cl, geo)
        h, n, los = c.coeff[1], cl.aod.size, int(cl.k_factor > 0)
        out = np.zeros(h.shape[2], RAY)
        ground, below = len(out) - n - los, np.array([1.0, 1.0, -1.0])
        k = np.r_[np.zeros(los, int), self._path + los, np.arange(ground) + self._path.max() + 1 + los]
        out["a"], out["cluster"] = np.moveaxis(h, 2, 0), k
        out["delay"] = (np.bincount(k, c.delays[1]) / np.bincount(k))[k]     # one delay for a cluster, as there
        last = np.vstack([t[None]] * los + [geo.last_bounce] + [t[None] * below] * ground)
        first = np.vstack([r[None]] * los + [geo.first_bounce] + [r[None] * below] * ground)
        for name, d in (("doa", last - r), ("dod", first - t)):
            out[name] = d / np.linalg.norm(d, axis=1, keepdims=True)
        return out


class _Way:
    """One link of a :class:`StatisticalChannel` over time."""

    def __init__(self, new, t, r):
        self.new, self.draws, self.at = new, [(new(t, r), -math.inf)], (t.copy(), r.copy())
        self.gone = self.since = 0.0

    def parts(self, t, r, segment: float, overlap: float) -> list:
        """The draws that hold now and their shares of the power."""
        self.gone += float(np.linalg.norm((t - r) - (self.at[0] - self.at[1])))
        self.at = (t.copy(), r.copy())
        if self.gone - self.since >= segment:
            self.draws, self.since = [self.draws[-1], (self.new(t, r), self.gone)], self.gone
        u = min((self.gone - self.draws[-1][1]) / overlap, 1.0) if overlap else 1.0
        if u == 1.0:
            self.draws = self.draws[-1:]
            return [(self.draws[0][0], 1.0)]
        return [(self.draws[0][0], 1.0 - u), (self.draws[1][0], u)]


class StatisticalChannel(LiveChannel):
    """Links of a scenario of :class:`propagon.Simulation`, by its name (such
    as ``"UMa"``, ``"UMi"``, ``"InH-Office"``, ``"V2V-Urban"``) or as a
    simulation of your own (its carrier frequency then counts).

    The end of a link that is higher at the first question is the base
    station. Line of sight, path loss and shadow fading are the same whenever
    a link is asked at the same place. Clusters are drawn where a link begins;
    their rays then follow the two ends, until these have moved ``segment``
    (m) against each other. New clusters then replace the old ones over
    ``overlap`` (m). Scalar gains are path loss and shadow fading, without
    fast fading."""

    def __init__(self, scenario="UMa", fc: float = 3.5e9, seed: int = 0, step: float = 0.1,
                 segment: float = 20.0, overlap: float = 10.0, **options):
        from ..simulation import Simulation
        if isinstance(scenario, Simulation):
            sim, self.fc = scenario, float(scenario.fc)
            self._make = None
        else:
            self.fc = float(fc)
            self._make = lambda f: Simulation(scenario, fc=f, seed=seed, **options)
            sim = self._make(self.fc)
        self.step, self.segment, self.overlap = float(step), float(segment), min(float(overlap), float(segment))
        self._sims, self._ways, self._stations = {self.fc: sim}, {}, {}

    def _parts(self, fc: float, link):
        """The two ends (base station first), was the link turned, and the
        draws with their shares."""
        (a, b), (pa, pb) = (int(x) for x in link["ends"]), link["at"]
        turned = b == self._stations.setdefault((min(a, b), max(a, b)), b if (pb[2], -b) > (pa[2], -a) else a)
        ends, t, r = ((b, a), pb, pa) if turned else ((a, b), pa, pb)
        if fc not in self._sims:
            if self._make is None:
                raise ValueError(f"this simulation is for {self.fc / 1e9:g} GHz, not for {fc / 1e9:g} GHz")
            self._sims[fc] = self._make(fc)
        names = [f"node {e}" for e in ends]
        way = self._ways.get((fc, ends))
        if way is None:
            way = self._ways[fc, ends] = _Way(lambda t, r: _Draw(self._sims[fc], names, t, r), t, r)
        return t, r, turned, way.parts(t, r, self.segment, self.overlap)

    def gains(self, time, fc, links):
        out = np.empty((len(links), 2))
        for i, link in enumerate(links):
            t, r, _, parts = self._parts(fc, link)
            g = sum(w * 10 ** (d.gain_db(t, r) / 10) for d, w in parts)
            out[i] = 10 * math.log10(g), math.dist(t, r) / SPEED_OF_LIGHT
        return out

    def rays(self, time, fc, link):
        t, r, turned, parts = self._parts(fc, link)
        every, n = [], 0
        for d, w in parts:
            x = d.rays(t, r)
            x["a"] *= math.sqrt(w)
            x["cluster"] += n
            n = int(x["cluster"].max()) + 1
            every.append(x)
        rays = np.concatenate(every)
        return _turned(rays) if turned else rays
