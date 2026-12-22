"""Sensing in the indoor factory test environment (Report ITU-R M.2577-0
clause 7.1.8, Table 5 g).

The 18 base stations under the ceiling of the 300 x 150 x 10 m hall look
straight down, send a sensing signal and receive its echoes at the same time
(TRxP monostatic). The receiver is that of the drone study in
:mod:`propagon.system.sensing` (range-Doppler maps per receive chain, removal
of everything that does not move, angles by a Bartlett search, fusion of the
stations that see the same object); the echoes come from the target channel
of TR 38.901 clause 7.9 with the clutter statistics of the hall."""
from __future__ import annotations

import math

import numpy as np

from ..system import sensing as _s

__all__ = ["FactorySensing"]


class _DownPanel(_s._Panel):
    """(4, 8, 2) half-wavelength ceiling panel with 64 receive chains; the
    signal leaves from one element with the full power."""

    def __init__(self, cfg, element_gain_dbi):
        from ..system.fading import PortPattern
        from ..system.imt2020 import ELEMENTS, bs_array_imt2020
        lam = _s.C / cfg.fc
        case = dict(name="factory", fc=cfg.fc, bs=(4, 8, 2), spacing=(0.5, 0.5), txru=(4, 8), tilt=90.0,
                    element="ceiling", beams=None)
        arr, _, _ = bs_array_imt2020(case)
        one, _, _ = bs_array_imt2020(dict(case, bs=(1, 1, 2), txru=(1, 1)))
        self.txru, self.tx = PortPattern(arr, lam, res_deg=1.0), PortPattern(one, lam, res_deg=1.0)
        self.scale = 10 ** ((element_gain_dbi - ELEMENTS[case["element"]]["gmax"]) / 20)
        self.tx_kind = "element"
        self.rx_shape, self.n_rx = (4, 8, 2), 64
        V, H, P = self.rx_shape
        m, n, k = np.meshgrid(np.arange(V), np.arange(H), np.arange(P), indexing="ij")
        self.rx_order = (k * H + n) * V + m

    def tx_field(self, dirs, R):
        return self.scale * super().tx_field(dirs, R)

    def rx_field(self, dirs, R):
        return self.scale * super().rx_field(dirs, R)


class _DownReceiver(_s._Receiver):
    EL_MIN = -90.0
    EL_KEEP = -90.0


class FactorySensing:
    """Drops of the factory sensing evaluation. ``q``: the test configuration
    (:func:`propagon.imt2030.configuration`); ``target``: a kind of
    :class:`propagon.isac.SensingTarget` that stands on the floor (``"agv"``,
    ``"human"``, ``"vehicle"``); ``targets``: per drop, at least 10 m apart;
    ``speed_ms``: uniform speed range, random heading; ``cpi_ms``: length of
    one measurement; ``min_trps``: stations that must see an object."""

    def __init__(self, q: dict, target: str = "agv", targets: int = 5, speed_ms=(1.0, 3.0), cpi_ms: float = 100.0,
                 bandwidth_hz: float = 100e6, min_trps: int = 2, seed: int = 0, **kw):
        if speed_ms[0] < 0 or speed_ms[1] < speed_ms[0]:
            raise ValueError("speed_ms must be an increasing pair")
        n_prb = int(round(273 * bandwidth_hz / 100e6))
        self.target, self.targets, self.speed, self.seed = target, int(targets), speed_ms, int(seed)
        args = dict(cluster_m=3.0, merge_m=3.0, ghost_m=60.0, coverage_margin_m=0.5)
        args.update(kw)
        self.cfg = _s.SensingConfig(
            fc=q["fc"], bandwidth=bandwidth_hz, n_prb=n_prb, noise_figure_db=q["bs_nf"], cpi_ms=cpi_ms,
            power_dbm=q["power_dbm"]["20"] + 10 * math.log10(bandwidth_hz / 20e6), trp_selection="all", alias="mainlobe",
            h_bs=q["h_bs"], isd=q["isd"], height_range=(0.0, 2.0), v_max_kmh=3.6 * speed_ms[1],
            max_range_m=80.0, min_trps=min_trps, gate_m=5.0, **args)
        x, y = np.meshgrid((np.arange(6) + 0.5) * q["isd"], (np.arange(3) + 0.5) * q["isd"])
        self.trps = np.column_stack([x.ravel(), y.ravel(), np.full(18, float(q["h_bs"]))])
        self.size = (6 * q["isd"], 3 * q["isd"])
        self.panel = _DownPanel(self.cfg, q["bs_element_gain_dbi"])
        from ..geometry import rotation_matrix
        self.R = rotation_matrix(0.0, 90.0, 0.0)
        hall = _s._Coverage([np.array([(0, 0), (self.size[0], 0), self.size, (0, self.size[1])])], self.cfg.height_range,
                            self.cfg.coverage_margin_m)
        self.rx = [_DownReceiver(self.cfg, self.panel, self.R, p, len(self.trps), hall) for p in self.trps]

    def _place(self, rng, n):
        from ..isac import SensingTarget
        xy = np.zeros((0, 2))
        while len(xy) < n:
            p = rng.uniform((0, 0), self.size)
            if not len(xy) or np.min(np.hypot(*(xy - p).T)) >= 10.0:
                xy = np.vstack([xy, p])
        out = []
        for p in xy:
            v, a = rng.uniform(*self.speed), rng.uniform(-math.pi, math.pi)
            out.append(SensingTarget(np.r_[p, 0.0], self.target, velocity=(v * math.cos(a), v * math.sin(a), 0.0),
                                     orientation=(math.degrees(a), 0.0, 0.0)))
        return out

    def drop(self, k: int, n: int | None = None) -> _s.DropResult:
        """One drop with ``n`` targets (default :attr:`targets`)."""
        from ..isac import ISACSimulation, SensingNode
        from ..system.budget import resolve_scenario
        cfg = self.cfg
        rng = np.random.default_rng([self.seed, int(k)])
        targets = self._place(rng, self.targets if n is None else int(n))
        sim = ISACSimulation(resolve_scenario("InF-SH-300x150"), fc=cfg.fc, seed=int(rng.integers(1 << 31)),
                             coupling=cfg.coupling)
        scale = math.sqrt(cfg.p_re_mw / cfg.noise_re_mw)
        dets = []
        for i, pos in enumerate(self.trps):
            m = _s._RDMap(cfg, self.panel.n_rx, np.random.default_rng([self.seed, int(k), i]))
            Z = m.noise()
            if targets:
                ch = sim.run(SensingNode(pos, "trp"), None, targets, background=False)
                dep, arr = ch.info["dep"], ch.info["arr"]
                R = np.broadcast_to(self.R, (len(dep), 3, 3))
                e = np.einsum("abp,pb->pa", ch.coeff[0], self.panel.tx_field(dep, R))
                Z = m.add_paths(Z, np.einsum("pna,pa->pn", self.panel.rx_field(arr, R), e) * scale, ch.delays, ch.doppler)
            peaks, T, _ = self.rx[i].detect(Z)
            pts = self.rx[i].estimate(Z, T, peaks[:cfg.max_peaks])
            for d in pts:
                d.trp = i
            dets += _s.multipath_gate(_s.cluster_points(pts, cfg.cluster_m), cfg.ghost_db, cfg.ghost_m, cfg.ghost_deg)
        objects = _s.fuse(dets, self.trps, cfg)
        truth = [t.position + np.r_[0.0, 0.0, 0.5 * _height(t)] for t in targets]
        pairs = _s.associate(objects, [_At(p) for p in truth], cfg.gate_m)
        h, v, kinds = [], [], []
        for i, j in pairs:
            o, t = objects[i], targets[j]
            h.append(float(np.hypot(*(o.position - truth[j])[:2])))
            # the floor is flat: only the horizontal velocity is unknown
            v.append(float(np.linalg.norm(np.asarray(o.velocity)[:2] - np.asarray(t.velocity)[:2])))
            kinds.append("horizontal")
        res = _s.DropResult(len(targets), len(objects), len(targets) - len(pairs), len(objects) - len(pairs), np.array(h),
                            np.zeros(len(h)), np.array(v), kinds)
        res.objects, res.targets, res.detections = objects, targets, dets
        return res


class _At:
    def __init__(self, position):
        self.position = position


def _height(t) -> float:
    from ..isac import TARGET_KINDS
    return float((t.size or TARGET_KINDS[t.kind][3])[2])
