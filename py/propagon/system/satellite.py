"""Single-satellite multi-beam downlink system simulation (TR 38.821 Sec. 6.1.1.3).

One satellite serves 19 beams (plus two or four wrap tiers of interfering
beams) with the beam layout, antenna pattern, EIRP density, terminals and
frequency reuse of the TR 38.821 calibration (Sec. 6.1.1.1, the geometry of
:mod:`propagon.ntn_calibration`). On top of it this module runs a slot-level
downlink simulation with the performance-evaluation assumptions of Table
6.1.1.1-7 and Sec. 6.1.1.3:

* users: 10 per beam, uniform in the beam's (UV-plane hexagonal) cell,
  attached to the strongest beam;
* channel: TR 38.811 rural large scale (LOS probability of Table 6.6.1-1 at
  the user's elevation, shadow fading and NLOS clutter loss of Tables
  6.6.2-x, gaseous absorption) and fast fading with the TR 38.811 K-factor
  (LOS, Ricean) or Rayleigh (NLOS) on independent sub-bands of the coherence
  bandwidth 1/(5 DS); handhelds combine two receive branches (Sec. 6.1.1.1),
  a VSAT dish keeps only the direct path in LOS;
* traffic: FTP model 3 (0.5 Mbyte files, Poisson arrivals) at a target
  resource utilization (RU, the share of the beam's PRB-slots in use);
* proportional-fair scheduling of one user per beam and slot, CQI delayed by
  the round trip, outer-loop link adaptation, HARQ with chase combining and
  ``harq_processes`` processes (default: enough to cover the round trip,
  i.e. RTT / T_slot as in the TR), MCS/TBS and BLER from the System link
  abstraction.

All beams of one satellite reach a user over the same propagation path, so
signal and intra-satellite interference share the small-scale fading and the
shadowing: fading changes only the signal-to-noise part of the SINR.

Interference is ``"load"`` (other beams interfere in the slots and on the
share of PRBs they use; wrap-tier beams are active with the measured RU) or
``"full"`` (every beam always transmits, as in the calibration).

Metrics: the served throughput of each user (bits delivered over the run),
the per-packet user perceived throughput (file size / delivery time), RU,
first-transmission BLER and the spectral efficiency of the used resources.
:func:`reference_38821_sls` returns Tables 6.1.1.3-1 (Huawei) and 6.1.1.3-2
(Nomor Research).
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..absorption import slant_path_loss_db
from ..ntn_calibration import BOLTZMANN_DBW, _uv_to_ground, aperture_gain, beam_colors, hex_grid
from ..ntn_calibration import tables as calibration_tables
from ..scenarios.tr38811 import elevation_index
from ..scenarios.tr38811 import tables as tr38811_tables
from .abstraction import MIESMAbstraction, _bicm_inverse, bicm_capacity
from .scheduler import OuterLoop

SPEED_OF_LIGHT = 299792458.0
DATA = Path(__file__).resolve().parents[1] / "data" / "ntn_38821_sls.json"

#: study cases of Table 6.1.1.3-1
STUDY_CASES = (1, 2, 6, 7, 9, 10, 14, 15)
#: reuse option of Table 6.1.1.1-5 -> (frequency reuse factor, beam colours of the layout)
REUSE = {1: (1, 1), 2: (3, 3), 3: (2, 4)}
#: receive branches combined by each terminal (TR 38.821 Sec. 6.1.1.1: handheld 2 Rx)
RX_BRANCHES = {"Handheld": 2, "VSAT": 1}
#: user speed: TR 38.821 Table 6.1.2-1 (3 km/h handheld, 0 km/h VSAT)
SPEED_KMH = {"Handheld": 3.0, "VSAT": 0.0}
#: HARQ round trip (slots) for which the outer-loop step of the configuration is meant
OLLA_REF_SLOTS = 8.0
#: subcarrier spacing: S band 15 kHz (Nomor R1-1913244 Table 3), Ka band 120 kHz (400 MHz NR carrier)
SCS_KHZ = {"S": 15.0, "Ka": 120.0}


@lru_cache(maxsize=1)
def sls_tables() -> dict:
    """TR 38.821 Tables 6.1.1.3-1/-2, Table 4.2-2 round trips and R1-1913244
    (``tools/extract_38821_sls.py``)."""
    return json.loads(DATA.read_text(encoding="utf-8"))


def reference_38821_sls(case: int, ru: int = 20, source: str = "huawei"):
    """5/50/95 % UE throughput (Mbit/s) of Table 6.1.1.3-1 (``source="huawei"``,
    ``ru`` 20 or 50) or 6.1.1.3-2 (``"nomor"``, case 14 at 20 %); None when
    the source has no value."""
    t = sls_tables()[source]["ue_throughput_mbps"].get(str(int(case)), {})
    v = t.get(str(int(ru)))
    return None if v is None else np.asarray(v, float)


@dataclass
class SatelliteConfig:
    """Settings of :class:`SatelliteSimulation`.

    ``case``: TR 38.821 study case (Table 6.1.1.1-9, 1-30); ``ue_per_beam``;
    ``resource_utilization``: target RU (0-1) of the FTP model 3 load;
    ``n_slots``: run length; ``interference``: ``"load"`` or ``"full"``;
    ``los``: ``"tr38811"`` (rural LOS probability) or ``"los"`` (every user
    LOS, clear sky as the calibration); ``shadowing``, ``fading``;
    ``harq_processes`` (None: RTT / T_slot, never limiting), ``harq_max_tx``,
    ``processing_slots`` (UE and gNB processing added to the round trip of
    HARQ feedback and CSI), ``rtt_ms`` (None: maximum of TR 38.821 Table
    4.2-2 for the transparent payload); ``target_bler``, ``olla_step_db``;
    ``pf_window`` (slots); ``file_bytes``; ``bandwidth_mhz`` (None: R1-1913244
    Table 2 per reuse factor), ``scs_khz``; ``ue_speed_kmh``,
    ``rx_branches`` (None: per terminal); ``calibration_runs`` (short runs
    that set the arrival rate for the target RU); ``max_subbands``."""
    case: int = 9
    ue_per_beam: int = 10
    resource_utilization: float = 0.2
    n_slots: int = 80_000
    interference: str = "load"
    los: str = "tr38811"
    shadowing: bool = True
    fading: bool = True
    harq_processes: int | None = None
    harq_max_tx: int = 4
    processing_slots: int = 4
    rtt_ms: float | None = None
    target_bler: float = 0.1
    olla_step_db: float = 0.5
    pf_window: float = 100.0
    file_bytes: float = 0.5e6
    bandwidth_mhz: float | None = None
    scs_khz: float | None = None
    ue_speed_kmh: float | None = None
    rx_branches: int | None = None
    calibration_runs: int = 3
    max_subbands: int = 16

    def __post_init__(self):
        if self.interference not in ("load", "full"):
            raise ValueError("interference must be 'load' or 'full'")
        if self.los not in ("tr38811", "los"):
            raise ValueError("los must be 'tr38811' or 'los'")
        if str(int(self.case)) not in calibration_tables()["cases"]:
            raise ValueError(f"unknown TR 38.821 study case {self.case}")

    # -- derived quantities ---------------------------------------------------
    @property
    def study(self) -> dict:
        return calibration_tables()["cases"][str(int(self.case))]

    @property
    def orbit(self) -> str:
        return self.study["orbit"]

    @property
    def band(self) -> str:
        return self.study["band"]

    @property
    def terminal(self) -> str:
        return self.study["terminal"]

    @property
    def frf(self) -> int:
        return REUSE[int(self.study["reuse_option"])][0]

    @property
    def colours(self) -> int:
        return REUSE[int(self.study["reuse_option"])][1]

    @property
    def bandwidth(self) -> float:
        """Bandwidth per beam in MHz."""
        if self.bandwidth_mhz is not None:
            return float(self.bandwidth_mhz)
        return float(sls_tables()["nomor"]["bandwidth_mhz_per_frf"][self.band][str(self.frf)][0])

    @property
    def scs(self) -> float:
        return float(self.scs_khz if self.scs_khz is not None else SCS_KHZ[self.band])

    @property
    def slot_s(self) -> float:
        return 1e-3 * 15.0 / self.scs

    @property
    def n_prb(self) -> int:
        from ..link.numerology import n_rb
        return n_rb(self.bandwidth, self.scs)

    @property
    def fc(self) -> float:
        return 2e9 if self.band == "S" else 20e9

    @property
    def rtt(self) -> float:
        """Round-trip propagation delay in seconds."""
        if self.rtt_ms is not None:
            return 1e-3 * float(self.rtt_ms)
        return 1e-3 * float(sls_tables()["max_rtt_ms_transparent"][self.orbit])

    @property
    def harq_rtt_slots(self) -> int:
        return int(math.ceil(self.rtt / self.slot_s - 1e-9)) + int(self.processing_slots)

    @property
    def oneway_slots(self) -> int:
        return int(math.ceil(0.5 * self.rtt / self.slot_s - 1e-9))

    @property
    def n_processes(self) -> int:
        return self.harq_rtt_slots if self.harq_processes is None else int(self.harq_processes)

    @property
    def n_rx(self) -> int:
        return int(self.rx_branches if self.rx_branches is not None else RX_BRANCHES.get(self.terminal, 1))

    @property
    def speed(self) -> float:
        v = self.ue_speed_kmh if self.ue_speed_kmh is not None else SPEED_KMH.get(self.terminal, 0.0)
        return float(v) / 3.6


@dataclass
class SatelliteResult:
    """Outcome of one :meth:`SatelliteSimulation.run`.

    ``served_mbps``: bits delivered to each user over the run divided by its
    duration; ``upt_mbps`` / ``delay_s`` per completed file;
    ``ue_upt_mbps``: mean per-file throughput of each user (NaN without a
    completed file); ``resource_utilization``: used PRB-slots over all
    PRB-slots of the 19 beams; ``se_used``: delivered bits per used PRB-slot
    and Hz (bit/s/Hz); ``geometry_sinr_db``: per user, every beam on."""
    config: SatelliteConfig
    rate: float
    duration_s: float
    resource_utilization: float
    served_mbps: np.ndarray
    upt_mbps: np.ndarray
    delay_s: np.ndarray
    ue_upt_mbps: np.ndarray
    geometry_sinr_db: np.ndarray
    los: np.ndarray
    first_bler: float
    residual_bler: float
    se_used: float
    files_offered: int
    files_completed: int
    prb_per_bit: float = float("nan")

    def percentiles(self, metric: str = "served_mbps", q=(5, 50, 95)) -> np.ndarray:
        v = np.asarray(getattr(self, metric), float)
        v = v[np.isfinite(v)]
        return np.percentile(v, q) if v.size else np.full(len(q), np.nan)

    def summary(self) -> dict:
        s = self.percentiles("served_mbps")
        u = self.percentiles("ue_upt_mbps")
        return dict(case=self.config.case, ru=round(self.resource_utilization, 4),
                    rate_files_s=self.rate, served_mbps=[round(float(x), 4) for x in s],
                    ue_upt_mbps=[round(float(x), 3) for x in u],
                    mean_delay_s=float(np.mean(self.delay_s)) if self.delay_s.size else None,
                    first_bler=round(self.first_bler, 4), residual_bler=round(self.residual_bler, 5),
                    se_used=round(self.se_used, 4), files_offered=self.files_offered,
                    files_completed=self.files_completed,
                    geometry_sinr_db=[round(float(x), 2) for x in
                                      np.percentile(self.geometry_sinr_db, (5, 50, 95))],
                    los_share=round(float(np.mean(self.los)), 4))


class _TB:
    __slots__ = ("u", "mcs", "nprb", "data", "bits", "tx", "acc", "ok", "last")

    def __init__(self, u, mcs, nprb, data, bits):
        self.u, self.mcs, self.nprb, self.data, self.bits = u, mcs, nprb, data, bits
        self.tx, self.acc, self.ok, self.last = 0, 0.0, False, 0


class SatelliteSimulation:
    """Slot-level downlink simulation of one TR 38.821 study case.

    ``abstraction``: a :class:`~propagon.system.abstraction.LinkAbstraction`
    (default :class:`MIESMAbstraction`). The drop (users, LOS states,
    shadowing, fading start) is fixed by ``seed``; :meth:`run` draws the
    traffic."""

    def __init__(self, config: SatelliteConfig | None = None, seed: int = 0, abstraction=None, **kw):
        self.cfg = replace(config, **kw) if config is not None else SatelliteConfig(**kw)
        self.seed = int(seed)
        self.ab = abstraction or MIESMAbstraction()
        rng = np.random.default_rng(self.seed)
        self._drop(rng)
        self._fading(rng)
        self._link_tables()

    # ------------------------------------------------------------------ drop
    def _drop(self, rng):
        cfg = self.cfg
        tb = calibration_tables()
        sat = tb["satellite"][cfg.study["set"]][cfg.orbit]
        dl = sat["DL"][cfg.band]
        term = tb["terminal"][cfg.terminal]
        scen = "A" if cfg.orbit == "GEO" else "C2/D2"
        abs_uv = tb["beams"][scen][cfg.band][cfg.study["set"]]
        centre = np.asarray(tb["beams"]["center_uv"][scen], float)
        alt = sat["altitude_km"] * 1e3
        fc = cfg.fc

        ij = hex_grid(2 + (2 if cfg.colours == 1 else 4))
        e1, e2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])
        bc = centre + abs_uv * (ij[:, :1] * e1 + ij[:, 1:] * e2)
        bdir = np.column_stack([bc, np.sqrt(np.clip(1 - np.sum(bc ** 2, 1), 0, None))])
        color = beam_colors(ij, cfg.colours)
        n_in = 19
        K = int(cfg.ue_per_beam)

        # users uniform in the hexagonal cell (circumradius ABS / sqrt 3) of each inner beam, as
        # propagon.ntn_calibration; a user whose strongest beam is a wrap-tier beam is drawn again
        rc = abs_uv / np.sqrt(3)
        home = np.repeat(np.arange(n_in), K)
        uv = np.zeros((home.size, 2))
        todo = np.arange(home.size)
        for _ in range(100):
            pts = np.zeros((0, 2))
            while len(pts) < todo.size:
                c = rng.uniform(-rc, rc, (4 * todo.size + 8, 2))
                ax, ay = np.abs(c[:, 0]), np.abs(c[:, 1])
                ok = (ax <= rc * np.sqrt(3) / 2) & (ay + ax / np.sqrt(3) <= rc)
                pts = np.vstack([pts, c[ok]])
            uv[todo] = bc[home[todo]] + pts[:todo.size]
            udir = np.column_stack([uv, np.sqrt(1 - np.sum(uv ** 2, 1))])
            g_sat = aperture_gain(udir @ bdir.T, dl["aperture_m"], fc, dl["max_gain_dbi"])
            serving = np.argmax(g_sat, axis=1)
            todo = np.flatnonzero(serving >= n_in)
            if not todo.size:
                break
        d, el = _uv_to_ground(uv[:, 0], uv[:, 1], alt)
        U = home.size

        fspl = 20 * np.log10(d) + 20 * np.log10(fc) - 147.55
        gas = np.asarray(slant_path_loss_db(fc / 1e9, np.maximum(el, 5.0)), float) * np.ones(U)
        t38811 = tr38811_tables()
        i_el = elevation_index(el)
        if cfg.los == "los":
            los = np.ones(U, bool)
        else:
            p = np.asarray(t38811["los_probability"]["suburban_rural"])[i_el]
            los = rng.uniform(size=U) < p
        sfc = t38811["sf_cl"]["suburban_rural"][cfg.band]
        sigma = np.where(los, np.asarray(sfc["sigma_sf_los"])[i_el], np.asarray(sfc["sigma_sf_nlos"])[i_el])
        sf = rng.standard_normal(U) * sigma if cfg.shadowing else np.zeros(U)
        cl = np.where(los, 0.0, np.asarray(sfc["cl_nlos"])[i_el])

        t_sys = term["antenna_temperature_k"] + 290.0 * (10 ** (term["noise_figure_db"] / 10) - 1)
        noise_dbw_mhz = BOLTZMANN_DBW + 10 * np.log10(t_sys) + 60.0
        gs = g_sat[np.arange(U), serving]
        # per receive branch, every loss common to all beams of the satellite
        self.snr0 = 10 ** ((dl["eirp_dbw_mhz"] - dl["max_gain_dbi"] + gs - fspl - gas - cl - sf
                            + term["rx_gain_dbi"] - noise_dbw_mhz) / 10)
        same = (color[None, :] == color[serving][:, None])
        same[np.arange(U), serving] = False
        self.crel = np.where(same, 10 ** ((g_sat - gs[:, None]) / 10), 0.0)
        self.coupling_loss = fspl + gas + cl + sf - gs - term["rx_gain_dbi"]
        self.serving, self.home, self.elevation, self.los = serving, home, el, los
        self._geo = dict(dl=dl, term=term, alt=alt, bdir=bdir, noise=noise_dbw_mhz, abs_uv=abs_uv)
        self.n_beams, self.n_inner, self.U = len(ij), n_in, U
        self.beam_color, self.beam_uv, self.ue_uv = color, bc, uv
        # members of each inner beam, padded with -1
        counts = np.bincount(serving, minlength=n_in)
        kmax = int(counts.max())
        mem = -np.ones((n_in, kmax), int)
        for b in range(n_in):
            m = np.flatnonzero(serving == b)
            mem[b, :m.size] = m
        self.members = mem

    # ------------------------------------------------------------ fast fading
    def _fading(self, rng):
        cfg = self.cfg
        U, R = self.U, cfg.n_rx
        ff = tr38811_tables()["fast_fading"]["rural"]
        i_el = elevation_index(self.elevation)
        ds_nlos = 10 ** float(np.median(np.asarray(ff["NLOS"][cfg.band]["mu_DS"])[i_el]))
        bc_hz = 1.0 / (5.0 * ds_nlos)
        self.n_sb = int(np.clip(round(cfg.bandwidth * 1e6 / bc_hz), 1, cfg.max_subbands)) if cfg.fading else 1
        k_db = np.asarray(ff["LOS"][cfg.band]["mu_K"], float)[i_el]
        k = np.where(self.los, 10 ** (k_db / 10), 0.0)
        if cfg.terminal == "VSAT":
            k = np.where(self.los, np.inf, 0.0)          # the dish keeps the direct path only
        if not cfg.fading:
            k = np.full(U, np.inf)
        with np.errstate(invalid="ignore", divide="ignore"):
            a_los = np.where(np.isinf(k), 1.0, np.sqrt(k / (k + 1)))
            a_sc = np.where(np.isinf(k), 0.0, np.sqrt(1 / (k + 1)))
        self._a_sc = a_sc[:, None, None]
        self._h_los = (a_los[:, None, None] * np.exp(1j * rng.uniform(-np.pi, np.pi, (U, R, 1)))
                       * np.ones((1, 1, self.n_sb)))
        self._h_sc = (rng.standard_normal((U, R, self.n_sb)) + 1j * rng.standard_normal((U, R, self.n_sb))) \
            * np.sqrt(0.5) * self._a_sc
        fd = cfg.speed * cfg.fc / SPEED_OF_LIGHT
        x = 2 * np.pi * fd * cfg.slot_s
        # J0 by its series (small argument per slot)
        self._rho = float(sum((-1) ** m * (x / 2) ** (2 * m) / math.factorial(m) ** 2 for m in range(12)))
        self.dynamic = bool(cfg.fading and fd > 0 and np.any(a_sc > 0))
        self.gain = self._channel_gain()

    def _channel_gain(self):
        h = self._h_los + self._h_sc
        return np.sum(np.abs(h) ** 2, axis=1)                    # (U, n_sb): MRC over the branches

    def _step_fading(self, rng):
        U, R, S = self._h_sc.shape
        w = (rng.standard_normal((U, R, S)) + 1j * rng.standard_normal((U, R, S))) * math.sqrt(0.5)
        self._h_sc = self._rho * self._h_sc + math.sqrt(max(1 - self._rho ** 2, 0.0)) * self._a_sc * w
        self.gain = self._channel_gain()

    # ----------------------------------------------------------- link tables
    def _link_tables(self):
        cfg, ab = self.cfg, self.ab
        n = cfg.n_prb
        self.thr = np.asarray(ab.thresholds_db(n, cfg.target_bler), float)
        # highest MCS whose threshold lies below x = searchsorted on the suffix minimum (the
        # thresholds of a table need not increase at every modulation change)
        self._thr_mono = np.minimum.accumulate(self.thr[::-1])[::-1]
        self.tbs_full = np.asarray(ab.tbs_list(n), float)
        self.qm = np.array([m.qm for m in ab.mcs])
        self.n_mcs = len(self.qm)
        self.floor_db = float(self.thr[0] - 10 * math.log10(max(cfg.harq_max_tx, 1)) - 1.0)
        self._grid0, self._grid_step = -30.0, 0.05
        grid = np.arange(self._grid0, 50.0 + 1e-9, self._grid_step)
        n_re = ab.n_re(n)
        self._bler_tab = np.array([np.asarray(ab.bler(10 ** (grid / 10), m, int(self.tbs_full[m]), n_re), float)
                                   for m in range(self.n_mcs)])
        self._tbs_rows = {}

    def _tbs_row(self, mcs):
        row = self._tbs_rows.get(mcs)
        if row is None:
            row = np.array([self.ab.tbs(mcs, k) for k in range(1, self.cfg.n_prb + 1)], float)
            self._tbs_rows[mcs] = row
        return row

    def _bler_full(self, mcs, sinr_lin):
        x = 10 * math.log10(max(sinr_lin, 1e-30))
        i = int(round((x - self._grid0) / self._grid_step))
        i = min(max(i, 0), self._bler_tab.shape[1] - 1)
        return float(self._bler_tab[mcs, i])

    def _eff_sinr(self, sinr, qm):
        """MIESM over the sub-bands (linear in, linear out)."""
        if sinr.shape[-1] == 1:
            return sinr[..., 0]
        c = bicm_capacity(sinr, qm).mean(-1)
        return 10 ** (_bicm_inverse(c, qm) / 10)

    def sinr(self, activity=None):
        """Per-user, per-sub-band SINR (linear) for the beam activity
        ``activity`` (share of PRBs each beam uses; default every beam on)."""
        a = np.ones(self.n_beams) if activity is None else np.asarray(activity, float)
        irel = self.crel @ a
        return 1.0 / (irel[:, None] + 1.0 / (self.snr0[:, None] * self.gain))

    def sinr_map(self, n: int = 61, noise: bool = True, aspect: float = 1.0) -> dict:
        """Geometry SINR in dB (every beam on, LOS, no shadowing or fading, the
        mean gain of the receive branches) on a grid of UV directions over the
        19 beams (``n`` rows, ``round(n * aspect)`` columns, the u span
        ``aspect`` times the v span); positions as ground offsets ``d u`` and
        ``d v`` from the satellite's sub-point direction (km), with the serving
        beam of every point (-1 outside the 19 beams), the beam centres and
        colours."""
        cfg, g = self.cfg, self._geo
        bc = self.beam_uv[:self.n_inner]
        span = np.max(np.abs(bc - bc.mean(0))) + g["abs_uv"]
        uu = np.linspace(bc[:, 0].mean() - span * aspect, bc[:, 0].mean() + span * aspect,
                         max(2, int(round(n * aspect))))
        vv = np.linspace(bc[:, 1].mean() - span, bc[:, 1].mean() + span, int(n))
        U, V = np.meshgrid(uu, vv)
        u, v = U.ravel(), V.ravel()
        d, el = _uv_to_ground(u, v, g["alt"])
        udir = np.column_stack([u, v, np.sqrt(1 - u ** 2 - v ** 2)])
        gs = aperture_gain(udir @ g["bdir"].T, g["dl"]["aperture_m"], cfg.fc, g["dl"]["max_gain_dbi"])
        srv = np.argmax(gs, axis=1)
        same = self.beam_color[None, :] == self.beam_color[srv][:, None]
        lin = 10 ** (gs / 10)
        s = lin[np.arange(u.size), srv]
        i = np.sum(np.where(same, lin, 0.0), axis=1) - s
        out = 1.0 / np.maximum(i / s, 1e-30)
        if noise:
            fspl = 20 * np.log10(d) + 20 * np.log10(cfg.fc) - 147.55
            gas = np.asarray(slant_path_loss_db(cfg.fc / 1e9, np.maximum(el, 5.0)), float)
            snr = 10 ** ((g["dl"]["eirp_dbw_mhz"] - g["dl"]["max_gain_dbi"] + 10 * np.log10(s) - fspl - gas
                          + g["term"]["rx_gain_dbi"] - g["noise"]) / 10) * cfg.n_rx
            out = 1.0 / (i / s + 1.0 / snr)
        z = 10 * np.log10(out).reshape(V.shape)
        beam = np.where(srv < self.n_inner, srv, -1).reshape(V.shape)
        z = np.where(beam >= 0, z, np.nan)
        dk, _ = _uv_to_ground(bc[:, 0], bc[:, 1], g["alt"])
        return dict(x_km=(uu * np.median(d) / 1e3), y_km=(vv * np.median(d) / 1e3), sinr_db=z, beam=beam,
                    beam_km=np.column_stack([bc[:, 0] * dk, bc[:, 1] * dk]) / 1e3,
                    beam_color=self.beam_color[:self.n_inner].copy())

    def geometry_sinr_db(self):
        """Long-term SINR of each user with every beam on (mean channel gain
        of the receive branches)."""
        irel = self.crel.sum(1)
        return 10 * np.log10(1.0 / (irel + 1.0 / (self.snr0 * self.cfg.n_rx)))

    # ------------------------------------------------------------- traffic
    def initial_rate(self) -> float:
        """Arrival rate (files/s per user) from the geometry: RU x harmonic
        mean of the users' full-band rates at 10 % BLER, per beam."""
        cfg = self.cfg
        x = self.geometry_sinr_db()
        m = np.clip(np.searchsorted(self._thr_mono, x, side="right") - 1, 0, self.n_mcs - 1)
        r = np.maximum(self.tbs_full[m] * 0.9 / cfg.slot_s, 1.0)
        caps = []
        for b in range(self.n_inner):
            mem = self.members[b][self.members[b] >= 0]
            caps.append(mem.size / np.sum(1.0 / r[mem]))
        cap = float(np.mean(caps))
        k = self.U / self.n_inner
        return cfg.resource_utilization * cap / (k * cfg.file_bytes * 8.0)

    def calibrate(self, seed: int | None = None) -> float:
        """Arrival rate that gives the target RU. Each of ``calibration_runs``
        short runs (a quarter of ``n_slots``, at least 4000 slots) measures
        the PRB-slots ``c`` spent per delivered bit at its load (less noisy
        than the RU of a short run). RU = rate x c x const, and c grows with
        the load when the interference does, so from the second run on c is
        modelled as c ~ rate^e with e from the last two runs."""
        cfg = self.cfg
        target = float(cfg.resource_utilization)
        lam = self.initial_rate()
        n = max(cfg.n_slots // 4, 4000)
        rng = np.random.default_rng((self.seed, 7, 0 if seed is None else int(seed)))
        k = target * self.n_inner * cfg.n_prb / (self.U * cfg.file_bytes * 8.0 * cfg.slot_s)   # = rate x c
        pts = []
        for _ in range(int(cfg.calibration_runs)):
            c = self._simulate(lam, n, rng).prb_per_bit
            if not np.isfinite(c) or c <= 0:
                lam *= 4.0
                continue
            pts.append((lam, c))
            e = 0.0
            if len(pts) >= 2 and abs(math.log(pts[-1][0] / pts[-2][0])) > 1e-3:
                e = float(np.clip(math.log(pts[-1][1] / pts[-2][1]) / math.log(pts[-1][0] / pts[-2][0]),
                                  0.0, 2.0))
            # solve rate x c(rate) = k with c(rate) = c_last (rate / rate_last)^e
            lam = (k * lam ** e / c) ** (1.0 / (1.0 + e))
        return float(lam)

    def run(self, rate: float | None = None, n_slots: int | None = None, seed: int | None = None):
        """Simulate ``n_slots`` (default ``config.n_slots``) with FTP model 3
        arrivals of ``rate`` files/s per user (default: :meth:`calibrate` for
        the target RU). Returns a :class:`SatelliteResult`."""
        if rate is None:
            rate = self.calibrate(seed)
        rng = np.random.default_rng((self.seed, 11, 0 if seed is None else int(seed)))
        return self._simulate(float(rate), int(n_slots or self.cfg.n_slots), rng)

    # ---------------------------------------------------------- simulation
    def _simulate(self, lam: float, n_slots: int, rng) -> SatelliteResult:
        cfg = self.cfg
        U, B, nin = self.U, self.n_beams, self.n_inner
        S = cfg.file_bytes * 8.0
        slot = cfg.slot_s
        T = n_slots * slot
        n_prb = cfg.n_prb
        n_arr = rng.poisson(lam * T, U).astype(np.intp)
        ue_of = np.repeat(np.arange(U), n_arr)
        t_arr = rng.uniform(0.0, T, ue_of.size)
        order = np.argsort(t_arr, kind="stable")
        arr_slot = np.floor(t_arr[order] / slot).astype(np.intp)
        arr_ue = ue_of[order]
        arr_t = t_arr[order]
        pk_times = [[] for _ in range(U)]
        for u, t in zip(arr_ue.tolist(), arr_t.tolist()):
            pk_times[u].append(t)

        queue = np.zeros(U)
        acked = np.zeros(U)
        n_arrived = np.zeros(U, np.intp)
        pk_next = np.zeros(U, np.intp)
        inflight = np.zeros(U, np.intp)
        nretx = np.zeros(U, np.intp)
        ready = [deque() for _ in range(U)]
        pending = {}
        olla = np.zeros(U)
        # the outer loop sees its decisions one round trip later: with D slots of TBs in flight a
        # terrestrial step (tuned for ~8 slots) swings the offset by step x D, so it scales by 8 / D
        D = cfg.harq_rtt_slots                    # CSI age = HARQ feedback age
        loop = OuterLoop(cfg.target_bler, cfg.olla_step_db * min(1.0, OLLA_REF_SLOTS / D))
        ravg = np.ones(U)
        served = np.zeros(U)
        alpha = 1.0 / float(cfg.pf_window)
        n_proc = cfg.n_processes
        d_one = cfg.oneway_slots
        delays, upt_ue = [], []
        first_tx = first_nack = residual = finals = 0
        used_prb = 0.0
        delivered = 0.0

        activity = np.zeros(B)
        outer = np.arange(nin, B)
        p_outer = float(cfg.resource_utilization) if cfg.interference == "load" else 1.0
        full = cfg.interference == "full"
        track = self.dynamic or not full
        inner_mean = np.full(nin, p_outer)
        a0 = np.full(B, p_outer)
        est0 = 10 * np.log10(np.maximum(self._eff_sinr(self.sinr(a0), 4), 1e-30))
        if track:
            ring = np.tile(est0.astype(np.float32), (D + 1, 1))
        members = self.members
        valid = members >= 0
        msafe = np.where(valid, members, 0)
        rows = np.arange(nin)
        thr, tbs_full, qm = self._thr_mono, self.tbs_full, self.qm
        floor_db = self.floor_db
        ai, n_tot = 0, arr_slot.size
        ru_alpha = 1.0 / 2000.0

        for t in range(n_slots):
            # ---- arrivals
            while ai < n_tot and arr_slot[ai] <= t:
                u = arr_ue[ai]
                queue[u] += S
                n_arrived[u] += 1
                ai += 1
            # ---- HARQ feedback due now
            due = pending.pop(t, None)
            if due:
                for tb in due:
                    u = tb.u
                    if tb.tx == 1:
                        first_tx += 1
                        if not tb.ok:
                            first_nack += 1
                        olla[u] = loop.update(olla[u], tb.ok)
                    if tb.ok:
                        finals += 1
                        inflight[u] -= 1
                        acked[u] += tb.data
                        delivered += tb.data
                        while pk_next[u] < n_arrived[u] and acked[u] >= (pk_next[u] + 1) * S - 1e-6:
                            dl = (tb.last + d_one + 1) * slot - pk_times[u][pk_next[u]]
                            delays.append(dl)
                            upt_ue.append(u)
                            pk_next[u] += 1
                    elif tb.tx < cfg.harq_max_tx:
                        ready[u].append(tb)
                        nretx[u] += 1
                    else:
                        finals += 1
                        residual += 1
                        inflight[u] -= 1
                        queue[u] += tb.data        # back to the RLC queue
            # ---- channel
            if self.dynamic:
                self._step_fading(rng)
            # ---- CSI (delayed) and scheduling
            est = ring[(t - D) % (D + 1)] if (track and t >= D) else est0
            eff = est + olla
            has_retx = nretx > 0
            newok = (queue > 0) & (inflight < n_proc) & (est >= floor_db)
            elig = has_retx | newok
            if not elig.any() and not full:
                if track:
                    activity[:nin] = 0.0
                    activity[nin:] = rng.uniform(size=B - nin) < p_outer
                    s_all = self.sinr(activity)
                    ring[t % (D + 1)] = 10 * np.log10(np.maximum(self._eff_sinr(s_all, 4), 1e-30))
                ravg *= (1.0 - alpha)
                inner_mean *= (1.0 - ru_alpha)
                p_outer = float(inner_mean.mean())
                continue
            mcs_est = np.clip(np.searchsorted(thr, eff, side="right") - 1, 0, self.n_mcs - 1)
            metric = np.where(elig, tbs_full[mcs_est] / np.maximum(ravg, 1e-9), -np.inf)
            metric = np.where(has_retx, metric + 1e300, metric)
            mb = np.where(valid, metric[msafe], -np.inf)
            jb = np.argmax(mb, axis=1)
            best = mb[rows, jb]
            busy = np.flatnonzero(best > -np.inf)
            txs = []
            activity[:nin] = 0.0
            for b in busy.tolist():
                u = int(members[b, jb[b]])
                if nretx[u] > 0:
                    tb = ready[u].popleft()
                    nretx[u] -= 1
                else:
                    m = int(mcs_est[u])
                    bits = float(tbs_full[m])
                    nprb = n_prb
                    q = queue[u]
                    if q < bits:
                        row = self._tbs_row(m)
                        k = int(np.searchsorted(row, q, side="left"))
                        nprb = min(k + 1, n_prb)
                        bits = float(row[nprb - 1])
                    data = min(bits, q)
                    queue[u] -= data
                    inflight[u] += 1
                    tb = _TB(u, m, nprb, data, bits)
                tb.tx += 1
                activity[b] = tb.nprb / n_prb
                served[u] += tb.data if tb.tx == 1 else 0.0
                txs.append(tb)
            if full:
                activity[:] = 1.0
            else:
                activity[nin:] = rng.uniform(size=B - nin) < p_outer
            # ---- SINR of every user (CSI) and decoding of the scheduled ones
            irel = self.crel @ activity
            if track:
                s_all = 1.0 / (irel[:, None] + 1.0 / (self.snr0[:, None] * self.gain))
                ring[t % (D + 1)] = 10 * np.log10(np.maximum(self._eff_sinr(s_all, 4), 1e-30))
            for tb in txs:
                u = tb.u
                s_u = 1.0 / (irel[u] + 1.0 / (self.snr0[u] * self.gain[u]))
                tb.acc += float(self._eff_sinr(s_u[None, :], int(qm[tb.mcs]))[0])
                if tb.nprb == n_prb:
                    p = self._bler_full(tb.mcs, tb.acc)
                else:
                    p = float(self.ab.bler(tb.acc, tb.mcs, int(tb.bits), self.ab.n_re(tb.nprb)))
                tb.ok = bool(rng.uniform() >= p)
                tb.last = t
                pending.setdefault(t + D, []).append(tb)
                used_prb += tb.nprb
            ravg = (1.0 - alpha) * ravg + alpha * served
            served[:] = 0.0
            inner_mean = (1.0 - ru_alpha) * inner_mean + ru_alpha * activity[:nin]
            if not full:
                p_outer = float(inner_mean.mean())

        delays = np.asarray(delays, float)
        upt = S / np.maximum(delays, 1e-9) / 1e6
        ue_upt = np.full(U, np.nan)
        if delays.size:
            uu = np.asarray(upt_ue, np.intp)
            sums = np.bincount(uu, weights=upt, minlength=U)
            cnt = np.bincount(uu, minlength=U)
            ue_upt = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)
        prb_hz_s = 12.0 * cfg.scs * 1e3 * slot
        return SatelliteResult(
            config=cfg, rate=float(lam), duration_s=T,
            resource_utilization=float(used_prb / (nin * n_prb * n_slots)),
            served_mbps=acked / T / 1e6, upt_mbps=upt, delay_s=delays, ue_upt_mbps=ue_upt,
            geometry_sinr_db=self.geometry_sinr_db(), los=self.los.copy(),
            first_bler=first_nack / max(first_tx, 1), residual_bler=residual / max(finals, 1),
            se_used=float(delivered / max(used_prb * prb_hz_s, 1e-30)),
            files_offered=int(n_tot), files_completed=int(delays.size),
            prb_per_bit=float(used_prb / delivered) if delivered > 0 else float("nan"))


def compare_38821_sls(result: SatelliteResult, source: str = "huawei") -> dict | None:
    """Propagon's served-throughput percentiles next to Table 6.1.1.3-1
    (``source="huawei"``; RU rounded to 20 or 50 %) or 6.1.1.3-2
    (``"nomor"``): values, ratios and the target RU of the reference."""
    ru = 20 if result.config.resource_utilization < 0.35 else 50
    ref = reference_38821_sls(result.config.case, ru, source)
    if ref is None:
        return None
    p = result.percentiles("served_mbps")
    return dict(case=result.config.case, ru_target=ru, source=source,
                reference=[float(x) for x in ref], propagon=[round(float(x), 4) for x in p],
                ratio=[round(float(a / b), 3) if b > 0 else None for a, b in zip(p, ref)])
