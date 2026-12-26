"""Mobility (Propagon System 2.0, module 1): handover, radio-link failure,
ping-pong and time-of-stay statistics along user trajectories.

Users move along trajectories (:class:`Hotspot` bounce model, wrap-around
:class:`WrapAround` straight lines, or a fixed :class:`Path`) through a
:class:`~propagon.system.Network`. Along every trajectory Propagon builds the
received signal of each cell every 10 ms: large-scale coupling from a
propagation model (:class:`HetNet36814`, the TR 36.814 model 1 used by the
TR 36.839 mobility study, with spatially consistent shadowing maps), and
frequency-selective fast fading for the strongest cells (tapped delay lines,
for example the TS 36.104 ETU profile, with Jakes Doppler spectra, one
process per tap and receive antenna). From these the UE takes

* RSRP samples over the central 6 resource blocks (every 40 ms by default),
  averaged over the 200 ms L1 measurement period, with the RSRP measurement
  error of TS 36.133, then the layer-3 filter of TS 36.331 / TS 38.331
  clause 5.5.3.2 (F_n = (1 - a) F_(n-1) + a M_n, a = 1 / 2^(k/4));
* event A3 (TS 38.331 clause 5.5.4.4: Mn + Ofn + Ocn - Hys > Mp + Ofp + Ocp +
  Off) with time-to-trigger on the layer-3 results, or event A5;
* radio link monitoring on the wideband SINR (2-branch MRC over the whole
  band, 10 ms samples linearly averaged over 200 ms for Qout and 100 ms for
  Qin), N310 / N311 / T310 (TS 38.331 clauses 5.3.10.1-5.3.10.3);

and the handover runs through the three states of TR 36.839 clause
5.2.1.1: state 1 until the A3 entering condition, state 2 until the
handover command (time-to-trigger, then the 50 ms preparation), state 3
during the 40 ms execution. Handover failures follow TR 36.839 Definition
3 (T310 running when the command arrives, a radio link failure in state 2,
or a target-cell SINR below Qout at the end of the execution), ping-pongs
Definition 5 (A -> B -> A with a time of stay in B below the minimum time of
stay, MTS = 1 s) and short times of stay Definition 9.

:func:`calibrate_36839` rebuilds the TR 36.839 HetNet mobility calibration
(hotspot: 5 parameter sets x 4 speeds; large area: HetNet and macro only)
and compares the handover-failure, ping-pong, radio-link-failure and short
time-of-stay results with the 3GPP company average and range
(:func:`reference_36839`, from TR 36.839 V11.1.0 and the RAN2 calibration
workbooks R2-116122 and R2-121706).

NR networks: :class:`NetworkPropagation` takes the large scale of any
:class:`~propagon.system.Network` (TR 38.901 path loss, spatially consistent
LOS state and shadow fading) and :class:`Beams` adds SSB beam sweeping: the
cell quality of TS 38.331 clause 5.5.3.3 from the L1-filtered beams, L1-RSRP
beam reports and serving-beam switching, and beam failure detection and
recovery (TS 38.213 clause 6, TS 38.321 clause 5.17) with radio link failure
after a random access problem (TS 38.331 clause 5.3.10.3).

All channel draws of one user slot are shared by every handover
configuration that runs on it (common random numbers), so parameter sets are
compared on identical channels.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from importlib import resources

import numpy as np

from ..layout import hex_sites, wraparound_offsets
from ..random_fields import GaussianField
from .budget import thermal_noise_dbm
from .network import Cell, DropRule, Network, require_one_carrier

DT = 0.01                     # simulation step: one LTE / NR radio frame, the RLM sample period
SPEED_OF_LIGHT = 299_792_458.0
LAYERS_36839 = ("macro", "pico")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass
class Handover:
    """Handover measurement, triggering and execution parameters.

    ``a3_offset_db`` (Off), ``hysteresis_db`` (Hys) and ``ttt`` (time to
    trigger, s) define event A3; ``event="A5"`` uses ``a5_thresholds``
    (Thresh1 for the serving cell, Thresh2 for the neighbour, dBm) instead.
    ``filter_k`` is the layer-3 filterCoefficient k. The UE takes an RSRP
    sample every ``rsrp_period`` and averages the samples linearly over the
    sliding L1 measurement period ``l1_window`` (TR 36.839 Table 5.2.4.1:
    T_Measurement_Period,Intra = 200 ms, the "L1 to L3 period" of Table
    5.3.2.1); the layer-3 filter takes this L1 output every ``l3_period``
    (default: every 40 ms sample) with its weight scaled so that the filter
    keeps the time characteristics it has at a 200 ms input period, as TS
    36.331 / 38.331 clause 5.5.3.2 requires and TR 36.839 clause 5.2.4 notes
    ("scaling the K value when the sample period is less than 200ms");
    ``l3_period=0.2`` filters once per measurement period instead.
    ``meas_error_db`` is the standard deviation of the RSRP error at the
    layer-3 input (TR 36.839 Table 5.2.4.1: 2 dB / (sqrt(2) erfinv(0.9)) =
    1.216 dB, independent per cell), added to the samples with sqrt(n) that
    standard deviation so that the L1 average of n samples meets it;
    ``error_per_sample=True`` gives every sample the 1.216 dB instead (the L1
    averaging then reduces it).
    ``cio_db`` maps a cell layer to its cell individual offset (Ocn / Ocp,
    range extension). ``preparation`` and ``execution`` are the handover
    preparation delay and execution time (s)."""

    a3_offset_db: float = 3.0
    hysteresis_db: float = 0.0
    ttt: float = 0.48
    filter_k: int = 4
    l3_period: float = 0.04
    l1_window: float = 0.2
    rsrp_period: float = 0.04
    meas_error_db: float = 1.216
    preparation: float = 0.05
    execution: float = 0.04
    error_per_sample: bool = False
    cio_db: dict = field(default_factory=dict)
    event: str = "A3"
    a5_thresholds: tuple = (-110.0, -110.0)
    name: str = ""

    def __post_init__(self):
        if self.event not in ("A3", "A5"):
            raise ValueError("event must be 'A3' or 'A5'")
        for k in ("l3_period", "l1_window", "rsrp_period", "ttt", "preparation", "execution"):
            v = getattr(self, k)
            if v < 0 or abs(v / DT - round(v / DT)) > 1e-6:
                raise ValueError(f"{k} must be a non-negative multiple of {DT * 1e3:.0f} ms")
        if self.l3_period <= 0 or self.rsrp_period <= 0 or self.l1_window <= 0:
            raise ValueError("l3_period, rsrp_period and l1_window must be positive")

    @property
    def filter_a(self) -> float:
        """Layer-3 filter weight a at the ``l3_period`` input rate: a = 2^(-k/4)
        for a 200 ms input period; other periods keep the filter's time
        constant (TS 38.331 clause 5.5.3.2: "adapt the filter such that the time
        characteristics of the filter are preserved")."""
        a = 2.0 ** (-self.filter_k / 4.0)
        return 1.0 - (1.0 - a) ** (self.l3_period / 0.2)

    @classmethod
    def set_36839(cls, n: int, **kw) -> "Handover":
        """Calibration parameter set ``n`` (1-5) of TR 36.839 Table 5.3.2.1."""
        s = reference_36839()["sets"][str(int(n))]
        base = dict(a3_offset_db=s["a3_offset_db"], ttt=s["ttt_ms"] / 1e3, filter_k=s["filter_k"],
                    l1_window=s["l1_to_l3_ms"] / 1e3, name=f"Set {int(n)}")
        base.update(kw)
        return cls(**base)


@dataclass
class RadioLinkMonitoring:
    """Radio link monitoring and failure detection (TR 36.839 Table 5.2.1.3.1,
    TS 38.331 clauses 5.3.10.1-5.3.10.3).

    Wideband SINR samples every 10 ms are averaged linearly over
    ``out_window`` (Qout, 200 ms) and ``in_window`` (Qin, 100 ms) after every
    sample; an average below ``q_out_db`` is an out-of-sync indication, one
    above ``q_in_db`` an in-sync indication. ``n310`` consecutive out-of-sync
    indications start T310, ``n311`` consecutive in-sync indications stop it,
    and T310 expiry is a radio link failure."""

    q_out_db: float = -8.0
    q_in_db: float = -6.0
    t310: float = 1.0
    n310: int = 1
    n311: int = 1
    out_window: float = 0.2
    in_window: float = 0.1
    mts: float = 1.0          # minimum time of stay (ping-pong and short-ToS threshold)


@dataclass
class Beams:
    """SSB beams and beam management of NR cells.

    Each cell of a layer in ``layers`` sweeps ``n_beams`` SSB beams whose
    directions split the azimuth range ``coverage_deg`` around the boresight
    evenly; a beam is formed by ``columns`` half-wavelength spaced columns
    (default ``n_beams``), so its gain towards azimuth phi relative to the
    cell's element pattern is the array factor |AF(phi)|^2 / M (peak M =
    10 log10 M dB), averaged over a Gaussian BS-side azimuth spread of
    ``angular_spread_deg`` (multipath arrives from around the line of sight;
    the default 5 deg is of the order of the cluster ASD of TR 38.901 Table
    7.5-6).
    Interfering cells count at their beam-averaged power (full load, users in
    every direction) and the fast fading is common to the beams of a cell.
    Cells of other layers transmit one wide beam (gain 1).

    Measurements follow TS 38.300 clause 9.2.4: every beam is L1 filtered
    (the ``l1_window`` of :class:`Handover`), the cell quality of TS 38.331
    clause 5.5.3.3 is the best beam, or, with ``n_average`` > 1
    (nrofSS-BlocksToAverage) and ``abs_thresh_dbm``
    (absThreshSS-BlocksConsolidation) set and the best beam above it, the
    linear average of the up to ``n_average`` best beams above the threshold;
    layer 3 then filters the cell quality.

    Beam management: every ``report_period`` the UE reports the L1-RSRP of
    the serving cell's beams, measured over ``report_window`` (TS 38.133
    Table 9.5.4.1-1, FR1 without DRX: max(T_Report, ceil(3 P) T_SSB) = 60 ms
    for 20 ms SSBs), and the gNB switches the serving beam when the best
    reported beam beats it by ``switch_hysteresis_db`` (a gNB choice; the
    reports carry the RSRP errors of the samples, so a small hysteresis
    switches back and forth between neighbouring beams).

    Beam failure detection and recovery (TS 38.213 clause 6, TS 38.321 clause
    5.17): every ``bfd_period`` (the SSB periodicity: max(2 ms, shortest
    BFD-RS period)) layer 1 indicates a beam failure instance when the serving
    beam's SINR, averaged over ``bfd_window`` (TS 38.133 Table 8.5.2.2-1, FR1
    without DRX: max(50 ms, ceil(5 P) T_SSB) = 100 ms), is below ``q_out_lr_db``
    (Qout,LR, 10 % hypothetical PDCCH BLER as Qout of radio link monitoring).
    Each indication starts or restarts beamFailureDetectionTimer
    (``bfd_timer`` indication periods, pbfd) and increments BFI_COUNTER, which
    is reset when the timer expires or the serving beam (the BFD reference
    signal) changes; BFI_COUNTER = ``bfi_max_count``
    (beamFailureInstanceMaxCount) starts random access on the strongest SSB
    of the serving cell. An attempt takes ``ra_attempt`` s (preamble on the
    next random access occasion and the response window; 40 ms by default)
    and succeeds when that beam's SINR over the attempt is at least Qout,LR
    (the UE decodes the response; the uplink is not modelled); the beam then
    serves the UE. After ``preamble_trans_max`` failed attempts MAC indicates
    a random access problem and the UE declares radio link failure (TS
    38.331 clause 5.3.10.3)."""

    n_beams: int = 8
    columns: int | None = None
    coverage_deg: float = 120.0
    angular_spread_deg: float = 5.0
    layers: tuple | None = ("macro",)
    n_average: int = 1
    abs_thresh_dbm: float | None = None
    report_period: float = 0.04
    report_window: float = 0.06
    switch_hysteresis_db: float = 3.0
    q_out_lr_db: float = -8.0
    bfd_period: float = 0.02
    bfd_window: float = 0.1
    bfi_max_count: int = 3
    bfd_timer: int = 3
    ra_attempt: float = 0.04
    preamble_trans_max: int = 10

    def __post_init__(self):
        if self.n_beams < 1:
            raise ValueError("n_beams must be at least 1")
        for k in ("report_period", "report_window", "bfd_period", "bfd_window", "ra_attempt"):
            v = getattr(self, k)
            if v <= 0 or abs(v / DT - round(v / DT)) > 1e-6:
                raise ValueError(f"{k} must be a positive multiple of {DT * 1e3:.0f} ms")
        if self.n_average < 1 or self.bfi_max_count < 1 or self.bfd_timer < 1 or self.preamble_trans_max < 1:
            raise ValueError("n_average, bfi_max_count, bfd_timer and preamble_trans_max must be >= 1")

    def directions(self) -> np.ndarray:
        """Beam directions (deg from the cell boresight)."""
        b = self.n_beams
        return -self.coverage_deg / 2 + self.coverage_deg * (np.arange(b) + 0.5) / b

    def gains(self, az_off_deg) -> np.ndarray:
        """``(..., n_beams)`` linear beam gains towards the azimuth offsets
        ``az_off_deg`` (deg from the boresight)."""
        m = int(self.columns or self.n_beams)
        az = np.asarray(az_off_deg, float)
        if self.angular_spread_deg > 0:
            x, w = np.polynomial.hermite_e.hermegauss(9)
            w = w / w.sum()
        else:
            x, w = np.zeros(1), np.ones(1)
        u = np.sin(np.deg2rad(az[..., None] + self.angular_spread_deg * x))[..., None, :]   # (..., 1, Q)
        uk = np.sin(np.deg2rad(self.directions()))[:, None]                                  # (B, 1)
        psi = np.pi * (u - uk)
        den = m * np.sin(psi / 2) ** 2
        af = np.where(den < 1e-12, float(m), np.sin(m * psi / 2) ** 2 / np.maximum(den, 1e-300))
        return (af * w).sum(-1)


# --------------------------------------------------------------------------- #
# TR 36.814 propagation (the TR 36.839 HetNet mobility assumptions)
# --------------------------------------------------------------------------- #

def pattern_36814(az_off_deg, elev_down_deg, tilt_deg: float = 15.0, phi_3db: float = 70.0,
                  a_m: float = 25.0, theta_3db: float = 10.0, sla_v: float = 20.0):
    """3D sector pattern of TR 36.814 Table A.2.1.1-2 (dB, 0 at boresight):
    A_H = -min(12 (phi / phi_3dB)^2, A_m), A_V = -min(12 ((theta - theta_etilt) /
    theta_3dB)^2, SLA_v), A = -min(-(A_H + A_V), A_m); ``elev_down_deg`` is the
    angle below the horizon."""
    phi = (np.asarray(az_off_deg, float) + 180.0) % 360.0 - 180.0
    ah = -np.minimum(12.0 * (phi / phi_3db) ** 2, a_m)
    av = -np.minimum(12.0 * ((np.asarray(elev_down_deg, float) - tilt_deg) / theta_3db) ** 2, sla_v)
    return -np.minimum(-(ah + av), a_m)


#: TR 36.814 Table A.2.1.1.2-3 outdoor model 1 (2 GHz, R in km): (A, B) of L = A + B log10(R)
PATHLOSS_36814 = {"macro": (128.1, 37.6), "pico": (140.7, 36.7)}


def pathloss_36814(d_m, layer: str = "macro", min_distance_m: float | None = None):
    """TR 36.814 model 1 path loss (dB) at 2 GHz; the distance is clamped to
    the TR 36.814 minimum UE distance (35 m macro, 10 m pico)."""
    a, b = PATHLOSS_36814[layer]
    dmin = (35.0 if layer == "macro" else 10.0) if min_distance_m is None else min_distance_m
    return a + b * np.log10(np.maximum(np.asarray(d_m, float), dmin) / 1e3)


class HetNet36814:
    """Large-scale propagation of the TR 36.839 HetNet mobility study
    (Table 5.2.3.1): TR 36.814 model 1 path loss for macro and pico cells,
    20 dB penetration loss, the TR 36.814 3D macro pattern (15 degree tilt,
    15 dBi including cable loss) and omni picos (5 dBi), 0 dBi UEs, and
    log-normal shadowing of 8 dB (macro) and 10 dB (pico) with a correlation
    distance of 25 m (where the correlation is 0.5), correlation 0.5 between
    sites and 1 between the sectors of a site.

    Shadowing is a spatially consistent map: each site has a 2-D Gaussian
    field with exponential correlation exp(-d ln 2 / 25 m) in coordinates
    relative to its nearest wrap-around image, plus a field common to all
    sites, mixed as sqrt(rho) common + sqrt(1 - rho) site (rho = 0.5)."""

    def __init__(self, net: Network, seed: int | None = 0, shadow_db: dict | None = None,
                 corr_distance_m: float = 25.0, site_correlation: float = 0.5,
                 penetration_db: float = 20.0, bs_gain_db: dict | None = None,
                 tilt_deg: float = 15.0, n_sinusoids: int = 128, shadowing: bool = True):
        self.net = net
        self.shadow_db = {"macro": 8.0, "pico": 10.0, **(shadow_db or {})}
        self.bs_gain_db = {"macro": 15.0, "pico": 5.0, **(bs_gain_db or {})}
        self.penetration_db = float(penetration_db)
        self.tilt_deg = float(tilt_deg)
        self.rho = float(site_correlation)
        self.shadowing = bool(shadowing)
        self.corr_distance_m = float(corr_distance_m)
        d_e = corr_distance_m / math.log(2.0)          # 1/e distance of exp(-d ln2 / d_0.5)
        rng = np.random.default_rng(seed)
        self.common = GaussianField(d_e, rng, n_sinusoids)
        sites = sorted({c.site for c in net.cells})
        self.site_index = {s: i for i, s in enumerate(sites)}
        self.fields = [GaussianField(d_e, rng, n_sinusoids) for _ in sites]
        self._site = np.array([self.site_index[c.site] for c in net.cells])
        self._layer = [c.layer if c.layer in PATHLOSS_36814 else "macro" for c in net.cells]
        self._sigma = np.array([self.shadow_db.get(lay, 8.0) for lay in self._layer])
        self._gain0 = np.array([self.bs_gain_db.get(lay, 15.0) for lay in self._layer])
        self._omni = np.array([lay == "pico" for lay in self._layer])
        self._az = np.array([c.azimuth for c in net.cells])
        self._pl = {lay: np.array([x == lay for x in self._layer]) for lay in PATHLOSS_36814}
        # stacked wave vectors of all site fields for one matrix product per chunk
        self._k = np.stack([f.k for f in self.fields])            # (S, n, 2)
        self._ph = np.stack([f.phase for f in self.fields])       # (S, n)
        self._scale = self.fields[0].scale if self.fields else 1.0

    def coupling_db(self, xy: np.ndarray, h_ue: float = 1.5) -> np.ndarray:
        """(N, C) coupling gain in dB (negative) at the points ``xy``."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        out = np.empty((len(xy), self.net.n_cells))
        for a in range(0, len(xy), 512):
            out[a:a + 512] = self._chunk(xy[a:a + 512], h_ue)
        return out

    def _chunk(self, xy, h_ue):
        net = self.net
        geo = net.geometry(np.c_[xy, np.full(len(xy), h_ue)])
        d = geo["d2d"]
        pl = np.zeros_like(d)
        for lay, m in self._pl.items():
            if m.any():
                pl[:, m] = pathloss_36814(d[:, m], lay)
        elev = geo["zenith"] - 90.0
        g = np.where(self._omni[None], 0.0, pattern_36814(geo["azimuth"] - self._az[None], elev, self.tilt_deg))
        g = g + self._gain0[None]
        c = -pl - self.penetration_db + g
        if self.shadowing and self.fields:
            rel = xy[:, None, :] - (geo["image"] - net.positions[None, :, :2])   # (N, C, 2) site-relative
            # one field per site: evaluate at the first cell of each site, share with its sectors
            first = {}
            for i, s in enumerate(self._site):
                first.setdefault(s, i)
            sites = np.array(sorted(first))
            cells = np.array([first[s] for s in sites])
            p = rel[:, cells, :]                                          # (N, S, 2)
            arg = np.einsum("nsd,smd->nsm", p, self._k[sites]) + self._ph[sites][None]
            z_site = self._scale * np.cos(arg).sum(-1)                     # (N, S)
            z_s = np.empty_like(d)
            z_s[:] = z_site[:, np.searchsorted(sites, self._site)]
            z0 = self.common(xy)[:, None]
            c = c + self._sigma[None] * (math.sqrt(self.rho) * z0 + math.sqrt(1 - self.rho) * z_s)
        return c


class NetworkPropagation:
    """Large-scale propagation of any :class:`~propagon.system.Network` along
    trajectories: path loss, LOS state, shadow fading and BS antenna gains
    of :func:`~propagon.system.link_budget` (TR 38.901 for the 38.901 and
    M.2412 presets) with ``spatial_consistency=True``. The LOS state and the
    shadow fading of every site are 2-D random fields fixed by ``seed``
    (exponential correlation with the scenario's decorrelation distances),
    so a point gets the same coupling in every call and the coupling along a
    trajectory varies smoothly, apart from the LOS / NLOS switches. Users are
    outdoors; ``car_loss_db`` adds a fixed in-car penetration loss (one
    vehicle for the whole trajectory); ``n_sinusoids`` per random field as in
    :func:`~propagon.system.link_budget`."""

    def __init__(self, net: Network, seed: int | None = 0, release: int = 19, car_loss_db: float = 0.0,
                 chunk: int = 2048, n_sinusoids: int = 256):
        self.net, self.seed, self.release = net, seed, int(release)
        self.n_sinusoids = int(n_sinusoids)
        self.car_loss_db = float(car_loss_db)
        self.chunk = int(chunk)

    def coupling_db(self, xy: np.ndarray, h_ue: float = 1.5) -> np.ndarray:
        """(N, C) coupling gain in dB at the points ``xy``."""
        from .budget import link_budget
        from .network import UEs
        xy = np.asarray(xy, float).reshape(-1, 2)
        out = np.empty((len(xy), self.net.n_cells))
        for a in range(0, len(xy), self.chunk):
            p = xy[a:a + self.chunk]
            m = len(p)
            no = np.zeros(m, bool)
            ues = UEs(np.c_[p, np.full(m, float(h_ue))], no, no, no, np.zeros(m), np.ones(m, int),
                      noise_figure_db=self.net.ue_noise_figure_db)
            lb = link_budget(self.net, ues, seed=self.seed, release=self.release, spatial_consistency=True,
                             n_sinusoids=self.n_sinusoids)
            out[a:a + m] = lb.coupling_db - self.car_loss_db
        return out


def network_36839(case: str = "hotspot", isd: float = 500.0) -> Network:
    """The TR 36.839 calibration layout (Table 5.2.3.1, clauses 5.3.2 and
    5.4.5.1): 19 macro sites x 3 sectors with wrap-around, ISD 500 m, 46 dBm,
    2 GHz, 10 MHz, sector boresights towards the neighbouring sites (azimuths
    0, 120, 240 degrees), 32 m antennas; picos (30 dBm, omni, 10 m) at 0.5
    ISD on the boresight of macro cell 0 (``"hotspot"``) or of every macro
    cell (``"large-area"``: the midpoint of every site border, 57 picos, one per
    macro cell on average), or none (``"macro-only"``)."""
    if case not in ("hotspot", "large-area", "macro-only"):
        raise ValueError("case must be 'hotspot', 'large-area' or 'macro-only'")
    sites = hex_sites(2, isd)
    cells = []
    for s, xy in enumerate(sites):
        for k, az in enumerate((0.0, 120.0, 240.0)):
            cells.append(Cell(np.r_[xy, 32.0], s, az, 0.0, None, 46.0, 2.0e9, 10e6, "36.814", "macro",
                              5.0, f"macro-{s}-{k + 1}"))
    macro = list(cells)
    targets = macro[:1] if case == "hotspot" else (macro if case == "large-area" else [])
    for j, m in enumerate(targets):
        a = np.deg2rad(m.azimuth)
        xy = m.position[:2] + 0.5 * isd * np.array([np.cos(a), np.sin(a)])
        cells.append(Cell(np.r_[xy, 10.0], len(sites) + j, 0.0, 0.0, None, 30.0, 2.0e9, 10e6, "36.814",
                          "pico", 5.0, f"pico-{j + 1}"))
    net = Network(cells, ("hex", sites, float(isd)), wraparound_offsets(isd),
                  DropRule(min_distance=0.0), ues_per_cell=1, ue_noise_figure_db=9.0,
                  ue_antenna_gain_db=0.0, name=f"TR 36.839 {case}")
    net.info["case"] = case
    return net


# --------------------------------------------------------------------------- #
# Trajectories
# --------------------------------------------------------------------------- #

class Hotspot:
    """TR 36.839 clause 5.3.1 hotspot mobility: a UE starts uniformly in a
    circle (``radius`` m around ``center``), moves in a straight line at a
    random direction and, at the circle, turns back in a direction drawn
    uniformly within ``spread_deg`` of the inward radius (the "trial"
    model's +/- 45 degrees)."""

    def __init__(self, center, radius: float = 100.0, spread_deg: float = 45.0):
        self.center = np.asarray(center, float)[:2]
        self.radius = float(radius)
        self.spread = np.deg2rad(spread_deg)

    def trajectory(self, speed: float, n: int, dt: float, rng) -> np.ndarray:
        R = self.radius
        r = R * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * np.pi)
        p = np.array([r * math.cos(a), r * math.sin(a)])
        h = rng.uniform(0, 2 * np.pi)
        u = np.array([math.cos(h), math.sin(h)])
        out = np.empty((n, 2))
        t_seg, i = 0.0, 0                     # segment start time, next step to fill
        while i < n:
            # distance along u to the circle from p (inside): |p + s u| = R
            b = float(p @ u)
            s_hit = -b + math.sqrt(max(b * b - (p @ p - R * R), 0.0))
            t_hit = t_seg + s_hit / max(speed, 1e-12)
            j = min(n, int(math.floor(t_hit / dt)) + 1)
            if j > i:
                tt = np.arange(i, j) * dt - t_seg
                out[i:j] = p + speed * tt[:, None] * u
                i = j
            p = p + s_hit * u
            p *= R / max(math.hypot(*p), 1e-12)
            h = math.atan2(-p[1], -p[0]) + rng.uniform(-self.spread, self.spread)
            u = np.array([math.cos(h), math.sin(h)])
            t_seg = t_hit
            if speed <= 0:
                out[i:] = p
                break
        return out + self.center


class WrapAround:
    """TR 36.839 clause 5.4.4 large-area mobility: a UE starts uniformly in
    the wrap-around area of ``net`` and moves in a straight line at a random
    direction; leaving the area it re-enters from the opposite side
    (positions are mapped into the central cluster)."""

    def __init__(self, net: Network):
        if net.wrap is None:
            raise ValueError("WrapAround needs a network with wrap-around")
        self.net = net
        self.offsets = np.asarray(net.wrap, float)

    def trajectory(self, speed: float, n: int, dt: float, rng) -> np.ndarray:
        p = self.net._uniform_xy(1, 0.0, rng)[0]
        h = rng.uniform(0, 2 * np.pi)
        step = speed * dt * np.array([np.cos(h), np.sin(h)])
        raw = p + step * np.arange(n)[:, None]
        return self.wrap(raw)

    def wrap(self, xy):
        xy = np.asarray(xy, float)
        for _ in range(4):
            d = np.linalg.norm(xy[:, None, :] - self.offsets[None], axis=-1)
            k = np.argmin(d, axis=1)
            if not k.any():
                break
            xy = xy - self.offsets[k]
        return xy


class Path:
    """A fixed polyline ``points`` (m) travelled at constant speed from the
    first point (the UE stays at the last point once there)."""

    def __init__(self, points):
        self.points = np.asarray(points, float).reshape(-1, 2)

    def trajectory(self, speed: float, n: int, dt: float, rng=None) -> np.ndarray:
        seg = np.diff(self.points, axis=0)
        L = np.r_[0.0, np.cumsum(np.linalg.norm(seg, axis=1))]
        s = np.minimum(speed * dt * np.arange(n), L[-1])
        return np.c_[np.interp(s, L, self.points[:, 0]), np.interp(s, L, self.points[:, 1])]


# --------------------------------------------------------------------------- #
# Fast fading
# --------------------------------------------------------------------------- #

_JAKES_CACHE: dict = {}


def _jakes_amplitude(m: int, fd: float, dt: float) -> np.ndarray:
    key = (m, round(fd, 9), round(dt, 12))
    amp = _JAKES_CACHE.get(key)
    if amp is None:
        fs = 1.0 / dt
        edges = (np.arange(m + 1) - m // 2 - 0.5) / (m * dt)
        p = np.zeros(m)
        if fd <= 0:
            p[m // 2] = 1.0
        else:
            def cdf(f):
                return 0.5 + np.arcsin(np.clip(f / fd, -1.0, 1.0)) / np.pi
            kmax = int(math.ceil((fd + fs) / fs)) + 1
            for k in range(-kmax, kmax + 1):
                p += cdf(edges[1:] + k * fs) - cdf(edges[:-1] + k * fs)
            p /= p.sum()
        amp = np.sqrt(np.fft.ifftshift(p)).astype(np.float32)
        if len(_JAKES_CACHE) > 64:
            _JAKES_CACHE.clear()
        _JAKES_CACHE[key] = amp
    return amp


def jakes_processes(n_proc: int, n: int, fd: float, dt: float, rng) -> np.ndarray:
    """``(n_proc, n)`` unit-power complex Gaussian processes sampled every
    ``dt`` with the classical Jakes Doppler spectrum (maximum Doppler ``fd``
    Hz), by spectral synthesis: every FFT bin gets the exact Jakes power
    folded into it (sampling below 2 fd aliases the spectrum, as it should),
    so the process has the J0(2 pi fd tau) autocorrelation at the sample
    lags (up to the circular wrap of the FFT length) without any clipping.
    Single precision (complex64)."""
    m = 1 << max(int(math.ceil(math.log2(max(n, 2)))), 1)
    amp = _jakes_amplitude(m, fd, dt)
    nz = np.flatnonzero(amp)                      # band-limited: only the Doppler bins carry power
    w = np.zeros((n_proc, m), np.complex64)
    z = rng.standard_normal((n_proc, 2 * len(nz)), dtype=np.float32).view(np.complex64)
    w[:, nz] = z * (amp[nz] * np.float32(math.sqrt(0.5)))[None]
    return np.fft.fft(w, axis=1)[:, :n].astype(np.complex64, copy=False)


class TapFading:
    """Frequency-selective Rayleigh fading of one link and its band-averaged
    power gains.

    ``profile`` is a :class:`propagon.cdl.TDL` (or any object with
    ``delays`` (normalised by ``delay_spread``, s) and ``powers_db``) or a
    TS 36.104 / TR 38.901 profile name (``"ETU"``, ``"EVA"``, ``"EPA"``).
    Each tap of each receive antenna is an independent Jakes process. For a
    band of N subcarriers the mean power gain over the band is g^H M g with
    M = D R D (D = diag(sqrt(p)), R_lm = mean over the band of
    exp(-j 2 pi f (tau_l - tau_m))), computed as ||A g||^2 with A = S^(1/2)
    U^H from the eigen-decomposition M = U S U^H (eigenvalues below 1e-6 of
    the largest dropped). ``bands`` lists the bandwidths in subcarriers
    (default: the 72 subcarriers of the central 6 RBs used for RSRP and the
    600 of 50 RBs used for the wideband SINR)."""

    def __init__(self, profile="ETU", n_rx: int = 2, subcarrier_spacing: float = 15e3,
                 bands=(72, 600)):
        from ..cdl import TDL
        if isinstance(profile, str):
            profile = TDL.from_3gpp(profile)
        delays = np.asarray(profile.delays, float) * float(getattr(profile, "delay_spread", 1.0))
        pw = 10 ** (np.asarray(profile.powers_db, float) / 10)
        pw = pw / pw.sum()
        self.delays, self.powers, self.n_rx, self.name = delays, pw, int(n_rx), getattr(profile, "name", "TDL")
        self.bands = tuple(int(b) for b in bands)
        self.factors = []
        for nsc in self.bands:
            f = (np.arange(nsc) - (nsc - 1) / 2) * subcarrier_spacing
            dtau = delays[:, None] - delays[None, :]
            r = np.cos(2 * np.pi * f[:, None, None] * dtau[None]).mean(0)
            d = np.sqrt(pw)
            mat = d[:, None] * r * d[None, :]
            lam, u = np.linalg.eigh(mat)
            keep = lam > 1e-6 * lam.max()
            self.factors.append((np.sqrt(lam[keep])[:, None] * u[:, keep].T).astype(np.complex64))

    def band_gains(self, n: int, fd: float, dt: float, rng, every=(1, 1), offset=(0, 0)) -> list:
        """Band-averaged power gains (mean 1), one ``(n_rx, len(range(offset[b],
        n, every[b])))`` array per band, all from the same taps."""
        L = len(self.powers)
        g = jakes_processes(self.n_rx * L, n, fd, dt, rng).reshape(self.n_rx, L, n)
        out = []
        for a, e, o in zip(self.factors, every, offset):
            y = np.matmul(a[None], g[:, :, o::e])
            out.append((y.real ** 2 + y.imag ** 2).sum(1))
        return out


# --------------------------------------------------------------------------- #
# One user slot: channel time series
# --------------------------------------------------------------------------- #

class _Slot:
    """Received powers of one UE along its trajectory, every ``DT``."""

    def __init__(self, sim, xy: np.ndarray, rng):
        self.sim = sim
        net = sim.net
        T = len(xy)
        self.T, self.xy = T, xy
        C = net.n_cells
        speed = max(sim.speed, 1e-9)
        every = max(1, int(round(sim.ls_spacing / (speed * DT))))
        idx = np.unique(np.r_[np.arange(0, T, every), T - 1])
        self.ls_idx = idx
        cpl = sim.propagation.coupling_db(xy[idx], sim.ue_height)                 # (Ns, C)
        p_re = np.array([c.power_dbm - 10 * math.log10(c.bandwidth / sim.subcarrier_spacing * sim.occupancy)
                         for c in net.cells])
        self.p_re = p_re
        rs = cpl + p_re[None]                                                      # RSRP (dBm), large scale
        self.rs_ls = rs
        # tracked cells: the strongest `tracked` cells at some point of the trajectory. The
        # ranking uses RSRP rounded to 1e-4 dB and a stable sort: co-sited sectors often tie
        # exactly (both back lobes at the maximum attenuation), and the order of those ties
        # (and last-bit differences between BLAS builds) must not change the tracked cells,
        # their spans and so every fading draw after them (results identical on every platform)
        K = min(sim.tracked, C)
        top = np.argsort(-np.round(rs, 4), axis=1, kind="stable")[:, :K]
        member = np.zeros((len(idx), C), bool)
        np.put_along_axis(member, top, True, axis=1)
        tracked = np.where(member.any(0))[0]
        self.tracked = tracked
        margin = int(round(sim.track_margin / DT))
        spans = {}
        for c in tracked:
            w = np.where(member[:, c])[0]
            spans[c] = (max(int(idx[w[0]]) - margin, 0), min(int(idx[w[-1]]) + margin, T - 1) + 1)
        self.spans = spans
        steps = np.arange(T)
        lin = 10 ** (rs / 10)                                                       # (Ns, C) mW per RE
        self.total_mean = np.interp(steps, idx, lin.sum(1))                         # all cells, mean power
        self.noise_mw = 10 ** (sim.noise_re_dbm / 10)
        # fast fading of the tracked cells within their spans
        r_every = int(round(sim.rsrp_period / DT))
        self.r_every = r_every
        fd = speed * net.cells[0].fc / SPEED_OF_LIGHT
        self.fd = fd
        self.mean_c = {}                                                            # (T,) mean power per RE
        self.f50 = {}                                                               # (n_rx, span) SINR band
        self.f6 = {}                                                                # (n_rx, n_samples) RSRP band
        excess = np.zeros((sim.n_rx, T))
        for c in tracked:
            a, b = spans[c]
            self.mean_c[c] = np.interp(steps, idx, lin[:, c])
            if sim.fading is None:
                continue
            n = b - a
            g6, g50 = sim.fading.band_gains(n, fd, DT, rng, every=(r_every, 1), offset=((-a) % r_every, 0))
            self.f50[c] = g50
            self.f6[c] = g6
            excess[:, a:b] += self.mean_c[c][a:b][None] * (g50 - 1.0)
        self.rx_total = self.total_mean[None] + excess + self.noise_mw                # (n_rx, T)
        self._sinr = {}
        self._cs = {}
        # SSB beams: gains of every beam of the tracked cells along the trajectory
        self.beams = bm = sim.beams
        self._gb = {}
        self._samples = None
        self._l1 = {}
        self.beam_ls = {}
        if bm is not None:
            self.n_beams = bm.n_beams
            geo = net.geometry(np.c_[xy[idx], np.full(len(idx), sim.ue_height)])
            az0 = np.array([net.cells[c].azimuth for c in tracked])
            az = (geo["azimuth"][:, tracked] - az0[None] + 180.0) % 360.0 - 180.0
            for j, c in enumerate(tracked):
                if bm.layers is None or net.cells[c].layer in bm.layers:
                    self.beam_ls[int(c)] = bm.gains(az[:, j])                         # (Ns, B)

    # ------------------------------------------------------------------ #
    def mean_power(self, c) -> np.ndarray:
        if c not in self.mean_c:
            self.mean_c[c] = np.interp(np.arange(self.T), self.ls_idx, 10 ** (self.rs_ls[:, c] / 10))
        return self.mean_c[c]

    def sinr(self, c) -> np.ndarray:
        """(T,) post-MRC wideband SINR (linear) if ``c`` serves the UE."""
        if c not in self._sinr:
            m = self.mean_power(c)
            s = np.broadcast_to(m, (self.sim.n_rx, self.T)).copy()
            if c in self.f50:
                a, b = self.spans[c]
                s[:, a:b] *= self.f50[c]
            self._sinr[c] = (s / np.maximum(self.rx_total - s, 1e-30)).sum(0)
        return self._sinr[c]

    def sinr_cumsum(self, c) -> np.ndarray:
        if c not in self._cs:
            self._cs[c] = np.r_[0.0, np.cumsum(self.sinr(c))]
        return self._cs[c]

    def samples(self) -> np.ndarray:
        """RSRP samples of the tracked cells (per beam with :class:`Beams`),
        computed once per slot."""
        if self._samples is None:
            self._samples = self.rsrp_samples() if self.beams is None else self.rsrp_beam_samples()
        return self._samples

    def l1(self, w: int, z, scale: float) -> np.ndarray:
        """L1 measurements after every sample (window ``w`` samples, errors
        ``z * scale`` dB), shared by the configurations that use the same
        window and error."""
        key = (int(w), round(float(scale), 12))
        out = self._l1.get(key)
        if out is None:
            out = self._l1[key] = _sliding_l1(self.samples(), z * scale, w)
        return out

    def beam_gain(self, c) -> np.ndarray:
        """(n_beams, T) linear gains of the SSB beams of cell ``c`` (a cell
        without beam sweeping has one beam of gain 1)."""
        g = self._gb.get(c)
        if g is None:
            g = np.zeros((self.n_beams, self.T), np.float32)
            if c in self.beam_ls:
                steps = np.arange(self.T)
                for b in range(self.n_beams):
                    g[b] = np.interp(steps, self.ls_idx, self.beam_ls[c][:, b])
            else:
                g[0] = 1.0
            self._gb[c] = g
        return g

    def beam_sinr(self, c, b, n0: int = 0, n1: int | None = None) -> np.ndarray:
        """Post-MRC SINR (linear) of beam ``b`` of cell ``c`` at steps n0..n1-1."""
        n1 = self.T if n1 is None else n1
        return self.beam_gain(c)[b, n0:n1] * self.sinr(c)[n0:n1]

    def rsrp_beam_samples(self) -> np.ndarray:
        """(n_samples, n_tracked, n_beams) SS-RSRP samples (dBm) of every beam
        of the tracked cells; -inf outside a cell's span and for absent beams."""
        r = self.r_every
        n_s = (self.T + r - 1) // r
        out = np.full((n_s, len(self.tracked), self.n_beams), -np.inf)
        for j, c in enumerate(self.tracked):
            a, b = self.spans[c]
            j0, j1 = (a + r - 1) // r, (b - 1) // r + 1
            steps = np.arange(j0, j1) * r
            p = self.mean_c[c][steps]
            if c in self.f6:
                p = p * self.f6[c][:, :len(steps)].mean(0)
            g = self.beam_gain(int(c))[:, steps].T.astype(float)                       # (n, B)
            with np.errstate(divide="ignore"):
                out[j0:j1, j, :] = np.where(g > 0, 10 * np.log10(np.maximum(p[:, None] * g, 1e-300)), -np.inf)
        return out

    def rsrp_samples(self) -> np.ndarray:
        """(n_samples, n_tracked) L1 RSRP samples (dBm) of the tracked cells,
        -inf outside a cell's span; samples at steps 0, r, 2r, ..."""
        r = self.r_every
        n_s = (self.T + r - 1) // r
        out = np.full((n_s, len(self.tracked)), -np.inf)
        for j, c in enumerate(self.tracked):
            a, b = self.spans[c]
            j0, j1 = (a + r - 1) // r, (b - 1) // r + 1
            steps = np.arange(j0, j1) * r
            p = self.mean_c[c][steps]
            if c in self.f6:
                p = p * self.f6[c][:, :len(steps)].mean(0)      # RSRP: linear average over the Rx branches
            out[j0:j1, j] = 10 * np.log10(np.maximum(p, 1e-30))
        return out


# --------------------------------------------------------------------------- #
# Measurements and the handover state machine
# --------------------------------------------------------------------------- #

def _sliding_l1(rsrp: np.ndarray, err: np.ndarray, w: int) -> np.ndarray:
    """L1 measurement after every sample (dBm): the linear mean of the last
    ``w`` samples (fewer right after a cell appears) plus the mean of their
    errors ``err`` (dB); -inf where the window holds no sample. Works on
    ``(n_samples, ...)`` arrays."""
    fin = np.isfinite(rsrp)
    lin = np.where(fin, 10 ** (np.where(fin, rsrp, 0) / 10), 0.0)
    zero = np.zeros((1,) + rsrp.shape[1:])
    cs_lin = np.concatenate([zero, np.cumsum(lin, 0)])
    cs_cnt = np.concatenate([zero, np.cumsum(fin.astype(float), 0)])
    cs_err = np.concatenate([zero, np.cumsum(np.where(fin, err, 0), 0)])
    hi = np.arange(1, len(rsrp) + 1)
    lo = np.maximum(hi - max(int(w), 1), 0)
    n = cs_cnt[hi] - cs_cnt[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = 10 * np.log10((cs_lin[hi] - cs_lin[lo]) / n) + (cs_err[hi] - cs_err[lo]) / n
    return np.where(n > 0, m1, -np.inf)


def consolidate_beams(l1: np.ndarray, n_average: int = 1, abs_thresh_dbm: float | None = None) -> np.ndarray:
    """Cell quality from beam measurements (TS 38.331 clause 5.5.3.3; last
    axis = beams, dBm): the best beam, or, when ``n_average`` > 1
    (nrofSS-BlocksToAverage) and ``abs_thresh_dbm``
    (absThreshSS-BlocksConsolidation) are set and the best beam is above the
    threshold, the linear average of the up to ``n_average`` best beams above
    the threshold."""
    l1 = np.asarray(l1, float)
    best = l1.max(-1)
    if n_average <= 1 or abs_thresh_dbm is None:
        return best
    top = -np.sort(-l1, axis=-1)[..., :int(n_average)]
    use = top > abs_thresh_dbm
    cnt = use.sum(-1)
    lin = np.where(use, 10 ** (np.where(use, top, 0) / 10), 0.0).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        avg = 10 * np.log10(lin / np.maximum(cnt, 1))
    return np.where(cnt > 0, avg, best)


def _l3(m1_all: np.ndarray, ho: Handover, r_every: int, T: int):
    """Layer-3 filtered measurements (dBm) at the L3 instants of ``ho``:
    (K3, n_cells) and the instants (steps). ``m1_all`` holds the L1 outputs
    after every sample (cell quality, :func:`_sliding_l1`)."""
    q = int(round(ho.l3_period / DT))
    inst = np.arange(0, T, q)
    m1 = m1_all[np.minimum(inst // r_every, len(m1_all) - 1)]        # last sample at or before the instant
    a = ho.filter_a
    F = np.full_like(m1, -np.inf)
    prev = np.full(m1.shape[1], -np.inf)
    for k in range(len(inst)):
        x = m1[k]
        ok = np.isfinite(x)
        new = ok & ~np.isfinite(prev)
        upd = ok & np.isfinite(prev)
        prev[upd] = (1 - a) * prev[upd] + a * x[upd]
        prev[new] = x[new]                                         # F_0 = M_1 (newly detected cell)
        prev[~ok] = -np.inf
        F[k] = prev
    return F, inst


class _Machine:
    """Handover / RLF (and, with beams, beam management) state machine of one
    UE slot for one configuration."""

    def __init__(self, slot: _Slot, ho: Handover, rlm: RadioLinkMonitoring, mode: str, z, scale: float,
                 trace: bool):
        self.s, self.ho, self.rlm, self.mode = slot, ho, rlm, mode
        net = slot.sim.net
        self.layer = [c.layer for c in net.cells]
        self.cells = slot.tracked
        self.col = {c: j for j, c in enumerate(slot.tracked)}
        w = max(1, int(round(ho.l1_window / ho.rsrp_period)))
        self.w_l1 = w
        self.bm = bm = slot.beams
        self.z, self.scale = z, float(scale)
        rs = slot.samples()
        l1 = slot.l1(w, z, scale)
        if bm is not None:
            l1 = consolidate_beams(l1, bm.n_average, bm.abs_thresh_dbm)
            self.rep = slot.l1(max(1, int(round(bm.report_window / ho.rsrp_period))), z, scale)
            self.rep_steps = int(round(bm.report_period / DT))
            self.bfd_steps = int(round(bm.bfd_period / DT))
            self.w_bfd = int(round(bm.bfd_window / DT))
            self.bfd_timer = bm.bfd_timer * self.bfd_steps
            self.ra_steps = int(round(bm.ra_attempt / DT))
            self.q_lr = 10 ** (bm.q_out_lr_db / 10)
            self.served = np.zeros(slot.T)
            self.cs = np.zeros(slot.T + 1)
            self.filled = 0
        self.rs = rs
        self.L3, self.inst = _l3(l1, ho, slot.r_every, slot.T)
        a = ho.filter_a
        # instants after which a restarted filter agrees with the running one (memory below 1e-6)
        self.fresh_h = int(math.ceil(ho.l1_window / ho.l3_period)) + 1 + (
            int(math.ceil(math.log(1e-6) / math.log(1 - a))) if a < 1 else 1)
        self.cio = np.array([ho.cio_db.get(self.layer[c], 0.0) for c in self.cells])
        self.q = int(round(ho.l3_period / DT))
        self.ttt = int(round(ho.ttt / DT))
        self.prep = int(round(ho.preparation / DT))
        self.exe = int(round(ho.execution / DT))
        self.t310 = int(round(rlm.t310 / DT))
        self.w_out = int(round(rlm.out_window / DT))
        self.w_in = int(round(rlm.in_window / DT))
        self.q_out = 10 ** (rlm.q_out_db / 10)
        self.q_in = 10 ** (rlm.q_in_db / 10)
        self.mts = int(round(rlm.mts / DT))
        self.events = []
        self.tos = []
        self.trace = {} if trace else None

    # ---------------------------------------------------------------- #
    def _window_mean(self, c, att, n0, n1, w):
        """Linear SINR window means at steps n0..n1-1 over the last ``w``
        samples, not reaching back before ``att`` (attachment step). With
        beams the signal is the served beam's SINR (:meth:`_fill`)."""
        cs = self.s.sinr_cumsum(c) if self.bm is None else self.cs
        split = min(max(att + w - 1, n0), n1)        # steps before it use the partial window from att
        out = np.empty(n1 - n0)
        if split > n0:
            out[:split - n0] = (cs[n0 + 1:split + 1] - cs[att]) / (np.arange(n0, split) - att + 1)
        if n1 > split:
            out[split - n0:] = (cs[split + 1:n1 + 1] - cs[split + 1 - w:n1 + 1 - w]) / w
        return out

    def _fill(self, st, upto, start=None):
        """Served SINR (serving cell, serving beam) up to step ``upto``
        (exclusive), from ``start`` (default: where it was filled to)."""
        a = self.filled if start is None else start
        if upto > a:
            v = self.s.beam_sinr(st["serving"], st["beam"], a, upto)
            self.served[a:upto] = v
            self.cs[a + 1:upto + 1] = self.cs[a] + np.cumsum(v)
        self.filled = max(upto, a)

    def _select(self, n):
        """Cell selection at step ``n`` (initial access and re-establishment
        after a failure): the tracked cell with the strongest mean received
        power (large scale; the UE measures afresh, TS 38.304 cell
        selection), and with beams its strongest beam."""
        n = min(max(n, 0), self.s.T - 1)
        c = int(max(self.cells, key=lambda x: self.s.mean_power(x)[n]))
        if self.bm is None:
            return c, 0
        return c, int(np.argmax(self.s.beam_gain(c)[:, n]))

    def _best_beam(self, c, n):
        """Strongest beam of cell ``c`` by the latest L1-RSRP report values."""
        row = self.rep[min(n // self.s.r_every, len(self.rep) - 1), self.col[c]]
        return int(np.argmax(row)) if np.isfinite(row).any() else 0

    def _log(self, n, kind, src, dst=None, state=None, **kw):
        self.events.append(dict(t=n * DT, kind=kind, src=src, dst=dst, state=state, **kw))

    def run(self):
        """Process the slot step by step at its decision times. Order within a
        step: RLM indication (and beam failure instance), T310 expiry, end of a
        random access attempt (beam failure recovery), end of execution,
        handover command, layer-3 evaluation, beam report, time-to-trigger
        expiry."""
        s = self.s
        T = s.T
        bm = self.bm
        c0, b0 = self._select(0)
        st = dict(serving=c0, att=0, t310=-1, oos=0, ins=0, ttt={}, cmd=-1, exe=-1,
                  target=-1, blocked=False, prev=-1, stay0=-1,
                  beam=b0, bstart=0, bfi=0, bfi_last=-1, bfr=-1, bfr_n=0, bfr_beam=0, bfr_t0=-1, tbeam=0)
        n, k_next, rlm_done, bfd_done = 0, 0, -1, -1
        tr = self.trace
        if tr is not None:
            tr.update(serving=np.full(T, -1), state=np.ones(T, np.int8))
            if bm is not None:
                tr["beam"] = np.full(T, -1)
        filled = 0
        while n < T:
            cand = [T]
            if k_next < len(self.inst):
                cand.append(int(self.inst[k_next]))
            if st["ttt"] and st["cmd"] < 0 and st["exe"] < 0:
                cand.append(min(st["ttt"].values()) + self.ttt)
            for key in ("cmd", "exe"):
                if st[key] >= 0:
                    cand.append(st[key])
            if st["t310"] >= 0:
                cand.append(st["t310"] + self.t310)
            if bm is not None:
                cand.append(-(-n // self.rep_steps) * self.rep_steps)
                if st["bfr"] >= 0:
                    cand.append(st["bfr"])
            nd = max(min(cand), n)
            if bm is not None:
                self._fill(st, min(nd, T - 1) + 1)
            # radio link monitoring (and beam failure detection) on [.., nd] (connected only)
            a = max(n, rlm_done + 1)
            hi = min(nd, T - 1)
            if bm is None:
                if st["exe"] < 0 and a <= hi:
                    ev = self._rlm_scan(st, a, hi + 1)
                    if ev is not None:
                        m, what = ev
                        rlm_done = m
                        self._t310(st, m, what)
                        if m < nd:
                            n = m + 1
                            continue
                    else:
                        rlm_done = hi
            else:
                # both scans stop at the earliest event of either: peek at beam failure detection,
                # then radio link monitoring up to that point, then beam failure detection up to
                # the first event of either
                a2 = max(n, bfd_done + 1, st["bstart"])
                lim = hi
                if st["exe"] < 0 and st["bfr"] < 0 and a2 <= hi:
                    m2 = self._bfd_scan(dict(st), a2, hi + 1)
                    if m2 is not None:
                        lim = m2
                stop = False
                if st["exe"] < 0 and a <= lim:
                    ev = self._rlm_scan(st, a, lim + 1)
                    if ev is not None:
                        lim = ev[0]
                        self._t310(st, ev[0], ev[1])
                        stop = True
                    rlm_done = lim
                else:
                    rlm_done = max(rlm_done, lim)
                if st["exe"] < 0 and st["bfr"] < 0 and a2 <= lim:
                    m2 = self._bfd_scan(st, a2, lim + 1)
                    if m2 is not None:
                        b = self._best_beam(st["serving"], m2)
                        self._log(m2, "bf", st["serving"], beam=int(st["beam"]))
                        st.update(bfr=m2 + self.ra_steps, bfr_n=1, bfr_beam=b, bfr_t0=m2)
                        stop = True
                bfd_done = max(bfd_done, lim)
                if stop and lim < nd:
                    n = lim + 1
                    continue
            if nd >= T:
                break
            if tr is not None:
                tr["serving"][filled:nd + 1] = st["serving"]
                tr["state"][filled:nd + 1] = self._state(st)
                if bm is not None:
                    tr["beam"][filled:nd + 1] = st["beam"]
                filled = nd + 1
            restart = False
            # T310 expiry: radio link failure
            if st["t310"] >= 0 and nd >= st["t310"] + self.t310:
                self._rlf(st, nd, k_next)
                restart = True
            # end of a random access attempt for beam failure recovery
            elif bm is not None and st["bfr"] >= 0 and nd == st["bfr"]:
                b = st["bfr_beam"]
                v = s.beam_sinr(st["serving"], b, st["bfr_t0"] + 1, nd + 1).mean()
                if v >= self.q_lr:
                    self._log(nd, "bfr", st["serving"], beam=int(b), attempts=int(st["bfr_n"]))
                    st.update(beam=b, bstart=nd + 1, bfi=0, bfi_last=-1, bfr=-1, bfr_n=0)
                elif st["bfr_n"] >= bm.preamble_trans_max:
                    self._rlf(st, nd, k_next, reason="ra")
                    restart = True
                else:
                    b = self._best_beam(st["serving"], nd)
                    st.update(bfr=nd + self.ra_steps, bfr_n=st["bfr_n"] + 1, bfr_beam=b, bfr_t0=nd)
            # end of the execution (state 3): target SINR over the execution time
            elif st["exe"] >= 0 and nd == st["exe"]:
                tgt = st["target"]
                if bm is None:
                    m = self._window_mean(tgt, st["cmd"] + 1, nd, nd + 1, max(self.exe, 1))[0]
                else:
                    m = s.beam_sinr(tgt, st["tbeam"], st["cmd"] + 1, nd + 1).mean() if nd > st["cmd"] else \
                        s.beam_sinr(tgt, st["tbeam"], nd, nd + 1).mean()
                if m < self.q_out:
                    self._log(nd, "hof", st["serving"], tgt, "3")
                    restart = True
                else:
                    tos = nd - st["stay0"] if st["stay0"] >= 0 else -1
                    pp = bool(tos >= 0 and tgt == st["prev"] and tos < self.mts)
                    self._log(nd, "ho", st["serving"], tgt, None, tos=tos * DT if tos >= 0 else None,
                              pingpong=pp)
                    if tos >= 0:
                        self.tos.append((st["serving"], tos * DT))
                    st.update(prev=st["serving"], stay0=nd, serving=tgt, att=st["cmd"] + 1, cmd=-1, exe=-1,
                              target=-1, t310=-1, oos=0, ins=0, ttt={})
                    if bm is not None:
                        st.update(beam=st["tbeam"], bstart=st["att"], bfi=0, bfi_last=-1, bfr=-1, bfr_n=0)
                        self._fill(st, nd + 1, start=st["att"])
            # handover command
            if not restart and st["cmd"] >= 0 and nd == st["cmd"] and st["exe"] < 0:
                if st["t310"] >= 0:
                    self._log(nd, "hof", st["serving"], st["target"], "2", reason="t310")
                    if self.mode == "hotspot":
                        restart = True
                    else:
                        st.update(blocked=True, cmd=-1, target=-1, ttt={})
                else:
                    st["exe"] = nd + self.exe
                    if bm is not None:
                        st.update(tbeam=self._best_beam(st["target"], nd), bfr=-1, bfr_n=0, bfi=0, bfi_last=-1)
            if restart:
                st = self._restart(st, nd, k_next)
                rlm_done = bfd_done = nd
            # layer-3 instant
            if k_next < len(self.inst) and nd == int(self.inst[k_next]):
                k = k_next
                k_next += 1
                if st["cmd"] < 0 and st["exe"] < 0 and not st["blocked"]:
                    st["ttt"] = self._a3(k, st["serving"], st["ttt"], nd)
            # beam report: the gNB switches the serving beam
            if bm is not None and nd % self.rep_steps == 0 and st["exe"] < 0 and st["bfr"] < 0 and not restart:
                row = self.rep[min(nd // s.r_every, len(self.rep) - 1), self.col[st["serving"]]]
                if np.isfinite(row).any():
                    b = int(np.argmax(row))
                    if b != st["beam"] and row[b] > row[st["beam"]] + bm.switch_hysteresis_db:
                        self._log(nd, "beam", st["serving"], beam=b, previous=int(st["beam"]))
                        st.update(beam=b, bstart=nd + 1, bfi=0, bfi_last=-1)
            # time-to-trigger expiry: measurement report, preparation starts
            if st["ttt"] and st["cmd"] < 0 and st["exe"] < 0:
                due = [c for c, v in st["ttt"].items() if v + self.ttt <= nd]
                if due:
                    st["target"] = self._ttt_best({c: 0 for c in due}, k_next)
                    st["cmd"] = nd + self.prep
            # an event scheduled at this very step (zero delays) is handled in the next pass
            n = nd if (st["cmd"] == nd and st["exe"] < 0) or st["exe"] == nd else nd + 1
        if tr is not None and filled < T:
            tr["serving"][filled:] = st["serving"]
            tr["state"][filled:] = self._state(st)
            if bm is not None:
                tr["beam"][filled:] = st["beam"]
        return self

    def _t310(self, st, m, what):
        if what == "start":
            st["t310"] = m
        else:
            st["t310"] = -1
            st["blocked"] = False

    def _rlf(self, st, nd, k_next, reason=None):
        state = "2hof" if st["blocked"] else ("2" if (st["ttt"] or st["cmd"] >= 0) else "1")
        tgt = st["target"] if st["cmd"] >= 0 else (self._ttt_best(st["ttt"], k_next) if st["ttt"] else -1)
        kw = {} if reason is None else dict(reason=reason)
        self._log(nd, "rlf", st["serving"], tgt, state, **kw)
        if state == "2":
            self._log(nd, "hof", st["serving"], tgt, "2", reason="rlf" if reason is None else reason)

    def _state(self, st):
        if st["exe"] >= 0:
            return 3
        return 2 if (st["ttt"] or st["cmd"] >= 0) else 1

    # ---------------------------------------------------------------- #
    def _ttt_best(self, ttt, k_next):
        j = self.col
        return max(ttt, key=lambda c: self.L3[max(k_next - 1, 0), j[c]])

    def _a3(self, k, serving, ttt, n):
        row = self.L3[k]
        js = self.col.get(serving)
        mp = row[js] if js is not None else -np.inf
        ocp = self.cio[js] if js is not None else 0.0
        ho = self.ho
        if ho.event == "A3":
            cond = row + self.cio - ho.hysteresis_db > mp + ocp + ho.a3_offset_db
        else:
            t1, t2 = ho.a5_thresholds
            cond = (mp + ho.hysteresis_db < t1) & (row + self.cio - ho.hysteresis_db > t2)
        cond &= np.isfinite(row)
        if js is not None:
            cond[js] = False
        out = {}
        for j in np.where(cond)[0]:
            c = int(self.cells[j])
            out[c] = ttt.get(c, n)
        return out

    def _rlm_scan(self, st, n0, n1):
        """First T310 start (T310 not running) or stop (running) in [n0, n1);
        updates the consecutive out-of-sync / in-sync counters."""
        rlm = self.rlm
        c, att = st["serving"], st["att"]
        mo = self._window_mean(c, att, n0, n1, self.w_out) < self.q_out
        mi = self._window_mean(c, att, n0, n1, self.w_in) > self.q_in
        if st["t310"] < 0 and rlm.n310 <= 1:
            i = np.flatnonzero(mo)
            st["oos"] = st["ins"] = 0
            return (n0 + int(i[0]), "start") if len(i) else None
        if st["t310"] >= 0 and rlm.n311 <= 1:
            i = np.flatnonzero(mi)
            st["oos"] = st["ins"] = 0
            return (n0 + int(i[0]), "stop") if len(i) else None
        for j in np.flatnonzero(mo | mi):
            if mo[j]:
                st["oos"], st["ins"] = st["oos"] + 1, 0
                if st["t310"] < 0 and st["oos"] >= rlm.n310:
                    st["oos"] = 0
                    return n0 + int(j), "start"
            else:
                st["oos"], st["ins"] = 0, st["ins"] + 1
                if st["t310"] >= 0 and st["ins"] >= rlm.n311:
                    st["ins"] = 0
                    return n0 + int(j), "stop"
        return None

    def _bfd_scan(self, st, n0, n1):
        """Beam failure instances at the BFD indication steps in [n0, n1)
        (served-beam SINR over the BFD window below Qout,LR; the window does
        not reach back before the attachment or the last beam change). Updates
        BFI_COUNTER and the detection timer; returns the step where
        BFI_COUNTER reaches beamFailureInstanceMaxCount, or None."""
        p = self.bfd_steps
        m0 = -(-n0 // p) * p
        if m0 >= n1:
            return None
        lo = max(st["att"], st["bstart"])
        wm = self._window_mean(st["serving"], lo, m0, n1, self.w_bfd)[::p]
        for i in np.flatnonzero(wm < self.q_lr):
            m = m0 + int(i) * p
            if st["bfi"] > 0 and m - st["bfi_last"] >= self.bfd_timer:
                st["bfi"] = 0                                   # beamFailureDetectionTimer expired
            st["bfi"] += 1
            st["bfi_last"] = m
            if st["bfi"] >= self.bm.bfi_max_count:
                st["bfi"] = 0
                return m
        return None

    def _fresh_measurements(self, n, k_next):
        """After a failure the UE starts afresh (TR 36.839: the UE is removed
        and a new one generated): L1 windows and the layer-3 filter of the
        instants from ``k_next`` on only use samples taken after step ``n``,
        until the filter has forgotten its start."""
        r = self.s.r_every
        k1 = min(len(self.inst), k_next + self.fresh_h)
        if k_next >= k1:
            return
        j0 = n // r + 1
        j1 = min(len(self.rs), int(self.inst[k1 - 1]) // r + 1)
        rows = np.full((k1 - k_next,) + self.L3.shape[1:], -np.inf)
        if j1 > j0:
            l1 = _sliding_l1(self.rs[j0:j1], self.z[j0:j1] * self.scale, self.w_l1)
            if self.bm is not None:
                l1 = consolidate_beams(l1, self.bm.n_average, self.bm.abs_thresh_dbm)
            j = self.inst[k_next:k1] // r - j0
            ok = j >= 0
            rows[ok] = l1[j[ok]]
        a = self.ho.filter_a
        prev = np.full(self.L3.shape[1], -np.inf)
        for i in range(len(rows)):
            x = rows[i]
            fin = np.isfinite(x)
            upd = fin & np.isfinite(prev)
            new = fin & ~np.isfinite(prev)
            prev[upd] = (1 - a) * prev[upd] + a * x[upd]
            prev[new] = x[new]
            prev[~fin] = -np.inf
            self.L3[k_next + i] = prev

    def _restart(self, st, n, k_next):
        """A new call after a failure: the UE selects its strongest cell
        (:meth:`_select`), attaches at the next step and measures afresh."""
        self._fresh_measurements(n, k_next)
        c, b = self._select(n + 1)
        return dict(serving=c, att=n + 1, t310=-1, oos=0, ins=0, ttt={}, cmd=-1, exe=-1, target=-1,
                    blocked=False, prev=-1, stay0=-1, beam=b, bstart=n + 1, bfi=0, bfi_last=-1, bfr=-1, bfr_n=0,
                    bfr_beam=0, bfr_t0=-1, tbeam=0)


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

@dataclass
class MobilityResult:
    """Events of one handover configuration over all user slots.

    ``events`` are dicts with ``t`` (s), ``ue`` (slot), ``kind`` (``"ho"``
    successful handover, ``"hof"`` handover failure, ``"rlf"`` radio link
    failure), ``src`` / ``dst`` cells, ``state`` (HOF: ``"2"`` or ``"3"``;
    RLF: ``"1"``, ``"2"`` or ``"2hof"``, the RLF after a state-2 handover
    failure of the large-area model), and for handovers the time of stay in
    the source cell (``tos``, s, if the stay began with a handover) and the
    ``pingpong`` flag. ``time_s`` is the total UE time; ``layers`` the layer
    of every cell. Rates count the handover types in ``log_types`` (``None``:
    all), e.g. only macro-pico and pico-macro in the TR 36.839 hotspot."""

    name: str
    events: list
    time_s: float
    layers: list
    log_types: tuple | None = None
    tos: list = field(default_factory=list)
    traces: list = field(default_factory=list)

    def ho_type(self, e) -> str:
        if e["dst"] is None or e["dst"] < 0:
            return f"{self.layers[e['src']]}-?"
        return f"{self.layers[e['src']]}-{self.layers[e['dst']]}"

    def _sel(self, kind, types=None, state=None):
        types = types if types is not None else self.log_types
        out = []
        for e in self.events:
            if e["kind"] != kind:
                continue
            if types is not None and kind != "rlf" and self.ho_type(e) not in types:
                continue
            if state is not None and e["state"] != state:
                continue
            out.append(e)
        return out

    def n_ho(self, types=None) -> int:
        return len(self._sel("ho", types))

    def n_hof(self, types=None, state=None) -> int:
        return len(self._sel("hof", types, state))

    def hof_rate(self, types=None, state=None) -> float:
        """Handover failure rate in percent (TR 36.839 Definition 4):
        failures / (failures + successful handovers); ``state`` counts the
        failures of one state only."""
        att = self.n_hof(types) + self.n_ho(types)
        return 100.0 * self.n_hof(types, state) / att if att else float("nan")

    def pingpong_rate(self, types=None) -> float:
        """Ping-pongs per successful handover in percent (Definition 6)."""
        ho = self._sel("ho", types)
        return 100.0 * sum(e["pingpong"] for e in ho) / len(ho) if ho else float("nan")

    def rlf_per_ue_s(self, state=None) -> float:
        return len(self._sel("rlf", None, state)) / self.time_s

    def ho_per_ue_s(self, types=None) -> float:
        return self.n_ho(types) / self.time_s

    def hof_per_ue_s(self, types=None, state=None) -> float:
        return self.n_hof(types, state) / self.time_s

    def short_tos(self, mts: float = 1.0, types=None) -> int:
        return sum(1 for e in self._sel("ho", types) if e["tos"] is not None and e["tos"] < mts)

    def short_tos_rate(self, mts: float = 1.0, types=None) -> float:
        """Short times of stay (ToS < MTS) per successful handover in percent
        (TR 36.839 Definition 10)."""
        n = self.n_ho(types)
        return 100.0 * self.short_tos(mts, types) / n if n else float("nan")

    def short_tos_per_ue_s(self, mts: float = 1.0, types=None) -> float:
        return self.short_tos(mts, types) / self.time_s

    def tos_cdf(self, layer=None):
        """Sorted times of stay (s) of stays that began and ended with a
        successful handover, optionally in cells of one ``layer``."""
        v = [t for c, t in self.tos if layer is None or self.layers[c] == layer]
        return np.sort(np.asarray(v, float))

    def n_events(self, kind: str) -> int:
        """Number of events of one kind: ``"ho"``, ``"hof"``, ``"rlf"``, and with
        beams ``"beam"`` (serving-beam switch), ``"bf"`` (beam failure
        detected), ``"bfr"`` (recovered by random access)."""
        return sum(1 for e in self.events if e["kind"] == kind)

    def beam_switch_per_ue_s(self) -> float:
        return self.n_events("beam") / self.time_s

    def beam_failure_per_ue_s(self) -> float:
        return self.n_events("bf") / self.time_s

    def bfr_success_rate(self) -> float:
        """Recovered beam failures in % of the detected ones (the others end
        in a radio link failure, a handover or the end of the slot)."""
        n = self.n_events("bf")
        return 100.0 * self.n_events("bfr") / n if n else float("nan")

    def rlf_reasons(self) -> dict:
        """Radio link failures by cause: ``"t310"`` (T310 expiry) and ``"ra"``
        (random access problem after a failed beam recovery)."""
        out = {"t310": 0, "ra": 0}
        for e in self.events:
            if e["kind"] == "rlf":
                out[e.get("reason") or "t310"] += 1
        return out

    def summary(self) -> dict:
        types = sorted({self.ho_type(e) for e in self.events if e["kind"] in ("ho", "hof")})
        if self.log_types is not None:
            types = [t for t in types if t in self.log_types]
        per = {t: dict(ho=self.n_ho((t,)), hof=self.n_hof((t,)), hof_rate=round(self.hof_rate((t,)), 3))
               for t in types}
        return dict(name=self.name, ue_time_s=round(self.time_s, 1), ho=self.n_ho(), hof=self.n_hof(),
                    hof_rate=round(self.hof_rate(), 3), hof_rate_state2=round(self.hof_rate(state="2"), 3),
                    hof_rate_state3=round(self.hof_rate(state="3"), 3),
                    pingpong_rate=round(self.pingpong_rate(), 3), rlf_per_ue_s=self.rlf_per_ue_s(),
                    ho_per_ue_s=self.ho_per_ue_s(), short_tos_rate=round(self.short_tos_rate(), 3),
                    types=per, **({} if not any(e["kind"] in ("beam", "bf") for e in self.events) else dict(
                        beam_switch_per_ue_s=self.beam_switch_per_ue_s(),
                        beam_failure_per_ue_s=self.beam_failure_per_ue_s(),
                        bfr_success_rate=round(self.bfr_success_rate(), 3), rlf_reasons=self.rlf_reasons())))


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #

class MobilitySimulation:
    """Users moving through ``net`` with one or more handover configurations.

    ``handover``: a :class:`Handover`, a list of them or a dict name ->
    Handover; every configuration runs on the same channel realisations.
    ``mobility``: :class:`Hotspot`, :class:`WrapAround` or :class:`Path`
    (default: wrap-around if the network has it). ``propagation``: an object
    with ``coupling_db(xy, h_ue) -> (N, C)`` (default :class:`HetNet36814`
    for TR 36.814 networks such as :func:`network_36839`, otherwise
    :class:`NetworkPropagation`). ``beams``: :class:`Beams` for NR SSB beam
    sweeping, beam management and beam failure recovery (``None``: cell-level
    signals, as in LTE). ``fading``: a :class:`TapFading`, a profile name
    (``"ETU"``, ``"TDL-C"`` ...) or ``None`` (large scale only). ``n_ues``
    user slots of ``duration`` s each move at
    ``speed_kmh``. ``mode="hotspot"`` removes a UE after any handover
    failure or radio link failure (a new call starts, TR 36.839 clause 5.3.2);
    ``"large-area"`` keeps it after a state-2 handover failure with T310
    running until Qin or radio link failure (clause 5.4.1). Fast fading is
    simulated for the ``tracked`` strongest cells of each trajectory (the
    other cells count at their mean power); the large scale is evaluated
    every ``ls_spacing`` m and interpolated."""

    def __init__(self, net: Network, handover=None, mobility=None, propagation=None,
                 speed_kmh: float = 30.0, duration: float = 60.0, n_ues: int = 20,
                 rlm: RadioLinkMonitoring | None = None, fading="ETU", n_rx: int = 2,
                 mode: str = "large-area", log_types=None, tracked: int = 8, track_margin: float = 2.0,
                 ls_spacing: float = 1.0, ue_height: float = 1.5, subcarrier_spacing: float = 15e3,
                 subcarriers: int | None = None, beams: Beams | None = None, seed: int | None = 0,
                 trace: int = 0):
        if mode not in ("hotspot", "large-area"):
            raise ValueError("mode must be 'hotspot' or 'large-area'")
        require_one_carrier(net, "MobilitySimulation")
        self.net = net
        if handover is None:
            handover = Handover()
        if isinstance(handover, Handover):
            handover = {handover.name or "default": handover}
        elif isinstance(handover, (list, tuple)):
            handover = {(h.name or f"config {i + 1}"): h for i, h in enumerate(handover)}
        self.handover = dict(handover)
        rps = {h.rsrp_period for h in self.handover.values()}
        if len(rps) != 1:
            raise ValueError("all handover configurations must share rsrp_period")
        self.rsrp_period = rps.pop()
        self.mobility = mobility if mobility is not None else WrapAround(net)
        if propagation is None:
            if all(c.scenario == "36.814" for c in net.cells):
                propagation = HetNet36814(net, seed=seed)
            else:
                propagation = NetworkPropagation(net, seed=seed)
        self.propagation = propagation
        self.beams = beams
        self.speed = float(speed_kmh) / 3.6
        self.duration = float(duration)
        self.n_ues = int(n_ues)
        self.rlm = rlm or RadioLinkMonitoring()
        if isinstance(fading, str):
            fading = TapFading(fading, n_rx=n_rx, subcarrier_spacing=subcarrier_spacing)
        self.fading = fading
        self.n_rx = int(n_rx) if fading is None else fading.n_rx
        self.mode = mode
        self.log_types = tuple(log_types) if log_types is not None else None
        self.tracked = int(tracked)
        self.track_margin = float(track_margin)
        self.ls_spacing = float(ls_spacing)
        self.ue_height = float(ue_height)
        self.subcarrier_spacing = float(subcarrier_spacing)
        bw = net.cells[0].bandwidth
        nsc = subcarriers or int(round(0.9 * bw / subcarrier_spacing))
        self.occupancy = nsc * subcarrier_spacing / bw
        self.noise_re_dbm = thermal_noise_dbm(subcarrier_spacing, net.ue_noise_figure_db)
        self.seed = seed
        self.trace = int(trace)

    def run(self):
        """Simulate every user slot; returns a :class:`MobilityResult` (one
        configuration) or a dict name -> result."""
        T = int(round(self.duration / DT))
        layers = [c.layer for c in self.net.cells]
        out = {k: MobilityResult(k, [], 0.0, layers, self.log_types) for k in self.handover}
        base = 0 if self.seed is None else int(self.seed)
        for u in range(self.n_ues):
            rng_t = np.random.default_rng([base, u, 0])
            rng_f = np.random.default_rng([base, u, 1])
            rng_e = np.random.default_rng([base, u, 2])
            xy = self.mobility.trajectory(self.speed, T, DT, rng_t)
            slot = _Slot(self, xy, rng_f)
            r = slot.r_every
            shape = ((T + r - 1) // r, len(slot.tracked))
            if self.beams is not None:
                shape += (self.beams.n_beams,)
            z = rng_e.standard_normal(shape)
            for name, ho in self.handover.items():
                w = 1 if ho.error_per_sample else max(1, int(round(ho.l1_window / ho.rsrp_period)))
                m = _Machine(slot, ho, self.rlm, self.mode, z, ho.meas_error_db * math.sqrt(w),
                             trace=u < self.trace).run()
                res = out[name]
                for e in m.events:
                    e["ue"] = u
                    res.events.append(e)
                res.tos.extend(m.tos)
                res.time_s += T * DT
                if m.trace is not None:
                    tr = dict(m.trace)
                    tr.update(xy=xy, cells=slot.tracked, l3=m.L3, l3_steps=m.inst,
                              sinr={int(c): slot.sinr(c) for c in np.unique(tr["serving"]) if c >= 0},
                              events=[e for e in m.events])
                    if self.beams is not None:
                        tr["served_sinr"] = m.served.copy()
                    res.traces.append(tr)
        return out if len(out) > 1 else next(iter(out.values()))


# --------------------------------------------------------------------------- #
# TR 36.839 calibration
# --------------------------------------------------------------------------- #

_REF = None


def reference_36839() -> dict:
    """The TR 36.839 calibration data (``data/mobility_36839.json``, built by
    ``tools/extract_36839_calibration.py`` from TR 36.839 V11.1.0 and the
    RAN2 workbooks R2-116122 and R2-121706)."""
    global _REF
    if _REF is None:
        with resources.files("propagon.data").joinpath("mobility_36839.json").open() as fh:
            _REF = json.load(fh)
    return _REF


def _company_range(companies: dict, getter):
    vals = []
    for v in companies.values():
        try:
            x = getter(v)
        except (KeyError, IndexError, TypeError):
            continue
        if x is not None and np.isfinite(x):
            vals.append(float(x))
    return (min(vals), max(vals), len(vals)) if vals else (float("nan"), float("nan"), 0)


@dataclass
class Calibration36839:
    """Propagon against the TR 36.839 calibration: ``rows`` of dicts with the
    metric, configuration, Propagon's value, the 3GPP average and the
    company minimum / maximum (and count)."""

    case: str
    rows: list
    results: dict
    info: dict = field(default_factory=dict)

    def within_range(self, metric: str | None = None) -> float:
        """Share of rows (with company data; one metric or all) where Propagon
        lies within the company range."""
        ok = [r["min"] <= r["propagon"] <= r["max"] for r in self.rows
              if r["n"] > 0 and np.isfinite(r["propagon"]) and (metric is None or r["metric"] == metric)]
        return float(np.mean(ok)) if ok else float("nan")

    def table(self) -> str:
        lines = [f"{'metric':<22}{'config':<16}{'Propagon':>10} {'3GPP avg':>10} {'min':>10} {'max':>10}"]
        for r in self.rows:
            lines.append(f"{r['metric']:<22}{r['config']:<16}{r['propagon']:>10.4g} {r['average']:>10.4g}"
                         f" {r['min']:>10.4g} {r['max']:>10.4g}")
        return "\n".join(lines)


def calibrate_36839(case: str = "hotspot", sets=(1, 2, 3, 4, 5), speeds=(3, 30, 60, 120), n_ues: int = 40,
                    duration: float | dict = 120.0, seed: int = 0, fading="ETU", **kw) -> Calibration36839:
    """Rebuild the TR 36.839 HetNet mobility calibration and compare it with
    the 3GPP company results.

    ``case="hotspot"`` (clause 5.3: one pico at 0.5 ISD on the boresight of a
    macro cell, UEs bouncing in a 200 m circle around it, removed after any
    failure, macro-macro handovers simulated but not counted): handover
    failure rate (overall, state 2, state 3), ping-pong rate and RLFs per UE
    per second for every set of Table 5.3.2.1 and every speed.
    ``case="large-area"`` or ``"macro-only"`` (clause 5.4.5: 57 picos at the
    site-border midpoints or none, wrap-around straight lines, 30 km/h, set
    3): handover failure rate per handover type, successful handovers per UE
    per second, short time-of-stay rate and RLFs per UE per second.
    ``duration`` may map a speed to the slot duration (s)."""
    ref = reference_36839()
    if case == "hotspot":
        net = network_36839("hotspot")
        pico = net.cells_in("pico")[0]
        mob = Hotspot(net.cells[pico].position[:2], 100.0)
        hos = {f"Set {k}": Handover.set_36839(k) for k in sets}
        hot = ref["hotspot"]
        rows, results = [], {}
        for v in speeds:
            dur = duration[v] if isinstance(duration, dict) else duration
            sim = MobilitySimulation(net, hos, mob, speed_kmh=v, duration=dur, n_ues=n_ues, fading=fading,
                                     mode="hotspot", log_types=("macro-pico", "pico-macro"), seed=seed, **kw)
            res = sim.run()
            if not isinstance(res, dict):
                res = {next(iter(hos)): res}
            results[v] = res
            si = SPEEDS_36839.index(v)
            for k in sets:
                r = res[f"Set {k}"]
                for metric, value, avg, comps, get in (
                        ("HOF rate overall %", r.hof_rate(), hot["tr_tables"]["hof_rate_pct"]["overall"][si][k - 1],
                         hot["hof_rate_pct"]["companies"], lambda c: c["overall"][si][k - 1]),
                        ("HOF rate state 2 %", r.hof_rate(state="2"), hot["tr_tables"]["hof_rate_pct"]["2"][si][k - 1],
                         hot["hof_rate_pct"]["companies"], lambda c: c["2"][si][k - 1]),
                        ("HOF rate state 3 %", r.hof_rate(state="3"), hot["tr_tables"]["hof_rate_pct"]["3"][si][k - 1],
                         hot["hof_rate_pct"]["companies"], lambda c: c["3"][si][k - 1]),
                        ("ping-pong rate %", r.pingpong_rate(), hot["tr_tables"]["pingpong_rate_pct"][si][k - 1],
                         hot["pingpong_rate_pct"]["companies"], lambda c: c["all"][si][k - 1]),
                        ("RLF/UE/s state 1", r.rlf_per_ue_s("1"), hot["tr_tables"]["rlf_per_ue_s"]["1"][si][k - 1],
                         hot["rlf_per_ue_s"]["companies"], lambda c: c["1"][si][k - 1]),
                        ("RLF/UE/s state 2", r.rlf_per_ue_s("2"), hot["tr_tables"]["rlf_per_ue_s"]["2"][si][k - 1],
                         hot["rlf_per_ue_s"]["companies"], lambda c: c["2"][si][k - 1])):
                    lo, hi, nc = _company_range(comps, get)
                    rows.append(dict(metric=metric, config=f"Set {k}, {v} km/h", set=k, speed=v,
                                     propagon=float(value), average=float(avg), min=lo, max=hi, n=nc,
                                     n_ho=r.n_ho(), n_hof=r.n_hof()))
        return Calibration36839(case, rows, results, dict(n_ues=n_ues, duration=duration, seed=seed))
    if case not in ("large-area", "macro-only"):
        raise ValueError("case must be 'hotspot', 'large-area' or 'macro-only'")
    net = network_36839(case)
    k = 3
    ho = Handover.set_36839(k)
    v = 30
    dur = duration[v] if isinstance(duration, dict) else duration
    sim = MobilitySimulation(net, ho, WrapAround(net), speed_kmh=v, duration=dur, n_ues=n_ues, fading=fading,
                             mode="large-area", seed=seed, **kw)
    r = sim.run()
    lar = ref["large_area"]
    tag = "hetnet" if case == "large-area" else "macro_only"
    trt = lar["tr_tables"]
    comps = lar["companies"]
    types = ("macro-pico", "pico-macro", "macro-macro", "pico-pico", "overall") if tag == "hetnet" \
        else ("macro-macro",)
    rows = []
    for t in types:
        sel = None if t == "overall" else (t,)
        key = t if tag == "hetnet" else "macro-macro"
        for metric, value, avg, get in (
                ("HOF rate %", r.hof_rate(sel), trt["ho"][tag]["hof_rate_pct"]["total"][key],
                 lambda c: c[tag]["hof_rate_pct"]["total"][key]),
                ("HOF rate state 2 %", r.hof_rate(sel, "2"), trt["ho"][tag]["hof_rate_pct"]["state2"][key],
                 lambda c: c[tag]["hof_rate_pct"]["state2"][key]),
                ("HOF rate state 3 %", r.hof_rate(sel, "3"), trt["ho"][tag]["hof_rate_pct"]["state3"][key],
                 lambda c: c[tag]["hof_rate_pct"]["state3"][key]),
                ("HO/UE/s", r.ho_per_ue_s(sel), trt["ho"][tag]["ho_per_ue_s"]["total"][key],
                 lambda c: c[tag]["ho_per_ue_s"]["total"][key]),
                ("HOF/UE/s", r.hof_per_ue_s(sel), trt["ho"][tag]["hof_per_ue_s"]["total"][key],
                 lambda c: c[tag]["hof_per_ue_s"]["total"][key])):
            lo, hi, nc = _company_range(comps, get)
            rows.append(dict(metric=metric, config=f"{t}", type=t, propagon=float(value), average=float(avg),
                             min=lo, max=hi, n=nc, n_ho=r.n_ho(sel), n_hof=r.n_hof(sel)))
    for metric, value, avg, get in (
            ("short ToS rate %", r.short_tos_rate(), trt["short_tos_rate_pct"][tag],
             lambda c: c["short_tos"]["short_tos_rate_pct"][tag]),
            ("short ToS/UE/s", r.short_tos_per_ue_s(), trt["short_tos_per_ue_s"][tag],
             lambda c: c["short_tos"]["short_tos_per_ue_s"][tag]),
            ("RLF/UE/s", r.rlf_per_ue_s(), trt["rlf_per_ue_s"][tag]["overall"],
             lambda c: c["rlf_per_ue_s"][tag]["overall"]),
            ("RLF/UE/s state 2 HOF", r.rlf_per_ue_s("2hof"), trt["rlf_per_ue_s"][tag]["state2_hof"],
             lambda c: c["rlf_per_ue_s"][tag]["state2_hof"])):
        lo, hi, nc = _company_range(comps, get)
        rows.append(dict(metric=metric, config="overall", type="overall", propagon=float(value),
                         average=float(avg), min=lo, max=hi, n=nc, n_ho=r.n_ho(), n_hof=r.n_hof()))
    return Calibration36839(case, rows, {f"Set {k}": r}, dict(n_ues=n_ues, duration=duration, seed=seed))


SPEEDS_36839 = (3, 30, 60, 120)
