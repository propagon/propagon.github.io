"""ISAC networks: drone (UAV) sensing by gNB monostatic sensing (TR 38.765).

The 3GPP Rel-20 study on NR integrated sensing and communication, TR 38.765
V20.0.0, evaluated whether a macro network can detect and locate small UAVs
with its own sensing signals: every TRP transmits a sensing reference signal
and receives the echoes at the same time (monostatic sensing), and the
network fuses what one, several or all TRPs see. This module rebuilds that
evaluation:

* deployment (Table A-1): UMa-AV, 7 sites with 3 sectors (no wrap-around),
  ISD 500 m, BS height 25 m, 4 or 4.9 GHz, 100 MHz at 30 kHz, BS antenna
  configuration A (8, 8, 2, 1, 1; 4, 8) with (0.5, 0.8) wavelength spacing,
  M.2412 element pattern, no or 102 degree electrical tilt, 52 or 37 dBm,
  5 dB noise figure, self-interference as additive noise of -94 + X dBm in
  100 MHz; inter-site and co-site interference not modelled (as the table);
* targets: N small UAVs (0.3 x 0.4 x 0.2 m, RCS model 1) per sector of the
  centre site, uniform in the sector at 25 to 300 m, horizontal speed
  uniform 0 to 180 km/h in a random direction, at least 10 m from a BS and
  from each other;
* channels: the TR 38.901 Clause 7.9 target channels of
  :class:`propagon.isac.ISACSimulation` with the TRP-UAV links of TR 36.777
  Clause B.1.3 (:mod:`propagon.scenarios.tr36777`), path dropping at
  -40 dB (coupling option 2). The background channel is static in the
  baseline configurations ("clutter mobility: No"); the receiver removes the
  zero-Doppler component (moving target indication), which cancels a static
  background exactly, so it is not generated;
* sensing signal (the T/F mapping is up to the companies): one sensing
  symbol every ``period_symbols`` OFDM symbols over the CPI, on every
  ``comb``-th subcarrier, the TRP's power spread over the sensing REs of the
  symbol; one wide Tx beam ("1x1"): by default an ideal 120 x 90 degree
  quasi-omni sector beam (as LGE and InterDigital), or one element or one
  TXRU sub-array (``tx_beam``);
* receiver: per TXRU port (64 ports: 4 x 8 sub-arrays of 2 elements, two
  polarizations) range-Doppler maps with Hann windows (the 2D FFT of the TR
  38.901 channel, whose path delays are fixed within the CPI as in Clause 7.5
  Step 11, computed in closed form per path), moving target indication
  (zero Doppler removed), detection on 2x oversampled DFT beams with a
  threshold for a design false-alarm rate per drop (noise level known),
  angles by Bartlett search over the port manifold. With 4 vertical TXRUs
  1.6 wavelengths apart the elevation is ambiguous: every candidate
  direction is kept, those outside the sensing area are dropped
  (``coverage_prior``), and the candidates are ranked by how close the RCS
  they imply is to the small-UAV RCS (``alias="rcs"``; ``"mainlobe"`` ranks
  by two-way gain). A point-target test (share of the port power that one
  direction explains, ``coherence_min``) rejects returns smeared over
  angle, detections of one TRP are clustered within ``cluster_m``, and a
  multipath gate drops a weaker object right behind a stronger one in the
  same direction (``ghost_db``, ``ghost_m``, ``ghost_deg``: the LOS-NLOS
  ghosts of the 38.901 target channel);
* fusion (TRP selection options 1 to 3): every TRP reports objects; with
  several TRPs an object needs ``min_trps`` votes (default 2) within
  ``merge_m``, its position is the SNR-weighted mean of the votes and its
  velocity the least-squares fit of the radial velocities with the Doppler
  ambiguity enumerated (3D with three or more TRPs, horizontal with two,
  radial with one);
* metrics (Clause 4.1): horizontal and vertical position error and velocity
  error at 90 %, missed-detection probability, false-alarm probabilities of
  type 1 (drops without targets) and type 2 (per drop with detected objects,
  the TR's formula); association nearest-first, one to one, within
  ``gate_m`` = 10 m (the most common choice in R1-2601669).

The companies' results (R1-2601668, 21 sources, sheets Baseline 1, Baseline 2
and Other configurations) are in ``data/isac_38765.json``
(``tools/extract_38765_results.py``); :func:`reference_38765` reads them.
"""
from __future__ import annotations

import functools
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..geometry import SPEED_OF_LIGHT, rotation_matrix, unit_vector

C = SPEED_OF_LIGHT
DATA = Path(__file__).resolve().parent.parent / "data" / "isac_38765.json"
WINDOWS = {"hann": (0.5, 0.5),                                    # cosine-sum coefficients
           "blackman-harris": (0.35875, 0.48829, 0.14128, 0.01168)}
_LOBE = 8                                      # bins kept around a path's peak (main lobe +-4)
_PROC_DB = -7.5                                # window and beam-grid losses of the peak power (implied RCS)


def sigma_m_uav(kind: str = "uav-small") -> float:
    """Mean RCS of a UAV kind (TR 38.901 Table 7.9.2.1-1) [dBsm]."""
    from ..isac import sigma_m_dbsm
    return sigma_m_dbsm(kind)


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass
class SensingConfig:
    """Evaluation assumptions of TR 38.765 Table A-1 plus the parameters the
    TR leaves to the companies. Defaults: baseline configuration 1 (52 dBm),
    4 GHz, no electrical tilt, no self-interference, 40 ms CPI with one
    comb-2 sensing symbol per slot (7.1 % of the resources), one TRP per
    target (option 1)."""

    fc: float = 4e9
    bandwidth: float = 100e6
    scs: float = 30e3
    n_prb: int = 273
    power_dbm: float = 52.0
    noise_figure_db: float = 5.0
    si_x_db: float | None = None          # self-interference -94 + X dBm in 100 MHz (None: not modelled)
    cpi_ms: float = 40.0
    period_symbols: int = 14              # one sensing symbol every ... OFDM symbols (14: one per slot)
    comb: int = 2                         # sensing RS on every comb-th subcarrier
    tilt: float | None = None             # electrical tilt, GCS zenith degrees (None: option 1, no tilt)
    trp_selection: str = "single"         # "single" (option 1), "multiple" (option 2), "all" (option 3)
    tx_beam: str = "quasi-omni"           # wide Tx beam: "element" (one +45 degree element), "txru" (TXRU
                                          # port 0) or "quasi-omni" (ideal 120 x 90 degree beam, LGE / IDCC)
    window: str = "hann"                  # range and Doppler window: "hann" or "blackman-harris"
    beam_oversampling: int = 2            # receive DFT beams per TXRU dimension (detection)
    p_fa_drop: float = 0.01               # design probability of a noise false alarm in a drop
    alias: str = "rcs"                    # elevation alias choice: "rcs" (implied RCS) or "mainlobe"
    cluster_m: float = 20.0               # per-TRP clustering of detected points into objects
    max_peaks: int = 64                   # strongest range-Doppler peaks estimated per TRP
    coverage_prior: bool = True           # keep candidate positions inside the sensing area only
    coverage_margin_m: float = 10.0
    coherence_min: float | None = 0.95    # point-target test: share of the port power from one direction
    ghost_db: float | None = 10.0         # multipath gate (None: off): weaker by ..., behind by up to
    ghost_m: float = 100.0                #   ghost_m, within ghost_deg of a stronger object of the TRP
    ghost_deg: float = 5.0
    min_trps: int | None = None           # fusion vote (None: 1 for a single TRP, 2 otherwise)
    merge_m: float = 10.0
    gate_m: float = 10.0
    max_range_m: float = 1000.0
    isd: float = 500.0
    h_bs: float = 25.0
    targets_per_sector: int = 5
    height_range: tuple = (25.0, 300.0)
    v_max_kmh: float = 180.0
    min_distance_m: float = 10.0
    scenario: str = "UMa"
    coupling: str = "option2"

    def __post_init__(self):
        if self.trp_selection not in ("single", "multiple", "all"):
            raise ValueError("trp_selection must be 'single', 'multiple' or 'all'")
        if self.tx_beam not in ("element", "txru", "quasi-omni"):
            raise ValueError("tx_beam must be 'element', 'txru' or 'quasi-omni'")
        if self.window not in WINDOWS:
            raise ValueError(f"window must be one of {sorted(WINDOWS)}")
        if self.alias not in ("rcs", "mainlobe"):
            raise ValueError("alias must be 'rcs' or 'mainlobe'")

    # derived quantities
    @property
    def symbol_s(self) -> float:
        return 1.0 / self.scs * (1 + 144 / 2048)    # OFDM symbol with normal CP (average)

    @property
    def slot_s(self) -> float:
        return 1e-3 * 15e3 / self.scs

    @property
    def t_sense(self) -> float:
        """Time between sensing symbols [s]."""
        return self.slot_s * self.period_symbols / 14.0

    @property
    def n_symbols(self) -> int:
        return max(2, int(round(self.cpi_ms * 1e-3 / self.t_sense)))

    @property
    def n_sub(self) -> int:
        return (12 * self.n_prb) // self.comb

    @property
    def resource_ratio(self) -> float:
        """Sensing resource ratio, option 1 (REs of the sensing symbols over all REs)."""
        return 1.0 / self.period_symbols

    @property
    def range_bin_m(self) -> float:
        return C / (2 * self.n_sub * self.comb * self.scs)

    @property
    def velocity_bin(self) -> float:
        return C / self.fc / (2 * self.n_symbols * self.t_sense)

    @property
    def max_radial_speed(self) -> float:
        """Unambiguous radial speed +- [m/s]."""
        return C / self.fc / (4 * self.t_sense)

    @property
    def noise_re_mw(self) -> float:
        """Thermal noise plus self-interference per RE and receive port [mW]."""
        n = 10 ** ((-174.0 + 10 * math.log10(self.scs) + self.noise_figure_db) / 10)
        if self.si_x_db is not None:
            n += 10 ** ((-94.0 + self.si_x_db - 10 * math.log10(self.bandwidth / self.scs)) / 10)
        return n

    @property
    def p_re_mw(self) -> float:
        return 10 ** (self.power_dbm / 10) / self.n_sub

    def votes(self) -> int:
        return int(self.min_trps if self.min_trps is not None else (1 if self.trp_selection == "single" else 2))


BASELINE_1 = SensingConfig()
BASELINE_2 = SensingConfig(power_dbm=37.0)


# --------------------------------------------------------------------------- #
# deployment and targets
# --------------------------------------------------------------------------- #
def uav_network(cfg: SensingConfig = BASELINE_1):
    """The TR 38.765 deployment: 7 sites x 3 sectors (azimuths 30, 150, 270
    degrees; sector areas = the clover-leaf hexagons of radius ISD / 3), no
    wrap-around."""
    from .network import Network
    return Network.hexagonal(isd=cfg.isd, n_rings=1, sectors=3, h_bs=cfg.h_bs, scenario=cfg.scenario,
                             fc=cfg.fc, bandwidth=cfg.bandwidth, power_dbm=cfg.power_dbm, wrap_around=False,
                             rotation=30.0, bs_noise_figure_db=cfg.noise_figure_db)


def centre_cells(net) -> list:
    """The three cells (sectors) of the centre site."""
    site0 = int(np.argmin(np.linalg.norm(net.positions[:, :2], axis=1)))
    s = net.cells[site0].site
    return [i for i, c in enumerate(net.cells) if c.site == s]


def selected_trps(net, cfg: SensingConfig) -> list:
    """TRPs whose channels contain the targets: the centre site's sectors
    (option 1: every target in its own sector's TRP only), the centre site's
    sectors plus the sector of every neighbouring site that points most
    directly at the centre site (option 2, 9 TRPs), or all TRPs (option 3)."""
    centre = centre_cells(net)
    if cfg.trp_selection == "single":
        return centre
    if cfg.trp_selection == "all":
        return list(range(net.n_cells))
    o = net.cells[centre[0]].position[:2]
    out = list(centre)
    for s in sorted({c.site for c in net.cells} - {net.cells[centre[0]].site}):
        cand = [i for i, c in enumerate(net.cells) if c.site == s]
        def off(i):
            c = net.cells[i]
            to = math.degrees(math.atan2(*(o - c.position[:2])[::-1]))
            return abs((c.azimuth - to + 180.0) % 360.0 - 180.0)
        out.append(min(cand, key=off))
    return out


def _in_polygon(pts, poly):
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / np.where(y2 == y1, 1e-12, y2 - y1) + x1)
        inside ^= cross
    return inside


def drop_targets(net, cfg: SensingConfig, rng, n_per_sector: int | None = None):
    """UAV targets of Table A-1: ``n_per_sector`` per sector of the centre
    site, uniform in the sector area and in height, horizontal speed uniform
    up to ``v_max_kmh`` in a random direction, random heading, at least
    ``min_distance_m`` (3D) from every BS and from each other. Returns
    ``(targets, sector)`` with :class:`propagon.isac.SensingTarget` objects."""
    from ..isac import SensingTarget
    n = cfg.targets_per_sector if n_per_sector is None else int(n_per_sector)
    bs = net.positions
    targets, sector, placed = [], [], []
    for ci in centre_cells(net):
        poly = net.cell_polygon(ci)
        lo, hi = poly.min(0), poly.max(0)
        k = 0
        while k < n:
            xy = rng.uniform(lo, hi, (64, 2))
            xy = xy[_in_polygon(xy, poly)]
            for p in xy:
                z = rng.uniform(*cfg.height_range)
                q = np.r_[p, z]
                if np.min(np.linalg.norm(bs - q, axis=1)) < cfg.min_distance_m:
                    continue
                if placed and np.min(np.linalg.norm(np.array(placed) - q, axis=1)) < cfg.min_distance_m:
                    continue
                v = rng.uniform(0.0, cfg.v_max_kmh / 3.6)
                psi = rng.uniform(-math.pi, math.pi)
                vel = (v * math.cos(psi), v * math.sin(psi), 0.0)
                heading = math.degrees(rng.uniform(-math.pi, math.pi))
                targets.append(SensingTarget(q, "uav-small", velocity=vel, orientation=(heading, 0.0, 0.0)))
                sector.append(ci)
                placed.append(q)
                k += 1
                if k == n:
                    break
    return targets, np.array(sector, int)


# --------------------------------------------------------------------------- #
# antenna panel
# --------------------------------------------------------------------------- #
class _Panel:
    """Configuration A panel: the receive ports are the TXRUs (4 x 8 sub-arrays
    of two vertical elements per polarization); the wide Tx beam is one
    +45 degree element or TXRU port 0, carrying the full power."""

    def __init__(self, cfg: SensingConfig):
        from .fading import PortPattern
        from .imt2020 import bs_array_imt2020
        tilt = 90.0 if cfg.tilt is None else float(cfg.tilt)
        case = dict(name="isac-38765", fc=cfg.fc, bs=(8, 8, 2), spacing=(0.5, 0.8), txru=(4, 8), tilt=tilt,
                    element="sector", beams=None)
        arr, _, q = bs_array_imt2020(case)
        lam = C / cfg.fc
        self.txru = PortPattern(arr, lam, res_deg=1.0)
        self.tx_kind = cfg.tx_beam
        if cfg.tx_beam == "element":
            one, _, _ = bs_array_imt2020(dict(case, name="isac-38765-element", bs=(1, 1, 2), txru=(1, 1)))
            self.tx = PortPattern(one, lam, res_deg=1.0)
        else:
            self.tx = self.txru
        self.rx_shape = (4, 8, 2)                 # (vertical, horizontal, polarization)
        self.n_rx = 64
        V, H, P = self.rx_shape
        idx = np.zeros((V, H, P), int)            # TXRU q = (k Np + n) Mp + m (propagon.system.imt2020)
        for m in range(V):
            for n in range(H):
                for k in range(P):
                    idx[m, n, k] = (k * H + n) * V + m
        self.rx_order = idx

    def tx_field(self, dirs, R):
        """(n, 2) wide-beam field (port 0: the +45 degree element or sub-array;
        quasi-omni: gain 4 pi / solid angle over azimuth +-60 and elevation
        0..90 degrees in the panel's coordinates, -30 dB outside, +45 degree
        slant)."""
        if self.tx_kind != "quasi-omni":
            return self.tx.response(dirs, R)[:, 0, :]
        from ..geometry import angles_of
        th, ph = angles_of(np.einsum("nji,nj->ni", R, dirs))
        el = np.pi / 2 - th
        inside = (np.abs(ph) <= np.pi / 3) & (el >= 0.0)
        g = (4 * np.pi / (2 * np.pi / 3)) * np.where(inside, 1.0, 1e-3)
        a = np.sqrt(g / 2.0)
        return np.stack([a, a], -1).astype(complex)

    def rx_field(self, dirs, R):
        return self.txru.response(dirs, R)


# --------------------------------------------------------------------------- #
# range-Doppler processing in closed form
# --------------------------------------------------------------------------- #
def _dirichlet(y, n):
    """sum_{k=0}^{n-1} exp(-j 2 pi k y)."""
    y = np.asarray(y, float)
    s = np.sin(np.pi * y)
    small = np.abs(s) < 1e-12
    num = np.sin(np.pi * n * y)
    val = np.where(small, n * np.cos(np.pi * n * y) / np.where(small, np.cos(np.pi * y), 1.0),
                   num / np.where(small, 1.0, s))
    return np.exp(-1j * np.pi * (n - 1) * y) * val


def _coeffs(window):
    return WINDOWS[window]


@functools.lru_cache(maxsize=64)
def _win_gain(n, window):
    """Scale of the cosine-sum window that gives sum w^2 = n."""
    k = np.arange(n)
    w = sum(((-1) ** l) * a * np.cos(2 * np.pi * l * k / n) for l, a in enumerate(_coeffs(window)))
    return math.sqrt(n / float(np.sum(w ** 2)))


def _windowed(y, n, window):
    """sum_k w_k exp(-j 2 pi k y) for the unit-energy periodic cosine-sum window."""
    out = 0.0
    for l, a in enumerate(_coeffs(window)):
        c = ((-1) ** l) * a
        if l == 0:
            out = out + c * _dirichlet(y, n)
        else:
            out = out + c / 2 * (_dirichlet(y - l / n, n) + _dirichlet(y + l / n, n))
    return out * _win_gain(n, window)


class _RDMap:
    """Range-Doppler map per receive port of one TRP over the kept range
    bins, unitary normalization (noise power per cell and port = 1 after
    dividing by the noise per RE)."""

    def __init__(self, cfg: SensingConfig, n_ports: int, rng):
        self.cfg = cfg
        self.K, self.M = cfg.n_sub, cfg.n_symbols
        self.R = int(min(self.K, math.ceil(cfg.max_range_m / cfg.range_bin_m) + 1))
        self.rng = rng
        self.n_ports = n_ports
        self.win = cfg.window
        self.gK, self.gM = _win_gain(self.K, self.win), _win_gain(self.M, self.win)
        a0 = _coeffs(self.win)[0]
        self.peak_gain = (a0 * self.gK * a0 * self.gM) ** 2 * self.K * self.M   # peak power / |amp|^2

    def noise(self):
        """Windowed white noise after MTI (unit power per cell before the MTI)."""
        R, M, N = self.R, self.M, self.n_ports
        c = [((-1) ** l) * a for l, a in enumerate(_coeffs(self.win))]
        L = len(c) - 1
        taps = [x / 2 for x in c[:0:-1]] + [c[0]] + [x / 2 for x in c[1:]]
        shape = (R + 2 * L, M, N)
        w = np.empty(shape, np.complex64)
        w.real = self.rng.standard_normal(shape, dtype=np.float32)
        w.imag = self.rng.standard_normal(shape, dtype=np.float32)
        w *= np.float32(math.sqrt(0.5))
        w[:, 0, :] = 0.0                                     # MTI: zero-Doppler bin removed
        z = sum(np.float32(t) * w[i:i + R] for i, t in enumerate(taps)) * np.float32(self.gK)
        zd = sum(np.float32(t) * np.roll(z, -(i - L), axis=1) for i, t in enumerate(taps)) * np.float32(self.gM)
        return zd

    def add_paths(self, Z, amp, tau, nu, min_peak: float = 1e-2):
        """Add paths with per-port complex amplitudes ``amp`` (P, N) per RE (in
        units of the noise amplitude), delays ``tau`` and Dopplers ``nu``:
        the windowed 2D DFT of each path in closed form over +-``_LOBE``
        bins around its peak, after the slow-time mean is removed (MTI).
        Paths whose peak power over all ports stays below ``min_peak`` times
        the noise of one port are left out."""
        cfg = self.cfg
        K, M, R = self.K, self.M, self.R
        d_tau = cfg.comb * cfg.scs
        ts = cfg.t_sense
        Lr = _LOBE
        Ld = min(_LOBE, (M - 1) // 2)
        r_pk = (K * d_tau * tau) % K
        keep = (r_pk <= R + Lr) & (np.sum(np.abs(amp) ** 2, axis=1) * self.peak_gain >= min_peak)
        idx = np.flatnonzero(keep)
        if idx.size == 0:
            return Z
        tau, nu, amp, r_pk = tau[idx], nu[idx], amp[idx].astype(np.complex64), r_pk[idx]
        norm = 1.0 / math.sqrt(K * M)
        offr = np.arange(-Lr, Lr + 1)
        offd = np.arange(-Ld, Ld + 1)
        r0 = np.rint(r_pk).astype(int)
        rs = r0[:, None] + offr[None, :]                                    # (P, 2Lr+1)
        A = (_windowed(d_tau * tau[:, None] - rs / K, K, self.win) * norm).astype(np.complex64)
        d_pk = (M * nu * ts) % M
        d0 = np.rint(d_pk).astype(int) % M
        ds = (d0[:, None] + offd[None, :]) % M                              # (P, 2Ld+1)
        mu = _dirichlet(-nu * ts, M) / M                                    # slow-time mean (MTI)
        B = (_windowed(ds / M - nu[:, None] * ts, M, self.win)
             - mu[:, None] * _windowed(ds / M, M, self.win)).astype(np.complex64)
        dz = offd % M                                                       # residue at zero Doppler
        circ = (dz[None, :] - d0[:, None] + M // 2) % M - M // 2
        Bz = (-mu[:, None] * _windowed(dz / M, M, self.win)[None, :] * (np.abs(circ) > Ld)).astype(np.complex64)
        Zp = np.zeros((R + 3 * Lr + 1, M, Z.shape[2]), np.complex64)       # padded: Lr below, 2 Lr + 1 above
        rp = rs + Lr
        for p in range(idx.size):
            ar = A[p][:, None, None] * amp[p][None, None, :]
            Zp[rp[p][:, None], ds[p][None, :], :] += ar * B[p][None, :, None]
            if abs(mu[p]) > 1e-4:
                Zp[rp[p][:, None], dz[None, :], :] += ar * Bz[p][None, :, None]
        Z += Zp[Lr:Lr + R]
        return Z


# --------------------------------------------------------------------------- #
# detection and estimation
# --------------------------------------------------------------------------- #
def _threshold(p_cell: float, n_beams: int) -> float:
    """Per-cell threshold on max_b |beam|^2 / noise for two polarizations
    (Gamma(2, 1) per beam, independent orthogonal beams)."""
    lo, hi = 1.0, 200.0
    for _ in range(80):
        t = 0.5 * (lo + hi)
        p = 1.0 - (1.0 - (1.0 + t) * math.exp(-t)) ** n_beams
        lo, hi = (t, hi) if p > p_cell else (lo, t)
    return hi


@dataclass
class Detection:
    """A detected point of one TRP: range, radial velocity, SNR of the
    strongest receive beam, and the candidate directions of the peak (the
    grating-lobe aliases of the vertical TXRU spacing), preferred first,
    with their positions, two-way gains and implied RCS."""

    trp: int
    range_m: float
    radial_velocity: float
    snr_db: float
    directions: np.ndarray
    positions: np.ndarray
    gains_db: np.ndarray
    rcs_dbsm: np.ndarray
    coherence: float = 1.0               # share of the port power in one direction (noise removed)

    @property
    def position(self) -> np.ndarray:
        return self.positions[0]

    @property
    def direction(self) -> np.ndarray:
        return self.directions[0]


class _Receiver:
    """Detection and estimation for one TRP."""

    EL_MIN = -10.0                       # direction grid: lowest elevation (panel coordinates, degrees)
    EL_KEEP = -5.0                       # aliases below this elevation are dropped when others exist

    def __init__(self, cfg: SensingConfig, panel: _Panel, R_trp, trp_pos, n_trps: int, coverage=None):
        from ..scenarios import get_scenario
        from ..scenarios.tr36777 import aerial_scenario
        self.cfg, self.panel = cfg, panel
        self.R_trp, self.pos = R_trp, trp_pos
        self.n_trps = n_trps
        self.coverage = coverage
        self.aerial = aerial_scenario(get_scenario(cfg.scenario))
        # direction grid in the LCS (azimuth -90..90, elevation EL_MIN..90 degrees)
        az = np.deg2rad(np.arange(-90.0, 90.0 + 1e-9, 1.0))
        el = np.deg2rad(np.arange(self.EL_MIN, 90.0 + 1e-9, 1.0))
        A, E = np.meshgrid(az, el, indexing="ij")
        d_loc = unit_vector(np.pi / 2 - E, A).reshape(-1, 3)
        d_gcs = d_loc @ R_trp.T
        Rn = np.broadcast_to(R_trp, (len(d_gcs), 3, 3))
        F = panel.rx_field(d_gcs, Rn)                                     # (G, N, 2)
        self.grid_shape = A.shape
        G = np.einsum("gnp,gnq->gpq", F.conj(), F)
        self.Ginv = np.linalg.inv(G + 1e-12 * np.eye(2)).astype(np.complex64)
        self.Fh = np.ascontiguousarray(F.conj().transpose(0, 2, 1).reshape(-1, F.shape[1])).astype(np.complex64)
        gain_rx = np.real(np.einsum("gpp->g", G))
        gain_tx = np.sum(np.abs(panel.tx_field(d_gcs, Rn)) ** 2, axis=1)
        self.two_way_db = 10 * np.log10(np.maximum(gain_rx * gain_tx, 1e-30))
        self.el_deg = np.rad2deg(E).ravel()
        lam = C / cfg.fc
        # implied RCS = SNR - this constant - two-way gain + two-way LOS path loss (median, TR 36.777)
        self.rcs_offset = (10 * math.log10(cfg.p_re_mw / cfg.noise_re_mw) + 10 * math.log10(cfg.n_sub * cfg.n_symbols)
                           + _PROC_DB + 10 * math.log10(4 * math.pi / lam ** 2))

    def detect(self, Z):
        """Local maxima (3 x 3 in range and Doppler) of the strongest receive
        beam's power above the threshold, strongest first. Beams: the 2D DFT
        over the 4 x 8 TXRUs of each polarization, oversampled by
        ``beam_oversampling``, both polarizations summed."""
        cfg = self.cfg
        V, H, P = self.panel.rx_shape
        R, M, N = Z.shape
        o = int(cfg.beam_oversampling)
        order = self.panel.rx_order.reshape(-1)
        WH = np.exp(-2j * np.pi * np.outer(np.arange(H), np.arange(o * H)) / (o * H)).astype(np.complex64)
        WV = np.exp(-2j * np.pi * np.outer(np.arange(V), np.arange(o * V)) / (o * V)).astype(np.complex64)
        T = np.empty((R, M), np.float32)
        for r0 in range(0, R, 96):
            cube = Z[r0:r0 + 96][:, :, order].reshape(-1, M, V, H, P)
            b = np.swapaxes(np.moveaxis(cube, 4, 2) @ WH, 3, 4) @ WV       # (r, M, P, oH, oV) DFT beams
            S = np.sum(b.real ** 2 + b.imag ** 2, axis=2) / (V * H)
            T[r0:r0 + 96] = S.reshape(S.shape[0], M, -1).max(axis=2)
        p_cell = cfg.p_fa_drop / (R * M * max(1, self.n_trps))
        thr = _threshold(p_cell, o * o * V * H)
        cand = np.argwhere(T > thr)
        out = []
        for r, d in cand:
            v = T[r, d]
            nb = T[max(0, r - 1):min(R, r + 2)][:, [(d - 1) % M, d, (d + 1) % M]]
            if v >= nb.max():
                out.append((int(r), int(d), float(v)))
        out.sort(key=lambda x: -x[2])
        return out, T, thr

    def _rcs(self, snr_db, rng_m, gain_db, el_rad):
        h = self.pos[2] + rng_m * math.sin(el_rad)
        d2 = max(rng_m * math.cos(el_rad), 1.0)
        pl, _ = self.aerial.pathloss(d2, rng_m, self.pos[2], max(h, 23.0), self.cfg.fc / 1e9, True)
        return snr_db - self.rcs_offset - gain_db + 2 * float(pl)

    def estimate(self, Z, T, peaks):
        """Range, radial velocity and the candidate directions of each peak."""
        cfg = self.cfg
        M = cfg.n_symbols
        R = Z.shape[0]
        lam = C / cfg.fc
        sigma_ref = sigma_m_uav()
        dets = []
        for r, d, v in peaks:
            def interp(a, b, c):                     # log-parabolic sub-bin interpolation
                la, lb, lc = (math.log(max(x, 1e-30)) for x in (a, b, c))
                den = la - 2 * lb + lc
                return 0.0 if den >= 0 else 0.5 * (la - lc) / den
            dr = interp(T[r - 1, d], v, T[r + 1, d]) if 0 < r < R - 1 else 0.0
            dd = interp(T[r, (d - 1) % M], v, T[r, (d + 1) % M])
            rng_m = (r + dr) * cfg.range_bin_m
            dbin = (d + dd + M / 2) % M - M / 2
            vr = -dbin / (M * cfg.t_sense) * lam / 2
            z = Z[r, d, :].astype(np.complex64)
            y = (self.Fh @ z).reshape(-1, 2)
            Gi = self.Ginv
            spec = np.real(y[:, 0].conj() * (Gi[:, 0, 0] * y[:, 0] + Gi[:, 0, 1] * y[:, 1])
                           + y[:, 1].conj() * (Gi[:, 1, 0] * y[:, 0] + Gi[:, 1, 1] * y[:, 1]))
            S2 = spec.reshape(self.grid_shape)
            # local maxima of the polarization-agnostic Bartlett spectrum; the grating-lobe
            # aliases of the 1.6-wavelength vertical TXRU spacing are (nearly) equal maxima:
            # keep those within 0.5 dB of the best and above the horizon
            pad = np.pad(S2, 1, constant_values=-np.inf)
            nb = np.max([pad[1 + i:1 + i + S2.shape[0], 1 + j:1 + j + S2.shape[1]]
                         for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j], axis=0)
            loc = np.flatnonzero((S2 >= nb).ravel())
            best = spec[loc].max()
            alias = loc[spec[loc] >= best * 10 ** (-0.5 / 10)]
            up = alias[self.el_deg[alias] >= self.EL_KEEP]
            alias = up if up.size else alias
            snr_db = 10 * math.log10(max(v, 1e-12))
            total = float(np.sum(np.abs(z) ** 2))
            sig = max(total - self.panel.n_rx, 1e-9)
            coh = (best - 2.0) / sig
            if cfg.coherence_min is not None:        # spread returns (several directions) are multipath
                tol = max(1.0 - cfg.coherence_min, 2.5 * math.sqrt(2.0 + self.panel.n_rx) / sig)
                if coh < 1.0 - tol:
                    continue
            cands = []
            for g in alias:
                ia, ie = np.unravel_index(g, self.grid_shape)

                def par(i, n, ax):
                    if 0 < i < n - 1:
                        a = S2[i - 1, ie] if ax == 0 else S2[ia, i - 1]
                        b = S2[i, ie] if ax == 0 else S2[ia, i]
                        c = S2[i + 1, ie] if ax == 0 else S2[ia, i + 1]
                        den = a - 2 * b + c
                        return 0.0 if den >= 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
                    return 0.0
                fa, fe = par(ia, self.grid_shape[0], 0), par(ie, self.grid_shape[1], 1)
                az = math.radians(-90.0 + ia + fa)
                el = math.radians(self.EL_MIN + ie + fe)
                u = self.R_trp @ unit_vector(np.pi / 2 - el, az)
                gdb = float(self.two_way_db[g])
                cands.append((u, self.pos + rng_m * u, gdb, self._rcs(snr_db, rng_m, gdb, el)))
            if self.coverage is not None:             # sensing-area prior: aliases inside the area only
                cands = [c for c in cands if self.coverage.contains(c[1][None])[0]]
                if not cands:
                    continue
            if cfg.alias == "rcs":                    # implied RCS closest to the UAV's
                cands.sort(key=lambda c: abs(c[3] - sigma_ref))
            else:                                     # "mainlobe": highest two-way gain
                cands.sort(key=lambda c: -c[2])
            dets.append(Detection(-1, rng_m, vr, snr_db, np.array([c[0] for c in cands]),
                                  np.array([c[1] for c in cands]), np.array([c[2] for c in cands]),
                                  np.array([c[3] for c in cands]), float(coh)))
        return dets


def _alias_distance(a: Detection, b: Detection) -> float:
    """Smallest distance between any candidate positions of two detections."""
    return float(np.min(np.linalg.norm(a.positions[:, None, :] - b.positions[None, :, :], axis=2)))


def cluster_points(dets, eps: float):
    """Per-TRP clustering of detected points into objects: single linkage
    within ``eps`` metres (DBSCAN with one point per core), two points being
    as close as their closest candidate positions (aliases); every cluster
    is represented by its strongest point."""
    if not dets:
        return []
    order = sorted(range(len(dets)), key=lambda i: -dets[i].snr_db)
    n = len(order)
    lab = -np.ones(n, int)
    k = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        lab[i] = k
        stack = [i]
        while stack:
            j = stack.pop()
            for m in range(n):
                if lab[m] < 0 and _alias_distance(dets[order[j]], dets[order[m]]) <= eps:
                    lab[m] = k
                    stack.append(m)
        k += 1
    first = {}
    for i in range(n):
        first.setdefault(lab[i], order[i])
    return [dets[first[c]] for c in range(k)]


def multipath_gate(objs, ghost_db: float, ghost_m: float, ghost_deg: float):
    """Drop the multipath echoes of one TRP: an object at most ``ghost_m``
    behind (in range) a stronger object of the same TRP, at least
    ``ghost_db`` weaker and within ``ghost_deg`` of its direction (any
    alias), is taken for a target echo that took a detour over the
    environment (TR 38.901 target paths with an NLOS leg)."""
    objs = sorted(objs, key=lambda o: -o.snr_db)
    keep = []
    cos_lim = math.cos(math.radians(ghost_deg))
    for o in objs:
        ghost = False
        for p in keep:
            if p.snr_db - o.snr_db < ghost_db or not (0.0 < o.range_m - p.range_m <= ghost_m):
                continue
            if np.max(o.directions @ p.directions.T) >= cos_lim:
                ghost = True
                break
        if not ghost:
            keep.append(o)
    return keep


class _Coverage:
    """Sensing-area prior: inside one of the polygons (or within ``margin`` of
    it) and between the heights (with the margin)."""

    def __init__(self, polygons, heights, margin: float):
        self.polygons = [np.asarray(p, float) for p in polygons]
        self.h0, self.h1 = heights
        self.margin = float(margin)

    def contains(self, pts):
        pts = np.atleast_2d(pts)
        ok_h = (pts[:, 2] >= self.h0 - self.margin) & (pts[:, 2] <= self.h1 + self.margin)
        inside = np.zeros(len(pts), bool)
        for poly in self.polygons:
            inside |= _in_polygon(pts[:, :2], poly) | (_poly_distance(pts[:, :2], poly) <= self.margin)
        return inside & ok_h


def _poly_distance(xy, poly):
    """Distance of points (n, 2) to the edges of a polygon."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    t = np.clip(np.einsum("nkd,kd->nk", xy[:, None, :] - a[None], ab) / np.maximum(np.sum(ab ** 2, 1), 1e-12), 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    return np.min(np.linalg.norm(xy[:, None, :] - proj, axis=2), axis=1)


# --------------------------------------------------------------------------- #
# fusion, association, metrics
# --------------------------------------------------------------------------- #
@dataclass
class SensedObject:
    position: np.ndarray
    velocity: np.ndarray | None          # 3D (or horizontal) velocity, None if radial only
    radial_velocity: float
    trp_direction: np.ndarray            # unit vector of the strongest TRP to the object
    trps: tuple


def _radial_candidates(vr, cfg):
    """A measured radial velocity and its Doppler aliases within the speed prior."""
    vmax = cfg.max_radial_speed
    lim = cfg.v_max_kmh / 3.6 + 1.0
    return [vr + 2 * k * vmax for k in (0, -1, 1) if abs(vr + 2 * k * vmax) <= lim] or [vr]


def _velocity(U, vrs, cfg):
    """Velocity from radial velocities measured along the unit vectors ``U``
    (least squares: 3D with three or more TRPs, horizontal with two),
    resolving Doppler aliasing by the smallest residual (then speed) over
    the aliases allowed by the speed prior."""
    import itertools
    cands = [_radial_candidates(v, cfg) for v in vrs]
    three = len(vrs) >= 3
    A = U if three else U[:, :2]
    best = None
    for combo in itertools.islice(itertools.product(*cands), 256):
        b = np.array(combo)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        res = float(np.sum((A @ sol - b) ** 2))
        key = (round(res, 3), float(np.linalg.norm(sol)))
        if best is None or key < best[0]:
            best = (key, sol)
    sol = best[1]
    return sol if three else np.r_[sol, 0.0]


def fuse(dets, positions, cfg: SensingConfig):
    """Objects from the detected objects of all TRPs.

    One TRP (option 1): every TRP's objects, preferred alias. Several TRPs
    (options 2 and 3): the strongest unused detection anchors a cluster; for
    each of its aliases, every other TRP contributes its unused detection
    (any alias) closest to it within ``merge_m``; the alias that gathers the
    most TRPs wins and the cluster is reported if at least ``votes()`` TRPs
    see it. Position: SNR-weighted mean (Huawei / vivo in R1-2601669);
    velocity: least squares over the radial velocities."""
    if cfg.trp_selection == "single" and cfg.votes() <= 1:
        out = []
        for d in dets:
            u = d.direction
            out.append(SensedObject(d.position, None, d.radial_velocity, u, (d.trp,)))
        return out
    dets = sorted(dets, key=lambda d: -d.snr_db)
    used = np.zeros(len(dets), bool)
    trp = np.array([d.trp for d in dets])
    out = []
    for i, d in enumerate(dets):
        if used[i]:
            continue
        used[i] = True
        best = None
        for a, p in enumerate(d.positions):
            members = [(i, a)]
            for t in np.unique(trp[~used]):
                if t == d.trp:
                    continue
                js = np.flatnonzero((trp == t) & ~used)
                dist = [(float(np.min(np.linalg.norm(dets[j].positions - p, axis=1))), j) for j in js]
                dmin, j = min(dist)
                if dmin <= cfg.merge_m:
                    b = int(np.argmin(np.linalg.norm(dets[j].positions - p, axis=1)))
                    members.append((j, b))
            score = (len(members), sum(10 ** (dets[j].snr_db / 10) for j, _ in members))
            if best is None or score > best[0]:
                best = (score, members)
        members = best[1]
        if len(members) < cfg.votes():
            continue
        for j, _ in members:
            used[j] = True
        w = np.array([10 ** (dets[j].snr_db / 10) for j, _ in members])
        pos = np.sum([w[k] * dets[j].positions[b] for k, (j, b) in enumerate(members)], axis=0) / w.sum()
        U = np.array([(pos - positions[dets[j].trp]) / np.linalg.norm(pos - positions[dets[j].trp])
                      for j, _ in members])
        vrs = [dets[j].radial_velocity for j, _ in members]
        vel = _velocity(U, vrs, cfg) if len(members) >= 2 else None
        out.append(SensedObject(pos, vel, d.radial_velocity, d.directions[members[0][1]],
                                tuple(sorted(dets[j].trp for j, _ in members))))
    return out


def associate(objects, targets, gate_m: float = 10.0):
    """One-to-one association, nearest pairs first, within ``gate_m`` (3D)."""
    if not objects or not targets:
        return []
    P = np.array([o.position for o in objects])
    Q = np.array([t.position for t in targets])
    D = np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)
    pairs = []
    used_o, used_t = set(), set()
    for k in np.argsort(D, axis=None):
        i, j = np.unravel_index(k, D.shape)
        if D[i, j] > gate_m:
            break
        if i in used_o or j in used_t:
            continue
        pairs.append((int(i), int(j)))
        used_o.add(int(i))
        used_t.add(int(j))
    return pairs


@dataclass
class DropResult:
    n_targets: int
    n_objects: int
    n_missed: int
    n_false: int
    h_err: np.ndarray
    v_err: np.ndarray
    vel_err: np.ndarray
    vel_kind: list
    objects: list = field(default_factory=list)
    targets: list = field(default_factory=list)
    detections: list = field(default_factory=list)


@dataclass
class SensingResult:
    """Metrics of TR 38.765 Clause 4.1 over the drops."""

    cfg: SensingConfig
    drops: list
    empty_drops: list

    def _cat(self, key):
        x = [getattr(d, key) for d in self.drops]
        return np.concatenate(x) if x else np.zeros(0)

    @property
    def horizontal_90(self):
        e = self._cat("h_err")
        return float(np.percentile(e, 90)) if e.size else float("nan")

    @property
    def vertical_90(self):
        e = self._cat("v_err")
        return float(np.percentile(e, 90)) if e.size else float("nan")

    @property
    def velocity_90(self):
        e = self._cat("vel_err")
        return float(np.percentile(e, 90)) if e.size else float("nan")

    @property
    def velocity_kind(self):
        k = [x for d in self.drops for x in d.vel_kind]
        if not k:
            return "-"
        return max(set(k), key=k.count)

    @property
    def missed_detection(self):
        r = [d.n_missed / d.n_targets for d in self.drops if d.n_targets]
        return float(np.mean(r)) if r else float("nan")

    @property
    def false_alarm_1(self):
        if not self.empty_drops:
            return float("nan")
        return float(np.mean([d.n_objects > 0 for d in self.empty_drops]))

    @property
    def false_alarm_2(self):
        r = [d.n_false / d.n_objects for d in self.drops if d.n_objects]     # over drops with objects
        return float(np.mean(r)) if r else (0.0 if self.drops else float("nan"))

    def summary(self) -> dict:
        return dict(horizontal_90=self.horizontal_90, vertical_90=self.vertical_90, velocity_90=self.velocity_90,
                    velocity_kind=self.velocity_kind, missed_detection=self.missed_detection,
                    false_alarm_1=self.false_alarm_1, false_alarm_2=self.false_alarm_2,
                    n_drops=len(self.drops), n_empty_drops=len(self.empty_drops),
                    n_targets=int(sum(d.n_targets for d in self.drops)))

    def meets_objectives(self) -> dict:
        """Table 4.2-1: 5 % missed detection and false alarms, 10 m at 90 %,
        5 m/s at 90 %."""
        s = self.summary()
        ok = dict(missed_detection=s["missed_detection"] <= 0.05,
                  false_alarm_1=(s["false_alarm_1"] <= 0.05) if self.empty_drops else None,
                  false_alarm_2=s["false_alarm_2"] <= 0.05,
                  horizontal_90=s["horizontal_90"] <= 10.0, vertical_90=s["vertical_90"] <= 10.0,
                  velocity_90=s["velocity_90"] <= 5.0)
        ok["all"] = all(v for v in ok.values() if v is not None)
        return ok


class SensingSimulation:
    """Drops of the TR 38.765 UAV evaluation for one configuration."""

    def __init__(self, cfg: SensingConfig = BASELINE_1, seed: int = 0):
        self.cfg = cfg
        self.seed = int(seed)
        self.net = uav_network(cfg)
        self.trps = selected_trps(self.net, cfg)
        self.panel = _Panel(cfg)
        self._rx = {}

    def coverage(self, ci):
        """Sensing area of TRP ``ci``: its own sector (one TRP per target) or
        the centre site's three sectors (several TRPs), at the target heights."""
        if not self.cfg.coverage_prior:
            return None
        cells = [ci] if self.cfg.trp_selection == "single" else centre_cells(self.net)
        return _Coverage([self.net.cell_polygon(k) for k in cells], self.cfg.height_range, self.cfg.coverage_margin_m)

    def _receiver(self, ci):
        if ci not in self._rx:
            c = self.net.cells[ci]
            R = rotation_matrix(c.azimuth, 0.0, 0.0)
            self._rx[ci] = (_Receiver(self.cfg, self.panel, R, c.position, len(self.trps), self.coverage(ci)), R)
        return self._rx[ci]

    def run_drop(self, drop: int, n_per_sector: int | None = None, keep: bool = False) -> DropResult:
        from ..isac import ISACSimulation, SensingNode
        cfg = self.cfg
        rng = np.random.default_rng([self.seed, int(drop)])
        targets, sector = drop_targets(self.net, cfg, rng, n_per_sector)
        isim = ISACSimulation(cfg.scenario, fc=cfg.fc, seed=int(rng.integers(1 << 31)), coupling=cfg.coupling,
                              isd=cfg.isd)
        n0 = cfg.noise_re_mw
        amp_scale = math.sqrt(cfg.p_re_mw / n0)
        positions = self.net.positions
        dets, maps = [], {}
        for ci in self.trps:
            rx, R = self._receiver(ci)
            node = SensingNode(positions[ci], "trp")
            mine = [k for k in range(len(targets)) if cfg.trp_selection != "single" or sector[k] == ci]
            Zm = _RDMap(cfg, self.panel.n_rx, np.random.default_rng([self.seed, int(drop), ci]))
            Z = Zm.noise()
            if mine:
                ch = isim.run(node, None, [targets[k] for k in mine], background=False)
                H = ch.coeff[0]                                   # (2, 2, P): (theta, phi) x (theta, phi)
                dep, arr = ch.info["dep"], ch.info["arr"]
                Rn = np.broadcast_to(R, (len(dep), 3, 3))
                et = self.panel.tx_field(dep, Rn)                 # (P, 2)
                fr = self.panel.rx_field(arr, Rn)                 # (P, N, 2)
                e_rx = np.einsum("abp,pb->pa", H, et)             # field at the receiver (P, 2)
                amp = np.einsum("pna,pa->pn", fr, e_rx) * amp_scale
                Z = Zm.add_paths(Z, amp, ch.delays, ch.doppler)
            peaks, T, thr = rx.detect(Z)
            if keep:
                maps[ci] = (T, thr, len(mine))
            pts = rx.estimate(Z, T, peaks[:cfg.max_peaks])
            for d in pts:
                d.trp = ci
            objs = cluster_points(pts, cfg.cluster_m)
            if cfg.ghost_db is not None:
                objs = multipath_gate(objs, cfg.ghost_db, cfg.ghost_m, cfg.ghost_deg)
            dets += objs
        objects = fuse(dets, positions, cfg)
        pairs = associate(objects, targets, cfg.gate_m)
        h, v, ve, kinds = [], [], [], []
        for i, j in pairs:
            o, t = objects[i], targets[j]
            dpos = o.position - t.position
            h.append(float(np.hypot(dpos[0], dpos[1])))
            v.append(abs(float(dpos[2])))
            if o.velocity is not None:
                ve.append(float(np.linalg.norm(o.velocity - t.velocity)))
                kinds.append("3D")
            else:
                u = (t.position - positions[o.trps[0]])
                u = u / np.linalg.norm(u)
                ve.append(abs(o.radial_velocity - float(u @ t.velocity)))
                kinds.append("radial")
        res = DropResult(len(targets), len(objects), len(targets) - len(pairs), len(objects) - len(pairs),
                         np.array(h), np.array(v), np.array(ve), kinds)
        if keep:                    # for plots: objects, targets, per-TRP objects and beam-max range-Doppler maps
            res.objects, res.targets, res.detections, res.maps, res.pairs = objects, targets, dets, maps, pairs
        return res

    def run(self, n_drops: int = 20, n_empty: int = 0, progress=None) -> SensingResult:
        drops = []
        for k in range(int(n_drops)):
            drops.append(self.run_drop(k))
            if progress:
                progress(k)
        empty = [self.run_drop(100000 + k, n_per_sector=0) for k in range(int(n_empty))]
        return SensingResult(self.cfg, drops, empty)


# --------------------------------------------------------------------------- #
# reference data
# --------------------------------------------------------------------------- #
def reference_38765(sheet: str | None = None) -> list:
    """The companies' results of R1-2601668 (TR 38.765 Annex B) as dicts:
    ``sheet`` "baseline 1", "baseline 2" or "other" (None: all)."""
    rows = json.loads(DATA.read_text(encoding="utf-8"))["results"]
    if sheet is None:
        return rows
    return [r for r in rows if r["sheet"] == sheet]


METRICS = ("h_acc", "v_acc", "vel_acc", "p_md", "p_fa1", "p_fa2")
_SUMMARY_KEY = dict(h_acc="horizontal_90", v_acc="vertical_90", vel_acc="velocity_90", p_md="missed_detection",
                    p_fa1="false_alarm_1", p_fa2="false_alarm_2")


def case_of(row: dict) -> str | None:
    """TR 38.765 Table 6.3-1 / 6.3-2 case of a baseline result: baseline 1
    or 2; multiple / all TRPs or a single TRP; sensing resource ratio
    (option 1) up to 10 % or above; one wide Tx beam ("1x1") or more."""
    if row["sheet"] not in ("baseline 1", "baseline 2"):
        return None
    b = 1 if row["sheet"] == "baseline 1" else 2
    multi = row.get("trp_selection") in (2, 3)
    ratio = row.get("ratio_1")
    big = ratio is not None and ratio > 0.10
    wide = row.get("beams") in (None, "1x1")
    k = (3 if big else (1 if wide else 2)) if multi else (6 if big else (4 if wide else 5))
    return f"{b}-{k}"


def case_of_config(cfg: SensingConfig) -> str:
    """The TR 38.765 case of a Propagon configuration (always one wide beam)."""
    b = 1 if cfg.power_dbm >= 44.5 else 2
    multi = cfg.trp_selection != "single"
    big = cfg.resource_ratio > 0.10
    return f"{b}-{(3 if big else 1) if multi else (6 if big else 4)}"


def reference_ranges(case: str) -> dict:
    """Smallest and largest company value of every metric in a TR 38.765
    case (Tables 6.3-1 / 6.3-2), with the number of results."""
    rows = [r for r in reference_38765() if r.get("case") == case]
    out = {}
    for m in METRICS:
        v = [r[m] for r in rows if r.get(m) is not None]
        out[m] = dict(min=min(v) if v else None, max=max(v) if v else None, n=len(v))
    out["n_results"] = len(rows)
    out["companies"] = sorted({r["company"] for r in rows})
    return out


def compare_38765(result: "SensingResult", case: str | None = None) -> dict:
    """Every metric of ``result`` next to the companies' range in its TR
    38.765 case (``case`` defaults to the configuration's): value, min,
    max, number of company values and whether the value lies in the range."""
    case = case or case_of_config(result.cfg)
    ref = reference_ranges(case)
    s = result.summary()
    out = dict(case=case, n_results=ref["n_results"], metrics={})
    for m in METRICS:
        v = s[_SUMMARY_KEY[m]]
        lo, hi = ref[m]["min"], ref[m]["max"]
        ok = None if (lo is None or v is None or not math.isfinite(v)) else bool(lo - 1e-12 <= v <= hi + 1e-12)
        out["metrics"][m] = dict(value=v, min=lo, max=hi, n=ref[m]["n"], inside=ok)
    return out
