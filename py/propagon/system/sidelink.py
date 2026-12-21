"""Sidelink: NR V2X Mode 2 on the TR 37.885 highway.

System 3.2, part 4. Vehicles talk to each other directly (PC5) with no
base station scheduling them: in resource allocation Mode 2 every vehicle
picks its own resources by sensing which ones its neighbours have reserved.

* :class:`Highway` and :func:`drop_vehicles`: the TR 37.885 Annex A highway
  (3 lanes per direction, 4 m wide, at least 2000 m with wrap-around) and
  its drop rule of Clause 6.1.2 (gap between vehicles in a lane
  max{2 m, exponential with mean speed x 2 s}; option A: all type 2 cars,
  5 m long, antenna at 1.6 m, 140 km/h);
* :func:`v2v_pathloss` and the V2V channel of TR 37.885 Clause 6.2: LOS /
  NLOSv states with the highway LOS probability of Table 6.2-1, the
  path loss of Table 6.2.1-1 (32.4 + 20 log10 d + 20 log10 fc), log-normal
  shadowing of 3 dB with the TR 36.885 update S(n) = exp(-D / 25 m) S(n-1) +
  sqrt(1 - exp(-2 D / 25 m)) N, the NLOSv vehicle blockage loss (case 3,
  equal antenna and blocker heights: max{0, N(5 + max(0, 15 log10 d - 41),
  4)} dB) and Rician fading with the Table 6.2.3-1 K-factors (9 dB LOS,
  0 dB NLOSv) on every receive antenna;
* :class:`SidelinkConfig` and :func:`simulate_sidelink`: periodic broadcast
  with semi-persistent reservations. A vehicle keeps a resource for a
  reselection counter drawn uniformly in [5, 15] periods for reservation
  periods of at least 100 ms, or [5, 15] x 100 / max(20, P) for shorter ones
  (TS 38.321 Clause 5.22.1.1), and reselects with probability 1 -
  ``prob_keep``. ``scheme="sensing"`` is the full-sensing procedure of
  TS 38.214 Clause 8.1.4: candidates are the resources of the selection
  window (``pdb_ms`` after the packet arrives); those reserved by a vehicle
  received above the RSRP threshold, and those in the slot of the vehicle's
  own transmission (which it could not monitor), are excluded; while fewer
  than X M_total remain the threshold rises by 3 dB; one of the rest is
  chosen at random. ``scheme="random"`` chooses among all candidates. A
  packet is received when the receiver is not transmitting in the same slot
  (half duplex) and the transport block decodes at its effective SINR
  (MIESM abstraction, interference from every vehicle on the same
  resource);
* :func:`prr_random_closed_form`: the PRR of random selection on a Poisson
  line of vehicles with Rayleigh fading and path loss exponent 2, where the
  interference Laplace transform is exp(-lambda q pi d sqrt(T)); the
  simulator reproduces it in its ``channel="ideal"`` mode.

The metrics are those of TR 37.885 Clause 6.1.6: PRR type 1 (average over
20 m distance bins) and the packet inter-reception time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .abstraction import MIESMAbstraction, tbs

__all__ = ["Highway", "drop_vehicles", "v2v_pathloss", "los_probability_highway", "SidelinkConfig",
           "simulate_sidelink", "SidelinkResult", "prr_random_closed_form"]


# --------------------------------------------------------------------------- #
# Road and vehicles
# --------------------------------------------------------------------------- #
@dataclass
class Highway:
    """TR 37.885 Annex A highway: ``lanes`` per direction of ``lane_width``,
    ``length`` with wrap-around; vehicles of ``vehicle_length`` at
    ``speed_kmh`` with antennas at ``antenna_height`` (option A: type 2)."""
    length: float = 2000.0
    lanes: int = 3
    lane_width: float = 4.0
    speed_kmh: float = 140.0
    vehicle_length: float = 5.0
    antenna_height: float = 1.6
    min_gap: float = 2.0
    gap_seconds: float = 2.0

    def lane_y(self) -> np.ndarray:
        """Lane centres: directions +x (y > 0) and -x (y < 0)."""
        k = np.arange(self.lanes)
        return np.r_[(k + 0.5) * self.lane_width, -(k + 0.5) * self.lane_width]


def drop_vehicles(hw: Highway, rng) -> dict:
    """Vehicles in every lane: gaps between the rear bumper of one and the
    front bumper of the next are max{min_gap, Exp(mean speed x gap_seconds)}
    (TR 37.885 Clause 6.1.2). Returns x, y, direction (+1 / -1) and speed."""
    v = hw.speed_kmh / 3.6
    xs, ys, ds = [], [], []
    for li, y in enumerate(hw.lane_y()):
        d = 1.0 if y > 0 else -1.0
        x = rng.uniform(0, hw.length)
        start = x
        while True:
            xs.append(x % hw.length)
            ys.append(y)
            ds.append(d)
            x += hw.vehicle_length + max(hw.min_gap, rng.exponential(v * hw.gap_seconds))
            if x - start > hw.length - hw.vehicle_length - hw.min_gap:
                break
    return dict(x=np.array(xs), y=np.array(ys), direction=np.array(ds), speed=np.full(len(xs), v))


def los_probability_highway(d) -> np.ndarray:
    """TR 37.885 Table 6.2-1, highway: min(1, a d^2 + b d + c) up to 475 m
    (a = 2.1013e-6, b = -0.002, c = 1.0193), max(0, 0.54 - 0.001 (d - 475))
    beyond."""
    d = np.asarray(d, float)
    near = np.minimum(1.0, 2.1013e-6 * d * d - 0.002 * d + 1.0193)
    far = np.maximum(0.0, 0.54 - 0.001 * (d - 475.0))
    return np.where(d <= 475.0, near, far)


def v2v_pathloss(d3d, fc_hz: float, scenario: str = "highway", state: str = "LOS") -> np.ndarray:
    """V2V path loss (dB) of TR 37.885 Table 6.2.1-1 (fc in GHz, d in m)."""
    d = np.maximum(np.asarray(d3d, float), 3.0)
    f = fc_hz / 1e9
    if state == "NLOS":
        return 36.85 + 30 * np.log10(d) + 18.9 * np.log10(f)
    if scenario == "highway":
        return 32.4 + 20 * np.log10(d) + 20 * np.log10(f)
    return 38.77 + 16.7 * np.log10(d) + 18.2 * np.log10(f)


# --------------------------------------------------------------------------- #
# Configuration and result
# --------------------------------------------------------------------------- #
@dataclass
class SidelinkConfig:
    """Broadcast Mode 2 configuration. Defaults follow the TR 38.885 Table A.1-1
    profile for periodic broadcast at 6 GHz: 20 MHz, 50 ms between packets,
    half of the vehicles transmitting, packets of 800 bytes (probability 0.8)
    or 1200 bytes (0.2) (TR 37.885 periodic model 2 sizes), 4 receive
    antennas; 30 kHz SCS, 10-PRB subchannels, 23 dBm, 9 dB noise figure,
    3 dBi omnidirectional antennas. ``mcs`` (table 1) and the largest packet
    set the subchannels of a reservation. ``pdb_ms``: packet delay budget, the
    selection window. ``rsrp_threshold_dbm``: the sl-Thres-RSRP value;
    ``x_ratio``: sl-TxPercentage X; ``prob_keep``: sl-ProbResourceKeep."""
    fc: float = 6e9
    bandwidth: float = 20e6
    scs: float = 30e3
    subchannel_prb: int = 10
    tx_power_dbm: float = 23.0
    antenna_gain_db: float = 3.0
    noise_figure_db: float = 9.0
    n_rx: int = 4
    period_ms: float = 50.0
    pdb_ms: float = 50.0
    active_share: float = 0.5
    packet_bytes: tuple = (800, 1200)
    packet_prob: tuple = (0.8, 0.2)
    mcs: int = 14
    scheme: str = "sensing"
    rsrp_threshold_dbm: float = -110.0
    x_ratio: float = 0.2
    prob_keep: float = 0.0
    channel: str = "tr37885"
    shadow_db: float = 3.0
    shadow_decorrelation_m: float = 25.0
    ideal_threshold_db: float | None = None


@dataclass
class SidelinkResult:
    """PRR type 1 per 20 m bin (``edges``, ``prr``, ``n``), the reasons of
    the failures (half duplex, collision, low SINR) and the packet
    inter-reception times (s) within ``pir_range`` m."""
    edges: np.ndarray
    prr: np.ndarray
    n: np.ndarray
    failures: dict
    pir_s: np.ndarray
    info: dict = field(default_factory=dict)

    def prr_at(self, d: float) -> float:
        """Average PRR in the 20 m bin that contains distance ``d``."""
        k = int(np.searchsorted(self.edges, d, side="right") - 1)
        return float(self.prr[k])

    def summary(self) -> dict:
        return dict(prr_300_320=round(self.prr_at(310.0), 4), prr_0_20=round(self.prr_at(10.0), 4),
                    prr_100_120=round(self.prr_at(110.0), 4), prr_500_520=round(self.prr_at(510.0), 4),
                    pir_mean_ms=round(1e3 * float(self.pir_s.mean()), 1) if len(self.pir_s) else None,
                    **{k: round(float(v), 4) for k, v in self.failures.items()}, **self.info)


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def _reselect_counter(rng, period_ms, n):
    if period_ms >= 100:
        lo, hi = 5, 15
    else:
        f = 100.0 / max(20.0, period_ms)
        lo, hi = int(round(5 * f)), int(round(15 * f))
    return rng.integers(lo, hi + 1, n)


def simulate_sidelink(cfg: SidelinkConfig | None = None, hw: Highway | None = None, duration_s: float = 4.0,
                      warmup_s: float = 1.0, seed: int | None = 0, max_range: float = 520.0,
                      pir_range: float = 320.0, vehicles: dict | None = None) -> SidelinkResult:
    """Broadcast PRR on the highway (see the module docstring). Positions are
    updated every period; LOS states keep one uniform draw per link, compared
    with the LOS probability at the current distance. ``channel="ideal"``:
    path loss exponent 2 (the highway LOS formula), no shadowing or blockage,
    Rayleigh fading on one antenna and decoding when the SINR exceeds
    ``ideal_threshold_db``, for the closed-form check."""
    cfg = cfg or SidelinkConfig()
    hw = hw or Highway()
    rng = np.random.default_rng(seed)
    V = vehicles or drop_vehicles(hw, rng)
    x, y, dirn, spd = (np.asarray(V[k], float).copy() for k in ("x", "y", "direction", "speed"))
    N = len(x)
    ideal = cfg.channel == "ideal"
    # resource grid
    slot_s = 1e-3 * 15e3 / cfg.scs
    n_prb = int(cfg.bandwidth * 0.9 // (12 * cfg.scs)) if cfg.bandwidth else 50
    n_sub = max(1, n_prb // cfg.subchannel_prb)
    ab = MIESMAbstraction()
    m = ab.mcs[int(cfg.mcs)]
    bits_max = 8 * max(cfg.packet_bytes)
    L = None
    for l_ in range(1, n_sub + 1):
        if tbs(m.qm, m.rate, l_ * cfg.subchannel_prb, n_symb=10, n_dmrs_prb=24) >= bits_max:
            L = l_
            break
    if L is None:
        raise ValueError(f"{max(cfg.packet_bytes)} bytes do not fit in {n_sub} subchannels at MCS {cfg.mcs}")
    n_prb_tx = L * cfg.subchannel_prb
    n_re = (12 * 10 - 24) * n_prb_tx
    M = n_sub // L                                                     # resources per slot
    P = int(round(cfg.period_ms * 1e-3 / slot_s))                      # slots per period
    W = max(1, min(P, int(round(cfg.pdb_ms * 1e-3 / slot_s))))        # selection window (slots)
    R = P * M
    # powers: per-RE received power for RSRP, total for SINR (same bandwidth: ratios)
    noise_dbm = -174.0 + 10 * math.log10(n_prb_tx * 12 * cfg.scs) + cfg.noise_figure_db
    rsrp_off = -10 * math.log10(n_prb_tx * 12)                         # total -> per RE
    p_tx = cfg.tx_power_dbm
    g_ant = 0.0 if ideal else 2 * cfg.antenna_gain_db
    # transmitters and their state
    act = rng.random(N) < cfg.active_share
    tx_ids = np.flatnonzero(act)
    phase = rng.integers(0, P, N)                                      # packet arrival slot in the period
    res = np.full(N, -1)
    counter = np.zeros(N, int)
    sizes = np.asarray(cfg.packet_bytes)
    # link random state
    U_los = rng.random((N, N))
    U_los = np.triu(U_los, 1)
    U_los = U_los + U_los.T
    sf = np.triu(rng.standard_normal((N, N)), 1)
    sf = (sf + sf.T) * (0.0 if ideal else cfg.shadow_db)
    blk = np.triu(rng.standard_normal((N, N)), 1)
    blk = blk + blk.T

    def geometry():
        dx = (x[None] - x[:, None] + hw.length / 2) % hw.length - hw.length / 2
        dy = y[None] - y[:, None]
        return np.hypot(dx, dy)

    def large_scale(d):
        if ideal:
            pl = v2v_pathloss(d, cfg.fc, "highway", "LOS")
            return -pl, np.ones_like(d, bool)
        los = U_los < los_probability_highway(d)
        pl = v2v_pathloss(d, cfg.fc, "highway", "LOS")
        mu = 5.0 + np.maximum(0.0, 15 * np.log10(np.maximum(d, 1.0)) - 41.0)
        extra = np.where(los, 0.0, np.maximum(0.0, mu + 4.0 * blk))
        return -(pl + extra) + sf, los

    d = geometry()
    edges = np.arange(0.0, max_range + 1e-9, 20.0)
    nb = len(edges) - 1
    ok_n = np.zeros(nb)
    tot_n = np.zeros(nb)
    fail = dict(half_duplex=0.0, collision=0.0, low_sinr=0.0, attempts=0.0)
    last_rx = {}
    pir = []
    T_per = int(round(duration_s * 1e3 / cfg.period_ms))
    warm = int(round(warmup_s * 1e3 / cfg.period_ms))
    resel = 0
    thr_ideal = 10 ** ((cfg.ideal_threshold_db if cfg.ideal_threshold_db is not None else 0.0) / 10)
    for it in range(T_per):
        gain_db, los = large_scale(d)
        np.fill_diagonal(gain_db, -400.0)
        rsrp = p_tx + g_ant + gain_db + rsrp_off                       # (tx, rx) per-RE RSRP, dBm
        # ---- resource (re)selection ----
        need = act & ((res < 0) | (counter <= 0))
        if it > 0:
            keep = need & (res >= 0) & (rng.random(N) < cfg.prob_keep)
            counter[keep] = _reselect_counter(rng, cfg.period_ms, int(keep.sum()))
            need &= ~keep
        for v in rng.permutation(np.flatnonzero(need)):
            slots = (phase[v] + np.arange(W)) % P
            cand = (slots[:, None] * M + np.arange(M)[None]).ravel()
            if cfg.scheme == "sensing" and it > 0:
                others = np.flatnonzero(act & (res >= 0))
                others = others[others != v]
                r_o, p_o = res[others], rsrp[others, v]
                own_slot = res[v] // M if res[v] >= 0 else -1
                th = cfg.rsrp_threshold_dbm
                while True:
                    bad = np.isin(cand, r_o[p_o > th])
                    if own_slot >= 0:
                        bad |= (cand // M) == own_slot
                    if (~bad).sum() >= cfg.x_ratio * len(cand) or th > 60:
                        break
                    th += 3.0
                pool = cand[~bad] if (~bad).any() else cand
            else:
                pool = cand
            res[v] = int(pool[rng.integers(len(pool))])
            counter[v] = _reselect_counter(rng, cfg.period_ms, 1)[0]
            resel += 1
        # ---- transmissions of this period ----
        if it >= warm:
            tx = tx_ids
            slot_of = res // M
            rx_all = np.arange(N)
            p_lin = 10 ** ((p_tx + g_ant + gain_db[tx]) / 10)            # (Tx, N) mW
            # fading per Rx antenna
            nr = 1 if ideal else cfg.n_rx
            if ideal:
                F = rng.exponential(1.0, (len(tx), N, 1))
            else:
                K = np.where(los[tx], 10 ** 0.9, 10 ** 0.0)[..., None]  # Table 6.2.3-1 mean K: 9 dB LOS, 0 dB NLOSv
                h = (np.sqrt(K / (K + 1)) * np.exp(1j * rng.uniform(0, 2 * np.pi, (len(tx), N, nr))) +
                     np.sqrt(1 / (K + 1)) * (rng.standard_normal((len(tx), N, nr)) +
                                             1j * rng.standard_normal((len(tx), N, nr))) / math.sqrt(2))
                F = np.abs(h) ** 2
            rx_pow = p_lin[..., None] * F                                 # (Tx, N, nr)
            noise = 10 ** (noise_dbm / 10)
            # interference: transmitters on the same resource
            same = res[tx][:, None] == res[tx][None, :]                  # (Tx, Tx)
            np.fill_diagonal(same, False)
            interf = np.einsum("ij,jnr->inr", same.astype(float), rx_pow)  # (Tx, N, nr)
            sinr = rx_pow / (interf + noise)                              # per antenna
            if ideal:
                ok = sinr[..., 0] > thr_ideal
            else:
                # MRC across antennas: signal adds coherently, interference + noise treated as white
                sinr_c = rx_pow.sum(-1) / (interf.mean(-1) + noise)
                size = rng.choice(sizes, len(tx), p=np.asarray(cfg.packet_prob))
                tb = np.array([tbs(m.qm, m.rate, n_prb_tx, n_symb=10, n_dmrs_prb=24)] * len(tx))
                pfail = ab.bler(np.maximum(sinr_c, 1e-12), cfg.mcs, int(tb[0]), n_re)
                ok = rng.random(sinr_c.shape) >= pfail
                _ = size
            hd = slot_of[None, :] == slot_of[tx][:, None]                 # receiver transmits in the same slot
            hd &= act[None, :]
            ok &= ~hd
            dd = d[tx]
            valid = (rx_all[None] != tx[:, None]) & (dd < max_range)
            b = np.clip((dd // 20).astype(int), 0, nb - 1)
            np.add.at(tot_n, b[valid], 1)
            np.add.at(ok_n, b[valid], ok[valid].astype(float))
            col = same.any(1)[:, None] & ~ok & ~hd
            fail["attempts"] += float(valid.sum())
            fail["half_duplex"] += float((hd & valid).sum())
            fail["collision"] += float((col & valid).sum())
            fail["low_sinr"] += float((~ok & ~hd & ~col & valid).sum())
            t_now = it * cfg.period_ms * 1e-3
            ii, jj = np.nonzero(ok & valid & (dd <= pir_range))
            for a_, b_ in zip(tx[ii], jj):
                k = (int(a_), int(b_))
                if k in last_rx:
                    pir.append(t_now - last_rx[k])
                last_rx[k] = t_now
        counter[act] -= 1
        # ---- mobility ----
        dt = cfg.period_ms * 1e-3
        x_old = x.copy()
        x = (x + dirn * spd * dt) % hw.length
        d_new = geometry()
        if not ideal and cfg.shadow_db > 0:
            D = np.abs(d_new - d)
            rho_ = np.exp(-D / cfg.shadow_decorrelation_m)
            z = np.triu(rng.standard_normal((N, N)), 1)
            z = z + z.T
            sf = rho_ * sf + np.sqrt(1 - rho_ ** 2) * z * cfg.shadow_db
        d = d_new
        _ = x_old
    a = max(fail.pop("attempts"), 1.0)
    fail = {k: v / a for k, v in fail.items()}
    prr = np.where(tot_n > 0, ok_n / np.maximum(tot_n, 1), np.nan)
    info = dict(vehicles=int(N), transmitters=int(act.sum()), resources=int(R), subchannels_per_tx=int(L),
                slots_per_period=int(P), window_slots=int(W), reselections=int(resel), scheme=cfg.scheme,
                density_per_km=round(N / hw.length * 1e3, 1))
    return SidelinkResult(edges, prr, tot_n, fail, np.asarray(pir), info)


def prr_random_closed_form(d, density_per_m: float, active_share: float, n_resources: int,
                           slots_per_period: int, threshold_db: float, snr_1m_db: float) -> np.ndarray:
    """PRR at distance ``d`` of random selection with the receivers and
    transmitters a Poisson line (density ``density_per_m``, a share
    ``active_share`` transmitting), Rayleigh fading and path loss exponent 2:
    P = (1 - a / slots) exp(-T d^2 / SNR_1m) exp(-lambda a pi d sqrt(T) /
    n_resources), the half-duplex, noise and interference terms."""
    d = np.asarray(d, float)
    T = 10 ** (threshold_db / 10)
    snr = 10 ** (snr_1m_db / 10)
    lam = density_per_m * active_share / n_resources
    return (1 - active_share / slots_per_period) * np.exp(-T * d * d / snr) * np.exp(-lam * math.pi * d * math.sqrt(T))
