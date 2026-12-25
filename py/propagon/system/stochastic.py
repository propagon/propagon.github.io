"""Stochastic-geometry networks: Poisson layouts and their closed forms.

System 3.2, part 1. Real deployments are not hexagonal. Stochastic geometry
models base stations as a Poisson point process (PPP), which gives the
coverage probability in closed form and is the reference of most analytical
6G studies. This module

* drops networks whose sites form a PPP (or a Matern hard-core process, which
  keeps a minimum distance between sites) on a torus, so that every user
  sees an unbounded network with no edge (:func:`poisson_network`), and users
  as a PPP or a Thomas cluster process (:func:`poisson_users`); the result
  is an ordinary :class:`~propagon.system.Network`, so every System
  simulation runs on it;
* gives the closed forms of the PPP downlink with Rayleigh fading and
  nearest-BS (or strongest-BS) association: the coverage probability of
  Andrews, Baccelli and Ganti (IEEE Trans. Commun. 59(11), 2011, Theorem 1 and
  its noise-free forms), its extension to log-normal shadowing through the
  displacement theorem (the shadowed PPP is a PPP of density
  lambda E[S^(2/alpha)]), the multi-tier coverage with max-SINR association of
  Dhillon, Ganti, Baccelli and Andrews (IEEE JSAC 30(3), 2012, Corollary 1,
  exact for thresholds above 0 dB), the mean rate E[log2(1 + SINR)], and the
  mean interference-to-signal ratio 2 / (alpha - 2) of the PPP (Haenggi,
  IEEE Wireless Commun. Lett. 3(5), 2014);
* checks them by Monte Carlo (:func:`ppp_coverage_mc`), and measures the SIR
  gain of the hexagonal lattice over the PPP (:func:`sir_gain`).

All closed forms are for the typical user at the origin of an infinite
network; the Monte Carlo drops sites in a disc much larger than the mean
cell (``radius``) around it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..antenna import AntennaArray
from .network import Cell, DropRule, Network, UEs

__all__ = [
    "poisson_network", "poisson_users", "ppp_points", "rho", "ppp_coverage", "ppp_coverage_mc",
    "hetnet_coverage", "mean_rate", "misr_ppp", "sir_gain", "CoverageCheck", "coverage_check",
]


# --------------------------------------------------------------------------- #
# Point processes
# --------------------------------------------------------------------------- #
def ppp_points(density_per_km2: float, side_m: float, rng, min_distance: float = 0.0) -> np.ndarray:
    """Points of a PPP of ``density_per_km2`` in the square [-side/2, side/2]^2.
    ``min_distance`` > 0 thins it to a Matern type II hard-core process
    (random marks; a point is removed when an older point is closer than
    ``min_distance``, distances on the torus)."""
    lam = float(density_per_km2) * 1e-6
    n = int(rng.poisson(lam * side_m ** 2))
    xy = rng.uniform(-side_m / 2, side_m / 2, (n, 2))
    if min_distance > 0 and n > 1:
        mark = rng.random(n)
        d = xy[:, None] - xy[None]
        d = (d + side_m / 2) % side_m - side_m / 2                  # torus distances
        r = np.hypot(d[..., 0], d[..., 1])
        np.fill_diagonal(r, np.inf)
        older = (r < min_distance) & (mark[None, :] < mark[:, None])
        xy = xy[~older.any(1)]
    return xy


def _torus_wrap(side: float) -> np.ndarray:
    return np.array([(i * side, j * side) for i in (-1, 0, 1) for j in (-1, 0, 1)], float)


def poisson_network(density_per_km2: float = 5.0, side_m: float = 2000.0, sectors: int = 1,
                    h_bs: float = 25.0, scenario: str = "UMa", fc: float = 3.5e9, bandwidth: float = 20e6,
                    power_dbm: float = 46.0, antenna=None, min_distance: float = 0.0, seed: int | None = 0,
                    min_sites: int = 3, ue_rule: DropRule | None = None, layer: str = "macro",
                    **kw) -> Network:
    """A network whose sites form a PPP (or with ``min_distance`` a Matern
    hard-core process) of ``density_per_km2`` on a square torus of
    ``side_m``: users anywhere see the nearest image of every site
    (wrap-around), so there is no network edge. ``sectors`` 1 (omni cells)
    or 3 (azimuths drawn uniformly per site, 120 degrees apart, with the
    TR 38.901 sector antenna unless ``antenna`` is given). At least
    ``min_sites`` sites are kept (redrawn otherwise)."""
    rng = np.random.default_rng(seed)
    for _ in range(100):
        xy = ppp_points(density_per_km2, side_m, rng, min_distance)
        if len(xy) >= min_sites:
            break
    if antenna is None:
        if sectors > 1:
            from .network import _bs_column
            antenna = _bs_column(fc, 102.0, 8.0)
        else:
            antenna = AntennaArray(1, 1, "V", "omni", fc=fc)
    cells = []
    for s, p in enumerate(xy):
        a0 = float(rng.uniform(0, 360)) if sectors > 1 else 0.0
        for k in range(int(sectors)):
            cells.append(Cell(np.r_[p, h_bs], s, (a0 + 360.0 / sectors * k) % 360.0, 0.0, antenna, power_dbm,
                              fc, bandwidth, scenario, layer, 5.0, f"{layer}-{s}-{k + 1}"))
    h = side_m / 2
    rule = ue_rule or DropRule(indoor=0.0, min_distance=10.0, floors=(1, 1))
    info = dict(kw.pop("info", {}))
    info.update(process="matern-ii" if min_distance > 0 else "ppp", density_per_km2=float(density_per_km2),
                side_m=float(side_m), min_distance=float(min_distance))
    return Network(cells, ("rect", (-h, h), (-h, h)), _torus_wrap(side_m), rule, info=info, **kw)


def poisson_users(net: Network, density_per_km2: float | None = None, n: int | None = None,
                  clusters_per_km2: float | None = None, cluster_sigma: float = 30.0, seed: int | None = 0,
                  h_ut: float = 1.5, speed_kmh: float = 3.0) -> UEs:
    """Outdoor users over the network's rectangular area: a PPP of
    ``density_per_km2`` (or exactly ``n`` uniform users), or with
    ``clusters_per_km2`` a Thomas cluster process (parents a PPP, each user
    Gaussian around a random parent with ``cluster_sigma`` metres), wrapped
    onto the area."""
    rng = np.random.default_rng(seed)
    (x0, x1), (y0, y1) = net.area[1], net.area[2]
    W, Hh = x1 - x0, y1 - y0
    if n is None:
        n = int(rng.poisson(float(density_per_km2) * 1e-6 * W * Hh))
    if clusters_per_km2:
        m = max(1, int(rng.poisson(clusters_per_km2 * 1e-6 * W * Hh)))
        par = np.c_[rng.uniform(x0, x1, m), rng.uniform(y0, y1, m)]
        xy = par[rng.integers(0, m, n)] + rng.normal(0, cluster_sigma, (n, 2))
        xy[:, 0] = (xy[:, 0] - x0) % W + x0
        xy[:, 1] = (xy[:, 1] - y0) % Hh + y0
    else:
        xy = np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)]
    z = np.zeros(n, bool)
    return UEs(np.c_[xy, np.full(n, h_ut)], z, z.copy(), z.copy(), np.zeros(n), np.ones(n, int),
               net.ue_noise_figure_db, net.ue_antenna_gain_db, np.full(n, float(speed_kmh)), "low-loss",
               np.full(n, -1))


# --------------------------------------------------------------------------- #
# Closed forms (Rayleigh fading, path loss K r^-alpha)
# --------------------------------------------------------------------------- #
def _quad(f, a, b, n=4000):
    """Gauss-Legendre on [a, b] (vectorized f)."""
    x, w = np.polynomial.legendre.leggauss(64)
    edges = np.linspace(a, b, n // 64 + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        xm, xr = 0.5 * (hi + lo), 0.5 * (hi - lo)
        tot = tot + (w * f(xm + xr * x)).sum(-1) * xr
    return tot


def rho(T, alpha: float = 4.0) -> np.ndarray:
    """rho(T, alpha) = T^(2/alpha) int_{T^(-2/alpha)}^inf du / (1 + u^(alpha/2))
    of Andrews, Baccelli and Ganti (2011), for thresholds ``T`` (linear)."""
    T = np.atleast_1d(np.asarray(T, float))
    d = 2.0 / alpha
    out = np.empty_like(T)
    for i, t in enumerate(T):
        lo = t ** -d
        # substitute u = lo / s, s in (0, 1]: du = -lo / s^2 ds
        f = lambda s, lo=lo: lo / np.maximum(s, 1e-300) ** 2 / (1.0 + (lo / np.maximum(s, 1e-300)) ** (alpha / 2))
        out[i] = t ** d * _quad(f, 1e-9, 1.0)
    return out


def ppp_coverage(T_db, density_per_km2: float = 5.0, alpha: float = 4.0, snr_1m_db: float | None = None,
                 shadow_db: float = 0.0) -> np.ndarray:
    """Coverage probability P[SINR > T] of the typical user in a PPP network
    with Rayleigh fading and nearest-BS association (Andrews, Baccelli and
    Ganti 2011, Theorem 1):
        p_c = pi lambda int_0^inf exp(-pi lambda v (1 + rho(T, alpha)) - T v^(alpha/2) / SNR_1m) dv,
    with SNR_1m the received SNR at 1 m (P K / sigma^2; ``None``: no noise,
    p_c = 1 / (1 + rho)). ``shadow_db`` > 0: i.i.d. log-normal shadowing and
    strongest-BS association, which by the displacement theorem is a PPP of
    density lambda exp(2 sigma^2 / alpha^2) (sigma in nepers); the SIR
    coverage does not change."""
    T = 10 ** (np.atleast_1d(np.asarray(T_db, float)) / 10)
    r = rho(T, alpha)
    if snr_1m_db is None:
        return 1.0 / (1.0 + r)
    s = shadow_db * math.log(10) / 10
    lam = float(density_per_km2) * 1e-6 * math.exp(2 * s * s / alpha ** 2)
    inv_snr = 10 ** (-snr_1m_db / 10)
    out = np.empty_like(T)
    for i, (t, ri) in enumerate(zip(T, r)):
        # v = r^2 in m^2; integrate in w = pi lambda v (dimensionless)
        f = lambda w, t=t, ri=ri: np.exp(-w * (1 + ri) - t * (w / (math.pi * lam)) ** (alpha / 2) * inv_snr)
        out[i] = _quad(f, 0.0, 60.0 / (1 + ri))
    return out


def hetnet_coverage(T_db, densities_per_km2, powers_dbm, alpha: float = 4.0) -> np.ndarray:
    """SIR coverage of a K-tier PPP network with max-SINR association, equal
    path loss exponent and Rayleigh fading, for T > 0 dB (Dhillon, Ganti,
    Baccelli and Andrews 2012, Corollary 1 without noise): with delta = 2 /
    alpha and C(alpha) = (2 pi^2 / alpha) / sin(2 pi / alpha),
        p_c = pi / (C(alpha) T^delta),
    the same for every tier mix (densities and powers cancel)."""
    T = 10 ** (np.atleast_1d(np.asarray(T_db, float)) / 10)
    d = 2.0 / alpha
    Ca = (2 * math.pi ** 2 / alpha) / math.sin(2 * math.pi / alpha)
    lam = np.asarray(densities_per_km2, float)
    P = 10 ** (np.asarray(powers_dbm, float) / 10)
    w = (lam * P ** d).sum()
    out = math.pi * w / (Ca * T ** d * w)
    return np.where(T > 1.0, np.minimum(out, 1.0), np.nan)


def mean_rate(density_per_km2: float = 5.0, alpha: float = 4.0, snr_1m_db: float | None = None) -> float:
    """E[log2(1 + SINR)] (bit/s/Hz) of the typical user: int_0^inf p_c(2^t - 1) dt."""
    t = np.linspace(0.0, 20.0, 401)
    pc = ppp_coverage(10 * np.log10(np.maximum(2 ** t - 1, 1e-12)), density_per_km2, alpha, snr_1m_db)
    return float(np.trapezoid(pc, t) if hasattr(np, "trapezoid") else np.trapz(pc, t))


def misr_ppp(alpha: float = 4.0) -> float:
    """Mean interference-to-signal ratio E[I / S] of the PPP with nearest-BS
    association and unit-mean fading: 2 / (alpha - 2) (Haenggi 2014)."""
    return 2.0 / (alpha - 2.0)


# --------------------------------------------------------------------------- #
# Monte Carlo
# --------------------------------------------------------------------------- #
def ppp_coverage_mc(T_db, density_per_km2: float = 5.0, alpha: float = 4.0, snr_1m_db: float | None = None,
                    shadow_db: float = 0.0, n_drops: int = 20000, radius_cells: float = 30.0,
                    lattice: str = "ppp", seed: int | None = 0, return_sinr: bool = False):
    """Monte Carlo of the typical user at the origin: sites a PPP (or a
    hexagonal lattice of the same density with a uniform random offset,
    ``lattice="hex"``) in a disc of ``radius_cells`` mean cell radii,
    Rayleigh fading (and i.i.d. log-normal ``shadow_db``), association to the
    strongest mean received power. Returns P[SINR > T] for each ``T_db``
    (and the SINR samples in dB with ``return_sinr``)."""
    rng = np.random.default_rng(seed)
    lam = float(density_per_km2) * 1e-6
    R = radius_cells / math.sqrt(math.pi * lam)
    inv_snr = 0.0 if snr_1m_db is None else 10 ** (-snr_1m_db / 10)
    sig = shadow_db * math.log(10) / 10
    out = np.empty(n_drops)
    if lattice == "hex":
        a = math.sqrt(2.0 / (math.sqrt(3.0) * lam))                       # lattice spacing for density lam
        m = int(math.ceil(R / a)) + 2
        i, j = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1))
        base = np.c_[(i + 0.5 * j).ravel() * a, (j * math.sqrt(3) / 2).ravel() * a]
    chunk = 2000
    for s in range(0, n_drops, chunk):
        k = min(chunk, n_drops - s)
        if lattice == "hex":
            # uniform offset of the user in a lattice cell = random shift of the lattice
            u, v = rng.random(k), rng.random(k)
            sh = np.c_[(u + 0.5 * v) * a, v * math.sqrt(3) / 2 * a]
            r = np.hypot(base[None, :, 0] - sh[:, None, 0], base[None, :, 1] - sh[:, None, 1])
            r = np.where(r <= R, r, np.inf)
        else:
            n = rng.poisson(lam * math.pi * R * R, k)
            N = int(max(n.max(), 1))
            rr = R * np.sqrt(rng.random((k, N)))
            r = np.where(np.arange(N)[None] < n[:, None], rr, np.inf)
        r = np.maximum(r, 1.0)
        g = r ** -alpha
        if sig > 0:
            g = g * np.exp(sig * rng.standard_normal(g.shape))
        srv = np.argmax(g, 1)
        h = rng.exponential(1.0, g.shape)
        p = g * h
        S = p[np.arange(k), srv]
        I = p.sum(1) - S
        out[s:s + k] = S / (I + inv_snr)
    T = 10 ** (np.atleast_1d(np.asarray(T_db, float)) / 10)
    pc = (out[None, :] > T[:, None]).mean(1)
    if return_sinr:
        return pc, 10 * np.log10(np.maximum(out, 1e-30))
    return pc


def sir_gain(alpha: float = 4.0, n_drops: int = 20000, seed: int | None = 0) -> dict:
    """Mean interference-to-signal ratio of the PPP (Monte Carlo and 2 / (alpha -
    2)) and of the hexagonal lattice, and the SIR gain of the lattice,
    10 log10(MISR_PPP / MISR_hex) (dB), with unit-mean Rayleigh fading at the
    serving and interfering links."""
    out = {}
    for lat in ("ppp", "hex"):
        _, s = ppp_coverage_mc([0.0], 5.0, alpha, None, 0.0, n_drops, 40.0, lat, seed, return_sinr=True)
        out[lat] = s
    # MISR uses the mean of I / S with S without fading (Haenggi's definition: E[I] / S averaged)
    rng = np.random.default_rng(seed)
    lam = 5e-6
    R = 40.0 / math.sqrt(math.pi * lam)
    misr = {}
    for lat in ("ppp", "hex"):
        vals = []
        for _ in range(n_drops // 1000):
            if lat == "hex":
                a = math.sqrt(2.0 / (math.sqrt(3.0) * lam))
                m = int(math.ceil(R / a)) + 2
                i, j = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1))
                base = np.c_[(i + 0.5 * j).ravel() * a, (j * math.sqrt(3) / 2).ravel() * a]
                u, v = rng.random(1000), rng.random(1000)
                sh = np.c_[(u + 0.5 * v) * a, v * math.sqrt(3) / 2 * a]
                r = np.hypot(base[None, :, 0] - sh[:, None, 0], base[None, :, 1] - sh[:, None, 1])
                r = np.where(r <= R, r, np.inf)
            else:
                n = rng.poisson(lam * math.pi * R * R, 1000)
                N = int(n.max())
                rr = R * np.sqrt(rng.random((1000, N)))
                r = np.where(np.arange(N)[None] < n[:, None], rr, np.inf)
            g = np.maximum(r, 1.0) ** -alpha
            gs = np.sort(g, 1)[:, ::-1]
            vals.append(gs[:, 1:].sum(1) / gs[:, 0])
        misr[lat] = float(np.mean(np.concatenate(vals)))
    return dict(misr_ppp=misr["ppp"], misr_ppp_theory=misr_ppp(alpha), misr_hex=misr["hex"],
                gain_db=10 * math.log10(misr["ppp"] / misr["hex"]),
                sir_median_ppp_db=float(np.median(out["ppp"])), sir_median_hex_db=float(np.median(out["hex"])),
                median_shift_db=float(np.median(out["hex"]) - np.median(out["ppp"])))


@dataclass
class CoverageCheck:
    """Closed form against Monte Carlo for one configuration."""
    T_db: np.ndarray
    closed_form: np.ndarray
    monte_carlo: np.ndarray
    label: str = ""
    info: dict = field(default_factory=dict)

    @property
    def max_error(self) -> float:
        ok = np.isfinite(self.closed_form)
        return float(np.max(np.abs(self.closed_form[ok] - self.monte_carlo[ok])))


def coverage_check(T_db=None, alpha: float = 4.0, density_per_km2: float = 5.0, n_drops: int = 20000,
                   seed: int | None = 0) -> list:
    """The checks of the docs: SIR coverage for alpha 3, 4 and 5, with noise
    (SNR 1 km away 0 dB), with 8 dB shadowing, and a two-tier network
    (thresholds above 0 dB), each closed form against Monte Carlo."""
    T_db = np.arange(-10.0, 21.0, 2.0) if T_db is None else np.asarray(T_db, float)
    out = []
    for a in (3.0, 4.0, 5.0):
        out.append(CoverageCheck(T_db, ppp_coverage(T_db, density_per_km2, a),
                                 ppp_coverage_mc(T_db, density_per_km2, a, None, 0.0, n_drops, seed=seed),
                                 f"SIR, alpha {a:g}", dict(alpha=a)))
    snr = 10 * alpha * 3                                               # SNR 0 dB at 1 km: 10 alpha log10(1000)
    out.append(CoverageCheck(T_db, ppp_coverage(T_db, density_per_km2, alpha, snr),
                             ppp_coverage_mc(T_db, density_per_km2, alpha, snr, 0.0, n_drops, seed=seed + 1),
                             "SINR, alpha 4, SNR 0 dB at 1 km", dict(alpha=alpha, snr_1m_db=snr)))
    out.append(CoverageCheck(T_db, ppp_coverage(T_db, density_per_km2, alpha, snr, shadow_db=8.0),
                             ppp_coverage_mc(T_db, density_per_km2, alpha, snr, 8.0, n_drops, seed=seed + 2),
                             "SINR, alpha 4, 8 dB shadowing", dict(alpha=alpha, snr_1m_db=snr, shadow_db=8.0)))
    out.append(CoverageCheck(T_db, hetnet_coverage(T_db, [density_per_km2, 5 * density_per_km2], [46.0, 30.0], alpha),
                             _hetnet_mc(T_db, [density_per_km2, 5 * density_per_km2], [46.0, 30.0], alpha,
                                        n_drops, seed + 3),
                             "Two tiers (macro 46 dBm + 5x pico 30 dBm), T > 0 dB", dict(alpha=alpha)))
    return out


def _hetnet_mc(T_db, densities, powers_dbm, alpha, n_drops, seed):
    rng = np.random.default_rng(seed)
    lam_tot = float(np.sum(densities)) * 1e-6
    R = 30.0 / math.sqrt(math.pi * lam_tot)
    sinr = np.empty(n_drops)
    for s in range(0, n_drops, 2000):
        k = min(2000, n_drops - s)
        gs = []
        for lam, p in zip(densities, powers_dbm):
            n = rng.poisson(lam * 1e-6 * math.pi * R * R, k)
            N = int(max(n.max(), 1))
            rr = R * np.sqrt(rng.random((k, N)))
            r = np.where(np.arange(N)[None] < n[:, None], rr, np.inf)
            gs.append(10 ** (p / 10) * np.maximum(r, 1.0) ** -alpha * rng.exponential(1.0, r.shape))
        g = np.concatenate(gs, 1)
        S = g.max(1)                                                   # max-SINR association
        sinr[s:s + k] = S / (g.sum(1) - S)
    T = 10 ** (np.asarray(T_db, float) / 10)
    pc = (sinr[None] > T[:, None]).mean(1)
    return np.where(T > 1.0, pc, np.nan)
