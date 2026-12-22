"""Small-scale parameters: cluster delays, powers, angles and rays.

Implements steps 5 to 10 of the TR 38.901 Sec. 7.5 fast-fading procedure. All
angles are in degrees.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import fold_zenith_deg, wrap_deg
from .scenarios.tr38901 import LinkParams

# Ray offset angles alpha_m for a 1-deg rms angle spread (Table 7.5-3).
RAY_OFFSETS = np.array([
    0.0447, -0.0447, 0.1413, -0.1413, 0.2492, -0.2492, 0.3715, -0.3715,
    0.5129, -0.5129, 0.6797, -0.6797, 0.8844, -0.8844, 1.1481, -1.1481,
    1.5195, -1.5195, 2.1551, -2.1551,
])

# Sub-cluster ray mapping for the two strongest clusters (Table 7.5-5),
# zero-based ray indices -> delay offset in units of c_DS.
SUBCLUSTERS = (
    (np.array([0, 1, 2, 3, 4, 5, 6, 7, 18, 19]), 0.0),
    (np.array([8, 9, 10, 11, 16, 17]), 1.28),
    (np.array([12, 13, 14, 15]), 2.56),
)

# TR 38.901 V19.5.0 Tables 7.5-2 / 7.5-4, plus 2 and 3 clusters (and ZOA/ZOD
# for 4) from TR 38.811 Tables 6.7.2-1aa / 6.7.2-1ab
_C_PHI = {2: 0.501, 3: 0.680, 4: 0.779, 5: 0.860, 6: 0.921, 7: 0.973, 8: 1.018, 10: 1.090,
          11: 1.123, 12: 1.146, 14: 1.190, 15: 1.211, 16: 1.226, 19: 1.273, 20: 1.289,
          25: 1.358}
_C_THETA = {2: 0.430, 3: 0.594, 4: 0.697, 6: 0.788, 7: 0.847, 8: 0.889, 10: 0.957, 11: 1.031,
            12: 1.104, 14: 1.1072, 15: 1.1088, 16: 1.1276, 19: 1.184, 20: 1.178, 25: 1.282}


# Laplacian sub-path method: offsets widened by sqrt(2), ray amplitudes weighted by
# exp(-a * sum_type |offset|); a = 0.59 keeps the expected power-weighted rms spread
# of each angle at the cluster spread (checked in tests/test_consistency.py).
LAPLACIAN_DECAY = 0.59

SUBPATH_METHODS = ("legacy", "laplacian", "wideband", "mmmagic")


def ray_offsets(M: int) -> np.ndarray:
    """Ray offsets for a 1-deg rms spread: Table 7.5-3 for 20 rays, otherwise
    symmetric Laplacian quantiles scaled to unit rms (Propagon's extension)."""
    if M == RAY_OFFSETS.size:
        return RAY_OFFSETS
    q = (np.arange(M) + 0.5) / M
    x = np.where(q < 0.5, np.log(2 * q), -np.log(2 * (1 - q)))
    x = x / np.sqrt(np.mean(x ** 2))
    order = np.argsort(np.abs(x), kind="stable")
    return x[order]


def wideband_ray_count(c_ds: float, c_asd: float, c_zsd: float, bandwidth: float,
                       d_h: float, d_v: float, wavelength: float, m_min: int = 20,
                       m_max: int = 200, sparseness: float = 0.5) -> int:
    """Number of rays per cluster, TR 38.901 eq. (7.6-8) (c_ds in s, spreads in deg)."""
    k = sparseness
    mt = int(np.ceil(4 * k * c_ds * bandwidth))
    ma = int(np.ceil(4 * k * c_asd * np.pi * d_h / (180 * wavelength)))
    mz = int(np.ceil(4 * k * c_zsd * np.pi * d_v / (180 * wavelength)))
    return int(min(max(max(mt, 1) * max(ma, 1) * max(mz, 1), m_min), m_max))


def _table(tab, n):
    if n in tab:
        return tab[n]
    keys = np.array(sorted(tab))
    return float(np.interp(n, keys, [tab[k] for k in keys]))


@dataclass
class ClusterSet:
    """Clusters and rays of one link at its reference position."""

    delays: np.ndarray        # (N,) excess delay per cluster [s] (LOS-scaled when LOS)
    powers: np.ndarray        # (N,) NLOS cluster powers, sum to 1
    ray_delays: np.ndarray    # (N, M) excess delay per ray incl. sub-cluster offsets [s]
    ray_group: np.ndarray     # (N, M) path index each ray belongs to
    aod: np.ndarray           # (N, M) [deg]
    aoa: np.ndarray
    zod: np.ndarray
    zoa: np.ndarray
    xpr: np.ndarray           # (N, M) linear cross-polar ratio kappa
    phases: np.ndarray        # (N, M, 4) initial phases (tt, tp, pt, pp) [rad]
    k_factor: float           # linear Ricean K (0 for NLOS)
    n_paths: int
    eta: np.ndarray | None = None  # (N, M, 4) polarization powers (Sec. 7.6.16) or None
    ray_weights: np.ndarray | None = None  # (N, M) power share of each ray in its cluster
    jones: np.ndarray | None = None  # (N, M, 4) complex polarization matrix (tt, tp, pt, pp)

    @property
    def n_clusters(self):
        return self.delays.size

    @property
    def n_rays(self):
        return self.aod.shape[1]

    def ray_powers(self):
        """(N, M) NLOS power per ray (sums to 1)."""
        if self.ray_weights is not None:
            return self.powers[:, None] * self.ray_weights
        return np.repeat(self.powers[:, None] / self.n_rays, self.n_rays, axis=1)


def polarization_powers(kappa: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Polarization power variability eta (TR 38.901 eqs. 7.6-61, 7.6-62).

    ``kappa`` is the linear XPR per ray; returns (..., 4) powers for the
    (theta-theta, theta-phi, phi-theta, phi-phi) components, normalised so the
    expected ray power is unchanged.
    """
    q = 3.0 * rng.standard_normal(np.shape(kappa) + (4,))
    e = 10 ** (q / 10)
    ik = 1.0 / np.asarray(kappa)
    norm = (2 + 2 * ik) / (e[..., 0] + e[..., 3] + e[..., 1] * ik + e[..., 2] * ik)
    return e * norm[..., None]


def generate_clusters(p: LinkParams, lsp: dict, los: bool, los_angles: dict, o2i: bool,
                      rng: np.random.Generator,
                      polarization_variability: bool = False,
                      random_phase: bool = True, subpath_method: str | None = None,
                      wideband: dict | None = None, full_draws: bool = False,
                      polarization: str = "3gpp", alt: dict | None = None) -> ClusterSet:
    """Draw clusters and rays.

    ``lsp`` holds linear values ``DS`` [s], ``ASD``, ``ASA``, ``ZSD``, ``ZSA``
    [deg] and ``K`` [dB]. ``los_angles`` holds ``aod``, ``zod``, ``aoa``,
    ``zoa`` of the direct path in degrees.

    ``subpath_method``: ``"legacy"`` (Table 7.5-3 offsets, equal ray powers,
    sub-clusters for the two strongest clusters), ``"laplacian"`` (offsets
    widened by sqrt(2) and ray powers weighted towards the cluster centre) or
    ``"wideband"`` (TR 38.901 Sec. 7.6.2.2: uniform offsets, a delay per ray,
    unequal ray powers; ``wideband`` gives ``bandwidth``, ``d_h``, ``d_v``,
    ``wavelength`` and optionally ``m_max`` for the ray count of eq. 7.6-8).
    ``"mmmagic"`` (mmMAGIC D2.2 Sec. 4.5.3) draws exponential delays per ray with
    the cluster delay spread, ray powers that decay with them, and Laplacian angle
    offsets of equal probability area.
    Default: the table's ``SubpathMethod`` or ``"legacy"``.

    Scenarios with ``extra["matched"]`` use the path generation of mmMAGIC D2.2
    Secs. 4.5.1-4.5.2 (see :func:`_matched_steps`) in place of Steps 5-7.

    ``polarization``: ``"3gpp"`` (Sec. 7.5 step 10: four random phases and the
    per-ray XPR) or ``"geometric"`` (Jones-calculus model: a rotation by
    gamma = arccot(sqrt(XPR)) per ray for the linear XPR, a phase shift
    kappa = arccot(sqrt(XPR)) per cluster for the elliptic part and a reflection,
    with one random phase per ray; XPRs drawn around a per-link XPR value
    (Jaeckel et al., IEEE TAP 2012). Polarization power is preserved.

    ``alt`` switches to the alternative channel generation method for
    multi-frequency simulations (TR 38.901 Sec. 7.6.5.1, Steps 5'-7'): a dict
    with the anchor-frequency spreads ``DS0``, ``ASD0``, ``ASA0``, ``ZSD0``,
    ``ZSA0`` and an integer ``key`` for the per-frequency random draws
    (cluster shadowing and Steps 8-11). Delays and angles then do not depend
    on the frequency; only the powers do.

    ``full_draws`` draws every per-cluster random variable for all clusters
    before weak clusters are removed, so each variable keeps its index (used for
    spatially consistent draws).
    """
    N = p.n_clusters
    method = (subpath_method or (p.extra or {}).get("subpath_method") or "legacy").lower()
    if method not in SUBPATH_METHODS:
        raise ValueError(f"subpath_method must be one of {SUBPATH_METHODS}")
    M = p.n_rays
    if method == "wideband":
        wb = dict(wideband or {})
        c_zsd0 = (p.extra or {}).get("c_zsd") or 3.0 / 8.0 * 10 ** p.mu["ZSD"]
        M = wideband_ray_count(p.c_ds, p.c_asd, c_zsd0, wb.get("bandwidth", 100e6),
                               wb.get("d_h", 0.0), wb.get("d_v", 0.0), wb.get("wavelength", 0.1),
                               wb.get("m_min", 20), wb.get("m_max", 200))
    offsets = ray_offsets(M)
    if N == 0:  # LOS path only (e.g. free space)
        e = np.zeros((0, M))
        return ClusterSet(delays=np.zeros(0), powers=np.zeros(0), ray_delays=e,
                          ray_group=e.astype(int), aod=e, aoa=e, zod=e, zoa=e, xpr=e + 1.0,
                          phases=np.zeros((0, M, 4)),
                          k_factor=np.inf if los else 0.0, n_paths=0)
    ds = lsp["DS"]
    k_db = lsp["K"] if los else -np.inf
    k_lin = 10 ** (k_db / 10) if los else 0.0

    if alt is not None:   # TR 38.901 Sec. 7.6.5.1: Steps 5'-7' (multi-frequency)
        tau, pw, aoa_c, aod_c, zoa_c, zod_c, rng = _alternative_steps(p, lsp, alt, los, k_lin,
                                                                      los_angles, rng, N)
        n, full_draws = N, False

        def draw(fn, *shape):
            return fn((n,) + shape)
    elif (p.extra or {}).get("matched"):
        tau, pw, aoa_c, aod_c, zoa_c, zod_c, order = _matched_steps(p, lsp, los, k_lin, los_angles,
                                                                    rng, N)
        n = N

        def draw(fn, *shape):
            v = fn((n,) + shape)
            return v[order] if full_draws else v
    else:
        # Step 5: delays
        x = rng.random(N)
        t_max = (p.extra or {}).get("uniform_delays")   # WINNER II B1 NLOS: tau ~ U(0, t_max)
        tau = x * t_max if t_max else -p.r_tau * ds * np.log(np.maximum(x, 1e-12))
        order = np.argsort(tau, kind="stable")   # variables stay with their cluster when sorted
        tau = np.sort(tau - tau.min())

        # Step 6: powers
        z = rng.standard_normal(N)
        z = (z[order] if full_draws else z) * p.zeta
        decay = 1.0 / ds if t_max else (p.r_tau - 1) / (p.r_tau * ds)   # WINNER II (4.6) / (4.5)
        pw = np.exp(-tau * decay) * 10 ** (-z / 10)
        pw = pw / pw.sum()
        if los:
            p_ang = pw / (k_lin + 1)
            p_ang[0] += k_lin / (k_lin + 1)
            c_tau = 0.7705 - 0.0433 * k_db + 0.0002 * k_db ** 2 + 0.000017 * k_db ** 3
            tau = tau / c_tau
        else:
            p_ang = pw.copy()

        keep = p_ang >= p_ang.max() * 10 ** (-25 / 10)
        if los:
            keep[0] = True
        tau, pw, p_ang = tau[keep], pw[keep], p_ang[keep]
        pw = pw / pw.sum()
        n = tau.size

        def draw(fn, *shape):
            """rng draw for the n kept clusters (all N first with full_draws)."""
            if full_draws:
                return fn((N,) + shape)[order][keep_idx]
            return fn((n,) + shape)

        keep_idx = np.flatnonzero(keep)

        # Step 7: angles
        c_phi = _table((p.extra or {}).get("c_phi_table") or _C_PHI, N)
        c_theta = _table((p.extra or {}).get("c_theta_table") or _C_THETA, N)
        lap_az = bool((p.extra or {}).get("laplacian_azimuth"))     # ITU-R M.2135 InH
        gauss_ze = bool((p.extra or {}).get("gaussian_zenith"))     # WINNER II step 7b
        if los:
            q = (p.extra or {}).get("c_phi_los") or (1.1035, -0.028, -0.002, 0.0001)
            c_phi *= q[0] + q[1] * k_db + q[2] * k_db ** 2 + q[3] * k_db ** 3
            q = (p.extra or {}).get("c_theta_los") or (1.3086, 0.0339, -0.0077, 0.0002)
            c_theta *= q[0] + q[1] * k_db + q[2] * k_db ** 2 + q[3] * k_db ** 3
        rel = np.maximum(p_ang / p_ang.max(), 1e-12)

        def azimuth(spread, centre):
            if lap_az:
                phi_p = -spread * np.log(rel) / c_phi
            else:
                phi_p = 2 * (spread / 1.4) * np.sqrt(-np.log(rel)) / c_phi
            xs = draw(lambda sh: rng.choice([-1.0, 1.0], size=sh))
            ys = draw(lambda sh: rng.standard_normal(sh)) * spread / 7
            a = xs * phi_p + ys
            if los:
                a = a - a[0]
            return a + centre

        def zenith(spread, centre, offset=0.0):
            if gauss_ze:
                th_p = 2 * (spread / 1.4) * np.sqrt(-np.log(rel)) / c_phi
            else:
                th_p = -spread * np.log(rel) / c_theta
            xs = draw(lambda sh: rng.choice([-1.0, 1.0], size=sh))
            ys = draw(lambda sh: rng.standard_normal(sh)) * spread / 7
            a = xs * th_p + ys
            if los:
                a = a - a[0]
                return a + centre
            return a + centre + offset

        aoa_c = azimuth(lsp["ASA"], los_angles["aoa"])
        aod_c = azimuth(lsp["ASD"], los_angles["aod"])
        zoa_centre = 90.0 if o2i else los_angles["zoa"]
        zoa_c = zenith(lsp["ZSA"], zoa_centre)
        zod_c = zenith(lsp["ZSD"], los_angles["zod"], p.zod_offset)

    # Rays, step 8: random coupling within each cluster
    c_zsd = (p.extra or {}).get("c_zsd")
    if c_zsd is None:
        c_zsd = 3.0 / 8.0 * 10 ** p.mu["ZSD"]
    scales = (p.c_asa, p.c_asd, p.c_zsa, c_zsd)
    if method == "mmmagic":    # D2.2 eqs. (4-29)/(4-31): equal-area Laplacian, random coupling
        q = (np.arange(M) + 0.5) / M
        base = np.where(q < 0.5, np.log(2 * q), -np.log(2 * (1 - q))) / np.sqrt(2.0)
        alpha = [base[np.argsort(draw(lambda sh: rng.random(sh), M), axis=1)] * c for c in scales]
    elif method == "wideband":   # TR 38.901 eq. (7.6-5): alpha ~ U(-2, 2) per ray and angle
        alpha = [draw(lambda sh: rng.uniform(-2.0, 2.0, size=sh), M) * c for c in scales]
    else:
        base = offsets * (np.sqrt(2.0) if method == "laplacian" else 1.0)
        if full_draws:   # coupling from spatially consistent uniforms (ranked)
            alpha = [base[np.argsort(draw(lambda sh: rng.random(sh), M), axis=1)] * c for c in scales]
        else:
            alpha = [np.stack([rng.permutation(base) for _ in range(n)]) * c for c in scales]
    aoa = wrap_deg(aoa_c[:, None] + alpha[0])
    aod = wrap_deg(aod_c[:, None] + alpha[1])
    zoa = fold_zenith_deg(zoa_c[:, None] + alpha[2])
    zod = fold_zenith_deg(zod_c[:, None] + alpha[3])

    ray_delays = np.repeat(tau[:, None], M, axis=1)
    group = np.zeros((n, M), dtype=int)
    weights = None
    gid = 0
    if method == "wideband":   # a delay per ray (7.6.2.2 item 2), unequal powers (7.6-6)
        t2 = draw(lambda sh: rng.uniform(0.0, 2 * p.c_ds, size=sh), M)
        t1 = t2 - t2.min(axis=1, keepdims=True)
        ray_delays = ray_delays + t1
        w = np.exp(-t1 / p.c_ds)
        for a, c in zip(alpha, scales):
            w = w * np.exp(-np.sqrt(2.0) * np.abs(a) / max(c, 1e-9))
        weights = w / w.sum(axis=1, keepdims=True)
        group = np.arange(n * M).reshape(n, M)
        gid = n * M
    elif method == "mmmagic":  # D2.2 eqs. (4-23) to (4-27), with r_mu = r_tau of the table
        r_mu = max(p.r_tau, 1.0 + 1e-6)
        t1 = -r_mu * p.c_ds * np.log(np.maximum(draw(lambda sh: rng.random(sh), M), 1e-12))
        t1 = t1 - t1.min(axis=1, keepdims=True)
        ray_delays = ray_delays + t1
        w = np.exp(-t1 * (r_mu - 1) / (r_mu * p.c_ds))
        weights = w / w.sum(axis=1, keepdims=True)
        group = np.arange(n * M).reshape(n, M)
        gid = n * M
    else:
        if method == "laplacian":
            w = np.exp(-LAPLACIAN_DECAY * sum(np.abs(a) / max(c, 1e-9) for a, c in zip(alpha, scales)))
            weights = w / w.sum(axis=1, keepdims=True)
        # Sub-clusters for the two strongest clusters, other clusters keep one delay
        strongest = set(np.argsort(pw)[::-1][:2].tolist())
        subs = SUBCLUSTERS if M == RAY_OFFSETS.size else _subclusters(M)
        for c in range(n):
            if c in strongest:
                for idx, off in subs:
                    ray_delays[c, idx] += off * p.c_ds
                    group[c, idx] = gid
                    gid += 1
            else:
                group[c, :] = gid
                gid += 1

    # Step 9-10: XPR and initial phases
    xpr = 10 ** ((p.xpr_mu + p.xpr_sigma * draw(lambda sh: rng.standard_normal(sh), M)) / 10)
    phases = draw(lambda sh: rng.uniform(-np.pi, np.pi, size=sh), M, 4)
    if not random_phase:
        phases[:] = 0.0
    eta = polarization_powers(xpr, rng) if polarization_variability else None
    jones = None
    if polarization == "geometric":
        xpr_lsp = p.xpr_mu + p.xpr_sigma * float(np.ravel(rng.standard_normal(1))[0])
        x_ray = 10 ** ((xpr_lsp + p.xpr_sigma * draw(lambda sh: rng.standard_normal(sh), M)) / 10)
        x_cl = 10 ** ((xpr_lsp + p.xpr_sigma * draw(lambda sh: rng.standard_normal(sh))) / 10)
        g = np.arctan(1.0 / np.sqrt(x_ray))                     # arccot(sqrt(XPR))
        kap = np.arctan(1.0 / np.sqrt(x_cl))[:, None]
        e_p, e_m = np.exp(1j * kap), np.exp(-1j * kap)
        c0 = np.exp(1j * phases[..., 0])                        # one random phase per ray
        jones = np.stack([np.cos(g) * e_p, np.sin(g) * e_m, np.sin(g) * e_p,
                          -np.cos(g) * e_m], axis=-1) * c0[..., None]
        xpr = x_ray
    elif polarization != "3gpp":
        raise ValueError("polarization must be '3gpp' or 'geometric'")

    return ClusterSet(delays=tau, powers=pw, ray_delays=ray_delays, ray_group=group,
                      aod=aod, aoa=aoa, zod=zod, zoa=zoa, xpr=xpr, phases=phases,
                      k_factor=k_lin, n_paths=gid, eta=eta, ray_weights=weights, jones=jones)


def _scaled_angles(sigma, unit, bias, centre, power, los, zenith):
    """Path angles [deg] scaled until their power-weighted spread is ``sigma``
    (mmMAGIC D2.2 eqs. 4-14 to 4-22; angles pushed off the circle move to 180 deg
    +- 90 deg). The report iterates on the scale; here it is searched, which also settles
    for links with few paths. The largest reachable spread is set by the power of the
    strongest path; the closest angles are returned."""
    phi = sigma * np.asarray(unit, dtype=float)
    if los:
        phi[0] = 0.0
    far = 180.0 + 90.0 * np.asarray(bias, dtype=float)

    def place(g):
        a = np.asarray(g)[:, None] * phi
        if zenith:              # mirrored at the poles
            return fold_zenith_deg(a + centre) - centre
        return wrap_deg(np.where(np.abs(a) < 180.0, a, far))

    def error(a):
        if not zenith:
            mean = np.rad2deg(np.angle(np.exp(1j * np.deg2rad(a)) @ power))
            a = wrap_deg(a - mean[:, None])
        return np.abs(np.sqrt(np.maximum(a ** 2 @ power - (a @ power) ** 2, 0.0)) - sigma)

    g = np.geomspace(0.05, 50.0, 200)
    best = g[np.argmin(error(place(g)))]
    for _ in range(2):          # refine around the best scale
        step = g[1] / g[0]
        g = best * np.geomspace(1 / step, step, 41)
        best = g[np.argmin(error(place(g)))]
    return place(np.array([best]))[0] + centre


def _matched_steps(p, lsp, los, k_lin, los_angles, rng, N):
    """Path delays, powers and angles whose spreads equal the drawn large-scale
    parameters (mmMAGIC D2.2 Secs. 4.5.1 and 4.5.2).

    With line of sight, path 1 is the direct path alone (no scattered power) and the K factor
    sets its share; the delays are then scaled so that the delay spread with the
    direct path is the drawn one, and the angles so that the angular spreads are.
    Returns the per-path values and the delay order of the random draws."""
    ds = lsp["DS"]
    tau = -p.r_tau * ds * np.log(np.maximum(rng.random(N), 1e-12))
    order = np.argsort(tau, kind="stable")
    tau = np.sort(tau - tau.min())
    z = rng.standard_normal(N)[order] * p.zeta
    pw = np.exp(-tau * (p.r_tau - 1) / (p.r_tau * ds)) * 10 ** (-z / 10)
    los = bool(los) and N > 1
    if los:
        pw[0] = 0.0
    pw = pw / pw.sum()
    tot = pw.copy()
    if los:
        tot = pw / (k_lin + 1.0)
        tot[0] = k_lin / (k_lin + 1.0)
    rms = np.sqrt(max(tot @ tau ** 2 - (tot @ tau) ** 2, 0.0))
    if rms > 0:
        tau = tau * ds / rms
    out = []
    for name, key in (("ASA", "aoa"), ("ASD", "aod"), ("ZSA", "zoa"), ("ZSD", "zod")):
        unit = rng.standard_normal(N)[order]
        bias = rng.standard_normal(N)[order]
        centre = los_angles[key] + (p.zod_offset if key == "zod" and not los else 0.0)
        out.append(_scaled_angles(lsp[name], unit, bias, centre, tot, los, name[0] == "Z"))
    return (tau, pw, *out, order)


ALT_R = 1.5   # proportionality factor r of TR 38.901 Sec. 7.6.5.1


def _alternative_steps(p, lsp, alt, los, k_lin, los_angles, rng, N):
    """Steps 5'-7' of TR 38.901 Sec. 7.6.5.1.

    The nominal delays and angles use the anchor-frequency spreads and the
    shared random draws; cluster shadowing and the later steps use a
    frequency-specific generator. Returns delays, powers, cluster angles and
    that generator."""
    r = ALT_R
    ds0, asd0, asa0, zsd0, zsa0 = (float(alt[k]) for k in ("DS0", "ASD0", "ASA0", "ZSD0", "ZSA0"))
    ds, asd, asa, zsd, zsa = (float(lsp[k]) for k in ("DS", "ASD", "ASA", "ZSD", "ZSA"))
    # Step 5': nominal delays and angles (eqs. in 7.6.5.1)
    x = np.maximum(rng.random(N), 1e-12)
    y = rng.standard_normal(N)
    z = rng.standard_normal(N)
    v = rng.random(N)
    w = rng.random(N)
    tau = -r * ds0 * np.log(x)
    aod = wrap_deg(-r * asd0 * y)
    aoa = wrap_deg(-r * asa0 * z)

    def lap(u, spread):
        return wrap_deg(-r * spread * np.sign(u - 0.5) * np.log(1 - 2 * np.abs(u - 0.5)) / np.sqrt(2))

    zod, zoa = lap(v, zsd0), lap(w, zsa0)
    if los:
        tau[0] = aod[0] = aoa[0] = zod[0] = zoa[0] = 0.0
    # frequency-specific generator: same base draw, different carrier
    rng_f = np.random.default_rng([int(np.ravel(rng.integers(0, 2 ** 31, size=1))[0]),
                                   int(alt.get("key", 0)) & 0x7FFFFFFF])
    # Step 6': cluster powers (7.6.30a-h)
    g_ds = max(r * ds0 - ds, 0.0) / (ds * r * ds0)
    g_asd = np.sqrt(max((r * asd0) ** 2 - asd ** 2, 0.0)) / (asd * r * asd0)
    g_asa = np.sqrt(max((r * asa0) ** 2 - asa ** 2, 0.0)) / (asa * r * asa0)
    g_zsd = max(r * zsd0 - zsd, 0.0) / (zsd * r * zsd0)
    g_zsa = max(r * zsa0 - zsa, 0.0) / (zsa * r * zsa0)
    q = rng_f.standard_normal(N) * p.zeta
    pw = np.exp(-tau * g_ds - (aod * g_asd / np.sqrt(2)) ** 2 - (aoa * g_asa / np.sqrt(2)) ** 2
                - np.sqrt(2) * np.abs(zod) * g_zsd - np.sqrt(2) * np.abs(zoa) * g_zsa) * 10 ** (-q / 10)
    pw = pw / pw.sum()
    # Step 7': delays and angles (7.6.30i-m)
    s_t = np.sqrt(1 + k_lin / 2) if los else 1.0
    s_a = np.sqrt(1 + k_lin) if los else 1.0
    return (tau * s_t, pw, aoa * s_a + los_angles["aoa"], aod * s_a + los_angles["aod"],
            zoa * s_a + los_angles["zoa"], zod * s_a + los_angles["zod"], rng_f)


def _subclusters(M: int):
    """Sub-cluster split for M != 20 rays in the 10:6:4 proportion of Table 7.5-5
    (rays ordered by |offset|, so the strongest sub-cluster holds the central rays)."""
    n1 = int(round(M * 0.5))
    n2 = int(round(M * 0.3))
    idx = np.arange(M)
    return ((idx[:n1], 0.0), (idx[n1:n1 + n2], 1.28), (idx[n1 + n2:], 2.56))
