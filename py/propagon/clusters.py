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

    @property
    def n_clusters(self):
        return self.delays.size

    @property
    def n_rays(self):
        return self.aod.shape[1]

    def ray_powers(self):
        """(N, M) NLOS power per ray (sums to 1)."""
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
                      random_phase: bool = True) -> ClusterSet:
    """Draw clusters and rays.

    ``lsp`` holds linear values ``DS`` [s], ``ASD``, ``ASA``, ``ZSD``, ``ZSA``
    [deg] and ``K`` [dB]. ``los_angles`` holds ``aod``, ``zod``, ``aoa``,
    ``zoa`` of the direct path in degrees.
    """
    N = p.n_clusters
    M = p.n_rays
    if N == 0:  # LOS path only (e.g. free space)
        e = np.zeros((0, RAY_OFFSETS.size))
        return ClusterSet(delays=np.zeros(0), powers=np.zeros(0), ray_delays=e,
                          ray_group=e.astype(int), aod=e, aoa=e, zod=e, zoa=e, xpr=e + 1.0,
                          phases=np.zeros((0, RAY_OFFSETS.size, 4)),
                          k_factor=np.inf if los else 0.0, n_paths=0)
    if M != RAY_OFFSETS.size:
        raise NotImplementedError("only the 20-ray 38.901 offsets are supported")
    ds = lsp["DS"]
    k_db = lsp["K"] if los else -np.inf
    k_lin = 10 ** (k_db / 10) if los else 0.0

    # Step 5: delays
    x = rng.random(N)
    tau = -p.r_tau * ds * np.log(np.maximum(x, 1e-12))
    tau = np.sort(tau - tau.min())

    # Step 6: powers
    z = rng.standard_normal(N) * p.zeta
    pw = np.exp(-tau * (p.r_tau - 1) / (p.r_tau * ds)) * 10 ** (-z / 10)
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

    # Step 7: angles
    c_phi = _table(_C_PHI, N)
    c_theta = _table(_C_THETA, N)
    if los:
        c_phi *= 1.1035 - 0.028 * k_db - 0.002 * k_db ** 2 + 0.0001 * k_db ** 3
        c_theta *= 1.3086 + 0.0339 * k_db - 0.0077 * k_db ** 2 + 0.0002 * k_db ** 3
    rel = np.maximum(p_ang / p_ang.max(), 1e-12)

    def azimuth(spread, centre):
        phi_p = 2 * (spread / 1.4) * np.sqrt(-np.log(rel)) / c_phi
        xs = rng.choice([-1.0, 1.0], size=n)
        ys = rng.standard_normal(n) * spread / 7
        a = xs * phi_p + ys
        if los:
            a = a - a[0]
        return a + centre

    def zenith(spread, centre, offset=0.0):
        th_p = -spread * np.log(rel) / c_theta
        xs = rng.choice([-1.0, 1.0], size=n)
        ys = rng.standard_normal(n) * spread / 7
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
    def rays(centres, scale):
        off = np.stack([rng.permutation(RAY_OFFSETS) for _ in range(n)]) * scale
        return centres[:, None] + off

    aoa = wrap_deg(rays(aoa_c, p.c_asa))
    aod = wrap_deg(rays(aod_c, p.c_asd))
    zoa = fold_zenith_deg(rays(zoa_c, p.c_zsa))
    c_zsd = (p.extra or {}).get("c_zsd")
    if c_zsd is None:
        c_zsd = 3.0 / 8.0 * 10 ** p.mu["ZSD"]
    zod = fold_zenith_deg(rays(zod_c, c_zsd))

    # Sub-clusters for the two strongest clusters, other clusters keep one delay
    ray_delays = np.repeat(tau[:, None], M, axis=1)
    group = np.zeros((n, M), dtype=int)
    strongest = set(np.argsort(pw)[::-1][:2].tolist())
    gid = 0
    for c in range(n):
        if c in strongest:
            for idx, off in SUBCLUSTERS:
                ray_delays[c, idx] += off * p.c_ds
                group[c, idx] = gid
                gid += 1
        else:
            group[c, :] = gid
            gid += 1

    # Step 9-10: XPR and initial phases
    xpr = 10 ** ((p.xpr_mu + p.xpr_sigma * rng.standard_normal((n, M))) / 10)
    phases = rng.uniform(-np.pi, np.pi, size=(n, M, 4))
    if not random_phase:
        phases[:] = 0.0
    eta = polarization_powers(xpr, rng) if polarization_variability else None

    return ClusterSet(delays=tau, powers=pw, ray_delays=ray_delays, ray_group=group,
                      aod=aod, aoa=aoa, zod=zod, zoa=zoa, xpr=xpr, phases=phases,
                      k_factor=k_lin, n_paths=gid, eta=eta)
