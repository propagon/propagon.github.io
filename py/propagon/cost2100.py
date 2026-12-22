"""COST 2100 channel model with its massive-MIMO extension.

A geometry-based model that places clusters in the simulation area once and lets
every user look at the same ones. A cluster is seen from inside its **visibility
region**, a disc on the ground, so users that walk or stand close together share
clusters in a natural way, and links to several base stations can share **common
clusters**. Two published extensions make it fit large arrays and dense users:

* **visibility regions along the array**: a cluster is seen by a stretch of the
  array only, with exponential length and a power slope (births per metre are Poisson);
* **a gain function per multipath component**: each component fades in and out
  around its own point on the ground, on the scale of metres.

Parameter sets (:func:`parameter_sets`, all near 2.6 GHz) come from Flordelis et
al., arXiv:1905.04931 Table II, and MAMMOET deliverable D1.2 Table 7.1; the
extensions follow the equations of the first (its eqs. (4), (14), (40)).

What the publications leave to the user, and what Propagon does by default:
cluster positions (in the papers they are set as measured) are drawn from the
excess delay, uniform up to the cut-off delay, a departure direction within
``bs_sector`` degrees of the user side and a uniform arrival direction; the
overall level follows a path loss law (``pathloss``) with the average power of all
clusters and the LOS ray normalised to it; the share of common clusters
(``bs_common``) has no published default and is 0. Local clusters are not included,
because the parameter sets have none.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources

import numpy as np

from .hybrid import _ray_matrix

C0 = 299792458.0
_SETS = None


def parameter_sets() -> dict:
    """The published parameter sets: ``{name: {parameter: value}}``."""
    global _SETS
    if _SETS is None:
        with resources.files("propagon.data").joinpath("cost2100_tables.json").open() as fh:
            _SETS = json.load(fh)
    return _SETS


def visibility_gain(distance, radius: float, transition: float, wavelength: float):
    """Amplitude gain of a cluster at ``distance`` (m) from the centre of its
    visibility region: 1 inside, 0 outside, with a smooth transition of width
    ``transition`` that ends at ``radius`` (1/2 at ``radius - transition``)."""
    d = np.asarray(distance, dtype=float)
    if transition <= 0:
        return (d <= radius).astype(float)
    y = transition + d - radius
    return 0.5 - np.arctan(2 * np.sqrt(2) * y / np.sqrt(wavelength * transition)) / np.pi


@dataclass
class Cluster:
    """One cluster as a base station sees it. ``bs_points`` and ``ms_points`` are the
    scattering points (N, 3) seen from the two ends (equal for a single-bounce
    cluster) and ``link_delay`` the delay between them (s). ``vr`` holds the centres
    of its visibility regions (V, 2), ``bs_range`` the visible stretch of the array (m,
    along its axis) with ``bs_slope`` in dB/m."""

    bs_points: np.ndarray
    ms_points: np.ndarray
    link_delay: float
    vr: np.ndarray
    shadow_db: float
    phases: np.ndarray            # (N, 4)
    xpr: np.ndarray               # (N,) linear
    mpc_centres: np.ndarray | None     # (V, N, 2)
    mpc_width: np.ndarray | None       # (N,) m
    bs_range: tuple = (-np.inf, np.inf)
    bs_slope: float = 0.0
    single: bool = False
    common: bool = False
    spreads: tuple = ()           # delay (s), azimuth BS, elevation BS, azimuth MS, elevation MS (rad)

    @property
    def n_mpc(self) -> int:
        return len(self.bs_points)


def _psd_factor(R):
    w, v = np.linalg.eigh(R)
    L = v * np.sqrt(np.maximum(w, 0.0))
    return L / np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-12)


def _truncated_normal(rng, shape, limit=3.0):
    x = rng.standard_normal(shape)
    while np.any(bad := np.abs(x) > limit):
        x[bad] = rng.standard_normal(int(bad.sum()))
    return x


class COST2100Model:
    """A COST 2100 environment: clusters for one or more base stations over an area.

    Parameters
    ----------
    parameters : a name of :func:`parameter_sets` or a dictionary with the same keys
    fc : carrier frequency (Hz); the published sets hold near 2.6 GHz
    bs : base station positions ``(3,)`` or ``(B, 3)`` (m)
    area : ``((x0, x1), (y0, y1))`` in which users will move (m)
    seed : random seed; the same seed gives the same environment
    ue_height : height of the users the clusters are laid out for (m)
    array_length, array_axis : extent (m) and direction of a physically large array.
        Used by the sets with visibility regions along the array
    mpc_gain : ``False`` turns the gain function of the single components off
    bs_common : share of the clusters of the first base station that every other
        one sees too (same scatterers, same visibility region)
    vr_per_cluster : visibility regions per cluster; above 1, users in distant
        places see the same cluster
    single_bounce : share of single-bounce clusters (the others are twin clusters)
    bs_sector : half width (deg) of the departure directions around the user side
    pathloss : scenario name (its path loss law), ``None`` (free space) or a function
        ``f(d3d_m, fc_hz) -> dB``. Default: UMi outdoors, InH indoors
    """

    def __init__(self, parameters="outdoor-los", fc: float = 2.6e9, bs=(0.0, 0.0, 10.0),
                 area=((20.0, 120.0), (-50.0, 50.0)), seed=None, ue_height: float = 1.5,
                 array_length: float = 0.0, array_axis=(0.0, 1.0, 0.0), mpc_gain: bool = True,
                 bs_common: float = 0.0, vr_per_cluster: int = 1, single_bounce: float = 0.5,
                 bs_sector: float | None = None, pathloss="default"):
        if isinstance(parameters, str):
            if parameters not in parameter_sets():
                raise ValueError(f"unknown parameter set {parameters!r}; choose from {sorted(parameter_sets())}")
            self.name = parameters
            parameters = parameter_sets()[parameters]
        else:
            self.name = "user"
        self.p = {k: v for k, v in parameters.items()}
        self.fc = float(fc)
        self.wavelength = C0 / self.fc
        self.bs = np.atleast_2d(np.asarray(bs, dtype=float))
        self.area = tuple(tuple(map(float, a)) for a in area)
        self.rng = np.random.default_rng(seed)
        self.ue_height = float(ue_height)
        self.array_length = float(array_length)
        ax = np.asarray(array_axis, dtype=float)
        self.array_axis = ax / np.linalg.norm(ax)
        if not 0.0 <= bs_common <= 1.0 or not 0.0 <= single_bounce <= 1.0:
            raise ValueError("bs_common and single_bounce are shares between 0 and 1")
        if int(vr_per_cluster) < 1:
            raise ValueError("vr_per_cluster must be at least 1")
        self.mpc_gain, self.bs_common = bool(mpc_gain), float(bs_common)
        self.vr_per_cluster, self.single_bounce = int(vr_per_cluster), float(single_bounce)
        indoor = self.name.startswith("indoor")
        self.bs_sector = float(bs_sector if bs_sector is not None else (180.0 if indoor else 60.0))
        self.has_los = self.p.get("mu_K") is not None
        self._pathloss = self._pathloss_law(("InH" if indoor else "UMi") if pathloss == "default" else pathloss)
        self.k_los = [10 ** (0.1 * (self.p["mu_K"] + self.p["sigma_K"] * self.rng.standard_normal()))
                      if self.has_los else 0.0 for _ in self.bs]
        self.clusters = self._generate()

    # -- environment -------------------------------------------------------- #

    def _pathloss_law(self, law):
        if law is None:
            return lambda d, bs, ms: 20 * np.log10(4 * np.pi * d / self.wavelength)
        if callable(law):
            return lambda d, bs, ms: law(d, self.fc)
        from .scenarios import get_scenario
        sc = get_scenario(law)

        def f(d, bs, ms):
            d2 = np.maximum(np.hypot(ms[:, 0] - bs[0], ms[:, 1] - bs[1]), 1.0)
            pl, _ = sc.pathloss(d2, np.maximum(d, 1.0), bs[2], ms[:, 2], self.fc / 1e9, self.has_los,
                                u_env=(0.5, 0.5))
            return np.asarray(pl, dtype=float)
        return f

    @property
    def visible_clusters(self) -> float:
        """Average number of clusters a user sees (summed over the whole array)."""
        if self.p.get("N_C") is not None:
            return float(self.p["N_C"])
        return float(self.p["birth_rate"]) * (self.p["L_BS"] + self.array_length)

    @property
    def vr_density(self) -> float:
        """Visibility regions per square metre."""
        return self.visible_clusters / (np.pi * (self.p["R_C"] - self.p["T_C"]) ** 2)

    def _generate(self):
        rng, R = self.rng, self.p["R_C"]
        (x0, x1), (y0, y1) = self.area
        box = (x0 - R, x1 + R), (y0 - R, y1 + R)
        mean = self.vr_density * (box[0][1] - box[0][0]) * (box[1][1] - box[1][0])

        def centres(share):
            n = rng.poisson(mean * share)
            c = np.c_[rng.uniform(*box[0], n), rng.uniform(*box[1], n)]
            return [c[i:i + self.vr_per_cluster] for i in range(0, n, self.vr_per_cluster)]

        out = []
        for b, bs in enumerate(self.bs):
            if b == 0:
                out.append([self._cluster(bs, vr) for vr in centres(1.0)])
                continue
            shared = []
            for c in out[0]:
                if rng.random() < self.bs_common:
                    c.common = True
                    shared.append(self._common(c, bs))
            out.append(shared + [self._cluster(bs, vr) for vr in centres(1.0 - self.bs_common)])
        return out

    def _spreads(self):
        """Shadowing (dB) and the correlated log-normal spreads of one cluster."""
        p, rng = self.p, self.rng
        R = np.eye(4)                                    # shadowing, delay, azimuth BS, elevation BS
        for (i, j), k in {(0, 1): "rho_S_tau", (0, 2): "rho_S_psiBS", (0, 3): "rho_S_thetaBS",
                          (1, 2): "rho_tau_psiBS", (1, 3): "rho_tau_thetaBS",
                          (2, 3): "rho_psiBS_thetaBS"}.items():
            R[i, j] = R[j, i] = p[k]
        x = _psd_factor(R) @ rng.standard_normal(4)
        y = rng.standard_normal(2)

        def ln(m, s, z):
            return p[m] * 10 ** (0.1 * p[s] * z)
        ang = [ln("m_psiBS", "S_psiBS", x[2]), ln("m_thetaBS", "S_thetaBS", x[3]),
               ln("m_psiMS", "S_psiMS", y[0]), ln("m_thetaMS", "S_thetaMS", y[1])]
        return (p["sigma_S"] * x[0], ln("m_tau", "S_tau", x[1]) * 1e-6,
                *np.deg2rad(np.minimum(ang, 80.0)))

    def _cluster(self, bs, vr):
        p, rng = self.p, self.rng
        shadow, tau_c, psi_b, th_b, psi_m, th_m = self._spreads()
        ms = np.array([*vr[0], self.ue_height])
        base = ms - bs
        d0 = np.linalg.norm(base[:2])
        d_tot = d0 + C0 * rng.uniform(0.0, p["tau_B"]) * 1e-6
        az0 = np.arctan2(base[1], base[0])
        az_b = az0 + np.deg2rad(rng.uniform(-self.bs_sector, self.bs_sector))
        single = bool(rng.random() < self.single_bounce)
        n = int(p["N_MPC"])
        u = _truncated_normal(rng, (n, 3))
        # along the line of sight of the cluster: half of the delay spread on each leg
        depth = C0 * tau_c / 2
        dir_b = np.array([np.cos(az_b), np.sin(az_b), 0.0])
        if single:                                       # on the ellipse of the total delay
            r = max((d_tot ** 2 - d0 ** 2) / max(2 * (d_tot - d0 * np.cos(az_b - az0)), 1e-6), 1.0)
            r = min(r, d_tot)
            centre = np.array([bs[0], bs[1], 0.0]) + r * dir_b
            centre[2] = bs[2] + base[2] * r / d_tot
            pts = self._ellipsoid(centre, dir_b, u, depth, r * np.tan(psi_b), r * np.tan(th_b))
            b_pts, m_pts, link = pts, pts, 0.0
            r_m = np.linalg.norm(centre[:2] - ms[:2])
        else:                                            # both images have the same width
            az_m = rng.uniform(-np.pi, np.pi)
            dir_m = np.array([np.cos(az_m), np.sin(az_m), 0.0])
            tb, tm = np.tan(psi_b), np.tan(psi_m)
            used = rng.uniform(0.5, 1.0) * d_tot
            r, r_m = used * tm / (tb + tm), used * tb / (tb + tm)
            cb = np.array([bs[0], bs[1], bs[2] + base[2] * r / d_tot]) + r * dir_b
            cm = np.array([ms[0], ms[1], ms[2] - base[2] * r_m / d_tot]) + r_m * dir_m
            b_pts = self._ellipsoid(cb, dir_b, u, depth, r * tb, r * np.tan(th_b))
            m_pts = self._ellipsoid(cm, dir_m, u, depth, r_m * tm, r_m * np.tan(th_m))
            link = (d_tot - used) / C0
        if p["mu_XPR"] == 0 and p["sigma_XPR"] == 0:     # one polarisation measured: no value
            xpr = np.full(n, np.inf)
        else:
            xpr = 10 ** (0.1 * (p["mu_XPR"] + p["sigma_XPR"] * rng.standard_normal(n)))
        c = Cluster(b_pts, m_pts, link, vr, shadow, rng.uniform(0, 2 * np.pi, (n, 4)), xpr, None, None,
                    single=single, spreads=(tau_c, psi_b, th_b, psi_m, th_m))
        if self.mpc_gain and (p.get("mu_RMPC") is not None or p.get("sigma_g") is not None):
            c.mpc_width = (np.full(n, p["sigma_g"]) if p.get("sigma_g") is not None else
                           10 ** (0.1 * (p["mu_RMPC"] + p["sigma_RMPC"] * rng.standard_normal(n))))
            rad, phi = p["R_C"] * np.sqrt(rng.random((len(vr), n))), rng.uniform(0, 2 * np.pi, (len(vr), n))
            c.mpc_centres = vr[:, None] + np.stack([rad * np.cos(phi), rad * np.sin(phi)], -1)
        if p.get("L_BS") is not None:
            c.bs_range, c.bs_slope = self._array_range()
        return c

    def _array_range(self):
        """Visible stretch of a cluster given that it touches the array: alive at the
        first element, or born along the array (Theorem 1 of arXiv:1905.04931)."""
        L, mean = self.array_length, self.p["L_BS"]
        life = self.rng.exponential(mean)
        slope = self.p["mu_BS"] + self.p["sigma_BS"] * self.rng.standard_normal()
        if self.rng.random() < mean / (mean + L):        # exponential lifetimes have no memory
            return (-np.inf, -L / 2 + life), slope
        a = self.rng.uniform(-L / 2, L / 2)
        return (a, a + life), slope

    def _common(self, c, bs):
        """The same physical cluster for another base station."""
        extra = {}
        if self.p.get("L_BS") is not None:
            extra = dict(zip(("bs_range", "bs_slope"), self._array_range()))
        n = c.n_mpc
        new = Cluster(c.bs_points, c.ms_points, c.link_delay, c.vr, c.shadow_db,
                      self.rng.uniform(0, 2 * np.pi, (n, 4)), c.xpr, c.mpc_centres, c.mpc_width,
                      single=c.single, common=True, spreads=c.spreads, **extra)
        return new

    @staticmethod
    def _ellipsoid(centre, axis, u, depth, width, height):
        side = np.array([-axis[1], axis[0], 0.0])
        return centre + u[:, :1] * depth * axis + u[:, 1:2] * width * side + u[:, 2:] * height * np.array([0, 0, 1.0])

    # -- channels ----------------------------------------------------------- #

    def _decay(self, excess):
        """Cluster power against the excess delay (s), flat beyond the cut-off."""
        us = np.clip(np.asarray(excess) * 1e6, 0.0, self.p["tau_B"])
        return 10 ** (-0.1 * self.p["k_tau"] * us)

    def _mean_power(self):
        """Expected sum of the cluster powers seen by one antenna."""
        p = self.p
        per_antenna = (p["birth_rate"] * p["L_BS"]) if p.get("N_C") is None else p["N_C"]
        a = 0.1 * np.log(10) * p["k_tau"] * p["tau_B"]
        return (per_antenna * np.exp((0.1 * np.log(10) * p["sigma_S"]) ** 2 / 2) * (1 - np.exp(-a)) / a)

    def visible(self, positions, b: int = 0, threshold: float = 0.1):
        """Which clusters of base station ``b`` each position (N, 2 or 3) sees: a
        boolean ``(N, clusters)`` with amplitude gain above ``threshold``."""
        q = np.atleast_2d(np.asarray(positions, dtype=float))[:, :2]
        return np.stack([self._vr_gain(c, q)[0] > threshold for c in self.clusters[b]], 1) \
            if self.clusters[b] else np.zeros((len(q), 0), bool)

    def _vr_gain(self, c, q):
        d = np.linalg.norm(q[:, None] - c.vr[None], axis=-1)             # (T, V)
        k = np.argmin(d, 1)
        g = visibility_gain(d[np.arange(len(q)), k], self.p["R_C"], self.p["T_C"], self.wavelength)
        return np.where(d[np.arange(len(q)), k] < 3 * self.p["R_C"], g, 0.0), k

    def _mpc_gain(self, c, q, k):
        """Amplitude per component (T, N), with unit expected cluster power."""
        if c.mpc_width is None:
            return np.full((len(q), c.n_mpc), 1.0 / np.sqrt(c.n_mpc))
        d2 = np.sum((q[:, None] - c.mpc_centres[k]) ** 2, -1)
        s2, r2 = c.mpc_width ** 2, self.p["R_C"] ** 2
        mean = np.sum(s2 / r2 * -np.expm1(-r2 / s2))     # average of g^2 over the disc
        return np.exp(-d2 / (2 * s2)) / np.sqrt(mean)

    def channel(self, rx, tx=None, b: int = 0, threshold_db: float = 60.0):
        """:class:`~propagon.Channel` from base station ``b`` to the receiver ``rx``
        along its track. ``tx`` (a :class:`~propagon.Transmitter`) gives the array; its
        position must be the one of the base station. Distances are exact for every
        antenna element at both ends (spherical waves). Components more than
        ``threshold_db`` below the strongest at all snapshots are dropped."""
        from .layout import Transmitter
        from .simulation import Channel
        bs = self.bs[b]
        tx = Transmitter(position=bs) if tx is None else tx
        if not np.allclose(tx.position, bs, atol=1e-6):
            raise ValueError("the transmitter must stand at the position of its base station")
        ta, ra = tx.array.with_fc(self.fc), rx.array.with_fc(self.fc)
        ms = np.asarray(rx.track.positions, dtype=float)
        ori = np.asarray(rx.track.orientations, dtype=float)
        T = len(ms)
        q = ms[:, :2]
        d_los = np.linalg.norm(ms - bs, axis=1)
        P_b, P_m, link, amp, mats, lo, hi, slope, ids = [], [], [], [], [], [], [], [], []
        for i, c in enumerate(self.clusters[b]):
            g, k = self._vr_gain(c, q)
            if g.max() < 10 ** (-threshold_db / 20):
                continue
            tau = (np.linalg.norm(c.bs_points.mean(0) - bs) + np.linalg.norm(c.ms_points.mean(0) - ms, axis=1)) / C0 \
                + c.link_delay
            S = 10 ** (0.1 * c.shadow_db) * self._decay(tau - d_los / C0)
            a = (g * np.sqrt(S))[:, None] * self._mpc_gain(c, q, k)      # (T, N)
            P_b.append(c.bs_points), P_m.append(c.ms_points)
            link.append(np.full(c.n_mpc, c.link_delay)), amp.append(a)
            mats.append(_ray_matrix(1.0 + 1.0 / c.xpr, c.xpr, c.phases))         # co-polar part of unit power
            for lst, v in ((lo, c.bs_range[0]), (hi, c.bs_range[1]), (slope, c.bs_slope), (ids, i)):
                lst.append(np.full(c.n_mpc, v))
        e_pos = ta.positions_gcs(tx.orientation)                         # (S, 3)
        norm = 1.0 / (self._mean_power() * (1.0 + (np.exp((0.1 * np.log(10) * self.p["sigma_K"]) ** 2 / 2)
                                                   * 10 ** (0.1 * self.p["mu_K"]) if self.has_los else 0.0)))
        scale = np.sqrt(norm) * 10 ** (-self._pathloss(d_los, bs, ms) / 20)              # (T,)
        coeffs, delays = [], []
        if P_b:
            P_b, P_m, link, amp = np.concatenate(P_b), np.concatenate(P_m), np.concatenate(link), np.concatenate(amp, 1)
            keep = amp.max(0) > amp.max() * 10 ** (-threshold_db / 20)
            P_b, P_m, link, amp = P_b[keep], P_m[keep], link[keep], amp[:, keep]
            mats, lo, hi, slope, ids = (np.concatenate(v)[keep] for v in (mats, lo, hi, slope, ids))
            s = e_pos @ self.array_axis                                  # element coordinate on the array
            vis = ((s[:, None] >= lo) & (s[:, None] <= hi)) * 10 ** (slope * s[:, None] / 20)
            c, t = self._propagate(bs, e_pos, ta, tx.orientation, ms, ra, ori, P_b, P_m, link, mats, vis)
            coeffs.append(c * (amp * scale[:, None])[:, None, None])
            delays.append(t)
        else:
            ids = np.zeros(0, int)
        if self.has_los:
            sees = visibility_gain(np.linalg.norm(q - bs[:2], axis=1), self.p["R_L"], self.p["T_L"], self.wavelength)
            a_los = np.sqrt(self.k_los[b] * self._mean_power()) * sees * scale
            m = np.array([[[1.0, 0.0], [0.0, -1.0]]], dtype=complex)
            c, t = self._propagate(bs, e_pos, ta, tx.orientation, ms, ra, ori, None, None, np.zeros(1), m,
                                   np.ones((len(e_pos), 1)))
            coeffs.insert(0, c * a_los[:, None, None, None]), delays.insert(0, t)
            ids = np.r_[-1, ids]
        if not coeffs:
            shape = (T, len(ra.positions_gcs(ori[0])), len(e_pos), 1)
            coeffs, delays, ids = [np.zeros(shape, complex)], [np.broadcast_to((d_los / C0)[:, None, None, None], shape)], np.array([-1])
        coeff, el = np.concatenate(coeffs, -1), np.concatenate(delays, -1)
        W_t, W_r = ta.port_weights(), ra.port_weights()
        if W_t is not None:
            coeff = np.einsum("tusp,sb->tubp", coeff, W_t)
        if W_r is not None:
            coeff = np.einsum("tusp,ua->tasp", coeff, W_r)
        mean_delay = el.mean(axis=(1, 2))
        same = W_t is None and W_r is None
        return Channel(coeff=coeff, delays=mean_delay, fc=self.fc, times=rx.track.times, rx_positions=ms,
                       tx_position=bs, state="LOS" if self.has_los else "NLOS", los=self.has_los,
                       loss_db=self._pathloss(d_los, bs, ms), lsp={}, name="COST 2100 " + self.name,
                       path_info=dict(cluster=ids, model="COST 2100", source=self.p.get("source", "user")),
                       element_delays=el if same and el.shape[1] * el.shape[2] > 1 else None)

    def _propagate(self, bs, e_pos, ta, t_ori, ms, ra, ori, P_b, P_m, link, mats, vis):
        """Coefficients and delays (T, U, S, P) of paths through given points; ``None``
        points mean the direct path."""
        T, k = len(ms), 2 * np.pi / self.wavelength
        cs, ts = [], []
        for t in range(T):
            r_pos = ra.positions_gcs(ori[t])
            if P_b is None:
                v = ms[t] - bs
                dod, doa = v[None] / np.linalg.norm(v), -v[None] / np.linalg.norm(v)
                D = np.linalg.norm((ms[t] + r_pos)[:, None] - (bs + e_pos)[None], axis=-1)[..., None]
            else:
                dod, doa = P_b - bs, P_m - ms[t]
                dod = dod / np.linalg.norm(dod, axis=1, keepdims=True)
                doa = doa / np.linalg.norm(doa, axis=1, keepdims=True)
                d_t = np.linalg.norm(P_b[None] - (bs + e_pos)[:, None], axis=-1)         # (S, P)
                d_r = np.linalg.norm(P_m[None] - (ms[t] + r_pos)[:, None], axis=-1)      # (U, P)
                D = d_r[:, None] + d_t[None] + C0 * link
            Ft = np.stack(ta.field_gcs(dod, t_ori), 0)                   # (2, P, S)
            Fr = np.stack(ra.field_gcs(doa, ori[t]), 0)                  # (2, P, U)
            G = np.einsum("apu,pab,bps->usp", Fr, mats, Ft, optimize=True)
            cs.append(G * vis[None] * np.exp(-1j * k * D))
            ts.append(D / C0)
        return np.stack(cs), np.stack(ts)
