"""Map-based hybrid channel model, TR 38.901 Clause 8 (2.0, module 5).

The ray tracer gives the deterministic paths of each link (Clause 8.4 Step 3).
This module adds the stochastic part of Steps 4-12: large-scale parameters of
the scenario table (Table 7.5-6), random clusters whose delays, powers and
angles are drawn around the deterministic ones, intra-cluster rays for every
cluster, cross-polarization ratios and random phases. The result is again a
:class:`~propagon.raytrace.Paths` object (one entry per ray), so coverage maps,
``to_channel`` and every antenna array work unchanged.

    rt = pg.RayTracer(scene, max_depth=2, diffraction=True)
    paths = rt.trace(tx, rx, fc=28e9)
    hyb = pg.HybridModel("UMi").apply(paths)     # rays of deterministic + random clusters
    hyb.gain_db(), hyb.delay_spread(), hyb.to_channel(tx_array=bs)

Choices this module makes where Clause 8 leaves room (all documented):

* One frequency bin (``K_B = 1``), Steps 9-10 with the Table 7.5-3 offsets.
* The LOS path keeps its ray-traced polarization matrix and phase (``M = 1``).
* Ray polarization matrices are normalised to the cluster power
  (``|a_tt|^2 + |a_pt|^2 = P/M`` for a theta-polarised transmitter), so the
  ray-traced power of a deterministic cluster is kept.
* ``no_path="3gpp"`` (not part of Clause 8, which sets the channel to zero when
  the ray tracer finds no path) fills such links with a TR 38.901 Clause 7.5
  NLOS channel: path loss and shadow fading of the scenario and its clusters.
"""
from __future__ import annotations

import math

import numpy as np

from .clusters import _C_PHI, _C_THETA, _table, ray_offsets
from .geometry import SPEED_OF_LIGHT, angles_of, fold_zenith_deg, wrap_deg
from .raytrace import KIND_LOS, Paths

KIND_RANDOM = 5      # ray of a random (stochastic) cluster


def _unit(theta_deg, phi_deg):
    t, p = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)


def _circ_mean_deg(p, ang_deg):
    return float(np.rad2deg(np.angle(np.sum(p * np.exp(1j * np.deg2rad(ang_deg))))))


def _ray_matrix(power, kappa, phases):
    """2 x 2 ray matrices (rows: arrival theta/phi, columns: departure
    theta/phi), TR 38.901 eq. (8.4-27) form, normalised to ``power`` for a
    theta-polarised transmitter."""
    ik = 1.0 / np.sqrt(kappa)
    e = np.exp(1j * phases)
    m = np.empty(np.shape(power) + (2, 2), complex)
    m[..., 0, 0] = e[..., 0]
    m[..., 0, 1] = ik * e[..., 1]
    m[..., 1, 0] = ik * e[..., 2]
    m[..., 1, 1] = e[..., 3]
    return m * np.sqrt(np.asarray(power) / (1.0 + 1.0 / kappa))[..., None, None]


class HybridModel:
    """Stochastic completion of ray-traced paths (TR 38.901 Clause 8.4).

    ``scenario``: name or object of the 3GPP scenario whose Table 7.5-6
    parameters drive the random part (``"UMi"``, ``"UMa"``, ``"InH"``, ...).
    ``n_random``: ``L'_RC``, random clusters drawn before removal (default: the
    table's cluster count). ``p0``: probability of the minimum inter-arrival
    gap (Step 5, default 0.2). ``threshold_db``: weak-path and weak-cluster
    removal (25 dB). ``no_path``: ``"zero"`` (Clause 8) or ``"3gpp"`` (Clause
    7.5 NLOS channel for links without a deterministic path). ``o2i``: indoor
    receivers (ZOA centre 90 degrees)."""

    def __init__(self, scenario="UMi", n_random: int | None = None, p0: float = 0.2,
                 threshold_db: float = 25.0, no_path: str = "zero", o2i: bool = False,
                 tx_pol: str = "V", seed: int = 0):
        from .scenarios import get_scenario
        self.scenario = get_scenario(scenario) if isinstance(scenario, str) else scenario
        self.n_random = n_random
        self.p0 = float(p0)
        self.threshold_db = float(threshold_db)
        if no_path not in ("zero", "3gpp"):
            raise ValueError("no_path must be 'zero' or '3gpp'")
        self.no_path = no_path
        self.o2i = bool(o2i)
        self.tx_pol = tx_pol
        self.seed = seed

    # ------------------------------------------------------------------ #
    def _params(self, los: bool, fc: float, d2d: float, h_ut: float, h_bs: float):
        state = "O2I" if self.o2i else ("LOS" if los else "NLOS")
        try:
            return state, self.scenario.link_params(state, min(fc / 1e9, 100.0), d2d, h_ut, h_bs,
                                                    outdoor_los=bool(los))
        except (KeyError, ValueError):
            state = "LOS" if los else "NLOS"
            return state, self.scenario.params(state, min(fc / 1e9, 100.0), d2d, h_ut, h_bs)

    @staticmethod
    def _lsps(p, los, rng):
        from .scenarios.tr38901 import LSP_NAMES
        from .simulation import psd_sqrt
        x = psd_sqrt(p.corr) @ rng.standard_normal(len(LSP_NAMES))
        lsp = {}
        for i, n in enumerate(LSP_NAMES):
            if n in ("SF", "K"):
                continue
            v = 10 ** (p.mu[n] + p.sigma[n] * x[i])
            lsp[n] = float(min(v, 104.0) if n in ("ASD", "ASA") else min(v, 52.0) if n in ("ZSD", "ZSA") else v)
        lsp["K"] = float(p.mu["K"] + p.sigma["K"] * x[1]) if los else -np.inf
        lsp["SF_n"] = float(x[0])
        return lsp

    # ------------------------------------------------------------------ #
    def link(self, paths: Paths, i: int, rng: np.random.Generator, floor=lambda x, y: 0.0) -> dict:
        """Rays of receiver ``i``: dict of arrays ``a (R, 2, 2)``, ``delay``,
        ``dod``, ``doa``, ``kind``, ``cluster``, ``deterministic`` and ``info``. ``floor(x, y)``: height of the ground."""
        fc = paths.fc
        v = paths.valid[i]
        pw = paths.path_gain(self.tx_pol)[i, v]
        tx, rx = paths.tx, paths.rx[i]
        d2d = float(max(np.hypot(*(rx[:2] - tx[:2])), 1.0))
        h_bs, h_ut = float(tx[2]) - floor(*tx[:2]), float(rx[2]) - floor(*rx[:2])
        if not v.any() or pw.max() <= 0:
            if self.no_path == "3gpp":
                return self._fallback(paths, i, rng, d2d, h_ut, h_bs)
            return dict(empty=True, info=dict(L_RT=0, L_RC=0, state="none"))
        # Step 3: keep paths within threshold of the strongest
        keep = pw >= pw.max() * 10 ** (-self.threshold_db / 10)
        A_rt = paths.a[i, v][keep]
        d_abs = paths.delay[i, v][keep]
        dod_rt, doa_rt = paths.dod[i, v][keep], paths.doa[i, v][keep]
        kind_rt = paths.kind[i, v][keep]
        P_rt = pw[keep]
        order = np.argsort(d_abs, kind="stable")
        A_rt, d_abs, dod_rt, doa_rt, kind_rt, P_rt = (x[order] for x in (A_rt, d_abs, dod_rt, doa_rt, kind_rt, P_rt))
        tau_rt = d_abs - d_abs[0]
        L_rt = len(P_rt)
        los = bool(kind_rt[0] == KIND_LOS)
        state, p = self._params(los, fc, d2d, h_ut, h_bs)
        # Step 4: large-scale parameters
        lsp = self._lsps(p, los and state == "LOS", rng)
        DS, r_tau = lsp["DS"], p.r_tau
        k_db = lsp["K"]
        k_lin = 10 ** (k_db / 10) if np.isfinite(k_db) else 0.0
        # Step 5: delays of random clusters, eq. (8.4-1)-(8.4-3)
        L_rc0 = int(self.n_random if self.n_random is not None else p.n_clusters)
        mean_rt = float(tau_rt.mean())
        mu_tau = r_tau * DS + L_rt / (L_rc0 + 1) * (r_tau * DS - mean_rt)
        mu_rc = max(mu_tau, mean_rt)
        X = rng.random(L_rc0 + 1)
        tp = -mu_rc * np.log(np.maximum(X, 1e-300))
        c_tau = (0.7705 - 0.0433 * k_db + 0.0002 * k_db ** 2 + 0.000017 * k_db ** 3) if k_lin > 0 else 1.0
        t1 = np.sort(tp - tp.min())                       # C_tau = 1 (for the powers)
        tau_th = mu_rc * math.log(1.0 / (1.0 - self.p0))
        tau_s = t1 / c_tau
        rm = np.zeros(len(t1), bool)
        rm[0] = True
        rm |= np.any(np.abs(tau_s[:, None] - tau_rt[None, :]) < tau_th, axis=1)
        tau_rc, t1_rc = tau_s[~rm], t1[~rm]
        L_rc = len(tau_rc)
        # Step 6: powers, eq. (8.4-4)-(8.4-9)
        z_rc = rng.standard_normal(L_rc) * p.zeta
        z_rt = rng.standard_normal(L_rt) * p.zeta
        V_rc = np.exp(-t1_rc * (r_tau - 1) / (r_tau * DS)) * 10 ** (-z_rc / 10)
        V_rt = np.exp(-tau_rt * (r_tau - 1) / (r_tau * DS)) * 10 ** (-z_rt / 10)
        Avals = k_lin if los else 0.0
        S = V_rc.sum() + V_rt.sum()
        Prc_v = V_rc / S / (Avals + 1)
        Prt_v = V_rt / S / (Avals + 1)
        Prt_v[0] += Avals / (Avals + 1)
        P_rc = P_rt.sum() / Prt_v.sum() * Prc_v
        # Step 7: angles of the random clusters, eq. (8.4-10)-(8.4-18)
        pmax = max(P_rc.max() if L_rc else 0.0, P_rt.max())
        n_tot = L_rc + L_rt
        c_phi = _table((p.extra or {}).get("c_phi_table") or _C_PHI, max(n_tot, 2))
        c_th = _table((p.extra or {}).get("c_theta_table") or _C_THETA, max(n_tot, 2))
        if los and k_lin > 0:
            c_phi *= 1.1035 - 0.028 * k_db - 0.002 * k_db ** 2 + 0.0001 * k_db ** 3
            c_th *= 1.3086 + 0.0339 * k_db - 0.0077 * k_db ** 2 + 0.0002 * k_db ** 3
        zod_t, aod_t = (np.rad2deg(a) for a in angles_of(dod_rt))
        zoa_t, aoa_t = (np.rad2deg(a) for a in angles_of(doa_rt))
        rel = np.maximum(P_rc / pmax, 1e-12)

        def az(spread, centre):
            a = 2 * (spread / 1.4) * np.sqrt(-np.log(rel)) / c_phi
            return rng.choice([-1.0, 1.0], L_rc) * a + rng.standard_normal(L_rc) * spread / 7 + centre

        def ze(spread, centre, off=0.0):
            a = -spread * np.log(rel) / c_th
            return rng.choice([-1.0, 1.0], L_rc) * a + rng.standard_normal(L_rc) * spread / 7 + centre + off

        aoa_rc = az(lsp["ASA"], _circ_mean_deg(P_rt, aoa_t))
        aod_rc = az(lsp["ASD"], _circ_mean_deg(P_rt, aod_t))
        zoa_rc = ze(lsp["ZSA"], 90.0 if self.o2i else _circ_mean_deg(P_rt, zoa_t))
        zod_rc = ze(lsp["ZSD"], _circ_mean_deg(P_rt, zod_t), p.zod_offset)
        # Step 8: merge, drop clusters 25 dB below the strongest
        floor = pmax * 10 ** (-self.threshold_db / 10)
        k_rt = P_rt >= floor
        k_rt[0] = True
        k_rc = P_rc >= floor
        # Steps 9-12: rays
        M = int(p.n_rays)
        off = ray_offsets(M)
        c_zsd = (p.extra or {}).get("c_zsd") or 3.0 / 8.0 * 10 ** p.mu["ZSD"]
        rays_a, rays_d, rays_dod, rays_doa, rays_kind, rays_cl, rays_det, rays_of = [], [], [], [], [], [], [], []
        at = np.flatnonzero(v)[keep][order]                      # the path of every deterministic cluster
        cid = 0
        tau0 = d_abs[0]
        for j in np.flatnonzero(k_rt):
            if j == 0 and los:                                   # LOS: one ray, ray-traced
                rays_a.append(A_rt[0][None])
                rays_d.append(d_abs[:1])
                rays_dod.append(dod_rt[:1])
                rays_doa.append(doa_rt[:1])
                rays_kind.append(kind_rt[:1])
            else:
                a_ = A_rt[j]
                co = abs(a_[0, 0]) ** 2 + abs(a_[1, 1]) ** 2
                cr = abs(a_[0, 1]) ** 2 + abs(a_[1, 0]) ** 2
                mu_x = 10 * np.log10(np.clip(co / max(cr, 1e-30), 1e-3, 1e6))
                kap = 10 ** ((mu_x + p.xpr_sigma * rng.standard_normal(M)) / 10)
                ang = self._ray_angles(aoa_t[j], aod_t[j], zoa_t[j], zod_t[j], off, p, c_zsd, rng)
                rays_a.append(_ray_matrix(np.full(M, P_rt[j] / M), kap, rng.uniform(-np.pi, np.pi, (M, 4))))
                rays_d.append(np.full(M, d_abs[j]))
                rays_dod.append(_unit(ang[3], ang[1]))
                rays_doa.append(_unit(ang[2], ang[0]))
                rays_kind.append(np.full(M, kind_rt[j]))
            rays_cl.append(np.full(len(rays_d[-1]), cid))
            rays_det.append(np.ones(len(rays_d[-1]), bool))
            rays_of.append(np.full(len(rays_d[-1]), at[j]))
            cid += 1
        for n in np.flatnonzero(k_rc):
            kap = 10 ** ((p.xpr_mu + p.xpr_sigma * rng.standard_normal(M)) / 10)
            ang = self._ray_angles(aoa_rc[n], aod_rc[n], zoa_rc[n], zod_rc[n], off, p, c_zsd, rng)
            rays_a.append(_ray_matrix(np.full(M, P_rc[n] / M), kap, rng.uniform(-np.pi, np.pi, (M, 4))))
            rays_d.append(np.full(M, tau0 + tau_rc[n]))
            rays_dod.append(_unit(ang[3], ang[1]))
            rays_doa.append(_unit(ang[2], ang[0]))
            rays_kind.append(np.full(M, KIND_RANDOM))
            rays_cl.append(np.full(M, cid))
            rays_det.append(np.zeros(M, bool))
            rays_of.append(np.full(M, -1))
            cid += 1
        cat = np.concatenate
        return dict(empty=False, a=cat(rays_a), delay=cat(rays_d), dod=cat(rays_dod), doa=cat(rays_doa),
                    kind=cat(rays_kind).astype(int), cluster=cat(rays_cl), deterministic=cat(rays_det),
                    path=cat(rays_of), info=dict(L_RT=int(k_rt.sum()), L_RC=int(k_rc.sum()), state=state, lsp=lsp,
                              P_RT=float(P_rt.sum()), P_RC=float(P_rc[k_rc].sum())))

    @staticmethod
    def _ray_angles(aoa, aod, zoa, zod, off, p, c_zsd, rng):
        """Ray angles of one cluster: Table 7.5-3 offsets scaled by the
        intra-cluster spreads, randomly coupled (Step 9, eq. 8.4-19 - 8.4-21)."""
        return (wrap_deg(aoa + p.c_asa * rng.permutation(off)),
                wrap_deg(aod + p.c_asd * rng.permutation(off)),
                fold_zenith_deg(zoa + p.c_zsa * rng.permutation(off)),
                fold_zenith_deg(zod + c_zsd * rng.permutation(off)))

    def _fallback(self, paths, i, rng, d2d, h_ut, h_bs):
        """Clause 7.5 NLOS channel for a link without any ray-traced path."""
        from .clusters import generate_clusters
        fc = paths.fc
        tx, rx = paths.tx, paths.rx[i]
        state, p = self._params(False, fc, d2d, h_ut, h_bs)
        lsp = self._lsps(p, False, rng)
        d3 = float(np.linalg.norm(rx - tx))
        pl, sf_sigma = self.scenario.pathloss(d2d, d3, h_bs, h_ut, fc / 1e9, False)
        loss = float(pl) - float(sf_sigma) * lsp["SF_n"]
        k = (rx - tx) / max(d3, 1e-9)
        zod0, aod0 = (math.degrees(a) for a in angles_of(k))
        zoa0, aoa0 = (math.degrees(a) for a in angles_of(-k))
        cs = generate_clusters(p, lsp, False, dict(aod=aod0, zod=zod0, aoa=aoa0, zoa=zoa0), self.o2i, rng)
        P = cs.ray_powers().ravel() * 10 ** (-loss / 10)
        kap = cs.xpr.ravel()
        a = _ray_matrix(P, kap, cs.phases.reshape(-1, 4))
        R = len(P)
        return dict(empty=False, a=a, delay=d3 / SPEED_OF_LIGHT + cs.ray_delays.ravel(),
                    dod=_unit(cs.zod.ravel(), cs.aod.ravel()), doa=_unit(cs.zoa.ravel(), cs.aoa.ravel()),
                    kind=np.full(R, KIND_RANDOM), cluster=np.repeat(np.arange(cs.n_clusters), cs.n_rays),
                    deterministic=np.zeros(R, bool), path=np.full(R, -1),
                    info=dict(L_RT=0, L_RC=int(cs.n_clusters), state="NLOS (Clause 7.5 fill)", lsp=lsp,
                              P_RT=0.0, P_RC=float(P.sum()), loss_db=loss))

    # ------------------------------------------------------------------ #
    def apply(self, paths: Paths, scene=None) -> Paths:
        """Hybrid rays for every receiver of ``paths`` as a new :class:`Paths`
        (``kind`` 5 marks rays of random clusters; ``info['cluster']``,
        ``info['deterministic']`` and ``info['links']`` describe them).
        ``scene``: antenna heights count from its ground or terrain (default: from
        ``z = 0``). Velocities and the Doppler shifts of the paths carry over: a
        ray around a path has the shift of the path, changed by its own angles."""
        rng = np.random.default_rng(self.seed)
        floor = (lambda x, y: 0.0) if scene is None else scene.floor
        links = [self.link(paths, i, rng, floor) for i in range(paths.n_rx)]
        R = max([len(L["delay"]) for L in links if not L["empty"]] + [1])
        N = paths.n_rx
        a = np.zeros((N, R, 2, 2), complex)
        delay = np.zeros((N, R))
        dod = np.zeros((N, R, 3))
        doa = np.zeros((N, R, 3))
        kind = np.full((N, R), -1)
        valid = np.zeros((N, R), bool)
        cluster = np.full((N, R), -1)
        det = np.zeros((N, R), bool)
        moving = paths.doppler is not None
        doppler = np.zeros((N, R)) if moving else None
        vt = np.zeros(3) if paths.tx_velocity is None else np.asarray(paths.tx_velocity, float)
        vr = np.zeros((N, 3)) if paths.rx_velocity is None else np.asarray(paths.rx_velocity, float)
        for i, L in enumerate(links):
            if L["empty"]:
                continue
            r = len(L["delay"])
            o = np.argsort(L["delay"], kind="stable")
            a[i, :r], delay[i, :r] = L["a"][o], L["delay"][o]
            dod[i, :r], doa[i, :r], kind[i, :r] = L["dod"][o], L["doa"][o], L["kind"][o]
            cluster[i, :r], det[i, :r] = L["cluster"][o], L["deterministic"][o]
            valid[i, :r] = True
            if moving:
                k = L["path"][o]
                f = (dod[i, :r] @ vt + doa[i, :r] @ vr[i]) * paths.fc / SPEED_OF_LIGHT
                own = paths.doppler[i, k] - (paths.dod[i, k] @ vt + paths.doa[i, k] @ vr[i]) * paths.fc / SPEED_OF_LIGHT
                doppler[i, :r] = f + np.where(k >= 0, own, 0.0)          # own: what moving things in the scene add to the path
        info = dict(paths.info)
        info.update(hybrid=True, scenario=getattr(self.scenario, "name", str(self.scenario)),
                    cluster=cluster, deterministic=det, links=[L["info"] for L in links])
        return Paths(tx=paths.tx.copy(), rx=paths.rx.copy(), fc=paths.fc, a=a, delay=delay, dod=dod, doa=doa,
                     kind=kind, order=np.where(valid, 0, -1), points=np.full((N, R, 1, 3), np.nan),
                     faces=np.full((N, R, 1), -1), valid=valid, info=info, doppler=doppler,
                     tx_velocity=paths.tx_velocity, rx_velocity=paths.rx_velocity, tx_axes=paths.tx_axes,
                     rx_axes=paths.rx_axes)


def hybrid_paths(paths: Paths, scenario="UMi", **kw) -> Paths:
    """Shortcut for ``HybridModel(scenario, **kw).apply(paths)``."""
    return HybridModel(scenario, **kw).apply(paths)
