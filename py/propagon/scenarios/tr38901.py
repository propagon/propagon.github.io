"""3GPP TR 38.901 (V17/V18) scenario parameters: UMa, UMi-Street Canyon, RMa and
InH-Office.

Every scenario exposes

* :meth:`los_probability` - Table 7.4.2-1
* :meth:`pathloss` - Table 7.4.1-1 (returns mean path loss and shadow-fading std)
* :meth:`params` - large- and small-scale parameters, Tables 7.5-6 to 7.5-11

Frequencies are in GHz and distances in metres inside this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

C = 299_792_458.0
LSP_NAMES = ("SF", "K", "DS", "ASD", "ASA", "ZSD", "ZSA")


@dataclass
class LinkParams:
    """Scenario parameters for one link state (LOS, NLOS or O2I)."""

    state: str
    mu: dict  # log10 means for DS [s], ASD/ASA/ZSD/ZSA [deg]; K in dB
    sigma: dict  # matching standard deviations; SF in dB
    corr: np.ndarray  # 7x7 cross-correlation in LSP_NAMES order
    corr_dist: dict  # decorrelation distances [m]
    r_tau: float
    xpr_mu: float
    xpr_sigma: float
    n_clusters: int
    n_rays: int
    c_ds: float  # cluster delay spread [s]
    c_asd: float
    c_asa: float
    c_zsa: float
    zeta: float  # per-cluster shadowing [dB]
    zod_offset: float = 0.0  # [deg]
    extra: dict = field(default_factory=dict)


def _corr(**pairs) -> np.ndarray:
    idx = {n.lower(): i for i, n in enumerate(LSP_NAMES)}
    m = np.eye(len(LSP_NAMES))
    for key, v in pairs.items():
        a, b = key.split("_")
        i, j = idx[a], idx[b]
        m[i, j] = m[j, i] = v
    return m


def _lg(x):
    return np.log10(x)


class Scenario:
    """Base class. Subclasses fill in the 38.901 tables."""

    name = "base"
    h_bs_default = 25.0
    los_corr_dist = 50.0  # spatial consistency of the LOS state (Table 7.6.3.1-2)
    o2i_corr_dist = 50.0
    r_min_scatterer = 10.0  # minimum last-bounce distance used by the drifting model
    indoor = False

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        raise NotImplementedError

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        raise NotImplementedError

    def params(self, state, fc, d2d, h_ut, h_bs) -> LinkParams:
        raise NotImplementedError

    def __repr__(self):
        return f"<Scenario {self.name}>"


# --------------------------------------------------------------------------- #
# O2I penetration loss (Sec. 7.4.3)
# --------------------------------------------------------------------------- #


def o2i_loss(fc, high_loss, d2d_in, rng):
    """Building penetration + indoor loss in dB for each user."""
    fc = np.asarray(fc, dtype=float)
    l_glass = 2 + 0.2 * fc
    l_iirglass = 23 + 0.3 * fc
    l_concrete = 5 + 4 * fc
    low = 5 - 10 * np.log10(0.3 * 10 ** (-l_glass / 10) + 0.7 * 10 ** (-l_concrete / 10))
    high = 5 - 10 * np.log10(0.7 * 10 ** (-l_iirglass / 10) + 0.3 * 10 ** (-l_concrete / 10))
    high_loss = np.asarray(high_loss, dtype=bool)
    pl_tw = np.where(high_loss, high, low)
    sigma = np.where(high_loss, 6.5, 4.4)
    pl_in = 0.5 * np.asarray(d2d_in, dtype=float)
    return pl_tw + pl_in + sigma * rng.standard_normal(np.shape(pl_tw))


# --------------------------------------------------------------------------- #
# Shared O2I LSP table (UMa and UMi, Table 7.5-6 part 1)
# --------------------------------------------------------------------------- #

def _uma_umi_o2i(zsd_mu, zsd_sigma, zod_offset):
    return LinkParams(
        state="O2I",
        mu=dict(DS=-6.62, ASD=1.25, ASA=1.76, ZSA=1.01, ZSD=zsd_mu, K=-np.inf),
        sigma=dict(DS=0.32, ASD=0.42, ASA=0.16, ZSA=0.43, ZSD=zsd_sigma, K=0.0, SF=7.0),
        corr=_corr(asd_ds=0.4, asa_ds=0.4, asa_sf=0.0, asd_sf=0.2, ds_sf=-0.5,
                   asd_asa=0.0, zsd_sf=0.0, zsa_sf=0.0, zsd_ds=-0.6, zsa_ds=-0.2,
                   zsd_asd=-0.2, zsa_asd=0.0, zsd_asa=0.0, zsa_asa=0.5, zsd_zsa=0.5),
        corr_dist=dict(DS=10, ASD=11, ASA=17, SF=7, K=10, ZSA=25, ZSD=25),
        r_tau=2.2, xpr_mu=9.0, xpr_sigma=5.0, n_clusters=12, n_rays=20,
        c_ds=11e-9, c_asd=5.0, c_asa=8.0, c_zsa=3.0, zeta=4.0, zod_offset=zod_offset,
    )


# --------------------------------------------------------------------------- #
# UMa
# --------------------------------------------------------------------------- #


class UMa(Scenario):
    name = "UMa"
    h_bs_default = 25.0
    los_corr_dist = 50.0
    r_min_scatterer = 10.0

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.maximum(np.asarray(d2d_out, dtype=float), 1e-3)
        h = np.asarray(h_ut, dtype=float)
        c = np.where(h <= 13, 0.0, ((np.maximum(h, 13) - 13) / 10) ** 1.5)
        p = (18 / d + np.exp(-d / 63) * (1 - 18 / d)) * (
            1 + c * 5 / 4 * (d / 100) ** 3 * np.exp(-d / 150)
        )
        return np.where(d <= 18, 1.0, np.minimum(p, 1.0))

    def effective_env_height(self, d2d, h_ut, u_env=None):
        """Effective environment height h_E (Table 7.4.1-1 note 1).

        ``u_env`` holds two uniform random numbers per link (shape ``(2, ...)``);
        when omitted h_E = 1 m.
        """
        d = np.asarray(d2d, dtype=float)
        h = np.asarray(h_ut, dtype=float)
        if u_env is None:
            return np.ones(np.broadcast(d, h).shape)
        u1, u2 = np.asarray(u_env[0]), np.asarray(u_env[1])
        g = np.where(d <= 18, 0.0, 5 / 4 * (d / 100) ** 3 * np.exp(-d / 150))
        c = np.where(h < 13, 0.0, ((np.maximum(h, 13) - 13) / 10) ** 1.5 * g)
        use_one = u1 < 1 / (1 + c)
        n_choices = np.maximum(np.floor((h - 1.5 - 12) / 3) + 1, 1)
        pick = 12 + 3 * np.floor(u2 * n_choices)
        return np.where(use_one, 1.0, np.minimum(pick, h - 1.5))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d2d, d3d, h_ut = (np.asarray(x, dtype=float) for x in (d2d, d3d, h_ut))
        h_e = self.effective_env_height(d2d, h_ut, u_env)
        d_bp = 4 * (h_bs - h_e) * (h_ut - h_e) * fc * 1e9 / C
        pl1 = 28.0 + 22 * _lg(d3d) + 20 * _lg(fc)
        pl2 = 28.0 + 40 * _lg(d3d) + 20 * _lg(fc) - 9 * _lg(d_bp ** 2 + (h_bs - h_ut) ** 2)
        pl_los = np.where(d2d <= d_bp, pl1, pl2)
        pl_nlos = 13.54 + 39.08 * _lg(d3d) + 20 * _lg(fc) - 0.6 * (h_ut - 1.5)
        pl = np.where(los, pl_los, np.maximum(pl_los, pl_nlos))
        sf = np.where(los, 4.0, 6.0)
        return pl, sf

    def params(self, state, fc, d2d, h_ut, h_bs):
        f = max(fc, 6.0)
        lf = _lg(f)
        c_ds = max(0.25, 6.5622 - 3.4084 * lf) * 1e-9
        zsd_nlos = max(-0.5, -2.1 * d2d / 1000 - 0.01 * (h_ut - 1.5) + 0.9)
        e = 7.66 * lf - 5.96
        a = 0.208 * lf - 0.782
        c = -0.13 * lf + 2.03
        zod_nlos = e - 10 ** (a * _lg(max(25.0, d2d)) + c - 0.07 * (h_ut - 1.5))
        if state == "LOS":
            return LinkParams(
                state="LOS",
                mu=dict(DS=-6.955 - 0.0963 * lf, ASD=1.06 + 0.1114 * lf, ASA=1.81, ZSA=0.95,
                        ZSD=max(-0.5, -2.1 * d2d / 1000 - 0.01 * (h_ut - 1.5) + 0.75), K=9.0),
                sigma=dict(DS=0.66, ASD=0.28, ASA=0.20, ZSA=0.16, ZSD=0.40, K=3.5, SF=4.0),
                corr=_corr(asd_ds=0.4, asa_ds=0.8, asa_sf=-0.5, asd_sf=-0.5, ds_sf=-0.4,
                           asd_asa=0.0, asd_k=0.0, asa_k=-0.2, ds_k=-0.4, sf_k=0.0,
                           zsd_sf=0.0, zsa_sf=-0.8, zsd_k=0.0, zsa_k=0.0, zsd_ds=-0.2,
                           zsa_ds=0.0, zsd_asd=0.5, zsa_asd=0.0, zsd_asa=-0.3,
                           zsa_asa=0.4, zsd_zsa=0.0),
                corr_dist=dict(DS=30, ASD=18, ASA=15, SF=37, K=12, ZSA=15, ZSD=15),
                r_tau=2.5, xpr_mu=8.0, xpr_sigma=4.0, n_clusters=12, n_rays=20,
                c_ds=c_ds, c_asd=5.0, c_asa=11.0, c_zsa=7.0, zeta=3.0, zod_offset=0.0,
            )
        if state == "NLOS":
            return LinkParams(
                state="NLOS",
                mu=dict(DS=-6.28 - 0.204 * lf, ASD=1.5 - 0.1144 * lf, ASA=2.08 - 0.27 * lf,
                        ZSA=-0.3236 * lf + 1.512, ZSD=zsd_nlos, K=-np.inf),
                sigma=dict(DS=0.39, ASD=0.28, ASA=0.11, ZSA=0.16, ZSD=0.49, K=0.0, SF=6.0),
                corr=_corr(asd_ds=0.4, asa_ds=0.6, asa_sf=0.0, asd_sf=-0.6, ds_sf=-0.4,
                           asd_asa=0.4, zsd_sf=0.0, zsa_sf=-0.4, zsd_ds=-0.5, zsa_ds=0.0,
                           zsd_asd=0.5, zsa_asd=-0.1, zsd_asa=0.0, zsa_asa=0.0, zsd_zsa=0.0),
                corr_dist=dict(DS=40, ASD=50, ASA=50, SF=50, K=50, ZSA=50, ZSD=50),
                r_tau=2.3, xpr_mu=7.0, xpr_sigma=3.0, n_clusters=20, n_rays=20,
                c_ds=c_ds, c_asd=2.0, c_asa=15.0, c_zsa=7.0, zeta=3.0, zod_offset=zod_nlos,
            )
        return _uma_umi_o2i(zsd_nlos, 0.49, zod_nlos)


# --------------------------------------------------------------------------- #
# UMi - Street canyon
# --------------------------------------------------------------------------- #


class UMi(Scenario):
    name = "UMi"
    h_bs_default = 10.0
    los_corr_dist = 50.0
    r_min_scatterer = 5.0

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.maximum(np.asarray(d2d_out, dtype=float), 1e-3)
        p = 18 / d + np.exp(-d / 36) * (1 - 18 / d)
        return np.where(d <= 18, 1.0, p)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d2d, d3d, h_ut = (np.asarray(x, dtype=float) for x in (d2d, d3d, h_ut))
        h_e = 1.0
        d_bp = 4 * (h_bs - h_e) * (h_ut - h_e) * fc * 1e9 / C
        pl1 = 32.4 + 21 * _lg(d3d) + 20 * _lg(fc)
        pl2 = 32.4 + 40 * _lg(d3d) + 20 * _lg(fc) - 9.5 * _lg(d_bp ** 2 + (h_bs - h_ut) ** 2)
        pl_los = np.where(d2d <= d_bp, pl1, pl2)
        pl_nlos = 35.3 * _lg(d3d) + 22.4 + 21.3 * _lg(fc) - 0.3 * (h_ut - 1.5)
        pl = np.where(los, pl_los, np.maximum(pl_los, pl_nlos))
        sf = np.where(los, 4.0, 7.82)
        return pl, sf

    def params(self, state, fc, d2d, h_ut, h_bs):
        f = max(fc, 2.0)
        l1 = _lg(1 + f)
        zsd_nlos = max(-0.5, -3.1 * d2d / 1000 + 0.01 * max(h_ut - h_bs, 0.0) + 0.2)
        zod_nlos = -10 ** (-1.5 * _lg(max(10.0, d2d)) + 3.3)
        if state == "LOS":
            return LinkParams(
                state="LOS",
                mu=dict(DS=-0.24 * l1 - 7.14, ASD=-0.05 * l1 + 1.21, ASA=-0.08 * l1 + 1.73,
                        ZSA=-0.1 * l1 + 0.73,
                        ZSD=max(-0.21, -14.8 * d2d / 1000 + 0.01 * abs(h_ut - h_bs) + 0.83),
                        K=9.0),
                sigma=dict(DS=0.38, ASD=0.41, ASA=0.014 * l1 + 0.28, ZSA=-0.04 * l1 + 0.34,
                           ZSD=0.35, K=5.0, SF=4.0),
                corr=_corr(asd_ds=0.5, asa_ds=0.8, asa_sf=-0.4, asd_sf=-0.5, ds_sf=-0.4,
                           asd_asa=0.4, asd_k=-0.2, asa_k=-0.3, ds_k=-0.7, sf_k=0.5,
                           zsd_sf=0.0, zsa_sf=0.0, zsd_k=0.0, zsa_k=0.0, zsd_ds=0.0,
                           zsa_ds=0.2, zsd_asd=0.5, zsa_asd=0.3, zsd_asa=0.0,
                           zsa_asa=0.0, zsd_zsa=0.0),
                corr_dist=dict(DS=7, ASD=8, ASA=8, SF=10, K=15, ZSA=12, ZSD=12),
                r_tau=3.0, xpr_mu=9.0, xpr_sigma=3.0, n_clusters=12, n_rays=20,
                c_ds=5e-9, c_asd=3.0, c_asa=17.0, c_zsa=7.0, zeta=3.0, zod_offset=0.0,
            )
        if state == "NLOS":
            return LinkParams(
                state="NLOS",
                mu=dict(DS=-0.24 * l1 - 6.83, ASD=-0.23 * l1 + 1.53, ASA=-0.08 * l1 + 1.81,
                        ZSA=-0.04 * l1 + 0.92, ZSD=zsd_nlos, K=-np.inf),
                sigma=dict(DS=0.16 * l1 + 0.28, ASD=0.11 * l1 + 0.33, ASA=0.05 * l1 + 0.3,
                           ZSA=-0.07 * l1 + 0.41, ZSD=0.35, K=0.0, SF=7.82),
                corr=_corr(asd_ds=0.0, asa_ds=0.4, asa_sf=-0.4, asd_sf=0.0, ds_sf=-0.7,
                           asd_asa=0.0, zsd_sf=0.0, zsa_sf=0.0, zsd_ds=-0.5, zsa_ds=0.0,
                           zsd_asd=0.5, zsa_asd=0.5, zsd_asa=0.0, zsa_asa=0.2, zsd_zsa=0.0),
                corr_dist=dict(DS=10, ASD=10, ASA=9, SF=13, K=10, ZSA=10, ZSD=10),
                r_tau=2.1, xpr_mu=8.0, xpr_sigma=3.0, n_clusters=19, n_rays=20,
                c_ds=11e-9, c_asd=10.0, c_asa=22.0, c_zsa=7.0, zeta=3.0, zod_offset=zod_nlos,
            )
        return _uma_umi_o2i(zsd_nlos, 0.35, zod_nlos)


# --------------------------------------------------------------------------- #
# RMa
# --------------------------------------------------------------------------- #


class RMa(Scenario):
    name = "RMa"
    h_bs_default = 35.0
    los_corr_dist = 60.0
    r_min_scatterer = 20.0
    h_building = 5.0
    street_width = 20.0

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.asarray(d2d_out, dtype=float)
        return np.where(d <= 10, 1.0, np.exp(-(d - 10) / 1000))

    def _pl1(self, d, fc):
        h = self.h_building
        return (20 * _lg(40 * np.pi * d * fc / 3) + min(0.03 * h ** 1.72, 10) * _lg(d)
                - min(0.044 * h ** 1.72, 14.77) + 0.002 * _lg(h) * d)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d2d, d3d, h_ut = (np.asarray(x, dtype=float) for x in (d2d, d3d, h_ut))
        d_bp = 2 * np.pi * h_bs * h_ut * fc * 1e9 / C
        pl_los = np.where(d2d <= d_bp, self._pl1(d3d, fc),
                          self._pl1(d_bp, fc) + 40 * _lg(d3d / d_bp))
        sf_los = np.where(d2d <= d_bp, 4.0, 6.0)
        h, w = self.h_building, self.street_width
        pl_nlos = (161.04 - 7.1 * _lg(w) + 7.5 * _lg(h)
                   - (24.37 - 3.7 * (h / h_bs) ** 2) * _lg(h_bs)
                   + (43.42 - 3.1 * _lg(h_bs)) * (_lg(d3d) - 3)
                   + 20 * _lg(fc) - (3.2 * _lg(11.75 * h_ut) ** 2 - 4.97))
        pl = np.where(los, pl_los, np.maximum(pl_los, pl_nlos))
        return pl, np.where(los, sf_los, 8.0)

    def params(self, state, fc, d2d, h_ut, h_bs):
        zsd_nlos = max(-1.0, -0.19 * d2d / 1000 - 0.01 * (h_ut - 1.5) + 0.28)
        dd = max(d2d, 1.0)
        zod_nlos = np.rad2deg(np.arctan((35 - 3.5) / dd) - np.arctan((35 - 1.5) / dd))
        if state == "LOS":
            return LinkParams(
                state="LOS",
                mu=dict(DS=-7.49, ASD=0.90, ASA=1.52, ZSA=0.47,
                        ZSD=max(-1.0, -0.17 * d2d / 1000 - 0.01 * (h_ut - 1.5) + 0.22), K=7.0),
                sigma=dict(DS=0.55, ASD=0.38, ASA=0.24, ZSA=0.40, ZSD=0.34, K=4.0, SF=4.0),
                corr=_corr(asd_ds=0.0, asa_ds=0.0, asa_sf=0.0, asd_sf=0.0, ds_sf=-0.5,
                           asd_asa=0.0, asd_k=0.0, asa_k=0.0, ds_k=0.0, sf_k=0.0,
                           zsd_sf=0.01, zsa_sf=-0.17, zsd_k=0.0, zsa_k=-0.02, zsd_ds=-0.05,
                           zsa_ds=0.27, zsd_asd=0.73, zsa_asd=-0.14, zsd_asa=-0.20,
                           zsa_asa=0.24, zsd_zsa=-0.07),
                corr_dist=dict(DS=50, ASD=25, ASA=35, SF=37, K=40, ZSA=15, ZSD=15),
                r_tau=3.8, xpr_mu=12.0, xpr_sigma=4.0, n_clusters=11, n_rays=20,
                c_ds=3.91e-9, c_asd=2.0, c_asa=3.0, c_zsa=3.0, zeta=3.0, zod_offset=0.0,
            )
        if state == "NLOS":
            return LinkParams(
                state="NLOS",
                mu=dict(DS=-7.43, ASD=0.95, ASA=1.52, ZSA=0.58, ZSD=zsd_nlos, K=-np.inf),
                sigma=dict(DS=0.48, ASD=0.45, ASA=0.13, ZSA=0.37, ZSD=0.30, K=0.0, SF=8.0),
                corr=_corr(asd_ds=-0.4, asa_ds=0.0, asa_sf=0.0, asd_sf=0.6, ds_sf=-0.5,
                           asd_asa=0.0, zsd_sf=-0.04, zsa_sf=-0.25, zsd_ds=-0.10,
                           zsa_ds=-0.40, zsd_asd=0.42, zsa_asd=-0.27, zsd_asa=-0.18,
                           zsa_asa=0.26, zsd_zsa=-0.27),
                corr_dist=dict(DS=36, ASD=30, ASA=40, SF=120, K=40, ZSA=50, ZSD=50),
                r_tau=1.7, xpr_mu=7.0, xpr_sigma=3.0, n_clusters=10, n_rays=20,
                c_ds=3.91e-9, c_asd=2.0, c_asa=3.0, c_zsa=3.0, zeta=3.0, zod_offset=zod_nlos,
            )
        return LinkParams(
            state="O2I",
            mu=dict(DS=-7.47, ASD=0.67, ASA=1.66, ZSA=0.93, ZSD=zsd_nlos, K=-np.inf),
            sigma=dict(DS=0.24, ASD=0.18, ASA=0.21, ZSA=0.22, ZSD=0.30, K=0.0, SF=8.0),
            corr=_corr(asd_ds=0.0, asa_ds=0.0, asa_sf=0.0, asd_sf=0.0, ds_sf=0.0,
                       asd_asa=-0.7, zsd_sf=0.0, zsa_sf=0.0, zsd_ds=0.0, zsa_ds=0.0,
                       zsd_asd=0.66, zsa_asd=0.47, zsd_asa=-0.55, zsa_asa=-0.22,
                       zsd_zsa=0.0),
            corr_dist=dict(DS=36, ASD=30, ASA=40, SF=120, K=40, ZSA=50, ZSD=50),
            r_tau=1.7, xpr_mu=7.0, xpr_sigma=3.0, n_clusters=10, n_rays=20,
            c_ds=3.91e-9, c_asd=2.0, c_asa=3.0, c_zsa=3.0, zeta=3.0, zod_offset=zod_nlos,
        )


# --------------------------------------------------------------------------- #
# InH - Office
# --------------------------------------------------------------------------- #


class InH(Scenario):
    """Indoor hotspot office. ``variant`` is ``"mixed"`` or ``"open"`` (LOS probability)."""

    name = "InH"
    h_bs_default = 3.0
    los_corr_dist = 10.0
    r_min_scatterer = 1.0
    indoor = True

    def __init__(self, variant: str = "mixed"):
        if variant not in ("mixed", "open"):
            raise ValueError("variant must be 'mixed' or 'open'")
        self.variant = variant

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.asarray(d2d_out, dtype=float)
        if self.variant == "open":
            return np.where(d <= 5, 1.0, np.where(d <= 49, np.exp(-(d - 5) / 70.8),
                                                  np.exp(-(d - 49) / 211.7) * 0.54))
        return np.where(d <= 1.2, 1.0, np.where(d < 6.5, np.exp(-(d - 1.2) / 4.7),
                                                np.exp(-(d - 6.5) / 32.6) * 0.32))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d3d = np.asarray(d3d, dtype=float)
        pl_los = 32.4 + 17.3 * _lg(d3d) + 20 * _lg(fc)
        pl_nlos = 38.3 * _lg(d3d) + 17.30 + 24.9 * _lg(fc)
        pl = np.where(los, pl_los, np.maximum(pl_los, pl_nlos))
        return pl, np.where(los, 3.0, 8.03)

    def params(self, state, fc, d2d, h_ut, h_bs):
        f = max(fc, 6.0)
        l1 = _lg(1 + f)
        if state == "LOS":
            return LinkParams(
                state="LOS",
                mu=dict(DS=-0.01 * l1 - 7.692, ASD=1.60, ASA=-0.19 * l1 + 1.781,
                        ZSA=-0.26 * l1 + 1.44, ZSD=-1.43 * l1 + 2.228, K=7.0),
                sigma=dict(DS=0.18, ASD=0.18, ASA=0.12 * l1 + 0.119, ZSA=-0.04 * l1 + 0.264,
                           ZSD=0.13 * l1 + 0.30, K=4.0, SF=3.0),
                corr=_corr(asd_ds=0.6, asa_ds=0.8, asa_sf=-0.5, asd_sf=-0.4, ds_sf=-0.8,
                           asd_asa=0.4, asd_k=0.0, asa_k=0.0, ds_k=-0.5, sf_k=0.5,
                           zsd_sf=0.2, zsa_sf=0.3, zsd_k=0.0, zsa_k=0.1, zsd_ds=0.1,
                           zsa_ds=0.2, zsd_asd=0.5, zsa_asd=0.0, zsd_asa=0.0,
                           zsa_asa=0.5, zsd_zsa=0.0),
                corr_dist=dict(DS=8, ASD=7, ASA=5, SF=10, K=4, ZSA=4, ZSD=4),
                r_tau=3.6, xpr_mu=11.0, xpr_sigma=4.0, n_clusters=15, n_rays=20,
                c_ds=3.91e-9, c_asd=5.0, c_asa=8.0, c_zsa=9.0, zeta=6.0, zod_offset=0.0,
            )
        return LinkParams(
            state="NLOS",
            mu=dict(DS=-0.28 * l1 - 7.173, ASD=1.62, ASA=-0.11 * l1 + 1.863,
                    ZSA=-0.15 * l1 + 1.387, ZSD=1.08, K=-np.inf),
            sigma=dict(DS=0.10 * l1 + 0.055, ASD=0.25, ASA=0.12 * l1 + 0.059,
                       ZSA=-0.09 * l1 + 0.746, ZSD=0.36, K=0.0, SF=8.03),
            corr=_corr(asd_ds=0.4, asa_ds=0.0, asa_sf=-0.4, asd_sf=0.0, ds_sf=-0.5,
                       asd_asa=0.0, zsd_sf=0.0, zsa_sf=0.0, zsd_ds=-0.27, zsa_ds=-0.06,
                       zsd_asd=0.35, zsa_asd=0.23, zsd_asa=-0.08, zsa_asa=0.43,
                       zsd_zsa=0.42),
            corr_dist=dict(DS=5, ASD=3, ASA=3, SF=6, K=4, ZSA=4, ZSD=4),
            r_tau=3.0, xpr_mu=10.0, xpr_sigma=4.0, n_clusters=19, n_rays=20,
            c_ds=3.91e-9, c_asd=5.0, c_asa=11.0, c_zsa=9.0, zeta=3.0, zod_offset=0.0,
        )


# --------------------------------------------------------------------------- #
# InF - Indoor factory (Sec. 7.2, Tables 7.2-4, 7.4.1-1, 7.4.2-1, 7.5-6 part 3)
# --------------------------------------------------------------------------- #


class InF(Scenario):
    """Indoor factory.

    ``variant`` selects the sub-scenario: ``"SL"`` (sparse clutter, low BS),
    ``"DL"`` (dense clutter, low BS), ``"SH"`` (sparse, high BS), ``"DH"``
    (dense, high BS) or ``"HH"`` (BS and UE above the clutter, always LOS).
    ``hall`` is (length, width, height) in metres; the default is the
    120 x 60 x 10 m hall of TR 38.901 Table 7.8-7. ``clutter_density`` (r),
    ``clutter_size`` (d_clutter) and ``clutter_height`` (h_c) default to the
    Table 7.8-7 values for the variant.
    """

    name = "InF"
    indoor = True
    r_min_scatterer = 1.0
    _defaults = {  # r, d_clutter [m], h_c [m], h_BS [m]
        "SL": (0.2, 10.0, 2.0, 1.5),
        "DL": (0.6, 2.0, 6.0, 1.5),
        "SH": (0.2, 10.0, 2.0, 8.0),
        "DH": (0.6, 2.0, 6.0, 8.0),
        "HH": (0.2, 10.0, 2.0, 8.0),
    }
    _nlos = {  # path-loss A, B, C and SF std (Table 7.4.1-1)
        "SL": (33.0, 25.5, 20.0, 5.7),
        "DL": (18.6, 35.7, 20.0, 7.2),
        "SH": (32.4, 23.0, 20.0, 5.9),
        "DH": (33.63, 21.9, 20.0, 4.0),
        "HH": (31.84, 21.50, 19.0, 4.3),
    }

    def __init__(self, variant="SL", hall=(120.0, 60.0, 10.0), clutter_density=None,
                 clutter_size=None, clutter_height=None):
        variant = variant.upper()
        if variant not in self._defaults:
            raise ValueError("variant must be one of SL, DL, SH, DH, HH")
        r, dc, hc, hbs = self._defaults[variant]
        self.variant = variant
        self.name = f"InF-{variant}"
        self.r = r if clutter_density is None else clutter_density
        self.d_clutter = dc if clutter_size is None else clutter_size
        self.h_c = hc if clutter_height is None else clutter_height
        self.h_bs_default = hbs
        L, W, H = hall
        self.volume = L * W * H
        self.surface = 2 * (L * W + L * H + W * H)
        self.los_corr_dist = self.d_clutter / 2

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.asarray(d2d_out, dtype=float)
        if self.variant == "HH":
            return np.ones_like(d)
        k = -self.d_clutter / np.log(1 - self.r)
        if self.variant in ("SH", "DH"):
            hb = self.h_bs_default if h_bs is None else h_bs
            k = k * (self.h_c - np.asarray(h_ut, dtype=float)) / (hb - np.asarray(h_ut, dtype=float))
        return np.exp(-d / k)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d3d = np.asarray(d3d, dtype=float)
        pl_los = 31.84 + 21.50 * _lg(d3d) + 19.00 * _lg(fc)
        a, b, c, sf = self._nlos[self.variant]
        pl_n = a + b * _lg(d3d) + c * _lg(fc)
        pl_n = np.maximum(pl_n, pl_los)
        if self.variant == "DL":
            sa, sb, sc_, _ = self._nlos["SL"]
            pl_n = np.maximum(pl_n, sa + sb * _lg(d3d) + sc_ * _lg(fc))
        if self.variant == "HH":
            pl_n = pl_los
        return np.where(los, pl_los, pl_n), np.where(los, 4.3, sf)

    def params(self, state, fc, d2d, h_ut, h_bs):
        l1 = _lg(1 + fc)
        vs = self.volume / self.surface
        cd = dict(DS=10, ASD=10, ASA=10, SF=10, K=10, ZSA=10, ZSD=10)
        if state == "LOS":
            return LinkParams(
                state="LOS",
                mu=dict(DS=_lg(26 * vs + 14) - 9.35, ASD=1.56, ASA=-0.18 * l1 + 1.78,
                        ZSA=-0.2 * l1 + 1.5, ZSD=1.35, K=7.0),
                sigma=dict(DS=0.15, ASD=0.25, ASA=0.12 * l1 + 0.2, ZSA=0.35, ZSD=0.35,
                           K=8.0, SF=4.3),
                corr=_corr(asd_k=-0.5, ds_k=-0.7),
                corr_dist=cd, r_tau=2.7, xpr_mu=12.0, xpr_sigma=6.0, n_clusters=25,
                n_rays=20, c_ds=3.91e-9, c_asd=5.0, c_asa=8.0, c_zsa=9.0, zeta=4.0,
            )
        return LinkParams(
            state="NLOS",
            mu=dict(DS=_lg(30 * vs + 32) - 9.44, ASD=1.57, ASA=1.72,
                    ZSA=-0.13 * l1 + 1.45, ZSD=1.2, K=-np.inf),
            sigma=dict(DS=0.19, ASD=0.2, ASA=0.3, ZSA=0.45, ZSD=0.55, K=0.0,
                       SF=self._nlos[self.variant][3]),
            corr=np.eye(len(LSP_NAMES)),
            corr_dist=cd, r_tau=3.0, xpr_mu=11.0, xpr_sigma=6.0, n_clusters=25,
            n_rays=20, c_ds=3.91e-9, c_asd=5.0, c_asa=8.0, c_zsa=9.0, zeta=3.0,
        )


SCENARIOS = {
    "UMa": UMa,
    "UMi": UMi,
    "UMi-StreetCanyon": UMi,
    "RMa": RMa,
    "InH": InH,
    "InH-Office": InH,
    "InH-Office-Mixed": lambda: InH("mixed"),
    "InH-Office-Open": lambda: InH("open"),
    "InF": InF,
    "InF-SL": lambda: InF("SL"),
    "InF-DL": lambda: InF("DL"),
    "InF-SH": lambda: InF("SH"),
    "InF-DH": lambda: InF("DH"),
    "InF-HH": lambda: InF("HH"),
}


def get_scenario(name) -> Scenario:
    if isinstance(name, Scenario):
        return name
    try:
        return SCENARIOS[name]()
    except KeyError:
        raise ValueError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}") from None
