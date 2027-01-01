"""3GPP TR 38.901 scenario parameters: UMa, UMi-Street Canyon, RMa, InH-Office,
InF and SMa.

The tables follow TR 38.901 V19.5.0 (Release 19), which updated UMa and
UMi-Street Canyon with the 7-24 GHz measurement campaigns and added the
suburban macro (SMa) scenario. ``release=18`` selects the earlier UMa/UMi
tables (V14-V18), which is what the original 38.901 calibration campaign used.

Every scenario exposes

* :meth:`los_probability` - Table 7.4.2-1
* :meth:`pathloss` - Table 7.4.1-1 (returns mean path loss and shadow-fading std)
* :meth:`params` - large- and small-scale parameters, Tables 7.5-6 to 7.5-11

Frequencies are in GHz and distances in metres inside this module.
"""
from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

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
    table_name: str | None = None   # a model of your own: the scenario whose further tables it takes
    release = 19
    selectable_release = False  # True: ``release`` selects the tables (the scenarios of TR 38.901)
    fc_max_lsp = 100.0  # GHz, validity of the LSP tables
    fc_max_pl = 100.0   # GHz, validity of the path-loss formulas
    d_in_max = 25.0     # O2I indoor distance range [m] (Sec. 7.4.3.1)
    o2i_models = ("low", "high")
    cluster_range: dict = {}  # Table 7.6.15-1 (number-of-clusters variability)
    o2i_zsd_by_los = False    # O2I links take the ZSD and ZOD offset of their outdoor LOS state

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        """LOS probability for outdoor 2D distances ``d2d_out`` (m) and UT heights ``h_ut`` (m)
        (TR 38.901 Table 7.4.2-1); some scenarios also use the BS height ``h_bs``."""
        raise NotImplementedError

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        """Path loss and shadow-fading standard deviation, both in dB (TR 38.901 Table 7.4.1-1).

        ``d2d`` and ``d3d`` are the 2D and 3D distances (m), ``h_bs`` and ``h_ut`` the
        antenna heights (m), ``fc`` the carrier in GHz and ``los`` the LOS state (True or
        False). Returns ``(pl_db, sigma_sf_db)``."""
        raise NotImplementedError

    def params(self, state, fc, d2d, h_ut, h_bs) -> LinkParams:
        """The large-scale parameter statistics of one link (TR 38.901 Table 7.5-6) for the state
        ``"LOS"``, ``"NLOS"`` or ``"O2I"`` and the carrier ``fc`` in GHz."""
        raise NotImplementedError

    def link_params(self, state, fc, d2d, h_ut, h_bs, outdoor_los: bool = False) -> LinkParams:
        """:meth:`params` for a link whose outdoor part is LOS or not. In UMa and UMi, the ZSD
        and the ZOD offset of O2I links are "the same parameters that are used for outdoor links,
        depending on the LOS condition of the outdoor link part" (TR 38.901 Table 7.5-6 Note 5)."""
        p = self.params(state, fc, d2d, h_ut, h_bs)
        if state != "O2I" or not outdoor_los or not self.o2i_zsd_by_los:
            return p
        q = self.params("LOS", fc, d2d, h_ut, h_bs)
        return replace(p, mu={**p.mu, "ZSD": q.mu["ZSD"]}, sigma={**p.sigma, "ZSD": q.sigma["ZSD"]},
                       zod_offset=q.zod_offset)

    def __repr__(self):
        return f"<Scenario {self.name}>"


# --------------------------------------------------------------------------- #
# O2I penetration loss (Sec. 7.4.3)
# --------------------------------------------------------------------------- #


def material_loss(material: str, fc, release: int = 19):
    """Penetration loss of one material in dB (Table 7.4.3-1), ``fc`` in GHz."""
    fc = np.asarray(fc, dtype=float)
    if material == "glass":
        return 2 + 0.2 * fc
    if material == "irr_glass":  # updated in Rel-19 (7-24 GHz study)
        return 25.4 + 0.11 * fc if release >= 19 else 23 + 0.3 * fc
    if material == "concrete":
        return 5 + 4 * fc
    if material == "plywood":
        return 1.03 + 0.17 * fc
    if material == "wood":
        return 4.85 + 0.12 * fc
    raise ValueError(f"unknown material {material!r}")


def _wall(fc, mix, release):
    return 5 - 10 * np.log10(sum(p * 10 ** (-material_loss(m, fc, release) / 10)
                                 for m, p in mix))


O2I_MODELS = {  # Table 7.4.3-2: material mix of the external wall, sigma_P
    "low": ((("glass", 0.3), ("concrete", 0.7)), 4.4),
    "high": ((("irr_glass", 0.7), ("concrete", 0.3)), 6.5),
    "low-A": ((("glass", 0.3), ("plywood", 0.7)), 4.4),
}


def o2i_loss(fc, high_loss, d2d_in, rng, release: int = 19, model=None):
    """Building penetration + indoor loss in dB for each user (Sec. 7.4.3.1).

    ``model`` is ``"low"``, ``"high"`` or ``"low-A"`` (array or scalar); when
    omitted ``high_loss`` picks between the low- and high-loss models.
    """
    fc = np.asarray(fc, dtype=float)
    if model is None:
        model = np.where(np.asarray(high_loss, dtype=bool), "high", "low")
    model = np.asarray(model)
    shape = np.broadcast(model, np.asarray(d2d_in), fc).shape
    pl_tw = np.zeros(shape)
    sigma = np.zeros(shape)
    for name, (mix, sig) in O2I_MODELS.items():
        m = np.broadcast_to(model == name, shape)
        if m.any():
            pl_tw = np.where(m, _wall(fc, mix, release), pl_tw)
            sigma = np.where(m, sig, sigma)
    unknown = ~np.isin(model, list(O2I_MODELS))
    if np.any(unknown):
        raise ValueError(f"O2I model must be one of {sorted(O2I_MODELS)}")
    pl_in = 0.5 * np.asarray(d2d_in, dtype=float)
    return pl_tw + pl_in + sigma * rng.standard_normal(shape)


def car_loss(rng, metallized: bool = False, size=None):
    """O2I car penetration loss in dB (Sec. 7.4.3.2): N(9, 5^2), or N(20, 5^2)
    for metallized windows."""
    return (20.0 if metallized else 9.0) + 5.0 * rng.standard_normal(size)


# --------------------------------------------------------------------------- #
# Shared O2I LSP table (UMa and UMi, Table 7.5-6 part 1)
# --------------------------------------------------------------------------- #

def _uma_umi_o2i(zsd_mu, zsd_sigma, zod_offset, asd=(1.25, 0.42), c_asd=5.0):
    return LinkParams(
        state="O2I",
        mu=dict(DS=-6.62, ASD=asd[0], ASA=1.76, ZSA=1.01, ZSD=zsd_mu, K=-np.inf),
        sigma=dict(DS=0.32, ASD=asd[1], ASA=0.16, ZSA=0.43, ZSD=zsd_sigma, K=0.0, SF=7.0),
        corr=_corr(asd_ds=0.4, asa_ds=0.4, asa_sf=0.0, asd_sf=0.2, ds_sf=-0.5,
                   asd_asa=0.0, zsd_sf=0.0, zsa_sf=0.0, zsd_ds=-0.6, zsa_ds=-0.2,
                   zsd_asd=-0.2, zsa_asd=0.0, zsd_asa=0.0, zsa_asa=0.5, zsd_zsa=0.5),
        corr_dist=dict(DS=10, ASD=11, ASA=17, SF=7, K=10, ZSA=25, ZSD=25),
        r_tau=2.2, xpr_mu=9.0, xpr_sigma=5.0, n_clusters=12, n_rays=20,
        c_ds=11e-9, c_asd=c_asd, c_asa=8.0, c_zsa=3.0, zeta=4.0, zod_offset=zod_offset,
    )


# --------------------------------------------------------------------------- #
# UMa
# --------------------------------------------------------------------------- #


def _check_release(release):
    if release not in (14, 18, 19):
        raise ValueError("release must be 14 (TR 38.900 V14.0.0, the tables of the 2016 calibration), "
                         "18 (TR 38.901 V14-V18 tables) or 19")
    return release


class UMa(Scenario):
    """Urban macro. ``release=19`` (default) uses the Rel-19 7-24 GHz update of
    Table 7.5-6 part 1; ``release=18`` the earlier tables."""

    name = "UMa"
    selectable_release = True
    o2i_zsd_by_los = True
    h_bs_default = 25.0
    los_corr_dist = 50.0
    r_min_scatterer = 10.0
    cluster_range = {"LOS": (10, 12), "NLOS": (15, 20), "O2I": (10, 12)}

    def __init__(self, release: int = 19):
        self.release = _check_release(release)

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

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None, h_bp=None):
        """``h_bp`` overrides the UT height in the breakpoint distance only
        (TR 38.901 Sec. 7.9.3: sensing targets use h_UT = 1.5 m there)."""
        d2d, d3d, h_ut = (np.asarray(x, dtype=float) for x in (d2d, d3d, h_ut))
        h_b = h_ut if h_bp is None else np.asarray(h_bp, dtype=float)
        h_e = self.effective_env_height(d2d, h_b, u_env)
        d_bp = 4 * (h_bs - h_e) * (h_b - h_e) * fc * 1e9 / C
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
        r19 = self.release >= 19
        if state == "LOS":
            zsd = max(-0.5, -2.1 * d2d / 1000 - 0.01 * (h_ut - 1.5) + 0.75)
            if r19:
                mu = dict(DS=-7.067 - 0.0794 * lf, ASD=0.92, ASA=1.76, ZSA=0.96, ZSD=zsd, K=9.0)
                sigma = dict(DS=0.57 + 0.026 * lf, ASD=0.31, ASA=0.19, ZSA=0.15, ZSD=0.40,
                             K=3.5, SF=4.0)
            else:
                mu = dict(DS=-6.955 - 0.0963 * lf, ASD=1.06 + 0.1114 * lf, ASA=1.81, ZSA=0.95,
                          ZSD=zsd, K=9.0)
                sigma = dict(DS=0.66, ASD=0.28, ASA=0.20, ZSA=0.16, ZSD=0.40, K=3.5, SF=4.0)
            return LinkParams(
                state="LOS", mu=mu, sigma=sigma,
                corr=_corr(asd_ds=0.4, asa_ds=0.8, asa_sf=-0.5, asd_sf=-0.5, ds_sf=-0.4,
                           asd_asa=0.0, asd_k=0.0, asa_k=-0.2, ds_k=-0.4, sf_k=0.0,
                           zsd_sf=0.0, zsa_sf=-0.8, zsd_k=0.0, zsa_k=0.0, zsd_ds=-0.2,
                           zsa_ds=0.0, zsd_asd=0.5, zsa_asd=0.0, zsd_asa=-0.3,
                           zsa_asa=0.4, zsd_zsa=0.0),
                corr_dist=dict(DS=30, ASD=18, ASA=15, SF=37, K=12, ZSA=15, ZSD=15),
                r_tau=2.5, xpr_mu=8.0, xpr_sigma=4.0, n_clusters=12, n_rays=20,
                c_ds=c_ds, c_asd=3.58 if r19 else 5.0, c_asa=11.0, c_zsa=7.0, zeta=3.0,
                zod_offset=0.0,
            )
        if state == "NLOS":
            if r19:
                mu = dict(DS=-6.47 - 0.134 * lf, ASD=1.09, ASA=2.04 - 0.25 * lf,
                          ZSA=-0.2856 * lf + 1.445, ZSD=zsd_nlos, K=-np.inf)
                sigma = dict(DS=0.39, ASD=0.44, ASA=0.17 - 0.03 * lf, ZSA=0.17, ZSD=0.49,
                             K=0.0, SF=6.0)
            else:
                mu = dict(DS=-6.28 - 0.204 * lf, ASD=1.5 - 0.1144 * lf, ASA=2.08 - 0.27 * lf,
                          ZSA=-0.3236 * lf + 1.512, ZSD=zsd_nlos, K=-np.inf)
                sigma = dict(DS=0.39, ASD=0.28, ASA=0.11, ZSA=0.16, ZSD=0.49, K=0.0, SF=6.0)
            return LinkParams(
                state="NLOS", mu=mu, sigma=sigma,
                corr=_corr(asd_ds=0.4, asa_ds=0.6, asa_sf=0.0, asd_sf=-0.6, ds_sf=-0.4,
                           asd_asa=0.4, zsd_sf=0.0, zsa_sf=-0.4, zsd_ds=-0.5, zsa_ds=0.0,
                           zsd_asd=0.5, zsa_asd=-0.1, zsd_asa=0.0, zsa_asa=0.0, zsd_zsa=0.0),
                corr_dist=dict(DS=40, ASD=50, ASA=50, SF=50, K=50, ZSA=50, ZSD=50),
                r_tau=2.3, xpr_mu=7.0, xpr_sigma=3.0, n_clusters=20, n_rays=20,
                c_ds=c_ds, c_asd=1.8 if r19 else 2.0, c_asa=15.0, c_zsa=7.0, zeta=3.0,
                zod_offset=zod_nlos,
            )
        if r19:
            return _uma_umi_o2i(zsd_nlos, 0.49, zod_nlos, asd=(0.58, 0.7), c_asd=1.8)
        return _uma_umi_o2i(zsd_nlos, 0.49, zod_nlos)


# --------------------------------------------------------------------------- #
# UMi - Street canyon
# --------------------------------------------------------------------------- #


class UMi(Scenario):
    """Urban micro, street canyon. ``release`` as for :class:`UMa`."""

    name = "UMi"
    selectable_release = True
    o2i_zsd_by_los = True
    h_bs_default = 10.0
    los_corr_dist = 50.0
    r_min_scatterer = 5.0
    cluster_range = {"LOS": (6, 12), "NLOS": (6, 19), "O2I": (6, 12)}

    def __init__(self, release: int = 19):
        self.release = _check_release(release)

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.maximum(np.asarray(d2d_out, dtype=float), 1e-3)
        p = 18 / d + np.exp(-d / 36) * (1 - 18 / d)
        return np.where(d <= 18, 1.0, p)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None, h_bp=None):
        d2d, d3d, h_ut = (np.asarray(x, dtype=float) for x in (d2d, d3d, h_ut))
        h_e = 1.0
        h_b = h_ut if h_bp is None else np.asarray(h_bp, dtype=float)
        d_bp = 4 * (h_bs - h_e) * (h_b - h_e) * fc * 1e9 / C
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
        r19 = self.release >= 19
        if state == "LOS":
            zsd = max(-0.21, -14.8 * d2d / 1000 + 0.01 * abs(h_ut - h_bs) + 0.83)
            if r19:
                mu = dict(DS=-0.18 * l1 - 7.28, ASD=-0.05 * l1 + 1.21, ASA=-0.07 * l1 + 1.66,
                          ZSA=-0.11 * l1 + 0.81, ZSD=zsd, K=9.0)
                sigma = dict(DS=0.39, ASD=0.08 * l1 + 0.29, ASA=0.021 * l1 + 0.26,
                             ZSA=-0.03 * l1 + 0.29, ZSD=0.35, K=5.0, SF=4.0)
            else:
                mu = dict(DS=-0.24 * l1 - 7.14, ASD=-0.05 * l1 + 1.21, ASA=-0.08 * l1 + 1.73,
                          ZSA=-0.1 * l1 + 0.73, ZSD=zsd, K=9.0)
                sigma = dict(DS=0.38, ASD=0.41, ASA=0.014 * l1 + 0.28, ZSA=-0.04 * l1 + 0.34,
                             ZSD=0.35, K=5.0, SF=4.0)
            return LinkParams(
                state="LOS", mu=mu, sigma=sigma,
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
            if r19:
                mu = dict(DS=-0.22 * l1 - 6.87, ASD=-0.24 * l1 + 1.54, ASA=-0.07 * l1 + 1.76,
                          ZSA=-0.03 * l1 + 0.92, ZSD=zsd_nlos, K=-np.inf)
                sigma = dict(DS=0.19 * l1 + 0.22, ASD=0.10 * l1 + 0.33, ASA=0.05 * l1 + 0.27,
                             ZSA=-0.05 * l1 + 0.35, ZSD=0.35, K=0.0, SF=7.82)
            else:
                mu = dict(DS=-0.24 * l1 - 6.83, ASD=-0.23 * l1 + 1.53, ASA=-0.08 * l1 + 1.81,
                          ZSA=-0.04 * l1 + 0.92, ZSD=zsd_nlos, K=-np.inf)
                sigma = dict(DS=0.16 * l1 + 0.28, ASD=0.11 * l1 + 0.33, ASA=0.05 * l1 + 0.3,
                             ZSA=-0.07 * l1 + 0.41, ZSD=0.35, K=0.0, SF=7.82)
            return LinkParams(
                state="NLOS", mu=mu, sigma=sigma,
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
    """Rural macro. Path loss valid to 30 GHz; the LSP table is specified up to
    7 GHz (Table 7.4.1-1 note 2, Table 7.5-6 part 2)."""

    name = "RMa"
    selectable_release = True
    h_bs_default = 35.0
    los_corr_dist = 60.0
    r_min_scatterer = 20.0
    fc_max_lsp = 7.0
    fc_max_pl = 30.0
    d_in_max = 10.0
    o2i_models = ("low",)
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
    selectable_release = True
    h_bs_default = 3.0
    los_corr_dist = 10.0
    r_min_scatterer = 1.0
    indoor = True
    cluster_range = {"LOS": (7, 15), "NLOS": (6, 19)}

    def __init__(self, variant: str = "mixed", release: int = 19):
        if variant not in ("mixed", "open"):
            raise ValueError("variant must be 'mixed' or 'open'")
        self.variant = variant
        self.release = _check_release(release)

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
        if self.release == 14:
            return _inh_38900(state, l1)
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


@functools.lru_cache(maxsize=None)
def _inh_38900_table():
    path = Path(__file__).parent.parent / "data" / "tr38900_inh.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _inh_38900(state, l1) -> LinkParams:
    """Indoor office of TR 38.900 V14.0.0 (Tables 7.5-6 Part-2 and 7.5-10), which the 2016
    calibration campaign used: 8 LOS clusters, a lower K-factor and wider LOS arrival angles."""
    t = _inh_38900_table()["LOS" if state == "LOS" else "NLOS"]

    def v(x, missing=0.0):
        return missing if x is None else x[0] * l1 + x[1]
    los = state == "LOS"
    mu = {k: v(x, -np.inf) for k, x in t["mu"].items()}
    sigma = {k: v(x) for k, x in t["sigma"].items()}
    sigma["SF"] = 3.0 if los else 8.03
    corr = _corr(**{k.lower().replace("/", "_"): v(x) for k, x in t["corr"].items()})
    return LinkParams(
        state="LOS" if los else "NLOS", mu=mu, sigma=sigma, corr=corr,
        corr_dist={k: v(x, 4.0) for k, x in t["corr_dist"].items()},
        r_tau=v(t["r_tau"]), xpr_mu=v(t["xpr_mu"]), xpr_sigma=v(t["xpr_sigma"]),
        n_clusters=int(v(t["n_clusters"])), n_rays=int(v(t["n_rays"])), c_ds=3.91e-9,
        c_asd=v(t["c_asd"]), c_asa=v(t["c_asa"]), c_zsa=v(t["c_zsa"]), zeta=v(t["zeta"]),
        zod_offset=0.0)


# --------------------------------------------------------------------------- #
# InF - Indoor factory (Sec. 7.2, Tables 7.2-4, 7.4.1-1, 7.4.2-1, 7.5-6 part 3)
# --------------------------------------------------------------------------- #


class InF(Scenario):
    """Indoor factory.

    ``variant`` selects the sub-scenario: ``"SL"`` (sparse clutter, low BS),
    ``"DL"`` (dense clutter, low BS), ``"SH"`` (sparse, high BS), ``"DH"``
    (dense, high BS) or ``"HH"`` (BS and UE above the clutter, always LOS).
    ``hall`` is (length, width, height) in metres; the default is the small
    120 x 60 x 10 m hall of TR 38.901 Table 7.8-7, which that table uses for
    InF-SL and InF-DH (InF-DL and InF-SH calibrate in the 300 x 150 x 10 m hall,
    ``hall=(300, 150, 10)``). ``clutter_density`` (r),
    ``clutter_size`` (d_clutter) and ``clutter_height`` (h_c) default to the
    Table 7.8-7 values for the variant.
    """

    name = "InF"
    selectable_release = True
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
        self.hall = (float(L), float(W), float(H))
        self.volume = L * W * H
        self.surface = 2 * (L * W + L * H + W * H)
        self.los_corr_dist = self.d_clutter / 2

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.asarray(d2d_out, dtype=float)
        if self.variant == "HH":
            return np.ones_like(d)
        k = -self.d_clutter / np.log(1 - self.r)
        hb = self.h_bs_default if h_bs is None else h_bs
        if self.variant in ("SH", "DH") and np.all(np.asarray(hb) > self.h_c):
            k = k * (hb - np.asarray(h_ut, dtype=float)) / (self.h_c - np.asarray(h_ut, dtype=float))   # Table 7.4.2-1
        # a "BS" below the clutter (e.g. the UE end of a UE-UE link, TR 38.858)
        # takes the low-BS (SL/DL) form, the high-BS one being undefined there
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


# --------------------------------------------------------------------------- #
# SMa - Suburban macro (Rel-19: Tables 7.2-5, 7.4.1-1, 7.4.2-1, 7.5-6 part 4, 7.5-12)
# --------------------------------------------------------------------------- #


class SMa(RMa):
    """Suburban macro (TR 38.901 Rel-19).

    ``vegetation`` is ``"none"``, ``"sparse"`` or ``"dense"`` (r_vegetation =
    0 %, 10 % or 20 % in the LOS probability). ``building_height`` (h) and
    ``street_width`` (W) default to the 10 m of Table 7.4.1-1. The LSP table
    is specified up to 24 GHz and the path loss up to 37 GHz.

    Note: unlike RMa, Table 7.4.1-1 gives the SMa NLOS path loss without a
    max() against the LOS path loss; that is implemented as written.
    """

    name = "SMa"
    h_bs_default = 35.0
    los_corr_dist = 50.0
    r_min_scatterer = 10.0
    fc_max_lsp = 24.0
    fc_max_pl = 37.0
    d_in_max = 25.0  # commercial buildings; residential 10 m (Receiver.building)
    o2i_models = ("low", "high", "low-A")
    _vegetation = {"none": 0.0, "sparse": 0.10, "dense": 0.20}
    # LOS probability clutter model (Table 7.4.2-1)
    d_clutter = 30.0
    h_commercial, h_residential, h_vegetation = 20.0, 8.0, 15.0
    r_commercial, r_residential = 0.02, 0.18
    h_cl = 3.5  # ZOD offset clutter height (Table 7.5-12)

    def __init__(self, vegetation: str = "none", building_height: float = 10.0,
                 street_width: float = 10.0):
        if vegetation not in self._vegetation:
            raise ValueError("vegetation must be 'none', 'sparse' or 'dense'")
        self.vegetation = vegetation
        self.r_vegetation = self._vegetation[vegetation]
        self.h_building = building_height
        self.street_width = street_width

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.asarray(d2d_out, dtype=float)
        h = np.asarray(h_ut, dtype=float)
        hb = self.h_bs_default if h_bs is None else np.asarray(h_bs, dtype=float)
        dh = np.maximum(hb - h, 1e-6)
        inv_k = (-np.log(1 - self.r_commercial) / self.d_clutter * (self.h_commercial - h) / dh
                 - np.log(1 - self.r_residential) / self.d_clutter
                 * np.maximum(self.h_residential - h, 0.0) / dh
                 - np.log(1 - self.r_vegetation) / self.d_clutter * (self.h_vegetation - h) / dh)
        p = np.exp(-d * inv_k)
        return np.where(d <= 10, 1.0, np.clip(p, 0.0, 1.0))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d2d, d3d, h_ut = (np.asarray(x, dtype=float) for x in (d2d, d3d, h_ut))
        d_bp = 2 * np.pi * h_bs * h_ut * fc * 1e9 / C
        pl_los = np.where(d2d < d_bp, self._pl1(d3d, fc),
                          self._pl1(d_bp, fc) + 40 * _lg(d3d / d_bp))
        sf_los = np.where(d2d < d_bp, 4.0, 6.0)
        h, w = self.h_building, self.street_width
        pl_nlos = (161.04 - 7.1 * _lg(w) + 7.5 * _lg(h)
                   - (24.37 - 3.7 * (h / h_bs) ** 2) * _lg(h_bs)
                   + (43.42 - 3.1 * _lg(h_bs)) * (_lg(d3d) - 3)
                   + 20 * _lg(fc) - (3.2 * _lg(11.75 * h_ut) ** 2 - 4.97))
        return np.where(los, pl_los, pl_nlos), np.where(los, sf_los, 8.0)

    def zod_offset(self, d2d, h_ut, h_bs):
        """NLOS/O2I ZOD offset in degrees (Table 7.5-12)."""
        if h_ut >= self.h_cl:
            return 0.0
        dd = max(d2d, 1.0)
        return float(np.rad2deg(np.arctan((h_bs - self.h_cl) / dd)
                                - np.arctan((h_bs - h_ut) / dd)))

    def params(self, state, fc, d2d, h_ut, h_bs):
        c_ds = max(0.25, 6.5622 - 3.4084 * _lg(fc)) * 1e-9
        if state == "LOS":
            return LinkParams(
                state="LOS",
                mu=dict(DS=-7.42, ASD=0.48, ASA=1.43, ZSA=1.18, ZSD=0.14, K=9.0),
                sigma=dict(DS=0.60, ASD=0.27, ASA=0.12, ZSA=0.05, ZSD=0.16, K=7.0, SF=4.0),
                corr=_corr(asd_ds=0.4, asa_ds=0.8, asa_sf=-0.5, asd_sf=-0.5, ds_sf=-0.4,
                           asd_asa=0.0, asd_k=0.0, asa_k=-0.2, ds_k=-0.4, sf_k=0.0,
                           zsd_sf=0.0, zsa_sf=-0.8, zsd_k=0.0, zsa_k=0.0, zsd_ds=-0.2,
                           zsa_ds=0.0, zsd_asd=0.5, zsa_asd=0.0, zsd_asa=-0.3,
                           zsa_asa=0.4, zsd_zsa=0.0),
                corr_dist=dict(DS=6, ASD=15, ASA=20, SF=40, K=10, ZSA=15, ZSD=15),
                r_tau=2.4, xpr_mu=8.0, xpr_sigma=4.0, n_clusters=15, n_rays=20,
                c_ds=c_ds, c_asd=2.08, c_asa=5.0, c_zsa=7.0, zeta=3.0, zod_offset=0.0,
            )
        # NLOS and O2I share the same values; O2I has SF std 8 dB
        return LinkParams(
            state=state,
            mu=dict(DS=-7.20, ASD=0.51, ASA=1.63, ZSA=1.16, ZSD=0.14, K=-np.inf),
            sigma=dict(DS=0.58, ASD=0.33, ASA=0.26, ZSA=0.14, ZSD=0.16, K=0.0, SF=8.0),
            corr=_corr(asd_ds=0.0, asa_ds=0.7, asa_sf=0.0, asd_sf=-0.4, ds_sf=-0.13,
                       asd_asa=0.0, zsd_sf=0.0, zsa_sf=-0.47, zsd_ds=-0.5, zsa_ds=0.0,
                       zsd_asd=0.5, zsa_asd=-0.1, zsd_asa=0.0, zsa_asa=0.36, zsd_zsa=0.0),
            corr_dist=dict(DS=40, ASD=30, ASA=30, SF=50, K=50, ZSA=50, ZSD=50),
            r_tau=1.5, xpr_mu=4.0, xpr_sigma=3.0, n_clusters=14, n_rays=20,
            c_ds=c_ds, c_asd=1.33, c_asa=10.0, c_zsa=7.0, zeta=3.0,
            zod_offset=self.zod_offset(d2d, h_ut, h_bs),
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
    "SMa": SMa,
    "SMa-SparseVegetation": lambda: SMa("sparse"),
    "SMa-DenseVegetation": lambda: SMa("dense"),
}


def get_scenario(name, release: int | None = None) -> Scenario:
    """Scenario object from its name. ``release`` (14, 18 or 19) selects the
    tables of the TR 38.901 scenarios, which changed for UMa, UMi and InH and
    for walls. The scenarios of other reports always keep their own tables."""
    if isinstance(name, Scenario):
        return name
    from . import generic
    from ..params import ScenarioParameters
    if isinstance(name, (ScenarioParameters, dict)):
        return generic.GenericScenario(name)
    if isinstance(name, (list, tuple)):
        return generic.from_file(name)
    if isinstance(name, str) and name in generic.UTILITY:
        return generic.utility_scenario(name)
    if isinstance(name, str) and name in generic.list_families():
        return generic.bundled_scenario(name)
    if isinstance(name, str) and name in generic.list_tables():
        return generic.GenericScenario(generic.bundled_table(name), name=name)
    if not isinstance(name, str) or (name not in SCENARIOS and str(name).lower().endswith(
            (".json", ".conf"))):
        return generic.from_file(name)
    if name not in SCENARIOS:       # a model of your own, in a file or package that is not loaded yet
        from ..models import find
        find(name)
    try:
        sc = SCENARIOS[name]()
    except KeyError:
        raise ValueError(f"unknown scenario {name!r}; choose from "
                         f"{sorted(SCENARIOS) + sorted(generic.UTILITY)} "
                         "or give a .json/.conf parameter file") from None
    if release is not None:
        _check_release(release)
        if sc.selectable_release:
            sc.release = release
    return sc
