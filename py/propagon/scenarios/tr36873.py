"""3GPP TR 36.873 V12.7.0 3D channel model: 3D-UMa and 3D-UMi.

The LTE-era 3D model that preceded TR 38.901 (6 GHz and below). It shares
the 38.901 procedure; the differences are the tables, which are read from
``data/tr36873_tables.json`` (extracted by ``tools/extract_v2x_3d_tables.py``):

* path loss (Table 7.2-1): 3D-UMa NLOS uses the ITU-R M.2135 macro formula
  with street width ``W`` and building height ``h``; 3D-UMi NLOS
  ``36.7 log10(d3D) + 22.7 + 26 log10(fc) - 0.3 (h_UT - 1.5)``
* LOS probability (Table 7.2-2): the same laws as 38.901 UMa / UMi
* O2I (Sec. 7.2.3): PL_tw = 20 dB, PL_in = 0.5 d_2D-in, d_2D-in ~ U(0, 25 m),
  sigma_SF = 7 dB
* LSPs (Table 7.3-6), ZSD and ZOD offset (Tables 7.3-7 / 7.3-8), the
  AOA/AOD and ZOA/ZOD scaling factors (Tables 7.3-2 / 7.3-4) and fixed
  sub-cluster delays of 0, 5 and 10 ns (Table 7.3-5).

O2I links take the ZSD and ZOD offset of their outdoor LOS state (Table 7.3-7 Note 2). Frequencies are in GHz inside this module.
"""
from __future__ import annotations

import json
from importlib import resources

import numpy as np

from .tr38901 import LinkParams, UMa, UMi, _corr, _lg

_T = None


def tables() -> dict:
    """The TR 36.873 (3D-UMa and 3D-UMi) parameter tables bundled with Propagon."""
    global _T
    if _T is None:
        with resources.files("propagon.data").joinpath("tr36873_tables.json").open() as fh:
            _T = json.load(fh)
    return _T


def _link_params(key, state, zsd_mu, zsd_sigma, zod_offset):
    t = tables()
    s = t["states"][key]
    mu = {k: (v if v is not None else -np.inf) for k, v in s["mu"].items()}
    sigma = {k: (v if v is not None else 0.0) for k, v in s["sigma"].items()}
    mu["ZSD"], sigma["ZSD"] = zsd_mu, zsd_sigma
    if state != "LOS":
        mu["K"], sigma["K"] = -np.inf, 0.0
    corr = {k: v for k, v in s["corr"].items() if v is not None}
    cd = {k: (v if v is not None else 50.0) for k, v in s["corr_dist"].items()}
    return LinkParams(
        state=state, mu=mu, sigma=sigma, corr=_corr(**corr), corr_dist=cd,
        r_tau=s["r_tau"], xpr_mu=s["xpr_mu"], xpr_sigma=s["xpr_sigma"],
        n_clusters=int(s["n_clusters"]), n_rays=int(s["n_rays"]),
        c_ds=5e-9 / 1.28,     # Table 7.3-5: sub-cluster delays 0 / 5 / 10 ns
        c_asd=s["c_asd"], c_asa=s["c_asa"], c_zsa=s["c_zsa"], zeta=s["zeta"],
        zod_offset=zod_offset,
        extra={"c_phi_table": {int(k): v for k, v in t["c_phi"].items()},
               "c_theta_table": {int(k): v for k, v in t["c_theta"].items()},
               "source": "TR 36.873"},
    )


class _O2I36873:
    selectable_release = False
    d_in_max = 25.0
    o2i_sf_sigma = 7.0
    o2i_models = ("36.873",)

    def draw_d_in(self, rng, dmax=25.0, fc=None):
        """d_2D-in ~ U(0, 25 m) (Sec. 7.2.3, notes 3 and 5)."""
        return float(rng.uniform(0.0, dmax))

    def o2i_loss_db(self, fc, d2d_in, rng, rx=None, los=True, elevation_deg=0.0):
        """PL_tw + PL_in = 20 + 0.5 d_2D-in dB (Sec. 7.2.3)."""
        return 20.0 + 0.5 * float(d2d_in)


class UMa3D(_O2I36873, UMa):
    """TR 36.873 3D-UMa. ``street_width`` W and ``building_height`` h (m)
    enter the NLOS path loss (defaults 20 m, 20 m; valid 5-50 m)."""

    name = "3D-UMa"
    release = 12
    fc_max_lsp = fc_max_pl = 6.0
    cluster_range: dict = {}

    def __init__(self, street_width: float = 20.0, building_height: float = 20.0):
        self.W = float(street_width)
        self.h = float(building_height)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None, h_bp=None):
        d2d, d3d, h_ut = (np.asarray(x, dtype=float) for x in (d2d, d3d, h_ut))
        h_e = self.effective_env_height(d2d, h_ut, u_env)
        d_bp = 4 * (h_bs - h_e) * (h_ut - h_e) * fc * 1e9 / 3.0e8   # c = 3.0e8 (note 4)
        pl1 = 22.0 * _lg(d3d) + 28.0 + 20 * _lg(fc)
        pl2 = 40 * _lg(d3d) + 28.0 + 20 * _lg(fc) - 9 * _lg(d_bp ** 2 + (h_bs - h_ut) ** 2)
        pl_los = np.where(d2d <= d_bp, pl1, pl2)
        W, h = self.W, self.h
        pl_nlos = (161.04 - 7.1 * _lg(W) + 7.5 * _lg(h)
                   - (24.37 - 3.7 * (h / h_bs) ** 2) * _lg(h_bs)
                   + (43.42 - 3.1 * _lg(h_bs)) * (_lg(d3d) - 3) + 20 * _lg(fc)
                   - (3.2 * _lg(17.625) ** 2 - 4.97) - 0.6 * (h_ut - 1.5))
        pl = np.where(los, pl_los, np.maximum(pl_los, pl_nlos))
        return pl, np.where(los, 4.0, 6.0)

    def params(self, state, fc, d2d, h_ut, h_bs):
        z = tables()["zsd"]["UMa"]["sigma"]
        zsd_los = max(-0.5, -2.1 * d2d / 1000 - 0.01 * (h_ut - 1.5) + 0.75)
        zsd_nlos = max(-0.5, -2.1 * d2d / 1000 - 0.01 * (h_ut - 1.5) + 0.9)
        zod_nlos = -10 ** (-0.62 * _lg(max(10.0, d2d)) + 1.93 - 0.07 * (h_ut - 1.5))
        if state == "LOS":
            return _link_params("UMa-LOS", "LOS", zsd_los, z["LOS"], 0.0)
        if state == "NLOS":
            return _link_params("UMa-NLOS", "NLOS", zsd_nlos, z["NLOS"], zod_nlos)
        return _link_params("UMa-O2I", "O2I", zsd_nlos, z["NLOS"], zod_nlos)


class UMi3D(_O2I36873, UMi):
    """TR 36.873 3D-UMi (hexagonal layout)."""

    name = "3D-UMi"
    release = 12
    fc_max_lsp = fc_max_pl = 6.0
    cluster_range: dict = {}

    def __init__(self):
        pass

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None, h_bp=None):
        d2d, d3d, h_ut = (np.asarray(x, dtype=float) for x in (d2d, d3d, h_ut))
        d_bp = 4 * (h_bs - 1.0) * (h_ut - 1.0) * fc * 1e9 / 3.0e8           # note 1
        pl1 = 22.0 * _lg(d3d) + 28.0 + 20 * _lg(fc)
        pl2 = 40 * _lg(d3d) + 28.0 + 20 * _lg(fc) - 9 * _lg(d_bp ** 2 + (h_bs - h_ut) ** 2)
        pl_los = np.where(d2d <= d_bp, pl1, pl2)
        pl_nlos = 36.7 * _lg(d3d) + 22.7 + 26 * _lg(fc) - 0.3 * (h_ut - 1.5)
        pl = np.where(los, pl_los, np.maximum(pl_los, pl_nlos))
        return pl, np.where(los, 3.0, 4.0)

    def params(self, state, fc, d2d, h_ut, h_bs):
        z = tables()["zsd"]["UMi"]["sigma"]
        zsd_los = max(-0.5, -2.1 * d2d / 1000 + 0.01 * abs(h_ut - h_bs) + 0.75)
        zsd_nlos = max(-0.5, -2.1 * d2d / 1000 + 0.01 * max(h_ut - h_bs, 0.0) + 0.9)
        zod_nlos = -10 ** (-0.55 * _lg(max(10.0, d2d)) + 1.6)
        if state == "LOS":
            return _link_params("UMi-LOS", "LOS", zsd_los, z["LOS"], 0.0)
        if state == "NLOS":
            return _link_params("UMi-NLOS", "NLOS", zsd_nlos, z["NLOS"], zod_nlos)
        return _link_params("UMi-O2I", "O2I", zsd_nlos, z["NLOS"], zod_nlos)


SCENARIOS_36873 = {"3D-UMa": UMa3D, "3D-UMi": UMi3D}
