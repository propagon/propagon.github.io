"""IMT-2020 channel models A and B of Report ITU-R M.2412-0 (10/2017), Annex 1.

The primary module that evaluated the 5G candidates offers two models for every
test environment, and an evaluation says which one it used:

* **Model A** (``M.2412-InH_A``, ``-UMa_A``, ``-UMi_A``, ``-RMa_A``): up to 6 GHz
  the tables of the 4G studies in three dimensions (the path loss laws of ITU-R
  M.2135 and TR 36.873, 20 dB walls, 10 dB in RMa), above 6 GHz the tables of model B with
  the few differences printed in the report. Its zenith angles use the scaling
  constants of Table A1-13 and eq. (19) at every frequency.
* **Model B** (``M.2412-InH_B``, ``-UMa_B``, ``-UMi_B``, ``-RMa_B``): one set of
  tables from 0.5 to 100 GHz (RMa: 7 GHz), equal to TR 38.901 before its Rel-19 update.

The low band of model A is read from ``data/m2412_tables.json`` (extracted by
``tools/extract_m2412_tables.py``). The same file holds the constants of model B
and of the high band, which ``tests/test_m2412.py`` compares with the TR 38.901
classes they reuse. ``lmlc=True`` in RMa gives the low-mobility large-cell path
loss, 12 dB below the NLOS law. In UMi_A the report prints an O2I
cross-polarisation deviation of 11 dB up to 6 GHz (5 dB in its other columns);
it is used as printed. The optional InH models I and II are left out.
Frequencies are in GHz inside this module.
"""
from __future__ import annotations

import json
from dataclasses import replace
from importlib import resources

import numpy as np

from .m2135 import M2135InH
from .tr36873 import UMa3D, UMi3D
from .tr38901 import InH, LinkParams, RMa, Scenario, UMa, UMi, _corr, _lg

_T = None
F_SPLIT = 6.0        # GHz, the low band of model A ends here (inclusive)


def tables() -> dict:
    """The ITU-R M.2412-0 channel parameter tables bundled with Propagon."""
    global _T
    if _T is None:
        with resources.files("propagon.data").joinpath("m2412_tables.json").open() as fh:
            _T = json.load(fh)
    return _T


def _extra_a() -> dict:
    return {"c_theta_table": {int(k): v for k, v in tables()["c_theta_A"].items()},      # Table A1-13
            "c_theta_los": (1.35, 0.0202, -0.0077, 0.0002),                              # eq. (19)
            "source": "ITU-R M.2412-0 model A"}


def _low_band(key: str, state: str, like: LinkParams, extra=None) -> LinkParams:
    """Column of model A up to 6 GHz; ZSD, ZOD offset and SF come from ``like``."""
    s = tables()["states"][f"{key}-A-low-{state}"]
    mu = {k: -np.inf if v is None else v for k, v in s["mu"].items()}
    sigma = {k: 0.0 if v is None else v for k, v in s["sigma"].items()}
    mu["ZSD"], sigma["ZSD"] = like.mu["ZSD"], like.sigma["ZSD"]
    sigma["SF"] = like.sigma.get("SF", 0.0) if s["sigma"]["SF"] is None else s["sigma"]["SF"]
    return LinkParams(
        state=state, mu=mu, sigma=sigma,
        corr=_corr(**{k.lower().replace("-", "_"): v for k, v in s["corr"].items() if v is not None}),
        corr_dist={k: like.corr_dist.get(k, 50.0) if v is None else v for k, v in s["corr_dist"].items()},
        r_tau=s["r_tau"], xpr_mu=s["xpr_mu"], xpr_sigma=s["xpr_sigma"],
        n_clusters=int(s["n_clusters"]), n_rays=int(s["n_rays"]),
        c_ds=5e-9 / 1.28,                     # Table A1-15: sub-clusters at 0, 5 and 10 ns
        c_asd=s["c_asd"], c_asa=s["c_asa"], c_zsa=s["c_zsa"], zeta=s["zeta"],
        zod_offset=like.zod_offset, extra={**_extra_a(), **(extra or {})})


class _ModelA(Scenario):
    """Model A: ``low`` up to 6 GHz and ``high`` above, two scenario objects."""

    release = 18
    wall_loss = 20.0           # Table A1-7, up to 6 GHz
    low: Scenario
    high: Scenario

    def _band(self, fc):
        return self.low if fc <= F_SPLIT else self.high

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        return self.high.los_probability(d2d_out, h_ut, h_bs)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        return self._band(fc).pathloss(d2d, d3d, h_bs, h_ut, fc, los, u_env=u_env)

    def draw_d_in(self, rng, dmax=25.0, fc=None):
        """Indoor distance (Table A1-7 notes 1 and 2): one uniform draw up to 6 GHz,
        the smaller of two above."""
        a = float(rng.uniform(0.0, dmax))
        return a if fc is None or fc <= F_SPLIT else min(a, float(rng.uniform(0.0, dmax)))

    def o2i_loss_db(self, fc, d2d_in, rng, rx=None, los=True, elevation_deg=0.0):
        """Wall plus 0.5 dB/m up to 6 GHz; ``None`` above, where the low- and
        high-loss walls of TR 38.901 apply."""
        return self.wall_loss + 0.5 * float(d2d_in) if fc <= F_SPLIT else None


class UMaA(_ModelA):
    """ITU-R M.2412 UMa_A."""

    name = "M.2412-UMa_A"
    o2i_zsd_by_los = True
    o2i_sf_sigma = 7.0
    h_bs_default = 25.0
    los_corr_dist = UMa.los_corr_dist
    r_min_scatterer = UMa.r_min_scatterer

    def __init__(self):
        self.low, self.high = UMa3D(), UMa(18)

    def params(self, state, fc, d2d, h_ut, h_bs):
        p = self._band(fc).params(state, fc, d2d, h_ut, h_bs)
        if fc <= F_SPLIT:
            return _low_band("UMa", state, p)
        if state != "LOS":        # Table A1-19: the offset has no height term in model A
            p = replace(p, zod_offset=self.high.params(state, fc, d2d, 1.5, h_bs).zod_offset)
        if state == "O2I":
            p = replace(p, mu={**p.mu, "DS": -6.63})
        return replace(p, extra={**(p.extra or {}), **_extra_a()})


class UMiA(_ModelA):
    """ITU-R M.2412 UMi_A."""

    name = "M.2412-UMi_A"
    o2i_zsd_by_los = True
    o2i_sf_sigma = 7.0
    h_bs_default = 10.0
    los_corr_dist = UMi.los_corr_dist
    r_min_scatterer = UMi.r_min_scatterer

    def __init__(self):
        self.low, self.high = UMi3D(), UMi(18)

    def params(self, state, fc, d2d, h_ut, h_bs):
        p = self._band(fc).params(state, fc, d2d, h_ut, h_bs)
        if fc <= F_SPLIT:
            return _low_band("UMi", state, p)
        if state == "O2I":
            s = tables()["states"]["UMi-A-high-O2I"]
            p = replace(p, c_asa=s["c_asa"], c_zsa=s["c_zsa"])
        return replace(p, extra={**(p.extra or {}), **_extra_a()})


class InHA(_ModelA):
    """ITU-R M.2412 InH_A. Up to 6 GHz the azimuth angles follow the Laplacian law."""

    name = "M.2412-InH_A"
    indoor = True
    h_bs_default = 3.0
    los_corr_dist = InH.los_corr_dist
    r_min_scatterer = InH.r_min_scatterer

    def __init__(self):
        self.low, self.high = M2135InH(), InH("open", 18)

    def params(self, state, fc, d2d, h_ut, h_bs):
        p = self.high.params(state, fc, d2d, h_ut, h_bs)
        if fc > F_SPLIT:
            return replace(p, extra={**(p.extra or {}), **_extra_a()})
        zsd = {"LOS": (1.02, 0.41), "NLOS": (1.08, 0.36)}[state]                    # Table A1-17
        p = replace(p, mu={**p.mu, "ZSD": zsd[0]},
                    sigma={**p.sigma, "ZSD": zsd[1], "SF": 3.0 if state == "LOS" else 4.0})
        return _low_band("InH", state, p, dict(                         # eq. (14b), Table A1-11
            laplacian_azimuth=True, c_phi_table={15: 1.434, 19: 1.501},
            c_phi_los=(0.9275, 0.0439, -0.0071, 0.0002)))


class RMaB(RMa):
    """ITU-R M.2412 RMa_B. ``lmlc=True`` uses the path loss of the low-mobility
    large-cell case, whose NLOS law is 12 dB lower."""

    name = "M.2412-RMa_B"
    release = 18
    selectable_release = False

    def __init__(self, lmlc: bool = False):
        self.lmlc = bool(lmlc)

    def _laws(self, d2d, d3d, h_bs, h_ut, fc):
        los, sf = super().pathloss(d2d, d3d, h_bs, h_ut, fc, True)
        h, w = self.h_building, self.street_width
        nlos = (161.04 - 7.1 * _lg(w) + 7.5 * _lg(h) - (24.37 - 3.7 * (h / h_bs) ** 2) * _lg(h_bs)
                + (43.42 - 3.1 * _lg(h_bs)) * (_lg(np.asarray(d3d, dtype=float)) - 3) + 20 * _lg(fc)
                - (3.2 * _lg(11.75 * np.asarray(h_ut, dtype=float)) ** 2 - 4.97))
        return los, sf, nlos

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        pl_los, sf, pl_nlos = self._laws(d2d, d3d, h_bs, h_ut, fc)
        pl_nlos = np.maximum(pl_los, pl_nlos - (12.0 if self.lmlc else 0.0))
        return np.where(los, pl_los, pl_nlos), np.where(los, sf, 8.0)


class RMaA(RMaB):
    """ITU-R M.2412 RMa_A (to 6 GHz): the tables of model B with 10 dB walls, and an
    NLOS path loss that may fall below the LOS one (``lmlc=False``)."""

    name = "M.2412-RMa_A"
    fc_max_lsp = fc_max_pl = 6.0

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        if self.lmlc:
            return super().pathloss(d2d, d3d, h_bs, h_ut, fc, los)
        pl_los, sf, pl_nlos = self._laws(d2d, d3d, h_bs, h_ut, fc)
        return np.where(los, pl_los, pl_nlos), np.where(los, sf, 8.0)

    def params(self, state, fc, d2d, h_ut, h_bs):
        p = super().params(state, fc, d2d, h_ut, h_bs)
        return replace(p, extra={**(p.extra or {}), **_extra_a()})

    def draw_d_in(self, rng, dmax=10.0, fc=None):
        """One uniform draw between 0 and 10 m (Table A1-7 note 1)."""
        return float(rng.uniform(0.0, dmax))

    def o2i_loss_db(self, fc, d2d_in, rng, rx=None, los=True, elevation_deg=0.0):
        """10 dB wall plus 0.5 dB/m (Table A1-7)."""
        return 10.0 + 0.5 * float(d2d_in)


class UMaB(UMa):
    """ITU-R M.2412 UMa_B."""

    name = "M.2412-UMa_B"
    selectable_release = False
    o2i_sf_sigma = 7.0

    def __init__(self):
        super().__init__(18)


class UMiB(UMi):
    """ITU-R M.2412 UMi_B."""

    name = "M.2412-UMi_B"
    selectable_release = False
    o2i_sf_sigma = 7.0

    def __init__(self):
        super().__init__(18)


class InHB(InH):
    """ITU-R M.2412 InH_B."""

    name = "M.2412-InH_B"
    selectable_release = False

    def __init__(self):
        super().__init__("open", 18)


SCENARIOS_M2412 = {c.name: c for c in (InHA, InHB, UMaA, UMaB, UMiA, UMiB, RMaA, RMaB)}
