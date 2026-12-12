"""Non-terrestrial network (NTN) scenarios of 3GPP TR 38.811 V15.4.0 (2020-09).

A satellite or HAPS (high-altitude platform) serves ground users in a dense
urban, urban, suburban or rural environment. Everything that depends on the
geometry depends on the elevation angle of the platform seen from the user:

* LOS probability, Table 6.6.1-1
* basic path loss PL_b = FSPL(d) + CL + SF, eqs. (6.6-2)..(6.6-4), with the
  clutter loss and shadow-fading std of Tables 6.6.2-1..3 (S band or Ka band)
* gaseous absorption on the slant path, eq. (6.6-8)
* scintillation, Sec. 6.6.6 (ionospheric below 6 GHz, tropospheric above)
* building entry loss for indoor users, eq. (6.6-5) (ITU-R P.2109)
* fast-fading parameters, Tables 6.7.2-1a..8b

Every table value is read from ``data/tr38811_tables.json``, which
``tools/extract_38811_tables.py`` extracts from the 3GPP Word file. The
tables are given at 10..90 deg elevation; like the spec, the nearest
reference elevation is used.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from statistics import NormalDist

import numpy as np

from ..absorption import slant_path_loss_db
from .tr38901 import LSP_NAMES, LinkParams, Scenario

EARTH_RADIUS = 6371e3
ENVIRONMENTS = ("dense_urban", "urban", "suburban", "rural")
_ALIASES = {"denseurban": "dense_urban", "dense urban": "dense_urban", "dense-urban": "dense_urban",
            "du": "dense_urban", "sub_urban": "suburban", "suburban_rural": "suburban"}


@lru_cache(maxsize=1)
def tables() -> dict:
    """The TR 38.811 tables (parsed from the 3GPP Word file)."""
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "tr38811_tables.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def elevation_index(elevation_deg):
    """Index of the nearest reference elevation (10, 20, ..., 90 deg)."""
    e = np.asarray(elevation_deg, dtype=float)
    return np.clip(np.floor(e / 10.0 + 0.5).astype(int), 1, 9) - 1


def slant_range(elevation_deg, altitude_m, earth_radius=EARTH_RADIUS):
    """Distance between a ground terminal and a platform at ``altitude_m``
    seen at ``elevation_deg``, TR 38.811 eq. (6.6-3)."""
    a = np.deg2rad(np.asarray(elevation_deg, dtype=float))
    R = earth_radius
    return np.sqrt(R ** 2 * np.sin(a) ** 2 + altitude_m ** 2 + 2 * altitude_m * R) - R * np.sin(a)


def free_space_loss_db(d_m, fc_ghz):
    """FSPL(d, fc) = 32.45 + 20 lg fc[GHz] + 20 lg d[m], eq. (6.6-2)."""
    return 32.45 + 20 * np.log10(fc_ghz) + 20 * np.log10(np.asarray(d_m, dtype=float))


def building_entry_loss_db(fc_ghz, elevation_deg, probability=0.5, thermally_efficient=False):
    """Building entry loss not exceeded with ``probability``, eq. (6.6-5)
    (ITU-R P.2109), for traditional or thermally-efficient buildings."""
    c = tables()["bel"]["thermally_efficient" if thermally_efficient else "traditional"]
    lf = np.log10(fc_ghz)
    q = np.vectorize(NormalDist().inv_cdf)(np.clip(np.asarray(probability, dtype=float),
                                                    1e-9, 1 - 1e-9))
    lh = c["r"] + c["s"] * lf + c["t"] * lf ** 2
    le = 0.212 * np.abs(np.asarray(elevation_deg, dtype=float))
    mu1, mu2 = lh + le, c["w"] + c["x"] * lf
    s1, s2 = c["u"] + c["v"] * lf, c["y"] + c["z"] * lf
    A = q * s1 + mu1
    B = q * s2 + mu2
    return 10 * np.log10(10 ** (0.1 * A) + 10 ** (0.1 * B) + 10 ** (0.1 * -3.0))


def scintillation_loss_db(fc_ghz, elevation_deg, latitude_deg=0.0):
    """Baseline scintillation loss PL_s of Sec. 6.6.6.

    Below 6 GHz: ionospheric, A_IS = P_fluc(4 GHz) (f/4)^-1.5 / sqrt(2)
    with the 99 % level of the P3 curve, P_fluc = 1.1 dB (eq. 6.6-13), for
    users within +/-20 deg latitude, and 0 dB elsewhere. From 6 GHz:
    tropospheric, the 99 % level of Table 6.6.6.2.1-1 at the nearest elevation.
    """
    el = np.asarray(elevation_deg, dtype=float)
    if fc_ghz < 6.0:
        if abs(latitude_deg) > 20.0:
            return np.zeros_like(el)
        return np.full_like(el, 1.1 * (fc_ghz / 4.0) ** -1.5 / np.sqrt(2.0))
    return np.asarray(tables()["tropospheric_scintillation_db"])[elevation_index(el)]


def faraday_rotation_deg(fc_ghz):
    """Faraday rotation psi = 108 / f^2 degrees, eq. (6.8-2) (f in GHz)."""
    return 108.0 / fc_ghz ** 2


def satellite_doppler_hz(fc_hz, elevation_deg, altitude_m, speed_mps=None,
                         earth_radius=EARTH_RADIUS):
    """Doppler shift from satellite motion, TR 38.811 Sec. 6.9.2:
    f_d = (v_sat / c) (R / (R + h)) cos(alpha) f_c. ``speed_mps`` defaults to
    the circular-orbit speed at ``altitude_m``."""
    if speed_mps is None:
        speed_mps = orbital_speed(altitude_m, earth_radius)
    a = np.deg2rad(np.asarray(elevation_deg, dtype=float))
    return speed_mps / 299_792_458.0 * earth_radius / (earth_radius + altitude_m) * np.cos(a) * fc_hz


GM_EARTH = 3.986004418e14


def orbital_speed(altitude_m, earth_radius=EARTH_RADIUS):
    """Speed of a circular orbit at ``altitude_m`` (m/s)."""
    return float(np.sqrt(GM_EARTH / (earth_radius + altitude_m)))


def _num(v, default):
    return default if v is None else float(v)


class NTN(Scenario):
    """TR 38.811 non-terrestrial scenario.

    Parameters
    ----------
    environment: ``"dense_urban"``, ``"urban"``, ``"suburban"`` or ``"rural"``.
    platform: ``"satellite"`` (GEO/LEO: departure spreads are zero, Note 8 of
        Tables 6.7.2) or ``"haps"`` (departure spreads from the tables).
    band: ``"S"`` or ``"Ka"`` parameter tables; ``None`` picks S below 6 GHz
        and Ka from 6 GHz.
    gas: add gaseous absorption on the slant path (eq. 6.6-8).
    scintillation: add the baseline scintillation loss (Sec. 6.6.6).
    latitude_deg: user latitude for the ionospheric scintillation rule.
    humidity_gm3: surface water-vapour density for the absorption.

    Use it with transmitters far above the users (see
    :func:`propagon.ntn.satellite_position` and :func:`propagon.ntn.satellite_pass`);
    the elevation angle is taken from the geometry of each link.
    """

    name = "NTN"
    slant_path = True       # absorption on the slant path instead of per metre
    o2i_mode = "bel"        # indoor users: building entry loss, outdoor LOS/NLOS state
    los_corr_dist = 50.0
    h_bs_default = 600e3
    r_min_scatterer = 10.0
    cluster_range: dict = {}

    def __init__(self, environment: str = "urban", platform: str = "satellite", band=None,
                 gas: bool = True, scintillation: bool = True, latitude_deg: float = 0.0,
                 humidity_gm3: float = 7.5):
        env = _ALIASES.get(str(environment).lower(), str(environment).lower())
        if env not in ENVIRONMENTS:
            raise ValueError(f"environment must be one of {ENVIRONMENTS}")
        if platform not in ("satellite", "haps"):
            raise ValueError("platform must be 'satellite' or 'haps'")
        if band not in (None, "S", "Ka"):
            raise ValueError("band must be None, 'S' or 'Ka'")
        self.environment = env
        self.platform = platform
        self.band = band
        self.gas = gas
        self.scintillation = scintillation
        self.latitude_deg = float(latitude_deg)
        self.humidity_gm3 = float(humidity_gm3)
        haps = "HAPS-" if platform == "haps" else ""
        self.name = f"NTN-{haps}{''.join(w.capitalize() for w in env.split('_'))}"

    def __repr__(self):
        return f"<Scenario {self.name} ({self.platform})>"

    @property
    def faraday(self) -> bool:
        """Faraday rotation applies to platforms above the ionosphere (Sec. 6.8.2)."""
        return self.platform == "satellite"

    @staticmethod
    def elevation(d2d, h_ut, h_bs):
        return np.rad2deg(np.arctan2(np.asarray(h_bs, dtype=float) - np.asarray(h_ut, dtype=float),
                                     np.asarray(d2d, dtype=float)))

    def band_for(self, fc_ghz) -> str:
        return self.band or ("S" if fc_ghz < 6.0 else "Ka")

    def _env_key(self, table):
        if table in ("los_probability", "sf_cl") and self.environment in ("suburban", "rural"):
            return "suburban_rural"
        return self.environment

    # ------------------------------------------------------------------ #
    def los_probability(self, d2d_out, h_ut, h_bs=None):
        el = self.elevation(d2d_out, h_ut, self.h_bs_default if h_bs is None else h_bs)
        return np.asarray(tables()["los_probability"][self._env_key("los_probability")])[
            elevation_index(el)]

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        el = self.elevation(d2d, h_ut, h_bs)
        i = elevation_index(el)
        t = tables()["sf_cl"][self._env_key("sf_cl")][self.band_for(fc)]
        pl = free_space_loss_db(d3d, fc)
        if los:
            sigma = np.asarray(t["sigma_sf_los"])[i]
        else:
            sigma = np.asarray(t["sigma_sf_nlos"])[i]
            pl = pl + np.asarray(t["cl_nlos"])[i]
        if self.gas:
            pl = pl + slant_path_loss_db(fc, np.maximum(el, 1.0), self.humidity_gm3)
        if self.scintillation:
            pl = pl + scintillation_loss_db(fc, el, self.latitude_deg)
        return pl, sigma

    def entry_loss(self, fc, elevation_deg, rng, thermally_efficient=False):
        """Building entry loss for one indoor user (random probability level)."""
        return float(building_entry_loss_db(fc, elevation_deg, rng.uniform(0, 1),
                                            thermally_efficient))

    def params(self, state, fc, d2d, h_ut, h_bs) -> LinkParams:
        if state == "O2I":
            raise ValueError("NTN indoor users keep the outdoor LOS/NLOS parameters")
        i = int(elevation_index(self.elevation(d2d, h_ut, h_bs)))
        t = tables()["fast_fading"][self.environment][state][self.band_for(fc)]
        v = {k: (val[i] if isinstance(val, list) else val) for k, val in t.items()}
        mu = dict(DS=v["mu_DS"], ASD=v["mu_ASD"], ASA=v["mu_ASA"], ZSA=v["mu_ZSA"],
                  ZSD=v["mu_ZSD"], K=_num(v.get("mu_K"), -np.inf) if state == "LOS" else -np.inf)
        sigma = dict(DS=v["sigma_DS"], ASD=v["sigma_ASD"], ASA=v["sigma_ASA"],
                     ZSA=v["sigma_ZSA"], ZSD=v["sigma_ZSD"],
                     K=_num(v.get("sigma_K"), 0.0) if state == "LOS" else 0.0, SF=0.0)
        c_asd = _num(v.get("c_ASD"), 0.0)
        if self.platform == "satellite":  # Note 8: no departure spread from space
            mu["ASD"] = mu["ZSD"] = -np.inf
            sigma["ASD"] = sigma["ZSD"] = 0.0
            c_asd = 0.0
        idx = {n: k for k, n in enumerate(LSP_NAMES)}
        corr = np.eye(len(LSP_NAMES))
        for key, val in v.items():
            if key.startswith("corr_") and val is not None:
                a, b = key[5:].split("_")
                corr[idx[a], idx[b]] = corr[idx[b], idx[a]] = val
        corr_dist = {n: _num(v.get(f"cd_{n}"), 50.0) for n in LSP_NAMES}
        return LinkParams(
            state=state, mu=mu, sigma=sigma, corr=corr, corr_dist=corr_dist,
            r_tau=v["r_tau"], xpr_mu=v["mu_XPR"], xpr_sigma=v["sigma_XPR"],
            n_clusters=int(v["N"]), n_rays=int(v["M"]),
            c_ds=_num(v.get("c_DS"), 0.0) * 1e-9,  # N/A: no intra-cluster delay spread
            c_asd=c_asd, c_asa=_num(v.get("c_ASA"), 0.0), c_zsa=_num(v.get("c_ZSA"), 0.0),
            zeta=_num(v.get("zeta"), 3.0), zod_offset=0.0,
            extra=dict(elevation_index=i, band=self.band_for(fc)),
        )


def _factory(env):
    return lambda: NTN(env)


NTN_SCENARIOS = {
    "NTN-DenseUrban": _factory("dense_urban"),
    "NTN-Urban": _factory("urban"),
    "NTN-Suburban": _factory("suburban"),
    "NTN-Rural": _factory("rural"),
    "NTN-HAPS-DenseUrban": lambda: NTN("dense_urban", platform="haps"),
    "NTN-HAPS-Urban": lambda: NTN("urban", platform="haps"),
    "NTN-HAPS-Suburban": lambda: NTN("suburban", platform="haps"),
    "NTN-HAPS-Rural": lambda: NTN("rural", platform="haps"),
}
