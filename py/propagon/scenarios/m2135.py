"""IMT-Advanced channel models of Report ITU-R M.2135-1 (12/2009), Annex 1.

``M.2135-InH`` (indoor hotspot), ``M.2135-UMi`` (urban micro, with
outdoor-to-indoor), ``M.2135-UMa`` (urban macro), ``M.2135-SMa`` (suburban
macro, optional) and ``M.2135-RMa`` (rural macro): the primary module that
evaluated the 4G candidates. Path loss is Table A1-2, the LOS probability Table
A1-3 and the channel parameters Table A1-7 (``data/m2135_tables.json``,
extracted by ``tools/extract_m2135_tables.py``).

The model is two-dimensional: every path has the zenith angle of the direct
line. InH azimuths follow the Laplacian law of eq. (14) with its own scaling
constants. The distance d is taken as the 3-D distance. Vehicle penetration
loss (UMa, SMa and RMa users, 9 dB mean, 5 dB std) is ``Receiver(in_car="standard")``.
Frequencies are in GHz inside this module.
"""
from __future__ import annotations

import json
from importlib import resources

import numpy as np

from .tr38901 import LinkParams, Scenario
from .winner2 import WinnerB1, link_params_2d

_T = None


def tables() -> dict:
    """The ITU-R M.2135-1 Table A1-7 and A1-4 values bundled with Propagon."""
    global _T
    if _T is None:
        with resources.files("propagon.data").joinpath("m2135_tables.json").open() as fh:
            _T = json.load(fh)
    return _T


def _lg(x):
    return np.log10(x)


class M2135(Scenario):
    """Base class of the ITU-R M.2135 scenarios."""

    key = ""
    release = 0
    fc_min = 2.0
    fc_max_lsp = fc_max_pl = 6.0
    o2i_models = ("m2135",)

    def params(self, state, fc, d2d, h_ut, h_bs) -> LinkParams:
        t = tables()
        col = f"{self.key}-{state}"
        if col not in t["states"]:
            raise ValueError(f"{self.name} has no {state} parameters (only UMi has O2I)")
        s = t["states"][col]
        inh = self.key == "InH"
        ex = {"c_phi_table": {int(k): v for k, v in t["c_phi_inh" if inh else "c_phi"].items()},
              "source": "ITU-R M.2135-1"}
        if inh:                                                    # eqs. (14) and (16)
            ex.update(laplacian_azimuth=True, c_phi_los=(0.9275, 0.0439, -0.0071, 0.0002))
        return link_params_2d(s, state, (s["xpr"], 0.0), ex)


def _macro_nlos(d, h_bs, h_ut, fc, W, h):
    """Macro NLOS law shared by UMa, SMa and RMa (Table A1-2)."""
    return (161.04 - 7.1 * _lg(W) + 7.5 * _lg(h) - (24.37 - 3.7 * (h / h_bs) ** 2) * _lg(h_bs)
            + (43.42 - 3.1 * _lg(h_bs)) * (_lg(d) - 3) + 20 * _lg(fc)
            - (3.2 * _lg(11.75 * h_ut) ** 2 - 4.97))


def _street_los(d, h_bs, h_ut, fc):
    """LOS law of UMi and UMa with the break point 4 h'_BS h'_UT f / c."""
    hb, hu = np.maximum(h_bs - 1.0, 1e-3), np.maximum(h_ut - 1.0, 1e-3)
    d_bp = 4 * hb * hu * fc * 1e9 / 3.0e8
    return np.where(d <= d_bp, 22.0 * _lg(d) + 28.0 + 20 * _lg(fc),
                    40.0 * _lg(d) + 7.8 - 18 * _lg(hb) - 18 * _lg(hu) + 2 * _lg(fc))


class M2135InH(M2135):
    """ITU-R M.2135 indoor hotspot."""

    name, key = "M.2135-InH", "InH"
    indoor = True
    h_bs_default = 6.0
    los_corr_dist = 10.0
    r_min_scatterer = 1.0

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.asarray(d2d_out, dtype=float)
        return np.where(d <= 18, 1.0, np.where(d < 37, np.exp(-(d - 18) / 27), 0.5))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d = np.maximum(np.asarray(d3d, dtype=float), 1.0)
        pl = np.where(los, 16.9 * _lg(d) + 32.8, 43.3 * _lg(d) + 11.5) + 20 * _lg(fc)
        return pl, np.where(los, 3.0, 4.0)


class M2135UMi(M2135):
    """ITU-R M.2135 urban micro. ``layout="hexagonal"`` (default) or
    ``"manhattan"``, whose NLOS law uses the two street legs d1 and d2 (streets
    along x and y, turned by ``street_bearing_deg``). ``wall_angle_deg`` is the
    angle theta of the outdoor-to-indoor wall loss; ``None`` uses the 20 dB of
    the hexagonal layout."""

    name, key = "M.2135-UMi", "UMi"
    h_bs_default = 10.0
    los_corr_dist = 10.0
    r_min_scatterer = 5.0
    o2i_sf_sigma = 7.0

    def __init__(self, layout: str = "hexagonal", street_width: float = 20.0,
                 street_bearing_deg: float = 0.0, wall_angle_deg: float | None = None):
        if layout not in ("hexagonal", "manhattan"):
            raise ValueError("layout must be 'hexagonal' or 'manhattan'")
        self.layout = layout
        self.street_width = float(street_width)
        self.street_bearing_deg = float(street_bearing_deg)
        self.wall_angle_deg = wall_angle_deg

    los_probability = WinnerB1.los_probability      # the same law (Table A1-3)

    def street_loss(self, d1, d2, h_bs, h_ut, fc):
        """Manhattan-grid NLOS path loss [dB] for the legs ``d1`` and ``d2`` (m)."""
        d1, d2 = np.maximum(np.abs(d1), 1.0), np.maximum(np.abs(d2), 1.0)

        def leg(dk, dl):
            nj = np.maximum(2.8 - 0.0024 * dk, 1.84)
            return (_street_los(dk, h_bs, h_ut, fc) + 17.9 - 12.5 * nj + 10 * nj * _lg(dl)
                    + 3 * _lg(fc))
        return np.minimum(leg(d1, d2), leg(d2, d1))

    def pathloss_xy(self, dx, dy, d3d, h_bs, h_ut, fc, los):
        """Path loss with d1 and d2 taken from the horizontal offsets (m)."""
        dx, dy = np.asarray(dx, dtype=float), np.asarray(dy, dtype=float)
        if self.layout == "hexagonal":
            return self.pathloss(np.hypot(dx, dy), d3d, h_bs, h_ut, fc, los)
        b = np.deg2rad(self.street_bearing_deg)
        d1 = np.abs(dx * np.cos(b) + dy * np.sin(b))
        d2 = np.abs(-dx * np.sin(b) + dy * np.cos(b))
        d = np.maximum(np.asarray(d3d, dtype=float), 1.0)
        same = np.asarray(los) | (np.minimum(d1, d2) < self.street_width / 2)
        pl = np.where(same, _street_los(d, h_bs, h_ut, fc), self.street_loss(d1, d2, h_bs, h_ut, fc))
        return pl, np.where(los, 3.0, 4.0)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d = np.maximum(np.asarray(d3d, dtype=float), 1.0)
        if self.layout == "hexagonal":
            nl = 36.7 * _lg(d) + 22.7 + 26 * _lg(fc)
        else:
            leg = np.asarray(d2d, dtype=float) / np.sqrt(2.0)
            nl = self.street_loss(leg, leg, h_bs, h_ut, fc)
        return np.where(los, _street_los(d, h_bs, h_ut, fc), nl), np.where(los, 3.0, 4.0)

    def draw_d_in(self, rng, dmax=25.0, fc=None):
        return float(rng.uniform(0.0, dmax))

    def o2i_loss_db(self, fc, d2d_in, rng, rx=None, los=True, elevation_deg=0.0):
        """PL_tw + PL_in of Table A1-2."""
        a = self.wall_angle_deg
        wall = 20.0 if a is None else 14.0 + 15.0 * (1 - np.cos(np.deg2rad(float(a)))) ** 2
        return wall + 0.5 * float(d2d_in)


class M2135UMa(M2135):
    """ITU-R M.2135 urban macro (``street_width`` W, ``building_height`` h in m)."""

    name, key = "M.2135-UMa", "UMa"
    los_corr_dist = 37.0

    def __init__(self, street_width: float = 20.0, building_height: float = 20.0):
        self.W, self.h = float(street_width), float(building_height)

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.maximum(np.asarray(d2d_out, dtype=float), 1e-3)
        e = np.exp(-d / 63)
        return np.minimum(18 / d, 1.0) * (1 - e) + e

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d = np.maximum(np.asarray(d3d, dtype=float), 1.0)
        pl = np.where(los, _street_los(d, h_bs, h_ut, fc),
                      _macro_nlos(d, h_bs, h_ut, fc, self.W, self.h))
        return pl, np.where(los, 4.0, 6.0)


class M2135SMa(M2135):
    """ITU-R M.2135 suburban macro (optional test environment)."""

    name, key = "M.2135-SMa", "SMa"
    h_bs_default = 35.0
    los_corr_dist = 40.0
    p_decay = 200.0

    def __init__(self, street_width: float = 20.0, building_height: float = 10.0):
        self.W, self.h = float(street_width), float(building_height)

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.asarray(d2d_out, dtype=float)
        return np.where(d <= 10, 1.0, np.exp(-(d - 10) / self.p_decay))

    def _pl1(self, d, fc):
        h = self.h
        return (20 * _lg(40 * np.pi * d * fc / 3) + min(0.03 * h ** 1.72, 10.0) * _lg(d)
                - min(0.044 * h ** 1.72, 14.77) + 0.002 * _lg(h) * d)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d = np.maximum(np.asarray(d3d, dtype=float), 1.0)
        d_bp = 2 * np.pi * h_bs * h_ut * fc * 1e9 / 3.0e8
        pl_l = np.where(d <= d_bp, self._pl1(d, fc), self._pl1(d_bp, fc) + 40 * _lg(d / d_bp))
        pl = np.where(los, pl_l, _macro_nlos(d, h_bs, h_ut, fc, self.W, self.h))
        return pl, np.where(los, np.where(d <= d_bp, 4.0, 6.0), 8.0)


class M2135RMa(M2135SMa):
    """ITU-R M.2135 rural macro, from 450 MHz."""

    name, key = "M.2135-RMa", "RMa"
    fc_min = 0.45
    p_decay = 1000.0

    def __init__(self, street_width: float = 20.0, building_height: float = 5.0):
        super().__init__(street_width, building_height)


SCENARIOS_M2135 = {c.name: c for c in (M2135InH, M2135UMi, M2135UMa, M2135SMa, M2135RMa)}
