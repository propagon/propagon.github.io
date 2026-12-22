"""Device-to-device links in a city: 3GPP TR 36.843 V12.0.1, Annex A.2.1.2.

``D2D-Urban`` connects two terminals at street level (1.5 m), outdoors or from
the street into a building.

* Path loss: ``max(free space, PL_B1(d) + offset)``, where ``PL_B1`` is the
  WINNER+ B1 law for the hexagonal layout with antenna heights of 1.5 m and
  effective heights of 0.8 m, and the offset is 0 dB in LOS and -5 dB in NLOS.
  The WINNER+ constants are the 1.5-2 GHz ones printed in 3GPP R1-131923. TR
  36.843 extends the 2 GHz model to 700 MHz with 20 lg(f); the NLOS law uses the
  same rule from the nearer band edge at every frequency outside 1.5-2 GHz.
* Outdoor to indoor: ``PL_B1(d_out + d_in) + 20 + 0.5 d_in`` dB, and 0.8 h_MS
  less in NLOS.
* LOS probability: WINNER II B1 outdoors, ITU-R M.2135 UMi into buildings (the
  same formula). Shadow fading: 7 dB, i.i.d. per link outdoors to indoors.
* Fast fading: ITU-R M.2135 UMi with a symmetric angular spread: departures
  get the arrival angle statistics, because both ends are among the clutter.

Move both ends by giving the transmitter a ``track`` too.
"""
from __future__ import annotations

import copy

import numpy as np

from .m2135 import M2135UMi
from .tr38901 import LSP_NAMES, LinkParams

H_EFF = 0.8            # effective antenna height of both devices [m]
H_DEVICE = 1.5         # antenna height of both devices [m]
D_MIN = 3.0            # smallest distance of the path loss law [m]


def winner_plus_b1(d, fc, los):
    """WINNER+ B1 (hexagonal) between two devices in dB, ``d`` in m, ``fc`` in GHz."""
    d = np.maximum(np.asarray(d, dtype=float), D_MIN)
    lg, lf = np.log10(d), np.log10(fc)
    d_bp = 4 * H_EFF * H_EFF * fc * 1e9 / 3.0e8
    pl_l = np.where(d < d_bp, 22.7 * lg + 27.0 + 20.0 * lf,
                    40.0 * lg + 7.56 - 2 * 17.3 * np.log10(H_EFF) + 2.7 * lf)
    f_in = float(np.clip(fc, 1.5, 2.0))
    lh = np.log10(H_DEVICE)
    pl_n = ((44.9 - 6.55 * lh) * lg + 5.83 * lh + 14.78 + 34.97 * np.log10(f_in)
            + 20.0 * np.log10(fc / f_in))
    return np.where(los, pl_l, pl_n)


class D2DUrban(M2135UMi):
    """TR 36.843 device-to-device links (see the module text).

    ``angle_spread_deg`` fixes the azimuth spread at both ends (TR 36.843 uses
    104 degrees for its link-level tables); by default it is drawn from the
    UMi arrival statistics.
    """

    name = "D2D-Urban"
    h_bs_default = H_DEVICE
    r_min_scatterer = 2.0
    fc_min = 0.7
    o2i_models = ("tr36843",)

    def __init__(self, angle_spread_deg: float | None = None):
        super().__init__(layout="hexagonal")
        self.angle_spread_deg = angle_spread_deg

    def params(self, state, fc, d2d, h_ut, h_bs) -> LinkParams:
        p = copy.copy(super().params(state, fc, d2d, h_ut, h_bs))
        p.mu, p.sigma, p.corr_dist = dict(p.mu), dict(p.sigma), dict(p.corr_dist)
        if self.angle_spread_deg is not None:
            p.mu["ASA"], p.sigma["ASA"] = float(np.log10(self.angle_spread_deg)), 0.0
        p.mu["ASD"], p.sigma["ASD"] = p.mu["ASA"], p.sigma["ASA"]
        p.corr_dist["ASD"] = p.corr_dist["ASA"]
        p.c_asd = p.c_asa
        c = np.array(p.corr, dtype=float)          # ASD takes the correlations of ASA
        i, j = LSP_NAMES.index("ASD"), LSP_NAMES.index("ASA")
        cross = c[i, j]
        c[i, :], c[:, i] = c[j, :], c[:, j]
        c[i, i], c[i, j], c[j, i] = 1.0, cross, cross
        p.corr = c
        return p

    def pathloss_xy(self, dx, dy, d3d, h_bs, h_ut, fc, los):
        return self.pathloss(np.hypot(dx, dy), d3d, h_bs, h_ut, fc, los)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d = np.maximum(np.asarray(d3d, dtype=float), D_MIN)
        free = 20 * np.log10(4 * np.pi * d * fc * 1e9 / 299_792_458.0)
        pl = np.maximum(free, winner_plus_b1(d, fc, los) + np.where(los, 0.0, -5.0))
        return pl, np.full(np.shape(pl), 7.0)

    def o2i_loss_db(self, fc, d2d_in, rng, rx=None, los=True, elevation_deg=0.0):
        return 20.0 + 0.5 * float(d2d_in) - (0.0 if los else 0.8 * H_DEVICE)


SCENARIOS_D2D = {D2DUrban.name: D2DUrban}
