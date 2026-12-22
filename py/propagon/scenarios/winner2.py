"""WINNER II channel models (IST-4-027756 D1.1.2 V1.2, 2008), 2-6 GHz.

========== ============================================== =====================
name       environment                                    states
========== ============================================== =====================
WINNER-A1  indoor office (corridors and rooms)            LOS, NLOS
WINNER-B1  urban microcell, street grid                   LOS, NLOS, O2I (= B4)
WINNER-B3  large indoor hall                              LOS, NLOS
WINNER-B4  urban microcell to indoor                      O2I
WINNER-C1  suburban macrocell                             LOS, NLOS
WINNER-C2  urban macrocell                                LOS, NLOS, O2I (= C4)
WINNER-C4  urban macrocell to indoor                      O2I
WINNER-D1  rural macrocell                                LOS, NLOS
========== ============================================== =====================

Path loss: Table 4-4; LOS probability: Table 4-7; large- and small-scale
parameters: Tables 4-5 and 4-6 (``data/winner2_tables.json``, extracted by
``tools/extract_winner2_tables.py``). The procedure is the one TR 38.901 later
inherited, with these differences: only A1 and the outdoor-to-indoor links
have elevation spreads (drawn like the azimuths, from a wrapped Gaussian), B1
NLOS delays are uniform up to 800 ns, and sub-cluster delays are 0, 5 and
10 ns. The other scenarios are two-dimensional: every path has the zenith
angle of the direct line.

Choices the report leaves open: the distance d is taken as the 3-D distance;
the wall angle of a B4 link is drawn uniformly from 0 to 90 degrees unless
``wall_angle_deg`` is given; the indoor distance is U(0, 25 m) as in ITU-R
M.2135. Frequencies are in GHz inside this module.
"""
from __future__ import annotations

import json
from importlib import resources

import numpy as np

from .. import pathloss as _pl
from .tr38901 import LSP_NAMES, LinkParams, Scenario, _corr

FLAT = -3.0      # log10 deg: elevation spread of the two-dimensional scenarios
_T = None


def tables() -> dict:
    """The WINNER II Table 4-5 / 4-6 values bundled with Propagon."""
    global _T
    if _T is None:
        with resources.files("propagon.data").joinpath("winner2_tables.json").open() as fh:
            _T = json.load(fh)
    return _T


def link_params_2d(s: dict, state: str, xpr, extra=None) -> LinkParams:
    """:class:`LinkParams` from one table column (``mu``, ``sigma``, ``corr``,
    ``corr_dist``, cluster values). Missing elevation spreads become zero."""
    mu = {n: s["mu"].get(n) for n in LSP_NAMES if n != "SF"}
    sg = {n: s["sigma"].get(n) or 0.0 for n in LSP_NAMES}
    flat = mu["ZSD"] is None
    if flat:
        mu["ZSD"] = mu["ZSA"] = FLAT
    if isinstance(sg["SF"], list):       # before / after the break point
        sg["SF"] = sg["SF"][0]
    if state != "LOS":
        mu["K"], sg["K"] = -np.inf, 0.0
    corr = {k.replace("-", "_").lower(): v for k, v in s["corr"].items() if v is not None}
    cd = {n: s["corr_dist"].get(n) for n in LSP_NAMES}
    cd = {n: (v if v else (s["corr_dist"]["DS"] if n in ("ZSD", "ZSA") else 50.0))
          for n, v in cd.items()}
    ex = {"c_zsd": 0.0 if flat else float(s["c_zsd"])}
    ex.update(extra or {})
    return LinkParams(
        state=state, mu=mu, sigma=sg, corr=_corr(**corr), corr_dist=cd,
        r_tau=float(s["r_tau"] or 1.0), xpr_mu=float(xpr[0]), xpr_sigma=float(xpr[1]),
        n_clusters=int(s["n_clusters"]), n_rays=int(s["n_rays"]), c_ds=5e-9 / 1.28,
        c_asd=s["c_asd"], c_asa=s["c_asa"], c_zsa=0.0 if flat else float(s["c_zsa"]),
        zeta=s["zeta"], extra=ex)


def _o2i_column(macro: bool) -> dict:
    """The A2/B4/C4 column seen from an outdoor BS: the report lists ASD and ESD
    at the indoor and ASA and ESA at the outdoor terminal, so they swap."""
    t = tables()["states"]["I2O"]
    swap = {"ASD": "ASA", "ASA": "ASD", "ZSD": "ZSA", "ZSA": "ZSD"}

    def pick(v, i):
        return v[i] if isinstance(v, list) else v

    def sw(k):
        return "-".join(swap.get(p, p) for p in k.split("-"))
    s = {"mu": {swap.get(k, k): pick(v, int(macro)) for k, v in t["mu"].items()},
         "sigma": {swap.get(k, k): pick(v, int(macro)) for k, v in t["sigma"].items()},
         "corr": {sw(k): v for k, v in t["corr"].items()},
         "corr_dist": {k: pick(v, 1) for k, v in t["corr_dist"].items()}}   # outdoor-to-indoor
    s.update({k: t[k] for k in ("r_tau", "n_clusters", "n_rays", "zeta")})
    s.update(c_asd=t["c_asa"], c_asa=t["c_asd"], c_zsd=t["c_zsa"], c_zsa=t["c_zsd"])
    return s


class Winner2(Scenario):
    """Base class of the WINNER II scenarios."""

    key = ""
    release = 2
    fc_min = 2.0
    fc_max_lsp = fc_max_pl = 6.0
    d_in_max = 25.0
    r_min_scatterer = 5.0
    o2i_models = ("winner",)
    los_pl: dict = {}
    nlos_pl: dict = {}
    nlos_sf = 8.0

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d3d = np.maximum(np.asarray(d3d, dtype=float), 1.0)
        pl_l, sf_l = _pl.winner_los(self.los_pl, d3d, h_bs, h_ut, fc)
        pl_n = self._nlos(d2d, d3d, h_bs, h_ut, fc)
        return np.where(los, pl_l, pl_n), np.where(los, sf_l, self.nlos_sf)

    def _nlos(self, d2d, d3d, h_bs, h_ut, fc):
        return _pl.winner_nlos(self.nlos_pl, d3d, h_bs, fc)

    def params(self, state, fc, d2d, h_ut, h_bs) -> LinkParams:
        if state == "O2I":
            if self.key not in ("B1", "C2"):
                raise ValueError(f"WINNER II has no outdoor-to-indoor model for {self.key}; "
                                 "use WINNER-B1 / WINNER-B4 or WINNER-C2 / WINNER-C4")
            s = _o2i_column(macro=self.key == "C2")
        else:
            s = tables()["states"][f"{self.key}-{state}"]
        ex = {"source": "WINNER II D1.1.2 V1.2", "gaussian_zenith": True}
        if self.key == "B1" and state == "NLOS":
            ex["uniform_delays"] = 800e-9
        return link_params_2d(s, state, (s["mu"]["XPR"], s["sigma"]["XPR"]), ex)

    def draw_d_in(self, rng, dmax=25.0, fc=None):
        return float(rng.uniform(0.0, dmax))


class WinnerA1(Winner2):
    """WINNER II A1, indoor office. ``n_walls`` walls (NLOS, >= 1) of type
    ``walls`` (``"light"`` or ``"heavy"``) and ``n_floors`` floors between the
    terminals; ``room_to_room=True`` selects the optional through-wall law."""

    name, key = "WINNER-A1", "A1"
    indoor = True
    h_bs_default = 2.0
    los_corr_dist = 5.0
    r_min_scatterer = 1.0

    def __init__(self, n_walls: int = 1, walls: str = "light", n_floors: int = 0,
                 room_to_room: bool = False):
        if walls not in ("light", "heavy"):
            raise ValueError("walls must be 'light' or 'heavy'")
        if n_walls < 1 or n_floors < 0:
            raise ValueError("n_walls must be >= 1 and n_floors >= 0")
        self.n_walls, self.walls, self.n_floors = int(n_walls), walls, int(n_floors)
        self.room_to_room = bool(room_to_room)

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.maximum(np.asarray(d2d_out, dtype=float), 1e-3)
        c = np.clip(1.24 - 0.61 * np.log10(d), 0.0, None)
        return np.where(d <= 2.5, 1.0, 1 - 0.9 * np.cbrt(np.maximum(1 - c ** 3, 0.0)))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d3d = np.maximum(np.asarray(d3d, dtype=float), 1.0)
        loss = 5.0 if self.walls == "light" else 12.0
        if self.room_to_room:
            nl = dict(A=20.0, B=46.4, C=20.0, X=loss * self.n_walls)
            sf = 6.0 if self.walls == "light" else 8.0
        else:
            nl = dict(A=36.8, B=43.8, C=20.0, X=loss * (self.n_walls - 1))
            sf = 4.0
        fl = 17.0 + 4.0 * (self.n_floors - 1) if self.n_floors else 0.0
        pl_l = _pl.winner_pathloss(dict(A=18.7, B=46.8, C=20.0), d3d, fc)
        pl = np.where(los, pl_l, _pl.winner_pathloss(nl, d3d, fc)) + fl
        return pl, np.where(los, 3.0, sf)


class WinnerB1(Winner2):
    """WINNER II B1, urban microcell with BS antennas below the rooftops.

    The NLOS path loss belongs to a rectangular street grid: d1 is the
    distance along the BS street and d2 the one along the crossing street.
    :class:`~propagon.Simulation` takes them from the positions (streets run
    along x and y, turned by ``street_bearing_deg``). Links within half a
    ``street_width`` of the BS street get the LOS law. :meth:`pathloss`, which
    only knows the distance, assumes d1 = d2.

    Receivers marked ``indoor`` get the outdoor-to-indoor model B4: the B1 loss
    plus 14 + 15 (1 - cos theta)^2 dB for the wall and 0.5 dB per indoor metre.
    """

    name, key = "WINNER-B1", "B1"
    h_bs_default = 10.0
    los_corr_dist = 14.0
    o2i_sf_sigma = 7.0
    los_pl = dict(A=22.7, B=41.0, C=20.0, A2=40.0, B2=9.45, C2=2.7, D2=-17.3, E2=-17.3, hE=1.0,
                  sig1=3.0, sig2=3.0)

    def __init__(self, street_width: float = 20.0, street_bearing_deg: float = 0.0,
                 wall_angle_deg: float | None = None):
        self.street_width = float(street_width)
        self.street_bearing_deg = float(street_bearing_deg)
        self.wall_angle_deg = wall_angle_deg

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.maximum(np.asarray(d2d_out, dtype=float), 1e-3)
        e = np.exp(-d / 36)
        return np.minimum(18 / d, 1.0) * (1 - e) + e

    def _los_law(self, d, h_bs, h_ut, fc):
        return _pl.winner_los(self.los_pl, np.maximum(d, 1.0), h_bs, h_ut, fc)[0]

    def street_loss(self, d1, d2, h_bs, h_ut, fc):
        """NLOS path loss [dB] for the leg lengths ``d1`` and ``d2`` (m)."""
        d1, d2 = np.maximum(np.abs(d1), 1.0), np.maximum(np.abs(d2), 1.0)

        def leg(dk, dl):
            nj = np.maximum(2.8 - 0.0024 * dk, 1.84)
            return (self._los_law(dk, h_bs, h_ut, fc) + 20 - 12.5 * nj + 10 * nj * np.log10(dl)
                    + 3 * np.log10(np.asarray(fc) / 5.0))
        return np.minimum(leg(d1, d2), leg(d2, d1))

    def pathloss_xy(self, dx, dy, d3d, h_bs, h_ut, fc, los):
        """Path loss with d1 and d2 taken from the horizontal offsets (m)."""
        b = np.deg2rad(self.street_bearing_deg)
        dx, dy = np.asarray(dx, dtype=float), np.asarray(dy, dtype=float)
        d1 = np.abs(dx * np.cos(b) + dy * np.sin(b))
        d2 = np.abs(-dx * np.sin(b) + dy * np.cos(b))
        same = np.asarray(los) | (np.minimum(d1, d2) < self.street_width / 2)
        pl = np.where(same, self._los_law(np.asarray(d3d, dtype=float), h_bs, h_ut, fc),
                      self.street_loss(d1, d2, h_bs, h_ut, fc))
        return pl, np.where(los, 3.0, 4.0)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        leg = np.asarray(d2d, dtype=float) / np.sqrt(2.0)
        pl = np.where(los, self._los_law(np.asarray(d3d, dtype=float), h_bs, h_ut, fc),
                      self.street_loss(leg, leg, h_bs, h_ut, fc))
        return pl, np.where(los, 3.0, 4.0)

    def o2i_loss_db(self, fc, d2d_in, rng, rx=None, los=True, elevation_deg=0.0):
        a = self.wall_angle_deg
        a = float(rng.uniform(0.0, 90.0)) if a is None else float(a)
        return 14.0 + 15.0 * (1 - np.cos(np.deg2rad(a))) ** 2 + 0.5 * float(d2d_in)


class WinnerB4(WinnerB1):
    """WINNER II B4: every receiver is indoors, the BS is a B1 microcell."""

    name = "WINNER-B4"
    always_o2i = True


class WinnerB3(Winner2):
    """WINNER II B3, large indoor hall (factory, airport, station)."""

    name, key = "WINNER-B3", "B3"
    indoor = True
    h_bs_default = 6.0
    los_corr_dist = 3.0
    r_min_scatterer = 2.0

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.asarray(d2d_out, dtype=float)
        return np.where(d <= 10, 1.0, np.exp(-(d - 10) / 45))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d3d = np.maximum(np.asarray(d3d, dtype=float), 1.0)
        pl = np.where(los, _pl.winner_pathloss(dict(A=13.9, B=64.4, C=20.0), d3d, fc),
                      _pl.winner_pathloss(dict(A=37.8, B=36.5, C=23.0), d3d, fc))
        return pl, np.where(los, 3.0, 4.0)


class WinnerC1(Winner2):
    """WINNER II C1, suburban macrocell."""

    name, key = "WINNER-C1", "C1"
    los_corr_dist = 40.0
    r_min_scatterer = 10.0
    los_pl = dict(A=23.8, B=41.2, C=20.0, A2=40.0, B2=11.65, C2=3.8, D2=-16.2, E2=-16.2,
                  sig1=4.0, sig2=6.0)
    nlos_pl = dict(B=31.46)

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        return np.exp(-np.asarray(d2d_out, dtype=float) / 200)


class WinnerC2(Winner2):
    """WINNER II C2, urban macrocell; ``indoor`` receivers get the model C4."""

    name, key = "WINNER-C2", "C2"
    los_corr_dist = 45.0
    r_min_scatterer = 10.0
    o2i_sf_sigma = 10.0
    los_pl = dict(A=26.0, B=39.0, C=20.0, A2=40.0, B2=13.47, C2=6.0, D2=-14.0, E2=-14.0, hE=1.0,
                  sig1=4.0, sig2=6.0)
    nlos_pl = dict(B=34.46)

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d = np.maximum(np.asarray(d2d_out, dtype=float), 1e-3)
        e = np.exp(-d / 63)
        return np.minimum(18 / d, 1.0) * (1 - e) + e

    def o2i_loss_db(self, fc, d2d_in, rng, rx=None, los=True, elevation_deg=0.0):
        h_ms = 1.5 if rx is None else float(rx.track.positions[0][2])
        return 17.4 + 0.5 * float(d2d_in) - 0.8 * h_ms


class WinnerC4(WinnerC2):
    """WINNER II C4: every receiver is indoors, the BS is a C2 macrocell."""

    name = "WINNER-C4"
    always_o2i = True


class WinnerD1(Winner2):
    """WINNER II D1, rural macrocell."""

    name, key = "WINNER-D1", "D1"
    h_bs_default = 32.0
    los_corr_dist = 40.0
    r_min_scatterer = 10.0
    los_pl = dict(A=21.5, B=44.2, C=20.0, A2=40.0, B2=10.5, C2=1.5, D2=-18.5, E2=-18.5,
                  sig1=4.0, sig2=6.0)

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        return np.exp(-np.asarray(d2d_out, dtype=float) / 1000)

    def _nlos(self, d2d, d3d, h_bs, h_ut, fc):
        return (25.1 * np.log10(d3d) + 55.4 - 0.13 * (h_bs - 25) * np.log10(d3d / 100)
                - 0.9 * (h_ut - 1.5) + 21.3 * np.log10(np.asarray(fc) / 5.0))


SCENARIOS_WINNER2 = {c.name: c for c in (WinnerA1, WinnerB1, WinnerB3, WinnerB4, WinnerC1,
                                         WinnerC2, WinnerC4, WinnerD1)}
