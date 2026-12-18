"""TR 38.901 Sec. 7.8.1 calibration: coupling loss, geometry and spreads.

``run_calibration`` drops users in the 3GPP calibration layouts (19 sites x 3
sectors with wrap-around for UMa/UMi, 12 ceiling sites for InH), computes the
coupling loss from path loss, shadowing, O2I loss and the BS antenna gain in
the LOS direction, selects the serving sector, and generates the serving
link's clusters to obtain delay and angle spreads.

Reference curves (5 to 95 percentiles) are the averages reported by the
3GPP companies in the 38.901 calibration campaigns:

* ``release=18``: the original campaign (R1-165974/R1-165975/R1-1700990),
  bundled in ``propagon/data/calibration_38901.json``;
* ``release=19``: the Rel-19 7-24 GHz campaign (R1-2506406: UMa/UMi at 6 and
  7 GHz with the updated tables, SMa at 7 GHz), bundled in
  ``propagon/data/calibration_38901_r19.json`` (built by
  ``tools/extract_r19_calibration.py``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .antenna import AntennaArray, array_gain_db
from .clusters import generate_clusters
from .layout import drop_in_hexagon, hex_sites, wraparound_offsets
from .metrics import angle_spread_25996, rms_delay_spread
from .scenarios.tr38901 import LSP_NAMES, car_loss, get_scenario, o2i_loss
from .simulation import psd_sqrt

DATA = Path(__file__).parent / "data" / "calibration_38901.json"
DATA_R19 = Path(__file__).parent / "data" / "calibration_38901_r19.json"
PERCENTILES = np.arange(5, 100, 5)


@dataclass
class CalibrationResult:
    scenario: str
    fc: float
    coupling_loss: np.ndarray
    geometry: np.ndarray
    ds: np.ndarray  # ns
    asd: np.ndarray
    asa: np.ndarray
    zsd: np.ndarray
    zsa: np.ndarray
    los_fraction: float
    release: int = 19

    def percentiles(self, metric: str):
        return np.percentile(getattr(self, metric), PERCENTILES)


def reference(scenario: str, fc_ghz: float, metric: str, release: int = 18):
    """3GPP reference percentiles (5..95) or ``None`` if not available.

    ``release=19`` reads the Rel-19 campaign (cases ``UMa``/``UMi`` at 6 and
    7 GHz, ``SMa`` and ``SMa-1732`` at 7 GHz)."""
    ref = json.loads((DATA_R19 if release >= 19 else DATA).read_text(encoding="utf-8"))
    key = f"{scenario}/{fc_ghz:g}/{metric}"
    return None if key not in ref else np.asarray(ref[key])


def _bs_array(scenario_name, fc):
    tilt = {"InH": 110.0, "SMa": 90.0, "SMa-1732": 90.0}.get(scenario_name, 102.0)
    return AntennaArray(10, 1, "V", "3gpp", v_spacing=0.5, fc=fc, electrical_tilt=tilt)


def run_calibration(scenario: str = "UMa", fc: float = 6e9, n_ue: int = 2000,
                    seed: int = 0, antenna_weighting: bool = False,
                    release: int = 19, scenario_object=None) -> CalibrationResult:
    """Run one calibration case.

    ``scenario`` is ``"UMa"``, ``"UMi"``, ``"InH"``, ``"SMa"`` (ISD 1299 m) or
    ``"SMa-1732"`` (ISD 1732 m); ``release`` picks the 38.901 tables (18 for
    the original campaign, 19 for the Rel-19 one, Tables 7.8-1A/7.8-2A).

    With ``antenna_weighting`` the spreads are computed from ray powers
    weighted by the serving BS beam pattern; by default they are computed from
    the propagation channel alone, which is what the 3GPP reference curves
    correspond to.

    ``scenario_object`` runs the same layout with another scenario model, for
    example a :class:`~propagon.scenarios.generic.GenericScenario` built from
    parameter tables, to check it against the built-in one.
    """
    rng = np.random.default_rng(seed)
    sma = scenario.startswith("SMa")
    name = {"InH": "InH-Office-Open", "SMa-1732": "SMa"}.get(scenario, scenario)
    sc = get_scenario(name, None if sma else release) if scenario_object is None else \
        get_scenario(scenario_object)
    f = fc / 1e9
    o2i_model = None
    in_car = np.zeros(n_ue, bool)
    d_in_max = np.full(n_ue, 25.0)

    # ---------------- layout ----------------
    if scenario in ("UMa", "UMi") or sma:
        isd, h_bs, min_d = {"UMa": (500.0, 25.0, 35.0), "UMi": (200.0, 10.0, 10.0),
                            "SMa": (1299.0, 35.0, 35.0),
                            "SMa-1732": (1732.0, 35.0, 35.0)}[scenario]
        sites = hex_sites(2, isd)
        ue_xy = drop_in_hexagon(n_ue, isd, rng, min_d)
        offs = wraparound_offsets(isd)
        # nearest wrap-around image of every site for every UE
        img = sites[None, :, None, :] + offs[None, None]            # (1, S, 7, 2)
        dd = np.linalg.norm(img - ue_xy[:, None, None], axis=-1)      # (U, S, 7)
        best = np.argmin(dd, axis=2)
        site_xy = np.take_along_axis(img[0][None].repeat(n_ue, 0),
                                     best[..., None, None].repeat(2, -1), axis=2)[:, :, 0]
        indoor = rng.random(n_ue) < 0.8
        if sma:
            # Table 7.2-5 / 7.8-1A: 90 % of indoor UTs in residential buildings (up to
            # 2 floors), 10 % in commercial ones (up to 5 floors), uniform over floors;
            # outdoor UTs are in cars with non-metallic windows; low-loss A model.
            commercial = rng.random(n_ue) < 0.1
            fl = np.where(commercial, rng.integers(1, 6, n_ue), rng.integers(1, 3, n_ue))
            h_ut = np.where(indoor, 3 * (fl - 1) + 1.5, 1.5)
            d_in_max = np.where(commercial, 25.0, 10.0)
            in_car = ~indoor
            o2i_model = "low-A"
            high_loss = np.zeros(n_ue, bool)
        else:
            n_fl = rng.integers(4, 9, n_ue)
            fl = np.floor(rng.random(n_ue) * n_fl) + 1
            h_ut = np.where(indoor, 3 * (fl - 1) + 1.5, 1.5)
            high_loss = rng.random(n_ue) < 0.5
    else:
        h_bs = 3.0
        xs = np.arange(-50, 51, 20.0)
        sites = np.array([(x, y) for y in (-10.0, 10.0) for x in xs])
        ue_xy = np.stack([rng.uniform(-60, 60, n_ue), rng.uniform(-25, 25, n_ue)], 1)
        site_xy = np.repeat(sites[None], n_ue, 0)
        indoor = np.zeros(n_ue, bool)
        h_ut = np.ones(n_ue)
        high_loss = np.zeros(n_ue, bool)
    n_site = sites.shape[0]
    sector_az = np.array([30.0, 150.0, 270.0])

    vec = site_xy - ue_xy[:, None]                       # UE -> site (U, S, 2)
    d2d = np.maximum(np.linalg.norm(vec, axis=-1), 1e-3)
    dz = h_bs - h_ut[:, None]
    d3d = np.sqrt(d2d ** 2 + dz ** 2)
    d_in = np.where(indoor, np.minimum(rng.uniform(0, 1, n_ue), rng.uniform(0, 1, n_ue)) * d_in_max,
                    0.0)
    d_in = d_in[:, None] * np.ones((1, n_site))
    p_los = sc.los_probability(np.maximum(d2d - d_in, 0), h_ut[:, None], h_bs)
    los = rng.random(d2d.shape) < p_los

    u_env = rng.random((2,) + d2d.shape)
    pl, sf_sig = sc.pathloss(d2d, d3d, h_bs, h_ut[:, None], f, los, u_env=u_env)
    # Correlated LSP vector per link (SF, K, DS, ASD, ASA, ZSD, ZSA). The same draw sets the
    # shadowing used for cell selection and the serving link's spreads, so the SF-LSP
    # correlations bias the serving links as they do in a real network.
    state = np.where(indoor[:, None], 2, np.where(los, 0, 1))   # 0 LOS, 1 NLOS, 2 O2I
    names = ("LOS", "NLOS", "O2I") if not sc.indoor else ("LOS", "NLOS", "NLOS")
    sq = [psd_sqrt(sc.params(nm, f, 100.0, 1.5, h_bs).corr) for nm in names]
    z = rng.standard_normal(d2d.shape + (len(LSP_NAMES),))
    xs = np.zeros_like(z)
    for k in range(3):
        m = state == k
        xs[m] = z[m] @ sq[k].T
    sf = sf_sig * xs[..., 0]
    loss = pl - sf  # SF is a power gain in 38.901 (its LSP correlations assume that)
    rel = getattr(sc, "release", 19)
    o2i = np.where(indoor[:, None], o2i_loss(f, high_loss[:, None] & np.ones((1, n_site), bool),
                                             d_in, rng, release=rel, model=o2i_model), 0.0)
    loss = loss + o2i
    if in_car.any():  # one car-loss draw per UT (UT-specific, Sec. 7.4.3.2)
        loss = loss + np.where(in_car, car_loss(rng, size=n_ue), 0.0)[:, None]

    # BS antenna gain towards the UE (LOS direction), per sector
    arr = _bs_array(scenario, fc)
    az_bs_ue = np.rad2deg(np.arctan2(-vec[..., 1], -vec[..., 0]))     # site -> UE azimuth
    zen_bs_ue = np.rad2deg(np.arctan2(d2d, -dz))                       # zenith from BS
    mech = {"SMa": 5.0, "SMa-1732": 2.0}.get(scenario, 0.0)           # 95 / 92 deg (Table 7.8-1A)
    gains = np.stack([array_gain_db(arr, zen_bs_ue, az_bs_ue - a, orientation=(0.0, mech, 0.0))
                      for a in sector_az], -1)
    cl = (-loss)[..., None] + gains                                    # (U, S, 3)
    cl = cl.reshape(n_ue, -1)
    serving = np.argmax(cl, axis=1)
    cl_lin = 10 ** (cl / 10)
    serv_lin = cl_lin[np.arange(n_ue), serving]
    geometry = 10 * np.log10(serv_lin / (cl_lin.sum(1) - serv_lin))
    coupling = cl[np.arange(n_ue), serving]

    # ---------------- small-scale: spreads of the serving link ----------------
    s_site, s_sec = serving // 3, serving % 3
    # full-calibration config 1: 4 vertically combined elements per port
    arr_ss = AntennaArray(4, 1, "V", "3gpp", v_spacing=0.5, fc=fc,
                          electrical_tilt=arr.electrical_tilt)
    out = {k: np.zeros(n_ue) for k in ("ds", "asd", "asa", "zsd", "zsa")}
    for u in range(n_ue):
        si = s_site[u]
        st = "O2I" if indoor[u] else ("LOS" if los[u, si] else "NLOS")
        p = sc.params(st, f, float(d2d[u, si]), float(h_ut[u]), h_bs)
        x = xs[u, si]
        lsp = {}
        for i, nme in enumerate(LSP_NAMES[2:], start=2):
            v = 10 ** (p.mu[nme] + p.sigma[nme] * x[i])
            lsp[nme] = min(v, 104.0) if nme in ("ASD", "ASA") else (min(v, 52.0) if nme[0] == "Z" else v)
        lsp["K"] = p.mu["K"] + p.sigma["K"] * x[1] if st == "LOS" else -np.inf
        la = dict(aod=az_bs_ue[u, si], zod=zen_bs_ue[u, si],
                  aoa=az_bs_ue[u, si] + 180.0, zoa=180.0 - zen_bs_ue[u, si])
        c = generate_clusters(p, lsp, st == "LOS", la, st == "O2I", rng)
        k = c.k_factor
        pw = c.ray_powers().ravel() / (k + 1)
        tau = c.ray_delays.ravel()
        aod, aoa, zod, zoa = (a.ravel() for a in (c.aod, c.aoa, c.zod, c.zoa))
        if k > 0:
            pw = np.concatenate([[k / (k + 1)], pw])
            tau = np.concatenate([[0.0], tau])
            aod, aoa = np.r_[la["aod"], aod], np.r_[la["aoa"], aoa]
            zod, zoa = np.r_[la["zod"], zod], np.r_[la["zoa"], zoa]
        g = 10 ** (array_gain_db(arr_ss, zod, aod - sector_az[s_sec[u]],
                                 orientation=(0.0, mech, 0.0)) / 10)
        w = pw * (g if antenna_weighting else 1.0)
        out["ds"][u] = rms_delay_spread(tau, w) * 1e9
        # Table 7.8-2 metric 3: angle spreads "according to circular angle spread
        # definition of TR 25.996", which the 3GPP reference curves use
        out["asd"][u] = angle_spread_25996(aod, w)
        out["asa"][u] = angle_spread_25996(aoa, w)
        out["zsd"][u] = angle_spread_25996(zod, w)
        out["zsa"][u] = angle_spread_25996(zoa, w)
    los_frac = float(np.mean(los[np.arange(n_ue), s_site] & ~indoor))
    return CalibrationResult(scenario, fc, coupling, geometry, los_fraction=los_frac,
                             release=release, **out)
