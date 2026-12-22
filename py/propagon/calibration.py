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

``run_full_calibration`` is the campaign with fast fading (Table 7.8-2): users attach by the
RSRP of BS port 0, and the metrics are coupling loss, wideband SIR, spreads (config 1) and
PRB singular values (config 2). ``full_reference`` has the median and the 10-90 % range over
the 15 to 19 companies of R1-165975 (``propagon/data/calibration_38901_full.json``).

The 2016 campaign ran with the indoor-office table of TR 38.900 V14.0.0, which TR 38.901
replaced before its first version; ``release=14`` selects it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .antenna import AntennaArray, array_gain_db
from .clusters import generate_clusters
from .layout import drop_in_hexagon, hex_sites, wraparound_offsets
from .metrics import angle_spread_25996, rms_delay_spread
from .scenarios.tr38901 import LSP_NAMES, car_loss, get_scenario, o2i_loss
from .simulation import psd_sqrt

DATA = Path(__file__).parent / "data" / "calibration_38901.json"
DATA_R19 = Path(__file__).parent / "data" / "calibration_38901_r19.json"
DATA_FULL = Path(__file__).parent / "data" / "calibration_38901_full.json"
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


def _drop(scenario, fc, n_ue, rng, release, scenario_object=None,
          shadowing="gain") -> SimpleNamespace:
    """Users, sites, large-scale parameters and losses of a calibration drop."""
    if shadowing not in ("gain", "loss", "independent"):
        raise ValueError("shadowing must be 'gain', 'loss' or 'independent'")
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
    # Table 7.5-6 Note 2: positive SF means more received power
    loss = pl + sf if shadowing == "loss" else pl - sf
    if shadowing == "independent":       # spreads that know nothing of the shadowing
        z = np.random.default_rng(rng.integers(2 ** 63)).standard_normal(z.shape)
        for k in range(3):
            xs[state == k] = z[state == k] @ sq[k].T
    rel = getattr(sc, "release", 19)
    o2i = np.where(indoor[:, None], o2i_loss(f, high_loss[:, None] & np.ones((1, n_site), bool),
                                             d_in, rng, release=rel, model=o2i_model), 0.0)
    loss = loss + o2i
    if in_car.any():  # one car-loss draw per UT (UT-specific, Sec. 7.4.3.2)
        loss = loss + np.where(in_car, car_loss(rng, size=n_ue), 0.0)[:, None]
    return SimpleNamespace(
        sc=sc, f=f, h_bs=h_bs, h_ut=h_ut, n_site=n_site, sector_az=sector_az, indoor=indoor,
        los=los, d2d=d2d, d3d=d3d, loss=loss, xs=xs,
        az_bs_ue=np.rad2deg(np.arctan2(-vec[..., 1], -vec[..., 0])),       # site -> UE azimuth
        zen_bs_ue=np.rad2deg(np.arctan2(d2d, -dz)),                        # zenith from BS
        mech={"SMa": 5.0, "SMa-1732": 2.0}.get(scenario, 0.0))             # 95 / 92 deg (Table 7.8-1A)


def _link_clusters(d, u, si, rng):
    """Clusters of the link between user ``u`` and site ``si``: ``(clusters, LOS angles, state)``."""
    st = "O2I" if d.indoor[u] else ("LOS" if d.los[u, si] else "NLOS")
    p = d.sc.link_params(st, d.f, float(d.d2d[u, si]), float(d.h_ut[u]), d.h_bs,
                         outdoor_los=bool(d.los[u, si]))
    x = d.xs[u, si]
    lsp = {}
    for i, nme in enumerate(LSP_NAMES[2:], start=2):
        v = 10 ** (p.mu[nme] + p.sigma[nme] * x[i])
        lsp[nme] = min(v, 104.0) if nme in ("ASD", "ASA") else (min(v, 52.0) if nme[0] == "Z" else v)
    lsp["K"] = p.mu["K"] + p.sigma["K"] * x[1] if st == "LOS" else -np.inf
    la = dict(aod=d.az_bs_ue[u, si], zod=d.zen_bs_ue[u, si],
              aoa=d.az_bs_ue[u, si] + 180.0, zoa=180.0 - d.zen_bs_ue[u, si])
    return generate_clusters(p, lsp, st == "LOS", la, st == "O2I", rng), la, st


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
    d = _drop(scenario, fc, n_ue, rng, release, scenario_object)
    # BS antenna gain towards the UE (LOS direction), per sector
    arr = _bs_array(scenario, fc)
    gains = np.stack([array_gain_db(arr, d.zen_bs_ue, d.az_bs_ue - a,
                                    orientation=(0.0, d.mech, 0.0)) for a in d.sector_az], -1)
    cl = (-d.loss)[..., None] + gains                                    # (U, S, 3)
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
        c, la, _ = _link_clusters(d, u, s_site[u], rng)
        k = c.k_factor
        pw = c.ray_powers().ravel() / (k + 1)
        tau = c.ray_delays.ravel()
        aod, aoa, zod, zoa = (a.ravel() for a in (c.aod, c.aoa, c.zod, c.zoa))
        if k > 0:
            pw = np.concatenate([[k / (k + 1)], pw])
            tau = np.concatenate([[0.0], tau])
            aod, aoa = np.r_[la["aod"], aod], np.r_[la["aoa"], aoa]
            zod, zoa = np.r_[la["zod"], zod], np.r_[la["zoa"], zoa]
        g = 10 ** (array_gain_db(arr_ss, zod, aod - d.sector_az[s_sec[u]],
                                 orientation=(0.0, d.mech, 0.0)) / 10)
        w = pw * (g if antenna_weighting else 1.0)
        out["ds"][u] = rms_delay_spread(tau, w) * 1e9
        # Table 7.8-2 metric 3: angle spreads "according to circular angle spread
        # definition of TR 25.996", which the 3GPP reference curves use
        out["asd"][u] = angle_spread_25996(aod, w)
        out["asa"][u] = angle_spread_25996(aoa, w)
        out["zsd"][u] = angle_spread_25996(zod, w)
        out["zsa"][u] = angle_spread_25996(zoa, w)
    los_frac = float(np.mean(d.los[np.arange(n_ue), s_site] & ~d.indoor))
    return CalibrationResult(scenario, fc, coupling, geometry, los_fraction=los_frac,
                             release=release, **out)


# --------------------------------------------------------------------------- #
# Full calibration (Table 7.8-2)
# --------------------------------------------------------------------------- #
def full_reference(scenario: str, fc_ghz: float, metric: str, config: int = 1) -> dict | None:
    """Curves of the 2016 full calibration: ``median``, ``low`` and ``high`` (10 and 90 % of the
    companies) at the 5..95 percentiles, and the number of ``companies``; ``None`` if absent."""
    ref = json.loads(DATA_FULL.read_text(encoding="utf-8"))
    r = ref.get(f"config{config}/{scenario}/{fc_ghz:g}/{metric}")
    return r and {k: v if k == "companies" else np.asarray(v) for k, v in r.items()}


@dataclass
class FullCalibrationResult:
    """Metrics of :func:`run_full_calibration`: ``metrics[name]`` holds one value per user, or
    one per user and PRB for ``sv_max``, ``sv_min`` and ``sv_ratio``."""

    scenario: str
    fc: float
    config: int
    release: int
    metrics: dict

    def percentiles(self, metric: str):
        return np.percentile(self.metrics[metric], PERCENTILES)

    def compare(self) -> dict:
        """Per metric: the median, the median of the companies and their 10-90 % range."""
        out = {}
        for m, v in self.metrics.items():
            r = full_reference(self.scenario, self.fc / 1e9, m, self.config)
            if r:
                out[m] = dict(median=float(np.median(v)), companies=float(r["median"][9]),
                              low=float(r["low"][9]), high=float(r["high"][9]))
        return out


def run_full_calibration(scenario: str = "UMa", fc: float = 6e9, config: int = 1,
                         n_ue: int = 500, seed: int = 0, release: int = 14,
                         n_sites_ff: int = 4, shadowing: str = "gain") -> FullCalibrationResult:
    """The 38.901 calibration with fast fading (Table 7.8-2) for ``"UMa"``, ``"UMi"`` or ``"InH"``.

    ``config=1``: 4 x 4 cross-polarised panel, all 16 elements of a polarisation on one port,
    electrical tilt 102 deg (110 deg indoors); metrics ``coupling_loss``, ``sir``, ``ds`` [ns],
    ``asd``, ``asa``, ``zsd``, ``zsa`` [deg]. ``config=2``: 2 x 2 vertical elements, four ports;
    metrics ``coupling_loss``, ``sir`` and the eigenvalues of H H^H on the PRBs in dB (``sv_max``,
    ``sv_min``, ``sv_ratio``). The user has a 0/90 deg isotropic pair, bearing uniform, 90 deg tilt.

    The strongest ``n_sites_ff`` sites get fast fading; the others interfere with the gain of
    their direct line. ``release=14`` uses the tables of the campaign (TR 38.900 V14.0.0).

    ``shadowing="gain"`` follows the specification (positive SF means more received power).
    Users attach to well-received sites, and shadowing is correlated with the delay spread, so
    this choice moves the spreads of the serving links: ``"loss"`` turns the sign, and
    ``"independent"`` draws the spreads without the correlation to the shadowing.
    """
    from .calibration_36873 import C0, _rays, _response, _unit
    if scenario not in ("UMa", "UMi", "InH") or config not in (1, 2):
        raise ValueError("scenario must be UMa, UMi or InH, and config 1 or 2")
    rng = np.random.default_rng(seed)
    d = _drop(scenario, fc, n_ue, rng, release, shadowing=shadowing)
    k0 = 2 * np.pi * fc / C0
    tilt = 110.0 if scenario == "InH" else 102.0
    if config == 1:
        bs = AntennaArray(4, 4, "X", "3gpp", v_spacing=0.5, h_spacing=0.5, fc=fc,
                          electrical_tilt=tilt)
        port0 = bs.port_weights()[:, ::2].sum(1) / 2          # columns of the first polarisation
    else:
        bs = AntennaArray(2, 2, "V", "3gpp", v_spacing=0.5, h_spacing=0.5, fc=fc)
        port0 = np.eye(4)[0]
    ue = AntennaArray(1, 1, "VH", "omni", fc=fc)
    n_prb, spacing = (100, 180e3) if fc < 10e9 else (66, 1.44e6)     # 20 and 100 MHz
    freqs = (np.arange(n_prb) - (n_prb - 1) / 2) * spacing

    def direct_gain(az, zen):
        t, p = _response(bs, _unit(zen, az), (0.0, 0.0, 0.0), k0)
        return (np.abs(t @ port0) ** 2 + np.abs(p @ port0) ** 2) / 2  # mean of the two UE antennas
    gain = np.stack([direct_gain(d.az_bs_ue - a, d.zen_bs_ue) for a in d.sector_az], -1)
    rsrp_all = 10 ** (-d.loss / 10)[..., None] * gain                 # (U, S, 3)

    names = ("coupling_loss", "sir") + (("ds", "asd", "asa", "zsd", "zsa") if config == 1 else
                                        ("sv_max", "sv_min", "sv_ratio"))
    out = {m: [] for m in names}
    for u in range(n_ue):
        ori = (rng.uniform(0.0, 360.0), 90.0, 0.0)
        rsrp, links = rsrp_all[u].copy(), {}
        for si in np.argsort(-rsrp.max(1))[:n_sites_ff]:
            c, la, _ = _link_clusters(d, u, si, rng)
            pw, tau, J, ang = links[si] = _rays(c, la, float(d.d3d[u, si]), k0)
            rx = np.stack(_response(ue, _unit(ang[3], ang[2]), ori, k0), -1)     # (R, 2, pol)
            for a in range(3):
                tx = np.stack([f @ port0 for f in _response(bs, _unit(ang[1], ang[0] - d.sector_az[a]),
                                                            (0.0, 0.0, 0.0), k0)], -1)
                # RSRP formula (TR 36.873 Sec. 8.1): rays add in power
                h = np.einsum("rup,rpq,rq->ru", rx, J, tx)
                rsrp[si, a] = 10 ** (-d.loss[u, si] / 10) * np.mean(pw @ np.abs(h) ** 2)
        si, a = np.unravel_index(np.argmax(rsrp), rsrp.shape)
        if si not in links:                 # (rare) a site without fast fading is the strongest
            continue
        s = rsrp[si, a]
        out["coupling_loss"].append(10 * np.log10(s))
        out["sir"].append(10 * np.log10(s / (rsrp.sum() - s)))
        pw, tau, J, ang = links[si]
        if config == 1:
            out["ds"].append(rms_delay_spread(tau, pw) * 1e9)
            for m, x in zip(("asd", "zsd", "asa", "zsa"), ang):
                out[m].append(angle_spread_25996(x, pw))
            continue
        bo = (d.sector_az[a], 0.0, 0.0)
        tx = np.stack(_response(bs, _unit(ang[1], ang[0]), bo, k0), -1)
        rx = np.stack(_response(ue, _unit(ang[3], ang[2]), ori, k0), -1)
        coef = np.einsum("rup,rpq,rsq->rus", rx, J, tx) * np.sqrt(pw)[:, None, None]
        H = np.einsum("fr,rus->fus", np.exp(-2j * np.pi * freqs[:, None] * tau[None]), coef)
        ev = np.maximum(np.linalg.eigvalsh(H @ np.conj(np.swapaxes(H, 1, 2))), 1e-30)
        out["sv_max"].extend(10 * np.log10(ev[:, -1]))
        out["sv_min"].extend(10 * np.log10(ev[:, 0]))
        out["sv_ratio"].extend(10 * np.log10(ev[:, -1] / ev[:, 0]))
    return FullCalibrationResult(scenario, fc, config, release,
                                 {k: np.asarray(v) for k, v in out.items()})
