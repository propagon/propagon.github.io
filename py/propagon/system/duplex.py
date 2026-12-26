"""Duplex evolution: deployments, node-to-node links and the 3GPP calibration
of subband full duplex (SBFD) and dynamic TDD (System 2.0, module 3).

In legacy TDD every cell of a network transmits in the same slots and
receives in the same slots, so base stations only interfere with users and
users only with base stations. Subband non-overlapping full duplex (SBFD,
3GPP Rel-18/19) lets a base station receive an uplink subband in the middle of
the carrier while it transmits in the two downlink subbands around it, and
dynamic TDD lets neighbouring cells pick different slot directions. Both add
cross-link interference (CLI): base station to base station (the downlink of
one cell leaks into the uplink of another, through the carrier's adjacent
subbands, the other sectors of the site and the cell's own transmitter) and
user to user. The 3GPP study is TR 38.858 V18.2.0 (Study on evolution of NR
duplex operation); its evaluation methodology is Annex A and its calibration
Annex C, with the results of 23 companies in R1-2304212.

This module builds the TR 38.858 deployments and the large-scale links that
CLI needs, and compares them with the companies:

* :func:`cluster_drop`: the UE clustering distribution of Table A.1.2-1 NOTE 1
  (X clusters of radius R' per macro cell, fully inside the cell, at least
  D_macro-to-cluster from the site and D_inter-cluster apart; 80 % of the
  users indoor in the clusters, one building per cluster, the rest in cars in
  the rest of the cell).
* :func:`gnb_gnb_links`: every pair of cells of different sites, TR 38.858
  Table A.3-2 (UMa with h_UT = 25 m, LOS probability 0.75 up to one ISD,
  the h_UT range of C(d_2D, h_UT) extended to 25 m; InH TRP to TRP with
  h_UT = 3 m); both ends' port patterns in the LOS direction.
* :func:`ue_ue_links`: every pair of users within a distance, Table A.3-3
  (UMi street canyon with h_BS = 1.5 m extended down to 1 m, LOS by NOTE 4,
  penetration by TR 38.802 Table A.2.1-12 with the NOTE 1-3 changes:
  users of one cluster share a building, d_2D-in ~ U(0, min(25 m, d_2D / 2)),
  80 % low-loss and 20 % high-loss buildings per user, car loss N(9, 5^2)).
* :func:`calibrate_38858`: the three calibration metrics of Annex C, Table
  C.1-1, with only large-scale fading (formula (A-16)): the coupling loss of
  every user to its serving cell (port-0 RSRP attachment), of every pair of
  gNBs of different sites and of every pair of users within 50 m, with the
  CDFs of the companies (:func:`reference_38858`, bundled in
  ``data/duplex_38858.json`` by ``tools/extract_38858_calibration.py``).

Coupling loss (A-16) averages |alpha'_{0,u,p}|^2 over the transmit ports p
and the receive ports u, with the polarization matrix diag(1, -1) of a LOS
ray: with +/-45 degree base station ports and 0/90 degree user ports the
average is half the port power gain (-3.01 dB) for all three link types.
Coupling losses are reported as gains (negative dB), as in the 3GPP sheets.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..antenna import AntennaArray, _as_rotation, array_gain_db
from ..scenarios.tr38901 import car_loss, get_scenario, o2i_loss
from .budget import link_budget
from .imt2020 import bs_array_imt2020
from .network import SQ3, Cell, DropRule, Network, UEs, require_one_carrier

__all__ = ["CAL_CASES", "cluster_drop", "uniform_drop", "network_38858", "gnb_gnb_links", "ue_ue_links",
           "GnbLinks", "UeLinks", "DuplexCalibration", "calibrate_38858", "reference_38858", "POL_AVG_DB",
           "drop_38858", "reference_sbfd", "sbfd_range", "SBFD_METRICS"]

DATA = Path(__file__).resolve().parent.parent / "data" / "duplex_38858.json"

#: port average of |alpha'|^2 for +/-45 degree (BS) or 0/90 degree (UE) ports, LOS polarization matrix
POL_AVG_DB = 10 * math.log10(0.5)

_PI = math.pi

#: TR 38.858 Table C.2-1 (FR1 calibration assumptions). ``bs``: (M, N, P),
#: ``txru``: (M_p, N_p), ``tilt``: electronic tilt (LCS zenith, degrees),
#: ``downtilt``: mechanical (90 = boresight to the floor for the ceiling TRPs),
#: ``bearing``: azimuth of the ceiling TRPs (degrees). The report leaves the
#: bearing open; with the boresight down it decides where the pole of the
#: separable pattern (M.2412 Table 10) lies in the horizontal plane. 90 puts
#: it across the hall, which matches 17 of the 18 companies' TRP-to-TRP
#: coupling within 1.1 dB; 0 (the pole along the rows of TRPs) puts the
#: lowest decile 8-10 dB lower, as only one company (IDCC) has it.
CAL_CASES = {
    "UMa-FR1": dict(env="UMa", name="UMa-FR1", fc=4e9, bandwidth=100e6, power_dbm=53.0, isd=500.0, h_bs=25.0,
                    bs=(8, 8, 2), spacing=(0.5, 0.8), txru=(2, 8), tilt=102.0, beams=None, element="sector",
                    downtilt=0.0, bs_nf=5.0, ue_nf=9.0, ue_power_dbm=23.0, p0_dbm=-80.0, alpha=0.8,
                    scenario="UMa", gnb_scenario="UMa", gnb_h_rx=25.0, gnb_los_isd=0.75,
                    ue_scenario="UMi", ue_h=1.5,
                    ues=dict(kind="cluster", per_cell=20, clusters=2, radius=25.0, d_macro=60.0,
                             d_inter=50.0, share=0.8, min_bs=35.0, min_ue=1.0, high_loss=0.2)),
    "InH-FR1": dict(env="InH", name="InH-FR1", fc=4e9, bandwidth=100e6, power_dbm=24.0, h_bs=3.0,
                    bs=(4, 4, 2), spacing=(0.5, 0.5), txru=(4, 4), tilt=90.0, beams=None, element="ceiling",
                    downtilt=90.0, bearing=90.0, bs_nf=5.0, ue_nf=9.0, ue_power_dbm=23.0, p0_dbm=-60.0, alpha=0.6,
                    scenario="InH-Office-Open", gnb_scenario="InH-Office-Open", gnb_h_rx=3.0,
                    gnb_los_isd=None, ue_scenario="InH-Office-Open", ue_h=1.5,
                    ues=dict(kind="uniform", per_cell=10, min_bs=0.0, min_ue=1.0)),
}

PERCENTILES = np.arange(0, 101)
#: percentiles compared in errors() and within_spread() (5 %, 10 %, ..., 95 %)
COMPARED = tuple(range(5, 100, 5))
METRICS = ("gnb_ue", "inter_gnb", "inter_ue")
_REF = None


def _load():
    global _REF
    if _REF is None:
        with open(DATA, encoding="utf-8") as f:
            _REF = json.load(f)
    return _REF


def reference_38858(case: str = "UMa-FR1", metric: str = "gnb_ue", fading: str = "L") -> dict:
    """Company statistics of the R1-2304212 calibration for ``case``
    (``"UMa-FR1"``, ``"InH-FR1"``, ``"DenseUrban-FR2"``, ``"InH-FR2"``),
    ``metric`` (``"gnb_ue"``, ``"inter_gnb"``, ``"inter_ue"``) and ``fading``
    (``"L"``: large-scale only, the calibration baseline; ``"L+S"``): arrays
    over the percentiles 0..100 of the company ``mean``, ``median``, ``min``,
    ``max``, ``std``, the count ``n`` and the ``companies``. Coupling loss as a
    gain (negative dB)."""
    cases = _load()["cases"]
    if case not in cases:
        raise ValueError(f"unknown case {case!r}; choose from {sorted(cases)}")
    d = cases[case][fading][metric]
    if "dropped" in d:
        raise ValueError(f"{case} {fading} {metric}: {d['dropped']}")
    out = {k: (np.asarray(v, float) if k in ("mean", "median", "min", "max", "std") else v)
           for k, v in d.items()}
    out["n"] = np.asarray(d["n"], int)
    return out


SBFD_DATA = DATA.with_name("duplex_38858_sbfd.json")
#: metrics of the SBFD results: Average-UPT (Mbit/s) and packet latency (ms) per direction
SBFD_METRICS = ("dl_upt", "ul_upt", "dl_latency", "ul_latency")
_SBFD = None


def _load_sbfd():
    global _SBFD
    if _SBFD is None:
        with open(SBFD_DATA, encoding="utf-8") as f:
            _SBFD = json.load(f)
    return _SBFD


def reference_sbfd(case: str = "UMa-FR1", alt=None, load=None, packet=None, traffic=None,
                   scheme=None) -> list:
    """Every company's semi-static SBFD result of TR 38.858 V18.2.0 Annex B.2
    (SBFD deployment case 1, the workbook attached to the report) for
    ``case`` (``"UMa-FR1"`` or ``"InH-FR1"``), filtered by the comparison
    alternative ``alt`` (1-4, Table A.7-1), ``load`` (``"low"``, ``"medium"``,
    ``"high"``), ``packet`` (FTP packet option: 1 = 4 / 1 Kbytes, 2 = 0.5 /
    0.125 Mbytes, DL / UL), ``traffic`` (1: each UE has one direction, 2:
    both) and ``scheme`` (start of the transmission scheme, e.g.
    ``"SU-MIMO"``); None keeps all. Each result is a dict with ``company``,
    ``alt``, ``load``, ``packet``, ``traffic``, ``assumptions`` (text of the
    main options), ``ratios`` and ``ru`` (Type-2 resource utilization) of
    ``tdd_dl``, ``tdd_ul``, ``sbfd_dl``, ``sbfd_ul``, and ``gain`` (SBFD over
    legacy TDD, fraction; latency gains are negative when SBFD is faster),
    ``tdd`` and ``sbfd`` (Mbit/s, ms), each ``{metric: {stat: value}}`` over
    :data:`SBFD_METRICS` and the stats mean, p5, p50, p95."""
    d = _load_sbfd()
    if case not in d["sheets"]:
        raise ValueError(f"unknown case {case!r}; choose from {sorted(d['sheets'])}")
    sh = d["sheets"][case]
    lay = d["layout"]
    stats = lay["stats"]
    out = []
    for row in sh["results"]:
        ci, a, ld, pk, tr, ai, ratios, ru, gain, tdd = row
        asm = sh["assumptions"][ai]
        if ((alt is not None and a != alt) or (load is not None and ld != load)
                or (packet is not None and pk != packet) or (traffic is not None and tr != traffic)
                or (scheme is not None and not asm.get("scheme", "").startswith(scheme))):
            continue
        g = {m: dict(zip(stats, v)) for m, v in zip(lay["metrics"], gain)}
        t = {m: dict(zip(stats, v)) for m, v in zip(lay["metrics"], tdd)}
        sb = {m: {k: (None if t[m][k] is None or g[m][k] is None else t[m][k] * (1 + g[m][k]))
                  for k in stats} for m in lay["metrics"]}
        out.append(dict(company=sh["companies"][ci], alt=a, load=ld, packet=pk, traffic=tr,
                        assumptions=dict(asm), ratios=dict(zip(lay["ratios"], ratios)),
                        ru=dict(zip(lay["ru_type2"], ru)), gain=g, tdd=t, sbfd=sb))
    return out


def sbfd_range(case: str = "UMa-FR1", metric: str = "ul_upt", stat: str = "mean", value: str = "gain",
               **filters) -> dict:
    """Spread of the companies' ``value`` (``"gain"``, ``"tdd"`` or ``"sbfd"``)
    of ``metric`` / ``stat`` over the results that :func:`reference_sbfd`
    selects with ``filters``: ``min``, ``median``, ``max``, ``n`` (results),
    ``companies`` and the sorted ``values``."""
    vals, comps = [], set()
    for r in reference_sbfd(case, **filters):
        v = r[value][metric][stat]
        if v is not None:
            vals.append(v)
            comps.add(r["company"])
    if not vals:
        return dict(min=None, median=None, max=None, n=0, companies=[], values=[])
    v = np.sort(np.asarray(vals, float))
    return dict(min=float(v[0]), median=float(np.median(v)), max=float(v[-1]), n=len(v),
                companies=sorted(comps), values=v.tolist())


def _case(case):
    return CAL_CASES[case] if isinstance(case, str) else case


# --------------------------------------------------------------------------- #
# Deployment
# --------------------------------------------------------------------------- #

def _port0_array(c):
    arr, _, _ = bs_array_imt2020(dict(c, name=c.get("name", "38858")))
    arr.coupling = arr.coupling[:, :1]
    return arr


def network_38858(case="UMa-FR1") -> Network:
    """The layout of ``case`` (TR 38.858 Table A.1.1-1, Table C.2-1): 7 sites x
    3 sectors with wrap-around (Urban Macro) or 12 ceiling TRPs on a 120 m x
    50 m floor (Indoor office); every cell carries the port-0 pattern of its
    array (the large-scale link budget and the coupling losses use it)."""
    c = _case(case)
    ant = _port0_array(c)
    if c["env"] == "InH":
        rule = DropRule(indoor=0.0, in_car=0.0, high_loss=0.0, floors=(1, 1), h_ut=c["ue_h"],
                        min_distance=c["ues"]["min_bs"], speed_kmh=(3.0, 3.0, 3.0))
        net = Network.indoor(sectors=1, fc=c["fc"], bandwidth=c["bandwidth"], power_dbm=c["power_dbm"],
                             antenna=ant, scenario=c["scenario"], ue_rule=rule, h_bs=c["h_bs"])
        for cell in net.cells:
            cell.downtilt = c["downtilt"]
            cell.azimuth = float(c.get("bearing", 0.0))
            cell.noise_figure_db = c["bs_nf"]
    else:
        rule = DropRule(indoor=0.8, in_car=1.0, high_loss=c["ues"].get("high_loss", 0.2), floors=(1, 1),
                        h_ut=c["ue_h"], min_distance=c["ues"]["min_bs"], speed_kmh=(3.0, 3.0, 30.0))
        net = Network.hexagonal(c["isd"], n_rings=1, sectors=3, h_bs=c["h_bs"], scenario=c["scenario"],
                                fc=c["fc"], bandwidth=c["bandwidth"], power_dbm=c["power_dbm"], antenna=ant,
                                downtilt=c["downtilt"], wrap_around=True, ue_rule=rule,
                                bs_noise_figure_db=c["bs_nf"], rotation=c.get("rotation", 30.0))
    net.ue_noise_figure_db = c["ue_nf"]
    net.ue_antenna_gain_db = 0.0
    net.ues_per_cell = int(c["ues"]["per_cell"])
    net.name = f"TR 38.858 {c.get('name', '')}".strip()
    net.info["source"] = "3GPP TR 38.858 V18.2.0 Table A.1.1-1, Table C.2-1"
    net.info["case"] = dict(c)
    return net


def _inside(p, poly, margin=0.0):
    """Points p (n, 2) inside the convex counter-clockwise polygon ``poly``
    (m, 2), at least ``margin`` from every edge."""
    p = np.atleast_2d(p)
    a, b = poly, np.roll(poly, -1, axis=0)
    e = b - a
    n = np.c_[-e[:, 1], e[:, 0]] / np.linalg.norm(e, axis=1)[:, None]     # inward normals (CCW)
    dist = np.einsum("pmk,mk->pm", p[:, None, :] - a[None], n)
    return np.all(dist >= margin, axis=1)


def _sample_polygon(poly, rng):
    lo, hi = poly.min(0), poly.max(0)
    while True:
        p = lo + rng.random(2) * (hi - lo)
        if _inside(p, poly)[0]:
            return p


def _wrap_xy(net, xy_a, xy_b):
    """(n, m) 2-D distances and (n, m, 2) vectors from ``xy_a`` to the
    closest wrap-around image of every ``xy_b``."""
    xy_a, xy_b = np.atleast_2d(xy_a), np.atleast_2d(xy_b)
    w = net.wrap if net.wrap is not None else np.zeros((1, 2))
    v = xy_b[None, :, None, :] + w[None, None] - xy_a[:, None, None, :]      # (n, m, K, 2)
    d = np.linalg.norm(v, axis=-1)
    k = np.argmin(d, axis=2)
    vv = np.take_along_axis(v, k[..., None, None], 2)[:, :, 0]
    return np.take_along_axis(d, k[..., None], 2)[..., 0], vv


def cluster_drop(net: Network, per_cell: int = 20, clusters: int = 2, radius: float = 25.0,
                 d_macro: float = 60.0, d_inter: float = 50.0, share: float = 0.8, min_bs: float = 35.0,
                 min_ue: float = 1.0, high_loss: float = 0.2, rng=None, seed: int | None = 0,
                 cells=None) -> UEs:
    """UE clustering distribution of TR 38.858 Table A.1.2-1 NOTE 1 in every
    3-sector macro cell (``cells``: indices, default all): ``clusters``
    cluster centres uniform in the cell's geographical area (the third of
    the site hexagon it looks into), each disc of ``radius`` entirely inside
    the area, centres at least ``d_macro`` from the site and ``d_inter``
    apart; ``share`` of the ``per_cell`` users uniform in the discs (equal
    numbers per cluster, indoor, 3 km/h, one building per cluster), the
    others uniform in the rest of the area at least ``min_bs`` from every
    site (outdoor in cars, 30 km/h); every pair of users at least ``min_ue``
    apart; all at 1.5 m. ``UEs.cluster`` is the cluster (building) index,
    -1 outside the clusters; ``high_loss`` of the indoor users are behind
    high-loss walls (one draw per user)."""
    rng = rng or np.random.default_rng(seed)
    if net.area[0] != "hex":
        raise ValueError("UE clustering needs a hexagonal macro layout")
    cells = range(net.n_cells) if cells is None else cells
    n_in = int(round(share * per_cell))
    per_cl = [n_in // clusters + (1 if k < n_in % clusters else 0) for k in range(clusters)]
    sites_xy = np.array([c.position[:2] for c in net.cells])
    xy_all, cl_all, cell_of = [], [], []
    placed = np.empty((0, 2))

    def far_enough(p):
        if min_ue <= 0 or not len(placed):
            return True
        return _wrap_xy(net, p, placed)[0].min() >= min_ue

    for ci in cells:
        cell = net.cells[ci]
        poly = net.cell_polygon(ci)
        o = np.asarray(cell.position[:2], float)
        centres = []
        for _ in range(100000):
            if len(centres) == clusters:
                break
            p = _sample_polygon(poly, rng)
            if not _inside(p, poly, radius)[0]:
                continue
            if np.hypot(*(p - o)) < d_macro:
                continue
            if any(np.hypot(*(p - q)) < d_inter for q in centres):
                continue
            centres.append(p)
        if len(centres) < clusters:
            raise RuntimeError(f"cell {ci}: could not place {clusters} clusters")
        for k, ctr in enumerate(centres):
            cid = ci * clusters + k
            got = 0
            while got < per_cl[k]:
                r = radius * math.sqrt(rng.random())
                a = rng.uniform(0, 2 * _PI)
                p = ctr + r * np.array([math.cos(a), math.sin(a)])
                if not far_enough(p[None]):
                    continue
                xy_all.append(p)
                cl_all.append(cid)
                cell_of.append(ci)
                placed = np.vstack([placed, p])
                got += 1
        got = 0
        while got < per_cell - n_in:
            p = _sample_polygon(poly, rng)
            if any(np.hypot(*(p - q)) < radius for q in centres):
                continue
            if _wrap_xy(net, p, sites_xy)[0].min() < min_bs:
                continue
            if not far_enough(p[None]):
                continue
            xy_all.append(p)
            cl_all.append(-1)
            cell_of.append(ci)
            placed = np.vstack([placed, p])
            got += 1
    xy = np.array(xy_all)
    cl = np.array(cl_all, int)
    n = len(xy)
    indoor = cl >= 0
    in_car = ~indoor
    high = indoor & (rng.random(n) < high_loss)
    d_in = np.where(indoor, np.minimum(rng.random(n), rng.random(n)) * 25.0, 0.0)
    h = np.full(n, float(net.ue_rule.h_ut))
    ues = UEs(np.c_[xy, h], indoor, in_car, high, d_in, np.ones(n, int), net.ue_noise_figure_db,
              net.ue_antenna_gain_db, np.where(indoor, 3.0, 30.0), None, cl)
    ues.dropped_in = np.array(cell_of, int)
    return ues


def uniform_drop(net: Network, per_cell: int = 10, min_ue: float = 1.0, rng=None, seed: int | None = 0) -> UEs:
    """Users uniform over the area (``net.ue_rule``), every pair at least
    ``min_ue`` apart (redrawn until they are); used for the Indoor office."""
    rng = rng or np.random.default_rng(seed)
    ues = net.drop_ues(per_cell, rng=rng)
    xy = ues.position[:, :2].copy()
    for _ in range(1000):
        d, _ = _wrap_xy(net, xy, xy)
        np.fill_diagonal(d, np.inf)
        bad = np.flatnonzero((d < min_ue).any(1))
        if not len(bad):
            break
        new = net.drop_ues(n=1, rng=rng).position[0, :2]
        xy[bad[0]] = new
    ues.position[:, :2] = xy
    ues.cluster = np.zeros(len(ues), int) if net.area[0] == "rect" else np.full(len(ues), -1)
    return ues


def drop_38858(net: Network, case="UMa-FR1", rng=None, seed: int | None = 0, per_cell=None) -> UEs:
    """The user distribution of ``case`` (clustering or uniform)."""
    c = _case(case)
    u = dict(c["ues"])
    kind = u.pop("kind")
    if per_cell is not None:
        u["per_cell"] = int(per_cell)
    if kind == "cluster":
        return cluster_drop(net, rng=rng, seed=seed, **u)
    return uniform_drop(net, per_cell=u["per_cell"], min_ue=u["min_ue"], rng=rng, seed=seed)


# --------------------------------------------------------------------------- #
# Node-to-node links (large scale)
# --------------------------------------------------------------------------- #

@dataclass
class GnbLinks:
    """Coupling of every ordered pair of cells (``cl_db`` (C, C), a gain in
    dB, NaN for cells of the same site): path loss, LOS state and shadow
    fading per site pair (reciprocal), plus both port gains in the LOS
    direction and the polarization average. ``d2d`` (C, C) with wrap-around."""
    cl_db: np.ndarray
    pl_db: np.ndarray
    los: np.ndarray
    sf_db: np.ndarray
    d2d: np.ndarray
    gain_tx_db: np.ndarray
    gain_rx_db: np.ndarray
    co_site: np.ndarray

    def pairs(self) -> np.ndarray:
        """Coupling (dB) of every ordered pair of cells of different sites."""
        return self.cl_db[~self.co_site & ~np.eye(len(self.cl_db), dtype=bool)]


def _cell_gain_db(net, ci, d_vec):
    """Port gain of cell ``ci`` towards the GCS direction vectors (n, 3).

    A direction along the z axis of the cell's local coordinate system (a
    pole: for the ceiling TRPs of the Indoor office, every direction along
    the row of TRPs) has no defined local azimuth, and the separable patterns
    of Report ITU-R M.2412 (Tables 9, 10) take values between -12 and -25 dB
    there depending on the azimuth assumed; Propagon takes phi' = 0 (the
    limit along the boresight plane), so both ends of a link see the same
    gain."""
    cell = net.cells[ci]
    ant = cell.antenna if cell.antenna is not None else AntennaArray(1, 1, "V", "omni", fc=cell.fc)
    if not ant.fc:
        ant = ant.with_fc(cell.fc)
    d = np.array(np.atleast_2d(d_vec), float)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    R = _as_rotation((cell.azimuth, cell.downtilt, 0.0))
    loc = d @ R                                                               # LCS components
    pole = np.hypot(loc[:, 0], loc[:, 1]) < 1e-6
    if pole.any():
        loc[pole, 0] += 1e-4
        loc[pole] /= np.linalg.norm(loc[pole], axis=1, keepdims=True)
        d[pole] = loc[pole] @ R.T
    zen = np.rad2deg(np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2]))
    az = np.rad2deg(np.arctan2(d[:, 1], d[:, 0]))
    return array_gain_db(ant, zen, az, orientation=(cell.azimuth, cell.downtilt, 0.0))


def gnb_gnb_links(net: Network, rng=None, seed: int | None = 0, scenario: str = "UMa", h_rx: float | None = None,
                  p_los_isd: float | None = 0.75, release: int = 18, shadowing: bool = True) -> GnbLinks:
    """Large-scale coupling between the cells of different sites (TR 38.858
    Table A.3-2 and NOTE 2 / NOTE 3). One draw of the LOS state, the
    effective environment height and the shadow fading per site pair (the
    same for the pair's sectors and both directions); the receiving gNB is
    the "UE" of the path-loss model at height ``h_rx`` (default its own
    height). ``p_los_isd``: LOS probability for sites up to one ISD apart
    (Urban Macro: 0.75; None: the scenario's formula everywhere)."""
    require_one_carrier(net, "gnb_gnb_links")
    rng = rng or np.random.default_rng(seed)
    sc = get_scenario(scenario, release if scenario in ("UMa", "UMi") else None)
    C = net.n_cells
    site = net.site_of_cell
    sites = np.unique(site)
    S = len(sites)
    first = np.array([np.flatnonzero(site == s)[0] for s in sites])
    pos = net.positions
    d2_site, v_site = _wrap_xy(net, pos[first, :2], pos[first, :2])          # (S, S), (S, S, 2)
    isd = float(net.area[2]) if net.area[0] == "hex" else None
    h_tx = pos[first, 2]
    iu = np.triu_indices(S, 1)
    d2 = np.maximum(d2_site[iu], 1e-3)
    hb, hr = h_tx[iu[0]], (h_tx[iu[1]] if h_rx is None else np.full(len(d2), float(h_rx)))
    d3 = np.sqrt(d2 ** 2 + (hb - hr) ** 2)
    p_los = sc.los_probability(d2, hr, hb)
    if p_los_isd is not None and isd is not None:
        p_los = np.where(d2 <= isd + 1e-6, p_los_isd, p_los)
    los = rng.random(len(d2)) < p_los
    u_env = rng.random((2, len(d2)))
    f = net.cells[0].fc / 1e9
    pl, sig = sc.pathloss(d2, d3, hb, hr, f, los, u_env=u_env)
    sf = np.asarray(sig) * rng.standard_normal(len(d2)) if shadowing else np.zeros(len(d2))

    def sym(x, fill):
        M = np.full((S, S), fill, dtype=np.asarray(x).dtype)
        M[iu] = x
        M[(iu[1], iu[0])] = x
        return M

    PLs, Ls, SFs = sym(pl, np.nan), sym(los, False), sym(sf, np.nan)
    si = np.searchsorted(sites, site)
    PL, LOS, SF = PLs[si][:, si], Ls[si][:, si], SFs[si][:, si]
    D2 = d2_site[si][:, si]
    co = site[:, None] == site[None, :]
    g_tx = np.full((C, C), np.nan)
    g_rx = np.full((C, C), np.nan)
    for a in range(C):
        b = np.flatnonzero(~co[a])
        v = v_site[si[a], si[b]]                                              # a -> image of b
        dz = pos[b, 2] - pos[a, 2] if h_rx is None else np.full(len(b), float(h_rx) - pos[a, 2])
        g_tx[a, b] = _cell_gain_db(net, a, np.c_[v, dz])
        # the receiver sees the transmitter in the opposite direction
        g_rx[a, b] = [_cell_gain_db(net, int(bb), np.r_[-vv, -dzz])[0] for bb, vv, dzz in zip(b, v, dz)]
    cl = -PL + SF + g_tx + g_rx + POL_AVG_DB
    cl[co] = np.nan
    return GnbLinks(cl, PL, LOS, SF, D2, g_tx, g_rx, co)


@dataclass
class UeLinks:
    """Coupling of pairs of users (``i`` < ``j``) within ``max_d2d``:
    ``cl_db`` (gain, dB), ``pl_db``, ``los``, ``sf_db``, ``pen_db``
    (penetration), ``d2d``, ``same_building``."""
    i: np.ndarray
    j: np.ndarray
    d2d: np.ndarray
    cl_db: np.ndarray
    pl_db: np.ndarray
    los: np.ndarray
    sf_db: np.ndarray
    pen_db: np.ndarray
    same_building: np.ndarray
    max_d2d: float

    def matrix(self, n: int, fill: float = -np.inf) -> np.ndarray:
        """(n, n) symmetric coupling matrix (dB), ``fill`` where no pair."""
        M = np.full((n, n), fill)
        M[self.i, self.j] = self.cl_db
        M[self.j, self.i] = self.cl_db
        return M


def _building_loss(fc, high, d_in, rng, release):
    """TR 38.901 Table 7.4.3-2 building penetration + indoor loss with
    N(0, sigma_P^2) (one draw per call)."""
    return o2i_loss(fc, high, d_in, rng, release=release)


def ue_ue_links(net: Network, ues: UEs, rng=None, seed: int | None = 0, max_d2d: float = 50.0,
                scenario: str = "UMi", h: float = 1.5, release: int = 18, same_building=None,
                shadowing: bool = True, building_distance: float = 50.0) -> UeLinks:
    """Large-scale coupling between the users within ``max_d2d`` of each
    other (with wrap-around), TR 38.858 Table A.3-3 (Option 2, the
    baseline). ``scenario``: UMi street canyon (Urban Macro) or the indoor
    office (all users in one building) with h_BS = h_UT = ``h``, the path
    loss extended down to 1 m. ``same_building`` (U, U) overrides who shares
    a building: by default users of one cluster (``ues.cluster`` >= 0) in a
    clustered drop, or indoor users within ``building_distance`` of each
    other in a uniform drop (NOTE 1). LOS (NOTE 4, 5): outdoor-outdoor with
    d_2D; indoor-outdoor with d_2D - d_2D-in; indoor users of different
    buildings always NLOS; users of one building with d_2D. Penetration (TR
    38.802 Table A.2.1-12 with NOTE 2, 3): each indoor user of a link behind
    the outer wall of its own building adds PL_tw + 0.5 d_2D-in +
    N(0, sigma_P^2) of its building type, d_2D-in ~ U(0, min(25, d_2D / 2));
    every user in a car adds N(9, 5^2); users on the same floor of one
    building add nothing."""
    require_one_carrier(net, "ue_ue_links")
    rng = rng or np.random.default_rng(seed)
    sc = get_scenario(scenario, release if scenario in ("UMa", "UMi") else None)
    xy = ues.position[:, :2]
    U = len(ues)
    D, _ = _wrap_xy(net, xy, xy)
    iu = np.triu_indices(U, 1)
    keep = D[iu] <= max_d2d
    i, j = iu[0][keep], iu[1][keep]
    d2 = np.maximum(D[i, j], 1.0)
    n = len(i)
    indoor_sc = bool(getattr(sc, "indoor", False))
    if indoor_sc:
        ind_i = np.zeros(n, bool)
        ind_j = np.zeros(n, bool)
        same = np.ones(n, bool)
    else:
        ind_i, ind_j = ues.indoor[i], ues.indoor[j]
        if same_building is not None:
            same = np.asarray(same_building)[i, j] & ind_i & ind_j
        elif ues.cluster is not None and np.any(np.asarray(ues.cluster) >= 0):
            cl = np.asarray(ues.cluster)
            same = (cl[i] >= 0) & (cl[i] == cl[j]) & ind_i & ind_j
        else:
            same = ind_i & ind_j & (d2 <= building_distance)
    # d_2D-in of every indoor end that looks out of its building (NOTE 2)
    out_i = ind_i & ~same
    out_j = ind_j & ~same
    lim = np.minimum(25.0, d2 / 2)
    din_i = np.where(out_i, rng.random(n) * lim, 0.0)
    din_j = np.where(out_j, rng.random(n) * lim, 0.0)
    both_out = out_i & out_j                                   # indoor users of different buildings
    one_in = out_i ^ out_j                                     # indoor to outdoor
    d_out = np.where(one_in, d2 - din_i - din_j, d2)
    p_los = sc.los_probability(np.maximum(d_out, 1e-3), np.full(n, h), h)
    los = (rng.random(n) < p_los) & ~both_out
    pl, sig = sc.pathloss(d2, d2, h, np.full(n, h), net.cells[0].fc / 1e9, los)
    sf = np.asarray(sig) * rng.standard_normal(n) if shadowing else np.zeros(n)
    f = net.cells[0].fc / 1e9
    pen = np.zeros(n)
    for end, ind_out, din, car in ((i, out_i, din_i, ues.in_car[i]), (j, out_j, din_j, ues.in_car[j])):
        if ind_out.any():
            k = np.flatnonzero(ind_out)
            pen[k] += _building_loss(f, ues.high_loss[end[k]], din[k], rng, release)
        if car.any():
            k = np.flatnonzero(car)
            pen[k] += car_loss(rng, size=len(k))
    cl = -pl + sf - pen + POL_AVG_DB
    return UeLinks(i, j, d2, cl, pl, los, sf, pen, same, float(max_d2d))


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #

@dataclass
class DuplexCalibration:
    """Result of :func:`calibrate_38858`: samples of the three coupling
    metrics (gains in dB) pooled over the drops, and the company statistics."""
    case: str
    samples: dict
    n_drops: int
    info: dict = field(default_factory=dict)

    def percentiles(self, metric: str = "gnb_ue", q=PERCENTILES) -> np.ndarray:
        return np.percentile(self.samples[metric], q)

    def reference(self, metric: str = "gnb_ue") -> dict:
        return reference_38858(self.case, metric, "L")

    def errors(self, metric: str = "gnb_ue", q=COMPARED) -> np.ndarray:
        """Propagon minus the company mean at the percentiles ``q`` (dB)."""
        q = np.asarray(q, int)
        return self.percentiles(metric, q) - self.reference(metric)["mean"][q]

    def within_spread(self, metric: str = "gnb_ue", q=COMPARED) -> float:
        """Share of the percentiles ``q`` between the lowest and the highest company."""
        q = np.asarray(q, int)
        r = self.reference(metric)
        p = self.percentiles(metric, q)
        return float(np.mean((p >= r["min"][q] - 1e-9) & (p <= r["max"][q] + 1e-9)))

    def summary(self) -> dict:
        out = dict(case=self.case, drops=self.n_drops)
        for m in METRICS:
            e = self.errors(m)
            r = self.reference(m)
            out[m] = dict(samples=int(len(self.samples[m])),
                          median_db=round(float(self.percentiles(m, 50)), 2),
                          ref_median_db=round(float(r["mean"][50]), 2),
                          median_error_db=round(float(e[9]), 2),
                          max_error_5_95_db=round(float(np.max(np.abs(e))), 2),
                          rms_error_5_95_db=round(float(np.sqrt(np.mean(e ** 2))), 2),
                          within_company_range=round(self.within_spread(m), 2),
                          companies=len(r["companies"]),
                          company_spread_at_median_db=r["median_spread_db"])
        return out

    def table(self, q=(5, 50, 95)) -> str:
        rows = [f"{self.case}: {self.n_drops} drop(s)",
                f"{'metric':10s} {'pct':>4s} {'Propagon':>9s} {'3GPP mean':>10s} {'companies':>17s}"]
        for m in METRICS:
            r = self.reference(m)
            p = self.percentiles(m, q)
            for k, qq in enumerate(q):
                rows.append(f"{m:10s} {qq:4d} {p[k]:9.1f} {r['mean'][qq]:10.1f} "
                            f"{r['min'][qq]:8.1f}..{r['max'][qq]:<7.1f}")
        return "\n".join(rows)


def calibrate_38858(case: str = "UMa-FR1", drops: int = 4, seed: int = 0, release: int = 18,
                    max_d2d: float = 50.0) -> DuplexCalibration:
    """The coupling-loss calibration of TR 38.858 Annex C for ``case``
    (``"UMa-FR1"`` or ``"InH-FR1"``): per drop, the coupling of every user
    to its serving cell (attachment by port-0 RSRP, i.e. the largest
    coupling), of every ordered pair of cells of different sites and of every
    pair of users within ``max_d2d`` (50 m), all with large-scale fading only
    and the port patterns in the LOS direction (formula (A-16) averaged over
    the ports). Pooled over ``drops`` drops."""
    if case not in CAL_CASES:
        raise ValueError(f"unknown case {case!r}; choose from {sorted(CAL_CASES)}")
    c = CAL_CASES[case]
    rng = np.random.default_rng(seed)
    net = network_38858(case)
    out = {m: [] for m in METRICS}
    n_ues = 0
    for _ in range(drops):
        ues = drop_38858(net, case, rng=rng)
        n_ues += len(ues)
        lb = link_budget(net, ues, release=release, association="coupling", rng=rng)
        out["gnb_ue"].append(lb.coupling_serving_db + POL_AVG_DB)
        g = gnb_gnb_links(net, rng=rng, scenario=c["gnb_scenario"], h_rx=c["gnb_h_rx"],
                          p_los_isd=c["gnb_los_isd"], release=release)
        out["inter_gnb"].append(g.pairs())
        u = ue_ue_links(net, ues, rng=rng, max_d2d=max_d2d, scenario=c["ue_scenario"], h=c["ue_h"],
                        release=release)
        out["inter_ue"].append(u.cl_db)
    samples = {m: np.concatenate(v) for m, v in out.items()}
    return DuplexCalibration(case, samples, drops, info=dict(users=n_ues, release=release, max_d2d=max_d2d,
                                                             cells=net.n_cells))
