"""Propagon System IMT-2030 (6G) evaluation: the 6G requirements of 3GPP
TR 38.914 and a scorecard of Propagon networks against them.

System 3.0, module 4 (System 3.0.0).

TR 38.914 V20.1.0 (Release 20, "Study on 6G scenarios and requirements")
holds the technical performance requirements that 3GPP takes from the ITU-R
(Report M.2576-0, published in December 2026), plus 3GPP-internal ones, and the 6G deployment scenarios. :func:`requirements` and
:func:`scenario_38914` read them from ``data/imt2030_38914.json`` (built
from the report by ``tools/extract_38914.py``, with the NR peak-rate
constants of TS 38.306).

This module predates the ITU-R evaluation guidelines (Report M.2577-0); the
evaluation that follows them is :mod:`propagon.imt2030`. Here the
system-level evaluation keeps the IMT-2020 method (Report ITU-R M.2412 as
in :mod:`propagon.system.imt2020_se`: full buffer, multi-user MIMO from
SRS, the same normalization and overhead) and the TR 38.914 layouts, which
are the IMT-2020 ones (indoor hotspot 12 TRxPs on 120 m x 50 m, dense urban
ISD 200 m, rural ISD 1732 m), with 6G carriers and arrays
(:data:`IMT2030_CASES`). :func:`peak_rate` is the TS 38.306 max data rate
formula; :func:`derived_kpis` turns spectral efficiencies into the 5th
percentile user data rate and the area traffic capacity of TR 38.914
clauses 5.1.3 and 5.1.6; :func:`sensing_check` compares sensing results
(System 2.0, TR 38.765) with the IMT-2030 sensing requirements; and
:func:`scorecard` collects everything into one table of requirement,
Propagon value and whether it is met.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .imt2020_se import SE_CASES, evaluate_se

__all__ = ["requirements", "scenario_38914", "IMT2030_CASES", "evaluate_imt2030", "peak_rate", "derived_kpis",
           "sensing_check", "relative_energy", "scorecard", "SCENARIO_NAMES"]

DATA = Path(__file__).resolve().parent.parent / "data" / "imt2030_38914.json"
_REF = None

#: IMT-2030 case -> TR 38.914 deployment scenario name (as in its tables).
SCENARIO_NAMES = {"InH": "Indoor Hotspot", "DenseUrban": "Dense Urban", "Rural": "Rural"}


def _load():
    global _REF
    if _REF is None:
        with open(DATA, encoding="utf-8") as f:
            _REF = json.load(f)
    return _REF


def requirements() -> dict:
    """The TR 38.914 clause 5.1 requirements (see ``tools/extract_38914.py``):
    ``average_se`` / ``p5_se`` {scenario: {dl, ul}} (bit/s/Hz/TRxP,
    bit/s/Hz), ``p5_user_data_rate_mbps``, ``peak_data_rate_gbps``,
    ``peak_se``, ``area_traffic_capacity_mbps_m2``, ``user_plane_latency_ms``,
    ``control_plane_latency_ms``, ``connection_density_per_km2``,
    ``reliability``, ``mobility``, ``positioning_h90_m``, ``sensing``,
    ``composite``, ``bandwidth_mhz``."""
    return _load()["requirements"]


def scenario_38914(name: str) -> dict:
    """The attributes of a TR 38.914 clause 4 deployment scenario (e.g.
    ``"Attributes for dense urban"``, or any unique part of the caption,
    case-insensitive) as {attribute: [lines]}."""
    sc = _load()["scenarios"]
    hits = [k for k in sc if name.lower() in k.lower()]
    if len(hits) != 1:
        raise ValueError(f"{name!r} matches {hits or 'nothing'}; scenarios: {sorted(sc)}")
    return sc[hits[0]]


def _case(base: str, **kw) -> dict:
    c = dict(SE_CASES[base])
    c.update(kw)
    return c


#: The 6G system-level cases: IMT-2020 layouts (TR 38.914 keeps them) with
#: the 6G carriers and larger arrays TR 38.914 allows (up to 2304 BS
#: elements at 7 GHz, up to 8 UE elements). ``bs`` (M, N, P) elements,
#: ``txru`` (M_p, N_p) TXRUs per polarization (128 ports for the 7 GHz and
#: 4 GHz macro cases); ``ue`` (M, N, P); BS power and heights as in the
#: IMT-2020 cases (TR 38.914 leaves them to a later TR). The bandwidth that
#: is simulated is 20 MHz (51 PRBs at 30 kHz), as in the IMT-2020 cases;
#: spectral efficiency does not depend on it (TR 38.914 NOTE 2 forbids
#: scaling only for data rates and capacity, which :func:`derived_kpis`
#: computes with the aggregated bandwidth ``agg_bandwidth``).
IMT2030_CASES = {
    "InH-7GHz-64T": _case("InH-A-12-32T", name="InH-7GHz-64T", fc=7e9, bs=(4, 8, 2), spacing=(0.5, 0.5),
                          txru=(4, 8), ue=(1, 2, 2), max_layers=16, su_max_rank=4, scenario="InH",
                          agg_bandwidth=400e6, trxp_per_m2=12 / (120.0 * 50.0)),
    "DenseUrban-7GHz-128T": _case("DenseUrban-A-64T", name="DenseUrban-7GHz-128T", fc=7e9, bs=(16, 8, 2),
                                  txru=(8, 8), ue=(1, 2, 2), max_layers=16, su_max_rank=4, scenario="DenseUrban",
                                  agg_bandwidth=400e6),
    "DenseUrban-4GHz-128T": _case("DenseUrban-A-64T", name="DenseUrban-4GHz-128T", bs=(16, 8, 2), txru=(8, 8),
                                  ue=(1, 2, 2), max_layers=16, su_max_rank=4, scenario="DenseUrban",
                                  agg_bandwidth=300e6),
    "Rural-4GHz-128T": _case("Rural-B-32T", name="Rural-4GHz-128T", bs=(16, 8, 2), txru=(8, 8), ue=(1, 2, 2),
                             max_layers=16, su_max_rank=4, scenario="Rural", agg_bandwidth=300e6),
}


def evaluate_imt2030(case: str = "DenseUrban-7GHz-128T", **kw):
    """System-level evaluation of an :data:`IMT2030_CASES` case (or a case
    dict of the same form) by :func:`~propagon.system.imt2020_se.evaluate_se`
    (keywords go there, e.g. ``drops``, ``n_slots``, ``seed``,
    ``mu_max_rank``). Returns its :class:`SEResult`."""
    c = IMT2030_CASES[case] if isinstance(case, str) else case
    sim = {k: c[k] for k in ("max_layers", "su_max_rank") if k in c}
    sim.update(kw)
    return evaluate_se(c, **sim)


def _nr_constants():
    return _load()["ts38306"]


def peak_rate(layers: int = 8, qm: int = 10, bandwidth_hz: float = 100e6, scs_hz: float = 30e3,
              direction: str = "DL", fr: str = "FR1", scaling: float = 1.0, n_carriers: int = 1) -> dict:
    """Peak data rate and peak spectral efficiency by the TS 38.306 clause
    4.1.2 formula: ``n_carriers`` carriers of ``bandwidth_hz`` with ``layers``
    layers, modulation order ``qm`` (10 = 1024QAM), R_max = 948/1024, the
    TS 38.306 overhead of ``fr`` / ``direction`` and N_PRB of TS 38.104
    Tables 5.3.2-1/-2. Returns rate (Gbit/s), peak SE (bit/s/Hz over the
    aggregated bandwidth) and the inputs."""
    from ..link.numerology import mu_from_scs, n_rb
    k = _nr_constants()
    mu = mu_from_scs(scs_hz / 1e3)
    nprb = n_rb(bandwidth_hz / 1e6, scs_hz / 1e3, "FR1" if fr == "FR1" else "FR2-1")
    ts = 1e-3 / (14 * 2 ** mu)
    oh = k["overhead"][f"{'FR1' if fr == 'FR1' else 'FR2'}_{direction.upper()}"]
    r = n_carriers * layers * qm * scaling * k["r_max"] * nprb * 12 / ts * (1 - oh)
    return dict(rate_gbps=r / 1e9, peak_se=r / (n_carriers * bandwidth_hz), layers=int(layers), qm=int(qm),
                n_prb=int(nprb), scs_hz=float(scs_hz), bandwidth_hz=float(bandwidth_hz) * n_carriers,
                overhead=oh, r_max=k["r_max"], source=k["source"])


def derived_kpis(avg_se: float, p5_se: float, agg_bandwidth: float, trxp_per_m2: float | None = None) -> dict:
    """TR 38.914 clause 5.1.3 (5th percentile user data rate = W x 5 % SE,
    one band and one layer) and 5.1.6 (area traffic capacity = rho x W x
    average SE) for an aggregated bandwidth ``agg_bandwidth`` (Hz) and a TRxP
    density ``trxp_per_m2``."""
    out = dict(p5_user_data_rate_mbps=p5_se * agg_bandwidth / 1e6, agg_bandwidth_mhz=agg_bandwidth / 1e6)
    if trxp_per_m2:
        out["area_traffic_capacity_mbps_m2"] = trxp_per_m2 * agg_bandwidth * avg_se / 1e6
    return out


def _pct(s) -> float:
    return float(str(s).split("%")[0]) / 100.0


def _metres(s) -> float | None:
    try:
        return float(str(s).split()[0])
    except ValueError:
        return None


def sensing_check(summary: dict, scenario: str = "Urban Macro") -> dict:
    """A sensing result (``summary`` of a System 2.0
    :class:`~propagon.system.SensingSimulation` run: ``missed_detection``,
    ``false_alarm_1``, ``horizontal_90``, ``vertical_90``, ``velocity_90``)
    against the IMT-2030 sensing requirements of TR 38.914 Table 5.1.17-1
    for ``scenario`` (``"Urban Macro"`` or ``"Indoor Factory"``)."""
    r = requirements()["sensing"][scenario]
    pd = 1.0 - float(summary["missed_detection"])
    pfa = float(summary.get("false_alarm_1", summary.get("false_alarm", 0.0)))
    rows = [("Detection probability", pd, _pct(r["Detection Probability"]), pd >= _pct(r["Detection Probability"])),
            ("False alarm probability", pfa, _pct(r["False Alarm Probability"]),
             pfa <= _pct(r["False Alarm Probability"]))]
    for key, name, req in (("horizontal_90", "Horizontal localization accuracy (m)",
                            r["Horizontal Localization Accuracy"]),
                           ("vertical_90", "Vertical localization accuracy (m)", r["Vertical Localization Accuracy"]),
                           ("velocity_90", "Velocity accuracy (m/s)", r["Velocity Accuracy"])):
        q = _metres(req)
        if q is None or key not in summary:
            continue
        v = float(summary[key])
        rows.append((name, v, q, v <= q))
    return dict(scenario=scenario, rows=[dict(kpi=a, value=b, requirement=c, met=bool(d)) for a, b, c, d in rows],
                all_met=all(d for *_, d in rows))


def relative_energy(load_power: dict, full_power: float) -> dict:
    """IMT-2030 energy efficiency (TR 38.914 clause 5.1.15): the energy
    used at each load level relative to a fully loaded reference. ``load_power``
    {label: mean BS power} and ``full_power`` in the same unit."""
    return {k: float(v) / float(full_power) for k, v in load_power.items()}


def scorecard(se: dict | None = None, peak: dict | None = None, sensing: dict | None = None,
              energy: dict | None = None) -> list:
    """One row per requirement: ``kpi``, ``scenario``, ``requirement``,
    ``value``, ``met`` (None when the requirement has no threshold), and
    ``case``. ``se``: {case name: dict(avg, p5)} of :data:`IMT2030_CASES`
    results; ``peak``: {"DL": peak_rate(...), "UL": ...}; ``sensing``: a
    :func:`sensing_check` result; ``energy``: a :func:`relative_energy`
    result."""
    req = requirements()
    rows = []
    for name, v in (se or {}).items():
        c = IMT2030_CASES.get(name, {})
        scen = SCENARIO_NAMES.get(c.get("scenario", name.split("-")[0]), name)
        a = req["average_se"].get(scen, {}).get("dl")
        p = req["p5_se"].get(scen, {}).get("dl")
        rows.append(dict(kpi="Average spectral efficiency, DL (bit/s/Hz/TRxP)", scenario=scen, case=name,
                         requirement=a, value=round(v["avg"], 3), met=None if a is None else v["avg"] >= a))
        rows.append(dict(kpi="5th percentile user spectral efficiency, DL (bit/s/Hz)", scenario=scen, case=name,
                         requirement=p, value=round(v["p5"], 4), met=None if p is None else v["p5"] >= p))
        if c.get("agg_bandwidth"):
            d = derived_kpis(v["avg"], v["p5"], c["agg_bandwidth"], c.get("trxp_per_m2"))
            u = req["p5_user_data_rate_mbps"].get(scen, {}).get("dl")
            if u is not None:
                rows.append(dict(kpi=f"5th percentile user data rate, DL (Mbit/s, {d['agg_bandwidth_mhz']:.0f} MHz)",
                                 scenario=scen, case=name, requirement=u,
                                 value=round(d["p5_user_data_rate_mbps"], 1), met=d["p5_user_data_rate_mbps"] >= u))
            atc = req["area_traffic_capacity_mbps_m2"]
            if "area_traffic_capacity_mbps_m2" in d and atc["scenario"] == scen:
                rows.append(dict(kpi=f"Area traffic capacity, DL (Mbit/s/m2, {d['agg_bandwidth_mhz']:.0f} MHz)",
                                 scenario=scen, case=name, requirement=atc["dl"],
                                 value=round(d["area_traffic_capacity_mbps_m2"], 2),
                                 met=d["area_traffic_capacity_mbps_m2"] >= atc["dl"]))
    for dname, pr in (peak or {}).items():
        rq_se = req["peak_se"][dname.lower()]
        rows.append(dict(kpi=f"Peak spectral efficiency, {dname} (bit/s/Hz)", scenario="any", case=pr.get("label", ""),
                         requirement=rq_se, value=round(pr["peak_se"], 2), met=pr["peak_se"] >= rq_se))
        bw = req["peak_assumed_bandwidth_mhz"] * 1e6
        rate = pr["peak_se"] * bw / 1e9
        rq = req["peak_data_rate_gbps"][dname.lower()]
        rows.append(dict(kpi=f"Peak data rate, {dname} (Gbit/s over {bw / 1e6:.0f} MHz)", scenario="any",
                         case=pr.get("label", ""), requirement=rq, value=round(rate, 1), met=rate >= rq))
    if sensing:
        for r in sensing["rows"]:
            rows.append(dict(kpi=f"Sensing: {r['kpi']}", scenario=sensing["scenario"], case=sensing.get("case", ""),
                             requirement=r["requirement"], value=round(r["value"], 4), met=r["met"]))
    for k, v in (energy or {}).items():
        rows.append(dict(kpi=f"Relative energy consumption, {k}", scenario="Dense Urban", case="TR 38.864 Set 1",
                         requirement=None, value=round(v, 3), met=None))
    return rows
