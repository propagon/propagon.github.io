"""Check of Propagon's channel model against the tables of Report ITU-R
M.2577-0 (Annex), which are taken from 3GPP TR 38.901."""
from __future__ import annotations

import re

import numpy as np

from .spec import _load

__all__ = ["compare_channel_tables", "link_profile"]

_ENV = {"UMi": "UMi", "UMa": "UMa", "RMa": "RMa", "InH": "InH", "InF": "InF-SH-300x150"}
_LSP = ("DS", "ASD", "ASA", "ZSA")
_CDL = {"A-30": ("CDL-i", "A"), "A-31": ("CDL-ii", "B"), "A-32": ("CDL-iii", "C"), "A-33": ("CDL-iv", "D"),
        "A-34": ("CDL-v", "E")}
# rows of Table A-11 that compare with one field of propagon.params.LinkParams
_FIELDS = (("Delay scaling", "r_tau", 1.0), ("Number of clusters", "n_clusters", 1.0), ("Number of rays", "n_rays", 1.0),
           ("Cluster ASD", "c_asd", 1.0), ("Cluster ASA", "c_asa", 1.0), ("Cluster ZSA", "c_zsa", 1.0),
           ("Per cluster shadowing", "zeta", 1.0))


def _value(text: str, fc: float, room=None) -> float | None:
    """A cell of the table: a number or a formula in lg, fc and V/S."""
    t = text.replace("–", "-").replace("−", "-").replace("×", "*").replace(" ", "").replace(";", "")
    if not t or t in ("N/A", "-") or t.startswith("See"):
        return None
    t = re.sub(r"(\d)(log10|\()", r"\1*\2", t.replace("log10", "L")).replace("L", "np.log10")
    t = re.sub(r"(\d)np", r"\1*np", t).replace("V/S", "room")
    if re.sub(r"np\.log10|max|fc|room|[0-9.+\-*/(),]", "", t):
        raise ValueError(f"cannot read the table cell {text!r}")
    return float(eval(t, {"__builtins__": {}, "max": max}, {"np": np, "fc": fc, "room": room}))   # noqa: S307


def link_profile(name: str) -> str:
    """TR 38.901 name of an ITU link-level profile: ``link_profile("CDL-iii")
    == "C"``."""
    return {k: v for k, v in _CDL.values()}[name]


def _cdl_rows(table):
    out = []
    for r in table:
        cells = [c for i, c in enumerate(r) if i == 0 or c != r[i - 1]]
        num = []
        for c in r:
            try:
                num.append(float(c.replace("−", "-")))
            except ValueError:
                num.append(None)
        if num[0] is not None and len(cells) > 3:
            out.append((r, num))
    return out


def compare_channel_tables(fc_ghz: float = 7.0) -> list:
    """Every parameter of M.2577-0 Tables A-11 (at ``fc_ghz``), A-18, A-22
    and A-30 to A-34 that Propagon's TR 38.901 implementation also holds:
    rows ``dict(table, where, parameter, itu, propagon, same)``."""
    from ..cdl import tables as cdl_tables
    from ..scenarios.tr38901 import LSP_NAMES
    from ..isac import sigma_m_dbsm, sigma_s_std_db
    from ..isac import tables as isac_tables
    from ..system.budget import resolve_scenario
    from .simulate import CENTRE
    T = _load()["channel_tables"]
    out = []

    def add(table, where, name, itu, ours, tol=5e-3):
        if itu is not None and ours is not None and np.isfinite(ours):
            out.append(dict(table=table, where=where, parameter=name, itu=float(itu), propagon=float(ours),
                            same=bool(abs(float(itu) - float(ours)) <= tol)))

    centre = {"UMi": CENTRE["DU-IC"][:2] + (10.0,), "UMa": CENTRE["DU-IC"], "RMa": CENTRE["RU-IC"],
              "InH": CENTRE["InH-IC"], "InF": CENTRE["InF-HRLLC"]}
    for block in T["A-11"]:
        head, states = block[0], block[1]
        for j in range(2, len(head)):
            env, state = head[j], states[j]
            sc = resolve_scenario(_ENV[env], 19)
            d, h_ut, h_bs = centre[env]
            p = sc.params(state, fc_ghz, d, h_ut, h_bs)
            hall = getattr(sc, "hall", None)
            room = None if hall is None else hall[0] * hall[1] * hall[2] / (
                2 * (hall[0] * hall[1] + hall[0] * hall[2] + hall[1] * hall[2]))
            where = f"{env} {state}"
            # M.2577-0, note to Table A-11: lowest frequency of the formulas
            f_low = max(fc_ghz, {"UMa": 6.0, "InH": 6.0, "UMi": 2.0}.get(env, 0.0))
            for r in block[2:]:
                itu = _value(r[j], f_low, room)
                name, sub = r[0], r[1]
                for k in _LSP:
                    if f"({k})" in name and "lg" in sub:
                        ours = p.mu if sub.startswith(("μ", "µ")) else p.sigma
                        add("A-11", where, f"{'mean' if ours is p.mu else 'std'} lg {k}", itu, ours[k])
                if name.startswith("K-factor"):
                    ours = p.mu if sub.startswith(("μ", "µ")) else p.sigma
                    add("A-11", where, "mean K" if ours is p.mu else "std K", itu, ours["K"])
                if name.startswith("XPR"):
                    m = sub.startswith(("μ", "µ"))
                    add("A-11", where, "mean XPR" if m else "std XPR", itu, p.xpr_mu if m else p.xpr_sigma)
                for start, field, scale in _FIELDS:
                    if name.startswith(start):
                        add("A-11", where, field, itu, getattr(p, field) * scale)
                if name.startswith("Correlation distance") and sub in p.corr_dist:
                    add("A-11", where, f"correlation distance {sub}", itu, p.corr_dist[sub])
                if " vs " in sub:
                    a, b = (x.strip() for x in sub.split(" vs "))
                    add("A-11", where, f"correlation {a} {b}", itu, p.corr[LSP_NAMES.index(a), LSP_NAMES.index(b)])
    delay = isac_tables()["absolute_delay"]
    head, *rows = T["A-18"][0]
    for j in range(2, len(head)):
        ref = delay["InF-SH" if head[j] == "InF" else head[j]]
        for row, name, k in zip(rows, ("mean lg excess delay", "std lg excess delay", "correlation distance"),
                                ("mu_lg", "sigma_lg", "corr_dist")):
            add("A-18", head[j], name, _value(row[j], fc_ghz), ref[k])
    for r, kind in zip(T["A-22"][0][1:], ("uav-small", "human")):
        add("A-22", kind, "mean radar cross-section (dBsm)", _value(r[1], fc_ghz), sigma_m_dbsm(kind))
        add("A-22", kind, "std radar cross-section (dB)", _value(r[2], fc_ghz), sigma_s_std_db(kind))
    names = ("delay", "power_db", "aod", "aoa", "zod", "zoa")
    for t, (itu_name, model) in _CDL.items():
        ref = cdl_tables()["cdl"][model]["clusters"]
        rows = _cdl_rows(T[t][0])
        # columns by header text (merged cells repeat their text)
        h = [x.upper() for x in next(q for q in T[t][0] if any("AOD" in y.upper() for y in q))]
        col = [next(i for i, x in enumerate(h) if key in x) for key in ("DELAY", "POWER", "AOD", "AOA", "ZOD", "ZOA")]
        for i, ((_, num), c) in enumerate(zip(rows, ref)):
            for k, n in zip(col, names):
                add(t, f"{itu_name} row {i + 1}", n, num[k], c[n])
    return out
