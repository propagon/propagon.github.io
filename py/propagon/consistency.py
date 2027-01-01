"""Spatial-consistency and absolute-time-of-arrival parameters (TR 38.901).

Values come from ``data/tr38901_sc.json``, extracted from TR 38.901 V19.5.0
Tables 7.6.3.1-2 and 7.6.9-1 by ``tools/extract_38901_sc_tables.py``. Scenarios
built from parameter tables use their ``SC_lambda`` and ``absTOA_*`` entries.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

_DATA = Path(__file__).with_name("data") / "tr38901_sc.json"


@lru_cache(maxsize=1)
def tables() -> dict:
    return json.loads(_DATA.read_text(encoding="utf-8"))


def _family(name: str) -> str:
    if name.startswith("InH"):
        return "Indoor"
    if name.startswith("InF"):
        return "InF"
    for f in ("UMa", "UMi", "RMa", "SMa"):
        if name.startswith(f):
            return f
    return name


def ssf_corr_dist(scenario, state: str) -> float | None:
    """Correlation distance (m) of cluster- and ray-specific random variables."""
    if hasattr(scenario, "tables"):                       # GenericScenario
        v = float(scenario.table(state).get("SC_lambda") or 0.0)
        return v or None
    row = tables()["ssf_corr_dist"].get(_family(getattr(scenario, "table_name", None) or scenario.name))
    if row is None:
        return None
    return float(row.get(state, row.get("NLOS")))


def atoa_params(scenario) -> dict | None:
    """``{"mu_lg", "sigma_lg", "corr_dist"}`` of the NLOS excess delay (Table 7.6.9-1)."""
    if hasattr(scenario, "tables"):
        t = scenario.table("NLOS")
        mu = float(t.get("absTOA_mu", -100.0))
        if mu <= -99:
            return None
        return {"mu_lg": mu, "sigma_lg": float(t.get("absTOA_sigma", 0.0)),
                "corr_dist": float(t.get("absTOA_lambda", 0.0)) or 10.0}
    name = getattr(scenario, "table_name", None) or scenario.name
    tab = tables()["atoa"]
    if name.startswith("InH"):
        return tab["InH"]
    return tab.get(name, tab.get(_family(name)))


def atoa_delay(scenario, g: float) -> float:
    """Excess delay (s) for a standard-normal draw ``g``, bounded by 2 L / c in
    InH/InF when the scenario knows its largest dimension L."""
    a = atoa_params(scenario)
    if a is None:
        raise ValueError(f"{scenario.name}: no absolute-time-of-arrival parameters")
    dt = 10 ** (a["mu_lg"] + a["sigma_lg"] * g)
    hall = getattr(scenario, "hall", None)
    if hall is not None:
        dt = min(dt, 2 * max(hall) / 299792458.0)
    return float(dt)


__all__ = ["ssf_corr_dist", "atoa_params", "atoa_delay", "tables", "np"]
