"""The published IMT-2030 evaluation documents as data.

Requirements (Report ITU-R M.2576-0), test environments and channel tables
(M.2577-0) and submission templates (M.2578-0), read from the official Word
files by ``tools/extract_imt2030_itu.py`` into ``data/imt2030_itu.json``.
Nothing in this module is a copy of the reports' text: it holds numbers and
short labels; the reports themselves are free to download from the ITU
(:func:`documents` has the addresses).
"""
from __future__ import annotations

import json
from pathlib import Path

__all__ = ["documents", "requirements", "environments", "configuration", "item_id", "meets", "acceptance",
           "ENVIRONMENTS", "METHODS", "TITLES"]

DATA = Path(__file__).resolve().parent.parent / "data" / "imt2030_itu.json"
_DATA = None

#: test environment -> (name, usage scenario), M.2577-0 clause 8.2
ENVIRONMENTS = {"InH-IC": ("Indoor Hotspot", "IC"), "DU-IC": ("Dense Urban", "IC"), "RU-IC": ("Rural", "IC"),
                "UMa-MC": ("Urban Macro", "MC"), "InF-HRLLC": ("Indoor Factory", "HRLLC"),
                "InF-ISAC": ("Indoor Factory", "ISAC"), "UMa-ISAC": ("Urban Macro", "ISAC")}

#: requirement key -> evaluation method, M.2577-0 clause 7
METHODS = {"peak_data_rate": "analytical", "user_data_rate": "analytical (DL), simulation (UL)",
           "peak_se": "analytical", "average_se": "simulation", "p5_se": "simulation",
           "area_traffic_capacity": "analytical", "connection_density": "simulation", "mobility": "simulation",
           "interruption": "analytical", "user_latency": "analytical", "control_latency": "analytical",
           "reliability": "simulation", "composite": "simulation", "positioning": "simulation",
           "bandwidth": "inspection", "sensing": "simulation", "ai": "inspection",
           "energy": "analytical (no load), simulation (loaded)", "resilience": "inspection"}

TITLES = {"RU-IC-D": "Rural, configuration D (optional)"}

#: parts of a requirement -> label, and the unit that the compliance template does not name
PARTS = {"rate": ("rate", "Mbit/s"), "latency": ("latency", "ms"), "success": ("frames in time", None), "users": ("users", "per TRxP"),
         "maximum": ("largest", "MHz"), "scalable": ("scalable", None), "detection": ("detection", None),
         "false_alarm": ("false alarms", None), "horizontal_m": ("horizontal error", "m"), "vertical_m": ("vertical error", "m"),
         "velocity_ms": ("speed error", "m/s")}

_DIRECTION = {"Downlink": "DL", "Uplink": "UL"}


def _load() -> dict:
    global _DATA
    if _DATA is None:
        with open(DATA, encoding="utf-8") as f:
            _DATA = json.load(f)
    return _DATA


def documents() -> list:
    """What an IMT-2030 evaluation rests on and whether it is published, as
    checked on 22 December 2026: ``document``, ``title``, ``status``
    (``"published"``, ``"draft"`` or ``"waiting"``), ``url`` and ``used``
    (what this package takes from it)."""
    used = {"M.2576-0": "requirements", "M.2577-0": "methods, test environments, channel tables",
            "M.2578-0": "templates and acceptance rules"}
    out = [dict(document=f"Report ITU-R {k}", title=v["title"], status="published", url=v["url"], used=used[k])
           for k, v in _load()["source"].items()]
    ftp = "https://www.3gpp.org/ftp/Specs/archive/38_series/"
    out += [
        dict(document="3GPP TR 38.914 V20.1.0", title="Study on 6G scenarios and requirements", status="published",
             url=ftp + "38.914/", used="3GPP's own 6G requirements (propagon.system.imt2030)"),
        dict(document="3GPP TR 38.901 V19.6.0", title="Channel model for frequencies from 0.5 to 100 GHz",
             status="published", url=ftp + "38.901/",
             used="channel model (the tables of V19.5.0, which are the same), checked against the M.2577 tables"),
        dict(document="3GPP TR 38.760-1 to -4", title="Study on the 6G radio", status="draft", url=ftp,
             used="nothing: the drafts still change"),
        dict(document="3GPP 6G radio specifications", title="Release 21 radio interface", status="waiting", url=None,
             used="nothing: not written yet, the bundled candidate is 5G NR"),
    ]
    return out


def requirements(key: str | None = None, environment: str | None = None, optional: bool = True) -> list:
    """The rows of the compliance template (M.2578-0 clause 5.2.4.3) as dicts:
    ``id`` (:func:`item_id`), ``key``, ``name``, ``unit``, ``environment``,
    ``direction`` (``"DL"``, ``"UL"`` or None), ``value``, ``op`` (``">="``,
    ``"<="`` or None when the report sets no number), ``method``,
    ``optional`` (rural configuration D). Filter by ``key`` and
    ``environment``."""
    out = []
    comp = iter(("rate", "latency", "success", "users"))
    for r in _load()["compliance"]:
        q = {k: r.get(k) for k in ("item", "key", "name", "unit", "usage_scenario", "environment", "link",
                                   "requirement", "value", "op", "speed_kmh", "metric", "load", "load_max",
                                   "clause_m2576")}
        if q["key"] == "composite":
            q["metric"] = next(comp)
        if q["key"] == "bandwidth":
            q["metric"] = "maximum" if q["value"] else "scalable"
        q["unit"] = q["unit"] or PARTS.get(q["metric"], (None, None))[1]
        q["direction"] = _DIRECTION.get(q["link"])
        q["optional"] = not r["assessed"]
        q["method"] = METHODS[q["key"]]
        q["id"] = item_id(q)
        if (key is None or q["key"] == key) and (environment is None or q["environment"] == environment) \
                and (optional or not q["optional"]):
            out.append(q)
    return out


def item_id(r: dict) -> str:
    """Stable name of a requirement row, e.g. ``"average_se/DU-IC/DL"``,
    ``"mobility/RU-IC/UL/500"`` or ``"user_latency/HRLLC"``."""
    parts = [r["key"]]
    if r.get("environment"):
        parts.append(r["environment"])
    elif r["key"] in ("user_latency", "control_latency"):
        parts.append(r["usage_scenario"])
    if r.get("direction"):
        parts.append(r["direction"])
    if r.get("speed_kmh"):
        parts.append(f"{r['speed_kmh']:g}")
    for k in ("metric", "load"):
        if r.get(k):
            parts.append(r[k])
    return "/".join(parts)


def environments() -> dict:
    """{environment: {purpose: [configurations]}} of M.2577-0 Table 5."""
    return {e: {p: list(c) for p, c in v.items()} for e, v in _load()["environments"].items()}


def configuration(environment: str, config: str = "A", purpose: str | None = None) -> dict:
    """The parameters of one evaluation configuration (M.2577-0 Table 5) in
    SI units, e.g. ``configuration("DU-IC", "B")["fc"] == 7e9``. ``purpose``
    is needed for the ISAC environments (``"positioning"`` or
    ``"sensing"``)."""
    env = _load()["environments"]
    if environment not in env:
        raise ValueError(f"unknown test environment {environment!r}; choose from {sorted(env)}")
    p = env[environment]
    if purpose is None:
        if len(p) > 1:
            raise ValueError(f"{environment} has several purposes: {sorted(p)}")
        purpose = next(iter(p))
    if purpose not in p or config not in p[purpose]:
        raise ValueError(f"{environment} has no configuration {config!r} for {purpose!r}: {environments()[environment]}")
    return dict(p[purpose][config]["values"])


def meets(req: dict, value) -> bool | None:
    """Whether ``value`` meets the requirement row ``req``. Requirements
    without a number take a bool (a function is supported) or, for energy
    efficiency, the energy relative to full load (below 1), alone or as
    ``dict(network=..., device=...)``; None when nothing was reported."""
    if value is None:
        return None
    if req["op"] is None:
        if req["key"] == "energy":
            return all(0.0 <= float(v) < 1.0 for v in (value.values() if isinstance(value, dict) else [value]))
        return bool(value)
    want = req["value"]
    if isinstance(want, dict):
        if req["op"] == ">=":
            return all(value[k] >= v for k, v in want.items())
        return ("DL" in value and value["DL"] <= want["DL"] and value["UL"] <= want["UL"]) \
            or value.get("total", float("inf")) <= want["total"]
    v = float(value)
    if v != v:
        return False
    return v >= want if req["op"] == ">=" else v <= want


def _status(flags) -> str:
    flags = list(flags)
    if any(f is False for f in flags):
        return "not met"
    return "incomplete" if any(f is None for f in flags) else "met"


def acceptance(met: dict) -> dict:
    """The acceptance rules of M.2578-0 clause 4.2 for one radio interface
    technology. ``met``: {requirement id: True, False or None}. Every test
    environment, and the UC and AIAC usage scenarios, is ``"met"``, ``"not
    met"`` or ``"incomplete"``; requirements without a test environment
    count for every environment of their usage scenario. ``submission``
    (step 2): three IC environments and one each of MC, HRLLC and ISAC, plus
    UC or AIAC; ``final`` (steps 6 and 7): all seven environments, UC and
    AIAC; ``component`` (part of a set of technologies, step 2): two IC, one
    of MC or HRLLC, one ISAC, plus UC or AIAC."""
    rows = requirements(optional=False)
    env = {}
    for e, (_, scenario) in ENVIRONMENTS.items():
        flags = []
        for r in rows:
            general = r["environment"] is None and (scenario in (r["usage_scenario"] or "") or r["usage_scenario"] == "-")
            if r["environment"] == e or general:
                flags.append(met.get(r["id"]))
        env[e] = _status(flags)
    use = {u: _status(met.get(r["id"]) for r in rows if r["usage_scenario"] == u) for u in ("UC", "AIAC")}

    def judge(need, extra):
        """need: {usage scenarios: environments}, extra: how many of UC and AIAC"""
        def count(s):
            return all(sum(env[e] in s for e, (_, u) in ENVIRONMENTS.items() if u in k) >= n for k, n in need.items()) \
                and sum(v in s for v in use.values()) >= extra
        return "met" if count(("met",)) else "incomplete" if count(("met", "incomplete")) else "not met"

    return dict(environments=env, usage=use,
                submission=judge({("IC",): 3, ("MC",): 1, ("HRLLC",): 1, ("ISAC",): 1}, 1),
                final=judge({("IC",): 3, ("MC",): 1, ("HRLLC",): 1, ("ISAC",): 2}, 2),
                component=judge({("IC",): 2, ("MC", "HRLLC"): 1, ("ISAC",): 1}, 1))
