"""Table-driven scenarios.

:class:`GenericScenario` runs Propagon's channel pipeline from
:class:`~propagon.params.ScenarioParameters` tables, one per link state
(``"LOS"``, ``"NLOS"`` and optionally ``"O2I"``). The LOS state of a link is
drawn from ``los_probability`` (a built-in 38.901 law by name, a number or a
callable), and a link with only one table always uses it.

Built-in utility tables:

* ``Freespace`` - one LOS path, free-space loss, no shadowing
* ``LOSonly`` - one LOS path, no path loss, no shadowing (unit-gain test channel)
* ``Null`` - no channel (all coefficients zero), e.g. for a satellite below the horizon

Load your own tables with :func:`propagon.params.load` (``.json`` or ``.conf``)
or pass a file path straight to :class:`~propagon.Simulation`.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .. import pathloss as _pl
from ..params import LSPS, TO_PROPAGON, ScenarioParameters, load
from .tr38901 import LSP_NAMES, LinkParams, Scenario

# Propagon LSP order (SF, K, DS, ASD, ASA, ZSD, ZSA) -> table names
_TABLE = {v: k for k, v in TO_PROPAGON.items()}


def _los_law(name):
    from .tr38901 import SCENARIOS
    sc = SCENARIOS[name]()
    return sc.los_probability


class GenericScenario(Scenario):
    """A scenario defined by parameter tables.

    Parameters
    ----------
    tables: dict ``{"LOS": ScenarioParameters, "NLOS": ..., "O2I": ...}`` (any
        subset), a single :class:`ScenarioParameters` (one state; its state is
        taken from ``state`` or guessed from ``KF_mu``) or a path to a table file.
    los_probability: ``None`` (only one outdoor table, or 0.5 when both are
        given), a probability, the name of a built-in scenario whose TR 38.901
        LOS law to use (``"UMa"``, ``"UMi"``, ``"RMa"``, ``"InH"``...) or a
        callable ``f(d2d_out, h_ut, h_bs) -> p``.
    name, h_bs_default, indoor, los_corr_dist, r_min_scatterer: scenario metadata.
    fc_range: ``(min, max)`` GHz validity (outside: ExtrapolationWarning).
    """

    def __init__(self, tables, los_probability=None, name: str | None = None,
                 h_bs_default: float = 25.0, indoor: bool = False,
                 los_corr_dist: float | None = None, r_min_scatterer: float = 1.0,
                 fc_range=(0.5, 1000.0), state: str | None = None):
        if isinstance(tables, (str, Path)):
            tables = load(tables)
        if isinstance(tables, ScenarioParameters):
            st = state or ("LOS" if tables.get("KF_mu") > -np.inf else "NLOS")
            tables = {st: tables}
        self.tables = {k.upper(): v for k, v in tables.items()}
        bad = set(self.tables) - {"LOS", "NLOS", "O2I"}
        if bad:
            raise ValueError(f"table states must be LOS, NLOS or O2I, not {sorted(bad)}")
        if not ({"LOS", "NLOS"} & set(self.tables)):
            raise ValueError("give at least a LOS or an NLOS table")
        first = next(iter(self.tables.values()))
        self.name = name or first.name
        self.h_bs_default = h_bs_default
        self.indoor = indoor
        self.r_min_scatterer = r_min_scatterer
        self.fc_max_lsp = self.fc_max_pl = float(fc_range[1])
        self.fc_min = float(fc_range[0])
        if isinstance(los_probability, str):
            los_probability = _los_law(los_probability)
        self._p_los = los_probability
        lam = [t.get("SC_lambda") for t in self.tables.values() if t.get("SC_lambda")]
        self.los_corr_dist = float(los_corr_dist or (min(lam) if lam else 50.0))
        self.o2i_corr_dist = self.los_corr_dist
        self.cluster_range = {}
        self.release = 19
        if any(t.get("PL_model") == "satellite" for t in self.tables.values()):
            from .tr38811 import NTN
            self.slant_path = True      # gases on the slant path (PL_usePLa), not per metre
            self.faraday = True
            self.o2i_mode = "bel"       # indoor users: building entry loss (TR 38.811 6.6.3)
            self.entry_loss = NTN().entry_loss

    # ------------------------------------------------------------------ #
    def table(self, state: str) -> ScenarioParameters:
        if state in self.tables:
            return self.tables[state]
        if state == "O2I":
            return self.tables.get("NLOS", self.tables.get("LOS"))
        return self.tables["LOS" if "LOS" in self.tables else "NLOS"]

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        shape = np.broadcast(np.asarray(d2d_out), np.asarray(h_ut)).shape
        p = self._p_los
        if p is None:
            if "LOS" in self.tables and "NLOS" not in self.tables:
                p = 1.0
            elif "NLOS" in self.tables and "LOS" not in self.tables:
                p = 0.0
            else:
                p = 0.5
        if callable(p):
            return np.clip(np.asarray(p(d2d_out, h_ut, h_bs), dtype=float), 0.0, 1.0)
        return np.full(shape, float(p))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d2d = np.asarray(d2d, dtype=float)
        d3d = np.asarray(d3d, dtype=float)
        h_bs = np.asarray(h_bs, dtype=float)
        h_ut = np.asarray(h_ut, dtype=float)
        los = np.asarray(los, dtype=bool)
        shape = np.broadcast(d2d, d3d, h_bs, h_ut, los).shape
        el = np.maximum(np.arctan2(h_bs - h_ut, np.maximum(d2d, 1e-3)), 1e-3)
        out_pl, out_sf = np.zeros(shape), np.zeros(shape)
        for st, mask in (("LOS", los), ("NLOS", ~los)):
            if not np.any(mask):
                continue
            tab = self.table(st)
            pl, sf_o = _pl.evaluate(tab.pathloss, d2d, d3d, h_bs, h_ut, fc, el)
            if sf_o is None:
                _, sf_o = tab.lsp_moments("SF", fc, np.broadcast_to(d2d, shape),
                                          np.broadcast_to(h_bs, shape),
                                          np.broadcast_to(el, shape))
            m = np.broadcast_to(mask, shape)
            out_pl = np.where(m, np.broadcast_to(pl, shape), out_pl)
            out_sf = np.where(m, np.broadcast_to(sf_o, shape), out_sf)
        if out_pl.ndim == 0:
            return float(out_pl), float(out_sf)
        return out_pl, out_sf

    def params(self, state, fc, d2d, h_ut, h_bs) -> LinkParams:
        return link_params(self.table(state), state, fc, d2d, h_ut, h_bs)

    def __repr__(self):
        return f"<GenericScenario {self.name} {sorted(self.tables)}>"


def link_params(tab: ScenarioParameters, state: str, fc: float, d2d: float, h_ut: float,
                h_bs: float) -> LinkParams:
    """Evaluate a parameter table into Propagon's per-link :class:`LinkParams`."""
    el = max(math.atan2(h_bs - h_ut, max(d2d, 1e-3)), 1e-3)
    if tab.get("PL_model") == "satellite":      # distance terms use the slant range
        d2d = math.hypot(d2d, h_bs - h_ut)
    mu, sigma = {}, {}
    for n in LSP_NAMES:
        m, s = tab.lsp_moments(_TABLE[n], fc, d2d, h_bs, el)
        if n == "K" and state != "LOS":
            m, s = -np.inf, 0.0
        if n != "SF":
            mu[n] = m
        sigma[n] = s
    xpr_mu, xpr_sigma = tab.lsp_moments("XPR", fc, d2d, h_bs, el)
    names = [_TABLE[n] for n in LSP_NAMES]
    corr = tab.correlation(names)
    corr_dist = {n: max(tab.decorrelation(_TABLE[n]), 1e-3) for n in LSP_NAMES}
    n_cl = int(tab.get("NumClusters"))
    los_only = state == "LOS" and (n_cl <= 1 or mu["K"] == np.inf)
    c_zsd = tab.get("PerClusterES_D")
    return LinkParams(
        state=state, mu=mu, sigma=sigma, corr=corr, corr_dist=corr_dist,
        r_tau=float(tab.get("r_DS")), xpr_mu=float(xpr_mu), xpr_sigma=float(xpr_sigma),
        n_clusters=0 if los_only else n_cl, n_rays=int(tab.get("NumSubPaths")),
        c_ds=tab.cluster_ds(fc), c_asd=float(tab.get("PerClusterAS_D")),
        c_asa=float(tab.get("PerClusterAS_A")), c_zsa=float(tab.get("PerClusterES_A")),
        zeta=float(tab.get("LNS_ksi")), zod_offset=float(tab.get("ES_D_offset", 0.0) or 0.0),
        extra=dict(c_zsd=None if c_zsd is None else float(c_zsd), table=tab.name,
                   xpr_corr=tab.correlation(tuple(LSPS))[:, -1].tolist(),
                   xpr_lambda=tab.decorrelation("XPR"), sc_lambda=float(tab.get("SC_lambda")),
                   subpath_method=tab.get("SubpathMethod"),
                   matched=tab.get("PL_model") == "satellite"),
    )


# --------------------------------------------------------------------------- #
# Built-in utility tables
# --------------------------------------------------------------------------- #

def _freespace():
    return ScenarioParameters(dict(
        ShortName="FS", NumClusters=1, KF_mu=math.inf, SF_sigma=0.0, SC_lambda=0.0,
        PL_model="logdist", PL_A=20.0, PL_B=20 * math.log10(4e9 * math.pi / 299_792_458.0), PL_C=20.0),
        name="Freespace", source="Friis free-space loss, 20 lg(4 pi d f / c)")


def _losonly():
    return ScenarioParameters(dict(
        ShortName="LOS", NumClusters=1, KF_mu=math.inf, SF_sigma=0.0,
        PL_model="constant", PL_A=0.0), name="LOSonly", source="unit-gain LOS path")


def _null():
    return ScenarioParameters(dict(
        ShortName="NULL", NumClusters=1, KF_mu=math.inf, SF_sigma=0.0,
        PL_model="constant", PL_A=math.inf), name="Null", source="no channel")


def _tworay():
    t = _freespace()
    t.values.update(ShortName="2R", GR_enabled=1)
    t.name, t.source = "TwoRayGR", "free-space LOS path plus the TR 38.901 Sec. 7.6.8 ground reflection"
    return t


UTILITY = {"Freespace": _freespace, "LOSonly": _losonly, "Null": _null, "TwoRayGR": _tworay}


def utility_scenario(name: str) -> GenericScenario:
    """One of the utility scenarios (always LOS) by name, as a :class:`GenericScenario`."""
    tab = UTILITY[name]()
    return GenericScenario({"LOS": tab}, los_probability=1.0, name=name, r_min_scatterer=1.0)


def from_file(path, **kw) -> GenericScenario:
    """Scenario from a ``.json``/``.conf`` table, or a directory/list of LOS/NLOS/O2I tables.

    A list is split by file name: names containing ``NLOS`` go to NLOS, ``O2I``
    to O2I, other names to LOS.
    """
    if isinstance(path, (list, tuple)):
        tabs = {}
        for p in path:
            stem = Path(p).stem.upper()
            st = "O2I" if "O2I" in stem else ("NLOS" if "NLOS" in stem else "LOS")
            tabs[st] = load(p)
        return GenericScenario(tabs, **kw)
    return GenericScenario(load(path), **kw)


# --------------------------------------------------------------------------- #
# Bundled parameter tables (propagon/data/scenarios)
# --------------------------------------------------------------------------- #

TABLE_DIR = Path(__file__).resolve().parents[1] / "data" / "scenarios"
# default LOS-probability law for bundled families
_FAMILY_LOS = {"UMa": "UMa", "UMi": "UMi", "Indoor": "InH", "RMa": "RMa", "Industrial": "InF-SL"}
_FAMILY_META = {"UMa": dict(h_bs_default=25.0, r_min_scatterer=10.0),
                "UMi": dict(h_bs_default=10.0, r_min_scatterer=5.0),
                "Indoor": dict(h_bs_default=3.0, r_min_scatterer=1.0, indoor=True),
                "Industrial": dict(h_bs_default=2.0, r_min_scatterer=1.0, indoor=True,
                                   fc_range=(2.0, 6.0))}


def list_tables() -> list:
    """Names of the bundled parameter tables."""
    return sorted(p.stem for p in TABLE_DIR.glob("*.json"))


def list_families() -> list:
    """Bundled scenario families (table names without the _LOS/_NLOS/_O2I suffix)."""
    fams = set()
    for n in list_tables():
        fams.add(n.rsplit("_", 1)[0])
    return sorted(fams)


def bundled_table(name: str) -> ScenarioParameters:
    """One bundled table, e.g. ``"3GPP_38.901_UMa_LOS"``."""
    p = TABLE_DIR / f"{name}.json"
    if not p.exists():
        raise ValueError(f"no bundled table {name!r}; choose from {list_tables()}")
    return load(p)


def bundled_scenario(family: str, los_probability=None, **kw) -> GenericScenario:
    """Scenario from a bundled family, e.g. ``"3GPP_38.901_UMa"`` (LOS, NLOS and O2I tables)."""
    tabs = {}
    for st in ("LOS", "NLOS", "O2I"):
        p = TABLE_DIR / f"{family}_{st}.json"
        if p.exists():
            tabs[st] = load(p)
    if not tabs:
        raise ValueError(f"no bundled family {family!r}; choose from {list_families()}")
    short = family.rsplit("_", 1)[-1]
    if los_probability is None and len(tabs) > 1:
        if "_NTN_" in family:           # TR 38.811 Table 6.6.1-1, by elevation
            los_probability = _los_law(f"NTN-{short}")
        elif short in _FAMILY_LOS:
            los_probability = _FAMILY_LOS[short]
    meta = dict(h_bs_default=600e3, r_min_scatterer=5.0) if "_NTN_" in family else \
        dict(_FAMILY_META.get(short, {}))
    meta.update(kw)
    sc = GenericScenario(tabs, los_probability=los_probability, name=family, **meta)
    sc.o2i_zsd_by_los = "O2I" in tabs and "38.901" in family     # Table 7.5-6 Note 5
    return sc
