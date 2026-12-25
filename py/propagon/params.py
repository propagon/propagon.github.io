"""Scenario parameter tables.

A :class:`ScenarioParameters` object describes one propagation condition
(for example "urban macro, LOS") by a flat table of named parameters, the
representation used by table-driven geometry-based stochastic channel models
(WINNER, 3GPP TR 36.873 / 38.901 Sec. 7.5, mmMAGIC, QuaDRiGa). With it a user
can define, edit, load and save new environments without writing code.

Large-scale parameters (LSPs) and their units
---------------------------------------------
=======  ===========  =========================================
key      unit         meaning
=======  ===========  =========================================
``DS``   log10(s)     RMS delay spread
``KF``   dB           Ricean K-factor
``SF``   dB           shadow fading (``SF_sigma`` only)
``AS_D`` log10(deg)   azimuth spread of departure (ASD)
``AS_A`` log10(deg)   azimuth spread of arrival (ASA)
``ES_D`` log10(deg)   elevation (zenith) spread of departure (ZSD)
``ES_A`` log10(deg)   elevation (zenith) spread of arrival (ZSA)
``XPR``  dB           cross-polarization ratio
=======  ===========  =========================================

For each LSP ``X`` the median and standard deviation depend on carrier
frequency ``f`` [GHz], 2-D distance ``d`` [m], BS height ``h`` [m] and
elevation ``a`` [rad] of the BS seen from the UT::

    mu    = X_mu    + X_gamma lg(X_omega + f) + X_epsilon lg(d) + X_zeta lg(h) + X_alpha lg(a)
    sigma = X_sigma + X_delta lg(X_omega + f) + X_kappa   lg(d) + X_tau  lg(h) + X_beta  lg(a)

``ES_D`` additionally has a linear distance term ``ES_D_mu_A`` per km and a
floor ``ES_D_mu_min`` (the TR 36.873 / 38.901 ZSD form). ``X_lambda`` [m] is
the decorrelation distance; pair keys such as ``asD_ds`` or ``xpr_kf`` hold
the 28 inter-parameter correlations.

Small-scale (cluster) parameters: ``NumClusters``, ``NumSubPaths``,
``SubpathMethod``, ``r_DS`` (delay proportionality factor), ``LNS_ksi``
(per-cluster shadowing, dB), ``PerClusterDS`` [ns] with ``PerClusterDS_gamma``
[ns per lg GHz] and ``PerClusterDS_min`` [ns], ``PerClusterAS_D``,
``PerClusterAS_A``, ``PerClusterES_D``, ``PerClusterES_A`` [deg].
Feature switches: ``SC_lambda`` (small-scale spatial consistency),
``GR_enabled``/``GR_epsilon`` (ground reflection), ``absTOA_mu``,
``absTOA_sigma``, ``absTOA_lambda`` (absolute time of arrival).
Path loss: ``PL_model`` plus ``PL_<name>`` coefficients
(see :mod:`propagon.pathloss`).

Files
-----
:func:`read_conf` reads the plain ``key = value % comment`` text format that
QuaDRiGa and others use, so users can load parameter files they already
own; :meth:`ScenarioParameters.write_conf` writes the same format and
:meth:`ScenarioParameters.to_json` / :func:`from_json` Propagon's JSON form.
Propagon ships its own tables, built from the cited specifications.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LSPS = ("DS", "KF", "SF", "AS_D", "AS_A", "ES_D", "ES_A", "XPR")
DEP_MU = ("gamma", "epsilon", "zeta", "alpha")       # frequency, distance, height, elevation
DEP_SIGMA = ("delta", "kappa", "tau", "beta")
# Propagon's internal LSP names (scenarios.tr38901.LSP_NAMES order + XPR)
TO_PROPAGON = {"SF": "SF", "KF": "K", "DS": "DS", "AS_D": "ASD", "AS_A": "ASA",
               "ES_D": "ZSD", "ES_A": "ZSA", "XPR": "XPR"}
_CORR_TOKENS = {"ds": "DS", "kf": "KF", "sf": "SF", "asd": "AS_D", "asa": "AS_A",
                "esd": "ES_D", "esa": "ES_A", "xpr": "XPR"}

DEFAULTS = {
    "DS_mu": -7.0, "DS_sigma": 0.0, "KF_mu": -np.inf, "KF_sigma": 0.0, "SF_sigma": 0.0,
    "AS_D_mu": 1.0, "AS_D_sigma": 0.0, "AS_A_mu": 1.5, "AS_A_sigma": 0.0,
    "ES_D_mu": 0.5, "ES_D_sigma": 0.0, "ES_A_mu": 1.0, "ES_A_sigma": 0.0,
    "XPR_mu": 8.0, "XPR_sigma": 0.0,
    "NumClusters": 20, "NumSubPaths": 20, "SubpathMethod": "legacy", "r_DS": 2.3,
    "LNS_ksi": 3.0, "PerClusterDS": 0.0, "PerClusterDS_gamma": 0.0, "PerClusterDS_min": 0.0,
    "PerClusterAS_D": 2.0, "PerClusterAS_A": 15.0, "PerClusterES_D": None,
    "PerClusterES_A": 7.0, "SC_lambda": 0.0, "GR_enabled": 0, "GR_epsilon": 0,
    "absTOA_mu": -100.0, "absTOA_sigma": 0.0, "absTOA_lambda": 0.0,
    "LOS_scatter_radius": 0.0, "PL_model": "logdist",
}
for _x in LSPS:
    DEFAULTS.setdefault(f"{_x}_lambda", 50.0)
    DEFAULTS.setdefault(f"{_x}_omega", 0.0)

# Aliases accepted when reading tables (e.g. older spellings)
ALIASES = {"KF_omega": "KF_omega", "ShortName": "ShortName"}


def _token(s: str) -> str:
    return _CORR_TOKENS[s.lower()]


def corr_key(a: str, b: str) -> str:
    """Canonical correlation key for LSPs ``a`` and ``b`` (``"AS_D"``, ``"DS"``...)."""
    names = {v: k for k, v in _CORR_TOKENS.items()}
    return f"{names[a]}_{names[b]}"


@dataclass
class ScenarioParameters:
    """One parameter table (one propagation condition)."""

    values: dict = field(default_factory=dict)
    name: str = "custom"
    source: str = ""

    def __post_init__(self):
        self.values = dict(self.values)
        self._normalise_corr()

    # -------------------------------------------------------------- access
    def get(self, key, default=None):
        if key in self.values:
            return self.values[key]
        if key in DEFAULTS:
            return DEFAULTS[key]
        return default

    def __getitem__(self, key):
        v = self.get(key, _MISSING)
        if v is _MISSING:
            raise KeyError(key)
        return v

    def __setitem__(self, key, value):
        self.values[key] = value
        self._normalise_corr()

    def copy(self) -> "ScenarioParameters":
        return ScenarioParameters(dict(self.values), self.name, self.source)

    def _normalise_corr(self):
        """Store correlation pairs under one canonical key, case-insensitively."""
        for k in list(self.values):
            parts = k.split("_")
            if len(parts) == 2 and all(p.lower() in _CORR_TOKENS for p in parts):
                a, b = _token(parts[0]), _token(parts[1])
                ck = corr_key(*sorted((a, b), key=LSPS.index))
                v = self.values.pop(k)
                self.values[ck] = v

    # --------------------------------------------------------------- LSPs
    def lsp_moments(self, lsp: str, f_ghz: float, d2d=1.0, h_bs=1.0,
                    elevation_rad=math.pi / 4):
        """Median and standard deviation of one LSP for a link (table units).

        ``d2d``, ``h_bs`` and ``elevation_rad`` may be arrays (broadcast);
        scalars give floats.
        """
        g = self.get
        fmin = g("fc_min_lsp")
        if fmin is not None:
            f_ghz = max(f_ghz, fmin)
        scalar = all(np.ndim(x) == 0 for x in (d2d, h_bs, elevation_rad))
        lf = math.log10(max(g(f"{lsp}_omega") + f_ghz, 1e-9))
        d2d = np.asarray(d2d, dtype=float)
        ld = np.log10(np.maximum(d2d, 1e-3))
        lh = np.log10(np.maximum(np.asarray(h_bs, dtype=float), 1e-3))
        la = np.log10(np.maximum(np.asarray(elevation_rad, dtype=float), 1e-3))
        mu0 = g(f"{lsp}_mu", 0.0) if lsp != "SF" else 0.0
        if np.isfinite(mu0):
            mu = (mu0 + g(f"{lsp}_gamma", 0.0) * lf + g(f"{lsp}_epsilon", 0.0) * ld
                  + g(f"{lsp}_zeta", 0.0) * lh + g(f"{lsp}_alpha", 0.0) * la)
        else:
            mu = np.full(np.broadcast(ld, lh, la).shape, mu0)
        if lsp == "ES_D":
            mu = mu + g("ES_D_mu_A", 0.0) * d2d / 1000.0
            if g("ES_D_mu_min") is not None:
                mu = np.maximum(mu, g("ES_D_mu_min"))
        sigma = (g(f"{lsp}_sigma", 0.0) + g(f"{lsp}_delta", 0.0) * lf
                 + g(f"{lsp}_kappa", 0.0) * ld + g(f"{lsp}_tau", 0.0) * lh
                 + g(f"{lsp}_beta", 0.0) * la)
        sigma = np.maximum(sigma, 0.0)
        if scalar:
            return float(mu), float(sigma)
        return np.broadcast_arrays(mu, sigma)

    def correlation(self, lsps=LSPS) -> np.ndarray:
        """Inter-parameter correlation matrix for ``lsps`` (symmetric, unit diagonal)."""
        m = np.eye(len(lsps))
        for i, a in enumerate(lsps):
            for j, b in enumerate(lsps):
                if j <= i:
                    continue
                key = corr_key(*sorted((a, b), key=LSPS.index))
                v = float(self.values.get(key, 0.0))
                m[i, j] = m[j, i] = v
        return m

    def decorrelation(self, lsp: str) -> float:
        return float(self.get(f"{lsp}_lambda"))

    def cluster_ds(self, f_ghz: float) -> float:
        """Intra-cluster delay spread [s]."""
        c = self.get("PerClusterDS", 0.0) + self.get("PerClusterDS_gamma", 0.0) * math.log10(f_ghz)
        return max(c, self.get("PerClusterDS_min", 0.0)) * 1e-9

    @property
    def pathloss(self) -> dict:
        """Path-loss model and coefficients (``PL_model`` and ``PL_*`` keys)."""
        p = {"model": self.get("PL_model")}
        for k, v in self.values.items():
            if k.startswith("PL_") and k != "PL_model":
                p[k[3:]] = v
        return p

    # ---------------------------------------------------------------- I/O
    def to_dict(self) -> dict:
        return {"name": self.name, "source": self.source, "parameters": _jsonable(self.values)}

    def to_json(self, path=None, indent: int = 1) -> str:
        s = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(s, encoding="utf-8")
        return s

    def write_conf(self, path=None, write_defaults: bool = False, reference: str | None = None,
                   valid_range=None) -> str:
        """Write the table in ``key = value % comment`` text form.

        ``valid_range`` may give ``{"f_GHz": (lo, hi), "d_m": (lo, hi), "h_BS": ...,
        "h_UT": ...}`` which is written as comments.
        """
        lines = [f"% Propagon scenario parameters: {self.name}"]
        if reference or self.source:
            lines.append(f"% See: {reference or self.source}")
        for k, (lo, hi) in (valid_range or {}).items():
            lines.append(f"% Valid range {k}: {lo} to {hi}")
        vals = dict(DEFAULTS) if write_defaults else {}
        vals.update(self.values)
        for k in sorted(vals, key=_conf_order):
            v = vals[k]
            if v is None:
                continue
            lines.append(f"{k:<22}= {_fmt(v)}")
        s = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(s, encoding="utf-8")
        return s


_MISSING = object()


def _conf_order(k):
    head = k.split("_")[0]
    order = ["ShortName", "DS", "KF", "SF", "AS", "ES", "XPR"]
    return (order.index(head) if head in order else len(order), k)


def _fmt(v):
    if isinstance(v, str):
        return v
    if isinstance(v, complex):
        return f"{v.real:g}{v.imag:+g}j"
    if isinstance(v, float) and math.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return f"{v:g}" if isinstance(v, float) else str(v)


def _jsonable(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, complex):
            out[k] = {"real": v.real, "imag": v.imag}
        elif isinstance(v, float) and not math.isfinite(v):
            out[k] = "Inf" if v > 0 else ("-Inf" if v < 0 else "NaN")
        elif isinstance(v, np.generic):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def _parse_value(s: str):
    s = s.strip().rstrip(";").strip()
    if not s:
        return None
    low = s.lower()
    if low in ("inf", "+inf"):
        return math.inf
    if low == "-inf":
        return -math.inf
    if low == "nan":
        return math.nan
    try:
        if re.fullmatch(r"[-+]?\d+", s):
            return int(s)
        return float(s)
    except ValueError:
        pass
    try:
        c = complex(s.replace(" ", "").replace("i", "j"))
        return c
    except ValueError:
        return s


def parse_conf(text: str, name: str = "custom") -> ScenarioParameters:
    """Parse ``key = value % comment`` text into :class:`ScenarioParameters`."""
    vals, source = {}, ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("%") or line.startswith("#"):
            m = re.match(r"[%#]\s*See:\s*(.*)", line)
            if m and not source:
                source = m.group(1).strip()
            continue
        if "=" not in line:
            continue
        key, rest = line.split("=", 1)
        val = re.split(r"\s%|\s#|^%|^#", rest.strip(), maxsplit=1)[0]
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", key):
            continue
        vals[ALIASES.get(key, key)] = _parse_value(val)
    return ScenarioParameters(vals, name=name, source=source)


def read_conf(path) -> ScenarioParameters:
    """Read a parameter file in ``key = value % comment`` text form."""
    p = Path(path)
    return parse_conf(p.read_text(errors="replace", encoding="utf-8"), name=p.stem)


def from_json(src) -> ScenarioParameters:
    """Load parameters from a JSON string, path or dict written by :meth:`to_json`."""
    if isinstance(src, dict):
        d = src
    else:
        s = str(src)
        d = json.loads(Path(s).read_text(encoding="utf-8") if not s.lstrip().startswith("{") else s)
    vals = {}
    for k, v in d.get("parameters", {}).items():
        if isinstance(v, dict) and set(v) == {"real", "imag"}:
            v = complex(v["real"], v["imag"])
        elif v in ("Inf", "-Inf", "NaN"):
            v = {"Inf": math.inf, "-Inf": -math.inf, "NaN": math.nan}[v]
        vals[k] = v
    return ScenarioParameters(vals, name=d.get("name", "custom"), source=d.get("source", ""))


def load(path) -> ScenarioParameters:
    """Load a ``.json`` or ``.conf`` parameter file."""
    p = Path(path)
    return from_json(p) if p.suffix.lower() == ".json" else read_conf(p)
