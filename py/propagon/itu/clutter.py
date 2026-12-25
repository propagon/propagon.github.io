"""Statistical end corrections: clutter loss (Rec. ITU-R P.2108-2) and
building entry loss (Rec. ITU-R P.2109-2). Written from the text of the
Recommendations; coefficients in ``data/itu_statistical.json`` are read from
the official PDFs by ``tools/extract_itu_statistical.py``."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .path_profile import knife_edge

__all__ = ["clutter_height_gain", "clutter_loss_terrestrial", "clutter_loss_slant", "slant_clutter_probabilities",
           "building_entry_loss"]

#: Table 3 of P.2108-2: representative clutter height [m] and method
_HEIGHT_GAIN = {"water": (10.0, "b"), "open": (10.0, "b"), "suburban": (10.0, "a"), "urban": (15.0, "a"),
                "forest": (15.0, "a"), "dense-urban": (20.0, "a")}


@lru_cache(maxsize=1)
def _tables():
    return json.loads((Path(__file__).resolve().parents[1] / "data" / "itu_statistical.json").read_text(encoding="utf-8"))


def _norm_ppf(p):
    from statistics import NormalDist
    nd = NormalDist()
    p = np.asarray(p, float)
    if np.any((p <= 0) | (p >= 1)):
        raise ValueError("probabilities must lie strictly between 0 and 1")
    return np.vectorize(nd.inv_cdf, otypes=[float])(p)


def _probability(percent, size, rng):
    if percent is None:
        u = np.random.default_rng(rng).random(size)
        return np.clip(u, 1e-6, 1 - 1e-6)
    return np.asarray(percent, float) / 100


def clutter_height_gain(fc: float, h: float, clutter: str = "urban", clutter_height: float | None = None,
                        street_width: float = 27.0) -> float:
    """Median loss [dB] of a terminal at height ``h`` [m] below the clutter,
    P.2108-2 Sec. 3.1 (30 MHz to 3 GHz): add it to a loss computed to the top
    of the clutter. ``clutter``: ``"water"``, ``"open"``, ``"suburban"``,
    ``"urban"``, ``"forest"`` or ``"dense-urban"``."""
    f = fc / 1e9
    if not 0.03 <= f <= 3:
        raise ValueError("P.2108-2 Sec. 3.1 is valid from 30 MHz to 3 GHz")
    R, method = _HEIGHT_GAIN[clutter]
    R = R if clutter_height is None else float(clutter_height)
    if h >= R:
        return 0.0
    if method == "b":
        return -(21.8 + 6.2 * math.log10(f)) * math.log10(h / R)                      # (2b)
    dif = R - h
    nu = 0.342 * math.sqrt(f) * math.sqrt(dif * math.degrees(math.atan(dif / street_width)))
    return float(knife_edge(nu)) - 6.03                                               # (2a)


def clutter_loss_terrestrial(fc: float, distance_m, percent=50.0, size=None, rng=None):
    """Clutter loss [dB] at one end of a path near the ground in urban and
    suburban areas, not exceeded for ``percent`` of locations, P.2108-2
    Sec. 3.2 (0.5 to 67 GHz, from 250 m). ``percent=None`` draws ``size``
    random locations."""
    f = fc / 1e9
    if not 0.5 <= f <= 67:
        raise ValueError("P.2108-2 Sec. 3.2 is valid from 0.5 to 67 GHz")
    d = np.minimum(np.asarray(distance_m, float) / 1000, 2.0)                          # (6)
    if np.any(d < 0.25):
        raise ValueError("P.2108-2 Sec. 3.2 needs paths of at least 250 m")
    size = np.shape(distance_m) if size is None else size
    q = _norm_ppf(_probability(percent, size, rng))
    Ll = -2 * math.log10(10 ** (-5 * math.log10(f) - 12.5) + 10 ** -16.5)             # (4a)
    Ls = 32.98 + 23.9 * np.log10(d) + 3 * math.log10(f)                               # (5a)
    a, b = 10 ** (-0.2 * Ll), 10 ** (-0.2 * Ls)
    sig = np.sqrt((16 * a + 36 * b) / (a + b))                                        # (3b)
    return -5 * np.log10(a + b) + sig * q                                             # (3a)


def slant_clutter_probabilities(fc: float, elevation_deg, h: float = 1.5, scenario: str = "mid-rise"):
    """Probabilities [%] of line of sight and of Fresnel-clear line of sight
    from a terminal at height ``h`` [m] in clutter towards ``elevation_deg``,
    P.2108-2 eqs. (7)-(11). ``scenario``: ``"low-rise"``, ``"mid-rise"`` or
    ``"high-rise"`` (median building height up to 8 m, 8 to 20 m, above 20 m)."""
    f = fc / 1e9
    t = _tables()["P.2108-2"]
    th = np.asarray(elevation_deg, float)
    los, fc_ = t["los"][scenario], t["fresnel"][scenario]

    def ramp(k, c, v):
        return np.maximum(0.0, v * (1 - np.exp(-k * (th + c) / 90)) / (1 - math.exp(-k * (90 + c) / 90)))
    k = ((h + los["ak"]) / los["bk"]) ** los["ck"]                                     # (8)
    p_los = ramp(k, los["aC"] * h + los["bC"], min(los["aV"] * h + los["bV"], 100.0))
    k2 = fc_["ak"] * math.exp(fc_["bk"] * h)                                           # (10)
    c2 = ((f * 1e9) ** fc_["ac"] + fc_["bc1"] * math.exp(fc_["bc2"] * h)
          + fc_["bc3"] * math.exp(fc_["bc4"] * h) + fc_["cc"])
    v2 = min(fc_["aV"] * h + fc_["bV"], 0.0) * f ** -0.55 + 100
    return p_los, p_los * ramp(k2, c2, v2) / 100                                       # (11)


def clutter_loss_slant(fc: float, elevation_deg: float, percent=50.0, h: float = 1.5, scenario: str = "mid-rise",
                       size=None, rng=None):
    """Clutter loss [dB] between a terminal in clutter and a satellite or
    aircraft at ``elevation_deg``, not exceeded for ``percent`` of locations,
    P.2108-2 Sec. 3.3 (0.5 to 100 GHz). ``percent=None`` draws ``size``
    random locations."""
    f = fc / 1e9
    if not 0.5 <= f <= 100:
        raise ValueError("P.2108-2 Sec. 3.3 is valid from 0.5 to 100 GHz")
    t = _tables()["P.2108-2"]
    p = 100 * _probability(percent, size, rng)
    p_los, p_clear = (float(x) for x in slant_clutter_probabilities(fc, elevation_deg, h, scenario))
    n, c = t["nlos"], t["clear"]
    w = math.log(1 + (90 - elevation_deg) / 90)
    mu = n["a1"] + n["b1"] * w + f ** n["g1"]                                         # (13)
    sig = n["a2"] + n["b2"] * w + f ** n["g2"]
    p = np.asarray(p, float)
    x = np.clip(p / max(p_clear, 1e-9), 0, 1)
    clear = c["t1"] * np.exp(c["t2"] * x) + c["s1"] * np.exp(c["s2"] * x)              # (15)
    part = 6 * (p - p_clear) / max(p_los - p_clear, 1e-9)                              # (14)
    P = np.clip((p - p_los) / max(100 - p_los, 1e-9), 1e-9, 1 - 1e-9)
    nlos = np.maximum(mu + sig * _norm_ppf(P), 6.0)                                    # (12)
    out = np.where(p <= p_clear, clear, np.where(p <= p_los, part, nlos))
    return out if out.ndim else float(out)


def building_entry_loss(fc: float, percent=50.0, building: str = "traditional", elevation_deg: float = 0.0,
                        size=None, rng=None):
    """Building entry loss [dB] not exceeded with probability ``percent``
    [%], P.2109-2 (80 MHz to 100 GHz). ``building``: ``"traditional"`` or
    ``"thermally-efficient"``; ``elevation_deg`` of the path at the facade.
    ``percent=None`` draws ``size`` random indoor locations."""
    f = fc / 1e9
    if not 0.08 <= f <= 100:
        raise ValueError("P.2109-2 is valid from 80 MHz to 100 GHz")
    c = _tables()["P.2109-2"][building]
    lf = math.log10(f)
    q = _norm_ppf(_probability(percent, size, rng))
    mu1 = c["r"] + c["s"] * lf + c["t"] * lf ** 2 + 0.212 * abs(elevation_deg)         # (5), (9), (10)
    A = q * (c["u"] + c["v"] * lf) + mu1
    B = q * (c["y"] + c["z"] * lf) + c["w"] + c["x"] * lf
    out = 10 * np.log10(10 ** (0.1 * A) + 10 ** (0.1 * B) + 10 ** -0.3)                # (1)
    return out if out.ndim else float(out)
