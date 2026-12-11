"""Atmospheric gaseous absorption (Recommendation ITU-R P.676-12, Annex 1).

Line-by-line specific attenuation of dry air (oxygen) and water vapour, valid
from 1 GHz to 1000 GHz. Above about 100 GHz this loss matters even over short
links: at sea level it is about 15 dB/km at 60 GHz and several dB/km in the
D band (110-170 GHz) on a humid day, and it rises steeply near the water lines
at 183 and 325 GHz.

Only the spectroscopic line tables are data; the code is our own
implementation of the published equations.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np

STANDARD_ATMOSPHERE = dict(pressure_hpa=1013.25, temperature_k=288.15, humidity_gm3=7.5)


@lru_cache(maxsize=1)
def _lines():
    with open(os.path.join(os.path.dirname(__file__), "data", "p676_lines.json")) as fh:
        d = json.load(fh)
    return np.asarray(d["oxygen"]), np.asarray(d["water"])


def _line_shape(f, fi, df, delta):
    f = f[..., None]
    return f / fi * ((df - delta * (fi - f)) / ((fi - f) ** 2 + df ** 2)
                     + (df - delta * (fi + f)) / ((fi + f) ** 2 + df ** 2))


def specific_attenuation(f_ghz, pressure_hpa=1013.25, temperature_k=288.15, humidity_gm3=7.5,
                         split=False):
    """Specific attenuation in dB/km at frequency ``f_ghz`` (scalar or array).

    ``pressure_hpa`` is the total barometric pressure, ``humidity_gm3`` the
    water-vapour density. With ``split=True`` returns ``(oxygen, water)``.
    """
    f = np.atleast_1d(np.asarray(f_ghz, dtype=float))
    ox, wv = _lines()
    theta = 300.0 / temperature_k
    e = humidity_gm3 * temperature_k / 216.7           # water-vapour partial pressure, hPa
    p = pressure_hpa - e                               # dry-air pressure, hPa

    # oxygen lines
    fo, a1, a2, a3, a4, a5, a6 = ox.T
    S = a1 * 1e-7 * p * theta ** 3 * np.exp(a2 * (1 - theta))
    df = a3 * 1e-4 * (p * theta ** (0.8 - a4) + 1.1 * e * theta)
    df = np.sqrt(df ** 2 + 2.25e-6)
    delta = (a5 + a6 * theta) * 1e-4 * (p + e) * theta ** 0.8
    n_ox = (S * _line_shape(f, fo, df, delta)).sum(-1)

    # dry continuum (Debye spectrum of oxygen and pressure-induced nitrogen)
    d = 5.6e-4 * (p + e) * theta ** 0.8
    n_d = f * p * theta ** 2 * (6.14e-5 / (d * (1 + (f / d) ** 2))
                                + 1.4e-12 * p * theta ** 1.5 / (1 + 1.9e-5 * f ** 1.5))

    # water-vapour lines
    fw, b1, b2, b3, b4, b5, b6 = wv.T
    S = b1 * 1e-1 * e * theta ** 3.5 * np.exp(b2 * (1 - theta))
    df = b3 * 1e-4 * (p * theta ** b4 + b5 * e * theta ** b6)
    df = 0.535 * df + np.sqrt(0.217 * df ** 2 + 2.1316e-12 * fw ** 2 / theta)
    n_w = (S * _line_shape(f, fw, df, 0.0)).sum(-1)

    g_o = 0.1820 * f * (n_ox + n_d)
    g_w = 0.1820 * f * n_w
    if np.ndim(f_ghz) == 0:
        g_o, g_w = g_o[0], g_w[0]
    return (g_o, g_w) if split else g_o + g_w


def gaseous_loss_db(f_ghz, distance_m, **atmosphere):
    """Absorption loss in dB over a horizontal path of ``distance_m`` metres."""
    return specific_attenuation(f_ghz, **atmosphere) * np.asarray(distance_m, dtype=float) / 1e3
