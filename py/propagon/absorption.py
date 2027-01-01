"""Atmospheric gaseous absorption (Recommendation ITU-R P.676-13, Annex 1).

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
    with open(os.path.join(os.path.dirname(__file__), "data", "p676_lines.json"), encoding="utf-8") as fh:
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


# --------------------------------------------------------------------------- #
# Earth-space paths (ITU-R P.676-13 Annex 1 Sec. 2.2, ITU-R P.835-7 Sec. 1)
# --------------------------------------------------------------------------- #

def reference_atmosphere(h_km, rho0=7.5, h0=2.0):
    """Mean annual global reference atmosphere of ITU-R P.835-7 Sec. 1.

    Returns ``(pressure_hpa, temperature_k, humidity_gm3)`` at geometric
    heights ``h_km`` (0-84 km). Water vapour falls off exponentially with
    scale height ``h0`` km from ``rho0`` g/m^3 at sea level.
    """
    h = np.asarray(h_km, dtype=float)
    hp = 6356.766 * h / (6356.766 + h)  # geopotential height
    # (base height, base temperature, lapse rate K/km) of the seven layers
    layers = [(0, 288.15, -6.5), (11, 216.65, 0.0), (20, 216.65, 1.0), (32, 228.65, 2.8),
              (47, 270.65, 0.0), (51, 270.65, -2.8), (71, 214.65, -2.0)]
    g = 34.1632  # g0 M / R* in K/km
    T = np.empty_like(hp)
    P = np.empty_like(hp)
    p_base = 1013.25
    for i, (hb, tb, lr) in enumerate(layers):
        top = layers[i + 1][0] if i + 1 < len(layers) else 84.852
        m = (hp >= hb) & ((hp < top) if i + 1 < len(layers) else (hp <= top + 1e-9))
        dz = hp[m] - hb
        T[m] = tb + lr * dz
        P[m] = (p_base * np.exp(-g * dz / tb) if lr == 0.0
                else p_base * (tb / (tb + lr * dz)) ** (g / lr))
        dtop = top - hb  # pressure at the top of this layer starts the next one
        p_base = (p_base * np.exp(-g * dtop / tb) if lr == 0.0
                  else p_base * (tb / (tb + lr * dtop)) ** (g / lr))
    return P, T, rho0 * np.exp(-h / h0)


def _gamma_profile(f_ghz, pressure_hpa, temperature_k, humidity_gm3):
    """Specific attenuation (dB/km) at one frequency for arrays of conditions."""
    f = float(f_ghz)
    ox, wv = _lines()
    T = np.asarray(temperature_k, dtype=float)[:, None]
    theta = 300.0 / T
    e = np.asarray(humidity_gm3, dtype=float)[:, None] * T / 216.7
    p = np.asarray(pressure_hpa, dtype=float)[:, None] - e

    def shape(fi, df, delta):
        return f / fi * ((df - delta * (fi - f)) / ((fi - f) ** 2 + df ** 2)
                         + (df - delta * (fi + f)) / ((fi + f) ** 2 + df ** 2))

    fo, a1, a2, a3, a4, a5, a6 = ox.T
    S = a1 * 1e-7 * p * theta ** 3 * np.exp(a2 * (1 - theta))
    df = a3 * 1e-4 * (p * theta ** (0.8 - a4) + 1.1 * e * theta)
    df = np.sqrt(df ** 2 + 2.25e-6)
    delta = (a5 + a6 * theta) * 1e-4 * (p + e) * theta ** 0.8
    n_ox = (S * shape(fo, df, delta)).sum(-1)
    p1, e1, th1 = p[:, 0], e[:, 0], theta[:, 0]
    d = 5.6e-4 * (p1 + e1) * th1 ** 0.8
    n_d = f * p1 * th1 ** 2 * (6.14e-5 / (d * (1 + (f / d) ** 2))
                               + 1.4e-12 * p1 * th1 ** 1.5 / (1 + 1.9e-5 * f ** 1.5))
    fw, b1, b2, b3, b4, b5, b6 = wv.T
    S = b1 * 1e-1 * e * theta ** 3.5 * np.exp(b2 * (1 - theta))
    df = b3 * 1e-4 * (p * theta ** b4 + b5 * e * theta ** b6)
    df = 0.535 * df + np.sqrt(0.217 * df ** 2 + 2.1316e-12 * fw ** 2 / theta)
    n_w = (S * shape(fw, df, 0.0)).sum(-1)
    return 0.1820 * f * (n_ox + n_d + n_w)


@lru_cache(maxsize=256)
def _zenith(f_ghz, rho0, h_station_km):
    # P.676-13 Annex 1 eq. (13): layer thickness grows exponentially from 10 cm
    delta = 1e-4 * np.exp(np.arange(922) / 100.0)
    top = np.cumsum(delta)
    keep = top <= 100.0
    delta, top = delta[keep], top[keep]
    h_mid = h_station_km + top - delta / 2
    h_mid = h_mid[h_mid <= 84.852]
    delta = delta[: h_mid.size]
    P, T, rho = reference_atmosphere(h_mid, rho0=rho0)
    return float((_gamma_profile(f_ghz, P, T, rho) * delta).sum())


def zenith_attenuation_db(f_ghz, humidity_gm3=7.5, station_height_km=0.0):
    """Gaseous attenuation in dB for a vertical path through the whole
    atmosphere (ITU-R P.676-13 Annex 1 Sec. 2.2 with the P.835-7 reference
    atmosphere). TR 38.811 Sec. 6.6.4 uses sea level and 7.5 g/m^3.
    ``humidity_gm3`` is the water vapour at sea level, also for a station
    above it: with the density measured at a station ``h`` km high, pass
    that density times ``exp(h / 2)``."""
    return _zenith(round(float(f_ghz), 9), float(humidity_gm3), float(station_height_km))


def slant_path_loss_db(f_ghz, elevation_deg, humidity_gm3=7.5, station_height_km=0.0):
    """TR 38.811 eq. (6.6-8): zenith attenuation / sin(elevation).
    ``humidity_gm3`` as in :func:`zenith_attenuation_db`: at sea level."""
    el = np.deg2rad(np.asarray(elevation_deg, dtype=float))
    return zenith_attenuation_db(f_ghz, humidity_gm3, station_height_km) / np.sin(el)
