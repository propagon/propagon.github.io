"""Point-to-area prediction from field-strength curves: Recommendation ITU-R
P.1546-6 (30 MHz to 4 GHz, up to 1,000 km). Written from the text of the
Recommendation (step numbers of Annex 6, equations of Annex 5); the curves
themselves are downloaded from ITU-R, see :mod:`propagon.itu.data`."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .data import field_strength_tables
from .path_profile import inverse_ccdf, knife_edge

__all__ = ["p1546", "PointToAreaLoss"]

_K = {100: 1.35, 600: 3.31, 2000: 6.00}


@dataclass
class PointToAreaLoss:
    """Result of :func:`p1546`: ``loss`` [dB] basic transmission loss and
    ``field_strength`` [dB(uV/m)] for 1 kW e.r.p., one value per distance."""
    distance_km: np.ndarray
    loss: np.ndarray
    field_strength: np.ndarray


def _J(nu):
    return float(knife_edge(nu))


def _emax(d, t, sea):
    e = 106.9 - 20 * math.log10(d)                                                    # (2)
    return e + sea * 2.38 * (1 - math.exp(-d / 8.94)) * math.log10(50 / t)            # (1), (3)


def _d06(f, h1, h2):
    h1 = max(h1, 0.0)
    df, dh = 0.0000389 * f * h1 * h2, 4.1 * (math.sqrt(h1) + math.sqrt(h2))
    return max(df * dh / (df + dh), 0.001) if df > 0 else 0.001                       # (41)


def _curve(kind, f, t, d, col):
    T = field_strength_tables()
    return float(np.interp(math.log10(d), np.log10(T["distance"]), T[(kind, f, t)][:, col]))          # (13)


def _nominal(kind, f, t, d, h1):
    """Field strength at a nominal frequency and time for height h1 (Step 8)."""
    H = field_strength_tables()["height"]
    sea = kind != "land"
    if h1 >= 10:
        i = 6 if h1 >= 1200 else int(np.searchsorted(H, h1, "right") - 1)
        a, b = _curve(kind, f, t, d, i), _curve(kind, f, t, d, i + 1)
        e = a + (b - a) * math.log10(h1 / H[i]) / math.log10(H[i + 1] / H[i])         # (8)
        return min(e, _emax(d, t, sea))

    def low(d):
        return _curve(kind, f, t, d, 0), _curve(kind, f, t, d, 1)

    def land_low(d, h):                                                               # (9)
        e10, e20 = low(d)
        cneg = 6.03 - _J(_K[f] * math.degrees(math.atan(10 / 9000)))
        e0 = e10 + 0.5 * (e10 - e20 + cneg)
        return e0 + 0.1 * h * (e10 - e0)
    if not sea:
        if h1 >= 0:
            return land_low(d, h1)
        return land_low(d, 0.0) + 6.03 - _J(_K[f] * math.degrees(math.atan(-h1 / 9000)))      # (12)
    h1 = max(h1, 1.0)
    dh1, d20 = _d06(f, h1, 10), _d06(f, 20, 10)
    if d <= dh1:
        return _emax(d, t, True)                                                      # (11a)

    def mix(x):
        e10, e20 = low(x)
        return e10 + (e20 - e10) * math.log10(h1 / 10) / math.log10(2)
    if d < d20:
        ea, eb = _emax(dh1, t, True), mix(max(d20, 1.0))
        return ea + (eb - ea) * math.log10(d / dh1) / math.log10(d20 / dh1)           # (11b)
    fs = (d - d20) / d
    return mix(d) * (1 - fs) + land_low(d, h1) * fs                                   # (11c)


def _frequency(kind, f, t, d, h1):                                                    # Step 9, Sec. 6
    lo, hi = (100, 600) if f < 600 else (600, 2000)

    def inter(x):
        a = _nominal(kind, lo, t, x, h1)
        if f == lo:
            return a
        b = _nominal(kind, hi, t, x, h1)
        return a + (b - a) * math.log10(f / lo) / math.log10(hi / lo)                 # (14)
    if kind != "land" and f < 100:
        d600, df = _d06(600, h1, 10), _d06(f, h1, 10)
        if d < d600:
            if d <= df:
                return _emax(d, t, True)
            a, b = _emax(df, t, True), inter(d600)
            return a + (b - a) * math.log10(d / df) / math.log10(d600 / df)           # (15)
    e = inter(d)
    return min(e, _emax(d, t, kind != "land")) if f > 2000 else e


def _time(kind, f, t, d, h1):                                                         # Step 10, Sec. 7
    if t in (1, 10, 50):
        return _frequency(kind, f, int(t), d, h1)
    a, b = (1, 10) if t < 10 else (10, 50)
    q, qa, qb = (inverse_ccdf(x / 100) for x in (t, a, b))
    return (_frequency(kind, f, b, d, h1) * (qa - q) + _frequency(kind, f, a, d, h1) * (q - qb)) / (qa - qb)


def _rx_height(f, d, h1, h2, R2, clutter, sea_rx):                                    # Sec. 9
    kh2 = 3.2 + 6.2 * math.log10(f)
    if sea_rx:
        full = kh2 * math.log10(h2 / 10)
        d10 = _d06(f, h1, 10)
        if h2 >= 10 or d >= d10:
            return full
        dh2 = _d06(f, h1, h2)
        return 0.0 if d <= dh2 else full * math.log10(d / dh2) / math.log10(d10 / dh2)       # (29)
    if clutter in ("urban", "dense-urban", "suburban", "forest"):
        r = max((1000 * d * R2 - 15 * h1) / (1000 * d - 15), 1.0)                     # (27)
        if h2 < r:
            dif = r - h2
            c = 6.03 - _J(0.0108 * math.sqrt(f) * math.sqrt(dif * math.degrees(math.atan(dif / 27))))        # (28a)
        else:
            c = kh2 * math.log10(h2 / r)                                              # (28b)
        return c - (kh2 * math.log10(10 / r) if r < 10 else 0.0)
    return kh2 * math.log10(h2 / 10)


def _tx_clutter(f, ha, R1):                                                           # Sec. 10
    dif = ha - R1
    nu = 0.0108 * math.sqrt(f) * math.sqrt(dif * math.degrees(math.atan(dif / 27)))
    return -_J(nu if R1 >= ha else -nu)


def p1546(distance_km, fc: float, h_tx: float, h_rx: float = 10.0, time: float = 50.0, locations: float = 50.0,
          path: str = "land", sea_fraction: float | None = None, clutter: str = "open", clutter_height=None,
          h_eff: float | None = None, tx_clutter_height: float | None = None, clearance_angle: float | None = None,
          sigma_loc: float | None = None, resolution: float = 100.0) -> PointToAreaLoss:
    """Field strength and basic transmission loss without a terrain profile,
    Recommendation ITU-R P.1546-6.

    Parameters
    ----------
    distance_km : float or array
        Horizontal distance, up to 1,000 km.
    fc : float
        Carrier frequency [Hz], 30 MHz to 4 GHz.
    h_tx, h_rx : float
        Antenna heights above ground [m].
    time, locations : float
        Percentages of time (1 to 50) and of locations (1 to 99) for which the
        field strength is exceeded.
    path : str
        ``"land"``, ``"cold sea"`` or ``"warm sea"``; with ``sea_fraction``
        the sea part of a mixed path.
    clutter : str
        Surroundings of the receiver: ``"open"``, ``"suburban"``, ``"urban"``,
        ``"forest"``, ``"dense-urban"`` or ``"sea"``; ``clutter_height`` [m]
        replaces the default height (10, 15, 15, 20 m).
    h_eff : float, optional
        Height of the transmitter over the average terrain between 3 and
        15 km (default: ``h_tx``); may be negative.
    tx_clutter_height : float, optional
        Clutter height around the transmitter [m].
    clearance_angle : float, optional
        Terrain clearance angle at the receiver [deg].
    """
    f, t = fc / 1e6, float(time)
    if not 30 <= f <= 4000:
        raise ValueError("ITU-R P.1546-6 is valid from 30 MHz to 4 GHz")
    if not 1 <= t <= 50 or not 1 <= locations <= 99:
        raise ValueError("time must lie in 1..50 % and locations in 1..99 %")
    if path not in ("land", "cold sea", "warm sea"):
        raise ValueError('path must be "land", "cold sea" or "warm sea"')
    w = (0.0 if path == "land" else 1.0) if sea_fraction is None else float(sea_fraction)
    sea = path if path != "land" else "cold sea"
    R2 = clutter_height or {"open": 10.0, "suburban": 10.0, "urban": 15.0, "forest": 15.0, "dense-urban": 20.0,
                            "sea": 10.0}[clutter]
    heff = h_tx if h_eff is None else float(h_eff)
    sea_rx = clutter == "sea" or (w == 1.0 and clutter == "open")
    if sigma_loc is None:
        sigma_loc = 0.0 if sea_rx else (0.024 * f / 1000 + 0.52) * resolution ** 0.28               # (34)

    def field(d):
        if w == 1.0:
            h1 = h_tx
        elif d < 15:
            h1 = h_tx + (heff - h_tx) * max(d - 3, 0) / 12                            # (4), (5)
        else:
            h1 = heff
        if h1 > 3000:
            raise ValueError("ITU-R P.1546-6 is not valid for effective heights above 3,000 m")
        land = _time("land", f, t, d, h1) if w < 1 else 0.0
        if w == 0:
            e = land
        else:
            es = _time(sea, f, t, d, max(h1, 3.0) if w < 1 else h1)
            a = (1 - (1 - w) ** (2 / 3)) ** max(1.0, 1 + (es - land) / 40) if w < 1 else 1.0          # (18)-(21)
            e = (1 - a) * land + a * es                                               # (17)
        if clearance_angle is not None and not sea_rx:                                # (32)
            th = min(max(clearance_angle, 0.55), 40.0)
            e += _J(0.036 * math.sqrt(f)) - _J(0.065 * th * math.sqrt(f))
        if clearance_angle is not None:                                               # Step 13, (35), (36)
            eff = math.degrees(math.atan(-h1 / 9000)) if h1 < 0 else 0.0
            ths = max(180 * d / (math.pi * 4 / 3 * 6370) + eff + clearance_angle, 0.0)
            lf = 5 * math.log10(f) - 2.5 * (math.log10(f) - 3.3) ** 2
            gt = 10.1 * (-math.log10(0.02 * t)) ** 0.7 if t < 50 else 0.0
            e = max(e, 24.4 - 20 * math.log10(d) - 10 * ths - lf + 0.15 * 325 + gt)
        e += _rx_height(f, d, h1, h_rx, R2, clutter, sea_rx)
        if tx_clutter_height is not None:
            e += _tx_clutter(f, h_tx, tx_clutter_height)
        return e + 20 * math.log10(d / slope(d))                                      # (37)

    def slope(d):
        return math.hypot(d, (h_tx - h_rx) / 1000)

    dd = np.atleast_1d(np.asarray(distance_km, float))
    if np.any(dd > 1000) or np.any(dd <= 0):
        raise ValueError("distances must lie in 0..1,000 km")
    out = []
    e1 = field(1.0) if np.any(dd < 1) else None
    for d in dd:
        if d >= 1:
            e = field(d)
        elif d <= 0.04:
            e = 106.9 - 20 * math.log10(slope(d))                                     # (38a)
        else:
            s0, s1 = slope(0.04), slope(1.0)
            e0 = 106.9 - 20 * math.log10(s0)
            e = e0 + (e1 - e0) * math.log10(slope(d) / s0) / math.log10(s1 / s0)      # (38b)
        e += inverse_ccdf(locations / 100) * sigma_loc                                # (33)
        out.append(min(e, _emax(max(slope(d), 1e-3), t, w)))                          # Step 19
    e = np.array(out)
    return PointToAreaLoss(dd, 139.3 - e + 20 * math.log10(f), e)                     # (40)
