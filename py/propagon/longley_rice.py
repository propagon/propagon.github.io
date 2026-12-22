"""Longley-Rice irregular terrain model (ITM), 20 MHz to 20 GHz.

The model of the U.S. National Telecommunications and Information
Administration (NTIA): line-of-sight, diffraction and troposcatter
attenuation over irregular terrain with its variability in time, location and
situation. Two modes:

* :func:`longley_rice`: point to point over a terrain profile;
* :func:`longley_rice_area`: area prediction from a terrain roughness number.

Adapted from NTIA's own implementation (https://github.com/NTIA/itm), which
is not subject to copyright in the United States (17 U.S.C. 105) and may be
modified elsewhere under NTIA's notice. NTIA is acknowledged as the author of
the algorithm and of the original software. Changed in December 2026: rewritten
in Python, with other input names, checks and outputs. References in comments:
[Alg] G. A. Hufford, "The ITS Irregular Terrain Model, version 1.2.2: the
Algorithm"."""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

import numpy as np

from .itu.path_profile import PathProfile

__all__ = ["longley_rice", "longley_rice_area", "ItmLoss", "CLIMATES", "GROUNDS"]

#: Radio climates, in the order of the model's variability tables.
CLIMATES = ("equatorial", "continental-subtropical", "maritime-subtropical", "desert",
            "continental-temperate", "maritime-temperate-land", "maritime-temperate-sea")
#: Relative permittivity and conductivity [S/m] of typical grounds.
GROUNDS = {"average": (15.0, 0.005), "poor": (4.0, 0.001), "good": (25.0, 0.02),
           "fresh-water": (81.0, 0.01), "sea-water": (81.0, 5.0)}
_MODES = ("single", "accidental", "mobile", "broadcast")

# [Alg, Sec. 5]: rows = c1, c2, x1, x2, x3 of the median, sigma_T- and sigma_T+ curves
_V_MED = ((-9.67, -0.62, 1.26, -9.21, -0.62, -0.39, 3.15), (12.7, 9.19, 15.5, 9.05, 9.19, 2.86, 857.9),
          (144.9e3, 228.9e3, 262.6e3, 84.1e3, 228.9e3, 141.7e3, 2222e3),
          (190.3e3, 205.2e3, 185.2e3, 101.1e3, 205.2e3, 315.9e3, 164.8e3),
          (133.8e3, 143.6e3, 99.8e3, 98.6e3, 143.6e3, 167.4e3, 116.3e3))
_S_MINUS = ((2.13, 2.66, 6.11, 1.98, 2.68, 6.86, 8.51), (159.5, 7.67, 6.65, 13.11, 7.16, 10.38, 169.8),
            (762.2e3, 100.4e3, 138.2e3, 139.1e3, 93.7e3, 187.8e3, 609.8e3),
            (123.6e3, 172.5e3, 242.2e3, 132.7e3, 186.8e3, 169.6e3, 119.9e3),
            (94.5e3, 136.4e3, 178.6e3, 193.5e3, 133.5e3, 108.9e3, 106.6e3))
_S_PLUS = ((2.11, 6.87, 10.08, 3.68, 4.75, 8.58, 8.43), (102.3, 15.53, 9.60, 159.3, 8.12, 13.97, 8.19),
           (636.9e3, 138.7e3, 165.3e3, 464.4e3, 93.2e3, 216.0e3, 136.2e3),
           (134.8e3, 143.7e3, 225.7e3, 93.1e3, 135.9e3, 152.0e3, 188.5e3),
           (95.6e3, 98.6e3, 129.7e3, 94.2e3, 113.4e3, 122.7e3, 122.9e3))
_C_D = (1.224, 0.801, 1.380, 1.000, 1.224, 1.518, 1.518)
_Z_D = (1.282, 2.161, 1.282, 20.0, 1.282, 1.282, 1.282)
_ONE = (1.0, 0.0, 0.0)
_G_MINUS = (_ONE, _ONE, _ONE, _ONE, (0.92, 0.25, 1.77), _ONE, _ONE)
_G_PLUS = (_ONE, (0.93, 0.31, 2.0), _ONE, (0.93, 0.19, 1.79), (0.93, 0.31, 2.0), _ONE, _ONE)


@dataclass
class ItmLoss:
    """Result of the irregular terrain model: basic transmission ``loss`` [dB]
    and what went into it."""

    loss: float
    free_space: float
    reference_attenuation: float
    mode: str
    roughness: float
    horizon_distance: tuple
    horizon_angle: tuple
    effective_height: tuple
    surface_refractivity: float
    warnings: list


def _dim(x, y):
    return max(x - y, 0.0)


def _z(q):
    """Standard normal deviate exceeded with probability q (model's own fit)."""
    x = 1 - q if q > 0.5 else q
    t = math.sqrt(-2 * math.log(x))
    v = t - ((0.010328 * t + 0.802853) * t + 2.515516) / (((0.001308 * t + 0.189269) * t + 1.432788) * t + 1)
    return -v if q > 0.5 else v


def _rough(d, dh):
    return dh * (1 - 0.8 * math.exp(-d / 50e3))


def _sigma_h(dh):
    return 0.78 * dh * math.exp(-0.5 * dh ** 0.25)


# ---------------------------------------------------------------- terrain
def _line_fit(z, xi, d0, d1):
    """Least-squares line between distances d0 and d1; values at both ends."""
    n = len(z) - 1
    i0 = int(_dim(d0 / xi, 0))
    i1 = n - int(_dim(n, d1 / xi))
    if i1 <= i0:
        i0 = int(_dim(i0, 1))
        i1 = n - int(_dim(n, i1 + 1))
    L = i1 - i0
    m = np.arange(L + 1) - 0.5 * L
    w = np.ones(L + 1)
    w[0] = w[-1] = 0.5
    y = z[i0:i1 + 1]
    mean = float(np.sum(w * y)) / L
    slope = float(np.sum(w * y * m)) * 12 / ((L * L + 2.0) * L)
    end = i1 - 0.5 * L
    return mean - slope * end, mean + slope * (n - end)


def _delta_h(z, xi, d0, d1):
    """Terrain irregularity: 10 % to 90 % height range about the fitted line."""
    n = len(z) - 1
    x0, x1 = d0 / xi, d1 / xi
    if x1 - x0 < 2:
        return 0.0
    p10 = min(max(4, int(0.1 * (x1 - x0 + 8))), 25)
    m = 10 * p10 - 5
    step = (x1 - x0) / (m - 1)
    i = int(x0)
    x = x0 - (i + 1)
    s = np.empty(m)
    for j in range(m):
        while x > 0 and i + 1 < n:
            x -= 1
            i += 1
        s[j] = z[i + 1] + (z[i + 1] - z[i]) * x
        x += step
    a, b = _line_fit(s, 1.0, 0.0, m - 1.0)
    diff = np.sort(s - (a + (b - a) / (m - 1) * np.arange(m)))[::-1]
    return float(diff[p10 - 1] - diff[m - p10]) / (1 - 0.8 * math.exp(-(d1 - d0) / 50e3))


def _profile_geometry(z, xi, ge, h):
    """Horizon angles and distances, effective heights and roughness."""
    n = len(z) - 1
    ae, d = 1 / ge, n * xi
    zt, zr = z[0] + h[0], z[-1] + h[1]
    th = [(zr - zt) / d - d / (2 * ae), -(zr - zt) / d - d / (2 * ae)]
    dh = [d, d]
    # summed up step by step as in NTIA's program: whether 90 % of a horizon distance falls on or just
    # before a profile point hangs on the last bit, and moves the loss by up to 2 dB
    fwd = np.cumsum(np.full(n - 1, xi))
    back = np.subtract.accumulate(np.r_[d, np.full(n - 1, xi)])[1:]
    for k, (y, t) in enumerate(((z[1:-1] - zt, fwd), (z[1:-1] - zr, back))):
        a = y / t - t / (2 * ae)
        i = int(np.argmax(a))
        if a[i] > th[k]:
            th[k], dh[k] = float(a[i]), float(t[i])
    d0 = min(15 * h[0], 0.1 * dh[0])
    d1 = d - min(15 * h[1], 0.1 * dh[1])
    rough = _delta_h(z, xi, d0, d1)
    if dh[0] + dh[1] > 1.5 * d:                         # well inside the horizon: smoothed horizons
        a, b = _line_fit(z, xi, d0, d1)
        he = [h[0] + _dim(z[0], a), h[1] + _dim(z[-1], b)]
        dh = [_smooth_horizon(v, rough, ae) for v in he]
        if sum(dh) <= d:
            q = (d / sum(dh)) ** 2
            he = [v * q for v in he]
            dh = [_smooth_horizon(v, rough, ae) for v in he]
        th = [_smooth_angle(v, x, rough, ae) for v, x in zip(he, dh)]
    else:
        a, _ = _line_fit(z, xi, d0, 0.9 * dh[0])
        _, b = _line_fit(z, xi, d - 0.9 * dh[1], d1)
        he = [h[0] + _dim(z[0], a), h[1] + _dim(z[-1], b)]
    return th, dh, he, rough


def _smooth_horizon(he, rough, ae):
    return math.sqrt(2 * he * ae) * math.exp(-0.07 * math.sqrt(rough / max(he, 5.0)))


def _smooth_angle(he, dh, rough, ae):
    q = math.sqrt(2 * he * ae)
    return (0.65 * rough * (q / dh - 1) - 2 * he) / q


# ---------------------------------------------------------------- attenuation
def _knife(d, f, ae, tl, dh):
    tn, dn = d / ae - tl, d - sum(dh)
    out = 0.0
    for x in dh:
        v2 = 0.0795775 * (f / 47.7) * tn ** 2 * x * dn / (dn + x)
        out += 6.02 + 9.11 * math.sqrt(v2) - 1.27 * v2 if v2 < 5.76 else 12.953 + 10 * math.log10(v2)
    return out


def _height_gain(x, K):
    if x < 200:
        w = -math.log(K)
        if K < 1e-5 or x * w ** 3 > 5495:
            return -117 + (17.372 * math.log(x) if x > 1 else 0.0)
        return 2.5e-5 * x * x / K - 8.686 * w - 15
    r = 0.05751 * x - 4.343 * math.log(x)
    if x < 2000:
        w = 0.0134 * x * math.exp(-0.005 * x)
        r = (1 - w) * r + w * (17.372 * math.log(x) - 117)
    return r


def _smooth_earth(d, f, ae, tl, dh, he, Zg):
    tn = d / ae - tl
    a = [(d - sum(dh)) / tn, 0.5 * dh[0] ** 2 / he[0], 0.5 * dh[1] ** 2 / he[1]]
    dk = [a[0] * tn / 1e3, dh[0] / 1e3, dh[1] / 1e3]
    C = [(4 / 3 * 6370e3 / v) ** (1 / 3) for v in a]
    K = [0.017778 * c * f ** (-1 / 3) / abs(Zg) for c in C]
    x = [(1.607 - k) * c * c * f ** (1 / 3) * v for k, c, v in zip(K, C, dk)]
    x0 = sum(x)
    return 0.05751 * x0 - 10 * math.log10(x0) - _height_gain(x[1], K[1]) - _height_gain(x[2], K[2]) - 20


def _diffraction(d, dh, he, Zg, ae, rough, h, p2p, tl, dsl, f):
    clutter = min(15.0, 5 * math.log10(1 + 1e-5 * h[0] * h[1] * f * _sigma_h(_rough(dsl, rough))))
    q = h[0] * h[1]
    qk = he[0] * he[1] - q
    if p2p:
        q += 10
    q = (math.sqrt(1 + qk / q) + (-tl * ae + sum(dh)) / d) * min(_rough(d, rough) * f / 47.7, 6283.2)
    w = 25.1 / (25.1 + math.sqrt(q))
    return w * _smooth_earth(d, f, ae, tl, dh, he, Zg) + (1 - w) * _knife(d, f, ae, tl, dh) + clutter


def _los(d, he, Zg, rough, Md, Ad0, dsl, f):
    wn, hs = f / 47.7, he[0] + he[1]
    sp = hs / math.hypot(d, hs)
    R = (sp - Zg) / (sp + Zg) * math.exp(-min(10.0, wn * _sigma_h(_rough(d, rough)) * sp))
    q = abs(R) ** 2
    if q < 0.25 or q < sp:
        R *= math.sqrt(sp / q)
    dphi = wn * 2 * he[0] * he[1] / d
    if dphi > math.pi / 2:
        dphi = math.pi - (math.pi / 2) ** 2 / dphi
    At = -10 * math.log10(abs(cmath.exp(-1j * dphi) + R) ** 2)
    w = 1 / (1 + f * rough / max(10e3, dsl))
    return w * At + (1 - w) * (Md * d + Ad0)


def _h0_curve(j, r):
    a, b = ((25.0, 24.0), (80.0, 45.0), (177.0, 68.0), (395.0, 80.0), (705.0, 105.0))[j]
    return 10 * math.log10(1 + a / r ** 4 + b / r ** 2)


def _h0(r, eta):
    eta = min(max(eta, 1), 5)
    i = int(eta)
    q = eta - i
    return _h0_curve(i - 1, r) if q == 0 else (1 - q) * _h0_curve(i - 1, r) + q * _h0_curve(i, r)


def _troposcatter(d, th, dh, he, ae, Ns, f, tl, h0):
    """Scatter attenuation; ``h0`` is the frequency gain of the previous call."""
    wn = f / 47.7
    if h0 > 15:
        H = h0
    else:
        ad, rr = dh[0] - dh[1], he[1] / he[0]
        if ad < 0:
            ad, rr = -ad, 1 / rr
        theta = th[0] + th[1] + d / ae
        r1, r2 = 2 * wn * theta * he[0], 2 * wn * theta * he[1]
        if r1 < 0.2 and r2 < 0.2:
            return 1001.0, h0                            # undefined (infinite) [Alg, p. 11]
        s = (d - ad) / (d + ad)
        q = min(max(0.1, rr / s), 10.0)
        s = max(0.1, s)
        hc = (d - ad) * (d + ad) * theta * 0.25 / d
        eta = hc / 1.7556e3 * (1 + (0.031 - Ns * 2.32e-3 + Ns * Ns * 5.67e-6) * math.exp(-min(1.7, hc / 8e3) ** 6))
        H00 = (_h0(r1, eta) + _h0(r2, eta)) / 2
        H = max(H00 + min(H00, 6 * (0.6 - math.log10(max(eta, 1))) * math.log10(s) * math.log10(q)), 0.0)
        if eta < 1:
            s2 = math.sqrt(2)
            low = ((1 + s2 / r1) * (1 + s2 / r2)) ** 2 * (r1 + r2) / (r1 + r2 + 2 * s2)
            H = eta * H + (1 - eta) * 10 * math.log10(low)
        if H > 15 and h0 >= 0:
            H = h0
    t = d / ae - tl
    td = t * d
    a, b, c = (133.4, 0.332e-3, -10) if td <= 10e3 else (104.6, 0.212e-3, -2.5) if td <= 70e3 else (71.8, 0.157e-3, 5)
    F = a + b * td + c * math.log10(td)
    return F + 10 * math.log10(wn * 47.7 * t ** 4) - 0.1 * (Ns - 301) * math.exp(-td / 40e3) + H, H


def _reference(th, f, Zg, dh, he, ge, Ns, rough, h, d, p2p, warn):
    """Reference attenuation [dB] below free space and the mode that sets it."""
    ae = 1 / ge
    ds = [math.sqrt(2 * v * ae) for v in he]
    dsl, dml = sum(ds), sum(dh)
    tl = -max(th[0] + th[1], -dml / ae)
    for k, name in enumerate(("transmitter", "receiver")):
        if abs(th[k]) > 0.2:
            warn.append(f"{name} horizon angle is large")
        if not 0.1 * ds[k] <= dh[k] <= 3 * ds[k]:
            warn.append(f"{name} horizon distance is far from that of a smooth Earth")
    if not 150 <= Ns <= 400:
        raise ValueError("surface refractivity outside 150 to 400 N-units")
    if Ns < 250:
        warn.append("surface refractivity is low")
    if not 4e6 <= ae <= 13333333:
        raise ValueError("effective Earth radius outside the model's range")
    if Zg.real <= abs(Zg.imag):
        raise ValueError("ground impedance outside the model's range: the ground conducts too well at this frequency")
    x = (ae ** 2 / f) ** (1 / 3)
    d3 = max(dsl, dml + 5 * x)
    d4 = d3 + 10 * x
    A3, A4 = (_diffraction(v, dh, he, Zg, ae, rough, h, p2p, tl, dsl, f) for v in (d3, d4))
    Md = (A4 - A3) / (d4 - d3)
    Ad0 = A3 - Md * d3
    if d < abs(he[0] - he[1]) / 0.2 or d < 1e3:
        warn.append("path is short for this model")
    if d > 1000e3:
        warn.append("path is long for this model")
    if d < dsl:
        As = dsl * Md + Ad0
        d0 = 0.04 * f * he[0] * he[1]
        if Ad0 >= 0:
            d0 = min(d0, 0.5 * dml)
            d1 = d0 + 0.25 * (dml - d0)
        else:
            d1 = max(-Ad0 / Md, 0.25 * dml)
        A1 = _los(d1, he, Zg, rough, Md, Ad0, dsl, f)
        k1 = k2 = 0.0
        fit = False
        if d0 < d1:
            A0 = _los(d0, he, Zg, rough, Md, Ad0, dsl, f)
            q = math.log(dsl / d0)
            k2 = max(0.0, ((dsl - d0) * (A1 - A0) - (d1 - d0) * (As - A0))
                     / ((dsl - d0) * math.log(d1 / d0) - (d1 - d0) * q))
            fit = Ad0 > 0 or k2 > 0
            if fit:
                k1 = (As - A0 - k2 * q) / (dsl - d0)
                if k1 < 0:
                    k1, k2 = 0.0, _dim(As, A0) / q
                    if k2 == 0:
                        k1 = Md
        if not fit:
            k1, k2 = _dim(As, A1) / (dsl - d1), 0.0
            if k1 == 0:
                k1 = Md
        return max(As + k1 * (d - dsl) + k2 * math.log(d / dsl), 0.0), "line-of-sight"
    A6, g = _troposcatter(dml + 400e3, th, dh, he, ae, Ns, f, tl, -1.0)
    A5, _ = _troposcatter(dml + 200e3, th, dh, he, ae, Ns, f, tl, g)
    if A5 < 1000:
        Ms = (A6 - A5) / 200e3
        dx = max(dsl, dml + 1.088 * x * math.log(f), (A5 - Ad0 - Ms * (dml + 200e3)) / (Md - Ms))
        if d > dx:
            return max(Ms * d + (Md - Ms) * dx + Ad0, 0.0), "troposcatter"
    elif d > 10e6:
        return max(Md * d + Ad0, 0.0), "troposcatter"
    return max(Md * d + Ad0, 0.0), "diffraction"


# ---------------------------------------------------------------- variability
def _curve(t, k, d):
    c1, c2, x1, x2, x3 = (r[k] for r in t)
    return (c1 + c2 / (1 + ((d - x2) / x3) ** 2)) * (d / x1) ** 2 / (1 + (d / x1) ** 2)


def _variability(time, location, situation, he, rough, f, d, Aref, k, mode, no_loc, no_sit, warn):
    """Attenuation [dB] at the asked quantiles [Alg, Sec. 5]."""
    zt, zl, zs = (_z(v / 100) for v in (time, location, situation))
    wn = f / 47.7
    dx = sum(math.sqrt(2 * 9000e3 * v) for v in he) + (575.7e12 / wn) ** (1 / 3)
    de = 130e3 * d / dx if d < dx else 130e3 + d - dx
    ss = 0.0 if no_sit else 5 + 3 * math.exp(-de / 100e3)
    if mode == "single":
        zt = zl = zs
    elif mode == "accidental":
        zl = zs
    elif mode == "mobile":
        zl = zt
    if max(abs(zt), abs(zl), abs(zs)) > 3.1:
        warn.append("extreme variability asked for: little data supports it")
    r = wn * _rough(d, rough)
    sl = 0.0 if no_loc else 10 * r / (r + 13)
    q = math.log(0.133 * wn)
    gm, gp = (a + b / ((c * q) ** 2 + 1) for a, b, c in (_G_MINUS[k], _G_PLUS[k]))
    sm, sp = _curve(_S_MINUS, k, de) * gm, _curve(_S_PLUS, k, de) * gp
    if zt < 0:
        st = sm
    elif zt <= _Z_D[k]:
        st = sp
    else:
        st = _C_D[k] * sp + (sp - _C_D[k] * sp) * _Z_D[k] / zt
    yt, yl = st * zt, sl * zl
    ys2 = ss ** 2 + yt ** 2 / (7.8 + zs ** 2) + yl ** 2 / (24 + zs ** 2)
    if mode == "single":
        yr, ys = 0.0, math.sqrt(st ** 2 + sl ** 2 + ys2) * zs
    elif mode == "accidental":
        yr, ys = yt, math.sqrt(sl ** 2 + ys2) * zs
    elif mode == "mobile":
        yr, ys = math.sqrt(st ** 2 + sl ** 2) * zt, math.sqrt(ys2) * zs
    else:
        yr, ys = yt + yl, math.sqrt(ys2) * zs
    A = Aref - _curve(_V_MED, k, de) - yr - ys
    return A * (29 - A) / (29 - 10 * A) if A < 0 else A


def _finish(d, th, dh, he, rough, h, f, Zg, ge, Ns, p2p, stat, warn):
    Aref, mode = _reference(th, f, Zg, dh, he, ge, Ns, rough, h, d, p2p, warn)
    fs = 32.45 + 20 * math.log10(f) + 20 * math.log10(d / 1000)
    A = _variability(*stat[:3], he, rough, f, d, Aref, *stat[3:], warn)
    return ItmLoss(A + fs, fs, Aref, mode, rough, tuple(dh), tuple(th), tuple(he), Ns, warn)


def _inputs(fc, h_tx, h_rx, time, locations, situations, climate, variability, n0, pol, ground, height,
            location_variability, situation_variability):
    f = fc / 1e6
    warn = []
    if not 20 <= f <= 20000:
        raise ValueError("the model covers 20 MHz to 20 GHz")
    if not 40 <= f <= 10000:
        warn.append("outside the recommended 40 MHz to 10 GHz")
    for name, h in (("transmitter", h_tx), ("receiver", h_rx)):
        if not 0.5 <= h <= 3000:
            raise ValueError(f"{name} height must lie between 0.5 m and 3 km")
        if not 1 <= h <= 1000:
            warn.append(f"{name} height is outside the recommended 1 m to 1 km")
    if not 250 <= n0 <= 400:
        raise ValueError("sea-level refractivity n0 must lie between 250 and 400")
    if pol not in ("h", "v"):
        raise ValueError("pol must be 'h' or 'v'")
    if not all(0 < v < 100 for v in (time, locations, situations)):
        raise ValueError("percentages must lie between 0 and 100")
    if variability not in _MODES:
        raise ValueError(f"variability must be one of {_MODES}")
    if climate not in CLIMATES:
        raise ValueError(f"climate must be one of {CLIMATES}")
    eps, sigma = GROUNDS[ground] if isinstance(ground, str) else ground
    Ns = n0 * math.exp(-height / 9460)
    ge = 157e-9 * (1 - 0.04665 * math.exp(Ns / 179.3))
    ep = complex(eps, 18000 * sigma / f)
    Zg = cmath.sqrt(ep - 1)
    if pol == "v":
        Zg /= ep
    stat = (time, locations, situations, CLIMATES.index(climate), variability,
            not location_variability, not situation_variability)
    return f, warn, Ns, ge, Zg, stat


def longley_rice(profile: PathProfile, fc: float, h_tx: float, h_rx: float, time: float = 50.0,
                 locations: float = 50.0, situations: float = 50.0, climate: str = "continental-temperate",
                 variability: str = "broadcast", n0: float = 301.0, pol: str = "v", ground="average",
                 location_variability: bool = True, situation_variability: bool = True) -> ItmLoss:
    """Median or quantile loss over a terrain profile (its clutter is not used).

    ``time``, ``locations`` and ``situations`` are the percentages [%] of
    time, places and like situations in which the loss is not exceeded.
    ``n0`` is the surface refractivity reduced to sea level (see
    :func:`propagon.itu.refractivity`), ``ground`` a name of :data:`GROUNDS`
    or (permittivity, conductivity [S/m]). The model needs evenly spaced
    points; an uneven profile is resampled."""
    d, z = profile.d * 1e3, profile.h
    n = len(d) - 1
    if not np.allclose(np.diff(d), d[-1] / n, rtol=1e-6):
        n = min(int(np.ceil(d[-1] / np.min(np.diff(d)))), 5000)
        u = np.linspace(0, d[-1], n + 1)
        z, d = np.interp(u, d, z), u
    p10 = int(0.1 * n)
    f, warn, Ns, ge, Zg, stat = _inputs(fc, h_tx, h_rx, time, locations, situations, climate, variability, n0, pol,
                                        ground, float(np.mean(z[p10:n - p10 + 1])), location_variability,
                                        situation_variability)
    h = (h_tx, h_rx)
    th, dh, he, rough = _profile_geometry(z, d[-1] / n, ge, h)
    return _finish(float(d[-1]), th, dh, he, rough, h, f, Zg, ge, Ns, True, stat, warn)


def longley_rice_area(d_m: float, fc: float, h_tx: float, h_rx: float, roughness: float = 90.0,
                      siting=("random", "random"), time: float = 50.0, locations: float = 50.0,
                      situations: float = 50.0, climate: str = "continental-temperate",
                      variability: str = "broadcast", n0: float = 301.0, pol: str = "v", ground="average",
                      location_variability: bool = True, situation_variability: bool = True) -> ItmLoss:
    """Loss at distance ``d_m`` [m] without a profile, from the terrain
    irregularity ``roughness`` [m] (0 flat, about 30 plains, 90 hills, 200
    mountains) and how the two sites were chosen (``"random"``,
    ``"careful"`` or ``"very-careful"``). Other arguments as
    :func:`longley_rice`."""
    if d_m <= 0 or roughness < 0:
        raise ValueError("distance must be positive and roughness not negative")
    f, warn, Ns, ge, Zg, stat = _inputs(fc, h_tx, h_rx, time, locations, situations, climate, variability, n0, pol,
                                        ground, 0.0, location_variability, situation_variability)
    he = []
    for h, s in zip((h_tx, h_rx), siting):
        if s not in ("random", "careful", "very-careful"):
            raise ValueError("siting must be 'random', 'careful' or 'very-careful'")
        if s != "random":
            B = 4.0 if s == "careful" else 9.0
            if h < 5:
                B *= math.sin(0.1 * math.pi * h)
            h = h + (1 + B) * math.exp(-min(20.0, 2 * h / max(1e-3, roughness)))
        he.append(h)
    dh = [_smooth_horizon(v, roughness, 1 / ge) for v in he]
    th = [_smooth_angle(v, x, roughness, 1 / ge) for v, x in zip(he, dh)]
    return _finish(float(d_m), th, dh, he, float(roughness), (h_tx, h_rx), f, Zg, ge, Ns, False, stat, warn)
