"""Aeronautical links: Recommendation ITU-R P.528-5 (Annex 2, step by step).

Basic transmission loss between two terminals from 1.5 m to 20 km above sea
level, 100 MHz to 30 GHz, for 1 % to 99 % of the time, over a smooth Earth:
line of sight with the ground reflection near the horizon, diffraction and
tropospheric scatter beyond it. Written from the text of the Recommendation;
equation numbers are those of Annex 2. Units inside: km, MHz, rad."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..absorption import _gamma_profile, reference_atmosphere

__all__ = ["p528", "AeronauticalLoss"]

A0, AE = 6371.0, 9257.0
EPS, SIGMA = 15.0, 0.005
NS = 341.0                       # surface refractivity of the reference atmosphere

# Table 1: c1, c2, c3, n1, n2, n3, f_inf, f_m
_LONG_TERM = {"V50": (1.59e-5, 1.56e-11, 2.77e-8, 2.32, 4.08, 3.25, 0.0, 3.9),
              "Y10": (5.25e-4, 1.57e-6, 4.70e-7, 1.97, 2.31, 2.90, 5.4, 10.0),
              "Y90": (2.93e-4, 3.75e-8, 1.02e-7, 2.00, 2.88, 3.15, 3.2, 8.2)}


@lru_cache(maxsize=4)
def _nakagami_rice():
    """Tables 4 and 5: K values, time percentages and Y_pi(p)."""
    import json
    from pathlib import Path
    t = json.loads((Path(__file__).resolve().parents[1] / "data" / "p528_nakagami_rice.json").read_text(encoding="utf-8"))
    return np.array(t["K"]), np.array(t["p"]), np.array(t["Y"])


@lru_cache(maxsize=64)
def _layers(f_mhz):
    """Layer boundaries [km], refractive index and absorption [dB/km], with the
    layer thickness of P.676 (10 cm at the ground, growing exponentially)."""
    delta = 1e-4 * np.exp(np.arange(922) / 100.0)
    edge = np.concatenate([[0.0], np.cumsum(delta)])
    edge = edge[edge <= 60.0]
    mid = 0.5 * (edge[1:] + edge[:-1])
    P, T, rho = reference_atmosphere(mid)
    e = rho * T / 216.7
    n = 1 + 1e-6 * (77.6 * (P - e) / T + 72.0 * e / T + 3.75e5 * e / T ** 2)
    return edge, n, _gamma_profile(f_mhz / 1000.0, P, T, rho)


def _trace(f, h1, h2, elevation):
    """Trace a ray upwards from height ``h1`` to ``h2`` [km] leaving at
    ``elevation`` [rad]. Returns the central angle [rad], ray length [km],
    absorption [dB] and the angle of the ray above the horizontal at ``h2``.

    In a layered spherical atmosphere ``n r cos(elevation)`` is constant, so
    every layer is a straight segment with a known closest approach."""
    edge, n, gam = _layers(f)
    i1, i2 = np.searchsorted(edge, h1, "right") - 1, np.searchsorted(edge, h2, "left")
    r = A0 + np.concatenate([[h1], edge[i1 + 1:i2], [h2]])
    nn, g = n[i1:i2], gam[i1:i2]
    if len(nn) == 0 or h2 <= h1:
        return 0.0, 0.0, 0.0, elevation
    p = nn[0] * r[0] * math.cos(elevation) / nn
    a = np.sqrt(np.maximum(r[1:] ** 2 - p ** 2, 0)) - np.sqrt(np.maximum(r[:-1] ** 2 - p ** 2, 0))
    phi = np.arccos(np.minimum(p / r[1:], 1)) - np.arccos(np.minimum(p / r[:-1], 1))
    return float(phi.sum()), float(a.sum()), float((a * g).sum()), math.acos(min(p[-1] / r[-1], 1.0))


@dataclass(frozen=True)
class _Terminal:
    hr: float
    dr: float
    theta: float
    he: float
    dh: float
    Aa: float
    r: float


@lru_cache(maxsize=512)
def _terminal(h, f):                                                                  # Sec. 4
    phi, r, Aa, th = _trace(f, 0.0, h, 0.0)
    dr = phi * A0
    he = AE / math.cos(dr / AE) - AE                                                  # (28)
    if he > h:                                                                        # effective height cannot exceed the real one
        he, dr = h, AE * math.acos(AE / (AE + h))
    return _Terminal(h, dr, th, he, h - he, Aa, r)


def _smooth_earth(d0, dr1, dr2, f, pol):                                              # Sec. 10
    s = 18000 * SIGMA / f
    K = 0.01778 * f ** (-1 / 3) * ((EPS - 1) ** 2 + s * s) ** -0.25
    if pol == "V":
        K *= math.sqrt(EPS ** 2 + s * s)
    x0, x1, x2 = ((1.607 - K) * f ** (1 / 3) * d for d in (d0, dr1, dr2))

    def G(x):
        return 0.05751 * x - 10 * math.log10(x)

    def F(x):
        y = 40 * math.log10(x) - 117
        if x >= 2000:
            return G(x)
        if x > 200:
            W = 0.0134 * x * math.exp(-0.005 * x)
            return W * y + (1 - W) * G(x)
        if x >= 450 / -(math.log10(K) ** 3):
            return y if abs(y) < 117 else -117.0
        return 20 * math.log10(K) - 15 + 0.000025 * x * x / K
    return G(x0) - F(x1) - F(x2) - 20                                                 # (78)


def _troposcatter(d, t1, t2, f):                                                      # Sec. 11
    ds = d - t1.dr - t2.dr
    if ds <= 0:
        return 0.0, 0.0, 0.0
    dz = 0.5 * ds
    Am = 1 / A0
    dN = Am - 1 / AE
    ge = NS * 1e-6 / dN
    za, zb = (dz / 2) ** 2 / (2 * AE), dz ** 2 / (2 * AE)

    def Q(z):
        return Am - dN * math.exp(-z / ge)
    Q0, Qa, Qb = Am - dN, Q(za), Q(zb)
    Za, Zb = (7 * Q0 + 6 * Qa - Qb) * dz ** 2 / 96, (Q0 + 2 * Qa) * dz ** 2 / 6
    QA, QB = Q(Za), Q(Zb)
    hv = (Q0 + 2 * QA) * dz ** 2 / 6                                                  # (105)
    th = 2 * (Q0 + 4 * QA + QB) * dz / 6                                              # (106), (107)
    e1, e2 = 5.67e-6 * NS ** 2 - 0.00232 * NS + 0.031, 0.0002 * NS ** 2 - 0.06 * NS + 6.6
    g = 0.1424 * (1 + e1 / math.exp(min((hv / 4) ** 6, 700.0)))
    Se = 83.1 - e2 / (1 + 0.07716 * hv ** 2) + 20 * math.log10((0.1424 / g) ** 2 * math.exp(g * hv))   # (111)
    l1, l2 = (math.sqrt(t.he ** 2 + 4 * (AE + t.he) * AE * math.sin(t.dr / (2 * AE)) ** 2) + dz for t in (t1, t2))
    ell = l1 + l2
    s = (l1 - l2) / ell
    eta = g * th * ell / 2
    kap = f / 0.0477
    r1, r2 = 2 * kap * th * t1.he, 2 * kap * th * t2.he
    X1, X2 = (1 + s) ** 2 * eta, (1 - s) ** 2 * eta
    q1, q2 = X1 ** 2 + r1 ** 2, X2 ** 2 + r2 ** 2
    A = (1 - s * s) ** 2
    B = (6 + 8 * s * s + 8 * (1 - s) * X1 ** 2 * r1 ** 2 / q1 ** 2 + 8 * (1 + s) * X2 ** 2 * r2 ** 2 / q2 ** 2
         + 2 * (1 - s * s) * (1 + 2 * X1 ** 2 / q1) * (1 + 2 * X2 ** 2 / q2))        # (125)
    w = math.sqrt(2)
    C = 12 * ((r1 + w) / r1) ** 2 * ((r2 + w) / r2) ** 2 * (r1 + r2) / (r1 + r2 + 2 * w)              # (126)
    Sv = 10 * math.log10((A * eta ** 2 + B * eta) * q1 * q2 / (r1 ** 2 * r2 ** 2) + C)                # (119)
    return Se + Sv + 10 * math.log10(kap * th ** 3 / ell), hv, th                     # (89)


def _ray_optics(psi, t1, t2):                                                         # Sec. 7
    z = A0 / AE - 1
    aa = A0 / (1 + z * math.cos(psi))
    out = []
    for t in (t1, t2):
        H = t.hr - t.dh * (aa - A0) / (AE - A0)
        zz = aa + H
        th = math.acos(min(aa * math.cos(psi) / zz, 1.0)) - psi
        D = zz * math.sin(th)
        out.append((zz, th, D, H if psi > 1.56 else D * math.tan(psi)))
    (z1, th1, D1, H1), (z2, th2, D2, H2) = out
    d = max(aa * (th1 + th2), 0.0)
    al = math.atan2(H2 - H1, D1 + D2)
    r0 = max(abs(z1 - z2), (D1 + D2) / math.cos(al)) if abs(al) < 1.5707 else abs(z1 - z2)
    r12 = (D1 + D2) / math.cos(psi)
    return dict(d=d, dr=4 * H1 * H2 / (r0 + r12), r0=r0, r12=r12, D1=D1, D2=D2, aa=aa, th1=al - th1, psi=psi)


def _reflection(psi, f, pol):                                                         # Sec. 9
    s, c = math.sin(psi), math.cos(psi)
    X = 18000 * SIGMA / f
    Y = EPS - c * c
    T = math.sqrt(Y * Y + X * X) + Y
    P = math.sqrt(0.5 * T)
    Q = X / (2 * P)
    q = P * P + Q * Q
    if pol == "H":
        B, A = 1 / q, 2 * P / q
        a, b = math.atan2(-Q, s - P), math.atan2(Q, s + P)
    else:
        B, A = (EPS ** 2 + X * X) / q, 2 * (P * EPS + Q * X) / q
        a = math.atan2(X * s - Q, EPS * s - P)
        b = math.atan2(X * s + Q, EPS * s + P)
    v = 1 + B * s * s
    return math.sqrt(max((v - A * s) / (v + A * s), 0.0)), a - b                      # (74), (77)


def _bisect(fun, lo, hi, n=60):
    """Largest argument in [lo, hi] where ``fun`` is still False -> True switch."""
    for _ in range(n):
        m = 0.5 * (lo + hi)
        if fun(m):
            hi = m
        else:
            lo = m
    return hi


class _Path:
    """Everything of Sec. 3 that does not depend on the distance."""

    def __init__(self, h1, h2, f, pol):
        self.f, self.pol = f, pol
        self.t1, self.t2 = t1, t2 = _terminal(h1, f), _terminal(h2, f)
        self.dML = dML = t1.dr + t2.dr                                                # (7)
        w = (AE ** 2 / f) ** (1 / 3)
        d3, d4 = dML + 0.5 * w, dML + 1.5 * w
        a3, a4 = (_smooth_earth(d, t1.dr, t2.dr, f, pol) for d in (d3, d4))
        self.Md = (a4 - a3) / (d4 - d3)
        self.Ad0 = a4 - self.Md * d4
        self.AdML = self.Md * dML + self.Ad0
        self.dd = -self.Ad0 / self.Md
        # line-of-sight region, Sec. 6
        lam = 0.2997925 / f
        self.lam = lam
        half = math.pi / 2
        self.psi_limit = _bisect(lambda p: _ray_optics(p, t1, t2)["dr"] > lam / 2, 0.0, half)
        d6 = _ray_optics(_bisect(lambda p: _ray_optics(p, t1, t2)["dr"] > lam / 6, 0.0, half), t1, t2)["d"]
        dd = self.dd
        if dd < d6 < dML:                                                             # (34), (35)
            d0 = d6
        elif dd >= dML:
            d0 = d6 if d6 < dML else t1.dr
        else:
            d0 = dd
        self.d0 = min(max(d0, 0.0), dML)
        self.Ad0_los = self._two_ray(self._optics(self.d0))[0]
        self._scatter_done = False

    def _optics(self, d):
        """Ray-optics geometry of great-circle distance ``d`` (Step 6-7)."""
        t1, t2 = self.t1, self.t2
        return _ray_optics(_bisect(lambda p: _ray_optics(p, t1, t2)["d"] < d, 0.0, math.pi / 2), t1, t2)

    def _two_ray(self, o):                                                            # Sec. 8, steps 8-2 to 8-8
        psi = o["psi"]
        Rg, ph = _reflection(psi, self.f, self.pol)
        sp, cp = max(math.sin(psi), 1e-12), math.cos(psi)
        r1, r2 = o["D1"] / cp, o["D2"] / cp
        Rr = r1 * r2 / o["r12"] if o["r12"] > 0 else 0.0
        x = 2 * Rr / o["aa"]
        Dv = 1 / math.sqrt(1 + x * (1 + sp * sp) / sp + x * x)                        # (59)
        Fr = min(o["r0"] / o["r12"], 1.0) if o["r12"] > 0 else 1.0
        RT = Rg * Dv * Fr
        if psi > self.psi_limit:
            return 0.0, RT
        phi = 2 * math.pi * o["dr"] / self.lam + ph
        W = min(abs(1 + RT * complex(math.cos(phi), -math.sin(phi))), 1.0)
        return 20 * math.log10(max(W, 1e-15)), RT                                     # (66)

    def scatter_start(self):                                                          # Step 3-6
        if self._scatter_done:
            return
        t1, t2, f = self.t1, self.t2, self.f
        d1, d2 = self.dML + 3, self.dML + 2
        while True:
            s1, s2 = _troposcatter(d1, t1, t2, f)[0], _troposcatter(d2, t1, t2, f)[0]
            if (s1 - s2) / (d1 - d2) <= self.Md and s1 >= 20 and s2 >= 20:
                break
            d1, d2 = d1 + 1, d2 + 1
        self.case1 = s2 >= self.Md * d2 + self.Ad0
        self.Md_t, self.Ad0_t = self.Md, self.Ad0
        if not self.case1:
            self.Md_t = (s2 - self.AdML) / (d2 - self.dML)                            # (18)
            self.Ad0_t = s2 - self.Md_t * d2                                          # (19)
        self.d_scatter = d1
        self._scatter_done = True

    def los(self, d, p):                                                              # Sec. 6
        d = max(d, 0.0)
        o = self._optics(d)
        t1, t2, f = self.t1, self.t2, self.f
        A, RT = self._two_ray(o)
        if d > self.d0 and self.dML > self.d0:                                        # (55)
            A = (d - self.d0) * (-self.AdML - self.Ad0_los) / (self.dML - self.d0) + self.Ad0_los
        th = o["th1"]
        r, Aa, _ = self._los_ray(d)
        fs = 20 * math.log10(r) + 20 * math.log10(f) + 32.45
        if th <= 0:                                                                   # (131)
            fth = 1.0
        elif th >= 1:
            fth = 0.0
        else:
            fth = max(0.5 - math.atan(20 * math.log10(32 * th)) / math.pi, 0.0)
        ye, ay = _long_term(d, t1.dr + t2.dr, f, p, fth, A)
        y50, _ = _long_term(d, t1.dr + t2.dr, f, 50.0, fth, A)
        Fa = 1.0 if ay <= 0 else 0.1 if ay >= 9 else (1.1 + 0.9 * math.cos(math.pi * ay / 9)) / 2     # (132)
        lam, dr = self.lam, o["dr"]
        if dr >= lam / 2:
            Fd = 1.0
        elif dr <= lam / 6:
            Fd = 0.1
        else:
            Fd = 0.5 * (1.1 - 0.9 * math.cos(3 * math.pi / lam * (dr - lam / 6)))     # (133)
        Rs = RT * Fd * Fa
        y99 = 10 * math.log10(f * r ** 3) - 84.26                                     # (135)
        Kt, pt, Yt = _nakagami_rice()
        K = float(np.interp(y99, Yt[:, -1], Kt))
        W = Rs * Rs + 0.01 ** 2 + 10 ** (0.1 * K)                                     # (136)-(138)
        Klos = 10 * math.log10(W)
        ypi = _multipath(Klos, p)
        return dict(free_space=fs, absorption=Aa, excess=-A, K=Klos, variability=_combine(ye, y50, ypi, p), theta=th)

    def _los_ray(self, d):
        """Length [km], absorption [dB] and elevation at the low terminal of the
        bent ray that joins the terminals at great-circle distance ``d``."""
        h1, h2, f = self.t1.hr, self.t2.hr, self.f

        def ray(el):
            if el >= 0:
                return _trace(f, h1, h2, el)[:3]
            # the ray first descends to its lowest point, then climbs
            edge, n, _ = _layers(f)
            mid = 0.5 * (edge[1:] + edge[:-1])
            i = min(int(np.searchsorted(edge, h1, "right")), len(mid) - 1)
            k = np.interp(h1, mid, n) * (A0 + h1) * math.cos(el)
            low = float(np.interp(k, n[:i + 1] * (A0 + mid[:i + 1]), mid[:i + 1]))
            low = min(max(low, 0.0), h1)
            u, v = _trace(f, low, h1, 0.0), _trace(f, low, h2, 0.0)
            return tuple(x + y for x, y in zip(u[:3], v[:3]))
        el = _bisect(lambda e: ray(e)[0] * A0 < d, -self.t1.theta, math.pi / 2, 50)
        _, r, Aa = ray(el)
        return max(r, 1e-6), Aa, el

    def beyond(self, d, p):                                                           # Steps 3-6 to 3-12
        self.scatter_start()
        t1, t2, f = self.t1, self.t2, self.f
        Ad = self.Md_t * d + self.Ad0_t
        As, hv, ths = _troposcatter(d, t1, t2, f)
        if d < self.d_scatter:
            At = Ad
        else:
            At = min(Ad, As) if self.case1 else As
        _, rv, Aav, _ = _trace(f, 0.0, hv, 0.0)
        r = t1.r + t2.r + 2 * rv
        fs = 20 * math.log10(f) + 20 * math.log10(r) + 32.45
        ye, _ = _long_term(d, self.dML, f, p, 1.0, -At)
        y50, _ = _long_term(d, self.dML, f, 50.0, 1.0, -At)
        Kl = self.los(self.dML, p)["K"]
        t15 = 0.02617993878
        Kt = 20.0 if ths >= t15 else Kl if ths <= 0 else ths * (20 - Kl) / t15 + Kl   # (127)
        return dict(free_space=fs, absorption=t1.Aa + t2.Aa + 2 * Aav, excess=At, K=Kt,
                    variability=_combine(ye, y50, _multipath(Kt, p), p), theta=ths)


def _q_inv(q):
    from .path_profile import inverse_ccdf
    return inverse_ccdf(q)


def _long_term(d, dLq, f, p, fth, At):                                                # Sec. 14
    dq = dLq + 65 * (100 / f) ** (1 / 3)
    de = 130 * d / dq if d <= dq else 130 + d - dq                                    # (146)
    if f <= 1600:
        s = math.sin(5.22 * math.log10(f / 200))
        g10, g90 = 0.21 * s + 1.28, 0.18 * s + 1.23
    else:
        g10 = g90 = 1.05

    def curve(k):
        c1, c2, c3, n1, n2, n3, fi, fm = _LONG_TERM[k]
        f2 = fi + (fm - fi) * math.exp(-c2 * de ** n2)
        return (c1 * de ** n1 - f2) * math.exp(-c3 * de ** n3) + f2                   # (150)
    v50, y10, y90 = curve("V50"), curve("Y10") * g10, curve("Y90") * g90
    if p == 50:
        yp = v50
    elif p > 50:
        yp = v50 - _q_inv(p / 100) / _q_inv(0.9) * y90
    elif p >= 10:
        yp = v50 + _q_inv(p / 100) / _q_inv(0.1) * y10
    else:
        yp = v50 + float(np.interp(p, [1, 2, 5, 10], [1.9507, 1.7166, 1.3265, 1.0])) * y10   # Table 2
    ye, ye10 = fth * yp, fth * (y10 + v50)
    ay = max(ye10 + At - 3, 0.0)                                                      # (165), At <= 0 is a loss
    if p >= 10:
        return ye - ay, ay
    c = -float(np.interp(p, [1, 2, 5, 10], [-5.0, -4.5, -3.7, 0.0]))                  # Table 3
    t = ye - ay + At
    return (c if t > c else t) - At, ay                                               # (169)


def _multipath(K, p):                                                                 # Sec. 15
    if p == 50:
        return 0.0
    Kt, pt, Y = _nakagami_rice()
    col = np.array([np.interp(K, Kt, Y[:, j]) for j in range(len(pt))])
    return float(np.interp(p, pt, col))


def _combine(ye, y50, ypi, p):                                                        # (128)-(130)
    y = math.hypot(ye - y50, ypi)
    return y50 + y if p < 50 else y50 - y


@lru_cache(maxsize=128)
def _path(h1, h2, f, pol):
    return _Path(h1, h2, f, pol)


@dataclass
class AeronauticalLoss:
    """Result of :func:`p528`: ``loss`` [dB] and its parts, one value per
    distance. ``region`` is ``"line of sight"``, ``"diffraction"`` or
    ``"troposcatter"``."""
    distance_km: np.ndarray
    loss: np.ndarray
    free_space: np.ndarray
    absorption: np.ndarray
    excess: np.ndarray
    variability: np.ndarray
    region: list
    horizon_km: float


def p528(distance_km, h1: float, h2: float, fc: float, time: float = 50.0, pol: str = "H") -> AeronauticalLoss:
    """Basic transmission loss of an air-ground, air-air or air-satellite-relay
    link, Recommendation ITU-R P.528-5.

    ``distance_km`` great-circle distance(s), ``h1`` / ``h2`` terminal heights
    above sea level [m] (1.5 to 20,000), ``fc`` [Hz] (100 MHz to 30 GHz),
    ``time`` percentage of time (1 to 99) for which the loss is not exceeded,
    ``pol`` ``"H"`` or ``"V"``."""
    f = fc / 1e6
    lo, hi = sorted((float(h1) / 1000, float(h2) / 1000))
    if not 100 <= f <= 30000:
        raise ValueError("ITU-R P.528-5 is valid from 100 MHz to 30 GHz")
    if lo < 0.0015 - 1e-12 or hi > 20 + 1e-12:
        raise ValueError("terminal heights must lie between 1.5 m and 20 km")
    if not 1 <= time <= 99:
        raise ValueError("time must lie in 1..99 %")
    path = _path(lo, hi, f, pol)
    d = np.atleast_1d(np.asarray(distance_km, float))
    rows, region = [], []
    for x in d:
        if x < path.dML:
            v = path.los(x, time)
            region.append("line of sight")
        else:
            v = path.beyond(x, time)
            region.append("diffraction" if v["excess"] < _troposcatter(x, path.t1, path.t2, f)[0] - 1e-9
                          or x < path.d_scatter else "troposcatter")
        rows.append([v["free_space"], v["absorption"], v["excess"], v["variability"]])
    r = np.array(rows)
    return AeronauticalLoss(d, r[:, 0] + r[:, 1] + r[:, 2] - r[:, 3], r[:, 0], r[:, 1], r[:, 2], r[:, 3], region,
                            path.dML)
