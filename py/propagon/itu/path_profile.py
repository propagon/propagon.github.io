"""Terrain path profiles and the ITU-R delta-Bullington diffraction model.

Written from the text of Recommendations ITU-R P.526-16 (Sec. 4.5), P.1812-8
(Annex 1, Sec. 4.3 and Attachment 1) and P.452-18 (Annex 1, Sec. 4.2 and
Attachment 2). The equation numbers in the comments are those of P.1812-8.

Distances are in km and heights in m, as in the Recommendations; carrier
frequencies in the public functions are in Hz, as everywhere in Propagon.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["PathProfile", "CLUTTER_HEIGHTS", "knife_edge", "delta_bullington", "spherical_earth_loss",
           "inverse_ccdf", "effective_earth_radius", "great_circle"]

EARTH_RADIUS_KM = 6371.0
C0_KM_GHZ = 0.299792458            # wavelength [m] = C0_KM_GHZ / f [GHz]
C0_ITU = 0.2998                    # value used by the ITU-R reference software

#: Default representative clutter heights [m], Table 2 of P.1812-8 / Table 3 of P.452-18.
CLUTTER_HEIGHTS = {"water": 0.0, "open": 0.0, "suburban": 10.0, "urban": 15.0, "forest": 15.0, "dense-urban": 20.0}

ZONES = {"inland": 0, "A2": 0, "coastal": 1, "A1": 1, "sea": 2, "B": 2}


@dataclass
class PathProfile:
    """Terrain profile between two terminals.

    ``d`` [km] distance from the transmitter (first 0, last the receiver),
    ``h`` [m] terrain height above sea level, ``clutter`` representative
    clutter heights [m] (number, array, or names of :data:`CLUTTER_HEIGHTS`),
    ``zone`` radio-climatic zone of each point: ``"inland"`` (A2),
    ``"coastal"`` (A1) or ``"sea"`` (B). Clutter at the two ends is ignored,
    as the Recommendations ask.

    ``surface`` may give measured surface heights instead of clutter
    (P.1812-8 Sec. 3.2.2)."""

    d: np.ndarray
    h: np.ndarray
    clutter: object = 0.0
    zone: object = "inland"
    surface: np.ndarray | None = None
    _g: np.ndarray = field(init=False, repr=False, default=None)

    def __post_init__(self):
        self.d = np.asarray(self.d, float)
        self.h = np.broadcast_to(np.asarray(self.h, float), self.d.shape).copy()
        n = len(self.d)
        if self.d.ndim != 1 or n < 3:
            raise ValueError("a path profile needs at least 3 points")
        if self.d[0] != 0 or np.any(np.diff(self.d) <= 0):
            raise ValueError("distances must start at 0 and increase")
        c = self.clutter
        if isinstance(c, str):
            c = CLUTTER_HEIGHTS[c]
        elif not np.isscalar(c) and len(c) and isinstance(c[0], str):
            c = [CLUTTER_HEIGHTS[k] for k in c]
        self.clutter = np.broadcast_to(np.asarray(c, float), (n,)).copy()
        z = self.zone
        if isinstance(z, str):
            z = ZONES[z]
        elif not np.isscalar(z) and len(z) and isinstance(z[0], str):
            z = [ZONES[k] for k in z]
        self.zone = np.broadcast_to(np.asarray(z, int), (n,)).copy()
        g = self.h + self.clutter if self.surface is None else np.asarray(self.surface, float).copy()
        g[0], g[-1] = self.h[0], self.h[-1]
        self._g = g

    @classmethod
    def flat(cls, distance_km: float, n: int = 101, height: float = 0.0, **kw):
        """Flat (smooth Earth) profile of ``n`` points."""
        return cls(np.linspace(0, distance_km, n), np.full(n, float(height)), **kw)

    @classmethod
    def from_terrain(cls, terrain, a, b, n: int = 200, **kw):
        """Profile between two points (x, y) [m] of a :class:`propagon.terrain.Terrain`."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = np.linspace(0, 1, n)
        h = terrain.height(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
        return cls(t * math.hypot(b[0] - a[0], b[1] - a[1]) / 1000.0, h, **kw)

    @property
    def g(self):
        """Surface heights [m]: terrain plus clutter, bare at both ends."""
        return self._g

    def bare_near_ends(self, distance_m: float = 50.0) -> "PathProfile":
        """Copy without clutter closer than ``distance_m`` to either terminal,
        as P.452-18 (Sec. 3, step 4) asks."""
        r = distance_m / 1000 - 1e-9
        near = (self.d < r) | (self.length - self.d < r)
        out = PathProfile(self.d, self.h, np.where(near, 0.0, self.clutter), self.zone)
        out._g = np.where(near, self.h, self._g)
        return out

    @property
    def length(self) -> float:
        return float(self.d[-1])

    def _edges(self):
        mid = 0.5 * (self.d[1:] + self.d[:-1])         # zones change midway between points
        return np.concatenate([[0.0], mid]), np.concatenate([mid, [self.d[-1]]])

    def longest(self, zones) -> float:
        """Longest continuous section [km] lying in the given zone codes."""
        lo, hi = self._edges()
        best = run = 0.0
        for a, b, z in zip(lo, hi, self.zone):
            run = run + (b - a) if z in zones else 0.0
            best = max(best, run)
        return best

    @property
    def dtm(self) -> float:
        """Longest continuous land section [km]."""
        return self.longest((0, 1))

    @property
    def dlm(self) -> float:
        """Longest continuous inland section [km]."""
        return self.longest((0,))

    @property
    def omega(self) -> float:
        """Fraction of the path over sea."""
        lo, hi = self._edges()
        return float(np.sum((hi - lo)[self.zone == 2]) / self.length)

    def coast_distance(self):
        """Distances [km] of the two terminals from the coast along the path
        (a large value when there is no sea on the path)."""
        lo, hi = self._edges()
        sea = np.flatnonzero(self.zone == 2)
        if len(sea) == 0:
            return 500.0, 500.0
        return float(lo[sea[0]]), float(self.length - hi[sea[-1]])

    def analyse(self, h_tx: float, h_rx: float, f_ghz: float, ae: float) -> dict:
        """Path parameters of Attachment 1 (Table 7) for effective Earth radius
        ``ae`` [km] and antenna heights ``h_tx`` / ``h_rx`` [m] above ground."""
        d, h, D = self.d, self.h, self.length
        lam = C0_ITU / f_ghz
        hts, hrs = h[0] + h_tx, h[-1] + h_rx
        di, hi = d[1:-1], h[1:-1]
        th_i = 1000 * np.arctan((hi - hts) / (1e3 * di) - di / (2 * ae))                         # (75)
        th_td = 1000 * math.atan((hrs - hts) / (1e3 * D) - D / (2 * ae))                         # (76)
        i_max = int(np.argmax(th_i))
        trans = th_i[i_max] > th_td                                                              # (73)
        if trans:
            theta_t, d_lt = float(th_i[i_max]), float(di[i_max])
            i_lt = i_max + 1
            th_j = 1000 * np.arctan((hi - hrs) / (1e3 * (D - di)) - (D - di) / (2 * ae))         # (80a)
            j = len(th_j) - 1 - int(np.argmax(th_j[::-1]))
            theta_r, d_lr, i_lr = float(th_j[j]), float(D - di[j]), j + 1
        else:
            theta_t = th_td
            theta_r = 1000 * math.atan((hts - hrs) / (1e3 * D) - D / (2 * ae))                   # (79)
            nu = (hi + 500 / ae * di * (D - di) - (hts * (D - di) + hrs * di) / D) \
                * np.sqrt(0.002 * D / (lam * di * (D - di)))                                     # (78a)
            k = int(np.argmax(nu))
            d_lt, i_lt, i_lr = float(di[k]), k + 1, k + 1
            d_lr = D - d_lt
        theta = 1e3 * D / ae + theta_t + theta_r                                                 # (82)
        # Smooth-Earth surface
        dd = np.diff(d)
        v1 = np.sum(dd * (h[1:] + h[:-1]))                                                       # (83)
        v2 = np.sum(dd * (h[1:] * (2 * d[1:] + d[:-1]) + h[:-1] * (d[1:] + 2 * d[:-1])))         # (84)
        hst, hsr = (2 * v1 * D - v2) / D ** 2, (v2 - v1 * D) / D ** 2                            # (85), (86)
        H = hi - (hts * (D - di) + hrs * di) / D                                                 # (87d)
        hobs = np.max(H)
        hstd, hsrd = hst, hsr
        if hobs > 0:                                                                             # (88)
            at, ar = np.max(H / di), np.max(H / (D - di))
            hstd, hsrd = hst - hobs * at / (at + ar), hsr - hobs * ar / (at + ar)
        hstd, hsrd = min(hstd, h[0]), min(hsrd, h[-1])                                           # (89)
        hst, hsr = min(hst, h[0]), min(hsr, h[-1])                                               # (90)
        m = (hsr - hst) / D                                                                      # (91)
        seg = slice(i_lt, i_lr + 1)
        hm = float(np.max(h[seg] - (hst + m * d[seg]))) if i_lr >= i_lt else 0.0                 # (93)
        return dict(d=D, hts=hts, hrs=hrs, theta_t=theta_t, theta_r=theta_r, theta=theta, d_lt=d_lt, d_lr=d_lr,
                    trans_horizon=bool(trans), hst=hst, hsr=hsr, hstd=hstd, hsrd=hsrd,
                    hte=h_tx + h[0] - hst, hre=h_rx + h[-1] - hsr, hm=hm)


def great_circle(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance [km] between two points [deg] on the mean Earth."""
    a, b, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    s = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(s))


def effective_earth_radius(delta_n: float = 45.0) -> float:
    """Median effective Earth radius [km] for a refractivity lapse rate
    ``delta_n`` [N-units/km], eqs. (6)-(7a)."""
    return 157.0 / (157.0 - delta_n) * EARTH_RADIUS_KM


def knife_edge(nu):
    """Single knife-edge loss J(nu) [dB], eq. (12); 0 for nu <= -0.78."""
    nu = np.asarray(nu, float)
    x = np.maximum(nu, -0.78) - 0.1
    return np.where(nu > -0.78, 6.9 + 20 * np.log10(np.sqrt(x ** 2 + 1) + x), 0.0)


def inverse_ccdf(x: float) -> float:
    """Inverse complementary cumulative normal distribution, the
    approximation of Attachment 2, eqs. (94)-(95)."""
    if x > 0.5:
        return -inverse_ccdf(1 - x)
    x = max(x, 1e-6)
    T = math.sqrt(-2 * math.log(x))
    num = (0.010328 * T + 0.802853) * T + 2.515516698
    return T - num / (((0.001308 * T + 0.189269) * T + 1.432788) * T + 1)


def _bullington(d, g, hts, hrs, ap, f):
    """Bullington part, Sec. 4.3.1, eqs. (13)-(21)."""
    lam, Ce, D = C0_ITU / f, 1 / ap, d[-1]
    di, gi = d[1:-1], g[1:-1]
    bulge = gi + 500 * Ce * di * (D - di)
    stim, s_tr = np.max((bulge - hts) / di), (hrs - hts) / D
    if stim < s_tr:
        nu = np.max((bulge - (hts * (D - di) + hrs * di) / D) * np.sqrt(0.002 * D / (lam * di * (D - di))))
    else:
        srim = np.max((bulge - hrs) / (D - di))
        db = (hrs - hts + srim * D) / (stim + srim)
        nu = (hts + stim * db - (hts * (D - db) + hrs * db) / D) * math.sqrt(0.002 * D / (lam * db * (D - db)))
    luc = float(knife_edge(nu))
    return luc + (1 - math.exp(-luc / 6)) * (10 + 0.02 * D)


def _first_term(d, hte, hre, a, f, omega, pol):
    """First term of the residue series, Sec. 4.3.3, eqs. (28)-(36)."""
    def one(eps, sig):
        K = 0.036 * (a * f) ** (-1 / 3) * ((eps - 1) ** 2 + (18 * sig / f) ** 2) ** -0.25
        if pol == "V":
            K *= math.sqrt(eps ** 2 + (18 * sig / f) ** 2)
        K2 = K * K
        beta = (1 + 1.6 * K2 + 0.67 * K2 ** 2) / (1 + 4.5 * K2 + 1.53 * K2 ** 2)
        X = 21.88 * beta * (f / a ** 2) ** (1 / 3) * d
        Fx = 11 + 10 * math.log10(X) - 17.6 * X if X >= 1.6 else -20 * math.log10(X) - 5.6488 * X ** 1.425

        def G(h):
            B = beta * 0.9575 * beta * (f ** 2 / a) ** (1 / 3) * h
            if B > 2:
                v = 17.6 * math.sqrt(B - 1.1) - 5 * math.log10(B - 1.1) - 8
            else:
                v = 20 * math.log10(max(B + 0.1 * B ** 3, 1e-30))
            return max(v, 2 + 20 * math.log10(K))
        return -Fx - G(hte) - G(hre)

    land = one(22.0, 0.003) if omega < 1 else 0.0
    sea = one(80.0, 5.0) if omega > 0 else 0.0
    return omega * sea + (1 - omega) * land


def spherical_earth_loss(d_km: float, h_tx: float, h_rx: float, f_ghz: float, ap: float,
                         omega: float = 0.0, pol: str = "V") -> float:
    """Diffraction loss [dB] over a smooth spherical Earth of effective
    radius ``ap`` [km], Sec. 4.3.2 (P.526-16 Sec. 3.2). ``omega`` is the sea
    fraction of the path, ``pol`` ``"V"`` or ``"H"``."""
    d, h1, h2, lam = d_km, h_tx, h_rx, C0_ITU / f_ghz
    dlos = math.sqrt(2 * ap) * (math.sqrt(0.001 * h1) + math.sqrt(0.001 * h2))                   # (22)
    if d >= dlos:
        return _first_term(d, h1, h2, ap, f_ghz, omega, pol)
    c = (h1 - h2) / (h1 + h2)                                                                    # (24)
    m = 250 * d * d / (ap * (h1 + h2))
    b = 2 * math.sqrt((m + 1) / (3 * m)) * math.cos(
        math.pi / 3 + math.acos(3 * c / 2 * math.sqrt(3 * m / (m + 1) ** 3)) / 3)
    d1 = d / 2 * (1 + b)
    d2 = d - d1
    hse = ((h1 - 500 * d1 ** 2 / ap) * d2 + (h2 - 500 * d2 ** 2 / ap) * d1) / d                  # (23)
    hreq = 17.456 * math.sqrt(d1 * d2 * lam / d)                                                 # (25)
    if hse > hreq:
        return 0.0
    aem = 500 * (d / (math.sqrt(h1) + math.sqrt(h2))) ** 2                                       # (26)
    ldft = _first_term(d, h1, h2, aem, f_ghz, omega, pol)
    return 0.0 if ldft < 0 else (1 - hse / hreq) * ldft                                          # (27)


def delta_bullington(profile: PathProfile, h_tx: float, h_rx: float, f_ghz: float, ap: float,
                     info: dict | None = None, pol: str = "V") -> dict:
    """Complete delta-Bullington diffraction loss [dB], Sec. 4.3.4, eq. (39).

    Returns ``total``, ``actual`` (Bullington loss of the real profile),
    ``smooth`` (of the smooth profile) and ``spherical``."""
    info = info or profile.analyse(h_tx, h_rx, f_ghz, ap)
    la = _bullington(profile.d, profile.g, info["hts"], info["hrs"], ap, f_ghz)
    h1, h2 = info["hts"] - info["hstd"], info["hrs"] - info["hsrd"]                              # (37)
    ls = _bullington(profile.d, np.zeros_like(profile.d), h1, h2, ap, f_ghz)
    lsph = spherical_earth_loss(profile.length, h1, h2, f_ghz, ap, profile.omega, pol)
    return dict(total=la + max(lsph - ls, 0.0), actual=la, smooth=ls, spherical=lsph)
