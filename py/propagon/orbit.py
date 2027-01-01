"""Satellite orbits and constellations.

Keplerian orbits around a spherical, rotating Earth, for NTN simulations
with real satellite motion:

* :class:`Constellation` holds the orbital elements of one or more
  satellites (semi-major axis, eccentricity, inclination, right ascension of
  the ascending node, argument of perigee and true anomaly at an epoch) and
  propagates them with Kepler's equation plus the secular drift of the node,
  perigee and mean anomaly caused by the Earth's oblateness (J2), the
  first-order model used for non-GSO systems in ITU-R S.1503 and in
  Vallado, *Fundamentals of Astrodynamics and Applications*, Sec. 9.6.
  ``station_keeping=True`` switches the drift off (satellites stay in their
  nominal orbital planes).
* Constructors: :meth:`Constellation.custom`, :meth:`Constellation.gso`
  (equally spaced geostationary satellites), :meth:`Constellation.walker_delta`
  (Walker delta pattern i: T/P/F) and :meth:`Constellation.from_tle`
  (two-line element sets; the mean elements are propagated with the same
  J2 model, not SGP4: for a low orbit expect some km difference at the
  epoch and tens of km after a day).
* Earth-fixed coordinates use the Greenwich mean sidereal time (IAU 1982
  expression, Vallado eq. 3-47), so epochs and times can be given as UTC
  ``datetime`` objects or ISO strings.
* :meth:`Constellation.ue_perspective` gives positions, elevation, azimuth,
  range and visibility seen from a user at a latitude/longitude;
  :meth:`Constellation.tracks` turns them into Propagon
  :class:`~propagon.layout.Track` objects in the user's local east-north-up
  frame, ready for ``Transmitter(track=...)``.
* :func:`satellite_from_ue` places a satellite at a given elevation, azimuth
  and altitude above a user on the globe.

The Earth is a sphere of radius 6371 km (the TR 38.811 value); the J2
coefficient and equatorial radius are those of WGS84/EGM96.

``body="moon"`` or ``"mars"`` (8.0) puts the satellites around another
:class:`~propagon.planets.World`: longitudes then count from its prime meridian at
the epoch, and :func:`lunar_relays` gives four planned relay orbits. The pull of
the Earth, which changes high lunar orbits over weeks, is left out.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from .layout import Track

GM_EARTH = 3.986004418e14          # m^3/s^2
EARTH_RADIUS = 6371e3              # spherical Earth (TR 38.811)
EARTH_RADIUS_EQ = 6378137.0        # for the J2 term
J2 = 1.08262668e-3
OMEGA_EARTH = 7.2921150e-5         # rad/s
J2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
GSO_RADIUS = (GM_EARTH / OMEGA_EARTH ** 2) ** (1 / 3)   # 42164 km


# --------------------------------------------------------------------------- #
# time
# --------------------------------------------------------------------------- #

def _utc(t) -> datetime:
    if isinstance(t, datetime):
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    if isinstance(t, str):
        s = t.strip().replace("Z", "+00:00")
        return _utc(datetime.fromisoformat(s))
    raise TypeError("epoch must be a datetime or an ISO 8601 string")


def julian_date(t) -> float:
    """Julian date of a UTC time."""
    return 2451545.0 + (_utc(t) - J2000).total_seconds() / 86400.0


def gmst(t) -> float:
    """Greenwich mean sidereal time in radians (IAU 1982, Vallado eq. 3-47)."""
    jd = julian_date(t)
    tu = (jd - 2451545.0) / 36525.0
    deg = (280.46061837 + 360.98564736629 * (jd - 2451545.0)
           + 0.000387933 * tu ** 2 - tu ** 3 / 38710000.0)
    return np.deg2rad(deg % 360.0)


def _seconds(times, epoch: datetime) -> np.ndarray:
    """Times as seconds after ``epoch`` (numbers are already seconds)."""
    if isinstance(times, (datetime, str)):
        times = [times]
    arr = list(np.atleast_1d(np.asarray(times, dtype=object)))
    if arr and isinstance(arr[0], (datetime, str)):
        return np.array([(_utc(x) - epoch).total_seconds() for x in arr])
    return np.asarray(times, dtype=float).reshape(-1)


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #

def geodetic_to_ecef(lat_deg, lon_deg, height_m=0.0, radius=EARTH_RADIUS):
    """Earth-fixed coordinates (m) of points on/above the spherical Earth."""
    la, lo = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    r = radius + np.asarray(height_m, dtype=float)
    return np.stack(np.broadcast_arrays(r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo),
                                        r * np.sin(la)), axis=-1)


def ecef_to_geodetic(xyz, radius=EARTH_RADIUS):
    """(lat, lon, height) of Earth-fixed points on the spherical Earth."""
    xyz = np.asarray(xyz, dtype=float)
    r = np.linalg.norm(xyz, axis=-1)
    lat = np.rad2deg(np.arcsin(np.clip(xyz[..., 2] / r, -1, 1)))
    lon = np.rad2deg(np.arctan2(xyz[..., 1], xyz[..., 0]))
    return lat, lon, r - radius


def enu_basis(lat_deg, lon_deg):
    """Rows: east, north, up unit vectors (ECEF) at a location."""
    la, lo = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    e = np.array([-np.sin(lo), np.cos(lo), 0.0])
    n = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    u = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return np.stack([e, n, u])


def ecef_to_enu(xyz, lat_deg, lon_deg, height_m=0.0, radius=EARTH_RADIUS):
    """Local east-north-up coordinates of ECEF points seen from a location."""
    o = geodetic_to_ecef(lat_deg, lon_deg, height_m, radius)
    return (np.asarray(xyz, dtype=float) - o) @ enu_basis(lat_deg, lon_deg).T


def solve_kepler(mean_anomaly, e, tol=1e-12, max_iter=50):
    """Eccentric anomaly E from M = E - e sin E (Newton iteration, radians)."""
    m = np.mod(np.asarray(mean_anomaly, dtype=float), 2 * np.pi)
    e = np.asarray(e, dtype=float)
    E = np.where(e < 0.8, m, np.pi * np.ones_like(m))
    for _ in range(max_iter):
        f = E - e * np.sin(E) - m
        dE = f / (1 - e * np.cos(E))
        E = E - dE
        if np.max(np.abs(dE)) < tol:
            break
    return E


def _true_to_mean(nu, e):
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    return E - e * np.sin(E)


def _rot(raan, inc, argp):
    """Perifocal -> inertial rotation matrices (..., 3, 3)."""
    cO, sO, ci, si, cw, sw = (np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc),
                              np.cos(argp), np.sin(argp))
    r = np.empty(np.broadcast(raan, inc, argp).shape + (3, 3))
    r[..., 0, 0] = cO * cw - sO * sw * ci
    r[..., 0, 1] = -cO * sw - sO * cw * ci
    r[..., 0, 2] = sO * si
    r[..., 1, 0] = sO * cw + cO * sw * ci
    r[..., 1, 1] = -sO * sw + cO * cw * ci
    r[..., 1, 2] = -cO * si
    r[..., 2, 0] = sw * si
    r[..., 2, 1] = cw * si
    r[..., 2, 2] = ci
    return r


def _body(body):
    """``(GM, radius, equatorial radius, J2, rotation)`` of the Earth, or of a :class:`~propagon.planets.World`."""
    if body is None or str(getattr(body, "name", body)).lower() == "earth":
        return GM_EARTH, EARTH_RADIUS, EARTH_RADIUS_EQ, J2, OMEGA_EARTH
    from .planets import _world
    w = _world(body)
    return w.gm, w.radius, w.equatorial_radius, w.j2, w.rotation


def orbit_period(semi_major_axis_m=None, altitude_m=None, body=None) -> float:
    """Orbital period in seconds, 2 pi sqrt(a^3 / GM)."""
    gm, radius = _body(body)[:2]
    a = semi_major_axis_m if semi_major_axis_m is not None else radius + altitude_m
    return float(2 * np.pi * np.sqrt(np.asarray(a, dtype=float) ** 3 / gm))


# --------------------------------------------------------------------------- #
# constellation
# --------------------------------------------------------------------------- #

@dataclass
class Constellation:
    """Orbital elements of a set of satellites (angles in degrees, a in m).

    All arrays have one entry per satellite. ``epoch`` is the UTC time at
    which the true anomalies (and the other elements) are given.
    ``frozen``: true, or one value for each satellite, if the lowest point of the
    orbit stays over the same latitude. Low satellites of Mars and the Moon fly
    such orbits; without it the lowest point drifts around the orbit.
    """
    semi_major_axis: np.ndarray
    eccentricity: np.ndarray
    inclination: np.ndarray
    raan: np.ndarray
    arg_perigee: np.ndarray
    true_anomaly: np.ndarray
    epoch: datetime = J2000
    names: list = field(default_factory=list)
    station_keeping: bool = False
    body: object = None                       # the Earth, "moon", "mars" or a propagon.planets.World (8.0)
    frozen: object = False

    def __post_init__(self):
        arrs = [np.atleast_1d(np.asarray(getattr(self, k), dtype=float)) for k in
                ("semi_major_axis", "eccentricity", "inclination", "raan", "arg_perigee",
                 "true_anomaly")]
        arrs = np.broadcast_arrays(*arrs)
        (self.semi_major_axis, self.eccentricity, self.inclination, self.raan,
         self.arg_perigee, self.true_anomaly) = (a.astype(float).copy() for a in arrs)
        if np.any(self.eccentricity >= 1) or np.any(self.eccentricity < 0):
            raise ValueError("eccentricity must be in [0, 1)")
        self.epoch = _utc(self.epoch)
        self.frozen = np.broadcast_to(np.asarray(self.frozen, bool), self.semi_major_axis.shape).copy()
        if not self.names:
            self.names = [f"sat{i}" for i in range(self.n_sat)]

    # ---------------- constructors ----------------
    @classmethod
    def custom(cls, altitude_m=None, eccentricity=0.0, inclination=0.0, raan=0.0,
               arg_perigee=0.0, true_anomaly=0.0, epoch=J2000, semi_major_axis=None,
               names=None, station_keeping=False, body=None):
        """Satellites from explicit elements. Give ``altitude_m`` (above the
        6371 km sphere or that of ``body``, circular orbits) or ``semi_major_axis``."""
        a = semi_major_axis if semi_major_axis is not None else \
            _body(body)[1] + np.asarray(altitude_m, dtype=float)
        return cls(a, eccentricity, inclination, raan, arg_perigee, true_anomaly, epoch,
                   list(names or []), station_keeping, body)

    @classmethod
    def gso(cls, n_sat: int = 1, longitude_deg: float = 0.0, spacing_deg: float | None = None,
            epoch=J2000):
        """Equally spaced geostationary satellites starting at ``longitude_deg``
        (spacing 360 / n_sat unless given)."""
        ep = _utc(epoch)
        sp = 360.0 / n_sat if spacing_deg is None else spacing_deg
        lon = longitude_deg + sp * np.arange(n_sat)
        nu = (lon + np.rad2deg(gmst(ep))) % 360.0
        return cls(GSO_RADIUS, 0.0, 0.0, 0.0, 0.0, nu, ep,
                   [f"GSO {lo % 360:.1f}E" for lo in lon], station_keeping=True)

    @classmethod
    def walker_delta(cls, altitude_m: float, inclination: float, n_planes: int,
                     sats_per_plane: int, phasing: int = 0, raan_offset: float = 0.0,
                     raan_spread: float = 360.0, epoch=J2000, station_keeping=False, body=None):
        """Walker delta pattern ``inclination: T/P/F`` with T = n_planes x
        sats_per_plane satellites on circular orbits. Plane p has RAAN
        ``raan_offset + p * raan_spread / P``; satellite s of plane p has the
        argument of latitude ``360 (s / S + p F / T)``."""
        P, S = int(n_planes), int(sats_per_plane)
        T = P * S
        p, s = np.meshgrid(np.arange(P), np.arange(S), indexing="ij")
        raan = raan_offset + p * raan_spread / P
        u = 360.0 * (s / S + p * phasing / T)
        names = [f"P{pi:02d}S{si:02d}" for pi, si in zip(p.ravel(), s.ravel())]
        return cls(_body(body)[1] + altitude_m, 0.0, inclination, raan.ravel(), 0.0,
                   u.ravel() % 360.0, epoch, names, station_keeping, body)

    @classmethod
    def from_tle(cls, text: str, station_keeping: bool = False):
        """Satellites from two-line element sets (optionally with a name line
        before each pair). Mean motion, eccentricity, inclination, RAAN,
        argument of perigee and mean anomaly are read; every satellite is
        propagated from its own epoch, which is converted to the epoch of
        the first one."""
        lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
        recs, name = [], None
        i = 0
        while i < len(lines):
            ln = lines[i]
            if ln.startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
                recs.append((name, ln, lines[i + 1]))
                name, i = None, i + 2
            else:
                name, i = ln.strip(), i + 1
        if not recs:
            raise ValueError("no two-line element sets found")
        el = []
        for nm, l1, l2 in recs:
            yy, doy = int(l1[18:20]), float(l1[20:32])
            year = 2000 + yy if yy < 57 else 1900 + yy
            ep = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1)
            inc, raan = float(l2[8:16]), float(l2[17:25])
            ecc = float("0." + l2[26:33].strip())
            argp, M = float(l2[34:42]), float(l2[43:51])
            n = float(l2[52:63]) * 2 * np.pi / 86400.0
            a = (GM_EARTH / n ** 2) ** (1 / 3)
            satnum = l1[2:7].strip()
            el.append((nm or f"NORAD {satnum}", ep, a, ecc, inc, raan, argp, M))
        ep0 = el[0][1]
        out = dict(a=[], e=[], i=[], O=[], w=[], nu=[], names=[])
        for nm, ep, a, ecc, inc, raan, argp, M in el:
            one = cls(a, ecc, inc, raan, argp, 0.0, ep, [nm], station_keeping)
            one.true_anomaly[:] = np.rad2deg(one._nu_from_mean(np.deg2rad(M)))
            # move every satellite to the common epoch
            dt = (ep0 - ep).total_seconds()
            O, w, Mt = one._elements_at(np.array([dt]))
            out["a"].append(a)
            out["e"].append(ecc)
            out["i"].append(inc)
            out["O"].append(float(np.rad2deg(O[0, 0])))
            out["w"].append(float(np.rad2deg(w[0, 0])))
            out["nu"].append(float(np.rad2deg(one._nu_from_mean(Mt[0, 0]))[0]))
            out["names"].append(nm)
        return cls(out["a"], out["e"], out["i"], out["O"], out["w"], out["nu"], ep0,
                   out["names"], station_keeping)

    # ---------------- basics ----------------
    @property
    def n_sat(self) -> int:
        return int(self.semi_major_axis.size)

    @property
    def altitude(self) -> np.ndarray:
        return self.semi_major_axis - self.radius

    @property
    def radius(self) -> float:
        """Radius in m of the sphere that the satellites fly around."""
        return _body(self.body)[1]

    def orbit_period(self) -> np.ndarray:
        """Orbital periods (s) of all satellites."""
        return 2 * np.pi * np.sqrt(self.semi_major_axis ** 3 / _body(self.body)[0])

    def __len__(self):
        return self.n_sat

    def subset(self, index) -> Constellation:
        idx = np.atleast_1d(np.arange(self.n_sat)[index])
        return Constellation(self.semi_major_axis[idx], self.eccentricity[idx],
                             self.inclination[idx], self.raan[idx], self.arg_perigee[idx],
                             self.true_anomaly[idx], self.epoch,
                             [self.names[i] for i in idx], self.station_keeping, self.body, self.frozen[idx])

    def __add__(self, other: Constellation) -> Constellation:
        o = other
        if o.epoch != self.epoch:
            raise ValueError("constellations must share the epoch")
        if _body(o.body) != _body(self.body):
            raise ValueError("constellations must fly around the same body")
        cat = np.concatenate
        return Constellation(cat([self.semi_major_axis, o.semi_major_axis]),
                             cat([self.eccentricity, o.eccentricity]),
                             cat([self.inclination, o.inclination]), cat([self.raan, o.raan]),
                             cat([self.arg_perigee, o.arg_perigee]),
                             cat([self.true_anomaly, o.true_anomaly]), self.epoch,
                             self.names + o.names, self.station_keeping and o.station_keeping, self.body,
                             cat([self.frozen, o.frozen]))

    # ---------------- propagation ----------------
    def _nu_from_mean(self, M):
        e = self.eccentricity.reshape((-1,) + (1,) * (np.ndim(M) - 1)) if np.ndim(M) else \
            self.eccentricity
        E = solve_kepler(M, e)
        return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))

    def mean_motion(self) -> np.ndarray:
        return np.sqrt(_body(self.body)[0] / self.semi_major_axis ** 3)

    def j2_rates(self):
        """Secular rates (rad/s) of RAAN, argument of perigee and mean anomaly
        (the latter includes the mean motion), first-order J2. In a ``frozen`` orbit the
        difference between north and south of the body (J3) holds the perigee still, and
        the satellite crosses the equator as often as before."""
        a, e, i = self.semi_major_axis, self.eccentricity, np.deg2rad(self.inclination)
        n = self.mean_motion()
        if self.station_keeping:
            return np.zeros_like(n), np.zeros_like(n), n
        p = a * (1 - e ** 2)
        _, _, equator, j2, _ = _body(self.body)
        k = 1.5 * n * j2 * (equator / p) ** 2
        d_raan = -k * np.cos(i)
        d_argp = 0.5 * k * (5 * np.cos(i) ** 2 - 1)
        d_m = n + 0.5 * k * np.sqrt(1 - e ** 2) * (3 * np.cos(i) ** 2 - 1)
        return d_raan, np.where(self.frozen, 0.0, d_argp), np.where(self.frozen, d_m + d_argp, d_m)

    def _elements_at(self, t):
        d_raan, d_argp, d_m = self.j2_rates()
        M0 = _true_to_mean(np.deg2rad(self.true_anomaly), self.eccentricity)
        t = t[None, :]
        raan = np.deg2rad(self.raan)[:, None] + d_raan[:, None] * t
        argp = np.deg2rad(self.arg_perigee)[:, None] + d_argp[:, None] * t
        M = M0[:, None] + d_m[:, None] * t
        return raan, argp, M

    def eci(self, times=0.0, velocity: bool = False):
        """Inertial (ECI) positions (n_sat, T, 3) in m at ``times`` (seconds
        after the epoch, or UTC datetimes); optionally also velocities."""
        t = _seconds(times, self.epoch)
        raan, argp, M = self._elements_at(t)
        e = self.eccentricity[:, None]
        a = self.semi_major_axis[:, None]
        E = solve_kepler(M, e)
        nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
        r = a * (1 - e * np.cos(E))
        pf = np.stack([r * np.cos(nu), r * np.sin(nu), np.zeros_like(r)], -1)
        R = _rot(raan, np.deg2rad(self.inclination)[:, None], argp)
        pos = np.einsum("stij,stj->sti", R, pf)
        if not velocity:
            return pos
        p = a * (1 - e ** 2)
        h = np.sqrt(_body(self.body)[0] / p)
        vf = np.stack([-h * np.sin(nu), h * (e + np.cos(nu)), np.zeros_like(r)], -1)
        return pos, np.einsum("stij,stj->sti", R, vf)

    def ecef(self, times=0.0, velocity: bool = False):
        """Earth-fixed positions (n_sat, T, 3); the Earth turns with the
        sidereal rate from its GMST at the epoch. Velocities (optional) are
        relative to the rotating Earth. For another ``body``: fixed to that body,
        whose prime meridian lies along the inertial x axis at the epoch."""
        t = _seconds(times, self.epoch)
        turn = _body(self.body)[4]
        th = (gmst(self.epoch) if turn == OMEGA_EARTH else 0.0) + turn * t
        c, s = np.cos(th), np.sin(th)
        rot = np.zeros((t.size, 3, 3))
        rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = c, s, -s, c, 1
        if not velocity:
            return np.einsum("tij,stj->sti", rot, self.eci(t))
        p, v = self.eci(t, velocity=True)
        pe = np.einsum("tij,stj->sti", rot, p)
        w = np.array([0.0, 0.0, turn])
        ve = np.einsum("tij,stj->sti", rot, v) - np.cross(w, pe)
        return pe, ve

    def ground_track(self, times):
        """Sub-satellite latitude, longitude (deg) and altitude (m), (n_sat, T)."""
        return ecef_to_geodetic(self.ecef(times), self.radius)

    def ue_perspective(self, lat_deg, lon_deg, height_m=0.0, times=0.0,
                       min_elevation_deg: float = 10.0) -> dict:
        """Satellites seen from a user: ENU positions (n_sat, T, 3), elevation
        and azimuth (deg; azimuth counter-clockwise from east, as in the rest
        of Propagon), slant range, radial velocity (m/s, positive when moving
        away) and the visibility mask ``elevation >= min_elevation_deg``."""
        pos, vel = self.ecef(times, velocity=True)
        enu = ecef_to_enu(pos, lat_deg, lon_deg, height_m, self.radius)
        venu = vel @ enu_basis(lat_deg, lon_deg).T
        rng = np.linalg.norm(enu, axis=-1)
        el = np.rad2deg(np.arcsin(np.clip(enu[..., 2] / rng, -1, 1)))
        az = np.rad2deg(np.arctan2(enu[..., 1], enu[..., 0]))
        rv = np.sum(enu * venu, -1) / rng
        return dict(enu=enu, velocity=venu, elevation=el, azimuth=az, range=rng,
                    radial_velocity=rv, visible=el >= min_elevation_deg,
                    times=_seconds(times, self.epoch))

    def dilution(self, lat_deg, lon_deg, times=0.0, min_elevation_deg: float = 5.0, height_m=0.0,
                 skyline=None, beacons=(), height_error: float | None = None) -> dict:
        """How well a receiver finds its place from these satellites, as with GPS on the Earth.

        Every satellite in view gives one distance, and all distances hold the error of the
        receiver's clock: four unknowns, for which it takes four satellites. The wider they stand
        apart in the sky, the less an error of the distances grows into one of the place.

        Returns the number of ``satellites`` above ``min_elevation_deg`` and, for each metre of
        error (rms, independent) in the distances, the error in m (rms) ``horizontal``,
        ``vertical``, ``position`` (these two together, called PDOP), ``time`` (of the clock, as a
        distance) and ``total`` (GDOP); infinite where fewer than four are in view. The shape is
        that of the places, which may be arrays, followed by the times.

        ``skyline``: azimuths from north over east and elevations in degrees that hide what lies
        below, for one place. ``beacons``: transmitters on the ground at known places, rows of
        ``(latitude, longitude, height in m)``. They count like satellites where the round world
        does not hide them; hills between them are left out. ``height_error``: the height is known
        from a map, to this many times the error of a distance; then three satellites are enough."""
        la, lo, hu = (np.ravel(q) for q in np.broadcast_arrays(*(np.asarray(q, float) for q in (lat_deg, lon_deg, height_m))))
        shape = np.broadcast_shapes(np.shape(lat_deg), np.shape(lon_deg), np.shape(height_m))
        if skyline is not None and la.size > 1:
            raise ValueError("a skyline belongs to one place")
        sats, R = self.ecef(times), self.radius
        ground = [geodetic_to_ecef(*b, R) for b in beacons]
        need = 4 if height_error is None else 3
        known = np.zeros((4, 4)) if height_error is None else np.diag([0, 0, 1 / height_error ** 2, 0])
        out = {k: np.full((la.size, sats.shape[1]), np.inf) for k in ("horizontal", "vertical", "position", "time", "total")}
        number = np.zeros((la.size, sats.shape[1]), int)
        for u in range(la.size):
            enu = ecef_to_enu(sats, la[u], lo[u], hu[u], R)
            way = enu / np.linalg.norm(enu, axis=-1, keepdims=True)
            el = np.rad2deg(np.arcsin(np.clip(way[..., 2], -1, 1)))
            seen = el >= min_elevation_deg
            if skyline is not None:
                a, h = (np.asarray(q, float) for q in skyline)
                order = np.argsort(a % 360)
                az = np.rad2deg(np.arctan2(way[..., 0], way[..., 1])) % 360
                seen &= el > np.interp(az, (a % 360)[order], h[order], period=360)
            rows = np.concatenate([way, np.ones(way.shape[:-1] + (1,))], -1)
            normal = np.einsum("sti,stj,st->tij", rows, rows, seen) + known
            number[u] = seen.sum(0)
            for b in ground:
                x = ecef_to_enu(b, la[u], lo[u], hu[u], R)
                far = np.linalg.norm(x)
                x = x / far
                low = -(R + hu[u]) * x[2]                                              # way to where the line comes nearest to the centre of the world
                if low <= 0 or low >= far or (R + hu[u]) ** 2 - low ** 2 >= R ** 2:
                    x = np.append(x, 1.0)
                    normal, number[u] = normal + np.outer(x, x), number[u] + 1
            good = np.flatnonzero((number[u] >= need) & (np.linalg.det(normal) > 1e-9))
            q = np.diagonal(np.linalg.inv(normal[good]), axis1=1, axis2=2)
            for k, part in dict(horizontal=[0, 1], vertical=[2], position=[0, 1, 2], time=[3], total=[0, 1, 2, 3]).items():
                out[k][u, good] = np.sqrt(q[:, part].sum(1))
        return {k: v.reshape(shape + v.shape[1:]) for k, v in dict(satellites=number, **out).items()}

    def tracks(self, lat_deg, lon_deg, times, height_m: float = 1.5,
               min_elevation_deg: float | None = None, pointing: str = "ue") -> list:
        """One :class:`~propagon.layout.Track` per satellite in the user's
        local frame (east = +x, north = +y, the user at (0, 0, height_m)),
        for ``Transmitter(track=...)``. ``pointing="ue"`` turns the antenna
        boresight to the user (Earth-fixed beam), ``"nadir"`` to the Earth's
        centre. With ``min_elevation_deg`` only satellites that are visible
        at some time are returned (``track.par['index']`` is the satellite)."""
        v = self.ue_perspective(lat_deg, lon_deg, 0.0, times,
                                -90.0 if min_elevation_deg is None else min_elevation_deg)
        t = v["times"]
        out = []
        up = np.array([0.0, 0.0, self.radius])
        for k in range(self.n_sat):
            if min_elevation_deg is not None and not v["visible"][k].any():
                continue
            pos = v["enu"][k]
            tgt = np.array([0.0, 0.0, height_m]) if pointing == "ue" else -up
            d = tgt[None] - pos
            bearing = np.rad2deg(np.arctan2(d[:, 1], d[:, 0]))
            tilt = np.rad2deg(np.arctan2(-d[:, 2], np.hypot(d[:, 0], d[:, 1])))
            tr = Track(pos.copy(), t - t[0], np.stack([bearing, tilt, np.zeros_like(t)], 1),
                       name=self.names[k])
            tr.par.update(index=k, elevation=v["elevation"][k], azimuth=v["azimuth"][k],
                          visible=v["visible"][k], start_time=self.epoch + timedelta(seconds=t[0]))
            out.append(tr)
        return out

    def serving(self, lat_deg, lon_deg, times, min_elevation_deg: float = 10.0) -> np.ndarray:
        """Index of the highest-elevation visible satellite per time (-1 if none)."""
        v = self.ue_perspective(lat_deg, lon_deg, 0.0, times, min_elevation_deg)
        el = np.where(v["visible"], v["elevation"], -np.inf)
        idx = np.argmax(el, axis=0)
        return np.where(np.isfinite(el.max(0)), idx, -1)


def satellite_from_ue(lat_deg, lon_deg, elevation_deg, azimuth_deg, altitude_m,
                      epoch=J2000, inclination: float | None = None) -> Constellation:
    """A satellite on a circular orbit that is at ``elevation_deg`` and
    ``azimuth_deg`` (counter-clockwise from east) above the user at the epoch.
    The orbit plane goes through the satellite's sub-point with the given
    ``inclination`` (default: the smallest inclination that reaches the
    sub-point's latitude, ascending pass)."""
    Rs = EARTH_RADIUS + altitude_m
    el, az = np.deg2rad(elevation_deg), np.deg2rad(azimuth_deg)
    # slant range on the sphere (law of cosines)
    d = -EARTH_RADIUS * np.sin(el) + np.sqrt((EARTH_RADIUS * np.sin(el)) ** 2
                                             + Rs ** 2 - EARTH_RADIUS ** 2)
    los = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    p = geodetic_to_ecef(lat_deg, lon_deg, 0.0) + d * (los @ enu_basis(lat_deg, lon_deg))
    ep = _utc(epoch)
    th = gmst(ep)
    c, s = np.cos(th), np.sin(th)
    r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ p      # ECEF -> ECI
    lat_s = np.arcsin(r[2] / Rs)
    inc = np.deg2rad(inclination) if inclination is not None else max(abs(lat_s), 1e-9)
    if abs(np.sin(lat_s)) > np.sin(inc) + 1e-12:
        raise ValueError("inclination too small to reach the satellite's latitude")
    u = np.arcsin(np.clip(np.sin(lat_s) / np.sin(inc), -1, 1))   # argument of latitude
    lon_i = np.arctan2(r[1], r[0])
    raan = lon_i - np.arctan2(np.cos(inc) * np.sin(u), np.cos(u))
    return Constellation(Rs, 0.0, np.rad2deg(inc), np.rad2deg(raan) % 360, 0.0,
                         np.rad2deg(u) % 360, ep, ["sat"])


def lunar_relays(names=("LCRNS", "LCNS", "LNSS", "polar")) -> Constellation:
    """Planned relay satellites of the Moon, one per name, on 1 January 2027: ``"LCRNS"``
    (NASA, 30 hours), ``"LCNS"`` (ESA Moonlight, 24 hours) and ``"LNSS"`` (JAXA, 13 hours) stay
    longest over the south pole, ``"polar"`` flies low over both poles in 6 hours.

    The elements are those of Iiyama and Gao, arXiv:2510.25161, Table II, in the axes of
    the Moon at the start (that of LCRNS belongs to 1 March 2027)."""
    table = {"LCRNS": (11315.94, 0.692, 59.373, 321.019, 92.494, 0.0), "LCNS": (9748.14, 0.700, 50.638, 91.603, 94.344, 2.344),
             "LNSS": (6541.40, 0.600, 62.940, 304.170, 90.013, 0.0), "polar": (3870.0, 0.0, 89.986, 34.191, 67.166, 7.026)}
    names = [names] if isinstance(names, str) else list(names)
    a, e, i, raan, argp, nu = np.array([table[n] for n in names]).T
    return Constellation(a * 1e3, e, i, raan, argp, nu, datetime(2027, 1, 1, tzinfo=timezone.utc), names, body="moon")
