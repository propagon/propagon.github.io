"""Links between the Earth, the Moon, Mars and the other planets.

::

    from propagon import deepspace as ds

    v = ds.view("mars", "2028-01-15")                 # as seen from the Earth
    v.light_time / 60, v.sun_angle                    # minutes, degrees between Mars and the Sun
    ds.conjunctions("2027-01-01", "2032-01-01")       # when the Sun stands in the way
    ds.sky("mars", 18.44, 77.45, "2028-01-15T12:00")  # Earth and Sun over Jezero crater

    link = ds.Link("mars", fc=8.42e9, power_w=100, tx_gain_dbi=46.7, station="34 m")
    link.budget("2028-01-15")["data_rate"]            # bit/s

Positions of the planets come from the approximate elements of JPL (Standish and Williams 1992,
valid from 1800 to 2050), the Moon's from a short series fitted to JPL's ephemeris DE421
(``tools/fit_moon.py``), and the way Mars and the Moon turn from the constants of the
International Astronomical Union in NASA's file pck00011.tpc. This is meant for radio links:
the direction of Mars is good to about 0.05 degrees and its distance to 0.1 %. Do not steer a
spacecraft with it. Times are UTC, and the 69 seconds to the time scale of the ephemerides are included.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .orbit import Constellation, _utc, ecef_to_enu, gmst, julian_date
from .planets import MARS, MOON, _world

__all__ = ["AU", "SUN_RADIUS", "STATIONS", "MARS_ORBITERS", "View", "Link", "position", "view", "conjunctions", "sky", "station_sky", "sun_height",
           "mars_season", "mars_orbiters", "relay_view", "contact", "stationary_view", "RelayLink", "dish_gain", "noise_free_delay", "remedies", "places"]

C = 299792458.0
AU = 1.495978707e11
SUN_RADIUS = 6.957e8
_BOLTZMANN_DB = 10 * math.log10(1.380649e-23)
_OBLIQUITY = 23.43928
_MOON_SHARE = 1 / (1 + 81.3005690699)                       # of the Earth's and the Moon's mass

# a (au), e, inclination, mean longitude, longitude of perihelion, of the node (degrees), then their change per century:
# https://ssd.jpl.nasa.gov/planets/approx_pos.html, Table 1. "earth" is the common centre of mass of Earth and Moon.
_ELEMENTS = {
    "venus": (0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255,
              0.00000390, -0.00004107, -0.00078890, 58517.81538729, 0.00268329, -0.27769418),
    "earth": (1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0,
              0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0),
    "mars": (1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891,
             0.00001847, 0.00007882, -0.00813131, 19140.30268499, 0.44441088, -0.29257343),
    "jupiter": (5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909,
                -0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106),
    "saturn": (9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448,
               -0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794),
}
# Degrees and degrees per century: mean longitude of the Moon (against the equinox of 2000), D, M, P, F
_MOON_ANGLES = ((218.3164477, 481266.48426321), (297.8501921, 445267.1114034), (357.5291092, 35999.0502909), (134.9633964, 477198.8675055),
                (93.2720950, 483202.0175233))
# Angles of the turning of the Moon in pck00011.tpc (degrees, per century), and their shares in the pole and the prime meridian
_MOON_WOBBLE = np.array([
    (125.045, -1935.5364525, -3.8787, 1.5419, 3.5610), (250.089, -3871.072905, -0.1204, 0.0239, 0.1208), (260.008, 475263.3328725, 0.0700, -0.0278, -0.0642),
    (176.625, 487269.629985, -0.0172, 0.0068, 0.0158), (357.529, 35999.0509575, 0, 0, 0.0252), (311.589, 964468.49931, 0.0072, -0.0029, -0.0066),
    (134.963, 477198.869325, 0, 0.0009, -0.0047), (276.617, 12006.300765, 0, 0, -0.0046), (34.226, 63863.5132425, 0, 0, 0.0028),
    (15.134, -5806.6093575, -0.0052, 0.0008, 0.0052), (119.743, 131.84064, 0, 0, 0.0040), (239.961, 6003.1503825, 0, 0, 0.0019),
    (25.053, 473327.79642, 0.0043, -0.0009, -0.0044)])

# Ground stations of NASA's Deep Space Network: latitude, longitude, height in m
STATIONS = {"goldstone": (35.426, -116.890, 970.0), "madrid": (40.431, -4.248, 830.0), "canberra": (-35.402, 148.981, 690.0)}
# Antennas of these stations: gain in dBi and noise temperature in K of antenna and receiver, without air, at 8.42 and 32 GHz. Middle of the
# stations in the DSN handbook 810-005: 34 m in module 104 rev. Q, Table 9 and appendix A; 70 m in module 101 rev. I, Tables 2 and 4.
_DISHES = {"34 m": dict(diameter=34.0, X=(68.3, 15.5), Ka=(79.0, 18.0)), "70 m": dict(diameter=70.0, X=(74.6, 11.7))}


# ---- time and places -------------------------------------------------------------------
def _days(times):
    """Days after 1 January 2000, 12 h (TDB), as a flat array, and whether ``times`` was a single time."""
    single = isinstance(times, (str, datetime, np.datetime64)) or np.ndim(times) == 0
    each = [times] if single else list(times)
    each = [t.astype("datetime64[us]").item() if isinstance(t, np.datetime64) else t for t in each]
    return np.array([julian_date(t) - 2451545.0 for t in each]) + 69.184 / 86400, single


def _equatorial(x, y, z):
    c, s = math.cos(math.radians(_OBLIQUITY)), math.sin(math.radians(_OBLIQUITY))
    return np.stack([x, c * y - s * z, s * y + c * z], -1)


def _planet(name, d):
    """Metres from the Sun, axes of the Earth's equator of 2000."""
    q = np.array(_ELEMENTS[name])
    a, e, inc, lon, peri, node = (q[:6, None] + q[6:, None] * d / 36525)
    inc, node, w = np.radians(inc), np.radians(node), np.radians(peri - node)
    M = np.radians((lon - peri + 180) % 360 - 180)
    E = M + e * np.sin(M)
    for _ in range(8):
        E += (M - E + e * np.sin(E)) / (1 - e * np.cos(E))
    p, q = a * (np.cos(E) - e) * AU, a * np.sqrt(1 - e * e) * np.sin(E) * AU
    cw, sw, cn, sn, ci, si = np.cos(w), np.sin(w), np.cos(node), np.sin(node), np.cos(inc), np.sin(inc)
    return _equatorial((cw * cn - sw * sn * ci) * p - (sw * cn + cw * sn * ci) * q, (cw * sn + sw * cn * ci) * p - (sw * sn - cw * cn * ci) * q,
                       sw * si * p + cw * si * q)


@functools.lru_cache(maxsize=1)
def _moon_series():
    return json.loads((Path(__file__).parent / "data" / "moon_series.json").read_text(encoding="utf-8"))


def _moon(d):
    """Metres from the Earth to the Moon, axes of the Earth's equator of 2000."""
    T, s = d / 36525, _moon_series()
    L, *angles = (np.radians(a + b * T) for a, b in _MOON_ANGLES)

    def add(part, wave):
        terms = np.array(s[part]["terms"])
        base = s[part]["base"] + [0.0, 0.0]
        return base[0] + base[1] * T + terms[:, 4] @ wave(terms[:, :4] @ np.array(angles))
    lon, lat, r = L + np.radians(add("longitude", np.sin)), np.radians(add("latitude", np.sin)), 1e3 * add("distance", np.cos)
    return _equatorial(r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * np.sin(lat))


def _place(body, d):
    """Metres from the Sun."""
    name = str(getattr(body, "name", body)).lower()
    if name == "sun":
        return np.zeros((len(d), 3))
    if name in ("earth", "moon"):
        return _planet("earth", d) + _moon(d) * (1 - _MOON_SHARE if name == "moon" else -_MOON_SHARE)
    if name not in _ELEMENTS:
        raise ValueError(f"unknown body {body!r}; one of sun, moon, {', '.join(_ELEMENTS)}")
    return _planet(name, d)


def position(body, times, center="sun"):
    """Position ``(T, 3)`` in m of ``"sun"``, ``"earth"``, ``"moon"``, ``"mars"``, ``"venus"``, ``"jupiter"`` or
    ``"saturn"`` against ``center``, in the axes of the Earth's equator of the year 2000. ``times``: UTC
    ``datetime`` objects or ISO strings, one or many (one gives ``(3,)``)."""
    d, single = _days(times)
    p = _place(body, d) - _place(center, d)
    return p[0] if single else p


def _axes(world, d):
    """Rotation matrices (T, 3, 3) from the axes of the year 2000 to those fixed to the world: x through its
    prime meridian, z to its north pole."""
    T, w = d / 36525, _world(world)
    if w.name == "Mars":
        slow = np.radians([79.398797, 166.325722, 95.391654])[:, None] + np.radians(0.5042615) * T
        ra = 317.269202 - 0.10927547 * T + 0.419057 * np.sin(slow[0])
        dec = 54.432516 - 0.05827105 * T + 1.591274 * np.cos(slow[1])
        turn = 176.049863 + 350.891982443297 * d + 0.584542 * np.sin(slow[2])
    elif w.name == "Moon":
        a = np.radians(_MOON_WOBBLE[:, :1] + _MOON_WOBBLE[:, 1:2] * T)
        ra = 269.9949 + 0.0031 * T + _MOON_WOBBLE[:, 2] @ np.sin(a)
        dec = 66.5392 + 0.0130 * T + _MOON_WOBBLE[:, 3] @ np.cos(a)
        turn = 38.3213 + 13.17635815 * d - 1.4e-12 * d * d + _MOON_WOBBLE[:, 4] @ np.sin(a)
    elif w.name == "Earth":                                     # precession of the equinoxes (IAU 1976, first order)
        z, th = np.radians(0.640616 * T), np.radians(0.556753 * T)
        spin = np.array([gmst(datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=float(v) - 69.184 / 86400)) for v in d])
        return _turn(spin, 2) @ _turn(-z, 2) @ _turn(th, 1) @ _turn(-z, 2)
    else:
        raise ValueError(f"the turning of {w.name} is not known here")
    ra, dec, turn = np.radians(ra), np.radians(dec), np.radians(turn % 360)
    return _turn(turn, 2) @ _turn(np.pi / 2 - dec, 0) @ _turn(np.pi / 2 + ra, 2)


def _turn(angle, axis):
    c, s = np.cos(angle), np.sin(angle)
    m = np.zeros((len(angle), 3, 3))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m[:, axis, axis], m[:, i, i], m[:, j, j], m[:, i, j], m[:, j, i] = 1, c, c, s, -s
    return m


# ---- what one sees from the other ------------------------------------------------------
@dataclasses.dataclass
class View:
    """A line of sight. Arrays over the times, or numbers for one time.

    ``distance`` m; ``light_time`` s one way; ``speed`` m/s, positive when the distance grows;
    ``sun_angle`` degrees at the receiver between the other end and the Sun (Sun-Earth-probe angle);
    ``far_sun_angle`` the same at the other end; ``sun_distance`` m at which the line passes the centre of
    the Sun; ``behind_sun``: the Sun stands closer than the other end, near the line."""

    distance: np.ndarray
    light_time: np.ndarray
    speed: np.ndarray
    sun_angle: np.ndarray
    far_sun_angle: np.ndarray
    sun_distance: np.ndarray
    receiver_to_sun: np.ndarray
    far_to_sun: np.ndarray

    @property
    def behind_sun(self):
        """The line passes the Sun between its two ends."""
        return (np.asarray(self.sun_angle) < 90) & (np.asarray(self.far_sun_angle) < 90)

    def doppler(self, fc):
        """Shift in Hz of a carrier ``fc``, without the turning of the two worlds."""
        return -np.asarray(self.speed) / C * fc


def _angle(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, -1)))


def _look(rx, tx, speed, single):
    """View between two places given against the Sun."""
    los = tx - rx
    r = np.linalg.norm(los, axis=-1)
    along = np.clip(np.sum(-rx * los, -1) / r ** 2, 0, 1)
    near = np.linalg.norm(rx + along[:, None] * los, axis=-1)
    q = [r, r / C, speed, _angle(los, -rx), _angle(-los, -tx), near, np.linalg.norm(rx, axis=-1), np.linalg.norm(tx, axis=-1)]
    return View(*((float(v[0]) for v in q) if single else q))


def view(body, times, observer="earth") -> View:
    """How ``observer`` sees ``body`` at the ``times`` (UTC), centre to centre."""
    d, single = _days(times)
    rx, tx = _place(observer, d), _place(body, d)
    dt = 0.02
    later = np.linalg.norm(_place(body, d + dt) - _place(observer, d + dt), axis=-1)
    before = np.linalg.norm(_place(body, d - dt) - _place(observer, d - dt), axis=-1)
    return _look(rx, tx, (later - before) / (2 * dt * 86400), single)


def conjunctions(start, end, body="mars", limit: float = 2.3) -> list:
    """Times when ``body`` passes behind the Sun and the line to it comes closer to the Sun than
    ``limit`` degrees. X-band telemetry starts to fail near 2.3 degrees, Ka-band near 1 degree (DSN
    handbook 810-005, module 106). Returns dicts with ``start``, ``end``, ``closest`` (UTC), ``angle``
    (smallest angle in degrees) and ``days``."""
    a, b = _utc(start), _utc(end)
    step = 0.05
    n = int((b - a).total_seconds() / 86400 / step) + 1
    d = julian_date(a) - 2451545.0 + 69.184 / 86400 + step * np.arange(n)
    v = _look(_place("earth", d), _place(body, d), np.zeros(n), False)
    near = np.r_[False, (v.sun_angle < limit) & v.behind_sun, False]
    edges = np.flatnonzero(np.diff(near.astype(int)))
    out = []
    for i, j in zip(edges[::2], edges[1::2]):
        k = i + int(np.argmin(v.sun_angle[i:j]))
        t = [a + timedelta(days=float(step * q)) for q in (i, j - 1, k)]
        out.append(dict(start=t[0], end=t[1], closest=t[2], angle=float(v.sun_angle[k]), days=float(step * (j - i))))
    return out


def _local(world, lat, lon):
    """Rows: east, north, up in the axes fixed to the world."""
    la, lo = math.radians(lat), math.radians(lon)
    return np.array([[-math.sin(lo), math.cos(lo), 0], [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)],
                     [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]])


def _direction(world, lat, lon, height, targets, d):
    """Azimuth (from north over east), elevation, and distance of targets (T, 3) given from the world's centre."""
    enu = _local(world, lat, lon)
    p = np.einsum("ij,tjk,tk->ti", enu, _axes(world, d), targets) - np.array([0, 0, _world(world).radius + height])
    r = np.linalg.norm(p, axis=-1)
    return np.degrees(np.arctan2(p[:, 0], p[:, 1])) % 360, np.degrees(np.arcsin(p[:, 2] / r)), r


def sky(world, lat: float, lon: float, times, height: float = 0.0, target="earth", skyline=None) -> dict:
    """Where ``target`` (``"earth"``) and the Sun stand over a place on ``"mars"`` or the ``"moon"``.

    ``lat``, ``lon`` in degrees (planetocentric, east positive). Returns ``azimuth`` (degrees from north over east),
    ``elevation``, ``distance``, ``sun_azimuth``, ``sun_elevation``, ``sun_angle`` between both, and
    ``visible``: above the horizon, or above ``skyline = (azimuths, elevations)`` from :func:`propagon.planets.skyline`.
    The world is a sphere: on Mars the direction of "up" differs from the true one by up to 0.35 degrees."""
    d, single = _days(times)
    here = _place(world, d)
    az, el, r = _direction(world, lat, lon, height, _place(target, d) - here, d)
    saz, sel, _ = _direction(world, lat, lon, height, -here, d)
    if skyline is None:
        floor = np.zeros(len(d))
    else:
        a, h = (np.asarray(q, float) for q in skyline)
        order = np.argsort(a % 360)
        floor = np.interp(az, (a % 360)[order], h[order], period=360)
    out = dict(azimuth=az, elevation=el, distance=r, sun_azimuth=saz, sun_elevation=sel,
               sun_angle=_angle(_place(target, d) - here, -here), visible=el > floor)
    return {k: v[0] for k, v in out.items()} if single else out


def station_sky(station, times, body="mars") -> dict:
    """``azimuth`` and ``elevation`` in degrees and ``distance`` in m of ``body`` from a ground station on the Earth: a name of
    :data:`STATIONS` or ``(latitude, longitude, height)``."""
    lat, lon, h = STATIONS[station.lower()] if isinstance(station, str) else station
    q = sky("earth", lat, lon, times, h, target=body)
    return {k: q[k] for k in ("azimuth", "elevation", "distance", "sun_angle", "visible")}


def sun_height(world, lat, lon, times):
    """Height of the Sun in degrees over the horizon of a place (90 minus this is the solar zenith angle)."""
    return sky(world, lat, lon, times)["sun_elevation"]


def mars_season(times):
    """Season of Mars in degrees, L_s: 0 spring, 90 summer, 180 autumn, 270 winter of its north. Mars is farthest
    from the Sun at 71 and closest at 251; dust storms come mostly between 180 and 360."""
    d, single = _days(times)
    up = np.linalg.inv(_axes(MARS, d))[:, :, 2]
    r, v = _place("mars", d), _place("mars", d + 0.5) - _place("mars", d - 0.5)
    normal = np.cross(r, v)
    normal /= np.linalg.norm(normal, axis=-1)[:, None]
    spring = np.cross(up, normal)                               # where the Sun crosses the equator northwards, seen from Mars
    ahead = np.cross(normal, spring)
    ls = np.degrees(np.arctan2(np.sum(-r * ahead, -1), np.sum(-r * spring, -1))) % 360
    return float(ls[0]) if single else ls


# ---- relays ----------------------------------------------------------------------------
# Height of the lowest and highest point in km and inclination in degrees; nominal orbits, not positions of a given day.
MARS_ORBITERS = {"Mars Reconnaissance Orbiter": (255, 320, 92.7), "Mars Odyssey": (400, 400, 93.1), "Trace Gas Orbiter": (400, 400, 74.0),
                 "stationary": (17038.5, 17038.5, 0.0)}


def mars_orbiters(names=("Mars Reconnaissance Orbiter", "Mars Odyssey", "Trace Gas Orbiter"), longitudes=(0.0, 120.0, 240.0),
                  epoch="2027-01-01") -> Constellation:
    """Relay satellites of Mars as a :class:`~propagon.orbit.Constellation`: names of :data:`MARS_ORBITERS`. ``"stationary"``
    gives one satellite over each of the ``longitudes`` of the equator, 17,039 km high, which turn with Mars.

    Orbits have the real height and tilt, but the place of each satellite on its orbit is made up:
    use them for how often and how long a relay is in view, not for the passes of a given day."""
    names, rows = [names] if isinstance(names, str) else list(names), []
    for k, n in enumerate(names):
        low, high, tilt = MARS_ORBITERS[n]
        a, e = MARS.radius + 500 * (low + high), (high - low) / (2 * MARS.radius / 1e3 + high + low)
        rows += [(a, 0, 0, 0, 0, lo, f"stationary {lo:g}E") for lo in longitudes] if n == "stationary" else [(a, e, tilt, 50.0 * k, 270.0, 100.0 * k, n)]
    if "stationary" in names and len(set(names)) > 1:
        raise ValueError("stationary satellites hold their place and the others drift: ask for them separately")
    a, e, i, node, peri, nu = np.array([r[:6] for r in rows], float).T
    return Constellation(a, e, i, node, peri, nu, _utc(epoch), [r[6] for r in rows], "stationary" in names, "mars")


def relay_view(times, lead: float = 60.0, body="mars") -> tuple:
    """A relay on the orbit of the Earth, ``lead`` degrees ahead of it (60: the point L4; -60: L5), as a way
    around the Sun. Returns the views from the Earth to the relay and from the relay to ``body``."""
    d, single = _days(times)

    def relay(d):
        e = _planet("earth", d)
        n = np.array([0, -math.sin(math.radians(_OBLIQUITY)), math.cos(math.radians(_OBLIQUITY))])
        a = math.radians(lead)
        return e * math.cos(a) + np.cross(n, e) * math.sin(a)
    earth, far, s = _place("earth", d), _place(body, d), relay(d)
    speed = [(np.linalg.norm(relay(d + .02) - _place(q, d + .02), axis=-1) - np.linalg.norm(relay(d - .02) - _place(q, d - .02), axis=-1)) / 3456
             for q in ("earth", body)]
    return _look(earth, s, speed[0], single), _look(s, far, speed[1], single)


def contact(satellites: Constellation, lat: float, lon: float, skyline=None, min_elevation: float = 0.0, days: float = 30.0, step: float = 30.0,
            start=None) -> dict:
    """How long relay satellites are in view of a place on their world: ``minutes`` per local day in which at least one is seen,
    ``passes`` per local day, ``longest_pass`` and ``longest_gap`` in minutes.

    ``skyline = (azimuths, elevations)`` from :func:`propagon.planets.skyline` hides what stands behind the hills; without it the
    ground is smooth. ``min_elevation`` in degrees holds as well (use -90 with a skyline from a mountain top, where the horizon lies below 0).
    ``days``: local days to follow, ``step`` in s."""
    world = _world(satellites.body or "earth")
    n = int(round(days * world.day / step))
    t0 = satellites.epoch if start is None else _utc(start)
    seen = np.zeros(n, bool)
    if skyline is not None:
        a, h = (np.asarray(q, float) for q in skyline)
        order = np.argsort(a % 360)
        a, h = (a % 360)[order], h[order]
    for i in range(0, n, 20000):
        sec = (t0 - satellites.epoch).total_seconds() + step * np.arange(i, min(i + 20000, n))
        p = ecef_to_enu(satellites.ecef(sec), lat, lon, 0.0, world.radius)
        el = np.degrees(np.arctan2(p[..., 2], np.hypot(p[..., 0], p[..., 1])))
        up = el > min_elevation
        if skyline is not None:
            up &= el > np.interp(np.degrees(np.arctan2(p[..., 0], p[..., 1])) % 360, a, h, period=360)
        seen[i:i + len(sec)] = up.any(0) if up.shape[-1] == len(sec) else up.any(-1)
    edge = np.flatnonzero(np.diff(np.r_[False, seen, False].astype(int)))
    rise, fall = edge[::2], edge[1::2]
    gaps = np.diff(np.r_[0, np.c_[rise, fall].ravel(), n])[::2]
    return dict(minutes=float(seen.mean() * world.day / 60), passes=len(rise) / days, longest_pass=float((fall - rise).max(initial=0) * step / 60),
                longest_gap=float(gaps.max() * step / 60))


def stationary_view(world, lat: float, lon: float, skyline=None) -> dict:
    """Satellites over the equator that turn with their world, as seen from a place: ``height`` of their orbit in m, the
    ``best_elevation`` in degrees, and the ``longitudes`` of the equator (degrees of the circle) over which a satellite is in view."""
    w = _world(world)
    if w.name == "Moon":
        raise ValueError("the Moon turns too slowly: a stationary orbit would lie where the Earth pulls satellites away")
    a = (w.gm / w.rotation ** 2) ** (1 / 3)
    east = np.radians(lon + np.arange(0, 360, 0.25))
    p = ecef_to_enu(np.stack([a * np.cos(east), a * np.sin(east), 0 * east], -1), lat, lon, 0.0, w.radius)
    p = p.reshape(-1, 3)
    el, az = np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1]))), np.degrees(np.arctan2(p[:, 0], p[:, 1])) % 360
    floor = 0.0 if skyline is None else np.interp(az, np.asarray(skyline[0], float) % 360, np.asarray(skyline[1], float), period=360)
    return dict(height=a - w.radius, best_elevation=float(el.max()), longitudes=float(np.mean(el > floor) * 360))


@dataclasses.dataclass
class RelayLink:
    """A link between the ground of a world and a satellite over it, in free space.

    ``height`` of the satellite in m or ``"stationary"``; ``noise_k``: of the receiver and what its antenna sees; ``bandwidth`` in Hz;
    ``losses_db``: pointing, polarization, circuits; ``gap_db``: how far the code stays from Shannon's limit."""

    world: object = "mars"
    height: object = 400e3
    fc: float = 401.6e6
    power_w: float = 8.5
    tx_gain_dbi: float = 0.0
    rx_gain_dbi: float = 0.0
    noise_k: float = 500.0
    bandwidth: float = 2e6
    losses_db: float = 0.0
    gap_db: float = 3.0

    def budget(self, elevation_deg=30.0) -> dict:
        """``distance`` m, ``delay`` s one way, ``free_space_db``, ``snr_db``, ``data_rate`` bit/s, and ``doppler``: Hz at most, when
        the satellite passes the horizon on a round orbit, without the turning of the world."""
        w, e = _world(self.world), np.radians(np.asarray(elevation_deg, float))
        still = self.height == "stationary"
        h = stationary_view(w, 0, 0)["height"] if still else float(self.height)
        r = np.sqrt((w.radius * np.sin(e)) ** 2 + 2 * w.radius * h + h * h) - w.radius * np.sin(e)
        free = 20 * np.log10(4 * math.pi * r * self.fc / C)
        snr = 10 * math.log10(self.power_w) + self.tx_gain_dbi + self.rx_gain_dbi - self.losses_db - free - _BOLTZMANN_DB - 10 * math.log10(self.noise_k * self.bandwidth)
        rate = self.bandwidth * np.log2(1 + 10 ** ((snr - self.gap_db) / 10))
        doppler = 0.0 if still else math.sqrt(w.gm / (w.radius + h)) * w.radius / (w.radius + h) * self.fc / C
        return dict(distance=r, delay=r / C, free_space_db=free, snr_db=snr, data_rate=rate, doppler=doppler)


# ---- link budget -----------------------------------------------------------------------
def dish_gain(diameter: float, fc: float, efficiency: float = 0.6) -> float:
    """Gain in dBi of a dish of ``diameter`` m."""
    return 10 * math.log10(efficiency * (math.pi * diameter * fc / C) ** 2)


def noise_free_delay(delay_1, fc_1, delay_2, fc_2):
    """The delay of a link without the plasma on its way, from delays (s) measured at two frequencies.
    A plasma delays a signal in proportion to 1 / f^2, and two frequencies are enough to take that out."""
    a, b = float(fc_1) ** 2, float(fc_2) ** 2
    return (a * np.asarray(delay_1) - b * np.asarray(delay_2)) / (a - b)


@dataclasses.dataclass
class Link:
    """A link from a spacecraft or a rover near ``body`` to a ground station on the Earth.

    ``power_w`` and ``tx_gain_dbi``: of the far end; ``station``: ``"34 m"`` or ``"70 m"`` antenna of the Deep Space
    Network, or ``(gain in dBi, noise temperature in K, diameter in m)``. ``losses_db``: circuits, pointing and
    receiver. ``elevation``: at the station, for air and noise; ``rain_db``: rain and clouds there.
    ``bits_db``: Eb/N0 that the code needs (turbo code of rate 1/6: about -0.1 dB); ``margin_db``: kept in reserve;
    ``max_rate``: bit/s that the radio can send at most. ``burst_sfu``: a radio burst of the Sun."""

    body: object = "mars"
    fc: float = 8.42e9
    power_w: float = 100.0
    tx_gain_dbi: float = 46.7
    station: object = "34 m"
    losses_db: float = 2.0
    elevation: float = 30.0
    rain_db: float = 0.0
    bits_db: float = 0.0
    margin_db: float = 3.0
    max_rate: float = math.inf
    burst_sfu: float = 0.0
    outage: float = 0.01

    def antenna(self):
        """Gain in dBi, noise temperature in K under clear air at ``elevation``, and diameter in m of the ground station."""
        from .absorption import slant_path_loss_db
        if not isinstance(self.station, str):
            return tuple(float(v) for v in self.station)
        d, f = _DISHES[self.station], self.fc / 1e9
        band = "X" if f < 20 else "Ka"
        if band not in d:
            raise ValueError(f"the {self.station} antenna has no receiver near {f:.0f} GHz")
        through = 10 ** (-float(slant_path_loss_db(f, self.elevation)) / 10)
        return (d[band][0] + 20 * math.log10(f / (8.42 if band == "X" else 32.0)), d[band][1] + 275 * (1 - through) + 2.725 * through, d["diameter"])

    def budget(self, times, seen: View | None = None) -> dict:
        """The link at the ``times``: ``free_space_db``, ``air_db``, ``noise_k``, ``pr_n0_db`` (dB-Hz), ``scintillation``
        (index m near the Sun), ``fade_margin_db`` that holds the outage below ``outage``, and ``data_rate`` in bit/s."""
        from . import spaceweather as sw
        from .absorption import slant_path_loss_db
        v = seen if seen is not None else view(self.body, times)
        r, angle = np.asarray(v.distance), np.asarray(v.sun_angle)
        gain, noise, size = self.antenna()
        air = float(slant_path_loss_db(self.fc / 1e9, self.elevation)) + self.rain_db
        noise = noise + 275 * (1 - 10 ** (-self.rain_db / 10))
        flux = sw.solar_flux(self.fc, distance=np.asarray(v.receiver_to_sun)) + self.burst_sfu
        sun = np.vectorize(lambda s, q: sw.sun_noise(self.fc, gain, q, flux=s, diameter=size))(flux, angle)
        warm = 0.0
        if str(getattr(self.body, "name", self.body)).lower() == "moon":
            warm = sw.disc_noise(self.fc, gain, 0.0, 225.0, math.degrees(math.asin(MOON.radius / float(np.mean(r)))), size)
        total = noise + sun + warm
        free = 20 * np.log10(4 * math.pi * r * self.fc / C)
        n0 = _BOLTZMANN_DB + 10 * np.log10(total)
        pr = 10 * math.log10(self.power_w) + self.tx_gain_dbi - self.losses_db - free - air + gain - n0
        m = np.where(v.behind_sun, sw.scintillation(self.fc, angle), 0.0)
        fade = np.vectorize(lambda q: sw.fade_margin(q, self.outage))(m)
        rate = np.minimum(10 ** ((pr - self.bits_db - self.margin_db - fade) / 10), self.max_rate)
        out = dict(distance=r, light_time=r / C, sun_angle=angle, free_space_db=free, air_db=np.full(np.shape(r), air), noise_k=total,
                   sun_noise_k=sun, moon_noise_k=np.full(np.shape(r), warm), pr_n0_db=pr, scintillation=m, fade_margin_db=fade, data_rate=rate)
        return {k: (float(q) if np.ndim(q) == 0 else np.asarray(q)) for k, q in out.items()}




def remedies(link: Link, time) -> list:
    """What helps a link at a bad moment: dicts with ``name``, ``data_rate`` in bit/s, ``scintillation``, ``sun_angle``
    in degrees and ``note``. The first is the link as it is.

    * the receiver codes over minutes, much longer than one fade, and needs no reserve for fading;
    * a larger antenna, and four antennas of 34 m together;
    * Ka-band (32 GHz) from the same dish with a third of the power, which turbulence near the Sun disturbs less;
    * a relay on the orbit of the Earth 60 degrees ahead or behind (a 5 m dish, 100 W, 300 K), so that no part of the
      way passes near the Sun. The rate is that of the weaker of its two hops. No such relay exists today."""
    v = view(link.body, time)

    def row(name, q, seen, note, drop=0.0):
        b = q.budget(time, seen)
        rate = min(b["data_rate"] * 10 ** ((b["fade_margin_db"] if drop else 0) / 10), q.max_rate)
        return dict(name=name, data_rate=float(rate), scintillation=float(b["scintillation"]), sun_angle=float(b["sun_angle"]), note=note)
    out = [row("as it is", link, v, ""), row("coding over minutes", link, v, "in theory: it adds minutes of delay, and the receiver must still follow the phase", 1.0)]
    if link.fc < 20e9 and isinstance(link.station, str):
        if link.station != "70 m":
            out.append(row("70 m antenna", dataclasses.replace(link, station="70 m"), v, "three exist in the world"))
        g, t, d = dataclasses.replace(link, station="34 m").antenna()
        four = row("four 34 m antennas", dataclasses.replace(link, station="34 m"), v, "their signals are added")
        out.append({**four, "data_rate": min(4 * four["data_rate"], link.max_rate)})
        ka = dataclasses.replace(link, fc=32e9, power_w=link.power_w / 3, tx_gain_dbi=link.tx_gain_dbi + 20 * math.log10(32e9 / link.fc), station="34 m")
        out.append(row("Ka-band", ka, v, "a narrow beam, and rain at the station weakens it"))
    dish = (dish_gain(5.0, link.fc), 300.0, 5.0)
    best = None
    for lead, name in ((60, "relay ahead of the Earth (L4)"), (-60, "relay behind the Earth (L5)")):
        near, far = relay_view(time, lead, link.body)
        up = row(name, dataclasses.replace(link, station=dish, elevation=90.0), far, "keeps the contact, at the low rate of a small dish; has to be built and launched")
        down = row(name, dataclasses.replace(link, power_w=100.0, tx_gain_dbi=dish[0]), near, "")
        q = {**up, "data_rate": min(up["data_rate"], down["data_rate"])}
        if best is None or q["data_rate"] > best["data_rate"]:
            best = q
    return out + [best]


# ---- places ----------------------------------------------------------------------------
def places(world=None) -> dict:
    """Landing places and other places of Mars and the Moon by name (``"jezero"``, ``"apollo17"``, ...): ``world``, ``name``, ``lat``,
    ``lon``, ``what`` and ``skyline``, the ``(azimuths, elevations)`` of the hills around it for :func:`sky`."""
    rows = json.loads((Path(__file__).parent / "data" / "world_places.json").read_text(encoding="utf-8"))["places"]
    want = None if world is None else _world(world).name.lower()
    return {r["id"]: {**{k: r[k] for k in ("world", "name", "lat", "lon", "what")}, "skyline": (np.arange(72) * 5.0, np.array(r["skyline"]))}
            for r in rows if want in (None, r["world"])}
