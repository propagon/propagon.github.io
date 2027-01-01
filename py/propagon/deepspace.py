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

from .orbit import EARTH_RADIUS, Constellation, _utc, ecef_to_enu, gmst, julian_date
from .planets import MARS, MOON, _world

__all__ = ["AU", "SUN_RADIUS", "STATIONS", "MARS_ORBITERS", "BANDS", "CODES", "ELECTRA", "SIGNALS", "LANDERS", "View", "Link", "Uplink", "RelayLink", "Landing", "position", "view", "conjunctions", "sky",
           "station_sky", "sun_height", "local_time", "mars_season", "mars_orbiters", "relay_view", "contact", "stationary_view", "landing", "navigation_satellites", "navigation", "dish_gain",
           "noise_free_delay", "allowed", "weather_loss_db", "clock_rate", "clock_gain", "remedies", "places"]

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

# Ground stations on the Earth: latitude, longitude, height in m. NASA's Deep Space Network first, then the deep space stations of Europe, Japan, China and
# India (to 0.01 degrees) and NASA's station for the Moon at White Sands.
STATIONS = {"goldstone": (35.426, -116.890, 970.0), "madrid": (40.431, -4.248, 830.0), "canberra": (-35.402, 148.981, 690.0),
            "cebreros": (40.45, -4.37, 794.0), "new norcia": (-31.05, 116.19, 252.0), "malargue": (-35.78, -69.40, 1550.0), "usuda": (36.13, 138.36, 1470.0),
            "jiamusi": (46.49, 130.77, 90.0), "kashi": (38.42, 76.71, 1270.0), "byalalu": (12.90, 77.37, 840.0), "white sands": (32.54, -106.61, 1460.0)}
_NASA = ("goldstone", "madrid", "canberra")
# Antennas of the Deep Space Network: gain in dBi, noise temperature in K of antenna and receiver without air, and EIRP in dBm of the usual transmitter. Gain and
# noise at 8.42, 26 and 32 GHz: middle of the stations in the DSN handbook 810-005, 34 m in module 104 rev. Q, Tables 5 and 9 and appendix A; 70 m in module 101 rev. I,
# Tables 2 and 4. Transmitters at 23 and 34 GHz: 250 and 300 W, module 104, Tables 3 and 4. The rest: Deep Space Communications (DESCANSO, 2014), chapter 2, Tables
# 2-1 to 2-3, with 20 kW.
_DISHES = {"34 m": dict(diameter=34.0, S=(56.8, 26.1, 128.7), X=(68.3, 15.5, 139.6), K=(77.2, 33.0, 127.7), Ka=(79.0, 18.0, 133.6)),
           "70 m": dict(diameter=70.0, S=(63.6, 15.0, 135.6), X=(74.6, 11.7, 145.8))}
_CENTRE = dict(S=(2.295, 2.115), X=(8.42, 7.17), K=(26.25, 22.85), Ka=(32.0, 34.45))   # GHz down and up at which these gains hold
# The 34 m stations receive signals above -85 dBm, as from near the Moon, with 20 dB less gain in the receiver. That adds noise, in K: module 104, section 2.1.2,
# and at 26 GHz Table 5 (156 K in place of 33; other places of the module say 180 K more, which would cost another 0.6 dB on a link from the Moon).
_STRONG, _STRONG_K = -85.0, dict(X=20.0, K=123.0, Ka=70.0)

# Bands for space research in MHz. The Moon counts as near the Earth: the bands of deep space are only for spacecraft beyond 2 million km. Near the Earth:
# ITU-R SA.364-6, Table 5. At the Moon: the frequency plan SFCG 32-2R6 (2025) as shown by ITU-R working party 7B; 390-405, 2400-2480, 2503.5-2655, 3500-3800
# and 5855-5925 MHz are in the plan without an allocation for it yet. 2483.5-2500 MHz: the navigation signal of the Moon (LunaNet Interoperability
# Specification, version 5, Table B-25; propagon.lunanet). At Mars: Proximity-1 (CCSDS 211.1).
BANDS = {
    "moon": {"to the earth": ((2200, 2290), (8450, 8500), (25500, 27000)), "from the earth": ((2025, 2110), (7190, 7235), (22550, 23150)),
             "ground to orbit": ((435, 450), (2200, 2290), (27000, 27500)), "orbit to ground": ((390, 450), (2025, 2110), (2483.5, 2500), (23150, 23550)),
             "on the ground": ((390, 405), (410, 420), (435, 450), (2400, 2480), (2503.5, 2655), (3500, 3800), (5150, 5835), (5855, 5925), (25250, 25500),
                               (27225, 28350))},
    "mars": {"to the earth": ((2290, 2300), (8400, 8450), (31800, 32300)), "from the earth": ((2110, 2120), (7145, 7190), (34200, 34700)),
             "ground to orbit": ((390, 405),), "orbit to ground": ((435, 450),)}}
# One mission near the Moon gets 10 MHz of the band at 8.5 GHz: Recommendation SFCG 5-1R7 (2024), and LunaNet Interoperability Specification 5 (2025), B.4, note 4.
# At most 6 bit/s for each Hz, which the densest mode of satellite television comes near with 256 kinds of symbols (ITU-R BO.1784-1).
_CHANNEL, _DENSEST = {(8450, 8500): 10}, 6.0

# Vapour in g/m3 on an average day at the ground, and loss of vapour, clouds and rain straight up at 32 GHz, above that of an average day, in dB, which is not
# passed in 90, 95 and 99 % of the time. Goldstone, Madrid and Canberra: measured with radiometers for 9 to more than 20 years (DSN handbook 810-005, module 105 rev. E of
# October 2015, year averages of Tables 16 to 18; vapour: IPN Progress Report 42-199D, Tables 2 and 3); Cebreros lies 10 km from Madrid's station. The others: computed with
# tools/make_station_weather.py from the world maps of ITU-R P.836-6, P.840-9 and P.837-8, except the vapour at White Sands, which was measured. The same at 26 GHz: Tables 19 to 21.
_VAPOUR = {"goldstone": 4.13, "madrid": 6.45, "canberra": 7.38, "cebreros": 6.45, "new norcia": 8.99, "malargue": 4.52, "usuda": 4.71, "jiamusi": 4.20,
           "kashi": 4.97, "byalalu": 14.57, "white sands": 3.38}
_WEATHER = {"goldstone": (0.068, 0.110, 0.431), "madrid": (0.186, 0.436, 1.257), "canberra": (0.146, 0.317, 1.233), "cebreros": (0.186, 0.436, 1.257),
            "new norcia": (0.184, 0.265, 1.430), "malargue": (0.109, 0.198, 0.596), "usuda": (0.303, 0.549, 2.525), "jiamusi": (0.290, 0.403, 1.564),
            "kashi": (0.112, 0.161, 0.316), "byalalu": (0.181, 0.237, 2.263), "white sands": (0.151, 0.207, 0.338)}
_WEATHER_26 = {"goldstone": (0.082, 0.134, 0.473), "madrid": (0.199, 0.430, 0.946), "canberra": (0.175, 0.336, 1.001), "cebreros": (0.199, 0.430, 0.946)}

# Eb/N0 in dB that the receivers needed for one wrong bit in a million, their own losses included: the Mars Reconnaissance Orbiter (DESCANSO article 12, 2006).
# The decoders of the Deep Space Network take 3.2, 4.8 and 6 million coded bits per second at the rates 1/2, 1/3 and 1/6 (810-005, module 208 Rev. C)
CODES = {"turbo 1/6": 0.9, "turbo 1/3": 1.2, "turbo 1/2": 1.9, "convolutional and Reed-Solomon": 3.2, "Reed-Solomon": 6.8}
_DECODERS = {"turbo 1/6": 1.0e6, "turbo 1/3": 1.6e6, "turbo 1/2": 1.6e6}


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


def _equinox(d):
    """Rotation matrices (T, 3, 3) from the axes of the Earth's equator of 2000 to those of the day: precession of the equinoxes (IAU 1976, first order)."""
    z, th = np.radians(0.640616 * d / 36525), np.radians(0.556753 * d / 36525)
    return _turn(-z, 2) @ _turn(th, 1) @ _turn(-z, 2)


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
    elif w.name == "Earth":
        spin = np.array([gmst(datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=float(v) - 69.184 / 86400)) for v in d])
        return _turn(spin, 2) @ _equinox(d)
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
    (smallest angle in degrees) and ``days``, in steps of 0.05 days."""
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


def _rim(skyline, azimuth):
    """Elevation in degrees of the skyline ``(azimuths, elevations)`` at ``azimuth``; 0 without a skyline."""
    if skyline is None:
        return np.zeros(np.shape(azimuth))
    a, h = (np.asarray(q, float) for q in skyline)
    order = np.argsort(a % 360)
    return np.interp(azimuth, (a % 360)[order], h[order], period=360)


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
    floor = _rim(skyline, az)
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


def local_time(world, lon: float, times):
    """Local solar time in hours at longitude ``lon`` of ``"mars"`` or the ``"moon"``: 12 when the Sun stands highest. One hour is 1/24 of its solar day.
    At longitude 0 of the Moon, the middle of its near side, it is 0 at new Moon and 12 at full Moon."""
    d, single = _days(times)
    sun = np.einsum("tjk,tk->tj", _axes(world, d), -_place(world, d))
    h = (12 + (lon - np.degrees(np.arctan2(sun[:, 1], sun[:, 0]))) / 15) % 24
    return float(h[0]) if single else h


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


# ---- clocks ----------------------------------------------------------------------------
# m3/s2, from JPL's ephemeris DE440. Then what the gravity and the turning of a world cost a clock at sea level (Moon, Mars: at height 0), in s per s:
# the Earth by definition of the International Astronomical Union, the Moon and Mars from Ashby and Patla (arXiv:2507.21388, Table 2)
_GM = {"sun": 1.32712440041e20, "jupiter": 1.267127641e17, "saturn": 3.79405848e16, "earth": 3.98600435507e14, "moon": 4.902800118e12, "mars": 4.2828375816e13}
_GROUND_CLOCK = {"earth": 6.969290134e-10, "moon": 3.13881e-11, "mars": 1.40781e-10}


def _slower(body, orbit, d):
    """Seconds per second that a clock at ``body`` loses against one that rests far from the Sun and all planets."""
    name = str(getattr(body, "name", body)).lower()
    if name not in _GROUND_CLOCK:
        raise ValueError(f"unknown body {body!r}; clocks are known for {', '.join(_GROUND_CLOCK)}")

    def speed(q):
        return (_place(q, d + 0.05) - _place(q, d - 0.05)) / 8640.0
    sun = -sum(_GM[q] * speed(q) for q in ("jupiter", "saturn")) / sum(_GM[q] for q in ("sun", "jupiter", "saturn"))      # the big planets pull it around
    slow = _GM["sun"] / np.linalg.norm(_place(name, d), axis=-1) + 0.5 * np.sum((speed(name) + sun) ** 2, -1)
    for q in ("earth", "moon", "jupiter"):
        if q != name:
            slow = slow + _GM[q] / np.linalg.norm(_place(name, d) - _place(q, d), axis=-1)
    if orbit is None:
        return slow / C ** 2 + _GROUND_CLOCK[name]
    return (slow + 1.5 * _GM[name] / (_world(name).radius + float(np.mean(orbit)))) / C ** 2


def clock_rate(body, times, against="earth", orbit=None):
    """Microseconds a day that a clock on ``body`` gains on one on ``against``; negative if it runs slower.

    A clock runs slower where gravity is strong and when it moves fast. ``body`` and ``against``: ``"earth"``, ``"moon"`` or ``"mars"``, at sea level
    or height 0. ``orbit``: the clock on ``body`` flies around it instead, in a circle at this height in m or between the two heights ``(low, high)``
    (mean over one turn).

    Over many years a clock on the Moon gains 56.1 and one on Mars 487.7 microseconds a day, between 344 and 613 over the years, most when Mars is far from
    the Sun. Ashby and Patla print 56.05 and 477.60 for the same formula and ephemeris. The second is close to the middle between the highest and the lowest
    value, 478.5, and not to the average over time: our reading. Turyshev (arXiv:2606.13726) estimates 487.9. Left out: the swing within
    a day as the world turns, up to 2 microseconds on the Earth, and the height of the place, 0.004 microseconds a day per km on Mars."""
    d, single = _days(times)
    gain = (_slower(against, None, d) - _slower(body, orbit, d)) * 86400e6
    return float(gain[0]) if single else gain


def clock_gain(body, start, end, against="earth", orbit=None) -> float:
    """Microseconds that a clock on ``body`` gains on one on ``against`` between two times, as in :func:`clock_rate`."""
    a, b = _days([start, end])[0]
    d = np.linspace(a, b, max(int(4 * abs(b - a)), 1) + 1)
    rate = (_slower(against, None, d) - _slower(body, orbit, d)) * 86400e6
    return float(np.sum(0.5 * (rate[1:] + rate[:-1])) * (d[1] - d[0]))


# ---- relays ----------------------------------------------------------------------------
# Height of the lowest and highest point in km and inclination in degrees; nominal orbits, not positions of a given day. At work at the end of 2026: Mars
# Reconnaissance Orbiter and Trace Gas Orbiter (Mars Express helps out at times). Mars Odyssey ran out of fuel, and its mission ended on 7 December 2026.
MARS_ORBITERS = {"Mars Reconnaissance Orbiter": (255, 320, 92.7), "Mars Odyssey": (400, 400, 93.1), "Trace Gas Orbiter": (400, 400, 74.0),
                 "stationary": (17038.5, 17038.5, 0.0)}


def mars_orbiters(names=("Mars Reconnaissance Orbiter", "Trace Gas Orbiter"), longitudes=(0.0, 120.0, 240.0), epoch="2027-01-01") -> Constellation:
    """Relay satellites of Mars as a :class:`~propagon.orbit.Constellation`: names of :data:`MARS_ORBITERS`, by default the two that serve the rovers at the
    end of 2026. ``"Mars Odyssey"`` did so until December 2026. ``"stationary"`` gives one satellite over each of the ``longitudes`` of the equator,
    17,039 km high, which turn with Mars; none has been built yet.

    Orbits have the real height and tilt, and the lowest point of that of Mars Reconnaissance Orbiter stays over the south pole, as in reality. The place of each satellite
    on its orbit is made up: use them for how often and how long a relay is in view, not for the passes of a given day."""
    names, rows = [names] if isinstance(names, str) else list(names), []
    for k, n in enumerate(names):
        low, high, tilt = MARS_ORBITERS[n]
        a, e = MARS.radius + 500 * (low + high), (high - low) / (2 * MARS.radius / 1e3 + high + low)
        rows += [(a, 0, 0, 0, 0, lo, f"stationary {lo:g}E") for lo in longitudes] if n == "stationary" else [(a, e, tilt, 50.0 * k, 270.0, 100.0 * k, n)]
    if "stationary" in names and len(set(names)) > 1:
        raise ValueError("stationary satellites hold their place and the others drift: ask for them separately")
    a, e, i, node, peri, nu = np.array([r[:6] for r in rows], float).T
    return Constellation(a, e, i, node, peri, nu, _utc(epoch), [r[6] for r in rows], "stationary" in names, "mars", frozen=True)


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


def _overhead(satellites, lat, lon, skyline, min_elevation, days, step, start):
    """Follows satellites over a place: yields, for 20,000 steps at a time, elevation in degrees, distance in m and whether each is in view, (satellites, steps)."""
    world = _world(satellites.body or "earth")
    n = int(round(days * world.day / step))
    t0 = satellites.epoch if start is None else _utc(start)
    for i in range(0, n, 20000):
        sec = (t0 - satellites.epoch).total_seconds() + step * np.arange(i, min(i + 20000, n))
        p = ecef_to_enu(satellites.ecef(sec), lat, lon, 0.0, world.radius)
        if p.shape[0] == len(sec) and p.ndim == 3 and p.shape[1] != len(sec):
            p = np.swapaxes(p, 0, 1)
        p = p.reshape(-1, len(sec), 3)
        flat = np.hypot(p[..., 0], p[..., 1])
        el = np.degrees(np.arctan2(p[..., 2], flat))
        up = el > min_elevation
        if skyline is not None:
            up &= el > _rim(skyline, np.degrees(np.arctan2(p[..., 0], p[..., 1])) % 360)
        yield el, np.hypot(flat, p[..., 2]), up


def contact(satellites: Constellation, lat: float, lon: float, skyline=None, min_elevation: float = 0.0, days: float = 30.0, step: float = 30.0,
            start=None) -> dict:
    """How long relay satellites are in view of a place on their world: ``minutes`` per local day in which at least one is seen,
    ``passes`` per local day, ``longest_pass`` and ``longest_gap`` in minutes.

    ``skyline = (azimuths, elevations)`` from :func:`propagon.planets.skyline` hides what stands behind the hills; without it the
    ground is smooth. ``min_elevation`` in degrees holds as well (use -90 with a skyline from a mountain top, where the horizon lies below 0).
    ``days``: local days to follow, ``step`` in s. Near the Moon the pull of the Earth, which is left out, turns high orbits by up to 100 degrees
    within 120 days: follow them for days or weeks, not for a year."""
    world = _world(satellites.body or "earth")
    seen = np.concatenate([up.any(0) for _, _, up in _overhead(satellites, lat, lon, skyline, min_elevation, days, step, start)])
    n = len(seen)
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
    return dict(height=a - w.radius, best_elevation=float(el.max()), longitudes=float(np.mean(el > _rim(skyline, az)) * 360))


# The relay radio Electra of the Mars Reconnaissance Orbiter and of the rovers since 2012 (Proximity-1, 390 to 450 MHz): bit/s and the power in dBm at the antenna
# that each needs, with a convolutional code up to 1024 kbit/s and without one at 2048 (DESCANSO article 12, 2006, Table 2-4; between its two values on a line).
ELECTRA = {1000 * 2 ** k: (-130.8 + 31.2 * k / 10 if k < 11 else -91.1) for k in range(12)}


@dataclasses.dataclass
class RelayLink:
    """A link between the ground of a world and a satellite over it, in free space.

    ``height`` of the satellite in m or ``"stationary"``; ``noise_k``: of the receiver and what its antenna sees; ``bandwidth`` in Hz;
    ``losses_db``: pointing, polarization, circuits; ``gap_db``: how far the code stays from Shannon's limit.
    ``radio``: a table of bit/s and the power in dBm that each needs, such as :data:`ELECTRA` of the Mars relays; then the link runs at the fastest rate that
    fits, ``margin_db`` below its power, and ``noise_k``, ``bandwidth`` and ``gap_db`` are not used."""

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
    radio: dict | None = None
    margin_db: float = 3.0

    def _rate(self, r):
        """Received dBm, and bit/s, over ``r`` metres."""
        level = 10 * math.log10(self.power_w) + 30 + self.tx_gain_dbi + self.rx_gain_dbi - self.losses_db - 20 * np.log10(4 * math.pi * r * self.fc / C)
        if self.radio is None:
            snr = level - 30 - _BOLTZMANN_DB - 10 * math.log10(self.noise_k * self.bandwidth)
            return level, self.bandwidth * np.log2(1 + 10 ** ((snr - self.gap_db) / 10))
        steps, need = (np.array(q, float) for q in zip(*sorted(self.radio.items(), key=lambda q: q[1])))
        return level, np.r_[0.0, np.maximum.accumulate(steps)][np.searchsorted(need, level - self.margin_db, side="right")]

    def budget(self, elevation_deg=30.0) -> dict:
        """``distance`` m, ``delay`` s one way, ``free_space_db``, ``received_dbm``, ``snr_db``, ``data_rate`` bit/s, and ``doppler``: Hz at most, when
        the satellite passes the horizon on a round orbit, without the turning of the world."""
        w, e = _world(self.world), np.radians(np.asarray(elevation_deg, float))
        still = self.height == "stationary"
        h = stationary_view(w, 0, 0)["height"] if still else float(self.height)
        r = np.sqrt((w.radius * np.sin(e)) ** 2 + 2 * w.radius * h + h * h) - w.radius * np.sin(e)
        level, rate = self._rate(r)
        doppler = 0.0 if still else math.sqrt(w.gm / (w.radius + h)) * w.radius / (w.radius + h) * self.fc / C
        return dict(distance=r, delay=r / C, free_space_db=20 * np.log10(4 * math.pi * r * self.fc / C), received_dbm=level,
                    snr_db=level - 30 - _BOLTZMANN_DB - 10 * math.log10(self.noise_k * self.bandwidth), data_rate=rate, doppler=doppler)

    def per_day(self, satellites: Constellation, lat: float, lon: float, skyline=None, min_elevation: float = 10.0, days: float = 20.0, step: float = 10.0,
                start=None) -> dict:
        """Data that a place gets through relay satellites that pass over it, with the link following the distance: ``volume`` in bits per local day,
        ``per_pass`` (mean) and ``best_pass`` in bits, ``passes`` per local day, ``minutes`` of contact per local day, and ``rate``: bit/s every ``step``
        seconds. With several satellites in view the link takes the fastest. The arguments are those of :func:`contact`; ``height`` of this link is not used."""
        rate = np.concatenate([np.where(up, self._rate(r)[1], 0.0).max(0) for _, r, up in _overhead(satellites, lat, lon, skyline, min_elevation, days, step, start)])
        edge = np.flatnonzero(np.diff(np.r_[False, rate > 0, False].astype(int)))
        each = np.array([rate[i:j].sum() * step for i, j in zip(edge[::2], edge[1::2])])
        return dict(volume=float(rate.sum() * step / days), per_pass=float(each.mean()) if len(each) else 0.0, best_pass=float(each.max(initial=0.0)),
                    passes=len(each) / days, minutes=float((rate > 0).sum() * step / 60 / days), rate=rate)


# ---- landing on Mars -------------------------------------------------------------------
# Spacecraft that sent all the way down: speed in m/s through the air, angle below the horizon in degrees, mass over drag times area in kg/m2, and lift over drag,
# where they were 3522.2 km from the middle of Mars. From NASA's Planetary Mission Entry Vehicles Quick Reference Guide 4.1 (2023), with the angles of Pathfinder
# and Schiaparelli turned from the stars to the air, which moves with Mars. The angle of Opportunity is JPL's (IPN Progress Report 42-150C).
LANDERS = {"Pathfinder": (7480.0, 13.6, 61.5, 0.0), "Opportunity": (5390.0, 12.0, 89.0, 0.0), "Phoenix": (5600.0, 13.0, 65.0, 0.0),
           "Curiosity": (5800.0, 16.0, 146.0, 0.24), "Schiaparelli": (5790.0, 13.0, 75.2, 0.0), "InSight": (5523.0, 12.0, 65.0, 0.0),
           "Perseverance": (5330.0, 16.18, 143.2, 0.248)}


@dataclasses.dataclass
class Landing:
    """The way of a spacecraft through the air of Mars (:func:`landing`): ``time`` in s after it was 3522.2 km from the middle of Mars, ``height`` in m over the
    mean radius, ``speed`` in m/s through the air, ``density`` of that air in kg/m3 and ``braking`` in units of the Earth's gravity."""

    time: np.ndarray
    height: np.ndarray
    speed: np.ndarray
    density: np.ndarray
    braking: np.ndarray

    def electrons(self, direction="side") -> np.ndarray:
        """Electrons per m3 in the hot gas around the spacecraft at each ``time``: on the way of a wave that leaves to the ``"side"`` or straight to the
        ``"back"``, or before the heat shield (``"front"``). JPL's formula for Mars (IPN Progress Report 42-150C, equations 18 and 19); to the side the
        geometric mean of front and back, which is the curve that JPL drew for Perseverance (42-233B). It was fitted in 1964 for 4.3 to 9.1 km/s and for an air with
        a third of the carbon dioxide that Mars has; JPL still used it for Curiosity and Perseverance and calls it good to a factor of ten."""
        front, back = (n * 1e6 * (self.density / 1e3) ** 0.95 * (self.speed / 1e3) ** k for n, k in ((1.5e10, 11.8), (1.83e9, 10.37)))
        return {"front": front, "side": np.sqrt(front * back), "back": back}[direction]

    def critical_frequency(self, direction="side") -> float:
        """Hz: a wave below it is stopped at the worst moment. The factor of ten in the electrons is one of three here."""
        return float(math.sqrt(80.6 * self.electrons(direction).max()))

    def silence(self, fc) -> dict:
        """When the gas stops a wave of ``fc`` Hz: first and last second after the entry, or ``None``, towards the ``"back"`` and the ``"side"``. The signal
        fades then or breaks off; how deep it falls, the formula does not tell. For the seven landers at 401.6 MHz ten times more electrons start it 11 to 21 s
        earlier and end it 7 to 13 s later. Ten times fewer start it 12 to 27 s later and end it 7 to 19 s earlier, and two landers then lose nothing to the back."""
        out = {}
        for way in ("back", "side"):
            shut = self.time[self.electrons(way) > float(fc) ** 2 / 80.6]
            out[way] = (float(shut[0]), float(shut[-1])) if len(shut) else None
        return out


def landing(spacecraft: str = "Perseverance", *, speed=None, angle=None, ballistic=None, lift=None, air: float = 1.0) -> Landing:
    """How a spacecraft falls through the air of Mars, until 450 m/s, where a parachute opens, or the ground::

        landing("Curiosity").silence(401.6e6)                  # {'back': (40, 95), 'side': (28, 102)}: seconds after the entry
        landing("Curiosity").silence(8.4e9)                    # None: these waves pass
        landing("Curiosity", ballistic=400).silence(401.6e6)   # the same way in with a heavier craft

    At five to seven km/s the air in front glows and gives off electrons. For about a minute they stop the relay radio at 401.6 MHz.

    ``spacecraft``: one of :data:`LANDERS`; its numbers can be changed one by one: ``speed`` in m/s through the air and ``angle`` in degrees below the horizon at the start,
    ``ballistic``: mass over drag times area in kg/m2, ``lift`` over drag, held upward. ``air``: density against that of a mean day (6.1 hPa and 210 K at
    the ground, 140 K above 60 km); high up the real air can have half or twice as much. Mars does not turn under the craft in this model.

    Compared with what JPL measured (``tools/check_missions.py landing``): with four landers the signal faded or broke off at a time between those of ``side`` and
    ``back`` and came back between the two others, to within 7 s, and with two more this took as long as ``back`` says, to within 6 s. At 8.4 GHz Opportunity
    and Curiosity lost nothing, as computed. Nothing here was fitted to them. Pathfinder is the warning: its antenna looked to the back, where the formula
    stays below the limit, and yet it was lost at 8.4 GHz. JPL calls a wave safe only at three times :meth:`Landing.critical_frequency`."""
    from .spaceweather import _air_density
    v, down, load, up = (a if b is None else float(b) for a, b in zip(LANDERS[spacecraft], (speed, angle, ballistic, lift)))
    h = np.arange(0.0, 200e3 + 1, 1000.0)
    ln_rho = np.log(air * _air_density(h)[0] * 44.0 * 1.66053907e-27)
    gm, radius, g0, dt = _GM["mars"], 3389.5e3, 9.80665, 0.1

    def change(s):
        v, a, r = s
        rho = math.exp(np.interp(r - radius, h, ln_rho))
        drag, g = 0.5 * rho * v * v / load, gm / r ** 2
        return np.array([-drag - g * math.sin(a), drag * up / v + (v / r - g / v) * math.cos(a), v * math.sin(a)]), rho, drag / g0

    s, t, rows = np.array([v, -math.radians(down), 3522.2e3]), 0.0, []
    while s[0] > 450 and s[2] > radius:
        if s[2] > 3530e3 or t > 3600:
            raise ValueError("this way is too flat: the spacecraft leaves the air again")
        k1, rho, braking = change(s)
        rows.append((t, s[2] - radius, s[0], rho, braking))
        k2 = change(s + dt / 2 * k1)[0]
        k3 = change(s + dt / 2 * k2)[0]
        s, t = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + change(s + dt * k3)[0]), t + dt
    return Landing(*np.array(rows).T)


# ---- link budget -----------------------------------------------------------------------
# Navigation satellites of the Earth, heard past its edge: carrier in Hz; angle in degrees off the line to the middle of the Earth at which the main beam is
# strongest, and its bend in dB per square degree; power in dBW sent past the edge of the Earth. The beams follow the level that NASA's receiver LuGRE measured on
# the Moon on 3 and 4 March 2025 while satellites moved out of the beam (data: doi 10.5281/zenodo.16411687, CC BY 4.0). It fell as these curves do, within
# 0.2 dB, down to the limit of the receiver at 21, 29, 19 and 24 degrees. The power is the least that the interface documents guarantee at 5 degrees of elevation on the
# Earth: -158.5 dBW for L1, -157.9 for one of the two parts of L5, and for one of the two parts of E1 and E5a half of -157.25 and -155.25.
SIGNALS = {"L1": ("GPS", 1575.42e6, 14.12, 0.2091, 25.9), "L5": ("GPS", 1176.45e6, 12.44, 0.0540, 24.0),
           "E1": ("Galileo", 1575.42e6, 11.62, 0.1596, 25.2), "E5a": ("Galileo", 1176.45e6, 13.22, 0.1224, 24.6)}


def navigation_satellites(systems=("GPS", "Galileo")) -> Constellation:
    """The satellites of ``"GPS"`` (32, as they flew in March 2025) and ``"Galileo"`` (the 24 places of its reference constellation).

    Use them for how many satellites there are and how often, in any year. For a given day take the two-line elements of that day,
    ``Constellation.from_tle(text)``: GPS satellites are moved or replaced from time to time, and Galileo's stand up to 2 degrees off their places."""
    systems = [systems] if isinstance(systems, str) else list(systems)
    q = json.loads((Path(__file__).parent / "data" / "navigation_orbits.json").read_text(encoding="utf-8"))
    rows = [r for r in q["satellites"] if r[0].split()[0] in systems]
    if not rows or set(systems) - {"GPS", "Galileo"}:
        raise ValueError(f"unknown system in {systems}; known are GPS and Galileo")
    return Constellation(*np.array([r[1:] for r in rows], float).T, _utc(q["epoch"]), [r[0] for r in rows])


def _sends(name: str) -> tuple:
    """Signals of a satellite, from its name in ours or in a two-line element set."""
    name = name.upper()
    if "GAL" in name or "GSAT" in name:
        return ("E1", "E5a")
    if "GPS" in name or "NAVSTAR" in name:
        return ("L1", "L5") if "IIF" in name or "III" in name else ("L1",)
    return ()


def navigation(lat: float, lon: float, times, gain_dbi=15.0, noise_k: float = 290.0, loss_db=0.0, limit: float = 24.0, signals=("L1", "L5", "E1", "E5a"),
               satellites: Constellation | None = None, height: float = 0.0, skyline=None, lowest: float = 50e3) -> dict:
    """GPS and Galileo at a place on the Moon, whose antenna looks at the Earth.

    The satellites shine on the Earth, and what passes its edge goes on into space. So one hears only those that stand behind the Earth, a few degrees beside
    it. ``gain_dbi`` of the antenna, ``noise_k`` of the receiver, ``loss_db`` in cables and in the receiver (gain and loss: one number, or one for each of the
    ``signals``), ``limit`` in dB-Hz below which the receiver loses a satellite. ``satellites``: :func:`navigation_satellites` by default. ``skyline`` as in
    :func:`sky`. Signals that pass the Earth less than ``lowest`` m above the ground are left out; below 1000 km its ionosphere still delays them
    by up to some hundred metres.

    Returns arrays over the times (one time is allowed too): ``satellites``, the number above the limit in at least one signal; ``cn0`` in dB-Hz,
    ``(signals, satellites, times)``, NaN where nothing arrives; ``dilution_along`` and ``dilution_across``, the error of the place in the direction of the
    Earth and across it (rms) for each metre of error of the measured distances, infinite with fewer than four satellites. Then ``share``, the part of the times with at least
    1, 2, ... 8 satellites, and ``names``.

    Side lobes are left out, and the power is the least that is guaranteed: most satellites send more. NASA's receiver LuGRE (15.35 dBi, 14.9 at L5 and E5a)
    still heard L1 and E1 weaker than this function says for 290 K without losses, by 4 to 5 dB on most of its days in March 2025, and E5a by 3 dB, but L5 as
    strong; its team also reports lower levels than planned. With these losses the function expects 1.8 satellites on its last three days, which had no part
    in the fit of the beams, and four or more in 4 % of the time. It followed 1.7, and four or more in 4 %. Only a receiver that finds L5 by itself hears all
    that is counted here: LuGRE looked for L1 first."""
    d, single = _days(times)
    fleet = navigation_satellites() if satellites is None else satellites
    earth = _place("earth", d)
    rock = _local("moon", lat, lon)[2] * (MOON.radius + height)
    here = _place("moon", d) - earth + np.einsum("tji,j->ti", _axes("moon", d), rock)                 # from the middle of the Earth
    since = d - (julian_date(fleet.epoch) - 2451545.0 + 69.184 / 86400) - 1.3 / 86400                  # sent 1.3 s earlier
    there = np.einsum("tji,stj->sti", _equinox(d), fleet.eci(since * 86400).reshape(fleet.n_sat, len(d), 3))
    way = here - there
    r, high = np.linalg.norm(way, axis=-1), np.linalg.norm(there, axis=-1)
    off = _angle(way, -there)
    free = (off > 90) | (high * np.sin(np.radians(off)) > EARTH_RADIUS + lowest)
    up = np.einsum("ij,tjk,stk->sti", _local("moon", lat, lon), _axes("moon", d), -way)
    dip = math.degrees(math.acos(MOON.radius / (MOON.radius + max(height, 0.0)))) if skyline is None else 0.0
    free &= np.degrees(np.arcsin(up[..., 2] / r)) > _rim(skyline, np.degrees(np.arctan2(up[..., 0], up[..., 1])) % 360) - dip
    gain, loss = np.broadcast_to(gain_dbi, len(signals)), np.broadcast_to(loss_db, len(signals))
    cn0 = np.full((len(signals), fleet.n_sat, len(d)), np.nan)
    for k, s in enumerate(signals):
        _, fc, peak, bend, power = SIGNALS[s]
        sends = np.array([s in _sends(n) for n in fleet.names])
        edge = np.degrees(np.arcsin(EARTH_RADIUS * math.cos(math.radians(5)) / high))                    # where the guaranteed power holds
        level = power - bend * ((off - peak) ** 2 - (edge - peak) ** 2) - 20 * np.log10(4 * np.pi * r * fc / C) + gain[k] - loss[k] - 10 * math.log10(noise_k) - _BOLTZMANN_DB
        cn0[k] = np.where(free & sends[:, None] & (off < 40), level, np.nan)
    used = np.nanmax(np.where(np.isnan(cn0), -np.inf, cn0), 0) >= limit
    n = used.sum(0)
    along, across = np.full(len(d), np.inf), np.full(len(d), np.inf)
    line = here / np.linalg.norm(here, axis=-1)[:, None]
    for t in np.flatnonzero(n >= 4):
        a = np.c_[way[used[:, t], t] / r[used[:, t], t, None], np.ones(n[t])]
        try:
            q = np.linalg.inv(a.T @ a)[:3, :3]
        except np.linalg.LinAlgError:                                                                  # all in one line
            continue
        along[t] = math.sqrt(line[t] @ q @ line[t])
        across[t] = math.sqrt(max(np.trace(q) - along[t] ** 2, 0.0) / 2)
    out = dict(satellites=n, cn0=cn0, dilution_along=along, dilution_across=across)
    if single:
        out = {k: v[..., 0] for k, v in out.items()}
    return dict(out, share=np.array([np.mean(n >= k) for k in range(1, 9)]), names=list(fleet.names))


def dish_gain(diameter: float, fc: float, efficiency: float = 0.6) -> float:
    """Gain in dBi of a dish of ``diameter`` m."""
    return 10 * math.log10(efficiency * (math.pi * diameter * fc / C) ** 2)


def noise_free_delay(delay_1, fc_1, delay_2, fc_2):
    """The delay of a link without the plasma on its way, from delays (s) measured at two frequencies.
    A plasma delays a signal in proportion to 1 / f^2, and two frequencies are enough to take that out."""
    a, b = float(fc_1) ** 2, float(fc_2) ** 2
    return (a * np.asarray(delay_1) - b * np.asarray(delay_2)) / (a - b)


def _name(body) -> str:
    return str(getattr(body, "name", body)).lower()


def _band(fc) -> str:
    return "S" if fc < 4e9 else "X" if fc < 20e9 else "K" if fc < 30e9 else "Ka"


def allowed(fc: float, body="mars", way: str = "to the earth", shielded: bool = False) -> bool:
    """Whether the frequency ``fc`` in Hz lies in a band for space research of that ``way`` (the keys of :data:`BANDS`): the Moon has other bands
    than Mars and the planets. ``shielded``: for a radio in the shielded zone of the Moon, more than 23.2 degrees behind its edge
    (:func:`propagon.planets.beyond_edge`), or one that shines into it. Recommendation ITU-R RA.479-5 keeps everything below 2 GHz free there for radio astronomy."""
    rows = BANDS["moon" if _name(body) == "moon" else "mars"]
    if way not in rows:
        raise ValueError(f"unknown way {way!r}; one of {', '.join(rows)}")
    return any(a <= fc / 1e6 <= b for a, b in rows[way]) and not (shielded and fc < 2e9)


def weather_loss_db(fc, share: float = 0.9, site=None) -> float:
    """Loss in dB straight up through clouds, rain and vapour, on top of an average day, that a ground station does not see passed in the ``share`` of the time
    (0.5 to 0.99). ``site``: a name of ``STATIONS``; any other place gets the mean of NASA's three.

    NASA measured it for 9 to more than 20 years at Goldstone, Madrid and Canberra (31.4 GHz). For the other stations it is computed from the ITU's world maps of vapour,
    clouds and rain. At NASA's three the same calculation comes within 0.07 dB in 90 % of the time, within 0.2 dB in 95 % and within a factor of 1.6 in 99 %.
    NASA's handbook also gives 26 GHz for its three, and the ratio to 32 GHz found there serves for the others. At 8.4 GHz the loss is 0.07 of that at 32 GHz, as that of clouds."""
    if not 0.5 <= share <= 0.99:
        raise ValueError("the share of the time must lie between 0.5 and 0.99")
    if share == 0.5:
        return 0.0
    name, nasa, low = str(site).lower(), np.array([_WEATHER[q] for q in _NASA]), np.array([_WEATHER_26[q] for q in _NASA])
    rows = np.array(_WEATHER.get(name, nasa.mean(0)))
    at_26, at_32 = (float(np.interp(-math.log10(1 - share), [-math.log10(0.5), 1.0, -math.log10(0.05), 2.0], [0.0, *q]))
                    for q in (_WEATHER_26.get(name, rows * low.sum(0) / nasa.sum(0)), rows))
    f = fc / 1e9
    if not 8.42 <= f <= 32:
        return at_32 * (f / 32) ** 2
    return math.exp(np.interp(math.log(f), np.log([8.42, 26, 32]), np.log([at_32 * (8.42 / 32) ** 2, at_26, at_32])))


def _clear_air_db(fc, elevation, site=None):
    """Loss through the air of the Earth on an average day; none for an elevation of nan (an antenna in space). Without a ``site``: at sea level with 7.5 g/m3 of
    vapour. With one: at its height, with the vapour at its ground, times 1.05 for thin clouds. That gives the median loss of the DSN handbook (module 105 rev. E) for NASA's
    three stations within 0.011 dB straight up at 8.4 and 32 GHz. At 26 GHz, which was not measured but derived from 31.4 GHz, ours is 0.03 to 0.06 dB higher."""
    from .absorption import slant_path_loss_db
    e = np.asarray(elevation, float)
    at, up = np.isnan(e), np.where(np.isnan(e), 90.0, e)
    if site is None:
        return np.where(at, 0.0, slant_path_loss_db(fc / 1e9, up))
    names = _NASA if isinstance(site, str) and site.lower() == "any" else (site,)
    each = []
    for q in names:
        h = (STATIONS[q.lower()] if isinstance(q, str) else q)[2] / 1e3
        at_sea = _VAPOUR[q.lower()] * math.exp(h / 2) if isinstance(q, str) else 7.5         # the gas model counts vapour from sea level up, halved every 1.4 km
        each.append(1.05 * slant_path_loss_db(fc / 1e9, up, at_sea, h))
    return np.where(at, 0.0, np.mean(each, 0))


def _sky_of(site, times, body, shape, elevation, lowest):
    """Elevation in degrees of ``body`` at a station (``None``: the fixed one; ``"any"``: the best of NASA's three), and whether it is high enough."""
    if site is None:
        return np.broadcast_to(np.asarray(math.nan if elevation is None else elevation, float), shape), np.ones(shape, bool)
    names = _NASA if isinstance(site, str) and site.lower() == "any" else (site,)
    e = np.max([np.broadcast_to(station_sky(q, times, body)["elevation"], shape) for q in names], axis=0)
    return np.maximum(e, lowest), e >= lowest


@dataclasses.dataclass
class Link:
    """A link from a spacecraft or a rover near ``body`` to a ground station on the Earth. For a spacecraft on its way, with no warm world behind it, give any other
    name and a :class:`View` of your own to :meth:`budget`.

    ``power_w`` and ``tx_gain_dbi``: of the far end; ``fc``: by default 8.42 GHz, or 8.475 GHz from the Moon (:data:`BANDS`); ``station``: ``"34 m"`` or
    ``"70 m"`` antenna of the Deep Space Network, or ``(gain in dBi, noise temperature in K, diameter in m)``, where the noise is that of antenna and
    receiver without air. Signals above -85 dBm, as from near the Moon, need a noisier mode of the 34 m stations, which is counted (at 26 GHz 156 K in place of 33). ``losses_db``: circuits, pointing and receiver. ``elevation``: at the station, for air and noise, or ``None`` for a receiver in
    space; ``rain_db``: rain and clouds there.
    ``bits_db``: Eb/N0 that the code needs, or a name in :data:`CODES`; ``margin_db``: kept in reserve;
    ``bandwidth``: Hz that the signal may take; by default the whole band (:data:`BANDS`), but 10 MHz from the Moon at 8.45 to 8.5 GHz, which is all that one mission
    gets there. A strong signal needs more energy for each bit to fit in: the rate stays as far from Shannon's limit as ``bits_db`` and ``margin_db`` say, and below
    6 bit/s for each Hz. ``math.inf``, and a frequency outside these bands: no limit.
    ``max_rate``: bit/s that the radio can send at most. With a name for the code, the rate also stays below what NASA's decoders take: 1 Mbit/s at the rate 1/6 and
    1.6 Mbit/s with the other turbo codes (DSN handbook 810-005, module 208 Rev. C). ``burst_sfu``: a radio burst of the Sun;
    ``activity``: F10.7, 69 without spots (:func:`~propagon.spaceweather.solar_flux`).

    Near the Sun the link fades, and a further reserve holds the lost blocks of the code below ``outage`` (:func:`~propagon.spaceweather.fade_margin`). ``block_bits``: data bits in one
    block, 8920 in the turbo codes of Mars orbiters; 0 if every fade lasts longer than a block. One deep fade inside a block is enough to lose it. ``interleaver``: how the bits are sent.
    ``None``: in the order of the code, as all Mars orbiters so far do. ``"block"``: mixed within each block, which the standard offers since April 2026 (CCSDS 131.0-B-6). A number: mixed over so
    many seconds; no radio standard has that. ``ideal_receiver``: it follows the strength of the signal inside a block, while the usual one only knows the mean of the block.
    The reserve was computed for the turbo code of rate 1/6 and serves for all codes.

    That is the rate which the level allows a receiver that never loses the phase of the carrier. Closer than about 2.3 degrees at 8.4 GHz and 1.1 degrees at 32 GHz real
    receivers did lose it. In five conjunctions of the spacecraft NEAR, Cassini and Dawn from 1997 to 2014 at 8.4 GHz no more than 7 % of the frames were lost beyond 2.6 degrees, 0 to 24 %
    between 2.3 and 2.5 degrees, and within 1.35 degrees mostly half of them or more (JPL's research poster R21271p). NEAR lost them although the level was 6 to 19 dB higher than needed
    (IPN Progress Report 42-147C). ``proven`` in the result of :meth:`budget` tells the two cases apart. Space agencies send no commands to Mars on such days.

    ``site``: one of :data:`STATIONS`, ``(latitude, longitude, height)`` or ``"any"`` of NASA's three. Then the elevation follows the turning of the Earth, the
    air is that over the station, and the link rests while the body stands lower than ``min_elevation``. ``weather``: the share of the time for which the link must
    hold (0.5 to 0.99), with the clouds and the rain of the station (:func:`weather_loss_db`). ``place``: latitude and longitude on the Moon of the far end: at the poles the
    station hears much less of the warm Moon than in the middle of the near side, which is the default."""

    body: object = "mars"
    fc: float | None = None
    power_w: float = 100.0
    tx_gain_dbi: float = 46.7
    station: object = "34 m"
    losses_db: float = 2.0
    elevation: float | None = 30.0
    rain_db: float = 0.0
    bits_db: object = 0.0
    margin_db: float = 3.0
    bandwidth: float | None = None
    max_rate: float = math.inf
    burst_sfu: float = 0.0
    activity: float = 69.0
    outage: float = 0.01
    block_bits: float = 8920.0
    interleaver: object = None
    ideal_receiver: bool = False
    place: tuple | None = None
    site: object = None
    weather: float | None = None
    min_elevation: float = 10.0

    def __post_init__(self):
        if self.fc is None:
            self.fc = 8.475e9 if _name(self.body) == "moon" else 8.42e9

    def antenna(self, elevation=None):
        """Gain in dBi, noise temperature in K under clear air at ``elevation`` (default: that of the link), and diameter in m of the receiving antenna."""
        if isinstance(self.station, str):
            d, band = _DISHES[self.station], _band(self.fc)
            if band not in d:
                raise ValueError(f"the {self.station} antenna has no receiver near {self.fc / 1e9:.0f} GHz")
            gain, noise, size = d[band][0] + 20 * math.log10(self.fc / 1e9 / _CENTRE[band][0]), d[band][1], d["diameter"]
        else:
            gain, noise, size = (float(v) for v in self.station)
        through = 10 ** (-_clear_air_db(self.fc, self.elevation if elevation is None else elevation, self.site) / 10)
        noise = noise + 275 * (1 - through) + 2.725 * through
        return gain, float(noise) if np.ndim(noise) == 0 else noise, size

    def budget(self, times, seen: View | None = None) -> dict:
        """The link at the ``times``: ``free_space_db``, ``air_db``, ``noise_k`` and its parts ``sun_noise_k`` and ``body_noise_k`` (the warm ground
        of the Moon or the planet in the beam), ``pr_n0_db`` (dB-Hz), ``scintillation`` (index m near the Sun), ``fade_margin_db`` that holds the lost blocks
        below ``outage``, ``elevation`` at the station, ``data_rate`` in bit/s, 0 while the body is too low or behind the Sun, and ``proven``: false when the index is
        0.27 or more, where the receivers of real missions lost many frames, and the rate is an upper limit."""
        from . import spaceweather as sw
        v = seen if seen is not None else view(self.body, times)
        r, angle = np.asarray(v.distance), np.asarray(v.sun_angle)
        up_at, high = _sky_of(self.site, times, self.body, np.shape(r), self.elevation, self.min_elevation)
        gain, noise, size = self.antenna(up_at)
        extra = self.rain_db + (0.0 if self.weather is None else weather_loss_db(self.fc, self.weather, self.site) / np.sin(np.radians(up_at)))
        air = _clear_air_db(self.fc, up_at, self.site) + extra
        noise, through = noise + 275 * (1 - 10 ** (-extra / 10)), 10 ** (-air / 10)
        flux = sw.solar_flux(self.fc, np.asarray(v.receiver_to_sun), self.activity) + self.burst_sfu
        sun = through * np.vectorize(lambda s, q: sw.sun_noise(self.fc, gain, q, flux=s, diameter=size))(flux, angle)
        warm = through * _body_noise(self.body, self.fc, gain, size, times, r, np.asarray(v.far_to_sun), self.place)
        pr = 10 * math.log10(self.power_w) + self.tx_gain_dbi - self.losses_db + gain - air
        if self.station == "34 m":                                                       # a strong signal needs the noisier mode of the receiver
            strong = pr + 30 - 20 * np.log10(4 * math.pi * r * self.fc / C) > _STRONG
            noise = noise + np.where(strong, _STRONG_K.get(_band(self.fc), 0.0), 0.0)
        total = noise + sun + warm
        return _finish(self, v, pr, total, high, air_db=air, sun_noise_k=sun, body_noise_k=warm, elevation=up_at)


def _body_noise(body, fc, gain, size, times, r, to_sun, place=None):
    """Noise in K, before the air, of the Moon or a planet in the beam of an antenna that points at it."""
    from . import spaceweather as sw
    from .planets import DISCS, disc_temperature
    name = _name(body)
    if name == "moon":
        hour = np.reshape(local_time("moon", 0.0, times), np.shape(r)) if np.size(r) == np.size(times) or np.ndim(r) == 0 else 12.0
        return sw.moon_noise(fc, gain, hour, place, r, size)
    if name not in DISCS:
        return np.zeros(np.shape(r))
    kelvin = disc_temperature(name, fc, to_sun)
    return np.vectorize(lambda q, t: sw.disc_noise(fc, gain, 0.0, t, math.degrees(math.asin(DISCS[name]["radius"] / q)), size))(r, kelvin)


def _finish(link, v, power, noise, high, **parts) -> dict:
    """From the received power without the way (dBW) to the data rate, for both directions."""
    from . import spaceweather as sw
    r, angle = np.asarray(v.distance), np.asarray(v.sun_angle)
    free = 20 * np.log10(4 * math.pi * r * link.fc / C)
    level = power - free
    pr = level - _BOLTZMANN_DB - 10 * np.log10(noise)
    m = np.where(v.behind_sun, sw.scintillation(link.fc, angle), 0.0)
    need = CODES[link.bits_db] if isinstance(link.bits_db, str) else link.bits_db
    rate, fade = _faded_rate(10 ** ((pr - need - link.margin_db) / 10), m, sw.spectral_broadening(link.fc, np.maximum(angle, 0.01)), link)
    wide = _width(link)
    if wide < math.inf:                                                                  # Shannon's law, with the distance to it that the code has at low rates
        rate = np.minimum(wide / math.log(2) * np.log1p(math.log(2) * rate / wide), _DENSEST * wide)
    hidden = v.behind_sun & (angle < np.degrees(np.arcsin(sw.SUN_RADIUS / np.asarray(v.receiver_to_sun))))     # nothing passes through the Sun itself
    named = isinstance(link, Link) and isinstance(link.bits_db, str) and isinstance(link.station, str)
    most = min(link.max_rate, _DECODERS.get(link.bits_db, math.inf)) if named else link.max_rate
    rate = np.where(high & ~hidden, np.minimum(rate, most), 0.0)
    out = dict(distance=r, light_time=r / C, sun_angle=angle, free_space_db=free, received_dbm=level + 30, noise_k=noise, pr_n0_db=pr, scintillation=m,
               fade_margin_db=fade, data_rate=rate, proven=m < _PROVEN, **parts)
    out = {k: np.broadcast_to(q, np.shape(r)) for k, q in out.items()}
    return {k: (q.item() if np.ndim(q) == 0 else np.array(q)) for k, q in out.items()}


def _width(link) -> float:
    """Hz that a :class:`Link` or an :class:`Uplink` may take."""
    if link.bandwidth is not None:
        return float(link.bandwidth)
    rows = BANDS["moon" if _name(link.body) == "moon" else "mars"]["from the earth" if isinstance(link, Uplink) else "to the earth"]
    return min((1e6 * _CHANNEL.get(q, q[1] - q[0]) for q in rows if q[0] <= link.fc / 1e6 <= q[1]), default=math.inf)


#: Index of the fading up to which the frames of real spacecraft came through: 2.3 degrees from the Sun at 8.4 GHz, 1.1 degrees at 32 GHz.
_PROVEN = 0.27


def _faded_rate(steady, m, width, link):
    """Rate in bit/s and reserve for fading in dB, from the rate without fading, the index ``m`` and the ``width`` of the spectrum in Hz. The lower the rate, the longer
    lasts a block of the code, and that changes the reserve: the highest rate that keeps its own reserve is found by halving."""
    from . import spaceweather as sw
    mix, ideal = getattr(link, "interleaver", None), getattr(link, "ideal_receiver", False)
    if isinstance(mix, str) and mix != "block":
        raise ValueError('interleaver must be None, "block" or a number of seconds')
    slow = np.vectorize(lambda q: sw.fade_margin(q, 0.01 if link.block_bits or mix else link.outage), otypes=[float])(m)
    if not link.block_bits and not mix:
        return steady * 10 ** (-slow / 10), slow
    low, high = -10 * slow - 1, np.zeros(np.shape(slow))                             # dB against the rate without fading
    for _ in range(45):
        mid = (low + high) / 2
        block = link.block_bits / np.maximum(steady * 10 ** (mid / 10), 1e-30)       # seconds
        need = slow * sw._in_block(m, width * block, link.outage, False, ideal)
        if mix:
            need = np.minimum(need, slow * sw._in_block(m, width * (block if mix == "block" else mix), link.outage, True, ideal))
        low, high = np.where(-need >= mid, mid, low), np.where(-need >= mid, high, mid)
    low = np.where(low > -1e-9, 0.0, low)                                            # no fading, no reserve
    return steady * 10 ** (low / 10), -low


@dataclasses.dataclass
class Uplink:
    """The other direction: commands, files and voice from a ground station on the Earth to a spacecraft or a rover near ``body``.

    ``station``: ``"34 m"`` or ``"70 m"`` antenna of the Deep Space Network with its usual transmitter of 20 kW (250 W at 23 GHz, 300 W at 34 GHz), or the EIRP in dBm.
    ``rx_gain_dbi`` and ``noise_k``: of the receiver at the far end (a spacecraft: 500 K). ``fc``: by default 7.17 GHz, or 7.21 GHz to the Moon.
    ``losses_db``: circuits and pointing. ``bits_db``: 9.6 dB for one wrong bit in 100,000 without a code; near-Earth and Mars radios take 7.8 bit/s to
    4 kbit/s. The rest as in :class:`Link`, but without a code (``block_bits`` 0) every bit has to survive the fades on its own.
    The receiver looks back at the Earth, and near a conjunction the Sun stands behind it."""

    body: object = "mars"
    fc: float | None = None
    station: object = "34 m"
    rx_gain_dbi: float = 45.0
    noise_k: float = 500.0
    losses_db: float = 2.0
    elevation: float = 30.0
    rain_db: float = 0.0
    bits_db: object = 9.6
    margin_db: float = 3.0
    bandwidth: float | None = None
    max_rate: float = math.inf
    burst_sfu: float = 0.0
    activity: float = 69.0
    outage: float = 0.01
    block_bits: float = 0.0
    site: object = None
    weather: float | None = None
    min_elevation: float = 10.0

    def __post_init__(self):
        if self.fc is None:
            self.fc = 7.21e9 if _name(self.body) == "moon" else 7.17e9

    def eirp_dbm(self) -> float:
        """What the station sends, in dBm."""
        if not isinstance(self.station, str):
            return float(self.station)
        d, band = _DISHES[self.station], _band(self.fc)
        if band not in d:
            raise ValueError(f"the {self.station} antenna has no transmitter near {self.fc / 1e9:.0f} GHz")
        return d[band][2] + 20 * math.log10(self.fc / 1e9 / _CENTRE[band][1])

    def budget(self, times, seen: View | None = None) -> dict:
        """The link at the ``times``, with the same names as :meth:`Link.budget`; ``received_dbm`` is what the far antenna receives."""
        from . import spaceweather as sw
        from .planets import disc_temperature
        v = seen if seen is not None else view(self.body, times)
        r, far = np.asarray(v.distance), np.asarray(v.far_sun_angle)
        up_at, high = _sky_of(self.site, times, self.body, np.shape(r), self.elevation, self.min_elevation)
        air = _clear_air_db(self.fc, up_at, self.site) + self.rain_db
        if self.weather is not None:
            air = air + weather_loss_db(self.fc, self.weather, self.site) / np.sin(np.radians(up_at))
        away = np.asarray(v.far_to_sun)
        flux = sw.solar_flux(self.fc, away, self.activity) + self.burst_sfu
        sun = np.vectorize(lambda s, q, a: sw.sun_noise(self.fc, self.rx_gain_dbi, q, flux=s, distance=a))(flux, far, away)
        warm = np.vectorize(lambda q: sw.disc_noise(self.fc, self.rx_gain_dbi, 0.0, disc_temperature("earth", self.fc), math.degrees(math.asin(6371e3 / q))))(r)
        return _finish(self, v, self.eirp_dbm() - 30 - self.losses_db + self.rx_gain_dbi - air, self.noise_k + sun + warm, high,
                       air_db=air, sun_noise_k=sun, body_noise_k=warm, elevation=up_at)


def remedies(link: Link, time) -> list:
    """What helps a link at a bad moment: dicts with ``name``, ``data_rate`` in bit/s, ``scintillation``, ``sun_angle``
    in degrees and ``note``. The first is the link as it is.

    * bits mixed within each block, so that a fade no longer hits neighbours in the code. The standard offers this since April 2026 (CCSDS 131.0-B-6); older spacecraft can't do it;
    * bits mixed over ten seconds, so that every block sees many fades. No radio standard has this, but that for laser links from deep space does (CCSDS 142.0-B);
    * lost blocks sent again: a higher rate at which up to half of the blocks are lost. The ``data_rate`` counts what arrives in the end. A repeated block comes at least
      one way there and back later, 40 minutes when Mars stands behind the Sun;
    * a larger antenna, and four antennas of 34 m together;
    * Ka-band (32 GHz, from the Moon 26 GHz) from the same dish with a third of the power, which turbulence near the Sun disturbs less, except when Mars
      passes closer than about 0.8 degrees from the middle of the Sun (2028, 2030, 2038 and 2040);
    * a relay on the orbit of the Earth 60 degrees ahead or behind (a 5 m dish, 100 W, 300 K), so that no part of the
      way passes near the Sun. The rate is that of the weaker of its two hops. No such relay exists today.

    While Mars is behind the Sun itself, for about a day in 2038, only the relay helps.
    The Moon never stands behind the Sun, so the first and the last are left out for it."""
    v, moon = view(link.body, time), _name(link.body) == "moon"

    def row(name, q, seen, note):
        b = q.budget(time, seen)
        return dict(name=name, data_rate=float(b["data_rate"]), scintillation=float(b["scintillation"]), sun_angle=float(b["sun_angle"]), note=note)
    out = [row("as it is", link, v, "")]
    if not moon:
        for name, mix, note in (("bits mixed within each block", "block", "in the standard since April 2026, for new spacecraft"),
                                ("bits mixed over 10 seconds", 10.0, "no radio standard has this")):
            if link.interleaver is None or link.interleaver == "block" != mix:
                out.append(row(name, dataclasses.replace(link, interleaver=mix), v, note + "; the receiver must still follow the phase"))
        name, tries = "lost blocks sent again", [(link.outage, out[0]["data_rate"])]
        tries += [(q, (1 - q) * row("", dataclasses.replace(link, outage=q), v, "")["data_rate"]) for q in (0.03, 0.1, 0.3, 0.5) if q > link.outage]
        lost, rate = max(tries, key=lambda r: r[1])
        out.append({**out[0], "name": name, "data_rate": rate, "note": f"send faster, lose {100 * lost:.0f} % of the blocks and repeat them; the receiver must still follow the phase"})
    if link.fc < 20e9 and isinstance(link.station, str):
        if link.station != "70 m":
            out.append(row("70 m antenna", dataclasses.replace(link, station="70 m"), v, "three exist in the world, and the one at Goldstone, damaged in September 2025, is to return by October 2028"))
        out.append(row("four 34 m antennas", dataclasses.replace(link, station="34 m", losses_db=link.losses_db - 10 * math.log10(4)), v, "their signals are added"))
        high = 26.25e9 if moon else 32e9
        ka = dataclasses.replace(link, fc=high, power_w=link.power_w / 3, tx_gain_dbi=link.tx_gain_dbi + 20 * math.log10(high / link.fc), station="34 m",
                                 bandwidth=link.bandwidth if link.bandwidth == math.inf else None)
        out.append(row("Ka-band", ka, v, "a narrow beam, and rain at the station weakens it" + ("" if moon else "; very close to the Sun it suffers too")))
    if moon:
        return out
    dish = (dish_gain(5.0, link.fc), 300.0, 5.0)
    best = None
    for lead, name in ((60, "relay ahead of the Earth (L4)"), (-60, "relay behind the Earth (L5)")):
        near, far = relay_view(time, lead, link.body)
        up = row(name, dataclasses.replace(link, station=dish, elevation=None, site=None, weather=None, rain_db=0.0), far,
                 "keeps the contact, at the low rate of a small dish; has to be built and launched")
        down = row(name, dataclasses.replace(link, power_w=100.0, tx_gain_dbi=dish[0], site=None), near, "")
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
