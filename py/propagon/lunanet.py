"""LunaNet: satellites and a signal with which everyone on the Moon finds the own place, as with GPS on the Earth.

NASA, ESA and JAXA agreed that the relay satellites of all three will send one navigation signal, and a receiver may mix them::

    from propagon import lunanet
    five = lunanet.satellites("LCRNS")                                       # NASA's five, planned from 2027 on
    here = lunanet.position(-89.45, 221.56, range(0, 108000, 60), five)      # a ridge near the south pole, for 30 hours
    np.median(here["vertical"])                                              # error of the height in m (rms); inf without four satellites

The satellites stay long over the south pole and pass the north quickly. The far north and the equator have no service from the first ones.

Sources: the signal: LunaNet Signal-In-Space Recommended Standard, Augmented Forward Signal, volume A, version 1 (29 January 2025), whose levels and
errors are still marked "to be confirmed". NASA's orbits: its reference constellation 3.1 as printed in arXiv:2510.10059, Table 1. The company that builds them may
still choose others. For ESA and JAXA one orbit each: arXiv:2510.25161, Table II.

Compared with three studies by others (``tools/check_missions.py lunanet``): share of the time with four satellites in view and with good geometry for the whole
Moon and for the south, and the error of the place near the south pole. No receiver on the Moon has used this signal yet: these are calculations against
calculations."""
from __future__ import annotations

import math

import numpy as np

from .orbit import Constellation

__all__ = ["SIGNAL", "satellites", "frozen_orbits", "distance_noise", "position"]

C = 299792458.0

#: The common signal: carrier and width in Hz, least and highest level in dBW that a receiver with 0 dBi gets on the ground from a satellite 5 degrees or more over
#: the horizon, chips per second of the half without data, by which the distance is measured, and the error in m of place and clock of a satellite that is not passed
#: in 95 % of the time.
SIGNAL = {"frequency": 2492.028e6, "bandwidth": 16.5e6, "least_dbw": -160.0, "highest_dbw": -147.0, "chips": 5.115e6, "error_95": 40.0}

_EPOCH = "2027-03-01T00:00:00+00:00"
# semi-major axis in km, eccentricity, inclination, ascending node, argument of the lowest point, mean anomaly in degrees
_LCRNS = ((11315.4, 0.69182, 59.373, 321.019197, 92.494031, 0.0), (11317.9, 0.69182, 59.951732, 320.997768, 92.505016, 180.0),
          (11305.4, 0.69182, 52.733096, 81.14879, 92.062891, 140.049207), (11326.3, 0.69182, 52.513419, 81.138818, 92.068945, 195.992393),
          (11307.9, 0.69182, 56.310396, 204.889626, 85.444071, 164.007607))
# one orbit, then planes and satellites in each
_OTHERS = {"LCNS": ((9748.14, 0.700, 50.638, 91.603, 94.344, 0.0), 2, 2), "LNSS": ((6541.40, 0.600, 62.940, 304.170, 90.013, 0.0), 2, 4)}


def _spread(planes, each, ahead=1):
    """Ascending nodes and mean anomalies in degrees of satellites that follow each other in equal times."""
    p, s = (q.ravel() for q in np.meshgrid(np.arange(planes), np.arange(each), indexing="ij"))
    return 360.0 * p / planes, 360.0 * (s / each + p * ahead / (planes * each))


def _fleet(a, e, i, node, low, mean, names) -> Constellation:
    c = Constellation(a, e, i, np.asarray(node) % 360, low, 0.0, _EPOCH, names, body="moon")
    c.true_anomaly = np.degrees(c._nu_from_mean(np.radians(np.broadcast_to(mean, (c.n_sat,)) % 360))) % 360
    return c


def satellites(services=("LCRNS",)) -> Constellation:
    """The planned navigation satellites of the Moon: ``"LCRNS"`` (NASA, five, 30 hours for one round), ``"LCNS"`` (ESA's Moonlight, four, 24 hours) and ``"LNSS"``
    (JAXA, eight, 13 hours). None of them flies yet at the end of 2026.

    NASA published all five orbits. Of the other two we know one orbit each. Here their satellites are spread evenly over two planes on opposite sides: our
    assumption. Use them for averages over days or weeks: the pull of the Earth, which changes such orbits over months, is not in :class:`~propagon.orbit.Constellation`."""
    services = [services] if isinstance(services, str) else list(services)
    unknown = [s for s in services if s != "LCRNS" and s not in _OTHERS]
    if unknown or not services:
        raise ValueError(f"unknown service in {services}; known are LCRNS, LCNS and LNSS")
    rows, names = [], []
    for s in services:
        if s == "LCRNS":
            rows += _LCRNS
        else:
            (a, e, i, node, low, _), planes, each = _OTHERS[s]
            rows += [(a, e, i, node + n, low, m) for n, m in zip(*_spread(planes, each))]
        names += [f"{s} {k + 1}" for k in range(len(rows) - len(names))]
    a, e, i, node, low, mean = np.array(rows).T
    return _fleet(a * 1e3, e, i, node, low, mean, names)


def frozen_orbits(planes: int, each: int, semi_major_axis: float = 9751e3, inclination: float = 55.0, ahead: int = 1, north: bool = False) -> Constellation:
    """A navigation system of your own: ``planes`` times ``each`` satellites on orbits that the pull of the Earth leaves in shape for years (Ely 2005).

    For that, the eccentricity must follow from the ``inclination`` in degrees: e^2 = 1 - 5/3 cos^2 i. At 39.23 degrees the orbit is a circle; steeper ones are
    longer, with their highest point over the south, or over the ``north``. ``semi_major_axis`` in m; 9751 km gives 24 hours. The satellites of a plane follow each
    other in equal times, and those of the next plane are ``ahead`` / (all satellites) of a round further. The inclination is counted from the equator of the
    Moon. Strictly it belongs to the plane of the orbit of the Earth, which is tilted by 6.7 degrees against it.

    Equal times matter. Satellites spread in equal angles crowd together over the pole, or leave it together: with six of them on two planes, 10,000 km and
    55 degrees, the south has four in view for 81 % of the time, and with equal times always."""
    e = 1 - 5 / 3 * math.cos(math.radians(inclination)) ** 2
    if e < -1e-9:
        raise ValueError("orbits that keep their shape are tilted by 39.23 to 140.77 degrees")
    e = math.sqrt(max(e, 0.0))
    if semi_major_axis * (1 - e) < 1837.4e3:
        raise ValueError(f"the lowest point of this orbit lies {semi_major_axis * (1 - e) / 1e3 - 1737.4:.0f} km over the ground; it needs 100 km")
    node, mean = _spread(planes, each, ahead)
    return _fleet(semi_major_axis, e, inclination, node, 270.0 if north else 90.0, mean, [f"P{int(n * planes / 360 + 0.5)}S{k % each}" for k, n in enumerate(node)])


def distance_noise(cn0_db, chips: float = 5.115e6, loop: float = 1.0, seconds: float = 0.02):
    """Error in m (rms) of one measured distance by the noise of the receiver: a delay loop of ``loop`` Hz that compares a chip early and late after adding up for
    ``seconds``, at ``cn0_db`` in dB-Hz of that part of the signal (Kaplan and Hegarty)."""
    q = 10 ** (np.asarray(cn0_db, float) / 10)
    return C / chips * np.sqrt(loop / (2 * q) * (1 + 2 / (seconds * q)))


def position(lat, lon, times=0.0, satellites: Constellation | None = None, *, signal_error: float = 4.5, station: bool = False, map_error: float | None = None,
             beacons=(), min_elevation: float = 5.0, skyline=None, height=0.0, receive_dbi: float = 0.0, noise_k: float = 290.0) -> dict:
    """How well a receiver on the Moon knows its place and the time, from the satellites in view alone, at each moment.

    ``satellites``: :func:`satellites`, :func:`frozen_orbits` or a sum of both; NASA's five by default. ``times``: seconds after their epoch, or dates.
    ``signal_error``: error in m (rms) of a distance because place and clock of the satellite are not known better: 4.5 m is what NASA demands of its relays (13.43 m at
    three sigma); the common standard allows 40 m in 95 % of the time, about 20 m rms. ``station``: a receiver at a known place nearby, up to some hundred km, measures the
    same satellites and sends what it finds. That removes both errors of the satellites, and leaves the noise of two receivers. ``map_error``: error in m of the
    height when it is taken from a map of the ground; three satellites are enough then. ``beacons``: transmitters of the same signal on the ground,
    rows of (latitude, longitude, height in m).
    ``min_elevation`` in degrees and ``skyline`` as in :func:`propagon.deepspace.sky`. ``receive_dbi`` and ``noise_k``: gain and noise of the receiver, at the least level
    that the standard guarantees.

    Returns ``satellites`` in view (with the beacons), ``horizontal`` and ``vertical`` error in m and ``time`` in ns, all rms and infinite without enough satellites, and
    ``distance_error`` in m, the rms error of one distance. The shape is that of the places, then of the times. An error of the kind that stays for hours, as that of
    an orbit does, moves the place for hours too: it does not average out. A rover that also counts its wheels does better between two fixes."""
    fleet = _default() if satellites is None else satellites
    level = SIGNAL["least_dbw"] + receive_dbi - 10 * math.log10(1.380649e-23 * noise_k) - 3.0103                                    # the half without data
    noise = float(distance_noise(level))
    error = noise * math.sqrt(2) if station else math.hypot(signal_error, noise)
    d = fleet.dilution(lat, lon, times, min_elevation, height, skyline, beacons, None if map_error is None else map_error / error)
    return dict(satellites=d["satellites"], horizontal=d["horizontal"] * error, vertical=d["vertical"] * error, time=d["time"] * error / C * 1e9, distance_error=error)


def _default() -> Constellation:
    return satellites()
