"""Laser links from Mars, the Moon and spacecraft to telescopes on the Earth.

::

    from propagon import laser

    link = laser.LaserLink("mars", power_w=4, aperture=0.22, telescope="hale")     # the terminal that NASA flies on Psyche
    b = link.budget("2027-02-19T08:00")
    b["data_rate"], b["order"], b["photons_per_bit"], b["spot"]
    link.day("2027-02-19")["expected"]                                             # bits in a day, clouds included

An antenna records a wave, a telescope counts photons. The sender puts four to seven bits into the choice of one of 16 to 128 short time slots in which it flashes
(pulse position modulation), and a strong code repairs the flashes of which no photon arrived. What a link carries then follows from two numbers: how many photons
of the flash are counted, and how many others in every slot. :func:`ppm_capacity` is the exact limit for that, and the codes in use stay about 1 dB away from it.

Included: the spread of the beam, the air on a clear day, the blur by turbulence and the field of view that fits it, the light of the sky by day, in twilight
and at night, the light of Mars or the Moon behind the sender, the dark counts and the dead time of the detector, dust over a sender on the ground of Mars, and how
close to the Sun a telescope may look. Clouds stop a laser: a link has to wait or to change to another place, see ``clear`` in :meth:`LaserLink.day`. Not included: flicker
of the light at small telescopes, sunlight scattered on dusty mirrors, and the search for the beam.

The losses are those that JPL planned in 2016 for its Deep Space Optical Communications project (IPN Progress Report 42-205D), and the detector is the one that was built
(Wollman et al. 2024). With them and no reserve the link comes out 0.5 to 2.1 dB below what NASA reached between 2023 and 2024 with the Hale telescope, from 0.37 to 2.68
times the distance between the Earth and the Sun, and 2.3 dB above what the 1 m telescope got. NASA's team says that the losses planned for the sender were careful:
``send_db=2.0, pointing_db=0.3`` would meet the rates at the Hale telescope, which is a fit and not a measurement. ``tools/check_missions.py laser`` does the comparison.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
from datetime import timedelta
from pathlib import Path

import numpy as np

from . import deepspace as ds
from .orbit import _utc

__all__ = ["TELESCOPES", "LaserLink", "ppm_capacity", "photons_needed", "sky_light", "world_light", "field_of_view", "point_ahead"]

_PLANCK = 6.62607015e-34

# latitude, longitude and height of the place, diameter of the main mirror and of what stands in front of it (m)
TELESCOPES = {
    "hale": (33.3563, -116.8650, 1712.0, 5.08, 1.83),              # Palomar, California: receiver of NASA's links with Psyche
    "octl": (34.3820, -117.6818, 2286.0, 1.0, 0.2),                # Table Mountain, California
    "aristarchos": (37.9858, 22.1983, 2340.0, 2.28, 0.7),          # Helmos, Greece: receiver of ESA's links with Psyche in 2025
}


def ppm_capacity(order: int, signal: float, noise: float) -> float:
    """Most bits that one symbol of pulse position modulation can carry: ``signal`` photons counted on average in the flash, ``noise`` other photons in each of the
    ``order`` slots, all at random times (a Poisson channel), and a receiver that uses the counts of all slots."""
    m, ks, kb = int(order), float(signal), float(noise)
    if ks <= 0:
        return 0.0
    if kb < 1e-9:
        return math.log2(m) * -math.expm1(-ks)

    def poisson(mean):
        k = np.arange(int(mean + 12 * math.sqrt(mean) + 14))
        return np.exp(k * math.log(mean) - mean - np.array([math.lgamma(q + 1) for q in k]))
    # log2(order) minus the mean of log2(1 + x), with x the sum of (1 + ks/kb)^(count in an empty slot - count in the flash) over the empty slots. The mean of
    # a logarithm is an integral over exp(-t x), and that splits into a product over the slots, which are independent. Here t = exp(u).
    pulse, empty, r, step = poisson(ks + kb), poisson(kb), math.log1p(ks / kb), 0.04
    u, s = np.arange(-45.0, 4.0, step), np.arange(-45.0 - r * len(pulse), 4.0 + step, step)
    q = -np.expm1(-np.exp(np.minimum(s[:, None] + r * np.arange(len(empty)), 50.0))) @ empty
    rest = -np.expm1((m - 1) * np.log1p(-np.minimum(q, 1 - 1e-16)))
    inner = np.interp(u[None, :] - r * np.arange(len(pulse))[:, None], s, rest)
    return math.log2(m) - float(pulse @ (inner @ np.exp(-np.exp(u)))) * step / math.log(2)


@functools.lru_cache(maxsize=1)
def _needed():
    d = json.loads((Path(__file__).parent / "data" / "ppm_photons.json").read_text(encoding="utf-8"))
    return np.array(d["noise"]), d["codes"], {int(m): np.array(rows) for m, rows in d["photons_db"].items()}


def photons_needed(order: int, code_rate: float, noise):
    """Photons that have to be counted per flash so that a code of ``code_rate`` (1/3, 1/2 or 2/3) can work with ``noise`` photons in each slot: where
    :func:`ppm_capacity` reaches ``code_rate * log2(order)``. ``order``: a power of 2 from 4 to 256. From a table (``tools/make_ppm_table.py``), good to 0.02 dB."""
    grid, codes, rows = _needed()
    j = int(np.argmin(np.abs(np.array(codes) - code_rate)))
    if order not in rows or abs(codes[j] - code_rate) > 0.01:
        raise ValueError("the order must be 4, 8, ... 256 and the code rate 1/3, 1/2 or 2/3")
    x, y = np.log10(np.maximum(noise, 1e-12)), rows[order][j]
    return 10 ** ((np.interp(x, grid, y) + 5 * np.maximum(x - grid[-1], 0)) / 10)                # in strong noise the need grows with its square root


def _sunlight(wavelength):
    """Light of the Sun at the distance of the Earth in W/m2 per micrometre, between 1000 and 1600 nm: 668 at 1064 nm (JPL's report 42-154L), 270 at 1550 nm."""
    return 270.0 * (1550e-9 / wavelength) ** 2.41


def sky_light(angle, elevation, sun_elevation, wavelength: float = 1550e-9, haze: float = 0.04):
    """Light of the clear sky in W/m2 per steradian and micrometre, ``angle`` degrees from the Sun and at ``elevation``, with the Sun at ``sun_elevation``.

    By day: sunlight scattered once, by haze of the optical depth ``haze`` at that wavelength (0.01 for the clearest days on a mountain, 0.04 usual, 0.08 hazy; it
    changes tenfold from day to day) and by the air itself. Tenfold less for every 2.5 degrees that the Sun stands below the horizon, down to the glow of the night
    sky, 7e-5 near 1550 nm. JPL counts with 19 and 85 at 1550 nm near the Sun (report 42-183A); at 1064 nm the formula stays within a factor of 2 of JPL's
    curves for clear air of 23 km visibility between 5 and 40 degrees from the Sun (42-154L), and at larger angles it is up to 3 times too low."""
    c = np.cos(np.radians(np.asarray(angle, float)))
    path = 1 / np.sin(np.radians(np.maximum(np.asarray(elevation, float), 5.0)))
    g = 0.7                                                                           # Henyey and Greenstein: how strongly haze scatters forward
    dust = haze * (1 - g * g) / (1 + g * g - 2 * g * c) ** 1.5
    air = 0.0088 * (wavelength / 1e-6) ** -4 * 0.8 * 0.75 * (1 + c * c)
    day = _sunlight(wavelength) * path / (4 * math.pi) * (dust + air)
    return day * 10 ** (np.minimum(np.asarray(sun_elevation, float), 0.0) / 2.5) + 7e-5


def world_light(body, sun_distance, phase=0.0, wavelength: float = 1550e-9):
    """Light of the sunlit face of ``"mars"`` or the ``"moon"`` in W/m2 per steradian and micrometre, as a mean over the disc: ``sun_distance`` in m, ``phase`` the angle in degrees
    at that world between the Sun and the Earth. At 1550 nm Mars gives 8.9 at its mean distance (JPL's report 42-183A), and the Moon reflects about a quarter."""
    name = ds._name(body)
    if name not in ("mars", "moon"):
        return np.zeros(np.shape(sun_distance))
    a = np.abs(np.asarray(phase, float))
    share, dimmer = (8.9 * math.pi / _sunlight(1550e-9) * 1.524 ** 2, 0.016 * a) if name == "mars" else (0.25, 0.026 * a + 4e-9 * a ** 4)        # magnitudes
    return _sunlight(wavelength) * (ds.AU / np.asarray(sun_distance)) ** 2 * share / math.pi * 10 ** (-0.4 * dimmer)


def field_of_view(diameter: float, fried: float, elevation=90.0, wavelength: float = 1550e-9):
    """Angle in rad across the part of the sky that a telescope must look at to catch 91 % of the light of a point that turbulence has blurred (JPL's report 42-190A):
    the choice that costs at most 0.4 dB, however bright the sky is. ``fried``: Fried's length in m at 500 nm straight up."""
    r0 = fried * (wavelength / 500e-9) ** 1.2 * np.sin(np.radians(elevation)) ** 0.6
    return 2 * 0.42 * math.sqrt(2 * 2.44) * wavelength * np.sqrt(1 / diameter ** 2 + 1 / r0 ** 2)


def point_ahead(body, times):
    """Angle in rad by which a sender at ``body`` must aim ahead of the Earth that it sees: the light it sees is old, and the beam needs as long to arrive."""
    d, single = ds._days(times)
    dt = 0.05

    def line(q):
        v = ds._place("earth", q) - ds._place(body, q)
        return v, np.linalg.norm(v, axis=-1)
    (a, ra), (b, rb), (_, r) = line(d - dt), line(d + dt), line(d)
    turn = np.linalg.norm(np.cross(a, b), axis=-1) / (ra * rb) / (2 * dt * 86400)
    out = 2 * turn * r / ds.C
    return float(out[0]) if single else out


@dataclasses.dataclass
class LaserLink:
    """A laser link from a spacecraft or a rover near ``body`` to a telescope. For a spacecraft on its way give any other name, a
    :class:`~propagon.deepspace.View` of your own to :meth:`budget`, and its ``elevation``.

    ``power_w``: mean power; ``aperture``: diameter in m of the sending telescope; ``telescope``: a name in :data:`TELESCOPES`, ``(latitude, longitude, height, diameter,
    diameter in front)``, or a diameter in m for a telescope in space, over the air and the light of the sky.

    ``send_db``: optics of the sender, ``pointing_db``: the beam misses the middle, ``receive_db``: mirrors, filter and dead detectors; ``efficiency``: share of the photons
    that the detector counts, ``dark_counts`` per second, ``saturation``: counts per second at which it misses half of them. ``filter_nm``: width of the colour filter;
    ``air``: share of the light that passes the clear air straight up; ``haze``: see :func:`sky_light`; ``fried``: length of the turbulence in m at 500 nm straight up, by
    night and by day (JPL: 0.055 for a desert by day; 0.11 for the median night at Palomar). ``behind``: the world stands behind the sender and shines into the telescope.

    ``place``: latitude and longitude of a sender on the ground of Mars or the Moon, which works while the Earth stands more than 10 degrees high there, and ``dust``: the optical depth of the
    air over it (0.3 to 1 in most of the year on Mars, more than 10 at the rover Opportunity in the storm of 2018), taken as in red light, where rovers measure it.

    ``orders``, ``slots_ns`` (length of a slot) and three code rates are the formats that the link may choose from, those of NASA's project; the slowest one may repeat each symbol up to
    32 times. ``guard``: empty slots after a symbol, as a share of it. ``gap_db``: how far the code stays from the limit; ``margin_db``: kept in reserve.

    ``elevation``: fixed elevation at the telescope, then ``dark`` tells night from day; by default it follows the turning of the Earth, and the link rests while
    the body stands lower than ``min_elevation`` or closer to the Sun than ``min_sun_angle`` degrees (12 in NASA's project)."""

    body: object = "mars"
    power_w: float = 4.0
    aperture: float = 0.22
    telescope: object = "hale"
    wavelength: float = 1550e-9
    send_db: float = 3.0
    pointing_db: float = 1.46
    receive_db: float = 4.3
    efficiency: float = 0.70
    dark_counts: float = 2e4
    saturation: float = 8.5e8
    filter_nm: float = 0.17
    air: float = 0.95
    haze: float = 0.04
    fried: tuple = (0.11, 0.055)
    behind: bool = True
    place: tuple | None = None
    dust: float = 0.0
    orders: tuple = (16, 32, 64, 128)
    slots_ns: tuple = (0.5, 1.0, 2.0, 4.0, 8.0)
    guard: float = 0.25
    gap_db: float = 1.0
    margin_db: float = 3.0
    elevation: float | None = None
    dark: bool = True
    min_elevation: float = 20.0
    min_sun_angle: float = 12.0

    def formats(self) -> list:
        """What the link can choose from, slowest first: ``(bit/s, order, length of a slot in s, code rate, how often each symbol is sent)``."""
        out = []
        for m in self.orders:
            for t in self.slots_ns:
                last = m == max(self.orders) and t == max(self.slots_ns)
                out += [(c * math.log2(m) / ((1 + self.guard) * m * t * 1e-9 * q), m, t * 1e-9, c, q) for c in (1 / 3, 1 / 2, 2 / 3)
                        for q in ((1, 2, 3, 4, 8, 16, 32) if last else (1,))]
        return sorted(out)

    def _telescope(self):
        """Place (none in space), diameter, and diameter of what stands in front."""
        t = TELESCOPES[self.telescope.lower()] if isinstance(self.telescope, str) else self.telescope
        return (None, float(t), 0.0) if np.ndim(t) == 0 else (tuple(t[:3]), float(t[3]), float(t[4]))

    def _where(self, times, seen, shape):
        """Elevation of the sender at the telescope, elevation of the Sun there, and whether the link can work."""
        site, _, _ = self._telescope()
        if site is None or self.elevation is not None:
            up, sun = 90.0 if site is None else self.elevation, -90.0 if self.dark or site is None else 45.0
        elif seen is not None:
            raise ValueError("a View does not tell how high the spacecraft stands over the telescope: give elevation= and dark=")
        else:
            up, sun = ds.station_sky(site, times, self.body)["elevation"], ds.sun_height("earth", site[0], site[1], times)
        up, sun = (np.broadcast_to(np.asarray(q, float), shape) for q in (up, sun))
        return np.maximum(up, 1.0), sun, up >= (self.min_elevation if site is not None and self.elevation is None else -90)

    def budget(self, times, seen=None) -> dict:
        """The link at the ``times``: ``data_rate`` in bit/s under a clear sky, 0 when it cannot work, and the format chosen for it (``order``, ``slot`` in s, ``code_rate``,
        ``repeats``); ``signal`` and ``noise``: photons counted per second, the noise also in parts ``sky_noise``, ``world_noise`` and ``dark_noise``; ``photons_per_bit``;
        ``loss_db``: all losses but the distance; ``field``: width in rad of the part of the sky it looks at; ``spot``: width in m of the beam on arrival, where it has half its
        strength; ``elevation``, ``sun_elevation``, ``sun_angle``, ``distance`` and ``light_time``."""
        v = seen if seen is not None else ds.view(self.body, times)
        r, angle, shape = np.asarray(v.distance, float), np.asarray(v.sun_angle, float), np.shape(v.distance)
        if self.dust and self.place is None:
            raise ValueError("dust lies over a sender on the ground: give place=(latitude, longitude)")
        site, size, hole = self._telescope()
        up, sun, works = self._where(times, seen, shape)
        works = works & (angle >= self.min_sun_angle)
        area, photon = math.pi / 4 * (size ** 2 - hole ** 2), _PLANCK * ds.C / self.wavelength
        air_db = np.zeros(shape) if site is None else -10 * math.log10(self.air) / np.sin(np.radians(up))
        dust_db = np.zeros(shape)
        if self.place is not None:
            earth = np.asarray(ds.sky(ds._name(self.body), *self.place, times)["elevation"], float)
            works, dust_db = works & (earth > 10), 10 / math.log(10) * self.dust / np.sin(np.radians(np.maximum(earth, 10.0)))
        fried = np.where(sun < -6, *self.fried) if site is not None else 1e9
        field = field_of_view(size, fried, up, self.wavelength)
        counts = 10 ** (-self.receive_db / 10) * self.efficiency * area / photon            # per second, of 1 W/m2 in front of the telescope
        level = self.power_w * (math.pi * self.aperture / self.wavelength) ** 2 / (4 * math.pi * r ** 2)
        lost = self.send_db + self.pointing_db + self.receive_db + air_db + dust_db - 10 * math.log10(0.913 * self.efficiency)
        signal = level * area / photon * 10 ** (-lost / 10)
        opens, um = math.pi / 4 * field ** 2, self.filter_nm / 1e3
        sky = 0.0 if site is None else sky_light(angle, up, sun, self.wavelength, self.haze) * opens * um * counts
        size_of = {"mars": 3389.5e3, "moon": 1737.4e3}.get(ds._name(self.body), 0.0) if self.behind else 0.0
        world = world_light(self.body, v.far_to_sun, v.far_sun_angle, self.wavelength) * np.minimum(opens, math.pi * (size_of / r) ** 2) * um * counts * 10 ** (-air_db / 10)
        slower = 1 + (signal + sky + world + self.dark_counts) / self.saturation
        signal, sky, world, dark = signal / slower, sky / slower, world / slower, self.dark_counts / slower
        noise = sky + world + dark
        reserve = 10 ** (-(self.gap_db + self.margin_db) / 10)
        out = np.zeros((5, *shape))
        for rate, m, slot, code, times_sent in self.formats():
            enough = signal * reserve * (1 + self.guard) * m * slot * times_sent >= photons_needed(m, code, noise * slot * times_sent)
            for k, q in enumerate((rate, m, slot, code, times_sent)):
                out[k] = np.where(enough & works, q, out[k])
        res = dict(data_rate=out[0], order=out[1], slot=out[2], code_rate=out[3], repeats=out[4], signal=signal, noise=noise, sky_noise=sky, world_noise=world, dark_noise=dark,
                   photons_per_bit=np.divide(signal, out[0], out=np.full(shape, np.inf), where=out[0] > 0), loss_db=lost, field=field,
                   spot=1.03 * self.wavelength / self.aperture * r, elevation=up, sun_elevation=sun, sun_angle=angle, distance=r, light_time=r / ds.C)
        return {k: float(q) if shape == () else np.array(np.broadcast_to(q, shape)) for k, q in res.items()}

    def day(self, date, clear: float = 0.67, step: float = 600.0) -> dict:
        """What the link carries on one day from 0 to 24 h UTC: ``volume`` in bits under a clear sky, ``expected`` with a clear sky for the share ``clear`` of the time (0.67 at
        Goldstone in a mean year, up to 0.82 at the best observatories; JPL's report 42-205A), ``best`` rate in bit/s, ``hours`` in which it works and ``dark_hours`` of
        them. Two telescopes far apart see a clear sky for the share ``1 - (1 - clear) ** 2`` of the time that both could work."""
        start = _utc(date)
        b = self.budget([start + timedelta(seconds=step * k) for k in range(int(round(86400 / step)))])
        on = b["data_rate"] > 0
        volume = float(b["data_rate"].sum() * step)
        return dict(volume=volume, expected=clear * volume, best=float(b["data_rate"].max()), hours=float(on.sum() * step / 3600), dark_hours=float((on & (b["sun_elevation"] < -6)).sum() * step / 3600))
