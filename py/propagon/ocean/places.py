"""Real places in the sea, and which way of sending a message works there.

::

    place = ocean.place("cartagena")
    place.depth(5000)                                          # depth in m, 5 km along the line
    sea = place.sound(wind=6)                                  # ocean.Sea with the measured water and depths
    ways = place.ways(source=100, receiver=20, distance=[10, 100, 1000])
    ways["sound"], ways["light"], ways["magnetic"]             # data rates in bit/s

Every place is a line of 18 to 160 km over the sea floor with its depths (GEBCO_2024 Grid) and one measured column of water (World Ocean Database of
NOAA, one day of one year, up to 160 km away). The kind of ground and how clear the water is are assumed from what such places are like.

A place of your own: ``ocean.SeaPlace("Bay", depths=[10, 40, 80], length=5000, water=ocean.WaterColumn([0, 80], [18, 12]), seabed="silt", light="coastal")``.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
from pathlib import Path

import numpy as np

from .light import _water, LightLink, photon_energy
from .message import SoundLink
from .overwater import SeaRadio
from .radio import Loop, RadioSea, storm_field, thermal_noise_dbm
from .sound import Sea
from .water import WaterColumn

__all__ = ["SeaPlace", "place", "places"]

# Conductivity of the ground over that of the water in its pores (Archie's law with an exponent of about 1.8 and usual porosities; rock: few pores)
_GROUND = {"rock": 0.02, "pebbles": 0.15, "sandy gravel": 0.18, "coarse sand": 0.2, "medium sand": 0.22, "fine sand": 0.25, "muddy sand": 0.35,
           "silt": 0.5, "clay": 0.6}


@dataclasses.dataclass
class SeaPlace:
    """A line through the sea. ``depths`` in m at equal steps over the ``length`` in m, ``water``: a :class:`~propagon.ocean.WaterColumn`, ``seabed``: a name from
    ``ocean.SEABEDS``, ``light``: from ``ocean.WATERS``. ``start`` and ``end``: latitude and longitude in degrees."""

    name: str
    depths: np.ndarray
    length: float
    water: WaterColumn
    seabed: str = "fine sand"
    light: str = "coastal"
    id: str = ""
    sea: str = ""
    what: str = ""
    start: tuple | None = None
    end: tuple | None = None

    def __post_init__(self):
        self.depths = np.atleast_1d(np.asarray(self.depths, float))

    def __repr__(self):
        return f"SeaPlace({self.name}: {self.length / 1e3:.0f} km, {self.depths.min():.0f} to {self.depths.max():.0f} m deep)"

    def _line(self):
        return np.linspace(0, self.length, len(self.depths))

    def depth(self, along=0.0):
        """Depth in m at a distance in m along the line."""
        return np.interp(along, self._line(), self.depths)

    def sound(self, start: float = 0.0, wind: float = 5.0, wave_height: float | None = None, backwards: bool = False) -> Sea:
        """The place for sound, seen from ``start`` m along the line towards its end, or ``backwards`` towards its beginning."""
        x, z = self._line(), self.depths
        if len(z) == 1:
            return Sea(self.water, float(z[0]), self.seabed, wind, wave_height)
        x, z = (start - x[::-1], z[::-1]) if backwards else (x - start, z)
        ahead = x > 0
        if not ahead.any():
            raise ValueError("the start lies at or behind the end of the line")
        return Sea(self.water, (np.concatenate([[0.0], x[ahead]]), np.concatenate([[float(self.depth(start))], z[ahead]])), self.seabed, wind, wave_height)

    def radio(self, along: float = 0.0, depth: float = 5.0) -> RadioSea:
        """The place for radio in the water, with the temperature and the salt at ``depth`` m, and the seabed ``along`` m on the line."""
        t, s = self.water.at(depth)
        sea = RadioSea(float(self.depth(along)), float(t), float(s))
        sea.seabed = (_GROUND.get(self.seabed, 0.25) * sea.conductivity, 10.0)
        return sea

    def ways(self, source: float, receiver: float, distance, start: float = 0.0, wind: float = 5.0, ships: float = 0.5, sound_power: float = 10.0,
             light_power: float = 1.0, divergence: float = 5.0, aperture: float = 0.1, loop: Loop | None = None, loop_power: float = 10.0,
             radio: float = 2.4e9, radio_power: float = 1.0, radio_gain_db: float = 6.0, photons: int = 40000, seed=0) -> dict:
        """Data rate in bit/s that sound, light, magnetic loops and radio can carry between two ends, for one or more horizontal distances in m.

        ``source`` and ``receiver``: depths in m; a negative depth is a height above the sea. Rates are 0 where a way does not work, thus sound and light
        need both ends in the water and radio needs both above it.

        * ``sound``: Shannon's limit for ``sound_power`` in W of sound to all sides, noise of the sea with ``wind`` and ``ships``;
        * ``light``: on-off keying of ``light_power`` in W of green light (mean) in a beam with a half angle of ``divergence`` degrees that points at the
          receiver, every photon counted, one error in 1,000 bits, at night or in deep water, at most the bandwidth that the scattering leaves and 1 Gbit/s;
        * ``magnetic``: Shannon's limit for ``loop_power`` in W and two equal coils (default: 1 m across, 20 turns) in the better of two positions, each tuned
          to the best frequency from 100 Hz to 500 kHz, heat noise and storms of a middle hour;
        * ``radio``: Shannon's limit for ``radio_power`` in W in 20 MHz at the frequency ``radio`` with antennas of ``radio_gain_db``, noise figure 6 dB.

        Real systems stay below these limits. Sound modems on the market send 62.5 kbit/s over 300 m and 15 kbit/s over 2 to 6 km
        (arXiv:2403.01009), mostly a fifth to a fiftieth of them."""
        far = np.atleast_1d(np.asarray(distance, float))
        if (far <= 0).any():
            raise ValueError("the distances must be above 0")
        for z, at in ((source, start), (receiver, start + far)):
            if (z >= self.depth(at)).any():
                raise ValueError(f"{z:g} m is below the seabed there")
        wet = source > 0 and receiver > 0
        out = {"distance": far, "sound": np.zeros(len(far)), "light": np.zeros(len(far)), "magnetic": np.zeros(len(far)), "radio": np.zeros(len(far))}
        straight = np.hypot(far, source - receiver)
        if wet:
            sea = self.sound(start, wind)
            for i, d in enumerate(far):
                paths = sea.paths(source, receiver, d, most=30)
                if len(paths):
                    out["sound"][i] = SoundLink(paths, sound_power, ships=ships).capacity((100.0, 500e3), 300)["rate"]
            out["light"] = _light_rate(self.light, straight, light_power, divergence, aperture, photons, seed)
        elif source < 0 and receiver < 0:
            over = SeaRadio(radio, -source, wind)
            snr = 10 * math.log10(radio_power) + 30 + 2 * radio_gain_db - over.loss_db(far, -receiver) - thermal_noise_dbm(20e6, 6.0)
            out["radio"] = 20e6 * np.log2(1 + 10 ** (snr / 10))
        coil = Loop(0.5, 20, 2e-3, tuned=True) if loop is None else dataclasses.replace(loop, tuned=True)
        water = self.radio(start, max(source, 0.0))
        for i, d in enumerate(far):
            out["magnetic"][i] = _loop_rate(water, coil, source, receiver, d, loop_power)
        return out


def _light_rate(water, distances, power, divergence, aperture, photons, seed):
    w, e = _water(water), photon_energy()
    out = np.zeros(len(distances))
    # absorption alone takes at least this much; below one photon in ten seconds there is nothing to follow
    seen = np.minimum(1, (aperture / 2 / (distances * math.tan(math.radians(max(divergence, 0.1))))) ** 2)
    some = np.nonzero(power / e * np.exp(-w.absorption * distances) * seen > 0.1)[0]
    if not len(some):
        return out
    link = LightLink(water, distances[some], divergence, photons, seed)
    for i in some:
        d = float(distances[i])
        if link.gain(d, aperture=aperture) <= 0:
            continue
        low, high = 0.0, 9.0
        if link.errors(10 ** high, power, d, aperture=aperture)["bit_error_rate"] > 1e-3:
            if link.errors(1.0, power, d, aperture=aperture)["bit_error_rate"] > 1e-3:
                continue
            for _ in range(18):
                middle = (low + high) / 2
                good = link.errors(10 ** middle, power, d, aperture=aperture)["bit_error_rate"] <= 1e-3
                low, high = (middle, high) if good else (low, middle)
        else:
            low = high
        out[i] = min(10 ** low, link.bandwidth(d, aperture=aperture))
    return out


def _loop_rate(sea, coil, source, receiver, distance, power, count=16):
    """Shannon's limit for the better one of flat and of upright coils that face each other, with a capacitor at both that tunes them to the best
    frequency between 100 Hz and 500 kHz: a coil with little loss then only passes a narrow band."""
    f, best = np.geomspace(100, 5e5, count), 0.0
    wheel, sigma = 8e-7 * math.pi ** 2 * f, [sea._here((0, 0, z)) for z in (source, receiver)]
    for axis in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)):
        c = dataclasses.replace(coil, axis=axis)
        r = np.array([np.real(c.impedance(f, s)) for s in sigma])
        h = np.array([np.dot(c.moment(), sea.field(float(v), (0, 0, source), (distance, 0, receiver), magnetic=c.moment())[1]) for v in f])
        gain = (wheel * np.abs(h)) ** 2 / (4 * r[0] * r[1])                              # power taken in over power sent, both ends matched
        if gain.max() < 1e-25:
            continue
        noise = np.full(count, 1.380649e-23 * 290)                                       # W/Hz from the coil; as much again from the amplifier
        if axis[0]:                                                                      # storms: a level magnetic field that fades with the depth
            fade = np.exp(-max(receiver, 0.0) * np.sqrt(wheel / 2 * sea.conductivity))
            noise = noise + (wheel * c.area * storm_field(f, 1.0) / 376.73 * fade) ** 2 / (8 * r[1])
        for f0, r0, r1 in zip(f, *r):
            side = np.geomspace(1e-4, 0.9, 60)
            v = f0 * np.concatenate([1 - side[::-1], [1.0], 1 + side])
            v = v[(v >= f[0]) & (v <= f[-1])]
            if len(v) < 3:
                continue
            df, x = np.gradient(v), np.log(v)
            off = 2 * math.pi * coil.inductance * (v - f0 ** 2 / v)                       # what is left of the coil beside its capacitor
            pass0, pass1 = (1 / (1 + (off / (2 * q)) ** 2) for q in (r0, r1))
            g = np.exp(np.interp(x, np.log(f), np.log(np.maximum(gain, 1e-300))))
            need = (np.interp(x, np.log(f), noise) * pass1 + 1.380649e-23 * 290) / (g * pass0 * pass1)
            o = np.argsort(need)
            level = (power + np.cumsum(need[o] * df[o])) / np.cumsum(df[o])
            use = np.nonzero(level > need[o])[0]
            if len(use):
                n = int(use.max()) + 1
                best = max(best, float(np.sum(df[o[:n]] * np.log2(level[n - 1] / need[o[:n]]))))
    return best


@functools.lru_cache(maxsize=1)
def _rows():
    return json.loads((Path(__file__).parents[1] / "data" / "sea_places.json").read_text(encoding="utf-8"))["places"]


def places() -> list[dict]:
    """The places of the library: ``id``, ``name``, ``sea``, ``what`` is special there, least and largest depth in m and the length of the line in km."""
    return [{k: r[k] for k in ("id", "name", "sea", "what", "length_km")} | dict(depth=(min(r["depths"]), max(r["depths"]))) for r in _rows()]


def place(name: str) -> SeaPlace:
    """A place of the library by its id or name."""
    for r in _rows():
        if name.lower() in (r["id"], r["name"].lower()):
            w = r["water"]
            column = WaterColumn(w["depth"], w["temperature"], w["salinity"], latitude=r["start"][0],
                                 source=f"World Ocean Database, cast {w['cast']} of {w['date']}, {w['km_away']} km away")
            return SeaPlace(r["name"], r["depths"], r["length_km"] * 1e3, column, r["seabed"], r["light"], r["id"], r["sea"], r["what"],
                            tuple(r["start"]), tuple(r["end"]))
    raise ValueError(f"unknown place {name!r}: use one of {', '.join(r['id'] for r in _rows())}")
