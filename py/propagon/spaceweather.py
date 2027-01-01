"""What the Sun does to a radio link, and the ionosphere of Mars.

::

    from propagon import spaceweather as sw

    sw.sun_noise(8.42e9, 68.3, offset_deg=2.0)               # K, a 34 m dish that looks 2 degrees past the Sun
    sw.scintillation(8.42e9, sun_angle=2.0)                  # index m of the link to Mars near the Sun
    h = sw.conjunction_fading(8.42e9, 2.0, seconds=60)       # the fading itself, complex amplitude
    sw.fade_margin(0.3)                                      # dB in reserve that hold 99 % of the time

    day = sw.mars_ionosphere(zenith_angle=30)
    day.critical_frequency / 1e6, day.delay(400e6)           # MHz, seconds
    storm = sw.mars_ionosphere(zenith_angle=150, storm=1.0)  # night side, energetic particles as in September 2017
    storm.loss_db(5e6), storm.loss_db(400e6)                 # one way, straight up

A storm of the Sun reaches a radio in three ways, and they matter at different frequencies:

* **Noise.** The Sun is a radio source. A burst is heard by every antenna on the day side, the more the better it
  points at the Sun. Strongest below 3 GHz.
* **Absorption.** On Mars energetic particles ionize the air below 100 km, where electrons collide often and take
  energy from the wave. This stops short waves (3 to 20 MHz) for days. At 400 MHz it takes a fraction of a dB straight
  up, or 1 to 2 dB if many electrons stand below 40 km, and several times more low over the horizon. On the Moon there
  is no air and no absorption.
* **Turbulence of the solar wind.** Near the Sun the line to Earth passes through irregular plasma, and the signal
  fades and spreads. That is the reason for the radio pause every 26 months when Mars goes behind the Sun.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
from pathlib import Path

import numpy as np

__all__ = ["BURSTS", "solar_flux", "burst_flux", "disc_noise", "moon_noise", "sun_noise", "corona_density", "corona_electrons", "plasma_delay", "faraday_rotation",
           "scintillation", "rician_factor", "fade_margin", "spectral_broadening", "conjunction_fading", "Ionosphere", "mars_ionosphere", "mars_rotation",
           "moon_ionosphere"]

C, _E, _ME, _EPS0, _KB = 299792458.0, 1.602176634e-19, 9.1093837e-31, 8.8541878128e-12, 1.380649e-23
AU, SUN_RADIUS = 1.495978707e11, 6.957e8
_RE = _E ** 2 / (4 * math.pi * _EPS0 * _ME * C ** 2)                                # classical radius of the electron, 2.818e-15 m

# ---- the Sun as a source of noise ------------------------------------------------------
# Quiet Sun without spots, seen from 1 au: MHz and solar flux units (1e-22 W/m2/Hz), means of the NGDC network
# in 2006 to 2009 (Tan et al., Astrophys. J. 808:61, 2015, Table 3).
_QUIET = np.array([(245, 11), (410, 27), (610, 35), (1415, 55), (2695, 67), (2800, 69), (4995, 118), (8800, 220), (15400, 519)], float)
# More flux in years with many spots, as a share of what is added at 2.8 GHz: yearly means at 1, 2, 3.75 and 9.4 GHz in the maxima and minima of six
# cycles (Shimojo et al., Astrophys. J. 848:62, 2017, Fig. 5). Below 1 GHz in proportion to the frequency, above 9.4 GHz constant: our own choice.
_SPOTS = np.array([(1, 0.0007), (1000, 0.70), (2000, 0.90), (2800, 1.0), (3750, 0.90), (9400, 0.70), (1e6, 0.70)])
# Largest measured bursts: solar flux units at a frequency in Hz
BURSTS = {"2006-12-06": (1.0e6, 1.405e9), "2015-11-04": (1.6e5, 1.06e9)}


def solar_flux(fc, distance=AU, activity=69.0):
    """Flux of the Sun without bursts in solar flux units (1e-22 W/m2/Hz) at ``distance`` m.

    ``activity``: the flux at 2.8 GHz (10.7 cm) seen from the Earth's distance, which space weather services publish every day as F10.7.
    69: no spots; yearly means at the maximum of a cycle are 140 to 230. Without spots the flux is measured from 245 MHz to 15.4 GHz;
    above, the disc keeps the temperature that it has at 15.4 GHz (10,500 K), below, the last slope goes on. What spots add at 1 to
    9.4 GHz is the mean of six cycles, which differ by some 12 %."""
    f = np.asarray(fc, float) / 1e6
    lf, lq = np.log(_QUIET[:, 0]), np.log(_QUIET[:, 1])
    x = np.log(f)
    s = np.interp(x, lf, lq)
    s = np.where(x > lf[-1], lq[-1] + 2 * (x - lf[-1]), np.where(x < lf[0], lq[0] + (lq[1] - lq[0]) / (lf[1] - lf[0]) * (x - lf[0]), s))
    more = np.exp(np.interp(x, np.log(_SPOTS[:, 0]), np.log(_SPOTS[:, 1]))) * np.maximum(np.asarray(activity, float) - 69.0, 0)
    out = (np.exp(s) + more) * (AU / np.asarray(distance, float)) ** 2
    return float(out) if out.ndim == 0 else out


def burst_flux(years: float) -> float:
    """Peak in solar flux units near 1.4 GHz, at 1 au, of the burst that comes once in ``years``.

    From 3.2 million units once in 100 years and a distribution with exponent -1.815 (Giersch et al. 2017, in Cliver
    et al., arXiv:2205.09265). The other large study (Nita et al. 2002, exponent -1.83) gives 12 million
    units for 100 years, and for one year 47,000 in place of 11,000.
    Bursts are weaker at higher frequencies: at 8.8 GHz the greatest ones were about ten times weaker."""
    return 3.2e6 * (years / 100) ** (1 / 0.815)


def _size(gain, fc, size=None):
    """Diameter in m of a dish of ``gain`` dBi with an efficiency of 0.6, unless it is known."""
    return float(size) if size else C / fc / math.pi * math.sqrt(10 ** (gain / 10) / 0.6)


def _pattern(gain, fc, size, theta):
    """Gain (linear) of an antenna at ``theta`` degrees from its axis: an evenly lit round dish, behind its first zero the mean over peaks and gaps of its
    side lobes, and what its struts and panels scatter: 25 - 20 log10(theta) dBi, but at most 22 dB below the middle and not more than the mean side lobes
    of ITU-R SA.509, 29 - 25 log10(theta) dBi. Fitted to two things that were measured at the 34 m dish DSS-13: the noise beside the quiet Sun (DSN
    handbook 810-005, module 105, eqs. 10 and 11) and the noise of the Moon in the beam (IPN Progress Report 42-166C). Antennas below 10 dBi: the same
    in all directions."""
    g0, th = 10 ** (gain / 10), np.maximum(np.asarray(theta, float), 1e-4)
    if gain < 10:
        return np.full(th.shape, g0)
    u = math.pi * _size(gain, fc, size) * fc / C * np.sin(np.radians(np.minimum(th, 90.0)))
    q, term, lobe = -(np.minimum(u, 4.0) / 2) ** 2, 1.0, 1.0                       # 2 J1(u) / u by its series
    for k in range(1, 14):
        term = term * q / (k * (k + 1))
        lobe = lobe + term
    dish = np.where(u < 3.8317, lobe ** 2, 4 / math.pi / np.maximum(u, 3.8317) ** 3)
    scattered = np.maximum(np.minimum(10 ** 2.5 * th ** -2.0, 10 ** 2.9 * th ** -2.5), 10 ** -1.3)
    return g0 * dish + np.minimum(scattered, g0 * 10 ** -2.2)


def _rings(gain, fc, size, offset, radius):
    """Rings around the axis of an antenna that cut a disc: the middle of each in degrees, and the share of all power that it brings."""
    low, high = max(offset - radius, 0.0), min(offset + radius, 180.0)
    beam = math.degrees(C / fc / _size(gain, fc, size))
    edge = np.concatenate([np.linspace(low, high, 121), np.linspace(0, 6 * beam, 121), abs(offset - radius) + np.r_[-1, 1][:, None].dot(np.geomspace(1e-5, 1, 30)[None]).ravel() * radius])
    edge = np.unique(np.clip(edge, low, high))
    middle = 0.5 * (edge[1:] + edge[:-1])
    return middle, 0.5 * _pattern(gain, fc, size, middle) * np.sin(np.radians(middle)) * np.radians(np.diff(edge))


def disc_noise(fc, gain_dbi, offset_deg, temperature, radius_deg, diameter=None):
    """Noise in K that an antenna picks up from a warm disc in the sky (Sun, Moon, Mars) of ``temperature`` K and
    ``radius_deg`` degrees whose centre is ``offset_deg`` from the axis. ``diameter`` of the dish in m, if known.

    A dish of 34 m that looks at the middle of the Moon gets 0.8 of its temperature at 8.4 GHz and 0.74 at 32 GHz: the rest of its power goes to side
    lobes that look past the Moon."""
    off, radius = abs(float(offset_deg)), float(radius_deg)
    ring, share = _rings(gain_dbi, fc, diameter, off, radius)
    t, d, r = np.radians(ring), math.radians(off), math.radians(radius)
    if d < 1e-9:
        on = (ring <= radius).astype(float)
    else:                                                                          # the part of each ring that lies on the disc
        on = np.arccos(np.clip((math.cos(r) - math.cos(d) * np.cos(t)) / (math.sin(d) * np.sin(t)), -1, 1)) / math.pi
    return float(temperature * min(np.sum(share * on), 1.0))


@functools.lru_cache(maxsize=64)
def _moon_in_beam(fc, gain, size, x, y, radius):
    """Mean temperature in K of the part of the Moon that a beam sees which points at (x, y) on its disc (east and north, in radii), for each full hour
    of the local time at the middle of the near side."""
    from .planets import moon_brightness
    ring, share = _rings(gain, fc, size, math.hypot(x, y) * radius, radius)
    turn = (np.arange(60) + 0.5) * 2 * math.pi / 60
    X, Y = x + ring[:, None] / radius * np.cos(turn), y + ring[:, None] / radius * np.sin(turn)
    on = X ** 2 + Y ** 2 < 1
    X, Y, w = X[on], Y[on], np.broadcast_to(share[:, None], on.shape)[on]
    lat = np.arcsin(Y)
    lon = np.degrees(np.arcsin(np.clip(X / np.cos(lat), -1, 1)))
    T = moon_brightness(fc, np.degrees(lat), np.arange(24.0)[:, None] + lon / 15, np.degrees(np.arcsin(np.sqrt(1 - X ** 2 - Y ** 2))))
    return T @ w / w.sum()


def moon_noise(fc, gain_dbi, hour=12.0, place=None, distance=3.844e8, diameter=None):
    """Noise in K from the warm ground of the Moon in an antenna on the Earth that points at it, before the air of the Earth takes its part.

    ``hour``: local time at the middle of the near side (:func:`propagon.deepspace.local_time` at longitude 0): 0 at new Moon, 6 at the first quarter,
    12 at full Moon. ``place``: latitude and longitude in degrees on the Moon that the antenna points at. ``None`` is the middle of the near side,
    the warmest direction; a large dish that points at a base at the pole hears a third of it, because half of its beam looks past the Moon and
    the ground there is cold.

    Against the 34 m dish DSS-13 (33 days in 2004 and 2005, IPN Progress Report 42-166C) the mean over the month is right within 1 % at 8.4 and 32 GHz
    and 7 % too high at 2.3 GHz. The side lobes near the beam were set with the same measurements; without any the noise would be 2, 9 and 18 % lower
    at 2.3, 8.4 and 32 GHz. The warmth of the ground was not fitted."""
    x, y = 0.0, 0.0
    if place is not None:
        lat, lon = np.radians(np.asarray(place, float)[:2])
        x, y, front = math.cos(lat) * math.sin(lon), math.sin(lat), math.cos(lat) * math.cos(lon)
        if front < 0:                                                              # behind the limb: the wobble of the Moon brings it into view there
            x, y = x / math.hypot(x, y), y / math.hypot(x, y)
    size = _size(gain_dbi, fc, diameter)
    T = _moon_in_beam(float(fc), float(gain_dbi), size, round(x, 6), round(y, 6), 0.259)
    h, r = np.broadcast_arrays(np.asarray(hour, float) % 24, np.asarray(distance, float))
    temperature = np.interp(h, np.arange(25.0), np.r_[T, T[0]])
    radius = np.degrees(np.arcsin(1737.4e3 / r))
    out = temperature * np.reshape([disc_noise(fc, gain_dbi, math.hypot(x, y) * q, 1.0, q, size) for q in np.ravel(radius)], np.shape(radius))
    return float(out) if np.ndim(out) == 0 else out


def sun_noise(fc, gain_dbi, offset_deg=0.0, flux=None, distance=AU, diameter=None):
    """Noise in K from the Sun in an antenna of ``gain_dbi`` whose axis passes it ``offset_deg`` degrees away.

    ``flux`` in solar flux units at the antenna (default: the quiet Sun, :func:`solar_flux`); add a burst to it, divided
    by the square of the distance in au. ``distance`` in m sets the size of the disc: 0.27 degrees radius from Earth."""
    s = solar_flux(fc, distance) if flux is None else flux
    radius = math.degrees(math.asin(SUN_RADIUS / float(np.mean(distance))))
    omega = 2 * math.pi * (1 - math.cos(math.radians(radius)))
    t = float(s) * 1e-22 * (C / fc) ** 2 / (2 * _KB * omega)                       # of a disc that sends this flux
    edge = disc_noise(fc, gain_dbi, offset_deg, 1.0, radius, diameter)
    return t * edge


# ---- the solar wind on the way ---------------------------------------------------------
def corona_density(r):
    """Electrons per m3 at ``r`` m from the centre of the Sun near its equator (DSN handbook 810-005, module 106, eq. 2)."""
    x = np.asarray(r, float) / SUN_RADIUS
    return 2.21e14 * x ** -6 + 1.55e12 * x ** -2.3


def corona_electrons(seen) -> np.ndarray:
    """Electrons per m2 along a :class:`~propagon.deepspace.View` (1 TECU: 1e16). Lines closer than 2 solar radii are cut there."""
    def one(d0, rx, tx, r, a, b):
        d0 = max(d0, 2 * SUN_RADIUS)
        s0 = -math.copysign(math.sqrt(max(rx ** 2 - d0 ** 2, 0)), 90 - a)
        s = d0 * np.sinh(np.linspace(math.asinh(s0 / d0), math.asinh((s0 + r) / d0), 4001))
        n = corona_density(np.hypot(s, d0))
        return float(np.sum(0.5 * (n[1:] + n[:-1]) * np.diff(s)))

    def foot(rx, a):                                                                   # nearest point of the whole line, also outside its ends
        return rx * math.sin(math.radians(a))
    q = np.broadcast_arrays(seen.receiver_to_sun, seen.far_to_sun, seen.distance, seen.sun_angle, seen.far_sun_angle)
    out = np.array([one(foot(rx, a), rx, tx, r, a, b) for rx, tx, r, a, b in zip(*(np.ravel(v) for v in q))]).reshape(np.shape(q[0]))
    return float(out) if out.ndim == 0 else out


def plasma_delay(fc, electrons):
    """Extra delay in s of a signal through ``electrons`` per m2: 40.3 N / (c f^2). The phase runs ahead by as much."""
    return 40.308 * np.asarray(electrons, float) / (C * np.asarray(fc, float) ** 2)


def faraday_rotation(fc, electrons, field_t):
    """Turn of a linear polarization in degrees by ``electrons`` per m2 in a magnetic field of ``field_t`` tesla along
    the way: 2.36e4 N B / f^2 rad. For Mars and its magnetic rock take :func:`mars_rotation`."""
    return np.degrees(2.365e4 * np.asarray(electrons, float) * field_t / np.asarray(fc, float) ** 2)


# exp(-a1 x) + a2 + a3 x + a4 x^2 with x = angle - turn (DSN handbook 810-005, module 106, eq. 7). The handbook prints a3 = -0.25 for
# Ka-band; that gives negative values beyond 1.3 degrees and misses its own Figure 6. With -0.025 the curve is the one in the figure.
_INDEX = {8.42e9: (2.0, 0.14, -0.03, 0.0, 1.35), 32.0e9: (4.0, 0.07, -0.025, 0.002, 0.68)}


def _index(fit, angle):
    a1, a2, a3, a4, turn = fit
    x = np.minimum(np.asarray(angle, float), 4.0) - turn
    m = np.exp(-a1 * x) + a2 + a3 * x + a4 * x * x
    m = np.where(np.asarray(angle) > 4.0, m * (4.0 / np.maximum(angle, 1e-6)) ** 1.6, m)
    return np.where(x < 0, 1.0, np.clip(m, 0, 1))


def scintillation(fc, sun_angle):
    """Scintillation index m (rms of the power over its mean) of a link that passes ``sun_angle`` degrees from the Sun.

    0: steady, 1: the deep fading of a channel without a direct wave. JPL's curves, fitted to solar conjunctions at
    8.4 and 32 GHz; between and above these two bands the index is interpolated in the logarithm of the frequency, which
    is our own choice. Below 8.4 GHz the curve is stretched to reach 1 at 10.7 degrees at 327 MHz, where radio telescopes find
    that peak (Manoharan, arXiv:1104.0143). That puts it at 3.2 degrees at 2.3 GHz, where Galileo's telemetry was lost from 2.9
    degrees before to 5.8 degrees after a conjunction (JPL's TDA report 42-129A). Beyond 4 degrees (8.4 GHz) the index falls with the
    power -1.6 of the angle. A storm of the Sun can double it."""
    f = np.log(np.clip(np.asarray(fc, float), 1e8, 5e10))
    (fx, x), (fk, k) = _INDEX.items()
    w = (f - math.log(fx)) / math.log(fk / fx)
    turn = x[4] * np.exp(np.where(w < 0, 0.621 * (math.log(fx) - f), w * math.log(k[4] / x[4])))     # where the fading saturates
    ax, ak = np.asarray(sun_angle) * x[4] / turn, np.asarray(sun_angle) * k[4] / turn
    u = np.clip(w, 0, 1)                                                              # outside the two bands: the curve of the nearer one, stretched
    m = np.exp((1 - u) * np.log(_index(x, ax)) + u * np.log(_index(k, ak)))
    m = np.where(np.asarray(sun_angle) <= turn, 1.0, np.minimum(m, 1.0))
    return float(m) if m.ndim == 0 else m


def rician_factor(m):
    """Power of the steady part over that of the scattered part, for a scintillation index ``m`` up to 1."""
    q = np.sqrt(np.maximum(1 - np.asarray(m, float) ** 2, 0))
    with np.errstate(divide="ignore"):
        return q / (1 - q)


def fade_margin(m: float, outage: float = 0.01, span: float = 0.0, mixed: bool = False, ideal: bool = False) -> float:
    """Reserve in dB with which no more than the share ``outage`` is lost to fading, for a scintillation index ``m``.

    ``span`` 0: every fade lasts longer than a block of the code. The result is how far the power falls below its mean during that share of the time.

    ``span`` above 0: how long a block lasts, times the width of the spectrum (:func:`spectral_broadening`). The reserve is then what the turbo code of Mars
    orbiters needs (CCSDS 131.0-B, rate 1/6, 8920 bits), for an ``outage`` of 0.001 to 0.5. One deep fade inside a block is enough to lose it. A block about as long as a
    fade therefore needs even more than the slow fades above, and the reserve only shrinks when a block lasts much longer than a fade.

    ``mixed``: an interleaver spreads the bits of every block over the whole ``span``. This needs much less. For the interleaver of the standard of April 2026 (CCSDS 131.0-B-6) the
    span is that of one block; mixing over a longer time is not in any radio standard.

    The receiver never loses the phase. It knows the mean strength of each block; an ``ideal`` one also follows the strength from bit to bit, which saves up to about 1.5 dB.

    The values come from a table that ``tools/make_fade_table.py`` computes with a decoder for this code. Chance moves them by 0.2 dB (rms) for an ``outage`` of 0.01 and by 0.3 dB for
    0.001. In the channel and with the receiver of JPL's own simulation (research poster R21271p, 2021) the decoder loses the same share of blocks within 2 percentage points on average and 6 at
    most. The spectrum used here has another shape than JPL's, and the same share needs about half a dB less."""
    if span > 0:
        return fade_margin(m) * float(_in_block(m, span, outage, mixed, ideal))
    m = min(float(m), 1.0)
    if m < 1e-3:
        return 0.0
    k = float(rician_factor(m))
    x = np.linspace(0, 1 + 8 / math.sqrt(1 + k), 20001)                            # amplitude over its rms
    z = 2 * x * math.sqrt(k * (1 + k))
    with np.errstate(divide="ignore"):
        big = z > 600
        bessel = np.where(big, z - 0.5 * np.log(2 * math.pi * np.maximum(z, 1)), np.log(np.i0(np.where(big, 0, z))))
        pdf = 2 * x * (1 + k) * np.exp(-k - (1 + k) * x * x + bessel)
    cdf = np.r_[0, np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(x))]
    return -20 * math.log10(max(float(np.interp(outage, cdf / cdf[-1], x)), 1e-6))


@functools.lru_cache(maxsize=1)
def _fade_table():
    q = json.loads((Path(__file__).parent / "data" / "fade_margin.json").read_text(encoding="utf-8"))
    return {k: np.array(v, float) for k, v in q.items() if k != "about"}


def _in_block(m, span, outage=0.01, mixed=False, ideal=False):
    """Reserve for fades that a block of the code sees, over ``fade_margin(m)``, which is that for slow ones and 1 % lost (tools/make_fade_table.py). Arrays of ``m`` and ``span``."""
    q = _fade_table()
    index, spans, shares, table = q["index"], q["span"], np.log(q["outage"]), q[("mixed" if mixed else "plain") + ("_ideal" if ideal else "_usual")]
    lost = math.log(min(outage, 0.5))
    a = int(np.clip(np.searchsorted(shares, lost) - 1, 0, len(shares) - 2))
    o = (lost - shares[a]) / (shares[a + 1] - shares[a])                             # below the first share it goes on along the same line
    table = table[a] * (1 - o) + table[a + 1] * o
    m, span = np.broadcast_arrays(np.asarray(m, float), np.maximum(np.asarray(span, float), 1e-9))
    u = np.interp(np.log(span), np.log(spans), np.arange(len(spans)))
    i = np.interp(np.clip(m, 0, 1), index, np.arange(len(index)))
    j, k = np.minimum(i.astype(int), len(index) - 2), np.minimum(u.astype(int), len(spans) - 2)
    p, q = i - j, u - k
    return (1 - p) * ((1 - q) * table[j, k] + q * table[j, k + 1]) + p * ((1 - q) * table[j + 1, k] + q * table[j + 1, k + 1])


def spectral_broadening(fc, sun_angle):
    """Width in Hz that holds half of the power of a carrier after its way past the Sun, a rough upper value.

    From four numbers of the DSN handbook (module 106): at 8.4 GHz 14 Hz at 0.6 degrees, 2 Hz at 1 degree and 1 Hz at 2 degrees;
    at 32 GHz 2 Hz at 0.6 degrees. In between straight lines in logarithms.

    Single days can be calmer. At 0.76 degrees and 8.4 GHz, where this curve gives 5.7 Hz, Mars Global Surveyor had 2.2 Hz and the Viking orbiters 3 to 4 Hz; at 32 GHz it was 0.43 Hz
    at 0.94 degrees (curve 0.36) and 0.04 Hz at 1.75 degrees (0.16), all from IPN Progress Report 42-142C. A narrower spectrum means longer fades, and a code that sends its bits
    in order then needs more reserve. In 32 passes of Mars Express the power varied with half height at 0.7 Hz within 2 degrees, no faster close to the Sun (8.4 GHz,
    Stocker et al., Radio Sci. 53, 2018). Between the two bands the width falls here to one seventh, the ratio of the two values at 0.6 degrees; theory and most
    measurements give one fifth to one sixth, which changes the lowest rates at 32 GHz by less than 20 %."""
    lb = np.interp(np.log(np.asarray(sun_angle, float)), np.log([0.6, 1.0, 2.0, 6.0]), np.log([14.0, 2.0, 1.0, 0.33]))
    b = np.exp(lb) * (np.asarray(fc, float) / 8.42e9) ** (math.log(2 / 14) / math.log(32 / 8.42))
    return float(b) if np.ndim(b) == 0 else b


def conjunction_fading(fc, sun_angle, seconds=60.0, rate=100.0, seed=None, m=None):
    """Complex amplitude over time of a link past the Sun, with mean power 1.

    A steady wave and a scattered part whose spectrum is a bell curve as wide as :func:`spectral_broadening`; their
    shares follow from :func:`scintillation` or ``m``. ``rate``: samples per second."""
    m = float(scintillation(fc, sun_angle)) if m is None else float(m)
    n = max(int(round(seconds * rate)), 2)
    rng = np.random.default_rng(seed)
    size = 2 * n                                                                    # the second half is dropped: no wrap
    f = np.fft.fftfreq(size, 1 / rate)
    sigma = max(float(spectral_broadening(fc, sun_angle)) / 1.349, 1.5 / seconds)
    shape = np.exp(-(f / sigma) ** 2 / 4)
    shape /= math.sqrt(np.sum(shape ** 2))
    s = np.fft.ifft(shape * (rng.standard_normal(size) + 1j * rng.standard_normal(size)) / math.sqrt(2)) * size
    steady = math.sqrt(max(1 - m * m, 0.0))                                         # share of the power
    return math.sqrt(steady) + math.sqrt(1 - steady) * s[:n]


# ---- ionospheres -----------------------------------------------------------------------
@dataclasses.dataclass
class Ionosphere:
    """Electrons over a round world: ``height`` in m, ``density`` in 1/m3, ``collisions`` in 1/s of one electron with the air."""

    height: np.ndarray
    density: np.ndarray
    collisions: np.ndarray
    radius: float
    name: str = "ionosphere"

    @property
    def electrons(self) -> float:
        """Electrons per m2 straight up (1 TECU: 1e16)."""
        return float(np.sum(0.5 * (self.density[1:] + self.density[:-1]) * np.diff(self.height)))

    @property
    def critical_frequency(self) -> float:
        """Hz. Waves that go straight up come back below this frequency and pass above it."""
        return float(math.sqrt(self.density.max() * _E ** 2 / (_EPS0 * _ME)) / (2 * math.pi))

    def _index(self, fc):
        w = 2 * math.pi * fc
        x = self.density * _E ** 2 / (_EPS0 * _ME) / w ** 2
        return np.sqrt(1 - x / (1 - 1j * self.collisions / w))                      # Appleton and Hartree, without magnetic field

    def _slant(self, elevation_deg):
        """Length of the way through a layer over its thickness."""
        q = self.radius * math.cos(math.radians(elevation_deg)) / (self.radius + self.height)
        return 1 / np.sqrt(1 - np.minimum(q, 1 - 1e-12) ** 2)

    def loss_db(self, fc, elevation_deg=90.0) -> float:
        """Absorption in dB of a wave that passes once through all layers on a straight line; ``inf`` if it is turned back."""
        x = self.density * _E ** 2 / (_EPS0 * _ME) / (2 * math.pi * fc) ** 2
        if np.min(np.sqrt(np.maximum(1 - x, 0)) * (1 + self.height / self.radius)) <= math.cos(math.radians(elevation_deg)) + 1e-12 and fc < 20 * self.critical_frequency:
            return math.inf
        k = -np.imag(self._index(fc)) * 2 * math.pi * fc / C * self._slant(elevation_deg) * 20 / math.log(10)
        return float(np.sum(0.5 * (k[1:] + k[:-1]) * np.diff(self.height)))

    def slant_electrons(self, elevation_deg=90.0) -> float:
        """Electrons per m2 on a straight line that rises at ``elevation_deg``."""
        n = self.density * self._slant(elevation_deg)
        return float(np.sum(0.5 * (n[1:] + n[:-1]) * np.diff(self.height)))

    def delay(self, fc, elevation_deg=90.0) -> float:
        """Extra delay in s, for frequencies well above the critical one."""
        return float(plasma_delay(fc, self.slant_electrons(elevation_deg)))

    def flicker(self, fc, elevation_deg=90.0, spread=0.25, largest=20e3, slope=2.0, satellite=300e3) -> float:
        """Scintillation index of a wave between the ground and a satellite ``satellite`` m high: rms of its power over the mean, 0 steady, 1 deep
        fading. :func:`fade_margin` turns it into dB.

        Clouds with more and fewer electrons act as weak lenses. ``spread``: rms of the density in them over the mean at that height, ``largest``:
        size in m of the largest clouds, ``slope``: power with which their strength along a line falls towards small sizes. Theory of a weakly
        scattering layer (Rino, Radio Sci. 14, 1979), summed over the heights; above 1 the index is cut to 1. A simulated wave through random screens
        agrees within 2 % up to 0.5 (``tools/check_missions.py flicker``).

        Nobody has measured this flicker on Mars yet. MAVEN met clouds of 10 to 20 km in which the density changed by 10 to 75 % at most (Fowler et al.,
        J. Geophys. Res. Space Phys. 124, 2019) with slopes of 2 to 5 (Chougule et al., Astrophys. J. 1000, 134, 2026). The defaults, an rms of 25 %
        everywhere in the layer, are a strong case. Between such events the air is calm."""
        lam, big = C / fc, 2 * math.pi / largest
        p = slope + 2.0                                                                  # of the spectrum in space
        if not 3 < p < 6:
            raise ValueError("slope is between 1 and 4")
        h = self.height
        on = np.flatnonzero((self.density > 1e-3 * self.density.max()) & (h > 0) & (h < satellite))
        if not len(on):
            return 0.0
        ground, r = self.radius * math.sin(math.radians(elevation_deg)), self.radius + h
        way = np.sqrt(ground ** 2 + r ** 2 - self.radius ** 2) - ground                   # along the line from the ground
        end = math.sqrt(ground ** 2 + (self.radius + satellite) ** 2 - self.radius ** 2) - ground
        z = np.maximum(way * (end - way) / end, 1.0)                                       # distance at which a plane wave would show the same
        q = np.geomspace(big / 100, 200 * math.sqrt(4 * math.pi / (lam * z[on].max())), 1500)
        power = q * (big ** 2 + q ** 2) ** (-p / 2)
        lens = np.sin(q ** 2 * z[on][:, None] * lam / (4 * math.pi)) ** 2 * power
        lens = np.sum(0.5 * (lens[:, 1:] + lens[:, :-1]) * np.diff(q), -1)
        size = math.gamma(p / 2) / (math.pi ** 1.5 * math.gamma((p - 3) / 2)) * big ** (p - 3) * (spread * self.density[on]) ** 2
        s = 16 * math.pi ** 2 * (_RE * lam) ** 2 * np.sum(size * lens * np.gradient(way)[on])
        return min(math.sqrt(s), 1.0)

    def hop(self, fc, elevation_deg):
        """A wave that leaves the ground at ``elevation_deg`` and is bent back: ``distance`` m along the ground, ``top`` m,
        ``loss_db`` of absorption and ``path`` m. ``None`` if it passes into space."""
        out = self._hops(fc, np.array([float(elevation_deg)]))
        return None if np.isnan(out[0][0]) else dict(distance=float(out[0][0]), top=float(out[1][0]), loss_db=float(out[2][0]), path=float(out[3][0]))

    def _hops(self, fc, elevation_deg):
        h = np.arange(0.0, self.height[-1] + 1, 100.0)
        r = self.radius + h
        w = 2 * math.pi * fc
        x = np.interp(h, self.height, self.density) * _E ** 2 / (_EPS0 * _ME) / w ** 2
        z0 = np.interp(h, self.height, self.collisions) / w
        q = np.maximum(1 - x, 0.0) * r * r                                          # (n r)^2
        nk = 0.5 * x * z0 / (1 + z0 ** 2) * w / C * 20 / math.log(10)               # index times dB per m: stays finite where n is 0
        rows = []
        for el in np.radians(np.atleast_1d(elevation_deg)):
            p = self.radius * math.cos(el)                                          # n r cos(elevation) stays the same (Bouguer)
            low = np.flatnonzero(q[1:] <= p * p)
            if not len(low):
                rows.append((np.nan,) * 4)
                continue
            j = low[0] + 1                                                          # the wave turns between j - 1 and j
            y = q[j - 1:j + 1] - p * p
            turn = h[j - 1] + 100.0 * y[0] / (y[0] - y[1])
            # height = turn - u^2 takes the root out of the integral
            u = np.linspace(0, math.sqrt(turn), 1501)
            u = 0.5 * (u[1:] + u[:-1])
            z = turn - u * u
            rz = self.radius + z
            root = np.sqrt(np.maximum(np.interp(z, h, q) - p * p, 1e-6 * p))
            du = 2 * u * (math.sqrt(turn) / 1500)
            rows.append((2 * self.radius * np.sum(p / (rz * root) * du), turn, 2 * np.sum(np.interp(z, h, nk) * rz / root * du),
                         2 * np.sum(np.sqrt(np.interp(z, h, q)) / root * du)))
        return np.array(rows).T

    def reach(self, fc, elevations=None) -> dict:
        """Distances on the ground that one hop at ``fc`` covers: ``shortest``, ``longest`` in m (``None`` if every wave passes into
        space) and the arrays ``elevation``, ``distance``, ``loss_db``. ``fc`` below the critical frequency has no silent zone."""
        el = np.arange(1.0, 90.0, 1.0) if elevations is None else np.asarray(elevations, float)
        d, _, loss, _ = self._hops(fc, el)
        ok = ~np.isnan(d)
        return dict(elevation=el[ok], distance=d[ok], loss_db=loss[ok], shortest=float(d[ok].min()) if ok.any() else None,
                    longest=float(d[ok].max()) if ok.any() else None)


# Peak of the main layer (M2) and of the lower one (M1): electrons per m3 and height in km under the Sun, exponent of the density,
# scale height of the peak: 219 profiles of the MAVEN spacecraft, 2016 to 2022 (Felici et al., arXiv:2312.00734, Tables 3 and 4).
_LAYERS = {("morning", "far"): ((1.51e11, 114.7, 0.53, 12.2), (4.38e10, 98.5, 0.43, 7.0)),
           ("morning", "near"): ((1.93e11, 122.8, 0.53, 9.4), (6.74e10, 103.1, 0.45, 6.4)),
           ("evening", "far"): ((1.69e11, 121.3, 0.62, 9.5), (5.71e10, 107.1, 0.52, 3.1)),
           ("evening", "near"): ((1.79e11, 119.8, 0.53, 10.3), (7.19e10, 99.4, 0.53, 8.3))}


def _chapman(zenith_deg, x):
    """Way of sunlight through round air over that through flat air straight up; ``x``: radius over scale height."""
    z = math.radians(zenith_deg)
    t = np.linspace(0, 12, 4001)                                                     # heights in scale heights above the place
    s0 = x * math.cos(z)
    if zenith_deg <= 90:
        d = np.sqrt(s0 ** 2 + 2 * x * t + t ** 2) - s0
        w = np.exp(-t)
        return float(np.sum(0.5 * (w[1:] + w[:-1]) * np.diff(d)))
    low = x * math.sin(z)                                                            # the light comes up from below the horizon
    inner = 2 * math.exp(min(x - low, 700.0)) * _chapman(90.0, low)
    return inner - _chapman(180 - zenith_deg, x)


def _air_density(h):
    """Molecules per m3 over Mars at ``h`` m: 6.1 hPa and 210 K at the ground, cooling to 140 K at 60 km."""
    t = np.interp(h, [0, 60e3, 110e3, 200e3], [210.0, 140.0, 140.0, 200.0])
    g = 3.7279 * (3389.5e3 / (3389.5e3 + h)) ** 2
    step = 44.0 * 1.66053907e-27 * g / (_KB * t)
    p = 610.0 * np.exp(-np.r_[0, np.cumsum(0.5 * (step[1:] + step[:-1]) * np.diff(h))])
    return p / (_KB * t), t


def _layer(h, peak_km, scale_km):
    """Chapman's shape of a layer over the heights ``h`` in m, 1 at its peak."""
    y = (h / 1e3 - peak_km) / scale_km
    return np.exp(0.5 * (1 - y - np.exp(np.minimum(-y, 50.0))))


def mars_ionosphere(zenith_angle: float = 45.0, time: str = "morning", season: str = "near", storm: float = 0.0, activity: float = 75.0,
                    deep: tuple | None = (30.0, 45.0)) -> Ionosphere:
    """The ionosphere of Mars.

    ``zenith_angle``: of the Sun in degrees, 0 at noon under the Sun, above about 100 night. ``time``: ``"morning"`` or
    ``"evening"``; ``season``: ``"near"`` or ``"far"`` from the Sun. Two layers by the theory of Chapman, which together have the peaks that MAVEN
    measured. At night a thin layer of 5e9 electrons per m3 at 160 km, about what the Viking orbiters measured (Zhang et al.
    1990). The real one changes from night to night and is often too weak to be seen.

    ``storm``: energetic particles from the Sun. 1 stands for September 2017, when the radar of Mars Express at 3 to 5 MHz was blind
    for 10 days: a layer with a peak of 1e10 electrons per m3 at 90 km and Chapman's shape with a scale height of 14 km, which leaves 7 % of
    the peak at 60 km (Sanchez-Cano et al., J. Geophys. Res. Space Phys. 124, 2019). The other values scale its density. It lies over the whole planet, day and night. That layer takes 2.9 dB at 20 MHz straight up, but in
    the same storm the radar SHARAD lost its echo, which takes at least 9.5 +- 3.3 dB one way. The model is set to these 9.5 dB, and the real loss may have been larger. What the layer lacks
    is put on electrons that the fastest protons make further down: an even layer between the heights ``deep`` in km. Nobody measured these heights, and at 400 MHz they decide:
    straight up it loses 0.03 dB with (50, 60), 0.3 dB with the default and 1.6 dB with (20, 35), and four to five times as much at 10 degrees. ``None`` leaves these electrons out.

    ``activity``: F10.7 as in :func:`solar_flux`; MAVEN measured in years with few spots, about 75. The peak grows with its power 0.26
    and the lower layer with 0.46 (Fox and Yeager, Icarus 200, 2009): 200 gives 29 and 57 % more electrons there.

    Collisions: those of Schunk and Nagy (*Ionospheres*) for carbon dioxide. A later study of 3 to 5 MHz found measured absorption and
    models apart by a factor of 3.7 (Harada et al., Space Weather 2023): trust the absorption in dB only within that factor."""
    if (time, season) not in _LAYERS:
        raise ValueError('time is "morning" or "evening", season "near" or "far"')
    h = np.arange(0.0, 500e3 + 1, 500.0)
    n = np.zeros(len(h))
    if zenith_angle < 110:
        peaks, shapes = [], []
        for (peak, z0, k, scale), grows in zip(_LAYERS[time, season], (0.26, 0.46)):
            ch = max(_chapman(float(zenith_angle), (3389.5 + z0) / scale), 1.0)
            peaks.append((peak * (activity / 75.0) ** grows * ch ** -k, z0 + scale * math.log(ch)))
            shapes.append((peaks[-1][1], scale))
        # each layer reaches into the peak of the other: both together have to give what was measured there
        each = np.array([[float(_layer(1e3 * z, *q)) for q in shapes] for _, z in peaks])
        n = np.sum([a * _layer(h, *q) for a, q in zip(np.linalg.solve(each, [v for v, _ in peaks]), shapes)], 0)
    n = np.maximum(n, 5e9 * _layer(h, 160.0, 12.0))
    air, t = _air_density(h)
    nu = 3.68e-8 * air * 1e-6 * (1 + 4.1e-11 * np.abs(4500 - t) ** 2.93)             # 1/s, density in 1/cm3
    if storm:
        extra = 1e10 * _layer(h, 90.0, 14.0)
        if deep is not None:
            even = np.where((h >= 1e3 * deep[0]) & (h <= 1e3 * deep[1]), 1e8, 0.0)
            seen, per = (Ionosphere(h, q, nu, 3389.5e3).loss_db(20e6) for q in (extra, even))
            extra = extra + even * max(9.5 - seen, 0.0) / per
        n = n + storm * extra
    what = "night" if zenith_angle >= 105 else "day"
    return Ionosphere(h, n, nu, 3389.5e3, f"Mars, {what}" + (f", storm {storm:g}" if storm else ""))


def mars_rotation(fc, lat, lon, elevation_deg=90.0, azimuth_deg=0.0, ionosphere=None) -> float:
    """Turn in degrees of a linear wave on its straight way from a satellite to a place on Mars, by the electrons and the magnetic rock
    (:func:`propagon.planets.mars_field`) that it passes. ``ionosphere``: from :func:`mars_ionosphere`, by default a day with the Sun 45 degrees high.

    Way up and way down turn to the same side as seen along the field: a wave that comes back by the same way has turned twice as much. Two linear
    antennas lose ``-20 log10 |cos(turn)|`` dB; circular ones, which all relays of Mars use, lose nothing. With the Sun straight above the turn stays below
    0.25 degrees at 400 MHz even over the strongest rock, and a wave of 20 MHz straight up turns by 48 degrees there. The formula needs a frequency far above the critical one."""
    from .planets import mars_field, travel
    io = mars_ionosphere(45.0) if ionosphere is None else ionosphere
    on = np.flatnonzero(io.density > 1e-3 * io.density.max())
    on = on[::max(len(on) // 200, 1)]
    h, el = io.height[on], math.radians(elevation_deg)
    over = np.arccos(np.clip(io.radius * math.cos(el) / (io.radius + h), -1, 1)) - el         # angle at the middle of Mars between the place and each point
    la, lo = travel("mars", (lat, lon), azimuth_deg, over * io.radius)
    b = mars_field(la, lo, h)
    ahead = np.radians(np.broadcast_to(np.asarray(azimuth_deg, float), h.shape)) if elevation_deg > 89.99 else _ahead(lat, lon, la, lo, azimuth_deg)
    up = el + over
    along = np.cos(up) * (np.cos(ahead) * b[:, 0] + np.sin(ahead) * b[:, 1]) - np.sin(up) * b[:, 2]
    step = np.gradient(h) / np.sin(up)
    return float(faraday_rotation(fc, 1.0, np.sum(io.density[on] * along * step)))


def _ahead(lat, lon, la, lo, azimuth_deg):
    """Direction in radians from north over east in which a great circle passes the points ``la``, ``lo``."""
    a, b, dl = np.radians(lat), np.radians(la), np.radians(lon - lo)
    back = np.arctan2(np.sin(dl) * np.cos(a), np.cos(b) * np.sin(a) - np.sin(b) * np.cos(a) * np.cos(dl))
    return np.where(np.hypot(la - lat, (lo - lon + 180) % 360 - 180) < 1e-9, math.radians(azimuth_deg), back + math.pi)


def moon_ionosphere(peak: float = 3e8, scale: float = 15e3) -> Ionosphere:
    """Electrons over the sunlit Moon: ``peak`` per m3 at the ground, falling to 1/e over ``scale`` m.

    3e8 is what 4 % of the measurements of the Kaguya orbiter agree with (Imamura et al. 2012); the others saw nothing, and
    theory expects 1e6 to 1e7. At 3e8 only waves below 0.16 MHz are turned back. Recommendation ITU-R P.2170-0 (2025)
    gives about 220 kHz as the most at the ground, which is ``peak=6e8``, and treats the Moon's surroundings as free space above it."""
    h = np.arange(0.0, 150e3 + 1, 250.0)
    return Ionosphere(h, peak * np.exp(-h / scale), np.zeros(len(h)), 1737.4e3, "Moon, day")
