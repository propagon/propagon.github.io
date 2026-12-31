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
  energy from the wave. This stops short waves (3 to 20 MHz) for days, and falls with the square of the frequency:
  at 400 MHz it is a fraction of a dB. On the Moon there is no air and no absorption.
* **Turbulence of the solar wind.** Near the Sun the line to Earth passes through irregular plasma, and the signal
  fades and spreads. That is the reason for the radio pause every 26 months when Mars goes behind the Sun.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

__all__ = ["BURSTS", "solar_flux", "burst_flux", "disc_noise", "sun_noise", "corona_density", "corona_electrons", "plasma_delay", "faraday_rotation",
           "scintillation", "rician_factor", "fade_margin", "spectral_broadening", "conjunction_fading", "Ionosphere", "mars_ionosphere", "moon_ionosphere"]

C, _E, _ME, _EPS0, _KB = 299792458.0, 1.602176634e-19, 9.1093837e-31, 8.8541878128e-12, 1.380649e-23
AU, SUN_RADIUS = 1.495978707e11, 6.957e8

# ---- the Sun as a source of noise ------------------------------------------------------
# Quiet Sun without spots, seen from 1 au: MHz and solar flux units (1e-22 W/m2/Hz), means of the NGDC network
# in 2006 to 2009 (Tan et al., Astrophys. J. 808:61, 2015, Table 3).
_QUIET = np.array([(245, 11), (410, 27), (610, 35), (1415, 55), (2695, 67), (2800, 69), (4995, 118), (8800, 220), (15400, 519)], float)
# Largest measured bursts: solar flux units at a frequency in Hz
BURSTS = {"2006-12-06": (1.0e6, 1.405e9), "2015-11-04": (1.6e5, 1.06e9)}


def solar_flux(fc, distance=AU):
    """Flux of the Sun without spots or bursts in solar flux units (1e-22 W/m2/Hz) at ``distance`` m.

    Measured from 245 MHz to 15.4 GHz; above, the disc keeps the temperature that it has at 15.4 GHz (10,500 K),
    below, the last slope goes on. In years with many sunspots the flux at 2.8 GHz is up to four times higher."""
    f = np.asarray(fc, float) / 1e6
    lf, lq = np.log(_QUIET[:, 0]), np.log(_QUIET[:, 1])
    x = np.log(f)
    s = np.interp(x, lf, lq)
    s = np.where(x > lf[-1], lq[-1] + 2 * (x - lf[-1]), np.where(x < lf[0], lq[0] + (lq[1] - lq[0]) / (lf[1] - lf[0]) * (x - lf[0]), s))
    out = np.exp(s) * (AU / np.asarray(distance, float)) ** 2
    return float(out) if out.ndim == 0 else out


def burst_flux(years: float) -> float:
    """Peak in solar flux units near 1.4 GHz, at 1 au, of the burst that comes once in ``years``.

    From 3.2 million units once in 100 years and a distribution with exponent -1.815 (Giersch et al. 2017, in Cliver
    et al., arXiv:2205.09265). The other large study (Nita et al. 2002) gives four times as much for 100 years.
    Bursts are weaker at higher frequencies: at 8.8 GHz the greatest ones were about ten times weaker."""
    return 3.2e6 * (years / 100) ** (1 / 0.815)


def _pattern(gain, fc, size, theta):
    """Gain (linear) of an antenna at ``theta`` degrees from its axis: an even round dish near the axis, and beyond its first
    side lobes 26 - 25 log10(theta) dBi. That is the envelope of ITU-R S.465 less 6 dB, because noise adds up over peaks and gaps of
    the side lobes. With it the noise of the quiet Sun in a 34 m dish follows the measurements at DSS-13 (DSN handbook 810-005,
    module 105, eqs. 10 and 11) from 0.35 to 3 degrees. Antennas below 10 dBi: the same in all directions."""
    g0, th = 10 ** (gain / 10), np.asarray(theta, float)
    if gain < 10:
        return np.full(th.shape, g0)
    size = size or C / fc / math.pi * math.sqrt(g0 / 0.6)
    u = math.pi * size * fc / C * np.sin(np.radians(np.minimum(th, 90.0)))
    main = g0 * np.exp(-(u / 2.0) ** 2 * 1.02)                                    # half the power at u = 1.62, as an even dish
    far = np.maximum(10 ** 2.6 * np.maximum(th, 1e-3) ** -2.5, 0.1)
    far = np.minimum(np.where(th < 28, far, 0.1), g0 * 10 ** -1.76)               # below the first side lobe of an even dish
    return np.where(u < 2.0, main, np.maximum(main, far))


def disc_noise(fc, gain_dbi, offset_deg, temperature, radius_deg, diameter=None):
    """Noise in K that an antenna picks up from a warm disc in the sky (Sun, Moon, Mars) of ``temperature`` K and
    ``radius_deg`` degrees whose centre is ``offset_deg`` from the axis. ``diameter`` of the dish in m, if known."""
    edges = np.linspace(0, 1, 41)
    rho = 0.5 * (edges[1:] + edges[:-1])
    phi = (np.arange(48) + 0.5) * 2 * math.pi / 48
    x = offset_deg + radius_deg * rho[:, None] * np.cos(phi)
    y = radius_deg * rho[:, None] * np.sin(phi)
    g = _pattern(gain_dbi, fc, diameter, np.hypot(x, y)).mean(1)
    omega = 2 * math.pi * (1 - math.cos(math.radians(radius_deg)))
    return float(temperature * min(omega / (4 * math.pi) * np.sum(g * np.diff(edges ** 2)), 1.0))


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
    the way: 2.36e4 N B / f^2 rad. Mars has no global field; over magnetic rock there are 1e-7 to 1e-6 T at 150 km."""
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
    8.4 and 32 GHz; between and beyond these two bands the index is interpolated in the logarithm of the frequency, which
    is our own choice. Beyond 4 degrees it falls with the power -1.6 of the angle. A storm of the Sun can double it."""
    f = np.log(np.clip(np.asarray(fc, float), 1e9, 5e10))
    (fx, x), (fk, k) = _INDEX.items()
    w = (f - math.log(fx)) / math.log(fk / fx)
    turn = np.exp(np.log(x[4]) + w * math.log(k[4] / x[4]))                        # where the fading saturates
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


def fade_margin(m: float, outage: float = 0.01) -> float:
    """dB by which the power falls below its mean during the share ``outage`` of the time, for a scintillation index ``m``."""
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


def spectral_broadening(fc, sun_angle):
    """Width in Hz that holds half of the power of a carrier after its way past the Sun, a rough upper value.

    From four numbers of the DSN handbook (module 106): at 8.4 GHz 14 Hz at 0.6 degrees, 2 Hz at 1 degree and 1 Hz at 2 degrees;
    at 32 GHz 2 Hz at 0.6 degrees. In between straight lines in logarithms."""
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


def mars_ionosphere(zenith_angle: float = 45.0, time: str = "morning", season: str = "near", storm: float = 0.0) -> Ionosphere:
    """The ionosphere of Mars.

    ``zenith_angle``: of the Sun in degrees, 0 at noon under the Sun, above about 100 night. ``time``: ``"morning"`` or
    ``"evening"``; ``season``: ``"near"`` or ``"far"`` from the Sun. Two layers by the theory of Chapman with the peaks that MAVEN
    measured. At night a thin layer of 5e9 electrons per m3 at 160 km, about what the Viking orbiters measured (Zhang et al.
    1990). The real one changes from night to night and is often too weak to be seen.

    ``storm``: energetic particles from the Sun. 1 stands for September 2017, when the radar of Mars Express at 3 to 5 MHz was blind
    for 10 days: a layer of 1e10 electrons per m3 at 90 km that reaches down to 60 km (Sanchez-Cano et al., J. Geophys. Res. Space
    Phys. 124, 2019). The other values scale its density. It lies over the whole planet, day and night.

    Collisions: those of Schunk and Nagy (*Ionospheres*) for carbon dioxide. A later study of 3 to 5 MHz found measured absorption and
    models apart by a factor of 3.7 (Harada et al., Space Weather 2023): trust the absorption in dB only within that factor."""
    if (time, season) not in _LAYERS:
        raise ValueError('time is "morning" or "evening", season "near" or "far"')
    h = np.arange(0.0, 500e3 + 1, 500.0)
    n = np.zeros(len(h))
    if zenith_angle < 110:
        for peak, z0, k, scale in _LAYERS[time, season]:
            ch = max(_chapman(float(zenith_angle), (3389.5 + z0) / scale), 1.0)
            y = (h / 1e3 - z0 - scale * math.log(ch)) / scale
            n += peak * ch ** -k * np.exp(0.5 * (1 - y - np.exp(np.minimum(-y, 50.0))))
    y = (h / 1e3 - 160) / 12.0
    n = np.maximum(n, 5e9 * np.exp(0.5 * (1 - y - np.exp(np.minimum(-y, 50.0)))))
    if storm:
        y = (h / 1e3 - 90) / 14.0
        n = n + storm * 1e10 * np.exp(0.5 * (1 - y - np.exp(np.minimum(-y, 50.0))))
    air, t = _air_density(h)
    nu = 3.68e-8 * air * 1e-6 * (1 + 4.1e-11 * np.abs(4500 - t) ** 2.93)             # 1/s, density in 1/cm3
    what = "night" if zenith_angle >= 105 else "day"
    return Ionosphere(h, n, nu, 3389.5e3, f"Mars, {what}" + (f", storm {storm:g}" if storm else ""))


def moon_ionosphere(peak: float = 3e8, scale: float = 15e3) -> Ionosphere:
    """Electrons over the sunlit Moon: ``peak`` per m3 at the ground, falling to 1/e over ``scale`` m.

    3e8 is what 4 % of the measurements of the Kaguya orbiter agree with (Imamura et al. 2012); the others saw nothing, and
    theory expects 1e6 to 1e7. At 3e8 only waves below 0.16 MHz are turned back. Recommendation ITU-R P.2170-0 (2025)
    gives about 220 kHz as the most at the ground, which is ``peak=6e8``, and treats the Moon's surroundings as free space above it."""
    h = np.arange(0.0, 150e3 + 1, 250.0)
    return Ionosphere(h, peak * np.exp(-h / scale), np.zeros(len(h)), 1737.4e3, "Moon, day")
