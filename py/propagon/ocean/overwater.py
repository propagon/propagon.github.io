"""Radio over the waves: from the coast to a ship, between ships, and past the horizon in the damp air above the sea.

* air: refractivity after Recommendation ITU-R P.453-14. Over the sea the damp lowest metres bend waves down and can carry them far beyond the
  horizon (evaporation duct). Its height comes from the temperatures, the humidity and the wind through the profiles of Monin and Obukhov, with
  the roughness of the sea after COARE 3.0 (Fairall et al., J. Climate 16, 571, 2003) and the stability functions of Businger and Dyer;
* sea: Fresnel's reflection from sea water (ITU-R P.527-6), weakened by waves after Miller, Brown and Vegh (1984);
* wave: the parabolic equation over the round Earth, in Fourier steps with the sea as an impedance (discrete mixed transform of Dockery and
  Kuttler, IEEE Trans. Antennas Propagat. 44, 1592, 1996). Close to the mast, where the angles are steep, two rays;
* ship: it follows the waves that are longer than itself, up and down, and tilts with them.

Limits: the same air and sea on the whole way, no reflection from ships, cranes and coasts, no spray, and between 30 MHz and some 40 GHz. The mean
signal only; around it the signal of a real link swings, see :meth:`SeaRadio.on_ship`.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .water import permittivity
from .waves import G, Waves, roughness_factor, significant_height

__all__ = ["refractivity", "duct_height", "Air", "SeaRadio", "ship_motion"]

EARTH = 6.371e6


def refractivity(temperature, humidity, pressure: float = 1013.25, salt: bool = False):
    """Refractivity of the air in N-units (P.453-14 equations (6), (8) and (9)) from the temperature in degrees Celsius, the relative ``humidity`` in percent and
    the pressure in hPa. ``salt``: air that touches sea water, whose vapour pressure is 2 percent lower."""
    t = np.asarray(temperature, float)
    e = _vapour(t, pressure) * np.asarray(humidity, float) / 100 * (0.98 if salt else 1.0)
    k = t + 273.15
    return 77.6 * (pressure - e) / k + 72 * e / k + 3.75e5 * e / k ** 2


def _vapour(t, pressure):
    """Pressure of water vapour above water when the air can hold no more, in hPa."""
    return (1 + 1e-4 * (7.2 + pressure * (0.0320 + 5.9e-6 * t ** 2))) * 6.1121 * np.exp((18.678 - t / 234.5) * t / (t + 257.14))


def _profile(air, humidity, water, wind, height, pressure):
    """Temperature and vapour pressure over height above the sea, from one measurement at ``height``."""
    wind, es = max(wind, 0.5), 0.98 * _vapour(water, pressure)
    e = _vapour(air, pressure) * humidity / 100
    q, qs = 0.622 * e / (pressure - 0.378 * e), 0.622 * es / (pressure - 0.378 * es)
    kelvin, dt, dq = air + 273.15, air + 0.0098 * height - water, q - qs
    kappa, z0, zt, back = 0.4, 1e-4, 1e-4, 0.0                                           # back: 1 / length of Obukhov

    def heat(x):
        return -5 * x if x >= 0 else 2 * math.log((1 + math.sqrt(1 - 16 * x)) / 2)

    def drag(x):
        if x >= 0:
            return -5 * x
        y = (1 - 16 * x) ** 0.25
        return 2 * math.log((1 + y) / 2) + math.log((1 + y * y) / 2) - 2 * math.atan(y) + math.pi / 2

    for _ in range(40):
        gust = wind
        us = kappa * gust / max(math.log(height / z0) - drag(height * back), 1.0)
        ts, hs = (kappa * v / max(math.log(height / zt) - heat(height * back), 1.0) for v in (dt, dq))
        charnock = min(max(0.011 + 0.007 * (wind - 10) / 8, 0.011), 0.018)
        z0 = charnock * us ** 2 / G + 0.11 * 1.5e-5 / us
        zt = min(1.1e-4, 5.5e-5 * (z0 * us / 1.5e-5) ** -0.6)
        new = kappa * G / kelvin * (ts + 0.61 * kelvin * hs) / us ** 2
        back = 0.5 * back + 0.5 * min(max(new, -5 / height), 1 / height)

    def at(z):
        z = np.asarray(z, float)
        shape = np.array([math.log(v / zt) - heat(v * back) for v in np.maximum(z, zt).ravel()]).reshape(z.shape) / kappa
        t, s = water + ts * shape - 0.0098 * z, qs + hs * shape
        p = pressure - 0.12 * z
        return t, s * p / (0.622 + 0.378 * s), p
    return at


def duct_height(air: float, humidity: float, water: float, wind: float, height: float = 10.0, pressure: float = 1013.25) -> float:
    """Height in m up to which the damp air above the sea bends waves down more than the Earth curves.

    ``air`` in degrees Celsius, relative ``humidity`` in percent and ``wind`` in m/s at ``height``, ``water``: temperature of the surface. 0: no such layer;
    values above 40 m are cut there, since the profile no longer holds."""
    z = np.geomspace(0.05, 40, 400)
    t, e, p = _profile(air, humidity, water, wind, height, pressure)(z)
    k = t + 273.15
    m = 77.6 * (p - e) / k + 72 * e / k + 3.75e5 * e / k ** 2 + 0.157 * z
    grows = np.diff(m) > 0
    return 0.0 if grows[0] and grows.all() else 40.0 if not grows[-1] else float(z[np.nonzero(~grows)[0].max() + 1])


@dataclasses.dataclass(frozen=True)
class Air:
    """How the air bends waves. ``gradient``: change of the refractivity in N-units per km above the lowest metres, -39 in ordinary air (the Earth then looks
    4/3 as large). ``duct``: height of the evaporation duct in m, with the profile ``0.125 (z - duct ln((z + z0) / z0))`` for neutral air."""

    gradient: float = -39.0
    duct: float = 0.0

    def modified(self, z):
        """Modified refractivity over height, in M-units, counted from the surface."""
        z = np.asarray(z, float)
        slope = self.gradient / 1e3 + 1e6 / EARTH
        return slope * z - 0.125 * self.duct * np.log(np.minimum(z, 60.0 + self.duct) / 1.5e-4 + 1)

    @property
    def radius(self) -> float:
        """Radius in m of the Earth on which waves would run straight, without the duct."""
        return 1e6 / max(self.gradient / 1e3 + 1e6 / EARTH, 1e-3)


class SeaRadio:
    """Radio field over the sea from an antenna at ``height`` in m.

    ``wind`` in m/s raises waves; ``wave_height`` (significant, in m) replaces their height. ``temperature`` and ``salinity``: of the water. ``air``: see
    :class:`Air`; a number is the height of the evaporation duct. ``pol``: "V" or "H"."""

    def __init__(self, fc: float, height: float, wind: float = 5.0, wave_height: float | None = None, temperature: float = 15.0, salinity: float = 35.0,
                 air: Air | float = 0.0, pol: str = "V"):
        if pol not in ("V", "H"):
            raise ValueError("pol must be 'V' or 'H'")
        if height <= 0:
            raise ValueError("the antenna must stand above the sea")
        self.fc, self.height, self.wind, self.pol = float(fc), float(height), wind, pol
        self.wave_height = significant_height(wind) if wave_height is None else wave_height
        self.air = air if isinstance(air, Air) else Air(duct=float(air))
        self.eps = complex(permittivity(fc, temperature, salinity))
        self.k = 2 * math.pi * fc / 299792458.0

    def reflection(self, grazing):
        """Mean reflection of the sea at the ``grazing`` angle in radians."""
        s = np.sin(np.asarray(grazing, float))
        root = np.sqrt(self.eps - 1 + s ** 2)
        g = (self.eps * s - root) / (self.eps * s + root) if self.pol == "V" else (s - root) / (s + root)
        return g * roughness_factor(self.fc, grazing, self.wave_height)

    def _mirror(self, d, h):
        """Ground ranges, grazing angle and heights over the plane that touches the Earth at the point of reflection."""
        a, h1 = self.air.radius, self.height
        d, h = np.broadcast_arrays(np.asarray(d, float), np.asarray(h, float))
        lo, hi = np.zeros(d.shape), d.astype(float)
        for _ in range(60):                                                              # the same angle on both sides
            x = (lo + hi) / 2
            left = (h1 - x * x / (2 * a)) / np.maximum(x, 1e-9) > (h - (d - x) ** 2 / (2 * a)) / np.maximum(d - x, 1e-9)
            lo, hi = np.where(left, x, lo), np.where(left, hi, x)
        x = (lo + hi) / 2
        return x, d - x, np.arctan2(h1 - x * x / (2 * a), np.maximum(x, 1e-9)), h1 - x * x / (2 * a), h - (d - x) ** 2 / (2 * a)

    def _two_rays(self, d, h):
        """Field over that in empty space, from the straight and the reflected ray."""
        d1, d2, g, a, b = self._mirror(d, h)
        dist = d1 + d2
        more = np.hypot(dist, a + b) - np.hypot(dist, a - b)
        spread = 1 / np.sqrt(1 + 2 * d1 * d2 / (self.air.radius * dist * np.maximum(np.sin(g), 1e-6)))
        return np.where(g > 0, 1 + self.reflection(np.maximum(g, 1e-6)) * spread * np.exp(-1j * self.k * more), 0.0)

    def _march(self, far, tall, step):
        """Field over that in empty space on a grid: distances, heights, values."""
        lam = 2 * math.pi / self.k
        beyond = max(far - self.horizon, 0.0) ** 2 / (2 * self.air.radius)               # height at which the straight wave passes the last point
        room = 2 * (max(6 * tall, 6 * self.air.duct, 60 * lam, 4 * (lam ** 2 * self.air.radius / math.pi ** 2) ** (1 / 3)) + beyond)
        # an angle that brings both antennas into sight of the sea after the first tenth of the way or after some kilometres
        steep = min(max(1.5 * (self.height + tall) / max(0.04 * far, 400.0), 4 * lam / room, math.radians(1.0)), math.radians(12))
        dz = lam / (4 * math.sin(steep))                                                 # half of what these angles need, else noise fills deep shadows
        n = 2 ** int(math.ceil(math.log2(max(room / dz, 128))))
        z = np.arange(n + 1) * dz
        if step is None:
            step = min(max(far / 1000, 20.0), 200.0)
        count = int(math.ceil(far / step)) + 1
        p2 = (math.pi * np.concatenate([np.arange(n + 1), np.arange(-n + 1, 0)]) / (n * dz)) ** 2
        run = np.exp(1j * p2 * step / (2 * self.k))
        bend = np.exp(-1j * self.k * self.air.modified(z) * 1e-6 * step)
        fade = np.ones(n + 1)
        top = z > z[-1] / 2
        fade[top] = np.cos(np.pi / 2 * (z[top] / z[-1] - 0.5) * 2) ** (0.02 * step / max(step, 50.0) + 0.05)
        wide = 2 / (self.k * math.sin(0.6 * steep))                                      # beam of the start, falls by 8.7 dB at 0.6 of the steepest angle
        ones = np.ones(n + 1)
        ones[0] = ones[-1] = 0.5
        # the angle of the wave at the sea: from the geometry, and at least that of a wave held by the curved Earth
        least = (lam / (math.pi * self.air.radius)) ** (1 / 3) * 0.6
        x = np.arange(count) * step
        angle = np.maximum(np.arctan2(self.height + tall / 2, np.maximum(x, 1.0)), least)
        level = np.geomspace(least, max(angle.max(), least * 1.01), 24)
        which = np.abs(np.log(angle[:, None] / level)).argmin(1)
        which = np.minimum(which, int(np.abs(np.log(level / min(steep, level[-1]))).argmin()))

        def impedance(g):
            gamma = complex(self.reflection(g))
            return -1j * self.k * math.sin(g) * (1 - gamma) / (1 + gamma)
        # the beam of the antenna and its image, in which every angle has its own reflection
        alpha, p = impedance(level[which[0]]), 2 * math.pi * np.fft.fftfreq(2 * n, dz)
        s = 1j * np.sin(p * dz) / dz
        image = (s + alpha) / (s - alpha) * wide * math.sqrt(math.pi) * np.exp(-(p * wide / 2) ** 2 - 1j * p * self.height)
        u = np.exp(-((z - self.height) / wide) ** 2) + np.fft.fft(image)[:n + 1] / (2 * n * dz)
        out, now, size = np.empty((count, n + 1), complex), None, 4 * n
        out[0] = u
        for i in range(1, count):
            if which[i] != now:
                now = which[i]
                alpha = impedance(level[now])
                r = np.sqrt(1 + (alpha * dz) ** 2 + 0j) - alpha * dz
                if abs(r) > 1:
                    r = -1 / r
                rm, sm = r ** np.arange(n + 1), (-r) ** np.arange(n + 1)
                fr, fs, scale = np.fft.fft(rm, size), np.fft.fft(sm, size), 2 * (1 - r * r) / ((1 + r * r) * (1 - r ** (2 * n)))
                lift = np.exp(-1j * step / (2 * self.k) * (np.log(r) / dz) ** 2)         # the wave bound to the surface
            c1 = scale * np.sum(ones * u * rm) * lift
            w = np.zeros(2 * n, complex)
            w[1:n] = (u[2:] - u[:-2]) / (2 * dz) + alpha * u[1:-1]
            w[n + 1:] = -w[1:n][::-1]
            w = np.fft.ifft(np.fft.fft(w) * run)[:n + 1]
            w[0] = w[-1] = 0
            y = np.fft.ifft(np.fft.fft(2 * dz * w, size) * fr)[:n + 1]                   # y(m) = r y(m-1) + 2 dz w(m)
            v = y[:n][::-1]                                                              # then downward: u(m) = r (y(m) - u(m+1))
            q = np.zeros(n + 1, complex)
            q[1:] = r * v
            u = np.fft.ifft(np.fft.fft(q, size) * fs)[:n + 1][::-1]
            u = u + (c1 - scale * np.sum(ones * u * rm)) * rm
            u = u - scale * np.sum(ones * u[::-1] * sm) * sm[::-1]                       # its twin at the upper edge, where nothing arrives
            u = u * bend * fade
            out[i] = u
        empty = wide * np.sqrt(self.k / (2 * np.maximum(x, step)))                       # field of the same beam without a sea
        return x, z, out / empty[:, None], steep

    def factor(self, distances, heights, step: float | None = None):
        """Complex field over that in empty space (distances, heights)."""
        d, h = np.atleast_1d(np.asarray(distances, float)), np.atleast_1d(np.asarray(heights, float))
        if (d <= 0).any() or (h <= 0).any():
            raise ValueError("distances and heights must be above 0")
        x, z, u, steep = self._march(float(d.max()), float(max(h.max(), self.height)), step)
        i = np.clip(np.searchsorted(x, d) - 1, 0, len(x) - 2)
        t = ((d - x[i]) / (x[i + 1] - x[i]))[:, None]
        j = np.clip((h / (z[1] - z[0])).astype(int), 0, len(z) - 2)
        s = (h - z[j]) / (z[1] - z[0])
        rows = [u[k][:, j] * (1 - s) + u[k][:, j + 1] * s for k in (i, i + 1)]
        size = np.abs(rows[0]) * (1 - t) + np.abs(rows[1]) * t
        mix = rows[0] * (1 - t) + rows[1] * t
        out = np.where(np.abs(mix) > 1e-30, mix / np.maximum(np.abs(mix), 1e-30) * size, 0)
        near = (h[None] + self.height) / d[:, None] > 0.5 * steep                        # too steep for the parabolic equation
        if near.any():
            out = np.where(near, self._two_rays(d[:, None], h[None]), out)
        return out

    def loss_db(self, distances, heights, step: float | None = None):
        """Loss between antennas without gain, in dB (distances, heights); single numbers give a number."""
        d = np.atleast_1d(np.asarray(distances, float))
        f = np.abs(self.factor(d, heights, step))
        out = 20 * np.log10(2 * self.k * d)[:, None] - 20 * np.log10(np.maximum(f, 1e-15))
        out = out[:, 0] if np.ndim(heights) == 0 else out
        return out[0] if np.ndim(distances) == 0 else out

    @property
    def horizon(self) -> float:
        """Distance in m at which the mast sees the surface of the sea vanish."""
        return math.sqrt(2 * self.air.radius * self.height)

    def on_ship(self, distance: float, height: float, times, length: float = 40.0, beam: float = 10.0, direction: float = 45.0, bearing: float = 0.0,
                beamwidth: float | None = None, offset: float = 0.0, seed=0, **motion):
        """Gain in dB over ``times`` in s of an antenna on a ship that rides the waves, ``height`` in m above the calm sea.

        ``length`` and ``beam`` of the ship in m, ``direction``: from which the waves come and ``bearing``: where the mast on land lies, both in degrees from the
        bow, ``beamwidth``: of the antenna up and down in degrees (without it: the tilt costs polarisation only), ``offset``: how far before the middle
        of the ship the antenna stands in m, ``motion``: more for :func:`ship_motion`."""
        t = np.asarray(times, float)
        m = ship_motion(Waves(self.wind, seed, height=self.wave_height), t, length, beam, direction, **motion)
        h = np.maximum(height + m["heave"] + offset * np.sin(np.radians(m["pitch"])), 0.2)
        grid = np.linspace(max(h.min() - 0.1, 0.1), h.max() + 0.1, 60)
        f = self.factor(distance, grid)[0]
        level = 20 * np.log10(np.maximum(np.abs(np.interp(h, grid, f.real) + 1j * np.interp(h, grid, f.imag)), 1e-9)) - 20 * math.log10(2 * self.k * distance)
        level += 20 * np.log10(np.maximum(np.cos(np.radians(m["pitch"])) * np.cos(np.radians(m["roll"])), 0.05))
        if beamwidth:
            b = math.radians(bearing)
            level -= np.minimum(12 * ((m["pitch"] * math.cos(b) + m["roll"] * math.sin(b)) / beamwidth) ** 2, 25.0)
        return level


def ship_motion(waves: Waves, times, length: float = 40.0, beam: float = 10.0, direction: float = 0.0, roll_period: float | None = None,
                pitch_period: float | None = None, damping: float = 0.1) -> dict:
    """``heave`` in m, ``pitch`` and ``roll`` in degrees of a ship that floats on ``waves``, which come over the bow (``direction`` 0) or from the side (90).

    The mean height and the mean slope of the water under a box of ``length`` and ``beam`` drive it, thus waves shorter than the ship hardly move it. Roll and
    pitch answer like a damped swing with their own periods in s: by default ``0.8 beam / sqrt(GM)`` for the roll, with the metacentric height ``GM`` taken as a
    tenth of the beam, and half of that for the pitch. ``damping``: over the critical one. These defaults are rough; put in the periods of your ship.
    Its speed through the waves is left out."""
    t = np.asarray(times, float)
    turn = waves.angle - math.radians(direction)
    kx, ky = waves.k * np.cos(turn) * length / 2, waves.k * np.sin(turn) * beam / 2
    own = 0.8 * beam / math.sqrt(0.1 * beam) if roll_period is None else roll_period

    def mean(x):
        return np.sinc(x / np.pi)

    def slope(x):                                                                        # slope of the best line through a wave under the ship
        x = np.where(np.abs(x) < 1e-3, 1e-3, x)
        return 3 * (np.sin(x) - x * np.cos(x)) / x ** 3

    def swing(period, strength):
        q = waves.omega * period / (2 * math.pi)
        return 1 / (1 - q ** 2 + 2j * strength * q)
    a = waves.amplitude * np.exp(1j * (waves.phase - np.outer(t, waves.omega)))
    heave = (a * mean(kx) * mean(ky)).real.sum(1)
    nod = np.conj(swing(own / 2 if pitch_period is None else pitch_period, max(3 * damping, 0.3)))
    pitch = (1j * a * waves.k * np.cos(turn) * slope(kx) * mean(ky) * nod).real.sum(1)
    roll = (1j * a * waves.k * np.sin(turn) * slope(ky) * mean(kx) * np.conj(swing(own, damping))).real.sum(1)
    return dict(heave=heave, pitch=np.degrees(np.arctan(pitch)), roll=np.degrees(np.arctan(roll)))
