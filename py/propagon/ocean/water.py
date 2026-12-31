"""Sea water: speed of sound, density, absorption of sound, conductivity and permittivity, and columns of water.

* speed of sound: Chen and Millero (1977) as in UNESCO Technical Papers in Marine Science 44 (Fofonoff and Millard, 1983), for
  0 to 40 g/kg of salt, 0 to 40 degrees Celsius and 0 to 10,000 m; pressure from depth and latitude after the same report;
* density at the surface: the equation of state of 1980 (same report);
* absorption of sound: Francois and Garrison, J. Acoust. Soc. Am. 72, 896 and 1879 (1982), 200 Hz to 1 MHz; Thorp's short formula;
* permittivity and conductivity: Recommendation ITU-R P.527-6 (09/2021), section 5.1.2, up to 1,000 GHz.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from ..dielectrics import _debye

__all__ = ["sound_speed", "density", "absorption", "thorp", "conductivity", "permittivity", "pressure", "WaterColumn", "munk"]


def pressure(depth, latitude: float = 45.0):
    """Pressure of the water in bar at a ``depth`` in m, without the air on top."""
    z = np.asarray(depth, float)
    x = np.sin(np.radians(latitude)) ** 2
    g = 9.780318 * (1 + (5.2788e-3 + 2.36e-5 * x) * x)
    p = z                                                                 # decibar; the report gives depth from pressure
    for _ in range(4):
        q = (((-1.82e-15 * p + 2.279e-10) * p - 2.2512e-5) * p + 9.72659) * p
        d = q / (g + 1.092e-6 * p)
        p = p + (z - d) * 1.01
    return p / 10


def sound_speed(temperature, salinity=35.0, depth=0.0, latitude: float = 45.0):
    """Speed of sound in m/s from the temperature in degrees Celsius, the salt in g/kg and the depth in m."""
    t, s, p = np.asarray(temperature, float), np.maximum(np.asarray(salinity, float), 0.0), pressure(depth, latitude)
    cw = (((((3.1464e-9 * t - 1.47800e-6) * t + 3.3420e-4) * t - 5.80852e-2) * t + 5.03711) * t + 1402.388
          + ((((-6.1185e-10 * t + 1.3621e-7) * t - 8.1788e-6) * t + 6.8982e-4) * t + 0.153563) * p
          + ((((1.0405e-12 * t - 2.5335e-10) * t + 2.5974e-8) * t - 1.7107e-6) * t + 3.1260e-5) * p ** 2
          + ((-2.3643e-12 * t + 3.8504e-10) * t - 9.7729e-9) * p ** 3)
    a = ((((-3.21e-8 * t + 2.006e-6) * t + 7.164e-5) * t - 1.262e-2) * t + 1.389
         + ((((-2.0122e-10 * t + 1.0507e-8) * t - 6.4885e-8) * t - 1.2580e-5) * t + 9.4742e-5) * p
         + (((7.988e-12 * t - 1.6002e-10) * t + 9.1041e-9) * t - 3.9064e-7) * p ** 2
         + ((-3.389e-13 * t + 6.649e-12) * t + 1.100e-10) * p ** 3)
    b = -1.922e-2 - 4.42e-5 * t + (7.3637e-5 + 1.7945e-7 * t) * p
    d = 1.727e-3 - 7.9836e-6 * p
    return cw + a * s + b * s ** 1.5 + d * s ** 2


def density(temperature=10.0, salinity=35.0):
    """Density of water at the surface in kg/m3."""
    t, s = np.asarray(temperature, float), np.maximum(np.asarray(salinity, float), 0.0)
    w = ((((6.536332e-9 * t - 1.120083e-6) * t + 1.001685e-4) * t - 9.095290e-3) * t + 6.793952e-2) * t + 999.842594
    b = (((5.3875e-9 * t - 8.2467e-7) * t + 7.6438e-5) * t - 4.0899e-3) * t + 0.824493
    c = (-1.6546e-6 * t + 1.0227e-4) * t - 5.72466e-3
    return w + b * s + c * s ** 1.5 + 4.8314e-4 * s ** 2


def absorption(fc, temperature=10.0, salinity=35.0, depth=0.0, ph=8.0):
    """Absorption of sound in dB per km at ``fc`` in Hz: boric acid, magnesium sulphate and the water itself."""
    f, t, s, z = np.asarray(fc, float) / 1e3, np.asarray(temperature, float), np.asarray(salinity, float), np.asarray(depth, float)
    c = 1412 + 3.21 * t + 1.19 * s + 0.0167 * z
    kelvin = t + 273.0
    a1, f1 = 8.86 / c * 10 ** (0.78 * ph - 5), 2.8 * np.sqrt(s / 35) * 10 ** (4 - 1245 / kelvin)
    a2, f2 = 21.44 * s / c * (1 + 0.025 * t), 8.17 * 10 ** (8 - 1990 / kelvin) / (1 + 0.0018 * (s - 35))
    p2, p3 = 1 - 1.37e-4 * z + 6.2e-9 * z ** 2, 1 - 3.83e-5 * z + 4.9e-10 * z ** 2
    a3 = np.where(t <= 20, 4.937e-4 - 2.59e-5 * t + 9.11e-7 * t ** 2 - 1.50e-8 * t ** 3, 3.964e-4 - 1.146e-5 * t + 1.45e-7 * t ** 2 - 6.5e-10 * t ** 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        boric = np.where(f1 > 0, a1 * f1 * f ** 2 / (f1 ** 2 + f ** 2), 0.0)
    return boric + a2 * p2 * f2 * f ** 2 / (f2 ** 2 + f ** 2) + a3 * p3 * f ** 2


def thorp(fc):
    """Thorp's formula for the absorption in dB per km: 4 degrees Celsius, 1,000 m deep, below 50 kHz."""
    f2 = (np.asarray(fc, float) / 1e3) ** 2
    return 0.11 * f2 / (1 + f2) + 44 * f2 / (4100 + f2) + 2.75e-4 * f2 + 0.003


def conductivity(temperature=15.0, salinity=35.0):
    """Conductivity in S/m (P.527-6 equations (22) to (27))."""
    t, s = np.asarray(temperature, float), np.asarray(salinity, float)
    s35 = (((4.3047e-9 * t - 2.991e-6) * t + 4.738817e-4) * t + 8.607e-2) * t + 2.903602
    r15 = s * (37.5109 + 5.45216 * s + 1.4409e-2 * s ** 2) / (1004.75 + 182.283 * s + s ** 2)
    a0 = (6.9431 + 3.2841 * s - 9.9486e-2 * s ** 2) / (84.850 + 69.024 * s + s ** 2)
    a1 = 49.843 - 0.2276 * s + 0.198e-2 * s ** 2
    return s35 * r15 * (1 + a0 * (t - 15) / (a1 + t))


def permittivity(fc, temperature: float = 15.0, salinity: float = 35.0, sigma=None):
    """Complex relative permittivity ``eps' - j eps''`` (P.527-6 equations (14) to (27)). ``sigma``: a measured conductivity in S/m."""
    f, t, s = np.asarray(fc, float) / 1e9, float(temperature), float(salinity)
    es, e1, ei, f1, f2 = _debye(f, t)
    es = es * np.exp(-3.33330e-3 * s + 4.74868e-6 * s ** 2)
    f1 = f1 * (1 + s * (2.3232e-3 - 7.9208e-5 * t + 3.6764e-6 * t ** 2 + 3.5594e-7 * t ** 3 + 8.9795e-9 * t ** 4))
    e1 = e1 * np.exp(-6.28908e-3 * s + 1.76032e-4 * s ** 2 - 9.22144e-5 * t * s)
    f2 = f2 * (1 + s * (-1.99723e-2 + 1.81176e-4 * t))
    ei = ei * (1 + s * (-2.04265e-3 + 1.57883e-4 * t))
    sigma = conductivity(t, s) if sigma is None else sigma
    return ei + (es - e1) / (1 + 1j * f / f1) + (e1 - ei) / (1 + 1j * f / f2) - 18j * sigma / f


def _slopes(x, y, last=None):
    """Slopes at the points of a smooth curve: those of a cubic spline, made less steep where it would swing past its points (Hyman, SIAM J. Sci.
    Stat. Comput. 4, 645, 1983). ``last``: slope at the last point."""
    n = len(x)
    if n == 1:
        return np.zeros(1)
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    if n == 2:
        return np.array([d[0] if last is None else 1.5 * d[0] - last / 2, d[0] if last is None else last])
    a, b = np.zeros((n, n)), np.zeros(n)
    i = np.arange(1, n - 1)
    a[i, i - 1], a[i, i], a[i, i + 1] = h[1:], 2 * (h[1:] + h[:-1]), h[:-1]
    b[i] = 3 * (d[:-1] * h[1:] + d[1:] * h[:-1])
    a[0, 0], a[0, 1], b[0], a[-1, -1], a[-1, -2], b[-1] = 2, 1, 3 * d[0], 2, 1, 3 * d[-1]             # no bend at the ends
    if last is not None:
        a[-1, -2], a[-1, -1], b[-1] = 0, 1, last
    m = np.linalg.solve(a, b)
    left, right = np.concatenate([d[:1], d]), np.concatenate([d, d[-1:]])
    most = 3 * np.minimum(np.abs(left), np.abs(right))
    turn = left * right <= 0                                              # a highest or lowest point may keep a small slope
    out = np.where(turn, np.clip(m, -most, most), np.sign(left) * np.clip(np.sign(left) * m, 0, most))
    if last is not None:
        out[-1] = last
    return out


@dataclasses.dataclass
class WaterColumn:
    """Water over the depth: ``depth`` in m from the surface down, ``temperature`` in degrees Celsius, ``salinity`` in g/kg.

    ``speed`` in m/s replaces the computed speed of sound. Above the first and below the last depth, temperature and salt stay the same and the
    speed goes on with the pressure."""

    depth: np.ndarray
    temperature: np.ndarray
    salinity: np.ndarray | float = 35.0
    latitude: float = 45.0
    ph: float = 8.0
    speed: np.ndarray | None = None
    source: str = ""

    def __post_init__(self):
        self.depth = np.atleast_1d(np.asarray(self.depth, float))
        self.temperature = np.broadcast_to(np.asarray(self.temperature, float), self.depth.shape).copy()
        self.salinity = np.broadcast_to(np.asarray(self.salinity, float), self.depth.shape).copy()
        if (np.diff(self.depth) <= 0).any():
            raise ValueError("the depths must grow from the surface down")
        given = self.speed is not None
        if not given and self.depth[0] > 0:                               # up to the surface
            self.depth = np.append(0.0, self.depth)
            self.temperature, self.salinity = (np.append(v[0], v) for v in (self.temperature, self.salinity))
        self.speed = np.broadcast_to(np.asarray(self.speed, float), self.depth.shape).copy() if given else sound_speed(
            self.temperature, self.salinity, self.depth, self.latitude)
        self._slope = _slopes(self.depth, self.speed, None if given else 0.0163)
        self._below = 0.0163 if not given else float(self._slope[-1]) if len(self.depth) > 1 else 0.0

    def sound_speed(self, depth):
        """Speed of sound in m/s at any depth."""
        z = np.asarray(depth, float)
        d = self.depth
        if len(d) == 1:
            return self.speed[0] + self._below * (z - d[0])
        i = np.clip(np.searchsorted(d, z, "right") - 1, 0, len(d) - 2)
        h = d[i + 1] - d[i]
        u = np.clip((z - d[i]) / h, 0, 1)
        y = (self.speed[i] * (1 + 2 * u) * (1 - u) ** 2 + self.speed[i + 1] * u ** 2 * (3 - 2 * u)
             + h * (self._slope[i] * u * (1 - u) ** 2 - self._slope[i + 1] * u ** 2 * (1 - u)))
        return y + np.maximum(z - d[-1], 0) * self._below + np.minimum(z - d[0], 0) * self._slope[0]

    def _pieces(self, z):
        """Slopes of the speed at the upper and at the lower end of every layer between the depths ``z``, which hold all of :attr:`depth`."""
        d, top, low = self.depth, z[:-1], z[1:]
        mid, out = (top + low) / 2, np.zeros((2, len(z) - 1))
        out[:, mid > d[-1]] = self._below
        if len(d) > 1:
            out[:, mid < d[0]] = self._slope[0]
            inside = (mid > d[0]) & (mid < d[-1])
            i = np.clip(np.searchsorted(d, mid[inside], "right") - 1, 0, len(d) - 2)
            h, rise = d[i + 1] - d[i], self.speed[i + 1] - self.speed[i]
            for k, v in enumerate((top[inside], low[inside])):
                u = np.clip((v - d[i]) / h, 0, 1)
                out[k, inside] = 6 * u * (1 - u) * rise / h + self._slope[i] * (1 - 4 * u + 3 * u ** 2) + self._slope[i + 1] * (3 * u ** 2 - 2 * u)
        return out

    def at(self, depth):
        """Temperature and salinity at a depth."""
        return np.interp(depth, self.depth, self.temperature), np.interp(depth, self.depth, self.salinity)

    def absorption(self, fc, depth):
        """Absorption of sound in dB per km at a depth."""
        t, s = self.at(depth)
        return absorption(fc, t, s, depth, self.ph)


def munk(depth: float = 5000.0, axis: float = 1300.0, speed: float = 1500.0, step: float = 50.0) -> WaterColumn:
    """The deep sea of Munk, J. Acoust. Soc. Am. 55, 220 (1974): the speed of sound is lowest at the depth ``axis``."""
    z = np.arange(0, depth + step, step)
    x = 2 * (z - axis) / 1300.0
    return WaterColumn(z, 4.0, 35.0, speed=speed * (1 + 0.00737 * (x - 1 + np.exp(-x))), source="Munk (1974)")
