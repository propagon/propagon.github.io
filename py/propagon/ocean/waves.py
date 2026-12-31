"""Waves on the sea: height, spectrum and a moving surface, and how a rough sea reflects radio.

* fully grown sea: Pierson and Moskowitz, J. Geophys. Res. 69, 5181 (1964); young sea after a wind over a limited distance: JONSWAP
  (Hasselmann et al., 1973);
* spread of the directions: cos^2 around the wind;
* slope of the sea: Cox and Munk (1954);
* reflection of radio: Ament (1953) with the correction of Miller, Brown and Vegh (1984).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

__all__ = ["significant_height", "spectrum", "Waves", "mean_square_slope", "roughness_factor", "wind_of_height"]

G = 9.80665
GROWN = 1.07e4                                                          # G fetch / wind^2 at which a young sea is as high as the fully grown one


def _peak(wind, fetch):
    """Angular frequency of the highest waves of a young sea; None for a fully grown one."""
    x = np.inf if fetch is None else G * fetch / wind ** 2
    return 22 * G / wind * x ** (-1 / 3) if x < GROWN else None


def significant_height(wind: float, fetch: float | None = None) -> float:
    """Significant wave height in m, four times the standard deviation, for a ``wind`` in m/s at 10 m height. ``fetch``: distance in m over
    which the wind blows; without it, or after a long way (110 km at 10 m/s), the sea is fully grown."""
    if wind <= 0:
        return 0.0
    w = np.geomspace(0.01, 12, 4000) * max(_peak(wind, fetch) or 0.0, G / wind)
    s = spectrum(w, wind, fetch)
    return float(4 * np.sqrt(np.sum((s[1:] + s[:-1]) / 2 * np.diff(w))))


def wind_of_height(height: float) -> float:
    """Wind in m/s whose fully grown sea has this significant height in m."""
    return math.sqrt(height / significant_height(1.0))


def spectrum(omega, wind: float, fetch: float | None = None):
    """Power of the surface height over the angular frequency in m2 s."""
    w, peak = np.asarray(omega, float), _peak(wind, fetch)
    if peak is None:
        u = 1.026 * wind                                                # the formula takes the wind at 19.5 m
        return 8.10e-3 * G ** 2 / w ** 5 * np.exp(-0.74 * (G / (u * w)) ** 4)
    alpha = 0.076 * (G * fetch / wind ** 2) ** -0.22
    sigma = np.where(w <= peak, 0.07, 0.09)
    return alpha * G ** 2 / w ** 5 * np.exp(-1.25 * (peak / w) ** 4) * 3.3 ** np.exp(-0.5 * ((w / peak - 1) / sigma) ** 2)


def mean_square_slope(wind: float) -> float:
    """Mean square slope of the sea, both directions together, without a film of oil."""
    return 0.003 + 5.12e-3 * wind


@dataclasses.dataclass
class Waves:
    """A moving sea surface made of ``count`` waves with random phases. ``depth``: of the water in m, which slows long waves.

    ``height``: significant height in m that replaces that of the wind, with the same shape of the spectrum for a wind that would make it."""

    wind: float
    seed: int | np.random.Generator = 0
    fetch: float | None = None
    height: float | None = None
    depth: float = 1e4
    count: int = 200

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        wind = self.wind if self.height is None or self.fetch is not None else wind_of_height(max(self.height, 1e-6))
        wind = max(wind, 1e-3)
        peak = _peak(wind, self.fetch) or G / wind
        low, high = 0.5 * peak, 12 * peak
        edge = np.geomspace(low, high, self.count + 1)
        self.omega = edge[:-1] + rng.random(self.count) * np.diff(edge)
        power = spectrum(self.omega, wind, self.fetch) * np.diff(edge)
        have = 4 * math.sqrt(power.sum())
        want = self.height if self.height is not None else significant_height(wind, self.fetch)
        self.amplitude = np.sqrt(2 * power) * (want / have if have > 0 else 0.0)
        k = self.omega ** 2 / G
        for _ in range(40):                                             # waves on water of finite depth
            t = np.tanh(k * self.depth)
            k = 0.5 * (k + self.omega ** 2 / (G * t))
        self.k = k
        x = np.linspace(-np.pi / 2, np.pi / 2, 2001)
        self.angle = np.interp(rng.random(self.count), (x + np.sin(2 * x) / 2) / np.pi + 0.5, x)
        self.phase = rng.random(self.count) * 2 * np.pi

    def elevation(self, times, x, direction: float = 0.0, y: float = 0.0):
        """Height in m (times, places) at the places ``x`` in m along a line that lies ``direction`` degrees from the wind."""
        t, x = np.atleast_1d(np.asarray(times, float)), np.atleast_1d(np.asarray(x, float))
        turn = self.angle - math.radians(direction)
        a = self.amplitude * np.exp(1j * (np.outer(x, self.k * np.cos(turn)) + y * self.k * np.sin(turn) + self.phase))
        return (np.exp(-1j * np.outer(t, self.omega)) @ a.T).real


def roughness_factor(fc, grazing, height: float):
    """Factor on the reflection of radio off a sea with the significant wave ``height`` in m, at the ``grazing`` angle in radians."""
    g = (4 * np.pi * np.asarray(fc, float) / 299792458.0 * height / 4 * np.sin(grazing)) ** 2 / 2
    big = np.maximum(g, 1e-12)
    small = np.exp(-np.minimum(g, 600)) * np.i0(np.minimum(g, 600))
    return np.where(g < 600, small, 1 / np.sqrt(2 * np.pi * big))
