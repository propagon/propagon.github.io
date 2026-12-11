"""Spatially correlated Gaussian random fields.

Large-scale parameters, shadow fading and the LOS/NLOS state must vary smoothly
when a terminal moves, and two terminals close to each other must see similar
values (TR 38.901 Sec. 7.6.3). Propagon evaluates these quantities on
continuous random fields built as a sum of sinusoids (SoS). With wave vectors
drawn from the 2-D spectrum of the exponential autocorrelation function,

    E[f(x) f(x + r)] = exp(-|r| / d_corr),

exactly in expectation, for any ``d_corr``. Unlike a gridded filter, the field
can be evaluated at any position, so tracks of any length and resolution are
spatially consistent at no extra cost.
"""
from __future__ import annotations

import zlib

import numpy as np


class GaussianField:
    """Zero-mean, unit-variance 2-D Gaussian field with exponential ACF.

    Parameters
    ----------
    corr_dist:
        Decorrelation distance in metres (``exp(-1)`` correlation point).
    rng:
        ``numpy.random.Generator`` used to draw the field.
    n_sinusoids:
        Number of sinusoids. 512 gives a distribution that is Gaussian to
        within about 1 % in the tails relevant for channel modelling.
    """

    def __init__(self, corr_dist: float, rng: np.random.Generator, n_sinusoids: int = 512):
        self.corr_dist = float(corr_dist)
        n = n_sinusoids
        u = rng.random(n)
        # radial wavenumber CDF for the 2-D exponential ACF: F(k) = 1 - 1/sqrt(1+(k d)^2)
        kd = np.sqrt(1.0 / (1.0 - u) ** 2 - 1.0)
        k = kd / max(self.corr_dist, 1e-9)
        a = rng.random(n) * 2 * np.pi
        self.k = np.stack([k * np.cos(a), k * np.sin(a)], axis=1)
        self.phase = rng.random(n) * 2 * np.pi
        self.scale = np.sqrt(2.0 / n)

    def __call__(self, xy) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)[..., :2]
        if self.corr_dist <= 0:
            raise ValueError("corr_dist must be positive")
        arg = xy @ self.k.T + self.phase
        return self.scale * np.cos(arg).sum(axis=-1)


class FieldBank:
    """Lazily created, reproducible fields keyed by a tuple (e.g. tx, state, name)."""

    def __init__(self, seed: int | None):
        self.seed = seed
        self._fields: dict = {}

    def get(self, key: tuple, corr_dist: float) -> GaussianField:
        full = key + (float(corr_dist),)
        if full not in self._fields:
            entropy = [zlib.crc32(repr(k).encode()) for k in full]
            ss = np.random.SeedSequence([0 if self.seed is None else self.seed] + entropy)
            self._fields[full] = GaussianField(corr_dist, np.random.default_rng(ss))
        return self._fields[full]
