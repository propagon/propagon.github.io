"""Near-field and extremely large arrays (XL-MIMO).

Two effects matter once an array is large compared with the distance to the
users and scatterers:

* **Spherical wavefronts.** Beyond the Rayleigh distance 2 D^2 / lambda the
  plane-wave model is accurate; closer in, every element sees its own angle
  and distance. ``Simulation(..., spherical_waves=True)`` computes exact
  element-to-scatterer distances at both ends of every ray.
* **Spatial non-stationarity.** Different parts of a large array see
  different clusters. :class:`Visibility` gives every cluster a visibility
  region on the array, drawn from a spatially consistent random field over
  the array aperture, so neighbouring elements see similar clusters.

The visibility-region model is Propagon's own (in the spirit of the COST 2100
visibility regions). Its two parameters are inputs, not standardised values:
set them from measurements of your array and environment. The TR 38.901
Release 19 spatial non-stationarity model will be added with the Release 19
tables.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import erf, sqrt

import numpy as np

from .geometry import wavelength

_ncdf = np.vectorize(lambda x: 0.5 * (1 + erf(x / sqrt(2))))


def rayleigh_distance(array, fc: float | None = None) -> float:
    """Rayleigh (Fraunhofer) distance 2 D^2 / lambda of an antenna array or RIS, in metres.

    ``D`` is the largest distance between two elements (the aperture diagonal).
    """
    if hasattr(array, "cell_positions"):
        pos, f = array.cell_positions(), array.fc
    else:
        pos, f = array.element_positions(), array.fc
    f = fc or f
    if f is None:
        raise ValueError("give fc")
    span = pos.max(0) - pos.min(0)
    return 2 * float(np.linalg.norm(span)) ** 2 / wavelength(f)


def _inv_ncdf(p):
    # Acklam-free: bisection is plenty for a scalar
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1 + erf(mid / sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _smooth_field(pos, corr_length, rng, n=256):
    """Unit-variance Gaussian field with a Gaussian ACF, exp(-1) at ``corr_length``.

    Smooth (unlike the exponential-ACF fields used for LSPs), so visibility
    regions are contiguous patches rather than ragged fragments.
    """
    ell = corr_length / np.sqrt(2.0)
    k = rng.normal(0.0, 1.0 / ell, size=(n, 2))
    ph = rng.random(n) * 2 * np.pi
    return np.sqrt(2.0 / n) * np.cos(pos @ k.T + ph).sum(-1)


@dataclass
class Visibility:
    """Cluster visibility regions on a large TX array.

    Parameters
    ----------
    fraction: share of the array, on average, that sees a cluster (0..1].
    corr_length: correlation length of the visibility field along the
        aperture in metres; regions are about this size.
    transition: width of the soft edge of a region, in units of the
        field's standard deviation (0 gives hard edges).
    """

    fraction: float = 0.5
    corr_length: float = 1.0
    transition: float = 0.3

    def __post_init__(self):
        if not 0 < self.fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")

    def mask(self, array, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        """Amplitude gains in [0, 1], shape ``(n_paths, n_elements)``."""
        pos = array.element_positions()[:, 1:3]      # aperture plane (local y, z)
        if self.fraction >= 1:
            return np.ones((n_paths, len(pos)))
        thr = _inv_ncdf(1 - self.fraction)
        out = np.empty((n_paths, len(pos)))
        for p in range(n_paths):
            g = _smooth_field(pos, self.corr_length, rng)
            if self.transition <= 0:
                out[p] = (g > thr).astype(float)
            else:
                out[p] = np.sqrt(_ncdf((g - thr) / self.transition))  # power ramps smoothly
        return out


def array_power_profile(channel, path=None) -> np.ndarray:
    """Received power per TX element (summed over RX ports and paths), first snapshot."""
    c = channel.coeff[0]
    if path is not None:
        c = c[..., path]
    return np.sum(np.abs(c) ** 2, axis=tuple(i for i in range(c.ndim) if i != 1))
