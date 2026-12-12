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

Two spatial non-stationarity models are available:

* :class:`StochasticSNS` - the TR 38.901 Rel-19 stochastic model at the TRP
  (Sec. 7.6.14.1.3): a share of the clusters gets a rectangular visibility
  region in one corner of the array, sized from the cluster power, with an
  exponential roll-off outside (Tables 7.6.14.1.2-1 to -3).
* :class:`Visibility` - Propagon's own visibility-region model (in the spirit
  of COST 2100) with user-set parameters.

The UT-side (hand grip) model of Sec. 7.6.14.2 is :func:`grip_attenuation_db`.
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


# --------------------------------------------------------------------------- #
# TR 38.901 Rel-19 stochastic SNS model at the TRP (Sec. 7.6.14.1.3)
# --------------------------------------------------------------------------- #

# scenario: (mu, sigma) of Pr_sns, A, B, R, var(delta)   (Tables 7.6.14.1.2-1/-2)
SNS_TABLE = {
    "RMa": (0.14, 0.08, 0.16, 0.74, 60.0, 0.0016),
    "SMa": (0.24, 0.07, 0.06, 0.56, 23.0, 0.0013),
    "UMa": (0.56, 0.20, 0.15, 0.45, 33.0, 0.0015),
    "UMi": (0.49, 0.18, 0.12, 0.48, 50.0, 0.0010),
    "InH": (0.31, 0.08, 0.0, 0.60, None, 0.0011),
    "InF": (0.32, 0.06, 0.0, 0.57, None, 0.0020),
}


def _sns_key(name: str) -> str:
    for k in SNS_TABLE:
        if name.startswith(k):
            return k
    raise ValueError(f"TR 38.901 gives no SNS parameters for {name!r}")


@dataclass
class StochasticSNS:
    """TR 38.901 Rel-19 stochastic spatial non-stationarity at the TRP.

    The parameters come from Tables 7.6.14.1.2-1/2/3 for the simulation's
    scenario. ``roll_off`` is C (13). The TRP array is the transmitter.
    """

    roll_off: float = 13.0

    def factors(self, array, cluster_power_db, scenario: str, rng: np.random.Generator):
        """Power attenuation alpha (n_clusters, n_elements) for clusters with powers
        ``cluster_power_db`` (the LOS path, if any, counted as a cluster)."""
        mu, sig, A, B, R, var_d = SNS_TABLE[_sns_key(scenario)]
        pos = array.element_positions()[:, 1:3]          # x: horizontal (local y), y: vertical
        xmin, ymin = pos.min(0)
        xmax, ymax = pos.max(0)
        W, H = xmax - xmin, ymax - ymin
        pr = -1.0
        while not 0.0 <= pr <= 1.0:                     # truncated normal, eq. 7.6-54
            pr = rng.normal(mu, sig)
        P = np.asarray(cluster_power_db, dtype=float)
        out = np.ones((P.size, len(pos)))
        for n in range(P.size):
            if rng.random() >= pr:                       # eq. 7.6-53
                continue
            v = B + rng.normal(0.0, np.sqrt(var_d))
            if R is not None:
                v += A * np.exp(-(P.max() - P[n]) / R)    # eq. 7.6-57
            v = float(np.clip(v, 1e-3, 1.0))
            if W > 0:
                a = rng.uniform(v * W, W)                 # eq. 7.6-55
                b = v * H * W / a                         # eq. 7.6-56
            else:                                         # single column: 1-D region
                a, b = 0.0, v * H
            right, top = rng.random() < 0.5, rng.random() < 0.5
            x0, xA = (xmax, xmin) if right else (xmin, xmax)
            y0, yB = (ymax, ymin) if top else (ymin, ymax)
            xa = x0 - a if right else x0 + a
            yb = y0 - b if top else y0 + b
            D = max(np.hypot(xA - xa, yB - yb), 1e-9)
            dx, dy = np.abs(pos[:, 0] - x0), np.abs(pos[:, 1] - y0)
            in_x, in_y = dx <= a + 1e-12, dy <= b + 1e-12
            ex = np.abs(pos[:, 0] - xa)
            ey = np.abs(pos[:, 1] - yb)
            alpha = np.where(in_x & in_y, 1.0,
                             np.where(~in_x & in_y, np.exp(-ex / D * self.roll_off),
                                      np.where(in_x & ~in_y, np.exp(-ey / D * self.roll_off),
                                               np.exp(-np.hypot(ex, ey) / D * self.roll_off))))
            out[n] = alpha                                # eq. 7.6-58
        return out


# --------------------------------------------------------------------------- #
# TR 38.901 Rel-19 UT-side SNS: hand / head grip (Sec. 7.6.14.2)
# --------------------------------------------------------------------------- #

GRIP_USAGE = {"one_hand": 0.58, "dual_hand": 0.29, "head_and_hand": 0.13}
# attenuation in dB per handheld candidate antenna location 1..8 (Table 7.6.14.2-2):
# (below 1 GHz, 1-8.4 GHz, 14.5-15.5 GHz); None = not given
GRIP_TABLE = {
    "one_hand": [(None, 0.7, 1.0), (None, 4.1, 2.4), (None, 3.3, 3.8), (13.6, 7.2, 3.6),
                 (None, 10.8, 3.8), (None, 9.1, 2.4), (None, 0.7, 1.0), (2.4, 0.6, 1.0)],
    "dual_hand": [(None, 11.0, 3.8), (None, 1.1, 3.8), (None, 10.5, 3.8), (5.8, 5.6, 2.6),
                  (None, 1.5, 1.0), (None, 1.4, 1.0), (None, 1.3, 1.0), (5.6, 6.2, 2.6)],
    "head_and_hand": [(None, 3.7, 4.0), (None, 4.6, 3.7), (None, 4.3, 3.3), (15.1, 7.8, 3.3),
                      (None, 11.7, 3.3), (None, 10.1, 3.7), (None, 2.9, 4.0), (4.9, 4.2, 4.0)],
}


def grip_attenuation_db(antenna_locations, fc: float, rng: np.random.Generator | None = None,
                        usage: str | None = None, impacted_ratio: float = 0.9) -> np.ndarray:
    """Per-antenna power attenuation (dB) of a handheld UT held by its user.

    ``antenna_locations`` are the candidate locations 1..8 of TR 38.901
    Fig. 7.3-2 used by the UT's antennas, ``fc`` the carrier in Hz. With
    ``usage`` omitted, 90 % of UTs are impacted and the usage (one-hand grip,
    dual-hand grip, head and one hand) is drawn with probabilities 58/29/13 %
    (Table 7.6.14.2-1). The table covers below 1 GHz (locations 4 and 8 only),
    1-8.4 GHz and 14.5-15.5 GHz; other carriers raise ``ValueError``.
    Pass the result as ``Receiver(element_loss_db=...)``.
    """
    rng = rng or np.random.default_rng()
    f = fc / 1e9
    band = 0 if f < 1.0 else 1 if f <= 8.4 else 2 if 14.5 <= f <= 15.5 else None
    if band is None:
        raise ValueError("Table 7.6.14.2-2 covers <1 GHz, 1-8.4 GHz and 14.5-15.5 GHz")
    if usage is None:
        if rng.random() >= impacted_ratio:
            return np.zeros(len(antenna_locations))
        names = list(GRIP_USAGE)
        usage = names[rng.choice(len(names), p=list(GRIP_USAGE.values()))]
    out = []
    for loc in antenna_locations:
        v = GRIP_TABLE[usage][int(loc) - 1][band]
        if v is None:
            raise ValueError(f"no attenuation for location {loc} in this band")
        out.append(v)
    return np.asarray(out, dtype=float)
