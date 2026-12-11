"""Channel metrics: delay spread and circular angle spread (TR 38.901 Annex A.1)."""
from __future__ import annotations

import numpy as np


def rms_delay_spread(delays, powers, axis=-1):
    p = np.asarray(powers, dtype=float)
    t = np.asarray(delays, dtype=float)
    p = p / p.sum(axis=axis, keepdims=True)
    m = np.sum(p * t, axis=axis, keepdims=True)
    return np.sqrt(np.sum(p * (t - m) ** 2, axis=axis))


def circular_angle_spread(angles_deg, powers, axis=-1):
    """Circular angle spread in degrees, eq. (A-1) of TR 38.901 Annex A."""
    p = np.asarray(powers, dtype=float)
    a = np.deg2rad(angles_deg)
    s = np.abs(np.sum(p * np.exp(1j * a), axis=axis)) / np.sum(p, axis=axis)
    return np.rad2deg(np.sqrt(-2 * np.log(np.clip(s, 1e-12, 1.0))))
