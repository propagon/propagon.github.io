"""Channel metrics: delay spread and circular angle spread (TR 38.901 Annex A.1)."""
from __future__ import annotations

import numpy as np


def rms_delay_spread(delays, powers, axis=-1):
    """RMS delay spread of a power delay profile along ``axis`` (same unit as ``delays``)."""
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



def angle_spread_25996(angles_deg, powers):
    """Angle spread in degrees per TR 25.996 Annex A (the definition the TR 38.901
    Sec. 7.8 full calibration asks for, Table 7.8-2 metric 3).

    sigma_AS = min over Delta of sqrt(sum P theta_mu(Delta)^2 / sum P), where the
    angles are shifted by Delta and wrapped to [-180, 180) deg, and theta_mu are
    the wrapped deviations from their power-weighted mean. Unlike the circular
    standard deviation of :func:`circular_angle_spread` (Annex A.1), it stays
    bounded (at most about 104 deg for uniform angles).

    The minimum equals the smallest power-weighted standard deviation of the
    angles unwrapped at a cut placed in one of the gaps between neighbouring
    angles (the second wrap of the deviations is itself such a cut), so it is
    found from cumulative sums over the sorted angles. ``angles_deg`` and
    ``powers`` are 1-D.
    """
    a = np.mod(np.asarray(angles_deg, dtype=float).ravel(), 360.0)
    w = np.asarray(powers, dtype=float).ravel()
    u, inv = np.unique(a, return_inverse=True)
    if u.size == 1:
        return 0.0
    p = np.bincount(inv.ravel(), weights=w, minlength=u.size)
    p = p / p.sum()
    s1, s2 = p @ u, p @ u ** 2
    # cut after the k-th sorted angle: angles 0..k move up by 360 deg
    pk = np.cumsum(p)
    qk = np.cumsum(p * (720.0 * u + 360.0 ** 2))
    var = np.r_[s2 - s1 ** 2, s2 + qk - (s1 + 360.0 * pk) ** 2]
    return float(np.sqrt(max(np.min(var), 0.0)))
