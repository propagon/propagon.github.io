"""Channel metrics: delay spread and circular angle spread (TR 38.901 Annex A.1)."""
from __future__ import annotations

import numpy as np


def _merge_bins(x, p, step, axis):
    """Bin index of ``x`` (width ``step``) and the powers grouped by it: each group
    sits at its power-weighted mean position."""
    x, p = np.broadcast_arrays(np.moveaxis(x, axis, -1), np.moveaxis(p, axis, -1))
    n = x.shape[-1]
    fx, fp = x.reshape(-1, n).astype(float).copy(), p.reshape(-1, n).copy()
    for i in range(len(fx)):
        _, k = np.unique(np.round((fx[i] - fx[i].min()) / step), return_inverse=True)
        w = np.bincount(k, fp[i], n)
        m = np.bincount(k, fp[i] * fx[i], n) / np.maximum(w, 1e-300)
        fx[i], fp[i] = np.where(w > 0, m, fx[i].min()), w
    return np.moveaxis(fx.reshape(x.shape), -1, axis), np.moveaxis(fp.reshape(x.shape), -1, axis)


def rms_delay_spread(delays, powers, axis=-1, threshold_db=None, granularity=None):
    """RMS delay spread of a power delay profile along ``axis`` (same unit as ``delays``).

    ``threshold_db`` ignores paths more than this far below the strongest one;
    ``granularity`` (same unit as ``delays``) first merges the paths that fall into one
    bin of this width, as a receiver of limited bandwidth would see them."""
    p = np.asarray(powers, dtype=float)
    t = np.asarray(delays, dtype=float)
    if granularity:
        t, p = _merge_bins(t, p, float(granularity), axis)
    if threshold_db is not None:
        p = np.where(p < p.max(axis=axis, keepdims=True) * 10 ** (-threshold_db / 10), 0.0, p)
    p = p / p.sum(axis=axis, keepdims=True)
    m = np.sum(p * t, axis=axis, keepdims=True)
    return np.sqrt(np.sum(p * (t - m) ** 2, axis=axis))


def circular_angle_spread(angles_deg, powers, axis=-1, quantize_deg=None):
    """Circular angle spread in degrees, eq. (A-1) of TR 38.901 Annex A.

    ``quantize_deg`` first merges the paths that fall into one bin of this width
    (paths an array of that resolution cannot tell apart)."""
    p = np.asarray(powers, dtype=float)
    a = np.asarray(angles_deg, dtype=float)
    if quantize_deg:
        a, p = _merge_bins(a, p, float(quantize_deg), axis)
    a = np.deg2rad(a)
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
