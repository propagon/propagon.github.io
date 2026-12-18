"""Link metrics and exact uncoded error rates.

:func:`ber_awgn` is the exact bit error rate of the TS 38.211 Gray mappings with nearest-point
decisions in AWGN, computed from first principles: each axis is a Gray-coded PAM, and for every
transmitted level and bit the probability of landing in a decision region with the other bit
value is a difference of Gaussian tail probabilities. :func:`ber_rayleigh` averages it over
flat Rayleigh fading (unit mean power) by numerical integration.
"""
from __future__ import annotations

import math

import numpy as np

from .modulation import BITS, axis_levels, scheme_name


def _erfc(x):
    """Complementary error function, vectorised (Chebyshev fit, relative error < 1.2e-7;
    Press et al., Numerical Recipes, erfcc)."""
    x = np.asarray(x, float)
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    p = -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (
        -0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (
            -0.82215223 + t * 0.17087277))))))))
    r = t * np.exp(p)
    return np.where(x >= 0, r, 2.0 - r)


def _q(x):
    return 0.5 * _erfc(np.asarray(x, float) / math.sqrt(2))


def ber(bits_tx, bits_rx) -> float:
    a, b = np.asarray(bits_tx).ravel(), np.asarray(bits_rx).ravel()
    return float(np.mean(a != b)) if a.size else 0.0


def evm(x_ref, x_hat, percent: bool = True) -> float:
    """RMS error vector magnitude relative to the RMS reference power."""
    r, h = np.asarray(x_ref).ravel(), np.asarray(x_hat).ravel()
    e = np.sqrt(np.mean(np.abs(h - r) ** 2) / np.mean(np.abs(r) ** 2))
    return float(100 * e if percent else e)


def _axis_ber(levels, labels, sigma):
    order = np.argsort(levels)
    lv, lab = levels[order], labels[order]
    th = np.concatenate([[-np.inf], 0.5 * (lv[1:] + lv[:-1]), [np.inf]])
    m = lab.shape[1]
    sig = np.atleast_1d(np.asarray(sigma, float))
    # probability of each decision region r given level i: pr[s, i, r]
    cdf = 1 - _q((th[None, None, :] - lv[None, :, None]) / sig[:, None, None])
    pr = np.diff(cdf, axis=-1)
    wrong = (lab[:, None, :] != lab[None, :, :])                # (i, r, bit)
    tot = np.einsum("sir,irj->s", pr, wrong.astype(float)) / (lv.size * m)
    return tot if np.ndim(sigma) else tot[0]


def ber_awgn(scheme: str, snr_db) -> np.ndarray:
    """Exact uncoded BER versus Es/N0 (dB) with unit-energy symbols."""
    sch = scheme_name(scheme)
    snr = 10 ** (np.asarray(snr_db, float) / 10)
    n0 = 1 / snr
    if sch in ("bpsk", "pi/2-bpsk"):
        return _q(np.sqrt(2 * snr))
    lv, lab = axis_levels(sch)
    sigma = np.sqrt(n0 / 2)
    return np.asarray(_axis_ber(lv, lab, sigma))


def ser_awgn(scheme: str, snr_db) -> np.ndarray:
    """Exact symbol error rate of square QAM (and BPSK) in AWGN."""
    sch = scheme_name(scheme)
    snr = 10 ** (np.asarray(snr_db, float) / 10)
    if sch in ("bpsk", "pi/2-bpsk"):
        return _q(np.sqrt(2 * snr))
    M = 2 ** BITS[sch]
    L = round(math.sqrt(M))
    d = np.sqrt(3 * snr / (2 * (M - 1)))                        # half distance / sigma, per axis
    p = 2 * (1 - 1 / L) * _q(np.sqrt(2) * d)
    return 1 - (1 - p) ** 2


def ber_rayleigh(scheme: str, snr_db, n: int = 800) -> np.ndarray:
    """Uncoded BER in flat Rayleigh fading with perfect CSI (mean Es/N0 = ``snr_db``).

    Integrates the AWGN BER over the exponential SNR distribution on a logarithmic grid."""
    u = np.linspace(-25, 3.5, n)
    x = np.exp(u)
    w = np.exp(-x) * x * (u[1] - u[0])
    w[[0, -1]] *= 0.5
    s = np.atleast_1d(np.asarray(snr_db, float))
    xd = 10 * np.log10(x)
    # AWGN BER on one fine dB grid (log-interpolated), then averaged for every mean SNR
    lo, hi = s.min() + xd.min(), s.max() + xd.max()
    grid = np.linspace(lo, hi, int(min(20000, max(200, (hi - lo) / 0.02))))
    lb = np.log(np.maximum(ber_awgn(scheme, grid), 1e-300))
    out = np.array([np.sum(w * np.exp(np.interp(v + xd, grid, lb))) for v in s])
    return out if np.ndim(snr_db) else out[0]
