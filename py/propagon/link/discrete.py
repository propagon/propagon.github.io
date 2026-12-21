"""Discrete binary channels (Link 3.4).

Bits ``x`` in ``{0, 1}`` (or bipolar ``{-1, +1}`` with ``bipolar=True``, where ``-1`` stands for
bit 0) through memoryless binary channels:

* :func:`bmc` - the binary memoryless channel: a 0 flips with probability ``p0``, a 1 with
  ``p1`` (both may be arrays broadcast to ``x``, for a different channel per bit position);
* :func:`bsc` - binary symmetric (``p0 = p1 = p``), :func:`z_channel` - only ones flip
  (``p0 = 0``), :func:`bec` - binary erasure (output ``-1`` marks an erasure, ``0`` with
  bipolar inputs);
* ``llr=True`` returns LLRs ln P(x=0 | y) / P(x=1 | y) for equally likely inputs instead of
  the channel output, clipped to ``+-llr_max``;
* :func:`bmc_information` and :func:`bmc_capacity` - mutual information for a given input
  distribution and the capacity (optimised input), with closed forms :func:`bsc_capacity`,
  :func:`bec_capacity` and :func:`z_capacity`.

Example::

    from propagon.link import discrete
    y = discrete.bsc(bits, 0.05, rng)                  # flipped bits
    llr = discrete.bsc(bits, 0.05, rng, llr=True)       # +-2.94
    print(discrete.bsc_capacity(0.05), discrete.z_capacity(0.3))
"""
from __future__ import annotations

import numpy as np

__all__ = ["bec", "bec_capacity", "bmc", "bmc_capacity", "bmc_information", "bsc", "bsc_capacity",
           "z_capacity", "z_channel"]

LLR_MAX = 100.0


def _bits(x, bipolar):
    x = np.asarray(x)
    if bipolar:
        if not np.all(np.isin(x, (-1, 1))):
            raise ValueError("bipolar inputs must be -1 or +1")
        return (x > 0).astype(np.int8)
    if not np.all(np.isin(x, (0, 1))):
        raise ValueError("inputs must be 0 or 1")
    return x.astype(np.int8)


def _out(x, b, bipolar):
    x = np.asarray(x)
    return (2 * b - 1).astype(x.dtype) if bipolar else b.astype(x.dtype)


def _llr_pair(p0, p1, llr_max):
    eps = np.finfo(float).eps
    p0 = np.clip(np.asarray(p0, float), eps, 1 - eps)
    p1 = np.clip(np.asarray(p1, float), eps, 1 - eps)
    l0 = np.log1p(-p0) - np.log(p1)        # y = 0: ln P(y=0|x=0) / P(y=0|x=1)
    l1 = np.log(p0) - np.log1p(-p1)        # y = 1
    return np.clip(l0, -llr_max, llr_max), np.clip(l1, -llr_max, llr_max)


def bmc(x, p0, p1, rng=None, llr: bool = False, bipolar: bool = False, llr_max: float = LLR_MAX) -> np.ndarray:
    """Binary memoryless channel: a 0 flips with probability ``p0``, a 1 with ``p1``."""
    rng = np.random.default_rng(rng)
    b = _bits(x, bipolar)
    p0 = np.clip(np.asarray(p0, float), 0, 1)
    p1 = np.clip(np.asarray(p1, float), 0, 1)
    p = np.where(b == 0, p0, p1)
    y = b ^ (rng.random(b.shape) < p).astype(np.int8)
    if not llr:
        return _out(x, y, bipolar)
    l0, l1 = _llr_pair(p0, p1, llr_max)
    return np.where(y == 0, l0, l1) * np.ones(b.shape)


def bsc(x, p, rng=None, llr: bool = False, bipolar: bool = False, llr_max: float = LLR_MAX) -> np.ndarray:
    """Binary symmetric channel with crossover probability ``p``."""
    return bmc(x, p, p, rng, llr, bipolar, llr_max)


def z_channel(x, p, rng=None, llr: bool = False, bipolar: bool = False, llr_max: float = LLR_MAX) -> np.ndarray:
    """Z-channel: a 1 becomes a 0 with probability ``p``, a 0 is always received correctly."""
    return bmc(x, 0.0, p, rng, llr, bipolar, llr_max)


def bec(x, p, rng=None, llr: bool = False, bipolar: bool = False, llr_max: float = LLR_MAX) -> np.ndarray:
    """Binary erasure channel: each bit is erased with probability ``p``; the output is ``x`` or
    ``-1`` (``0`` with bipolar inputs) for an erasure; LLRs ``+-llr_max`` or 0 for an erasure."""
    rng = np.random.default_rng(rng)
    b = _bits(x, bipolar)
    er = rng.random(b.shape) < np.clip(np.asarray(p, float), 0, 1)
    if llr:
        return np.where(er, 0.0, np.where(b == 0, llr_max, -llr_max))
    y = np.asarray(x).copy()
    if not bipolar and y.dtype == np.uint8:
        y = y.astype(np.int16)
    y[er] = 0 if bipolar else -1
    return y


def _h2(p):
    p = np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    return np.where((p <= 0) | (p >= 1), 0.0, h)


def bmc_information(p0, p1, q1=0.5) -> np.ndarray:
    """Mutual information (bits) of the binary memoryless channel with P(x = 1) = ``q1``."""
    p0, p1, q1 = (np.asarray(v, float) for v in (p0, p1, q1))
    py1 = (1 - q1) * p0 + q1 * (1 - p1)
    return _h2(py1) - (1 - q1) * _h2(p0) - q1 * _h2(p1)


def bmc_capacity(p0, p1, grid: int = 4001):
    """``(capacity, q1)``: the capacity (bits) of the binary memoryless channel and the
    probability of a 1 that achieves it (golden-section search on a concave function)."""
    lo, hi = 0.0, 1.0
    g = (np.sqrt(5) - 1) / 2
    f = lambda q: float(bmc_information(p0, p1, q))
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = f(a), f(b)
    for _ in range(80):
        if fa < fb:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = f(b)
        else:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = f(a)
    q = (lo + hi) / 2
    return f(q), q


def bsc_capacity(p) -> np.ndarray:
    """1 - h2(p) bits."""
    return 1 - _h2(p)


def bec_capacity(p) -> np.ndarray:
    """1 - p bits."""
    return 1 - np.asarray(p, float)


def z_capacity(p) -> np.ndarray:
    """log2(1 + (1 - p) p^(p / (1 - p))) bits."""
    p = np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.log2(1 + (1 - p) * p ** (p / (1 - p)))
    return np.where(p >= 1, 0.0, np.where(p <= 0, 1.0, c))
