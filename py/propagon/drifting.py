"""Scatterer geometry for drifting: single- and multi-bounce paths.

Each NLOS ray leaves the TX in direction ``uD``, arrives at the RX from
direction ``uA`` (unit vectors pointing from the terminal towards the scatterer)
and has total length ``L`` at the reference positions.

* Single bounce: one scatterer on the arrival ray (cosine theorem), the
  departure direction follows from it.
* Multi bounce: a first-bounce scatterer (FBS) on the departure ray at distance
  ``b`` and a last-bounce scatterer (LBS) on the arrival ray at distance ``a``,
  joined by a segment of length ``c = L - a - b``. Of all (a, b) that keep both
  the departure and the arrival direction, the one with the shortest ``c``
  (closest to a single bounce) and both scatterers at least ``d_min`` from the
  arrays is taken. Rays for which no such geometry exists (typically short
  excess delays) fall back to a single bounce and change their departure
  direction. This follows the published description of the QuaDRiGa model
  (Jaeckel et al.); the search is Propagon's own.
"""
from __future__ import annotations

import numpy as np


def single_bounce(p_rx, p_tx, uA, L, d_min=1.0):
    """Distance from the RX to the scatterer on the arrival ray (eq. 85-style)."""
    r = np.asarray(p_tx, dtype=float) - np.asarray(p_rx, dtype=float)
    d0 = np.linalg.norm(r)
    a = (L ** 2 - d0 ** 2) / (2 * np.maximum(L - uA @ r, 1e-9))
    return np.clip(a, d_min, None)


def _b_of_a(a, p_rx, p_tx, uA, uD, L):
    """FBS distance from the TX for a given LBS distance (cosine theorem)."""
    lbs = p_rx[None] + a[..., None] * uA                  # (..., R, 3)
    D = lbs - p_tx                                        # TX -> LBS
    Lp = L - a                                            # remaining length TX -> FBS -> LBS
    num = Lp ** 2 - np.einsum("...k,...k->...", D, D)
    den = 2 * (Lp - np.einsum("...k,...k->...", D, uD))
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(np.abs(den) > 1e-12, num / den, -np.inf)
    return b, Lp - b


def multi_bounce(p_rx, p_tx, uA, uD, L, d_min=1.0, n_grid=96):
    """Solve the multi-bounce geometry for R rays.

    Returns ``(a, b, c, single)``: LBS distance from the RX, FBS distance from the
    TX, FBS-LBS length (0 for single-bounce rays) and a mask of rays that fell
    back to a single bounce (their FBS equals the LBS).
    """
    p_rx = np.asarray(p_rx, dtype=float)
    p_tx = np.asarray(p_tx, dtype=float)
    uA = np.asarray(uA, dtype=float)
    uD = np.asarray(uD, dtype=float)
    L = np.asarray(L, dtype=float)
    a_sb = single_bounce(p_rx, p_tx, uA, L, d_min)
    a_max = np.maximum(L - d_min, d_min)
    t = np.linspace(0.0, 1.0, n_grid)[:, None]
    A = d_min + t * (a_max - d_min)[None]                 # (G, R)
    B, C = _b_of_a(A, p_rx, p_tx, uA, uD, L[None])
    ok = (B >= d_min) & (C >= 0) & np.isfinite(B)
    Cm = np.where(ok, C, np.inf)
    g = np.argmin(Cm, axis=0)
    r_idx = np.arange(L.size)
    found = np.isfinite(Cm[g, r_idx])
    # refine around the best grid point
    lo = A[np.maximum(g - 1, 0), r_idx]
    hi = A[np.minimum(g + 1, n_grid - 1), r_idx]
    t2 = np.linspace(0.0, 1.0, 33)[:, None]
    A2 = lo[None] + t2 * (hi - lo)[None]
    B2, C2 = _b_of_a(A2, p_rx, p_tx, uA, uD, L[None])
    ok2 = (B2 >= d_min) & (C2 >= 0) & np.isfinite(B2)
    C2m = np.where(ok2, C2, np.inf)
    g2 = np.argmin(C2m, axis=0)
    better = np.isfinite(C2m[g2, r_idx]) & (C2m[g2, r_idx] <= Cm[g, r_idx])
    a = np.where(better, A2[g2, r_idx], A[g, r_idx])
    b = np.where(better, B2[g2, r_idx], B[g, r_idx])
    c = np.where(better, C2m[g2, r_idx], Cm[g, r_idx])
    single = ~found
    a = np.where(single, a_sb, a)
    lbs = p_rx[None] + a[:, None] * uA
    b = np.where(single, np.linalg.norm(lbs - p_tx[None], axis=1), b)
    c = np.where(single, 0.0, c)
    return a, b, c, single
