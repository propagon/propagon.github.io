"""Linear per-resource-element equalisers (zero forcing and MMSE).

Module 4 of Propagon Link adds channel estimation and non-linear detectors; this module gives
the linear detectors that every link needs, for known (perfect) or estimated channels.

For ``y = H x + n`` with unit-energy symbols and noise variance ``n0`` per receive antenna:

* ZF: ``x_hat = (H^H H)^-1 H^H y``, post-equalisation noise variance ``n0 [(H^H H)^-1]_ii``;
* MMSE: ``G = (H^H H + n0 I)^-1 H^H``, ``mu_i = [G H]_ii``, unbiased output ``x_i = [G y]_i / mu_i``
  with noise-plus-interference variance ``(1 - mu_i) / mu_i``.

The returned variance feeds the soft demapper directly.
"""
from __future__ import annotations

import numpy as np


def equalize(y, H, n0: float, method: str = "mmse"):
    """Equalise a received grid.

    ``y`` is ``(n_rx, n_sc, n_symbols)``, ``H`` ``(n_symbols, n_sc, n_rx, n_layers)`` (as from
    :func:`propagon.link.channel.frequency_channel`, possibly times a precoder). Returns
    ``(x_hat (n_layers, n_sc, n_symbols), noise_var (same shape))``.
    """
    y = np.asarray(y)
    if y.ndim == 2:
        y = y[None]
    H = np.asarray(H)
    U = H.shape[3]
    Y = np.transpose(y, (2, 1, 0))[..., None]                  # (S, K, R, 1)
    Hh = np.conj(np.swapaxes(H, -1, -2))                      # (S, K, U, R)
    A = Hh @ H                                                # (S, K, U, U)
    n0 = float(max(n0, 1e-30))
    eye = np.eye(U)
    if method == "zf":
        Ai = np.linalg.inv(A + 1e-12 * eye)
        x = (Ai @ Hh @ Y)[..., 0]
        var = n0 * np.real(np.diagonal(Ai, axis1=-2, axis2=-1))
    elif method == "mmse":
        Ai = np.linalg.inv(A + n0 * eye)
        G = Ai @ Hh
        mu = np.real(np.diagonal(G @ H, axis1=-2, axis2=-1))
        mu = np.clip(mu, 1e-12, 1 - 1e-12)
        x = (G @ Y)[..., 0] / mu
        var = (1 - mu) / mu
    else:
        raise ValueError("method must be 'zf' or 'mmse'")
    return np.transpose(x, (2, 1, 0)), np.transpose(var, (2, 1, 0))
