"""Soft MIMO detection and layer mapping (Propagon Link module 4).

For ``y = H x + n`` on each resource element (``n_rx`` antennas, ``n_layers`` unit-energy
symbols of one constellation, complex noise of variance ``n0`` per antenna), :func:`detect`
returns max-log LLRs ``ln P(b=0)/P(b=1)`` of every bit of every layer:

* ``"zf"`` / ``"mmse"``: linear equalisation, then the per-layer soft demapper with the
  post-equalisation noise-plus-interference variance (see :mod:`propagon.link.equalizer`);
* ``"ml"``: exhaustive max-log maximum likelihood over all ``M^n_layers`` hypotheses;
* ``"kbest"``: breadth-first sphere decoding (K-best) on the QR decomposition of the channel
  with its columns sorted by increasing norm, keeping the ``k`` best partial paths per layer
  and every extension of them at the last layer.  LLRs come from that final list; a bit value
  missing from it takes the list's largest metric.  With ``k >= M^(n_layers - 1)`` no path is
  ever dropped and the result equals ML.

:func:`layer_map` / :func:`layer_demap` are the codeword-to-layer mapping of TS 38.211
Table 7.3.1.3-1 for one codeword: ``x^(j)(i) = d(v i + j)``.
"""
from __future__ import annotations

import itertools

import numpy as np

from .modulation import bits_per_symbol, constellation, demodulate, scheme_name


def layer_map(d, n_layers: int) -> np.ndarray:
    """Symbols ``d`` of one codeword (last axis) onto ``n_layers`` layers: ``(..., v, M / v)``."""
    d = np.asarray(d)
    v = int(n_layers)
    if not 1 <= v <= 4:
        raise ValueError("one codeword carries 1 to 4 layers (TS 38.211 Table 7.3.1.3-1)")
    if d.shape[-1] % v:
        raise ValueError(f"{d.shape[-1]} symbols do not split onto {v} layers")
    return np.swapaxes(d.reshape(d.shape[:-1] + (-1, v)), -1, -2)


def layer_demap(x) -> np.ndarray:
    """Inverse of :func:`layer_map`: ``(..., v, M_layer)`` back to ``(..., v M_layer)``."""
    x = np.asarray(x)
    return np.swapaxes(x, -1, -2).reshape(x.shape[:-2] + (-1,))


def _linear(y, H, n0, method):
    Hh = np.conj(np.swapaxes(H, -1, -2))
    A = Hh @ H
    U = H.shape[-1]
    eye = np.eye(U)
    n0 = np.maximum(np.broadcast_to(np.asarray(n0, float), y.shape[:1]), 1e-30)[:, None, None]
    if method == "zf":
        Ai = np.linalg.inv(A + 1e-12 * eye)
        x = (Ai @ Hh @ y[..., None])[..., 0]
        var = n0[:, :, 0] * np.real(np.diagonal(Ai, axis1=-2, axis2=-1))
    else:
        G = np.linalg.inv(A + n0 * eye) @ Hh
        mu = np.clip(np.real(np.diagonal(G @ H, axis1=-2, axis2=-1)), 1e-12, 1 - 1e-12)
        x = (G @ y[..., None])[..., 0] / mu
        var = (1 - mu) / mu
    return x, var


KBEST_LLR_MAX = 20.0


def _symbol_llrs(m, lab, n0):
    """Max-log LLRs of one layer from ``m (n, M)``, the smallest metric with that layer's symbol
    equal to each constellation point (inf where no hypothesis has it); a bit value without any
    hypothesis takes the largest finite metric, but at least the smallest plus ``KBEST_LLR_MAX * n0``
    (so a bit that every surviving path agrees on gets a confident LLR, not zero)."""
    fin = np.isfinite(m)
    big = np.max(np.where(fin, m, -np.inf), axis=1, keepdims=True)
    small = np.min(m, axis=1, keepdims=True)
    big = np.maximum(big, small + KBEST_LLR_MAX * np.asarray(n0, float).reshape(-1, 1))
    m = np.where(fin, m, big)
    q = lab.shape[1]
    out = np.empty((m.shape[0], q))
    for b in range(q):
        one = lab[:, b].astype(bool)
        out[:, b] = np.min(m[:, one], axis=1) - np.min(m[:, ~one], axis=1)
    return out / n0[:, None]


def _ml(y, H, n0, pts, lab, max_hypotheses):
    n, R, U = H.shape
    M, q = lab.shape
    nh = M ** U
    if nh > max_hypotheses:
        raise ValueError(f"ML over {nh} hypotheses: use method='kbest' (or raise max_hypotheses)")
    idx = np.array(list(itertools.product(range(M), repeat=U)))        # (nh, U), layer 0 slowest
    X = pts[idx]                                                        # (nh, U)
    out = np.empty((n, U, q))
    step = max(1, (1 << 21) // max(1, R * nh))
    for a in range(0, n, step):
        b = min(n, a + step)
        e = y[a:b, :, None] - H[a:b] @ X.T                              # (m, R, nh)
        d = np.sum(e.real ** 2 + e.imag ** 2, axis=1).reshape((b - a,) + (M,) * U)
        for u in range(U):
            mu = d.min(axis=tuple(1 + w for w in range(U) if w != u)) if U > 1 else d
            out[a:b, u] = _symbol_llrs(mu, lab, n0[a:b])
    return out


def _kbest(y, H, n0, pts, lab, k):
    n, R, U = H.shape
    M, q = lab.shape
    if R < U:
        raise ValueError("K-best needs at least as many receive antennas as layers")
    order = np.argsort(np.sum(np.abs(H) ** 2, axis=1), axis=1)          # weakest first: detected last
    Hp = np.take_along_axis(H, order[:, None, :], axis=2)
    Q, Rm = np.linalg.qr(Hp)
    z = np.einsum("nru,nr->nu", np.conj(Q), y)                          # (n, U)
    ar = np.arange(n)[:, None]
    if U == 1:
        d = np.abs(z[:, :1] - Rm[:, 0, 0, None] * pts[None]) ** 2      # (n, M)
        return _symbol_llrs(d, lab, n0)[:, None]
    # layers U-1 .. 1 keep the k best partial paths; paths[..., t] is the point of sorted layer U-1-t
    d = np.abs(z[:, U - 1, None] - Rm[:, U - 1, U - 1, None] * pts[None]) ** 2   # (n, M)
    paths = np.broadcast_to(np.arange(M), (n, M))[..., None]
    if k < M:
        sel = np.argpartition(d, k - 1, axis=1)[:, :k]
        d, paths = d[ar, sel], paths[ar, sel]
    for i in range(U - 2, 0, -1):
        sym = pts[paths[..., ::-1]]                                     # layers i+1 .. U-1
        c = np.einsum("nj,npj->np", Rm[:, i, i + 1:], sym)
        cand = (d[..., None] + np.abs(z[:, i, None, None] - c[..., None] - Rm[:, i, i, None, None] * pts) ** 2)
        P = paths.shape[1]
        new = np.concatenate([np.broadcast_to(paths[:, :, None, :], (n, P, M, paths.shape[2])),
                              np.broadcast_to(np.arange(M)[None, None, :, None], (n, P, M, 1))], axis=3)
        cand, new = cand.reshape(n, P * M), new.reshape(n, P * M, -1)
        if k < P * M:
            sel = np.argpartition(cand, k - 1, axis=1)[:, :k]
            d, paths = cand[ar, sel], new[ar, sel]
        else:
            d, paths = cand, new
    # layer 0: every extension of every path (n, P, M)
    sym = pts[paths[..., ::-1]]
    c = np.einsum("nj,npj->np", Rm[:, 0, 1:], sym)
    full = d[..., None] + np.abs(z[:, 0, None, None] - c[..., None] - Rm[:, 0, 0, None, None] * pts) ** 2
    out = np.empty((n, U, q))
    m0 = full.min(axis=1)                                               # sorted layer 0: (n, M)
    best_p = full.min(axis=2)                                           # best over layer 0, per path
    lay = order                                                         # sorted position -> original layer
    out[ar[:, 0], lay[:, 0]] = _symbol_llrs(m0, lab, n0)
    for t in range(1, U):
        col = paths[..., U - 1 - t]                                     # point of sorted layer t per path
        mt = np.full((n, M), np.inf)
        for sidx in range(M):
            mt[:, sidx] = np.min(np.where(col == sidx, best_p, np.inf), axis=1)
        out[ar[:, 0], lay[:, t]] = _symbol_llrs(mt, lab, n0)
    return out


def detect(y, H, n0, scheme: str, method: str = "mmse", k: int = 16, demapper: str = "maxlog",
           max_hypotheses: int = 1 << 16) -> np.ndarray:
    """LLRs ``(n_re, n_layers, bits per symbol)`` of ``y (n_re, n_rx)`` with ``H (n_re, n_rx, n_layers)``.

    ``n0`` is the noise variance per receive antenna (scalar or per RE).  ``method`` is
    ``"zf"``, ``"mmse"``, ``"ml"`` or ``"kbest"`` (with ``k`` survivors); ``demapper``
    (``"maxlog"`` or ``"exact"``) applies to the linear detectors.
    """
    y = np.asarray(y, complex)
    H = np.asarray(H, complex)
    if y.ndim == 1:
        y = y[:, None]
    if H.ndim == 2:
        H = H[..., None]
    n, R, U = H.shape
    if y.shape != (n, R):
        raise ValueError(f"y must be ({n}, {R}) for H of shape {H.shape}")
    sch = scheme_name(scheme)
    q = bits_per_symbol(sch)
    n0v = np.maximum(np.broadcast_to(np.asarray(n0, float), (n,)).astype(float), 1e-30)
    if method in ("zf", "mmse"):
        x, var = _linear(y, H, n0v, method)
        out = np.empty((n, U, q))
        for u in range(U):
            out[:, u] = demodulate(x[:, u], sch, var[:, u], demapper).reshape(n, q)
        return out
    if sch == "pi/2-bpsk":
        raise ValueError("ML and K-best detection support BPSK and QAM, not pi/2-BPSK")
    pts, lab = constellation(sch)
    pts = np.asarray(pts, complex)
    lab = np.asarray(lab, np.int8).reshape(pts.size, q)
    if method == "ml":
        return _ml(y, H, n0v, pts, lab, max_hypotheses)
    if method == "kbest":
        k = max(1, int(k))
        M = pts.size
        step = max(1, (1 << 22) // (min(k, M ** max(U - 1, 0)) * M * (2 * U + 2)))
        out = np.empty((n, U, q))
        for a in range(0, n, step):
            b = min(n, a + step)
            out[a:b] = _kbest(y[a:b], H[a:b], n0v[a:b], pts, lab, k)
        return out
    raise ValueError("method must be 'zf', 'mmse', 'ml' or 'kbest'")
