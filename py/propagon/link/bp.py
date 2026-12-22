"""Belief propagation for any binary parity-check matrix, with weighted BP and EXIT tracking.

* :func:`bp_decode` - flooding belief propagation on the Tanner graph of any ``H`` (LDPC codes
  from :func:`~propagon.link.linear.load_alist` or :func:`~propagon.link.linear.regular_ldpc`,
  BCH and other dense codes, the NR LDPC matrices of :func:`~propagon.link.ldpc.parity_check_matrix`).
  Check-node rules: ``"bp"`` (tanh rule), ``"bp-phi"`` (the same in the phi domain), ``"ms"``
  (min-sum), ``"nms"`` (normalised, ``alpha``) and ``"oms"`` (offset, ``beta``).
* Weighted BP (Nachmani et al. 2016): ``weights`` multiply the variable-to-check messages, one
  weight per edge (shared by all iterations) or one per edge and iteration.  The weights are
  trained with the PyTorch engine (:class:`propagon.link.engine.BPDecoder`); this NumPy decoder
  runs trained weights.
* ``track_exit=True`` records, after every iteration, the mutual information between the
  transmitted bits and the variable-to-check and check-to-variable messages (an EXIT
  trajectory, see :mod:`propagon.link.exitchart`).

Bits are int8 0/1 and LLRs are ``ln P(0)/P(1)``.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

CN_RULES = ("bp", "bp-phi", "ms", "nms", "oms")
#: Messages are clipped to +-LLR_MAX.
LLR_MAX = 30.0


@dataclass(frozen=True, eq=False)
class TannerGraph:
    """Edges of ``H`` (sorted by check), padded per check and per variable for vector maths."""

    H: np.ndarray
    rows: np.ndarray        # (E,) check of each edge
    cols: np.ndarray        # (E,) variable of each edge
    check_edges: np.ndarray  # (M, dc_max) edge indices, E = padding
    var_edges: np.ndarray   # (N, dv_max) edge indices, E = padding

    @property
    def n_edges(self) -> int:
        return int(self.rows.size)

    def edges_of(self, check_values):
        """(B, M, dc_max) padded values -> (B, E) edge values."""
        mask = self.check_edges < self.n_edges
        return check_values[:, mask]


def _pad(groups, fill):
    w = max((len(g) for g in groups), default=1)
    out = np.full((len(groups), max(w, 1)), fill, np.int64)
    for i, g in enumerate(groups):
        out[i, :len(g)] = g
    return out


def tanner_graph(H) -> TannerGraph:
    """Tanner graph of the parity-check matrix ``H``: its edges grouped by check node and by variable node, for :func:`bp_decode`."""
    H = (np.asarray(H) % 2).astype(np.int8)
    rows, cols = np.nonzero(H)                     # row-major: sorted by check
    E = rows.size
    eidx = np.arange(E)
    ce = _pad(np.split(eidx, np.cumsum(np.bincount(rows, minlength=H.shape[0]))[:-1]), E)
    order = np.argsort(cols, kind="stable")
    ve = _pad(np.split(eidx[order], np.cumsum(np.bincount(cols, minlength=H.shape[1]))[:-1]), E)
    return TannerGraph(H, rows, cols, ce, ve)


@lru_cache(maxsize=32)
def _graph_cached(key, shape):
    H = np.unpackbits(np.frombuffer(key, np.uint8))[: shape[0] * shape[1]].reshape(shape)
    return tanner_graph(H)


def _graph(H):
    if isinstance(H, TannerGraph):
        return H
    H = (np.asarray(H) % 2).astype(np.uint8)
    return _graph_cached(np.packbits(H).tobytes(), H.shape)


class BPResult(NamedTuple):
    bits: np.ndarray         # (..., n) hard decisions of the code bits
    llr: np.ndarray          # (..., n) a-posteriori LLRs
    iterations: np.ndarray   # (...) iterations used
    converged: np.ndarray    # (...) all parity checks satisfied
    exit_vn: np.ndarray      # (iterations,) MI of variable-to-check messages (track_exit) or empty
    exit_cn: np.ndarray      # (iterations,) MI of check-to-variable messages (track_exit) or empty


def _phi(x):
    x = np.clip(x, 1e-12, LLR_MAX)
    return -np.log(np.tanh(0.5 * x))


def check_update(Q, rule="bp", alpha=0.75, beta=0.5):
    """Extrinsic check-to-variable messages from padded messages ``Q`` (..., dc_max).

    Padding entries must be ``+inf`` (they do not change any product or minimum).
    """
    neg = np.signbit(Q)
    sgn = np.where(neg ^ np.logical_xor.reduce(neg, axis=-1, keepdims=True), -1.0, 1.0)
    a = np.abs(Q)
    if rule == "bp":
        t = np.where(np.isinf(a), 1.0, np.tanh(0.5 * np.minimum(a, LLR_MAX)))
        t = np.maximum(t, 1e-300)
        prod = np.prod(t, axis=-1, keepdims=True) / t
        mag = 2.0 * np.arctanh(np.minimum(prod, 1.0 - 1e-16))
    elif rule == "bp-phi":
        p = np.where(np.isinf(a), 0.0, _phi(a))
        mag = _phi(np.maximum(p.sum(axis=-1, keepdims=True) - p, 1e-12))
    elif rule in ("ms", "nms", "oms"):
        m1 = a.min(axis=-1, keepdims=True)
        is1 = a == m1
        first = is1 & (np.cumsum(is1, axis=-1) == 1)
        m2 = np.where(first, np.inf, a).min(axis=-1, keepdims=True)
        mag = np.where(first, m2, m1)
        if rule == "nms":
            mag = mag * alpha
        elif rule == "oms":
            mag = np.maximum(mag - beta, 0.0)
    else:
        raise ValueError(f"rule must be one of {CN_RULES}")
    return np.clip(sgn * mag, -LLR_MAX, LLR_MAX)


def _mi(msgs, signs):
    """Mutual information of LLR messages with the bits they describe (sign-corrected)."""
    from .exitchart import llr_to_mi
    return llr_to_mi(msgs * signs)


def bp_decode(llr, H, max_iter: int = 20, rule: str = "bp", alpha: float = 0.75, beta: float = 0.5,
              weights=None, early_stop: bool = True, track_exit: bool = False, codeword=None) -> BPResult:
    """Flooding BP decoding of channel LLRs (..., n) on the graph of ``H`` (m, n).

    ``weights``: (E,) or (max_iter, E) multipliers of the variable-to-check messages, in the
    edge order of :func:`tanner_graph` (row-major nonzeros of ``H``).  ``codeword`` (..., n)
    gives the transmitted bits for ``track_exit`` (default all-zero).
    """
    g = _graph(H)
    L = np.asarray(llr, dtype=np.float64)
    lead, n = L.shape[:-1], L.shape[-1]
    if n != g.H.shape[1]:
        raise ValueError(f"expected n = {g.H.shape[1]} LLRs, got {n}")
    L = np.clip(L.reshape(-1, n), -LLR_MAX, LLR_MAX)
    B, E = L.shape[0], g.n_edges
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    if w is not None and w.shape[-1] != E:
        raise ValueError(f"weights need {E} entries per iteration (one per edge)")
    sgn = None
    if track_exit:
        c = np.zeros((B, n)) if codeword is None else np.asarray(codeword).reshape(B, n)
        sgn = 1.0 - 2.0 * c[:, g.cols]
    c2v = np.zeros((B, E))
    total = L.copy()
    iters = np.zeros(B, int)
    done = np.zeros(B, bool)
    ev, ec = [], []
    for it in range(int(max_iter)):
        act = ~done
        v2c = total[:, g.cols] - c2v
        if w is not None:
            v2c = v2c * (w[it] if w.ndim == 2 else w)
        v2c = np.clip(v2c, -LLR_MAX, LLR_MAX)
        if track_exit:
            ev.append(_mi(v2c, sgn))
        Q = np.concatenate([v2c, np.full((B, 1), np.inf)], axis=1)[:, g.check_edges]
        new = g.edges_of(check_update(Q, rule, alpha, beta))
        c2v = np.where(act[:, None], new, c2v)
        if track_exit:
            ec.append(_mi(c2v, sgn))
        C = np.concatenate([c2v, np.zeros((B, 1))], axis=1)[:, g.var_edges]
        total = np.where(act[:, None], L + C.sum(axis=-1), total)
        iters += act
        hard = (total < 0).astype(np.int64)
        ok = ~(((hard @ g.H.T.astype(np.int64)) % 2).any(axis=1))
        if early_stop and not track_exit:
            done |= ok
            if done.all():
                break
    hard = (total < 0).astype(np.int8)
    ok = ~(((hard.astype(np.int64) @ g.H.T.astype(np.int64)) % 2).any(axis=1))
    return BPResult(hard.reshape(lead + (n,)), total.reshape(lead + (n,)), iters.reshape(lead),
                    ok.reshape(lead), np.array(ev), np.array(ec))
