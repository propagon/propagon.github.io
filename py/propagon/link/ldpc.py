"""LDPC codes of NR, 3GPP TS 38.212 Clauses 5.2.2, 5.3.2 and 5.4.2.

* :func:`ldpc_segmentation` - code block segmentation, lifting size and filler bits (Clause 5.2.2);
* :func:`ldpc_encode` - systematic encoding with base graph 1 or 2 and any lifting size
  (Clause 5.3.2, base graphs and lifting sets from Tables 5.3.2-1 to 5.3.2-3);
* :func:`ldpc_decode` - layered belief propagation (exact sum-product, normalised or offset
  min-sum) with early stopping, vectorised over code blocks and the lifting size;
* :func:`ldpc_rate_match` / :func:`ldpc_rate_recover` - circular buffer with redundancy versions,
  limited buffer (``ncb``), filler-bit skipping and bit interleaving (Clause 5.4.2), and the
  soft inverse with LLR combining of repeated bits (and of earlier HARQ transmissions).

Bits are int8 0/1, LLRs are ``ln P(0)/P(1)`` (positive means 0), as in the demapper.  The
circulant ``I(P)`` is the identity shifted right ``P`` times: check ``r`` of a block row sees
variable ``(r + P) mod Z`` of the block column.
"""
from functools import cache, lru_cache
from typing import NamedTuple

import numpy as np

from .tables import coding_tables

#: Maximum code block size K_cb of base graphs 1 and 2.
KCB = {1: 8448, 2: 3840}
#: LLR given to bits known to be 0 (filler bits).
LLR_KNOWN = 1000.0
_DIMS = {1: (46, 68, 22), 2: (42, 52, 10)}      # base graph rows, columns, systematic columns
_K0 = {1: (0, 17, 33, 56), 2: (0, 13, 25, 43)}  # Table 5.4.2.1-2 numerators (/66 Z_c, /50 Z_c)


@cache
def lifting_sizes() -> dict:
    """All lifting sizes Z of Table 5.3.2-1 mapped to their set index i_LS."""
    return {z: i for i, zs in enumerate(coding_tables()["lifting_sets"]) for z in zs}


def ldpc_segmentation(B: int, bg: int) -> dict:
    """Code block segmentation for LDPC (TS 38.212 Clause 5.2.2).

    ``B`` is the transport block length with its CRC.  Returns ``C`` code blocks of ``K`` bits
    (``K' = K - n_filler`` information and CRC bits, then filler), CRC length ``L`` per block,
    lifting size ``Z``, set index ``ils`` and ``Kb``.
    """
    B, bg = int(B), int(bg)
    if bg not in KCB:
        raise ValueError("bg must be 1 or 2")
    kcb = KCB[bg]
    if B <= kcb:
        L, C, Bp = 0, 1, B
    else:
        L = 24
        C = -(-B // (kcb - L))
        Bp = B + C * L
    if Bp % C:
        raise ValueError(f"B' = {Bp} is not a multiple of C = {C}; use a TBS from transport_block_size()")
    Kp = Bp // C
    if bg == 1:
        kb = 22
    else:
        kb = 10 if B > 640 else 9 if B > 560 else 8 if B > 192 else 6
    zs = sorted(lifting_sizes())
    Z = next(z for z in zs if kb * z >= Kp)
    K = (22 if bg == 1 else 10) * Z
    return {"bg": bg, "C": C, "L": L, "Kp": Kp, "K": K, "Z": Z, "ils": lifting_sizes()[Z],
            "Kb": kb, "n_filler": K - Kp, "N": (66 if bg == 1 else 50) * Z}


class _Graph:
    """Lifted parity-check structure of one base graph and lifting size."""

    def __init__(self, bg: int, Z: int):
        if Z not in lifting_sizes():
            raise ValueError(f"Z = {Z} is not an NR lifting size")
        ils = lifting_sizes()[Z]
        edges = coding_tables()[f"bg{bg}"]
        self.bg, self.Z = bg, Z
        self.rows, self.cols, self.kb = _DIMS[bg]
        self.K = self.kb * Z
        self.N = (self.cols - 2) * Z
        r = np.array([e[0] for e in edges])
        c = np.array([e[1] for e in edges])
        P = np.array([e[2][ils] for e in edges]) % Z
        self.edge_row, self.edge_col, self.edge_shift = r, c, P
        self.row_ptr = np.searchsorted(r, np.arange(self.rows + 1))
        z = np.arange(Z)
        self.var_idx = c[:, None] * Z + (z[None, :] + P[:, None]) % Z      # (edges, Z)
        self._encoder_plan()

    def _encoder_plan(self):
        kb = self.kb
        r, c, P = self.edge_row, self.edge_col, self.edge_shift
        core_cols = set(range(kb, kb + 4))
        core_rows = sorted(set(r[np.isin(c, list(core_cols))]) & set(range(4)))
        # Column kb summed over the core rows must leave one circulant (the others cancel).
        shifts = {}
        for i in core_rows:
            for e in range(self.row_ptr[i], self.row_ptr[i + 1]):
                if c[e] in core_cols:
                    shifts.setdefault(c[e], []).append(int(P[e]))
        odd = {}
        for col, ss in shifts.items():
            left = [s for s in set(ss) if ss.count(s) % 2]
            odd[col] = left
        if len(odd[kb]) != 1 or any(odd[col] for col in core_cols - {kb}):
            raise RuntimeError("unexpected LDPC core structure")
        self.p0_shift = odd[kb][0]
        self.core_rows = core_rows
        # Peeling order: rows with exactly one unknown core parity column.
        known, order = {kb}, []
        pending = list(core_rows)
        while pending:
            for i in pending:
                cols = [int(c[e]) for e in range(self.row_ptr[i], self.row_ptr[i + 1]) if c[e] in core_cols]
                unknown = [x for x in cols if x not in known]
                if len(unknown) <= 1:
                    pending.remove(i)
                    if unknown:
                        order.append((i, unknown[0]))
                        known.add(unknown[0])
                    break
            else:
                raise RuntimeError("LDPC core cannot be peeled")
        self.peel = order
        self.info_edges = np.flatnonzero(c < kb)

    # --- encoder -----------------------------------------------------------------------------
    def encode(self, cbits: np.ndarray) -> np.ndarray:
        """Full codeword x (n, cols*Z) with H x = 0 from systematic bits (n, K)."""
        Z, kb = self.Z, self.kb
        n = cbits.shape[0]
        x = np.zeros((n, self.cols * Z), np.int8)
        x[:, :self.K] = cbits
        ptr, c, P = self.row_ptr, self.edge_col, self.edge_shift

        def row_sum(i, skip=()):
            sel = [e for e in range(ptr[i], ptr[i + 1]) if c[e] not in skip]
            return np.bitwise_xor.reduce(x[:, self.var_idx[sel]], axis=1)

        core = set(range(kb, kb + 4))
        lam = {i: row_sum(i, skip=core) for i in self.core_rows}
        s = np.bitwise_xor.reduce(np.stack([lam[i] for i in self.core_rows]), axis=0)
        x[:, kb * Z:(kb + 1) * Z] = np.roll(s, self.p0_shift, axis=-1)
        for i, col in self.peel:
            e_u = next(e for e in range(ptr[i], ptr[i + 1]) if c[e] == col)
            t = row_sum(i, skip=(col,))
            x[:, col * Z:(col + 1) * Z] = np.roll(t, int(P[e_u]), axis=-1)
        for i in range(4, self.rows):
            col = kb + i
            e_u = next(e for e in range(ptr[i], ptr[i + 1]) if c[e] == col)
            t = row_sum(i, skip=(col,))
            x[:, col * Z:(col + 1) * Z] = np.roll(t, int(P[e_u]), axis=-1)
        return x

    def syndrome(self, x: np.ndarray, n_rows: int | None = None) -> np.ndarray:
        """Parity checks (n, rows*Z) of codewords x (n, cols*Z); all zero for a codeword."""
        n_rows = self.rows if n_rows is None else n_rows
        e1 = self.row_ptr[n_rows]
        g = x[:, self.var_idx[:e1]].astype(np.int32)
        s = np.add.reduceat(g, self.row_ptr[:n_rows], axis=1) & 1
        return s.reshape(x.shape[0], -1)


@lru_cache(maxsize=32)
def _graph(bg: int, Z: int) -> _Graph:
    return _Graph(int(bg), int(Z))


def parity_check_matrix(bg: int, Z: int) -> np.ndarray:
    """Dense lifted parity-check matrix H (rows*Z x cols*Z), for small Z and tests."""
    g = _graph(bg, Z)
    H = np.zeros((g.rows * Z, g.cols * Z), np.int8)
    rr = g.edge_row[:, None] * Z + np.arange(Z)[None, :]
    H[rr.ravel(), g.var_idx.ravel()] = 1
    return H


def ldpc_encode(bits, bg: int, Z: int) -> np.ndarray:
    """Encode systematic bits ``c`` (..., K = 22Z or 10Z) into ``d`` (..., N = 66Z or 50Z).

    Filler bits must be passed as 0 (TS 38.212 Clause 5.3.2 encodes them as 0); the first 2Z
    systematic bits are punctured, as in the specification.
    """
    g = _graph(bg, Z)
    c = np.asarray(bits).astype(np.int8)
    if c.shape[-1] != g.K:
        raise ValueError(f"expected K = {g.K} bits per block, got {c.shape[-1]}")
    lead = c.shape[:-1]
    x = g.encode(c.reshape(-1, g.K))
    return x[:, 2 * Z:].reshape(lead + (g.N,))


class LDPCResult(NamedTuple):
    bits: np.ndarray        # (..., K) hard decisions of the systematic bits
    llr: np.ndarray         # (..., K) a-posteriori LLRs of the systematic bits
    iterations: np.ndarray  # (...) iterations used
    converged: np.ndarray   # (...) all parity checks satisfied


def _check_update(Q, algorithm, alpha, beta):
    """Extrinsic check-to-variable messages of one layer; Q is (degree, Z, n)."""
    if algorithm == "bp":
        # tanh rule, in place; an exact zero becomes a tiny value so that the division stays
        # defined, and 2 artanh(x) = ln((1 + x) / (1 - x))
        t = np.multiply(Q, 0.5)
        np.tanh(t, out=t)
        t[t == 0.0] = 1e-300
        np.divide(np.prod(t, axis=0), t, out=t)
        np.clip(t, -1.0 + 1e-16, 1.0 - 1e-16, out=t)
        num = 1.0 + t
        np.subtract(1.0, t, out=t)
        num /= t
        return np.log(num, out=num)
    neg = np.signbit(Q)
    flip = neg ^ np.logical_xor.reduce(neg, axis=0)
    a = np.abs(Q)
    m1 = a.min(axis=0)
    is1 = a == m1
    m2 = np.where(is1, np.inf, a).min(axis=0)
    m2 = np.where(is1.sum(axis=0) > 1, m1, m2)
    mag = np.where(is1, m2, m1)
    if algorithm == "nms":
        mag *= alpha
    elif algorithm == "oms":
        mag = np.maximum(mag - beta, 0.0)
    elif algorithm != "ms":
        raise ValueError("algorithm must be 'bp', 'nms', 'oms' or 'ms'")
    return np.where(flip, -mag, mag)


#: Largest number of check-to-variable messages (edges x Z x blocks) decoded in one batch;
#: bigger batches are split, which bounds the memory (about 8 bytes each) at no loss in speed.
MAX_BATCH_MESSAGES = 1 << 22


def ldpc_decode(llr, bg: int, Z: int, n_filler: int = 0, max_iter: int = 20, algorithm: str = "bp",
                alpha: float = 0.75, beta: float = 0.5, early_stop: bool = True,
                schedule: str = "layered") -> LDPCResult:
    """LDPC decoding of rate-recovered LLRs ``llr`` (..., N) of ``d``.

    ``algorithm``: ``"bp"`` exact sum-product (tanh rule, default), ``"nms"`` normalised
    min-sum (factor ``alpha``), ``"oms"`` offset min-sum (``beta``) or ``"ms"`` plain min-sum.
    ``schedule="layered"`` takes the parity checks row by row, each with the results of the rows
    before it; ``"flooding"`` updates all checks at once, as Sionna and MATLAB do by default,
    which takes more iterations to converge.
    Rows whose parity bits were never transmitted are skipped (they cannot change the
    result).  A block stops when all its parity checks hold (``early_stop``).  Blocks are
    decoded together, in batches of at most :data:`MAX_BATCH_MESSAGES` messages.
    """
    if algorithm not in ("bp", "nms", "oms", "ms"):
        raise ValueError("algorithm must be 'bp', 'nms', 'oms' or 'ms'")
    if schedule not in ("layered", "flooding"):
        raise ValueError("schedule must be 'layered' or 'flooding'")
    g = _graph(bg, Z)
    y = np.asarray(llr, dtype=np.float64)
    if y.shape[-1] != g.N:
        raise ValueError(f"expected N = {g.N} LLRs per block, got {y.shape[-1]}")
    lead = y.shape[:-1]
    y = y.reshape(-1, g.N)
    step = max(1, MAX_BATCH_MESSAGES // (int(g.row_ptr[-1]) * Z))
    parts = [_decode_batch(y[i:i + step], g, Z, n_filler, max_iter, algorithm, alpha, beta, early_stop, schedule)
             for i in range(0, max(y.shape[0], 1), step)]
    out = np.concatenate([p[0] for p in parts], axis=0)
    iters = np.concatenate([p[1] for p in parts])
    conv = np.concatenate([p[2] for p in parts])
    bits = (out < 0).astype(np.int8)
    return LDPCResult(bits.reshape(lead + (g.K,)), out.astype(np.float32).reshape(lead + (g.K,)),
                      iters.reshape(lead), conv.reshape(lead))


def ldpc_observable(llr, bg: int, Z: int, n_filler: int = 0, max_iter: int = 20) -> np.ndarray:
    """Which bits of ``c`` (..., K) any channel information reaches, as erasure decoding finds it.

    ``llr`` are rate-recovered LLRs (..., N) as for :func:`ldpc_decode`.  A bit is observed when
    its LLR is not zero (filler bits are known), or when a parity check has it as its only
    unobserved bit, repeated over the rows in the decoder's order for up to ``max_iter``
    iterations.  These are the bits that belief propagation leaves at exactly zero; testing the
    decoder's output for zeros instead would also catch saturated messages that cancel at high
    SNR, where every bit is observed.
    """
    g = _graph(bg, Z)
    y = np.asarray(llr)
    if y.shape[-1] != g.N:
        raise ValueError(f"expected N = {g.N} LLRs per block, got {y.shape[-1]}")
    lead = y.shape[:-1]
    y = y.reshape(-1, g.N)
    n = y.shape[0]
    known = np.zeros((g.cols * Z, n), bool)
    known[2 * Z:] = (y != 0).T
    if n_filler:
        known[g.K - n_filler:g.K] = True
    used = np.flatnonzero(np.any(known.reshape(g.cols, Z * n), axis=1))
    last = int(used.max()) if used.size else g.kb + 3
    n_rows = min(g.rows, max(4, last - g.kb + 1))
    ptr = g.row_ptr
    for _ in range(int(max_iter)):
        changed = False
        for i in range(n_rows):
            idx = g.var_idx[ptr[i]:ptr[i + 1]]
            k = known[idx]
            one = np.count_nonzero(~k, axis=0) == 1          # exactly one unobserved bit
            if one.any():
                known[idx] = k | one[None]
                changed = True
        if not changed:
            break
    return known[:g.K].T.reshape(lead + (g.K,))


def _decode_batch(y, g, Z, n_filler, max_iter, algorithm, alpha, beta, early_stop, schedule="layered"):
    """Decode one batch ``y`` (n, N): a-posteriori LLRs (n, K), iterations (n,), converged (n,)."""
    n = y.shape[0]
    dtype = np.float64 if algorithm == "bp" else np.float32
    L = np.zeros((g.cols * Z, n), dtype)           # batch last: gathers copy whole rows
    L[2 * Z:] = y.T
    if n_filler:
        L[g.K - n_filler:g.K] = LLR_KNOWN
    used = np.flatnonzero(np.any(L.reshape(g.cols, Z * n) != 0, axis=1))
    last = int(used.max()) if used.size else g.kb + 3
    n_rows = min(g.rows, max(4, last - g.kb + 1))
    ptr = g.row_ptr
    e_end = ptr[n_rows]
    R = np.zeros((e_end, Z, n), dtype)
    active = np.arange(n)
    out = np.empty((g.K, n), dtype)
    iters = np.full(n, max_iter, np.int32)
    conv = np.zeros(n, bool)
    flooding = schedule == "flooding"
    ch = L                                         # flooding: the channel's LLRs
    for it in range(1, max_iter + 1):
        new = ch.copy() if flooding else L
        for i in range(n_rows):
            e0, e1 = ptr[i], ptr[i + 1]
            idx = g.var_idx[e0:e1]
            Q = L[idx] - R[e0:e1]
            Rn = _check_update(Q, algorithm, alpha, beta)
            if flooding:
                new[idx] += Rn
            else:
                L[idx] = Q + Rn
            R[e0:e1] = Rn
        L = new
        if not early_stop and it < max_iter:
            continue
        hard = (L < 0).view(np.int8)
        s = np.add.reduceat(hard[g.var_idx[:e_end]], ptr[:n_rows], axis=0, dtype=np.int32) & 1
        ok = ~np.any(s, axis=(0, 1))
        if it == max_iter:
            out[:, active] = L[:g.K]
            conv[active] = ok
            break
        if np.any(ok):
            out[:, active[ok]] = L[:g.K, ok]
            iters[active[ok]] = it
            conv[active[ok]] = True
            keep = ~ok
            active, L, R = active[keep], L[:, keep], R[:, :, keep]
            ch = ch[:, keep] if flooding else L
            if active.size == 0:
                break
    return out.T, iters, conv


# --- rate matching ---------------------------------------------------------------------------
def ldpc_k0(rv: int, bg: int, ncb: int, Z: int) -> int:
    """Starting position k0 of redundancy version ``rv`` (Table 5.4.2.1-2)."""
    num = _K0[int(bg)][int(rv)]
    den = 66 if int(bg) == 1 else 50
    return (num * int(ncb) // (den * int(Z))) * int(Z)


@lru_cache(maxsize=256)
def _selection(E: int, rv: int, bg: int, Z: int, n_filler: int, ncb: int):
    K = _DIMS[bg][2] * Z
    k0 = ldpc_k0(rv, bg, ncb, Z)
    pos = (k0 + np.arange(ncb)) % ncb
    lo, hi = K - n_filler - 2 * Z, K - 2 * Z
    valid = pos[~((pos >= lo) & (pos < hi))]
    if valid.size == 0:
        raise ValueError("empty circular buffer")
    return valid[np.arange(E) % valid.size], int(valid.size)


def _ncb(bg, Z, ncb):
    N = (66 if bg == 1 else 50) * Z
    return N if ncb is None else min(N, int(ncb))


def ldpc_rate_match(d, E: int, rv: int, Qm: int, bg: int, Z: int, n_filler: int = 0, ncb=None) -> np.ndarray:
    """Bit selection and bit interleaving (TS 38.212 Clause 5.4.2): ``d`` (..., N) -> ``f`` (..., E)."""
    E, Qm = int(E), int(Qm)
    if E % Qm:
        raise ValueError("E must be a multiple of Qm")
    idx, _ = _selection(E, int(rv), int(bg), int(Z), int(n_filler), _ncb(bg, Z, ncb))
    e = np.asarray(d)[..., idx]
    lead = e.shape[:-1]
    return e.reshape(lead + (Qm, E // Qm)).swapaxes(-1, -2).reshape(lead + (E,))


def ldpc_rate_recover(llr, rv: int, Qm: int, bg: int, Z: int, n_filler: int = 0, ncb=None,
                      buffer=None) -> np.ndarray:
    """Soft inverse of :func:`ldpc_rate_match`: LLRs (..., E) -> LLRs of ``d`` (..., N).

    Repeated bits add up; bits never sent are 0; filler bits get :data:`LLR_KNOWN`.  Pass the
    LLRs of earlier transmissions of the same block as ``buffer`` to combine them (HARQ).
    """
    f = np.asarray(llr, dtype=np.float64)
    E, Qm = f.shape[-1], int(Qm)
    lead = f.shape[:-1]
    e = f.reshape(lead + (E // Qm, Qm)).swapaxes(-1, -2).reshape(lead + (E,))
    N = (66 if int(bg) == 1 else 50) * int(Z)
    idx, nv = _selection(E, int(rv), int(bg), int(Z), int(n_filler), _ncb(bg, Z, ncb))
    out = np.zeros(lead + (N,)) if buffer is None else np.array(buffer, dtype=np.float64, copy=True)
    for s in range(0, E, nv):
        out[..., idx[s:s + nv]] += e[..., s:s + nv]
    if n_filler:
        K = _DIMS[int(bg)][2] * int(Z)
        out[..., K - int(n_filler) - 2 * int(Z):K - 2 * int(Z)] = LLR_KNOWN
    return out
