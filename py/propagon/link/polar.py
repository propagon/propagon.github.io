"""Polar codes of NR, 3GPP TS 38.212 Clauses 5.3.1 and 5.4.1.

* :func:`polar_code` - code construction: mother code length N, information, frozen and
  parity-check (PC) bit indices from the polar sequence (Table 5.3.1.2-1), the input
  interleaver (Table 5.3.1.1-1) and the rate-matching pattern (sub-block interleaver
  Table 5.4.1.1-1, repetition / puncturing / shortening, triangular interleaver);
* :func:`polar_encode` / :func:`polar_rate_match` - encoding with PC bits and rate matching;
* :func:`polar_rate_recover` / :func:`polar_decode` - soft inverse and successive-cancellation
  list decoding (SCL, CRC-aided by the caller), vectorised over code blocks and list paths;
* :func:`polar_bp_decode` - iterative belief-propagation decoding on the n-stage factor graph
  (flooding schedule, tanh rule or min-sum, early stop when the hard decisions re-encode to
  themselves), for NR polar codes or any frozen set (:func:`polar_frozen`, :func:`rm_frozen`).

The SCL decoder works on the LLRs of ``d`` with min-sum (default) or exact f-functions and
log-likelihood path metrics; subtrees with only frozen bits are handled in one step (their
path-metric increment equals that of bit-by-bit decoding).  Bits are int8 0/1 and LLRs are
``ln P(0)/P(1)``.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .tables import coding_tables

#: Smallest mother code exponent n_min and interleaver length K_IL^max of TS 38.212 5.3.1.
N_MIN, K_IL_MAX = 5, 164
#: LLR given to coded bits known to be 0 (shortened bits).
LLR_KNOWN = 1000.0


@dataclass(frozen=True, eq=False)
class PolarCode:
    """One polar code configuration (TS 38.212 Clauses 5.3.1 and 5.4.1)."""

    K: int                  # bits into the encoder (information and CRC)
    E: int                  # rate-matched length
    N: int                  # mother code length
    n_pc: int
    n_pc_wm: int
    i_il: bool
    i_bil: bool
    info: np.ndarray        # Q_I: information and PC bit indices (ascending)
    pc: np.ndarray          # Q_PC (ascending)
    data: np.ndarray        # information bit indices without PC bits (ascending); u[data] = c'
    frozen: np.ndarray      # bool (N,)
    interleaver: np.ndarray  # Pi: c'_k = c_Pi(k)
    rate_matching: str      # "repetition", "puncturing" or "shortening"
    output: np.ndarray      # f_k = d[output[k]] (sub-block interleaving, selection, I_BIL)
    known: np.ndarray       # indices of d that are not sent and known to be 0 (shortening)

    @property
    def rate(self) -> float:
        return self.K / self.E


def _triangular(E: int) -> np.ndarray:
    """Read order of the triangular interleaver of Clause 5.4.1.3 (f_k = e[perm[k]])."""
    T = 0
    while T * (T + 1) // 2 < E:
        T += 1
    i = np.arange(T)
    start = i * T - i * (i - 1) // 2               # first k of row i (row i has T - i entries)
    out = []
    for j in range(T):
        rows = np.arange(T - j)
        k = start[rows] + j
        out.append(k[k < E])
    return np.concatenate(out) if out else np.zeros(0, int)


@lru_cache(maxsize=512)
def polar_code(K: int, E: int, n_max: int = 10, i_il: bool = False, n_pc: int = 0, n_pc_wm: int = 0,
               i_bil: bool = False) -> PolarCode:
    """Construct the NR polar code for ``K`` bits (with CRC) sent in ``E`` bits."""
    K, E, n_max, n_pc, n_pc_wm = int(K), int(E), int(n_max), int(n_pc), int(n_pc_wm)
    if K < 1 or E < 1 or K + n_pc > E:
        raise ValueError(f"need 1 <= K + n_PC <= E (K = {K}, n_PC = {n_pc}, E = {E})")
    if i_il and K > K_IL_MAX:
        raise ValueError(f"input interleaving needs K <= {K_IL_MAX}")
    tab = coding_tables()
    cl = (E - 1).bit_length()                          # ceil(log2 E)
    n1 = cl - 1 if (8 * E <= 9 * 2 ** (cl - 1) and 16 * K < 9 * E) else cl
    n2 = (8 * K - 1).bit_length()                      # ceil(log2(K / R_min)), R_min = 1/8
    n = max(min(n1, n2, n_max), N_MIN)
    N = 1 << n
    seq = np.array(tab["polar_sequence"])
    Q = seq[seq < N]                                   # ascending reliability
    P = np.array(tab["subblock_interleaver"])
    m = np.arange(N)
    J = P[(32 * m) // N] * (N // 32) + m % (N // 32)
    frozen_tmp = set()
    if E >= N:
        mode = "repetition"
    elif 16 * K <= 7 * E:
        mode = "puncturing"
        frozen_tmp |= set(J[:N - E].tolist())
        top = -(-(3 * N - 2 * E) // 4) if 4 * E >= 3 * N else -(-(9 * N - 4 * E) // 16)
        frozen_tmp |= set(range(max(top, 0)))
    else:
        mode = "shortening"
        frozen_tmp |= set(J[E:].tolist())
    q_tmp = [q for q in Q.tolist() if q not in frozen_tmp]
    if len(q_tmp) < K + n_pc:
        raise ValueError("not enough reliable bit indices")
    info_rel = q_tmp[len(q_tmp) - (K + n_pc):]         # ascending reliability
    pc = list(info_rel[:n_pc - n_pc_wm])
    if n_pc_wm:
        tilde = info_rel[n_pc:]
        rel = {q: r for r, q in enumerate(tilde)}
        best = sorted(tilde, key=lambda q: (int(q).bit_count(), -rel[q]))
        pc += best[:n_pc_wm]
    info = np.array(sorted(info_rel))
    pc = np.array(sorted(pc), dtype=int)
    data = np.array(sorted(set(info_rel) - set(pc.tolist())), dtype=int)
    frozen = np.ones(N, bool)
    frozen[info] = False
    if i_il:
        pim = np.array(tab["polar_interleaver"])
        pi = pim[pim >= K_IL_MAX - K] - (K_IL_MAX - K)
    else:
        pi = np.arange(K)
    k = np.arange(E)
    if mode == "repetition":
        sel = J[k % N]
    elif mode == "puncturing":
        sel = J[k + N - E]
    else:
        sel = J[k]
    out = sel[_triangular(E)] if i_bil else sel
    known = J[E:] if mode == "shortening" else np.zeros(0, int)
    return PolarCode(K, E, N, n_pc, n_pc_wm, bool(i_il), bool(i_bil), info, pc, data, frozen, pi, mode,
                     out, known)


def _transform(u: np.ndarray) -> np.ndarray:
    """x = u G_N over GF(2) on the last axis (G_N is its own inverse)."""
    x = np.array(u, dtype=np.int8, copy=True)
    lead, N = x.shape[:-1], x.shape[-1]
    h = 1
    while h < N:
        v = x.reshape(lead + (N // (2 * h), 2, h))
        v[..., 0, :] ^= v[..., 1, :]
        h *= 2
    return x


def polar_encode(bits, code: PolarCode) -> np.ndarray:
    """Encode ``c`` (..., K) into ``d`` (..., N): input interleaving, PC bits, ``d = u G_N``."""
    c = np.asarray(bits).astype(np.int8)
    if c.shape[-1] != code.K:
        raise ValueError(f"expected K = {code.K} bits, got {c.shape[-1]}")
    lead = c.shape[:-1]
    c = c.reshape(-1, code.K)
    cp = c[:, code.interleaver]
    u = np.zeros((c.shape[0], code.N), np.int8)
    if code.n_pc == 0:
        u[:, code.data] = cp
    else:
        pcs = set(code.pc.tolist())
        reg = np.zeros((c.shape[0], 5), np.int8)
        k = 0
        for n in code.info.tolist():
            h = (n + 1) % 5
            if n in pcs:
                u[:, n] = reg[:, h]
            else:
                u[:, n] = cp[:, k]
                reg[:, h] ^= u[:, n]
                k += 1
    return _transform(u).reshape(lead + (code.N,))


def polar_rate_match(d, code: PolarCode) -> np.ndarray:
    """Sub-block interleaving, bit selection and (I_BIL) interleaving: ``d`` -> ``f`` (..., E)."""
    return np.asarray(d)[..., code.output]


def polar_rate_recover(llr, code: PolarCode) -> np.ndarray:
    """Soft inverse of :func:`polar_rate_match`: LLRs (..., E) -> LLRs of ``d`` (..., N).

    Repeated bits add up, punctured bits are 0 and shortened bits get :data:`LLR_KNOWN`.
    """
    f = np.asarray(llr, dtype=np.float64)
    lead, E = f.shape[:-1], f.shape[-1]
    if E != code.E:
        raise ValueError(f"expected E = {code.E} LLRs, got {E}")
    f = f.reshape(-1, E)
    B, N = f.shape[0], code.N
    flat = (np.arange(B)[:, None] * N + code.output[None, :]).ravel()
    out = np.bincount(flat, weights=f.ravel(), minlength=B * N).reshape(B, N)
    if code.known.size:
        out[:, code.known] = LLR_KNOWN
    return out.reshape(lead + (N,))


class _SCL:
    def __init__(self, code: PolarCode, list_size: int, exact: bool):
        self.code, self.L, self.exact = code, int(list_size), bool(exact)
        nonfrozen = (~code.frozen).astype(int)
        self.cnt = np.concatenate([[0], np.cumsum(nonfrozen)])
        self.is_pc = np.zeros(code.N, bool)
        self.is_pc[code.pc] = True

    # --- kernels ---------------------------------------------------------------------------
    def f(self, a, b):
        if self.exact:
            t = np.tanh(0.5 * a) * np.tanh(0.5 * b)
            return 2.0 * np.arctanh(np.clip(t, -1 + 1e-12, 1 - 1e-12))
        return np.copysign(np.minimum(np.abs(a), np.abs(b)), a * b)

    @staticmethod
    def g(a, b, u):
        return np.where(u.astype(bool), b - a, b + a)

    def pen(self, a, u):
        """Path-metric increment of deciding bit u for LLR a."""
        x = np.where(u.astype(bool), -a, a)
        if self.exact:
            return np.logaddexp(0.0, -x)
        return np.where(x < 0, -x, 0.0)

    @staticmethod
    def take(x, perm):
        return np.take_along_axis(x, perm[:, :, None], axis=1)

    # --- recursion -------------------------------------------------------------------------
    def node(self, a, lo, size):
        if self.cnt[lo + size] == self.cnt[lo]:        # only frozen bits below
            self.pm += self.pen(a, np.zeros(1, np.int8)).sum(axis=-1)
            return np.zeros(a.shape, np.int8), None
        if size == 1:
            return self.leaf(a[..., 0], lo)
        h = size // 2
        a1, a2 = a[..., :h], a[..., h:]
        bl, pl = self.node(self.f(a1, a2), lo, h)
        if pl is not None:
            a1, a2 = self.take(a1, pl), self.take(a2, pl)
        br, pr = self.node(self.g(a1, a2, bl), lo + h, h)
        if pr is not None:
            bl = self.take(bl, pr)
        perm = pl if pr is None else (pr if pl is None else np.take_along_axis(pl, pr, axis=1))
        return np.concatenate([bl ^ br, br], axis=-1), perm

    def leaf(self, a, i):
        h = (i + 1) % 5
        if self.is_pc[i]:
            u = self.reg[:, :, h].copy()
            self.pm += self.pen(a, u)
            return u[..., None], None
        L = self.L
        cand = np.concatenate([self.pm + self.pen(a, np.zeros(1, np.int8)),
                               self.pm + self.pen(a, np.ones(1, np.int8))], axis=1)
        sel = np.argpartition(cand, L - 1, axis=1)[:, :L]
        self.pm = np.take_along_axis(cand, sel, axis=1)
        parent = sel % L
        u = (sel >= L).astype(np.int8)
        if self.code.n_pc:
            self.reg = self.take(self.reg, parent)
            self.reg[:, :, h] ^= u
        return u[..., None], parent

    def run(self, llr):
        B, N = llr.shape
        self.pm = np.full((B, self.L), np.inf)
        self.pm[:, 0] = 0.0
        self.reg = np.zeros((B, self.L, 5), np.int8)
        a = np.broadcast_to(llr[:, None, :], (B, self.L, N))
        x, _ = self.node(a, 0, N)
        return x, self.pm


def polar_decode(llr, code: PolarCode, list_size: int = 8, exact: bool = False):
    """SCL decoding of LLRs of ``d`` (..., N).

    Returns ``(candidates, metrics)``: the ``list_size`` decoded blocks ``c`` (..., list_size, K),
    best path first, and their path metrics (lower is more likely; ``inf`` marks unused paths
    when fewer paths exist).  Pick the first candidate that passes the CRC (CA-SCL), see
    :func:`select_path`.  ``list_size=1`` is successive-cancellation decoding.
    """
    y = np.asarray(llr, dtype=np.float64)
    if y.shape[-1] != code.N:
        raise ValueError(f"expected N = {code.N} LLRs, got {y.shape[-1]}")
    lead = y.shape[:-1]
    x, pm = _SCL(code, list_size, exact).run(y.reshape(-1, code.N))
    order = np.argsort(pm, axis=1, kind="stable")
    x = np.take_along_axis(x, order[:, :, None], axis=1)
    pm = np.take_along_axis(pm, order, axis=1)
    u = _transform(x)
    cp = u[..., code.data]
    c = np.empty_like(cp)
    c[..., code.interleaver] = cp
    L = int(list_size)
    return c.reshape(lead + (L, code.K)), pm.reshape(lead + (L,))


def select_path(candidates, metrics, ok):
    """CA-SCL choice: the most likely candidate whose check ``ok`` holds, else the most likely.

    Returns ``(bits, passed)`` with ``bits`` (..., K) and ``passed`` (...).
    """
    ok = np.asarray(ok) & np.isfinite(metrics)
    first = np.argmax(ok, axis=-1)
    passed = np.take_along_axis(ok, first[..., None], axis=-1)[..., 0]
    pick = np.where(passed, first, 0)
    bits = np.take_along_axis(candidates, pick[..., None, None], axis=-2)[..., 0, :]
    return bits, passed


# --------------------------------------------------------------------------- belief propagation
#: Magnitude of the a-priori LLR of frozen bits in BP decoding.
LLR_FROZEN = 1000.0


def polar_frozen(K: int, N: int) -> np.ndarray:
    """Frozen set (bool (N,)) of a plain polar code: the N - K least reliable indices of the NR
    polar sequence (TS 38.212 Table 5.3.1.2-1), no rate matching."""
    seq = np.array(coding_tables()["polar_sequence"])
    if N & (N - 1) or not 2 <= N <= 1024 or not 0 <= K <= N:
        raise ValueError("N must be a power of two up to 1024 and 0 <= K <= N")
    Q = seq[seq < N]
    frozen = np.ones(N, bool)
    frozen[Q[N - K:]] = False
    return frozen


def rm_frozen(r: int, m: int) -> np.ndarray:
    """Frozen set of the Reed-Muller code RM(r, m) as a polar code: rows of G_N of weight
    below 2^(m - r) are frozen."""
    N = 1 << int(m)
    w = np.array([int(i).bit_count() for i in range(N)])
    return w < int(m) - int(r)


def _bp_f(a, b, exact):
    if exact:
        t = np.tanh(0.5 * a) * np.tanh(0.5 * b)
        return 2.0 * np.arctanh(np.clip(t, -1 + 1e-15, 1 - 1e-15))
    return np.copysign(np.minimum(np.abs(a), np.abs(b)), a * b)


def polar_bp_decode(llr, code, n_iter: int = 20, rule: str = "bp", early_stop: bool = True,
                    hard_out: bool = True, return_iterations: bool = False):
    """BP decoding of LLRs of ``d`` (..., N).

    ``code`` is a :class:`PolarCode` (returns ``c`` (..., K) like :func:`polar_decode`; PC bits
    are treated as information bits) or a bool frozen mask (N,) (returns the unfrozen ``u``
    bits in index order).  ``rule`` is ``"bp"`` (tanh rule) or ``"ms"`` (min-sum).  Without
    ``hard_out`` the a-posteriori LLRs of those bits are returned.
    """
    exact = {"bp": True, "ms": False}[rule]
    frozen = code.frozen if isinstance(code, PolarCode) else np.asarray(code, bool)
    N = frozen.size
    n = N.bit_length() - 1
    y = np.asarray(llr, dtype=np.float64)
    if y.shape[-1] != N:
        raise ValueError(f"expected N = {N} LLRs, got {y.shape[-1]}")
    lead = y.shape[:-1]
    y = np.clip(y.reshape(-1, N), -LLR_FROZEN, LLR_FROZEN)
    B = y.shape[0]
    Lm = np.zeros((n + 1, B, N))
    Rm = np.zeros((n + 1, B, N))
    Lm[n] = y
    Rm[0] = np.where(frozen, LLR_FROZEN, 0.0)
    active = np.ones(B, bool)
    iters = np.zeros(B, int)
    shape = lambda h: (B, N // (2 * h), 2, h)
    for _ in range(int(n_iter)):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        for j in range(n - 1, -1, -1):               # right to left: L messages
            h = 1 << j
            Lr = Lm[j + 1].reshape(shape(h))[idx]
            Rl = Rm[j].reshape(shape(h))[idx]
            out = np.empty_like(Lr)
            out[:, :, 0] = _bp_f(Lr[:, :, 0], Lr[:, :, 1] + Rl[:, :, 1], exact)
            out[:, :, 1] = _bp_f(Lr[:, :, 0], Rl[:, :, 0], exact) + Lr[:, :, 1]
            Lm[j, idx] = np.clip(out.reshape(idx.size, N), -LLR_FROZEN, LLR_FROZEN)
        for j in range(n):                            # left to right: R messages
            h = 1 << j
            Lr = Lm[j + 1].reshape(shape(h))[idx]
            Rl = Rm[j].reshape(shape(h))[idx]
            out = np.empty_like(Rl)
            out[:, :, 0] = _bp_f(Rl[:, :, 0], Lr[:, :, 1] + Rl[:, :, 1], exact)
            out[:, :, 1] = _bp_f(Rl[:, :, 0], Lr[:, :, 0], exact) + Rl[:, :, 1]
            Rm[j + 1, idx] = np.clip(out.reshape(idx.size, N), -LLR_FROZEN, LLR_FROZEN)
        iters[idx] += 1
        if early_stop:
            uh = ((Lm[0, idx] + Rm[0, idx]) < 0).astype(np.int8)
            xh = ((Lm[n, idx] + Rm[n, idx]) < 0).astype(np.int8)
            ok = (_transform(uh) == xh).all(axis=1)
            active[idx[ok]] = False
    app = Lm[0] + Rm[0]
    if isinstance(code, PolarCode):
        cp = app[:, code.data]
        out = np.empty_like(cp)
        out[:, code.interleaver] = cp
    else:
        out = app[:, ~frozen]
    res = (out < 0).astype(np.int8) if hard_out else out
    res = res.reshape(lead + (res.shape[-1],))
    return (res, iters.reshape(lead)) if return_iterations else res
