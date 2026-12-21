"""Convolutional codes: encoder, Viterbi decoder and BCJR (MAP / max-log-MAP) decoder.

* :func:`conv_code` - a rate 1/n code from generator polynomials in octal notation, or a
  standard maximum free-distance code chosen by rate and constraint length (non-recursive,
  or recursive systematic (RSC) with the first polynomial as feedback);
* :func:`lte_conv_code` - the tail-biting K = 7, rate 1/3 code of LTE (3GPP TS 36.212 V19.3.0
  Clause 5.1.3.1: G0 = 133, G1 = 171, G2 = 165 octal);
* :func:`conv_encode` - encoding with no termination, zero termination (K - 1 tail steps) or
  tail biting (the encoder starts in the state that its last K - 1 inputs leave);
* :func:`viterbi_decode` - maximum-likelihood sequence decoding with soft (LLR) or hard
  metrics, vectorised over blocks; tail-biting codes are decoded with wrap-around (three
  copies of the block, the middle one kept);
* :func:`bcjr_decode` - symbol-by-symbol MAP decoding (exact log-MAP or max-log-MAP) with
  optional a-priori LLRs; returns a-posteriori LLRs of the information bits.

Conventions: a polynomial in octal notation lists its taps with the current input as the most
significant bit (``7 = 111`` is ``1 + D + D^2``; ``133`` is ``1 + D^2 + D^3 + D^5 + D^6``).
The codeword lists the n outputs of each time step in turn, ``c = [c_0^(0) ... c_0^(n-1),
c_1^(0) ...]``.  For an RSC code the first output is the information bit.  The encoder state is
the register ``(r_{t-1}, ..., r_{t-K+1})`` read as a binary number with ``r_{t-1}`` the most
significant bit.  Bits are int8 0/1 and LLRs are ``ln P(0)/P(1)``.
"""
from dataclasses import dataclass

import numpy as np

#: Maximum free-distance non-recursive codes (octal), Proakis, Digital Communications, Tables
#: 8.2-1 and 8.2-2, by rate and constraint length.
STANDARD_CODES = {
    (2, 3): ("7", "5"), (2, 4): ("17", "15"), (2, 5): ("35", "23"), (2, 6): ("75", "53"),
    (2, 7): ("171", "133"), (2, 8): ("371", "247"), (2, 9): ("753", "561"),
    (3, 3): ("7", "7", "5"), (3, 4): ("17", "15", "13"), (3, 5): ("37", "33", "25"),
    (3, 6): ("75", "53", "47"), (3, 7): ("175", "145", "133"), (3, 8): ("367", "331", "225"),
    (3, 9): ("711", "663", "557"),
}
#: Recursive systematic codes (feedback first) used by the turbo codes.
RSC_CODES = {3: ("7", "5"), 4: ("13", "15"), 5: ("23", "35"), 6: ("45", "73")}

TERMINATIONS = ("none", "zero", "tail-biting")


@dataclass(frozen=True, eq=False)
class ConvCode:
    """A rate 1/n convolutional code and its trellis."""

    gen: tuple               # generator polynomials (int, octal notation as written)
    K: int                   # constraint length (memory K - 1)
    rsc: bool                # recursive systematic, gen[0] is the feedback polynomial
    next_state: np.ndarray   # (S, 2)
    output: np.ndarray       # (S, 2, n) int8 code bits of each branch
    prev_state: np.ndarray   # (S, 2) the two predecessors of each state
    prev_input: np.ndarray   # (S, 2) the input bit on those branches
    flush: np.ndarray        # (S,) input that moves the register towards state 0

    @property
    def n(self) -> int:
        return int(self.output.shape[-1])

    @property
    def n_states(self) -> int:
        return int(self.next_state.shape[0])

    @property
    def rate(self) -> float:
        return 1.0 / self.n

    @property
    def octal(self) -> tuple:
        return tuple(format(g, "o") for g in self.gen)


def _taps(g: int, K: int) -> np.ndarray:
    return np.array([(g >> (K - 1 - i)) & 1 for i in range(K)], np.int8)


def _parse(g) -> int:
    if isinstance(g, str):
        return int(g, 8)
    if isinstance(g, (list, tuple, np.ndarray)):
        return int("".join(str(int(b)) for b in g), 2)
    return int(g)


def conv_code(rate: float = 0.5, constraint_length: int = 3, rsc: bool = False, gen=None) -> ConvCode:
    """Build a rate 1/n convolutional code.

    ``gen`` gives the polynomials in octal (strings such as ``("133", "171")``, ints written in
    octal such as ``0o133``, or 0/1 tap lists).  Without ``gen``, a maximum free-distance code
    (rate 1/2 or 1/3, K = 3 ... 9) or, with ``rsc=True``, a rate 1/2 RSC code (K = 3 ... 6) is
    used.  An RSC code with polynomials (g_fb, g_1, ..., g_m) has rate 1/(m + 1).
    """
    if gen is None:
        K = int(constraint_length)
        if rsc:
            if K not in RSC_CODES:
                raise ValueError(f"no default RSC code for K = {K} (have {sorted(RSC_CODES)})")
            gen = RSC_CODES[K]
        else:
            n = int(round(1.0 / rate))
            if (n, K) not in STANDARD_CODES:
                raise ValueError(f"no default code for rate 1/{n}, K = {K}")
            gen = STANDARD_CODES[(n, K)]
    g = tuple(_parse(x) for x in gen)
    if len(g) < 2:
        raise ValueError("need at least two polynomials")
    K = max(x.bit_length() for x in g)
    if K < 2:
        raise ValueError("constraint length must be at least 2")
    taps = np.array([_taps(x, K) for x in g])
    if rsc and taps[0, 0] != 1:
        raise ValueError("the feedback polynomial must include the current input (D^0 tap)")
    S, m = 1 << (K - 1), K - 1
    ns = np.zeros((S, 2), np.int64)
    out = np.zeros((S, 2, len(g)), np.int8)
    flush = np.zeros(S, np.int8)
    for s in range(S):
        mem = np.array([(s >> (m - 1 - i)) & 1 for i in range(m)], np.int8)   # r_{t-1} .. r_{t-m}
        fb = int(taps[0, 1:] @ mem) % 2 if rsc else 0
        flush[s] = fb
        for u in (0, 1):
            w = (u + fb) % 2 if rsc else u
            reg = np.concatenate([[w], mem])
            o = (taps @ reg) % 2
            if rsc:
                o[0] = u
            out[s, u] = o
            ns[s, u] = (w << (m - 1)) | (s >> 1) if m > 0 else 0
    ps = np.zeros((S, 2), np.int64)
    pu = np.zeros((S, 2), np.int64)
    cnt = np.zeros(S, np.int64)
    for s in range(S):
        for u in (0, 1):
            t = ns[s, u]
            ps[t, cnt[t]], pu[t, cnt[t]] = s, u
            cnt[t] += 1
    assert (cnt == 2).all()
    return ConvCode(g, K, bool(rsc), ns, out, ps, pu, flush)


def lte_conv_code() -> ConvCode:
    """The LTE tail-biting convolutional code, K = 7, rate 1/3 (TS 36.212 5.1.3.1)."""
    return conv_code(gen=("133", "171", "165"))


def _check_term(termination, code):
    if termination not in TERMINATIONS:
        raise ValueError(f"termination must be one of {TERMINATIONS}")
    if termination == "tail-biting" and code.rsc:
        raise ValueError("tail biting is supported for non-recursive codes only")


def conv_encode(bits, code: ConvCode, termination: str = "none") -> np.ndarray:
    """Encode ``bits`` (..., k) into (..., n (k + tail)) with tail = K - 1 for ``"zero"``."""
    _check_term(termination, code)
    u = np.asarray(bits).astype(np.int8)
    lead, k = u.shape[:-1], u.shape[-1]
    u = u.reshape(-1, k)
    B, m = u.shape[0], code.K - 1
    if not code.rsc:
        taps = np.array([_taps(g, code.K) for g in code.gen])
        if termination == "zero":
            u = np.concatenate([u, np.zeros((B, m), np.int8)], axis=1)
        T = u.shape[1]
        c = np.zeros((B, T, code.n), np.int8)
        for i in range(code.K):
            if termination == "tail-biting":
                sh = np.roll(u, i, axis=1)
            else:
                sh = np.zeros_like(u)
                sh[:, i:] = u[:, :T - i]
            c ^= sh[:, :, None] * taps[:, i][None, None, :]
        return c.reshape(lead + (T * code.n,))
    T = k + (m if termination == "zero" else 0)
    c = np.zeros((B, T, code.n), np.int8)
    s = np.zeros(B, np.int64)
    for t in range(T):
        ut = u[:, t] if t < k else code.flush[s]
        c[:, t] = code.output[s, ut]
        s = code.next_state[s, ut]
    return c.reshape(lead + (T * code.n,))


def _steps(llr, code):
    L = np.asarray(llr, dtype=np.float64)
    lead, N = L.shape[:-1], L.shape[-1]
    if N % code.n:
        raise ValueError(f"codeword length {N} is not a multiple of n = {code.n}")
    return lead, L.reshape(-1, N // code.n, code.n)


def _signs(code):
    """(n, S*2) matrix: branch metric of (s, u) = 0.5 * L_t @ sgn[:, 2 s + u]."""
    return (1.0 - 2.0 * code.output.reshape(-1, code.n).astype(np.float64)).T


def viterbi_decode(llr, code: ConvCode, termination: str = "none", soft: bool = True) -> np.ndarray:
    """Maximum-likelihood decoding of LLRs (..., n T) into the information bits (..., k).

    ``soft=False`` uses only the signs of the LLRs (hard-decision Viterbi, Hamming metric).
    """
    _check_term(termination, code)
    lead, L = _steps(llr, code)
    if not soft:
        L = np.sign(L)
    B, T, _ = L.shape
    m = code.K - 1
    k = T - m if termination == "zero" else T
    if termination == "tail-biting":
        u = _viterbi(np.concatenate([L, L, L], axis=1), code, None)
        u = u[:, T:2 * T]
    else:
        u = _viterbi(L, code, 0 if termination == "zero" else None, start_zero=True)
    return u[:, :k].reshape(lead + (k,))


def _viterbi(L, code, end_state, start_zero=False):
    B, T, _ = L.shape
    S = code.n_states
    sgn = _signs(code)
    ps, pu = code.prev_state, code.prev_input
    metric = np.zeros((B, S))
    if start_zero:
        metric[:, 1:] = -np.inf
    dec = np.zeros((T, B, S), np.uint8)
    for t in range(T):
        bm = (0.5 * L[:, t] @ sgn).reshape(B, S, 2)
        cand = metric[:, ps] + bm[:, ps, pu]                       # (B, S, 2)
        d = np.argmax(cand, axis=-1)
        metric = np.take_along_axis(cand, d[..., None], -1)[..., 0]
        metric -= metric.max(axis=1, keepdims=True)
        dec[t] = d
    st = np.full(B, end_state) if end_state is not None else np.argmax(metric, axis=1)
    u = np.zeros((B, T), np.int8)
    rows = np.arange(B)
    for t in range(T - 1, -1, -1):
        d = dec[t, rows, st]
        u[:, t] = pu[st, d]
        st = ps[st, d]
    return u


def _lse(a, b, exact):
    return np.logaddexp(a, b) if exact else np.maximum(a, b)


def _bcjr(L, La, code, termination, algorithm):
    """A-posteriori LLRs of the input bit of every trellis step: L (B, T, n), La (B, T)."""
    exact = {"map": True, "log": True, "maxlog": False}[algorithm]
    B, T, _ = L.shape
    S = code.n_states
    m = code.K - 1
    k = T - m if termination == "zero" else T
    sgn = _signs(code)
    ns, ps, pu = code.next_state, code.prev_state, code.prev_input
    gam = (0.5 * L @ sgn).reshape(B, T, S, 2)
    gam += 0.5 * La[:, :, None, None] * np.array([1.0, -1.0])
    if termination == "zero":
        forbid = np.ones((S, 2), bool)
        forbid[np.arange(S), code.flush] = False
        gam[:, k:][:, :, forbid] = -np.inf
    gf0, gf1 = gam[:, :, ps[:, 0], pu[:, 0]], gam[:, :, ps[:, 1], pu[:, 1]]    # by destination
    p0, p1, n0, n1 = ps[:, 0], ps[:, 1], ns[:, 0], ns[:, 1]

    def fwd(a, t):
        a = _lse(a[:, p0] + gf0[:, t], a[:, p1] + gf1[:, t], exact)
        return a - a.max(axis=1, keepdims=True)

    def bwd(b, t):
        b = _lse(gam[:, t, :, 0] + b[:, n0], gam[:, t, :, 1] + b[:, n1], exact)
        return b - b.max(axis=1, keepdims=True)

    alpha = np.empty((B, T, S))                     # alpha_t
    beta = np.empty((B, T, S))                      # beta_{t+1}
    if termination == "tail-biting":
        a = np.zeros((B, S))
        for t in range(T):                          # warm-up round
            a = fwd(a, t)
    else:
        a = np.full((B, S), -np.inf)
        a[:, 0] = 0.0
    alpha[:, 0] = a
    for t in range(T - 1):
        a = fwd(a, t)
        alpha[:, t + 1] = a
    if termination == "zero":
        b = np.full((B, S), -np.inf)
        b[:, 0] = 0.0
    else:
        b = np.zeros((B, S))
    if termination == "tail-biting":
        for t in range(T - 1, -1, -1):
            b = bwd(b, t)
    beta[:, T - 1] = b
    for t in range(T - 1, 0, -1):
        b = bwd(b, t)
        beta[:, t - 1] = b
    with np.errstate(invalid="ignore"):
        m0 = alpha + gam[..., 0] + beta[:, :, n0]
        m1 = alpha + gam[..., 1] + beta[:, :, n1]
        if exact:
            return np.logaddexp.reduce(m0, axis=2) - np.logaddexp.reduce(m1, axis=2)
        return m0.max(axis=2) - m1.max(axis=2)


def bcjr_decode(llr, code: ConvCode, termination: str = "none", prior=None, algorithm: str = "map",
                hard_out: bool = False) -> np.ndarray:
    """MAP decoding of LLRs (..., n T): a-posteriori LLRs (or bits) of the k information bits.

    ``prior`` (..., k) adds a-priori LLRs of the information bits.  ``algorithm`` is ``"map"``
    (exact log-MAP, Jacobian logarithm) or ``"maxlog"`` (max-log-MAP).
    """
    _check_term(termination, code)
    lead, L = _steps(llr, code)
    B, T, _ = L.shape
    k = T - (code.K - 1) if termination == "zero" else T
    La = np.zeros((B, T))
    if prior is not None:
        La[:, :k] = np.asarray(prior, dtype=np.float64).reshape(B, k)
    app = _bcjr(L, La, code, termination, algorithm)[:, :k]
    out = (app < 0).astype(np.int8) if hard_out else app
    return out.reshape(lead + (k,))
