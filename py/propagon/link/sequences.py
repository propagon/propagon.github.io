"""Sequences of TS 38.211 Clause 5.2 and the bit scrambling of the shared channels.

* :func:`gold_sequence` - the length-31 Gold sequence c(n) of 5.2.1, for one or many c_init;
* :func:`low_papr_sequence` - low-PAPR sequences type 1 of 5.2.2 (Zadoff-Chu based for 36 and
  more subcarriers, Table 5.2.2.2-1 to -4 phases and the length-30 formula below);
* :func:`qpsk_sequence` - r(n) = ((1 - 2c(2n)) + j(1 - 2c(2n+1))) / sqrt(2), the DM-RS, PT-RS
  and CSI-RS sequence;
* :func:`scrambling_cinit`, :func:`scramble`, :func:`descramble` - PDSCH 7.3.1.1 and PUSCH
  6.3.1.1 scrambling of bits, and descrambling of LLRs.

The Gold sequence is computed with whole blocks of bits at a time: an m-sequence with
characteristic polynomial p(x) also obeys p(x)^(2^k), which for x^31 + x^3 + x^2 + x + 1 reads
x(n + 31 2^k) = x(n + 3 2^k) + x(n + 2 2^k) + x(n + 2^k) + x(n) (mod 2), so each step fills
28 2^k bits.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .tables import rs_tables

N_C = 1600
_X1_TAPS = (0, 3)          # x1(n+31) = x1(n+3) + x1(n)
_X2_TAPS = (0, 1, 2, 3)    # x2(n+31) = x2(n+3) + x2(n+2) + x2(n+1) + x2(n)


def _extend(x: np.ndarray, taps, total: int) -> np.ndarray:
    """Run the length-31 recursion with the given taps until the last axis has ``total`` bits."""
    out = np.zeros(x.shape[:-1] + (total,), np.uint8)
    n = min(x.shape[-1], total)
    out[..., :n] = x[..., :n]
    while n < total:
        s = 1
        while 62 * s <= n:          # largest power of two with 31 s <= n
            s *= 2
        b = min(28 * s, total - n)
        lo = n - 31 * s
        acc = out[..., lo:lo + b].copy()
        for t in taps[1:]:
            acc ^= out[..., lo + t * s:lo + t * s + b]
        out[..., n:n + b] = acc
        n += b
    return out


@lru_cache(maxsize=8)
def _x1(total: int) -> np.ndarray:
    init = np.zeros(31, np.uint8)
    init[0] = 1
    out = _extend(init, _X1_TAPS, total)
    out.setflags(write=False)
    return out


def gold_sequence(c_init, length: int, offset: int = 0) -> np.ndarray:
    """c(n) for n = offset .. offset + length - 1 (TS 38.211 5.2.1), as uint8 bits.

    ``c_init`` may be an array: the result then has shape ``c_init.shape + (length,)``.
    """
    c = np.asarray(c_init, dtype=np.int64)
    if np.any(c < 0) or np.any(c >= 1 << 31):
        raise ValueError("c_init must be in 0 .. 2^31 - 1")
    length, offset = int(length), int(offset)
    if length < 0 or offset < 0:
        raise ValueError("length and offset must be non-negative")
    total = N_C + offset + length
    x1 = _x1(max(total, 64))[N_C + offset:total]
    init = ((c[..., None] >> np.arange(31)) & 1).astype(np.uint8)
    x2 = _extend(init, _X2_TAPS, total)[..., N_C + offset:]
    return x1 ^ x2


def qpsk_sequence(c_init, length: int, offset: int = 0) -> np.ndarray:
    """r(m) = ((1 - 2c(2m)) + j(1 - 2c(2m+1))) / sqrt(2) for m = offset .. offset + length - 1."""
    c = gold_sequence(c_init, 2 * int(length), 2 * int(offset)).astype(np.int8)
    return ((1 - 2 * c[..., 0::2]) + 1j * (1 - 2 * c[..., 1::2])) / np.sqrt(2)


# ---------------------------------------------------------------------------------------------
# low-PAPR sequences type 1 (TS 38.211 5.2.2)
# ---------------------------------------------------------------------------------------------
def _largest_prime_below(m: int) -> int:
    for n in range(m - 1, 1, -1):
        if all(n % d for d in range(2, int(n ** 0.5) + 1)):
            return n
    raise ValueError(m)


def low_papr_base(u: int, v: int, m_zc: int) -> np.ndarray:
    """Base sequence r̄_u,v(n), n = 0 .. M_ZC - 1 (TS 38.211 5.2.2.1 and 5.2.2.2)."""
    u, v, m_zc = int(u), int(v), int(m_zc)
    if not 0 <= u < 30:
        raise ValueError("the sequence group u must be 0..29")
    if v not in (0, 1):
        raise ValueError("the base sequence number v must be 0 or 1")
    if v == 1 and m_zc < 72:
        raise ValueError("v = 1 exists only for M_ZC >= 72 (two base sequences per group from 6 RB)")
    n = np.arange(m_zc)
    if m_zc >= 36:
        nzc = _largest_prime_below(m_zc)
        # q̄ = N_ZC (u+1) / 31;  q = floor(q̄ + 1/2) + v (-1)^floor(2 q̄), in integers
        q = (2 * nzc * (u + 1) + 31) // 62 + v * (-1) ** ((2 * nzc * (u + 1)) // 31)
        m = n % nzc
        ph = (q * m * (m + 1)) % (2 * nzc)
        return np.exp(-1j * np.pi * ph / nzc)
    if m_zc == 30:
        ph = ((u + 1) * (n + 1) * (n + 2)) % 62
        return np.exp(-1j * np.pi * ph / 31)
    phi = rs_tables()["low_papr_phi"].get(str(m_zc))
    if phi is None:
        raise ValueError(f"no low-PAPR base sequence of length {m_zc} (6, 12, 18, 24, 30 or >= 36)")
    return np.exp(1j * np.pi * np.asarray(phi[u], float) / 4)


def low_papr_sequence(u: int, v: int, m_zc: int, alpha: float = 0.0) -> np.ndarray:
    """r^(α,δ)_u,v(n) = exp(j α n) r̄_u,v(n), n = 0 .. M_ZC - 1 (TS 38.211 5.2.2).

    ``m_zc`` = m N_sc^RB / 2^δ; ``alpha`` is the cyclic shift in radians.
    """
    return np.exp(1j * float(alpha) * np.arange(int(m_zc))) * low_papr_base(u, v, m_zc)


# ---------------------------------------------------------------------------------------------
# scrambling (TS 38.211 7.3.1.1 PDSCH, 6.3.1.1 PUSCH)
# ---------------------------------------------------------------------------------------------
def scrambling_cinit(rnti: int, n_id: int, q: int = 0, rapid: int | None = None) -> int:
    """c_init of the PDSCH / PUSCH scrambler: n_RNTI 2^15 + q 2^14 + n_ID.

    ``q`` is the codeword (0 or 1, PDSCH); ``n_id`` is dataScramblingIdentityPDSCH/PUSCH or
    the cell ID.  With ``rapid`` (the random-access preamble index of a msgA PUSCH) the msgA
    form n_RNTI 2^16 + n_RAPID 2^10 + n_ID is used.
    """
    rnti, n_id, q = int(rnti), int(n_id), int(q)
    if not 0 <= rnti < 1 << 16 or not 0 <= n_id < 1024 or q not in (0, 1):
        raise ValueError("rnti must be 0..65535, n_id 0..1023 and q 0 or 1")
    if rapid is not None:
        return rnti * (1 << 16) + int(rapid) * (1 << 10) + n_id
    return rnti * (1 << 15) + q * (1 << 14) + n_id


def scramble(bits, c_init: int) -> np.ndarray:
    """b̃(i) = (b(i) + c(i)) mod 2 along the last axis (TS 38.211 7.3.1.1 / 6.3.1.1).

    The UCI placeholder bits x and y of PUSCH 6.3.1.1 do not occur here: Propagon Link does
    not multiplex UCI on PUSCH yet.
    """
    b = np.asarray(bits)
    return (b.astype(np.uint8) ^ gold_sequence(c_init, b.shape[-1])).astype(np.uint8)


def descramble(llr, c_init: int) -> np.ndarray:
    """Undo :func:`scramble` on LLRs (log P(0)/P(1)): flip the sign where c(i) = 1."""
    x = np.asarray(llr, float)
    return x * (1.0 - 2.0 * gold_sequence(c_init, x.shape[-1]))
