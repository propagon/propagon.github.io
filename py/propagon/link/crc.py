"""Cyclic redundancy checks of NR, 3GPP TS 38.212 Clause 5.1.

The parity bits ``p_0 .. p_(L-1)`` of ``a_0 .. a_(A-1)`` make
``a_0 D^(A+L-1) + ... + a_(A-1) D^L + p_0 D^(L-1) + ... + p_(L-1)`` divisible by the generator
polynomial (systematic code, register starting at zero), and the CRC-attached block is
``b = [a, p]``.  The CRC is linear, so this module computes it as a product with the matrix of
the remainders of ``D^k`` modulo the generator, a block of 4096 bits at a time: whole batches of
blocks of any length go through in a few matrix products.
"""
from functools import lru_cache

import numpy as np

#: Exponents of the generator polynomials of TS 38.212 Clause 5.1.
POLYNOMIALS = {
    "24A": (24, 23, 18, 17, 14, 11, 10, 7, 6, 5, 4, 3, 1, 0),
    "24B": (24, 23, 6, 5, 1, 0),
    "24C": (24, 23, 21, 20, 17, 15, 13, 12, 8, 4, 2, 1, 0),
    "16": (16, 12, 5, 0),
    "11": (11, 10, 9, 5, 0),
    "6": (6, 5, 0),
}

_BLOCK = 4096


def _name(poly) -> str:
    s = str(poly).upper().replace("CRC", "").strip()
    if s not in POLYNOMIALS:
        raise ValueError(f"unknown CRC {poly!r}; choose one of {', '.join('CRC' + k for k in POLYNOMIALS)}")
    return s


def crc_length(poly) -> int:
    """Number of parity bits L of a CRC ('24A', 'CRC16', ...)."""
    return POLYNOMIALS[_name(poly)][0]


@lru_cache(maxsize=64)
def _matrices(name: str, width: int):
    """(width x L) remainders of the bits of one block, (L x L) shift of the state by width bits."""
    exps = POLYNOMIALS[name]
    L = exps[0]
    g = sum(1 << e for e in exps)

    def vec(r):
        return [(r >> (L - 1 - j)) & 1 for j in range(L)]

    def times_d(r):
        r <<= 1
        return r ^ g if (r >> L) & 1 else r

    rows = [None] * width
    r = g ^ (1 << L)                       # D^L mod g
    for t in range(width - 1, -1, -1):     # bit t of the block carries D^(L + width - 1 - t)
        rows[t] = vec(r)
        r = times_d(r)
    r = 1
    for _ in range(width):                 # D^width mod g
        r = times_d(r)
    shift = [None] * L
    for j in range(L - 1, -1, -1):         # state bit j is the coefficient of D^(L - 1 - j)
        shift[j] = vec(r)
        r = times_d(r)
    return np.array(rows, np.float32), np.array(shift, np.float32)


def crc_parity(bits, poly) -> np.ndarray:
    """CRC parity bits ``p`` of the last axis of ``bits`` (any leading batch shape)."""
    name = _name(poly)
    L = POLYNOMIALS[name][0]
    a = np.asarray(bits)
    lead, A = a.shape[:-1], a.shape[-1]
    a = a.reshape(-1, A).astype(np.float32)
    if A == 0:
        return np.zeros(lead + (L,), np.int8)
    width = min(_BLOCK, 1 << int(np.ceil(np.log2(max(A, 2)))))
    nb = -(-A // width)
    if nb * width > A:                     # leading zeros leave the CRC unchanged
        a = np.concatenate([np.zeros((a.shape[0], nb * width - A), np.float32), a], axis=1)
    a = a.reshape(a.shape[0], nb, width)
    rows, shift = _matrices(name, width)
    state = np.zeros((a.shape[0], L), np.float32)
    for b in range(nb):
        state = np.mod(state @ shift + a[:, b] @ rows, 2.0)
    return state.astype(np.int8).reshape(lead + (L,))


def crc_attach(bits, poly) -> np.ndarray:
    """``b = [a, p]``: the block with its CRC appended (TS 38.212 Clause 5.1)."""
    a = np.asarray(bits).astype(np.int8)
    return np.concatenate([a, crc_parity(a, poly)], axis=-1)


def crc_check(bits, poly) -> np.ndarray:
    """True where a CRC-attached block ``[a, p]`` (last axis) has a zero remainder."""
    b = np.asarray(bits).astype(np.int8)
    L = crc_length(poly)
    return np.all(crc_parity(b[..., :-L], poly) == b[..., -L:], axis=-1)
