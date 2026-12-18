"""Channel coding of control information: DCI and UCI, 3GPP TS 38.212 Clauses 5.3.3, 6.3.1, 7.3.

* :func:`dci_encode` / :func:`dci_decode` - DCI: zero padding to 12 bits, CRC24C over 24 ones
  and the payload, RNTI scrambling of the last 16 CRC bits, polar code with input interleaving
  (n_max = 9), rate matching without coded-bit interleaving (Clauses 7.3.1 to 7.3.4);
* :func:`uci_encode` / :func:`uci_decode` - UCI on PUCCH: for 12 to 1706 bits CRC6 or CRC11,
  segmentation into two blocks for long payloads, polar code with PC bits for 18 to 25 bit
  blocks, triangular interleaver (Clauses 6.3.1.2 to 6.3.1.5); for 1 to 11 bits the repetition,
  simplex and (32, K) Reed-Muller block codes of Clause 5.3.3 with their "x"/"y" placeholders.

Decoding uses CRC-aided SCL for polar codes and maximum likelihood for the small block codes.
"""
import numpy as np

from .crc import crc_attach, crc_parity
from .polar import (
    polar_code,
    polar_decode,
    polar_encode,
    polar_rate_match,
    polar_rate_recover,
    select_path,
)
from .tables import coding_tables

X, Y = -1, -2          # placeholder tags of TS 38.212 Tables 5.3.3.1-1 and 5.3.3.2-1


def _bits(a):
    a = np.asarray(a).astype(np.int8)
    return a.reshape(-1, a.shape[-1]), a.shape[:-1]


# --- DCI -------------------------------------------------------------------------------------
def _rnti_bits(rnti: int) -> np.ndarray:
    return np.array([(int(rnti) >> (15 - i)) & 1 for i in range(16)], np.int8)


def dci_code(A: int, E: int):
    """The polar code of a DCI payload of ``A`` bits sent in ``E`` bits."""
    return polar_code(max(int(A), 12) + 24, int(E), n_max=9, i_il=True)


def dci_encode(bits, E: int, rnti: int = 0) -> np.ndarray:
    """DCI payload ``a`` (..., A) -> ``E`` rate-matched coded bits (Clause 7.3)."""
    a, lead = _bits(bits)
    A = a.shape[1]
    if A < 12:
        a = np.concatenate([a, np.zeros((a.shape[0], 12 - A), np.int8)], axis=1)
    Ap = a.shape[1]
    p = crc_parity(np.concatenate([np.ones((a.shape[0], 24), np.int8), a], axis=1), "24C")
    c = np.concatenate([a, p], axis=1)
    c[:, Ap + 8:] ^= _rnti_bits(rnti)
    code = dci_code(A, E)
    return polar_rate_match(polar_encode(c, code), code).reshape(lead + (int(E),))


def dci_decode(llr, A: int, rnti: int = 0, list_size: int = 8, exact: bool = False):
    """CA-SCL decoding of a DCI: LLRs (..., E) -> ``(bits (..., A), crc_ok (...))``.

    The CRC check includes the RNTI, so a DCI for another RNTI fails it (blind detection).
    """
    y, lead = np.asarray(llr, dtype=np.float64), np.shape(llr)[:-1]
    y = y.reshape(-1, y.shape[-1])
    E = y.shape[1]
    code = dci_code(A, E)
    cands, pm = polar_decode(polar_rate_recover(y, code), code, list_size, exact)
    Ap = code.K - 24
    b = cands.copy()
    b[..., Ap + 8:] ^= _rnti_bits(rnti)
    ones = np.ones(b.shape[:-1] + (24,), np.int8)
    ok = np.all(crc_parity(np.concatenate([ones, b[..., :Ap]], axis=-1), "24C") == b[..., Ap:], axis=-1)
    bits, passed = select_path(b, pm, ok)
    return bits[:, :int(A)].reshape(lead + (int(A),)), passed.reshape(lead)


# --- UCI with polar codes --------------------------------------------------------------------
def uci_layout(A: int, E: int) -> dict:
    """Segmentation, CRC and polar parameters of a UCI payload of ``A >= 12`` bits (6.3.1.2-4)."""
    A, E = int(A), int(E)
    if not 12 <= A <= 1706:
        raise ValueError("polar-coded UCI needs 12 <= A <= 1706")
    seg = (A >= 360 and E >= 1088) or A >= 1013
    C = 2 if seg else 1
    L = 6 if A <= 19 else 11
    Ap = -(-A // C) * C
    K = Ap // C + L
    Er = E // C
    n_pc = 3 if 18 <= K <= 25 else 0
    n_wm = 1 if (n_pc and Er - K + 3 > 192) else 0
    code = polar_code(K, Er, n_max=10, i_il=False, n_pc=n_pc, n_pc_wm=n_wm, i_bil=True)
    return {"C": C, "crc": str(L), "A_prime": Ap, "K": K, "E_r": Er, "code": code}


def _uci_polar_encode(a, E):
    B, A = a.shape
    lay = uci_layout(A, E)
    C, Ap, code = lay["C"], lay["A_prime"], lay["code"]
    a = np.concatenate([np.zeros((B, Ap - A), np.int8), a], axis=1).reshape(B, C, Ap // C)
    c = crc_attach(a, lay["crc"])
    f = polar_rate_match(polar_encode(c, code), code).reshape(B, C * lay["E_r"])
    return np.concatenate([f, np.zeros((B, E - f.shape[1]), np.int8)], axis=1)


def _uci_polar_decode(y, A, list_size, exact):
    B, E = y.shape
    lay = uci_layout(A, E)
    C, Ap, code, Er = lay["C"], lay["A_prime"], lay["code"], lay["E_r"]
    blocks = y[:, :C * Er].reshape(B, C, Er)
    cands, pm = polar_decode(polar_rate_recover(blocks, code), code, list_size, exact)
    L = int(lay["crc"])
    ok = np.all(crc_parity(cands[..., :-L], lay["crc"]) == cands[..., -L:], axis=-1)
    bits, passed = select_path(cands, pm, ok)
    out = bits[..., :-L].reshape(B, Ap)[:, Ap - A:]
    return out, np.all(passed, axis=1)


# --- UCI with small block codes --------------------------------------------------------------
def small_block_pattern(A: int, Qm: int):
    """Codeword-bit pattern of 1 to 11 bit UCI (Tables 5.3.3.1-1, 5.3.3.2-1, Clause 5.3.3.3).

    Returns ``(pattern, codebook)``: ``pattern`` lists for each coded bit ``d_i`` the index of
    the codeword bit it carries, or :data:`X` / :data:`Y` for the placeholders; ``codebook``
    (2^A x n) holds the codeword bits of every message (message bit 0 is the MSB of the row index).
    """
    A, Qm = int(A), int(Qm)
    msgs = ((np.arange(2 ** A)[:, None] >> np.arange(A - 1, -1, -1)[None, :]) & 1).astype(np.int8)
    if A == 1:
        if Qm not in (1, 2, 4, 6, 8, 10):
            raise ValueError("unsupported modulation order")
        pattern = [0] if Qm == 1 else [0, Y] + [X] * (Qm - 2)
        return np.array(pattern), msgs
    if A == 2:
        cw = np.concatenate([msgs, msgs[:, :1] ^ msgs[:, 1:2]], axis=1)
        if Qm == 1:
            pattern = [0, 1, 2]
        else:
            fill = [X] * (Qm - 2)
            pattern = [0, 1] + fill + [2, 0] + fill + [1, 2] + fill
        return np.array(pattern), cw
    if 3 <= A <= 11:
        M = np.array(coding_tables()["rm_basis"], np.int64)[:, :A]
        cw = ((msgs.astype(np.int64) @ M.T) & 1).astype(np.int8)
        return np.arange(32), cw
    raise ValueError("small block codes carry 1 to 11 bits")


def resolve_placeholders(f, pattern_codes, scrambling=None) -> np.ndarray:
    """Scrambling of TS 38.211 6.3.2.5.1 / 6.3.2.6.1 applied to coded bits with placeholders.

    ``x`` becomes 1, ``y`` repeats the previous scrambled bit, other bits are added to the
    scrambling sequence (zeros when ``scrambling`` is None).
    """
    f = np.array(f, dtype=np.int8, copy=True)
    codes = np.asarray(pattern_codes)
    c = np.zeros(f.shape[-1], np.int8) if scrambling is None else np.asarray(scrambling, np.int8)
    data = codes >= 0
    f[..., data] ^= c[data]
    f[..., codes == X] = 1
    ys = np.flatnonzero(codes == Y)
    f[..., ys] = f[..., ys - 1]
    return f


def uci_encode(bits, E: int, Qm: int = 2, scrambling=None) -> np.ndarray:
    """UCI payload ``a`` (..., A) -> ``E`` coded bits for PUCCH (Clause 6.3.1).

    Payloads of 12 bits or more use polar codes; 1 to 11 bits use the small block codes, whose
    placeholders are resolved with ``scrambling`` (zeros by default; for polar-coded UCI the
    scrambling of TS 38.211 is applied outside).
    """
    a, lead = _bits(bits)
    A, E = a.shape[1], int(E)
    if A >= 12:
        return _uci_polar_encode(a, E).reshape(lead + (E,))
    pattern, codebook = small_block_pattern(A, Qm)
    msg = (a.astype(np.int64) @ (1 << np.arange(A - 1, -1, -1))).astype(np.int64)
    cw = codebook[msg]
    k = np.arange(E) % len(pattern)
    codes = pattern[k]
    f = np.where(codes >= 0, cw[:, np.maximum(codes, 0)], 0).astype(np.int8)
    return resolve_placeholders(f, codes, scrambling).reshape(lead + (E,))


def uci_decode(llr, A: int, Qm: int = 2, scrambling=None, list_size: int = 8, exact: bool = False):
    """Decode UCI LLRs (..., E) -> ``(bits (..., A), crc_ok (...))``.

    Small block codes are decoded by maximum likelihood (they have no CRC: ``crc_ok`` is True).
    """
    y = np.asarray(llr, dtype=np.float64)
    lead, E = y.shape[:-1], y.shape[-1]
    y = y.reshape(-1, E)
    A = int(A)
    if A >= 12:
        bits, ok = _uci_polar_decode(y, A, list_size, exact)
        return bits.reshape(lead + (A,)), ok.reshape(lead)
    pattern, codebook = small_block_pattern(A, Qm)
    codes = pattern[np.arange(E) % len(pattern)]
    c = np.zeros(E, np.int8) if scrambling is None else np.asarray(scrambling, np.int8)
    sign = 1.0 - 2.0 * c
    acc = np.zeros((y.shape[0], codebook.shape[1]))
    for k in np.flatnonzero(codes >= 0):
        acc[:, codes[k]] += sign[k] * y[:, k]
    for k in np.flatnonzero(codes == Y):        # y repeats the scrambled bit before it
        acc[:, codes[k - 1]] += sign[k - 1] * y[:, k]
    score = acc @ (1.0 - 2.0 * codebook).T
    best = np.argmax(score, axis=1)
    bits = ((best[:, None] >> np.arange(A - 1, -1, -1)[None, :]) & 1).astype(np.int8)
    return bits.reshape(lead + (A,)), np.ones(lead, bool)
