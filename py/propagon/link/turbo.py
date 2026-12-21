"""Turbo codes: the LTE turbo code (3GPP TS 36.212 V19.3.0 Clause 5.1.3.2) and its rate matching.

* :func:`turbo_code` - a parallel concatenation of two recursive systematic convolutional
  (RSC) codes; the default is the LTE code (constraint length 4, g0 = 13, g1 = 15 octal, QPP
  interleaver of Table 5.1.3-3, 12 tail bits), other constraint lengths (3 ... 6) and a random
  interleaver can be chosen for any block size;
* :func:`turbo_encode` - rate 1/3 (or punctured rate 1/2) encoding with trellis termination;
* :func:`turbo_decode` - iterative decoding with two BCJR decoders (log-MAP or max-log-MAP)
  exchanging extrinsic LLRs, optional extrinsic scaling and CRC-based early stopping;
* :func:`turbo_streams` / :func:`turbo_rate_match` / :func:`turbo_rate_recover` - the three
  output streams d^(0), d^(1), d^(2) of 5.1.3.2 and the LTE circular-buffer rate matching of
  Clause 5.1.4.1 (sub-block interleavers with the column permutation of Table 5.1.4-1, bit
  collection, redundancy versions 0 ... 3) and its soft inverse.

Codeword layout of :func:`turbo_encode`: ``c[3 t + i] = d^(i)_t`` for t = 0 ... K + 3, that is
``(x_t, z_t, z'_t)`` for the K information steps followed by the 12 tail bits in the order of
TS 36.212 5.1.3.2.2.  Codes with another constraint length append their 4 (K_c - 1) tail bits as
``x, z`` pairs of the first encoder then of the second.  Bits are int8 0/1 and LLRs are
``ln P(0)/P(1)``.
"""
from dataclasses import dataclass

import numpy as np

from .conv import RSC_CODES, ConvCode, _bcjr, conv_code
from .interleaving import Interleaver, qpp_interleaver, random_interleaver
from .tables import lte_coding_tables


@dataclass(frozen=True, eq=False)
class TurboCode:
    """A turbo code for blocks of ``k`` bits."""

    k: int
    rsc: ConvCode
    interleaver: Interleaver
    rate_half: bool          # punctured to rate 1/2 (parity bits taken alternately)

    @property
    def m(self) -> int:
        return self.rsc.K - 1

    @property
    def n(self) -> int:
        """Codeword length."""
        tail = 4 * self.m
        return (2 if self.rate_half else 3) * self.k + tail

    @property
    def rate(self) -> float:
        return self.k / self.n

    @property
    def lte(self) -> bool:
        return self.m == 3


def turbo_code(k: int, constraint_length: int = 4, rate: float = 1 / 3, interleaver="3gpp",
               gen=None, seed: int = 0) -> TurboCode:
    """Turbo code for ``k`` information bits.

    ``interleaver`` is ``"3gpp"`` (QPP of TS 36.212, needs an LTE block size), ``"random"``
    (seeded) or an :class:`~propagon.link.interleaving.Interleaver`.  ``rate`` is 1/3 or 1/2.
    ``gen`` overrides the RSC polynomials (feedback first, octal).
    """
    k = int(k)
    if gen is None:
        if int(constraint_length) not in RSC_CODES:
            raise ValueError(f"constraint_length must be one of {sorted(RSC_CODES)}")
        gen = RSC_CODES[int(constraint_length)]
    rsc = conv_code(gen=gen, rsc=True)
    if rsc.n != 2:
        raise ValueError("the constituent code must be rate 1/2 (two polynomials)")
    if isinstance(interleaver, Interleaver):
        il = interleaver
    elif interleaver == "3gpp":
        il = qpp_interleaver(k)
    elif interleaver == "random":
        il = random_interleaver(k, seed)
    else:
        raise ValueError("interleaver must be '3gpp', 'random' or an Interleaver")
    if il.n != k:
        raise ValueError("interleaver length must equal k")
    if abs(rate - 1 / 3) < 1e-9:
        half = False
    elif abs(rate - 0.5) < 1e-9:
        half = True
    else:
        raise ValueError("rate must be 1/3 or 1/2")
    return TurboCode(k, rsc, il, half)


def _rsc_encode(u, rsc):
    """Systematic+parity of the k steps and the m tail steps: x (B, k+m), z (B, k+m)."""
    B, k = u.shape
    m = rsc.K - 1
    x = np.zeros((B, k + m), np.int8)
    z = np.zeros((B, k + m), np.int8)
    s = np.zeros(B, np.int64)
    for t in range(k + m):
        ut = u[:, t] if t < k else rsc.flush[s]
        o = rsc.output[s, ut]
        x[:, t], z[:, t] = o[:, 0], o[:, 1]
        s = rsc.next_state[s, ut]
    return x, z


def _tail_layout(code):
    """Positions of the tail values (x, z, x', z' for each tail step) in the flat tail block."""
    m = code.m
    if code.lte:
        # TS 36.212 5.1.3.2.2: d0 = x_K z_K+1 x'_K z'_K+1, d1 = z_K x_K+2 z'_K x'_K+2,
        # d2 = x_K+1 z_K+2 x'_K+1 z'_K+2 ; flat index 3 t + i for tail step t (0..3) of stream i
        names = [[("x", 0), ("z", 0), ("x", 1)], [("z", 1), ("x", 2), ("z", 2)],
                 [("x'", 0), ("z'", 0), ("x'", 1)], [("z'", 1), ("x'", 2), ("z'", 2)]]
        flat = [nm for t in range(4) for nm in names[t]]
    else:
        flat = [(a, j) for j in range(m) for a in ("x", "z")] + [(a, j) for j in range(m) for a in ("x'", "z'")]
    return flat


def turbo_encode(bits, code: TurboCode) -> np.ndarray:
    """Encode (..., k) bits into (..., n) code bits (layout in the module docstring)."""
    u = np.asarray(bits).astype(np.int8)
    lead, k = u.shape[:-1], u.shape[-1]
    if k != code.k:
        raise ValueError(f"expected k = {code.k} bits, got {k}")
    u = u.reshape(-1, k)
    x, z = _rsc_encode(u, code.rsc)
    x2, z2 = _rsc_encode(code.interleaver.interleave(u), code.rsc)
    if code.rate_half:
        p = z[:, :k].copy()
        p[:, 1::2] = z2[:, 1:k:2]
        body = np.stack([u, p], axis=-1).reshape(u.shape[0], -1)
    else:
        body = np.stack([u, z[:, :k], z2[:, :k]], axis=-1).reshape(u.shape[0], -1)
    src = {"x": x[:, k:], "z": z[:, k:], "x'": x2[:, k:], "z'": z2[:, k:]}
    tail = np.stack([src[a][:, j] for a, j in _tail_layout(code)], axis=-1)
    return np.concatenate([body, tail], axis=1).reshape(lead + (code.n,))


def _split(L, code):
    """Channel LLRs (B, n) -> sys (B, k), p1 (B, k+m), p2 (B, k+m), tail sys x (B, m), x' (B, m)."""
    B, k, m = L.shape[0], code.k, code.m
    nb = (2 if code.rate_half else 3) * k
    body = L[:, :nb].reshape(B, k, -1)
    sys = body[:, :, 0]
    p1 = np.zeros((B, k + m))
    p2 = np.zeros((B, k + m))
    if code.rate_half:
        p1[:, 0:k:2] = body[:, 0::2, 1]
        p2[:, 1:k:2] = body[:, 1::2, 1]
    else:
        p1[:, :k], p2[:, :k] = body[:, :, 1], body[:, :, 2]
    xt, xt2 = np.zeros((B, m)), np.zeros((B, m))
    for pos, (a, j) in enumerate(_tail_layout(code)):
        v = L[:, nb + pos]
        if a == "x":
            xt[:, j] = v
        elif a == "z":
            p1[:, k + j] = v
        elif a == "x'":
            xt2[:, j] = v
        else:
            p2[:, k + j] = v
    return sys, p1, p2, xt, xt2


def turbo_decode(llr, code: TurboCode, num_iter: int = 6, algorithm: str = "map", hard_out: bool = True,
                 ext_scale: float = 1.0, crc=None, return_iterations: bool = False):
    """Iterative turbo decoding of channel LLRs (..., n).

    Returns the information bits (..., k) (``hard_out``) or their a-posteriori LLRs.  Each
    iteration runs both constituent BCJR decoders.  ``ext_scale`` multiplies the exchanged
    extrinsic LLRs (about 0.7 helps max-log-MAP).  With ``crc`` (a CRC name or polynomial of
    :mod:`propagon.link.crc`, attached to the end of each block) decoding of a block stops once
    its hard decisions pass the CRC.  ``return_iterations=True`` also returns the number of
    iterations each block used.
    """
    from .crc import crc_check
    L = np.asarray(llr, dtype=np.float64)
    lead = L.shape[:-1]
    if L.shape[-1] != code.n:
        raise ValueError(f"expected n = {code.n} LLRs, got {L.shape[-1]}")
    L = L.reshape(-1, code.n)
    B, k, m = L.shape[0], code.k, code.m
    sys, p1, p2, xt, xt2 = _split(L, code)
    il = code.interleaver
    sys2 = il.interleave(sys)
    Lc1 = np.stack([np.concatenate([sys, xt], axis=1), p1], axis=-1)
    Lc2 = np.stack([np.concatenate([sys2, xt2], axis=1), p2], axis=-1)
    ext2 = np.zeros((B, k))                      # extrinsic of decoder 2, natural order
    app = sys.copy()
    active = np.ones(B, bool)
    iters = np.zeros(B, int)
    for _ in range(int(num_iter)):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        La1 = np.zeros((idx.size, k + m))
        La1[:, :k] = ext2[idx]
        a1 = _bcjr(Lc1[idx], La1, code.rsc, "zero", algorithm)[:, :k]
        e1 = ext_scale * (a1 - La1[:, :k] - sys[idx])
        La2 = np.zeros((idx.size, k + m))
        La2[:, :k] = il.interleave(e1)
        a2 = _bcjr(Lc2[idx], La2, code.rsc, "zero", algorithm)[:, :k]
        e2 = ext_scale * (a2 - La2[:, :k] - sys2[idx])
        ext2[idx] = il.deinterleave(e2)
        app[idx] = il.deinterleave(a2)
        iters[idx] += 1
        if crc is not None:
            ok = crc_check((app[idx] < 0).astype(np.int8), crc)
            active[idx[ok]] = False
    out = (app < 0).astype(np.int8) if hard_out else app
    out = out.reshape(lead + (k,))
    return (out, iters.reshape(lead)) if return_iterations else out


# --------------------------------------------------------------------------- LTE rate matching
def turbo_streams(codeword, code: TurboCode) -> np.ndarray:
    """Flat rate-1/3 LTE codeword (..., 3 (K + 4)) -> streams d^(0..2) (..., 3, K + 4)."""
    if not code.lte or code.rate_half:
        raise ValueError("LTE streams need the rate 1/3 code with constraint length 4")
    c = np.asarray(codeword)
    return np.swapaxes(c.reshape(c.shape[:-1] + (code.k + 4, 3)), -1, -2)


def _subblock(D: int):
    """Read order of the three sub-block interleavers (TS 36.212 5.1.4.1.1); -1 marks <NULL>."""
    P = np.array(lte_coding_tables()["turbo_subblock_permutation"])
    C = 32
    R = -(-D // C)
    KP = R * C
    ND = KP - D
    y = np.arange(KP) - ND                         # index into d, negative = <NULL>
    y[y < 0] = -1
    v01 = y.reshape(R, C)[:, P].T.ravel()
    k = np.arange(KP)
    pi = (P[k // R] + C * (k % R) + 1) % KP
    v2 = y[pi]
    return R, KP, v01, v2


def _buffer(D: int):
    """Circular buffer w as (stream, index) pairs, -1 index = <NULL> (TS 36.212 5.1.4.1.2)."""
    R, KP, v01, v2 = _subblock(D)
    stream = np.zeros(3 * KP, np.int64)
    index = np.zeros(3 * KP, np.int64)
    index[:KP] = v01
    stream[KP::2], index[KP::2] = 1, v01
    stream[KP + 1::2], index[KP + 1::2] = 2, v2
    return R, KP, stream, index


def _selection(E, rv, D, ncb):
    R, KP, stream, index = _buffer(D)
    Kw = 3 * KP
    ncb = Kw if ncb is None else min(int(ncb), Kw)
    k0 = R * (2 * (-(-ncb // (8 * R))) * int(rv) + 2)
    valid = index[:ncb] >= 0
    order = (k0 + np.arange(ncb)) % ncb
    order = order[valid[order]]
    reps = -(-int(E) // order.size)
    pos = np.tile(order, reps)[:int(E)]
    return stream[pos] * D + index[pos]           # flat index into d (3, D)


def turbo_rate_match(streams, E: int, rv: int = 0, ncb=None) -> np.ndarray:
    """LTE turbo rate matching: streams (..., 3, D) -> E bits for redundancy version ``rv``.

    ``ncb`` limits the soft buffer (default: the full circular buffer K_w = 3 K_Pi).
    """
    d = np.asarray(streams)
    D = d.shape[-1]
    sel = _selection(E, rv, D, ncb)
    return d.reshape(d.shape[:-2] + (3 * D,))[..., sel]


def turbo_rate_recover(llr, D: int, rv: int = 0, ncb=None) -> np.ndarray:
    """Soft inverse of :func:`turbo_rate_match`: LLRs (..., E) -> (..., 3, D); repeats add up."""
    f = np.asarray(llr, dtype=np.float64)
    lead, E = f.shape[:-1], f.shape[-1]
    sel = _selection(E, rv, D, ncb)
    f = f.reshape(-1, E)
    B = f.shape[0]
    flat = (np.arange(B)[:, None] * 3 * D + sel[None, :]).ravel()
    out = np.bincount(flat, weights=f.ravel(), minlength=B * 3 * D)
    return out.reshape(lead + (3, D))


def turbo_codeword(streams) -> np.ndarray:
    """Streams (..., 3, D) -> flat codeword (..., 3 D) in the layout of :func:`turbo_encode`."""
    d = np.asarray(streams)
    return np.swapaxes(d, -1, -2).reshape(d.shape[:-2] + (3 * d.shape[-1],))
