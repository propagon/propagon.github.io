"""SS/PBCH blocks, PBCH coding and cell search.

* :func:`pss`, :func:`sss` - the primary and secondary synchronisation signals of TS 38.211
  7.4.2.2 and 7.4.2.3 (length-127 m-sequences; N_ID^cell = 3 N_ID^(1) + N_ID^(2));
* :func:`pbch_dmrs` - the PBCH DM-RS of TS 38.211 7.4.1.4.1, whose sequence carries the
  2 or 3 least significant bits of the SS/PBCH block index (and the half frame for L_max = 4);
* :func:`ssb_resources`, :func:`ssb_grid` - the 240 x 4 resource grid of an SS/PBCH block
  (TS 38.211 Table 7.4.3.1-1) with the PSS-to-SSS EPRE ratio of TS 38.213 4.1;
* :func:`mib_encode`, :func:`pbch_encode`, :func:`pbch_decode` - the BCH transport channel of
  TS 38.212 7.1 (MIB of TS 38.331, timing bits, payload interleaving, scrambling, CRC24C, polar
  code with K = 56 and E = 864) and the PBCH scrambling of TS 38.211 7.3.3.1;
* :func:`ssb_candidates`, :func:`ssb_times` - the first symbols of the candidate SS/PBCH blocks
  of a half frame, Cases A to G of TS 38.213 4.1, and their start times;
* :func:`ssb_waveform`, :func:`cell_search`, :func:`run_cell_search` - a transmitted SS/PBCH
  block in an OFDM slot, and the receiver that finds it: PSS timing, N_ID^(2) and fractional
  frequency offset, SSS N_ID^(1), the block index from the PBCH DM-RS, then PBCH decoding.

The tables (resource positions, candidate positions, the payload interleaver G(j) of TS 38.212
Table 7.1.1-1, the MIB fields) come from the 3GPP Word files through
``tools/extract_beam_tables.py``; the DM-RS positions of Table 7.4.3.1-1 are equation pictures
in the Word file and are written out in :func:`ssb_resources`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import numpy as np

from .crc import crc_parity
from .modulation import demodulate, modulate
from .numerology import Carrier
from .ofdm import ofdm_modulate
from .polar import (
    polar_code,
    polar_decode,
    polar_encode,
    polar_rate_match,
    polar_rate_recover,
    select_path,
)
from .sequences import gold_sequence, qpsk_sequence
from .tables import beam_tables

N_SC_SSB = 240                  # subcarriers of an SS/PBCH block
N_SYM_SSB = 4                   # OFDM symbols of an SS/PBCH block
M_BIT = 864                     # PBCH bits per SS/PBCH block (432 QPSK symbols)
MIB_BITS = 24                   # BCCH-BCH-Message (A-bar of TS 38.212 7.1.1)
PBCH_A = MIB_BITS + 8           # payload with the timing bits
PBCH_K = PBCH_A + 24            # with CRC24C
N_ID1 = 336
N_ID2 = 3


# --- sequences --------------------------------------------------------------------------------
def _msequence(init, taps, n=127):
    """x(i + 7) = sum of x(i + t) for t in taps (mod 2), x(0..6) = init."""
    x = np.zeros(n + 7, np.int8)
    x[:7] = init
    for i in range(n):
        x[i + 7] = sum(x[i + t] for t in taps) % 2
    return x[:n]


@cache
def _pss_x():
    # [x(6) .. x(0)] = [1 1 1 0 1 1 0]  (TS 38.211 7.4.2.2.1)
    return _msequence([0, 1, 1, 0, 1, 1, 1], (4, 0))


@cache
def _sss_x():
    # [x0(6) .. x0(0)] = [x1(6) .. x1(0)] = [0 0 0 0 0 0 1]  (TS 38.211 7.4.2.3.1)
    init = [1, 0, 0, 0, 0, 0, 0]
    return _msequence(init, (4, 0)), _msequence(init, (1, 0))


def pss(n_id2: int) -> np.ndarray:
    """d_PSS(n) = 1 - 2x(m), m = (n + 43 N_ID^(2)) mod 127 (TS 38.211 7.4.2.2.1)."""
    n_id2 = int(n_id2)
    if not 0 <= n_id2 < N_ID2:
        raise ValueError("N_ID^(2) must be 0, 1 or 2")
    m = (np.arange(127) + 43 * n_id2) % 127
    return (1 - 2 * _pss_x()[m]).astype(float)


def sss(n_id1, n_id2: int) -> np.ndarray:
    """d_SSS(n) of TS 38.211 7.4.2.3.1; ``n_id1`` may be an array (result ``shape + (127,)``)."""
    a = np.asarray(n_id1, dtype=np.int64)
    if np.any((a < 0) | (a >= N_ID1)) or not 0 <= int(n_id2) < N_ID2:
        raise ValueError("N_ID^(1) must be 0..335 and N_ID^(2) 0..2")
    x0, x1 = _sss_x()
    m0 = 15 * (a // 112) + 5 * int(n_id2)
    m1 = a % 112
    n = np.arange(127)
    return ((1 - 2 * x0[(n + m0[..., None]) % 127]) * (1 - 2 * x1[(n + m1[..., None]) % 127])).astype(float)


def cell_id(n_id1: int, n_id2: int) -> int:
    """N_ID^cell = 3 N_ID^(1) + N_ID^(2)."""
    return 3 * int(n_id1) + int(n_id2)


def split_cell_id(n_id_cell: int) -> tuple[int, int]:
    """(N_ID^(1), N_ID^(2)) of a physical cell ID 0..1007."""
    n = int(n_id_cell)
    if not 0 <= n < 3 * N_ID1:
        raise ValueError("the physical cell ID must be 0..1007")
    return n // 3, n % 3


def i_ssb_bar(i_ssb: int, l_max: int = 8, n_hf: int = 0) -> int:
    """The DM-RS index i-bar_SSB: the 2 LSBs of the block index plus 4 n_hf for L_max = 4,
    the 3 LSBs for L_max > 4 (TS 38.211 7.4.1.4.1)."""
    return (int(i_ssb) % 4) + 4 * int(n_hf) if int(l_max) == 4 else int(i_ssb) % 8


def pbch_dmrs_cinit(n_id_cell: int, i_bar: int) -> int:
    """c_init = 2^11 (i-bar + 1)(floor(N_ID / 4) + 1) + 2^6 (i-bar + 1) + (N_ID mod 4)."""
    n, i = int(n_id_cell), int(i_bar)
    return (1 << 11) * (i + 1) * (n // 4 + 1) + (1 << 6) * (i + 1) + n % 4


def pbch_dmrs(n_id_cell: int, i_bar: int) -> np.ndarray:
    """The 144 PBCH DM-RS symbols r(0..143) for DM-RS index ``i_bar`` (0..7)."""
    if not 0 <= int(i_bar) < 8:
        raise ValueError("i-bar_SSB must be 0..7")
    return qpsk_sequence(pbch_dmrs_cinit(n_id_cell, i_bar), 144)


# --- resource grid ----------------------------------------------------------------------------
def _expand(entries):
    k, l = [], []
    for e in entries:
        for a, b in e["k"]:
            kk = np.arange(a, b + 1)
            k.append(kk)
            l.append(np.full(kk.size, e["symbol"]))
    k, l = np.concatenate(k), np.concatenate(l)
    o = np.lexsort((k, l))                      # first k, then l
    return k[o], l[o]


@cache
def _resources(v: int):
    t = beam_tables()["ssb_resources"]
    out = {key: _expand(t[key]) for key in ("pss", "sss", "zero")}
    # DM-RS of Table 7.4.3.1-1: symbols 1 and 3 at k = 0+v, 4+v, ..., 236+v, symbol 2 at
    # k = 0+v, ..., 44+v and 192+v, ..., 236+v, with v = N_ID^cell mod 4
    dk = np.concatenate([np.arange(0, 237, 4) + v, np.arange(0, 45, 4) + v, np.arange(192, 237, 4) + v,
                         np.arange(0, 237, 4) + v])
    dl = np.concatenate([np.full(60, 1), np.full(12, 2), np.full(12, 2), np.full(60, 3)])
    out["dmrs"] = (dk, dl)
    pk, pl = _expand(t["pbch"])
    used = set(zip(dk.tolist(), dl.tolist()))
    keep = np.array([(a, b) not in used for a, b in zip(pk.tolist(), pl.tolist())])
    out["pbch"] = (pk[keep], pl[keep])
    assert out["dmrs"][0].size == 144 and out["pbch"][0].size == M_BIT // 2
    return out


def ssb_resources(n_id_cell: int = 0) -> dict:
    """Subcarrier and symbol indices ``(k, l)`` within the block of ``"pss"``, ``"sss"``,
    ``"pbch"`` (data), ``"dmrs"`` and ``"zero"`` (set to 0), each in mapping order."""
    return {key: (k.copy(), l.copy()) for key, (k, l) in _resources(int(n_id_cell) % 4).items()}


def pbch_scrambling(n_id_cell: int, i_ssb: int, l_max: int = 8) -> np.ndarray:
    """c(i + v M_bit), i = 0..863, with c_init = N_ID^cell (TS 38.211 7.3.3.1)."""
    v = int(i_ssb) % (4 if int(l_max) == 4 else 8)
    return gold_sequence(int(n_id_cell), M_BIT, v * M_BIT)


def ssb_grid(n_id_cell: int, i_ssb: int = 0, l_max: int = 8, n_hf: int = 0, pbch_bits=None,
             pss_boost_db: float = 0.0, rng=None) -> np.ndarray:
    """The 240 x 4 resource grid of one SS/PBCH block.

    ``pbch_bits`` are the 864 coded BCH bits (:func:`pbch_encode`); without them the PBCH
    carries random bits. ``pss_boost_db`` is the PSS-to-SSS EPRE ratio, 0 or 3 dB in TS 38.213
    4.1. SSS, PBCH DM-RS and PBCH have unit energy per resource element.
    """
    n1, n2 = split_cell_id(n_id_cell)
    l_max = int(l_max)
    if not 0 <= int(i_ssb) < l_max:
        raise ValueError(f"SS/PBCH block index must be 0..{l_max - 1}")
    r = _resources(int(n_id_cell) % 4)
    g = np.zeros((N_SC_SSB, N_SYM_SSB), complex)
    g[r["pss"]] = 10 ** (pss_boost_db / 20) * pss(n2)
    g[r["sss"]] = sss(n1, n2)
    g[r["dmrs"]] = pbch_dmrs(n_id_cell, i_ssb_bar(i_ssb, l_max, n_hf))
    if pbch_bits is None:
        pbch_bits = np.random.default_rng(rng).integers(0, 2, M_BIT)
    b = np.asarray(pbch_bits, np.int8) ^ pbch_scrambling(n_id_cell, i_ssb, l_max)
    g[r["pbch"]] = modulate(b, "qpsk")
    return g


# --- BCH (TS 38.212 7.1) ---------------------------------------------------------------------
def mib_fields() -> list[tuple[str, int]]:
    """The BCCH-BCH-Message bit fields (TS 38.331) in transmission order, with widths."""
    return [(f, int(w)) for f, w in beam_tables()["mib_fields"]]


_MIB_ARGS = {"systemFrameNumber": "sfn", "subCarrierSpacingCommon": "scs_common",
             "ssb-SubcarrierOffset": "k_ssb", "dmrs-TypeA-Position": "dmrs_type_a_position",
             "pdcch-ConfigSIB1.controlResourceSetZero": "coreset_zero",
             "pdcch-ConfigSIB1.searchSpaceZero": "search_space_zero", "cellBarred": "cell_barred",
             "intraFreqReselection": "intra_freq_reselection", "spare": "spare",
             "message_choice": "message_choice"}


def mib_encode(sfn: int = 0, scs_common: int = 1, k_ssb: int = 0, dmrs_type_a_position: int = 0,
               coreset_zero: int = 0, search_space_zero: int = 0, cell_barred: int = 1,
               intra_freq_reselection: int = 0) -> np.ndarray:
    """The 24 bits of a BCCH-BCH-Message carrying a MIB (unaligned PER, MSB first).

    ``sfn`` is the whole 10-bit system frame number: the MIB carries its 6 MSBs (the 4 LSBs
    travel in the PBCH timing bits); ``k_ssb`` is 0..31 and the MIB carries its 4 LSBs.
    Enumerations are given by value index (``cell_barred=1`` is notBarred).
    """
    vals = {"sfn": int(sfn) >> 4, "scs_common": scs_common, "k_ssb": int(k_ssb) % 16,
            "dmrs_type_a_position": dmrs_type_a_position, "coreset_zero": coreset_zero,
            "search_space_zero": search_space_zero, "cell_barred": cell_barred,
            "intra_freq_reselection": intra_freq_reselection, "spare": 0, "message_choice": 0}
    bits = []
    for f, w in mib_fields():
        v = int(vals[_MIB_ARGS[f]])
        if not 0 <= v < (1 << w):
            raise ValueError(f"{f} does not fit in {w} bits")
        bits += [(v >> (w - 1 - i)) & 1 for i in range(w)]
    return np.array(bits, np.int8)


def mib_decode(bits) -> dict:
    """Fields of a 24-bit BCCH-BCH-Message, named as the arguments of :func:`mib_encode`
    (``sfn_msb`` holds the 6 MSBs of the system frame number)."""
    b = np.asarray(bits, np.int64).ravel()
    out, i = {}, 0
    for f, w in mib_fields():
        v = int(sum(int(x) << (w - 1 - j) for j, x in enumerate(b[i:i + w])))
        out["sfn_msb" if f == "systemFrameNumber" else _MIB_ARGS[f]] = v
        i += w
    return out


@cache
def _payload_layout():
    """Interleaved position of each payload bit a-bar_i (TS 38.212 7.1.1) and the SFN bits."""
    G = beam_tables()["pbch_interleaver"]
    fields = mib_fields()
    sfn_bits, i = set(), 0
    for f, w in fields:
        if f == "systemFrameNumber":
            sfn_bits.update(range(i, i + w))
        i += w
    A0 = MIB_BITS
    sfn_bits.update(range(A0, A0 + 4))
    j_sfn, j_hrf, j_ssb, j_other = 0, 10, 11, 14
    pos = np.zeros(PBCH_A, np.int64)
    for i in range(PBCH_A):
        if i in sfn_bits:
            pos[i] = G[j_sfn]
            j_sfn += 1
        elif i == A0 + 4:
            pos[i] = G[j_hrf]
        elif A0 + 5 <= i <= A0 + 7:
            pos[i] = G[j_ssb]
            j_ssb += 1
        else:
            pos[i] = G[j_other]
            j_other += 1
    assert sorted(pos.tolist()) == list(range(PBCH_A))
    return pos


def _unscrambled(l_max: int) -> np.ndarray:
    """Payload bits a-bar_i that skip the first scrambling: 2nd and 3rd LSB of the SFN, the half
    frame bit and the block-index bits (none for L_max 4 and 8, 1 for 10, 2 for 20, 3 for 64)."""
    A0 = MIB_BITS
    idx = [A0 + 1, A0 + 2, A0 + 4]
    idx += {4: [], 8: [], 10: [A0 + 7], 20: [A0 + 6, A0 + 7], 64: [A0 + 5, A0 + 6, A0 + 7]}[int(l_max)]
    return np.array(idx)


def _timing_bits(sfn, half_frame, l_max, i_ssb, k_ssb, extra):
    s = int(sfn)
    b = [(s >> 3) & 1, (s >> 2) & 1, (s >> 1) & 1, s & 1, int(half_frame) & 1]
    l_max, i_ssb = int(l_max), int(i_ssb)
    if l_max == 64:
        b += [(i_ssb >> 5) & 1, (i_ssb >> 4) & 1, (i_ssb >> 3) & 1]
    elif l_max == 20:
        b += [(int(k_ssb) >> 4) & 1, (i_ssb >> 4) & 1, (i_ssb >> 3) & 1]
    elif l_max == 10:
        b += [(int(k_ssb) >> 4) & 1, 0, (i_ssb >> 3) & 1]
    else:
        b += [(int(k_ssb) >> 4) & 1, 0, int(extra) & 1]
    return b


def _first_scrambling(n_id_cell, l_max, v):
    """s_0 .. s_{A-1} over the interleaved payload a_i (TS 38.212 7.1.2)."""
    pos = _payload_layout()
    skip = np.zeros(PBCH_A, bool)
    skip[pos[_unscrambled(l_max)]] = True
    M = PBCH_A - int(skip.sum())
    c = gold_sequence(int(n_id_cell), M, int(v) * M)
    s = np.zeros(PBCH_A, np.int8)
    s[~skip] = c
    return s


def pbch_payload(mib_bits, sfn: int, half_frame: int = 0, l_max: int = 8, i_ssb: int = 0, k_ssb: int = 0,
                 pdcch_repetition: int = 0, n_id_cell: int | None = None) -> np.ndarray:
    """The 32 payload bits a_i after interleaving (TS 38.212 7.1.1), scrambled as in 7.1.2 when
    ``n_id_cell`` is given."""
    a_bar = np.concatenate([np.asarray(mib_bits, np.int8).ravel(),
                            np.array(_timing_bits(sfn, half_frame, l_max, i_ssb, k_ssb, pdcch_repetition), np.int8)])
    if a_bar.size != PBCH_A:
        raise ValueError(f"the MIB has {MIB_BITS} bits")
    a = np.empty(PBCH_A, np.int8)
    a[_payload_layout()] = a_bar
    if n_id_cell is not None:
        v = 2 * ((int(sfn) >> 2) & 1) + ((int(sfn) >> 1) & 1)        # Table 7.1.2-1
        a ^= _first_scrambling(n_id_cell, l_max, v)
    return a


@cache
def _bch_code():
    return polar_code(PBCH_K, M_BIT, n_max=9, i_il=True)            # 7.1.4, 7.1.5


def pbch_encode(mib_bits, n_id_cell: int, sfn: int, half_frame: int = 0, l_max: int = 8, i_ssb: int = 0,
                k_ssb: int = 0, pdcch_repetition: int = 0) -> np.ndarray:
    """The 864 coded BCH bits of TS 38.212 7.1 (before the PBCH scrambling of TS 38.211)."""
    a = pbch_payload(mib_bits, sfn, half_frame, l_max, i_ssb, k_ssb, pdcch_repetition, n_id_cell)
    c = np.concatenate([a, crc_parity(a, "24C")])
    code = _bch_code()
    return polar_rate_match(polar_encode(c, code), code)


@dataclass
class PBCHResult:
    """A decoded BCH transport block: ``crc_ok``, the MIB fields, the 10-bit ``sfn``, the half
    frame bit and the block-index MSBs (L_max = 10, 20, 64) or k_SSB's MSB (other L_max)."""

    crc_ok: np.ndarray
    mib_bits: np.ndarray
    sfn: np.ndarray
    half_frame: np.ndarray
    ssb_index_msb: np.ndarray
    k_ssb_msb: np.ndarray

    def mib(self, i: int = 0) -> dict:
        """Fields of the ``i``-th decoded MIB (:func:`mib_decode`) plus ``sfn`` and ``half_frame``."""
        b = self.mib_bits.reshape(-1, MIB_BITS)[i]
        d = mib_decode(b)
        d["sfn"] = int(np.ravel(self.sfn)[i])
        d["half_frame"] = int(np.ravel(self.half_frame)[i])
        return d


def pbch_decode(llr, n_id_cell: int, l_max: int = 8, list_size: int = 8) -> PBCHResult:
    """CA-SCL decoding of BCH LLRs (..., 864), already descrambled with :func:`pbch_scrambling`.

    The first scrambling is undone after decoding: its offset comes from the 2nd and 3rd LSB of
    the SFN, which are themselves not scrambled.
    """
    y = np.asarray(llr, float)
    lead = y.shape[:-1]
    y = y.reshape(-1, M_BIT)
    code = _bch_code()
    cands, pm = polar_decode(polar_rate_recover(y, code), code, list_size)
    ok = np.all(crc_parity(cands[..., :PBCH_A], "24C") == cands[..., PBCH_A:], axis=-1)
    c, passed = select_path(cands, pm, ok)
    a = c[:, :PBCH_A].astype(np.int8)
    pos = _payload_layout()
    A0 = MIB_BITS
    v = 2 * a[:, pos[A0 + 1]] + a[:, pos[A0 + 2]]
    for vv in range(4):
        sel = v == vv
        if np.any(sel):
            a[sel] ^= _first_scrambling(n_id_cell, l_max, vv)
    a_bar = a[:, pos]
    mib = a_bar[:, :MIB_BITS]
    msb = np.zeros(a.shape[0], np.int64)
    i = 0
    for f, w in mib_fields():
        if f == "systemFrameNumber":
            for j in range(w):
                msb = 2 * msb + mib[:, i + j]
        i += w
    lsb = 8 * a_bar[:, A0] + 4 * a_bar[:, A0 + 1] + 2 * a_bar[:, A0 + 2] + a_bar[:, A0 + 3]
    sfn = 16 * msb + lsb
    l_max = int(l_max)
    t = a_bar[:, A0 + 5:A0 + 8].astype(np.int64)
    if l_max == 64:
        idx_msb, kmsb = 4 * t[:, 0] + 2 * t[:, 1] + t[:, 2], np.zeros_like(sfn)
    elif l_max == 20:
        idx_msb, kmsb = 2 * t[:, 1] + t[:, 2], t[:, 0]
    elif l_max == 10:
        idx_msb, kmsb = t[:, 2], t[:, 0]
    else:
        idx_msb, kmsb = np.zeros_like(sfn), t[:, 0]
    return PBCHResult(crc_ok=passed.reshape(lead), mib_bits=mib.reshape(lead + (MIB_BITS,)),
                      sfn=sfn.reshape(lead), half_frame=a_bar[:, A0 + 4].reshape(lead),
                      ssb_index_msb=idx_msb.reshape(lead), k_ssb_msb=kmsb.reshape(lead))


# --- candidate positions (TS 38.213 4.1) -----------------------------------------------------
def _fc_ok(rule, fc, ranges):
    if rule is None:
        return True
    op, x = rule
    if op == "range":
        lo, hi = ranges[x]
        return lo <= fc <= hi
    lo1, hi1 = ranges["FR1"]
    return {"le": fc <= x, "gt": x < fc <= hi1, "lt": fc < x, "ge": x <= fc <= hi1}[op] and fc >= lo1


def ssb_cases() -> dict:
    """Cases A to G of TS 38.213 4.1: SCS, first symbols, period and the rules for n."""
    return beam_tables()["ssb_cases"]


def ssb_candidates(case: str, fc_ghz: float, shared_spectrum: bool = False, paired: bool = True) -> np.ndarray:
    """First symbols of the candidate SS/PBCH blocks of a half frame (symbol 0 = first symbol
    of the first slot), in increasing order; their number is L_max-bar (TS 38.213 4.1)."""
    c = ssb_cases()[str(case).upper()]
    ranges = beam_tables()["frequency_ranges_ghz"]
    rules = [r for r in c["rules"] if bool(r["shared"]) == bool(shared_spectrum)]
    if not rules:
        raise ValueError(f"Case {case} has no candidate positions for this spectrum access")
    rules = [r for r in rules if r["duplex"] in (None, "paired" if paired else "unpaired")]
    rules = [r for r in rules if r["fc"] is None or _fc_ok(r["fc"], float(fc_ghz), ranges)]
    if not rules:
        raise ValueError(f"Case {case} is not defined at {fc_ghz} GHz")
    n = np.asarray(rules[0]["n"])
    s = np.asarray(c["symbols"])
    return np.sort((s[None, :] + c["period"] * n[:, None]).ravel())


def ssb_times(case: str, fc_ghz: float, shared_spectrum: bool = False, paired: bool = True,
              half_frame: int = 0) -> np.ndarray:
    """Start time (s, from the start of the frame) of every candidate SS/PBCH block."""
    c = ssb_cases()[str(case).upper()]
    first = ssb_candidates(case, fc_ghz, shared_spectrum, paired)
    car = Carrier(n_rb=20, scs_khz=c["scs_khz"])
    n_slots = int(first.max()) // 14 + 1
    starts = car.symbol_starts(n_slots) / car.sample_rate
    return 5e-3 * int(half_frame) + starts[first]


# --- waveform and cell search ------------------------------------------------------------------
def _ssb_carrier(scs_khz: float) -> Carrier:
    return Carrier(n_rb=20, scs_khz=scs_khz, nfft=256)


def ssb_waveform(n_id_cell: int, scs_khz: float = 30.0, first_symbol: int = 2, i_ssb: int = 0, l_max: int = 8,
                 n_hf: int = 0, pbch_bits=None, pss_boost_db: float = 0.0, carrier: Carrier | None = None,
                 k0: int | None = None, rng=None):
    """One slot of OFDM signal carrying an SS/PBCH block in symbols ``first_symbol`` to
    ``first_symbol + 3`` and subcarriers ``k0`` to ``k0 + 239`` (default: centred).

    The default carrier is 20 resource blocks at ``scs_khz`` with a 256-point FFT. Returns
    ``(x, carrier, k0)``.
    """
    car = carrier or _ssb_carrier(scs_khz)
    if car.n_sc < N_SC_SSB:
        raise ValueError("the carrier must have at least 20 resource blocks")
    k0 = (car.n_sc - N_SC_SSB) // 2 if k0 is None else int(k0)
    L = car.symbols_per_slot
    if not 0 <= first_symbol <= L - N_SYM_SSB:
        raise ValueError("the block must fit in the slot")
    grid = np.zeros((car.n_sc, L), complex)
    grid[k0:k0 + N_SC_SSB, first_symbol:first_symbol + N_SYM_SSB] = ssb_grid(
        n_id_cell, i_ssb, l_max, n_hf, pbch_bits, pss_boost_db, rng)
    return ofdm_modulate(grid, car), car, k0


@cache
def _pss_replicas(nfft: int, bins: tuple):
    """Time-domain PSS symbols (3, nfft), unit-energy per subcarrier, no CP."""
    X = np.zeros((N_ID2, nfft), complex)
    X[:, list(bins)] = np.stack([pss(n) for n in range(N_ID2)])
    return np.fft.ifft(X, axis=1) * np.sqrt(nfft)


@dataclass
class CellSearchResult:
    """What :func:`cell_search` found: the cell ID, the start sample of the PSS symbol's useful
    part, the fractional frequency offset, the DM-RS index i-bar_SSB, the detection metrics and,
    if decoded, the BCH (:class:`PBCHResult`)."""

    n_id_cell: int
    n_id1: int
    n_id2: int
    timing: int
    cfo_hz: float
    i_bar: int
    pss_metric: float
    sss_metric: np.ndarray = field(repr=False)
    dmrs_metric: np.ndarray = field(repr=False)
    l_max: int = 8
    pbch_llr: np.ndarray | None = field(default=None, repr=False)
    pbch: PBCHResult | None = None

    @property
    def ssb_index(self) -> int:
        """The block index: the 2 (L_max = 4) or 3 LSBs from i-bar, and for L_max = 10, 20 and 64
        the MSBs from the decoded BCH (when its CRC passed)."""
        if self.l_max == 4:
            return self.i_bar % 4
        if self.l_max in (10, 20, 64) and self.pbch is not None and bool(np.ravel(self.pbch.crc_ok)[0]):
            return 8 * int(np.ravel(self.pbch.ssb_index_msb)[0]) + self.i_bar
        return self.i_bar

    @property
    def half_frame(self) -> int | None:
        """The half frame from i-bar (L_max = 4) or from the decoded BCH, else None."""
        if self.l_max == 4:
            return self.i_bar // 4
        if self.pbch is not None and bool(np.ravel(self.pbch.crc_ok)[0]):
            return int(np.ravel(self.pbch.half_frame)[0])
        return None


def _correlate(y, ref):
    """Correlations of ``y`` (n_rx, n) with the first and the second half of each reference
    symbol ``ref`` (n_ref, N), aligned to the symbol start: two arrays (n_ref, n_rx, n - N + 1)."""
    N = ref.shape[-1]
    T = y.shape[-1] - N + 1
    size = 1 << int(np.ceil(np.log2(y.shape[-1] + N)))
    Y = np.fft.fft(y, size, axis=-1)
    out = []
    for lo, hi in ((0, N // 2), (N // 2, N)):
        r = np.zeros(ref.shape, complex)
        r[:, lo:hi] = ref[:, lo:hi]
        R = np.conj(np.fft.fft(r, size, axis=-1))
        out.append(np.fft.ifft(Y[None] * R[:, None], axis=-1)[..., :T])
    return out


def cell_search(y, carrier: Carrier | None = None, k0: int | None = None, l_max: int = 8, n_hf: int | None = None,
                decode: bool = True, scs_khz: float = 30.0, list_size: int = 8,
                time_average: bool = True) -> CellSearchResult:
    """Find an SS/PBCH block in the received samples ``y`` (n_rx, n_samples) or (n_samples,).

    1. PSS: correlation with the three time-domain PSS symbols, in two halves combined
       non-coherently (robust to a frequency offset), summed over receive antennas; the peak
       gives the timing and N_ID^(2), the phase between the halves the fractional frequency
       offset, which is then removed.
    2. SSS: the four symbols are FFT'd; the PSS gives a channel estimate per subcarrier, and the
       336 SSS candidates are correlated with it. The largest magnitude wins (a residual
       frequency offset turns the phase between the two symbols), and the angle of the winner
       refines the frequency offset.
    3. PBCH DM-RS: the 8 candidate sequences i-bar are correlated per resource block and
       combined non-coherently.
    4. PBCH: least-squares channel estimate on the DM-RS of the found i-bar, smoothed over three
       DM-RS in frequency and (``time_average``, for slow channels) averaged over the three
       symbols, linear interpolation in frequency, MRC over the antennas, QPSK LLRs,
       descrambling and BCH decoding.

    ``k0`` is the first subcarrier of the block in the carrier (default: centred). The block
    must not contain the first symbol of a half subframe (true for every candidate position of
    TS 38.213 4.1), so its four symbols have the same cyclic prefix. ``n_hf`` (for L_max = 4)
    is the half frame if known; otherwise i-bar covers both half frames.
    """
    car = carrier or _ssb_carrier(scs_khz)
    yy = np.asarray(y)
    if yy.ndim == 1:
        yy = yy[None]
    N = car.nfft
    k0 = (car.n_sc - N_SC_SSB) // 2 if k0 is None else int(k0)
    bins = car.fft_bins()[k0:k0 + N_SC_SSB]
    reps = _pss_replicas(N, tuple(int(b) for b in bins[56:183]))
    c1, c2 = _correlate(yy, reps)                                  # (3, n_rx, T)
    energy = np.convolve(np.sum(np.abs(yy) ** 2, axis=0), np.ones(N), mode="valid")
    metric = (np.sum(np.abs(c1) ** 2, axis=1) + np.sum(np.abs(c2) ** 2, axis=1)) / np.maximum(energy, 1e-30)
    n2, t0 = np.unravel_index(int(np.argmax(metric)), metric.shape)
    n2, t0 = int(n2), int(t0)
    # fractional CFO from the two halves: phase advance over N/2 samples
    ph = np.angle(np.sum(np.conj(c1[n2, :, t0]) * c2[n2, :, t0]))
    cfo = ph / (2 * np.pi * (N / 2) / car.sample_rate)
    cp = car.cp_samples(1)
    back = min(cp // 4, t0)                     # start the FFT window a little inside the CP
    ramp = np.exp(2j * np.pi * bins * back / N)
    T_sym = (N + cp) / car.sample_rate

    def grid(eps):
        yc = yy * np.exp(-2j * np.pi * eps * np.arange(yy.shape[1]) / car.sample_rate)[None]
        Y = np.zeros((yy.shape[0], N_SC_SSB, N_SYM_SSB), complex)
        for s in range(N_SYM_SSB):
            a = t0 - back + s * (N + cp)
            seg = yc[:, a:a + N]
            if seg.shape[1] < N:
                seg = np.concatenate([seg, np.zeros((yy.shape[0], N - seg.shape[1]))], axis=1)
            Y[:, :, s] = (np.fft.fft(seg, axis=1) / np.sqrt(N))[:, bins] * ramp[None]
        return Y

    Y = grid(cfo)
    # SSS: correlation with the PSS channel estimate; its magnitude ignores the phase that a
    # residual frequency offset adds between the two symbols, its angle measures that offset
    h_pss = Y[:, 56:183, 0] * pss(n2)[None]
    z = np.sum(np.conj(h_pss) * Y[:, 56:183, 2], axis=0)           # (127,)
    c_sss = sss(np.arange(N_ID1), n2) @ z
    m_sss = np.abs(c_sss)
    n1 = int(np.argmax(m_sss))
    cfo = cfo + float(np.angle(c_sss[n1])) / (2 * np.pi * 2 * T_sym)
    Y = grid(cfo)
    nid = cell_id(n1, n2)
    # PBCH DM-RS index
    r = _resources(nid % 4)
    dk, dl = r["dmrs"]
    yd = Y[:, dk, dl]                                               # (n_rx, 144)
    cand = range(8) if not (int(l_max) == 4 and n_hf is not None) else [i + 4 * int(n_hf) for i in range(4)]
    m_dmrs = np.full(8, -np.inf)
    groups = np.concatenate([np.arange(60) // 3, 20 + np.arange(24) // 3, 28 + np.arange(60) // 3])
    for i in cand:
        p = yd * np.conj(pbch_dmrs(nid, i))[None]
        s = np.zeros((yy.shape[0], groups.max() + 1), complex)
        np.add.at(s, (slice(None), groups), p)
        m_dmrs[i] = float(np.sum(np.abs(s) ** 2))
    ib = int(np.argmax(m_dmrs))
    res = CellSearchResult(n_id_cell=nid, n_id1=n1, n_id2=n2, timing=t0, cfo_hz=float(cfo), i_bar=ib,
                           pss_metric=float(metric[n2, t0]), sss_metric=m_sss, dmrs_metric=m_dmrs,
                           l_max=int(l_max))
    # PBCH: least-squares estimates on the DM-RS, smoothed over 3 neighbours in frequency (and
    # averaged over the three symbols when time_average), interpolated to the data subcarriers
    hd = yd * np.conj(pbch_dmrs(nid, ib))[None]                     # (n_rx, 144)
    hs = np.zeros_like(hd)
    for sym in (1, 2, 3):
        sel = np.nonzero(dl == sym)[0]
        for part in np.split(sel, np.nonzero(np.diff(dk[sel]) > 4)[0] + 1):
            v = hd[:, part]
            pad = np.concatenate([v[:, :1], v, v[:, -1:]], axis=1)
            hs[:, part] = (pad[:, :-2] + pad[:, 1:-1] + pad[:, 2:]) / 3
    n0 = max(1.5 * float(np.mean(np.abs(hd - hs) ** 2)), 1e-12)   # 3-tap smoothing keeps 2/3 of the noise
    if time_average:
        avg = np.zeros((yy.shape[0], N_SC_SSB), complex)
        cnt = np.zeros(N_SC_SSB)
        np.add.at(avg, (slice(None), dk), hs)
        np.add.at(cnt, dk, 1.0)
        hs = avg[:, dk] / cnt[dk][None]
    pk, pl = r["pbch"]
    H = np.zeros((yy.shape[0], pk.size), complex)
    for sym in (1, 2, 3):
        sel_d, sel_p = dl == sym, pl == sym
        for rx in range(yy.shape[0]):
            H[rx, sel_p] = (np.interp(pk[sel_p], dk[sel_d], hs[rx, sel_d].real)
                            + 1j * np.interp(pk[sel_p], dk[sel_d], hs[rx, sel_d].imag))
    yp = Y[:, pk, pl]
    g = np.sum(np.abs(H) ** 2, axis=0)
    xh = np.sum(np.conj(H) * yp, axis=0) / np.maximum(g, 1e-30)
    llr = demodulate(xh, "qpsk", noise_var=n0 / np.maximum(g, 1e-30), method="maxlog")
    v = ib % (4 if int(l_max) == 4 else 8)
    llr = llr * (1.0 - 2.0 * gold_sequence(nid, M_BIT, v * M_BIT))
    res.pbch_llr = llr
    if decode:
        res.pbch = pbch_decode(llr, nid, l_max, list_size)
    return res


@dataclass
class CellSearchStats:
    """Detection rates of :func:`run_cell_search` per SNR (Es/N0 per resource element of the SSS).

    ``cell_id``: N_ID^cell found; ``timing``: PSS timing within half a cyclic prefix of the first
    path; ``ssb_index``: i-bar right too; ``pbch``: BCH CRC passed with the MIB that was sent;
    ``success``: all of these.
    """

    snr_db: np.ndarray
    cell_id: np.ndarray
    timing: np.ndarray
    ssb_index: np.ndarray
    pbch: np.ndarray
    success: np.ndarray
    cfo_error_hz: np.ndarray
    trials: int

    def as_dict(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}


def run_cell_search(snr_db=(-12, -10, -8, -6, -4, -2, 0), trials: int = 100, scs_khz: float = 30.0,
                    channel=None, n_rx: int = 1, fc: float = 3.5e9, speed: float = 0.0, cfo: float = 0.0,
                    l_max: int = 8, pss_boost_db: float = 0.0, decode: bool = True, list_size: int = 8,
                    rng=None) -> CellSearchStats:
    """Monte Carlo cell search: random cell ID, block index, SFN and MIB, a random start sample
    within one OFDM symbol and a random frequency offset uniform in +-``cfo`` subcarrier
    spacings; ``channel`` is ``None`` (AWGN), a :class:`~propagon.cdl.TDL` model, or a callable
    ``channel(rng) -> Channel`` with ``n_rx`` receive ports and one transmit port.
    The BCH of all trials at one SNR is decoded in one batch.
    """
    rng = np.random.default_rng(rng)
    snr = np.atleast_1d(np.asarray(snr_db, float))
    car = _ssb_carrier(scs_khz)
    N, cp = car.nfft, car.cp_samples(1)
    first = 2
    out = {k: np.zeros(snr.size) for k in ("cell_id", "timing", "ssb_index", "pbch", "success", "cfo")}
    from .channel import apply_channel_time
    for si, s in enumerate(snr):
        n0 = 10 ** (-s / 10)
        llrs, meta = [], []
        for _ in range(int(trials)):
            nid = int(rng.integers(0, 3 * N_ID1))
            issb = int(rng.integers(0, int(l_max)))
            sfn = int(rng.integers(0, 1024))
            hf = int(rng.integers(0, 2))
            mib = mib_encode(sfn=sfn, k_ssb=int(rng.integers(0, 16)), coreset_zero=int(rng.integers(0, 16)),
                             search_space_zero=int(rng.integers(0, 16)), cell_barred=int(rng.integers(0, 2)))
            bits = pbch_encode(mib, nid, sfn, hf, l_max, issb)
            x, _, k0 = ssb_waveform(nid, car.scs_khz, first, issb, l_max, hf, bits, pss_boost_db, car)
            if channel is None:
                y = np.repeat(x[None], int(n_rx), axis=0)
            else:
                if callable(channel) and not hasattr(channel, "channel"):
                    ch = channel(rng)
                else:
                    ch = channel.channel(fc, speed=speed, times=np.array([0.0]), n_rx=int(n_rx), n_tx=1, rng=rng)
                y = apply_channel_time(x[None], ch, car.sample_rate)
            off = int(rng.integers(0, N))
            eps = float(rng.uniform(-cfo, cfo)) * car.scs if cfo else 0.0
            y = np.concatenate([np.zeros((y.shape[0], off)), y, np.zeros((y.shape[0], N))], axis=1)
            y = y * np.exp(2j * np.pi * eps * np.arange(y.shape[1]) / car.sample_rate)[None]
            y = y + np.sqrt(n0 / 2) * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
            res = cell_search(y, car, k0, l_max, hf if int(l_max) == 4 else None, decode=False)
            t_true = off + int(car.symbol_starts(1)[first]) + cp      # useful part of the PSS symbol
            ok_id = res.n_id_cell == nid
            ok_t = abs(res.timing - t_true) <= cp // 2
            ok_i = ok_id and res.i_bar == i_ssb_bar(issb, l_max, hf)
            out["cell_id"][si] += ok_id
            out["timing"][si] += ok_t
            out["ssb_index"][si] += ok_i
            out["cfo"][si] += (res.cfo_hz - eps) ** 2
            llrs.append(res.pbch_llr)
            meta.append((ok_id and ok_t and ok_i, res.n_id_cell, mib, sfn))
        if decode:
            L = np.stack(llrs)
            ok_pbch = np.zeros(len(meta), bool)
            for nid_d in sorted({m[1] for m in meta}):
                sel = [i for i, m in enumerate(meta) if m[1] == nid_d]
                r = pbch_decode(L[sel], nid_d, l_max, list_size)
                for j, i in enumerate(sel):
                    ok_pbch[i] = bool(r.crc_ok[j]) and np.array_equal(r.mib_bits[j], meta[i][2]) and int(r.sfn[j]) == meta[i][3]
            out["pbch"][si] = np.sum(ok_pbch)
            out["success"][si] = np.sum(ok_pbch & np.array([m[0] for m in meta]))
        else:
            out["success"][si] = sum(m[0] for m in meta)
    t = float(trials)
    return CellSearchStats(snr_db=snr, cell_id=out["cell_id"] / t, timing=out["timing"] / t,
                           ssb_index=out["ssb_index"] / t, pbch=out["pbch"] / t, success=out["success"] / t,
                           cfo_error_hz=np.sqrt(out["cfo"] / t), trials=int(trials))
