"""Shared channel coding: MCS, TBS and the DL-SCH / UL-SCH chain.

* :func:`mcs` - modulation order and target code rate from the MCS index tables of
  TS 38.214 (Tables 5.1.3.1-1 to -4 for PDSCH and PUSCH without transform precoding,
  6.1.4.1-1 and -2 for PUSCH with transform precoding);
* :func:`transport_block_size` - TBS determination of TS 38.214 Clause 5.1.3.2 (exact
  arithmetic, Table 5.1.3.2-1);
* :func:`sch_layout` - TB CRC, LDPC base graph (TS 38.212 7.2.2 / 6.2.2), code block
  segmentation, rate-matched lengths E_r and limited-buffer N_cb (5.4.2.1);
* :func:`sch_encode` / :func:`sch_decode` - the whole chain: CRC24A/CRC16, segmentation with
  CRC24B, LDPC, rate matching per redundancy version, code block concatenation; and back,
  with HARQ soft combining over redundancy versions.
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .crc import crc_attach, crc_check
from .ldpc import (
    ldpc_decode,
    ldpc_encode,
    ldpc_observable,
    ldpc_rate_match,
    ldpc_rate_recover,
    ldpc_segmentation,
)
from .tables import coding_tables, mcs_tables

_TABLES = {"qam64": "1", "qam256": "2", "qam64lowse": "3", "qam1024": "4"}


def mcs(index: int, table: str = "qam64", transform_precoding: bool = False, q: int = 2):
    """``(Qm, R)`` of MCS ``index``; ``R`` is the target code rate (fraction, not x1024).

    ``table``: 'qam64', 'qam256', 'qam64LowSE' or 'qam1024' (TS 38.214 Tables 5.1.3.1-1 to -4,
    also used for PUSCH without transform precoding).  With ``transform_precoding`` the PUSCH
    Tables 6.1.4.1-1 ('qam64') or 6.1.4.1-2 ('qam64LowSE') apply, where ``q`` is 1 with
    pi/2-BPSK and 2 otherwise.
    """
    key = str(table).lower()
    if transform_precoding:
        tab = mcs_tables()["pusch_tp"][{"qam64": "1", "qam64lowse": "2"}[key]]
    else:
        tab = mcs_tables()["pdsch"][_TABLES[key]]
    row = tab[int(index)]
    qm, r = row[1], row[2]
    if r is None:
        raise ValueError(f"MCS {index} of table {table} is reserved (retransmissions only)")
    if qm == "q":
        qm = int(q)
        num = Fraction(str(r).split("/")[0]) / qm
    else:
        num = Fraction(str(r))
    return int(qm), num / 1024


def mcs_table(table: str = "qam64", transform_precoding: bool = False, q: int = 2):
    """All usable MCS of a table as ``[(index, Qm, R, spectral efficiency), ...]``."""
    out = []
    for i in range(32):
        try:
            qm, r = mcs(i, table, transform_precoding, q)
        except ValueError:
            continue
        out.append((i, qm, float(r), float(qm * r)))
    return out


def transport_block_size(Qm: int, R, n_prb: int | None = None, n_symb: int = 12, n_dmrs_prb: int = 12,
                         n_oh_prb: int = 0, n_layers: int = 1, n_re: int | None = None, scaling=1) -> int:
    """TBS of TS 38.214 Clause 5.1.3.2.

    ``N_RE = min(156, 12 n_symb - n_dmrs_prb - n_oh_prb) n_prb`` unless ``n_re`` is given;
    ``R`` is the code rate (a fraction such as ``Fraction(658, 1024)`` or a float).
    """
    if n_re is None:
        per_prb = 12 * int(n_symb) - int(n_dmrs_prb) - int(n_oh_prb)
        n_re = min(156, per_prb) * int(n_prb)
    R = Fraction(R).limit_denominator(1 << 20) if not isinstance(R, Fraction) else R
    n_info = Fraction(int(n_re)) * R * int(Qm) * int(n_layers) * Fraction(scaling)
    if n_info <= 0:
        return 0
    if n_info <= 3824:
        n = max(3, (int(n_info)).bit_length() - 1 - 6)
        n_info_q = max(24, (1 << n) * int(n_info / (1 << n)))
        return next(t for t in mcs_tables()["tbs"] if t >= n_info_q)
    n = (int(n_info - 24)).bit_length() - 1 - 5
    v = (n_info - 24) / (1 << n)
    n_info_q = max(3840, (1 << n) * int(v + Fraction(1, 2)))     # ties towards the next integer

    def ceil_div(a, b):
        return -(-a // b)

    if R <= Fraction(1, 4):
        C = ceil_div(n_info_q + 24, 3816)
        return 8 * C * ceil_div(n_info_q + 24, 8 * C) - 24
    if n_info_q > 8424:
        C = ceil_div(n_info_q + 24, 8424)
        return 8 * C * ceil_div(n_info_q + 24, 8 * C) - 24
    return 8 * ceil_div(n_info_q + 24, 8) - 24


def lbrm_prb(n_prb: int) -> int:
    """n_PRB,LBRM of TS 38.212 Table 5.4.2.1-1 for a carrier with ``n_prb`` PRBs."""
    for lo, hi, val in coding_tables()["lbrm_prb"]:
        if n_prb >= lo and (hi is None or n_prb <= hi):
            return val
    raise ValueError("n_prb must be positive")


def tbs_lbrm(n_prb: int, max_layers: int = 4, max_qm: int = 8) -> int:
    """TBS_LBRM of TS 38.212 Clause 5.4.2.1 (rate 948/1024 on 156 n_PRB,LBRM REs per layer)."""
    return transport_block_size(int(max_qm), Fraction(948, 1024), n_re=156 * lbrm_prb(n_prb),
                                n_layers=min(int(max_layers), 4))


def base_graph(A: int, R) -> int:
    """LDPC base graph of a transport block of ``A`` bits at code rate ``R`` (7.2.2 / 6.2.2)."""
    R = float(R)
    if A <= 292 or (A <= 3824 and R <= 0.67) or R <= 0.25:
        return 2
    return 1


@dataclass(frozen=True)
class SCHLayout:
    A: int              # transport block size
    crc: str            # TB CRC ('24A' or '16')
    bg: int
    C: int              # code blocks
    Kp: int             # K': bits of a code block before filler (with its CRC)
    K: int              # LDPC information length (22 Z or 10 Z)
    Z: int
    n_filler: int
    N: int              # LDPC codeword length (66 Z or 50 Z)
    ncb: int            # circular buffer length
    E: tuple            # rate-matched length of each code block
    Qm: int
    n_layers: int

    @property
    def G(self) -> int:
        return int(sum(self.E))


def sch_layout(A: int, R, G: int, Qm: int, n_layers: int = 1, tbs_lbrm=None) -> SCHLayout:
    """Everything the shared channel coding chain needs for one transport block."""
    A, G, Qm, nl = int(A), int(G), int(Qm), int(n_layers)
    crc = "24A" if A > 3824 else "16"
    bg = base_graph(A, R)
    seg = ldpc_segmentation(A + (24 if crc == "24A" else 16), bg)
    C = seg["C"]
    q = nl * Qm
    if G % q:
        raise ValueError("G must be a multiple of n_layers * Qm")
    j = np.arange(C)
    base = G // (q * C)
    E = np.where(j <= C - (G // q) % C - 1, q * base, q * -(-G // (q * C)))
    ncb = seg["N"]
    if tbs_lbrm is not None:
        ncb = min(seg["N"], int(Fraction(int(tbs_lbrm)) / (C * Fraction(2, 3))))
    return SCHLayout(A, crc, bg, C, seg["Kp"], seg["K"], seg["Z"], seg["n_filler"], seg["N"], ncb,
                     tuple(int(e) for e in E), Qm, nl)


def _cb_bits(tb, lay: SCHLayout):
    B = tb.shape[0]
    b = crc_attach(tb, lay.crc)
    if lay.C == 1:
        cb = b[:, None, :]
    else:
        cb = crc_attach(b.reshape(B, lay.C, lay.Kp - 24), "24B")
    return np.concatenate([cb, np.zeros((B, lay.C, lay.n_filler), np.int8)], axis=2)


def sch_encode(bits, R, G: int, Qm: int, n_layers: int = 1, rv: int = 0, tbs_lbrm=None) -> np.ndarray:
    """Transport block(s) ``a`` (..., A) -> ``G`` coded bits of redundancy version ``rv``."""
    tb = np.asarray(bits).astype(np.int8)
    lead, A = tb.shape[:-1], tb.shape[-1]
    tb = tb.reshape(-1, A)
    lay = sch_layout(A, R, G, Qm, n_layers, tbs_lbrm)
    c = _cb_bits(tb, lay)
    d = ldpc_encode(c, lay.bg, lay.Z)
    parts = [ldpc_rate_match(d[:, r], lay.E[r], rv, Qm, lay.bg, lay.Z, lay.n_filler, lay.ncb)
             for r in range(lay.C)]
    return np.concatenate(parts, axis=1).reshape(lead + (lay.G,))


@dataclass
class SCHResult:
    bits: np.ndarray        # (..., A) decoded transport blocks
    tb_ok: np.ndarray       # (...) transport block CRC passed
    cb_ok: np.ndarray       # (..., C) code block CRC (or parity checks when C = 1) passed
    iterations: np.ndarray  # (..., C) LDPC iterations
    buffer: np.ndarray      # (..., C, N) soft buffer for HARQ combining
    layout: SCHLayout


def sch_combine(llr, A: int, R, Qm: int, n_layers: int = 1, rv: int = 0, tbs_lbrm=None,
                buffer=None) -> np.ndarray:
    """Add the LLRs (..., G) of one transmission to the soft buffer (..., C, N) without decoding:
    the rate recovery of :func:`sch_decode`, for the repetitions of a transport block that the
    receiver combines before it decodes (PUSCH repetition, slot aggregation)."""
    y = np.asarray(llr, dtype=np.float64)
    lead, G = y.shape[:-1], y.shape[-1]
    y = y.reshape(-1, G)
    B = y.shape[0]
    lay = sch_layout(A, R, G, Qm, n_layers, tbs_lbrm)
    starts = np.concatenate([[0], np.cumsum(lay.E)])
    buf = None if buffer is None else np.asarray(buffer, dtype=np.float64).reshape(B, lay.C, lay.N)
    soft = np.stack([ldpc_rate_recover(y[:, starts[r]:starts[r + 1]], rv, Qm, lay.bg, lay.Z, lay.n_filler,
                                       lay.ncb, None if buf is None else buf[:, r]) for r in range(lay.C)],
                    axis=1)
    return soft.reshape(lead + (lay.C, lay.N))


def sch_decode(llr, A: int, R, Qm: int, n_layers: int = 1, rv: int = 0, tbs_lbrm=None, buffer=None,
               max_iter: int = 20, algorithm: str = "bp", **kw) -> SCHResult:
    """Decode LLRs (..., G) of one transport block transmission.

    Pass the ``buffer`` of an earlier :class:`SCHResult` of the same transport block (other or
    same ``rv``) to combine the transmissions (HARQ incremental redundancy / chase combining).
    Extra keywords go to :func:`ldpc_decode` (``schedule``, ``alpha``, ``beta``, ``early_stop``).
    """
    y = np.asarray(llr, dtype=np.float64)
    lead, G = y.shape[:-1], y.shape[-1]
    y = y.reshape(-1, G)
    B = y.shape[0]
    lay = sch_layout(A, R, G, Qm, n_layers, tbs_lbrm)
    starts = np.concatenate([[0], np.cumsum(lay.E)])
    buf = None if buffer is None else np.asarray(buffer, dtype=np.float64).reshape(B, lay.C, lay.N)
    soft = np.stack([ldpc_rate_recover(y[:, starts[r]:starts[r + 1]], rv, Qm, lay.bg, lay.Z, lay.n_filler,
                                       lay.ncb, None if buf is None else buf[:, r]) for r in range(lay.C)],
                    axis=1)
    res = ldpc_decode(soft, lay.bg, lay.Z, lay.n_filler, max_iter=max_iter, algorithm=algorithm, **kw)
    cb = res.bits[..., :lay.Kp]
    # A bit that no channel information reaches (e.g. rv 1 or 2 alone) is decided 0 as a guess,
    # and an all-zero guess would pass the zero-initialised CRC, so such blocks fail.  Which
    # bits those are comes from erasure decoding, not from a zero in the decoder's output:
    # saturated messages can cancel to an exact zero at high SNR.
    seen = np.all(ldpc_observable(soft, lay.bg, lay.Z, lay.n_filler, max_iter)[..., :lay.Kp], axis=-1)
    if lay.C == 1:
        b = cb[:, 0]
        cb_ok = res.converged & seen
    else:
        cb_ok = crc_check(cb, "24B") & seen
        b = cb[..., :-24].reshape(B, -1)
    tb_ok = crc_check(b, lay.crc) & np.all(seen, axis=-1)
    bits = b[:, :int(A)]
    return SCHResult(bits.reshape(lead + (int(A),)), tb_ok.reshape(lead), cb_ok.reshape(lead + (lay.C,)),
                     res.iterations.reshape(lead + (lay.C,)), soft.reshape(lead + (lay.C, lay.N)), lay)
