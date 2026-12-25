"""Link adaptation and HARQ: Link 2.0 module 3 (Link 1.3).

* CQI tables, sub-band differential CQI and the CSI reference resource of 3GPP TS 38.214
  V19.5.0 (5.2.2.1, 5.2.2.5); redundancy versions (Table 5.1.2.1-2), PDSCH processing time N1
  (Tables 5.3-1, 5.3-2), DCI 1_1 HARQ fields (TS 38.212 V19.4.0 7.3.1.2.2) and the K1 values
  of DCI 1_0 (TS 38.213 V19.5.0 9.2.3), extracted by ``tools/extract_adaptation_tables.py``.
* Mutual information of the NR constellations with bit-interleaved coded modulation (BICM),
  and the effective SINR of a set of SINRs by mutual-information mapping (MIESM).
* AWGN reference curves: the block error rate of every MCS and CQI entry on the CSI reference
  resource, simulated with this package (``awgn_bler``, ``calibrate_awgn``) and shipped as
  ``data/link_awgn.json`` by ``tools/calibrate_awgn.py``.
* CSI feedback (RI, PMI and wideband / sub-band CQI), MCS selection with an outer loop, HARQ
  with chase combining or incremental redundancy, and a closed-loop link over a moving channel
  (:func:`run_adaptive`).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np

_DATA = Path(__file__).with_name("data")
CQI_TABLES = ("table1", "table2", "table3", "table4")
MCS_FOR_CQI = {"table1": "qam64", "table2": "qam256", "table3": "qam64LowSE", "table4": "qam1024"}
SCHEME = {1: "pi/2-bpsk", 2: "qpsk", 4: "16qam", 6: "64qam", 8: "256qam", 10: "1024qam"}


# --------------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------------
@cache
def adaptation_tables() -> dict:
    """The extracted tables (``data/link_adaptation.json``)."""
    with open(_DATA / "link_adaptation.json", encoding="utf-8") as f:
        return json.load(f)


def cqi_table(table: str = "table1") -> list:
    """Rows ``(index, Qm, rate, efficiency)`` of a CQI table (TS 38.214 Tables 5.2.2.1-2 to -5;
    ``table`` is the cqi-Table value 'table1' .. 'table4'); index 0 ("out of range") has
    ``None`` entries.  ``rate`` is the code rate as a fraction (x1024 in the table)."""
    t = str(table).replace("-r17", "")
    rows = adaptation_tables()["cqi"][t]
    return [(i, q, None if r is None else Fraction(r, 1024), e) for i, q, r, e in rows]


def cqi_bler_target(table: str = "table1") -> float:
    """Transport block error probability a CQI of ``table`` guarantees (TS 38.214 5.2.2.1):
    0.1, or 0.00001 for 'table3'."""
    return adaptation_tables()["cqi_bler_target"][str(table).replace("-r17", "")]


def subband_cqi_code(offset: int) -> int:
    """2-bit sub-band differential CQI (TS 38.214 Table 5.2.2.1-1) for ``offset`` = sub-band
    CQI index - wideband CQI index: 0 -> 0, 1 -> 1, >= 2 -> 2, <= -1 -> 3."""
    o = int(offset)
    return 0 if o == 0 else 1 if o == 1 else 2 if o >= 2 else 3


def subband_cqi_offset(code: int) -> int:
    """Offset level the gNB reads from a 2-bit sub-band differential CQI (the bounded levels
    ">= 2" and "<= -1" read as 2 and -1)."""
    return (0, 1, 2, -1)[int(code)]


@dataclass(frozen=True)
class ReferenceResource:
    """The CSI reference resource of TS 38.214 5.2.2.5: the UE assumes the first
    ``control_symbols`` OFDM symbols carry control, 12 symbols carry PDSCH and DM-RS, and the
    DM-RS symbols carry no PDSCH; no CSI-RS or SSB REs, redundancy version 0, PRB bundling of
    2 PRBs.  ``dmrs_symbols`` = front-loaded symbols (maxLength) + additional positions."""

    n_prb: int
    dmrs_symbols: int = 3
    layers: int = 1
    control_symbols: int = 2
    symbols: int = 12

    @property
    def n_re(self) -> int:
        """PDSCH REs per layer: 12 subcarriers x (12 - DM-RS symbols) per PRB."""
        return 12 * (self.symbols - self.dmrs_symbols) * self.n_prb


def reference_resource(n_prb: int, max_length: int = 1, additional_position: int = 2,
                       layers: int = 1) -> ReferenceResource:
    """The CSI reference resource for a CQI over ``n_prb`` PRBs: dmrs-AdditionalPosition 'pos2'
    (the default when it is absent) gives 3 DM-RS symbols with single-symbol DM-RS."""
    ref = adaptation_tables()["csi_reference"]
    return ReferenceResource(int(n_prb), int(max_length) * (1 + int(additional_position)), int(layers),
                             ref["control_symbols"], ref["pdsch_dmrs_symbols"])


def effective_code_rate(tbs: int, G: int, rate=Fraction(1, 2)) -> float:
    """Information bits including the TB CRC and the code-block CRCs, over the coded bits
    (``rate``, the target code rate, picks the LDPC base graph and so the segmentation)."""
    from .sch import sch_layout
    lay = sch_layout(int(tbs), rate, int(G), 2)
    crc_tb = 24 if tbs > 3824 else 16
    crc_cb = 24 * lay.C if lay.C > 1 else 0
    return (tbs + crc_tb + crc_cb) / G


def cqi_tbs(cqi: int, table: str = "table1", ref: ReferenceResource | None = None, mcs_table: str | None = None) -> int:
    """Transport block size a CQI index stands for on the reference resource ``ref``.

    TS 38.214 5.2.2.1: the modulation of the CQI and the TBS whose effective code rate is the
    closest to the CQI's code rate (the smaller TBS on a tie), among the TBS the reference
    resource can carry.  With ``mcs_table`` the candidates are the TBS of that MCS table's
    entries with the same modulation (what can be signalled); by default any TBS the TBS
    determination of 5.1.3.2 gives for code rates near the CQI's.
    """
    from .sch import mcs_table as _mcs_rows
    from .sch import transport_block_size
    ref = reference_resource(52) if ref is None else ref
    _, qm, R, _ = cqi_table(table)[int(cqi)]
    if qm is None:
        return 0
    G = ref.n_re * qm * ref.layers
    if mcs_table is not None:
        rates = [Fraction(r).limit_denominator(2048) for _, q, r, _ in _mcs_rows(mcs_table) if q == qm]
    else:
        rates = [R * (1 + Fraction(k, 400)) for k in range(-40, 41)]
    cands = sorted({transport_block_size(qm, r, n_re=ref.n_re, n_layers=ref.layers) for r in rates} - {0})
    return min(cands, key=lambda t: (abs(effective_code_rate(t, G, R) - float(R)), t))


# --------------------------------------------------------------------------------------------
# BICM mutual information and MIESM
# --------------------------------------------------------------------------------------------
_MI_GRID = np.arange(-30.0, 50.0001, 0.1)


def _axis(qm: int):
    """Levels and labels of one real axis of the NR constellation with unit symbol energy (TS
    38.211 5.1): (pi/2-)BPSK puts its bit on one axis with all the energy, square QAM is
    sqrt(M)-PAM on each axis with half of it.  The noise on an axis has variance N0 / 2."""
    from .modulation import axis_levels
    if qm == 1:
        return np.array([1.0, -1.0]), np.array([[0], [1]], np.int8)
    return axis_levels(SCHEME[int(qm)])


def _mi_curve(qm: int, snr_db, order: int = 40, per_bit: bool = False):
    """MI per coded bit and the variance of the bit information density at Es/N0 ``snr_db``,
    by Gauss-Hermite quadrature over the noise of one axis (exact LLRs).  With ``per_bit`` the
    MI of each bit of an axis instead, ``(bits per axis, n)``, most significant bit first."""
    lv, lab = _axis(int(qm))
    t, w = np.polynomial.hermite.hermgauss(order)
    w = w / np.sqrt(np.pi)
    snr = 10 ** (np.atleast_1d(np.asarray(snr_db, float)) / 10)
    m = lab.shape[1]
    mi = np.zeros(snr.size)
    var = np.zeros(snr.size)
    bits = np.zeros((m, snr.size))
    for c0 in range(0, snr.size, 64):
        s = snr[c0:c0 + 64]
        sig = 1 / np.sqrt(2 * s)                                        # noise std per axis, Es = 1
        y = lv[None, :, None] + np.sqrt(2) * sig[:, None, None] * t[None, None, :]      # (S, L, K)
        d = -(y[..., None] - lv[None, None, None, :]) ** 2 / (2 * sig[:, None, None, None] ** 2)  # (S, L, K, L)
        mx = d.max(axis=-1, keepdims=True)
        tot = np.log(np.sum(np.exp(d - mx), axis=-1)) + mx[..., 0]
        acc_m = np.zeros(s.size)
        acc_v = np.zeros(s.size)
        for j in range(m):
            same = lab[:, j][None, :] == lab[:, j][:, None]                # (L tx, L candidate)
            dd = np.where(same[None, :, None, :], d, -np.inf)
            mx2 = dd.max(axis=-1, keepdims=True)
            num = np.log(np.sum(np.exp(dd - mx2), axis=-1)) + mx2[..., 0]
            info = 1 - (tot - num) / np.log(2)                              # (S, L, K) bit information density
            e1 = np.einsum("slk,k->s", info, w) / lv.size
            e2 = np.einsum("slk,k->s", info ** 2, w) / lv.size
            acc_m += e1
            acc_v += e2 - e1 ** 2
            bits[j, c0:c0 + 64] = e1
        mi[c0:c0 + 64] = acc_m / m
        var[c0:c0 + 64] = acc_v / m
    if per_bit:
        return np.clip(bits, 0.0, 1.0)
    return np.clip(mi, 0.0, 1.0), np.maximum(var, 0.0)


@cache
def _mi_table(qm: int, order: int = 40):
    """:func:`_mi_curve` on ``_MI_GRID``, made non-decreasing (for interpolation and inversion)."""
    mi, var = _mi_curve(qm, _MI_GRID, order)
    return np.maximum.accumulate(mi), var


def bicm_mi(snr_db, qm: int) -> np.ndarray:
    """Mutual information per coded bit (0 to 1) of the NR constellation with ``qm`` bits per
    symbol (1 = pi/2-BPSK, 2 = QPSK, ..., 10 = 1024QAM) at Es/N0 ``snr_db``, with Gray
    labelling as TS 38.211 5.1 maps it and exact bit LLRs (BICM)."""
    mi, _ = _mi_table(int(qm))
    return np.interp(np.asarray(snr_db, float), _MI_GRID, mi)


def bicm_mi_inverse(mi, qm: int) -> np.ndarray:
    """Es/N0 (dB) at which the BICM mutual information per bit equals ``mi``."""
    tab, _ = _mi_table(int(qm))
    ok = np.concatenate([[True], np.diff(tab) > 1e-12])
    return np.interp(np.clip(np.asarray(mi, float), tab[0], tab[ok][-1]), tab[ok], _MI_GRID[ok])


def effective_sinr(sinr_db, qm: int, beta: float = 1.0) -> float:
    """MIESM effective SINR (dB) of the per-resource-element SINRs ``sinr_db``: the AWGN SNR
    with the same mean mutual information per bit, ``beta * I^-1(mean I(sinr / beta))``."""
    s = np.asarray(sinr_db, float).ravel()
    b = 10 * math.log10(float(beta))
    return float(bicm_mi_inverse(np.mean(bicm_mi(s - b, qm)), qm) + b)


def post_mmse_sinr(H, W, n0: float) -> np.ndarray:
    """SINR of each layer after linear MMSE detection, ``1 / [(I + W^H H^H H W / n0)^-1]_ll - 1``,
    for channels ``H (..., n_rx, n_tx)`` and precoders ``W (..., n_tx, layers)`` (linear)."""
    G = np.asarray(H) @ np.asarray(W)
    v = G.shape[-1]
    A = np.eye(v) + np.conj(np.swapaxes(G, -1, -2)) @ G / float(n0)
    d = np.real(np.diagonal(np.linalg.inv(A), axis1=-2, axis2=-1))
    return np.maximum(1 / np.maximum(d, 1e-300) - 1, 1e-12)


# --------------------------------------------------------------------------------------------
# AWGN reference curves
# --------------------------------------------------------------------------------------------
def awgn_bler(qm: int, rate, snr_db, ref: ReferenceResource | None = None, tbs: int | None = None,
              n_tb: int = 200, target_errors: int | None = 100, batch: int = 32, rng=None,
              max_iter: int = 20, algorithm: str = "bp", demapper: str = "maxlog") -> dict:
    """Block error rate of one transport block per slot on the AWGN channel.

    The TB (``tbs``, default the TBS determination of TS 38.214 5.1.3.2 for ``rate``) is
    LDPC-coded with redundancy version 0 onto the ``ref.n_re`` REs of each layer of the
    reference resource (TS 38.212 7.2), modulated (TS 38.211 5.1), sent through AWGN at Es/N0
    ``snr_db``, demapped (``demapper``) and decoded (``algorithm``, ``max_iter``).  Every SNR
    sees the same blocks and the same noise draw, scaled.  An SNR stops after
    ``target_errors`` block errors.  Returns ``{"snr_db", "bler", "blocks", "tbs", "G", "C"}``.
    """
    from .modulation import demodulate, modulate, random_bits
    from .sch import sch_decode, sch_encode, sch_layout, transport_block_size
    ref = reference_resource(52) if ref is None else ref
    qm = int(qm)
    R = Fraction(rate).limit_denominator(1 << 16) if not isinstance(rate, Fraction) else rate
    G = ref.n_re * qm * ref.layers
    tbs = int(transport_block_size(qm, R, n_re=ref.n_re, n_layers=ref.layers) if tbs is None else tbs)
    lay = sch_layout(tbs, R, G, qm, ref.layers)
    sch = SCHEME[qm]
    snrs = np.atleast_1d(np.asarray(snr_db, float))
    rng = np.random.default_rng(rng)
    base = int(rng.integers(0, 1 << 62))
    errs = np.zeros(snrs.size, int)
    blocks = np.zeros(snrs.size, int)
    done = 0
    active = np.ones(snrs.size, bool)
    while done < int(n_tb) and active.any():
        m = min(int(batch), int(n_tb) - done)
        a = np.stack([random_bits(tbs, np.random.default_rng([base, done + j])) for j in range(m)])
        x = modulate(sch_encode(a, R, G, qm, ref.layers).reshape(-1), sch).reshape(m, -1)
        z = np.stack([np.random.default_rng([base, done + j, 1]).standard_normal((2, x.shape[1])) for j in range(m)])
        z = (z[:, 0] + 1j * z[:, 1]) / np.sqrt(2)
        for i in np.flatnonzero(active):
            n0 = 10 ** (-snrs[i] / 10)
            y = x + np.sqrt(n0) * z
            llr = demodulate(y.reshape(-1), sch, n0, method=demapper).reshape(m, -1)
            res = sch_decode(llr, tbs, R, qm, ref.layers, max_iter=max_iter, algorithm=algorithm)
            errs[i] += int(np.sum(~res.tb_ok))
            blocks[i] += m
        done += m
        if target_errors:
            active &= errs < int(target_errors)
    return {"snr_db": snrs.tolist(), "bler": (errs / np.maximum(blocks, 1)).tolist(), "errors": errs.tolist(),
            "blocks": blocks.tolist(), "tbs": tbs, "G": int(G), "C": int(lay.C)}


def crossing(snr_db, bler, target: float = 0.1) -> float:
    """SNR where a decreasing BLER curve crosses ``target`` (log-linear interpolation; NaN when
    it does not cross).  Points with BLER 0 count as 1e-4 of a block."""
    s = np.asarray(snr_db, float)
    b = np.maximum(np.asarray(bler, float), 1e-6)
    lb, lt = np.log10(b), math.log10(target)
    for i in range(s.size - 1):
        if lb[i] >= lt >= lb[i + 1] and lb[i] != lb[i + 1]:
            return float(s[i] + (lt - lb[i]) * (s[i + 1] - s[i]) / (lb[i + 1] - lb[i]))
    return float("nan")


def calibrate_awgn(qm: int, rate, ref: ReferenceResource | None = None, target: float = 0.1,
                   step_db: float = 0.1, points: int = 13, n_tb: int = 400, target_errors: int = 100,
                   rng=None, **kw) -> dict:
    """AWGN curve of one (modulation, code rate) around its ``target`` BLER, and the SNR there.

    A coarse pass (0.5 dB steps, at most 40 blocks per SNR) from the SNR where the BICM mutual
    information per bit equals the code rate finds the waterfall; then ``points`` SNRs
    ``step_db`` apart around it get up to ``n_tb`` blocks each (``target_errors`` errors end a
    point).  Returns the curve of :func:`awgn_bler` with ``threshold_db`` (the crossing).
    """
    R = Fraction(rate).limit_denominator(1 << 16) if not isinstance(rate, Fraction) else rate
    s0 = float(bicm_mi_inverse(float(R), qm))
    coarse = s0 - 0.5 + np.arange(0.0, 5.01, 0.5)
    c = awgn_bler(qm, R, coarse, ref, n_tb=40, target_errors=20, rng=rng, **kw)
    x = crossing(c["snr_db"], c["bler"], target)
    if not np.isfinite(x):
        x = coarse[-1] if c["bler"][-1] > target else coarse[0]
    grid = np.round(x / step_db) * step_db + step_db * (np.arange(points) - points // 2)
    thr = float("nan")
    for _ in range(4):
        f = awgn_bler(qm, R, grid, ref, n_tb=n_tb, target_errors=target_errors, rng=rng, **kw)
        thr = crossing(f["snr_db"], f["bler"], target)
        if np.isfinite(thr):
            break
        shift = (points // 2) * step_db
        grid = grid + (shift if f["bler"][-1] > target else -shift)
    f["threshold_db"] = thr
    f["qm"] = int(qm)
    f["rate1024"] = float(R * 1024)
    f["mi_db"] = s0
    return f


@cache
def awgn_reference() -> dict:
    """The shipped AWGN curves (``data/link_awgn.json``, made by ``tools/calibrate_awgn.py``)."""
    with open(_DATA / "link_awgn.json", encoding="utf-8") as f:
        return json.load(f)


def _frac(rate) -> Fraction:
    return rate if isinstance(rate, Fraction) else Fraction(rate).limit_denominator(1 << 16)


def bler_normal(qm: int, rate, snr_db, ref: ReferenceResource | None = None, tbs: int | None = None) -> np.ndarray:
    """Transport block error probability on AWGN by the normal approximation of BICM.

    Each of the C code blocks of K' information bits (with CRC) sends E = G / C coded bits
    over the BICM bit channel of mutual information I and information-density variance V per
    bit (:func:`bicm_mi`): ``P_cb = Q((E I - K' + log2(E) / 2) / sqrt(E V))`` and the TB fails
    when any block does, ``1 - (1 - P_cb)^C``.  It ignores the decoder's loss, so it sits about
    a decibel left of the simulated curves; its slope sets the offsets between error targets.
    """
    from .sch import sch_layout, transport_block_size
    ref = reference_resource(52) if ref is None else ref
    R = _frac(rate)
    qm = int(qm)
    G = ref.n_re * qm * ref.layers
    tbs = int(transport_block_size(qm, R, n_re=ref.n_re, n_layers=ref.layers) if tbs is None else tbs)
    lay = sch_layout(tbs, R, G, qm, ref.layers)
    E = G / lay.C
    s = np.asarray(snr_db, float)
    I, V = _mi_curve(qm, s.ravel())
    arg = ((E * I - lay.Kp + 0.5 * math.log2(E)) / np.sqrt(E * np.maximum(V, 1e-30))).reshape(s.shape)
    pcb = 0.5 * np.vectorize(math.erfc, otypes=[float])(arg / math.sqrt(2))
    return 1 - (1 - pcb) ** lay.C


def normal_threshold(qm: int, rate, target: float = 0.1, ref: ReferenceResource | None = None) -> float:
    """SNR (dB) where :func:`bler_normal` crosses ``target`` (0.1 dB grid, then 0.005 dB)."""
    s0 = float(bicm_mi_inverse(float(_frac(rate)), qm))
    grid = s0 - 3 + np.arange(0, 9.001, 0.1)
    x = crossing(grid, np.maximum(bler_normal(qm, rate, grid, ref), 1e-300), target)
    fine = x - 0.1 + np.arange(0, 0.2001, 0.005)
    return crossing(fine, np.maximum(bler_normal(qm, rate, fine, ref), 1e-300), target)


def awgn_threshold(qm: int, rate, target: float = 0.1) -> float:
    """Es/N0 (dB) at which modulation ``qm`` and code rate ``rate`` reach block error rate
    ``target`` on AWGN over the CSI reference resource (the shipped curves of
    :func:`awgn_reference`, which hold every MCS and CQI entry of TS 38.214).

    A rate between the simulated ones takes the gap to the BICM limit (``threshold - mi_db``)
    interpolated over the rate.  A target other than the curves' 0.1 adds the offset the
    normal approximation gives between the two targets (:func:`normal_threshold`)."""
    data = awgn_reference()
    R = _frac(rate)
    qm = int(qm)
    rows = sorted((e for e in data["entries"] if e["qm"] == qm), key=lambda e: e["rate1024"])
    if not rows:
        raise ValueError(f"no AWGN curves for Qm = {qm}")
    r1024 = float(R * 1024)
    hit = [e for e in rows if abs(e["rate1024"] - r1024) < 1e-6]
    if hit:
        thr = float(hit[0]["threshold_db"])
    else:
        gap = np.interp(r1024, [e["rate1024"] for e in rows], [e["threshold_db"] - e["mi_db"] for e in rows])
        thr = float(bicm_mi_inverse(float(R), qm) + gap)
    t0 = float(data["target"])
    if abs(float(target) - t0) > 1e-12:
        thr += normal_threshold(qm, R, float(target)) - normal_threshold(qm, R, t0)
    return thr


@cache
def cqi_thresholds(table: str = "table1", target: float | None = None) -> tuple:
    """AWGN SNR (dB) at which each CQI index of ``table`` reaches its block error target
    (:func:`cqi_bler_target`, or ``target``); index 0 is -inf."""
    target = cqi_bler_target(table) if target is None else float(target)
    return tuple(-math.inf if q is None else awgn_threshold(q, r, target) for _, q, r, _ in cqi_table(table))


@cache
def mcs_thresholds(mcs_table: str = "qam64", target: float = 0.1) -> dict:
    """``{MCS index: AWGN SNR (dB) at block error rate target}`` of the usable entries of a
    PDSCH MCS table (TS 38.214 Tables 5.1.3.1-1 to -4)."""
    from .sch import mcs as _mcs
    from .sch import mcs_table as _rows
    return {i: awgn_threshold(*_mcs(i, mcs_table), target) for i, _, _, _ in _rows(mcs_table)}


# --------------------------------------------------------------------------------------------
# CSI feedback: RI, PMI, CQI
# --------------------------------------------------------------------------------------------
def select_cqi(sinr_db, table: str = "table1", beta: float = 1.0, target: float | None = None) -> int:
    """Highest CQI index whose transport block the SINRs ``sinr_db`` (all REs and layers of
    the codeword) would carry at the table's error target: the MIESM effective SINR with the
    CQI's modulation must reach that CQI's AWGN threshold.  0 ("out of range") if none does."""
    thr = cqi_thresholds(table, target)
    rows = cqi_table(table)
    eff = {}
    for i in range(len(rows) - 1, 0, -1):
        q = rows[i][1]
        if q not in eff:
            eff[q] = effective_sinr(sinr_db, q, beta)
        if eff[q] >= thr[i]:
            return i
    return 0


@dataclass
class CSIFeedback:
    """One CSI report: rank (RI), precoder (PMI), wideband and sub-band CQI.

    ``sinr_db (n_prb, rank)`` are the post-MMSE SINRs the UE expects with the reported PMI,
    ``rates`` the spectral efficiency (CQI efficiency x layers) of every rank it tried,
    ``subband_codes`` the 2-bit differential sub-band CQI values (Table 5.2.2.1-1).
    """

    rank: int
    pmi: object
    cqi: int
    table: str
    sinr_db: np.ndarray
    effective_sinr_db: float
    rates: dict
    subbands: list = field(default_factory=list)
    subband_cqi: list = field(default_factory=list)
    subband_codes: list = field(default_factory=list)

    @property
    def efficiency(self) -> float:
        """Bits per resource element of the report: CQI efficiency x rank."""
        e = cqi_table(self.table)[self.cqi][3]
        return 0.0 if e is None else float(e) * self.rank

    def precoder(self) -> np.ndarray:
        """``(n_prb, P, rank)`` precoder of the PMI, in CSI-RS port order."""
        return self.pmi.per_prb()


def csi_feedback(H, n0: float, cfg=None, table: str = "table1", max_rank: int | None = None,
                 start: int = 0, subband_size: int | None = None, beta: float = 1.0,
                 rank_metric: str = "cqi", rank: int | None = None) -> CSIFeedback:
    """The CSI report of a UE that measures ``H (n_prb, n_rx, P)`` (one sample per PRB, ports
    in CSI-RS order) at noise ``n0``.

    For each rank up to ``max_rank`` (and the codebook's, ports', receive antennas' and one
    codeword's limit of 4) the UE picks the PMI of ``cfg`` (:func:`~propagon.link.csi_report`),
    computes the post-MMSE SINR of each layer and PRB with it and the highest CQI of ``table``
    those SINRs carry (:func:`select_cqi`).  The rank with the most bits per RE (CQI efficiency x
    rank; ``rank_metric="capacity"``: the PMI's summed rate) wins, the lower one on a tie.
    ``rank`` fixes the rank (a rank restriction).  ``subband_size`` (or ``cfg.subband_size``)
    adds a CQI per subband and its 2-bit offset to the wideband CQI (TS 38.214 5.2.2.1).
    """
    from .precoding import MAX_RANK, CSIConfig, csi_report, subbands
    H = np.asarray(H)
    n_prb, n_rx, P = H.shape
    if cfg is None:
        cfg = CSIConfig(codebook="identity" if P == 1 else "type1")
    if rank_metric not in ("cqi", "capacity"):
        raise ValueError("rank_metric must be 'cqi' or 'capacity'")
    top = min(MAX_RANK[cfg.codebook], P, n_rx, 4)
    if cfg.codebook == "etype2" and cfg.param_combination >= 7:
        top = min(top, 2)
    if max_rank is not None:
        top = min(top, int(max_rank))
    ranks = range(1, max(1, top) + 1)
    if rank is not None:
        if not 1 <= int(rank) <= min(MAX_RANK[cfg.codebook], P, n_rx, 4):
            raise ValueError(f"rank {rank} is not possible with {P} ports, {n_rx} receive antennas and "
                             f"codebook {cfg.codebook} (one codeword: at most 4)")
        ranks = [int(rank)]
    best, rates = None, {}
    for v in ranks:
        rep = csi_report(H, n0, v, cfg, start)
        s = 10 * np.log10(post_mmse_sinr(H, rep.per_prb(), n0))
        c = select_cqi(s, table, beta)
        e = cqi_table(table)[c][3]
        rates[v] = (0.0 if e is None else float(e) * v) if rank_metric == "cqi" else float(rep.rate)
        if best is None or rates[v] > rates[best[0]] + 1e-12:
            best = (v, rep, c, s)
    v, rep, c, s = best
    q = cqi_table(table)[c][1] or cqi_table(table)[1][1]
    fb = CSIFeedback(rank=v, pmi=rep, cqi=c, table=table, sinr_db=s,
                     effective_sinr_db=effective_sinr(s, q, beta), rates=rates)
    size = cfg.subband_size if subband_size is None else subband_size
    if size:
        for u in subbands(n_prb, size, start):
            ci = select_cqi(s[u], table, beta)
            fb.subbands.append(u)
            fb.subband_cqi.append(ci)
            fb.subband_codes.append(subband_cqi_code(ci - c))
    return fb


# --------------------------------------------------------------------------------------------
# MCS selection and outer loop
# --------------------------------------------------------------------------------------------
def cqi_snr(cqi: int, table: str = "table1", target: float | None = None) -> float:
    """The SNR (dB) the gNB reads from a CQI: the middle of the interval between its AWGN
    threshold and the next CQI's (CQI 15 and 0 extend the first and last steps by half)."""
    t = cqi_thresholds(table, target)
    c = int(cqi)
    if c <= 0:
        return t[1] - (t[2] - t[1]) / 2
    if c >= len(t) - 1:
        return t[-1] + (t[-1] - t[-2]) / 2
    return (t[c] + t[c + 1]) / 2


def select_mcs(cqi: int, table: str = "table1", mcs_table: str | None = None, offset_db: float = 0.0,
               target: float | None = None) -> int:
    """MCS for a new transport block from a reported CQI: the highest index of ``mcs_table``
    (default the table that goes with the CQI table: qam64, qam256, qam64LowSE, qam1024) whose
    AWGN threshold at the error target is at most :func:`cqi_snr` minus the outer-loop
    ``offset_db``; MCS 0 if none is."""
    mcs_table = MCS_FOR_CQI[str(table).replace("-r17", "")] if mcs_table is None else mcs_table
    target = cqi_bler_target(table) if target is None else float(target)
    snr = cqi_snr(cqi, table, target) - float(offset_db)
    ok = [i for i, t in mcs_thresholds(mcs_table, target).items() if t <= snr]
    return max(ok) if ok else 0


@dataclass
class OuterLoop:
    """Outer-loop link adaptation (OLLA): a back-off ``offset_db`` the gNB subtracts from the
    SNR it reads from the CQI.  A NACK of a first transmission raises it by ``step_db``, an
    ACK lowers it by ``step_db * target / (1 - target)``, so the first-transmission block
    error rate settles at ``target``.  ``enabled=False`` keeps the offset fixed."""

    target: float = 0.1
    step_db: float = 0.5
    offset_db: float = 0.0
    limits: tuple = (-10.0, 10.0)
    enabled: bool = True

    def update(self, ack: bool) -> float:
        if self.enabled:
            d = -self.step_db * self.target / (1 - self.target) if ack else self.step_db
            self.offset_db = float(min(max(self.offset_db + d, self.limits[0]), self.limits[1]))
        return self.offset_db


# --------------------------------------------------------------------------------------------
# HARQ
# --------------------------------------------------------------------------------------------
def rv_sequence(start: int = 0) -> tuple:
    """Redundancy versions of the transmission occasions n = 0, 1, 2, 3 when the first has
    ``start`` (TS 38.214 Table 5.1.2.1-2): 0 -> (0, 2, 3, 1)."""
    return tuple(adaptation_tables()["harq"]["rv_table"][str(int(start))])


def pdsch_processing_symbols(mu: int, capability: int = 1, dmrs_pos0: bool = False, l1_12: bool = False) -> float:
    """N1 (OFDM symbols) of TS 38.214 Table 5.3-1 (capability 1) or 5.3-2 (capability 2).
    ``dmrs_pos0``: dmrs-AdditionalPosition = pos0 for both mapping types (first column)."""
    h = adaptation_tables()["harq"]
    if int(capability) == 2:
        tab = h["n1_cap2"]
        if str(int(mu)) not in tab:
            raise ValueError("capability 2 is defined for mu = 0, 1, 2 only")
        return float(tab[str(int(mu))])
    col = h["n1_cap1"][str(int(mu))]
    n = col[0] if dmrs_pos0 else col[1]
    if n is None:
        n = h["n1_0"]["l1_12" if l1_12 else "else"]
    return float(n)


def min_k1(mu: int, capability: int = 1, dmrs_pos0: bool = False, pdsch_end: int = 13,
           pucch_symbol: int = 12, mapping: str = "A") -> int:
    """Smallest PDSCH-to-HARQ-ACK slot offset K1 the UE can meet (TS 38.214 5.3): the PUCCH
    starting at symbol ``pucch_symbol`` of slot n + K1 must begin at least
    T_proc,1 = (N1 + d1,1) symbols after the PDSCH's last symbol ``pdsch_end`` (0..13) in slot
    n (d1,1 = 7 - i for a mapping type A PDSCH ending on the i-th symbol, counted from 1,
    with i < 7; d2 = 0; no timing advance)."""
    n1 = pdsch_processing_symbols(mu, capability, dmrs_pos0)
    d11 = max(0, 7 - (int(pdsch_end) + 1)) if mapping == "A" and pdsch_end + 1 < 7 else 0
    rng_k1 = adaptation_tables()["rrc"]["dl_data_to_ul_ack"]
    for k in range(rng_k1["min"], rng_k1["max"] + 1):
        if 14 * k + int(pucch_symbol) - (int(pdsch_end) + 1) >= n1 + d11:
            return k
    raise ValueError("no K1 in dl-DataToUL-ACK meets the processing time")


@dataclass(frozen=True)
class HARQConfig:
    """Downlink HARQ of a closed loop.

    ``processes`` HARQ processes (the 4-bit field of DCI 1_1 addresses 16, 32 with the -Ext
    size), at most ``max_transmissions`` per transport block, ``combining`` ``"ir"``
    (incremental redundancy: rv 0, 2, 3, 1 of Table 5.1.2.1-2) or ``"chase"`` (rv 0 every
    time, soft bits added).  ``k1``: PDSCH-to-HARQ-ACK slots (None: :func:`min_k1` for the UE
    ``capability``, the PUCCH at ``pucch_symbol``).  ``gnb_delay``: slots the gNB needs from
    receiving a HARQ-ACK or CSI report to scheduling with it (a Propagon assumption; the
    specifications leave it to the implementation).
    """

    processes: int = 16
    max_transmissions: int = 4
    combining: str = "ir"
    k1: int | None = None
    gnb_delay: int = 2
    capability: int = 1
    pucch_symbol: int = 12

    def __post_init__(self):
        if self.combining not in ("ir", "chase"):
            raise ValueError("combining must be 'ir' or 'chase'")
        if not 1 <= self.processes <= 32:
            raise ValueError("processes must be 1..32 (TS 38.212 7.3.1.2.2: 4 bits, 5 with the -Ext size)")
        if self.max_transmissions < 1:
            raise ValueError("max_transmissions must be at least 1")
        r = adaptation_tables()["rrc"]["dl_data_to_ul_ack"]
        if self.k1 is not None and not r["min"] <= self.k1 <= r["max"]:
            raise ValueError(f"k1 must be {r['min']}..{r['max']} (dl-DataToUL-ACK, TS 38.331)")
        if self.gnb_delay < 0:
            raise ValueError("gnb_delay must be >= 0")

    def rv(self, n: int) -> int:
        """Redundancy version of transmission ``n`` (0 = first)."""
        return 0 if self.combining == "chase" else rv_sequence(0)[n % 4]

    def k1_slots(self, mu: int, dmrs_pos0: bool = False, pdsch_end: int = 13) -> int:
        return int(self.k1) if self.k1 is not None else min_k1(mu, self.capability, dmrs_pos0, pdsch_end,
                                                                self.pucch_symbol)


def sinr_mcs(sinr_db, mcs_table: str = "qam64", target: float = 0.1, beta: float = 1.0) -> int:
    """Highest MCS of ``mcs_table`` whose AWGN threshold at ``target`` the MIESM effective
    SINR of ``sinr_db`` (with that MCS's modulation) reaches; -1 if none does."""
    from .sch import mcs as _mcs
    eff, best = {}, -1
    for i, t in mcs_thresholds(mcs_table, target).items():
        q = _mcs(i, mcs_table)[0]
        if q not in eff:
            eff[q] = effective_sinr(sinr_db, q, beta)
        if eff[q] >= t:
            best = max(best, i)
    return best


# --------------------------------------------------------------------------------------------
# closed loop
# --------------------------------------------------------------------------------------------
def _prb_channel(ch, carrier, t: float, prbs) -> np.ndarray:
    """Channel ``(n_prb, n_rx, n_tx)`` at time ``t`` at the middle subcarrier of each PRB."""
    from .channel import _delays, _interp_positions
    f = carrier.subcarrier_frequencies()[12 * np.asarray(prbs) + 6]
    tau = _delays(ch)
    c = np.asarray(ch.coeff)
    p = float(_interp_positions(ch, np.array([t]))[0])
    i0 = int(np.floor(p))
    i1 = min(i0 + 1, c.shape[0] - 1)
    fr = p - i0

    def at(i):
        return np.einsum("fp,rup->fru", np.exp(-2j * np.pi * f[:, None] * tau[i][None, :]), c[i])
    return at(i0) if fr < 1e-12 or i1 == i0 else (1 - fr) * at(i0) + fr * at(i1)


@dataclass
class AdaptiveResult:
    """Closed-loop link with CSI feedback, link adaptation and HARQ (:func:`run_adaptive`).

    ``trace`` holds one entry per data slot: ``mcs`` (-1 idle), ``qm``, ``layers``, ``tbs``,
    ``new`` (first transmission), ``tx`` (transmission number, 0 idle), ``rv``, ``process``,
    ``ack``, ``cqi`` / ``ri`` / ``report_age`` of the CSI report in use, ``offset_db`` (outer
    loop), ``sinr_db`` (MIESM effective SINR of the transmission with its modulation, from
    the true channel), ``delivered`` (bits decoded in the slot) and, with ``genie``,
    ``genie_mcs`` / ``genie_tbs`` (the MCS and TBS perfect CSI of that slot would pick).
    ``reports`` lists the CSI reports (slot measured, slot usable, RI, CQI, PMI bits,
    effective SINR, sub-band CQI).
    """

    snr_db: float
    n_slots: int
    slot_ms: float
    n_prb: int
    throughput_mbps: float
    spectral_efficiency: float
    bler_first: float
    residual_bler: float
    retransmission_share: float
    idle_share: float
    mean_mcs: float
    mean_rank: float
    n_tb: int
    trace: dict
    reports: list
    settings: dict
    seconds: float
    genie_mbps: float | None = None

    def as_dict(self) -> dict:
        out = {k: getattr(self, k) for k in ("snr_db", "n_slots", "slot_ms", "n_prb", "throughput_mbps",
                                             "spectral_efficiency", "bler_first", "residual_bler",
                                             "retransmission_share", "idle_share", "mean_mcs", "mean_rank",
                                             "n_tb", "settings", "seconds", "genie_mbps")}
        out["trace"] = {k: np.asarray(v).tolist() for k, v in self.trace.items()}
        out["reports"] = self.reports
        return out


def run_adaptive(carrier, channel=None, snr_db: float = 10.0, n_slots: int = 200, pdsch=None, csi=None,
                 cqi_table: str = "table1", mcs_table: str | None = None, csi_period: int = 10,
                 csi_delay: int | None = None, harq: HARQConfig | None = None, olla=None,
                 estimator: str = "perfect", detector: str = "mmse", max_rank: int = 4,
                 rank_metric: str = "cqi", subband_size: int | None = None, fixed_mcs: int | None = None,
                 fixed_rank: int | None = None, genie: bool = False, normalize: bool = True,
                 beta: float = 1.0, max_iter: int = 20, algorithm: str = "bp", cell_id: int = 0,
                 delay_spread: float | None = None, rng=None) -> AdaptiveResult:
    """Simulate a closed downlink loop slot by slot: CSI reports, MCS and rank selection, HARQ.

    ``channel`` (coefficients ``(T, n_rx, n_tx, P)`` with snapshot ``times``; None: AWGN with
    one antenna each) runs on a clock that starts at the first CSI measurement and must cover
    ``csi_delay + n_slots`` slots.  It is normalised once over the whole run to mean gain 1
    per antenna pair, so ``snr_db`` is the mean Es/N0 per receive antenna with total transmit
    power 1.

    * CSI: every ``csi_period`` slots (a CSI-ReportPeriodicityAndOffset value of TS 38.331) the
      UE measures the channel at the first symbol of the slot (one sample per PRB; with
      ``csi.measurement_noise`` the noise of a one-shot estimate at the link SNR) and reports
      RI, PMI (``csi``, a :class:`~propagon.link.CSIConfig`) and CQI of ``cqi_table``
      (:func:`csi_feedback`; ``fixed_rank`` restricts the rank).  The gNB can use a report
      ``csi_delay`` slots after the measurement (default: n_CSI_ref = 4 x 2^mu slots of TS
      38.214 5.2.2.5 plus ``harq.gnb_delay``).  Data starts when the first report arrives.
    * Scheduling, one UE: a pending retransmission goes first (oldest first), with the MCS,
      TBS and layers of its first transmission and the next redundancy version, precoded
      with the latest PMI of that rank.  Otherwise a free HARQ process sends a new transport
      block with the latest RI and PMI and the MCS of :func:`select_mcs` for the latest CQI
      minus the outer-loop offset (``olla``: an :class:`OuterLoop`, None for one at the CQI
      table's error target, False for none), or ``fixed_mcs`` (no outer loop then).  With
      every process waiting for feedback the slot stays empty.
    * Each transmission goes through the full chain of :func:`~propagon.link.run_coded`
      (``pdsch`` allocation, default the CSI reference resource: symbols 2-13, three DM-RS
      symbols; DL-SCH, scrambling, layer mapping, precoding, channel, noise, ``estimator``,
      ``detector``, LDPC decoding with the process's soft buffer: ``harq.combining``).  The
      HARQ-ACK goes back ``k1`` slots later and the gNB acts on it ``gnb_delay`` slots after
      that (the outer loop learns from first transmissions only).

    Slot n draws its transport block, noise and CSI noise from its own random streams, so
    runs with the same ``rng`` and different settings see the same channel and noise.
    """
    from dataclasses import replace

    from . import channel as _ch
    from .detection import detect, layer_map
    from .dmrs import DMRSConfig, SharedChannel, slot_grid
    from .estimation import estimate_channel
    from .modulation import modulate, random_bits
    from .precoding import CSIConfig
    from .sch import mcs as _mcs
    from .sch import sch_decode, sch_encode
    from .sequences import descramble, scramble

    t0 = time.time()
    rng = np.random.default_rng(rng)
    base = int(rng.integers(0, 1 << 62))
    harq = HARQConfig() if harq is None else harq
    if olla is None or olla is True:
        olla = OuterLoop(target=cqi_bler_target(cqi_table))
    elif olla is False:
        olla = OuterLoop(enabled=False)
    if fixed_mcs is not None:
        olla = OuterLoop(enabled=False)
    if estimator not in ("perfect", "ls", "lmmse"):
        raise ValueError("estimator must be 'perfect', 'ls' or 'lmmse'")
    periods = adaptation_tables()["rrc"]["csi_report_periods_slots"]
    if int(csi_period) not in periods:
        raise ValueError(f"csi_period must be one of {periods} slots (CSI-ReportPeriodicityAndOffset)")
    mcs_table = MCS_FOR_CQI[str(cqi_table).replace("-r17", "")] if mcs_table is None else mcs_table
    target = cqi_bler_target(cqi_table)
    mu = int(carrier.mu)
    slot_s = 1e-3 / 2 ** mu
    if pdsch is None:
        pdsch = SharedChannel(start_symbol=2, n_symbols=12, dmrs=DMRSConfig(additional_position=2))
    if pdsch.link != "downlink":
        raise ValueError("run_adaptive simulates the downlink: pdsch.link must be 'downlink'")
    sym = carrier.symbols_per_slot
    n_symb = sym - pdsch.start_symbol if pdsch.n_symbols is None else pdsch.n_symbols
    pdsch_end = pdsch.start_symbol + n_symb - 1
    k1 = harq.k1_slots(mu, pdsch.dmrs.additional_position == 0, pdsch_end)
    rtt = k1 + harq.gnb_delay
    if csi_delay is None:
        csi_delay = adaptation_tables()["csi_reference"]["n_csi_ref_periodic_slots_mu0"] * 2 ** mu + harq.gnb_delay
    lead = int(csi_delay)
    n_slots = int(n_slots)
    total = lead + n_slots

    ch = None
    n_rx = n_tx = 1
    if channel is not None:
        ch = channel.copy()
        c = np.asarray(ch.coeff)
        n_rx, n_tx = c.shape[1], c.shape[2]
        if c.shape[0] > 1:
            tt = np.asarray(ch.times, float).ravel()
            if tt[-1] < (total - 0.5) * slot_s:
                raise ValueError(f"the channel ends at {tt[-1] * 1e3:.2f} ms but the run needs {total} slots "
                                 f"({total * slot_s * 1e3:.2f} ms: csi_delay {lead} + n_slots {n_slots}); "
                                 "use channel_times(carrier, n) for the snapshots")
        if normalize:
            g = math.sqrt(float(np.mean(np.sum(np.abs(c) ** 2, axis=-1))))
            ch.coeff = c / g
    if csi is None:
        csi = CSIConfig(codebook="identity" if n_tx == 1 else "type1")
    perm = np.arange(n_tx) if csi.port_order is None else np.asarray(csi.port_order)
    prg = csi.bundling()
    snr = float(snr_db)
    n0 = 10 ** (-snr / 10)

    grids = {}

    def grid(v):
        if v not in grids:
            grids[v] = slot_grid(carrier, replace(pdsch, ports=tuple(range(v))), cell_id=cell_id)
        return grids[v]

    rb = grid(1).rb
    n_prb = rb[1]
    prbs = rb[0] + np.arange(n_prb)
    t_sym = carrier.symbol_times(1, where="centre")
    start_crb = carrier.n_start + rb[0]

    def channel_prb(a, s=0):
        if ch is None:
            return np.ones((n_prb, 1, 1), complex)
        return _prb_channel(ch, carrier, a * slot_s + t_sym[s], prbs)

    def per_subcarrier(Wp):
        Wel = np.zeros((Wp.shape[0], n_tx, Wp.shape[2]), complex)
        Wel[:, perm] = Wp
        W = np.zeros((carrier.n_sc, n_tx, Wp.shape[2]), complex)
        W[12 * rb[0]:12 * (rb[0] + n_prb)] = np.repeat(Wel, 12, axis=0)
        return W, Wel

    nmax = int(harq.max_transmissions)
    procs = [{"state": "free", "tx": 0} for _ in range(int(harq.processes))]
    events, pending, reports = [], [], []
    report = None
    keys = ("mcs", "qm", "layers", "tbs", "new", "tx", "rv", "process", "ack", "cqi", "ri", "report_age",
            "offset_db", "sinr_db", "delivered") + (("genie_mcs", "genie_tbs") if genie else ())
    rows = []
    tbs_done = []                                   # (tbs, ok, transmissions)
    # Slots closer together than the HARQ round trip cannot react to each other's outcome, so a
    # chunk of rtt slots is scheduled and transmitted first and its blocks decoded together.
    chunk = max(1, int(rtt))
    for a0 in range(0, total, chunk):
        sent = []
        for a in range(a0, min(a0 + chunk, total)):
            if a % int(csi_period) == 0 and a + lead < total:
                Hm = channel_prb(a)[:, :, perm]
                if csi.measurement_noise:
                    w = np.random.default_rng([base, a, 2]).standard_normal((2,) + Hm.shape)
                    Hm = Hm + math.sqrt(n0 / 2) * (w[0] + 1j * w[1])
                fb = csi_feedback(Hm, n0, csi, cqi_table, max_rank, start_crb, subband_size, beta, rank_metric,
                                  rank=fixed_rank)
                pending.append((a + lead, a, fb))
                reports.append({"measured": a - lead, "usable": a, "ri": fb.rank, "cqi": fb.cqi,
                                "pmi_bits": int(fb.pmi.bits), "effective_sinr_db": round(fb.effective_sinr_db, 3),
                                "subband_cqi": list(fb.subband_cqi)})
            if a < lead:
                continue
            while pending and pending[0][0] <= a:
                report = pending.pop(0)
            events.sort(key=lambda e: e[0])
            while events and events[0][0] <= a:
                _, pid, ack, first = events.pop(0)
                p = procs[pid]
                if first:
                    olla.update(ack)
                if ack or p["tx"] >= nmax:
                    tbs_done.append((p["tbs"], ack, p["tx"]))
                    procs[pid] = {"state": "free", "tx": 0}
                else:
                    p["state"], p["ready"] = "retx", a
            retx = [i for i, p in enumerate(procs) if p["state"] == "retx"]
            free = [i for i, p in enumerate(procs) if p["state"] == "free"]
            fb = report[2]
            row = dict.fromkeys(keys, 0)
            row.update(mcs=-1, process=-1, rv=-1, ack=False, new=False, cqi=fb.cqi, ri=fb.rank,
                       report_age=a - report[1], offset_db=olla.offset_db, sinr_db=float("nan"))
            rows.append(row)
            if genie:
                gf = csi_feedback(channel_prb(a, sym // 2)[:, :, perm], n0, csi, cqi_table, max_rank, start_crb,
                                  None, beta, rank_metric, rank=fixed_rank)
                gm = sinr_mcs(gf.sinr_db, mcs_table, target, beta)
                row["genie_mcs"] = gm
                row["genie_tbs"] = 0 if gm < 0 else int(grid(gf.rank).tbs(*_mcs(gm, mcs_table)))
            if not (retx or free):
                continue
            if retx:
                pid = min(retx, key=lambda i: procs[i]["ready"])
                p = procs[pid]
                if fb.rank == p["layers"]:
                    p["W"] = per_subcarrier(fb.precoder())
            else:
                pid = free[0]
                v = fb.rank
                m = int(fixed_mcs) if fixed_mcs is not None else select_mcs(fb.cqi, cqi_table, mcs_table,
                                                                             olla.offset_db, target)
                qm, R = _mcs(m, mcs_table)
                sg = grid(v)
                tbs = int(sg.tbs(qm, R))
                p = procs[pid] = {"state": "wait", "tx": 0, "mcs": m, "qm": qm, "R": R, "layers": v, "tbs": tbs,
                                  "G": sg.n_data_re * qm * v, "W": per_subcarrier(fb.precoder()),
                                  "bits": random_bits(tbs, np.random.default_rng([base, a, 0])), "buffer": None}
            v, qm, R, tbs, G = p["layers"], p["qm"], p["R"], p["tbs"], p["G"]
            sg = grid(v)
            rv = harq.rv(p["tx"])
            W, _ = p["W"]
            sch_name = SCHEME[qm]
            c_init = sg.scrambling_cinit
            cw = sch_encode(p["bits"][None], R, G, qm, v, rv=rv)[0]
            tx = np.einsum("ktv,vks->tks", W, sg.map(layer_map(modulate(scramble(cw, c_init), sch_name), v)))
            H = (np.ones((sym, carrier.n_sc, 1, 1), complex) if ch is None
                 else _ch.frequency_channel(ch, carrier, 1, start_time=a * slot_s))
            rx = _ch.apply_channel_freq(tx, H)
            z = np.random.default_rng([base, a, 1]).standard_normal((2,) + rx.shape)
            y = rx + math.sqrt(n0 / 2) * (z[0] + 1j * z[1])
            Heff = np.einsum("skrt,ktv->skrv", H, W)
            if estimator == "perfect":
                Hr, n0r = Heff, n0
            else:
                est = estimate_channel(y, sg, method=estimator, delay_spread=delay_spread, prg=prg)
                Hr, n0r = est.H, est.n0 + float(np.sum(est.err_var))
            L = detect(sg.extract(y).T, sg.extract_channel(Hr), n0r, sch_name, detector)
            p["tx"] += 1
            p["state"] = "wait"
            Hs = Heff[sym // 2][12 * prbs + 6]                                  # (n_prb, n_rx, v)
            s_eff = effective_sinr(10 * np.log10(post_mmse_sinr(Hs, np.eye(v)[None], n0)), qm, beta)
            row.update(mcs=p["mcs"], qm=qm, layers=v, tbs=tbs, new=p["tx"] == 1, tx=p["tx"], rv=rv, process=pid,
                       sinr_db=s_eff)
            sent.append((a, pid, row, descramble(L.reshape(-1), c_init), rv))
        groups = {}
        for item in sent:                             # decode the chunk's blocks together
            p = procs[item[1]]
            groups.setdefault((p["tbs"], p["R"], p["qm"], p["layers"], item[4], p["buffer"] is None), []).append(item)
        for (tbs, R, qm, v, rv, fresh), items in groups.items():
            buf = None if fresh else np.stack([procs[it[1]]["buffer"] for it in items])
            res = sch_decode(np.stack([it[3] for it in items]), tbs, R, qm, v, rv=rv, buffer=buf,
                             max_iter=max_iter, algorithm=algorithm)
            for j, (a, pid, row, _, _) in enumerate(items):
                ack = bool(res.tb_ok[j])
                procs[pid]["buffer"] = res.buffer[j]
                row.update(ack=ack, delivered=tbs if ack else 0)
                events.append((a + rtt, pid, ack, procs[pid]["tx"] == 1))
    tr = {k: [r[k] for r in rows] for k in keys}
    tr = {k: np.asarray(v) for k, v in tr.items()}
    busy = tr["tx"] > 0
    first = tr["new"]
    n_first = int(first.sum())
    n_done = len(tbs_done)
    bw = 12 * n_prb * carrier.scs_khz * 1e3
    thr = float(tr["delivered"].sum()) / (n_slots * slot_s)
    genie_mbps = None
    if genie:
        genie_mbps = float(tr["genie_tbs"].sum()) * (1 - target) / (n_slots * slot_s) / 1e6
    return AdaptiveResult(
        snr_db=snr, n_slots=n_slots, slot_ms=slot_s * 1e3, n_prb=int(n_prb), throughput_mbps=thr / 1e6,
        spectral_efficiency=thr / bw,
        bler_first=float(np.sum(first & ~tr["ack"]) / max(n_first, 1)),
        residual_bler=float(sum(1 for t in tbs_done if not t[1]) / max(n_done, 1)),
        retransmission_share=float(np.sum(busy & ~first) / max(int(busy.sum()), 1)),
        idle_share=float(np.mean(~busy)), mean_mcs=float(tr["mcs"][first].mean()) if n_first else float("nan"),
        mean_rank=float(tr["layers"][first].mean()) if n_first else float("nan"), n_tb=n_first, trace=tr,
        reports=reports, seconds=time.time() - t0, genie_mbps=genie_mbps,
        settings={"cqi_table": cqi_table, "mcs_table": mcs_table, "csi_period": int(csi_period),
                  "csi_delay": lead, "k1": int(k1), "gnb_delay": int(harq.gnb_delay), "rtt": int(rtt),
                  "processes": int(harq.processes), "max_transmissions": nmax, "combining": harq.combining,
                  "olla": olla.enabled, "olla_step_db": olla.step_db, "olla_target": olla.target,
                  "codebook": csi.codebook, "estimator": estimator, "detector": detector,
                  "fixed_mcs": fixed_mcs, "fixed_rank": fixed_rank, "n_rx": int(n_rx), "n_tx": int(n_tx)})
