"""Link-to-system abstraction for Propagon System.

The system simulator asks the link level four things: which MCS a link can
use, how many bits it carries (TBS), the effective SINR of a transmission
over many resource elements, and the probability that the transport block
fails (BLER). :class:`LinkAbstraction` is that interface. Two
implementations come with Propagon System:

* :class:`MIESMAbstraction` (default): mutual-information effective SINR
  mapping with the exact BICM mutual information of the NR QAM
  constellations (TS 38.211 Clause 5.1 Gray mapping), and a BLER from the
  finite-blocklength normal approximation per LDPC code block plus a fixed
  implementation loss. It is a placeholder for decoder curves: it has the
  right dependence on modulation, code rate and block length, but its
  absolute thresholds are a model, not a simulated LDPC decoder.
* :class:`TableAbstraction`: BLER-versus-SINR curves per MCS given as
  tables, for example from Propagon Link's link-level simulations, with the
  same MIESM mapping.

MCS tables, transport block sizes, RBG sizes and CQI tables follow TS 38.214
V19.5.0 (tables extracted from the specification by
``tools/extract_38214_system_tables.py`` into ``data/nr_38214_tables.json``).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from statistics import NormalDist

import numpy as np

__all__ = ["MCS", "nr_tables", "mcs_table", "cqi_table", "rbg_size", "tbs", "code_blocks",
           "bicm_capacity", "LinkAbstraction", "MIESMAbstraction", "TableAbstraction"]


@lru_cache(maxsize=1)
def nr_tables() -> dict:
    """The TS 38.214 V19.5.0 tables (MCS, TBS, RBG size, CQI) as a dict."""
    with resources.files("propagon").joinpath("data/nr_38214_tables.json").open() as f:
        return json.load(f)


@dataclass(frozen=True)
class MCS:
    """One row of an MCS index table: index, modulation order Q_m, target
    code rate R (R x 1024 / 1024) and spectral efficiency (bit/symbol)."""
    index: int
    qm: int
    rate: float
    se: float

    @property
    def rate_x1024(self) -> float:
        return self.rate * 1024.0


@lru_cache(maxsize=8)
def mcs_table(table: int = 1) -> tuple:
    """MCS index table 1 (up to 64QAM), 2 (256QAM) or 3 (low spectral
    efficiency) of TS 38.214 Clause 5.1.3.1 (rows without 'reserved')."""
    rows = nr_tables()["mcs"][str(int(table))]["rows"]
    return tuple(MCS(int(i), int(q), r / 1024.0, s) for i, q, r, s in rows)


def cqi_table(table: int = 1) -> list:
    """4-bit CQI table 1, 2 or 3 (TS 38.214 Tables 5.2.2.1-2..4): rows of
    (CQI index, Q_m, R x 1024, efficiency); index 0 is 'out of range'."""
    return [tuple(r) for r in nr_tables()["cqi"][str(int(table))]["rows"]]


def rbg_size(bwp_prb: int, config: int = 1) -> int:
    """Nominal RBG size P for a bandwidth part of ``bwp_prb`` PRBs
    (TS 38.214 Table 5.1.2.2.1-1, configuration 1, 2 or 3)."""
    for row in nr_tables()["rbg_size"]["rows"]:
        if row[0] <= bwp_prb <= row[1]:
            return int(row[1 + int(config)])
    raise ValueError(f"bandwidth part of {bwp_prb} PRBs is outside 1-275")


def tbs(qm: int, rate: float, n_prb: int, n_symb: int = 12, n_dmrs_prb: int = 12,
        n_oh_prb: int = 0, layers: int = 1) -> int:
    """Transport block size (bits) per TS 38.214 Clause 5.1.3.2.

    ``rate``: target code rate R (not x 1024); ``n_symb``: PDSCH symbols in
    the slot; ``n_dmrs_prb``: DM-RS REs per PRB including CDM groups without
    data; ``n_oh_prb``: xOverhead (0, 6, 12 or 18)."""
    n_re1 = 12 * n_symb - n_dmrs_prb - n_oh_prb                    # N'_RE
    n_re = min(156, n_re1) * int(n_prb)                            # N_RE
    n_info = n_re * rate * qm * layers
    if n_info <= 0:
        return 0
    if n_info <= 3824:
        n = max(3, int(math.floor(math.log2(n_info))) - 6)
        n_info1 = max(24, (2 ** n) * int(math.floor(n_info / 2 ** n)))
        table = nr_tables()["tbs_table"]
        for t in table:
            if t >= n_info1:
                return int(t)
        return int(table[-1])
    n = int(math.floor(math.log2(n_info - 24))) - 5
    q = (n_info - 24) / 2 ** n
    n_info1 = max(3840, (2 ** n) * int(math.floor(q + 0.5)))       # ties towards the larger integer
    if rate <= 0.25:
        c = math.ceil((n_info1 + 24) / 3816)
        return int(8 * c * math.ceil((n_info1 + 24) / (8 * c)) - 24)
    if n_info1 > 8424:
        c = math.ceil((n_info1 + 24) / 8424)
        return int(8 * c * math.ceil((n_info1 + 24) / (8 * c)) - 24)
    return int(8 * math.ceil((n_info1 + 24) / 8) - 24)


def code_blocks(tbs_bits: int, rate: float) -> tuple:
    """Code-block segmentation of a transport block (TS 38.212 V19.4.0:
    CRC length Clause 7.2.1, LDPC base graph Clause 7.2.2, segmentation
    Clause 5.2.2): returns (number of code blocks C, information bits per
    code block including the CRCs)."""
    a = int(tbs_bits)
    b = a + (24 if a > 3824 else 16)                               # transport block CRC
    bg2 = a <= 292 or (a <= 3824 and rate <= 0.67) or rate <= 0.25
    k_cb = 3840 if bg2 else 8448
    if b <= k_cb:
        return 1, b
    c = math.ceil(b / (k_cb - 24))
    return c, (b + 24 * c) / c


# ---------------------------------------------------------------------------
# BICM mutual information of the NR square QAM constellations
# ---------------------------------------------------------------------------
_SNR_DB = np.arange(-25.0, 50.0001, 0.1)


def _pam_levels(m: int):
    """Per-axis PAM levels and bit labels of 2^(2m)-QAM with the nested Gray
    mapping of TS 38.211 Clause 5.1 (unit mean energy of the complex symbol)."""
    lab = ((np.arange(2 ** m)[:, None] >> np.arange(m - 1, -1, -1)) & 1).astype(int)
    s = 1 - 2 * lab
    if m == 1:
        lev = s[:, 0].astype(float)
    else:
        t = 2 - s[:, m - 1]
        for j in range(m - 2, 0, -1):
            t = 2 ** (m - j) - s[:, j] * t
        lev = (s[:, 0] * t).astype(float)
    norm = math.sqrt(2 * (4 ** m - 1) / 3)                         # complex symbol energy -> 1
    return lev / norm, lab


@lru_cache(maxsize=8)
def _bicm_curves(qm: int, nodes: int = 48):
    """(C, V) per coded bit on the SNR grid ``_SNR_DB``: BICM capacity (bit per
    coded bit) and dispersion (bit^2) of Q_m-QAM over AWGN, by Gauss-Hermite
    quadrature of the bit information density 1 - log2(1 + exp(-LLR))."""
    m = qm // 2
    lev, lab = _pam_levels(m)
    t, w = np.polynomial.hermite.hermgauss(nodes)
    w = w / math.sqrt(math.pi)
    snr = 10 ** (_SNR_DB / 10)
    sig = np.sqrt(1.0 / (2.0 * snr))                               # noise std per real dimension
    C = np.zeros(len(snr))
    V2 = np.zeros(len(snr))
    for i, x in enumerate(lev):
        y = x + math.sqrt(2.0) * sig[:, None] * t[None]            # (S, nodes)
        d = -(y[:, :, None] - lev[None, None]) ** 2 / (2 * sig[:, None, None] ** 2)   # (S, nodes, M)
        for j in range(m):
            b = lab[i, j]
            same = lab[:, j] == b
            num = np.logaddexp.reduce(d[:, :, same], axis=-1)
            den = np.logaddexp.reduce(d[:, :, ~same], axis=-1)
            llr = num - den                                        # log-ratio in favour of the sent bit
            dens = 1.0 - np.logaddexp(0.0, -llr) / math.log(2.0)   # information density (bit)
            C += dens @ w
            V2 += (dens ** 2) @ w
    n = len(lev) * m
    C, V2 = C / n, V2 / n
    V = np.maximum(V2 - C ** 2, 1e-12)
    C = np.maximum.accumulate(np.clip(C, 0.0, 1.0))                 # monotone for the inverse
    return C, V


def bicm_capacity(sinr, qm: int):
    """BICM mutual information per coded bit (0..1) of Q_m-QAM at linear SINR."""
    C, _ = _bicm_curves(int(qm))
    x = 10 * np.log10(np.maximum(np.asarray(sinr, float), 1e-30))
    return np.interp(x, _SNR_DB, C)


@lru_cache(maxsize=8)
def _bicm_inverse_grid(qm: int):
    C, _ = _bicm_curves(int(qm))
    keep = np.r_[True, np.diff(C) > 1e-13]
    return C[keep], _SNR_DB[keep]


def _bicm_inverse(c, qm: int):
    """SINR (dB) at which the BICM mutual information per coded bit is ``c``."""
    Ck, xk = _bicm_inverse_grid(int(qm))
    return np.interp(c, Ck, xk)


def _miesm(sinr, qm: int) -> float:
    """MIESM: the AWGN SINR (linear) with the mean BICM mutual information
    of the per-sample SINRs ``sinr`` (linear)."""
    C, _ = _bicm_curves(int(qm))
    x = 10.0 * np.log10(np.maximum(np.asarray(sinr, float), 1e-30))
    c = float(np.interp(x, _SNR_DB, C).mean())
    Ck, xk = _bicm_inverse_grid(int(qm))
    return 10.0 ** (float(np.interp(c, Ck, xk)) / 10.0)


def _qfunc(x):
    x = np.asarray(x, float)
    if x.ndim == 0:
        return 0.5 * math.erfc(float(x) / math.sqrt(2.0))
    return 0.5 * np.vectorize(math.erfc)(x / math.sqrt(2.0))


# ---------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------
class LinkAbstraction:
    """Interface between Propagon System and the link level.

    A subclass provides :meth:`effective_sinr` and :meth:`bler`; MCS choice
    and transport block sizes follow from them. Propagon Link can supply its
    own subclass (for example tabulated decoder curves from link-level
    simulations) and every scheduler and simulation in Propagon System uses
    it unchanged."""

    #: MCS index table of TS 38.214 Clause 5.1.3.1 (1, 2 or 3)
    table: int = 1
    #: PDSCH / PUSCH symbols per slot, DM-RS and overhead REs per PRB (for the TBS)
    n_symb: int = 12
    n_dmrs_prb: int = 12
    n_oh_prb: int = 0

    @property
    def mcs(self) -> tuple:
        return mcs_table(self.table)

    def n_re(self, n_prb: int) -> int:
        """Data resource elements in ``n_prb`` PRBs of one slot."""
        return min(156, 12 * self.n_symb - self.n_dmrs_prb - self.n_oh_prb) * int(n_prb)

    def tbs(self, mcs_index: int, n_prb: int, layers: int = 1) -> int:
        m = self.mcs[int(mcs_index)]
        return tbs(m.qm, m.rate, n_prb, self.n_symb, self.n_dmrs_prb, self.n_oh_prb, layers)

    # -- to be provided by an implementation --------------------------------
    def effective_sinr(self, sinr, qm: int) -> float:
        """One AWGN-equivalent SINR (linear) for the per-RE (or per-PRB)
        SINRs ``sinr`` (linear) of a transmission with modulation order Q_m."""
        raise NotImplementedError

    def bler(self, sinr_eff, mcs_index: int, tbs_bits: int, n_re: int):
        """Transport block error probability at the effective SINR(s)
        ``sinr_eff`` (linear) for MCS ``mcs_index``, ``tbs_bits`` and
        ``n_re`` data REs of all layers together (REs per layer times the
        number of layers, as the simulators pass it)."""
        raise NotImplementedError

    # -- generic link adaptation ----------------------------------------------
    def thresholds_db(self, n_prb: int, target_bler: float = 0.1, layers: int = 1) -> np.ndarray:
        """AWGN SINR (dB) at which each MCS of the table reaches
        ``target_bler`` over ``n_prb`` PRBs (cached). The generic version
        bisects :meth:`bler`; implementations may solve it directly."""
        key = (int(n_prb), float(target_bler), int(layers))
        cache = self.__dict__.setdefault("_thr_cache", {})
        if key not in cache:
            cache[key] = np.array([self._bisect_threshold(m.index, n_prb, target_bler, layers)
                                   for m in self.mcs])
        return cache[key]

    def _bisect_threshold(self, mcs_index, n_prb, target_bler, layers=1):
        tb = self.tbs(mcs_index, n_prb, layers)
        n_re = self.n_re(n_prb) * layers
        lo, hi = -25.0, 50.0
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            if float(self.bler(10 ** (mid / 10), mcs_index, tb, n_re)) > target_bler:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def tbs_list(self, n_prb: int, layers: int = 1) -> np.ndarray:
        """TBS of every MCS of the table for ``n_prb`` PRBs (cached)."""
        key = (int(n_prb), int(layers))
        cache = self.__dict__.setdefault("_tbs_cache", {})
        if key not in cache:
            cache[key] = np.array([self.tbs(m.index, n_prb, layers) for m in self.mcs])
        return cache[key]

    def select_mcs(self, sinr, n_prb: int, target_bler: float = 0.1, offset_db: float = 0.0,
                   layers: int = 1, max_bits: float | None = None):
        """Link adaptation: the highest MCS whose AWGN threshold for
        ``target_bler`` lies below the effective SINR of the per-sample SINRs
        ``sinr`` (linear, the CSI estimate) plus ``offset_db`` (the outer-loop
        correction), for ``n_prb`` PRBs. With ``max_bits`` the lowest MCS
        that meets the target and whose TBS covers ``max_bits`` is used when
        it is lower. Returns (MCS index, TBS in bits, effective SINR in dB
        for that MCS's modulation, including the offset); MCS 0 when none
        meets the target."""
        sinr = np.atleast_1d(np.asarray(sinr, float))
        thr = self.thresholds_db(n_prb, target_bler, layers)
        qms = np.array([m.qm for m in self.mcs])
        eff = {q: 10 * math.log10(max(self.effective_sinr(sinr, q), 1e-30)) + offset_db for q in np.unique(qms)}
        ok = np.array([eff[q] for q in qms]) >= thr
        tb = self.tbs_list(n_prb, layers)
        idx = int(np.flatnonzero(ok)[-1]) if ok.any() else 0
        if max_bits is not None and ok.any():
            cover = np.flatnonzero(ok & (tb >= max_bits))
            if cover.size:
                idx = min(idx, int(cover[0]))
        return self.mcs[idx].index, int(tb[idx]), float(eff[qms[idx]])

    def threshold_db(self, mcs_index: int, n_prb: int = 10, target_bler: float = 0.1) -> float:
        """AWGN SINR (dB) at which MCS ``mcs_index`` reaches ``target_bler``
        over ``n_prb`` PRBs."""
        return float(self.thresholds_db(n_prb, target_bler)[int(mcs_index)])


@dataclass
class MIESMAbstraction(LinkAbstraction):
    """Default placeholder abstraction: MIESM effective SINR with the BICM
    mutual information of the NR constellations, and a BLER from the
    finite-blocklength normal approximation (Polyanskiy, Poor and Verdu,
    IEEE Trans. IT 2010) per LDPC code block,

        BLER_cb = Q((n C - k + log2(n) / 2) / sqrt(n V)),
        BLER_TB = 1 - (1 - BLER_cb)^C,

    with n coded bits and k information bits per code block, C and V the
    BICM capacity and dispersion per coded bit at the effective SINR minus
    ``impl_loss_db`` (the gap of a practical decoder to the bound).
    ``table``: MCS table; ``n_symb``, ``n_dmrs_prb``, ``n_oh_prb``: slot
    format for the TBS."""
    table: int = 1
    impl_loss_db: float = 1.0
    n_symb: int = 12
    n_dmrs_prb: int = 12
    n_oh_prb: int = 0

    def effective_sinr(self, sinr, qm):
        return _miesm(sinr, qm)

    def bler(self, sinr_eff, mcs_index, tbs_bits, n_re):
        m = self.mcs[int(mcs_index)]
        x = 10 * np.log10(np.maximum(np.asarray(sinr_eff, float), 1e-30)) - self.impl_loss_db
        C, V = _bicm_curves(m.qm)
        c = np.interp(x, _SNR_DB, C)
        v = np.interp(x, _SNR_DB, V)
        n_cb, k = code_blocks(tbs_bits, m.rate)
        n = max(m.qm * n_re / n_cb, 1.0)
        p_cb = _qfunc((n * c - k + 0.5 * math.log2(n)) / np.sqrt(n * v))
        return 1.0 - (1.0 - p_cb) ** n_cb

    def thresholds_db(self, n_prb, target_bler=0.1, layers=1):
        """Solved directly: the SINR where n C - z sqrt(n V) = k - log2(n)/2
        with z = Q^-1 of the code-block error that gives ``target_bler``."""
        key = (int(n_prb), float(target_bler), int(layers))
        cache = self.__dict__.setdefault("_thr_cache", {})
        if key in cache:
            return cache[key]
        out = []
        n_re = self.n_re(n_prb) * layers
        for m in self.mcs:
            tb = self.tbs(m.index, n_prb, layers)
            n_cb, k = code_blocks(tb, m.rate)
            n = max(m.qm * n_re / n_cb, 1.0)
            p_cb = 1.0 - (1.0 - target_bler) ** (1.0 / n_cb)
            z = NormalDist().inv_cdf(1.0 - p_cb)
            C, V = _bicm_curves(m.qm)
            f = n * C - z * np.sqrt(n * V) - (k - 0.5 * math.log2(n))
            i = np.flatnonzero(f >= 0)
            if not i.size:
                out.append(np.inf)
                continue
            i = int(i[0])
            x = _SNR_DB[i] if i == 0 else np.interp(0.0, [f[i - 1], f[i]], [_SNR_DB[i - 1], _SNR_DB[i]])
            out.append(float(x) + self.impl_loss_db)
        cache[key] = np.array(out)
        return cache[key]


@dataclass
class TableAbstraction(LinkAbstraction):
    """BLER-versus-SINR tables per MCS (for example from Propagon Link).

    ``curves``: ``{mcs index: (sinr_db array, bler array)}`` for AWGN at a
    reference allocation; the effective SINR is the MIESM value; the BLER is
    interpolated in log domain (1 below the first point, the last value
    beyond the last point)."""
    curves: dict = None
    table: int = 1
    n_symb: int = 12
    n_dmrs_prb: int = 12
    n_oh_prb: int = 0

    def effective_sinr(self, sinr, qm):
        return _miesm(sinr, qm)

    def bler(self, sinr_eff, mcs_index, tbs_bits, n_re):
        x_db, b = self.curves[int(mcs_index)]
        x = 10 * np.log10(np.maximum(np.asarray(sinr_eff, float), 1e-30))
        lb = np.log10(np.clip(np.asarray(b, float), 1e-12, 1.0))
        return 10 ** np.interp(x, np.asarray(x_db, float), lb, left=0.0, right=lb[-1])

    def thresholds_db(self, n_prb, target_bler=0.1, layers=1):
        """Where each MCS curve crosses ``target_bler`` (the curves are for one
        reference allocation, so ``n_prb`` does not change them)."""
        out = []
        for m in self.mcs:
            x_db, b = self.curves[m.index]
            x_db, b = np.asarray(x_db, float), np.asarray(b, float)
            i = np.flatnonzero(b <= target_bler)
            if not i.size:
                out.append(np.inf)
            elif i[0] == 0:
                out.append(float(x_db[0]))
            else:
                j = int(i[0])
                lb = np.log10(np.clip(b[j - 1:j + 1], 1e-12, 1.0))
                out.append(float(np.interp(math.log10(target_bler), lb[::-1], x_db[j - 1:j + 1][::-1])))
        return np.array(out)

    @classmethod
    def from_abstraction(cls, other: LinkAbstraction, n_prb: int = 10, sinr_db=None):
        """Tabulate another abstraction's AWGN curves at an allocation of
        ``n_prb`` PRBs (useful to compare with or to stand in for link-level
        tables)."""
        sinr_db = np.arange(-15.0, 35.01, 0.25) if sinr_db is None else np.asarray(sinr_db, float)
        curves = {}
        for m in other.mcs:
            tb = other.tbs(m.index, n_prb)
            curves[m.index] = (sinr_db, np.asarray(other.bler(10 ** (sinr_db / 10), m.index, tb,
                                                               other.n_re(n_prb)), float))
        return cls(curves=curves, table=other.table, n_symb=other.n_symb, n_dmrs_prb=other.n_dmrs_prb,
                   n_oh_prb=other.n_oh_prb)
