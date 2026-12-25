"""Link-to-system abstraction: Link 2.0 module 5 (Link 2.0.0).

A system-level simulator cannot run an LDPC decoder for every transport block of every user,
so it asks a link abstraction instead: given the SINR of each resource element that carries a
transport block, how likely is the block to fail?  This module answers with the usual
effective-SINR approach, calibrated on Propagon Link's own receiver:

* :func:`esm` - effective SINR mappings: MIESM (bit-interleaved coded modulation mutual
  information of the NR constellation), EESM, capacity and linear averaging, each with the
  calibration factor beta;
* :class:`L2SModel` - the block error rate of a transport block of any size, modulation, code
  rate and allocation.  The rate matching and bit interleaving of TS 38.212 5.4.2 trace every
  coded bit of each LDPC code block to the resource element that carries it; each code block
  gets one effective SINR, a normal approximation of the finite-length code turns it into an
  error probability with two parameters per modulation and code rate (a decoder loss in dB and
  a slope factor) fitted to the simulated AWGN curves of ``data/link_awgn.json``, and the
  transport block fails when any code block fails.  HARQ retransmissions combine per bit:
  chase combining (the soft buffer adds the LLRs of the same symbol received again) counts as
  one reception at a little less than the sum of the SINRs; incremental redundancy, whose new
  bits are mostly parity bits that the decoder uses differently from the first ones, goes
  through a protograph EXIT analysis of the LDPC base graph with the information of every
  circular-buffer position, and the code block's effective SINR is the SINR at which its first
  transmission alone would leave the decoder the same margin;
* :func:`system_abstraction` - the same model behind Propagon System's ``LinkAbstraction``.

The parameters (``data/link_l2s.json``, made by ``tools/calibrate_l2s.py``) are fitted to
Propagon Link's receiver: max-log demapper, belief-propagation LDPC decoding with 20
iterations.  Beta comes from frequency-selective fading drops of TR 38.901 TDL channels decoded
with that receiver.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from .adaptation import _MI_GRID, _axis, _mi_curve, _mi_table, bicm_mi, bicm_mi_inverse
from .ldpc import _graph, _selection, ldpc_observable
from .sch import SCHLayout, sch_layout, transport_block_size

_DATA = Path(__file__).with_name("data")
ESM_METHODS = ("miesm", "eesm", "capacity", "linear")
REFERENCE_N_RE = 5616            # data REs per layer of the CSI reference resource (52 PRBs)


# --------------------------------------------------------------------------------------------
# effective SINR mappings
# --------------------------------------------------------------------------------------------
def _lin(sinr_db):
    return 10 ** (np.asarray(sinr_db, float) / 10)


def _esm_rows(g, method: str, qm: int, beta: float) -> np.ndarray:
    """Effective SINR (dB) of each row of linear SINRs ``g (..., n)``."""
    g = np.maximum(np.asarray(g, float), 1e-30)
    b = float(beta)
    if method == "miesm":
        lb = 10 * math.log10(b)
        mi = bicm_mi(10 * np.log10(g) - lb, qm).mean(axis=-1)
        return bicm_mi_inverse(mi, qm) + lb
    if method == "eesm":
        x = -g / b
        mx = x.max(axis=-1, keepdims=True)
        lse = np.log(np.mean(np.exp(x - mx), axis=-1)) + mx[..., 0]
        return 10 * np.log10(np.maximum(-b * lse, 1e-30))
    if method == "capacity":
        return 10 * np.log10(np.maximum(2 ** np.mean(np.log2(1 + g), axis=-1) - 1, 1e-30))
    if method == "linear":
        return 10 * np.log10(np.mean(g, axis=-1))
    raise ValueError(f"method must be one of {ESM_METHODS}")


def esm(sinr_db, method: str = "miesm", qm: int = 2, beta: float = 1.0) -> float:
    """Effective SINR (dB) of the SINRs ``sinr_db`` (dB, any shape): the SINR of the AWGN
    channel on which a code would perform as it does over these SINRs.

    * ``"miesm"``: ``beta * I^-1(mean I(sinr / beta))`` with ``I`` the BICM mutual information
      per bit of the NR constellation with ``qm`` bits (:func:`~propagon.link.bicm_mi`);
    * ``"eesm"``: ``-beta * ln(mean exp(-sinr / beta))``;
    * ``"capacity"``: ``2^(mean log2(1 + sinr)) - 1``;
    * ``"linear"``: the mean SINR (no penalty for frequency selectivity).
    """
    s = np.asarray(sinr_db, float).ravel()
    return float(_esm_rows(_lin(s)[None], method, int(qm), beta)[0])


# --------------------------------------------------------------------------------------------
# bit-level mutual information and Gaussian LLR combining
# --------------------------------------------------------------------------------------------
_SIGMA = np.linspace(0.0, 60.0, 12001)


@cache
def _j_table() -> np.ndarray:
    """J(sigma): mutual information of a consistent Gaussian LLR, N(sigma^2 / 2, sigma^2)."""
    t, w = np.polynomial.hermite.hermgauss(96)
    w = w / np.sqrt(np.pi)
    s = _SIGMA[:, None]
    L = s ** 2 / 2 + np.sqrt(2) * s * t[None]
    J = 1 - (np.logaddexp(0.0, -L) @ w) / math.log(2)
    return np.maximum.accumulate(np.clip(J, 0.0, 1.0))


@cache
def _j_inverse_table():
    J = _j_table()
    ok = np.concatenate([[True], np.diff(J) > 1e-13])
    return J[ok], _SIGMA[ok]


@cache
def _j_steps():
    J = _j_table()
    return J, np.diff(J), float(_SIGMA.size - 1) / float(_SIGMA[-1])


def _j(sigma):
    """J(sigma) by linear interpolation on the uniform grid of ``_SIGMA`` (sigma >= 0)."""
    J, dJ, inv_h = _j_steps()
    u = np.minimum(np.asarray(sigma, float), _SIGMA[-1]) * inv_h
    i = np.minimum(u.astype(np.int64), dJ.size - 1)
    return J[i] + (u - i) * dJ[i]


def _j_inv(mi):
    J, s = _j_inverse_table()
    return np.interp(mi, J, s)


@cache
def _level_table(qm: int) -> np.ndarray:
    """MI of each bit level of an axis on ``_MI_GRID`` (most significant first), non-decreasing."""
    return np.maximum.accumulate(_mi_curve(int(qm), _MI_GRID, per_bit=True), axis=1)


def _level_mi(x_db, level, qm: int) -> np.ndarray:
    """MI of coded bits on bit level ``level`` (of an axis) of symbols at SINR ``x_db``."""
    tab = _level_table(int(qm))
    x = np.asarray(x_db, float)
    lev = np.broadcast_to(np.asarray(level), x.shape)
    out = np.empty(x.shape)
    for j in range(tab.shape[0]):
        sel = lev == j
        if sel.any():
            out[sel] = np.interp(x[sel], _MI_GRID, tab[j])
    return out


@cache
def _level_table_maxlog(qm: int) -> np.ndarray:
    """:func:`_level_table` for the max-log LLRs the receiver computes: the mutual information
    ``1 - E log2(1 + exp(-L))`` its soft bits carry, by Gauss-Hermite quadrature.  Below the
    exact value for 16QAM and up at low SNR (by up to 9 % for 16QAM, 16 % for 1024QAM), equal
    to it for (pi/2-)BPSK and QPSK and at high SNR.  A max-log LLR is piecewise linear in the
    received value (the difference of the squared distances to the nearest point with the bit 1
    and with the bit 0), so it is interpolated exactly between its breakpoints."""
    lv, lab = _axis(int(qm))
    t, w = np.polynomial.hermite.hermgauss(64)
    w = w / math.sqrt(math.pi)
    g = 10 ** (_MI_GRID / 10)
    y = lv[None, :, None] + t[None, None, :] / np.sqrt(g)[:, None, None]              # (S, L, K)
    out = np.zeros((lab.shape[1], _MI_GRID.size))
    for j in range(lab.shape[1]):
        one = lab[:, j] == 1
        s1, s0 = np.sort(lv[one]), np.sort(lv[~one])
        bp = np.unique(np.concatenate([(s1[1:] + s1[:-1]) / 2, (s0[1:] + s0[:-1]) / 2, [-1e5, 1e5]]))
        f = np.min((bp[:, None] - s1) ** 2, axis=1) - np.min((bp[:, None] - s0) ** 2, axis=1)
        llr = g[:, None, None] * np.interp(y, bp, f)
        sgn = (1.0 - 2.0 * lab[:, j].astype(float))[None, :, None]
        out[j] = 1.0 - np.einsum("slk,k->s", np.logaddexp(0.0, -sgn * llr), w) / (math.log(2) * lv.size)
    return np.maximum.accumulate(np.clip(out, 0.0, 1.0), axis=1)


def _level_mi_maxlog(x_db, level, qm: int) -> np.ndarray:
    """:func:`_level_mi` with the receiver's max-log LLRs."""
    tab = _level_table_maxlog(int(qm))
    x = np.asarray(x_db, float)
    lev = np.broadcast_to(np.asarray(level), x.shape)
    out = np.empty(x.shape)
    for j in range(tab.shape[0]):
        sel = lev == j
        if sel.any():
            out[sel] = np.interp(x[sel], _MI_GRID, tab[j])
    return out


def _var(x_db, qm: int):
    return np.interp(x_db, _MI_GRID, _mi_table(int(qm))[1])


_QX = np.arange(-38.0, 38.0001, 0.001)


@cache
def _logq_table() -> np.ndarray:
    return np.log(0.5 * np.array([math.erfc(v / math.sqrt(2)) for v in _QX]))


def _qfunc(x) -> np.ndarray:
    """Gaussian tail Q(x) (log-linear interpolation of a 0.001 grid; exact to ~1e-7 relative)."""
    x = np.asarray(x, float)
    return np.exp(np.interp(x, _QX, _logq_table(), left=0.0, right=-np.inf))


# --------------------------------------------------------------------------------------------
# incremental redundancy: protograph EXIT analysis of the LDPC base graph
# --------------------------------------------------------------------------------------------
_PEXIT_ITER = 40        # flooding iterations, about as many as the decoder's 20 layered ones
_PEXIT_GROUPS = 8       # quantile groups of the channel information within a base-graph column
_PEXIT_TOL = 1e-5


@lru_cache(maxsize=64)
def _protograph(bg: int, Z: int):
    g = _graph(int(bg), int(Z))
    deg = np.bincount(g.edge_col, minlength=g.cols)
    return g.edge_row, g.edge_col, g.rows, g.cols, g.kb, deg


def _pexit_decodes(bg: int, Z: int, n_filler: int, ipos: np.ndarray) -> bool:
    """Protograph EXIT analysis (Liva and Chiani 2007) of one code block whose circular-buffer
    position ``k`` delivers a consistent Gaussian LLR with mutual information ``ipos[k]`` (0
    where nothing was received; filler bits are known): whether every systematic column of the
    base graph reaches full information within ``_PEXIT_ITER`` flooding iterations.  The ``Z``
    bits of a column enter as a mixture of ``_PEXIT_GROUPS`` quantile groups of their
    information."""
    er, ec, rows, cols, kb, deg = _protograph(bg, Z)
    full = np.zeros(cols * Z)
    full[2 * Z:2 * Z + ipos.size] = ipos
    full[kb * Z - n_filler:kb * Z] = 1.0
    mi = np.sort(np.minimum(full, 1 - 1e-9).reshape(cols, Z), axis=1)
    # a check row whose degree-one parity column got nothing never helps: leave it out
    dead = np.zeros(rows, bool)
    dead[er[((deg == 1) & (mi[:, -1] == 0))[ec]]] = True
    keep = ~dead[er]
    er, ec = er[keep], ec[keep]
    parts = np.array_split(np.arange(Z), _PEXIT_GROUPS)
    w = np.array([q.size for q in parts], float) / Z
    ch = np.stack([_j_inv(mi[:, q].mean(axis=1)) ** 2 for q in parts], axis=1)     # (cols, groups)
    ch_e = ch[ec]
    icv = np.zeros(er.size)
    prev = -1.0
    for it in range(_PEXIT_ITER):
        sc = _j_inv(icv) ** 2
        col = np.bincount(ec, sc, minlength=cols)
        ivc = _j(np.sqrt((col[ec] - sc)[:, None] + ch_e)) @ w
        t = _j_inv(1 - np.minimum(ivc, 1 - 1e-12)) ** 2
        row = np.bincount(er, t, minlength=rows)
        icv = 1 - _j(np.sqrt(np.maximum(row[er] - t, 0.0)))
        if it % 4 == 3:
            app = float((_j(np.sqrt(col[:kb, None] + ch[:kb])) @ w).min())
            if app > 1 - _PEXIT_TOL:
                return True
            if app - prev < 1e-7:           # stuck at a fixed point below full information
                return False
            prev = app
    return False


def _position_info(entries, shift_db: float, N: int) -> np.ndarray:
    """Mutual information of each circular-buffer position of one code block after combining
    its receptions ``entries`` = [(positions, bit levels, SINR dB, Qm)], every SINR shifted by
    ``shift_db``: max-log soft bits; positions received more than once add independent
    Gaussian LLRs."""
    pos = np.concatenate([e[0] for e in entries])
    mi = np.concatenate([_level_mi_maxlog(e[2] + shift_db, e[1], e[3]) for e in entries])
    cnt = np.bincount(pos, minlength=N)
    i1 = np.bincount(pos, mi, minlength=N)
    if cnt.max() <= 1:
        return i1
    s2 = np.bincount(pos, _j_inv(mi) ** 2, minlength=N)
    return np.where(cnt <= 1, i1, _j(np.sqrt(s2)))


_PEXIT_STEP = 0.01      # dB: the shift is found on this lattice, whatever the starting guess


def _pexit_shift(entries, lay, guess=None) -> float:
    """Smallest common SINR shift (dB) at which :func:`_pexit_decodes` decodes the code block,
    to ``_PEXIT_STEP`` (the midpoint of the lattice interval that brackets it, so the result
    does not depend on ``guess``, which only saves work); +inf if not even 40 dB is enough."""
    h = _PEXIT_STEP
    top = round(40 / h)

    def ok(k):
        return _pexit_decodes(lay.bg, lay.Z, lay.n_filler, _position_info(entries, k * h, lay.N))

    if guess is None or not np.isfinite(guess):
        lo, hi = -top, top
        if not ok(hi):
            return math.inf
        if ok(lo):
            return lo * h
    else:
        k0 = min(max(round(guess / h), -top), top)
        lo, hi, step = k0 - 3, k0 + 2, 8
        while not ok(hi):
            if hi >= top:
                return math.inf
            lo, hi, step = hi, min(hi + step, top), 2 * step
        while ok(lo):
            if lo <= -top:
                return lo * h
            hi, lo, step = lo, max(lo - step, -top), 2 * step
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return 0.5 * (lo + hi) * h


@dataclass(frozen=True)
class _PexitLayout:
    bg: int
    Z: int
    n_filler: int
    N: int


@lru_cache(maxsize=512)
def _pexit_reference(bg: int, Z: int, n_filler: int, ncb: int, N: int, E: int, rv: int, qm: int) -> float:
    """SINR (dB) at which :func:`_pexit_decodes` decodes one transmission of ``E`` bits with
    redundancy version ``rv`` and modulation ``qm`` on an AWGN channel."""
    pos = _selection(int(E), int(rv), bg, Z, n_filler, ncb)[0]
    lay = _PexitLayout(bg, Z, n_filler, N)
    return _pexit_shift([(pos, _levels(int(E), int(qm)), np.zeros(int(E)), int(qm))], lay)


# --------------------------------------------------------------------------------------------
# code geometry: which resource element carries which bit of the circular buffer
# --------------------------------------------------------------------------------------------
def _frac(rate) -> Fraction:
    if isinstance(rate, Fraction):
        return rate
    r = Fraction(rate).limit_denominator(1 << 16)
    if r >= 1:
        raise ValueError("rate is the code rate (below 1), e.g. Fraction(658, 1024)")
    return r


@dataclass(frozen=True)
class _Group:
    """Code blocks of one transport block transmission with the same rate-matched length E."""

    rows: np.ndarray        # code block indices
    E: int
    pos: np.ndarray         # (E,) circular-buffer position of each rate-matched bit e_k
    sym: np.ndarray         # (E,) symbol of e_k within the code block's E / Qm symbols
    level: np.ndarray       # (E,) bit level of e_k within its axis (0 = most significant)
    sym0: np.ndarray        # (rows,) first codeword symbol of each code block
    repeated: bool          # some position carries more than one bit
    patterns: np.ndarray    # (P, levels) copies per bit level of the distinct received positions
    weights: np.ndarray     # (P,) how many positions share each pattern


@dataclass(frozen=True)
class _Geometry:
    layout: SCHLayout
    rv: int
    groups: tuple


def _levels(E: int, qm: int) -> np.ndarray:
    """Bit level within its axis (0 = most significant) of each rate-matched bit ``e_k`` of a
    code block: the bit interleaver of TS 38.212 5.4.2.2 puts ``e_k`` on bit ``k div (E/Qm)`` of
    symbol ``k mod (E/Qm)``, and bits ``2i`` and ``2i + 1`` of a symbol are level ``i`` of the I and
    Q axes (TS 38.211 5.1)."""
    k = np.arange(E)
    return (k // (E // qm)) // 2 if qm > 1 else np.zeros(E, int)


@lru_cache(maxsize=1024)
def _geometry(tbs: int, rate: Fraction, G: int, qm: int, layers: int, rv: int, tbs_lbrm) -> _Geometry:
    lay = sch_layout(tbs, rate, G, qm, layers, tbs_lbrm)
    starts = np.concatenate([[0], np.cumsum(lay.E)])
    n_lev = max(1, qm // 2)
    groups = []
    for E in sorted(set(lay.E)):
        rows = np.array([r for r in range(lay.C) if lay.E[r] == E])
        pos, nv = _selection(int(E), int(rv), lay.bg, lay.Z, lay.n_filler, lay.ncb)
        sym = np.arange(E) % (E // qm)
        level = _levels(int(E), qm)
        uniq, inv = np.unique(pos, return_inverse=True)
        cnt = np.zeros((uniq.size, n_lev), int)
        np.add.at(cnt, (inv, level), 1)
        pat, w = np.unique(cnt, axis=0, return_counts=True)
        groups.append(_Group(rows, int(E), pos, sym, level, starts[rows] // qm, bool(E > nv), pat, w))
    return _Geometry(lay, int(rv), tuple(groups))


@lru_cache(maxsize=1024)
def _observable(bg: int, Z: int, n_filler: int, ncb: int, N: int, Kp: int, received: tuple) -> bool:
    """Whether erasure decoding reaches every information bit of a code block whose circular
    buffer got the bits of ``received`` ((E, rv) pairs), as :func:`sch_decode` requires."""
    mask = np.zeros(N)
    for E, rv in received:
        mask[_selection(int(E), int(rv), bg, Z, n_filler, ncb)[0]] = 1.0
    return bool(np.all(ldpc_observable(mask, bg, Z, n_filler)[:Kp]))


# --------------------------------------------------------------------------------------------
# parameters
# --------------------------------------------------------------------------------------------
@cache
def l2s_data() -> dict:
    """The shipped calibration (``data/link_l2s.json``, made by ``tools/calibrate_l2s.py``)."""
    with open(_DATA / "link_l2s.json", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class L2SBlock:
    """One transport block in :class:`L2SModel`, after one or more transmissions.

    ``bler`` is the probability that decoding fails after combining every transmission so far;
    ``conditional_bler`` the probability that it fails given that the previous attempt failed
    (``bler`` divided by the previous ``bler``): draw against this one in a system simulation.
    ``cb_sinr_db`` and ``cb_bler`` give the effective SINR and error probability of each code
    block (after incremental redundancy: the SINR at which the first transmission alone would
    do as well), ``cb_bits`` the coded positions each one has received."""

    tbs: int
    qm: int
    rate: Fraction
    layers: int
    layout: SCHLayout
    rvs: tuple
    cb_sinr_db: np.ndarray
    cb_bits: np.ndarray
    cb_bler: np.ndarray
    bler: float
    conditional_bler: float
    transmissions: list = field(default_factory=list, repr=False)

    @property
    def n_tx(self) -> int:
        return len(self.rvs)

    @property
    def sinr_db(self) -> float:
        """Effective SINR of the transport block: the code block SINR that gives ``bler``
        when every code block has it (dB)."""
        return float(np.min(self.cb_sinr_db)) if self.cb_sinr_db.size else float("nan")


class L2SModel:
    """Block error rate of NR transport blocks from per-resource-element SINRs.

    ``esm``: the effective SINR mapping (:data:`ESM_METHODS`); ``beta``: ``"calibrated"`` (the
    value fitted on fading channels for each modulation and code rate, interpolated over the
    code rate, or per modulation when the rate is not known), ``"per_qm"`` (one value per
    modulation, what Propagon System's interface can use), or a number.  ``data``: another
    calibration than the shipped one (same layout as :func:`l2s_data`).

    For each (modulation Qm, code rate R) the code-block error probability at effective SINR
    ``s`` (dB) is the normal approximation of a code of ``n`` received coded bits and ``K'``
    information bits on the BICM bit channel, with the decoder loss ``delta`` (dB) and slope
    factor ``kappa`` fitted to the simulated AWGN curves::

        P_cb = Q((n I(s - delta) - K' + log2(n) / 2) / (kappa sqrt(n V(s - delta))))

    ``I`` and ``V`` are the mutual information and information-density variance per bit
    (:func:`~propagon.link.bicm_mi`).  Rates between the simulated ones interpolate ``delta``
    and ``kappa``; pi/2-BPSK uses the QPSK values at the same code rate (the same code on a bit
    channel 3 dB better).
    """

    def __init__(self, esm: str = "miesm", beta="calibrated", data: dict | None = None):
        if esm not in ESM_METHODS:
            raise ValueError(f"esm must be one of {ESM_METHODS}")
        if not (isinstance(beta, (int, float)) or beta in ("calibrated", "per_qm")):
            raise ValueError("beta must be 'calibrated', 'per_qm' or a number")
        self.esm = esm
        self._beta = beta
        self.data = l2s_data() if data is None else data
        self._awgn = {}
        for e in self.data["awgn"]:
            self._awgn.setdefault(int(e["qm"]), []).append((float(e["rate1024"]), float(e["delta_db"]),
                                                            float(e["kappa"])))
        for v in self._awgn.values():
            v.sort()
        self._betas = {}
        fad = self.data.get("fading") or {}
        for e in fad.get("entries", []):
            b = e.get("beta", {}).get(esm)
            if b is not None:
                self._betas.setdefault(int(e["qm"]), []).append((float(e["rate1024"]), float(b)))
        for v in self._betas.values():
            v.sort()
        self._beta_qm = {int(q): float(v[esm]) for q, v in fad.get("per_qm", {}).items() if esm in v}
        self._ir_guess = {}                 # last shift of each kind of IR combination (a starting point)
        ch = self.data.get("chase") or {}
        self._chase = {int(q): (float(g[0]), float(g[1]), np.asarray(ch["loss_db"][q], float))
                       for q, g in ch.get("grid_db", {}).items()}

    # -- parameters ---------------------------------------------------------------------------
    def decoder_params(self, qm: int, rate) -> tuple:
        """``(delta_db, kappa)`` of modulation ``qm`` at code rate ``rate``."""
        qm, r = int(qm), float(_frac(rate)) * 1024
        qm = 2 if qm == 1 else qm               # pi/2-BPSK: the QPSK code at the same rate
        rows = self._awgn.get(qm)
        if not rows:
            raise ValueError(f"no AWGN calibration for Qm = {qm}")
        x = [a for a, _, _ in rows]
        return float(np.interp(r, x, [d for _, d, _ in rows])), float(np.interp(r, x, [k for _, _, k in rows]))

    def beta(self, qm: int, rate=None) -> float:
        """The ESM calibration factor for modulation ``qm`` (and code rate ``rate``)."""
        if isinstance(self._beta, (int, float)):
            return float(self._beta)
        if self.esm in ("capacity", "linear"):
            return 1.0
        q = 2 if int(qm) == 1 else int(qm)
        rows = self._betas.get(q)
        if self._beta == "calibrated" and rate is not None and rows:
            r = float(_frac(rate)) * 1024
            return float(np.exp(np.interp(r, [a for a, _ in rows], [math.log(b) for _, b in rows])))
        if q in self._beta_qm:
            return self._beta_qm[q]
        return 1.0

    def effective_sinr(self, sinr_db, qm: int, rate=None) -> float:
        """Effective SINR (dB) of ``sinr_db`` with this model's mapping and beta."""
        return esm(sinr_db, self.esm, qm, self.beta(qm, rate))

    def chase_sinr(self, a, b, qm: int) -> np.ndarray:
        """SINR (linear) of one reception that carries as much as two receptions of the same
        symbols at SINRs ``a`` and ``b`` (linear) after chase combining in the soft buffer, which
        adds their max-log LLRs: the sum of the SINRs (maximum ratio) less the loss tabulated
        in ``data["chase"]`` (none for QPSK and pi/2-BPSK, whose LLRs add exactly)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        tab = self._chase.get(int(qm))
        if tab is None:
            return a + b
        x0, step, loss = tab
        n = loss.shape[0] - 1
        u = np.clip((10 * np.log10(np.maximum(a, 1e-30)) - x0) / step, 0, n)
        v = np.clip((10 * np.log10(np.maximum(b, 1e-30)) - x0) / step, 0, n)
        i, j = np.minimum(u.astype(int), n - 1), np.minimum(v.astype(int), n - 1)
        fu, fv = u - i, v - j
        d = ((1 - fu) * (1 - fv) * loss[i, j] + fu * (1 - fv) * loss[i + 1, j]
             + (1 - fu) * fv * loss[i, j + 1] + fu * fv * loss[i + 1, j + 1])
        return (a + b) * 10 ** (-d / 10)

    # -- the code-block error probability -----------------------------------------------------------
    def _p_cb(self, s_db, n, Kp: int, qm: int, rate) -> np.ndarray:
        d, k = self.decoder_params(qm, rate)
        q = int(qm)
        x = np.asarray(s_db, float) - d
        n = np.maximum(np.asarray(n, float), 1.0)
        I = bicm_mi(x, q)
        V = np.maximum(_var(x, q), 1e-30)
        return _qfunc((n * I - Kp + 0.5 * np.log2(n)) / (k * np.sqrt(n * V)))

    def _layout_args(self, qm, rate, tbs, n_re, layers):
        R = _frac(rate)
        n_re = REFERENCE_N_RE if n_re is None else int(n_re)
        tbs = int(transport_block_size(int(qm), R, n_re=n_re, n_layers=int(layers)) if tbs is None else tbs)
        return R, n_re, tbs

    def _uniform_esm(self, s_db, grp: _Group, qm: int, beta: float, q0: int) -> np.ndarray:
        """Effective SINR (dB) of a code block of ``grp`` when every symbol has SINR ``s_db``."""
        s = np.atleast_1d(np.asarray(s_db, float))
        if not grp.repeated:
            return s
        cnt = grp.patterns.sum(axis=1)
        w = grp.weights / grp.weights.sum()
        if self.esm == "miesm":
            lb = 10 * math.log10(beta)
            n_lev = grp.patterns.shape[1]
            Il = np.stack([_level_mi(s - lb, np.full(s.shape, j), qm) for j in range(n_lev)])    # (L, S)
            sig2 = _j_inv(Il) ** 2
            single = cnt == 1
            Ip = np.where(single[:, None], grp.patterns @ Il, _j(np.sqrt(grp.patterns @ sig2)))   # (P, S)
            return bicm_mi_inverse(w @ Ip, q0) + lb
        g = cnt[:, None] * _lin(s)[None]                                                       # (P, S)
        return self._weighted_esm(g.T, w, beta, q0)

    def _weighted_esm(self, g, w, beta, q0):
        """Weighted SINR-domain ESM of rows ``g (S, P)`` with position weights ``w (P,)``."""
        g = np.maximum(g, 1e-30)
        if self.esm == "eesm":
            x = -g / beta
            mx = x.max(axis=-1, keepdims=True)
            lse = np.log(np.exp(x - mx) @ w) + mx[:, 0]
            return 10 * np.log10(np.maximum(-beta * lse, 1e-30))
        if self.esm == "capacity":
            return 10 * np.log10(np.maximum(2 ** (np.log2(1 + g) @ w) - 1, 1e-30))
        return 10 * np.log10(g @ w)

    def bler(self, sinr_db, qm: int, rate, tbs: int | None = None, n_re: int | None = None, layers: int = 1,
             rv: int = 0, tbs_lbrm=None) -> np.ndarray:
        """Transport block error probability when every resource element has SINR ``sinr_db``
        (dB; an AWGN channel, or the effective SINR of a faded one), for modulation ``qm`` and
        code rate ``rate`` on ``n_re`` REs per layer (default: the CSI reference resource,
        5616) and ``layers``; ``tbs`` defaults to the TBS of TS 38.214 5.1.3.2."""
        qm = int(qm)
        R, n_re, tbs = self._layout_args(qm, rate, tbs, n_re, layers)
        geo = _geometry(tbs, R, n_re * qm * int(layers), qm, int(layers), int(rv), tbs_lbrm)
        lay = geo.layout
        beta = self.beta(qm, R)
        s = np.atleast_1d(np.asarray(sinr_db, float))
        log_ok = np.zeros(s.shape)
        for grp in geo.groups:
            if not _observable(lay.bg, lay.Z, lay.n_filler, lay.ncb, lay.N, lay.Kp, ((grp.E, int(rv)),)):
                return np.ones(np.shape(sinr_db))
            n = grp.weights.sum()
            p = self._p_cb(self._uniform_esm(s, grp, qm, beta, qm), n, lay.Kp, qm, R)
            log_ok += grp.rows.size * np.log1p(-np.minimum(p, 1 - 1e-16))
        return (np.maximum(-np.expm1(log_ok), 0.0) + 0.0).reshape(np.shape(sinr_db))     # + 0.0: no -0.0

    def threshold(self, qm: int, rate, target: float = 0.1, tbs: int | None = None, n_re: int | None = None,
                  layers: int = 1) -> float:
        """SINR (dB) at which :meth:`bler` reaches ``target``."""
        R = _frac(rate)
        s0 = float(bicm_mi_inverse(min(float(R), 0.999), int(qm)))
        grid = s0 - 6 + np.arange(0.0, 22.0, 0.1)
        b = self.bler(grid, qm, R, tbs, n_re, layers)
        i = np.flatnonzero(b <= target)
        if not i.size:
            return float("inf")
        i = int(i[0])
        if i == 0:
            return float(grid[0])
        lo, hi = grid[i - 1], grid[i]
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if float(self.bler(mid, qm, R, tbs, n_re, layers)) > target:
                lo = mid
            else:
                hi = mid
        return float(0.5 * (lo + hi))

    # -- transmissions over non-uniform SINRs and HARQ ------------------------------------------------
    def transmit(self, sinr_db, qm: int, rate=None, tbs: int | None = None, layers: int = 1, rv: int = 0,
                 previous: L2SBlock | None = None, tbs_lbrm=None) -> L2SBlock:
        """One transmission of a transport block over the SINRs ``sinr_db`` (dB) of the
        resource elements that carry it, in the order the codeword's symbols fill them: shape
        ``(n_re,)`` for one layer or ``(n_re, layers)`` (symbol ``s`` goes to layer
        ``s mod layers`` of RE ``s div layers``, TS 38.211 7.3.1.3).  REs are numbered as the
        data REs of the allocation, frequency first (TS 38.211 7.3.1.6).

        ``rate`` and ``tbs`` describe the transport block (default TBS: TS 38.214 5.1.3.2 for
        this allocation).  Pass the result of the earlier transmissions of the same block as
        ``previous`` for HARQ: the new transmission may use another redundancy version ``rv``
        (incremental redundancy), the same one (chase combining), another allocation or
        another modulation; its code rate and TBS are the first transmission's.  With MIESM,
        incremental redundancy runs a protograph EXIT analysis for each code block (code blocks
        with identical receptions, as on AWGN, share one): a few hundredths of a second each.
        """
        g = np.asarray(sinr_db, float)
        if g.ndim == 2:
            layers = g.shape[1]
        elif g.ndim != 1:
            raise ValueError("sinr_db must have shape (n_re,) or (n_re, layers)")
        g = _lin(g.reshape(-1))
        qm = int(qm)
        if previous is not None:
            R, tbs = previous.rate, previous.tbs
            txs = list(previous.transmissions)
        else:
            if rate is None:
                raise ValueError("rate is needed for a first transmission")
            R = _frac(rate)
            tbs = int(transport_block_size(qm, R, n_re=g.size // int(layers), n_layers=int(layers))
                      if tbs is None else tbs)
            txs = []
        geo = _geometry(int(tbs), R, g.size * qm, qm, int(layers), int(rv), tbs_lbrm)
        txs.append((g, qm, geo))
        q0 = txs[0][1]
        lay0 = txs[0][2].layout
        beta = self.beta(q0, R)
        C, N = lay0.C, lay0.N
        # Chase combining: transmissions with the same redundancy version, modulation and
        # resource elements carry every bit on the same symbol; the soft buffer adds their LLRs,
        # worth one reception at chase_sinr (a little below the sum of the SINRs).  Other
        # transmissions put bits on other positions of the circular buffer (incremental
        # redundancy): with MIESM a protograph EXIT analysis of the code turns them into the
        # first transmission's effective SINR (_incremental); the other mappings, and bits
        # repeated within one transmission, combine per position as independent Gaussian LLRs.
        merged = {}
        for gt, qt, gt_geo in txs:
            key = (qt, gt_geo.rv, gt.size, gt_geo.layout.n_layers)
            merged[key] = (self.chase_sinr(merged[key][0], gt, qt), qt, gt_geo) if key in merged else (gt, qt, gt_geo)
        mtx = list(merged.values())
        s_eff = np.zeros(C)
        n_rx = np.zeros(C)
        n_ref = None
        if len(mtx) > 1 and self.esm == "miesm":
            s_eff, n_rx, n_ref = self._incremental(mtx, beta)
        elif len(mtx) == 1 and not any(grp.repeated for grp in mtx[0][2].groups):
            gm, qm_, geo_ = mtx[0]
            for grp in geo_.groups:
                per = grp.E // qm_
                idx = grp.sym0[:, None] + np.arange(per)[None]
                s_eff[grp.rows] = _esm_rows(gm[idx], self.esm, qm_, beta)
                n_rx[grp.rows] = grp.E
        else:
            s_eff, n_rx = self._combined(mtx, C, N, q0, beta)
        recv = []
        for r in range(C):
            recv.append(tuple(sorted({(int(t[2].layout.E[r]), t[2].rv) for t in mtx})))
        p = np.ones(C)
        for key in set(recv):
            rows = [r for r in range(C) if recv[r] == key]
            if _observable(lay0.bg, lay0.Z, lay0.n_filler, lay0.ncb, lay0.N, lay0.Kp, key):
                p[rows] = self._p_cb(s_eff[rows], (n_rx if n_ref is None else n_ref)[rows], lay0.Kp, q0, R)
        bler = max(float(-np.expm1(np.sum(np.log1p(-np.minimum(p, 1 - 1e-16))))), 0.0) + 0.0
        cond = bler if previous is None else (min(1.0, bler / previous.bler) if previous.bler > 0 else 0.0)
        return L2SBlock(int(tbs), qm, R, int(layers), lay0, (previous.rvs if previous else ()) + (int(rv),),
                        s_eff, n_rx, p, bler, cond, txs)

    def _incremental(self, txs, beta: float):
        """Incremental redundancy (or any combination of transmissions that put bits on
        different positions of the circular buffer), by protograph EXIT analysis of the base
        graph with the max-log information of every position.  A code block's effective SINR is
        the SINR at which its first transmission alone would leave the analysis the same margin
        (the common shift in dB of every reception that brings it to its decoding threshold):
        the error probability is then the first transmission's at that SINR.  Code blocks with
        the same receptions share one analysis."""
        lb = 10 * math.log10(beta)
        _, q0, geo0 = txs[0]
        lay = geo0.layout
        C = lay.C
        s_eff = np.full(C, -np.inf)
        n_rx = np.zeros(C)
        n_ref = np.zeros(C)
        first = {int(r): grp for grp in geo0.groups for r in grp.rows}
        shape = (lay.bg, lay.Z, lay.n_filler, lay.ncb, tuple((geo.rv, int(qm), g.size) for g, qm, geo in txs))
        # starting guess: the last shift of this kind of combination, moved by the change of the
        # mean SINR (exact when every SINR moves together)
        level = float(np.mean([10 * np.log10(max(float(np.mean(g)), 1e-30)) for g, _, _ in txs]))
        anchor = self._ir_guess.get(shape)
        memo, guess = {}, None if anchor is None else anchor - level
        for r in range(C):
            entries = []
            for g, qm, geo in txs:
                for grp in geo.groups:
                    k = np.flatnonzero(grp.rows == r)
                    if k.size:
                        x = 10 * np.log10(np.maximum(g[grp.sym0[k[0]] + grp.sym], 1e-30)) - lb
                        entries.append((grp.pos, grp.level, x, int(qm)))
            key = tuple((id(e[0]), e[3], e[2].tobytes()) for e in entries)
            if key not in memo:
                pos = np.concatenate([e[0] for e in entries])
                memo[key] = [np.count_nonzero(np.bincount(pos, minlength=lay.N)), None]
            n_rx[r] = memo[key][0]
            g1 = first[r]
            n_ref[r] = g1.weights.sum()
            x_ref = _pexit_reference(lay.bg, lay.Z, lay.n_filler, lay.ncb, lay.N, g1.E, geo0.rv, int(q0))
            if memo[key][1] is None:
                memo[key][1] = _pexit_shift(entries, lay, guess)
            a = memo[key][1]
            guess = a if np.isfinite(a) else guess
            s_eff[r] = x_ref - a + lb
        if guess is not None:
            self._ir_guess[shape] = guess + level
        return s_eff, n_rx, n_ref

    def _combined(self, txs, C: int, N: int, q0: int, beta: float):
        """Effective SINR and received positions of each code block after combining the bits
        of every transmission per circular-buffer position."""
        flat, wt, lev_mi, sig2 = [], [], [], []
        for g, qm, geo in txs:
            for grp in geo.groups:
                sym = grp.sym0[:, None] + grp.sym[None]                       # (rows, E)
                fl = grp.rows[:, None] * N + grp.pos[None]
                flat.append(fl.ravel())
                gg = g[sym].ravel()
                wt.append(gg)
                if self.esm == "miesm":
                    lv = np.broadcast_to(grp.level[None], sym.shape).ravel()
                    mi = _level_mi(10 * np.log10(np.maximum(gg, 1e-30)) - 10 * math.log10(beta), lv, qm)
                    lev_mi.append(mi)
                    sig2.append(_j_inv(mi) ** 2)
        flat = np.concatenate(flat)
        cnt = np.bincount(flat, minlength=C * N).reshape(C, N)
        got = cnt > 0
        n_rx = got.sum(axis=1).astype(float)
        s_eff = np.full(C, -np.inf)
        if self.esm == "miesm":
            i1 = np.bincount(flat, np.concatenate(lev_mi), minlength=C * N).reshape(C, N)
            s2 = np.bincount(flat, np.concatenate(sig2), minlength=C * N).reshape(C, N)
            Ipos = np.where(cnt == 1, i1, _j(np.sqrt(s2)))
            mean = np.where(n_rx > 0, np.sum(np.where(got, Ipos, 0.0), axis=1) / np.maximum(n_rx, 1), 0.0)
            s_eff = bicm_mi_inverse(mean, q0) + 10 * math.log10(beta)
        else:
            acc = np.bincount(flat, np.concatenate(wt), minlength=C * N).reshape(C, N)
            for r in range(C):
                if n_rx[r]:
                    s_eff[r] = self._weighted_esm(acc[r][got[r]][None], np.full(int(n_rx[r]), 1 / n_rx[r]),
                                                  beta, q0)[0]
        return s_eff, n_rx


# --------------------------------------------------------------------------------------------
# Propagon System
# --------------------------------------------------------------------------------------------
def system_abstraction(table: int = 1, esm: str = "miesm", n_symb: int = 12, n_dmrs_prb: int = 12,
                       n_oh_prb: int = 0, model: L2SModel | None = None):
    """Propagon Link's model behind Propagon System's ``LinkAbstraction`` interface
    (``propagon.system.abstraction``), for MCS ``table`` 1, 2 or 3 of TS 38.214 5.1.3.1.

    ``effective_sinr(sinr, qm)`` (linear in and out) is the ``esm`` mapping with the beta
    calibrated for the modulation; ``bler(sinr_eff, mcs_index, tbs_bits, n_re)`` is
    :meth:`L2SModel.bler` for that MCS, TBS and number of REs (all layers); the AWGN
    thresholds per MCS for link adaptation come from :meth:`L2SModel.threshold`.
    Needs Propagon System (``propagon.system``)."""
    try:
        from propagon.system.abstraction import LinkAbstraction
    except ImportError as err:                                          # pragma: no cover
        raise ImportError("system_abstraction needs Propagon System (propagon.system)") from err
    mdl = L2SModel(esm, "per_qm") if model is None else model

    class PropagonLinkAbstraction(LinkAbstraction):
        """Propagon Link's calibrated link-to-system model (:class:`propagon.link.L2SModel`)."""

        def __init__(self):
            self.table = int(table)
            self.n_symb = int(n_symb)
            self.n_dmrs_prb = int(n_dmrs_prb)
            self.n_oh_prb = int(n_oh_prb)
            self.model = mdl

        def _rate(self, mcs_index):
            m = self.mcs[int(mcs_index)]
            return m.qm, Fraction(m.rate).limit_denominator(1 << 16)

        def effective_sinr(self, sinr, qm):
            s = 10 * np.log10(np.maximum(np.asarray(sinr, float), 1e-30))
            return 10 ** (self.model.effective_sinr(s, int(qm)) / 10)

        def bler(self, sinr_eff, mcs_index, tbs_bits, n_re):
            qm, R = self._rate(mcs_index)
            s = 10 * np.log10(np.maximum(np.asarray(sinr_eff, float), 1e-30))
            n_re = max(int(n_re), 1)
            return self.model.bler(s, qm, R, tbs=int(tbs_bits), n_re=n_re)

        def thresholds_db(self, n_prb, target_bler=0.1, layers=1):
            key = (int(n_prb), float(target_bler), int(layers))
            cache_ = self.__dict__.setdefault("_thr_cache", {})
            if key not in cache_:
                n_re = self.n_re(n_prb) * int(layers)
                out = []
                for m in self.mcs:
                    qm, R = self._rate(m.index)
                    tb = self.tbs(m.index, n_prb, layers)
                    out.append(self.model.threshold(qm, R, target_bler, tbs=tb, n_re=n_re) if tb else np.inf)
                cache_[key] = np.array(out)
            return cache_[key]

    return PropagonLinkAbstraction()
