"""MIMO precoding (Link 2.0 module 1, released as Link 1.1): the CSI codebooks of TS 38.214
5.2.2.2, PMI and rank selection, and precoders that need no codebook.

Codebooks (3GPP TS 38.214 V19.5.0):

* **Type I single panel** (5.2.2.2.1): 2 ports (Table 5.2.2.2.1-1) and 4 to 32 ports in the
  (N1, N2) layouts of Table 5.2.2.2.1-2, 1 to 8 layers (Tables 5.2.2.2.1-5 to -12),
  codebookMode 1 and 2.  :func:`type1_codebook` lists every precoder with its indices
  (i11, i12, i13, i2); :func:`select_type1` picks the wideband i1 and the i2 of each subband.
* **Type II** (5.2.2.2.3): L = 2, 3 or 4 orthogonal DFT beams per polarisation, wideband and
  (optionally) subband amplitudes, 4- or 8-PSK phases, 1 or 2 layers (:func:`type2_report`).
* **Enhanced Type II** (5.2.2.2.5): the same beams with a DFT basis across the N3 precoding
  units, paramCombination-r16 1 to 8, 1 to 4 layers (:func:`etype2_report`).

How the UE gets from a measured channel to Type II / enhanced Type II indices is not
specified; :func:`type2_report` and :func:`etype2_report` follow the usual approach (the L
strongest beams of one orthogonal group of the wideband covariance, the dominant eigenvectors
of each subband projected on them, then quantised as the clauses define), and the precoder
is then rebuilt from the quantised indices with the formulas of Tables 5.2.2.2.3-5 and
5.2.2.2.5-5, so what the gNB applies is exactly what the indices say.

Port order: CSI-RS port 3000 + n is index n; the first P/2 ports are one polarisation and
the last P/2 the other, and within a polarisation port n1 N2 + n2 sits at column n1 (of N1)
and row n2 (of N2).  :func:`port_order` maps these ports onto the elements of a
:class:`propagon.AntennaArray` (polarisation fastest, then rows, then columns).

Without a codebook: :func:`svd_precoder` (the dominant eigenvectors per precoding unit, the
unquantised reference) and, for several users, :func:`zf_precoder` and :func:`rzf_precoder`.
:func:`rate` scores a precoder by the mutual information of Gaussian inputs
(``log2 det(I + H W W^H H^H / n0)``) or by the sum of the per-layer post-MMSE capacities;
:func:`select_rank` tries every rank.
"""
from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .tables import _load

_CSI = None


def csi_tables() -> dict:
    """TS 38.214 V19.5.0 CSI tables (``tools/extract_38214_csi_tables.py``)."""
    global _CSI
    if _CSI is None:
        _CSI = _load("ts38214_csi.json")
    return _CSI


# ---------------------------------------------------------------------------------------------
# antenna layout and DFT beams
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Panel:
    """CSI-RS port layout: N1 x N2 dual-polarised ports, DFT oversampling O1 x O2."""

    n1: int
    n2: int
    o1: int
    o2: int

    @property
    def ports(self) -> int:
        return 2 * self.n1 * self.n2

    @property
    def half(self) -> int:
        return self.n1 * self.n2


def panel(n_ports: int, n1n2=None) -> Panel:
    """The panel of ``n_ports`` CSI-RS ports: Table 5.2.2.2.1-2 (first listed (N1, N2) unless
    ``n1n2`` picks another); 2 ports are the one-column layout of Table 5.2.2.2.1-1."""
    n_ports = int(n_ports)
    if n_ports == 2:
        return Panel(1, 1, 1, 1)
    rows = [r for r in csi_tables()["panel"] if r[0] == n_ports]
    if not rows:
        raise ValueError(f"TS 38.214 Table 5.2.2.2.1-2 has no layout for {n_ports} CSI-RS ports "
                         "(2, 4, 8, 12, 16, 24 or 32)")
    if n1n2 is not None:
        rows = [r for r in rows if tuple(r[1]) == tuple(n1n2)]
        if not rows:
            raise ValueError(f"(N1, N2) = {tuple(n1n2)} is not a layout of {n_ports} ports in Table 5.2.2.2.1-2")
    (n1, n2), (o1, o2) = rows[0][1], rows[0][2]
    return Panel(n1, n2, o1, o2)


def panels(n_ports: int) -> list[Panel]:
    """All layouts of Table 5.2.2.2.1-2 for ``n_ports`` ports."""
    return [Panel(r[1][0], r[1][1], r[2][0], r[2][1]) for r in csi_tables()["panel"] if r[0] == int(n_ports)]


def port_order(array) -> np.ndarray:
    """Element (port) of ``array`` that carries each CSI-RS port: ``ports[n]`` is the channel's
    transmit antenna of port 3000 + n.

    ``array`` is a dual-polarised (``"X"`` or ``"VH"``) :class:`propagon.AntennaArray` with
    ``cols`` = N1 columns and ``rows`` = N2 rows (one row when its columns are virtualised by
    an electrical tilt); its elements run polarisation fastest, then rows, then columns.
    """
    if array.n_pol != 2:
        raise ValueError("the TS 38.214 codebooks need a dual-polarised array ('X' or 'VH')")
    n1 = array.cols
    n2 = 1 if array.electrical_tilt is not None else array.rows
    out = [(c * n2 + r) * 2 + pol for pol in range(2) for c in range(n1) for r in range(n2)]
    return np.asarray(out)


def array_panel(array) -> Panel:
    """The Table 5.2.2.2.1-2 panel of a dual-polarised array (N1 = columns, N2 = rows)."""
    n2 = 1 if array.electrical_tilt is not None else array.rows
    return panel(2 * array.cols * n2, (array.cols, n2))


def dft_beams(p: Panel, l, m) -> np.ndarray:
    """v_{l,m} of 5.2.2.2.1 for arrays of indices: ``(..., N1 N2)``, entries of modulus 1."""
    l = np.asarray(l)[..., None, None]
    m = np.asarray(m)[..., None, None]
    a = np.arange(p.n1)[:, None]
    b = np.arange(p.n2)[None, :]
    ph = l * a / (p.o1 * p.n1) + (m * b / (p.o2 * p.n2) if p.n2 > 1 else 0 * b)
    out = np.exp(2j * np.pi * ph)
    return out.reshape(out.shape[:-2] + (p.n1 * p.n2,))


def half_beams(p: Panel, l, m) -> np.ndarray:
    """ṽ_{l,m} of 5.2.2.2.1 (N1 / 2 columns, phase step 4 pi l / (O1 N1)): ``(..., N1 N2 / 2)``."""
    l = np.asarray(l)[..., None, None]
    m = np.asarray(m)[..., None, None]
    a = np.arange(p.n1 // 2)[:, None]
    b = np.arange(p.n2)[None, :]
    ph = 2 * l * a / (p.o1 * p.n1) + (m * b / (p.o2 * p.n2) if p.n2 > 1 else 0 * b)
    out = np.exp(2j * np.pi * ph)
    return out.reshape(out.shape[:-2] + (p.n1 // 2 * p.n2,))


def _phi(n):
    return np.exp(1j * np.pi * n / 2)


# ---------------------------------------------------------------------------------------------
# Type I single panel
# ---------------------------------------------------------------------------------------------
def _k12_two(p: Panel):
    """(k1, k2) for i13 = 0..3, 2 layers: Table 5.2.2.2.1-3 (read from the rendered table)."""
    N1, N2, O1, O2 = p.n1, p.n2, p.o1, p.o2
    if N1 > N2 > 1:
        return [(0, 0), (O1, 0), (0, O2), (2 * O1, 0)]
    if N1 == N2:
        return [(0, 0), (O1, 0), (0, O2), (O1, O2)]
    if N1 == 2 and N2 == 1:
        return [(0, 0), (O1, 0)]
    if N1 > 2 and N2 == 1:
        return [(0, 0), (O1, 0), (2 * O1, 0), (3 * O1, 0)]
    raise ValueError(f"no 2-layer i13 mapping for (N1, N2) = ({N1}, {N2})")


def _k12_34(p: Panel):
    """(k1, k2) for i13, 3 and 4 layers with fewer than 16 ports: Table 5.2.2.2.1-4."""
    O1, O2 = p.o1, p.o2
    table = {(2, 1): [(O1, 0)],
             (4, 1): [(O1, 0), (2 * O1, 0), (3 * O1, 0)],
             (6, 1): [(O1, 0), (2 * O1, 0), (3 * O1, 0), (4 * O1, 0)],
             (2, 2): [(O1, 0), (0, O2), (O1, O2)],
             (3, 2): [(O1, 0), (0, O2), (O1, O2), (2 * O1, 0)]}
    return table[(p.n1, p.n2)]


def type1_ranges(p: Panel, layers: int, mode: int = 1):
    """Ranges of (i11, i12, i13, i2) of the Type I single-panel codebook (Tables 5.2.2.2.1-5
    to -12); i12 is 0 when N2 = 1 and i13 is 0 where the table has none."""
    N1, N2, O1, O2 = p.n1, p.n2, p.o1, p.o2
    P, v = p.ports, int(layers)
    if mode not in (1, 2):
        raise ValueError("codebookMode is 1 or 2")
    if P == 2:
        if v not in (1, 2):
            raise ValueError("2 ports carry 1 or 2 layers")
        return range(1), range(1), range(1), range(4 if v == 1 else 2)
    if not 1 <= v <= min(8, P):
        raise ValueError(f"{P} ports carry 1 to {min(8, P)} layers")
    full1, full2 = range(N1 * O1), range(N2 * O2)
    half1 = range(N1 * O1 // 2)
    half2 = range(N2 * O2 // 2) if N2 > 1 else range(1)
    if v == 1:
        return (full1, full2, range(1), range(4)) if mode == 1 else (half1, half2, range(1), range(16))
    if v == 2:
        i13 = range(len(_k12_two(p)))
        return (full1, full2, i13, range(2)) if mode == 1 else (half1, half2, i13, range(8))
    if v in (3, 4):
        if P < 16:
            return full1, full2, range(len(_k12_34(p))), range(2)
        return half1, full2, range(4), range(2)
    if v in (5, 6) and (N2 > 1 or N1 > 2):
        return full1, full2, range(1), range(2)
    if v in (7, 8):
        if N2 == 1 and N1 == 4:
            return half1, range(1), range(1), range(2)
        if N2 == 1 and N1 > 4:
            return full1, range(1), range(1), range(2)
        if N1 == 2 and N2 == 2:
            return full1, full2, range(1), range(2)
        if N1 > 2 and N2 == 2:
            return full1, range(N2 * O2 // 2), range(1), range(2)
        if N1 > 2 and N2 > 2:
            return full1, full2, range(1), range(2)
    raise ValueError(f"no {v}-layer Type I codebook for (N1, N2) = ({N1}, {N2})")


def type1_precoder(p: Panel, layers: int, i11: int = 0, i12: int = 0, i13: int = 0, i2: int = 0,
                   mode: int = 1) -> np.ndarray:
    """The Type I single-panel precoder ``W (P, layers)`` of indices (i11, i12, i13, i2).

    Tables 5.2.2.2.1-1 (2 ports) and 5.2.2.2.1-5 to -12; the columns have norm 1/sqrt(layers).
    """
    N2, O1, O2 = p.n2, p.o1, p.o2
    P, v = p.ports, int(layers)
    if P == 2:
        s = 1 / np.sqrt(2) if v == 1 else 0.5
        W = (np.array([[1], [1j ** i2]]) if v == 1 else
             np.array([[1, 1], [1, -1]]) if i2 == 0 else np.array([[1, 1], [1j, -1j]]))
        return W * s
    beam = lambda l, m: dft_beams(p, l, m)
    if v == 1:
        if mode == 1:
            l, m, n = i11, i12, i2
        elif N2 > 1:
            l, m, n = 2 * i11 + (i2 // 4) % 2, 2 * i12 + i2 // 8, i2 % 4
        else:
            l, m, n = 2 * i11 + i2 // 4, 0, i2 % 4
        b = beam(l, m)
        return np.concatenate([b, _phi(n) * b])[:, None] / np.sqrt(P)
    if v == 2:
        k1, k2 = _k12_two(p)[i13]
        if mode == 1:
            l, m, n = i11, i12, i2
        elif N2 > 1:
            s = i2 // 2
            l, m, n = 2 * i11 + s % 2, 2 * i12 + s // 2, i2 % 2
        else:
            l, m, n = 2 * i11 + i2 // 2, 0, i2 % 2
        a, b, f = beam(l, m), beam(l + k1, m + k2), _phi(n)
        return np.block([[a[:, None], b[:, None]], [f * a[:, None], -f * b[:, None]]]) / np.sqrt(2 * P)
    f = _phi(i2)
    if v in (3, 4):
        if P < 16:
            k1, k2 = _k12_34(p)[i13]
            a, b = beam(i11, i12)[:, None], beam(i11 + k1, i12 + k2)[:, None]
            top = [a, b, a] + ([b] if v == 4 else [])
            bot = [f * a, f * b, -f * a] + ([-f * b] if v == 4 else [])
            return np.block([top, bot]) / np.sqrt(v * P)
        t = half_beams(p, i11, i12)[:, None]
        th = np.exp(1j * np.pi * i13 / 4)
        if v == 3:
            rows = [[t, t, t], [th * t, -th * t, th * t], [f * t, f * t, -f * t],
                    [f * th * t, -f * th * t, -f * th * t]]
        else:
            rows = [[t, t, t, t], [th * t, -th * t, th * t, -th * t], [f * t, f * t, -f * t, -f * t],
                    [f * th * t, -f * th * t, -f * th * t, f * th * t]]
        return np.block(rows) / np.sqrt(v * P)
    if v in (5, 6):
        if N2 > 1:
            idx = [(i11, i12), (i11 + O1, i12), (i11 + O1, i12 + O2)]
        else:
            idx = [(i11, 0), (i11 + O1, 0), (i11 + 2 * O1, 0)]
        a, b, c = (beam(*x)[:, None] for x in idx)
        if v == 5:
            rows = [[a, a, b, b, c], [f * a, -f * a, b, -b, c]]
        else:
            rows = [[a, a, b, b, c, c], [f * a, -f * a, f * b, -f * b, c, -c]]
        return np.block(rows) / np.sqrt(v * P)
    if N2 == 1:
        idx = [(i11, 0), (i11 + O1, 0), (i11 + 2 * O1, 0), (i11 + 3 * O1, 0)]
    else:
        idx = [(i11, i12), (i11 + O1, i12), (i11, i12 + O2), (i11 + O1, i12 + O2)]
    a, b, c, d = (beam(*x)[:, None] for x in idx)
    if v == 7:
        rows = [[a, a, b, c, c, d, d], [f * a, -f * a, f * b, c, -c, d, -d]]
    else:
        rows = [[a, a, b, b, c, c, d, d], [f * a, -f * a, f * b, -f * b, c, -c, d, -d]]
    return np.block(rows) / np.sqrt(v * P)


@dataclass
class Codebook:
    """Every precoder of one codebook and rank: ``W (K, P, layers)`` with indices ``i1 (K, 3)``
    = (i11, i12, i13) and ``i2 (K,)``."""

    W: np.ndarray
    i1: np.ndarray
    i2: np.ndarray
    panel: Panel
    layers: int
    mode: int = 1

    @property
    def size(self) -> int:
        return self.W.shape[0]

    def bits(self) -> tuple[int, int]:
        """(wideband i1 bits, i2 bits per subband) counted from the index ranges."""
        r = type1_ranges(self.panel, self.layers, self.mode)
        nb = [math.ceil(math.log2(len(x))) for x in r]
        return nb[0] + nb[1] + nb[2], nb[3]


@lru_cache(maxsize=64)
def _type1_cached(p: Panel, layers: int, mode: int):
    r = type1_ranges(p, layers, mode)
    idx = list(itertools.product(*r))
    W = np.stack([type1_precoder(p, layers, *x, mode=mode) for x in idx])
    ii = np.asarray(idx, int)
    W.setflags(write=False)
    return W, ii


def type1_codebook(n_ports: int | Panel, layers: int, n1n2=None, mode: int = 1) -> Codebook:
    """All Type I single-panel precoders for ``layers`` layers (cached)."""
    p = n_ports if isinstance(n_ports, Panel) else panel(n_ports, n1n2)
    W, ii = _type1_cached(p, int(layers), int(mode))
    return Codebook(W=W, i1=ii[:, :3], i2=ii[:, 3], panel=p, layers=int(layers), mode=int(mode))


# ---------------------------------------------------------------------------------------------
# rates
# ---------------------------------------------------------------------------------------------
def rate(H, W, n0: float, metric: str = "capacity") -> np.ndarray:
    """Spectral efficiency (bit/s/Hz) of precoder ``W (..., P, v)`` on channel ``H (..., n_rx, P)``.

    ``"capacity"``: log2 det(I + (HW)^H HW / n0), the mutual information with Gaussian inputs.
    ``"mmse"``: sum over layers of log2(1 + SINR) after a linear MMSE receiver.  ``W`` carries
    the transmit power (total 1 for the codebooks), ``n0`` is the noise per receive antenna.
    """
    G = np.asarray(H) @ np.asarray(W)
    v = G.shape[-1]
    A = np.eye(v) + np.conj(np.swapaxes(G, -1, -2)) @ G / float(n0)
    if metric == "capacity":
        return np.linalg.slogdet(A)[1] / np.log(2)
    if metric == "mmse":
        d = np.real(np.diagonal(np.linalg.inv(A), axis1=-2, axis2=-1))
        return np.sum(-np.log2(np.clip(d, 1e-300, None)), axis=-1)
    raise ValueError("metric must be 'capacity' or 'mmse'")


def _rates_chunked(H, W, n0, metric, budget: int = 1 << 21):
    """rate(H[:, None], W[None]) -> (n_re, K) in chunks over K."""
    n_re, n_rx = H.shape[:2]
    K, _, v = W.shape
    step = max(1, budget // max(1, n_re * n_rx * v))
    out = np.empty((n_re, K))
    for a in range(0, K, step):
        out[:, a:a + step] = rate(H[:, None], W[None, a:a + step], n0, metric)
    return out


# ---------------------------------------------------------------------------------------------
# subbands and precoding units
# ---------------------------------------------------------------------------------------------
def subband_sizes(n_prb: int) -> list[int]:
    """Configurable subband sizes for a bandwidth part of ``n_prb`` PRBs (Table 5.2.1.4-2)."""
    for lo, hi, sizes in csi_tables()["subband_size"]:
        if lo <= n_prb <= hi:
            return list(sizes)
    raise ValueError(f"Table 5.2.1.4-2 defines subbands for 24 to 275 PRBs, not {n_prb}")


def _check_subband_size(n_prb: int, size: int) -> None:
    """Warn when ``size`` is not a subband size a UE can be configured with for ``n_prb`` PRBs
    (Table 5.2.1.4-2); the report is still computed, as a Propagon extension."""
    try:
        sizes = subband_sizes(n_prb)
    except ValueError:
        sizes = []
    if int(size) not in sizes:
        allowed = ", ".join(map(str, sizes)) if sizes else "none (24 to 275 PRBs only)"
        warnings.warn(f"subband size {size} is not configurable for {n_prb} PRBs: TS 38.214 Table "
                      f"5.2.1.4-2 allows {allowed}", stacklevel=3)


def subbands(n_prb: int, size: int | None, start: int = 0) -> list[np.ndarray]:
    """PRBs (0 .. n_prb-1 of the band) of each subband of ``size`` PRBs, aligned to the common
    resource blocks as 5.2.1.4 does: the first holds size - (start mod size) PRBs, the last
    (start + n_prb) mod size (or size).  ``size`` None: one wideband unit."""
    n_prb = int(n_prb)
    if size is None:
        return [np.arange(n_prb)]
    size = int(size)
    edges = [0]
    first = size - (start % size)
    pos = min(first, n_prb)
    while pos < n_prb:
        edges.append(pos)
        pos += size
    edges.append(n_prb)
    return [np.arange(a, b) for a, b in itertools.pairwise(edges)]


def etype2_units(n_prb: int, size: int, R: int = 1, start: int = 0) -> list[np.ndarray]:
    """The N3 precoding units of enhanced Type II (5.2.2.2.5): one per subband (R = 1), or for
    R = 2 two per subband, except a first / last subband of at most half a subband."""
    sbs = subbands(n_prb, size, start)
    if R == 1:
        return sbs
    if R != 2:
        raise ValueError("numberOfPMI-SubbandsPerCQI-Subband R is 1 or 2")
    half = size // 2
    out = []
    for j, sb in enumerate(sbs):
        if j == 0:
            off = start % size
            if off >= half:
                out.append(sb)
            else:
                n_a = half - off
                out += [sb[:n_a], sb[n_a:]] if sb.size > n_a else [sb]
        elif j == len(sbs) - 1:
            r = 1 + (start + n_prb - 1) % size
            if r <= half:
                out.append(sb)
            else:
                out += [sb[:half], sb[half:]]
        else:
            out += [sb[:half], sb[half:]]
    return [u for u in out if u.size]


# ---------------------------------------------------------------------------------------------
# CSI report container
# ---------------------------------------------------------------------------------------------
@dataclass
class PMIReport:
    """A precoding matrix indicator and the precoders it indicates.

    ``W (n_units, P, layers)`` is the precoder of each unit (subband, enhanced Type II
    precoding unit, or PRG for SVD) and ``units`` its PRBs within the band; ``per_prb()``
    spreads it onto the PRBs.  ``i1`` holds the wideband indices, ``i2`` those of each unit,
    ``bits`` the PMI payload counted from the index ranges, ``rate`` the summed spectral
    efficiency of the CSI samples with this PMI (bit/s/Hz per sample).
    """

    codebook: str
    layers: int
    W: np.ndarray
    units: list
    i1: dict = field(default_factory=dict)
    i2: list = field(default_factory=list)
    bits: int = 0
    rate: float = 0.0
    n_prb: int = 0

    def per_prb(self) -> np.ndarray:
        n = self.n_prb or int(max(u.max() for u in self.units)) + 1
        out = np.zeros((n,) + self.W.shape[1:], complex)
        for w, u in zip(self.W, self.units):
            out[u] = w
        return out


def _covariances(H, units):
    """Per-unit channel covariance sum_{PRBs} H^H H: (n_units, P, P)."""
    G = np.conj(np.swapaxes(H, -1, -2)) @ H
    return np.stack([G[u].sum(axis=0) for u in units])


def _unit_rates(H, Wu, units, n0, metric):
    return float(sum(rate(H[u], Wu[j][None], n0, metric).sum() for j, u in enumerate(units)))


# ---------------------------------------------------------------------------------------------
# Type I PMI selection
# ---------------------------------------------------------------------------------------------
def select_type1(H, n0: float, layers: int, p: Panel | None = None, mode: int = 1, units=None,
                 metric: str = "capacity", wideband_i2: bool = False) -> PMIReport:
    """Type I single-panel PMI for the channel samples ``H (n_prb, n_rx, P)`` (one per PRB).

    i1 = (i11, i12, i13) is wideband: the one whose best i2 per unit gives the largest summed
    rate; each unit of ``units`` (lists of PRBs, default one wideband unit) then gets its best
    i2 (one wideband i2 with ``wideband_i2``).
    """
    H = np.asarray(H)
    P = H.shape[-1]
    p = panel(P) if p is None else p
    cb = type1_codebook(p, layers, mode=mode)
    units = [np.arange(H.shape[0])] if units is None else units
    r = _rates_chunked(H, cb.W, n0, metric)                       # (n_prb, K)
    sb = np.stack([r[u].sum(axis=0) for u in units])             # (n_units, K)
    key = cb.i1[:, 0] * 10000 + cb.i1[:, 1] * 10 + cb.i1[:, 2]
    groups, inv = np.unique(key, return_inverse=True)
    if wideband_i2:
        tot = sb.sum(axis=0)
        k = int(np.argmax(tot))
        ks = np.full(len(units), k)
    else:
        best = np.full((len(units), groups.size), -np.inf)
        np.maximum.at(best.T, inv, sb.T)
        g = int(np.argmax(best.sum(axis=0)))
        members = np.flatnonzero(inv == g)
        ks = members[np.argmax(sb[:, members], axis=1)]
    i1b, i2b = cb.bits()
    W = cb.W[ks]
    return PMIReport(codebook="typeI-SinglePanel", layers=int(layers), W=np.array(W), units=list(units),
                     i1={"i11": int(cb.i1[ks[0], 0]), "i12": int(cb.i1[ks[0], 1]), "i13": int(cb.i1[ks[0], 2]),
                         "mode": mode},
                     i2=[int(cb.i2[k]) for k in ks], bits=i1b + i2b * (1 if wideband_i2 else len(units)),
                     rate=float(sb[np.arange(len(units)), ks].sum()), n_prb=H.shape[0])


# ---------------------------------------------------------------------------------------------
# Type II and enhanced Type II
# ---------------------------------------------------------------------------------------------
#: Table 5.2.2.2.3-2, k^(1) -> p^(1): 0, sqrt(1/64), sqrt(1/32), ..., sqrt(1/2), 1
TYPE2_P1 = np.array([0.0] + [2.0 ** (-(7 - k) / 2) for k in range(1, 8)])
#: Table 5.2.2.2.3-3, k^(2) -> p^(2): sqrt(1/2), 1
TYPE2_P2 = np.array([np.sqrt(0.5), 1.0])


def _beam_groups(Rw, p: Panel, L: int):
    """Candidate beam sets ``(q1, q2, n1, n2)``, beams ordered by n = N1 n2 + n1.

    With L < N1 N2: the rotation (q1, q2) whose L strongest beams (both polarisations of the
    wideband covariance ``Rw``) carry the most power, and those beams.  With L = N1 N2 every
    group spans all ports and captures the same power, so every rotation is a candidate and
    the encoder keeps the one whose quantised precoder scores best.
    """
    h = p.half
    Rs = Rw[:h, :h] + Rw[h:, h:]
    n1 = np.repeat(np.arange(p.n1), p.n2)
    n2 = np.tile(np.arange(p.n2), p.n1)
    out = []
    for q1 in range(p.o1):
        for q2 in range(p.o2):
            B = dft_beams(p, p.o1 * n1 + q1, p.o2 * n2 + q2)          # (N1N2 beams, N1N2)
            pw = np.real(np.einsum("bi,ij,bj->b", np.conj(B), Rs, B))
            sel = np.argsort(-pw, kind="stable")[:L]
            order = sel[np.argsort(p.n1 * n2[sel] + n1[sel], kind="stable")]
            out.append((float(pw[sel].sum()), q1, q2, n1[order], n2[order]))
    if L == h:
        return [x[1:] for x in out]
    best = max(range(len(out)), key=lambda i: (out[i][0], -i))
    return [out[best][1:]]


def _basis(p: Panel, q1, q2, n1, n2):
    """Block-diagonal beam basis (P, 2L): beam i on the first polarisation, then on the second."""
    B = dft_beams(p, p.o1 * n1 + q1, p.o2 * n2 + q2)                  # (L, N1N2)
    L, h = B.shape
    out = np.zeros((2 * h, 2 * L), complex)
    out[:h, :L] = B.T
    out[h:, L:] = B.T
    return out


def _eig(R, v, scaled: bool = False):
    """Dominant ``v`` eigenvectors of each Hermitian matrix: (..., P, v); with ``scaled`` each
    times the square root of its eigenvalue."""
    w, V = np.linalg.eigh(R)
    V = V[..., ::-1][..., :v]
    if scaled:
        V = V * np.sqrt(np.maximum(w[..., ::-1][..., None, :v], 0))
    return V


def _comb_bits(n, k):
    c = math.comb(int(n), int(k))
    return math.ceil(math.log2(c)) if c > 1 else 0


def type2_report(H, n0: float, layers: int, p: Panel | None = None, beams: int = 4, n_psk: int = 8,
                 subband_amplitude: bool = True, units=None, metric: str = "capacity") -> PMIReport:
    """Type II PMI (5.2.2.2.3) for ``H (n_prb, n_rx, P)``: L = ``beams`` beams, ``n_psk`` 4 or 8,
    one precoder per unit of ``units`` (default: wideband)."""
    H = np.asarray(H)
    P = H.shape[-1]
    p = panel(P) if p is None else p
    v = int(layers)
    if v not in (1, 2):
        raise ValueError("Type II reports 1 or 2 layers")
    L = 2 if P == 4 else int(beams)
    if L not in (2, 3, 4) or L > p.half:
        raise ValueError("numberOfBeams L is 2, 3 or 4 (2 with 4 ports)")
    if n_psk not in (4, 8):
        raise ValueError("phaseAlphabetSize is 4 or 8")
    units = [np.arange(H.shape[0])] if units is None else units
    Ru = _covariances(H, units)
    E = _eig(Ru, v)                                                    # (U, P, v)
    best = None
    for grp in _beam_groups(Ru.sum(axis=0), p, L):
        rep = _type2_quantise(H, E, units, n0, p, v, L, grp, n_psk, subband_amplitude, metric)
        if best is None or rep.rate > best.rate + 1e-12:
            best = rep
    return best


def _type2_quantise(H, E, units, n0, p, v, L, grp, n_psk, subband_amplitude, metric):
    P = p.ports
    q1, q2, n1, n2 = grp
    B = _basis(p, q1, q2, n1, n2)
    C = np.einsum("pi,upl->uil", np.conj(B), E) / p.half              # (U, 2L, v)
    K2 = csi_tables()["type2_k2"][str(L)]
    Wl = np.zeros((len(units), P, v), complex)
    rep = {"q1": int(q1), "q2": int(q2), "n1": n1.tolist(), "n2": n2.tolist(), "i13": [], "k1": []}
    sub = [{} for _ in units]
    bits = (math.ceil(math.log2(p.o1 * p.o2)) if p.o1 * p.o2 > 1 else 0) + _comb_bits(p.half, L)
    for lay in range(v):
        c = C[:, :, lay]
        istar = int(np.argmax(np.sum(np.abs(c) ** 2, axis=0)))
        ref = c[:, istar:istar + 1]
        cn = c / np.where(np.abs(ref) > 0, ref, 1)
        a = np.sqrt(np.mean(np.abs(cn) ** 2, axis=0))
        # nearest level in dB; below half the smallest level (2^-3) the coefficient is dropped
        k1 = np.where(a < 2.0 ** -4, 0, _quant_log(a, 0.5, 7, 1))
        k1[istar] = 7
        p1 = TYPE2_P1[k1]
        M = int(np.count_nonzero(k1))
        order = sorted((i for i in range(2 * L) if i != istar and k1[i] > 0), key=lambda i: (-k1[i], i))
        if subband_amplitude:
            strong = [istar] + order[:min(M, K2) - 1]
            weak = order[min(M, K2) - 1:]
        else:
            strong, weak = [istar] + order, []
        rep["i13"].append(istar)
        rep["k1"].append(k1.tolist())
        bits += math.ceil(math.log2(2 * L)) + 3 * (2 * L - 1)
        for s in range(len(units)):
            p2 = np.ones(2 * L)
            cc = np.zeros(2 * L, int)
            ph = np.ones(2 * L, complex)
            ang = np.angle(cn[s])
            for i in strong:
                if subband_amplitude and i != istar:
                    p2[i] = TYPE2_P2[int(np.abs(cn[s, i]) / max(p1[i], 1e-300) >= 2 ** -0.25)]
                cc[i] = int(np.round(ang[i] * n_psk / (2 * np.pi))) % n_psk
                ph[i] = np.exp(2j * np.pi * cc[i] / n_psk)
            for i in weak:
                cc[i] = int(np.round(ang[i] * 4 / (2 * np.pi))) % 4
                ph[i] = np.exp(2j * np.pi * cc[i] / 4)
            ph[istar], cc[istar] = 1.0, 0
            x = p1 * p2 * ph
            Wl[s, :, lay] = B @ x / np.sqrt(p.half * np.sum((p1 * p2) ** 2))
            sub[s].setdefault("k2", []).append([int(z >= 1) for z in p2])
            sub[s].setdefault("c", []).append(cc.tolist())
        nb = math.log2(n_psk)
        if subband_amplitude:
            ns = min(M, K2) - 1
            bits += len(units) * int(ns * (nb + 1) + (M - min(M, K2)) * 2)
        else:
            bits += len(units) * int((M - 1) * nb)
    W = Wl / np.sqrt(v)
    return PMIReport(codebook="typeII", layers=v, W=W, units=list(units), i1=rep, i2=sub, bits=int(bits),
                     rate=_unit_rates(H, W, units, n0, metric), n_prb=H.shape[0])


def etype2_parameters(param_combination: int, layers: int, n3: int, R: int = 1) -> dict:
    """L, p_v, beta, M_v and K0 of paramCombination-r16 (Table 5.2.2.2.5-1) for ``n3`` units."""
    from fractions import Fraction
    row = csi_tables()["etype2_param"][int(param_combination) - 1]
    _, L, p12, p34, beta = row
    pv = p12 if layers <= 2 else p34
    if pv is None:
        raise ValueError(f"paramCombination {param_combination} has no p_v for {layers} layers")
    pv, p12, beta = Fraction(pv), Fraction(p12), Fraction(beta)
    M = math.ceil(pv * n3 / R)
    M1 = math.ceil(p12 * n3 / R)
    K0 = math.ceil(beta * 2 * L * M1)
    return {"L": int(L), "p": float(pv), "beta": float(beta), "M": int(M), "K0": int(K0)}


def _quant_log(x, lo_exp_step, k_max, k_min):
    """Nearest level 2^(-(k_max - k) * step) in the log domain, k clipped to [k_min, k_max]."""
    with np.errstate(divide="ignore"):
        k = np.round(k_max + np.log2(np.maximum(x, 1e-300)) / lo_exp_step)
    return np.clip(k, k_min, k_max).astype(int)


def etype2_report(H, n0: float, layers: int, p: Panel | None = None, param_combination: int = 6,
                  units=None, R: int = 1, metric: str = "capacity") -> PMIReport:
    """Enhanced Type II PMI (5.2.2.2.5) for ``H (n_prb, n_rx, P)``: one precoder per precoding
    unit of ``units`` (N3 of them, see :func:`etype2_units`), 1 to 4 layers."""
    H = np.asarray(H)
    P = H.shape[-1]
    p = panel(P) if p is None else p
    v = int(layers)
    if not 1 <= v <= 4:
        raise ValueError("enhanced Type II reports 1 to 4 layers")
    pc = int(param_combination)
    if P == 4 and pc >= 3 or (pc >= 7 and (P < 32 or R == 2)):
        raise ValueError(f"paramCombination {pc} is not allowed with {P} ports and R = {R}")
    units = [np.arange(H.shape[0])] if units is None else units
    N3 = len(units)
    par = etype2_parameters(pc, v, N3, R)
    L = par["L"]
    if L > p.half:
        raise ValueError(f"L = {L} beams need at least {L} ports per polarisation")
    Ru = _covariances(H, units)
    E = _eig(Ru, v, scaled=True)
    best = None
    for grp in _beam_groups(Ru.sum(axis=0), p, L):
        rep = _etype2_quantise(H, E, units, n0, p, v, par, grp, R, metric)
        if best is None or rep.rate > best.rate + 1e-12:
            best = rep
    return best


def _etype2_quantise(H, E, units, n0, p, v, par, grp, R, metric):
    P, N3 = p.ports, len(units)
    L, M, K0 = par["L"], par["M"], par["K0"]
    q1, q2, n1, n2 = grp
    B = _basis(p, q1, q2, n1, n2)
    C = np.einsum("pi,upl->uil", np.conj(B), E) / p.half              # (N3, 2L, v)
    t = np.arange(N3)
    W2s, n3s, stars = [], [], []
    for lay in range(v):
        c = C[:, :, lay]
        iref = int(np.argmax(np.sum(np.abs(c) ** 2, axis=0)))
        c = c * np.exp(-1j * np.angle(c[:, iref:iref + 1]))
        X = np.einsum("ti,tn->in", c, np.exp(-2j * np.pi * np.outer(t, t) / N3)) / N3   # (2L, N3)
        istar, nstar = np.unravel_index(int(np.argmax(np.abs(X))), X.shape)
        Xr = np.roll(X, -int(nstar), axis=1)
        En = np.sum(np.abs(Xr) ** 2, axis=0)
        if N3 <= 19:
            others = np.argsort(-En[1:], kind="stable")[:M - 1] + 1
            n3 = np.sort(np.concatenate([[0], others]))
        else:
            best = None
            for mi in range(-2 * M + 1, 1):
                win = np.array([(mi + i) % N3 for i in range(2 * M)])
                win = win[win != 0]
                sel = win[np.argsort(-En[win], kind="stable")[:M - 1]]
                e = float(En[sel].sum())
                if best is None or e > best[0]:
                    best = (e, mi, sel)
            n3 = np.sort(np.concatenate([[0], best[2]]))
        W2 = Xr[:, n3]
        W2 = W2 / W2[istar, 0]
        W2s.append(W2)
        n3s.append(n3)
        stars.append(int(istar))
    # bitmap: per layer at most K0 coefficients, in all at most 2 K0, strongest always kept
    keep = [np.zeros((2 * L, M), bool) for _ in range(v)]
    cand = []
    for lay in range(v):
        a = np.abs(W2s[lay])
        # a coefficient below half the smallest p2 level (2^-3.5) of its polarisation's strongest
        # one would be reported larger than it is: it stays out of the bitmap
        ref = np.repeat([a[:L].max(), a[L:].max()], L)[:, None]
        a = np.where(a >= 2.0 ** -4.5 * ref, a, 0.0)
        order = np.argsort(-a.ravel(), kind="stable")[:K0]
        for j, o in enumerate(order):
            i, f = divmod(int(o), M)
            if j == 0:
                keep[lay][i, f] = True
            elif a[i, f] > 0:
                cand.append((-a[i, f], lay, i, f))
    budget = (2 * K0 if v > 1 else K0) - v
    for _, lay, i, f in sorted(cand)[:max(budget, 0)]:
        keep[lay][i, f] = True
    P1 = np.array(csi_tables()["etype2_p1"][1:], float)
    Wt = np.zeros((N3, P, v), complex)
    rep = {"q1": int(q1), "q2": int(q2), "n1": n1.tolist(), "n2": n2.tolist(), "n3": [], "k1": [],
           "k2": [], "c": [], "bitmap": [], "i18": []}
    bits = (math.ceil(math.log2(p.o1 * p.o2)) if p.o1 * p.o2 > 1 else 0) + _comb_bits(p.half, L)
    if N3 > 19:
        bits += math.ceil(math.log2(2 * M))
    for lay in range(v):
        W2, kp, istar = W2s[lay], keep[lay], stars[lay]
        pol = istar // L
        k1 = np.array([15, 15])
        other = W2[(1 - pol) * L:(2 - pol) * L][kp[(1 - pol) * L:(2 - pol) * L]]
        k1[1 - pol] = _quant_log(np.max(np.abs(other)), 0.25, 15, 1) if other.size else 1
        p1 = np.array([P1[k1[0] - 1], P1[k1[1] - 1]])
        pp1 = np.repeat(p1, L)[:, None]
        k2 = _quant_log(np.abs(W2) / pp1, 0.5, 7, 0)
        p2 = np.where(kp, 2.0 ** (-(7 - k2) / 2), 0.0)
        cc = np.mod(np.round(np.angle(W2) * 16 / (2 * np.pi)), 16).astype(int)
        ph = np.where(kp, np.exp(2j * np.pi * cc / 16), 0.0)
        p2[istar, 0], ph[istar, 0], cc[istar, 0], k2[istar, 0] = 1.0, 1.0, 0, 7
        y = np.exp(2j * np.pi * np.outer(t, n3s[lay]) / N3)              # (N3, M)
        x = pp1[None, :, 0] * (y @ (p2 * ph).T)                            # (N3, 2L)
        gam = np.sum(np.abs(x) ** 2, axis=1)
        Wt[:, :, lay] = (x @ B.T) / np.sqrt(p.half * gam)[:, None]
        knz = int(kp.sum())
        rep["n3"].append(n3s[lay].tolist())
        rep["k1"].append(k1.tolist())
        rep["k2"].append(np.where(kp, k2, -1).tolist())
        rep["c"].append(np.where(kp, cc, -1).tolist())
        rep["bitmap"].append(kp.astype(int).tolist())
        rep["i18"].append(istar)
        if M > 1:
            bits += _comb_bits(N3 - 1, M - 1) if N3 <= 19 else _comb_bits(2 * M - 1, M - 1)
        bits += 2 * L * M + (math.ceil(math.log2(max(knz, 2))) if v == 1 else math.ceil(math.log2(2 * L)))
        bits += 4 + 7 * (knz - 1)
    W = Wt / np.sqrt(v)
    rep.update(par)
    return PMIReport(codebook="typeII-r16", layers=v, W=W, units=list(units), i1=rep, i2=[], bits=int(bits),
                     rate=_unit_rates(H, W, units, n0, metric), n_prb=H.shape[0])


# ---------------------------------------------------------------------------------------------
# precoders without a codebook
# ---------------------------------------------------------------------------------------------
def svd_precoder(H, layers: int, units=None, n0: float = 1.0, metric: str = "capacity") -> PMIReport:
    """The dominant ``layers`` eigenvectors of each unit's covariance, equal power: the
    unquantised precoder a Type II / enhanced Type II report approximates."""
    H = np.asarray(H)
    units = [np.arange(H.shape[0])] if units is None else units
    W = _eig(_covariances(H, units), int(layers)) / np.sqrt(layers)
    return PMIReport(codebook="svd", layers=int(layers), W=W, units=list(units),
                     rate=_unit_rates(H, W, units, n0, metric), n_prb=H.shape[0])


def identity_precoder(n_ports: int, layers: int, n_prb: int = 1) -> PMIReport:
    """Layer j on port j (no precoding), total power 1."""
    W = np.eye(n_ports, layers, dtype=complex)[None] / np.sqrt(layers)
    return PMIReport(codebook="identity", layers=int(layers), W=W, units=[np.arange(n_prb)], n_prb=n_prb)


def zf_precoder(H, power: str = "total") -> np.ndarray:
    """Zero-forcing precoder for stacked user channels ``H (..., K, P)`` (one row per user
    stream): ``W = H^H (H H^H)^-1`` scaled to total power 1 (``power="total"``) or with each
    column of norm 1/sqrt(K) (``"stream"``).  ``H W`` is then diagonal."""
    H = np.asarray(H)
    Hh = np.conj(np.swapaxes(H, -1, -2))
    W = Hh @ np.linalg.inv(H @ Hh)
    return _normalise(W, power)


def rzf_precoder(H, n0: float, power: str = "total") -> np.ndarray:
    """Regularised zero forcing (transmit MMSE): ``W = H^H (H H^H + K n0 I)^-1``, normalised
    as in :func:`zf_precoder`; ``n0`` is the noise per user for total transmit power 1."""
    H = np.asarray(H)
    K = H.shape[-2]
    Hh = np.conj(np.swapaxes(H, -1, -2))
    W = Hh @ np.linalg.inv(H @ Hh + K * float(n0) * np.eye(K))
    return _normalise(W, power)


def _normalise(W, power):
    K = W.shape[-1]
    if power == "total":
        return W / np.linalg.norm(W, axis=(-2, -1), keepdims=True)
    if power == "stream":
        return W / np.linalg.norm(W, axis=-2, keepdims=True) / np.sqrt(K)
    raise ValueError("power must be 'total' or 'stream'")


# ---------------------------------------------------------------------------------------------
# CSI configuration, reports and rank selection
# ---------------------------------------------------------------------------------------------
CODEBOOKS = ("type1", "type2", "etype2", "svd", "identity")
MAX_RANK = {"type1": 8, "type2": 2, "etype2": 4, "svd": 8, "identity": 8}


@dataclass(frozen=True)
class CSIConfig:
    """How the UE reports CSI and the gNB precodes with it.

    ``codebook``: ``"type1"`` (single panel), ``"type2"``, ``"etype2"`` (TS 38.214 5.2.2.2.1 /
    .3 / .5), ``"svd"`` (unquantised eigenvectors, one per PRG) or ``"identity"``.
    ``n1n2`` picks the Table 5.2.2.2.1-2 layout (default its first for the port count),
    ``mode`` the Type I codebookMode, ``subband_size`` the PRBs per subband (Table 5.2.1.4-2;
    None: a wideband PMI), ``beams`` / ``n_psk`` / ``subband_amplitude`` the Type II options,
    ``param_combination`` / ``R`` those of enhanced Type II.  ``prg`` (2, 4 or None =
    wideband) is the PRB bundling the receiver assumes (TS 38.214 5.1.2.3) and the SVD
    precoder's granularity; ``"auto"`` picks the largest one the precoder allows
    (:meth:`bundling`).
    The UE measures the channel ``delay`` slots before the data, at ``snr_db`` (it picks the
    PMI for that SNR; ``measurement_noise`` adds the noise of a one-shot CSI-RS estimate);
    ``port_order`` maps CSI-RS ports onto the channel's transmit antennas (:func:`port_order`).
    """

    codebook: str = "type1"
    n1n2: tuple | None = None
    mode: int = 1
    subband_size: int | None = None
    beams: int = 4
    n_psk: int = 8
    subband_amplitude: bool = True
    param_combination: int = 6
    R: int = 1
    prg: int | None | str = "auto"
    delay: int = 0
    snr_db: float = 20.0
    measurement_noise: bool = False
    metric: str = "capacity"
    port_order: tuple | None = None

    def __post_init__(self):
        if self.codebook not in CODEBOOKS:
            raise ValueError(f"codebook must be one of {CODEBOOKS}")
        if self.prg not in ("auto", None, 2, 4):
            raise ValueError("prg is 2, 4, None (wideband) or 'auto' (TS 38.214 5.1.2.3)")

    def bundling(self) -> int | None:
        """PRG size the receiver assumes (None: wideband).  ``"auto"``: wideband when the
        precoder is (a wideband PMI, no precoding), else 4 PRBs, the largest NR PRG inside
        which the precoder stays the same (subbands are multiples of 4 PRBs aligned to common
        RB 0), or 2 for enhanced Type II with two units per 4-PRB subband; SVD uses 4."""
        if self.prg != "auto":
            return self.prg
        if self.codebook == "svd":
            return 4
        if self.codebook == "identity" or self.subband_size is None:
            return None
        if self.codebook == "etype2" and self.R == 2 and self.subband_size == 4:
            return 2
        return 4


def csi_report(H, n0: float, layers: int, cfg: CSIConfig | None = None, start: int = 0) -> PMIReport:
    """The PMI of ``cfg`` for channel samples ``H (n_prb, n_rx, P)`` (P in CSI-RS port order)
    at noise ``n0``; ``start`` is the first PRB's common resource block (subband alignment)."""
    cfg = CSIConfig() if cfg is None else cfg
    H = np.asarray(H)
    n_prb, _, P = H.shape
    cb = cfg.codebook
    if cb == "identity":
        rep = identity_precoder(P, layers, n_prb)
        rep.rate = _unit_rates(H, rep.W, rep.units, n0, cfg.metric)
        return rep
    if cb == "svd":
        g = cfg.bundling()
        return svd_precoder(H, layers, subbands(n_prb, g, start), n0, cfg.metric)
    if cfg.subband_size is not None:
        _check_subband_size(n_prb, cfg.subband_size)
    p = panel(P, cfg.n1n2)
    if cb == "etype2":
        if cfg.subband_size is None:
            raise ValueError("enhanced Type II needs subbands: set subband_size")
        units = etype2_units(n_prb, cfg.subband_size, cfg.R, start)
        return etype2_report(H, n0, layers, p, cfg.param_combination, units, cfg.R, cfg.metric)
    units = subbands(n_prb, cfg.subband_size, start)
    if cb == "type2":
        return type2_report(H, n0, layers, p, cfg.beams, cfg.n_psk, cfg.subband_amplitude, units, cfg.metric)
    return select_type1(H, n0, layers, p, cfg.mode, units, cfg.metric)


@dataclass
class RankReport:
    """Rank indicator: the rank with the largest rate, its PMI, and every rank's rate."""

    rank: int
    report: PMIReport
    rates: dict


def select_rank(H, n0: float, cfg: CSIConfig | None = None, max_rank: int | None = None,
                start: int = 0) -> RankReport:
    """Try every rank up to ``max_rank`` (the codebook's limit, the ports and the receive
    antennas bound it) and keep the one whose PMI gives the largest summed rate."""
    cfg = CSIConfig() if cfg is None else cfg
    H = np.asarray(H)
    top = min(MAX_RANK[cfg.codebook], H.shape[-1], H.shape[-2])
    if cfg.codebook == "etype2" and cfg.param_combination >= 7:
        top = min(top, 2)             # Table 5.2.2.2.5-1 has no p_v for 3 or 4 layers with 7 and 8
    if max_rank is not None:
        top = min(top, int(max_rank))
    rates, best = {}, None
    for v in range(1, top + 1):
        rep = csi_report(H, n0, v, cfg, start)
        rates[v] = rep.rate
        if best is None or rep.rate > best.rate:
            best = rep
    return RankReport(rank=best.layers, report=best, rates=rates)
