"""NR modulation mapper and soft demapper (3GPP TS 38.211 Clause 5.1).

Supported schemes: ``"pi/2-bpsk"``, ``"bpsk"``, ``"qpsk"``, ``"16qam"``, ``"64qam"``,
``"256qam"`` and ``"1024qam"``. The square QAM mappings are the nested forms of Clauses
5.1.3-5.1.7, for example 16QAM

    d(i) = [(1 - 2b(4i)) (2 - (1 - 2b(4i+2))) + j (1 - 2b(4i+1)) (2 - (1 - 2b(4i+3)))] / sqrt(10)

so even bits set the real part and odd bits the imaginary part, both Gray coded, and the mean
symbol energy is 1.

The demapper returns log-likelihood ratios ``LLR = ln P(b = 0 | y) / P(b = 1 | y)`` (positive
means bit 0), exact (log-sum-exp) or max-log, for a per-symbol noise variance. Because the real
and imaginary parts carry separate bits, each LLR needs only the levels of one axis.
"""
from __future__ import annotations

import numpy as np

BITS = {"pi/2-bpsk": 1, "bpsk": 1, "qpsk": 2, "16qam": 4, "64qam": 6, "256qam": 8, "1024qam": 10}
_ALIASES = {"pi2bpsk": "pi/2-bpsk", "pi/2bpsk": "pi/2-bpsk", "4qam": "qpsk", "16-qam": "16qam",
            "64-qam": "64qam", "256-qam": "256qam", "1024-qam": "1024qam", "qam16": "16qam",
            "qam64": "64qam", "qam256": "256qam", "qam1024": "1024qam"}


def scheme_name(scheme: str) -> str:
    """Canonical name of a modulation scheme (``"16QAM"``, ``"qam16"`` and ``"16qam"`` give ``"16qam"``); raises ValueError for unknown schemes."""
    s = str(scheme).lower().replace(" ", "")
    s = _ALIASES.get(s, s)
    if s not in BITS:
        raise ValueError(f"unknown modulation {scheme!r}; use one of {', '.join(BITS)}")
    return s


def bits_per_symbol(scheme: str) -> int:
    """Bits per symbol of a modulation scheme (2 for QPSK, 8 for 256QAM)."""
    return BITS[scheme_name(scheme)]


def _axis_levels(m: int, bits: np.ndarray) -> np.ndarray:
    """Un-normalised PAM level from the ``m`` bits of one axis (columns), TS 38.211 nesting."""
    s = 1 - 2 * bits.astype(np.int64)
    if m == 1:
        return s[:, 0].astype(float)
    t = 2 - s[:, m - 1]
    for j in range(m - 2, 0, -1):
        t = 2 ** (m - j) - s[:, j] * t
    return (s[:, 0] * t).astype(float)


def _norm(scheme: str) -> float:
    M = 2 ** BITS[scheme]
    return np.sqrt(2 * (M - 1) / 3)


def modulate(bits, scheme: str) -> np.ndarray:
    """Map bits (0/1, length a multiple of the bits per symbol) to complex symbols."""
    sch = scheme_name(scheme)
    q = BITS[sch]
    b = np.asarray(bits).astype(np.int64).ravel()
    if b.size % q:
        raise ValueError(f"{b.size} bits is not a multiple of {q} ({sch})")
    if np.any((b != 0) & (b != 1)):
        raise ValueError("bits must be 0 or 1")
    if sch in ("bpsk", "pi/2-bpsk"):
        d = (1 - 2 * b) * (1 + 1j) / np.sqrt(2)
        if sch == "pi/2-bpsk":
            d = d * np.exp(1j * np.pi / 2 * (np.arange(b.size) % 2))
        return d
    m = q // 2
    B = b.reshape(-1, q)
    re = _axis_levels(m, B[:, 0::2])
    im = _axis_levels(m, B[:, 1::2])
    return (re + 1j * im) / _norm(sch)


def constellation(scheme: str):
    """All points in bit-label order: ``(points, labels)`` with ``labels[i]`` the bits of point i
    (MSB first = b(qi)). For pi/2-BPSK the even-index (unrotated) points are returned."""
    sch = scheme_name(scheme)
    q = BITS[sch]
    labels = ((np.arange(2 ** q)[:, None] >> np.arange(q - 1, -1, -1)) & 1).astype(np.int8)
    pts = modulate(labels.ravel(), "bpsk" if sch == "pi/2-bpsk" else sch)
    return pts, labels


def axis_levels(scheme: str):
    """Normalised levels of one axis and their bit labels: ``(levels (2^m,), labels (2^m, m))``."""
    sch = scheme_name(scheme)
    m = BITS[sch] // 2
    labels = ((np.arange(2 ** m)[:, None] >> np.arange(m - 1, -1, -1)) & 1).astype(np.int8)
    return _axis_levels(m, labels) / _norm(sch), labels


def _lse(a, axis):
    mx = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(mx, axis) + np.log(np.sum(np.exp(a - mx), axis=axis))


def _nearest_sq(y, pts):
    """Squared distance from each y to the nearest of the sorted points ``pts``."""
    i = np.clip(np.searchsorted(pts, y), 1, pts.size - 1)
    return np.minimum((y - pts[i - 1]) ** 2, (y - pts[i]) ** 2) if pts.size > 1 else (y - pts[0]) ** 2


def _axis_llr(y, levels, labels, n0, maxlog):
    # y real (N,), n0 (N,) complex noise variance; real part noise variance n0/2.
    out = np.empty((y.size, labels.shape[1]))
    if maxlog:
        # max-log: nearest level with the bit at 0 and at 1 (sorted sets, binary search)
        for j in range(labels.shape[1]):
            p0 = np.sort(levels[labels[:, j] == 0])
            p1 = np.sort(levels[labels[:, j] == 1])
            out[:, j] = (_nearest_sq(y, p1) - _nearest_sq(y, p0)) / n0
        return out
    d = -(y[:, None] - levels[None, :]) ** 2 / n0[:, None]          # (N, L)
    for j in range(labels.shape[1]):
        z, o = labels[:, j] == 0, labels[:, j] == 1
        out[:, j] = _lse(d[:, z], 1) - _lse(d[:, o], 1)
    return out


def demodulate(symbols, scheme: str, noise_var=1e-2, method: str = "exact", start_index: int = 0) -> np.ndarray:
    """Soft demapper: LLRs (``ln P(b=0)/P(b=1)``) of all bits, in transmit order.

    ``noise_var`` is the complex noise variance of each (equalised) symbol, a scalar or an
    array like ``symbols``. ``method`` is ``"exact"`` (log-sum-exp) or ``"maxlog"``. For
    pi/2-BPSK, ``start_index`` is the index i of the first symbol (sets its rotation).
    """
    sch = scheme_name(scheme)
    y = np.asarray(symbols, complex).ravel()
    n0 = np.broadcast_to(np.asarray(noise_var, float), np.shape(symbols)).ravel().astype(float)
    n0 = np.maximum(n0, 1e-30)
    if method not in ("exact", "maxlog"):
        raise ValueError("method must be 'exact' or 'maxlog'")
    if sch in ("bpsk", "pi/2-bpsk"):
        if sch == "pi/2-bpsk":
            y = y * np.exp(-1j * np.pi / 2 * ((np.arange(y.size) + start_index) % 2))
        p = (1 + 1j) / np.sqrt(2)
        return 4 * np.real(y * np.conj(p)) / n0
    lv, lab = axis_levels(sch)
    li = _axis_llr(y.real, lv, lab, n0, method == "maxlog")
    lq = _axis_llr(y.imag, lv, lab, n0, method == "maxlog")
    q = BITS[sch]
    out = np.empty((y.size, q))
    out[:, 0::2] = li
    out[:, 1::2] = lq
    return out.ravel()


def hard_decision(symbols, scheme: str, start_index: int = 0) -> np.ndarray:
    """Nearest-point bit decisions (same as the sign of the LLRs)."""
    return (demodulate(symbols, scheme, 1.0, "maxlog", start_index) < 0).astype(np.int8)


def random_bits(n: int, rng=None) -> np.ndarray:
    """``n`` uniform random bits (int8) from the generator or seed ``rng``."""
    return np.random.default_rng(rng).integers(0, 2, int(n), dtype=np.int8)
