"""Constellations of any shape (Link 3.4).

:class:`Constellation` holds ``M = 2**q`` complex points; point ``i`` carries the bits of ``i``
(most significant bit first), so a custom or learned constellation needs only its points.
The standard ones come in this order too:

* :meth:`Constellation.qam` / :meth:`Constellation.pam` / :meth:`Constellation.psk` (Gray
  labelled; QAM and BPSK/QPSK as TS 38.211), :meth:`Constellation.apsk` (rings),
  :meth:`Constellation.from_scheme` for any :mod:`~propagon.link.modulation` scheme name;
* :meth:`~Constellation.map` bits ``(..., n q)`` to symbols, :meth:`~Constellation.demap` to
  LLRs ln P0/P1 (``"maxlog"`` or ``"exact"``, optional bit priors), :meth:`~Constellation.logits`
  (symbol log-likelihoods), :meth:`~Constellation.hard`;
* ``normalize`` scales to unit average energy, ``center`` removes the mean (both as in
  learned constellations, where the raw points drift);
* :func:`awgn_information` - mutual information of the constellation on an AWGN channel
  (Gauss-Hermite quadrature), :func:`awgn_bmd_rate` - the bit-metric decoding rate (GMI with
  this labelling), both in bits per symbol; :func:`random_symbols`.

Example::

    from propagon.link.constellations import Constellation, awgn_information, awgn_bmd_rate
    c = Constellation.qam(4)                       # 16-QAM
    x = c.map(bits)
    llr = c.demap(x + noise, n0)
    print(awgn_information(c, 10.0), awgn_bmd_rate(c, 10.0))
"""
from __future__ import annotations

import numpy as np

from .modulation import bits_per_symbol, constellation as _scheme_points, scheme_name

__all__ = ["Constellation", "awgn_bmd_rate", "awgn_information", "random_symbols"]


def _labels(q):
    i = np.arange(1 << q)
    return ((i[:, None] >> np.arange(q - 1, -1, -1)) & 1).astype(np.int8)


def _gray(n):
    return n ^ (n >> 1)


def _lse(a, axis=-1):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(a - m), axis=axis))


class Constellation:
    """``2**q`` points; point ``i`` carries the binary label of ``i`` (MSB first)."""

    def __init__(self, points, normalize: bool = False, center: bool = False):
        p = np.asarray(points, complex).ravel()
        q = int(round(np.log2(p.size)))
        if p.size != 1 << q or q < 1:
            raise ValueError("a constellation needs 2**q points, q >= 1")
        self.raw = p
        self.q = q
        self.normalize = normalize
        self.center = center

    # standard constellations ----------------------------------------------------------------
    @classmethod
    def from_scheme(cls, scheme: str) -> "Constellation":
        """Points of a :mod:`~propagon.link.modulation` scheme ("bpsk", "qpsk", "16qam", ...)."""
        sch = scheme_name(scheme)
        pts, lab = _scheme_points(sch)
        q = bits_per_symbol(sch)
        lab = np.asarray(lab).reshape(-1, q)
        idx = lab @ (1 << np.arange(q - 1, -1, -1))
        out = np.empty(1 << q, complex)
        out[idx] = pts
        return cls(out)

    @classmethod
    def qam(cls, q: int) -> "Constellation":
        """Square 2**q-QAM (q even) or BPSK (q = 1), TS 38.211 labelling, unit energy."""
        return cls.from_scheme({1: "bpsk", 2: "qpsk", 4: "16qam", 6: "64qam", 8: "256qam", 10: "1024qam"}[q])

    @classmethod
    def pam(cls, q: int) -> "Constellation":
        """2**q-PAM on the real axis, unit energy, labelled as one axis of TS 38.211 QAM: the
        first bit gives the sign (0 positive), the rest a reflected Gray code of the amplitude."""
        def level(b):
            if len(b) == 1:
                return 1 - 2 * b[0]
            return (1 - 2 * b[0]) * ((1 << (len(b) - 1)) - level(b[1:]))
        lev = np.array([level(row) for row in _labels(q)], float)
        return cls(lev / np.sqrt(np.mean(lev ** 2)))

    @classmethod
    def psk(cls, q: int, phase: float = 0.0) -> "Constellation":
        """2**q-PSK, Gray labelled around the circle, unit energy."""
        M = 1 << q
        out = np.empty(M, complex)
        out[_gray(np.arange(M))] = np.exp(1j * (2 * np.pi * np.arange(M) / M + phase))
        return cls(out)

    @classmethod
    def apsk(cls, rings=(4, 12), radii=(1.0, 2.7), phases=None) -> "Constellation":
        """Amplitude-phase shift keying: ``rings[i]`` points on radius ``radii[i]`` (total a power
        of two), unit energy (DVB-S2 16APSK is ``(4, 12)`` with radius ratio 2.57 to 3.15). The
        labels are Gray along each ring and count the rings in order; they are not a DVB-S2
        labelling, so the BMD rate falls below the mutual information at low SNR (give your own
        point order to ``Constellation`` for another labelling)."""
        pts = []
        for i, (n, r) in enumerate(zip(rings, radii)):
            ph = 0.0 if phases is None else phases[i]
            k = np.arange(n)
            g = _gray(k) if n & (n - 1) == 0 else k
            ring = np.empty(n, complex)
            ring[g] = r * np.exp(1j * (2 * np.pi * k / n + ph + np.pi / n))
            pts.append(ring)
        p = np.concatenate(pts)
        return cls(p / np.sqrt(np.mean(np.abs(p) ** 2)))

    # properties -----------------------------------------------------------------------------
    @property
    def M(self) -> int:
        return 1 << self.q

    @property
    def labels(self) -> np.ndarray:
        """``(M, q)`` bits of each point (int8)."""
        return _labels(self.q)

    @property
    def points(self) -> np.ndarray:
        p = self.raw
        if self.center:
            p = p - p.mean()
        if self.normalize:
            p = p / np.sqrt(np.mean(np.abs(p) ** 2))
        return p

    # mapping --------------------------------------------------------------------------------
    def map(self, bits) -> np.ndarray:
        """Bits ``(..., n q)`` to symbols ``(..., n)``."""
        b = np.asarray(bits).astype(np.int64)
        b = b.reshape(b.shape[:-1] + (-1, self.q))
        return self.points[b @ (1 << np.arange(self.q - 1, -1, -1))]

    def map_indices(self, idx) -> np.ndarray:
        return self.points[np.asarray(idx)]

    def logits(self, y, n0, prior=None) -> np.ndarray:
        """Symbol log-likelihoods ``-|y - s|^2 / n0`` ``(..., n, M)`` (plus bit priors)."""
        y = np.asarray(y)
        n0 = np.asarray(n0, float)
        lg = -np.abs(y[..., None] - self.points) ** 2 / np.reshape(n0, n0.shape + (1,))
        if prior is not None:
            L = np.asarray(prior, float).reshape(y.shape + (self.q,))
            lab = self.labels
            lp = np.where(lab[None] == 0, -np.logaddexp(0, -L)[..., None, :], -np.logaddexp(0, L)[..., None, :])
            lg = lg + lp.sum(-1)
        return lg

    def demap(self, y, n0, method: str = "exact", prior=None, probs=None) -> np.ndarray:
        """LLRs ln P0/P1 ``(..., n q)`` of the received symbols ``y (..., n)``; with ``prior`` the
        a-posteriori LLRs (subtract the prior for extrinsic ones); ``probs`` are non-uniform
        symbol probabilities (probabilistic shaping)."""
        lg = self.logits(y, n0, prior)
        if probs is not None:
            lg = lg + np.log(np.asarray(probs, float))
        lab = self.labels.astype(bool)
        out = np.empty(lg.shape[:-1] + (self.q,))
        for b in range(self.q):
            a0, a1 = lg[..., ~lab[:, b]], lg[..., lab[:, b]]
            if method == "maxlog":
                out[..., b] = a0.max(-1) - a1.max(-1)
            elif method == "exact":
                out[..., b] = _lse(a0) - _lse(a1)
            else:
                raise ValueError("method must be 'maxlog' or 'exact'")
        return out.reshape(out.shape[:-2] + (-1,))

    def hard(self, y) -> np.ndarray:
        """Nearest points' indices ``(..., n)``."""
        return np.argmin(np.abs(np.asarray(y)[..., None] - self.points), -1)


def random_symbols(c: Constellation, shape, rng=None, probs=None):
    """``(indices, symbols)`` drawn uniformly (or with probabilities ``probs``)."""
    rng = np.random.default_rng(rng)
    idx = rng.choice(c.M, size=shape, p=probs)
    return idx, c.points[idx]


def _gh(order):
    x, w = np.polynomial.hermite.hermgauss(order)
    X, Y = np.meshgrid(x, x)
    W = np.outer(w, w) / np.pi
    return (X + 1j * Y).ravel(), W.ravel()


def awgn_information(c: Constellation, snr_db, probs=None, order: int = 20) -> np.ndarray:
    """Mutual information I(X; Y) (bits per symbol) on y = x + n, E|x|^2 = 1 (after the
    constellation's normalisation), noise variance 10^(-snr/10); Gauss-Hermite quadrature of
    ``order**2`` points per symbol. ``probs`` gives non-uniform symbol probabilities."""
    s = np.asarray(c.points)
    p = np.full(c.M, 1 / c.M) if probs is None else np.asarray(probs, float)
    snr = np.atleast_1d(np.asarray(snr_db, float))
    z, w = _gh(order)
    out = []
    for sd in snr:
        n0 = 10 ** (-sd / 10)
        n = np.sqrt(n0) * z                                        # (G,)
        y = s[:, None] + n[None]                                   # (M, G)
        d = -np.abs(y[:, :, None] - s[None, None]) ** 2 / n0       # (M, G, M)
        num = -np.abs(n) ** 2 / n0
        den = _lse(d + np.log(p)[None, None])
        out.append(np.sum(p[:, None] * w[None] * (num[None] - den)) / np.log(2))
    r = np.asarray(out)
    return r if np.ndim(snr_db) else float(r[0])


def awgn_bmd_rate(c: Constellation, snr_db, probs=None, order: int = 20) -> np.ndarray:
    """Bit-metric decoding rate (bits per symbol) on AWGN: ``H(X) - sum_b E[log2(1 + exp(-(1 -
    2 b) L_b))]`` with exact LLRs (the GMI of this labelling); ``probs`` for shaped symbols
    (``H(X) = q`` when uniform)."""
    s = np.asarray(c.points)
    p = np.full(c.M, 1 / c.M) if probs is None else np.asarray(probs, float)
    H = -np.sum(p[p > 0] * np.log2(p[p > 0]))
    snr = np.atleast_1d(np.asarray(snr_db, float))
    z, w = _gh(order)
    lab = c.labels
    out = []
    for sd in snr:
        n0 = 10 ** (-sd / 10)
        y = s[:, None] + np.sqrt(n0) * z[None]                     # (M, G)
        L = c.demap(y[..., None], n0, probs=probs).reshape(c.M, z.size, c.q)
        sgn = 1 - 2 * lab[:, None, :]
        loss = np.logaddexp(0, -sgn * L) / np.log(2)               # (M, G, q)
        out.append(H - np.sum(p[:, None, None] * w[None, :, None] * loss))
    r = np.asarray(out)
    return r if np.ndim(snr_db) else float(r[0])
