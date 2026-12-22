"""Sparse code multiple access (SCMA): codebooks, message passing, distances and error bounds.

Powered by JuliaSpace LLC.

``J`` users share ``K`` resource elements. User ``j`` maps ``log2 M`` bits to one of ``M`` codewords
that are non-zero on a few resources only, so each resource sees few users and a message-passing
detector (:func:`mpa_detect`) separates more users than resources (6 on 4: 150 % load).

``y_k = sum_j h_kj x_kj(m_j) + w_k``, with ``w`` of variance ``n0`` per resource and codewords of unit mean
energy per user, so ``Eb / N0 = 1 / (log2(M) n0)`` per user.

Sources:

* H. Nikopour, H. Baligh, "Sparse code multiple access", IEEE PIMRC 2013 (the scheme);
* C.-H. Huang, B.-Y. Su, C.-P. Su, "Downlink SCMA codebook design with low error rate by maximizing
  minimum Euclidean distance of superimposed codewords", IEEE Trans. Veh. Technol. 71(5), 2022
  (arXiv:2101.03355): the two codebook collections of Appendices B and C, with minimum distances 1.17
  and 1.30, and the error rates that check the detector here (its Fig. 11).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# first two codewords (rows: the two used resources) of each user; the other two are their negatives
_HUANG_B = [((0, 1), [[-.9643, -.2562 - .0664j], [-.0698 - .2553j, .4795 + .8367j]]),
            ((2, 3), [[-.3519 + .8978j, -.0317 + .2628j], [-.2121 - .1584j, .6031 + .7525j]]),
            ((0, 2), [[-.2821 + .8866j, -.1631 + .3284j], [-.3653 + .0320j, .9284 + .0609j]]),
            ((1, 3), [[-.9095 + .1960j, -.3660 + .0218j], [-.1543 + .3326j, .5154 - .7746j]]),
            ((0, 3), [[-.4802 - .8223j, -.2646 - .1522j], [-.2843 - .1112j, .9420 - .1395j]]),
            ((1, 2), [[-.4747 + .8255j, -.0006 + .3052j], [-.0452 - .3019j, .5903 + .7472j]])]
_HUANG_C = [((0, 1), [[-.4969, -.5790 - .0043j], [.2516 + .8044j, -.7819 - .3102j]]),
            ((2, 3), [[.3036 - .2955j, .7086 - .5300j], [.6048 + .7008j, -.3028 - .2982j]]),
            ((0, 2), [[.1787 - .7137j, .8996 - .3570j], [-.5264 - .0696j, .4898 - .0103j]]),
            ((1, 3), [[-.5491 + .0077j, .5034 + .0712j], [.3049 - .8077j, .7996 - .2351j]]),
            ((0, 3), [[.2927 + .8221j, -.7798 - .2581j], [-.5292 - .0245j, -.5316 - .0226j]]),
            ((1, 2), [[.4950 - .4726j, .5690 - .5140j], [.4539 + .5691j, -.4126 - .4934j]])]


@dataclass
class SCMACodebook:
    """Codewords ``(J, M, K)`` of ``J`` users on ``K`` resources (unit mean energy per user)."""

    codewords: np.ndarray
    name: str = "custom"

    def __post_init__(self):
        c = np.asarray(self.codewords, complex)
        if c.ndim != 3 or c.shape[1] & (c.shape[1] - 1) or c.shape[1] < 2:
            raise ValueError("codewords must be (users, M, resources) with M a power of two")
        e = np.mean(np.sum(np.abs(c) ** 2, axis=2))
        self.codewords = c / math.sqrt(e)
        #: factor graph ``(K, J)``: which user is present on which resource
        self.graph = np.any(np.abs(self.codewords) > 0, axis=1).T

    @property
    def n_users(self) -> int:
        return self.codewords.shape[0]

    @property
    def M(self) -> int:
        return self.codewords.shape[1]

    @property
    def bits(self) -> int:
        return int(math.log2(self.M))

    @property
    def n_resources(self) -> int:
        return self.codewords.shape[2]

    @property
    def load(self) -> float:
        """Users per resource (1.5 = 150 %)."""
        return self.n_users / self.n_resources

    @property
    def labels(self) -> np.ndarray:
        """Bits of each codeword ``(M, log2 M)``, most significant first."""
        q = self.bits
        return ((np.arange(self.M)[:, None] >> np.arange(q - 1, -1, -1)) & 1).astype(np.int8)

    def superpositions(self) -> np.ndarray:
        """All ``M^J`` sums ``(M^J, K)``; user 0 varies slowest."""
        s = np.zeros((1, self.n_resources), complex)
        for c in self.codewords:
            s = (s[:, None, :] + c[None, :, :]).reshape(-1, self.n_resources)
        return s

    def min_distance(self) -> float:
        """Minimum Euclidean distance between superimposed codewords (no fading)."""
        return math.sqrt(float(self._pairs()[0]))

    def _pairs(self, chunk: int = 512):
        s = self.superpositions()
        if len(s) > 1 << 14:
            raise ValueError("too many superpositions for an exhaustive search")
        v = np.concatenate([s.real, s.imag], axis=1)
        e = np.sum(v ** 2, axis=1)
        best = np.inf
        for a in range(0, len(s), chunk):
            d = e[a:a + chunk, None] + e[None, :] - 2 * v[a:a + chunk] @ v.T
            d[np.arange(d.shape[0]), a + np.arange(d.shape[0])] = np.inf
            best = min(best, d.min())
        return max(float(best), 0.0), v, e

    def ber_bound(self, ebno_db) -> np.ndarray:
        """Union bound on the bit error rate of maximum-likelihood detection in AWGN (tight at high SNR)."""
        from .metrics import _q

        _, v, e = self._pairs()
        n = len(e)
        idx = np.arange(n)
        bits = ((idx[:, None] >> np.arange(self.n_users * self.bits)) & 1).astype(np.float64)
        w = bits.sum(1)
        eb = np.atleast_1d(np.asarray(ebno_db, float))
        n0 = 10 ** (-eb / 10) / self.bits
        out = np.zeros(eb.size)
        far = 40.0 * n0.max()                                # Q(sqrt(20)) < 4e-6 of the first terms
        for a in range(0, n, 512):
            d = np.maximum(e[a:a + 512, None] + e[None, :] - 2 * v[a:a + 512] @ v.T, 0)
            ham = w[a:a + 512, None] + w[None, :] - 2 * bits[a:a + 512] @ bits.T
            m = (ham > 0) & (d < max(far, 16.0))
            dd, hh = d[m], ham[m]
            for i, nn in enumerate(n0):
                out[i] += np.sum(hh * _q(np.sqrt(dd / (2 * nn))))
        return out / (n * self.n_users * self.bits)

    def encode(self, bits) -> np.ndarray:
        """Codewords ``(..., J, K)`` of bits ``(..., J, log2 M)``."""
        b = np.asarray(bits).astype(int)
        i = b @ (1 << np.arange(self.bits - 1, -1, -1))
        return self.codewords[np.arange(self.n_users), i]


def scma_codebook(name: str = "huang-c") -> SCMACodebook:
    """A published 6-user, 4-resource, 4-point collection: ``"huang-b"`` or ``"huang-c"`` (Huang et al.,
    Appendices B and C, minimum distances 1.17 and 1.30). For others, build a :class:`SCMACodebook`."""
    k = name.lower()
    c = np.zeros((6, 4, 4), complex)
    if k in ("huang-b", "huang-c"):
        for j, (res, v) in enumerate(_HUANG_B if k == "huang-b" else _HUANG_C):
            v = np.asarray(v)                                         # (2 resources, 2 codewords)
            full = np.stack([v[:, 0], v[:, 1], -v[:, 1], -v[:, 0]])
            c[j][:, list(res)] = full
    else:
        raise ValueError("unknown codebook: 'huang-b' or 'huang-c'")
    return SCMACodebook(c, k)


def _lse(a, axis, maxlog):
    m = np.max(a, axis=axis, keepdims=True)
    if maxlog:
        return np.squeeze(m, axis)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def mpa_detect(y, codebook: SCMACodebook, n0, h=None, n_iter: int = 8, prior=None, method: str = "exact") -> np.ndarray:
    """Message-passing detection: bit LLRs ``(n, J, log2 M)``, ``ln P(0) / P(1)``.

    ``y`` is ``(n, K)``; ``h`` the channel, broadcast to ``(n, K, J)`` (default 1); ``n0`` a scalar or ``(n,)``.
    ``prior`` are a-priori bit LLRs of the same shape as the output, for iterative receivers (the
    output then includes them). ``method``: ``"exact"`` (sum-product in the log domain) or ``"maxlog"``.
    """
    cb = codebook
    y = np.atleast_2d(np.asarray(y, complex))
    n, K = y.shape
    J, M, maxlog = cb.n_users, cb.M, method == "maxlog"
    if method not in ("exact", "maxlog"):
        raise ValueError("method must be 'exact' or 'maxlog'")
    n0 = np.broadcast_to(np.asarray(n0, float), (n,))
    H = np.ones((1, K, J)) if h is None else np.asarray(h)
    H = np.broadcast_to(H, (n, K, J))
    lab = cb.labels
    pr = np.zeros((n, J, M))
    if prior is not None:
        pr = 0.5 * np.asarray(prior, float) @ (1 - 2.0 * lab.T)
    users = [np.flatnonzero(cb.graph[k]) for k in range(K)]
    logp = []
    for k in range(K):
        s = np.zeros((n,) + (1,) * len(users[k]), complex)
        for i, j in enumerate(users[k]):
            shp = [n] + [1] * len(users[k])
            shp[i + 1] = M
            s = s + (H[:, k, j, None] * cb.codewords[j, :, k]).reshape(shp)
        yk = y[:, k].reshape((n,) + (1,) * len(users[k]))
        logp.append(-np.abs(yk - s) ** 2 / n0.reshape((n,) + (1,) * len(users[k])))
    r2u = np.zeros((n, K, J, M))
    for _ in range(max(1, int(n_iter))):
        tot = pr + r2u.sum(axis=1)                                      # (n, J, M)
        for k in range(K):
            u = users[k]
            u2r = tot[:, u] - r2u[:, k, u]                              # flooding: last round's messages
            u2r = u2r - u2r.max(axis=2, keepdims=True)
            full = logp[k]
            for i in range(len(u)):
                shp = [n] + [1] * len(u)
                shp[i + 1] = M
                full = full + u2r[:, i].reshape(shp)
            for i, j in enumerate(u):
                m = np.moveaxis(full, i + 1, 1).reshape(n, M, -1)
                r2u[:, k, j] = _lse(m, 2, maxlog) - u2r[:, i]
    tot = pr + r2u.sum(axis=1)
    out = np.empty((n, J, cb.bits))
    for q in range(cb.bits):
        out[:, :, q] = _lse(tot[:, :, lab[:, q] == 0], 2, maxlog) - _lse(tot[:, :, lab[:, q] == 1], 2, maxlog)
    return out


def ml_detect_scma(y, codebook: SCMACodebook, n0) -> np.ndarray:
    """Exact bit LLRs in AWGN by enumerating all ``M^J`` superpositions (a check on :func:`mpa_detect`)."""
    cb = codebook
    s = cb.superpositions()
    y = np.atleast_2d(np.asarray(y, complex))
    q = cb.n_users * cb.bits
    bits = ((np.arange(len(s))[:, None] >> np.arange(q - 1, -1, -1)) & 1).astype(bool)
    m = -np.sum(np.abs(y[:, None, :] - s[None]) ** 2, axis=2) / n0
    out = np.stack([_lse(m[:, ~bits[:, i]], 1, False) - _lse(m[:, bits[:, i]], 1, False) for i in range(q)], axis=1)
    return out.reshape(len(y), cb.n_users, cb.bits)


@dataclass
class SCMAResult:
    """Error rates of :func:`run_scma`."""

    ebno_db: np.ndarray
    ber: np.ndarray
    ser: np.ndarray
    ber_per_user: np.ndarray = field(repr=False)     # (n_snr, J)
    bler: np.ndarray | None = None                   # coded runs only
    n_bits: np.ndarray | None = None


def run_scma(codebook="huang-c", ebno_db=(4, 6, 8, 10), channel: str = "awgn", n_words: int = 20000, n_iter: int = 8,
             method: str = "exact", code_rate=None, tbs: int = 240, n_blocks: int = 50, max_iter: int = 20,
             target_errors: int | None = None, rng=None) -> SCMAResult:
    """SCMA error rates on ``"awgn"``, ``"downlink"`` (one Rayleigh gain per resource, shared by the users) or
    ``"uplink"`` (independent Rayleigh gains per user and resource) channels.

    Uncoded by default: ``n_words`` codewords per user (stopping early after ``target_errors`` bit
    errors). With ``code_rate``, each user sends ``n_blocks`` LDPC transport blocks of ``tbs`` bits and
    ``ebno_db`` counts information bits. The receiver knows the channel.
    """
    cb = scma_codebook(codebook) if isinstance(codebook, str) else codebook
    rng = np.random.default_rng(rng)
    if channel not in ("awgn", "downlink", "uplink"):
        raise ValueError("channel must be 'awgn', 'downlink' or 'uplink'")
    eb = np.atleast_1d(np.asarray(ebno_db, float))
    J, K, q = cb.n_users, cb.n_resources, cb.bits
    ber, ser, per, nb = np.zeros(eb.size), np.zeros(eb.size), np.zeros((eb.size, J)), np.zeros(eb.size, int)
    bler = None if code_rate is None else np.zeros(eb.size)

    def detect(b, n0):
        n = b.shape[0]
        if channel == "awgn":
            h = np.ones((1, K, J))
        else:
            sh = (n, K, 1 if channel == "downlink" else J)
            h = (rng.standard_normal(sh) + 1j * rng.standard_normal(sh)) / math.sqrt(2)
        y = np.sum(h * np.swapaxes(cb.encode(b), 1, 2), axis=2)
        y = y + math.sqrt(n0 / 2) * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
        return mpa_detect(y, cb, n0, h, n_iter, None, method)

    for i, e in enumerate(eb):
        err, werr, n = np.zeros(J), 0, 0
        if code_rate is None:
            n0 = 10 ** (-e / 10) / q
            while n < n_words and (target_errors is None or err.sum() < target_errors):
                m = min(4096, n_words - n)
                b = rng.integers(0, 2, (m, J, q), dtype=np.int8)
                w = (detect(b, n0) < 0) != b
                err += w.sum(axis=(0, 2))
                werr += int(w.any(axis=2).sum())
                n += m
        else:
            from fractions import Fraction

            from .sch import sch_decode, sch_encode

            R = Fraction(code_rate).limit_denominator(1024)
            n0 = 10 ** (-e / 10) / (q * float(R))
            G = int(math.ceil(tbs / R / q)) * q
            tb = rng.integers(0, 2, (n_blocks * J, tbs), dtype=np.int8)
            cw = np.stack([sch_encode(t, R, G, q) for t in tb]).reshape(n_blocks, J, G // q, q)
            b = np.swapaxes(cw, 1, 2).reshape(-1, J, q)
            llr = np.concatenate([detect(b[a:a + 4096], n0) for a in range(0, len(b), 4096)])
            w = (llr < 0) != b
            err, werr, n = w.sum(axis=(0, 2)).astype(float), int(w.any(axis=2).sum()), len(b)
            llr = np.swapaxes(llr.reshape(n_blocks, G // q, J, q), 1, 2).reshape(n_blocks * J, G)
            bler[i] = 1 - np.mean(sch_decode(llr, tbs, R, q, max_iter=max_iter).tb_ok)
        per[i], ber[i], ser[i], nb[i] = err / (n * q), err.sum() / (n * q * J), werr / (n * J), n * q * J
    return SCMAResult(eb, ber, ser, per, bler, nb)
