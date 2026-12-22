"""Downlink multiple access with several antennas: rate splitting (RSMA), SDMA, NOMA and their limits.

Powered by JuliaSpace LLC.

A transmitter with ``n_tx`` antennas serves ``K`` single-antenna users, ``y_k = h_k^H x + w_k`` with unit
noise. One-layer rate splitting sends a common stream, decoded first by every user and then cancelled,
and one private stream per user::

    x = p_c s_c + sum_k p_k s_k
    R_c <= min_k log2(1 + |h_k^H p_c|^2 / (1 + sum_j |h_k^H p_j|^2))
    R_k  = log2(1 + |h_k^H p_k|^2 / (1 + sum_{j != k} |h_k^H p_j|^2))

The common rate is shared between the users as they like. SDMA (linear multi-user precoding) is the
case without a common stream; two-user NOMA (superposition coding with successive cancellation) the
case where one user gets nothing but the common stream. :func:`optimize_precoders` maximises the
weighted sum rate for any of them, with perfect channel knowledge at the transmitter or on average
over channel errors; :func:`dpc_sum_rate` is the capacity (dirty-paper coding) that bounds them all.

Sources: Y. Mao, B. Clerckx, V. O. K. Li, "Rate-splitting multiple access for downlink communication
systems: bridging, generalizing, and outperforming SDMA and NOMA", EURASIP J. Wireless Commun. Netw.
2018:133 (arXiv:1710.11018), whose two-user regions check the optimiser; H. Joudeh, B. Clerckx, "Sum-rate
maximization for linearly precoded downlink multiuser MISO systems with partial CSIT: a
rate-splitting approach", IEEE Trans. Commun. 64(11), 2016 (channel errors, degrees of freedom);
N. Jindal et al., "Sum power iterative water-filling for multi-antenna Gaussian broadcast channels",
IEEE Trans. Inf. Theory 51(4), 2005 (the dual uplink of the capacity).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SCHEMES = ("rsma", "sdma", "noma", "oma")


@dataclass
class PrecoderResult:
    """Precoders and rates (bits per second per hertz) of one downlink."""

    scheme: str
    precoders: np.ndarray = field(repr=False)      # (n_tx, 1 + K): common, then private streams
    common_rate: float
    private_rates: np.ndarray
    user_rates: np.ndarray                         # with the common rate shared to maximise the weighted sum
    order: tuple | None = None                     # NOMA: (user decoded first by all, other user)

    @property
    def sum_rate(self) -> float:
        return float(np.sum(self.user_rates))

    @property
    def common_power(self) -> float:
        """Fraction of the transmit power on the common stream."""
        p = np.sum(np.abs(self.precoders) ** 2, axis=0)
        return float(p[0] / p.sum())


def stream_rates(H, P):
    """Common and private rates ``(R_c (..., K), R_p (..., K))`` for channels ``H (..., K, n_tx)`` (rows ``h_k^H``)
    and precoders ``P (n_tx, 1 + K)``; ``R_c`` is what each user could decode of the common stream."""
    g = np.abs(np.asarray(H) @ P) ** 2                                 # (..., K, 1 + K)
    tot = g[..., 1:].sum(axis=-1)
    own = np.diagonal(g[..., 1:], axis1=-2, axis2=-1)
    return np.log2(1 + g[..., 0] / (1 + tot)), np.log2(1 + own / (1 + tot - own))


def _objective(H, P, u, uc, beta):
    """Smoothed weighted sum rate and its gradient with respect to ``conj(P)``; ``H (S, K, n_tx)``."""
    S, K, _ = H.shape
    A = H @ P                                                          # (S, K, 1 + K)
    g = np.abs(A) ** 2
    tot = 1 + g[..., 1:].sum(axis=-1)
    own = np.diagonal(g[..., 1:], axis1=1, axis2=2)
    Rc = np.mean(np.log2(tot + g[..., 0]) - np.log2(tot), axis=0)
    Rp = np.mean(np.log2(tot) - np.log2(tot - own), axis=0)
    m = Rc.min()
    w = np.exp(-beta * (Rc - m))
    f = uc * (m - math.log(w.sum() / K) / beta) + u @ Rp
    w = uc * w / w.sum()
    # d f / d g, then chain through g = |H P|^2
    D = np.zeros((S, K, 1 + K))
    c = 1 / (tot + g[..., 0])
    D[..., 0] = w * c
    D[..., 1:] = (w * (c - 1 / tot) + u * (1 / tot - 1 / (tot - own)))[..., None]
    k = np.arange(K)
    D[:, k, k + 1] += u / (tot - own)
    return f, np.einsum("ski,skj->ij", np.conj(H), D * A) / (S * math.log(2))


def _ascend(H, P, power, u, uc, mask, n_iter):
    """Gradient ascent on the power sphere (Barzilai-Borwein steps with backtracking)."""
    def proj(Q):
        Q = Q * mask
        return Q * math.sqrt(power / max(np.sum(np.abs(Q) ** 2), 1e-300))

    P = proj(P)
    for beta in (4.0, 16.0, 64.0, 512.0):
        f, G = _objective(H, P, u, uc, beta)
        step = 0.1 * power / max(np.linalg.norm(G) * math.sqrt(power), 1e-12)
        for _ in range(n_iter):
            ok = False
            for _ in range(25):
                Q = proj(P + step * G)
                fq, Gq = _objective(H, Q, u, uc, beta)
                if fq >= f - 1e-13:
                    ok = True
                    break
                step *= 0.3
            if not ok:
                break
            dP, dG = Q - P, (Gq - G) * mask
            gain = fq - f
            P, f, G = Q, fq, Gq
            den = abs(np.vdot(dP, dG).real)
            step = min(max(np.vdot(dP, dP).real / den if den > 1e-300 else 2 * step, 1e-6 * power), 1e6 * power)
            if gain < 1e-9 * max(abs(f), 1):
                break
    return P


def _initial(H, power, common):
    """Starting points: matched and regularised zero-forcing beams with several common-power shares."""
    K, N = H.shape
    mrt = np.conj(H).T / np.maximum(np.linalg.norm(H, axis=1), 1e-12)
    zf = np.conj(H).T @ np.linalg.inv(H @ np.conj(H).T + K / power * np.eye(K))
    zf = zf / np.maximum(np.linalg.norm(zf, axis=0), 1e-12)
    c = np.linalg.svd(H)[2][0].conj()[:, None]
    out = []
    for t in ((0.0,) if not common else (0.05, 0.5, 0.9)):
        for V in (mrt, zf):
            out.append(np.concatenate([math.sqrt(t) * c, math.sqrt((1 - t) / K) * V], axis=1))
    return out


def optimize_precoders(H, power: float, scheme: str = "rsma", weights=None, samples=None, n_iter: int = 150,
                       starts: int = 2, rng=None) -> PrecoderResult:
    """Precoders of the largest weighted sum rate for one downlink.

    ``H (K, n_tx)`` has rows ``h_k^H`` (noise power 1), ``power`` is the transmit power. ``samples (S, K, n_tx)``
    are channels consistent with an imperfect estimate ``H``: the precoders then maximise the average
    rates over them (the common stream must be decodable by every user on average). ``scheme`` is
    ``"rsma"``, ``"sdma"``, ``"noma"`` (two users, best decoding order) or ``"oma"`` (the best single user).
    ``starts`` random starting points are added to the structured ones; RSMA also starts from the SDMA and
    NOMA solutions, so it never returns less than either.
    """
    H = np.asarray(H, complex)
    K, N = H.shape
    X = H[None] if samples is None else np.asarray(samples, complex)
    u = np.ones(K) if weights is None else np.asarray(weights, float)
    rng = np.random.default_rng(rng)
    s = scheme.lower()
    if s not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")

    def result(P, order=None):
        Rc, Rp = stream_rates(X, P)
        rc, rp = float(np.min(np.mean(Rc, axis=0))), np.mean(Rp, axis=0)
        r = rp.copy()
        r[int(np.argmax(u)) if order is None else order[0]] += rc
        return PrecoderResult(s, P, rc, rp, r, order)

    def best(cands, order=None):
        return max((result(P, order) for P in cands), key=lambda q: float(u @ q.user_rates))

    if s == "oma":
        cands = []
        for k in range(K):
            P = np.zeros((N, 1 + K), complex)
            P[:, 1 + k] = math.sqrt(power) * np.conj(H[k]) / max(np.linalg.norm(H[k]), 1e-12)
            cands.append(P)
        return best(cands)
    if s == "noma":
        if K != 2:
            raise ValueError("this NOMA has two users")
        res = []
        for far in (0, 1):
            mask = np.ones((1, 3))
            mask[0, 1 + far] = 0
            c = [_ascend(X, P, power, u, u[far], mask, n_iter) for P in _starts(H, power, True, starts, rng)]
            res.append(best(c, (far, 1 - far)))
        return max(res, key=lambda q: float(u @ q.user_rates))
    common = s == "rsma"
    mask = np.ones((1, 1 + K))
    mask[0, 0] = float(common)
    init = _starts(H, power, common, starts, rng)
    if common:
        sd = optimize_precoders(H, power, "sdma", u, samples, n_iter, starts, rng).precoders
        known = [sd]
        init.append(sd + 1e-3 * init[0])                               # a little common power to start from
        if K == 2:
            known.append(optimize_precoders(H, power, "noma", u, samples, n_iter, starts, rng).precoders)
            init.append(known[-1])
    cands = [_ascend(X, P, power, u, float(u.max()) if common else 0.0, mask, n_iter) for P in init]
    return best(cands + (known if common else []))


def _starts(H, power, common, n, rng):
    K, N = H.shape
    out = _initial(H, power, common)
    for _ in range(n):
        out.append(rng.standard_normal((N, 1 + K)) + 1j * rng.standard_normal((N, 1 + K)))
    return out


def rate_region(H, power: float, scheme: str = "rsma", n_points: int = 11, **kw) -> np.ndarray:
    """Corner points ``(n, 2)`` of a two-user rate region, from weighted sums with weights swept from one user
    to the other; the region is their convex hull (time sharing) with the axes."""
    a = np.linspace(0.02, 0.98, n_points)
    return np.array([optimize_precoders(H, power, scheme, weights=(w, 1 - w), **kw).user_rates for w in a])


def simple_rate_splitting(H_est, power: float, alpha: float) -> np.ndarray:
    """The closed-form precoders of the degrees-of-freedom argument: private streams zero-forced on the
    estimate with power ``power^alpha``, the rest on a common stream towards all users."""
    H = np.asarray(H_est, complex)
    K, N = H.shape
    pp = min(power ** alpha, power) if alpha < 1 else power
    V = np.linalg.pinv(H)
    V = V / np.linalg.norm(V, axis=0)
    c = np.conj(H).sum(axis=0)
    c = c / np.linalg.norm(c)
    P = np.concatenate([np.zeros((N, 1)), math.sqrt(pp * (1.0 if alpha >= 1 else 0.5) / K) * V], axis=1).astype(complex)
    P[:, 0] = math.sqrt(max(power - np.sum(np.abs(P) ** 2), 0.0)) * c
    return P


def dpc_sum_rate(H, power: float, n_iter: int = 500) -> float:
    """Sum capacity of the broadcast channel (dirty-paper coding), from its dual uplink:
    ``max log2 det(I + sum_k q_k h_k h_k^H)`` over uplink powers ``q`` of sum ``power``."""
    H = np.asarray(H, complex)
    K, N = H.shape
    q = np.full(K, power / K)
    for _ in range(int(n_iter)):
        S = np.eye(N) + (np.conj(H).T * q) @ H
        g = np.real(np.einsum("ki,ik->k", H, np.linalg.solve(S, np.conj(H).T)))
        q = q * g
        q = q * power / q.sum()
    return float(np.linalg.slogdet(np.eye(N) + (np.conj(H).T * q) @ H)[1] / math.log(2))


# ------------------------------------------------------------------------------------- link level
@dataclass
class RSMALinkResult:
    """Coded downlink of :func:`run_precoded_downlink`."""

    throughput: float                  # decoded bits per symbol, all users
    bler_common: float
    bler_private: np.ndarray           # NaN for streams without a rate
    spectral_efficiency: float         # bits per symbol sent
    mcs: list = field(repr=False)      # (Qm, R) per stream, None if unused


def run_precoded_downlink(H, P, n_symbols: int = 1200, n_blocks: int = 20, margin_db: float = 2.0, H_design=None,
                          max_iter: int = 25, rng=None) -> RSMALinkResult:
    """Send LDPC-coded QAM streams through precoders ``P (n_tx, 1 + K)`` and decode them as each user would.

    Every stream gets the highest entry of the 64QAM MCS table whose Shannon rate is ``margin_db`` below its
    SINR (on ``H_design``, the transmitter's view; default ``H``); the common stream is set by its worst user.
    Each user decodes the common block, re-encodes and cancels it (nothing is cancelled if decoding
    fails), then decodes its private block. ``H`` is ``(K, n_tx)``, or ``(n_blocks, K, n_tx)`` for a new channel in
    each block.
    """
    from .modulation import demodulate, modulate
    from .sch import mcs, sch_decode, sch_encode, transport_block_size

    rng = np.random.default_rng(rng)
    H = np.asarray(H, complex)
    Hb = np.broadcast_to(H, (n_blocks,) + H.shape[-2:])
    D = (H if H.ndim == 2 else H[0]) if H_design is None else np.asarray(H_design, complex)
    K = Hb.shape[1]
    Rc, Rp = stream_rates(D, P)
    names = {2: "qpsk", 4: "16qam", 6: "64qam"}
    table = [mcs(i) for i in range(29)]

    def pick(rate):
        sinr = (2 ** rate - 1) * 10 ** (-margin_db / 10)
        ok = [(q, r) for q, r in table if q * float(r) <= math.log2(1 + sinr)]
        return max(ok, key=lambda t: t[0] * float(t[1])) if ok else None

    sel = [pick(float(Rc.min())) if np.any(P[:, 0]) else None] + [pick(float(r)) for r in Rp]
    size = [0 if m is None else transport_block_size(m[0], m[1], n_re=n_symbols) for m in sel]
    ok = np.zeros((1 + K, n_blocks), bool)
    for b in range(n_blocks):
        tb, x = [], np.zeros((1 + K, n_symbols), complex)
        for i, m in enumerate(sel):
            t = rng.integers(0, 2, size[i], dtype=np.int8)
            tb.append(t)
            if m is not None:
                x[i] = modulate(sch_encode(t, m[1], n_symbols * m[0], m[0]), names[m[0]])
        A = Hb[b] @ P                                                   # (K, 1 + K)
        act = np.array([m is not None for m in sel])
        good = True
        for k in range(K):
            w = (rng.standard_normal(n_symbols) + 1j * rng.standard_normal(n_symbols)) / math.sqrt(2)
            y = A[k] @ x + w
            intf = 1 + np.sum(np.abs(A[k, 1:]) ** 2 * act[1:])
            if act[0]:
                llr = demodulate(y / A[k, 0], names[sel[0][0]], intf / abs(A[k, 0]) ** 2, "maxlog")
                dec = bool(sch_decode(llr[None], size[0], sel[0][1], sel[0][0], max_iter=max_iter).tb_ok[0])
                good &= dec
                if dec:
                    y = y - A[k, 0] * x[0]
                else:
                    intf = intf + abs(A[k, 0]) ** 2
            if act[1 + k]:
                a = A[k, 1 + k]
                llr = demodulate(y / a, names[sel[1 + k][0]], (intf - abs(a) ** 2) / abs(a) ** 2, "maxlog")
                ok[1 + k, b] = sch_decode(llr[None], size[1 + k], sel[1 + k][1], sel[1 + k][0], max_iter=max_iter).tb_ok[0]
        ok[0, b] = good and act[0]
    size = np.asarray(size)
    return RSMALinkResult(float(np.sum(size * ok.mean(axis=1)) / n_symbols), float(1 - ok[0].mean()) if act[0] else math.nan,
                          np.where(act[1:], 1 - ok[1:].mean(axis=1), np.nan), float(size.sum() / n_symbols), sel)
