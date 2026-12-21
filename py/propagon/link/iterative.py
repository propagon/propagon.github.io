"""Iterative MIMO receivers (Link 3.3): EP and MMSE-PIC detection, priors, IDD.

For ``y = H x + n`` on each resource element (``n_rx`` antennas, ``n_streams`` unit-energy
symbols, complex noise of variance ``n0`` per antenna) the detectors here return LLRs
``ln P(b=0)/P(b=1)`` of shape ``(n_re, n_streams, bits per symbol)``, as
:func:`propagon.link.detect` does:

* :func:`ep_detect` - expectation propagation (Cespedes, Olmos, Sanchez-Fernandez and
  Santamaria, IEEE Trans. Commun. 2014) on the real-valued model: each real symbol gets a
  Gaussian approximation whose mean and variance are matched, with damping ``beta``, to its
  posterior on the PAM levels.  LLRs come from the final cavity (extrinsic)
  Gaussians.  QAM only.
* :func:`mmse_pic_detect` - soft-input soft-output MMSE with parallel interference
  cancellation (Studer, Fateh and Seethaler, IEEE JSSC 2011).  Prior LLRs give soft symbols
  and their variances; each stream sees the others cancelled and an MMSE filter on the rest.
  One inverse per resource element (Sherman-Morrison gives every stream's filter from it).
  ``n_iter > 1`` repeats the detector with its own a-posteriori LLRs as the new prior.  The
  demapper works on the a-posteriori symbol logits (prior included, also inside max-log); the
  output is extrinsic: that minus the prior.  With no prior it is soft-output LMMSE.
* :func:`ml_detect` - maximum likelihood with bit priors, max-log or exact.

Priors on bits turn into symbol logits with :func:`symbol_logits`; :func:`soft_symbols`
gives the mean and variance; :func:`logits_to_llr` turns symbol logits back into bit LLRs.

Iterative detection and decoding (IDD, Hochwald and ten Brink 2003): :class:`LDPCBlock` is
one rate-matched 5G LDPC code block (TS 38.212 base graphs, one code block, no CRC) with a
soft-in soft-out layered decoder that returns a-posteriori LLRs of every transmitted bit and
its check-to-variable messages, so that the decoder state carries over between IDD
iterations (the non-resetting decoder of Sun, Wu, Yang and Ueng 2015).  :func:`idd_receive`
runs LMMSE detection, then ``n_idd - 1`` rounds of MMSE-PIC with the decoder's LLRs as prior
(a-posteriori by default, or extrinsic), then the final decoding.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .ldpc import _check_update, _graph, ldpc_encode, ldpc_rate_match, ldpc_rate_recover, \
    ldpc_segmentation
from .modulation import bits_per_symbol, constellation, modulate, scheme_name

LLR_CLIP = 40.0


# --- symbols and priors ---------------------------------------------------------------------
def points(scheme: str):
    """Constellation points ``(M,)`` and labels ``(M, q)`` (int8, MSB first)."""
    sch = scheme_name(scheme)
    if sch == "pi/2-bpsk":
        raise ValueError("pi/2-BPSK changes with the symbol index; use BPSK or QAM here")
    pts, lab = constellation(sch)
    q = bits_per_symbol(sch)
    return np.asarray(pts, complex), np.asarray(lab, np.int8).reshape(-1, q)


def symbol_logits(prior, scheme: str) -> np.ndarray:
    """Bit priors ``(..., q)`` (LLR ``ln P0/P1``) to symbol logits ``(..., M)`` (up to a constant)."""
    _, lab = points(scheme)
    L = np.asarray(prior, float)
    # log P(b) = -softplus(-L) for b = 0 and -softplus(L) for b = 1
    lp0 = -np.logaddexp(0.0, -L)
    lp1 = -np.logaddexp(0.0, L)
    return np.where(lab.astype(bool), lp1[..., None, :], lp0[..., None, :]).sum(-1)


def soft_symbols(logits, scheme: str):
    """Mean ``E[x]`` and variance ``E|x - E[x]|^2`` of the symbol under ``logits (..., M)``."""
    pts, _ = points(scheme)
    lg = np.asarray(logits, float)
    p = np.exp(lg - lg.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    m = p @ pts
    v = p @ (np.abs(pts) ** 2) - np.abs(m) ** 2
    return m, np.maximum(v, 0.0)


def logits_to_llr(logits, scheme: str, method: str = "maxlog") -> np.ndarray:
    """Symbol logits ``(..., M)`` to bit LLRs ``(..., q)`` (``"maxlog"`` or ``"exact"``)."""
    _, lab = points(scheme)
    lg = np.asarray(logits, float)
    q = lab.shape[1]
    out = np.empty(lg.shape[:-1] + (q,))
    for b in range(q):
        one = lab[:, b].astype(bool)
        if method == "maxlog":
            out[..., b] = lg[..., ~one].max(-1) - lg[..., one].max(-1)
        elif method in ("exact", "app"):
            out[..., b] = _lse(lg[..., ~one]) - _lse(lg[..., one])
        else:
            raise ValueError("method must be 'maxlog' or 'exact'")
    return out


def _lse(a, axis=-1):
    m = a.max(axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.log(np.exp(a - m).sum(axis)) + np.squeeze(m, axis)


def _prep(y, H, n0):
    y = np.asarray(y, complex)
    H = np.asarray(H, complex)
    if y.ndim == 1:
        y = y[:, None]
    if H.ndim == 2:
        H = H[..., None]
    n, R, U = H.shape
    if y.shape != (n, R):
        raise ValueError(f"y must be ({n}, {R}) for H of shape {H.shape}")
    n0 = np.maximum(np.broadcast_to(np.asarray(n0, float), (n,)).astype(float), 1e-30)
    return y, H, n0


# --- maximum likelihood with priors ---------------------------------------------------------
def ml_detect(y, H, n0, scheme: str, prior=None, method: str = "maxlog",
              max_hypotheses: int = 1 << 16) -> np.ndarray:
    """ML LLRs ``(n, U, q)`` with optional bit priors ``(n, U, q)``; ``method`` maxlog or exact.

    The output is a-posteriori minus prior (extrinsic), so with ``prior=None`` it equals
    :func:`propagon.link.detect` with ``method="ml"``.
    """
    y, H, n0 = _prep(y, H, n0)
    n, R, U = H.shape
    pts, lab = points(scheme)
    M, q = lab.shape
    nh = M ** U
    if nh > max_hypotheses:
        raise ValueError(f"ML over {nh} hypotheses: raise max_hypotheses")
    idx = np.array(list(itertools.product(range(M), repeat=U)))
    X = pts[idx]
    lg = None if prior is None else symbol_logits(np.asarray(prior, float).reshape(n, U, q), scheme)
    out = np.empty((n, U, q))
    step = max(1, (1 << 21) // max(1, R * nh))
    for a in range(0, n, step):
        b = min(n, a + step)
        e = y[a:b, :, None] - H[a:b] @ X.T
        s = -np.sum(e.real ** 2 + e.imag ** 2, axis=1) / n0[a:b, None]            # (m, nh)
        if lg is not None:
            s = s + sum(lg[a:b, u][:, idx[:, u]] for u in range(U))
        s = s.reshape((b - a,) + (M,) * U)
        for u in range(U):
            axes = tuple(1 + w for w in range(U) if w != u)
            if not axes:
                mu = s
            elif method == "maxlog":
                mu = s.max(axis=axes)
            else:
                mu = _lse(np.moveaxis(s, 1 + u, -1).reshape(b - a, -1, M), axis=1)
            llr = logits_to_llr(mu, scheme, "maxlog" if method == "maxlog" else "exact")
            if prior is not None:
                llr = llr - np.asarray(prior, float).reshape(n, U, q)[a:b, u]
            out[a:b, u] = llr
    return out


# --- expectation propagation ----------------------------------------------------------------
def _pam(scheme):
    pts, lab = points(scheme)
    ui, uq = np.unique(np.round(pts.real, 12)), np.unique(np.round(pts.imag, 12))
    if ui.size * uq.size != pts.size or ui.size < 2 or uq.size < 2:
        raise ValueError("EP detection needs a QAM constellation (a grid of points)")
    return pts, lab, ui, uq


def ep_detect(y, H, n0, scheme: str, n_iter: int = 10, beta: float = 0.9, method: str = "maxlog",
              return_symbols: bool = False, prior_var: float | None = None, eps: float = 1e-12):
    """Expectation propagation LLRs ``(n, U, q)`` (or symbol logits ``(n, U, M)``).

    ``n_iter`` cavity computations (``n_iter - 1`` updates); each update keeps the fraction
    ``beta`` of the old precision and mean (0 = no damping); updates that would give a negative
    precision are skipped.  ``prior_var`` is the starting variance of each real symbol (default
    its energy, ``1/2`` per dimension for unit-energy QAM).  ``method`` turns symbol logits into bit LLRs (maxlog or exact).
    """
    y, H, n0 = _prep(y, H, n0)
    n, R, U = H.shape
    pts, lab, ui, uq = _pam(scheme)
    # real-valued model: x_r = [Re x; Im x], noise variance n0 / 2 per dimension
    Hr = np.block([[H.real, -H.imag], [H.imag, H.real]])                     # (n, 2R, 2U)
    yr = np.concatenate([y.real, y.imag], axis=1)
    s2 = (n0 / 2.0)[:, None]
    A = np.swapaxes(Hr, 1, 2) @ Hr / s2[..., None]                            # (n, 2U, 2U)
    b = np.einsum("nru,nr->nu", Hr, yr) / s2
    lev = [ui] * U + [uq] * U
    es = ([np.mean(ui ** 2)] * U + [np.mean(uq ** 2)] * U) if prior_var is None else [float(prior_var)] * (2 * U)
    lam = np.broadcast_to(1.0 / np.asarray(es), (n, 2 * U)).copy()
    gam = np.zeros((n, 2 * U))
    eye = np.eye(2 * U)
    for it in range(max(1, int(n_iter))):
        S = np.linalg.inv(A + lam[:, :, None] * eye)
        mu = np.einsum("nij,nj->ni", S, b + gam)
        d = np.clip(np.diagonal(S, axis1=1, axis2=2), eps, None)
        h2 = np.maximum(1.0 / (1.0 / d - lam), eps)                             # cavity variance
        t = h2 * (mu / d - gam)                                                 # cavity mean
        if it == int(n_iter) - 1:
            break
        m = np.empty_like(t)
        v = np.empty_like(t)
        for j in range(2 * U):
            L = lev[j]
            e = -(L[None, :] - t[:, j, None]) ** 2 / (2 * h2[:, j, None])
            p = np.exp(e - e.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            m[:, j] = p @ L
            v[:, j] = np.maximum(p @ (L ** 2) - m[:, j] ** 2, eps)
        lam_n = 1.0 / v - 1.0 / h2
        gam_n = m / v - t / h2
        ok = lam_n >= 0
        lam = np.where(ok, (1 - beta) * lam_n + beta * lam, lam)
        gam = np.where(ok, (1 - beta) * gam_n + beta * gam, gam)
    ti, tq = t[:, :U], t[:, U:]
    hi, hq = h2[:, :U], h2[:, U:]
    lg = (-(pts.real[None, None, :] - ti[..., None]) ** 2 / (2 * hi[..., None])
          - (pts.imag[None, None, :] - tq[..., None]) ** 2 / (2 * hq[..., None]))  # (n, U, M)
    if return_symbols:
        return lg
    return logits_to_llr(lg, scheme, method)


# --- MMSE parallel interference cancellation ------------------------------------------------
def mmse_pic_detect(y, H, n0, scheme: str, prior=None, n_iter: int = 1, method: str = "maxlog",
                    return_symbols: bool = False):
    """SISO MMSE-PIC LLRs ``(n, U, q)`` (extrinsic) from bit priors ``(n, U, q)`` or none.

    ``return_symbols`` gives the equalised symbols and their noise variances ``(n, U)`` of the
    last iteration instead.
    """
    y, H, n0 = _prep(y, H, n0)
    n, R, U = H.shape
    pts, lab = points(scheme)
    q = lab.shape[1]
    La = np.zeros((n, U, q)) if prior is None else np.asarray(prior, float).reshape(n, U, q)
    Hh = np.conj(np.swapaxes(H, 1, 2))
    eyeR = np.eye(R)
    for it in range(max(1, int(n_iter))):
        xm, ev = soft_symbols(symbol_logits(La, scheme), scheme)                # (n, U)
        C = (H * ev[:, None, :]) @ Hh + n0[:, None, None] * eyeR                # (n, R, R)
        Ci_H = np.linalg.solve(C, H)                                           # (n, R, U)
        a = np.real(np.einsum("nru,nru->nu", np.conj(H), Ci_H))                 # h^H C^-1 h
        g = 1.0 + (1.0 - ev) * a
        mu = np.clip(a / g, 1e-12, 1.0 - 1e-12)                                 # w^H h
        r = y - np.einsum("nru,nu->nr", H, xm)                                  # y - H xbar
        z = np.einsum("nru,nr->nu", np.conj(Ci_H), r) / g + mu * xm             # w^H (r + h_u xbar_u)
        xh = z / mu
        var = (1.0 - mu) / mu
        lg = -np.abs(xh[..., None] - pts) ** 2 / var[..., None]                 # (n, U, M)
        Le = logits_to_llr(lg + symbol_logits(La, scheme), scheme, method) - La
        if it < int(n_iter) - 1:
            La = Le + La
    if return_symbols:
        return xh, var
    return Le


# --- IDD ------------------------------------------------------------------------------------
@dataclass
class LDPCBlock:
    """One 5G LDPC code block of ``k`` information bits rate-matched to ``e`` bits (``qm`` per
    symbol): base graph from :func:`propagon.link.base_graph`, no CRC, redundancy version 0."""

    k: int
    e: int
    qm: int
    bg: int
    Z: int
    n_filler: int
    K: int
    N: int

    @property
    def rate(self) -> float:
        return self.k / self.e

    def encode(self, bits) -> np.ndarray:
        b = np.asarray(bits).astype(np.int8)
        lead = b.shape[:-1]
        c = np.zeros(lead + (self.K,), np.int8)
        c[..., :self.k] = b
        d = ldpc_encode(c, self.bg, self.Z)
        return ldpc_rate_match(d, self.e, 0, self.qm, self.bg, self.Z, self.n_filler)

    def decode(self, llr, n_iter: int = 12, state=None, algorithm: str = "bp", alpha: float = 0.75,
               beta: float = 0.5):
        """Soft-in soft-out decoding of channel LLRs ``(..., e)``.

        Returns ``(llr_out (..., e), info_llr (..., k), state)``: a-posteriori LLRs of the
        transmitted bits, of the information bits, and the check-to-variable messages to pass
        as ``state`` to the next call (``None`` starts from zero).
        """
        f = np.asarray(llr, float)
        lead = f.shape[:-1]
        f = f.reshape(-1, self.e)
        n = f.shape[0]
        g = _graph(self.bg, self.Z)
        Z = self.Z
        y = ldpc_rate_recover(np.clip(f, -LLR_CLIP, LLR_CLIP), 0, self.qm, self.bg, Z, self.n_filler)
        dtype = np.float64 if algorithm == "bp" else np.float32
        L0 = np.zeros((g.cols * Z, n), dtype)
        L0[2 * Z:] = y.T
        ptr = g.row_ptr
        R = np.zeros((ptr[-1], Z, n), dtype) if state is None else np.asarray(state, dtype).reshape(ptr[-1], Z, n)
        # start from the channel plus the incoming check messages (non-resetting decoder)
        L = L0.copy()
        np.add.at(L, g.var_idx.reshape(-1), R.reshape(-1, n))
        for _ in range(int(n_iter)):
            for i in range(g.rows):
                e0, e1 = ptr[i], ptr[i + 1]
                idx = g.var_idx[e0:e1]
                Q = L[idx] - R[e0:e1]
                Rn = _check_update(Q, algorithm, alpha, beta)
                L[idx] = Q + Rn
                R[e0:e1] = Rn
        L = np.clip(L.astype(np.float64), -1e4, 1e4)
        d = L[2 * Z:].T
        out = ldpc_rate_match(d, self.e, 0, self.qm, self.bg, Z, self.n_filler)
        info = L[:self.k].T
        return out.reshape(lead + (self.e,)), info.reshape(lead + (self.k,)), R


def ldpc_block(k: int, e: int, qm: int, bg: int | None = None) -> LDPCBlock:
    """An :class:`LDPCBlock` for ``k`` information bits on ``e`` coded bits."""
    from .sch import base_graph
    k, e, qm = int(k), int(e), int(qm)
    if e % qm:
        raise ValueError("e must be a multiple of qm")
    bg = base_graph(k, k / e) if bg is None else int(bg)
    seg = ldpc_segmentation(k, bg)
    if seg["C"] != 1:
        raise ValueError("k is too large for one code block")
    return LDPCBlock(k, e, qm, bg, seg["Z"], seg["n_filler"], seg["K"], seg["N"])


def idd_receive(y, H, n0, scheme: str, code: LDPCBlock, n_idd: int = 3, n_bp: int = 12,
                feedback: str = "aposteriori", reset: bool = False, algorithm: str = "bp",
                first: str = "lmmse", method: str = "maxlog"):
    """Iterative detection and decoding of one code block per stream.

    ``y`` ``(B, n_re, R)``, ``H`` ``(B, n_re, R, U)``, noise ``n0`` (scalar or ``(B,)``); stream
    ``u`` of block ``b`` carries one codeword of ``code`` (``code.e = n_re * q`` bits, symbol by
    symbol, most significant bit first).  Returns ``(bits (B, U, k), llr (B, U, k))``.

    ``n_idd`` detector passes; the first is ``first`` (``"lmmse"`` or ``"ep"``), the rest
    MMSE-PIC with the decoder's ``feedback`` (``"aposteriori"`` or ``"extrinsic"``) LLRs as
    prior.  The decoder keeps its check messages between passes unless ``reset``.
    """
    y = np.asarray(y, complex)
    H = np.asarray(H, complex)
    B, n_re, R = y.shape
    U = H.shape[-1]
    q = bits_per_symbol(scheme)
    if n_re * q != code.e:
        raise ValueError(f"{n_re} symbols x {q} bits != code.e = {code.e}")
    n0b = np.broadcast_to(np.asarray(n0, float), (B,))
    n0re = np.repeat(n0b, n_re)
    yf, Hf = y.reshape(B * n_re, R), H.reshape(B * n_re, R, U)

    def to_cw(llr):            # (B n_re, U, q) -> (B, U, e)
        return llr.reshape(B, n_re, U, q).transpose(0, 2, 1, 3).reshape(B, U, code.e)

    def to_re(llr):            # (B, U, e) -> (B n_re, U, q)
        return llr.reshape(B, U, n_re, q).transpose(0, 2, 1, 3).reshape(B * n_re, U, q)

    if first == "ep":
        Ldet = ep_detect(yf, Hf, n0re, scheme, method=method)
    else:
        Ldet = mmse_pic_detect(yf, Hf, n0re, scheme, None, method=method)
    state = None
    for it in range(int(n_idd)):
        Lch = to_cw(Ldet)
        Lpost, info, state = code.decode(Lch.reshape(B * U, code.e), n_bp, None if reset else state, algorithm)
        if it == int(n_idd) - 1:
            break
        Lpost = Lpost.reshape(B, U, code.e)
        prior = Lpost if feedback == "aposteriori" else Lpost - Lch
        Ldet = mmse_pic_detect(yf, Hf, n0re, scheme, to_re(np.clip(prior, -LLR_CLIP, LLR_CLIP)), method=method)
    info = info.reshape(B, U, code.k)
    return (info < 0).astype(np.int8), info


def rayleigh_mimo(B: int, n_re: int, n_rx: int, n_tx: int, rng=None) -> np.ndarray:
    """IID Rayleigh block fading ``(B, n_re, n_rx, n_tx)``: one matrix per block, unit power."""
    rng = np.random.default_rng(rng)
    h = (rng.standard_normal((B, 1, n_rx, n_tx)) + 1j * rng.standard_normal((B, 1, n_rx, n_tx))) / np.sqrt(2)
    return np.broadcast_to(h, (B, n_re, n_rx, n_tx)).copy()


def transmit_blocks(code: LDPCBlock, scheme: str, B: int, U: int, rng=None):
    """Random information bits ``(B, U, k)`` and their symbols ``(B, n_re, U)``."""
    rng = np.random.default_rng(rng)
    q = bits_per_symbol(scheme)
    bits = rng.integers(0, 2, (B, U, code.k)).astype(np.int8)
    cw = code.encode(bits)
    x = modulate(cw.reshape(-1), scheme).reshape(B, U, code.e // q).transpose(0, 2, 1)
    return bits, x
