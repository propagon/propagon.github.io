"""Pilot grids, channel interpolation and superimposed pilots (Link 3.3).

Generic pilot-based estimation for any OFDM grid (custom 6G pilot layouts, not only NR DM-RS,
which keeps its own CDM-aware estimator :func:`propagon.link.estimate_channel`):

* :class:`PilotPattern` - pilot positions and symbols per transmit stream on an
  ``n_sc x n_symbols`` grid; the other streams are silent at a stream's pilots.
* :func:`ls_estimate` - least squares at the pilots, with error variances ``n0 / |p|^2``.
* :func:`interpolate` - fill the grid: ``"nearest"``, ``"linear"`` (frequency first, then
  time; edges held), either with ``time_avg`` (pilot symbols averaged: a channel constant over
  the slot), or ``"lmmse"``: Wiener filtering over frequency with a frequency covariance, then
  over time with a time covariance; with a spatial covariance the frequency pass becomes one
  joint space-frequency filter over all receive antennas (Kronecker model).  Every pass interpolates and smooths, and carries the error variances on; each
  pass's output is rescaled to an unbiased estimate before the next.
* :func:`tdl_frequency_covariance`, :func:`time_covariance`, :func:`exponential_covariance`,
  :func:`spatial_covariance` - the covariances: a TR 38.901 TDL power-delay profile, Jakes
  ``J0(2 pi f_D t)`` (with an optional Ricean line-of-sight part), an exponential delay
  profile, and a uniform linear array in a Laplacian angular spread.

Superimposed pilots (pilots added on top of the data on every resource element instead of
taking resource elements of their own):

* :func:`superimpose` - ``x = sqrt(1 - alpha) x_d + sqrt(alpha) x_p`` with ``alpha`` a scalar or
  a per-resource-element map (the share of energy on pilots).
* :func:`superimposed_receive` - a classical receiver: LS on every resource element, LMMSE
  smoothing over frequency and time (the data is extra noise there), pilot cancellation, MRC
  equalisation and soft demapping, then ``n_iter - 1`` data-aided rounds that re-estimate the
  channel with the soft data symbols as extra pilots.

Grids are ``(..., n_rx, n_sc, n_symbols)``; channel estimates are
``(..., n_symbols, n_sc, n_rx, n_streams)``, as in :mod:`propagon.link.engine`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimation import _bessel_j0, _interp_matrix, frequency_correlation


@dataclass
class PilotPattern:
    """Pilot positions and symbols per stream: ``subcarriers[t]`` (n_k,), ``symbols[t]`` (n_s,)
    and ``values[t]`` (n_s, n_k), on a grid of ``n_sc`` x ``n_symbols``."""

    n_sc: int
    n_symbols: int
    subcarriers: list
    symbols: list
    values: list

    @property
    def n_streams(self) -> int:
        return len(self.subcarriers)

    def mask(self) -> np.ndarray:
        """Boolean ``(n_streams, n_sc, n_symbols)``: where each stream sends a pilot."""
        m = np.zeros((self.n_streams, self.n_sc, self.n_symbols), bool)
        for t in range(self.n_streams):
            m[t][np.ix_(self.subcarriers[t], self.symbols[t])] = True
        return m

    def data_mask(self) -> np.ndarray:
        """Boolean ``(n_sc, n_symbols)``: resource elements no stream uses for pilots."""
        return ~np.any(self.mask(), axis=0)

    def pilot_grid(self) -> np.ndarray:
        """The pilots on an otherwise empty grid ``(n_streams, n_sc, n_symbols)``."""
        g = np.zeros((self.n_streams, self.n_sc, self.n_symbols), complex)
        for t in range(self.n_streams):
            g[t][np.ix_(self.subcarriers[t], self.symbols[t])] = np.asarray(self.values[t]).T
        return g

    def grid(self, dtype=None, device=None):
        """Torch version of :meth:`pilot_grid` (for :mod:`propagon.link.engine`)."""
        import torch
        return torch.as_tensor(self.pilot_grid(), device=device).to(dtype or torch.complex128)

    @classmethod
    def block(cls, n_sc: int, n_symbols: int, n_streams: int = 1, k_step: int = 2, symbols=(2, 11),
              rng=None) -> "PilotPattern":
        """A comb pattern: every ``k_step``-th subcarrier (stream t offset by t) on ``symbols``,
        random QPSK values."""
        rng = np.random.default_rng(rng)
        if n_streams > k_step:
            raise ValueError("at most k_step streams fit in a comb")
        sc, sy, va = [], [], []
        for t in range(n_streams):
            k = np.arange(t, n_sc, k_step)
            s = np.asarray(symbols, int)
            v = (rng.choice([-1, 1], (s.size, k.size)) + 1j * rng.choice([-1, 1], (s.size, k.size))) / np.sqrt(2)
            sc.append(k), sy.append(s), va.append(v)
        return cls(n_sc, n_symbols, sc, sy, va)


# --- covariances ------------------------------------------------------------------------------
def tdl_frequency_covariance(model: str, delay_spread: float, scs: float, n_sc: int) -> np.ndarray:
    """``R_f[u, v] = sum_l P_l exp(-j 2 pi tau_l scs (u - v))`` of a TR 38.901 TDL profile,
    powers normalised to one."""
    from ..cdl import TDL
    t = TDL.from_3gpp(model, delay_spread)
    d, p = t.delays_s, t.powers
    p = p / p.sum()
    k = np.arange(int(n_sc))
    df = (k[:, None] - k[None, :]) * float(scs)
    return np.einsum("l,uvl->uv", p, np.exp(-2j * np.pi * df[..., None] * d))


def exponential_covariance(delay_spread: float, scs: float, n_sc: int) -> np.ndarray:
    """Frequency covariance of an exponential delay profile of RMS ``delay_spread``."""
    k = np.arange(int(n_sc))
    return frequency_correlation((k[:, None] - k[None, :]) * float(scs), delay_spread)


def time_covariance(max_doppler: float, symbol_duration: float, n_symbols: int, k_factor: float = 0.0,
                    los_cos: float = 0.7) -> np.ndarray:
    """``R_t[u, v] = J0(2 pi f_D T (u - v))`` (Jakes), with a Ricean line-of-sight part of
    K-factor ``k_factor`` (linear) arriving at Doppler ``f_D * los_cos``."""
    n = np.arange(int(n_symbols))
    dt = (n[:, None] - n[None, :]) * float(symbol_duration)
    w = 2 * np.pi * float(max_doppler) * dt
    k = float(k_factor)
    return (_bessel_j0(w) + k * np.exp(1j * w * float(los_cos))) / (1.0 + k)


def spatial_covariance(n_rx: int, spacing: float = 0.5, angle_deg: float = 0.0, spread_deg: float = 10.0,
                       n_points: int = 721) -> np.ndarray:
    """Covariance of a uniform linear array (``spacing`` in wavelengths) for a Laplacian angular
    power spectrum around ``angle_deg`` with RMS ``spread_deg``."""
    a = np.radians(np.linspace(-180, 180, n_points, endpoint=False))
    mu, s = np.radians(angle_deg), np.radians(max(spread_deg, 1e-3))
    da = np.angle(np.exp(1j * (a - mu)))
    w = np.exp(-np.sqrt(2) * np.abs(da) / s)
    w /= w.sum()
    m = np.arange(int(n_rx))
    ph = np.exp(2j * np.pi * spacing * np.outer(m, np.sin(a)))
    return (ph * w) @ np.conj(ph).T


# --- least squares and interpolation ---------------------------------------------------------
def ls_estimate(y, pattern: PilotPattern, n0: float = 0.0):
    """LS estimates and error variances at each stream's pilots: two lists over streams of
    ``(..., n_rx, n_s, n_k)``."""
    y = np.asarray(y, complex)
    h, e = [], []
    for t in range(pattern.n_streams):
        k = np.asarray(pattern.subcarriers[t])
        s = np.asarray(pattern.symbols[t])
        v = np.asarray(pattern.values[t], complex)
        yp = y[..., k, :][..., s]                                           # (..., R, n_k, n_s)
        h.append(np.swapaxes(yp, -1, -2) / v)
        e.append(np.broadcast_to(float(n0) / np.abs(v) ** 2, h[-1].shape))
    return h, e


def _linear(src, dst, edges: str = "hold"):
    """Linear interpolation weights (n_dst, n_src); outside the pilots the value is held
    (``edges="hold"``) or the line through the two outermost pilots goes on
    (``"extrapolate"``)."""
    if edges == "hold":
        return _interp_matrix(src, dst)
    if edges != "extrapolate":
        raise ValueError("edges must be 'hold' or 'extrapolate'")
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    n = src.size
    W = np.zeros((dst.size, n))
    if n == 1:
        W[:, 0] = 1
        return W
    i0 = np.clip(np.searchsorted(src, dst, side="right") - 1, 0, n - 2)
    w = (dst - src[i0]) / (src[i0 + 1] - src[i0])
    W[np.arange(dst.size), i0] = 1 - w
    W[np.arange(dst.size), i0 + 1] += w
    return W


def _nearest(src, dst):
    src = np.asarray(src)
    W = np.zeros((len(dst), len(src)))
    W[np.arange(len(dst)), np.argmin(np.abs(np.asarray(dst)[:, None] - src[None, :]), axis=1)] = 1
    return W


def _wiener(R, src, err):
    """Weights (n, n_src) and posterior error variances (n,) for estimating every index from
    noisy values at ``src`` with error variances ``err`` (n_src,)."""
    Rpp = R[np.ix_(src, src)] + np.diag(err)
    Rdp = R[:, src]
    W = np.linalg.solve(Rpp.T, Rdp.T).T
    ev = np.maximum(np.real(np.diag(R)) - np.real(np.sum(W * np.conj(Rdp), axis=1)), 0.0)
    return W, ev


def interpolate(h_ls, pattern: PilotPattern, method: str = "linear", err_var=None, time_avg: bool = False,
                freq_cov=None, time_cov=None, space_cov=None, return_error: bool = False, edges: str = "hold"):
    """Full-grid estimate ``(..., n_symbols, n_sc, n_rx, n_streams)`` from :func:`ls_estimate`.

    ``method``: ``"nearest"``, ``"linear"`` or ``"lmmse"``.  ``time_avg`` averages the pilot
    symbols first (nearest and linear); ``edges`` (linear) holds the outermost pilot's value or
    extrapolates the line through the two outermost pilots.  LMMSE needs ``freq_cov`` (n_sc, n_sc) and ``time_cov``
    (n_symbols, n_symbols), both with unit diagonal, and the error variances ``err_var`` from
    :func:`ls_estimate`; ``space_cov`` (n_rx, n_rx) makes the frequency pass a joint
    space-frequency filter over the antennas.
    With ``return_error`` the error variances of the result come too (LMMSE: the Wiener
    posterior; otherwise the interpolated pilot error variances).
    """
    outs, errs = [], []
    for t, h in enumerate(h_ls):
        h = np.asarray(h, complex)
        kp = np.asarray(pattern.subcarriers[t])
        sp = np.asarray(pattern.symbols[t])
        kd, sd = np.arange(pattern.n_sc), np.arange(pattern.n_symbols)
        ev = np.zeros(h.shape) if err_var is None else np.broadcast_to(np.asarray(err_var[t], float), h.shape)
        if method in ("nearest", "linear"):
            M = _nearest if method == "nearest" else (lambda a, b: _linear(a, b, edges))
            Wf = M(kp, kd)
            if time_avg:
                h = h.mean(axis=-2, keepdims=True)
                ev = ev.mean(axis=-2, keepdims=True) / sp.size
                Wt = np.ones((pattern.n_symbols, 1))
            else:
                Wt = M(sp, sd)
            full = np.einsum("kp,...rsp,ls->...lkr", Wf, h, Wt)
            e = np.einsum("kp,...rsp,ls->...lkr", np.abs(Wf) ** 2, ev, np.abs(Wt) ** 2)
        elif method == "lmmse":
            if freq_cov is None or time_cov is None or err_var is None:
                raise ValueError("LMMSE interpolation needs freq_cov, time_cov and err_var")
            Rf, Rt = np.asarray(freq_cov, complex), np.asarray(time_cov, complex)
            # frequency pass, one filter per pilot symbol (its error variances); with a spatial
            # covariance, a joint space-frequency filter over all antennas (Kronecker model)
            lead = h.shape[:-2]
            if space_cov is not None:
                Rs = np.asarray(space_cov, complex)
                R = Rs.shape[0]
                if h.ndim < 3 or h.shape[-3] != R:
                    raise ValueError("space_cov must match the number of receive antennas")
                Rsf = np.kron(Rs, Rf)
                src = (np.arange(R)[:, None] * pattern.n_sc + kp[None, :]).reshape(-1)
                hm = np.swapaxes(h, -3, -2).reshape(h.shape[:-3] + (sp.size, R * kp.size))
                em = np.swapaxes(ev, -3, -2).reshape(hm.shape)
                out = np.empty(h.shape[:-3] + (sp.size, R * pattern.n_sc), complex)
                eo = np.empty(out.shape)
                fl = em.reshape(-1, sp.size, R * kp.size)
                same = np.allclose(fl, fl[:1])
                for j in range(sp.size):
                    if same:
                        W, pe = _wiener(Rsf, src, fl[0, j])
                        out[..., j, :] = hm[..., j, :] @ W.T
                        eo[..., j, :] = pe
                    else:
                        for i in np.ndindex(h.shape[:-3]):
                            W, pe = _wiener(Rsf, src, em[i + (j,)])
                            out[i + (j,)] = W @ hm[i + (j,)]
                            eo[i + (j,)] = pe
                hf = np.swapaxes(out.reshape(h.shape[:-3] + (sp.size, R, pattern.n_sc)), -3, -2)
                ef = np.swapaxes(eo.reshape(hf.shape[:-3] + (sp.size, R, pattern.n_sc)), -3, -2)
            else:
                hf = np.empty(lead + (sp.size, pattern.n_sc), complex)
                ef = np.empty(lead + (sp.size, pattern.n_sc))
                flat_e = ev.reshape(-1, sp.size, kp.size)
                same = np.allclose(flat_e, flat_e[:1])
                for j in range(sp.size):
                    if same:
                        W, pe = _wiener(Rf, kp, flat_e[0, j])
                        hf[..., j, :] = h[..., j, :] @ W.T
                        ef[..., j, :] = pe
                    else:
                        for i in np.ndindex(lead):
                            W, pe = _wiener(Rf, kp, ev[i + (j,)])
                            hf[i + (j,)] = W @ h[i + (j,)]
                            ef[i + (j,)] = pe
            # an MMSE output is a shrunk channel, (1 - e) h + n with var(n) = e (1 - e) (unit
            # channel power): rescale it to h + n' with error e / (1 - e) for the next pass
            pw = np.real(np.diag(Rf))[None, :]
            sc = pw / np.maximum(pw - ef, 1e-12)
            hf = hf * sc
            ef = ef * sc
            # time pass, one filter per subcarrier
            full = np.empty(lead + (pattern.n_symbols, pattern.n_sc), complex)
            e = np.empty(lead + (pattern.n_symbols, pattern.n_sc))
            fe = ef.reshape(-1, sp.size, pattern.n_sc)
            same = np.allclose(fe, fe[:1])
            for k in range(pattern.n_sc):
                if same:
                    W, pe = _wiener(Rt, sp, fe[0, :, k])
                    full[..., :, k] = hf[..., :, k] @ W.T
                    e[..., :, k] = pe
                else:
                    for i in np.ndindex(lead):
                        W, pe = _wiener(Rt, sp, ef[i + (slice(None), k)])
                        full[i + (slice(None), k)] = W @ hf[i + (slice(None), k)]
                        e[i + (slice(None), k)] = pe
            full = np.moveaxis(full, -3, -1)                                 # (..., S, K, R)
            e = np.moveaxis(e, -3, -1)
        else:
            raise ValueError("method must be 'nearest', 'linear' or 'lmmse'")
        outs.append(full)
        errs.append(e)
    H = np.stack(outs, axis=-1)
    if return_error:
        return H, np.stack(errs, axis=-1)
    return H


# --- superimposed pilots ----------------------------------------------------------------------
def superimpose(xd, xp, alpha):
    """``sqrt(1 - alpha) xd + sqrt(alpha) xp`` (``alpha`` scalar or broadcastable map in [0, 1])."""
    a = np.clip(np.asarray(alpha, float), 0.0, 1.0)
    return np.sqrt(1.0 - a) * np.asarray(xd) + np.sqrt(a) * np.asarray(xp)


def qpsk_pilots(n_sc: int, n_symbols: int, rng=None) -> np.ndarray:
    """A random unit-energy QPSK pilot grid ``(n_sc, n_symbols)``."""
    rng = np.random.default_rng(rng)
    return (rng.choice([-1, 1], (n_sc, n_symbols)) + 1j * rng.choice([-1, 1], (n_sc, n_symbols))) / np.sqrt(2)


def _smooth(h, err, Rf, Rt):
    """Separable Wiener smoothing of a full grid ``h (..., R, K, S)`` with equal error variance
    ``err`` (scalar) everywhere; returns the estimate and its error variance (K, S)."""
    K, S = h.shape[-2:]
    Wf, ef = _wiener(Rf, np.arange(K), np.full(K, err))
    hf = np.einsum("kp,...ps->...ks", Wf, h)
    et = np.zeros((K, S))
    out = np.empty_like(hf)
    for k in range(K):
        Wt, pe = _wiener(Rt, np.arange(S), np.full(S, ef[k]))
        out[..., k, :] = hf[..., k, :] @ Wt.T
        et[k] = pe
    return out, et


def superimposed_receive(y, xp, alpha, n0, scheme: str, freq_cov, time_cov, n_iter: int = 2,
                         method: str = "maxlog"):
    """Classical receiver for one stream with superimposed pilots.

    ``y`` ``(..., n_rx, n_sc, n_symbols)``, pilots ``xp`` ``(n_sc, n_symbols)``, ``alpha`` scalar or
    ``(n_sc, n_symbols)``.  Returns ``(llr (..., n_sc, n_symbols, q), h_hat (..., n_rx, n_sc,
    n_symbols))``.  Round 1 treats the data as noise of variance ``1 - alpha`` (unit channel
    power); later rounds add the soft data symbols to the known part and their variance to the
    noise.
    """
    from .iterative import logits_to_llr, points, soft_symbols
    y = np.asarray(y, complex)
    a = np.broadcast_to(np.clip(np.asarray(alpha, float), 1e-6, 1 - 1e-6), xp.shape)
    pts, _ = points(scheme)
    known = np.sqrt(a) * xp                                   # known part of the symbol
    unk = 1.0 - a                                             # variance of the unknown part
    for it in range(max(1, int(n_iter))):
        g2 = np.abs(known) ** 2
        # LS with the known part, error variance (unknown power + noise) / |known|^2
        kn = np.expand_dims(known, -3)
        h_ls = y * np.conj(kn) / np.maximum(np.expand_dims(g2, -3), 1e-12)
        err = float(np.mean((unk + float(n0)) / np.maximum(g2, 1e-12)))
        h, eh = _smooth(h_ls, err, freq_cov, time_cov)
        # cancel the pilot (and data estimate), MRC over antennas
        yd = y - h * np.sqrt(a) * xp
        hn = np.sum(np.abs(h) ** 2, axis=-3)                     # (..., K, S)
        z = np.sum(np.conj(h) * yd, axis=-3) / np.maximum(hn * np.sqrt(1 - a), 1e-12)
        R = y.shape[-3]
        var = (eh * R / np.maximum(hn, 1e-12) + float(n0) / np.maximum(hn, 1e-12)) / (1 - a)
        lg = -np.abs(z[..., None] - pts) ** 2 / var[..., None]
        llr = logits_to_llr(lg, scheme, method)
        if it < int(n_iter) - 1:
            xm, xv = soft_symbols(lg, scheme)
            known = np.sqrt(a) * xp + np.sqrt(1 - a) * xm
            unk = (1 - a) * xv
    return llr, h
