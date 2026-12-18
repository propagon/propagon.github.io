"""Channel and noise estimation from the DM-RS (Propagon Link module 4).

The receiver sees ``y = H_eff x + n`` on every resource element, where ``H_eff`` is the
channel times any precoder, per layer; the DM-RS of layer j carries the known values
``SlotGrid.dmrs[j]`` (power scaling, orthogonal cover codes and the Gold sequence included).

1. **Least squares per CDM block.**  Ports of one CDM group share resource elements and are
   separated by the cover codes w_f(k') and w_t(l') (TS 38.211 7.4.1.1.2 / 6.4.1.1.3).  A
   block holds the REs of one code: the 2 (or 4, enhanced) values of k' of one index n and,
   for double-symbol DM-RS, both l'.  Assuming the channel constant over a block,
   ``h = (A^H A)^-1 A^H y`` with A the pilot values of the group's layers on the block; with
   full orthogonal codes this is plain despreading, with error variance n0 / (beta^2 N_block).
2. **Frequency interpolation** over the block centres of each DM-RS occasion: ``"ls"`` joins
   the block estimates linearly (held flat beyond the edge blocks); ``"lmmse"`` is the
   Wiener filter ``W = R_tp (R_pp + D)^-1`` with the frequency correlation of a delay profile
   (``delay_spread`` given: exponential; otherwise uniform over the cyclic prefix, the
   robust choice), windowed per resource block with two blocks of margin on each side.
3. **Time interpolation** between DM-RS occasions (linear, held before the first and after
   the last), or their average.

The noise variance comes from DM-RS REs of CDM groups without data that no layer uses (they
are empty in Propagon Link, which simulates one user), else from the delay-domain taps of the
block estimates beyond the cyclic prefix, else from the least-squares residual of blocks with
more REs than layers, else from second differences of the block estimates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dmrs import SlotGrid, _dmrs_res, dmrs_parameters


@dataclass
class ChannelEstimate:
    """Estimated channel ``H (n_symbols, n_sc, n_rx, n_layers)`` (zero outside the allocation).

    ``n0`` is the noise variance the estimate assumed (given or estimated), ``err_var`` the
    expected error variance of each entry per layer (from the noise only: interpolation
    error of a fast-changing channel comes on top), ``pilots`` the block estimates of every
    layer for plots: ``{"k": centres, "l": occasion centres, "h": (n_rx, n_occasions, n_blocks)}``.
    ``occasions`` (with ``estimate_channel(..., occasions=True)``) holds, per layer, the
    frequency-filtered estimate of every DM-RS occasion before time interpolation:
    ``{"l": occasion centres, "H": (n_rx, n_occasions, n_sc_alloc), "err": (n_occasions,
    n_sc_alloc), "k": allocated subcarriers}``.  ``frequency_offset`` (Hz) is the carrier
    frequency offset a bundled estimate assumed (:func:`estimate_bundle`).
    """

    H: np.ndarray
    n0: float
    err_var: np.ndarray
    pilots: list = field(default_factory=list)
    method: str = "lmmse"
    occasions: list = field(default_factory=list)
    frequency_offset: float = 0.0

    def nmse(self, H_true) -> float:
        """Normalised mean squared error against the true channel over the allocation."""
        m = np.any(self.H != 0, axis=(2, 3))
        d = self.H[m] - np.asarray(H_true)[m]
        return float(np.sum(np.abs(d) ** 2) / np.sum(np.abs(np.asarray(H_true)[m]) ** 2))


def frequency_correlation(df_hz, delay_spread: float | None = None, max_delay: float | None = None):
    """Correlation E[H(f + df) H*(f)] / E|H|^2 of a delay profile starting at delay 0.

    ``delay_spread`` (RMS, s): exponential profile, ``1 / (1 + j 2 pi df tau)``.  Otherwise a
    uniform profile over ``max_delay`` (s): ``sinc(df T) exp(-j pi df T)``.
    """
    df = np.asarray(df_hz, float)
    if delay_spread is not None:
        return 1.0 / (1.0 + 2j * np.pi * df * float(delay_spread))
    if max_delay is None:
        raise ValueError("give delay_spread or max_delay")
    T = float(max_delay)
    return np.sinc(df * T) * np.exp(-1j * np.pi * df * T)


def _groups(sg: SlotGrid):
    """Per CDM group used by the layers: (layers, block RE indices (n_blocks, n_f) or -1)."""
    cfg, c = sg.channel.dmrs, sg.carrier
    params = dmrs_parameters(sg.channel.link, cfg.config_type)
    off = 12 * c.n_start
    k0 = 12 * (c.n_start + sg.rb[0])
    k1 = k0 + 12 * sg.rb[1]
    nf = 4 if cfg.enhanced else 2
    used = {}
    for j, p in enumerate(sg.channel.ports):
        lam, delta = params[p][0], params[p][1]
        used.setdefault(lam, (delta, []))[1].append(j)
    out = []
    for lam, (delta, layers) in sorted(used.items()):
        k, kp, m = _dmrs_res(cfg, delta, k0, k1)
        ub, inv = np.unique(m // nf, return_inverse=True)
        idx = -np.ones((ub.size, nf), int)
        idx[inv, kp] = k - off
        out.append((lam, layers, idx))
    return out


def _occasions(sg: SlotGrid):
    L = sg.channel.dmrs.length
    syms = sg.dmrs_symbols
    return [syms[i:i + L] for i in range(0, len(syms), L)]


def ls_blocks(y, sg: SlotGrid):
    """Least-squares estimates per CDM block: a list with one entry per layer.

    Each entry is ``{"k": block centres (n_blocks,), "l": occasion centres (n_occ,),
    "h": (n_rx, n_occ, n_blocks), "g": (n_occ, n_blocks) error gain diag((A^H A)^-1)}``; the
    error variance of an estimate is n0 times its gain.  Also returns the residual energy and
    degrees of freedom of all blocks (for noise estimation).
    """
    y = np.asarray(y)
    if y.ndim == 2:
        y = y[None]
    R = y.shape[0]
    occ = _occasions(sg)
    per_layer = [None] * sg.n_layers
    res_e, res_dof = 0.0, 0
    for _, layers, idx in _groups(sg):
        nb = idx.shape[0]
        P = len(layers)
        valid = idx >= 0
        kc = np.array([idx[b][valid[b]].mean() for b in range(nb)])
        hs = np.zeros((R, len(occ), nb, P), complex)
        gs = np.zeros((len(occ), nb, P))
        safe = np.where(valid, idx, 0)
        for o, syms in enumerate(occ):
            # rows: every (k', l') of the block -> (nb, nf * len)
            kk = np.concatenate([safe] * len(syms), axis=1)
            ll = np.concatenate([np.full_like(safe, s) for s in syms], axis=1)
            vv = np.concatenate([valid] * len(syms), axis=1)
            A = np.stack([sg.dmrs[j][kk, ll] for j in layers], axis=-1) * vv[..., None]   # (nb, rows, P)
            Y = y[:, kk, ll] * vv[None]                                                     # (R, nb, rows)
            Ah = np.conj(np.swapaxes(A, -1, -2))                                           # (nb, P, rows)
            G = Ah @ A
            eps = 1e-12 * np.trace(G, axis1=-2, axis2=-1).real[:, None, None] * np.eye(P)
            Gi = np.linalg.inv(G + eps)
            h = np.einsum("bpq,bqr,xbr->xbp", Gi, Ah, Y)                                  # (R, nb, P)
            hs[:, o] = h
            gs[o] = np.real(np.diagonal(Gi, axis1=-2, axis2=-1))
            e = Y - np.einsum("brp,xbp->xbr", A, h)
            rows = vv.sum(axis=1)
            dof = np.maximum(rows - P, 0)
            if dof.sum() > 0:
                res_e += float(np.sum(np.abs(e) ** 2))
                res_dof += int(dof.sum()) * R
        lc = np.array([np.mean(s) for s in occ], float)
        for i, j in enumerate(layers):
            per_layer[j] = {"k": kc, "l": lc, "h": hs[..., i], "g": gs[..., i]}
    return per_layer, res_e, res_dof


def _noise_delay_domain(per_layer, scs: float, max_delay: float):
    """Noise from the delay-domain taps of the block estimates beyond ``max_delay`` (Hann window)."""
    num, den = 0.0, 0.0
    for b in per_layer:
        kc, h, g = b["k"], b["h"], b["g"]
        nb = kc.size
        if nb < 24:
            continue
        span = 1.0 / (float(np.median(np.diff(kc))) * scs)        # delay span of the IDFT (s)
        lo = int(np.ceil(1.25 * max_delay / span * nb)) + 4
        hi = nb - max(4, nb // 32)
        if hi - lo < 8:
            continue
        w = np.hanning(nb + 2)[1:-1]
        z = np.fft.ifft(h * w, axis=-1) * np.sqrt(nb)               # (R, n_occ, nb), unitary
        num += float(np.sum(np.abs(z[..., lo:hi]) ** 2))
        den += h.shape[0] * (hi - lo) * float(np.sum(np.mean(w ** 2 * g, axis=-1)))
    return num / den if den > 0 else None


def _prg_index(k, carrier, prg):
    """PRG of subcarrier positions ``k`` (PRGs of ``prg`` PRBs aligned to common RB 0)."""
    return (carrier.n_start + np.floor(np.asarray(k, float) / 12).astype(int)) // int(prg)


def estimate_noise(y, sg: SlotGrid, blocks=None, prg: int | None = None) -> float:
    """Noise variance per RE from the DM-RS.

    In order of preference: the DM-RS REs of CDM groups without data that no layer uses (empty
    in a single-user simulation); the delay-domain taps of the block estimates beyond 1.25
    times the cyclic prefix (Hann-windowed IDFT, needs at least 24 blocks; skipped with PRB
    bundling ``prg``, whose precoder steps would leak into those taps); the least-squares
    residual of blocks with more REs than layers (biased upwards by channel variation across a
    block at high SNR); second differences of the block estimates (within each PRG).
    """
    y = np.asarray(y)
    if y.ndim == 2:
        y = y[None]
    params = dmrs_parameters(sg.channel.link, sg.channel.dmrs.config_type)
    used = {params[p][0] for p in sg.channel.ports}
    empty = (sg.dmrs_group > 0) & ~np.isin(sg.dmrs_group - 1, list(used))
    if empty.any():
        return float(np.mean(np.abs(y[:, empty]) ** 2))
    per_layer, res_e, res_dof = ls_blocks(y, sg) if blocks is None else blocks
    c = sg.carrier
    n0 = None if prg is not None else _noise_delay_domain(per_layer, c.scs, c.cp_samples(1) / c.sample_rate)
    if n0 is not None:
        return n0
    if res_dof > 0:
        return res_e / res_dof
    # second differences of the block estimates along frequency: E|h(i+1) - 2h(i) + h(i-1)|^2
    # = 6 n0 g for a channel that is close to linear over three blocks
    num, den = 0.0, 0.0
    for b in per_layer:
        h, g = b["h"], b["g"]
        if h.shape[-1] < 3:
            continue
        d2 = h[..., 2:] - 2 * h[..., 1:-1] + h[..., :-2]
        gg = g[:, 2:] + 4 * g[:, 1:-1] + g[:, :-2]
        if prg is not None:
            q = _prg_index(b["k"], c, prg)
            same = (q[2:] == q[:-2])
            d2, gg = d2[..., same], gg[:, same]
        num += float(np.sum(np.abs(d2) ** 2))
        den += float(np.sum(gg)) * h.shape[0]
    if den == 0:
        raise ValueError("cannot estimate the noise from this DM-RS: give n0")
    return num / den


def _interp_matrix(x_src, x_dst):
    """Linear interpolation weights (n_dst, n_src), held flat outside [x_src[0], x_src[-1]]."""
    n = len(x_src)
    W = np.zeros((len(x_dst), n))
    if n == 1:
        W[:, 0] = 1
        return W
    pos = np.interp(x_dst, x_src, np.arange(n))
    i0 = np.clip(np.floor(pos).astype(int), 0, n - 2)
    w = pos - i0
    W[np.arange(len(x_dst)), i0] = 1 - w
    W[np.arange(len(x_dst)), i0 + 1] += w
    return W


def _lmmse_freq(kc, ks, err, power, corr, prb: int = 12, margin: int = 24):
    """Wiener weights from block centres ``kc`` to subcarriers ``ks``: (n_ks, n_kc) and the
    posterior error variance of each output."""
    W = np.zeros((ks.size, kc.size), complex)
    ev = np.zeros(ks.size)
    cache = {}
    for a in range(0, ks.size, prb):
        t = ks[a:a + prb]
        sel = np.flatnonzero((kc >= t[0] - margin) & (kc <= t[-1] + margin))
        if sel.size == 0:
            sel = np.array([int(np.argmin(np.abs(kc - t.mean())))])
        p = kc[sel]
        key = (tuple(np.round(p - t[0], 3)), tuple(np.round(err[sel] / power, 9)), t.size)
        if key not in cache:
            Rpp = power * corr(p[:, None] - p[None, :]) + np.diag(err[sel])
            Rtp = power * corr(t[:, None] - p[None, :])
            w = np.linalg.solve(Rpp.T, Rtp.T).T                # Rtp Rpp^-1
            e = np.maximum(power - np.real(np.sum(w * np.conj(Rtp), axis=1)), 0.0)
            cache[key] = (w, e)
        w, e = cache[key]
        W[a:a + t.size, sel] = w
        ev[a:a + t.size] = e
    return W, ev


def delay_profile(block, n0: float, scs: float, max_delay: float, groups=None):
    """Power delay profile of one layer from its block estimates: ``(delays (s), powers)``, powers
    summing to 1, or None when no tap rises above the noise.

    Hann-windowed IDFT of the block estimates over frequency, averaged over antennas and
    occasions, minus the noise per tap; taps from four resolution steps before delay 0 to
    1.25 ``max_delay`` plus four steps, kept where they exceed the noise by three standard
    deviations of its average.  With ``groups`` (a group index per block, such as the PRG of
    each block) each group is transformed on its own, zero-padded to a common delay grid, and
    their profiles averaged: the precoder may change between groups, and within a group the
    coarse profile it resolves is all the interpolation needs.
    """
    kc, h, g = block["k"], block["h"], block["g"]
    nb = kc.size
    span = 1.0 / (float(np.median(np.diff(kc))) * scs) if nb > 1 else 0.0
    if groups is None:
        if nb < 8:
            return None
        sets, n_fft = [np.arange(nb)], nb
    else:
        q = np.asarray(groups)
        sets = [np.flatnonzero(q == u) for u in np.unique(q)]
        sets = [s for s in sets if s.size >= 4]
        if not sets:
            return None
        n_fft = int(2 ** np.ceil(np.log2(4 * max(s.size for s in sets))))
    p = np.zeros(n_fft)
    noise = 0.0
    for s in sets:
        w = np.hanning(s.size + 2)[1:-1]
        z = np.fft.ifft(h[..., s] * w, n=n_fft, axis=-1) * (n_fft / np.sqrt(s.size))
        p += np.mean(np.abs(z) ** 2, axis=(0, 1))
        noise += n0 * float(np.mean(w ** 2 * g[:, s]))
    p /= len(sets)
    noise /= len(sets)
    t = np.arange(n_fft)
    res = span / n_fft
    tau = np.where(t < n_fft / 2, t, t - n_fft) * res
    n_avg = h.shape[0] * h.shape[1] * len(sets)
    step = span / (nb if groups is None else max(s.size for s in sets))
    keep = (tau >= -4 * step) & (tau <= 1.25 * max_delay + 4 * step) & (p > noise * (1 + 3 / np.sqrt(n_avg)))
    P = np.where(keep, p - noise, 0.0)
    if P.sum() <= 0:
        return None
    sel = P > 0
    return tau[sel], P[sel] / P.sum()


def estimate_channel(y, sg: SlotGrid, n0: float | None = None, method: str = "lmmse",
                     time: str = "linear", delay_spread: float | None = None,
                     max_delay: float | None = None, prg: int | None = None,
                     occasions: bool = False) -> ChannelEstimate:
    """Estimate the channel of every layer on the whole allocation from the received grid.

    ``y`` is ``(n_rx, n_sc, n_symbols)`` (after the OFDM receiver), ``sg`` the slot as
    transmitted.  ``method`` is ``"ls"`` (block least squares + linear interpolation) or
    ``"lmmse"`` (block least squares + frequency Wiener filter); ``time`` ``"linear"`` or
    ``"average"`` across DM-RS occasions.  ``n0`` None: estimated (:func:`estimate_noise`).
    The LMMSE filter takes the frequency correlation of the delay profile measured from the
    block estimates themselves (:func:`delay_profile`, per layer and slot), or of an
    exponential profile of RMS ``delay_spread`` (s), or of a uniform one over ``max_delay``
    (s); with none of them and no tap above the noise, uniform over the cyclic prefix.

    ``prg`` (PRBs) is the PRB bundling of TS 38.214 5.1.2.3: the precoder may change from one
    precoding resource block group to the next (PRGs of ``prg`` PRBs aligned to common RB 0),
    so the estimate of each PRG uses only its own DM-RS, and the measured delay profile
    averages the profiles of the PRGs, each from its own blocks.  ``occasions`` keeps the
    estimate of every DM-RS occasion before time interpolation (for :func:`estimate_bundle`).
    """
    y = np.asarray(y)
    if y.ndim == 2:
        y = y[None]
    if method not in ("ls", "lmmse"):
        raise ValueError("method must be 'ls' or 'lmmse'")
    if time not in ("linear", "average"):
        raise ValueError("time must be 'linear' or 'average'")
    c = sg.carrier
    R = y.shape[0]
    blocks = ls_blocks(y, sg)
    per_layer = blocks[0]
    n0 = estimate_noise(y, sg, blocks, prg=prg) if n0 is None else float(n0)
    K, NS = c.n_sc, c.symbols_per_slot
    ks = np.arange(12 * sg.rb[0], 12 * (sg.rb[0] + sg.rb[1]))
    S = sg.channel.start_symbol
    ls_ = np.arange(S, S + sg.n_symbols)
    H = np.zeros((NS, K, R, sg.n_layers), complex)
    err = np.zeros(sg.n_layers)
    t_cp = c.cp_samples(1) / c.sample_rate
    model = delay_spread is not None or max_delay is not None
    occ = []

    for j, b in enumerate(per_layer):
        kc, h, g = b["k"], b["h"], b["g"]                        # h (R, n_occ, nb)
        pdp = None if (model or method == "ls") else delay_profile(
            b, n0, c.scs, t_cp, groups=None if prg is None else _prg_index(kc, c, prg))
        if pdp is not None:
            def corr(dk, tau=pdp[0], pw=pdp[1]):
                return np.exp(-2j * np.pi * np.multiply.outer(np.asarray(dk, float) * c.scs, tau)) @ pw
        else:
            def corr(dk):
                return frequency_correlation(dk * c.scs, delay_spread, t_cp if max_delay is None and
                                             delay_spread is None else max_delay)
        n_occ = h.shape[1]
        Hf = np.zeros((R, n_occ, ks.size), complex)
        ef = np.zeros((n_occ, ks.size))
        if prg is None:
            parts = [(np.arange(ks.size), np.arange(kc.size))]
        else:
            qt, qb = _prg_index(ks, c, prg), _prg_index(kc, c, prg)
            parts = []
            for q in np.unique(qt):
                sb = np.flatnonzero(qb == q)
                if sb.size == 0:
                    sb = np.array([int(np.argmin(np.abs(kc - ks[qt == q].mean())))])
                parts.append((np.flatnonzero(qt == q), sb))
        for o in range(n_occ):
            e = n0 * g[o]
            power = max(float(np.mean(np.abs(h[:, o]) ** 2) - np.mean(e)), 0.1 * float(np.mean(np.abs(h[:, o]) ** 2)), 1e-30)
            Wf = np.zeros((ks.size, kc.size), complex)
            for st, sb in parts:
                if method == "ls":
                    w = _interp_matrix(kc[sb], ks[st])
                    ef[o, st] = (w ** 2) @ e[sb]
                else:
                    w, ef[o, st] = _lmmse_freq(kc[sb], ks[st], e[sb], power, corr)
                Wf[np.ix_(st, sb)] = w
            Hf[:, o] = h[:, o] @ Wf.T
        if time == "average" or n_occ == 1:
            Wt = np.full((ls_.size, n_occ), 1.0 / n_occ)
        else:
            Wt = _interp_matrix(b["l"], ls_)
        Ht = np.einsum("so,rok->skr", Wt, Hf)                    # (n_sym, n_k, R)
        H[S:S + ls_.size, ks[0]:ks[-1] + 1, :, j] = Ht
        err[j] = float(np.mean((Wt ** 2) @ ef))
        if occasions:
            occ.append({"l": np.asarray(b["l"], float), "H": Hf, "err": ef, "k": ks})
    return ChannelEstimate(H=H, n0=n0, err_var=err, pilots=per_layer, method=method, occasions=occ)


def _bessel_j0(x):
    """J0(x) = (1/pi) int_0^pi cos(x sin t) dt (Simpson's rule, exact to ~1e-12 for |x| < 60)."""
    t = np.linspace(0.0, np.pi, 257)
    w = np.ones(t.size)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    x = np.asarray(x, float)
    return (np.cos(np.multiply.outer(x, np.sin(t))) @ w) * (t[1] - t[0]) / (3 * np.pi)


def estimate_bundle(ys, sg: SlotGrid, slots, max_doppler: float, n0: float | None = None,
                    method: str = "lmmse", delay_spread: float | None = None,
                    frequency_offset=None) -> list:
    """Joint channel estimate over a DM-RS bundling window (TS 38.214 6.1.7).

    With DM-RS bundling the UE keeps phase continuity and power consistency over the slots of
    the time-domain window, so the receiver can filter the DM-RS of all of them together.
    ``ys`` are the received grids ``(n_rx, n_sc, n_symbols)`` of the window's slots, all with
    the slot ``sg``, and ``slots`` their slot indices (the slots need not be consecutive).  Each
    DM-RS occasion is first estimated over frequency as :func:`estimate_channel` does (one noise
    variance for the window, the mean of the slots' estimates); the occasions of all slots
    are then combined over time with the Wiener filter of the classical (Jakes) Doppler
    spectrum, ``R(dt) = J0(2 pi f_D dt)``, for ``max_doppler`` f_D (Hz; the receiver is
    assumed to know it), instead of the linear interpolation within each slot.

    ``frequency_offset`` (Hz) is a carrier frequency offset that is left on the signal, such as
    the residual of a satellite UE's Doppler pre-compensation: the channel then rotates by
    ``e^{j 2 pi f_o t}`` and its time correlation becomes ``J0(2 pi f_D dt) e^{j 2 pi f_o dt}``,
    which the filter uses.  ``"estimate"`` measures it from the DM-RS first
    (:func:`estimate_frequency_offset`).  Without it a bundle longer than the offset's
    coherence (a few tens of Hz over 4 to 8 slots) averages channel estimates of different
    phase and loses more than it gains.

    Returns one :class:`ChannelEstimate` per slot; ``err_var`` is the filter's error variance
    under that model (noise and time interpolation), averaged over the data symbols.
    """
    ys = [np.asarray(y)[None] if np.asarray(y).ndim == 2 else np.asarray(y) for y in ys]
    c = sg.carrier
    if n0 is None:
        n0 = float(np.mean([estimate_noise(y, sg, ls_blocks(y, sg)) for y in ys]))
    ests = [estimate_channel(y, sg, n0=n0, method=method, delay_spread=delay_spread, occasions=True)
            for y in ys]
    if isinstance(frequency_offset, str):
        if frequency_offset != "estimate":
            raise ValueError("frequency_offset must be a number (Hz), None or 'estimate'")
        frequency_offset = estimate_frequency_offset(ests, sg, slots)
    fo = 0.0 if frequency_offset is None else float(frequency_offset)
    slot_s = 1e-3 / (c.scs_khz / 15)
    t_sym = c.symbol_times(1, where="centre")
    S = sg.channel.start_symbol
    ls_ = np.arange(S, S + sg.n_symbols)
    t_out = np.concatenate([s * slot_s + t_sym[ls_] for s in slots])           # data symbols of the window
    out = [ChannelEstimate(H=np.zeros_like(e.H), n0=n0, err_var=np.zeros(sg.n_layers), pilots=e.pilots,
                           method=method + "+bundle", frequency_offset=fo) for e in ests]
    for j in range(sg.n_layers):
        oc = [e.occasions[j] for e in ests]
        ks = oc[0]["k"]
        t_occ = np.concatenate([s * slot_s + np.interp(o["l"], np.arange(t_sym.size), t_sym)
                                for s, o in zip(slots, oc)])
        Hf = np.concatenate([o["H"] for o in oc], axis=1)                      # (R, n_occ_all, K)
        ef = np.concatenate([o["err"] for o in oc], axis=0)                    # (n_occ_all, K)
        P = max(float(np.mean(np.abs(Hf) ** 2) - np.mean(ef)), 0.1 * float(np.mean(np.abs(Hf) ** 2)), 1e-30)
        e_rel = ef.mean(axis=1) / P                                            # one filter for all subcarriers
        dpp = t_occ[:, None] - t_occ[None, :]
        dtp = t_out[:, None] - t_occ[None, :]
        Rpp = _bessel_j0(2 * np.pi * max_doppler * np.abs(dpp)) * np.exp(2j * np.pi * fo * dpp)
        Rtp = _bessel_j0(2 * np.pi * max_doppler * np.abs(dtp)) * np.exp(2j * np.pi * fo * dtp)
        A = Rpp + np.diag(e_rel)
        W = np.linalg.solve(A.T, Rtp.T).T                                      # (n_out, n_occ_all)
        mse = P * np.clip(1.0 - np.real(np.sum(W * Rtp.conj(), axis=1)), 0.0, None)
        Ht = np.einsum("so,rok->skr", W, Hf)
        n = ls_.size
        for i, est in enumerate(out):
            est.H[S:S + n, ks[0]:ks[-1] + 1, :, j] = Ht[i * n:(i + 1) * n]
            est.err_var[j] = float(np.mean(mse[i * n:(i + 1) * n]))
    return out


def estimate_frequency_offset(ests, sg: SlotGrid, slots) -> float:
    """Carrier frequency offset (Hz) from the DM-RS occasions of one or more slots.

    ``ests`` are :class:`ChannelEstimate` of the slots with ``occasions`` kept (as
    :func:`estimate_channel` returns with ``occasions=True``) and ``slots`` their slot indices.
    The phase advance between DM-RS occasions within a slot, summed over subcarriers, antennas
    and slots, gives a coarse estimate (unambiguous to half the inverse of their spacing, about
    780 Hz for 15 kHz and DM-RS symbols 2 and 11); the advance from one slot to the next at the
    same DM-RS symbol, after removing it, refines it (only with two or more slots).  A Doppler
    spectrum symmetric about zero, such as the classical one of the fading, does not bias it.
    """
    c = sg.carrier
    slot_s = 1e-3 / (c.scs_khz / 15)
    t_sym = c.symbol_times(1, where="centre")
    z_in, dt_in = 0j, []
    for e in ests:
        for o in e.occasions:
            H, t = o["H"], np.interp(o["l"], np.arange(t_sym.size), t_sym)
            for a in range(H.shape[1] - 1):
                z_in += np.sum(np.conj(H[:, a]) * H[:, a + 1])
                dt_in.append(t[a + 1] - t[a])
    f = float(np.angle(z_in) / (2 * np.pi * np.mean(dt_in))) if dt_in else 0.0
    if len(ests) > 1:
        z, Ts = 0j, []
        for i in range(len(ests) - 1):
            T = (slots[i + 1] - slots[i]) * slot_s
            for o0, o1 in zip(ests[i].occasions, ests[i + 1].occasions):
                z += np.sum(np.conj(o0["H"]) * o1["H"]) * np.exp(-2j * np.pi * f * T)
            Ts.append(T)
        f += float(np.angle(z) / (2 * np.pi * np.mean(Ts)))
    return f
