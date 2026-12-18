"""Propagon channels on an NR carrier: frequency-domain and time-domain application, AWGN.

Any :class:`propagon.Channel` works: 3GPP drops from :class:`propagon.Simulation`, CDL/TDL
channels from :mod:`propagon.cdl`, ray-traced or hybrid paths converted with ``to_channel``.
Its snapshots should be taken at the OFDM symbol times (see :func:`channel_times`); otherwise
each symbol uses the nearest snapshot (frequency domain) or linear interpolation (time domain).

* :func:`frequency_channel` gives ``H (n_symbols, n_sc, n_rx, n_tx)`` at the subcarrier
  frequencies, one value per resource element: the channel seen by a receiver whose CP covers
  the delay spread and with no change of the channel within a symbol.
* :func:`apply_channel_time` convolves the time signal with the band-limited (sinc) channel
  that varies sample by sample, so Doppler spreads into inter-carrier interference and delays
  beyond the CP into inter-symbol interference.

The timing reference is the earliest path of the whole channel (constant over the block), so
the receiver's FFT window stays aligned as a mobile moves.
"""
from __future__ import annotations

import numpy as np

from .numerology import Carrier


def snr_to_n0(snr_db) -> np.ndarray:
    """Noise variance per resource element for unit-energy symbols at ``snr_db`` (Es/N0)."""
    return 10.0 ** (-np.asarray(snr_db, float) / 10)


def ebno_to_snr(ebno_db, bits_per_symbol: int, code_rate: float = 1.0):
    """Es/N0 (dB) from Eb/N0 (dB)."""
    return np.asarray(ebno_db, float) + 10 * np.log10(bits_per_symbol * code_rate)


def awgn(x, snr_db: float | None = None, n0: float | None = None, rng=None) -> np.ndarray:
    """Add complex white Gaussian noise of variance ``n0`` (or ``10^(-snr_db/10)``) per sample.

    With unit-energy resource elements and the unitary FFTs of :mod:`propagon.link.ofdm`,
    the same ``n0`` per time sample is ``n0`` per resource element, so ``snr_db`` is Es/N0.
    """
    rng = np.random.default_rng(rng)
    if n0 is None:
        n0 = float(snr_to_n0(snr_db))
    x = np.asarray(x)
    w = rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)
    return x + np.sqrt(n0 / 2) * w


def channel_times(carrier: Carrier, n_slots: int = 1, start: float = 0.0, per_sample: int = 0) -> np.ndarray:
    """Snapshot times for a channel: the centre of every OFDM symbol in ``n_slots`` slots
    (plus ``start``). With ``per_sample = k`` > 0 the times are k evenly spaced points per
    symbol instead, for fast time variation in :func:`apply_channel_time`."""
    if per_sample <= 0:
        return start + carrier.symbol_times(n_slots, where="centre")
    T = carrier.slot_samples(n_slots) / carrier.sample_rate
    return start + (np.arange(per_sample * carrier.symbols_per_slot * n_slots) + 0.5) * T / (
        per_sample * carrier.symbols_per_slot * n_slots)


def _delays(channel):
    tau = np.asarray(channel.delays, float)
    return tau - tau.min()


def _interp_positions(channel, t):
    times = np.asarray(channel.times, float).ravel()
    T = channel.coeff.shape[0]
    if T == 1:
        return np.zeros(np.size(t))
    if times.size != T:
        raise ValueError("channel.times must hold one time per snapshot")
    return np.interp(t, times, np.arange(T))


def frequency_channel(channel, carrier: Carrier, n_slots: int = 1, start_time: float = 0.0) -> np.ndarray:
    """Channel per resource element ``(n_symbols, n_sc, n_rx, n_tx)``.

    The signal starts at ``start_time`` on the channel's clock (``channel.times``); each
    symbol takes the channel at the centre of its useful part, interpolated linearly between
    snapshots (held outside them), as :func:`apply_channel_time` does sample by sample.
    """
    t_sym = start_time + carrier.symbol_times(n_slots, where="centre")
    pos = _interp_positions(channel, t_sym)
    f = carrier.subcarrier_frequencies()
    tau = _delays(channel)                                     # (T, P)
    c = np.asarray(channel.coeff)                              # (T, R, U, P)
    T = c.shape[0]
    H = np.empty((t_sym.size, f.size, c.shape[1], c.shape[2]), complex)
    cache = {}

    def response(i):                                           # each snapshot's response once
        if i not in cache:
            E = np.exp(-2j * np.pi * f[:, None] * tau[i][None, :])
            cache[i] = np.einsum("fp,rup->fru", E, c[i])
        return cache[i]

    for s, p in enumerate(pos):
        i0 = int(np.floor(p))
        i1 = min(i0 + 1, T - 1)
        fr = p - i0
        for k in [k for k in cache if k < i0]:                 # times only move forward
            del cache[k]
        if fr < 1e-12 or i1 == i0:
            H[s] = response(i0)
        else:
            H[s] = (1 - fr) * response(i0) + fr * response(i1)
    return H


def apply_channel_freq(grid, H, n0: float = 0.0, rng=None) -> np.ndarray:
    """Received grid ``(n_rx, n_sc, n_symbols)`` = H x (+ noise of variance ``n0``).

    ``grid`` is ``(n_tx, n_sc, n_symbols)`` and ``H`` comes from :func:`frequency_channel`.
    """
    g = np.asarray(grid)
    if g.ndim == 2:
        g = g[None]
    y = np.einsum("skru,uks->rks", H, g)
    if n0:
        y = awgn(y, n0=n0, rng=rng)
    return y


def time_taps(channel, sample_rate: float, guard: int = 16):
    """Band-limited taps at every snapshot ``(T, n_rx, n_tx, n_taps)`` and the pre-cursor guard.

    Tap ``n`` holds ``sum_p a_p sinc(n - guard - tau_p * fs)`` (Hann-tapered over the guard)."""
    tau = _delays(channel) * sample_rate                       # (T, P) in samples
    L = int(np.ceil(tau.max())) + 2 * guard + 1
    n = np.arange(L)[None, :, None] - guard - tau[:, None, :]  # (T, L, P)
    w = np.where(np.abs(n) <= guard, 0.5 * (1 + np.cos(np.pi * n / (guard + 1))), 0.0)
    S = np.sinc(n) * w
    c = np.asarray(channel.coeff)
    return np.einsum("tlp,trup->trul", S, c), guard


def apply_channel_time(x, channel, sample_rate: float, n0: float = 0.0, guard: int = 16,
                       rng=None, chunk: int = 8192, start_time: float = 0.0) -> np.ndarray:
    """Pass a time signal ``(n_tx, n_samples)`` through a time-varying channel.

    Sample n is at time ``start_time + n / sample_rate`` on the channel's clock. Taps are
    computed at the snapshot times and interpolated linearly to every sample (held before the
    first and after the last snapshot), which equals interpolating the path coefficients.
    Returns ``(n_rx, n_samples)``, aligned to the earliest path.
    """
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[None]
    U, N = x.shape
    h, g = time_taps(channel, sample_rate, guard)              # (T, R, U, L)
    T, R, _, L = h.shape
    if U != h.shape[2]:
        raise ValueError(f"signal has {U} ports, channel {h.shape[2]} transmit antennas")
    times = np.asarray(channel.times, float).ravel()
    ts = start_time + np.arange(N) / sample_rate
    if T > 1 and times.size == T:
        pos = np.interp(ts, times, np.arange(T))
    else:
        pos = np.zeros(N)
    xp = np.concatenate([np.zeros((U, L)), x, np.zeros((U, g))], axis=1)
    y = np.zeros((R, N), complex)
    chunk = max(256, min(chunk, int(4e6 // (R * U * L))))
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        p = pos[a:b]
        i0 = np.floor(p).astype(int)
        i1 = np.minimum(i0 + 1, T - 1)
        fr = (p - i0)[:, None, None, None]
        hs = (1 - fr) * h[i0] + fr * h[i1]                    # (n, R, U, L)
        # output sample m (aligned) uses input m + g - l
        idx = np.arange(a, b)[:, None] + g - np.arange(L)[None, :] + L
        seg = xp[:, idx]                                       # (U, n, L)
        y[:, a:b] = np.einsum("nrul,unl->rn", hs, seg)
    if n0:
        y = awgn(y, n0=n0, rng=rng)
    return y
