"""Resource grids and OFDM baseband signal generation (3GPP TS 38.211 Clauses 4.4 and 5.3.1).

The transmitter places subcarrier ``k`` of the grid at baseband frequency ``(k - N_sc/2) * scs``
(the Clause 5.3.1 signal with ``k0 = 0``), runs an inverse FFT of ``nfft`` points and prepends
the cyclic prefix of each symbol. The FFTs are unitary, so a resource element of energy 1 gives
a time signal whose noise and signal powers per sample map one to one back onto the grid: noise
of variance ``N0`` per time sample is noise of variance ``N0`` per resource element.

Windowing is not specified by 3GPP (it is an implementation choice limited by the EVM and
emission requirements of TS 38.104/38.101); :func:`ofdm_modulate` offers the usual
windowed overlap-add (WOLA): each symbol is extended by a cyclic suffix of ``window`` samples,
both edges are shaped by a raised-cosine ramp, and the suffix overlaps the next symbol's CP.

Upconversion (Clause 5.4) adds the carrier and a per-symbol phase term ``exp(j 2 pi f0 (t -
t_start - N_CP T_c))``; at complex baseband this term is a known constant phase per symbol and is
left out (it is removed again at the receiver). Real transmitters send it: use
:func:`phase_compensation` on signals to and from other equipment.
"""
from __future__ import annotations

import numpy as np

from .numerology import Carrier


def resource_grid(carrier: Carrier, n_slots: int = 1, n_ports: int = 1, dtype=complex) -> np.ndarray:
    """Empty grid ``(n_ports, n_sc, n_symbols)``."""
    return np.zeros((n_ports, carrier.n_sc, carrier.symbols_per_slot * n_slots), dtype=dtype)


def _ramp(w: int) -> np.ndarray:
    n = np.arange(w)
    return 0.5 * (1 - np.cos(np.pi * (n + 0.5) / w))


def ofdm_modulate(grid, carrier: Carrier, window: int = 0, first_slot: int = 0) -> np.ndarray:
    """Time signal ``(n_ports, n_samples)`` of a grid ``(n_ports, n_sc, n_symbols)`` (or 2-D).

    ``window`` is the WOLA ramp length in samples (0 = rectangular, must not exceed the shortest
    CP). The number of symbols must be a whole number of slots.
    """
    g = np.asarray(grid)
    squeeze = g.ndim == 2
    if squeeze:
        g = g[None]
    P, K, S = g.shape
    L = carrier.symbols_per_slot
    if K != carrier.n_sc or S % L:
        raise ValueError(f"grid must be (ports, {carrier.n_sc}, k*{L}), got {g.shape}")
    n_slots = S // L
    N = carrier.nfft
    cps = carrier.cp_lengths(n_slots, first_slot)
    if window < 0 or window > cps.min():
        raise ValueError(f"window must be 0..{cps.min()} samples (the shortest CP)")
    X = np.zeros((P, N, S), complex)
    X[:, carrier.fft_bins(), :] = g
    x = np.fft.ifft(X, axis=1) * np.sqrt(N)                    # unitary
    total = int(np.sum(cps + N))
    out = np.zeros((P, total + window), complex)
    pos = 0
    up = _ramp(window) if window else None
    for s in range(S):
        cp = cps[s]
        sym = x[:, :, s]
        body = np.concatenate([sym[:, N - cp:], sym], axis=1)
        if window:
            body = np.concatenate([body, sym[:, :window]], axis=1)
            body[:, :window] *= up
            body[:, -window:] *= up[::-1]
            out[:, pos:pos + cp + N + window] += body
        else:
            out[:, pos:pos + cp + N] = body
        pos += cp + N
    out = out[:, :total]
    return out[0] if squeeze else out


def ofdm_demodulate(x, carrier: Carrier, n_slots: int | None = None, cp_fraction: float = 0.75,
                    timing_offset: int = 0, first_slot: int = 0) -> np.ndarray:
    """Grid ``(n_rx, n_sc, n_symbols)`` from a time signal ``(n_rx, n_samples)`` (or 1-D).

    The FFT window of each symbol starts ``cp_fraction`` of the way into the cyclic prefix
    (0 = at its start, 1 = at its end) plus ``timing_offset`` samples, and the phase ramp of
    the early start is removed. Paths delayed by up to ``cp_fraction * N_CP`` samples and
    pre-cursors (band-limiting, early timing) of up to ``(1 - cp_fraction) * N_CP`` samples then
    give exactly one complex gain per resource element. The default 0.75 keeps three quarters
    of the CP for the delay spread.
    """
    y = np.asarray(x)
    squeeze = y.ndim == 1
    if squeeze:
        y = y[None]
    N = carrier.nfft
    if n_slots is None:
        n_slots = 1
        while carrier.slot_samples(n_slots + 1, first_slot) <= y.shape[1]:
            n_slots += 1
    cps = carrier.cp_lengths(n_slots, first_slot)
    starts = carrier.symbol_starts(n_slots, first_slot)
    bins = carrier.fft_bins()
    S = cps.size
    out = np.empty((y.shape[0], carrier.n_sc, S), complex)
    for s in range(S):
        adv = round(cp_fraction * float(cps[s]))
        a = starts[s] + adv + timing_offset
        seg = y[:, a:a + N]
        if seg.shape[1] < N:
            seg = np.concatenate([seg, np.zeros((y.shape[0], N - seg.shape[1]), complex)], axis=1)
        F = np.fft.fft(seg, axis=1) / np.sqrt(N)
        # window starts (cp - adv - offset) samples before the useful part: undo that cyclic shift
        shift = cps[s] - adv - timing_offset
        ramp = np.exp(2j * np.pi * np.arange(N) * shift / N)
        out[:, :, s] = (F * ramp[None])[:, bins]
    return out[0] if squeeze else out


def phase_compensation(carrier: Carrier, frequency: float, n_slots: int = 1, first_slot: int = 0) -> np.ndarray:
    """The phase of every symbol ``(n_symbols,)`` that a transmitter at the carrier ``frequency``
    (Hz) puts on its baseband signal, so that the upconversion of TS 38.211 Clause 5.4 starts
    each symbol with phase zero while its oscillator runs on.

    A transmitter multiplies its grid with it before :func:`ofdm_modulate`; a receiver
    multiplies the grid of :func:`ofdm_demodulate` with its conjugate."""
    slot = first_slot % carrier.slots_per_subframe
    before = carrier.slot_samples(slot) if slot else 0
    useful = before + carrier.symbol_starts(n_slots, first_slot) + carrier.cp_lengths(n_slots, first_slot)
    per_subframe = carrier.slot_samples(carrier.slots_per_subframe)
    useful = useful % per_subframe                             # the clause counts from the start of the subframe
    # whole turns are taken out with integers: f0 t is some 10^7 turns
    turns = useful * (int(round(frequency)) % int(carrier.sample_rate)) % int(carrier.sample_rate)
    return np.exp(-2j * np.pi * turns / carrier.sample_rate)


def psd(x, sample_rate: float, nfft: int = 1024, overlap: float = 0.5):
    """Welch power spectral density, Hann window: ``(freq_hz, psd_db)`` (centred, normalised so
    the peak of an OFDM signal's in-band PSD is near 0 dB)."""
    x = np.asarray(x).ravel()
    w = np.hanning(nfft)
    step = max(1, int(nfft * (1 - overlap)))
    segs = [x[i:i + nfft] * w for i in range(0, x.size - nfft + 1, step)]
    if not segs:
        raise ValueError("signal shorter than nfft")
    P = np.mean([np.abs(np.fft.fft(s)) ** 2 for s in segs], axis=0)
    P = np.fft.fftshift(P)
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / sample_rate))
    db = 10 * np.log10(P / np.median(P[np.abs(f) < 0.25 * sample_rate * 0.5]) + 1e-30)
    return f, db


def papr_ccdf(x, carrier: Carrier | None = None, levels_db=None, per_symbol: bool = True):
    """CCDF of the peak-to-average power ratio: ``(levels_db, P(PAPR > level))``.

    With ``carrier`` and ``per_symbol`` the PAPR is measured per OFDM symbol (useful part)."""
    x = np.asarray(x).ravel()
    if levels_db is None:
        levels_db = np.arange(0, 14.01, 0.25)
    if carrier is not None and per_symbol:
        N = carrier.nfft
        n_slots = 1
        while carrier.slot_samples(n_slots + 1) <= x.size:
            n_slots += 1
        st = carrier.symbol_starts(n_slots) + carrier.cp_lengths(n_slots)
        p = np.array([np.max(np.abs(x[a:a + N]) ** 2) / np.mean(np.abs(x[a:a + N]) ** 2) for a in st])
    else:
        p = np.array([np.max(np.abs(x) ** 2) / np.mean(np.abs(x) ** 2)])
    pd = 10 * np.log10(p)
    lv = np.asarray(levels_db, float)
    return lv, np.array([(pd > v).mean() for v in lv])
