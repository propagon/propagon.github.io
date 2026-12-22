"""Numerologies and bandwidths beyond NR's limits, and how to choose a subcarrier spacing.

Powered by JuliaSpace LLC.

NR stops at 275 resource blocks, a 4096-point FFT and subcarriers of 15 to 960 kHz. Studies of
wider carriers (400 MHz and more near 7 GHz, several GHz at sub-THz) need larger grids or wider
subcarriers. :class:`WideCarrier` is a :class:`~propagon.link.Carrier` without those limits; every
function that takes a carrier (OFDM, reference signals, :func:`~propagon.link.run_coded`) takes it.
:func:`numerology_tradeoff` compares subcarrier spacings on one channel: prefix overhead, delay
spread beyond the prefix, Doppler and phase noise.

At NR's own spacings (``15 * 2^mu`` kHz, ``mu`` 0 to 6) the frame is NR's (TS 38.211 Clause 5.3.1). Any
other spacing, or an explicit ``cp_fraction``, gives slots of 14 symbols with equal prefixes (by default
``144 / 2048`` of a symbol, NR's normal one): the 0.52 us that NR adds to a prefix twice per
subframe would last a whole symbol at 1920 kHz.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .numerology import KAPPA, N_SC_RB, Carrier


@dataclass(repr=False)
class WideCarrier(Carrier):
    """A carrier of any size and subcarrier spacing.

    Give ``n_rb``, or ``bandwidth_mhz`` with ``utilisation`` (the occupied share of the channel
    bandwidth, default 0.95; NR reaches 0.90 to 0.98). ``cp_fraction`` replaces NR's prefixes by one
    length for all symbols, as a fraction of the useful symbol. ``nfft`` defaults to the smallest power
    of two of at least ``n_sc / 0.85`` points, without an upper limit.
    """

    cp_fraction: float | None = None
    utilisation: float = 0.95
    nr_rule: bool = field(init=False)

    def __post_init__(self):
        if self.scs_khz <= 0:
            raise ValueError("the subcarrier spacing must be positive")
        m = math.log2(self.scs_khz / 15)
        whole = abs(m - round(m)) < 1e-9 and 0 <= round(m) <= 6
        self.mu = int(round(m)) if whole else 0
        self.nr_rule = whole and self.cp_fraction is None and self.cp == "normal"
        if self.cp != "normal":
            raise ValueError("use cp_fraction for prefixes other than NR's normal one")
        if self.cp_fraction is not None and not 0 <= self.cp_fraction <= 1:
            raise ValueError("cp_fraction must be between 0 and 1")
        if self.n_rb is None:
            if self.bandwidth_mhz is None:
                raise ValueError("give n_rb or bandwidth_mhz")
            if not 0 < self.utilisation <= 1:
                raise ValueError("utilisation must be in (0, 1]")
            self.n_rb = int(self.utilisation * self.bandwidth_mhz * 1e3 / (N_SC_RB * self.scs_khz) + 1e-9)
        if self.n_rb < 1:
            raise ValueError("the bandwidth holds no resource block of this subcarrier spacing")
        if self.n_start < 0:
            raise ValueError("n_start must be >= 0")
        if self.nfft is None:
            self.nfft = max(128, 1 << math.ceil(math.log2(self.n_sc / 0.85)))
        if self.nfft & (self.nfft - 1) or self.nfft < 128 or self.nfft < self.n_sc:
            raise ValueError("nfft must be a power of two, at least 128 and at least n_sc")

    @property
    def slots_per_subframe(self) -> int:
        """Slots per millisecond under NR's rule; 1 (every slot is alike) otherwise."""
        return 2 ** self.mu if self.nr_rule else 1

    @property
    def slots_per_frame(self) -> int:
        return 10 * self.slots_per_subframe

    def cp_samples(self, l_sf: int) -> int:
        if not self.nr_rule:
            return round((144 / 2048 if self.cp_fraction is None else self.cp_fraction) * self.nfft)
        n = 144 * self.nfft // 2048
        if l_sf % (7 * 2 ** self.mu) == 0:
            n += 16 * KAPPA * self.nfft // (2048 * KAPPA // 2 ** self.mu)
        return n

    @property
    def slot_duration(self) -> float:
        """Mean duration of a slot (s)."""
        k = self.slots_per_subframe
        return self.slot_samples(k) / k / self.sample_rate

    def describe(self) -> dict:
        cps = sorted(set(self.cp_lengths(self.slots_per_subframe).tolist()))
        return {"mu": self.mu if self.nr_rule else None, "scs_khz": self.scs_khz, "cp": self.cp,
                "n_rb": self.n_rb, "n_sc": self.n_sc, "nfft": self.nfft, "sample_rate_hz": self.sample_rate,
                "symbols_per_slot": self.symbols_per_slot, "slot_duration_s": self.slot_duration,
                "occupied_bandwidth_hz": self.occupied_bandwidth, "cp_samples": cps}


@dataclass
class NumerologyResult:
    """One subcarrier spacing of :func:`numerology_tradeoff`; losses are SIRs in dB."""

    scs: float
    cp: float                    # prefix (s)
    cp_overhead: float
    n_fft: int                   # FFT points for the bandwidth
    doppler_sir_db: float
    delay_sir_db: float          # paths beyond the prefix
    phase_noise_sir_db: float
    sir_db: float                # all three
    efficiency: float            # bits per second per hertz at the given SNR, prefix included


def delay_sir(delays, powers, cp: float, symbol: float) -> float:
    """SIR (dB) of OFDM when paths fall beyond the prefix: inter-symbol plus inter-carrier.

    Uncorrelated paths of mean ``powers`` at ``delays`` (s); a path ``e`` seconds beyond the prefix
    keeps ``(1 - e / T)`` of its amplitude in a symbol of length ``T`` and turns the rest of its power
    into interference. Paths of one symbol or more beyond the prefix are all interference."""
    p = np.asarray(powers, float) / np.sum(powers)
    c = np.clip(1 - np.maximum(np.asarray(delays, float) - cp, 0) / symbol, 0, 1)
    s = float(np.sum(p * c ** 2))
    return float(10 * np.log10(max(s, 1e-300) / max(1 - s, 1e-12)))


def numerology_tradeoff(scs_list, bandwidth: float, max_doppler: float = 0.0, delays=(0.0,), powers=(1.0,),
                        phase_noise=None, snr_db: float = 20.0, cp_fraction: float = 144 / 2048) -> list:
    """Compare subcarrier spacings (Hz) for one channel: a list of :class:`NumerologyResult`.

    ``max_doppler`` in Hz (Jakes), ``delays`` / ``powers`` of the paths (s, linear), ``phase_noise`` a
    :class:`~propagon.link.PhaseNoise` or a list of them (transmitter and receiver); the common phase
    error of each symbol is taken as corrected. ``efficiency`` is ``log2(1 + SINR)`` less the prefix,
    a guide to the best spacing rather than a throughput."""
    from .impairments import phase_noise_evm
    from .multicarrier import doppler_sir

    pns = [] if phase_noise is None else (list(phase_noise) if isinstance(phase_noise, (list, tuple)) else [phase_noise])
    out = []
    for scs in scs_list:
        T = 1.0 / float(scs)
        cp = cp_fraction * T
        dop = doppler_sir(scs, max_doppler) if max_doppler > 0 else math.inf
        dly = delay_sir(delays, powers, cp, T)
        e = phase_noise_evm(pns, scs, sample_rate=max(bandwidth, 4 * scs))["ici"] if pns else 0.0
        pnl = math.inf if e <= 0 else -10 * math.log10(e)
        inv = sum(0.0 if math.isinf(v) else 10 ** (-v / 10) for v in (dop, dly, pnl))
        n_sc = bandwidth / scs
        out.append(NumerologyResult(
            float(scs), cp, cp_fraction / (1 + cp_fraction), max(128, 1 << math.ceil(math.log2(max(n_sc, 1) / 0.85))),
            dop, dly, pnl, math.inf if inv == 0 else -10 * math.log10(inv),
            math.log2(1 + 1 / (inv + 10 ** (-snr_db / 10))) / (1 + cp_fraction)))
    return out
