"""NR numerologies, frame structure and carriers (3GPP TS 38.211 Clause 4, TS 38.104 Clause 5.3).

Time is counted in the NR basic unit ``T_c = 1 / (480 kHz * 4096)``; ``kappa = T_s / T_c = 64``
(TS 38.211 Clause 4.1). Cyclic prefix lengths follow Clause 5.3.1:

* useful symbol ``N_u = 2048 kappa 2^-mu``;
* normal CP ``N_CP = 144 kappa 2^-mu``, plus ``16 kappa`` for symbols ``l = 0`` and
  ``l = 7 2^mu`` of every subframe (so each half subframe lasts exactly 0.5 ms);
* extended CP ``N_CP = 512 kappa 2^-mu`` (only mu = 2).

A :class:`Carrier` samples this structure with an FFT of ``nfft`` points, giving the sample rate
``nfft * subcarrier spacing`` and integer CP lengths for every FFT size from 128 up.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

T_C = 1.0 / (480e3 * 4096)
KAPPA = 64
N_SC_RB = 12

#: TS 38.211 Table 4.2-1: subcarrier spacing (kHz) and supported cyclic prefixes per mu.
NUMEROLOGIES = {0: (15, ("normal",)), 1: (30, ("normal",)), 2: (60, ("normal", "extended")),
                3: (120, ("normal",)), 4: (240, ("normal",)), 5: (480, ("normal",)),
                6: (960, ("normal",))}

_BW = None


def _bandwidth_tables():
    global _BW
    if _BW is None:
        with open(os.path.join(os.path.dirname(__file__), "data", "nr_bandwidths.json"), encoding="utf-8") as f:
            _BW = json.load(f)
    return _BW


def mu_from_scs(scs_khz: float) -> int:
    """NR numerology mu for a subcarrier spacing of 15 * 2^mu kHz (TS 38.211 Table 4.2-1)."""
    for mu, (s, _) in NUMEROLOGIES.items():
        if abs(s - scs_khz) < 1e-9:
            return mu
    raise ValueError(f"subcarrier spacing {scs_khz} kHz is not an NR numerology (15 * 2^mu, mu = 0..6)")


def n_rb(bandwidth_mhz: float, scs_khz: float, fr: str | None = None) -> int:
    """Transmission bandwidth configuration N_RB (TS 38.104 Tables 5.3.2-1/-2/-3).

    ``fr`` is ``"FR1"``, ``"FR2-1"`` or ``"FR2-2"``; by default the first table that has the
    combination is used (FR1, then FR2-1, then FR2-2).
    """
    tabs = _bandwidth_tables()["tables"]
    order = [fr] if fr else ["FR1", "FR2-1", "FR2-2"]
    key_s, key_b = f"{scs_khz:g}", f"{bandwidth_mhz:g}"
    for name in order:
        v = tabs.get(name, {}).get(key_s, {}).get(key_b)
        if v is not None:
            return int(v)
    raise ValueError(f"no NR transmission bandwidth configuration for {bandwidth_mhz:g} MHz at "
                     f"{scs_khz:g} kHz (TS 38.104 Tables 5.3.2-1..3)")


def bandwidth_table(fr: str = "FR1") -> dict:
    """``{scs_khz: {bandwidth_mhz: N_RB}}`` from TS 38.104 for ``fr``."""
    t = _bandwidth_tables()["tables"][fr]
    return {float(s): {float(b): n for b, n in row.items()} for s, row in t.items()}


@dataclass
class Carrier:
    """An NR carrier: numerology, size and the sampled OFDM symbol structure.

    Give either ``n_rb`` or ``bandwidth_mhz`` (looked up in TS 38.104). ``nfft`` defaults to
    the smallest power of two with at least ``n_sc / 0.85`` points (4096 for 273 RB).
    ``n_start`` is N_grid^start, the common resource block where the carrier's grid begins
    (TS 38.211 4.4.2); reference-signal sequences count from common resource block 0.
    """

    n_rb: int | None = None
    scs_khz: float = 30.0
    cp: str = "normal"
    bandwidth_mhz: float | None = None
    nfft: int | None = None
    fr: str | None = None
    n_start: int = 0
    mu: int = field(init=False)

    def __post_init__(self):
        self.mu = mu_from_scs(self.scs_khz)
        if self.cp not in NUMEROLOGIES[self.mu][1]:
            raise ValueError(f"{self.cp} cyclic prefix is not supported for mu = {self.mu} (TS 38.211 Table 4.2-1)")
        if self.n_rb is None:
            if self.bandwidth_mhz is None:
                raise ValueError("give n_rb or bandwidth_mhz")
            self.n_rb = n_rb(self.bandwidth_mhz, self.scs_khz, self.fr)
        if self.n_rb < 1 or self.n_rb > 275:
            raise ValueError("n_rb must be 1..275")
        if self.n_start < 0:
            raise ValueError("n_start must be >= 0")
        if self.nfft is None:
            self.nfft = max(128, 1 << math.ceil(math.log2(self.n_sc / 0.85)))
        if self.nfft & (self.nfft - 1) or self.nfft < 128:
            raise ValueError("nfft must be a power of two >= 128")
        if self.nfft < self.n_sc:
            raise ValueError("nfft must be at least the number of subcarriers")

    # --- frame structure -------------------------------------------------------------
    @property
    def scs(self) -> float:
        """Subcarrier spacing in Hz."""
        return self.scs_khz * 1e3

    @property
    def n_sc(self) -> int:
        return self.n_rb * N_SC_RB

    @property
    def symbols_per_slot(self) -> int:
        return 14 if self.cp == "normal" else 12

    @property
    def slots_per_subframe(self) -> int:
        return 2 ** self.mu

    @property
    def slots_per_frame(self) -> int:
        return 10 * 2 ** self.mu

    @property
    def symbols_per_subframe(self) -> int:
        return self.symbols_per_slot * self.slots_per_subframe

    @property
    def sample_rate(self) -> float:
        return self.nfft * self.scs

    @property
    def occupied_bandwidth(self) -> float:
        return self.n_sc * self.scs

    def cp_tc(self, l_sf: int) -> int:
        """CP length in units of T_c for symbol ``l_sf`` of a subframe (TS 38.211 Clause 5.3.1)."""
        if self.cp == "extended":
            return 512 * KAPPA // 2 ** self.mu
        n = 144 * KAPPA // 2 ** self.mu
        if l_sf % (7 * 2 ** self.mu) == 0:
            n += 16 * KAPPA
        return n

    @property
    def nu_tc(self) -> int:
        return 2048 * KAPPA // 2 ** self.mu

    def cp_samples(self, l_sf: int) -> int:
        """CP length in samples at this carrier's sample rate."""
        num = self.cp_tc(l_sf) * self.nfft
        den = self.nu_tc
        if num % den:
            raise ValueError("CP is not an integer number of samples; use a larger nfft")
        return num // den

    def cp_lengths(self, n_slots: int = 1, first_slot: int = 0) -> np.ndarray:
        """CP lengths in samples of all symbols in ``n_slots`` slots starting at slot ``first_slot``
        of a subframe-aligned slot count."""
        L = self.symbols_per_slot
        out = []
        for s in range(first_slot, first_slot + n_slots):
            for l in range(L):
                l_sf = (s % self.slots_per_subframe) * L + l
                out.append(self.cp_samples(l_sf))
        return np.array(out, int)

    def symbol_starts(self, n_slots: int = 1, first_slot: int = 0) -> np.ndarray:
        """Sample index where each symbol (its CP) starts."""
        lens = self.cp_lengths(n_slots, first_slot) + self.nfft
        return np.concatenate([[0], np.cumsum(lens)[:-1]])

    def symbol_times(self, n_slots: int = 1, first_slot: int = 0, where: str = "centre") -> np.ndarray:
        """Time (s) of each symbol relative to the start of the first slot: ``"start"`` (CP start),
        ``"useful"`` (end of CP) or ``"centre"`` (middle of the useful part)."""
        st = self.symbol_starts(n_slots, first_slot).astype(float)
        cp = self.cp_lengths(n_slots, first_slot)
        off = {"start": 0.0, "useful": 0.0, "centre": 0.5 * self.nfft}[where]
        if where != "start":
            st = st + cp
        return (st + off) / self.sample_rate

    def slot_samples(self, n_slots: int = 1, first_slot: int = 0) -> int:
        return int(np.sum(self.cp_lengths(n_slots, first_slot) + self.nfft))

    def subcarrier_frequencies(self) -> np.ndarray:
        """Baseband frequency (Hz) of each subcarrier k = 0..n_sc-1: (k - n_sc/2) * scs,
        as in the OFDM baseband signal of TS 38.211 Clause 5.3.1 (k0 = 0)."""
        return (np.arange(self.n_sc) - self.n_sc // 2) * self.scs

    def fft_bins(self) -> np.ndarray:
        """FFT bin of each subcarrier."""
        return (np.arange(self.n_sc) - self.n_sc // 2) % self.nfft

    def describe(self) -> dict:
        return {"mu": self.mu, "scs_khz": self.scs_khz, "cp": self.cp, "n_rb": self.n_rb,
                "n_sc": self.n_sc, "nfft": self.nfft, "sample_rate_hz": self.sample_rate,
                "symbols_per_slot": self.symbols_per_slot, "slot_duration_s": 1e-3 / 2 ** self.mu,
                "occupied_bandwidth_hz": self.occupied_bandwidth,
                "cp_samples": sorted(set(self.cp_lengths(self.slots_per_subframe).tolist()))}

    def __repr__(self):
        return (f"Carrier(n_rb={self.n_rb}, scs_khz={self.scs_khz:g}, cp={self.cp!r}, nfft={self.nfft}, "
                f"fs={self.sample_rate / 1e6:g} MHz)")
