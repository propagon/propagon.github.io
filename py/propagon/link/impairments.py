"""Hardware impairments of the radio front end (Propagon Link 1.4, Link 2.0 module 4).

Transmitter and receiver impairments on the complex baseband time signal, their 3GPP models
and limits, and the receiver functions that cope with them.

* Phase noise (:class:`PhaseNoise`): the single-sideband PSD L(f) of the 3GPP models - TR 38.803
  V14.5.0 Example 1 (multi-pole/zero model at 29.55, 45 and 70 GHz, Tables 6.1.10-1 and
  6.1.10.1-2/-3), Example 2 (PLL model with reference, PLL and VCO parts, Table 6.1.11.2-1,
  UE = model 1, BS = model 2) and TR 38.808 V17.0.0 sets 1 and 2 and its BS fit (Tables
  4.2.3.1-1, 4.2.3.2-1, 4.2.3.3-1) - or a free-running (Wiener) oscillator. A phase sequence
  with that PSD is drawn by shaping white Gaussian noise in frequency (the phase's two-sided PSD
  equals L(|f|)). :func:`phase_noise_evm` splits its effect on an OFDM symbol into the common
  phase error (CPE) and inter-carrier interference (ICI).
* Power amplifier (:class:`PowerAmplifier`): the memoryless polynomial and generalized memory
  polynomial (GMP) models of TR 38.803 Annex A.1 (2.1 GHz GaAs and GaN, 28 GHz CMOS and GaN; the
  inputs are normalised so that ``|x| <= 1`` is the valid range and the small-signal gain is 1),
  or the Rapp, Saleh and Ghorbani models of Annex A with your parameters. The operating point is
  the input back-off below ``|x| = 1``; ``dpd=True`` adds a memory-polynomial digital
  predistorter (indirect learning). :func:`aclr` measures the adjacent channel leakage ratio
  as TS 38.104 V20.1.0 6.6.3 (BS) or TS 38.101-1 V20.1.0 6.5.2.4.1 (UE) define it.
* IQ imbalance and LO leakage (:func:`iq_imbalance`, :func:`lo_leakage`), blind receiver IQ
  compensation (:func:`iq_compensate`).
* Converters (:func:`quantize`): uniform ADC/DAC with an automatic gain control and a clipping
  level; :func:`quantizer_sndr` gives the Gaussian-input theory (Bussgang).
* Frequency, sampling-clock and timing offsets (:func:`frequency_offset`, :func:`resample`).
* :class:`Impairments` chains them (transmitter: DAC, IQ modulator, LO leakage, phase noise, PA;
  receiver: phase noise, frequency and clock error, timing, IQ demodulator, ADC) and plugs into
  :func:`~propagon.link.run_coded` (``impairments=``), whose receiver can remove the frequency
  offset from the cyclic prefix (:func:`correct_cfo`) and track the phase with the PT-RS
  (:func:`ptrs_phase`), ``phase_tracking="cfo"``, ``"ptrs"`` or ``"cfo+ptrs"``.
* :func:`measure_evm` measures EVM the way TS 38.104 Annexes B (FR1) and C (FR2) define it:
  frequency offset removed per slot, the FFT window at both ends of the EVM window W (Tables
  B.5.2-x / C.5.2-x), a zero-forcing equalizer from the DM-RS averaged over the measurement
  and smoothed over 19 DM-RS subcarriers, the larger of the two EVMs.

The limits these impairments are held against (EVM, frequency error, ACLR, carrier leakage, IQ
image) are in :func:`requirements`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cache

import numpy as np

from .metrics import evm
from .numerology import Carrier
from .tables import impairment_tables

_trap = getattr(np, "trapezoid", None) or np.trapz

__all__ = [
    "PHASE_NOISE_MODELS",
    "EVMResult",
    "Impairments",
    "PhaseNoise",
    "PowerAmplifier",
    "aclr",
    "cfo_estimate",
    "channel_bandwidth",
    "correct_cfo",
    "correct_phase",
    "evm",
    "evm_limit",
    "evm_window",
    "frequency_offset",
    "image_rejection_db",
    "iq_coefficients",
    "iq_compensate",
    "iq_imbalance",
    "lo_leakage",
    "measure_evm",
    "optimal_clip",
    "pa_models",
    "phase_noise_evm",
    "ptrs_phase",
    "quantize",
    "quantizer_sndr",
    "requirements",
    "resample",
    "spectrum",
]

PHASE_NOISE_MODELS = ("38.803-ex1", "38.803-ex2", "38.808-set1", "38.808-set2", "38.808-bs", "wiener")


# ------------------------------------------------------------------------- requirements
def requirements() -> dict:
    """RF requirements: ``{"ts38104": ..., "ts38101_1": ...}`` (EVM in %, frequency error in ppm,
    ACLR in dB, carrier leakage and IQ image in dBc / dB, EVM window tables)."""
    return impairment_tables()["requirements"]


def evm_limit(scheme: str, side: str = "bs", fc: float | None = None) -> float | None:
    """EVM requirement in % for a modulation (TS 38.104 Table 6.5.2.2-1 / 9.6.2.3-1 for the BS,
    TS 38.101-1 Table 6.4.2.1-1 for the UE); None where none is specified."""
    key = scheme.lower().replace(" ", "")
    if side == "ue":
        return requirements()["ts38101_1"]["evm_percent"].get(key)
    r = requirements()["ts38104"]
    if fc is not None and fc > 24e9:
        v = r["evm_percent_fr2"].get(key)
        return None if v is None else v["evm"]
    v = r["evm_percent"].get(key)
    if isinstance(v, dict):
        return v["fc_le_4.2ghz"] if (fc is None or fc <= 4.2e9) else v["fc_gt_4.2ghz"]
    return v


# ------------------------------------------------------------------------- phase noise
def _pz(f, psd0, zeros, poles):
    s = np.full_like(f, psd0, dtype=float)
    for fz, a in zeros:
        s *= 1 + (f / fz) ** a
    for fp, a in poles:
        s /= 1 + (f / fp) ** a
    return s


@dataclass
class PhaseNoise:
    """Oscillator phase noise: single-sideband PSD ``L(f)`` (dBc/Hz) and phase sequences.

    Build it with :meth:`from_3gpp` or :meth:`wiener`. ``psd0``, ``zeros`` and ``poles`` give the
    multi-pole/zero model ``L(f) = psd0 prod(1 + (f/fz)^az) / prod(1 + (f/fp)^ap)``; ``parts``
    the PLL model of TR 38.803 Example 2 (``(psd0, fz, k, region)`` with region "in" below the
    loop bandwidth and "out" above); ``linewidth`` a Wiener oscillator with that 3 dB linewidth
    (``L(f) = linewidth / (2 pi f^2)``). ``scale_db`` is added everywhere (frequency scaling).
    """

    name: str = "none"
    fc: float = 0.0
    psd0: float = 0.0
    zeros: tuple = ()
    poles: tuple = ()
    parts: tuple = ()
    loop_bw: float | None = None
    linewidth: float | None = None
    scale_db: float = 0.0
    valid_from: float = 0.0
    note: str = ""

    @classmethod
    def from_3gpp(cls, model: str = "38.803-ex2", fc: float = 28e9, side: str = "ue") -> PhaseNoise:
        """A 3GPP phase noise model at carrier frequency ``fc`` (Hz) for ``side`` "ue" or "bs".

        * ``"38.803-ex1"`` - TR 38.803 Example 1 (measured CMOS PLL): the 29.55, 45 or 70 GHz
          parameter set nearest to ``fc`` (in log frequency), scaled by 20 log10(fc / f_set);
          the same for UE and BS.
        * ``"38.803-ex2"`` - TR 38.803 Example 2: model 1 (UE, CMOS, loop bandwidth 187 kHz) or
          model 2 (BS, GaAs, 112 kHz), PSD0 = FOM + 20 log10(fc) - 10 log10(P / 1 mW).
        * ``"38.808-set1"`` - TR 38.808 set 1: PSD0 = (fc / 3.55 GHz)^2 10^(DM/10) and a zero at
          fc / 44.8, design margin DM 0 dB (BS) or 5 dB (UE).
        * ``"38.808-set2"`` - TR 38.808 set 2 (a 70 GHz UE PLL), scaled by 20 log10(fc / 70 GHz).
        * ``"38.808-bs"`` - the BS curve fit of TR 38.808 Table 4.2.3.3-1 (70 GHz), scaled.

        Scaling with 20 dB per decade of carrier frequency is the rule TR 38.808 4.2.3.3 uses to
        compare models; between the three TR 38.803 Example 1 sets it is Propagon's choice.
        """
        t = impairment_tables()["phase_noise"]
        side = side.lower()
        if side not in ("ue", "bs"):
            raise ValueError("side must be 'ue' or 'bs'")
        fc = float(fc)
        if fc <= 0:
            raise ValueError("fc must be positive")
        if model == "38.803-ex1":
            sets = t["tr38803"]["ex1"]
            key = min(sets, key=lambda k: abs(math.log(fc / sets[k]["fc_hz"])))
            d = sets[key]
            return cls(name=f"TR 38.803 Ex. 1 ({key} GHz set)", fc=fc, psd0=d["psd0"],
                       zeros=tuple(map(tuple, d["zeros"])), poles=tuple(map(tuple, d["poles"])),
                       scale_db=20 * math.log10(fc / d["fc_hz"]), valid_from=d["valid_from_hz"],
                       note=f"Table {d['table']}")
        if model == "38.803-ex2":
            d = t["tr38803"]["ex2"][side]
            parts = []
            for name, p in d["parts"].items():
                psd0_db = p["fom_db"] + 20 * math.log10(fc) - 10 * math.log10(p["p_mw"])
                parts.append((10 ** (psd0_db / 10), p["fz_hz"], p["k"], "in" if name in ("ref", "pll") else "out"))
            return cls(name=f"TR 38.803 Ex. 2, {d['model']}", fc=fc, parts=tuple(parts), loop_bw=d["loop_bw_hz"],
                       note="Table 6.1.11.2-1")
        if model == "38.808-set1":
            d = t["tr38808"]["set1"]
            dm = d["design_margin_db"][side]
            psd0 = (fc / d["psd0_ref_hz"]) ** d["psd0_exponent"] * 10 ** (dm / 10)
            zeros = [tuple(z) if not isinstance(z[0], str) else (fc / d["fz3_divisor"], z[1]) for z in d["zeros"]]
            return cls(name=f"TR 38.808 set 1, {side.upper()} (DM {dm:g} dB)", fc=fc, psd0=psd0, zeros=tuple(zeros),
                       poles=tuple(map(tuple, d["poles"])), note="Table 4.2.3.1-1")
        if model in ("38.808-set2", "38.808-bs"):
            d = t["tr38808"]["set2" if model == "38.808-set2" else "bs_fit"]
            label = "set 2 (70 GHz UE)" if model == "38.808-set2" else "BS fit (70 GHz)"
            return cls(name=f"TR 38.808 {label}", fc=fc, psd0=d["psd0"], zeros=tuple(map(tuple, d["zeros"])),
                       poles=tuple(map(tuple, d["poles"])), scale_db=20 * math.log10(fc / d["fc_hz"]),
                       valid_from=d.get("valid_from_hz", 0.0), note=f"Table {d['table']}")
        raise ValueError(f"unknown phase noise model {model!r}; one of {PHASE_NOISE_MODELS[:-1]}")

    @classmethod
    def wiener(cls, linewidth_hz: float, fc: float = 0.0) -> PhaseNoise:
        """A free-running oscillator: Wiener phase, Lorentzian line of 3 dB width ``linewidth_hz``."""
        if linewidth_hz <= 0:
            raise ValueError("linewidth must be positive")
        return cls(name=f"Wiener, {linewidth_hz:g} Hz linewidth", fc=fc, linewidth=float(linewidth_hz))

    def psd(self, f) -> np.ndarray:
        """Single-sideband phase noise ``L(f)`` (linear, 1/Hz) at offsets ``f`` (Hz)."""
        f = np.abs(np.asarray(f, float))
        if self.linewidth is not None:
            with np.errstate(divide="ignore"):
                s = self.linewidth / (2 * np.pi * f ** 2)
        elif self.parts:
            inn = np.zeros_like(f)
            out = np.zeros_like(f)
            for psd0, fz, k, region in self.parts:
                num = 1.0 if fz is None else 1 + (f / fz) ** k
                v = psd0 * num / (1 + f ** k)
                if region == "in":
                    inn += v
                else:
                    out += v
            s = np.where(f <= self.loop_bw, inn, out)
        else:
            s = _pz(f, self.psd0, self.zeros, self.poles)
        return s * 10 ** (self.scale_db / 10)

    def psd_db(self, f) -> np.ndarray:
        """``L(f)`` in dBc/Hz."""
        with np.errstate(divide="ignore"):
            return 10 * np.log10(self.psd(f))

    def variance(self, f_lo: float = 1e3, f_hi: float = 1e9, n: int = 4000) -> float:
        """Phase variance (rad^2) between offsets ``f_lo`` and ``f_hi``: ``2 integral L(f) df``."""
        f = np.geomspace(f_lo, f_hi, n)
        return float(2 * _trap(self.psd(f), f))

    def rms_degrees(self, f_lo: float = 1e3, f_hi: float = 1e9) -> float:
        """Integrated RMS phase error in degrees between ``f_lo`` and ``f_hi``."""
        return math.degrees(math.sqrt(self.variance(f_lo, f_hi)))

    def generate(self, n: int, sample_rate: float, rng=None, size: int | None = None,
                 f_lo: float = 1.0) -> np.ndarray:
        """Phase sequence(s) (rad) of ``n`` samples at ``sample_rate``: shape ``(n,)`` or ``(size, n)``.

        White Gaussian noise is shaped in frequency so that the phase's two-sided PSD is
        ``L(|f|)`` from ``f_lo`` up to ``sample_rate / 2``: the part from ``sample_rate / n`` up
        on the block's own FFT grid, the slower part (the drift within the block) on a coarse
        grid of resolution ``f_lo`` (at most 2^20 points), interpolated. A Wiener oscillator is
        drawn exactly as a random walk.
        """
        rng = np.random.default_rng(rng)
        m = 1 if size is None else int(size)
        n = int(n)
        if self.linewidth is not None:
            step = np.sqrt(2 * np.pi * self.linewidth / sample_rate)
            phi = np.cumsum(rng.standard_normal((m, n)) * step, axis=1)
            phi -= phi[:, :1]
            return phi[0] if size is None else phi
        phi = _shaped(self.psd, n, sample_rate, rng, m, lambda f: f > 0)
        fc = sample_rate / n
        if f_lo < fc:
            fs_l = 32 * fc
            n_l = min(1 << 20, 1 << math.ceil(math.log2(fs_l / f_lo)))
            slow = _shaped(self.psd, n_l, fs_l, rng, m, lambda f: (f > 0) & (f < fc))
            t = np.arange(n) / sample_rate
            tl = np.arange(34) / fs_l
            phi = phi + np.stack([np.interp(t, tl, r[:34]) for r in slow])
        return phi[0] if size is None else phi


def _shaped(psd, n, fs, rng, m, keep):
    """``m`` real Gaussian sequences of ``n`` samples at ``fs`` with two-sided PSD ``psd(|f|)`` on
    the FFT bins where ``keep(f)``."""
    f = np.fft.rfftfreq(n, 1.0 / fs)
    S = np.where(keep(f), psd(np.maximum(f, 1e-300)), 0.0)
    X = np.sqrt(S * fs * n / 2) * (rng.standard_normal((m, f.size)) + 1j * rng.standard_normal((m, f.size)))
    if n % 2 == 0:
        X[:, -1] = np.sqrt(S[-1] * fs * n) * rng.standard_normal(m)
    return np.fft.irfft(X, n=n, axis=1)


def _sinc2(x):
    return np.sinc(x) ** 2


def phase_noise_evm(pn, scs_hz: float, sample_rate: float | None = None,
                    dmrs_symbols=(2,), data_symbols=None, cp_fraction: float = 0.0703,
                    f_lo: float = 1.0, n: int = 6000) -> dict:
    """The phase noise error of OFDM symbols in a slot (small-angle approximation).

    With useful symbol length ``T = 1 / scs`` and the phase's two-sided PSD ``L(|f|)``:

    * ``ici`` = ``2 integral L(f) (1 - sinc^2(f T)) df`` - power leaking to other subcarriers
      (what is left with perfect common-phase tracking);
    * ``cpe`` = ``2 integral L(f) sinc^2(f T) 2 (1 - cos(2 pi f D)) df`` - variance of a symbol's
      common phase error against the DM-RS symbol ``D`` seconds away that gave the channel
      estimate (the nearest of ``dmrs_symbols``), averaged over ``data_symbols`` (default: the
      other symbols of a 14-symbol slot), symbols ``(1 + cp_fraction) T`` apart;

    integrated from ``f_lo`` to ``sample_rate / 2`` (default 4096 subcarriers). ``pn`` is a
    :class:`PhaseNoise` or several (independent oscillators, e.g. the transmitter's and the
    receiver's: their PSDs add). Returns those, the total, and the EVMs (%) without and with
    ideal CPE correction.
    """
    pns = [pn] if isinstance(pn, PhaseNoise) else list(pn)
    T = 1.0 / scs_hz
    fs = sample_rate if sample_rate is not None else 4096 * scs_hz
    dm = sorted({int(v) for v in dmrs_symbols})
    data = [l for l in range(14) if l not in dm] if data_symbols is None else [int(v) for v in data_symbols]
    lags = np.array([min(abs(l - d) for d in dm) for l in data], float) * (1 + cp_fraction) * T
    f = np.geomspace(f_lo, fs / 2, n)
    L = sum(p.psd(f) for p in pns)
    w = L * _sinc2(f * T)
    ici = float(2 * _trap(L * (1 - _sinc2(f * T)), f))
    per = np.array([float(2 * _trap(w * 2 * (1 - np.cos(2 * np.pi * f * D)), f)) for D in lags])
    cpe = float(per.mean()) if per.size else 0.0
    return {"ici": ici, "cpe": cpe, "cpe_per_symbol": dict(zip(data, per.tolist())), "total": ici + cpe,
            "evm_no_tracking": 100 * math.sqrt(ici + cpe), "evm_cpe_corrected": 100 * math.sqrt(ici),
            "scs_hz": scs_hz, "sample_rate": fs}


# ------------------------------------------------------------------------- power amplifier
def pa_models() -> dict:
    """The TR 38.803 Annex A.1 PA models: ``{name: {...}}`` (coefficients as complex lists)."""
    return impairment_tables()["pa"]["tr38803"]


def _cv(v):
    return np.array([complex(a, b) for a, b in v])


def _shift(x, l):
    """x(n - l) with zeros outside the block (l may be negative)."""
    if l == 0:
        return x
    y = np.zeros_like(x)
    if l > 0:
        y[..., l:] = x[..., :-l]
    else:
        y[..., :l] = x[..., -l:]
    return y


def _resample_fft(x, n_out):
    """Band-limited resampling of the last axis to ``n_out`` samples (FFT zero-pad / truncate)."""
    n = x.shape[-1]
    if n_out == n:
        return x
    X = np.fft.fft(x, axis=-1)
    Y = np.zeros(x.shape[:-1] + (n_out,), complex)
    h = min(n, n_out) // 2
    Y[..., :h] = X[..., :h]
    Y[..., -h:] = X[..., -h:]
    return np.fft.ifft(Y, axis=-1) * (n_out / n)


def _horner(a, u):
    """``sum_k a_k u^k``."""
    g = np.zeros(np.shape(u), complex)
    for k in range(len(a) - 1, -1, -1):
        g = g * u + a[k]
    return g


def _static_gain(model, memory, r):
    """Gain of a TR 38.803 model for a constant envelope ``r`` (the GMP's terms summed)."""
    m = pa_models()[model]
    if not memory:
        return _horner(_cv(m["memoryless"]["a"]), r ** 2)
    d = m["gmp"]
    return sum(_horner(_cv(v), r ** 2) for v in (*d["a"].values(), *d["b"].values()))


@cache
def _saturation(model, memory) -> float:
    """Input amplitude (at most 1, the models' range) where the static output |g(r)| r peaks:
    above it the output is held (several fitted polynomials turn down before |x| = 1)."""
    r = np.linspace(0.0, 1.0, 1001)
    out = np.abs(_static_gain(model, memory, r)) * r
    return float(r[int(np.argmax(out))])


def _mp_basis(x, K, M, idx=None):
    """Memory-polynomial basis ``x(n-m) |x(n-m)|^(2k)``, k < K, m < M: ``(rows, K M)``."""
    cols = []
    for m in range(M):
        xm = _shift(x, m)
        if idx is not None:
            xm = xm[idx]
        a2 = np.abs(xm) ** 2
        p = xm
        for _ in range(K):
            cols.append(p)
            p = p * a2
    return np.stack(cols, axis=1)


@dataclass
class PowerAmplifier:
    """A power amplifier at an input back-off.

    ``model``: a TR 38.803 Annex A.1 model (``"2.1GHz-GaAs"``, ``"2.1GHz-GaN"``,
    ``"28GHz-CMOS"``, ``"28GHz-GaN"``; ``memory=True`` uses its GMP form, else the memoryless
    polynomial ``y = sum_k a_k x |x|^(2k)``), ``"rapp"`` (params ``G``, ``vsat``, ``p`` and the
    AM/PM ``A``, ``B``, ``q`` in degrees; defaults 1, 1, 2, 0, 1, 1), ``"saleh"`` (``aa``, ``ba``,
    ``ap``, ``bp``), ``"ghorbani"`` (``x1``..``x4``, ``y1``..``y4``), ``"poly"`` (``a``: memoryless
    coefficients) or ``"linear"``.

    ``backoff_db``: the input's mean power below ``|x| = 1`` (the models' saturation-normalised
    input; Rapp: below ``vsat``). TR 38.803 models are valid for ``|x| <= 1``; Propagon limits
    larger inputs, and inputs above the point where a model's output peaks (some fitted
    polynomials turn down before 1, e.g. 2.1GHz-GaN at 0.95), to that point, phase kept, so
    the output saturates. GMP models run at their sample rate
    (``sample_rate`` is required): the signal is resampled to it and back. With ``normalize`` the
    output is scaled to the input's mean power and its mean phase rotation (the Bussgang gain's
    angle) removed, so an SNR set after the PA stays the SNR; else it keeps the model's gain.

    ``dpd=True`` puts a memory-polynomial digital predistorter (odd orders up to ``dpd_order``,
    ``dpd_memory`` taps) in front of the PA, fitted to the signal itself by indirect learning
    (``dpd_iterations`` rounds) towards the PA's mean gain, keeping the round with the smallest
    error (no predistortion if none helps). It cannot push the output past saturation, so it
    helps from a back-off where the peaks still fit.
    """

    model: str = "28GHz-CMOS"
    memory: bool = False
    backoff_db: float = 10.0
    params: dict | None = None
    normalize: bool = True
    dpd: bool = False
    dpd_order: int = 7
    dpd_memory: int = 3
    dpd_iterations: int = 3

    def __post_init__(self):
        if self.model not in ("rapp", "saleh", "ghorbani", "poly", "linear") and self.model not in pa_models():
            raise ValueError(f"unknown PA model {self.model!r}; one of {sorted(pa_models())} or rapp, saleh, "
                             "ghorbani, poly, linear")
        if self.memory and self.model not in pa_models():
            raise ValueError("memory=True needs a TR 38.803 model (its GMP coefficients)")
        p = dict(self.params or {})
        if self.model == "saleh" and not {"aa", "ba", "ap", "bp"} <= set(p):
            raise ValueError("the Saleh model needs params aa, ba, ap, bp")
        if self.model == "ghorbani" and not {f"{c}{i}" for c in "xy" for i in range(1, 5)} <= set(p):
            raise ValueError("the Ghorbani model needs params x1..x4, y1..y4")
        if self.model == "poly" and "a" not in p:
            raise ValueError("the polynomial model needs params a (coefficients)")

    @property
    def label(self) -> str:
        if self.model in pa_models():
            return (f"TR 38.803 {self.model} PA, {'GMP' if self.memory else 'memoryless'}"
                    + (", DPD" if self.dpd else ""))
        return {"rapp": "Rapp PA", "saleh": "Saleh PA", "ghorbani": "Ghorbani PA", "poly": "polynomial PA",
                "linear": "linear PA"}[self.model]

    def _coeff(self):
        if self.model in pa_models():
            return _cv(pa_models()[self.model]["memoryless"]["a"])
        return np.asarray((self.params or {})["a"], complex)

    def gain(self, r) -> np.ndarray:
        """Memoryless complex gain ``y / x`` at input amplitudes ``r`` (AM/AM = |g| r, AM/PM = arg g)."""
        r = np.asarray(r, float)
        p = dict(self.params or {})
        if self.model == "linear":
            return np.ones_like(r, dtype=complex)
        if self.model == "rapp":
            G, vs, P = p.get("G", 1.0), p.get("vsat", 1.0), p.get("p", 2.0)
            A, B, q = p.get("A", 0.0), p.get("B", 1.0), p.get("q", 1.0)
            amp = G / (1 + (G * r / vs) ** (2 * P)) ** (1 / (2 * P))
            ph = A * r ** q / (1 + (r / B) ** q)
            return amp * np.exp(1j * np.radians(ph))
        if self.model == "saleh":
            amp = p["aa"] / (1 + p["ba"] * r ** 2)
            ph = p["ap"] * r ** 2 / (1 + p["bp"] * r ** 2)
            return amp * np.exp(1j * ph)
        if self.model == "ghorbani":
            rr = np.maximum(r, 1e-12)
            g = p["x1"] * rr ** p["x2"] / (1 + p["x3"] * rr ** p["x2"]) + p["x4"] * rr
            ph = p["y1"] * rr ** p["y2"] / (1 + p["y3"] * rr ** p["y2"]) + p["y4"] * rr
            return g / rr * np.exp(1j * ph)
        if self.model in pa_models():
            rs = _saturation(self.model, self.memory)
            g = _static_gain(self.model, self.memory, np.minimum(r, rs))
            return g * np.where(r > rs, rs / np.maximum(r, 1e-300), 1.0)    # output held above rs
        return _horner(self._coeff(), r ** 2)

    def am_am_pm(self, r=None):
        """``(r, output amplitude, phase in degrees)`` of the memoryless characteristic."""
        r = np.linspace(0, 1.2 if self.model in pa_models() else 2.0, 121) if r is None else np.asarray(r, float)
        g = self.gain(r)
        ph = np.degrees(np.angle(g * np.conj(g[0]))) if abs(g[0]) > 0 else np.degrees(np.angle(g))
        return r, np.abs(g) * r, ph

    def _gmp(self, x):
        d = pa_models()[self.model]["gmp"]
        rs = _saturation(self.model, True)
        r = np.abs(x)
        mag = np.minimum(r, rs)
        xs = np.where(r > rs, x * (rs / np.maximum(r, 1e-300)), x)
        y = np.zeros_like(xs)
        for key, v in d["a"].items():
            l = int(key)
            y += _shift(xs, l) * _horner(_cv(v), _shift(mag, l) ** 2)
        for key, v in d["b"].items():
            l, m = (int(t) for t in key.split(","))
            y += _shift(xs, l) * _horner(_cv(v), _shift(mag, m) ** 2)
        return y

    def _amplify(self, u):
        return self._gmp(u) if self.memory else u * self.gain(np.abs(u))

    def small_signal_gain(self) -> complex:
        """The complex gain at vanishing input (the GMP's current-sample linear term)."""
        if self.memory:
            a = pa_models()[self.model]["gmp"]["a"]
            return complex(_cv(a["0"])[0]) if "0" in a else 1.0 + 0j
        return complex(self.gain(np.array([0.0]))[0])

    def _predistort(self, x):
        """Indirect learning: fit a post-inverse of the PA (output over the target gain -> input),
        use it as the predistorter, repeat. The target gain is the PA's mean (Bussgang) gain on
        ``x``; the predistorted input is limited to the PA's input range."""
        K, M = (int(self.dpd_order) + 1) // 2, max(1, int(self.dpd_memory))
        n = x.size
        idx = np.unique(np.linspace(M, n - 1, min(n - M, 20000)).astype(int))
        y = self._amplify(x)
        G = np.vdot(x, y) / np.vdot(x, x)
        lim = self._input_limit()
        Bx = _mp_basis(x, K, M)
        px = float(np.vdot(x, x).real)
        u = best = x
        err = float(np.sum(np.abs(y / G - x) ** 2)) / px
        for _ in range(max(1, int(self.dpd_iterations))):
            B = _mp_basis(y / G, K, M, idx)
            A = B.conj().T @ B
            c = np.linalg.solve(A + 1e-9 * np.trace(A).real / A.shape[0] * np.eye(A.shape[0]), B.conj().T @ u[idx])
            u = Bx @ c
            if lim is not None:
                r = np.abs(u)
                u = np.where(r > lim, u * (lim / np.maximum(r, 1e-300)), u)
            y = self._amplify(u)
            e = float(np.sum(np.abs(y / G - x) ** 2)) / px
            if e < err:                                    # keep the best predistorter so far
                best, err = u, e
        return best

    def _input_limit(self):
        if self.model in pa_models():
            return _saturation(self.model, self.memory)
        if self.model == "rapp":
            p = self.params or {}
            return 2.0 * p.get("vsat", 1.0) / p.get("G", 1.0)
        return None

    def __call__(self, x, sample_rate: float | None = None) -> np.ndarray:
        x = np.asarray(x, complex)
        p_in = float(np.mean(np.abs(x) ** 2))
        if p_in == 0 or self.model == "linear":
            return x.copy()
        ref = (self.params or {}).get("vsat", 1.0) if self.model == "rapp" else 1.0
        s = ref * 10 ** (-self.backoff_db / 20) / math.sqrt(p_in)
        xi = x * s
        if self.memory:
            if sample_rate is None:
                raise ValueError("a PA model with memory needs the signal's sample_rate")
            fs_m = pa_models()[self.model]["sample_rate_hz"]
            n = xi.shape[-1]
            n_up = max(n, round(n * fs_m / sample_rate))
            u = _resample_fft(xi, n_up)
            y = _resample_fft(self._amplify(self._predistort(u) if self.dpd else u), n)
        else:
            y = self._amplify(self._predistort(xi) if self.dpd else xi)
        if self.normalize:
            g = np.vdot(xi, y) / np.vdot(xi, xi)                  # Bussgang gain: mean rotation
            py = float(np.mean(np.abs(y) ** 2))
            y = y * (np.conj(g) / abs(g) if abs(g) > 0 else 1) * (math.sqrt(p_in / py) if py > 0 else 1)
        else:
            y = y / s
        return y

    apply = __call__


# ------------------------------------------------------------------------- spectrum and ACLR
def channel_bandwidth(carrier: Carrier) -> float:
    """Channel bandwidth (MHz) of a carrier: its ``bandwidth_mhz`` or the TS 38.104 bandwidth
    whose transmission bandwidth configuration N_RB equals the carrier's."""
    if carrier.bandwidth_mhz is not None:
        return float(carrier.bandwidth_mhz)
    from .numerology import bandwidth_table
    order = ("FR2-1", "FR2-2", "FR1") if carrier.scs_khz >= 120 else ("FR1", "FR2-1", "FR2-2")
    if carrier.fr:
        order = (carrier.fr.upper(), *order)
    for fr in order:
        try:
            tab = bandwidth_table(fr).get(float(carrier.scs_khz), {})
        except KeyError:
            continue
        for bw, nrb in sorted(tab.items()):
            if nrb == carrier.n_rb:
                return float(bw)
    raise ValueError(f"no TS 38.104 channel bandwidth has {carrier.n_rb} RB at {carrier.scs_khz:g} kHz: "
                     "give Carrier(bandwidth_mhz=...)")


def spectrum(x, sample_rate: float, nfft: int = 4096, overlap: float = 0.5):
    """Welch PSD (Hann window) of a signal ``(..., n)`` summed over the leading axes:
    ``(f_hz, psd)`` with ``psd`` in power per Hz (sum(psd) df = mean power)."""
    x = np.asarray(x)
    x = x.reshape(-1, x.shape[-1])
    nfft = int(min(nfft, x.shape[-1]))
    w = np.hanning(nfft)
    step = max(1, int(nfft * (1 - overlap)))
    starts = range(0, x.shape[-1] - nfft + 1, step)
    P = np.zeros(nfft)
    cnt = 0
    for row in x:
        for a in starts:
            P += np.abs(np.fft.fft(row[a:a + nfft] * w)) ** 2
            cnt += 1
    P /= cnt * np.sum(w ** 2) * sample_rate
    f = np.fft.fftfreq(nfft, 1 / sample_rate)
    o = np.argsort(f)
    return f[o], P[o]


def aclr(x, carrier: Carrier, sample_rate: float | None = None, side: str = "bs", nfft: int | None = None,
         fc: float | None = None) -> dict:
    """Adjacent channel leakage ratio (dB) of a time signal of ``carrier``.

    ``side="bs"``: TS 38.104 6.6.3 - square filters of BW_Config = N_RB 12 SCS on the carrier and
    on NR carriers of the same bandwidth at +-BW_Channel and +-2 BW_Channel. ``side="ue"``:
    TS 38.101-1 6.5.2.4.1 - measurement bandwidth REF_SCS (12 N_RB + 1) (REF_SCS 15 kHz up to
    50 MHz channels, 30 kHz above) at +-BW_Channel. The signal must be sampled fast enough to hold
    the adjacent channels (an oversampled ``Carrier(nfft=...)``); the +-2 BW_Channel channels are
    skipped when it cannot hold them (they see only fifth and higher order products, so the first
    adjacent channel is the worst). Returns the ratio for each offset (MHz), the worst one and
    the limit: BS FR1 45 dB, BS FR2 (``fc`` above 24.25 GHz) the
    OTA limit of its range (TS 38.104 9.7.3), UE FR1 power class 3 30 dB (UE FR2: None).
    """
    fs = carrier.sample_rate if sample_rate is None else sample_rate
    bw = channel_bandwidth(carrier) * 1e6
    nfft = nfft or max(256, int(2 ** round(math.log2(fs / carrier.scs * 2))))
    f, P = spectrum(x, fs, nfft=nfft)
    df = f[1] - f[0]
    if side == "ue":
        ref_scs = 15e3 if bw <= 50e6 else 30e3
        nrb = carrier.n_rb if carrier.scs == ref_scs else _nrb_at(bw / 1e6, ref_scs / 1e3, carrier)
        mbw = ref_scs * (12 * nrb + 1)
        offsets = (-1, 1)
    elif side == "bs":
        mbw = carrier.n_rb * 12 * carrier.scs
        offsets = (-2, -1, 1, 2) if 2 * bw + mbw / 2 <= fs / 2 else (-1, 1)
    else:
        raise ValueError("side must be 'bs' or 'ue'")
    if (max(offsets) * bw + mbw / 2) > fs / 2:
        raise ValueError(f"sample rate {fs / 1e6:g} MHz too low for the adjacent channels: use Carrier(nfft=...) "
                         f"with at least {2 * (bw + mbw / 2) / carrier.scs:.0f} points")

    def power(c):
        return float(np.sum(P[np.abs(f - c) <= mbw / 2]) * df)
    p0 = power(0.0)
    out = {}
    for o in offsets:
        pa = power(o * bw)
        out[f"{o * bw / 1e6:+g}"] = 10 * math.log10(p0 / pa) if pa > 0 else float("inf")
    return {"aclr_db": out, "worst_db": min(out.values()), "measurement_bw_hz": mbw, "channel_bw_hz": bw,
            "side": side, "limit_db": _aclr_limit(side, carrier, fc)}


def _nrb_at(bw_mhz, scs_khz, carrier):
    from .numerology import n_rb as nrb_lookup
    return nrb_lookup(bw_mhz, scs_khz)


def _aclr_limit(side, carrier, fc=None):
    r = requirements()
    fr2 = (fc is not None and fc > 24.25e9) or (fc is None and carrier.scs_khz >= 120)
    if side == "ue":
        return None if fr2 else r["ts38101_1"]["aclr_db"]["pc3"]
    if not fr2:
        return r["ts38104"]["aclr_db"]["limit"]
    f = 28e9 if fc is None else fc
    for rng_, v in r["ts38104"]["aclr_db_fr2"].items():
        lo, hi = (float(t) * 1e9 for t in rng_.replace("GHz", "").split("-"))
        if lo <= f <= hi:
            return v
    return None


# ------------------------------------------------------------------------- IQ and LO leakage
def iq_coefficients(amplitude_db: float = 0.0, phase_deg: float = 0.0):
    """``(mu, nu)`` of ``y = mu x + nu x*`` for an IQ (de)modulator whose Q branch has gain
    ``amplitude_db`` and phase error ``phase_deg`` against the I branch:
    ``mu = (1 + g e^{-j phi}) / 2``, ``nu = (1 - g e^{j phi}) / 2``."""
    g = 10 ** (amplitude_db / 20)
    ph = math.radians(phase_deg)
    return (1 + g * np.exp(-1j * ph)) / 2, (1 - g * np.exp(1j * ph)) / 2


def image_rejection_db(amplitude_db: float = 0.0, phase_deg: float = 0.0) -> float:
    """Image rejection ratio ``|mu|^2 / |nu|^2`` in dB (inf without imbalance)."""
    mu, nu = iq_coefficients(amplitude_db, phase_deg)
    return float("inf") if abs(nu) == 0 else 20 * math.log10(abs(mu) / abs(nu))


def iq_imbalance(x, amplitude_db: float = 0.0, phase_deg: float = 0.0) -> np.ndarray:
    """``mu x + nu x*`` (see :func:`iq_coefficients`): each subcarrier gets a copy of its mirror
    image ``|nu / mu|^2`` below it (TS 38.101-1 Table 6.4.2.3-1 limits it to -28 / -25 dB)."""
    mu, nu = iq_coefficients(amplitude_db, phase_deg)
    x = np.asarray(x, complex)
    return mu * x + nu * np.conj(x)


def lo_leakage(x, level_dbc: float) -> np.ndarray:
    """Add a carrier (DC) of ``level_dbc`` relative to the signal's mean power (TS 38.101-1
    Table 6.4.2.2-1 limits it to -28 to -10 dBc depending on the output power)."""
    x = np.asarray(x, complex)
    p = float(np.mean(np.abs(x) ** 2))
    return x + math.sqrt(p * 10 ** (level_dbc / 10))


def iq_compensate(y, remove_dc: bool = False):
    """Blind receiver IQ imbalance compensation from the signal's circularity.

    For ``y = mu x + nu x*`` with a proper ``x`` (``E[x^2] = 0``, as an OFDM signal), ``r =
    E[y^2] / E[|y|^2] = 2 a / (1 + |a|^2)`` with ``a = nu / mu*``, so ``a = r / (1 + sqrt(1 -
    |r|^2))`` and ``z = y - a y*`` has no image. Per row (receive antenna). ``remove_dc``
    subtracts the mean first (a DC offset); NR puts data on the DC subcarrier, whose REs that
    also hits. Returns ``(z, a)``.
    """
    y = np.asarray(y, complex)
    sq = y.ndim == 1
    Y = y[None] if sq else y
    if remove_dc:
        Y = Y - Y.mean(axis=-1, keepdims=True)
    r = np.mean(Y * Y, axis=-1) / np.mean(np.abs(Y) ** 2, axis=-1)
    a = r / (1 + np.sqrt(np.maximum(1 - np.abs(r) ** 2, 0)))
    Z = Y - a[:, None] * np.conj(Y)
    return (Z[0], a[0]) if sq else (Z, a)


# ------------------------------------------------------------------------- converters
def _phi(x):
    return np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


_erf = np.vectorize(math.erf, otypes=[float])


def _Phi(x):
    return 0.5 * (1 + _erf(np.asarray(x, float) / math.sqrt(2)))


def _quant_stats(bits: int, clip: float):
    """Uniform mid-rise quantizer with 2^bits levels over [-clip, clip] on a unit Gaussian:
    ``(mse, E[x q], E[q^2])``."""
    L = 2 ** int(bits)
    d = 2 * clip / L
    edges = -clip + d * np.arange(1, L)
    a = np.concatenate([[-np.inf], edges])
    b = np.concatenate([edges, [np.inf]])
    q = -clip + d * (np.arange(L) + 0.5)
    Pa, Pb = _Phi(a), _Phi(b)
    pa = np.where(np.isinf(a), 0.0, _phi(np.where(np.isinf(a), 0, a)))
    pb = np.where(np.isinf(b), 0.0, _phi(np.where(np.isinf(b), 0, b)))
    apa = np.where(np.isinf(a), 0.0, np.where(np.isinf(a), 0, a) * pa)
    bpb = np.where(np.isinf(b), 0.0, np.where(np.isinf(b), 0, b) * pb)
    prob = Pb - Pa
    mse = float(np.sum(prob - (bpb - apa) - 2 * q * (pa - pb) + q * q * prob))
    exq = float(np.sum(q * (pa - pb)))
    eqq = float(np.sum(q * q * prob))
    return mse, exq, eqq


_CLIP_CACHE: dict = {}


def optimal_clip(bits: int) -> float:
    """Clipping level (in standard deviations of each real dimension) that minimises the MSE of
    a uniform ``bits``-bit quantizer on Gaussian input (golden-section search)."""
    bits = int(bits)
    if bits < 1:
        raise ValueError("bits must be >= 1")
    if bits in _CLIP_CACHE:
        return _CLIP_CACHE[bits]
    lo, hi = 0.3, 8.0
    g = (math.sqrt(5) - 1) / 2
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = _quant_stats(bits, c)[0], _quant_stats(bits, d)[0]
    for _ in range(80):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = _quant_stats(bits, c)[0]
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = _quant_stats(bits, d)[0]
    _CLIP_CACHE[bits] = (lo + hi) / 2
    return _CLIP_CACHE[bits]


def quantizer_sndr(bits: int, clip: float | None = None) -> dict:
    """Gaussian-input theory of a uniform ``bits``-bit quantizer per real dimension: MSE, the
    Bussgang gain ``B = E[x q]`` (``q = B x + d`` with ``d`` uncorrelated with ``x``) and the
    signal-to-noise-and-distortion ratio ``B^2 / (E[q^2] - B^2)`` in dB."""
    c = optimal_clip(bits) if clip is None else float(clip)
    mse, exq, eqq = _quant_stats(bits, c)
    sndr = exq ** 2 / max(eqq - exq ** 2, 1e-300)
    return {"bits": int(bits), "clip": c, "mse": mse, "bussgang": exq, "sndr_db": 10 * math.log10(sndr)}


def quantize(x, bits: int, clip: float | None = None, rms: float | None = None) -> np.ndarray:
    """Uniform mid-rise ADC/DAC with ``2^bits`` levels per real dimension.

    The automatic gain control sets the full scale to ``clip`` standard deviations of each real
    dimension (default: :func:`optimal_clip`), from the block's RMS (or ``rms``). Clipped beyond
    full scale."""
    x = np.asarray(x, complex)
    c = optimal_clip(bits) if clip is None else float(clip)
    s = math.sqrt(float(np.mean(np.abs(x) ** 2)) if rms is None else rms ** 2)
    if s == 0:
        return x.copy()
    sigma = s / math.sqrt(2)
    A = c * sigma
    L = 2 ** int(bits)
    d = 2 * A / L

    def q(v):
        k = np.clip(np.floor((v + A) / d), 0, L - 1)
        return -A + d * (k + 0.5)
    return q(x.real) + 1j * q(x.imag)


# ------------------------------------------------------------------------- offsets
def frequency_offset(x, offset_hz: float, sample_rate: float, start: int = 0) -> np.ndarray:
    """Rotate a signal ``(..., n)`` by ``exp(j 2 pi offset t)`` (carrier frequency offset)."""
    x = np.asarray(x, complex)
    n = np.arange(x.shape[-1]) + start
    return x * np.exp(2j * np.pi * offset_hz * n / sample_rate)


def resample(x, ppm: float = 0.0, delay: float = 0.0, taps: int = 16) -> np.ndarray:
    """Sample the band-limited ``x(t)`` at ``t_n = n (1 + ppm 1e-6) - delay`` (in input samples):
    a receiver whose sample clock runs ``ppm`` slow (each sample a little later than nominal) and
    whose timing is ``delay`` samples early. Hann-windowed sinc interpolation over ``2 taps``
    input samples; zero beyond the input."""
    x = np.asarray(x, complex)
    sq = x.ndim == 1
    X = x[None] if sq else x
    n = X.shape[-1]
    if ppm == 0 and delay == int(delay):
        Y = _shift(X, int(delay))
        return Y[0] if sq else Y
    t = np.arange(n) * (1 + ppm * 1e-6) - delay
    m0 = np.floor(t).astype(int)
    fr = t - m0
    j = np.arange(-taps + 1, taps + 1)
    idx = m0[:, None] + j[None, :]
    arg = fr[:, None] - j[None, :]
    w = np.sinc(arg) * (0.5 + 0.5 * np.cos(np.pi * arg / taps))
    valid = (idx >= 0) & (idx < n)
    w = np.where(valid, w, 0.0)
    idx = np.clip(idx, 0, n - 1)
    Y = np.einsum("rnj,nj->rn", X[:, idx], w)
    return Y[0] if sq else Y


# ------------------------------------------------------------------------- the chain
def _pn(v, fc, side):
    if v is None or isinstance(v, PhaseNoise):
        return v
    if isinstance(v, str):
        return PhaseNoise.from_3gpp(v, fc, side)
    raise TypeError("phase noise must be a PhaseNoise, a model name or None")


@dataclass
class Impairments:
    """Transmitter and receiver impairments for :func:`~propagon.link.run_coded` (time domain).

    Transmitter, in this order: DAC (``dac_bits``), IQ modulator (``tx_iq`` = (amplitude dB,
    phase deg)), LO leakage (``lo_leakage_dbc``), LO phase noise (``tx_phase_noise``), PA (``pa``).
    Receiver: LO phase noise (``rx_phase_noise``), carrier frequency error (``frequency_error_ppm``
    of ``fc``, plus ``cfo_hz``), sampling clock error (``clock_error_ppm``; None = the same
    reference as the LO, so ``frequency_error_ppm``: TS 38.104 6.5.1.1 asks for one source),
    timing offset (``timing_offset`` samples), IQ demodulator (``rx_iq``), ADC (``adc_bits``,
    ``adc_clip``) and digital IQ compensation (``iq_compensation``).

    Phase noise models are :class:`PhaseNoise` objects or names for :meth:`PhaseNoise.from_3gpp`
    (TX = BS side, RX = UE side by default, i.e. a downlink; ``uplink=True`` swaps them).
    ``lo="common"``: one oscillator per side for all antennas; ``"independent"``: one each.
    ``phase_noise_f_lo`` is the lowest phase-noise frequency drawn (Hz, see
    :meth:`PhaseNoise.generate`); short blocks can raise it to save time, since slower drift is
    nearly a constant phase over the block.
    """

    fc: float = 28e9
    tx_phase_noise: PhaseNoise | str | None = None
    rx_phase_noise: PhaseNoise | str | None = None
    lo: str = "common"
    pa: PowerAmplifier | None = None
    tx_iq: tuple | None = None
    rx_iq: tuple | None = None
    lo_leakage_dbc: float | None = None
    dac_bits: int | None = None
    adc_bits: int | None = None
    adc_clip: float | None = None
    frequency_error_ppm: float = 0.0
    clock_error_ppm: float | None = None
    cfo_hz: float = 0.0
    timing_offset: float = 0.0
    iq_compensation: bool = False
    uplink: bool = False
    phase_noise_f_lo: float = 1.0
    _tx_pn: PhaseNoise | None = field(default=None, init=False, repr=False)
    _rx_pn: PhaseNoise | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.lo not in ("common", "independent"):
            raise ValueError("lo must be 'common' or 'independent'")
        tx_side, rx_side = ("ue", "bs") if self.uplink else ("bs", "ue")
        self._tx_pn = _pn(self.tx_phase_noise, self.fc, tx_side)
        self._rx_pn = _pn(self.rx_phase_noise, self.fc, rx_side)

    @property
    def carrier_offset_hz(self) -> float:
        return self.frequency_error_ppm * 1e-6 * self.fc + self.cfo_hz

    def _phase(self, pn, x, fs, rng):
        if pn is None:
            return x
        P, n = x.shape
        m = 1 if self.lo == "common" else P
        phi = pn.generate(n, fs, rng=rng, size=m, f_lo=self.phase_noise_f_lo)
        return x * np.exp(1j * phi)

    def transmit(self, x, sample_rate: float, rng=None) -> np.ndarray:
        """Transmitter impairments on ``(n_tx, n)`` (or 1-D) samples."""
        rng = np.random.default_rng(rng)
        x = np.asarray(x, complex)
        sq = x.ndim == 1
        y = x[None] if sq else x.copy()
        if self.dac_bits:
            y = np.stack([quantize(r, self.dac_bits) for r in y])
        if self.tx_iq is not None:
            y = iq_imbalance(y, *self.tx_iq)
        if self.lo_leakage_dbc is not None:
            y = np.stack([lo_leakage(r, self.lo_leakage_dbc) for r in y])
        y = self._phase(self._tx_pn, y, sample_rate, rng)
        if self.pa is not None:
            y = np.stack([self.pa(r, sample_rate) for r in y])
        return y[0] if sq else y

    def receive(self, y, sample_rate: float, rng=None) -> np.ndarray:
        """Receiver impairments on ``(n_rx, n)`` (or 1-D) samples (noise already added)."""
        rng = np.random.default_rng(rng)
        y = np.asarray(y, complex)
        sq = y.ndim == 1
        z = y[None] if sq else y.copy()
        z = self._phase(self._rx_pn, z, sample_rate, rng)
        if self.carrier_offset_hz:
            z = frequency_offset(z, self.carrier_offset_hz, sample_rate)
        ppm = self.frequency_error_ppm if self.clock_error_ppm is None else self.clock_error_ppm
        if ppm or self.timing_offset:
            z = resample(z, ppm=ppm, delay=self.timing_offset)
        if self.rx_iq is not None:
            z = iq_imbalance(z, *self.rx_iq)
        if self.adc_bits:
            z = np.stack([quantize(r, self.adc_bits, self.adc_clip) for r in z])
        if self.iq_compensation:
            z = iq_compensate(z)[0]
        return z[0] if sq else z


# ------------------------------------------------------------------------- PT-RS phase tracking
def ptrs_phase(y, H, sg) -> np.ndarray:
    """Common phase error of every OFDM symbol of a slot (radians, ``(n_symbols,)``).

    ``y`` is the received grid ``(n_rx, n_sc, n_symbols)``, ``H`` the channel estimate ``(n_symbols,
    n_sc, n_rx, layers)`` the detector would use, ``sg`` the :class:`~propagon.link.SlotGrid`.
    Each PT-RS symbol gives ``angle(sum y conj(H_ptrs p))`` over its PT-RS REs and antennas, each
    DM-RS symbol the same over its DM-RS REs (``H p`` summed over the layers), and the other
    symbols are interpolated linearly between their neighbours (held at the ends). With an
    estimate taken from the DM-RS the DM-RS symbols measure about 0; with a perfect estimate they
    see the phase noise too.
    """
    if not sg.ptrs_symbols or sg.ptrs_layer is None:
        raise ValueError("phase tracking needs a PT-RS: SharedChannel(ptrs=PTRSConfig(...))")
    y = np.asarray(y)
    S = y.shape[2]
    lay = sg.ptrs_layer
    anchors, vals = [], []
    for l in sorted(set(sg.dmrs_symbols)):
        k = np.flatnonzero(np.any(sg.dmrs[:, :, l] != 0, axis=0))
        if k.size == 0:
            continue
        ref = np.einsum("krv,vk->kr", H[l, k], sg.dmrs[:, k, l])       # (K, R)
        anchors.append(l)
        vals.append(float(np.angle(np.sum(y[:, k, l].T * np.conj(ref)))))
    for l in sg.ptrs_symbols:
        k = np.flatnonzero(sg.ptrs_re[:, l])
        if k.size == 0:
            continue
        ref = H[l, k, :, lay] * sg.ptrs[lay, k, l][:, None]           # (K, R)
        anchors.append(l)
        vals.append(float(np.angle(np.sum(y[:, k, l].T * np.conj(ref)))))
    o = np.argsort(anchors)
    a = np.asarray(anchors)[o]
    v = np.unwrap(np.asarray(vals)[o])
    return np.interp(np.arange(S), a, v)


def correct_phase(y, phase) -> np.ndarray:
    """Remove a per-symbol common phase from a grid ``(n_rx, n_sc, n_symbols)``."""
    return np.asarray(y) * np.exp(-1j * np.asarray(phase))[None, None, :]


# ------------------------------------------------------------------------- EVM
def evm_window(carrier: Carrier) -> dict:
    """EVM window length W (TS 38.104 Tables B.5.2-1..-4, C.5.2-1..-2b) for the carrier,
    converted to its FFT size: ``{"w": samples, "w_table", "nfft_table", "cp_table", "table",
    "bracketed"}``."""
    bw = channel_bandwidth(carrier)
    fr = "fr2" if carrier.scs_khz >= 120 or (carrier.fr or "").upper().startswith("FR2") else "fr1"
    key = f"{fr}_{carrier.scs_khz:g}" + ("_ecp" if carrier.cp == "extended" else "")
    win = requirements()["ts38104"]["evm_window"]
    if key not in win:
        raise ValueError(f"no EVM window table for {carrier.scs_khz:g} kHz ({fr.upper()}, {carrier.cp} CP)")
    rows = win[key]["rows"]
    row = min(rows, key=lambda r: abs(r["bw_mhz"] - bw))
    w = row["w"] * carrier.nfft / row["nfft"]
    return {"w": round(w), "w_table": row["w"], "nfft_table": row["nfft"], "cp_table": row["cp"],
            "bw_mhz": row["bw_mhz"], "table": win[key]["table"], "bracketed": row["bracketed"]}


@dataclass
class EVMResult:
    evm: float                      # %, max of the two window positions (TS 38.104 B.7)
    evm_low: float
    evm_high: float
    per_slot: np.ndarray            # % per slot, at the worse window position
    frequency_offset_hz: np.ndarray
    window: dict
    equalizer: np.ndarray           # complex equalizer per subcarrier (low position)
    symbols: np.ndarray             # equalized data symbols (low position), for plots
    reference: np.ndarray           # their ideal values

    def as_dict(self):
        return {"evm": self.evm, "evm_low": self.evm_low, "evm_high": self.evm_high,
                "per_slot": self.per_slot.tolist(), "frequency_offset_hz": self.frequency_offset_hz.tolist(),
                "window": self.window}


def _cp_cfo(x, carrier, n_slots, first_slot=0):
    """Frequency offset (Hz) per slot from the CP correlation (B.4: one slot of observation)."""
    N = carrier.nfft
    L = carrier.symbols_per_slot
    cps = carrier.cp_lengths(n_slots, first_slot)
    st = carrier.symbol_starts(n_slots, first_slot)
    out = np.zeros(n_slots)
    for s in range(n_slots):
        acc = 0j
        for i in range(s * L, (s + 1) * L):
            a = st[i]
            seg = x[..., a:a + cps[i]]
            acc += np.sum(seg * np.conj(x[..., a + N:a + N + cps[i]]))
        out[s] = -np.angle(acc) / (2 * np.pi * N) * carrier.sample_rate
    return out


def cfo_estimate(x, carrier: Carrier, n_slots: int = 1) -> np.ndarray:
    """Carrier frequency offset (Hz) of every slot of a received signal ``(n_rx, n)`` (or 1-D) from
    the correlation of each cyclic prefix with the end of its symbol, summed over the antennas.
    Unambiguous up to half a subcarrier spacing; delay spread inside the CP lowers its accuracy."""
    return _cp_cfo(np.asarray(x), carrier, n_slots)


def correct_cfo(x, carrier: Carrier, n_slots: int = 1):
    """Remove the per-slot CP-correlation frequency offset: ``(corrected signal, offsets in Hz)``."""
    y = np.array(x, complex, copy=True)
    fo = cfo_estimate(y, carrier, n_slots)
    fs = carrier.sample_rate
    for s in range(n_slots):
        a = carrier.slot_samples(s) if s else 0
        b = carrier.slot_samples(s + 1) if s < n_slots - 1 else y.shape[-1]
        y[..., a:b] = frequency_offset(y[..., a:b], -fo[s], fs, start=a)
    return y, fo


def _smooth(v, w):
    """Moving average over ``w`` points, the window shrinking (symmetrically) at the edges."""
    n = v.size
    h = w // 2
    out = np.empty_like(v)
    for i in range(n):
        r = min(h, i, n - 1 - i)
        out[i] = v[i - r:i + r + 1].mean()
    return out


def _fft_at(x, carrier, n_slots, offsets):
    """Grid ``(n_sc, n_symbols)`` with symbol s's FFT window starting ``offsets[s]`` samples after
    the start of its cyclic prefix (the phase ramp of the early start removed)."""
    N = carrier.nfft
    cps = carrier.cp_lengths(n_slots)
    st = carrier.symbol_starts(n_slots)
    bins = carrier.fft_bins()
    k = np.arange(N)
    out = np.empty((carrier.n_sc, cps.size), complex)
    for s in range(cps.size):
        a = int(st[s] + offsets[s])
        seg = x[max(a, 0):a + N]
        if a < 0:
            seg = np.concatenate([np.zeros(-a, complex), seg])
        if seg.size < N:
            seg = np.concatenate([seg, np.zeros(N - seg.size, complex)])
        F = np.fft.fft(seg) / math.sqrt(N)
        lead = int(cps[s]) - int(offsets[s])
        out[:, s] = (F * np.exp(2j * np.pi * k * lead / N))[bins]
    return out


def _da_offset(z, carrier, ideal, n_slots):
    """Frequency offset (Hz) and common phase (rad) of every slot: a weighted line through the
    symbols' common phases against the ideal signal (FFT window centred on each CP), at the
    symbols' window centres measured from the slot start."""
    N, fs = carrier.nfft, carrier.sample_rate
    L = carrier.symbols_per_slot
    cps = carrier.cp_lengths(n_slots)
    st = carrier.symbol_starts(n_slots)
    Y = _fft_at(z, carrier, n_slots, cps // 2)
    c = np.sum(Y * np.conj(ideal), axis=0)
    t = (st + cps // 2 + N / 2) / fs
    out = np.zeros((n_slots, 2))
    for s in range(n_slots):
        i = slice(s * L, (s + 1) * L)
        w = np.abs(c[i])
        if not np.any(w > 0):
            continue
        th = np.unwrap(np.angle(c[i]))
        ts = t[i] - st[s * L] / fs
        A = np.stack([np.ones(L), ts], 1) * w[:, None]
        a0, b0 = np.linalg.lstsq(A, th * w, rcond=None)[0]
        out[s] = (b0 / (2 * np.pi), a0)
    return out


def measure_evm(x, carrier: Carrier, sg, ideal, n_slots: int | None = None, remove_offset: bool = True) -> EVMResult:
    """EVM of a transmitted signal as TS 38.104 Annexes B (FR1) and C (FR2) define it.

    ``x``: time signal ``(n,)`` of ``n_slots`` slots (one antenna connector, rank 1), starting at
    the first slot's first sample; ``ideal``: the ideal grid ``(n_sc, n_slots * symbols)`` (DM-RS
    and data, as transmitted before impairments); ``sg``: the :class:`~propagon.link.SlotGrid` of
    the allocation (its ``data`` REs are measured; the same in every slot).

    Per slot the RF frequency offset is estimated and removed (B.4: one slot of observation; CP
    correlation, then a line through the symbols' common phases against the ideal signal, which
    also removes the slot's common phase, Propagon's choice for a phase reference). The FFT
    window starts at the two ends of the EVM window W centred on the CP (B.5; W from Tables
    B.5.2-x / C.5.2-x scaled to the FFT size). For each position, the complex ratios of received
    and ideal DM-RS are averaged over all slots per subcarrier (amplitude, and unwrapped phase),
    smoothed over 19 DM-RS subcarriers and interpolated linearly (B.6), the data REs equalized and
    the EVM averaged as RMS over the slots (B.7); the larger of the two is the EVM.
    """
    x = np.asarray(x, complex).ravel()
    L = carrier.symbols_per_slot
    ideal = np.asarray(ideal)
    if n_slots is None:
        n_slots = ideal.shape[1] // L
    z = x.copy()
    fo = np.zeros(n_slots)
    if remove_offset:
        fs = carrier.sample_rate
        bounds = [carrier.slot_samples(s) if s else 0 for s in range(n_slots)] + [z.size]
        coarse = _cp_cfo(z, carrier, n_slots)                 # CP correlation, then data-aided
        for s in range(n_slots):
            a, b = bounds[s], bounds[s + 1]
            z[a:b] = frequency_offset(z[a:b], -coarse[s], fs, start=0)
        fine = _da_offset(z, carrier, ideal, n_slots)
        for s in range(n_slots):
            a, b = bounds[s], bounds[s + 1]
            z[a:b] = frequency_offset(z[a:b], -fine[s, 0], fs, start=0) * np.exp(-1j * fine[s, 1])
        fo = coarse + fine[:, 0]
    wd = evm_window(carrier)
    W = wd["w"]
    alpha = 0 if W % 2 else 1
    cps = carrier.cp_lengths(n_slots)
    dc = cps // 2                                   # window centred on each symbol's own CP (B.5.1)
    positions = {"low": dc - alpha - W // 2, "high": dc + W // 2}
    dm_sym = sorted(set(sg.dmrs_symbols))
    lay = 0
    res = {}
    for name, start in positions.items():
        Y = _fft_at(z, carrier, n_slots, start)
        # B.6: complex ratios at the DM-RS REs, time-averaged per subcarrier
        mask = np.zeros(carrier.n_sc, bool)
        for l in dm_sym:
            mask |= sg.dmrs[lay, :, l] != 0
        ks = np.flatnonzero(mask)
        ratios = []
        for s in range(n_slots):
            for l in dm_sym:
                kk = ks[sg.dmrs[lay, ks, l] != 0]
                r = np.full(ks.size, np.nan, complex)
                sel = np.isin(ks, kk)
                r[sel] = Y[ks[sel], s * L + l] / ideal[ks[sel], s * L + l]
                ratios.append(r)
        R = np.array(ratios)                                   # (n_obs, n_dmrs_sc)
        amp = np.nanmean(np.abs(R), axis=0)
        ph = np.angle(R)
        ph = np.where(np.isnan(ph), 0, ph)
        ph = np.unwrap(ph, axis=0)
        cnt = np.sum(~np.isnan(R), axis=0)
        ph = np.sum(np.where(np.isnan(R), 0, ph), axis=0) / np.maximum(cnt, 1)
        ma = requirements()["ts38104"]["evm_equalizer_moving_average"]
        amp_s = _smooth(amp, ma)
        ph_s = _smooth(np.unwrap(ph), ma)
        kall = np.arange(carrier.n_sc)
        eq = np.interp(kall, ks, amp_s) * np.exp(1j * np.interp(kall, ks, ph_s))
        e2 = []
        syms, refs = [], []
        for s in range(n_slots):
            Ys = Y[:, s * L:(s + 1) * L]
            Is = ideal[:, s * L:(s + 1) * L]
            Z = Ys / eq[:, None]
            d = sg.data
            num = float(np.sum(np.abs(Z[d] - Is[d]) ** 2))
            den = float(np.sum(np.abs(Is[d]) ** 2))
            e2.append(num / den)
            if s == 0:
                syms.append(Z[d])
                refs.append(Is[d])
        res[name] = (100 * math.sqrt(np.mean(e2)), 100 * np.sqrt(e2), eq, syms, refs)
    lo, hi = res["low"], res["high"]
    worst = lo if lo[0] >= hi[0] else hi
    return EVMResult(evm=max(lo[0], hi[0]), evm_low=lo[0], evm_high=hi[0], per_slot=worst[1],
                     frequency_offset_hz=fo, window={**wd, "low": int(positions["low"][1]),
                                                     "high": int(positions["high"][1]), "cp": int(cps[1])},
                     equalizer=lo[2], symbols=np.concatenate(lo[3]), reference=np.concatenate(lo[4]))
