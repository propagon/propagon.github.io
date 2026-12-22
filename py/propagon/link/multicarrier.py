"""Filtered and windowed multicarrier waveforms: CP-OFDM, WOLA, UFMC, filtered OFDM, FBMC-OQAM, GFDM.

Powered by JuliaSpace LLC.

The waveforms of :mod:`~propagon.link.waveforms` differ in the domain that carries the symbols;
those of this module differ in how each subcarrier is shaped in time and frequency, which decides
how much a signal leaks into its neighbours. Each one carries ``n_sym x n_sc`` complex symbols on
``n_sc`` contiguous subcarriers (of ``nfft``, spacing ``scs``) at the sample rate ``nfft scs``:

* :class:`CPOFDM` - rectangular symbols with a cyclic prefix;
* :class:`WOLA` - CP-OFDM with raised-cosine symbol edges at the transmitter (overlapping the next
  symbol) and weighted overlap-and-add at the receiver;
* :class:`UFMC` - no prefix; every sub-band of 12 subcarriers passes a Dolph-Chebyshev filter of
  ``n_cp + 1`` taps; the receiver takes a zero-padded ``2 nfft`` FFT;
* :class:`FilteredOFDM` - CP-OFDM whose whole band passes a Hann-windowed sinc filter of half a
  symbol, at the transmitter and again (matched) at the receiver;
* :class:`FBMC` - offset QAM on a filter bank (PHYDYAS or Hermite prototype), no prefix,
  orthogonal in the real field only;
* :class:`GFDM` - blocks of ``n_sub_sym`` circularly filtered sub-symbols with one prefix per
  block, received with a matched, zero-forcing or MMSE filter bank.

Every one is linear, ``s = T x``, and received with a linear filter, ``x' = W r`` (the real part
for FBMC). :meth:`MultiCarrier.matrix` gives ``T``, and :func:`link_matrices` the exact end-to-end
gain, interference and noise of every symbol through any Propagon channel, so signal-to-interference
ratios are computed, not estimated. All waveforms are scaled to the same transmit power per
subcarrier (``n_sc / nfft`` per sample, counted at the symbol spacing), so a prefix costs energy
as well as time; ``SNR`` is that power over the noise in the occupied band.

Sources:

* FBMC: M. Bellanger et al., "FBMC physical layer: a primer", PHYDYAS project, 2010 (prototype
  with overlapping factor 4); R. Haas, J.-C. Belfiore, "A time-frequency well-localized pulse for
  multiple carrier transmission", Wireless Personal Commun. 5, 1997 (Hermite prototype).
* UFMC: V. Vakilian, T. Wild, F. Schaich, S. ten Brink, J.-F. Frigon, "Universal-filtered
  multi-carrier technique for wireless systems beyond LTE", IEEE Globecom Workshops 2013.
* Filtered OFDM: J. Abdoli, M. Jia, J. Ma, "Filtered OFDM: a new waveform for future wireless
  systems", IEEE SPAWC 2015.
* GFDM: N. Michailow et al., "Generalized frequency division multiplexing for 5th generation
  cellular networks", IEEE Trans. Commun. 62(9), 2014.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MC_KINDS = ("cp-ofdm", "wola", "ufmc", "f-ofdm", "fbmc", "gfdm")

#: PHYDYAS prototype, frequency samples ``H_0 .. H_3`` for overlapping factor 4.
PHYDYAS = (1.0, 0.97195983, 1 / math.sqrt(2), 0.23514695)
#: Hermite prototype: weights of the Hermite functions of order 0, 4, 8, 12, 16, 20.
HERMITE = {0: 1.412692577, 4: -3.0145e-3, 8: -8.8041e-6, 12: -2.2611e-9, 16: -4.4570e-15, 20: 1.8633e-16}


# ----------------------------------------------------------------------------- filters, windows
def chebyshev_window(n: int, attenuation_db: float = 40.0) -> np.ndarray:
    """Dolph-Chebyshev window of ``n`` samples with side lobes at ``-attenuation_db`` (peak 1)."""
    if n < 2:
        return np.ones(max(n, 1))
    b = math.cosh(math.acosh(10 ** (abs(attenuation_db) / 20)) / (n - 1))
    x = b * np.cos(np.pi * np.arange(n) / n)
    p = np.empty(n)
    hi, lo = x > 1, x < -1
    mid = ~(hi | lo)
    p[hi] = np.cosh((n - 1) * np.arccosh(x[hi]))
    p[lo] = (1 if n % 2 else -1) * np.cosh((n - 1) * np.arccosh(-x[lo]))
    p[mid] = np.cos((n - 1) * np.arccos(x[mid]))
    if n % 2:
        w = np.real(np.fft.fft(p))[:(n + 1) // 2]
        w = np.concatenate([w[:0:-1], w])
    else:
        w = np.real(np.fft.fft(p * np.exp(1j * np.pi * np.arange(n) / n)))[:n // 2 + 1]
        w = np.concatenate([w[:0:-1], w[1:]])
    return w / w.max()


def prototype_filter(kind: str = "phydyas", nfft: int = 64, overlap: int | None = None) -> np.ndarray:
    """FBMC prototype filter sampled at ``nfft`` samples per ``1 / scs``, unit energy.

    ``"phydyas"`` (``overlap`` 4, ``4 nfft`` samples, the best frequency containment) or
    ``"hermite"`` (well localised in time and frequency; ``overlap`` defaults to 4). Symmetric
    about sample ``overlap nfft / 2``.
    """
    k = kind.lower()
    K = 4 if overlap is None else int(overlap)
    n = np.arange(K * nfft)
    if k == "phydyas":
        if K != 4:
            raise ValueError("the PHYDYAS prototype is defined here for an overlapping factor of 4")
        p = np.full(n.size, PHYDYAS[0])
        for i in range(1, 4):
            p = p + 2 * (-1) ** i * PHYDYAS[i] * np.cos(2 * np.pi * i * n / (K * nfft))
    elif k == "hermite":
        t = (n - K * nfft / 2) / nfft                         # in units of T0 = 1 / scs
        u = 2 * math.sqrt(math.pi) * t
        H = [np.ones_like(u), 2 * u]
        for m in range(2, 21):
            H.append(2 * u * H[m - 1] - 2 * (m - 1) * H[m - 2])
        p = np.exp(-2 * np.pi * t ** 2) * sum(a * H[m] for m, a in HERMITE.items())
    else:
        raise ValueError("kind must be 'phydyas' or 'hermite'")
    return p / np.sqrt(np.sum(p ** 2))


def _ramp(w: int) -> np.ndarray:
    return 0.5 * (1 - np.cos(np.pi * (np.arange(w) + 0.5) / max(w, 1)))


# ----------------------------------------------------------------------------------- waveforms
class MultiCarrier:
    """``n_sym x n_sc`` symbols on subcarriers ``first .. first + n_sc - 1`` (0 is the carrier).

    ``first`` defaults to a centred band. Subclasses give :meth:`_modulate` and :meth:`receiver`.
    """

    kind = ""
    name = ""
    real = False              # True: orthogonal in the real field (offset QAM)

    def __init__(self, n_sc: int = 24, n_sym: int = 14, scs: float = 15e3, nfft: int = 128,
                 n_cp: int | None = None, first: int | None = None):
        self.n_sc, self.n_sym, self.nfft, self.scs = int(n_sc), int(n_sym), int(nfft), float(scs)
        self.n_cp = max(1, round(nfft * 144 / 2048)) if n_cp is None else int(n_cp)
        self.first = -(self.n_sc // 2) if first is None else int(first)
        if not (1 <= self.n_sc <= self.nfft) or self.n_sym < 1 or self.n_cp < 0:
            raise ValueError("need 1 <= n_sc <= nfft, n_sym >= 1 and n_cp >= 0")
        if self.first < -self.nfft // 2 or self.first + self.n_sc > (self.nfft + 1) // 2:
            raise ValueError("the band does not fit in the sampled bandwidth")
        self._T = None
        self._scale = 1.0

    # sizes
    @property
    def sample_rate(self) -> float:
        return self.nfft * self.scs

    @property
    def n(self) -> int:
        """Complex symbols per frame."""
        return self.n_sym * self.n_sc

    @property
    def spacing(self) -> float:
        """Samples per complex symbol and subcarrier in a long transmission."""
        return self.nfft + self.n_cp

    @property
    def n_samples(self) -> int:
        """Samples of an isolated frame, filter tails included."""
        return int(self.n_sym * self.spacing)

    @property
    def efficiency(self) -> float:
        """Symbols per unit of time and bandwidth in a long transmission (1 = no overhead)."""
        return self.nfft / self.spacing

    @property
    def burst_efficiency(self) -> float:
        """The same for one isolated frame: filter tails count."""
        return self.n_sym * self.nfft / self.n_samples

    @property
    def subcarriers(self) -> np.ndarray:
        return self.first + np.arange(self.n_sc)

    @property
    def frequencies(self) -> np.ndarray:
        """Subcarrier frequencies (Hz)."""
        return self.subcarriers * self.scs

    def describe(self) -> str:
        return f"{self.n_sc} subcarriers of {self.scs / 1e3:g} kHz x {self.n_sym} symbols, CP {self.n_cp}"

    def __repr__(self):
        return f"{type(self).__name__}({self.describe()})"

    # transmitter
    def _modulate(self, x) -> np.ndarray:
        raise NotImplementedError

    def modulate(self, x) -> np.ndarray:
        """Samples ``(..., n_samples)`` of symbols ``(..., n_sym, n_sc)`` or ``(..., n)``."""
        x = np.asarray(x, complex)
        if x.shape[-1] == self.n and (x.ndim < 2 or x.shape[-2:] != (self.n_sym, self.n_sc)):
            x = x.reshape(x.shape[:-1] + (self.n_sym, self.n_sc))
        if x.shape[-2:] != (self.n_sym, self.n_sc):
            raise ValueError(f"expected symbols (..., {self.n_sym}, {self.n_sc})")
        self._calibrate()
        return self._scale * self._modulate(x)

    def _calibrate(self):
        if self._T is None:
            I = np.eye(self.n).reshape(self.n, self.n_sym, self.n_sc)
            if self.real:
                # columns: all real parts, then all imaginary parts (the map is real-linear)
                T = np.concatenate([self._modulate(I + 0j), self._modulate(1j * I)]).T
                e = np.sum(np.abs(T) ** 2) / 2
            else:
                T = self._modulate(I + 0j).T
                e = np.sum(np.abs(T) ** 2)
            self._scale = math.sqrt(self.n_sym * self.spacing * self.n_sc / self.nfft / e)
            self._T = T * self._scale

    def matrix(self) -> np.ndarray:
        """``T (n_samples, n)`` with ``s = T x``; for FBMC ``(n_samples, 2 n)`` on the stacked real
        and imaginary parts of ``x``."""
        self._calibrate()
        return self._T

    # receiver
    def analysis(self) -> np.ndarray:
        """The receive filter bank ``R (n, n_samples)`` before equalisation (FBMC: ``(2 n, ...)``)."""
        raise NotImplementedError

    def receiver(self, C, n0: float = 0.0) -> np.ndarray:
        """Equalising receive filters ``W`` for the received pulses ``C = G T``: the filter bank and
        one complex tap per symbol (the diagonal gain)."""
        R = self.analysis()
        h = np.einsum("ij,ji->i", R, C)
        return R * (np.conj(h) / np.maximum(np.abs(h) ** 2, 1e-30))[:, None]

    def demodulate(self, r) -> np.ndarray:
        """Symbols ``(..., n_sym, n_sc)`` from samples, for an ideal channel."""
        W = self._ideal_receiver()
        r = np.asarray(r, complex)
        return self.symbols(r @ W.T)

    def _ideal_receiver(self):
        W = getattr(self, "_W0", None)
        if W is None:
            W = self._W0 = self.receiver(self.matrix())
        return W

    def symbols(self, v) -> np.ndarray:
        """Filter outputs as complex symbols ``(..., n_sym, n_sc)``."""
        if self.real:
            v = np.real(v[..., :self.n]) + 1j * np.real(v[..., self.n:])
        return v.reshape(v.shape[:-1] + (self.n_sym, self.n_sc))


class CPOFDM(MultiCarrier):
    """OFDM with a cyclic prefix of ``n_cp`` samples (default NR's 7 %)."""

    kind = "cp-ofdm"
    name = "CP-OFDM"

    def _symbols_time(self, x, pre: int, post: int):
        """Subcarriers to time, each symbol cyclically extended: ``(..., n_sym, pre + nfft + post)``."""
        t = np.arange(-pre, self.nfft + post)
        E = np.exp(2j * np.pi * self.subcarriers[:, None] * t[None, :] / self.nfft) / math.sqrt(self.nfft)
        return x @ E

    def _overlap_add(self, seg, step: int, total: int):
        out = np.zeros(seg.shape[:-2] + (total,), complex)
        for i in range(seg.shape[-2]):
            out[..., i * step:i * step + seg.shape[-1]] += seg[..., i, :]
        return out

    def _modulate(self, x):
        s = self._symbols_time(x, self.n_cp, 0)
        return s.reshape(x.shape[:-2] + (-1,))

    def analysis(self):
        return self._bank(np.ones(self.nfft), self.n_cp)

    def _bank(self, win, start: int, step: int | None = None):
        """Windowed DFT filters: ``win`` begins ``start`` samples into each symbol."""
        step = self.nfft + self.n_cp if step is None else step
        R = np.zeros((self.n_sym, self.n_sc, self.n_samples), complex)
        t = np.arange(win.size)
        E = np.exp(-2j * np.pi * self.subcarriers[:, None] * t[None, :] / self.nfft) * win / math.sqrt(self.nfft)
        for i in range(self.n_sym):
            a = i * step + start
            lo, hi = max(a, 0), min(a + win.size, self.n_samples)
            R[i, :, lo:hi] = E[:, lo - a:hi - a]
        return R.reshape(self.n, -1)


class WOLA(CPOFDM):
    """Windowed OFDM: weighted overlap-and-add at both ends.

    The transmitter extends each symbol and shapes its edges with raised-cosine ramps of
    ``w_tx`` samples that overlap the neighbouring symbols; the receiver windows ``nfft + w_rx``
    samples with ramps of ``w_rx`` and folds them onto one FFT. Both are taken out of the prefix, so
    ``n_cp - w_tx - w_rx`` samples are left for the delay spread. Defaults: a third of the CP each.
    """

    kind = "wola"
    name = "WOLA"

    def __init__(self, n_sc=24, n_sym=14, scs=15e3, nfft=128, n_cp=None, first=None,
                 w_tx: int | None = None, w_rx: int | None = None):
        super().__init__(n_sc, n_sym, scs, nfft, n_cp, first)
        self.w_tx = self.n_cp // 3 if w_tx is None else int(w_tx)
        self.w_rx = self.n_cp // 3 if w_rx is None else int(w_rx)
        if min(self.w_tx, self.w_rx) < 0 or self.w_tx + self.w_rx > self.n_cp:
            raise ValueError("w_tx + w_rx must fit in the cyclic prefix")

    def describe(self):
        return super().describe() + f", windows {self.w_tx} / {self.w_rx}"

    @property
    def n_samples(self):
        return self.n_sym * (self.nfft + self.n_cp) + self.w_tx

    def _modulate(self, x):
        s = self._symbols_time(x, self.n_cp, self.w_tx)
        if self.w_tx:
            r = _ramp(self.w_tx)
            s[..., :self.w_tx] *= r
            s[..., -self.w_tx:] *= r[::-1]
        return self._overlap_add(s, self.nfft + self.n_cp, self.n_samples)

    def analysis(self):
        # the window's folded sum is one everywhere: w(t) + w(t + nfft) = 1 on the ramps. It ends at
        # the end of the untouched part of the symbol, so the delay spread falls in the prefix
        win = np.ones(self.nfft + self.w_rx)
        if self.w_rx:
            r = _ramp(self.w_rx)
            win[:self.w_rx] = r
            win[-self.w_rx:] = r[::-1]
        return self._bank(win, self.n_cp - self.w_rx)


class UFMC(CPOFDM):
    """Universal filtered multicarrier: sub-bands of ``sub_band`` subcarriers, each filtered.

    ``n_cp`` is the filter length minus one: a symbol lasts ``nfft + n_cp`` samples like CP-OFDM's,
    but the interval is filled by the filter tails, not by a prefix. The Dolph-Chebyshev filter
    has ``attenuation_db`` side lobes; each subcarrier is pre-scaled so that its gain is flat. The
    receiver is an FFT of the whole symbol interval (zero padded to ``2 nfft``, every other bin).
    """

    kind = "ufmc"
    name = "UFMC"

    def __init__(self, n_sc=24, n_sym=14, scs=15e3, nfft=128, n_cp=None, first=None, sub_band: int = 12,
                 attenuation_db: float = 40.0):
        super().__init__(n_sc, n_sym, scs, nfft, n_cp, first)
        self.sub_band, self.attenuation_db = int(sub_band), float(attenuation_db)
        if self.sub_band < 1:
            raise ValueError("sub_band must be positive")

    def describe(self):
        return (f"{self.n_sc} subcarriers of {self.scs / 1e3:g} kHz x {self.n_sym} symbols, sub-bands of "
                f"{self.sub_band}, {self.n_cp + 1} taps, {self.attenuation_db:g} dB")

    def _modulate(self, x):
        L = self.n_cp + 1
        f = chebyshev_window(L, self.attenuation_db)
        body = np.zeros(x.shape[:-1] + (self.nfft + L - 1,), complex)
        n = np.arange(L)
        t = np.arange(self.nfft)
        for a in range(0, self.n_sc, self.sub_band):
            sc = self.subcarriers[a:a + self.sub_band]
            fc = 0.5 * (sc[0] + sc[-1])
            taps = f * np.exp(2j * np.pi * fc * n / self.nfft)
            gain = np.exp(-2j * np.pi * sc[:, None] * n[None, :] / self.nfft) @ taps
            E = np.exp(2j * np.pi * sc[:, None] * t[None, :] / self.nfft) / math.sqrt(self.nfft)
            pulses = np.array([np.convolve(e, taps) for e in E]) / gain[:, None]
            body = body + x[..., a:a + self.sub_band] @ pulses
        return body.reshape(x.shape[:-2] + (-1,))

    def analysis(self):
        return self._bank(np.ones(self.nfft + self.n_cp), 0)


class FilteredOFDM(CPOFDM):
    """Filtered OFDM: CP-OFDM through one band-pass filter, matched-filtered at the receiver.

    The filter is a sinc as wide as the band plus ``tone_offset`` subcarriers on each side, cut to
    ``taps`` samples (default ``nfft / 2 + 1``, half a symbol) by a Hann window. Its tails run into
    the neighbouring symbols; most of their energy stays inside the prefix.
    """

    kind = "f-ofdm"
    name = "f-OFDM"

    def __init__(self, n_sc=24, n_sym=14, scs=15e3, nfft=128, n_cp=None, first=None, taps: int | None = None,
                 tone_offset: float = 2.5):
        super().__init__(n_sc, n_sym, scs, nfft, n_cp, first)
        self.taps = self.nfft // 2 + 1 if taps is None else int(taps)
        self.tone_offset = float(tone_offset)
        if self.taps < 1 or self.taps % 2 == 0:
            raise ValueError("taps must be odd")

    def describe(self):
        return super().describe() + f", {self.taps} taps"

    @property
    def n_samples(self):
        return self.n_sym * (self.nfft + self.n_cp) + self.taps - 1

    def filter(self) -> np.ndarray:
        """Filter taps, unit gain in the middle of the band."""
        m = np.arange(self.taps) - self.taps // 2
        bw = min((self.n_sc + 2 * self.tone_offset) / self.nfft, 1.0)
        w = 0.5 * (1 + np.cos(2 * np.pi * m / (self.taps + 1)))
        h = np.sinc(bw * m) * w
        fc = (self.first + 0.5 * (self.n_sc - 1)) / self.nfft
        return h / h.sum() * np.exp(2j * np.pi * fc * m)

    def _filter(self, s, taps):
        n = s.shape[-1] + taps.size - 1
        return np.fft.ifft(np.fft.fft(s, n) * np.fft.fft(taps, n))

    def _modulate(self, x):
        s = self._symbols_time(x, self.n_cp, 0).reshape(x.shape[:-2] + (-1,))
        return self._filter(s, self.filter())

    def analysis(self):
        # correlate the received samples with the filter, then CP-OFDM's DFT windows
        n = self.n_samples
        inner = n - self.taps + 1
        E = np.zeros((self.n_sym, self.n_sc, inner), complex)
        t = np.arange(self.nfft)
        e = np.exp(-2j * np.pi * self.subcarriers[:, None] * t[None, :] / self.nfft) / math.sqrt(self.nfft)
        for i in range(self.n_sym):
            a = i * (self.nfft + self.n_cp) + self.n_cp
            E[i, :, a:a + self.nfft] = e
        return self._filter(E.reshape(self.n, inner), np.conj(self.filter()))


class FBMC(MultiCarrier):
    """FBMC with offset QAM: real symbols at twice the rate on a well-localised filter bank.

    The real part of each QAM symbol goes on one half-symbol and the imaginary part on the next,
    ``nfft / 2`` samples later, with phases ``(pi/2)(l + k)``. No prefix: the time-frequency efficiency
    is one for long transmissions, minus the filter tails of an isolated frame. ``prototype`` is
    ``"phydyas"`` (best containment in frequency) or ``"hermite"`` (more robust to delay and Doppler).
    """

    kind = "fbmc"
    name = "FBMC"
    real = True

    def __init__(self, n_sc=24, n_sym=14, scs=15e3, nfft=128, n_cp=None, first=None,
                 prototype: str = "phydyas", overlap: int | None = None):
        super().__init__(n_sc, n_sym, scs, nfft, 0, first)
        if nfft % 2:
            raise ValueError("nfft must be even")
        self.prototype = prototype.lower()
        self.pulse = prototype_filter(self.prototype, self.nfft, overlap)
        self.name = f"FBMC ({'PHYDYAS' if self.prototype == 'phydyas' else 'Hermite'})"

    def describe(self):
        return (f"{self.n_sc} subcarriers of {self.scs / 1e3:g} kHz x {self.n_sym} symbols, "
                f"{self.prototype}, overlap {self.pulse.size // self.nfft}")

    @property
    def n_samples(self):
        return self.pulse.size + (2 * self.n_sym - 1) * self.nfft // 2

    def _pulses(self):
        t = np.arange(self.pulse.size) - self.pulse.size // 2
        k = np.arange(self.n_sc)
        return self.pulse * np.exp(2j * np.pi * self.subcarriers[:, None] * t / self.nfft) * (1j ** (k % 4))[:, None]

    def _modulate(self, x):
        P = self._pulses()
        out = np.zeros(x.shape[:-2] + (self.n_samples,), complex)
        for i in range(self.n_sym):
            for half, d in enumerate((x[..., i, :].real, x[..., i, :].imag)):
                l = 2 * i + half
                a = l * self.nfft // 2
                out[..., a:a + self.pulse.size] += (1j ** (l % 4)) * (d @ P)
        return out

    def analysis(self):
        return self.matrix().conj().T


class GFDM(CPOFDM):
    """Generalised frequency division multiplexing: blocks of ``n_sub_sym`` circular sub-symbols.

    ``n_sym`` counts sub-symbols and must be a multiple of ``n_sub_sym``. Each subcarrier is filtered
    with a (root) raised cosine of ``rolloff``, circular over the block, and each block of
    ``n_sub_sym nfft`` samples gets one prefix. Subcarriers are not orthogonal: the receiver
    (``detector``) equalises the block in frequency, then applies the matched (``"mf"``),
    zero-forcing (``"zf"``) or MMSE (``"mmse"``) inverse of the filter bank.
    """

    kind = "gfdm"
    name = "GFDM"

    def __init__(self, n_sc=24, n_sym=14, scs=15e3, nfft=128, n_cp=None, first=None, n_sub_sym: int = 7,
                 rolloff: float = 0.3, pulse: str = "rc", detector: str = "zf"):
        super().__init__(n_sc, n_sym, scs, nfft, n_cp, first)
        self.n_sub_sym, self.rolloff = int(n_sub_sym), float(rolloff)
        self.pulse, self.detector = pulse.lower(), detector.lower()
        if self.n_sym % self.n_sub_sym:
            raise ValueError("n_sym must be a multiple of n_sub_sym")
        if self.pulse not in ("rc", "rrc") or self.detector not in ("mf", "zf", "mmse"):
            raise ValueError("pulse is 'rc' or 'rrc', detector 'mf', 'zf' or 'mmse'")

    def describe(self):
        return (f"{self.n_sc} subcarriers of {self.scs / 1e3:g} kHz x {self.n_sym} sub-symbols in blocks of "
                f"{self.n_sub_sym}, {self.pulse.upper()} {self.rolloff:g}, {self.detector.upper()}")

    @property
    def n_blocks(self):
        return self.n_sym // self.n_sub_sym

    @property
    def spacing(self):
        return self.nfft + self.n_cp / self.n_sub_sym

    @property
    def n_samples(self):
        return self.n_blocks * (self.n_sub_sym * self.nfft + self.n_cp)

    def block_matrix(self) -> np.ndarray:
        """The filter bank ``A (n_sub_sym nfft, n_sub_sym n_sc)`` of one block, without prefix."""
        A = getattr(self, "_A", None)
        if A is not None:
            return A
        M, N = self.n_sub_sym, self.nfft * self.n_sub_sym
        f = np.abs(np.fft.fftfreq(N) * N) / M                         # in subcarriers
        a = max(self.rolloff, 1e-12)
        G = np.where(f <= (1 - a) / 2, 1.0,
                     np.where(f >= (1 + a) / 2, 0.0, 0.5 * (1 + np.cos(np.pi * (f - (1 - a) / 2) / a))))
        if self.pulse == "rrc":
            G = np.sqrt(G)
        g = np.fft.ifft(G)
        g = g / np.sqrt(np.sum(np.abs(g) ** 2))
        n = np.arange(N)
        cols = [np.roll(g, m * self.nfft)[:, None] * np.exp(2j * np.pi * np.outer(n, self.subcarriers) / self.nfft)
                for m in range(M)]
        self._A = np.concatenate(cols, axis=1)
        return self._A

    def _modulate(self, x):
        M = self.n_sub_sym
        A = self.block_matrix()
        b = x.reshape(x.shape[:-2] + (self.n_blocks, M * self.n_sc)) @ A.T
        b = np.concatenate([b[..., b.shape[-1] - self.n_cp:], b], axis=-1) if self.n_cp else b
        return b.reshape(x.shape[:-2] + (-1,))

    def noise_enhancement(self) -> float:
        """Noise power of the zero-forcing outputs relative to orthogonal symbols (1 = none)."""
        A = self.block_matrix()
        return float(np.mean(np.sum(np.abs(np.linalg.pinv(A)) ** 2, axis=1)))

    def receiver(self, C, n0: float = 0.0):
        M, N, q = self.n_sub_sym, self.nfft * self.n_sub_sym, self.n_sub_sym * self.n_sc
        A = self.block_matrix() * self._scale
        F = np.fft.fft(A, axis=0, norm="ortho")
        W = np.zeros((self.n, self.n_samples), complex)
        for b in range(self.n_blocks):
            t0 = b * (N + self.n_cp) + self.n_cp
            Cb = np.fft.fft(C[t0:t0 + N, b * q:(b + 1) * q], axis=0, norm="ortho")
            # one channel tap per DFT bin of the block (least squares over the pulses that use it)
            den = np.sum(np.abs(F) ** 2, axis=1)
            use = den > 1e-9 * den.max()
            h = np.zeros(N, complex)
            h[use] = np.sum(Cb * np.conj(F), axis=1)[use] / den[use]
            HF = h[:, None] * F
            if self.detector == "mf":
                B = HF.conj().T
            elif self.detector == "zf":
                eq = np.zeros(N, complex)
                eq[use] = np.conj(h[use]) / np.maximum(np.abs(h[use]) ** 2, 1e-12)
                B = np.linalg.pinv(F) * eq[None, :]
            else:
                B = np.linalg.solve(HF.conj().T @ HF + max(n0, 1e-12) * np.eye(q), HF.conj().T)
            W[b * q:(b + 1) * q, t0:t0 + N] = np.fft.fft(B, axis=1, norm="ortho")
        g = np.einsum("ij,ji->i", W, C)
        return W * (np.conj(g) / np.maximum(np.abs(g) ** 2, 1e-30))[:, None]


def multicarrier(kind: str, n_sc: int = 24, n_sym: int = 14, scs: float = 15e3, nfft: int = 128,
                 n_cp: int | None = None, first: int | None = None, **kw) -> MultiCarrier:
    """A waveform by name (``MC_KINDS``); ``"fbmc-hermite"`` and ``"fbmc-phydyas"`` pick the prototype."""
    k = kind.lower().replace("_", "-")
    if k.startswith("fbmc-"):
        kw.setdefault("prototype", k[5:])
        k = "fbmc"
    cls = {"cp-ofdm": CPOFDM, "ofdm": CPOFDM, "wola": WOLA, "ufmc": UFMC, "f-ofdm": FilteredOFDM,
           "fbmc": FBMC, "gfdm": GFDM}.get(k)
    if cls is None:
        raise ValueError(f"unknown waveform {kind!r}; choose from {MC_KINDS}")
    return cls(n_sc, n_sym, scs, nfft, n_cp, first, **kw)


# ----------------------------------------------------------------------------------- spectrum
def spectrum(waveform: MultiCarrier, resolution: int = 16):
    """Exact power spectral density for independent unit-energy symbols: ``(f, psd_db)``.

    ``f`` in Hz, ``resolution`` points per subcarrier; 0 dB is the mean over the occupied band.
    The frame is isolated, so its edges count.
    """
    wf = waveform
    T = wf.matrix()
    n = wf.nfft * resolution
    while n < wf.n_samples:
        n *= 2
    P = np.zeros(n)
    for a in range(0, T.shape[1], 128):
        P += np.sum(np.abs(np.fft.fft(T[:, a:a + 128], n, axis=0)) ** 2, axis=1)
    f = np.fft.fftshift(np.fft.fftfreq(n)) * wf.nfft                   # in subcarriers
    P = np.fft.fftshift(P)
    step = max(1, n // (wf.nfft * resolution))
    if step > 1:
        P = P.reshape(-1, step).mean(axis=1)
        f = f.reshape(-1, step).mean(axis=1)
    inb = (f >= wf.first) & (f <= wf.first + wf.n_sc - 1)
    return f * wf.scs, 10 * np.log10(np.maximum(P / P[inb].mean(), 1e-30))


def leakage(waveform: MultiCarrier, guard: float = 1.0, width: int = 12, resolution: int = 16) -> float:
    """Power (dB, relative to the same width in band) that leaks into ``width`` subcarriers which
    start ``guard`` subcarriers beyond the upper band edge."""
    f, p = spectrum(waveform, resolution)
    k = f / waveform.scs
    top = waveform.first + waveform.n_sc - 0.5
    m = (k >= top + guard) & (k <= top + guard + width)
    if not np.any(m):
        raise ValueError("the neighbouring band lies outside the sampled bandwidth: use a larger nfft")
    return float(10 * np.log10(np.mean(10 ** (p[m] / 10))))


def guard_band(waveform: MultiCarrier, limit_db: float = -45.0, resolution: int = 16) -> float:
    """Distance (Hz) from the band edge beyond which the spectrum stays below ``limit_db``.

    Returns ``inf`` when it never does inside the sampled bandwidth."""
    f, p = spectrum(waveform, resolution)
    top = (waveform.first + waveform.n_sc - 0.5) * waveform.scs
    m = f >= top
    over = np.flatnonzero(p[m] > limit_db)
    if over.size == 0:
        return 0.0
    if over[-1] >= np.count_nonzero(m) - 2:
        return math.inf
    return float(f[m][over[-1] + 1] - top)


def multicarrier_papr(waveform: MultiCarrier, scheme: str = "qpsk", n_frames: int = 200, levels_db=None, rng=None):
    """CCDF of the instantaneous power over the mean power: ``(levels_db, P(power > level))``.

    Counted per sample of the frame (filter tails left out); use ``nfft >= 4 n_sc`` so that peaks
    between samples show."""
    from .modulation import bits_per_symbol, modulate

    rng = np.random.default_rng(rng)
    lv = np.arange(0, 13.01, 0.25) if levels_db is None else np.asarray(levels_db, float)
    q = bits_per_symbol(scheme)
    b = rng.integers(0, 2, n_frames * waveform.n * q, dtype=np.int8)
    p = np.abs(waveform.modulate(modulate(b, scheme).reshape(n_frames, waveform.n_sym, waveform.n_sc))) ** 2
    pad = (waveform.n_samples - int(waveform.n_sym * waveform.spacing)) // 2
    p = p[:, pad:p.shape[1] - pad]
    r = np.sort((10 * np.log10(np.maximum(p / p.mean(), 1e-30))).ravel())
    return lv, 1 - np.searchsorted(r, lv, side="right") / r.size


# ------------------------------------------------------------------------- channel, interference
def apply_channel(waveform: MultiCarrier, channel, S, start_time: float = 0.0, guard: int = 16):
    """Pass the columns of ``S (n_samples, m)`` through ``channel`` (first receive antenna).

    ``channel`` is ``None`` (ideal), a :class:`~propagon.link.waveforms.DDPaths`, any Propagon
    channel or a ``(taps, guard)`` pair from :func:`~propagon.link.waveforms.frame_taps`."""
    if channel is None:
        return S
    if isinstance(channel, tuple):
        taps, g = channel
    else:
        from .waveforms import frame_taps
        taps, g = frame_taps(waveform, channel, start_time, guard)
    n, _, L = taps.shape
    out = np.zeros(S.shape, complex)
    for l in range(L):
        h = taps[:, 0, l]
        d = l - g                                                     # out[i] += h[i] S[i - d]
        if not np.any(h) or abs(d) >= n:
            continue
        if d >= 0:
            out[d:] += h[d:, None] * S[:n - d]
        else:
            out[:n + d] += h[:n + d, None] * S[-d:]
    return out


@dataclass
class LinkMatrices:
    """Exact statistics of every symbol after a linear receiver (see :func:`link_matrices`)."""

    waveform: MultiCarrier
    W: np.ndarray = field(repr=False)          # receive filters
    gain: np.ndarray = field(repr=False)       # end-to-end matrix W G T (its real part for FBMC)
    interference: np.ndarray                   # power per symbol for unit-energy symbols, (n_sym, n_sc)
    noise: np.ndarray                          # noise power per unit noise variance, (n_sym, n_sc)

    def sinr(self, n0: float = 0.0, extra=0.0) -> np.ndarray:
        """SINR of each symbol ``(n_sym, n_sc)``; ``extra`` is interference power from elsewhere."""
        return 1.0 / np.maximum(self.interference + n0 * self.noise + extra, 1e-30)

    @property
    def sir_db(self) -> float:
        """Mean signal-to-interference ratio of the frame without noise (dB)."""
        return float(-10 * np.log10(max(np.mean(self.interference), 1e-30)))


def _fold(wf: MultiCarrier, p) -> np.ndarray:
    """Per-output powers as ``(n_sym, n_sc)`` (FBMC: real and imaginary parts add up)."""
    if wf.real:
        p = p[:wf.n] + p[wf.n:]
    return p.reshape(wf.n_sym, wf.n_sc)


def link_matrices(waveform: MultiCarrier, channel=None, n0: float = 0.0, start_time: float = 0.0,
                  guard: int = 16) -> LinkMatrices:
    """Gain, inter-symbol plus inter-carrier interference and noise of each symbol, exactly.

    The receiver knows the channel and uses the waveform's own equaliser (one tap per symbol; per
    DFT bin of the block for GFDM). ``n0`` only matters to GFDM's MMSE detector.
    """
    wf = waveform
    C = apply_channel(wf, channel, wf.matrix(), start_time, guard)
    return _link(wf, C, n0)


def neighbour_interference(victim: MultiCarrier, aggressor: MultiCarrier, offset: int = 0, power_db: float = 0.0,
                           W=None) -> np.ndarray:
    """Interference power ``(n_sym, n_sc)`` of an unsynchronised neighbour, per victim symbol.

    ``aggressor`` transmits on its own subcarriers (another numerology is fine: the sample rates must
    match), ``offset`` samples late and ``power_db`` stronger per hertz, and is assumed to go on
    before and after the victim's frame. ``W`` are the victim's receive filters (default: ideal
    channel). Unit-energy victim symbols, so ``1 / result`` is the SIR.
    """
    v, a = victim, aggressor
    if abs(v.sample_rate - a.sample_rate) > 1e-6 * v.sample_rate:
        raise ValueError("victim and aggressor need the same sample rate")
    W = v._ideal_receiver() if W is None else W
    Ta = a.matrix()
    period = int(round(a.n_sym * a.spacing))
    n = v.n_samples
    P = np.zeros(W.shape[0])
    lo = -int(math.ceil((n + a.n_samples) / period)) - 1
    for r in range(lo, -lo + 1):
        s0 = offset + r * period
        i0, i1 = max(0, s0), min(n, s0 + a.n_samples)
        if i1 <= i0:
            continue
        X = W[:, i0:i1] @ Ta[i0 - s0:i1 - s0]
        if a.real:                                              # real symbols of energy 1/2 each
            P += 0.5 * np.sum(X.real ** 2 if v.real else np.abs(X) ** 2, axis=1)
        else:                                                   # a real part takes half the power
            P += (0.5 if v.real else 1.0) * np.sum(np.abs(X) ** 2, axis=1)
    return _fold(v, P) * 10 ** (power_db / 10)


def doppler_sir(scs: float, max_doppler: float, n: int = 2000) -> float:
    """Signal-to-interference ratio (dB) of rectangular-pulse OFDM in a flat Jakes channel.

    ``sigma^2 = 1 - int_-1^1 (1 - |x|) J0(2 pi f_d T x) dx`` with ``T = 1 / scs`` (many subcarriers):
    the closed form that checks :func:`link_matrices` under Doppler."""
    x = (np.arange(n) + 0.5) / n
    th = (np.arange(400) + 0.5) * np.pi / 400
    J0 = np.mean(np.cos(2 * np.pi * max_doppler / scs * x[:, None] * np.sin(th)[None, :]), axis=1)
    s = 2 * np.mean((1 - x) * J0)
    return float(10 * np.log10(s / max(1 - s, 1e-300)))


# ----------------------------------------------------------------------------------- coded link
@dataclass
class MultiCarrierResult:
    """Coded performance of one waveform (see :func:`run_multicarrier`)."""

    name: str
    waveform: MultiCarrier
    snr_db: np.ndarray
    bler: np.ndarray
    ber: np.ndarray                     # coded-bit error rate before decoding
    sinr_db: np.ndarray                 # mean post-detection SINR
    throughput: np.ndarray              # decoded bits per second per hertz of occupied band
    tbs: int
    frames: np.ndarray

    @property
    def peak_throughput(self) -> float:
        return self.tbs / (self.waveform.n / self.waveform.efficiency)


def run_multicarrier(waveforms, channel=None, snr_db=(0, 5, 10, 15, 20), mcs=None, scheme: str = "qpsk",
                     code_rate=0.5, table: str = "qam64", n_frames: int = 20, neighbour=None,
                     max_iter: int = 20, rng=None) -> dict:
    """LDPC-coded block error rate and throughput of several waveforms on the same channel drops.

    ``waveforms`` is a list (or dict name -> waveform) of :class:`MultiCarrier` with one sample rate.
    ``channel`` is ``None`` (AWGN), a source ``(times, rng) -> channel`` such as
    :func:`~propagon.link.waveforms.tdl_channel`, or a fixed channel. ``neighbour`` optionally adds
    unsynchronised users: a function ``(waveform, rng) -> [(aggressor, offset, power_db), ...]``;
    their signals are sent and received sample by sample (over their own independent flat Rayleigh
    channels when ``channel`` is given). The receiver knows the channel, uses each waveform's own
    equaliser and the exact SINR of every symbol, neighbours included. Throughput counts the
    prefixes at the symbol spacing of a long transmission; ``burst_efficiency`` of the waveform tells
    what an isolated frame loses to filter tails.

    Returns ``{name: MultiCarrierResult}``.
    """
    from fractions import Fraction

    from .modulation import bits_per_symbol, demodulate, modulate
    from .sch import mcs as mcs_lookup
    from .sch import sch_decode, sch_encode, transport_block_size
    from .waveforms import _channel_source

    rng = np.random.default_rng(rng)
    if isinstance(waveforms, dict):
        names, wfs = list(waveforms), list(waveforms.values())
    else:
        wfs = list(waveforms)
        names = [w.name for w in wfs]
        if len(set(names)) != len(names):
            raise ValueError("two waveforms share a name: pass a dict name -> waveform")
    if len({w.sample_rate for w in wfs}) != 1:
        raise ValueError("all waveforms need the same sample rate")
    fs = wfs[0].sample_rate
    if mcs is not None:
        qm, R = mcs_lookup(mcs, table) if np.isscalar(mcs) else (int(mcs[0]), Fraction(mcs[1]))
        scheme = {1: "bpsk", 2: "qpsk", 4: "16qam", 6: "64qam", 8: "256qam", 10: "1024qam"}[qm]
    else:
        qm, R = bits_per_symbol(scheme), Fraction(code_rate).limit_denominator(1024)
    snr = np.atleast_1d(np.asarray(snr_db, float))
    S, nW = snr.size, len(wfs)
    n0s = 10 ** (-snr / 10)
    src = None if channel is None else _channel_source(channel)
    times = np.arange(max(w.n_samples for w in wfs)) / fs
    tbs = [transport_block_size(qm, R, n_re=w.n) for w in wfs]
    fails, ber, sinr_acc = np.zeros((nW, S)), np.zeros((nW, S)), np.zeros((nW, S))
    for _ in range(int(n_frames)):
        seed = int(rng.integers(1 << 62))
        ch = None if src is None else src(times, np.random.default_rng([seed, 0]))
        for i, w in enumerate(wfs):
            g = np.random.default_rng([seed, 1])
            tb = g.integers(0, 2, tbs[i], dtype=np.int8)
            cw = sch_encode(tb, R, w.n * qm, qm)
            x = modulate(cw, scheme)
            C = apply_channel(w, ch, w.matrix())
            r = C @ (np.concatenate([x.real, x.imag]) if w.real else x)
            LM = None
            aggr = [] if neighbour is None else neighbour(w, np.random.default_rng([seed, 2]))
            ga = np.random.default_rng([seed, 3])
            parts = []
            for a, off, pdb in aggr:
                c = 1.0 if ch is None else complex(ga.standard_normal(), ga.standard_normal()) / math.sqrt(2)
                parts.append((a, off, pdb, abs(c) ** 2))
                r = r + c * 10 ** (pdb / 20) * _stream(a, off, w.n_samples, scheme, ga)
            z = (g.standard_normal(w.n_samples) + 1j * g.standard_normal(w.n_samples)) / math.sqrt(2)
            for s in range(S):
                if LM is None or (w.kind == "gfdm" and w.detector == "mmse"):
                    LM = _link(w, C, n0s[s])
                    extra = np.zeros((w.n_sym, w.n_sc))
                    for a, off, pdb, p in parts:
                        extra = extra + p * neighbour_interference(w, a, off, pdb, LM.W)
                sinr = LM.sinr(n0s[s], extra).ravel()
                xh = w.symbols(LM.W @ (r + math.sqrt(n0s[s]) * z)).ravel()
                llr = demodulate(xh, scheme, 1.0 / sinr, "maxlog")
                fails[i, s] += not bool(np.all(sch_decode(llr[None], tbs[i], R, qm, max_iter=max_iter).tb_ok))
                ber[i, s] += np.mean((llr < 0) != (cw == 1))
                sinr_acc[i, s] += np.mean(sinr)
    out = {}
    for i, (name, w) in enumerate(zip(names, wfs)):
        bl = fails[i] / n_frames
        out[name] = MultiCarrierResult(
            name=name, waveform=w, snr_db=snr, bler=bl, ber=ber[i] / n_frames,
            sinr_db=10 * np.log10(sinr_acc[i] / n_frames), throughput=tbs[i] * (1 - bl) * w.efficiency / w.n,
            tbs=tbs[i], frames=np.full(S, int(n_frames)))
    return out


def _link(w, C, n0):
    W = w.receiver(C, n0)
    G = W @ C
    if w.real:
        G = G.real
        p = 0.5 * (np.sum(G ** 2, axis=1) - np.diag(G) ** 2)
        nz = 0.5 * np.sum(np.abs(W) ** 2, axis=1)
    else:
        p = np.sum(np.abs(G) ** 2, axis=1) - np.abs(np.diag(G)) ** 2
        nz = np.sum(np.abs(W) ** 2, axis=1)
    return LinkMatrices(w, W, G, _fold(w, np.maximum(p, 0.0)), _fold(w, nz))


def _stream(a: MultiCarrier, offset: int, n: int, scheme: str, rng) -> np.ndarray:
    """``n`` samples of a continuous transmission of ``a`` whose frames start at ``offset``."""
    from .modulation import bits_per_symbol, modulate

    q = bits_per_symbol(scheme)
    period = int(round(a.n_sym * a.spacing))
    out = np.zeros(n, complex)
    lo = -int(math.ceil((n + a.n_samples) / period)) - 1
    for r in range(lo, -lo + 1):
        s0 = offset + r * period
        i0, i1 = max(0, s0), min(n, s0 + a.n_samples)
        if i1 <= i0:
            continue
        s = a.modulate(modulate(rng.integers(0, 2, a.n * q, dtype=np.int8), scheme))
        out[i0:i1] += s[i0 - s0:i1 - s0]
    return out
