"""6G waveforms on Propagon channels: OFDM, DFT-s-OFDM, zero-tail DFT-s-OFDM, OTFS, AFDM, OCDM.

Powered by JuliaSpace LLC.

Every waveform carries a frame of ``n`` complex symbols ``x`` (a time-frequency grid, a
delay-Doppler grid or the chirp domain of the discrete affine Fourier transform) on ``n_core``
time samples ``z = V x``, where ``V`` has orthonormal columns, and prefixes copy core samples
(cyclic, or chirp-periodic for AFDM): the frame is ``s = C z``. The receiver drops the prefixes
(``S``) and takes ``y = V^H S r``. Through a linear time-varying channel with per-sample taps
(the matrix ``G``)::

    y = H x + w,    H = V^H (S G C) V,

and ``w`` is white with the time-domain noise variance, because ``V^H S S^H V = I``.
:func:`effective_channel` builds ``H`` exactly, for any Propagon channel (its taps are
interpolated sample by sample, so Doppler, inter-carrier and inter-symbol interference are all
in ``H``) or for explicit delay-Doppler paths (:class:`DDPaths`). The frame is isolated: nothing
is sent before or after it.

All waveforms are critically sampled: the sample rate is the occupied bandwidth (``n_sub``
subcarriers of ``scs`` Hz). Grids are ``(n_sym, n_sub)`` arrays, i.e. ``x.reshape(n_sym,
n_sub)``: OFDM symbol by subcarrier, or Doppler bin by delay bin for OTFS.

Sources:

* OTFS: R. Hadani et al., "Orthogonal time frequency space modulation", IEEE WCNC 2017,
  doi:10.1109/WCNC.2017.7925924; P. Raviteja, K. T. Phan, Y. Hong, E. Viterbo, "Interference
  cancellation and iterative detection for orthogonal time frequency space modulation", IEEE
  Trans. Wireless Commun. 17(10), 2018, pp. 6501-6515 (rectangular pulses, reduced CP);
  P. Raviteja, K. T. Phan, Y. Hong, "Embedded pilot-aided channel estimation for OTFS in
  delay-Doppler channels", IEEE Trans. Veh. Technol. 68(5), 2019, pp. 4906-4917.
* AFDM: A. Bemani, N. Ksairi, M. Kountouris, "Affine frequency division multiplexing for next
  generation wireless communications", IEEE Trans. Wireless Commun. 22(11), 2023
  (arXiv:2204.12798): the DAFT ``A = L_c2 F L_c1``, the chirp-periodic prefix, ``c1``, the
  embedded pilot with ``Q`` guard symbols each side. The paper writes a Doppler as
  ``exp(-2j pi f n)``; here it is ``exp(+2j pi nu t)``, so a path lands at ``-alpha + 2 N c1 l``.
* OCDM: X. Ouyang, J. Zhao, "Orthogonal chirp division multiplexing", IEEE Trans. Commun.
  64(9), 2016, pp. 3946-3957 (AFDM with ``c1 = c2 = 1 / (2N)``).
* Zero-tail DFT-s-OFDM: G. Berardinelli, F. M. L. Tavares, T. B. Sorensen, P. Mogensen,
  K. Pajukoski, "Zero-tail DFT-spread-OFDM signals", IEEE Globecom Workshops 2013,
  pp. 229-234.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

KINDS = ("ofdm", "dfts-ofdm", "zt-dfts-ofdm", "otfs", "cp-otfs", "afdm", "ocdm")


def _cp_default(n_sub: int) -> int:
    """NR's normal cyclic prefix, 144 of 2048 samples (7 %), at least one sample."""
    return max(1, round(n_sub * 144 / 2048))


# --------------------------------------------------------------------------------- waveforms
class Waveform:
    """A frame of ``n`` symbols on ``n_samples`` time samples at ``sample_rate``.

    Subclasses define :meth:`transform` (``V x``), :meth:`inverse` (``V^H z``, both on the last
    axis) and the prefix layout. :meth:`modulate` and :meth:`demodulate` take whole frames.
    """

    name = "waveform"
    kind = ""

    def __init__(self, n_sub: int, n_sym: int, scs: float, n_cp: int, cp_per_block: bool,
                 block: int):
        self.n_sub = int(n_sub)
        self.n_sym = int(n_sym)
        self.scs = float(scs)
        self.n_cp = int(n_cp)
        if self.n_sub < 1 or self.n_sym < 1 or self.n_cp < 0:
            raise ValueError("n_sub and n_sym must be positive and n_cp >= 0")
        self._per_block = bool(cp_per_block)
        self._block = int(block)
        self._layout_cache = None

    # sizes ---------------------------------------------------------------------------------
    @property
    def n(self) -> int:
        """Symbols per frame (the length of ``x``)."""
        return self.n_sub * self.n_sym

    @property
    def n_core(self) -> int:
        """Time samples without prefixes."""
        return self.n_sub * self.n_sym

    @property
    def n_blocks(self) -> int:
        return self.n_core // self._block

    @property
    def n_samples(self) -> int:
        """Time samples per frame, prefixes included."""
        return self.n_core + self.n_cp * (self.n_blocks if self._per_block else 1)

    @property
    def sample_rate(self) -> float:
        return self.n_sub * self.scs

    @property
    def duration(self) -> float:
        return self.n_samples / self.sample_rate

    @property
    def prefix_overhead(self) -> float:
        """Fraction of the frame's samples spent on prefixes (and zero head / tail symbols)."""
        return 1.0 - self.n / self.n_samples

    def grid(self, x) -> np.ndarray:
        """``x`` as the waveform's 2-D grid ``(n_sym, n_sub)``."""
        return np.asarray(x).reshape(np.shape(x)[:-1] + (self.n_sym, self.n_sub))

    def __repr__(self):
        return f"{type(self).__name__}({self.describe()})"

    def describe(self) -> str:
        return f"{self.n_sub} x {self.n_sym}, {self.scs / 1e3:g} kHz, CP {self.n_cp}"

    # transforms (override) -----------------------------------------------------------------
    def transform(self, x) -> np.ndarray:
        raise NotImplementedError

    def inverse(self, z) -> np.ndarray:
        raise NotImplementedError

    def _prefix_factor(self, src) -> np.ndarray:
        return np.ones(np.size(src), complex)

    # layout --------------------------------------------------------------------------------
    def layout(self):
        """``(core_pos, pre_pos, pre_src, pre_fac)``: where each core sample sits in the frame,
        and for each prefix sample its position, the core sample it copies and the factor."""
        if self._layout_cache is None:
            B, cp = self._block, self.n_cp
            j = np.arange(self.n_core)
            if self._per_block:
                b = j // B
                core_pos = j + (b + 1) * cp
                bb = np.repeat(np.arange(self.n_blocks), cp)
                i = np.tile(np.arange(cp), self.n_blocks)
                pre_pos = bb * (B + cp) + i
                pre_src = bb * B + B - cp + i
            else:
                core_pos = j + cp
                pre_pos = np.arange(cp)
                pre_src = self.n_core - cp + pre_pos
            if cp > (B if self._per_block else self.n_core):
                raise ValueError("the prefix is longer than its block")
            self._layout_cache = (core_pos, pre_pos, pre_src, self._prefix_factor(pre_src))
        return self._layout_cache

    def modulate(self, x) -> np.ndarray:
        """Frame samples ``(..., n_samples)`` of symbols ``(..., n)``."""
        x = np.asarray(x, complex)
        if x.shape[-1] != self.n:
            raise ValueError(f"expected {self.n} symbols per frame, got {x.shape[-1]}")
        z = self.transform(x)
        core_pos, pre_pos, pre_src, pre_fac = self.layout()
        s = np.zeros(x.shape[:-1] + (self.n_samples,), complex)
        s[..., core_pos] = z
        s[..., pre_pos] = z[..., pre_src] * pre_fac
        return s

    def demodulate(self, r) -> np.ndarray:
        """Symbols ``(..., n)`` from frame samples ``(..., n_samples)``: drop prefixes, ``V^H``."""
        r = np.asarray(r, complex)
        core_pos = self.layout()[0]
        return self.inverse(r[..., core_pos])


class OFDM(Waveform):
    """CP-OFDM: ``n_sym`` symbols of ``n_sub`` subcarriers, a cyclic prefix of ``n_cp`` each."""

    name = "OFDM"
    kind = "ofdm"

    def __init__(self, n_sub: int = 16, n_sym: int = 16, scs: float = 15e3, n_cp: int | None = None):
        super().__init__(n_sub, n_sym, scs, _cp_default(n_sub) if n_cp is None else n_cp, True, n_sub)

    def transform(self, x):
        x = np.asarray(x, complex)
        g = x.reshape(x.shape[:-1] + (self.n_sym, self.n_sub))
        return np.fft.ifft(g, axis=-1, norm="ortho").reshape(x.shape)

    def inverse(self, z):
        z = np.asarray(z, complex)
        g = z.reshape(z.shape[:-1] + (self.n_sym, self.n_sub))
        return np.fft.fft(g, axis=-1, norm="ortho").reshape(z.shape)


class DFTsOFDM(Waveform):
    """DFT-spread OFDM (single-carrier FDMA), optionally zero-tail.

    Each of the ``n_sym`` symbols spreads ``n_alloc - head - tail`` data symbols, with ``head``
    and ``tail`` zeros, by an ``n_alloc``-point DFT onto ``n_alloc`` contiguous subcarriers
    (centred) of ``n_sub``, then an ``n_sub``-point IFFT. ``n_alloc = n_sub`` (default) gives
    single-carrier blocks. Zero-tail DFT-s-OFDM is ``n_cp = 0`` with ``tail`` (and ``head``)
    zeros: the low-power tail of each symbol takes the delay spread instead of a CP.
    """

    name = "DFT-s-OFDM"
    kind = "dfts-ofdm"

    def __init__(self, n_sub: int = 16, n_sym: int = 16, scs: float = 15e3, n_cp: int | None = None,
                 n_alloc: int | None = None, head: int = 0, tail: int = 0):
        super().__init__(n_sub, n_sym, scs, _cp_default(n_sub) if n_cp is None else n_cp, True, n_sub)
        self.n_alloc = self.n_sub if n_alloc is None else int(n_alloc)
        self.head, self.tail = int(head), int(tail)
        if not 0 < self.n_alloc <= self.n_sub or self.head + self.tail >= self.n_alloc:
            raise ValueError("need 0 < n_alloc <= n_sub and head + tail < n_alloc")
        # DFT bin i keeps its frequency (i, or i - n_alloc in the upper half) around DC, so the
        # symbol is a band-limited interpolation of its data (the identity for n_alloc = n_sub)
        i = np.arange(self.n_alloc)
        self._sc = np.where(i < (self.n_alloc + 1) // 2, i, i - self.n_alloc) % self.n_sub
        self._data = np.arange(self.head, self.n_alloc - self.tail)
        if self.n_cp == 0 and (self.head or self.tail):
            self.name = "ZT-DFT-s-OFDM"
            self.kind = "zt-dfts-ofdm"

    @property
    def n(self) -> int:
        return self.n_sym * self._data.size

    def describe(self) -> str:
        s = super().describe()
        if self.n_alloc != self.n_sub:
            s += f", {self.n_alloc} subcarriers"
        if self.head or self.tail:
            s += f", head {self.head} tail {self.tail}"
        return s

    def grid(self, x):
        return np.asarray(x).reshape(np.shape(x)[:-1] + (self.n_sym, self._data.size))

    def transform(self, x):
        x = np.asarray(x, complex)
        lead = x.shape[:-1]
        d = np.zeros(lead + (self.n_sym, self.n_alloc), complex)
        d[..., self._data] = x.reshape(lead + (self.n_sym, self._data.size))
        f = np.zeros(lead + (self.n_sym, self.n_sub), complex)
        f[..., self._sc] = np.fft.fft(d, axis=-1, norm="ortho")
        return np.fft.ifft(f, axis=-1, norm="ortho").reshape(lead + (self.n_core,))

    def inverse(self, z):
        z = np.asarray(z, complex)
        lead = z.shape[:-1]
        f = np.fft.fft(z.reshape(lead + (self.n_sym, self.n_sub)), axis=-1, norm="ortho")
        d = np.fft.ifft(f[..., self._sc], axis=-1, norm="ortho")
        return d[..., self._data].reshape(lead + (self.n,))

    def subcarriers(self, z):
        """Allocated subcarriers ``(..., n_sym, n_alloc)`` of core samples (for one-tap FDE)."""
        z = np.asarray(z, complex)
        f = np.fft.fft(z.reshape(z.shape[:-1] + (self.n_sym, self.n_sub)), axis=-1, norm="ortho")
        return f[..., self._sc]


class OTFS(Waveform):
    """OTFS with rectangular pulses: ``n_sym`` Doppler bins by ``n_sub`` delay bins.

    The delay-Doppler grid ``X[k, m]`` (``x.reshape(n_sym, n_sub)``) becomes time samples
    ``s[q n_sub + m] = N^-1/2 sum_k X[k, m] exp(2j pi q k / N)`` (ISFFT and OFDM modulation in
    one step). ``rcp=True`` (reduced-CP OTFS) puts one prefix of ``n_cp`` before the frame;
    ``rcp=False`` (CP-OTFS) one before each of the ``n_sym`` blocks, like OFDM.
    """

    name = "OTFS"
    kind = "otfs"

    def __init__(self, n_sub: int = 16, n_sym: int = 16, scs: float = 15e3, n_cp: int | None = None,
                 rcp: bool = True):
        super().__init__(n_sub, n_sym, scs, _cp_default(n_sub) if n_cp is None else n_cp, not rcp, n_sub)
        self.rcp = bool(rcp)
        if not rcp:
            self.name, self.kind = "CP-OTFS", "cp-otfs"

    def transform(self, x):
        x = np.asarray(x, complex)
        g = x.reshape(x.shape[:-1] + (self.n_sym, self.n_sub))
        return np.fft.ifft(g, axis=-2, norm="ortho").reshape(x.shape)

    def inverse(self, z):
        z = np.asarray(z, complex)
        g = z.reshape(z.shape[:-1] + (self.n_sym, self.n_sub))
        return np.fft.fft(g, axis=-2, norm="ortho").reshape(z.shape)


class AFDM(Waveform):
    """Affine frequency division multiplexing: ``N = n_sub n_sym`` chirps in one block.

    ``x`` is in the DAFT domain; ``s = A^H x`` with ``A = L_c2 F L_c1``, ``L_c = diag(exp(-2j pi
    c n^2))`` and the unitary DFT ``F``, and a chirp-periodic prefix of ``n_cp`` samples
    ``s[n] = s[N + n] exp(-2j pi c1 (N^2 + 2 N n))`` (a plain CP when ``2 N c1`` is an integer and
    ``N`` is even). ``c1 = (2 (alpha_max + xi) + 1) / (2 N)`` separates paths whose Doppler is up to
    ``alpha_max`` (integer part, in units of ``sample_rate / N``) plus ``xi`` guard bins for
    fractional Doppler; ``c2`` defaults to the irrational ``1 / (2 pi N^2)``, much smaller than
    ``1 / (2N)`` as the paper asks (no linear detector's SINR depends on it).
    """

    name = "AFDM"
    kind = "afdm"

    def __init__(self, n_sub: int = 16, n_sym: int = 16, scs: float = 15e3, n_cp: int | None = None,
                 alpha_max: int = 1, xi: int = 0, c1: float | None = None, c2: float | None = None):
        super().__init__(n_sub, n_sym, scs, _cp_default(n_sub) if n_cp is None else n_cp, False, n_sub * n_sym)
        N = self.n_core
        self.alpha_max, self.xi = int(alpha_max), int(xi)
        self.c1 = (2 * (self.alpha_max + self.xi) + 1) / (2 * N) if c1 is None else float(c1)
        self.c2 = 1.0 / (2 * math.pi * N * N) if c2 is None else float(c2)
        n = np.arange(N)
        self._l1 = np.exp(-2j * np.pi * self.c1 * (n.astype(float) ** 2))
        self._l2 = np.exp(-2j * np.pi * self.c2 * (n.astype(float) ** 2))
        if self.n_cp > N:
            raise ValueError("the prefix is longer than the frame")

    @classmethod
    def ocdm(cls, n_sub: int = 16, n_sym: int = 16, scs: float = 15e3, n_cp: int | None = None) -> AFDM:
        """OCDM: the DAFT with ``c1 = c2 = 1 / (2N)`` (the discrete Fresnel transform)."""
        N = n_sub * n_sym
        w = cls(n_sub, n_sym, scs, n_cp, c1=1 / (2 * N), c2=1 / (2 * N))
        w.name, w.kind = "OCDM", "ocdm"
        return w

    @property
    def chirp_spacing(self) -> float:
        """Spacing of the chirp subcarriers, ``sample_rate / N`` (Hz): the unit of ``alpha``."""
        return self.sample_rate / self.n_core

    def describe(self) -> str:
        return (f"N = {self.n_core}, {self.sample_rate / 1e6:g} MHz, CPP {self.n_cp}, "
                f"c1 = {self.c1 * 2 * self.n_core:g}/(2N)")

    def grid(self, x):
        return np.asarray(x).reshape(np.shape(x)[:-1] + (1, self.n_core))

    def transform(self, x):
        x = np.asarray(x, complex)
        return np.conj(self._l1) * np.fft.ifft(np.conj(self._l2) * x, axis=-1, norm="ortho")

    def inverse(self, z):
        z = np.asarray(z, complex)
        return self._l2 * np.fft.fft(self._l1 * z, axis=-1, norm="ortho")

    def _prefix_factor(self, src):
        N = self.n_core
        n = np.asarray(src, float) - N                              # prefix index -L .. -1
        # exp(-2j pi c1 (N^2 + 2 N n)) with the integer parts of c1 N^2 and 2 c1 N n removed
        a = math.fmod(self.c1 * N * N, 1.0)
        b = np.fmod(2 * self.c1 * N * n, 1.0)
        return np.exp(-2j * np.pi * (a + b))


def waveform(kind: str, n_sub: int = 16, n_sym: int = 16, scs: float = 15e3, n_cp: int | None = None,
             **kw) -> Waveform:
    """A waveform by name (``KINDS``) on an ``n_sub`` x ``n_sym`` frame of ``scs`` Hz.

    ``"zt-dfts-ofdm"`` takes ``tail`` (default ``n_cp`` or NR's CP length) and ``head`` (default 0)
    zeros and no prefix; ``"afdm"`` takes ``alpha_max``, ``xi``, ``c1``, ``c2``.
    """
    k = kind.lower().replace("_", "-")
    if k == "ofdm":
        return OFDM(n_sub, n_sym, scs, n_cp)
    if k == "dfts-ofdm":
        return DFTsOFDM(n_sub, n_sym, scs, n_cp, **kw)
    if k == "zt-dfts-ofdm":
        tail = kw.pop("tail", _cp_default(n_sub) if n_cp is None else n_cp)
        return DFTsOFDM(n_sub, n_sym, scs, 0, tail=tail, head=kw.pop("head", 0), **kw)
    if k == "otfs":
        return OTFS(n_sub, n_sym, scs, n_cp, rcp=True)
    if k == "cp-otfs":
        return OTFS(n_sub, n_sym, scs, n_cp, rcp=False)
    if k == "afdm":
        return AFDM(n_sub, n_sym, scs, n_cp, **kw)
    if k == "ocdm":
        return AFDM.ocdm(n_sub, n_sym, scs, n_cp)
    raise ValueError(f"unknown waveform {kind!r}; choose from {KINDS}")


# ------------------------------------------------------------------------------------ channels
def _hann_sinc(x, guard: int):
    """The band-limited (sinc) tap weight at offset ``x`` samples, Hann-tapered over ``guard``
    samples as :func:`~propagon.link.time_taps` does (a plain delta for ``guard = 0``)."""
    if guard == 0:
        return (np.abs(x) < 1e-9).astype(float)
    w = np.where(np.abs(x) <= guard, 0.5 * (1 + np.cos(np.pi * x / (guard + 1))), 0.0)
    return np.sinc(x) * w


@dataclass
class DDPaths:
    """A channel of discrete paths in delay and Doppler, ``h(t, tau) = sum_p a_p exp(2j pi nu_p t)
    delta(tau - tau_p)``.

    ``gain`` is ``(P,)`` or ``(n_rx, P)``, ``delay`` in seconds (relative to the receiver's
    timing; not shifted, may be negative), ``doppler`` in Hz. This is the model of the OTFS and
    AFDM papers; a TDL channel's sum of sinusoids is the same thing with one path per sinusoid.
    """

    gain: np.ndarray
    delay: np.ndarray
    doppler: np.ndarray

    def __post_init__(self):
        self.gain = np.atleast_2d(np.asarray(self.gain, complex))
        self.delay = np.asarray(self.delay, float).ravel()
        self.doppler = np.asarray(self.doppler, float).ravel()
        if not self.gain.shape[1] == self.delay.size == self.doppler.size:
            raise ValueError("gain, delay and doppler need one entry per path")

    @property
    def n_rx(self) -> int:
        return self.gain.shape[0]

    @property
    def n_paths(self) -> int:
        return self.delay.size

    def integer_delays(self, sample_rate: float) -> bool:
        d = self.delay * sample_rate
        return bool(np.all(np.abs(d - np.round(d)) < 1e-9))

    def taps(self, times, sample_rate: float, guard: int = 16):
        """Taps ``(n, n_rx, L)`` at each time in ``times`` and the pre-cursor ``guard``.

        Output sample ``n`` is ``sum_l taps[n, :, l] x[n + guard - l]``; integer delays use no
        guard (exact deltas)."""
        t = np.asarray(times, float).ravel()
        g = 0 if self.integer_delays(sample_rate) else int(guard)
        d = self.delay * sample_rate
        if d.size == 0:
            return np.zeros((t.size, self.n_rx, 1), complex), 0
        pre = g + max(0, int(np.ceil(-d.min() - 1e-9)))                     # negative delays too
        L = max(0, int(np.ceil(d.max() - 1e-9))) + pre + g + 1
        S = _hann_sinc(np.arange(L)[:, None] - pre - d[None, :], g)          # (L, P)
        rot = np.exp(2j * np.pi * t[:, None] * self.doppler[None, :])       # (n, P)
        return np.einsum("np,rp,lp->nrl", rot, self.gain, S), pre

    @classmethod
    def jakes(cls, n_paths: int = 3, max_doppler: float = 0.0, delays=None, powers=None,
              n_rx: int = 1, rng=None) -> DDPaths:
        """Random paths as in the AFDM paper's simulations: fixed ``delays`` (s; default 0), each
        path's Doppler ``max_doppler cos(theta)`` with uniform theta (Jakes), Rayleigh gains with
        ``powers`` (default ``1 / n_paths`` each), independent per receive antenna."""
        rng = np.random.default_rng(rng)
        d = np.zeros(n_paths) if delays is None else np.asarray(delays, float)
        p = np.full(n_paths, 1.0 / n_paths) if powers is None else np.asarray(powers, float)
        g = (rng.standard_normal((n_rx, n_paths)) + 1j * rng.standard_normal((n_rx, n_paths))) * np.sqrt(p / 2)
        nu = max_doppler * np.cos(rng.uniform(-np.pi, np.pi, n_paths))
        return cls(g, d, nu)


def frame_taps(waveform: Waveform, channel, start_time: float = 0.0, guard: int = 16, tx_weights=None,
               n_samples: int | None = None):
    """Per-sample taps ``(n_samples, n_rx, L)`` of ``channel`` over a frame, and the guard.

    ``channel`` is a :class:`DDPaths` or any Propagon channel (``coeff (T, n_rx, n_tx, P)``,
    ``delays``, ``times``), whose taps (:func:`~propagon.link.time_taps`) are interpolated
    linearly to every sample time ``start_time + n / sample_rate``. Several transmit antennas
    are combined with ``tx_weights`` (default: antenna 0 only if there is one).
    """
    from .channel import time_taps

    fs = waveform.sample_rate
    n = waveform.n_samples if n_samples is None else int(n_samples)
    t = start_time + np.arange(n) / fs
    if isinstance(channel, DDPaths):
        return channel.taps(t, fs, guard)
    h, g = time_taps(channel, fs, guard)                                  # (T, R, U, L)
    U = h.shape[2]
    if tx_weights is None:
        if U != 1:
            raise ValueError(f"the channel has {U} transmit antennas: give tx_weights")
        w = np.ones(1)
    else:
        w = np.asarray(tx_weights, complex).ravel()
    h = np.einsum("trul,u->trl", h, w)
    times = np.asarray(channel.times, float).ravel()
    T = h.shape[0]
    if T > 1 and times.size == T:
        pos = np.interp(t, times, np.arange(T))
        i0 = np.floor(pos).astype(int)
        i1 = np.minimum(i0 + 1, T - 1)
        fr = (pos - i0)[:, None, None]
        return (1 - fr) * h[i0] + fr * h[i1], g
    return np.repeat(h[:1], n, axis=0), g


def apply_taps(s, taps, guard: int) -> np.ndarray:
    """Pass frame samples ``s (n,)`` through per-sample taps ``(n, n_rx, L)``: ``(n_rx, n)``."""
    s = np.asarray(s, complex).ravel()
    n, _, L = taps.shape
    sp = np.concatenate([np.zeros(L), s, np.zeros(guard)])
    idx = np.arange(n)[:, None] + guard - np.arange(L)[None, :] + L      # (n, L)
    return np.einsum("nrl,nl->rn", taps, sp[idx])


def core_channel(waveform: Waveform, taps, guard: int, tx_phase=None, rx_phase=None) -> np.ndarray:
    """The time-domain channel between core samples, ``K = S G C``: ``(n_rx, n_core, n_core)``.

    ``tx_phase`` / ``rx_phase`` (radians per frame sample) put oscillator phase noise into it."""
    core_pos, pre_pos, pre_src, pre_fac = waveform.layout()
    ns, nc = waveform.n_samples, waveform.n_core
    n, R, L = taps.shape
    if n < ns:
        raise ValueError(f"need taps for {ns} samples, got {n}")
    col = np.empty(ns, int)
    fac = np.ones(ns, complex)
    col[core_pos] = np.arange(nc)
    col[pre_pos] = pre_src
    fac[pre_pos] = pre_fac
    if tx_phase is not None:
        fac = fac * np.exp(1j * np.asarray(tx_phase, float)[:ns])
    q = core_pos[:, None] + guard - np.arange(L)[None, :]                  # input sample of each tap
    ok = (q >= 0) & (q < ns)
    j = np.broadcast_to(np.arange(nc)[:, None], q.shape)[ok]
    qq = q[ok]
    flat = j * nc + col[qq]
    hv = taps[core_pos][:, :, :]                                          # (nc, R, L)
    rot = None if rx_phase is None else np.exp(1j * np.asarray(rx_phase, float)[core_pos])
    K = np.empty((R, nc, nc), complex)
    for r in range(R):
        v = hv[:, r, :][ok] * fac[qq]
        if rot is not None:
            v = v * rot[j]
        K[r] = (np.bincount(flat, v.real, nc * nc) + 1j * np.bincount(flat, v.imag, nc * nc)).reshape(nc, nc)
    return K


def effective_channel(waveform: Waveform, channel, start_time: float = 0.0, guard: int = 16,
                      tx_weights=None, tx_phase=None, rx_phase=None) -> np.ndarray:
    """``H (n_rx, n, n)`` with ``y = H x + w`` for one frame (``y = demodulate(r)``).

    ``channel`` is a :class:`DDPaths`, any Propagon channel, or taps from :func:`frame_taps` as a
    ``(taps, guard)`` pair. Exact for the sample-spaced, band-limited channel: Doppler spread,
    inter-carrier and inter-symbol interference and prefixes shorter than the delay spread are
    all included.
    """
    if isinstance(channel, tuple):
        taps, g = channel
    else:
        taps, g = frame_taps(waveform, channel, start_time, guard, tx_weights)
    return effective_from_core(waveform, core_channel(waveform, taps, g, tx_phase, rx_phase))


def effective_from_core(waveform: Waveform, K) -> np.ndarray:
    """``V^H K V`` by fast transforms (each column and row once)."""
    T1 = np.swapaxes(waveform.inverse(np.swapaxes(K, -1, -2)), -1, -2)    # V^H K
    return np.conj(waveform.inverse(np.conj(T1)))                         # (V^H K) V


# ----------------------------------------------------------------------------------- detection
class LMMSE:
    """Linear MMSE detection of a frame's symbols ``columns`` (default all) from ``y = H x + w``.

    ``H`` is ``(n_rx, n, n)`` (or ``(n, n)``). The Gram matrix is diagonalised once, so any number
    of noise levels costs ``O(n^2)`` each. :meth:`__call__` returns the unbiased estimates and
    the post-detection SINR of each symbol, ``mu / (1 - mu)`` with ``mu = 1 - n0 [(H^H H + n0
    I)^-1]_kk``, the exact SINR of an LMMSE output for Gaussian data.
    """

    def __init__(self, H, columns=None):
        H = np.asarray(H, complex)
        if H.ndim == 2:
            H = H[None]
        self.columns = np.arange(H.shape[-1]) if columns is None else np.asarray(columns, int)
        Hs = H[..., self.columns]
        self.H = Hs.reshape(-1, self.columns.size)                            # (R n, m)
        lam, Q = np.linalg.eigh(self.H.conj().T @ self.H)
        self.lam = np.maximum(lam, 0.0)
        self.Q = Q
        self._Q2 = np.abs(Q) ** 2

    def __call__(self, y, n0):
        """``y`` ``(..., n_rx, n)``, ``n0`` scalar or ``(...)`` -> (``x (..., m)``, ``sinr (..., m)``)."""
        y = np.asarray(y, complex)
        lead = y.shape[:-2]
        ys = y.reshape(lead + (-1,))
        n0 = np.asarray(n0, float)[..., None] * np.ones(lead + (1,))
        c = (ys @ np.conj(self.H)) @ np.conj(self.Q)                           # Q^H H^H y
        d = 1.0 / (self.lam + n0)                                              # (..., m)
        xh = (d * c) @ self.Q.T
        mu = 1.0 - n0 * (d @ self._Q2.T)
        mu = np.clip(mu, 1e-12, 1 - 1e-15)
        return xh / mu, mu / (1 - mu)


def one_tap(H, y, n0, columns=None):
    """One-tap equalisation per symbol (OFDM's per-subcarrier equaliser), maximum-ratio combined
    over the receive antennas; inter-carrier and inter-symbol interference from the other
    ``columns`` count as noise in the SINR. Returns (``x``, ``sinr``) for ``columns``."""
    H = np.asarray(H, complex)
    if H.ndim == 2:
        H = H[None]
    cols = np.arange(H.shape[-1]) if columns is None else np.asarray(columns, int)
    h = H[:, cols, cols]                                                       # (R, m)
    a = np.sum(np.abs(h) ** 2, axis=0)                                         # (m,)
    comb = np.einsum("rk,rkj->kj", np.conj(h), H[:, cols][:, :, cols])          # (m, m)
    icI = np.sum(np.abs(comb) ** 2, axis=1) - a ** 2
    y = np.asarray(y, complex)
    num = np.einsum("rk,...rk->...k", np.conj(h), y[..., cols])
    a_safe = np.maximum(a, 1e-30)
    n0 = np.asarray(n0, float)[..., None]
    sinr = a ** 2 / np.maximum(np.maximum(icI, 0.0) + n0 * a, 1e-30)
    return num / a_safe, sinr


def fde(waveform: DFTsOFDM, K, r_core, n0):
    """DFT-s-OFDM receiver: per-subcarrier MMSE equalisation (maximum-ratio over the antennas),
    then the inverse DFT. Returns (``x``, ``sinr``) of all data symbols; the SINR counts residual
    inter-symbol, inter-carrier and despreading interference exactly (from ``K``)."""
    wf = waveform
    K = np.asarray(K, complex)
    if K.ndim == 2:
        K = K[None]
    R = K.shape[0]
    nb, nd = wf.n_sym, wf._data.size
    view = OFDM(wf.n_sub, wf.n_sym, wf.scs, wf.n_cp)
    Htf = effective_from_core(view, K)                                         # (R, n_core, n_core)
    hd = np.einsum("rkk->rk", Htf).reshape(R, nb, wf.n_sub)[..., wf._sc]       # (R, nb, na)
    V = wf.transform(np.eye(wf.n))                                            # rows: V e_i
    Hsc = wf.subcarriers(np.einsum("rij,kj->rki", K, V))                       # (R, n, nb, na)
    n0 = np.asarray(n0, float)
    a = np.sum(np.abs(hd) ** 2, axis=0)                                        # (nb, na)
    g = np.conj(hd) / (a + n0[..., None, None])[..., None, :, :]               # (..., R, nb, na)
    z = np.sum(g * wf.subcarriers(np.asarray(r_core, complex)), axis=-3)       # (..., nb, na)
    xh = np.fft.ifft(z, axis=-1, norm="ortho")[..., wf._data].reshape(z.shape[:-2] + (wf.n,))
    GH = np.einsum("...rbk,ribk->...ibk", g, Hsc)                              # (..., in, nb, na)
    E = np.fft.ifft(GH, axis=-1, norm="ortho")[..., wf._data]
    E = np.swapaxes(E.reshape(E.shape[:-3] + (wf.n, wf.n)), -1, -2)            # (..., out, in)
    mu = np.einsum("...ii->...i", E)
    tot = np.sum(np.abs(E) ** 2, axis=-1)
    noise = np.repeat(n0[..., None] * np.mean(np.sum(np.abs(g) ** 2, axis=-3), axis=-1), nd, axis=-1)
    p = np.abs(mu) ** 2
    return xh / mu, p / np.maximum(tot - p + noise, 1e-30)


# ------------------------------------------------------------------------ pilots and estimation
@dataclass
class PilotLayout:
    """Where the pilots, guards and data of a frame are, and what the estimator reads.

    ``pilot`` is the frame's pilot part (``(n,)``, zeros at data and guard symbols), ``data`` the
    data symbol indices, ``obs`` the received symbols the channel estimator reads.
    """

    pilot: np.ndarray
    data: np.ndarray
    obs: np.ndarray
    kind: str = ""

    @property
    def n(self) -> int:
        return self.pilot.size

    @property
    def overhead(self) -> float:
        """Fraction of the frame's symbols that carry no data (pilots and guards)."""
        return 1.0 - self.data.size / self.n


def no_pilots(waveform: Waveform) -> PilotLayout:
    """All symbols carry data (perfect channel knowledge)."""
    return PilotLayout(np.zeros(waveform.n, complex), np.arange(waveform.n), np.arange(0), "none")


def _pilot_period(wf: Waveform, max_doppler: float, cap: int) -> int:
    """Largest pilot period (symbols) that samples Dopplers up to 1.25 max_doppler, at most cap."""
    if max_doppler <= 0:
        return cap
    t_sym = (wf.n_sub + wf.n_cp) / wf.sample_rate
    return int(max(1, min(cap, np.floor(1.0 / (2.5 * max_doppler * t_sym)))))


def pilot_layout(waveform: Waveform, max_delay: int, max_doppler: float = 0.0, boost_db: float | None = None,
                 extra_delay: int = 1, pilot_spacing=(4, None), pilot_blocks: int | None = None) -> PilotLayout:
    """The pilot arrangement of each waveform for channels up to ``max_delay`` samples and
    ``max_doppler`` Hz, with pilots ``boost_db`` above the data symbols' power. The default
    (``None``) keeps the frame's energy: the pilots take the energy of the guard symbols too
    (OTFS and AFDM: one pilot as strong as its whole guard region, about +17 dB).

    * OTFS (Raviteja, Phan, Hong 2019, the fractional-Doppler variant): one pilot in the middle
      of the delay-Doppler grid; the estimator reads delay bins ``-extra_delay`` to ``max_delay +
      extra_delay`` from it over the whole Doppler axis, and the guard keeps data that far away.
    * AFDM / OCDM (Bemani et al., Sec. VI): the pilot at chirp 0 with ``Q`` zero guards each side;
      ``Q`` from ``c1``, ``alpha_max + xi`` (the waveform's) and ``max_delay + extra_delay``.
      OCDM (``2 N c1 = 1``) maps every path with the same delay minus Doppler (samples, chirp
      spacings) onto the same pilot chirp, so with Doppler its paths cannot be told apart.
    * OFDM: scattered pilots every ``pilot_spacing = (subcarriers, symbols)``, staggered.
    * DFT-s-OFDM and zero-tail: ``pilot_blocks`` whole DFT-s symbols of a known QPSK sequence,
      evenly spaced, like NR's DM-RS.

    The pilots of OFDM and DFT-s-OFDM repeat in time (by default) often enough to sample a
    Doppler of ``1.25 max_doppler`` (at most every 4 symbols for OFDM; for DFT-s-OFDM at least one
    block and at most half of them, so that data remains): the cost of pilots that are not in the
    delay-Doppler domain.

    ``extra_delay`` widens the delay windows for the sinc tails of fractional delays.
    """
    lay = _pilot_layout(waveform, max_delay, max_doppler, extra_delay, pilot_spacing, pilot_blocks)
    n_p = np.count_nonzero(lay.pilot)
    if boost_db is None:
        a = np.sqrt((lay.n - lay.data.size) / max(n_p, 1))
    else:
        a = 10 ** (boost_db / 20)
    return PilotLayout(lay.pilot * a, lay.data, lay.obs, lay.kind)


def _pilot_layout(waveform: Waveform, max_delay: int, max_doppler: float, extra_delay: int, pilot_spacing,
                  pilot_blocks) -> PilotLayout:
    wf = waveform
    a = 1.0
    lmax = int(max_delay) + int(extra_delay)
    pilot = np.zeros(wf.n, complex)
    k = wf.kind
    if k in ("otfs", "cp-otfs"):
        N, M = wf.n_sym, wf.n_sub
        m_p, k_p = M // 2, N // 2
        e = int(extra_delay)
        m = np.arange(M)
        guard_m = np.abs(m - m_p) <= lmax + e          # data stays clear of the read window
        obs_m = (m - m_p >= -e) & (m - m_p <= lmax)
        if 2 * (lmax + e) + 1 > M:
            raise ValueError("the delay guard does not fit in the delay axis")
        G = np.zeros((N, M), bool)
        G[:, guard_m] = True
        O = np.zeros((N, M), bool)
        O[:, obs_m] = True
        pilot.reshape(N, M)[k_p, m_p] = a
        return PilotLayout(pilot, np.flatnonzero(~G.ravel()), np.flatnonzero(O.ravel()), "dd-embedded")
    if k in ("afdm", "ocdm"):
        N = wf.n_core
        A = getattr(wf, "alpha_max", 0) + getattr(wf, "xi", 0)
        if k == "ocdm":
            A = int(np.ceil(max_doppler / wf.chirp_spacing)) + 1
        step = 2 * N * wf.c1
        lo = -A - int(np.ceil(step * lmax - 1e-9))                   # delays -extra .. lmax
        hi = A + int(np.ceil(step * extra_delay - 1e-9))
        obs = np.arange(lo, hi + 1) % N
        Q = max(hi - lo, 1)
        if 2 * Q + 1 >= N:
            raise ValueError("the pilot guards do not fit in the frame")
        idx = np.arange(N)
        data = idx[(idx > Q) & (idx < N - Q)]
        pilot[0] = a
        return PilotLayout(pilot, data, np.unique(obs), "daft-embedded")
    if k == "ofdm":
        df, dt = pilot_spacing
        if dt is None:
            dt = _pilot_period(wf, max_doppler, 4)
        P = np.zeros((wf.n_sym, wf.n_sub), bool)
        for i, b in enumerate(range(0, wf.n_sym, dt)):
            P[b, ((df // 2) * (i % 2))::df] = True
        pilot.reshape(wf.n_sym, wf.n_sub)[P] = a
        return PilotLayout(pilot, np.flatnonzero(~P.ravel()), np.flatnonzero(P.ravel()), "scattered")
    if k in ("dfts-ofdm", "zt-dfts-ofdm"):
        nb = wf.n_sym
        if pilot_blocks is None:
            nbp = min(max(1, -(-nb // _pilot_period(wf, max_doppler, max(1, nb // 2)))), max(1, nb // 2))
        else:
            nbp = int(pilot_blocks)
        blocks = np.unique(np.round((np.arange(nbp) + 0.5) * nb / nbp - 0.5).astype(int))
        nd = wf.n // nb
        from .sequences import qpsk_sequence
        seq = qpsk_sequence(1 + nd, nd) if nd > 0 else np.zeros(0)
        Pm = np.zeros((nb, nd), bool)
        Pm[blocks] = True
        pv = pilot.reshape(nb, nd)
        pv[blocks] = a * seq[None, :]
        return PilotLayout(pilot, np.flatnonzero(~Pm.ravel()), np.flatnonzero(Pm.ravel()), "pilot-blocks")
    raise ValueError(f"no pilot layout for {wf.name}")


class PathDictionary:
    """Candidate delay-Doppler paths and their responses to a frame's pilots at ``layout.obs``.

    Delays run from ``min_delay`` to ``max_delay + 1`` samples in ``delay_step`` (default 1/8),
    Dopplers over ``+- 1.25 max_doppler`` in ``doppler_step`` (default ``1 / (16 T)`` with ``T``
    the frame duration). Each response goes through the waveform itself (sinc taps as in
    :func:`effective_channel`), so any waveform and pilot pattern works. It depends only on the
    pilots: build it once and reuse it for every frame.
    """

    def __init__(self, waveform: Waveform, layout: PilotLayout, max_delay: float, max_doppler: float = 0.0,
                 delay_step: float = 0.125, doppler_step: float | None = None, min_delay: float = -1.0,
                 start_time: float = 0.0):
        wf = waveform
        fs = wf.sample_rate
        self.waveform, self.layout, self.start_time = wf, layout, float(start_time)
        d = np.arange(min_delay, max_delay + 1 + 1e-9, delay_step)
        step = 1.0 / (16 * wf.duration) if doppler_step is None else float(doppler_step)
        vmax = 1.25 * max_doppler
        nv = int(np.floor(vmax / step + 1e-9)) if vmax > 0 else 0
        nu = np.arange(-nv, nv + 1) * step
        sp = wf.modulate(layout.pilot)
        t = start_time + np.arange(wf.n_samples) / fs
        rot = np.exp(2j * np.pi * nu[:, None] * t[None, :])                  # (n_nu, n_samples)
        atoms = []
        for dd in d:
            taps, g = DDPaths([1.0], [dd / fs], [0.0]).taps(t[:1], fs)
            u = apply_taps(sp, np.broadcast_to(taps, (wf.n_samples,) + taps.shape[1:]), g)[0]
            atoms.append(wf.demodulate(u[None, :] * rot)[:, layout.obs])
        A = np.concatenate(atoms, axis=0)                                     # (n_atoms, n_obs)
        gd, gv = np.repeat(d, nu.size), np.tile(nu, d.size)
        nrm = np.sum(np.abs(A) ** 2, axis=1)
        ok = nrm > 1e-12 * max(float(nrm.max()) if nrm.size else 0.0, 1e-300)
        self.atoms, self.delays, self.dopplers, self.norms = A[ok], gd[ok] / fs, gv[ok], nrm[ok]

    @property
    def size(self) -> int:
        return self.norms.size


def estimate_paths(waveform: Waveform, y, layout: PilotLayout, n0: float, max_delay: float = 0.0,
                   max_doppler: float = 0.0, dictionary: PathDictionary | None = None,
                   max_paths: int | None = None, threshold: float | None = None) -> DDPaths:
    """Delay-Doppler paths from the pilots by orthogonal matching pursuit.

    ``y`` is the received frame ``(n_rx, n)`` (or ``(n,)``); the candidates come from
    ``dictionary`` (default: a :class:`PathDictionary` for ``max_delay`` samples and
    ``max_doppler`` Hz). Paths are added while one explains more than ``threshold`` (default
    ``n0 n_rx (2 ln(candidates) + 4)``) of the observation's energy, up to ``max_paths``
    (default a third of the observed symbols), and all gains are refitted jointly (least
    squares, each antenna) after every step. The receive antennas share delays and Dopplers.
    Like the AFDM paper's estimator (Sec. VI), but greedy on a fine grid.
    """
    D = PathDictionary(waveform, layout, max_delay, max_doppler) if dictionary is None else dictionary
    y = np.atleast_2d(np.asarray(y, complex))
    R = y.shape[0]
    yo = y[:, layout.obs]                                                     # (R, n_obs)
    A = D.atoms
    thr = n0 * R * (2 * np.log(max(D.size, 2)) + 4) if threshold is None else float(threshold)
    cap = max(1, layout.obs.size // 3) if max_paths is None else int(max_paths)
    Ac = np.conj(A)

    def fit(idx):
        g = np.linalg.lstsq(A[idx].T, yo.T, rcond=None)[0].T                  # (R, P)
        return g, yo - g @ A[idx]

    def refine(idx, g, res, sweeps):
        # cyclic refinement: move each path to the candidate that best explains the observation
        # without the other paths (greedy picks on a fine, coherent grid are biased)
        for _ in range(sweeps):
            moved = False
            for p_ in range(len(idx)):
                r_p = res + np.outer(g[:, p_], A[idx[p_]])
                sc = np.sum(np.abs(Ac @ r_p.T) ** 2, axis=1) / D.norms
                sc[[q for k, q in enumerate(idx) if k != p_]] = -1
                b = int(np.argmax(sc))
                if b != idx[p_]:
                    idx[p_] = b
                    moved = True
                    g, res = fit(idx)
            if not moved:
                break
        return idx, g, res

    sel: list[int] = []
    res = yo.copy()
    gains = np.zeros((R, 0), complex)
    for _ in range(cap):
        score = np.sum(np.abs(Ac @ res.T) ** 2, axis=1) / D.norms             # (n_atoms,)
        score[sel] = -1
        i = int(np.argmax(score))
        if score[i] < thr:
            break
        sel.append(i)
        gains, res = fit(sel)
        sel, gains, res = refine(sel, gains, res, 1)
    if sel:
        sel, gains, res = refine(sel, gains, res, 3)
    return DDPaths(gains, D.delays[sel], D.dopplers[sel])


# ------------------------------------------------------------------------------------- PAPR
def oversample(s, factor: int = 4) -> np.ndarray:
    """Band-limited interpolation of frame samples by ``factor`` (zero padding in frequency)."""
    s = np.asarray(s, complex)
    n = s.shape[-1]
    if factor <= 1:
        return s
    S = np.fft.fft(s, axis=-1)
    h = (n + 1) // 2
    out = np.zeros(s.shape[:-1] + (n * factor,), complex)
    out[..., :h] = S[..., :h]
    out[..., n * factor - (n - h):] = S[..., h:]
    if n % 2 == 0:                                                            # split the Nyquist bin
        out[..., h] = S[..., h] / 2
        out[..., n * factor - (n - h)] = S[..., h] / 2
    return np.fft.ifft(out, axis=-1) * factor


def papr(waveform: Waveform, x, oversampling: int = 4) -> np.ndarray:
    """Peak-to-average power ratio (dB) of each frame of symbols ``x (..., n)``, with
    ``oversampling`` times the critical rate so that the peaks between samples count."""
    s = oversample(waveform.modulate(x), oversampling)
    p = np.abs(s) ** 2
    return 10 * np.log10(p.max(axis=-1) / p.mean(axis=-1))


def papr_ccdf(waveform: Waveform, scheme: str = "qpsk", n_frames: int = 500, oversampling: int = 4,
              levels_db=None, layout: PilotLayout | None = None, rng=None):
    """CCDF of the frame PAPR with random ``scheme`` data (and the pilots of ``layout``):
    ``(levels_db, P(PAPR > level))``."""
    from .modulation import bits_per_symbol, modulate

    rng = np.random.default_rng(rng)
    lay = no_pilots(waveform) if layout is None else layout
    q = bits_per_symbol(scheme)
    x = np.tile(lay.pilot, (n_frames, 1))
    bits = rng.integers(0, 2, (n_frames, lay.data.size * q), dtype=np.int8)
    x[:, lay.data] = modulate(bits.ravel(), scheme).reshape(n_frames, lay.data.size)
    v = papr(waveform, x, oversampling)
    lv = np.arange(0, 14.01, 0.25) if levels_db is None else np.asarray(levels_db, float)
    return lv, np.mean(v[None, :] > lv[:, None], axis=1)


# ------------------------------------------------------------------------------- coded link
DETECTORS = ("auto", "lmmse", "one-tap", "fde")


@dataclass
class WaveformResult:
    """Coded performance of one waveform (see :func:`run_waveforms`)."""

    name: str
    waveform: Waveform
    detector: str
    estimation: str
    snr_db: np.ndarray
    bler: np.ndarray
    ber: np.ndarray                     # coded-bit error rate before decoding
    sinr_db: np.ndarray                 # mean post-detection SINR of the data symbols
    throughput: np.ndarray              # decoded bits per second per hertz
    nmse_db: np.ndarray                 # channel estimation NMSE of H (perfect: -inf)
    tbs: int
    n_data: int
    pilot_overhead: float               # pilots and guards, fraction of the frame's symbols
    frames: np.ndarray                  # frames simulated per SNR
    qm: int = 2
    code_rate: float = 0.5
    layout: PilotLayout | None = field(default=None, repr=False)

    @property
    def overhead(self) -> float:
        """Share of the frame's time-frequency resources (samples) not carrying data symbols."""
        return 1.0 - self.n_data / self.waveform.n_samples

    @property
    def peak_throughput(self) -> float:
        """Bits per second per hertz with no errors: ``tbs / n_samples``."""
        return self.tbs / self.waveform.n_samples


def _channel_source(channel):
    """A function ``(times, rng) -> channel`` from a callable, DDPaths or Propagon channel."""
    if callable(channel) and not isinstance(channel, DDPaths) and not hasattr(channel, "coeff"):
        return channel
    return lambda times, rng: channel


def tdl_channel(model: str = "C", delay_spread: float = 300e-9, fc: float = 4e9, speed: float = 500 / 3.6,
                n_rx: int = 1, max_doppler: float | None = None):
    """A source of TDL channels (TR 38.901 7.7.2, Jakes sum of sinusoids) for :func:`run_waveforms`:
    ``speed`` m/s at ``fc`` Hz (or ``max_doppler`` Hz), one independent drop per call."""
    from ..cdl import TDL

    tdl = TDL.from_3gpp(model, delay_spread)

    def make(times, rng):
        return tdl.channel(fc=fc, speed=speed, times=times, n_rx=n_rx, max_doppler=max_doppler, rng=rng)
    make.max_doppler = speed * fc / 299792458.0 if max_doppler is None else max_doppler
    make.max_delay = float(np.max(tdl.delays_s))
    return make


def jakes_channel(n_paths: int = 3, max_doppler: float = 0.0, delays=None, powers=None, n_rx: int = 1):
    """A source of :meth:`DDPaths.jakes` channels (the AFDM paper's model) for :func:`run_waveforms`."""
    def make(times, rng):
        return DDPaths.jakes(n_paths, max_doppler, delays, powers, n_rx, rng)
    make.max_doppler = max_doppler
    make.max_delay = 0.0 if delays is None else float(np.max(delays))
    return make


def _auto_detector(wf: Waveform) -> str:
    if wf.kind == "ofdm":
        return "one-tap"
    if wf.kind in ("dfts-ofdm", "zt-dfts-ofdm"):
        return "fde"
    return "lmmse"


def _calibrated_noise(xs, sinr, scheme: str) -> np.ndarray:
    """Noise variance of each detected symbol for the demapper: ``1 / SINR``, raised by the
    error the receiver's model misses (impairments it does not know, channel estimation error).

    The miss is measured decision-directed on the frame: the mean squared distance of the
    detected symbols to the nearest constellation point, minus the same statistic for the
    model's own Gaussian errors (drawn once with a fixed seed, so it is unbiased)."""
    from .modulation import constellation

    nv = 1.0 / np.maximum(sinr, 1e-12)
    pts = np.asarray(constellation(scheme)[0]).ravel()
    d = np.min(np.abs(xs[..., None] - pts) ** 2, axis=-1)                     # (S, m)
    g = np.random.default_rng(12345)
    p0 = pts[g.integers(0, pts.size, nv.shape[-1])]
    w = (g.standard_normal(nv.shape) + 1j * g.standard_normal(nv.shape)) * np.sqrt(nv / 2)
    ref = np.min(np.abs((p0 + w)[..., None] - pts) ** 2, axis=-1)
    excess = np.maximum(np.mean(d, axis=-1) - np.mean(ref, axis=-1), 0.0)
    return nv + excess[..., None]


def run_waveforms(waveforms, channel, snr_db, mcs=None, scheme: str = "qpsk", code_rate=0.5,
                  table: str = "qam64", n_frames: int = 20, detector="auto", estimation: str = "perfect",
                  max_delay: float | None = None, max_doppler: float | None = None,
                  pilot_boost_db: float | None = None, impairments=None, coded: bool = True,
                  target_errors: int | None = None, max_iter: int = 20, rng=None) -> dict:
    """Coded block error rate and throughput of several waveforms on the same channel drops.

    ``waveforms`` is a list (or dict name -> waveform) of :class:`Waveform` with one sample rate.
    ``channel`` is a source ``(times, rng) -> channel`` (:func:`tdl_channel`,
    :func:`jakes_channel`, any function returning a Propagon channel or :class:`DDPaths`), or one
    fixed channel. Every frame draws a new channel, the same for all waveforms; every SNR reuses
    the frame's noise (scaled), so curves are smooth and waveforms are compared on equal terms.

    The transport block (TS 38.214 TBS for the frame's data symbols and ``mcs`` = index of
    ``table`` or ``(Qm, R)``, else ``scheme`` at ``code_rate``) is LDPC coded and rate matched
    (:func:`~propagon.link.sch_encode`), mapped to the data symbols, sent, detected
    (``detector``: "auto" = one-tap for OFDM, MMSE-FDE for DFT-s-OFDM, LMMSE otherwise; or one
    name for all, or a dict per waveform name) and decoded with max-log LLRs from each symbol's
    post-detection SINR, raised by the errors the receiver's model misses (measured
    decision-directed on the frame). ``coded=False`` sends uncoded bits instead (BER only;
    ``bler`` is then the frame error rate).

    ``estimation``: "perfect" (the receiver knows ``H``; no pilots) or "pilots": the pilots of
    :func:`pilot_layout` for ``max_delay`` samples / ``max_doppler`` Hz (default from the channel
    source), boosted by ``pilot_boost_db`` (default: the frame's energy is kept), and
    :func:`estimate_paths`. Throughput counts the pilots, guards and prefixes. ``impairments``
    (:class:`~propagon.link.Impairments`) act on the time signal and are not known to the
    receiver; with pilots the estimate absorbs part of them (a carrier offset or the phase
    noise's slow drift looks like Doppler).

    Returns ``{name: WaveformResult}``.
    """
    from fractions import Fraction

    from .modulation import bits_per_symbol, demodulate, modulate
    from .sch import mcs as mcs_lookup
    from .sch import sch_decode, sch_encode, transport_block_size

    rng = np.random.default_rng(rng)
    if isinstance(waveforms, dict):
        names, wfs = list(waveforms), list(waveforms.values())
    else:
        wfs = list(waveforms)
        names, seen = [], {}
        for w in wfs:
            seen[w.name] = seen.get(w.name, 0) + 1
            names.append(w.name if seen[w.name] == 1 else f"{w.name} ({seen[w.name]})")
    rates = {w.sample_rate for w in wfs}
    if len(rates) != 1:
        raise ValueError("all waveforms need the same sample rate")
    fs = rates.pop()
    if estimation not in ("perfect", "pilots"):
        raise ValueError("estimation must be 'perfect' or 'pilots'")
    snr = np.atleast_1d(np.asarray(snr_db, float))
    n0s = 10 ** (-snr / 10)
    if mcs is not None:
        qm, R = mcs_lookup(mcs, table) if np.isscalar(mcs) else (int(mcs[0]), Fraction(mcs[1]))
        scheme = {1: "bpsk", 2: "qpsk", 4: "16qam", 6: "64qam", 8: "256qam", 10: "1024qam"}[qm]
    else:
        qm, R = bits_per_symbol(scheme), Fraction(code_rate).limit_denominator(1024)
    src = _channel_source(channel)
    if max_delay is None:
        max_delay = int(np.ceil(getattr(channel, "max_delay", 0.0) * fs))
    if max_doppler is None:
        max_doppler = float(getattr(channel, "max_doppler", 0.0))
    times = np.arange(max(w.n_samples for w in wfs)) / fs
    dets, lays, tbs = [], [], []
    for name, w in zip(names, wfs):
        d = detector.get(name, "auto") if isinstance(detector, dict) else detector
        d = _auto_detector(w) if d == "auto" else d
        if d not in DETECTORS[1:]:
            raise ValueError(f"unknown detector {d!r}")
        if d == "fde" and not isinstance(w, DFTsOFDM):
            raise ValueError("the FDE detector is for DFT-s-OFDM")
        dets.append(d)
        lay = no_pilots(w) if estimation == "perfect" else pilot_layout(w, max_delay, max_doppler, pilot_boost_db)
        lays.append(lay)
        A = transport_block_size(qm, R, n_re=lay.data.size) if coded else lay.data.size * qm
        if coded and A < 24:
            raise ValueError(f"{name}: only {lay.data.size} data symbols, too few for a transport block")
        tbs.append(A)
    S, nW = snr.size, len(wfs)
    dicts = [None if estimation == "perfect" else PathDictionary(w, lay, max_delay, max_doppler)
             for w, lay in zip(wfs, lays)]
    fails = np.zeros((nW, S))
    bit_err = np.zeros((nW, S))
    sinr_acc = np.zeros((nW, S))
    nmse_acc = np.zeros((nW, S))
    done = np.zeros((nW, S), int)
    for _ in range(int(n_frames)):
        active = done < n_frames if target_errors is None else (fails < target_errors) & (done < n_frames)
        if not np.any(active):
            break
        seed = int(rng.integers(1 << 62))
        ch = src(times, np.random.default_rng([seed, 0]))
        for i, (w, d, lay, A) in enumerate(zip(wfs, dets, lays, tbs)):
            run = active[i]
            if not np.any(run):
                continue
            g_ = np.random.default_rng([seed, 1 + i])
            taps, g = frame_taps(w, ch, n_samples=w.n_samples)
            K = core_channel(w, taps, g)
            H = effective_from_core(w, K)
            nR = H.shape[0]
            m = lay.data.size
            if coded:
                tb = g_.integers(0, 2, A, dtype=np.int8)
                cw = sch_encode(tb, R, m * qm, qm)
            else:
                cw = g_.integers(0, 2, m * qm, dtype=np.int8)
            x = lay.pilot.copy()
            x[lay.data] = modulate(cw, scheme)
            s_ = w.modulate(x)
            if impairments is not None:
                s_ = impairments.transmit(s_, fs, rng=np.random.default_rng([seed, 98, i]))
            rc = apply_taps(s_, taps, g)                                       # (R, n_samples)
            z = (g_.standard_normal((S,) + rc.shape) + 1j * g_.standard_normal((S,) + rc.shape)) / np.sqrt(2)
            rr = rc[None] + np.sqrt(n0s)[:, None, None] * z
            if impairments is not None:
                # one call for all SNRs: with one LO per side, every SNR sees the same phase noise
                rr = impairments.receive(rr.reshape(S * nR, -1), fs,
                                         rng=np.random.default_rng([seed, 99, i])).reshape(rr.shape)
            core = w.layout()[0]
            y = w.demodulate(rr)                                               # (S, R, n)
            if estimation == "perfect":
                xs, sinr = _detect(w, d, H, K, y, rr[..., core], n0s, lay.data)
            else:
                xs = np.zeros((S, m), complex)
                sinr = np.ones((S, m))
                zp = w.transform(lay.pilot)
                for k in np.flatnonzero(run):
                    est = estimate_paths(w, y[k], lay, n0s[k], dictionary=dicts[i])
                    if est.n_paths == 0:
                        est = DDPaths(np.zeros((nR, 1)), [0.0], [0.0])
                    tp, gp = est.taps(times[:w.n_samples], fs)
                    if tp.shape[1] != nR:
                        tp = np.repeat(tp, nR, axis=1)
                    Kh = core_channel(w, tp, gp)
                    Hh = effective_from_core(w, Kh)
                    nmse_acc[i, k] += np.sum(np.abs(Hh - H) ** 2) / np.sum(np.abs(H) ** 2)
                    yk = y[k] - np.einsum("rij,j->ri", Hh, lay.pilot)
                    rk = rr[k][..., core] - np.einsum("rij,j->ri", Kh, zp)
                    xk, sk = _detect(w, d, Hh, Kh, yk[None], rk[None], n0s[k:k + 1], lay.data)
                    xs[k], sinr[k] = xk[0], sk[0]
            nv = _calibrated_noise(xs, sinr, scheme)
            llr = demodulate(xs.ravel(), scheme, nv.ravel(), "maxlog").reshape(S, m * qm)
            ok = np.zeros(S, bool)
            if coded:
                ok[run] = sch_decode(llr[run], A, R, qm, max_iter=max_iter).tb_ok
            else:
                ok[run] = np.all((llr[run] < 0) == (cw[None] == 1), axis=1)
            fails[i, run] += ~ok[run]
            bit_err[i, run] += np.mean((llr[run] < 0) != (cw[None] == 1), axis=1)
            sinr_acc[i, run] += np.mean(sinr[run], axis=1)
            done[i, run] += 1
    out = {}
    for i, (name, w) in enumerate(zip(names, wfs)):
        n_ = np.maximum(done[i], 1)
        bl = fails[i] / n_
        out[name] = WaveformResult(
            name=name, waveform=w, detector=dets[i], estimation=estimation, snr_db=snr, bler=bl,
            ber=bit_err[i] / n_, sinr_db=10 * np.log10(np.maximum(sinr_acc[i] / n_, 1e-30)),
            throughput=tbs[i] * (1 - bl) / w.n_samples,
            nmse_db=(10 * np.log10(np.maximum(nmse_acc[i] / n_, 1e-30)) if estimation != "perfect"
                     else np.full(S, -np.inf)),
            tbs=tbs[i], n_data=lays[i].data.size, pilot_overhead=lays[i].overhead, frames=done[i].copy(),
            qm=qm, code_rate=float(R) if coded else 1.0, layout=lays[i])
    return out


def _detect(w: Waveform, detector: str, H, K, y, r_core, n0, data):
    """Detect the data symbols of ``y (S, n_rx, n)`` (time samples ``r_core`` for the FDE)."""
    if detector == "lmmse":
        return LMMSE(H, data)(y, n0)
    if detector == "one-tap":
        return one_tap(H, y, n0, data)
    xa, sa = fde(w, K, r_core, n0)
    return xa[..., data], sa[..., data]
