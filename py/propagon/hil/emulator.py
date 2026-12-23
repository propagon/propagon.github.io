"""A channel emulator for streams of IQ samples.

:class:`ChannelEmulator` takes samples block by block, for as long as they
come, and gives back what a receiver would get after a time-varying MIMO
channel, noise and a frequency offset. It keeps its state between the blocks:
a stream cut into any blocks gives the same result as in one piece.

The channel comes from a *source*, an object with ``delays`` (s, one per path)
or ``delays_at(t)``, ``n_rx``, ``n_tx`` and ``at(t)``, which returns the path
coefficients ``(n_rx, n_tx, n_paths)`` at time ``t``:

* :class:`FadingSource`: a TDL profile whose fading never repeats;
* :class:`PlaybackSource`: any :class:`propagon.Channel` with snapshots, from
  the statistical models, the ray tracer or a file;
* :class:`StaticSource`: fixed paths.

Between two updates every tap changes linearly, as in
:func:`propagon.link.channel.apply_channel_time`.
"""
from __future__ import annotations

import ctypes
import math
import threading
import time

import numpy as np

try:                                       # three times faster than numpy.fft in single precision
    from scipy import fft as _fft
except ImportError:                        # pragma: no cover - scipy is optional
    _fft = np.fft


def _good_size(n):
    """A fast length for a Fourier transform, the same for similar ``n``."""
    n = -(-n // 512) * 512 if n > 2048 else -(-n // 64) * 64
    return n if _fft is np.fft else _fft.next_fast_len(n)


def _transform(f, x, workers):
    if _fft is np.fft:                     # pragma: no cover
        return f(x, axis=-1).astype(np.complex64)
    return f(x, axis=-1, workers=workers, overwrite_x=True)


from . import native


class _Job(ctypes.Structure):
    """``propagon_job`` of csrc/emulate.c."""
    _fields_ = ([(k, ctypes.c_void_p) for k in ("xr", "xi", "h", "d", "out")]
                + [(k, ctypes.c_double) for k in ("place", "step")]
                + [(k, ctypes.c_long) for k in ("stride", "n")]
                + [(k, ctypes.c_int) for k in ("n_tx", "taps", "exact", "offset")])


__all__ = ["ChannelEmulator", "FadingSource", "PlaybackSource", "StaticSource", "as_source"]


class StaticSource:
    """Paths that do not change: ``gains`` ``(n_rx, n_tx, n_paths)`` (or
    ``(n_paths,)`` for one antenna on each side) and ``delays`` (s)."""
    max_doppler = 0.0

    def __init__(self, gains=1.0, delays=0.0):
        g = np.asarray(gains, complex)
        if g.ndim < 3:
            g = g.reshape(1, 1, -1)
        self.gains, self.delays = g, np.atleast_1d(np.asarray(delays, float))
        self.n_rx, self.n_tx, n = g.shape
        if self.delays.shape != (n,):
            raise ValueError("one delay per path is needed")

    def at(self, t):
        """The coefficients at ``t`` (s)."""
        return self.gains


class FadingSource:
    """A TDL profile (:class:`propagon.TDL`, or the letter of a TR 38.901 one)
    with a Jakes Doppler spectrum, as :meth:`propagon.TDL.channel` makes it,
    for any time: the fading does not repeat, however long the emulator runs.

    ``max_doppler`` in Hz; ``delay_spread`` in s, when ``profile`` is a
    letter; ``rx_corr`` and ``tx_corr``: correlation matrices of the
    antennas."""

    def __init__(self, profile="A", max_doppler: float = 5.0, n_rx: int = 1, n_tx: int = 1,
                 delay_spread: float = 100e-9, rx_corr=None, tx_corr=None, n_sinusoids: int = 32, rng=None):
        from ..cdl import TDL, _sqrtm
        tdl = TDL.from_3gpp(profile, delay_spread) if isinstance(profile, str) else profile
        rng = np.random.default_rng(rng)
        self.n_rx, self.n_tx, self.max_doppler = int(n_rx), int(n_tx), float(max_doppler)
        self.delays, power, k = tdl.taps()
        self.name = tdl.name
        shape = (n_rx, n_tx, self.delays.size, n_sinusoids)
        self._w = 2 * np.pi * self.max_doppler * np.cos(rng.uniform(-np.pi, np.pi, shape))
        self._phase = rng.uniform(-np.pi, np.pi, shape)
        fixed = np.isinf(k)
        k = np.where(fixed, 0.0, k)
        self._diffuse = np.sqrt(power * np.where(fixed, 0.0, 1 / (1 + k)) / n_sinusoids)
        self._specular = np.sqrt(power * np.where(fixed, 1.0, k / (1 + k)))
        self._phase0 = rng.uniform(-np.pi, np.pi, self.delays.size)
        self._rx = None if rx_corr is None else _sqrtm(np.asarray(rx_corr))
        self._tx = None if tx_corr is None else _sqrtm(np.asarray(tx_corr))

    def at(self, t):
        """The coefficients at ``t`` (s)."""
        g = np.exp(1j * (self._w * t + self._phase)).sum(-1) * self._diffuse
        if self._rx is not None:
            g = np.einsum("ab,bup->aup", self._rx, g)
        if self._tx is not None:
            g = np.einsum("rbp,ub->rup", g, self._tx)
        return g + self._specular * np.exp(1j * (2 * np.pi * 0.7 * self.max_doppler * t + self._phase0))


class PlaybackSource:
    """The snapshots of a :class:`propagon.Channel`, one after the other.

    ``end``: what comes after the last snapshot: ``"hold"`` it, ``"loop"``
    back to the first one (the channel jumps there), or ``"mirror"``: play it
    backwards, then forwards again. ``normalize`` scales the mean power of an
    antenna pair to 1, because a radio cannot send a signal weakened by the
    120 dB of a real street; ``gain_db`` tells what was taken out.
    The delay of the earliest path is taken out too, unless
    ``absolute_delay``."""

    def __init__(self, channel, end: str = "hold", normalize: bool = True, absolute_delay: bool = False):
        if end not in ("hold", "loop", "mirror"):
            raise ValueError("end is 'hold', 'loop' or 'mirror'")
        c = np.asarray(channel.coeff, complex)
        self.n_snapshots, self.n_rx, self.n_tx, _ = c.shape
        self.times = np.asarray(channel.times, float).ravel()
        if self.n_snapshots > 1 and self.times.size != self.n_snapshots:
            raise ValueError("channel.times must hold one time per snapshot")
        tau = np.asarray(channel.delays, float).reshape(self.n_snapshots, -1)
        self._tau = tau if absolute_delay else tau - tau.min()
        power = (np.abs(c) ** 2).sum(-1).mean()
        self.gain_db = 10 * math.log10(power) if normalize and power > 0 else 0.0
        self._c = c / math.sqrt(power) if normalize and power > 0 else c
        self.end = end
        self.duration = float(self.times[-1] - self.times[0]) if self.n_snapshots > 1 else 0.0

    @property
    def delays(self):
        """The delays of the first snapshot (s)."""
        return self._tau[0]

    @property
    def max_delay(self) -> float:
        """The longest delay of all snapshots (s)."""
        return float(self._tau.max())

    def _place(self, t):
        if self.duration <= 0:
            return 0, 0, 0.0
        if self.end == "loop":
            t = t % self.duration
        elif self.end == "mirror":
            t = self.duration - abs(t % (2 * self.duration) - self.duration)
        p = float(np.interp(t + self.times[0], self.times, np.arange(self.n_snapshots)))
        i = min(int(p), self.n_snapshots - 2)
        return i, i + 1, p - i

    def parts(self, t):
        """``[(weight, coefficients, delays)]``: the snapshots around ``t``."""
        i, j, f = self._place(t)
        return [(w, self._c[k], self._tau[k]) for w, k in ((1 - f, i), (f, j)) if w > 0]

    def at(self, t):
        """The coefficients at ``t`` (s)."""
        i, j, f = self._place(t)
        return (1 - f) * self._c[i] + f * self._c[j]


def as_source(channel):
    """A source from whatever describes a channel: a source, a
    :class:`propagon.Channel`, a TDL profile or the letter of one, or ``None``
    for a cable (one path, no delay)."""
    from ..cdl import CDL, TDL
    if channel is None:
        return StaticSource()
    if isinstance(channel, CDL):
        channel = channel.to_tdl()
    if isinstance(channel, (str, TDL)):
        return FadingSource(channel)
    if hasattr(channel, "coeff"):
        return PlaybackSource(channel)
    if hasattr(channel, "at") and hasattr(channel, "n_rx"):
        return channel
    raise TypeError(f"a {type(channel).__name__} is not a channel")


class ChannelEmulator:
    """Sends a stream of samples through a channel that changes with time.

    ``channel``: see :func:`as_source`. ``sample_rate`` in samples per second.
    ``gain_db``: gain of the whole channel. ``noise_power``: power of the
    noise on each receive antenna, in the units of the samples (mean of
    ``|n|^2`` over the whole sample rate). ``cfo``: frequency offset (Hz).
    ``update``: seconds between two updates of the channel; without it, 1/32
    of the period of the fastest Doppler shift and at most 2 ms, which keeps
    the error of the straight lines between updates below -50 dB.
    ``guard``: half the length (samples) of the filter that places a path
    between two samples. The output is late by this much, see ``latency``.
    ``fast_noise``: draw the noise from a stored piece of 2^20 samples at
    random places. Drawing fresh noise takes longer than the channel.
    ``workers``: threads. ``engine``: ``"fir"`` filters in the time domain
    with C code (see :mod:`propagon.hil.native`), ``"fft"`` in the frequency
    domain with NumPy or SciPy; ``"auto"`` takes the first for channels of
    fewer than 400 taps when there is a C compiler. Both give the same
    samples.

    The channel can be changed at any time, from another thread too, with
    :meth:`set_channel` and the attributes ``gain_db``, ``noise_power`` and
    ``cfo``."""

    def __init__(self, channel=None, sample_rate: float = 30.72e6, gain_db: float = 0.0, noise_power: float = 0.0,
                 cfo: float = 0.0, update: float | None = None, guard: int = 16, max_delay: float | None = None,
                 fast_noise: bool = True, workers: int = 1, engine: str = "auto", rng=None):
        self.sample_rate = float(sample_rate)
        self.gain_db, self.noise_power, self.cfo = float(gain_db), float(noise_power), float(cfo)
        self.guard, self.fast_noise = int(guard), bool(fast_noise)
        self.rng = np.random.default_rng(rng)
        self._lock = threading.Lock()
        self.workers = int(workers)
        if engine not in ("auto", "fir", "fft"):
            raise ValueError("engine is 'auto', 'fir' or 'fft'")
        self._engine_asked = engine
        self._update_asked = update
        self._bank = None
        self._setup(as_source(channel), max_delay)
        self.reset()

    # -- channel --------------------------------------------------------

    def _longest(self, source):
        return float(getattr(source, "max_delay", np.max(source.delays)))

    def _setup(self, source, max_delay=None):
        self.source = source
        self.n_rx, self.n_tx = source.n_rx, source.n_tx
        longest = max(self._longest(source), max_delay or 0.0)
        self.max_delay = longest
        self.length = math.ceil(longest * self.sample_rate - 1e-9) + 2 * self.guard + 1
        update = self._update_asked
        if update is None:
            fd = getattr(source, "max_doppler", None)
            if fd is None:
                fd = 0.0
                if getattr(source, "n_snapshots", 1) > 1:             # follow every snapshot
                    fd = 1 / (32 * float(np.diff(source.times).min()))
            update = min(2e-3, 1 / (32 * fd)) if fd > 0 else 2e-3
        self.block = max(int(update * self.sample_rate) // 32 * 32, 32)       # the C code works on 32 samples at a time
        self._nodes, self._size = {}, 0
        self.engine = self._engine_asked
        if self.engine != "fft":
            lib = native.load("emulate")
            if lib is None and self.engine == "fir":
                raise RuntimeError("the engine 'fir' needs a C compiler")
            self.engine = "fir" if lib is not None and (self.engine == "fir" or self.length < 400) else "fft"
            if self.engine == "fir":
                self._fir = lib.propagon_fir
                self._fir.restype = None
                self._fir.argtypes = [ctypes.POINTER(_Job), ctypes.c_int, ctypes.c_int]

    @property
    def update(self) -> float:
        """Seconds between two updates of the channel."""
        return self.block / self.sample_rate

    @property
    def latency(self) -> int:
        """The output is late by this many samples, beyond the delays of the
        paths."""
        return self.guard

    def set_channel(self, channel):
        """Change to another channel with the same antennas. It fades in over
        one update, and must not be longer than ``max_delay``."""
        source = as_source(channel)
        if (source.n_rx, source.n_tx) != (self.n_rx, self.n_tx):
            raise ValueError(f"the emulator has {self.n_rx} x {self.n_tx} antennas")
        if self._longest(source) > self.max_delay * (1 + 1e-9):
            raise ValueError("the new channel is longer than the emulator was made for; give it max_delay")
        with self._lock:
            self.source = source

    def _taps(self, coeff, delays):
        """Band-limited taps ``(n_rx, n_tx, length)``."""
        n = np.arange(self.length)[:, None] - self.guard - np.asarray(delays) * self.sample_rate
        w = np.where(np.abs(n) <= self.guard, 0.5 * (1 + np.cos(np.pi * n / (self.guard + 1))), 0.0)
        return coeff @ (np.sinc(n) * w).T

    def taps_at(self, t: float) -> np.ndarray:
        """The taps ``(n_rx, n_tx, length)`` at ``t`` (s), before ``gain_db``.
        Tap ``guard`` is a path without delay."""
        s = self.source
        if hasattr(s, "parts"):
            return sum(w * self._taps(c, d) for w, c, d in s.parts(t))
        key = id(s), id(s.delays)
        if getattr(self, "_shape_key", None) != key:
            self._shape = self._taps(np.eye(len(s.delays)), s.delays)         # (paths, length)
            self._shape_key = key
        return s.at(t) @ self._shape

    # -- stream ---------------------------------------------------------

    def reset(self, sample: int = 0):
        """Forget the samples so far; the next one is number ``sample``."""
        with self._lock:
            self.sample = int(sample)
            self._tail = np.zeros((self.n_tx, self.length - 1), np.complex64)
            self._nodes = {}
        self.busy = 0.0
        self.processed = 0

    @property
    def speed(self) -> float:
        """Seconds of signal per second of work so far; above 1 the emulator
        keeps up with the radio."""
        return self.processed / self.sample_rate / self.busy if self.busy else math.inf

    def _noise(self, n):
        s = math.sqrt(self.noise_power / 2)
        if not self.fast_noise:
            w = self.rng.standard_normal((self.n_rx, 2 * n), np.float32)
            return s * w.view(np.complex64)
        if self._bank is None:
            self._bank = self.rng.standard_normal(2 ** 21, np.float32).view(np.complex64)
        out = np.empty((self.n_rx, n), np.complex64)
        for r in range(self.n_rx):
            a = 0
            while a < n:
                m = min(n - a, 8192)
                i = int(self.rng.integers(self._bank.size - m + 1))
                out[r, a:a + m] = self._bank[i:i + m]
                a += m
        return s * out

    def _spectra(self, first, last, size):
        """The channel at the updates ``first`` to ``last``, each a spectrum
        ``(n_rx, n_tx, size)``."""
        if size != self._size:
            self._nodes, self._size = {}, size
        self._nodes = {k: v for k, v in self._nodes.items() if k >= first}
        missing = [k for k in range(first, last + 1) if k not in self._nodes]
        if missing:
            h = np.zeros((len(missing), self.n_rx, self.n_tx, size), np.complex64)
            late = self.guard / self.sample_rate                       # the output belongs to an earlier time
            for i, k in enumerate(missing):
                h[i, ..., :self.length] = 10 ** (self.gain_db / 20) * self.taps_at(k * self.update - late)
            self._nodes.update(zip(missing, _transform(_fft.fft, h, self.workers)))
        return [self._nodes[k] for k in range(first, last + 1)]

    def _taps_between(self, k):
        """The taps at update ``k``, the last delay first, and their change
        until the next one."""
        self._nodes = {j: v for j, v in self._nodes.items() if j >= k}
        late = self.guard / self.sample_rate                           # the output belongs to an earlier time
        for j in (k, k + 1):
            if j not in self._nodes:
                h = 10 ** (self.gain_db / 20) * self.taps_at(j * self.update - late)
                self._nodes[j] = np.ascontiguousarray(h[..., ::-1], np.complex64)
        return self._nodes[k], self._nodes[k + 1] - self._nodes[k]

    def _run_fir(self, x):
        n, L = x.shape[1], self.length - 1
        seg = np.concatenate([self._tail, x], axis=1)
        self._tail = seg[:, seg.shape[1] - L:].copy()
        xr, xi = np.ascontiguousarray(seg.real), np.ascontiguousarray(seg.imag)
        y = np.zeros((self.n_rx, n), np.complex64)
        jobs, keep, a = [], [], 0                                       # keep: the C code reads these arrays
        step = self.block if self.workers == 1 else min(self.block, max(n // self.workers // 32 * 32, 1024))
        while a < n:
            k, into = divmod(self.sample + a, self.block)
            m = min(n - a, self.block - into, step)
            h, d = self._taps_between(k)
            moves = np.abs(d).max() * 32 / self.block > 1e-3 * np.abs(h).max()
            keep += (h, d)
            for r in range(self.n_rx):
                jobs.append(_Job(xr.ctypes.data + 4 * a, xi.ctypes.data + 4 * a, h[r].ctypes.data, d[r].ctypes.data,
                                 y.ctypes.data + 8 * (r * n + a), into / self.block, 1 / self.block, xr.shape[1], m,
                                 self.n_tx, self.length, int(moves), into % 32))
            a += m
        self._fir((_Job * len(jobs))(*jobs), len(jobs), self.workers)
        self.sample += n
        return y

    def _run_fft(self, x):
        """Overlap-save. The channel at a sample lies on the straight line
        between the updates before and after it, so the output is the sum of
        the outputs of the updates, each faded in and out by a triangle."""
        n, L = x.shape[1], self.length - 1
        seg = np.concatenate([self._tail, x], axis=1)
        self._tail = seg[:, seg.shape[1] - L:]
        size = _good_size(n + L)
        X = np.zeros((self.n_tx, size), np.complex64)
        X[:, :n + L] = seg
        X = _transform(_fft.fft, X, self.workers)
        B, k0 = self.block, self.sample // self.block
        H = self._spectra(k0, (self.sample + n - 1) // B + 1, size)
        still = all(h is H[0] or np.array_equal(h, H[0]) for h in H[1:])
        if still:
            H = H[:1]
        Y = np.empty((len(H), self.n_rx, size), np.complex64)
        for i, h in enumerate(H):
            for r in range(self.n_rx):
                np.multiply(X[0], h[r, 0], out=Y[i, r])
                for u in range(1, self.n_tx):
                    Y[i, r] += X[u] * h[r, u]
        Y = _transform(_fft.ifft, Y, self.workers)[..., L:L + n]
        if still:
            y = Y[0].copy()
        else:
            y = np.zeros((self.n_rx, n), np.complex64)
            place = np.arange(self.sample - k0 * B, self.sample - k0 * B + n, dtype=np.float32) / np.float32(B)
            for i in range(len(H)):                                    # update i matters from i - 1 to i + 1
                a = max((k0 + i - 1) * B - self.sample, 0)
                m = min(max((k0 + i) * B - self.sample, 0), n)
                b = min((k0 + i + 1) * B - self.sample, n)
                y[:, a:m] += (place[a:m] - (i - 1)) * Y[i, :, a:m]
                y[:, m:b] += ((i + 1) - place[m:b]) * Y[i, :, m:b]
        self.sample += n
        return y

    def process(self, x, at: int | None = None) -> np.ndarray:
        """The next samples ``(n_tx, n)`` (or ``(n,)``) through the channel:
        ``(n_rx, n)``, complex64.

        ``at``: number of the first sample. When it is later than the end of
        the last call, silence is put in between; an earlier one starts
        again."""
        x = np.asarray(x)
        if x.ndim == 1:
            x = x[None]
        if x.shape[0] != self.n_tx:
            raise ValueError(f"the signal has {x.shape[0]} antennas, the channel {self.n_tx}")
        x = x.astype(np.complex64, copy=False)
        if at is not None and at != self.sample:
            gap = at - self.sample
            if 0 < gap < self.length:
                self.process(np.zeros((self.n_tx, gap), np.complex64))
            else:
                self._tail[:] = 0
                self.sample = int(at)
        t0 = time.perf_counter()
        first, n = self.sample, x.shape[1]
        with self._lock:
            step = max(2 ** 15, 4 * self.length)
            run = self._run_fir if self.engine == "fir" else self._run_fft
            parts = [run(x[:, a:a + step]) for a in range(0, n, step)]
        y = parts[0] if len(parts) == 1 else np.concatenate([np.zeros((self.n_rx, 0), np.complex64), *parts], axis=1)
        if self.cfo:
            # the phase in whole turns first: a float32 or a large sample number would lose it
            start = (first * (self.cfo / self.sample_rate)) % 1.0
            turn = start + np.arange(n) * (self.cfo / self.sample_rate)
            y = y * np.exp(2j * np.pi * turn).astype(np.complex64)
        if self.noise_power > 0:
            y = y + self._noise(n)
        self.busy += time.perf_counter() - t0
        self.processed += n
        return y
