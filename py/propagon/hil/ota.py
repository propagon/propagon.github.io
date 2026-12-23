"""Measurements over the air (or a cable) with any radio.

:class:`Sounder` measures a channel: it repeats a short signal of many tones,
different ones for every transmit antenna, and finds the channel at every tone
from what comes back. The result, a :class:`Sounding`, gives the delay
profile, the Doppler spectrum and the correlation of the antennas, and turns
into a :class:`propagon.Channel` that the emulator, the link simulator or a
channel emulator in a lab can play again::

    sounder = Sounder(sample_rate=30.72e6, n_tx=2)
    m = sounder.measure(radio, seconds=0.5)
    print(m)
    emulator = ChannelEmulator(m.channel())

:func:`play_and_measure` sends a test waveform and measures its quality at the
receiver.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Sounder", "Sounding", "play_and_measure"]


@dataclass
class Sounding:
    """A measured channel. ``response``: the channel at ``frequencies`` (Hz
    from the centre, ``(n_tx, n_tones)``), an array ``(n_snapshots, n_rx,
    n_tx, n_tones)``; ``times`` (s); ``noise_power`` of one value of the
    response; ``frequency_offset`` (Hz): what was taken out."""
    response: np.ndarray
    frequencies: np.ndarray
    times: np.ndarray
    noise_power: float
    frequency_offset: float = 0.0
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def spacing(self) -> float:
        """Distance of the tones of one antenna (Hz)."""
        return float(self.frequencies[0, 1] - self.frequencies[0, 0])

    @property
    def bandwidth(self) -> float:
        """Hz."""
        return self.spacing * self.response.shape[-1]

    @property
    def max_delay(self) -> float:
        """Echoes later than this (s) would appear at the wrong delay."""
        return 1 / self.spacing

    @property
    def gain_db(self) -> float:
        """Mean power gain of an antenna pair, without the noise."""
        p = float(np.mean(np.abs(self.response) ** 2)) - self.noise_power
        return 10 * math.log10(max(p, 1e-30))

    @property
    def snr_db(self) -> float:
        """Signal to noise of the response at one tone."""
        return self.gain_db - 10 * math.log10(max(self.noise_power, 1e-30))

    def impulse(self, delays, window: bool = False) -> np.ndarray:
        """The impulse response at ``delays`` (s): ``(n_snapshots, n_rx, n_tx,
        n_delays)``. A path of gain 1 has its peak 1. ``window``: weaken the
        side lobes of the paths to -43 dB, which makes them twice as wide."""
        S, R, _, n = self.response.shape
        d = np.atleast_1d(delays)
        w = 0.54 - 0.46 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n) if window else np.ones(n)
        out = []
        for u, f in enumerate(self.frequencies):
            back = np.exp(2j * np.pi * np.outer(f, d)) * (w / w.sum())[:, None]
            out.append((self.response[:, :, u].reshape(S * R, n) @ back).reshape(S, R, d.size))
        return np.stack(out, axis=2)

    def _grid(self, over=1):
        """Delays with a distance of 1 / bandwidth, the strongest path a
        quarter of the way in."""
        n = self.response.shape[-1] * over
        step = 1 / (self.bandwidth * over)
        p = (np.abs(self.impulse(np.arange(n) * step)) ** 2).mean((0, 1, 2))
        return (np.arange(n) - n // 4 + int(np.argmax(p))) * step

    def delay_profile(self, over: int = 1):
        """``(delays (s), power (dB))``: the mean over time and antennas. The
        strongest path stands at 0 s and 0 dB; ``over`` values in every
        1 / bandwidth."""
        d = self._grid(over)
        p = (np.abs(self.impulse(d, window=True)) ** 2).mean((0, 1, 2))
        i = int(np.argmax(p))
        return d - d[i], 10 * np.log10(np.maximum(p / p[i], 1e-12))

    @property
    def _floor(self):
        """Power of the noise at one delay of the impulse response."""
        n = self.response.shape[-1]
        w = 0.54 - 0.46 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)
        return self.noise_power * float((w ** 2).sum() / w.sum() ** 2)

    def _paths(self, threshold_db):
        d = self._grid()
        p = (np.abs(self.impulse(d, window=True)) ** 2).mean((0, 1, 2))
        n = self.response.shape[0] * self.response.shape[1] * self.response.shape[2]
        keep = p > max(p.max() * 10 ** (-threshold_db / 10), self._floor * (1 + 5 / math.sqrt(n)))
        return d, p, keep

    def delay_spread(self, threshold_db: float = 30.0) -> float:
        """Root mean square delay spread (s) of the paths at most
        ``threshold_db`` below the strongest."""
        d, p, keep = self._paths(threshold_db)
        d, p = d[keep], p[keep] - self._floor
        mean = (d * p).sum() / p.sum()
        width = 1 / self.bandwidth                                     # the window itself spreads a path
        w = float(math.sqrt(max(((d - mean) ** 2 * p).sum() / p.sum() - self._blur * width ** 2, 0.0)))
        return w

    @property
    def _blur(self):
        """Mean square width of one path in delay_spread, in (1 / bandwidth)^2."""
        if "blur" not in self._cache:
            n = self.response.shape[-1]
            w = 0.54 - 0.46 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)
            k = np.arange(-n // 2, n // 2)
            total = 0.0
            for shift in np.arange(8) / 8:                             # a path anywhere between two delays
                h = np.abs(np.exp(2j * np.pi * np.outer(k - shift, np.arange(n)) / n) @ w) ** 2
                h = np.where(h > 1e-3 * h.max(), h, 0)
                m = (k * h).sum() / h.sum()
                total += ((k - m) ** 2 * h).sum() / h.sum() / 8
            self._cache["blur"] = total
        return self._cache["blur"]

    def doppler_spectrum(self):
        """``(shifts (Hz), power (dB))`` of all antennas and tones together,
        the strongest 0 dB."""
        t = self.response.shape[0]
        if t < 2:
            raise ValueError("one snapshot has no Doppler spectrum")
        w = np.hanning(t + 2)[1:-1]
        s = np.fft.fftshift(np.fft.fft(self.response * w[:, None, None, None], axis=0), axes=0)
        p = (np.abs(s) ** 2).mean((1, 2, 3))
        step = float(np.diff(self.times).mean())
        return np.fft.fftshift(np.fft.fftfreq(t, step)), 10 * np.log10(np.maximum(p / p.max(), 1e-12))

    def doppler_spread(self) -> float:
        """Root mean square Doppler spread (Hz)."""
        r = self.response
        a = np.vdot(r[:-1], r[1:]) / r[1:].size                        # noise does not agree with itself later
        b = float(np.mean(np.abs(r) ** 2)) - self.noise_power
        step = float(np.diff(self.times).mean())
        rho = min(abs(a) / b, 1.0)
        return math.sqrt(max(2 * (1 - rho), 0.0)) / (2 * math.pi * step)

    def correlation(self, side: str = "rx") -> np.ndarray:
        """Correlation matrix of the ``"rx"`` or ``"tx"`` antennas."""
        d, _, keep = self._paths(25.0)
        h = self.impulse(d[keep])
        h = np.moveaxis(h, 1 if side == "rx" else 2, 0).reshape(h.shape[1 if side == "rx" else 2], -1)
        r = h @ h.conj().T
        s = np.sqrt(np.diag(r).real)
        return r / np.outer(s, s)

    def channel(self, threshold_db: float = 40.0, fc: float = 0.0):
        """A :class:`propagon.Channel` with one path at every 1 / bandwidth of
        delay, from the first to the last one that is stronger than the noise
        and at most ``threshold_db`` below the strongest. Their strengths are
        those that fit the measured response best. The first path gets the
        delay 0; ``path_info["start"]`` (s) is what was taken off."""
        from ..simulation import Channel
        d, _, keep = self._paths(threshold_db)
        i = np.flatnonzero(keep)
        d = d[max(i[0] - 3, 0):i[-1] + 4]                              # a path between two delays needs neighbours
        r, t = self.response, self.response.shape[0]
        fit = []
        for u, f in enumerate(self.frequencies):                       # least squares, not led astray by the noise
            a = np.exp(-2j * np.pi * np.outer(f, d))
            g = a.conj().T @ a + 1e-4 * f.size * np.eye(d.size)
            fit.append(r[:, :, u] @ np.linalg.solve(g, a.conj().T).T)
        return Channel(coeff=np.stack(fit, axis=2), delays=np.tile(d - d[0], (t, 1)), fc=float(fc),
                       times=self.times - self.times[0], rx_positions=np.zeros((t, 3)), tx_position=np.zeros(3),
                       state="measured", los=False, loss_db=np.full(t, -self.gain_db), lsp={}, name="measured",
                       path_info={"start": float(d[0])})

    def __str__(self):
        t, r, u, _ = self.response.shape
        s = (f"{t} snapshots of {r} x {u} antennas over {self.bandwidth / 1e6:.2f} MHz: gain {self.gain_db:.1f} dB, "
             f"SNR {self.snr_db:.1f} dB, delay spread {self.delay_spread() * 1e9:.0f} ns")
        return s + (f", Doppler spread {self.doppler_spread():.1f} Hz" if t > 1 else "")


class Sounder:
    """Measures the channel between the antennas of a radio, or of two.

    ``length``: samples in one period of the signal. The channel must be
    shorter than ``length / n_tx`` samples. ``bandwidth`` (Hz): 80 % of the
    sample rate without it, because the filters of radios cut the edges.
    ``average``: periods in one snapshot. ``level_db``: power of the signal
    below full scale."""

    def __init__(self, sample_rate: float = 30.72e6, n_tx: int = 1, length: int = 2048,
                 bandwidth: float | None = None, average: int = 1, level_db: float = -12.0):
        self.sample_rate, self.n_tx, self.length = float(sample_rate), int(n_tx), int(length)
        self.average, self.level_db = int(average), float(level_db)
        share = 0.8 if bandwidth is None else bandwidth / self.sample_rate
        if not 0 < share <= 1:
            raise ValueError("the bandwidth is larger than the sample rate")
        n = int(share * self.length) // self.n_tx                      # tones of one antenna
        if n < 8:
            raise ValueError("the signal is too short for so many antennas")
        first = -(n * self.n_tx // 2)
        self.tones = first + np.arange(self.n_tx)[:, None] + self.n_tx * np.arange(n)
        self._spectrum = np.exp(1j * np.pi * np.arange(n) ** 2 / n)     # a chirp: small peaks
        x = np.zeros((self.n_tx, self.length), complex)
        x[np.arange(self.n_tx)[:, None], self.tones % self.length] = self._spectrum
        self._amplitude = 10 ** (self.level_db / 20) * self.length / math.sqrt(n)
        self.period = (np.fft.ifft(x, axis=1) * self._amplitude).astype(np.complex64)

    @property
    def interval(self) -> float:
        """Seconds between two snapshots. Doppler shifts must be below half
        of its inverse."""
        return self.length * self.average / self.sample_rate

    def waveform(self, periods: int) -> np.ndarray:
        """The signal ``(n_tx, periods x length)``."""
        return np.tile(self.period, (1, int(periods)))

    def measure(self, radio, seconds: float = 0.1, receiver=None, find_offset: bool = False,
                calibration: Sounding | None = None) -> Sounding:
        """Send and receive for so many ``seconds``. ``receiver``: another
        radio that receives. The other arguments as in :meth:`evaluate`."""
        receiver = receiver or radio
        if abs(radio.sample_rate - self.sample_rate) > 1e-6 * self.sample_rate or radio.n_tx != self.n_tx:
            raise ValueError(f"the radio has {radio.n_tx} transmitters at {radio.sample_rate / 1e6:g} MS/s, "
                             f"the sounder {self.n_tx} at {self.sample_rate / 1e6:g}")
        periods = max(math.ceil(seconds / self.interval), 1) * self.average + 2
        n = periods * self.length
        start = radio.now()
        if start:
            start += int(0.02 * self.sample_rate)                      # a running radio needs notice
        radio.transmit(self.waveform(periods), at=start)
        if receiver is radio:
            y, first = receiver.receive(n, at=start)
        else:
            y, first = receiver.receive(n)
        return self.evaluate(y[:, 2 * self.length:], first=first - start, find_offset=find_offset,
                             calibration=calibration)

    def evaluate(self, samples, first: int = 0, find_offset: bool = False,
                 calibration: Sounding | None = None) -> Sounding:
        """The channel in a recording ``(n_rx, n)`` of the repeated signal.

        ``first``: number of the first sample, counted from any beginning of a
        period; delays are relative to it. ``find_offset``: take out the
        frequency offset between two radios with their own oscillators, and
        with it the mean Doppler shift. ``calibration``: the same measurement
        over a cable; the delay and the filters of the electronics are taken
        out."""
        y = np.atleast_2d(np.asarray(samples))
        L, M = self.length, self.length * self.average
        t = y.shape[1] // M
        if t < 1:
            raise ValueError("the recording is shorter than one snapshot")
        y, offset = y[:, :t * M], 0.0
        if find_offset:
            if y.shape[1] < 2 * L:
                raise ValueError("the frequency offset needs two periods")
            offset = float(np.angle(np.vdot(y[:, :-L], y[:, L:])) / (2 * np.pi * L) * self.sample_rate)
            y = y * np.exp(-2j * np.pi * offset / self.sample_rate * np.arange(y.shape[1]))
        p = y.reshape(y.shape[0], t, self.average, L)
        s = np.fft.fft(p, axis=-1)[..., self.tones % L]                # (n_rx, t, average, n_tx, tones)
        h = s / (self._spectrum * self._amplitude)
        if first % L:
            h = h * np.exp(2j * np.pi * self.tones * (first % L) / L)
        zero = np.argwhere(self.tones == 0)
        for u, k in zero:                                              # radios add a carrier of their own there
            near = [j for j in (k - 1, k + 1) if 0 <= j < h.shape[-1]]
            h[..., u, k] = h[..., u, near].mean(-1)
        if t * self.average > 1:
            q = h.reshape(h.shape[0], t * self.average, *h.shape[3:])
            q = np.diff(q, 2, axis=1) if q.shape[1] > 2 else np.diff(q, axis=1)
            noise = float(np.mean(np.abs(q) ** 2)) / (6 if t * self.average > 2 else 2) / self.average
        else:
            noise = 0.0
        h = np.moveaxis(h.mean(2), 1, 0)                               # (t, n_rx, n_tx, tones)
        if calibration is not None:
            c = calibration.response.mean(0)
            if c.shape[-1] != h.shape[-1]:
                raise ValueError("the calibration was made with another sounder")
            if c.shape[:2] != h.shape[1:3]:
                raise ValueError("the calibration has other antennas")
            noise = noise * float(np.mean(1 / np.abs(c) ** 2))
            h = h / c
        return Sounding(h, self.tones * self.sample_rate / L, np.arange(t) * self.interval, noise, offset)


def play_and_measure(radio, waveform, receiver=None, repeats: int = 2, level_db: float = -15.0, smoothing: int = 19):
    """Send a :class:`~propagon.hil.TestWaveform` ``repeats`` times and
    :func:`~propagon.hil.measure` its quality at the first antenna of the
    receiver. ``level_db``: mean power below full scale. Use ``smoothing=1``
    when there are echoes on the way."""
    from .testmodels import measure
    x = np.asarray(waveform.samples)
    x = x.reshape(-1, x.shape[-1])[:1]
    x = x * (10 ** (level_db / 20) / math.sqrt(float(np.mean(np.abs(x) ** 2))))
    receiver = receiver or radio
    n = x.shape[1] * int(repeats)
    sent = np.zeros((radio.n_tx, n), np.complex64)
    sent[0] = np.tile(x[0], int(repeats))
    start = radio.now()
    if start:
        start += int(0.02 * radio.sample_rate)
    radio.transmit(sent, at=start)
    y, _ = receiver.receive(n, at=start) if receiver is radio else receiver.receive(n)
    return measure(y[0], waveform, loop=repeats > 1, smoothing=smoothing)
