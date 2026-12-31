"""Noise of the sea, the data rate that a sound link can carry, and a simple modem to send text.

* noise: the four sources of Coates (1990) as printed by Lucani, Stojanovic and Medard, arXiv:0801.0426, equations (4) to (7), with the
  wind term from Wenz (1962): turbulence, ships, waves, heat;
* data rate: Shannon's limit with the power spread over the band in the best way (water-filling);
* modem: two tones per bit that hop through the band, with a convolutional code (rate 1/3, constraint length 9, generators
  557, 663 and 711 in octal) and shuffled bits. It is meant for tests and teaching and follows no standard for sound.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

__all__ = ["noise_db", "noise_samples", "source_level", "SoundLink", "HoppingModem"]


def noise_db(fc, wind: float = 5.0, ships: float = 0.5, parts: bool = False):
    """Noise of the sea in dB over 1 uPa^2/Hz. ``wind`` in m/s; ``ships`` from 0 (none near) to 1 (busy). ``parts``: the four sources one by one."""
    f = np.asarray(fc, float) / 1e3
    p = dict(turbulence=17 - 30 * np.log10(f), ships=40 + 20 * (ships - 0.5) + 26 * np.log10(f) - 60 * np.log10(f + 0.03),
             waves=50 + 7.5 * math.sqrt(max(wind, 0)) + 20 * np.log10(f) - 40 * np.log10(f + 0.4), heat=-15 + 20 * np.log10(f))
    return p if parts else 10 * np.log10(sum(10 ** (v / 10) for v in p.values()))


def noise_samples(count: int, rate: float, wind: float = 5.0, ships: float = 0.5, seed=0):
    """Gaussian noise of the sea in uPa, ``count`` samples at ``rate`` per second. Nothing below 10 Hz."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(count, 1 / rate)
    level = np.where(f >= 10, 10 ** (noise_db(np.maximum(f, 10), wind, ships) / 20), 0.0)
    w = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / math.sqrt(2)
    return np.fft.irfft(w * level * math.sqrt(rate * count / 2), count)


def source_level(power: float, directivity_db: float = 0.0, density: float = 1025.0, speed: float = 1500.0) -> float:
    """Level in dB over 1 uPa at 1 m of a source that sends ``power`` in W of sound, 170.9 dB for 1 W to all sides."""
    return 10 * math.log10(power * density * speed / (4 * math.pi)) + 120 + directivity_db


@dataclasses.dataclass
class SoundLink:
    """Budget of a sound link over ``paths`` with ``power`` in W of sound. ``efficiency``: of the electric power, only for ``electric_power``.
    ``source_gain_db`` and ``receiver_gain_db``: directivity, taken as the same for all paths."""

    paths: object
    power: float = 1.0
    wind: float | None = None
    ships: float = 0.5
    source_gain_db: float = 0.0
    receiver_gain_db: float = 0.0
    efficiency: float = 0.5

    @property
    def electric_power(self) -> float:
        return self.power / self.efficiency

    def _noise(self, f):
        return noise_db(f, self.paths.sea.wind if self.wind is None else self.wind, self.ships) - self.receiver_gain_db

    def snr_db(self, fc, bandwidth):
        """Signal over noise with the power spread evenly over ``bandwidth`` in Hz around ``fc``."""
        f = np.linspace(fc - bandwidth / 2, fc + bandwidth / 2, 101)
        got = source_level(self.power, self.source_gain_db) - 10 * math.log10(bandwidth) - self.paths.loss_db(f)
        return float(10 * np.log10(np.mean(10 ** (got / 10)) / np.mean(10 ** (self._noise(f) / 10))))

    def capacity(self, band=(100.0, 200e3), points: int = 600, coherent: bool = False):
        """Shannon's limit in bit/s inside ``band`` in Hz, with the power spread in the best way: ``rate``, ``low`` and ``high`` end of the band that
        is used, and ``best``, the frequency with the least loss and noise together."""
        edge = np.geomspace(*band, points + 1)
        f, df = np.sqrt(edge[1:] * edge[:-1]), np.diff(edge)
        cost = self.paths.loss_db(f, coherent=coherent) + self._noise(f)
        need = 10 ** ((cost - source_level(1.0, self.source_gain_db)) / 10)                  # W/Hz of sound for a signal as strong as the noise
        o = np.argsort(need)
        filled = np.cumsum(need[o] * df[o])
        level = (self.power + filled) / np.cumsum(df[o])
        n = int(np.nonzero(level > need[o])[0].max()) + 1
        use = o[:n]
        rate = float(np.sum(df[use] * np.log2(level[n - 1] / need[use])))
        return dict(rate=rate, low=float(edge[use.min()]), high=float(edge[use.max() + 1]), best=float(f[o[0]]))


_CODE = (0o557, 0o663, 0o711)
_ONES = np.array([bin(i).count("1") & 1 for i in range(512)], np.int8)


def _encode(bits):
    """Three coded bits per bit; eight zeros at the end bring the coder back to its start."""
    b = np.concatenate([np.zeros(8, int), bits, np.zeros(8, int)])
    word = sum(b[8 - i:len(b) - i] << (8 - i) for i in range(9))                         # the newest bit is the highest
    return np.stack([_ONES[word & g] for g in _CODE], 1).ravel()


def _decode(soft):
    """The most likely bits for the soft values (above 0: a one), by Viterbi's algorithm."""
    s = soft.reshape(-1, 3)
    state = np.arange(256)                                                               # the last eight bits, the newest is the highest
    old = np.stack([(state << 1) & 255, ((state << 1) & 255) | 1])                       # two states lead to each
    word = old | ((state >> 7) << 8)
    sign = np.stack([2.0 * _ONES[word & g] - 1 for g in _CODE], -1)                      # (2, 256, 3)
    score, back = np.full(256, -np.inf), np.empty((len(s), 256), np.int8)
    score[0] = 0.0
    for i, v in enumerate(s):
        both = score[old] + sign @ v
        back[i] = both[1] > both[0]
        score = np.where(back[i], both[1], both[0])
    bits, at = np.empty(len(s), np.uint8), 0
    for i in range(len(s) - 1, -1, -1):
        bits[i] = at >> 7
        at = ((at << 1) & 255) | int(back[i, at])
    return bits[:-8]


class HoppingModem:
    """Sends bytes as tones: every coded bit is one of two tones, and the pair hops through the band by a plan that both sides know. Early echoes of one
    bit have died away before its pair is used again, and late ones seldom meet it. Every echo follows the plan with its own delay: the receiver finds
    those delays and adds the echoes up.

    ``fc``: middle and ``bandwidth`` of the band in Hz, ``symbol``: length of a tone in s, ``rate``: samples per second, ``late`` in s: echoes that come
    more than this before or after the strongest one are not added up. To add up echoes takes five pairs of tones, a band of 10 / ``symbol``."""

    def __init__(self, fc: float = 11520.0, bandwidth: float = 4160.0, symbol: float = 0.00625, rate: float = 48000.0, late: float = 0.5):
        self.fc, self.bandwidth, self.symbol, self.rate, self.late = fc, bandwidth, symbol, rate, late
        self.samples = int(round(symbol * rate))
        self.pairs = int(bandwidth * symbol / 2)
        if self.pairs < 1 or fc + bandwidth / 2 >= rate / 2:
            raise ValueError("the band needs room for a pair of tones and must lie below half the sample rate")
        self.bits_per_second = self.rate / (3 * self.samples)
        t = np.arange(int(0.05 * rate)) / rate
        low = fc - bandwidth / 2
        self._head = np.sin(2 * np.pi * (low * t + bandwidth / 0.1 * t ** 2)) * np.sin(np.pi * np.linspace(0, 1, len(t))) ** 0.2

    def _plan(self, n):
        rng = np.random.default_rng(n)
        rest, hops = [int(h) for h in rng.permutation(self.pairs)], []
        for one in rng.integers(0, (self.pairs + 1) // 2, n):                             # one of the half that rested longest
            hops.append(rest.pop(one))
            rest.append(hops[-1])
        return rng.permutation(n), np.array(hops), rng.integers(0, 2, n)

    def _tones(self, number):
        return self.fc - self.bandwidth / 2 + (number + 0.5) / self.samples * self.rate

    def send(self, data: bytes):
        """Samples with a peak of 1: a sweep to find the start, a pause, and the tones."""
        coded = _encode(np.unpackbits(np.frombuffer(data, np.uint8)).astype(int))
        order, hops, flip = self._plan(len(coded))
        t = np.arange(self.samples) / self.rate
        ramp = np.minimum(1, np.minimum(np.arange(self.samples), np.arange(self.samples)[::-1]) / (0.05 * self.samples))
        tones = np.sin(2 * np.pi * self._tones(2 * hops + (coded[order] ^ flip))[:, None] * t) * ramp
        return np.concatenate([self._head, np.zeros(int(0.1 * self.rate)), tones.ravel(), np.zeros(int(0.05 * self.rate))])

    def receive(self, samples, count: int, stretch: float = 0.0) -> bytes:
        """The ``count`` bytes in a recording. ``stretch``: the relative shift of the frequency, where the ends move."""
        x, n = np.asarray(samples, float), 3 * (8 * count + 8)
        # the strongest place of the sweep
        size = 2 ** int(math.ceil(math.log2(len(x) + len(self._head))))
        t = np.arange(len(self._head)) / self.rate * (1 + stretch)
        low = self.fc - self.bandwidth / 2
        sweep = np.sin(2 * np.pi * (low * t + self.bandwidth / 0.1 * t ** 2))
        match = np.fft.ifft(np.fft.fft(x, size) * np.conj(np.fft.fft(sweep, size)) * (np.fft.fftfreq(size) > 0))[:len(x)]
        last = max(len(x) - int((n * self.samples + 0.1 * self.rate) / (1 + stretch)), 1)  # the message must still fit behind it
        first = int(np.argmax(np.abs(match[:last]))) + (len(self._head) + int(0.1 * self.rate)) / (1 + stretch)
        # the power of every tone in steps of half a tone
        most = int(2 * self.late / self.symbol) if self.pairs > 4 else 0                 # fewer pairs cannot tell echoes from chance
        begin = np.round(first + np.arange(-most, 2 * n + most) * self.samples / 2 / (1 + stretch)).astype(int)
        turn = np.exp(-2j * np.pi * np.arange(self.samples)[:, None] / self.rate * (1 + stretch) * self._tones(np.arange(2 * self.pairs)))
        x, power = np.concatenate([x, np.zeros(self.samples)]), []
        for part in np.array_split(begin, len(begin) // 4000 + 1):
            at = part[:, None] + np.arange(self.samples)
            power.append(np.abs(np.where((at >= 0) & (at < len(x)), x[np.clip(at, 0, len(x) - 1)], 0.0) @ turn) ** 2)
        power = np.concatenate(power)
        # delays at which the tones follow the plan
        order, hops, flip = self._plan(n)
        step, two = np.arange(0, 2 * n, 2)[:, None], 2 * hops[:, None] + [0, 1]
        strength = np.array([power[step + k, two].sum() for k in range(2 * most + 1)])
        usual = np.median(strength)
        strength = np.where(strength > (1 + 4 / math.sqrt(2 * n)) * usual, strength - usual, 0.0)
        if not strength.any():
            strength[most] = 1.0                                                         # nothing stands out: the strongest place of the sweep alone
        both = sum(strength[k] * power[step + k, two] for k in np.nonzero(strength > 0.05 * strength.max())[0])
        # tones in a fade or in a loud place count for less
        noise = np.bincount(hops, both.min(1), self.pairs) / np.maximum(np.bincount(hops, minlength=self.pairs), 1)
        soft = np.empty(n)
        soft[order] = (both[:, 1] - both[:, 0]) / (both.sum(1) + 2 * noise[hops] + 1e-300) * (1 - 2 * flip)
        return np.packbits(_decode(soft)).tobytes()
