"""Complete links: radiating cables, coils in a row, a call through the rock, and how far a buried sensor reaches."""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .earth import MU0, Earth, Loop
from .ground import magnetic_noise

__all__ = ["Cable", "Call", "call", "chain_loss", "reach", "roof_loss", "noise_below"]


@dataclasses.dataclass(frozen=True)
class Cable:
    """A radiating cable ("leaky feeder") along a tunnel, with the two numbers of its data sheet: ``attenuation`` (dB per
    100 m) and ``coupling`` (dB between the power in the cable and a mobile antenna 2 m away).

    The loss is the sum of both (Recommendation ITU-R M.1075, 3.1.1). ``radiating=True``: slots spaced like a
    wavelength, whose wave thins out by 3 dB when the distance doubles; ``False``: a cable with small holes or a loose braid,
    whose field reaches the antenna over bumps and brackets and hardly depends on the distance in a tunnel (2.3.1).
    The Recommendation counts with 60 to 90 dB for the coupling, and with fading of 20 dB over short distances."""

    attenuation: float
    coupling: float
    radiating: bool = True

    def loss(self, along, away=2.0):
        """Median loss (dB) after ``along`` metres of cable, for an antenna ``away`` metres from it."""
        side = 10 * np.log10(np.asarray(away, float) / 2.0) if self.radiating else 0.0
        return self.attenuation * np.asarray(along, float) / 100 + self.coupling + side

    def reach(self, allowed: float, away: float = 2.0, covered: float = 0.95) -> float:
        """Longest cable (m) with at most ``allowed`` dB between the ends of the link at the share ``covered`` of all
        places, with Rayleigh fading around the median."""
        fade = 10 * math.log10(math.log(2) / -math.log(covered))
        return max(0.0, (allowed - fade - float(self.loss(0.0, away))) / self.attenuation * 100)


def chain_loss(earth: Earth, fc: float, coils) -> float:
    """Loss (dB) from the power fed into the first coil of a row to the most that the last can hand on, with all coils in
    between tuned to ``fc`` and left alone: a "waveguide" of coils in the soil. Every coil feels every other one."""
    n = len(coils)
    if n < 2:
        raise ValueError("a link needs two coils")
    Z = np.diag([complex(earth.ohms(fc, c)) for c in coils])
    for i in range(n):
        for j in range(i):
            Z[i, j] = Z[j, i] = -earth.coupling(fc, coils[j], coils[i])
    ends = [0, n - 1]
    if n > 2:                                                          # the coils in between carry the currents they like
        mid = list(range(1, n - 1))
        Z = Z[np.ix_(ends, ends)] - Z[np.ix_(ends, mid)] @ np.linalg.solve(Z[np.ix_(mid, mid)], Z[np.ix_(mid, ends)])
    x = abs(Z[0, 1] * Z[1, 0])                                         # both ends matched: the largest gain of a passive two-port
    k = (2 * Z[0, 0].real * Z[1, 1].real - (Z[0, 1] * Z[1, 0]).real) / x
    return float(-10 * np.log10(1 / (k + math.sqrt(max(k * k - 1, 0.0)))))


def noise_below(earth: Earth, fc: float, z: float) -> float:
    """What is left of the level magnetic noise field of the surface at height ``z`` (negative under ground), as a factor.
    The waves of far storms turn almost straight down into the ground."""
    if z >= 0:
        return 1.0
    eps = earth.permittivity(fc)
    k0 = 2 * math.pi * fc * math.sqrt(MU0 / (4e-7 * math.pi)) / 299792458.0
    q = [k0 * np.sqrt(e + 0j) for e in eps]
    q = [-v if v.imag > 0 else v for v in q]
    n, H, bot = len(eps), 1.0 + 0j, np.r_[-earth.depths, -np.inf]
    down = [0j] * n                                                    # reflection of H at the lower border of each layer
    for i in range(n - 2, 0, -1):
        t = bot[i] - bot[i + 1]
        r = down[i + 1] * np.exp(-2j * q[i + 1] * t) if np.isfinite(t) else 0.0
        y = (1 - r) / (1 + r) / q[i + 1] * q[i]                        # wave resistance over that of layer i
        down[i] = (1 - y) / (1 + y)
    for i in range(1, n):
        t = bot[i - 1] - bot[i]
        r = down[i] * np.exp(-2j * q[i] * t) if np.isfinite(t) else 0.0
        if z > bot[i]:
            d = bot[i - 1] - z
            back = down[i] * np.exp(-1j * q[i] * (2 * t - d)) if np.isfinite(t) else 0.0
            return float(abs(H * (np.exp(-1j * q[i] * d) + back) / (1 + r)))
        H = H * np.exp(-1j * q[i] * t) * (1 + down[i]) / (1 + r)
    raise AssertionError


@dataclasses.dataclass
class Call:
    """Result of :func:`call`: per frequency ``fc`` (Hz) the magnetic ``field`` (A/m, effective value) when the coil gets its
    whole ``power`` (W) there, the ``noise`` (A/m in 1 Hz), and ``quality``, their ratio in dB in 1 Hz."""

    fc: np.ndarray
    field: np.ndarray
    noise: np.ndarray
    power: float
    ohms: np.ndarray
    henry: float

    @property
    def quality(self) -> np.ndarray:
        return 20 * np.log10(self.field / self.noise)

    @property
    def best(self) -> float:
        """Frequency (Hz) with the best quality."""
        return float(self.fc[np.argmax(self.quality)])

    def rate(self, tuned: bool = True) -> float:
        """Most bits per second that any modulation could carry (Shannon), the power spread over the frequencies in the best
        way. ``tuned``: the coil has a capacitor for its :attr:`best` frequency, and the amplifier fits its resistance.
        Then the coil itself is the bottleneck, since it takes little power away from its own frequency. ``False``: an
        amplifier that drives the coil equally well at all frequencies. Real sets reach a part of either."""
        g = (self.field / self.noise) ** 2 / self.power                # per watt in 1 Hz
        if tuned:
            f0 = self.best
            x = np.geomspace(1e-7, 1, 400)
            f = np.unique(np.clip(np.r_[f0 - f0 * x, f0, f0 * (1 + 20 * x)], self.fc[0], self.fc[-1]))
            r = np.interp(f, self.fc, self.ohms)
            off = 2 * math.pi * self.henry * (f - f0 * f0 / f)
            g = np.exp(np.interp(np.log(f), np.log(self.fc), np.log(g))) / (1 + (off / (2 * r)) ** 2)
        else:
            f = self.fc
        w = np.r_[f[1] - f[0], f[2:] - f[:-2], f[-1] - f[-2]] / 2
        low, high = 0.0, self.power / w.max() + np.max(1 / g)
        while np.sum(w * np.maximum(high - 1 / g, 0)) < self.power:
            high *= 2
        for _ in range(200):                                           # water-filling
            mid = (low + high) / 2
            low, high = (mid, high) if np.sum(w * np.maximum(mid - 1 / g, 0)) < self.power else (low, mid)
        return float(np.sum(w * np.log2(1 + g * np.maximum(high - 1 / g, 0))))


def call(earth: Earth, tx: Loop, rx, power: float = 10.0, fc=None, lightning: float = 0.5, place="quiet", axis=(0, 0, 1),
         receiver: float = 5e-15) -> Call:
    """A call through the rock at audio frequencies: the coil ``tx`` with ``power`` watts, heard at ``rx`` = ``(x, y, z)``.

    Received is the magnetic field along ``axis``, against the noise of lightning and machines (:func:`magnetic_noise`),
    weakened by the rock when ``rx`` is under ground, and the noise of the ``receiver`` itself (tesla in 1 Hz). The whole noise
    field counts, also for an upright ``axis``, which on even ground picks up less of it: the result is on the safe side."""
    fc = np.geomspace(100.0, 100e3, 49) if fc is None else np.atleast_1d(np.asarray(fc, float))
    rx, n = np.asarray(rx, float), np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.asarray(tx.axis, float) / np.linalg.norm(tx.axis)
    wide = abs(a[2]) > 0.999 and earth.layer(tx.position[2]) != earth.layer(rx[2])
    field, noise, ohms = np.zeros(len(fc)), np.zeros(len(fc)), np.zeros(len(fc))
    for i, f in enumerate(fc):
        ohms[i] = earth.ohms(f, tx)
        amp = math.sqrt(power / ohms[i])                               # effective current
        _, H = earth.field(f, tx.position, [rx], magnetic=a * tx.area * amp, loop=tx.radius if wide else 0.0)
        field[i] = abs(H[0] @ n)
        noise[i] = math.hypot(float(magnetic_noise(f, lightning, place)) * noise_below(earth, f, rx[2]), receiver / MU0)
    return Call(fc, field, noise, float(power), ohms, tx.henry)


def reach(earth: Earth, fc: float, depth: float, allowed: float, height: float = 2.0, tx_axis=(0, 0, 1), rx_axis=(0, 0, 1),
          farthest: float = 20e3) -> float:
    """Distance (m) over which a radio ``depth`` metres under the surface is heard at ``height`` metres above it (or
    under it, negative) with at most ``allowed`` dB of loss between antennas without gain. Zero if not even close by.

    Exact up to at least 150 wavelengths; from there on the wave runs along the ground and loses 12 dB each time the
    distance doubles, on flat and open land."""
    wave = 299792458.0 / fc
    far = min(farthest, max(150 * wave, 40 * (abs(height) + abs(depth)), 6 * height ** 2 / wave))
    d = np.geomspace(min(0.3, far / 10), far, 60)
    rx = np.c_[d, 0 * d, np.full(len(d), float(height))]
    loss = earth.loss(fc, (0, 0, -abs(depth)), rx, tx_axis, rx_axis)
    ok = np.nonzero(loss <= allowed)[0]
    if not len(ok):
        return 0.0
    i = int(ok[-1])
    if i == len(d) - 1:
        return float(min(farthest, far * 10 ** ((allowed - loss[-1]) / 40)))
    return float(d[i] * (d[i + 1] / d[i]) ** ((allowed - loss[i]) / (loss[i + 1] - loss[i])))


def roof_loss(fc: float, rock, thickness: float) -> float:
    """Loss (dB) of a wave that goes straight up through a roof of ``rock`` of this ``thickness`` (m): what it loses on the
    way, and at the two faces; waves that go to and fro in the rock are left out. Add it to the loss in free space."""
    from .ground import loss_per_metre
    from .line import _permittivity
    n = np.sqrt(_permittivity(rock, fc) + 0j)
    return float(loss_per_metre(rock, fc) * thickness - 20 * math.log10(abs(4 * n / (1 + n) ** 2)))
