"""Moving sea surface and moving ends: how a sound channel changes from moment to moment, and a sound played through it.

A reflection at the surface is not one point. Every place on the waves sends some sound on, and where the slopes are steep enough these places lie far
around the point of the mirror. For every reflection we add up all places along the line of the link (Kirchhoff's integral, in the slice of the
link), with the surface as it is at that moment, and divide by the same sum over a flat sea. On average over time the wave that is left is
weaker by ``exp(-2 (k s sin g)^2)`` with the standard deviation ``s`` of the height and the grazing angle ``g``; the rest is spread in
delay and in frequency.

Limits: waves that run across the link only lift and tilt it, no shadows behind wave crests (angles below about 3 degrees in a rough sea), no bubbles
other than the mean loss, and the reflections of one path do not bend each other.
"""
from __future__ import annotations

import math

import numpy as np

from .waves import Waves

__all__ = ["moving", "play"]


def _sinc(at, taps=8):
    """First step and weights (places, taps) for values between regular steps: a sinc in a Kaiser window. Its error is at most
    0.1 % for up to a quarter of a turn per step."""
    first = np.floor(at).astype(int) - taps // 2 + 1
    x = (at - first)[:, None] - np.arange(taps)
    w = np.sinc(x) * np.i0(6 * np.sqrt(np.maximum(1 - (2 * x / taps) ** 2, 0)))
    return first, w / w.sum(1, keepdims=True)


class _Surface:
    """The moving surface along the link on a fine grid, by a Fourier transform: the wave numbers are moved to the nearest of a long period.
    Waves with a wave number above ``shortest`` in rad/m are left out."""

    def __init__(self, waves, direction, distance, shortest=np.inf):
        use = waves.k <= shortest
        self.k, self.omega, self.amplitude, self.phase = waves.k[use], waves.omega[use], waves.amplitude[use], waves.phase[use]
        long = waves.k[np.argmax(waves.amplitude)]                                       # of the strongest wave
        period = max(1.01 * distance, 60 / long)
        self.size = 2 ** int(math.ceil(math.log2(max(period * self.k.max(initial=0) * 5 / (2 * np.pi), 64))))
        self.step = period / self.size
        self.keep = min(int(distance / self.step) + 2, self.size)
        bins = np.round(self.k * np.cos(waves.angle[use] - math.radians(direction)) * period / (2 * np.pi)).astype(int)
        self.bin, self.back = np.abs(bins), np.where(bins < 0, -1.0, 1.0)                # a wave that comes back is the mirror of one that goes
        self.slope = math.sqrt(float(np.sum((self.amplitude * self.k) ** 2)) / 2)

    def __call__(self, time):
        turn, half = self.phase - self.omega * time, self.size // 2 + 1
        re, im = self.amplitude * np.cos(turn), self.amplitude * np.sin(turn) * self.back
        spec = np.bincount(self.bin, re, half) + 1j * np.bincount(self.bin, im, half)
        spec[0] *= 2
        return np.fft.irfft(spec, self.size)[:self.keep] * (self.size / 2)


def _factors(paths, f, times, waves, direction, strength=None):
    """Factor of the surface on every path (times, paths, frequencies). ``strength``: of the paths, over that of the strongest one; those 40 dB
    below it keep their factor over a flat sea, which saves most of the time."""
    out = np.ones((len(times), len(paths), len(f)), complex)
    k = 2 * np.pi * f / paths.sea.surface_speed
    surface = _Surface(waves, direction, paths.distance, 2 * k.max())                    # shorter waves send no sound on
    if not len(surface.k):                                                               # to so long a wave this sea is flat
        return out
    parts, base, lift, bent, place, total = [], [], [], [], [], 0
    for p in range(len(paths)):
        if strength is not None and strength[p] < 0.01:
            continue
        n = int(paths.tops[p])
        for m in range(n):
            g, x0 = max(paths.top_angles[p, m], 1e-3), paths.top_range[p, m]
            # the ends of the straight parts before and after, as seen from the surface
            a = max((x0 - paths.top_range[p, m - 1]) / 2 if m else x0, 1e-2)
            b = max((paths.top_range[p, m + 1] - x0) / 2 if m + 1 < n else paths.distance - x0, 1e-2)
            za, zb = a * math.tan(g), b * math.tan(g)
            # the part of the sea that counts: places whose way is less than 12.5 turns longer, and those where a wave is steep enough to be a mirror
            t = np.linspace(-0.98 * a, 0.98 * b, 2000)
            r1, r2 = np.hypot(a + t, za), np.hypot(b - t, zb)
            longer = r1 + r2 - math.hypot(a + b, za + zb)
            tilt = np.abs(np.arctan2(za, a + t) - np.arctan2(zb, b - t)) / 2
            use = np.nonzero((k.min() * longer < 25 * math.pi) | (tilt < 4 * surface.slope))[0]
            low, high = t[use[0]] if len(use) else -1e-3 * a, t[use[-1]] if len(use) else 1e-3 * b
            low, high = min(low, -1e-3 * a), max(high, 1e-3 * b)
            t = np.linspace(low, high, 400)
            r1, r2 = np.hypot(a + t, za), np.hypot(b - t, zb)
            rate = k.max() * (np.abs((a + t) / r1 - (b - t) / r2) + 2.5 * surface.slope * (za / r1 + zb / r2))
            turns = float(np.sum((rate[1:] + rate[:-1]) / 2 * np.diff(t)))
            count = int(max(200, min(turns / 1.2, 5000), turns / 2))                     # at most 2 rad from one place to the next
            total += count
            if total * len(f) > 2e7:
                raise ValueError("too many places on the waves for this distance and these frequencies: use fewer, or SoundPaths.gains for the mean")
            x = np.linspace(low, high, count)
            edge = np.clip(np.minimum((x - low) / max(-low, 1e-9), (high - x) / max(high, 1e-9)) / 0.25, 0, 1)
            fade = np.sin(np.pi / 2 * edge) ** 2                                         # no hard ends
            r1, r2 = np.hypot(a + x, za), np.hypot(b - x, zb)
            flat = r1 + r2 - (r1 + r2).min()
            w = fade * (za / r1 + zb / r2) / np.sqrt(r1 * r2)
            w = w * np.exp(-1j * np.outer(k, flat))                                      # (frequencies, places)
            base.append((w / w.sum(1, keepdims=True)).astype(np.complex64))
            lift.append((za / r1 + zb / r2).astype(np.float32))
            bent.append(((za ** 2 / r1 ** 3 - 1 / r1 + zb ** 2 / r2 ** 3 - 1 / r2) / 2).astype(np.float32))
            place.append((x0 + x) / surface.step)
            parts.append((p, slice(total - count, total)))
    if not parts:
        return out
    base, lift, bent, place = np.concatenate(base, 1), np.concatenate(lift), np.concatenate(bent), np.concatenate(place)
    left = np.clip(place.astype(int), 0, surface.keep - 2)
    part, top = (place - left).astype(np.float32), 3 * waves.height / 4 if waves.height else 1e9

    def heights(time):
        whole = np.clip(surface(time), -top, top).astype(np.float32)
        return whole[left] * (1 - part) + whole[left + 1] * part

    # the waves are slow: with many moments, their heights are found between fewer
    order, start, often = np.argsort(times), times.min(), 4 * surface.omega.max(initial=0) / (2 * np.pi)
    few = (times.max() - start) * often + 8 < len(times)
    first, weight = _sinc((times - start) * often + 4) if few else (None, None)
    rows, size = {}, max(1, int(4e6 // total))
    for c in range(0, len(times), size):
        now = order[c:c + size]
        if few:
            low, high = first[now].min(), first[now].max() + weight.shape[1]
            rows = {i: rows[i] if i in rows else heights(start + (i - 4) / often) for i in range(low, high)}
            mix = np.zeros((len(now), high - low), np.float32)
            np.put_along_axis(mix, (first[now] - low)[:, None] + np.arange(weight.shape[1]), weight[now].astype(np.float32), 1)
            up = mix @ np.stack(list(rows.values()))
        else:
            up = np.stack([heights(t) for t in times[now]])
        longer = up * lift - up ** 2 * bent                                              # up: a longer way through the water
        for j in range(len(f)):
            turn = np.float32(k[j]) * longer
            re, im = np.cos(turn), np.sin(turn)
            for p, s in parts:
                a, b = base[j, s].real, base[j, s].imag
                out[now, p, j] *= re[:, s] @ a + im[:, s] @ b + 1j * (re[:, s] @ b - im[:, s] @ a)
    return out


def _waves(sea, seed):
    if sea.wave_height <= 0:
        return None
    return Waves(max(sea.wind, 0.1), seed, height=sea.wave_height, depth=float(sea.bz.min()))


def moving(paths, fc, times, seed=0, source_velocity=(0.0, 0.0), receiver_velocity=(0.0, 0.0), direction: float = 0.0, absolute: bool = False):
    """Transfer function (times, frequencies) of a channel whose surface and ends move.

    ``times`` in s, short enough that the angles stay the same (the ends move much less than the depth). ``direction``: of the link from the wind, in
    degrees. ``absolute``: with the delay from the source; else delays count from the first path at time 0."""
    f, t = np.atleast_1d(np.asarray(fc, float)), np.atleast_1d(np.asarray(times, float))
    g = paths.gains(f, waves=False).T                                                    # (paths, frequencies)
    tau = paths.delay if absolute else paths.delay - paths.delay.min(initial=np.inf)
    shift = paths.doppler(source_velocity, receiver_velocity)
    waves = _waves(paths.sea, seed)
    out = np.zeros((len(t), len(f)), complex)
    turn = np.exp(-2j * np.pi * (tau[None, :, None] - shift[None, :, None] * t[:, None, None]) * f) * g
    if waves is not None and len(paths):
        turn = turn * _factors(paths, f, t, waves, direction)
    out = turn.sum(1)
    return out


def play(paths, signal, rate: float, fc: float | None = None, seed=0, source_velocity=(0.0, 0.0), receiver_velocity=(0.0, 0.0), direction: float = 0.0):
    """Send the real samples ``signal`` (``rate`` per second) through the channel. Pressure 1 m from the source goes in, pressure at the receiver
    comes out, from the moment the first path arrives, with the tail of the last one.

    Every path has its own delay, its loss over the frequency and its own stretch in time from the motion of the ends. The moving surface acts
    as at the middle frequency ``fc`` (default: where the power of the signal lies). Paths that bring less than a hundred millionth of the power
    of the strongest one are left out. Noise is not added, see :func:`propagon.ocean.noise_samples`."""
    if np.iscomplexobj(signal):
        raise ValueError("play takes the real samples of a sound: put a complex envelope on its carrier first")
    x = np.asarray(signal, float)
    n, begin = len(x), paths.delay.min(initial=np.inf)
    size = 2 ** int(math.ceil(math.log2(n + 4096)))
    spec, freq = np.fft.rfft(x, size), np.fft.rfftfreq(size, 1 / rate)
    power = np.abs(spec) ** 2
    if fc is None:
        fc = float((power * freq).sum() / max(power.sum(), 1e-300))
    knots = np.geomspace(max(freq[1], 10.0), freq[-1], 200)
    gains = paths.gains(knots, waves=False)                                                # (frequencies, paths)
    share = np.bincount(np.minimum(np.searchsorted(knots, freq), 199), power, 200) @ np.abs(gains) ** 2
    use = np.nonzero(share > 1e-8 * share.max(initial=0))[0]
    paths, gains = paths._pick(use), gains[:, use]
    tau, shift = paths.delay - begin, paths.doppler(source_velocity, receiver_velocity)
    y, over = np.zeros(n + int(math.ceil(tau.max(initial=0.0) * rate + np.abs(shift).max(initial=0.0) * n)) + 64), 4
    waves = _waves(paths.sea, seed) if len(paths) else None
    if waves is not None:                                                                  # ten steps per turn of the fastest strong path
        level = np.abs(paths.gains(np.array([fc]), waves=False)[0])
        level = level / level.max()
        fast = np.where(level > 0.03, np.sqrt(np.nansum(np.sin(paths.top_angles) ** 2, 1)), 0).max()
        often = max(20 * fc / paths.sea.surface_speed * fast * math.sqrt(float(np.sum((waves.amplitude * waves.omega) ** 2)) / 2), 20)
    late, start = np.argsort(tau), 0
    while start < len(late):                                                               # paths that arrive together: the waves of that time
        group = late[start:][tau[late[start:]] <= tau[late[start]] + n / rate]
        start += len(group)
        if waves is not None:
            t0, span = tau[group[0]], tau[group[-1]] - tau[group[0]] + 1.01 * n / rate + 0.01
            coarse = np.arange(-4, math.ceil(span * often) + 6)
            slow = _factors(paths._pick(group), np.array([fc]), t0 + coarse / often, waves, direction, strength=level[group])[..., 0]
            first, weight = _sinc(np.arange(4, len(coarse) - 5, 1 / 16))                   # sixteen times finer, then straight lines
            slow = np.einsum("ij,ijk->ik", weight, slow[first[:, None] + np.arange(weight.shape[1])])
            coarse = t0 + np.arange(len(slow)) / 16 / often
        for q, p in enumerate(group):
            fine = np.zeros(over * size, complex)
            fine[:len(spec)] = spec * (np.interp(freq, knots, gains[:, p].real) + 1j * np.interp(freq, knots, gains[:, p].imag))
            fine[len(spec) - 1] *= 0.5
            z = np.fft.ifft(fine) * 2 * over                                               # the real part is the sound, without its delay
            t = np.arange(int(tau[p] * rate / (1 + shift[p])), min(int((tau[p] * rate + n + 64) / (1 + shift[p])) + 2, len(y)))
            at = (t * (1 + shift[p]) - tau[p] * rate) * over
            inside = (at >= 0) & (at < (n + 64) * over)
            t, at = t[inside], at[inside]
            i = np.floor(at).astype(int)
            u = at - i                                                                     # a cubic through four samples
            v = ((u + 1) * (u - 1) * (u - 2) / 2 * z[i] - (u + 1) * u * (u - 2) / 2 * z[i + 1] - u * (u - 1) * (u - 2) / 6 * z[i - 1]
                 + (u + 1) * u * (u - 1) / 6 * z[i + 2])
            y[t] += v.real if waves is None else (v * np.interp(t / rate, coarse, slow[:, q])).real
    return y
