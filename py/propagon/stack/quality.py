"""How good a connection is for the people who use it.

Models of the ITU-T turn what the network does (delay, loss, bit rate,
waiting time) into a mean opinion score (MOS), the average mark that a group
of people would give: 5 excellent, 4 good, 3 fair, 2 poor, 1 bad.

* :func:`call_quality`: telephone calls, the E-model (G.107 for narrowband,
  G.107.1 for wideband and G.107.2 for fullband speech) with the codec values
  of G.113;
* :func:`web_quality`: waiting for a web page (G.1030);
* :func:`gaming_quality`: games that run in the cloud (G.1072).

:class:`JitterBuffer` decides when a phone plays the frames of a call.
"""
from __future__ import annotations

import math
from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass

import numpy as np

__all__ = ["CODECS", "Codec", "JitterBuffer", "burst_ratio", "call_quality", "gaming_quality", "web_quality"]

# rating without impairments, its scale, and the constant of the loss term (G.107, G.107.1, G.107.2)
_BANDS = {"NB": (93.2, 1.0, 95.0), "WB": (129.0, 1.29, 95.0), "FB": (148.0, 1.48, 132.0)}


@dataclass(frozen=True)
class Codec:
    """A speech codec. ``rate`` (bit/s); ``band``: ``"NB"`` (300-3400 Hz),
    ``"WB"`` (50-7000 Hz) or ``"FB"`` (fullband scale); ``ie``, ``bpl`` and
    ``brf``: equipment impairment, robustness against lost packets and against
    bursts of losses (G.113; None: not known); ``frame`` and ``look_ahead``
    (s); ``payload`` and ``sid``: bytes in an RTP packet with speech and with
    a description of the silence."""
    name: str
    rate: float
    band: str
    ie: float
    bpl: float
    brf: float | None = None
    frame: float = 0.020
    look_ahead: float = 0.0
    payload: int = 0
    sid: int = 7

    @property
    def delay(self) -> float:
        """Time (s) that coding takes: two frames and the look-ahead
        (G.114 Clause A.2.3), one of them until the packet is complete."""
        return 2 * self.frame + self.look_ahead


def _codecs() -> dict:
    """Impairments: G.113 Tables I.4, IV.4 and V.3; payloads: TS 26.114 Annex K
    (bandwidth-efficient mode) and, for EVS, the compact format, which is the
    bit rate alone; look-ahead: G.114 Table I.1, TS 26.190 (5 ms), TS 26.445
    (32 ms in all)."""
    out = [Codec("AMR 12.2", 12.2e3, "NB", 5, 10.0, payload=32)]
    out += [Codec(f"AMR-WB {r}", r * 1e3, "WB", ie, bpl, look_ahead=0.005, payload=n)
            for r, ie, bpl, n in ((12.65, 20, 4.3, 33), (23.05, 8, 4.6, 59), (23.85, 10, 4.9, 61))]
    out += [Codec(f"EVS {r}", r * 1e3, "FB", ie, bpl, brf, look_ahead=0.012, payload=round(r * 20 / 8), sid=6)
            for r, ie, bpl, brf in ((9.6, 22.7, 13.0, None), (13.2, 17.1, 11.7, 3.28), (16.4, 10.8, 10.3, None),
                                    (24.4, 7.2, 11.4, None), (32, 8.7, 9.3, None), (48, 10.2, 9.6, None))]
    return {c.name: c for c in out}


CODECS = _codecs()


def _mos(x: float) -> float:
    """MOS from a rating between 0 and 100 (G.107 Annex B)."""
    if x <= 0:
        return 1.0
    return 4.5 if x >= 100 else max(1.0, 1 + 0.035 * x + x * (x - 60) * (100 - x) * 7e-6)


def call_quality(delay: float, loss: float = 0.0, codec: str | Codec = "EVS 13.2", burst: float = 1.0,
                 users: str = "default", scale: str | None = None) -> dict:
    """Quality of a conversation by the E-model: ``r``, the rating, and
    ``mos``.

    ``delay``: from mouth to ear (s), without echo; ``loss``: share of the
    speech packets that are missing when they should be played; ``codec``: a
    name in :data:`CODECS` or a :class:`Codec`; ``burst``: burst ratio of the
    losses (:func:`burst_ratio`), used where G.113 has a value for the codec;
    ``users``: sensitivity to delay, ``"default"``, ``"medium"`` or
    ``"low"``; ``scale``: rate on the scale of another band. A telephone call
    that is good among telephone calls is not good among calls with full
    audio bandwidth, so compare codecs on the same scale (``"FB"``). All
    other parameters of the model have their default values."""
    c = codec if isinstance(codec, Codec) else CODECS[codec]
    best, own, top = _BANDS[c.band]
    unit = _BANDS[scale or c.band][1]
    if unit < own:
        raise ValueError(f"the {scale} scale is too narrow for a {c.band} codec")
    lost = p = 100.0 * loss
    if c.brf is not None and burst > 1 and p > 0:                     # G.107.2 Eq. 7-10
        lost = p + (burst - 1) / c.brf
    ie = min(c.ie + (top - c.ie) * lost / (p + c.bpl), top) if p > 0 else c.ie
    s, least = {"default": (1.0, 0.100), "medium": (0.55, 0.120), "low": (0.4, 0.150)}[users]
    slow = 0.0
    if delay > least:                                                 # G.107 Eq. 7-27
        x, k = math.log2(delay / least), 6 * s
        slow = 25 * ((1 + x ** k) ** (1 / k) - 3 * (1 + (x / 3) ** k) ** (1 / k) + 2)
    r = best - ie - unit * slow                                       # one scale for all bands (G.113 Appendices IV, V)
    return dict(r=max(r, 0.0), mos=_mos(r / unit), impairment=dict(codec=ie, delay=unit * slow))


def burst_ratio(lost) -> float:
    """Mean length of the bursts in a series of lost (True) and received
    packets over the length expected if they were lost independently
    (G.107 Clause 7.5)."""
    x = np.asarray(lost, bool)
    if not x.any() or x.all():
        return 1.0
    bursts = int(np.count_nonzero(x[1:] & ~x[:-1]) + x[0])
    return max(1.0, float(x.sum() / bursts * (1 - x.mean())))


def web_quality(waiting: float, longest: float = 6.0) -> float:
    """MOS of a web page that took ``waiting`` seconds, from the click to the
    end of the download (G.1030 Eq. II-9). ``longest``: the time after which
    the user would give up, 6 s with a fast connection, 15 s with a medium
    and 60 s with a slow one in the experiments behind the model."""
    least = 0.005 * longest + 0.24
    return float(min(5.0, max(1.0, 4 / math.log(least / longest) * math.log(max(waiting, 1e-9) / least) + 5)))


# G.1072 (01/2020) with Corrigendum 1, Tables 3 to 6: by complexity and by sensitivity
_GAME_VIDEO = {
    "low": (52.5052, -28.017, -2.68405, 5.46648, 12.4214, -28.0192, 0.215799, 19.7092, 3358.31, 28.3699, 0.0234973,
            0.0016474, 0.0895914),
    "medium": (37.9882, -13.7208, 8.57837, 3.26581, 6.83276, -127.997, 0.479595, 0.612879, 0.00139396, 56.2893,
               0.0047567, 0.0581327, 2.38014),
    "high": (47.7463, -12.07, 9.05168, 3.41919, 7.62306, -167.838, 0.0760333, 1.57176, 3.68596, 74.0571, 0.00406,
             2.58892e-08, 0.868407)}
_GAME_FRAMES = {"low": ((29.13, 0.01344, -1.283, 6.724), (23.43, 0.008574, -0.9253, 5.855)),
                "high": ((47.03, 0.01747, -1.823, 10.7), (54.71, 0.02589, -2.485, 9.306))}
_GAME_DELAY = {"low": (47.97, 2.097, 0.01073, -4.567), "high": (90.0, 1.191, 0.009775, -18.73)}


def gaming_quality(rate: float, delay: float, frame_rate: float = 60, shown: float | None = None, loss: float = 0.0,
                   size: tuple = (1920, 1080), complexity: str = "high", frames: str = "high",
                   speed: str = "high") -> dict:
    """Quality of a game in the cloud (G.1072 with Corrigendum 1): ``r``, the
    rating from 0 to 100, and ``mos``.

    ``rate``: of the video (bit/s); ``delay``: of the network, there and back
    (s); ``frame_rate``: of the encoder; ``shown``: complete frames per second
    that arrive. Without it the model estimates them from ``loss``, the share
    of lost packets. The player repeats the last frame when one is damaged.
    ``size``: pixels; ``complexity`` of the pictures, sensitivity to missing
    ``frames`` and to delay (``speed``): ``"low"``, ``"high"`` or, for the
    complexity, ``"medium"``; the defaults are the default mode of the
    model, for games that ask most of a network."""
    a1, a2, a3, a4, a31, a32, a33 = _GAME_VIDEO[complexity][:7]
    mbps = rate / 1e6
    bpp = rate / (size[0] * size[1] * frame_rate)
    coding = a1 * math.exp(a2 * bpp) + a3 * (a31 * math.exp(a32 * bpp) + a33) + a4
    ms, p = 1e3 * delay, 100 * loss
    if shown is None:                                                 # Eq. 12
        shown = frame_rate if ms < 16 else frame_rate * math.exp(
            -(0.08526 + 0.00073 * frame_rate + 1.425e-4 * mbps * frame_rate) * (0.09656 * ms - 1.5) * p)
    missing = 100 * max(frame_rate - shown, 0.0) / frame_rate
    smooth, control = (d[0] + d[1] * frame_rate ** 2 + d[2] * frame_rate + d[3] * math.log(missing + 1)
                       for d in _GAME_FRAMES[frames])
    f1, f2, f3, f4 = _GAME_DELAY[speed]
    late = f1 / (1 + math.exp(f2 - f3 * ms)) + f4
    r = 100 - 0.788 * coding - 0.227 * smooth - 0.625 * control - 0.848 * late
    mos = 1.3 if r <= 0 else 4.64 if r >= 100 else 1 + 0.0334 * r + r * (r - 60) * (100 - r) * 7e-6
    return dict(r=min(max(r, 0.0), 100.0), mos=mos,
                impairment=dict(coding=coding, smoothness=smooth, control=control, delay=late))


@dataclass
class JitterBuffer:
    """When a phone plays the frames of a call (Propagon's own rule; it meets
    the requirements of TS 26.114 Clause 8.2.3).

    The delay between sending and playing follows the delays of the last
    ``window`` frames, so that a share of ``late`` of them would have come too
    late, with a ``margin`` (s) on top. Per frame it may grow by ``stretch``
    and shrink by ``squeeze`` seconds. The first frame waits ``first``
    seconds."""
    window: int = 250
    late: float = 0.005
    margin: float = 0.004
    stretch: float = 0.020
    squeeze: float = 0.001
    first: float = 0.060

    def play(self, sent, arrived) -> np.ndarray:
        """Playing times (s) of frames that were sent at ``sent`` (rising) and
        arrived at ``arrived`` (NaN: lost). A frame that arrives after its
        playing time is too late. NaN before the first frame has arrived."""
        t, a = np.asarray(sent, float), np.asarray(arrived, float)
        out = np.full(len(t), np.nan)
        order = [int(j) for j in np.argsort(a, kind="stable") if a[j] == a[j]]
        if not order:
            return out
        k, begin = 0, order[0]
        wait = float(a[begin] - t[begin]) + self.first
        recent: deque = deque()                                       # delays in the order of arrival, and sorted
        ranked: list = []
        for i in range(begin, len(t)):
            while k < len(order) and a[order[k]] <= t[i] + wait:
                d = float(a[order[k]] - t[order[k]])
                recent.append(d)
                insort(ranked, d)
                k += 1
                if len(recent) > self.window:
                    ranked.pop(bisect_left(ranked, recent.popleft()))
            aim = max(ranked[math.ceil((1 - self.late) * len(ranked)) - 1], recent[-1]) + self.margin
            wait += min(max(aim - wait, -self.squeeze), self.stretch)
            out[i] = t[i] + wait
        return out
