"""Propagon channels as channel models of NeoRadium (3.3).

:func:`neoradium_channel` returns an object of NeoRadium's own ``ChannelModel``
class whose path gains and delays come from Propagon, so NeoRadium's 5G NR
transmitters, receivers and channel estimators run on 3GPP, ray-traced, stored
or imported channels, also along a user's trajectory::

    from neoradium import Carrier
    bwp = Carrier(startRb=0, numRbs=25, spacing=30).curBwp
    channel = neoradium_channel(ch, bwp)               # a propagon.Channel
    received = channel.applyToSignal(waveform)
    channel.goNext()                                   # next slot

NeoRadium is an InterDigital product with a licence of its own, which limits
what it may be used for. Propagon does not contain, install or change it: install
it yourself and check that its licence allows your use.
"""
from __future__ import annotations

import numpy as np

__all__ = ["neoradium_channel"]


class _Track:
    """Gains and delays over time of one channel, or of channels that follow
    each other every ``interval`` seconds."""

    def __init__(self, channels, interval):
        self.channels = [channels] if hasattr(channels, "coeff") else list(channels)
        if not self.channels:
            raise ValueError("give at least one channel")
        if len({c.coeff.shape[1:3] for c in self.channels}) > 1 or len({float(c.fc) for c in self.channels}) > 1:
            raise ValueError("all channels need the same antennas and carrier")
        if len(self.channels) > 1 and not (interval and interval > 0):
            raise ValueError("several channels need interval, the time in seconds between them")
        self.interval = interval

    def at(self, t):
        """Channel in use at time ``t`` (s) and the time at which it started."""
        if len(self.channels) == 1:
            return self.channels[0], 0.0
        k = min(int(t / self.interval + 1e-9), len(self.channels) - 1)
        return self.channels[k], k * self.interval


def _interpolate(times, values, t):
    """Linear interpolation over the first axis, held at both ends."""
    if len(values) == 1:
        return np.repeat(values, len(t), axis=0)
    pos = np.interp(t, times, np.arange(len(times)))
    i = np.minimum(pos.astype(int), len(times) - 2)
    w = (pos - i).reshape((-1,) + (1,) * (values.ndim - 1))
    return (1 - w) * values[i] + w * values[i + 1]


def neoradium_channel(channels, bwp, interval: float | None = None, **kwargs):
    """A NeoRadium ``ChannelModel`` with the paths of Propagon channels.

    ``channels``: one :class:`~propagon.Channel`, whose snapshots (``times``) give the
    fading, or a list of them for points of a trajectory that the user reaches every
    ``interval`` seconds. ``bwp``: NeoRadium's bandwidth part. Gains are interpolated
    linearly between snapshots and held after the last one; delays are updated
    every slot, relative to the earliest path.

    Other arguments go to NeoRadium's ``ChannelModel``. Its ``normalizeGains``
    (on by default) scales every channel to unit mean power; with
    ``normalizeGains=False, normalizeOutput=False`` the path loss stays in.
    A link without paths is a total blockage: NeoRadium then returns zeros."""
    try:
        from neoradium.channelmodel import ChannelModel
    except ImportError as e:
        raise ImportError("this needs NeoRadium, which has its own licence: see "
                          "https://github.com/InterDigitalInc/NeoRadium") from e
    track = _Track(channels, interval)

    class PropagonChannel(ChannelModel):
        def __init__(self):
            super().__init__(bwp, **{"carrierFreq": float(track.channels[0].fc), "dopplerShift": 0, **kwargs})
            self.restart()

        def _now(self):
            return track.at(self.curSlotStart / self.sampleRate)

        @property
        def nrNt(self):
            return track.channels[0].coeff.shape[1:3]

        @property
        def totalBlockage(self):
            c, _ = self._now()
            return c.n_paths == 0 or not np.any(c.coeff)

        @property
        def pathDelays(self):                     # nanoseconds
            c, start = self._now()
            t = self.curSlotStart / self.sampleRate - start
            tau = _interpolate(np.ravel(c.times), np.asarray(c.delays, float), np.array([t]))[0]
            used = np.any(c.coeff, axis=(0, 1, 2))
            return np.maximum(tau - tau[used].min(), 0.0) * used * 1e9

        @property
        def pathPowers(self):                     # dB, mean over antennas and snapshots
            c, _ = self._now()
            return 10 * np.log10(np.maximum(np.mean(np.abs(c.coeff) ** 2, axis=(0, 1, 2)), 1e-300))

        def getPathGains(self):                   # symbols x receive x transmit antennas x paths
            c, start = self._now()
            return _interpolate(np.ravel(c.times), np.asarray(c.coeff, complex),
                                self.chanGainSamples / self.sampleRate - start)

    return PropagonChannel()
