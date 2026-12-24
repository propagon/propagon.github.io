"""A channel emulator in real time, made of a computer and a radio.

:class:`EmulatorBox` takes what comes in at the receivers of a radio, sends it
through a :class:`~propagon.hil.ChannelEmulator` and out at the transmitters,
always the same time later. Two devices with a cable to each side then hear
each other through a Propagon channel::

    link = ChannelEmulator(FadingSource("A", max_doppler=5), 7.68e6)
    with SoapyRadio("driver=uhd", 7.68e6, 2.45e9) as radio:
        print(EmulatorBox(radio, link).run(10.0))

The computer has to keep up: :func:`speed_test` tells how large the margin is,
and :class:`LiveRadio` is a radio without hardware that is as strict as a real
one, to try a program before there is a radio.

The delay of the box, a millisecond or more, is the price of doing this on a
computer. A measuring device does not mind, and neither do receivers of
one-way signals (broadcast, positioning, sensors). A running 5G link does: a
gNB expects the answer of a phone within microseconds of its slot. For 5G
software use the bridges of :mod:`propagon.hil.stacks`, where time waits.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..realtime import Lateness, WallClock
from .emulator import ChannelEmulator, FadingSource
from .radio import Radio, _rows

__all__ = ["BoxReport", "EmulatorBox", "LiveRadio", "speed_test"]


class LiveRadio(Radio):
    """A software radio in real time: a sample can be received once its time
    has come, and one that is handed over for sending after its time is lost
    and counted in ``late``, as in a real radio.

    ``source``: what its antennas hear: an array ``(n_rx, n)`` that repeats,
    a function ``f(first, n)``, or None for silence. The sent samples are kept
    in ``sent`` when ``keep`` is set. ``clock``: see
    :mod:`propagon.realtime`; ``buffer`` (s): a program that reads this much
    too late has lost samples, which ``overflows`` counts."""

    def __init__(self, source=None, sample_rate: float = 7.68e6, n_tx: int = 1, n_rx: int = 1, clock=None,
                 buffer: float = 0.1, keep: bool = False):
        if source is not None and not callable(source):
            x = np.atleast_2d(np.asarray(source)).astype(np.complex64)
            n_rx = x.shape[0]

            def source(first, n):
                return x[:, np.arange(first, first + n) % x.shape[1]]
        self.source, self.sample_rate = source, float(sample_rate)
        self.n_tx, self.n_rx = int(n_tx), int(n_rx)
        self.clock, self.buffer = clock or WallClock(), float(buffer)
        self.late = self.overflows = 0
        self._time, self._last, self._sent = None, 0, [] if keep else None

    def now(self):
        return int(self.clock.now() * self.sample_rate)

    def receive(self, n, at=None):
        if self._time is None:                                         # the receiver starts with the first call
            self._time = self.now()
        first = self._time if at is None else int(at)
        behind = self.now() - first - int(self.buffer * self.sample_rate)
        if at is None and behind > 0:                                  # the oldest samples were written over
            self.overflows += 1
            first += behind
        self.clock.wait_until((first + n) / self.sample_rate)
        self._time = first + int(n)
        x = np.zeros((self.n_rx, n), np.complex64) if self.source is None else self.source(first, int(n))
        return _rows(x, self.n_rx), first

    def transmit(self, x, at=None):
        x = _rows(x, self.n_tx)
        now = self.now()
        start = max(now, self._last) if at is None else int(at)
        lost = min(max(now - start, 0), x.shape[1])
        self.late += lost
        self._last = start + x.shape[1]
        if self._sent is not None and lost < x.shape[1]:
            self._sent.append((start + lost, x[:, lost:].copy()))
        return start

    @property
    def sent(self) -> np.ndarray:
        """Everything that left the antennas, from sample 0 on."""
        n = max((a + b.shape[1] for a, b in self._sent or []), default=0)
        x = np.zeros((self.n_tx, n), np.complex64)
        for a, b in self._sent or []:
            x[:, a:a + b.shape[1]] = b
        return x


@dataclass
class BoxReport:
    """How a run of an :class:`EmulatorBox` went. ``seconds`` of signal,
    ``blocks``, ``busy``: share of the time spent computing; ``margin``:
    seconds that the tightest block had left; ``late``: blocks that came too
    late; ``overflows``: times that received samples were lost."""
    seconds: float
    blocks: int
    busy: float
    margin: float
    late: int
    overflows: int
    lateness: Lateness = field(repr=False, default=None)

    @property
    def ok(self) -> bool:
        """Did every sample leave in time?"""
        return not (self.late or self.overflows)

    def __str__(self):
        return (f"{self.seconds:.2f} s in {self.blocks} blocks, {100 * self.busy:.0f} % of the time computing, "
                + (f"at least {self.margin * 1e3:.2f} ms to spare" if self.ok else
                   f"{self.late} blocks too late, samples lost {self.overflows} times"))


class EmulatorBox:
    """A real-time channel emulator around a ``radio``.

    ``links``: one :class:`~propagon.hil.ChannelEmulator`, or a list of
    ``(emulator, receivers, transmitters)`` with the numbers of the radio's
    antennas, for example one link down and one up. ``block``: samples that
    are worked on at a time; ``delay``: samples between the input and the
    output, four blocks without it. The delays of the channel and
    ``emulator.latency`` come on top."""

    def __init__(self, radio, links, block: int = 0, delay: int | None = None):
        self.radio = radio
        if isinstance(links, ChannelEmulator):
            links = [(links, range(links.n_tx), range(links.n_rx))]
        self.links = [(e, list(i), list(o)) for e, i, o in links]
        for e, i, o in self.links:
            if (len(i), len(o)) != (e.n_tx, e.n_rx):
                raise ValueError(f"the channel has {e.n_tx} inputs and {e.n_rx} outputs")
            if max(i) >= radio.n_rx or max(o) >= radio.n_tx:
                raise ValueError(f"the radio has {radio.n_rx} receivers and {radio.n_tx} transmitters")
            if abs(e.sample_rate - radio.sample_rate) > 1e-6 * radio.sample_rate:
                raise ValueError("the emulator and the radio need the same sample rate")
        self.block = int(block) or max(int(1e-3 * radio.sample_rate), 1024)
        self.delay = 4 * self.block if delay is None else int(delay)
        if self.delay <= self.block:
            raise ValueError("the delay must be longer than one block")

    def run(self, seconds: float) -> BoxReport:
        """Emulate for so many ``seconds``."""
        r, fs = self.radio, self.radio.sample_rate
        late = Lateness(0.0)
        blocks, busy, margin = max(round(seconds * fs / self.block), 1), 0.0, np.inf
        for e, _, _ in self.links:                                     # the first block must not pay for the start
            e.process(np.zeros((e.n_tx, self.block), np.complex64))
        lost = r.overflows if hasattr(r, "overflows") else 0
        start = r.now()
        for _ in range(blocks):
            x, first = r.receive(self.block)
            t = time.perf_counter()
            y = np.zeros((r.n_tx, self.block), np.complex64)
            for e, i, o in self.links:
                y[o] += e.process(x[i], at=first)
            busy += time.perf_counter() - t
            left = (first + self.delay - r.now()) / fs
            margin = min(margin, left)
            late.add(max(-left, 0.0))
            r.transmit(y, at=first + self.delay)
        done = blocks * self.block / fs
        return BoxReport(done, blocks, busy / max(done, (r.now() - start) / fs), margin, late.missed,
                         getattr(r, "overflows", 0) - lost, late)


def speed_test(sample_rate: float = 30.72e6, antennas=((1, 1), (2, 2), (4, 4)), channel="A",
               delay_spread: float = 100e-9, max_doppler: float = 10.0, workers: int = 1, noise: bool = True,
               seconds: float = 0.05) -> dict:
    """How fast this computer emulates: ``{(n_tx, n_rx): seconds of signal per
    second}``. It keeps up with a radio above 1, better above 2."""
    out = {}
    rng = np.random.default_rng(1)
    for n_tx, n_rx in antennas:
        e = ChannelEmulator(FadingSource(channel, max_doppler, n_rx, n_tx, delay_spread, rng=1), sample_rate,
                            noise_power=1e-4 if noise else 0.0, workers=workers, rng=1)
        n = max(int(1e-3 * sample_rate), 1024)
        x = rng.standard_normal((n_tx, 2 * n), np.float32).view(np.complex64)
        e.process(x)
        e.busy = e.processed = 0
        while e.processed < seconds * sample_rate and e.busy < 20 * seconds:
            e.process(x)
        out[n_tx, n_rx] = e.speed
    return out
