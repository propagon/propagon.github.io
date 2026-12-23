"""Keep a simulation in step with the real world.

A program that talks to something outside (an application, a radio, another
machine) has to do its work at certain times, and it has to say so when it
could not. This module has the two parts that every such loop needs, without
any protocol or socket in it:

* :class:`WallClock`, and :class:`VirtualClock` for tests, which takes no
  time: ``now()`` and ``wait_until(t)`` in seconds from the start;
* :class:`Pacer`: waits for the start of every step, counts in a
  :class:`Lateness` how late the steps were, and decides what happens when the
  loop cannot keep up.

For example::

    pace = Pacer(WallClock(), tolerance=1e-3)
    for n in range(1000):
        pace.step(n * 0.01)            # returns when it is time
        work()
    print(pace.late.summary())
"""
from __future__ import annotations

import math
import select
import time

import numpy as np

__all__ = ["Lateness", "Pacer", "VirtualClock", "WallClock"]


class WallClock:
    """Real time in seconds since the start: of the object, or of the last
    :meth:`start`.

    ``speed``: seconds of this clock per real second, below 1 for slow
    motion. ``spin``: the last part of a wait is spent in a busy loop of up
    to this length (real seconds), because a sleeping program is woken up
    some 0.05 to 0.1 ms late. That costs processor time."""

    def __init__(self, speed: float = 1.0, spin: float = 0.0):
        if not 0 < speed < math.inf:
            raise ValueError("the speed of a clock is a positive number")
        self.speed, self.spin = float(speed), float(spin)
        self.start()

    def start(self, at: float = 0.0):
        """It is ``at`` now."""
        self._zero = time.perf_counter() - at / self.speed

    def now(self) -> float:
        """The time (s)."""
        return (time.perf_counter() - self._zero) * self.speed

    def set_back(self, seconds: float):
        """Turn the clock back, for a loop that gives up time it has
        lost."""
        self._zero += seconds / self.speed

    def wait_until(self, t: float) -> float:
        """Return at ``t`` (s), or at once when that is over; gives how late
        it is then (s, at least 0)."""
        while True:
            left = (t - self.now()) / self.speed
            if left <= 0:
                return -left * self.speed
            if left > self.spin:
                time.sleep(left - self.spin)

    def wait(self, t: float, readers=()) -> list:
        """Wait until ``t`` (s) or until one of the ``readers`` (sockets, file
        descriptors) has something to read; gives those that have."""
        while True:
            left = max((t - self.now()) / self.speed, 0.0)
            if left == math.inf:
                left = None
            elif 0 < left <= self.spin:
                left = 0.0
            if readers:
                ready = select.select(readers, [], [], None if left is None else max(left - self.spin, 0.0))[0]
                if ready:
                    return ready
            elif left is None:
                raise ValueError("nothing to wait for")
            elif left:
                time.sleep(left - self.spin)
            if self.now() >= t:
                return []


class VirtualClock:
    """A clock that only moves when somebody waits, so that a real-time loop
    can be tested without real time and with the same result every time.
    ``spend(seconds)`` lets time pass as if the program had worked."""
    speed = 1.0

    def __init__(self):
        self._now = 0.0

    def start(self, at: float = 0.0):
        """It is ``at`` now."""
        self._now = float(at)

    def now(self) -> float:
        """The time (s)."""
        return self._now

    def spend(self, seconds: float):
        """Time passes."""
        self._now += seconds

    def set_back(self, seconds: float):
        """Turn the clock back."""
        self._now -= seconds

    def wait_until(self, t: float) -> float:
        """It is ``t`` now, if it was earlier; gives how late it is (s)."""
        self._now = max(self._now, t)
        return self._now - t

    def wait(self, t: float, readers=()) -> list:
        """Like :meth:`WallClock.wait`. ``readers`` that have something to
        read end the wait at once, else no time but that of this clock
        passes."""
        if readers:
            ready = select.select(readers, [], [], 0.0)[0]
            if ready:
                return ready
        if t == math.inf:
            raise ValueError("nothing to wait for")
        self.wait_until(t)
        return []


class Lateness:
    """How late the steps of a loop were.

    ``tolerance``: a step that was later than this (s) was ``missed``.
    ``count``: number of steps, ``worst`` and ``mean`` (s). The object keeps a
    histogram, so it stays small however long the loop runs, and
    :meth:`percentile` is exact within 1.2 %, or 0.1 us."""
    _LOW, _PER = 1e-7, 100                                            # first edge (s), bins per factor of ten

    def __init__(self, tolerance: float = 1e-3):
        self.tolerance = float(tolerance)
        self.count = self.missed = 0
        self.worst = self.total = 0.0
        self._bins = [0] * (9 * self._PER + 2)                        # up to 100 s

    def add(self, lateness: float):
        """One more step, ``lateness`` seconds too late (not above 0: in
        time)."""
        x = max(float(lateness), 0.0)
        self.count += 1
        self.missed += x > self.tolerance
        self.worst = max(self.worst, x)
        self.total += x
        i = 0 if x <= self._LOW else 1 + int(self._PER * math.log10(x / self._LOW))
        self._bins[min(i, len(self._bins) - 1)] += 1

    @property
    def mean(self) -> float:
        """Mean lateness (s)."""
        return self.total / self.count if self.count else 0.0

    def percentile(self, q: float) -> float:
        """The lateness (s) that ``q`` percent of the steps did not
        exceed."""
        if not 0 <= q <= 100:
            raise ValueError("a percentile is between 0 and 100")
        if not self.count:
            return 0.0
        i = int(np.searchsorted(np.cumsum(self._bins), max(math.ceil(q / 100 * self.count), 1)))
        return min(self._LOW * 10 ** ((i - 0.5) / self._PER), self.worst) if i else 0.0

    def summary(self) -> dict:
        """The numbers in milliseconds."""
        return dict(steps=self.count, missed=self.missed, tolerance_ms=1e3 * self.tolerance,
                    mean_ms=1e3 * self.mean, p50_ms=1e3 * self.percentile(50), p99_ms=1e3 * self.percentile(99),
                    worst_ms=1e3 * self.worst)


class Pacer:
    """Starts the steps of a loop on time.

    ``clock``: a :class:`WallClock` or :class:`VirtualClock`;
    ``tolerance``: a step that begins later than this (s) counts as missed.
    ``limit``: a loop that is behind works without pauses until it has caught
    up; when it is more than ``limit`` seconds behind, it gives up: the clock
    is set back to the time of the step, so that everything after it happens
    later. ``slips`` has (time of the step, seconds given up) for each of
    them and ``slipped`` their sum. ``late``: the :class:`Lateness`."""

    def __init__(self, clock=None, tolerance: float = 1e-3, limit: float = 0.1):
        self.clock = WallClock() if clock is None else clock
        self.limit, self.late = float(limit), Lateness(tolerance)
        self.slips: list = []

    @property
    def slipped(self) -> float:
        """Time that was given up (s)."""
        return sum(s for _, s in self.slips)

    def step(self, t: float) -> float:
        """Wait for the step that begins at ``t`` (s); gives how late it
        begins (s)."""
        return self.begin(t, self.clock.wait_until(t))

    def begin(self, t: float, lateness: float | None = None) -> float:
        """The step of ``t`` begins now, for a loop that has done the waiting
        itself; gives how late that is (s)."""
        x = max(self.clock.now() - t, 0.0) if lateness is None else lateness
        self.late.add(x)
        if x > self.limit:
            self.clock.set_back(x)
            self.slips.append((t, x))
        return x
