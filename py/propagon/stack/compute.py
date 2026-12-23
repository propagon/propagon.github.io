"""Computers that work on tasks: the chip of a phone, a server at the edge of
the network or one in a data centre."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

__all__ = ["Computer", "Processor"]


@dataclass
class Processor:
    """What computes, in a phone or at a site.

    ``speed``: operations per second of one worker, counted like the work of
    the tasks (CPU cycles, or multiply-accumulate operations of a neural
    network); ``workers``: tasks that it works on at the same time;
    ``overhead``: time that every task takes besides (s); ``load``: share of
    its time that others use already. Their tasks come at random (a Poisson
    process) and take ``other`` seconds on average, exponentially
    distributed. Tasks wait in one queue, first come, first served.

    Apps and sites with the same object share it."""
    speed: float = 1e12
    workers: int = 1
    overhead: float = 0.0
    load: float = 0.0
    other: float = 0.01

    def __post_init__(self):
        if self.speed <= 0 or self.workers < 1 or not 0 <= self.load < 1:
            raise ValueError("a processor needs a speed above 0, a worker and a load of at least 0 and below 1")

    def time(self, work: float) -> float:
        """Time for a task of ``work`` operations (s), without waiting."""
        return self.overhead + work / self.speed


class Computer:
    """A :class:`Processor` during a simulation. ``clock``: has the time
    ``now`` (s) and ``at(time, action)``; ``log``: (arrived, started,
    finished) of every task; ``busy``: seconds of work so far, with the tasks
    of others."""

    def __init__(self, clock, processor: Processor, seed=0):
        self.clock, self.processor = clock, processor
        self.log: list = []
        self.busy = 0.0
        self._free = [0.0] * processor.workers                        # when every worker has nothing left to do
        self._rng = np.random.default_rng([seed, 0xC0])
        self._gap = processor.other / (processor.load * processor.workers) if processor.load else math.inf
        self._next = self._rng.exponential(self._gap) if processor.load else math.inf

    def _start(self, now: float, length: float) -> float:
        start = max(now, self._free[0])
        heapq.heapreplace(self._free, start + length)
        self.busy += length
        return start

    def _others(self):
        """The tasks of others that have come until now."""
        while self._next <= self.clock.now:
            self._start(self._next, self._rng.exponential(self.processor.other))
            self._next += self._rng.exponential(self._gap)

    @property
    def waiting(self) -> float:
        """Time a new task would wait now until its work begins (s)."""
        self._others()
        return max(self._free[0] - self.clock.now, 0.0)

    def submit(self, work: float, done) -> tuple[float, float, float]:
        """A task of ``work`` operations arrives; ``done`` is called when it
        is finished. Returns when it arrived, when its work begins and when
        it ends (s)."""
        self._others()
        now, length = self.clock.now, self.processor.time(work)
        start = self._start(now, length)
        row = (now, start, start + length)
        self.log.append(row)
        self.clock.at(row[2], done)
        return row
