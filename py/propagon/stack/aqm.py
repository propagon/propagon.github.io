"""Queues of the radio bearers.

The base station's queue is where the packets of a download wait for the
radio. Without a limit it takes everything a sender offers, and every other
packet of the bearer waits behind it. :class:`QueueConfig` gives a bearer a
limit and an active queue management:

* ``"codel"``: CoDel (RFC 8289) drops packets from the head of the queue
  when they have waited too long for too long;
* ``"l4s"``: packets of senders that understand it are marked instead, the
  more the longer the queue is (RFC 9332 Section 4, native L4S marking;
  TS 38.300 Clause 16.16 for the base station).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .ip import CE, ECT1, mark_congestion

__all__ = ["QueueConfig", "BearerQueue"]


@dataclass
class QueueConfig:
    """The queue of a bearer at its transmitting end. ``limit``: bytes that
    may wait, more are dropped; ``aqm``: None, ``"codel"`` or ``"l4s"``.

    CoDel: a packet may wait ``target`` seconds; when all packets of an
    ``interval`` (s) have waited longer it drops one, then more and more
    often. Packets that allow marks (ECN) are marked instead. L4S: packets of
    senders that ask for it are marked with a probability that rises from 0
    to 1 between the two waiting times ``ramp`` (s); the others are treated
    as in CoDel."""
    limit: float = math.inf
    aqm: str | None = None
    target: float = 0.005
    interval: float = 0.1
    ramp: tuple = (0.005, 0.015)

    def __post_init__(self):
        if self.aqm not in (None, "codel", "l4s"):
            raise ValueError("aqm is None, 'codel' or 'l4s'")


class BearerQueue:
    """The state of a :class:`QueueConfig`; the PDCP entity asks it about
    every packet. ``header``: bytes in front of the IP header (SDAP)."""

    def __init__(self, config: QueueConfig, header: int = 0, seed: int = 0):
        self.cfg, self.header = config, header
        self._rng = np.random.default_rng(seed)
        self._above, self._next = None, 0.0                           # CoDel: since when too long, next drop
        self._count = self._last = 0
        self.dropping = False
        self.stats = dict(full=0, dropped=0, marked=0)

    def admit(self, size: int, queued: int) -> bool:
        """Is there room for a packet?"""
        if queued + size <= self.cfg.limit:
            return True
        self.stats["full"] += 1
        return False

    def judge(self, sdu: bytes, arrival: float, now: float, queued: int) -> bytes | None:
        """A packet reaches the head of the queue: the packet, perhaps with
        a mark, or None to drop it."""
        cfg, wait = self.cfg, now - arrival
        if cfg.aqm is None:
            return sdu
        h = self.header
        ecn = sdu[h + 1] & 3 if len(sdu) >= h + 20 and sdu[h] >> 4 == 4 else 0
        if cfg.aqm == "l4s" and ecn == ECT1:
            low, high = cfg.ramp
            if wait >= high or (wait > low and self._rng.random() < (wait - low) / (high - low)):
                return self._mark(sdu)
            return sdu
        if not self._codel(wait, now, queued):
            return sdu
        if ecn and ecn != CE:
            return self._mark(sdu)
        self.stats["dropped"] += 1
        return None

    def _mark(self, sdu: bytes) -> bytes:
        self.stats["marked"] += 1
        return sdu[:self.header] + mark_congestion(sdu[self.header:])

    def _codel(self, wait: float, now: float, queued: int) -> bool:
        """The control law of RFC 8289 Section 5; True: act on this
        packet."""
        cfg, ok = self.cfg, False
        if wait < cfg.target or queued <= 1500:
            self._above = None
        elif self._above is None:
            self._above = now + cfg.interval
        else:
            ok = now >= self._above
        if self.dropping:
            if not ok:
                self.dropping = False
            elif now >= self._next:
                self._count += 1
                self._next += cfg.interval / math.sqrt(self._count)
                return True
        elif ok:
            self.dropping = True
            more = self._count - self._last
            self._count = more if more > 1 and now - self._next < 16 * cfg.interval else 1
            self._next = now + cfg.interval / math.sqrt(self._count)
            self._last = self._count
            return True
        return False
