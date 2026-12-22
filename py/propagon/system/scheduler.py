"""Schedulers and outer-loop link adaptation for Propagon System.

A scheduler decides, for one cell and one slot, which user gets which
resource block group (RBG). It sees per candidate user an estimate of the
bits each free RBG would carry (from delayed CSI and the outer-loop
offset), the user's average throughput, the time since it was last served
and the bits waiting in its buffer. Retransmissions are placed before the
scheduler runs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Scheduler", "RoundRobin", "ProportionalFair", "MaxRate", "OuterLoop", "make_scheduler"]


class Scheduler:
    """Base class. :meth:`allocate` returns for every RBG the position of
    the user (in ``users``) that gets it, or -1."""

    name = "scheduler"
    #: largest number of users per cell and slot (PDCCH limit), None = no limit
    max_users: int | None = None

    def begin(self, direction: str):
        """Called once per slot before the cells are scheduled in
        ``direction`` (``"DL"`` or ``"UL"``)."""

    def allocate(self, users, rate, avg, last, need, free, cap=None):
        """``users`` (n,) candidate user indices; ``rate`` (n, K) estimated
        bits per RBG; ``avg`` (n,) average throughput (bit per slot);
        ``last`` (n,) slot each user was last served; ``need`` (n,) bits
        waiting (``inf`` for full buffer); ``free`` (K,) RBGs still free;
        ``cap`` (n,) optional largest number of RBGs per user (for example
        from the uplink power headroom)."""
        raise NotImplementedError

    def _fill(self, order, rate, need, free, cap=None):
        """Give the free RBGs to users in ``order``; each user takes its best
        free RBGs (with a positive rate) until its buffer is covered (or its
        cap is reached)."""
        alloc = np.full(len(free), -1)
        avail = free.copy()
        n_users = 0
        for i in order:
            if not avail.any():
                break
            if self.max_users is not None and n_users >= self.max_users:
                break
            ks = np.flatnonzero(avail)
            ks = ks[np.argsort(-rate[i, ks], kind="stable")]
            ks = ks[rate[i, ks] > 0]                    # RBGs the user cannot use stay free
            if not ks.size:
                continue
            if cap is not None:
                ks = ks[:max(int(cap[i]), 1)]
            got = 0.0
            for k in ks:
                if got >= need[i]:
                    break
                alloc[k] = i
                avail[k] = False
                got += rate[i, k]
            n_users += 1
        return alloc


@dataclass
class RoundRobin(Scheduler):
    """Users in the order of the slot they were last served (longest wait
    first); each takes RBGs until its buffer is covered, so with full
    buffers one user per slot gets the whole band."""
    max_users: int | None = None
    name = "round robin"

    def allocate(self, users, rate, avg, last, need, free, cap=None):
        order = np.lexsort((users, last))
        return self._fill(order, rate, need, free, cap)


@dataclass
class MaxRate(Scheduler):
    """Highest estimated rate per RBG (maximum throughput, no fairness)."""
    max_users: int | None = None
    name = "max rate"

    def allocate(self, users, rate, avg, last, need, free, cap=None):
        return ProportionalFair(alpha=1.0, beta=0.0, max_users=self.max_users).allocate(
            users, rate, avg, last, need, free, cap)


@dataclass
class ProportionalFair(Scheduler):
    """Frequency-selective proportional fair: each free RBG in turn goes to
    the user with the largest rate^alpha / average^beta among the users
    whose buffers are not yet covered (alpha = beta = 1: classic PF).
    ``window``: averaging time constant in slots for the user throughput."""
    alpha: float = 1.0
    beta: float = 1.0
    window: float = 100.0
    max_users: int | None = None
    name = "proportional fair"

    def allocate(self, users, rate, avg, last, need, free, cap=None):
        n, K = rate.shape
        alloc = np.full(K, -1)
        left = np.asarray(need, float).copy()
        room = np.full(n, K) if cap is None else np.maximum(np.asarray(cap, int), 1)
        metric = rate ** self.alpha / np.maximum(avg, 1e-9)[:, None] ** self.beta
        chosen = set()
        for k in np.flatnonzero(free):
            ok = (left > 0) & (room > 0)
            if self.max_users is not None and len(chosen) >= self.max_users:
                ok &= np.isin(np.arange(n), list(chosen))
            if not ok.any():
                break
            m = np.where(ok, metric[:, k], -np.inf)
            i = int(np.argmax(m))
            if not np.isfinite(m[i]) or rate[i, k] <= 0:
                continue
            alloc[k] = i
            left[i] -= rate[i, k]
            room[i] -= 1
            chosen.add(i)
        return alloc


def make_scheduler(s) -> Scheduler:
    """A scheduler from a name (``"pf"``, ``"rr"``, ``"max-rate"``) or an
    instance."""
    if isinstance(s, Scheduler):
        return s
    key = str(s).lower().replace("_", "-").replace(" ", "-")
    if key in ("pf", "proportional-fair"):
        return ProportionalFair()
    if key in ("rr", "round-robin"):
        return RoundRobin()
    if key in ("max-rate", "maxrate", "mr", "max-c/i"):
        return MaxRate()
    raise ValueError(f"unknown scheduler {s!r}")


@dataclass
class OuterLoop:
    """Outer-loop link adaptation: a per-user SINR offset (dB) that goes
    down by ``step_db`` after a failed first transmission and up by
    ``step_db * target / (1 - target)`` after a successful one, so the first
    transmissions settle at the target BLER."""
    target: float = 0.1
    step_db: float = 0.5
    min_db: float = -20.0
    max_db: float = 10.0

    def update(self, offset: float, ack: bool) -> float:
        if ack:
            offset += self.step_db * self.target / (1.0 - self.target)
        else:
            offset -= self.step_db
        return float(min(max(offset, self.min_db), self.max_db))
