"""Congestion control of TCP: how much data a sender may have on the way.

Four algorithms, chosen by name:

* ``"cubic"``: CUBIC (RFC 8312), the default of Linux, Windows and Apple's
  systems, with the hybrid slow start of Ha and Rhee;
* ``"bbr"``: BBR version 1 (Cardwell et al., "BBR: Congestion-Based
  Congestion Control", ACM Queue 14(5), 2016) with the parameters of the
  Linux kernel, without its detection of traffic policers;
* ``"reno"``: the standard algorithm of RFC 5681;
* ``"l4s"``: a scalable control for networks that mark packets early
  instead of letting a queue grow (RFC 9330, RFC 9331): the window rule and
  the feedback of DCTCP (RFC 8257), with pacing.

Windows count segments, as in Linux, times are seconds and rates segments
per second. :class:`propagon.stack.TcpEndpoint` calls :meth:`on_ack` for
every acknowledgement, :meth:`reduce` when it detects a loss, and
:meth:`timeout`. A new algorithm is a subclass of :class:`CongestionControl`.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass

__all__ = ["AckSample", "CongestionControl", "Reno", "Cubic", "Bbr", "Scalable", "make_congestion"]


@dataclass
class AckSample:
    """What one acknowledgement tells the congestion control.

    ``now`` (s); ``acked``: segments that were delivered according to it;
    ``advanced``: some of them in order (selective acknowledgements alone
    open no window, unless the path changes the order of the packets);
    ``rtt``: round-trip time of the latest segment among them (s) or None;
    ``srtt``: smoothed round-trip time (s); ``in_flight`` and
    ``before``: segments on the way after and before it; ``limited``: the
    window, not the application, limits the sender; ``new_round``: data
    sent after the previous round ended were acknowledged; ``rate``:
    measured delivery rate (segments/s) or None, ``idle``: the application
    limited that measurement; ``delivered``: segments delivered so far,
    ``at_send``: the same when the measured segment was sent; ``lost``:
    segments found lost now; ``marked``: segments among ``acked`` that saw
    congestion; ``state``: ``"open"``, ``"cwr"``, ``"recovery"`` or
    ``"loss"``."""
    now: float
    acked: int
    advanced: bool = True
    rtt: float | None = None
    srtt: float | None = None
    in_flight: int = 0
    before: int = 0
    limited: bool = True
    new_round: bool = False
    rate: float | None = None
    idle: bool = False
    delivered: int = 0
    at_send: int = 0
    lost: int = 0
    marked: int = 0
    state: str = "open"


class CongestionControl:
    """Base class. ``window``: initial window (segments, RFC 6928);
    ``paced``: spread the segments over the round-trip time, at twice the
    window per round trip in slow start and 1.2 times after it (the factors
    of Linux).

    ``cwnd`` and ``ssthresh``: congestion window and slow start threshold
    (segments); ``rate``: pacing rate (segments/s) or None; ``ecn``: None,
    ``"classic"`` (RFC 3168) or ``"l4s"``; ``own_recovery``: the algorithm
    sets its window during loss recovery itself instead of leaving it to
    the proportional rate reduction of RFC 6937; ``quiet``: it slows down on
    purpose, and what is measured now is not the rate of the path."""
    name = ""
    ecn: str | None = None
    own_recovery = quiet = False
    beta = 0.5

    def __init__(self, window: int = 10, paced: bool = False):
        self.cwnd, self.initial, self.paced = float(window), int(window), paced
        self.ssthresh = math.inf
        self.rate: float | None = None
        self._saved = (self.cwnd, self.ssthresh)

    @property
    def slow_start(self) -> bool:
        return self.cwnd < self.ssthresh

    def start(self, now: float, srtt: float | None):
        """The connection is open; ``srtt``: round-trip time of the
        handshake, if it was measured."""
        self._pace(srtt)

    def _pace(self, srtt: float | None):
        if self.paced and srtt:
            self.rate = (2.0 if self.cwnd < self.ssthresh / 2 else 1.2) * self.cwnd / srtt

    def _slow(self, acked: float) -> float:
        """Slow start up to the threshold (RFC 5681 with the byte counting of
        RFC 3465); returns the acknowledged segments that are left."""
        new = min(self.cwnd + acked, max(self.ssthresh, self.cwnd))
        left = acked - (new - self.cwnd)
        self.cwnd = new
        return left

    def _grow(self, a: AckSample, acked: float):
        """Congestion avoidance."""
        self.cwnd += acked / self.cwnd

    def on_ack(self, a: AckSample):
        """An acknowledgement of new data."""
        if a.limited and a.acked and a.advanced and a.state in ("open", "loss"):
            left = self._slow(a.acked) if self.slow_start else a.acked
            if left > 0 and a.state == "open":
                self._grow(a, left)
        self._pace(a.srtt)

    def reduce(self, now: float, ecn: bool = False):
        """A loss or a congestion mark: set the threshold that the window
        will shrink to."""
        self._saved = (self.cwnd, self.ssthresh)
        self.ssthresh = max(self.cwnd * self.beta, 2.0)

    def timeout(self, now: float):
        """The retransmission timer expired: start again from one segment
        (:meth:`reduce` was called before, for the first of several timeouts
        in a row)."""
        self.cwnd = 1.0

    def undo(self, now: float):
        """The last reduction was a mistake: nothing had been lost."""
        cwnd, self.ssthresh = self._saved
        self.cwnd = max(self.cwnd, cwnd)

    def idle(self, now: float, gap: float, rto: float):
        """The sender starts again after ``gap`` seconds without data: the
        window halves for every timeout it was idle, down to the initial one
        (RFC 2861, RFC 5681 Section 4.1)."""
        if gap > rto:
            self.ssthresh = max(self.ssthresh, 0.75 * self.cwnd) if self.ssthresh < math.inf else self.ssthresh
            low = min(self.cwnd, float(self.initial))
            self.cwnd = max(low, self.cwnd / 2 ** min(int(gap / rto), 30))


class Reno(CongestionControl):
    """The standard congestion control of RFC 5681."""
    name = "reno"


class Cubic(CongestionControl):
    """CUBIC (RFC 8312). Three details follow the Linux kernel instead: K
    counts from the window at the start of the growth, so that the curve
    begins there also after a timeout; the window grows by at most half a
    segment per acknowledged segment, and by at least 5 % per round trip as
    long as no loss has shown the limit. ``hystart``: leave slow start when
    the delay rises or the acknowledgements of a round span half of the
    smallest round-trip time (Ha and Rhee, "Taming the elephants: New TCP
    slow start", Computer Networks 55(9), 2011), with the thresholds of
    Linux."""
    name = "cubic"
    beta = 717 / 1024                                                 # 0.7 as Linux stores it
    C = 0.4

    def __init__(self, window: int = 10, paced: bool = False, hystart: bool = True, fast_convergence: bool = True):
        super().__init__(window, paced)
        self.hystart, self.fast_convergence = hystart, fast_convergence
        self._last_max = 0.0
        self._reset()

    def _reset(self):
        self._epoch: float | None = None                              # start of this growth phase
        self._w_max, self._k, self._reno = 0.0, 0.0, 0.0
        self._min_rtt = math.inf
        self._round: float | None = None                              # hybrid slow start: start of the round,
        self._last, self._low, self._n = 0.0, math.inf, 0             # last ACK, smallest delay, samples
        self.found = False

    def on_ack(self, a: AckSample):
        if a.rtt is not None and not (self._epoch is not None and a.now - self._epoch < 1.0):
            self._min_rtt = min(self._min_rtt, a.rtt)
            if self.hystart and self.slow_start and not self.found and self.cwnd >= 16:
                self._hystart(a)
        super().on_ack(a)

    def _hystart(self, a: AckSample):
        if a.new_round or self._round is None:
            self._round = self._last = a.now
            self._low, self._n = math.inf, 0
        d = self._min_rtt
        if a.now - self._last <= 0.002:                               # one train of acknowledgements
            self._last = a.now
            self.found = a.now - self._round > (d if self.paced else d / 2)
        self._low = min(self._low, a.rtt)
        if self._n < 8:
            self._n += 1
        elif self._low > d + min(max(d / 8, 0.004), 0.016):
            self.found = True
        if self.found:
            self.ssthresh = self.cwnd

    def _grow(self, a: AckSample, acked: float):
        w = self.cwnd
        if self._epoch is None:
            self._epoch, self._reno = a.now, w
            self._w_max = max(self._last_max, w)
            self._k = ((self._w_max - w) / self.C) ** (1 / 3)
        t = a.now - self._epoch + (self._min_rtt if self._min_rtt < math.inf else 0.0)
        target = self.C * (t - self._k) ** 3 + self._w_max                                  # Eq. 1
        per = max((target - w) / w, 0.01 / w, 0.05 if not self._last_max else 0.0)
        self._reno += 3 * (1 - self.beta) / (1 + self.beta) * acked / w                      # Eq. 4, ACK by ACK
        if self._reno > w:
            per = max(per, (self._reno - w) / w)
        self.cwnd += min(per, 0.5) * acked

    def reduce(self, now: float, ecn: bool = False):
        w, self._epoch = self.cwnd, None
        self._last_max = w * (1 + self.beta) / 2 if w < self._last_max and self.fast_convergence else w
        super().reduce(now, ecn)

    def timeout(self, now: float):
        super().timeout(now)
        self._last_max = 0.0
        self._reset()

    def idle(self, now: float, gap: float, rto: float):
        super().idle(now, gap, rto)
        if self._epoch is not None:
            self._epoch += gap                                        # time without data does not count


class Bbr(CongestionControl):
    """BBR version 1: send at the measured bottleneck rate and keep about
    two bandwidth-delay products on the way, whatever is lost. ``modes``:
    ``"startup"`` (double the rate every round), ``"drain"``,
    ``"probe_bw"`` (a cycle of eight round trips, one 25 % faster and one
    25 % slower), ``"probe_rtt"`` (every 10 s, 0.2 s with four segments).
    ``seed``: the cycle starts in a random phase."""
    name = "bbr"
    own_recovery = True
    HIGH, CYCLE = 2.885, (1.25, 0.75, 1, 1, 1, 1, 1, 1)
    MIN_WINDOW = 4

    def __init__(self, window: int = 10, paced: bool = True, seed: int | None = 0):
        super().__init__(window, True)
        self._rng = random.Random(seed)
        self.mode, self.gain, self.window_gain = "startup", self.HIGH, self.HIGH
        self.min_rtt, self._min_at = math.inf, 0.0
        self._bw: deque = deque()                                     # (round, rate), rates falling
        self.rounds, self._next = 0, 0
        self._full, self._stalls, self.full = 0.0, 0, False           # is the pipe full?
        self._phase, self._phase_at = 0, 0.0
        self._done: float | None = None
        self._round_done = self._restart = self._conserve = False
        self._state, self._prior = "open", self.cwnd
        self._extra, self._extra_rounds = [0.0, 0.0], 0               # more acknowledged than expected
        self._epoch, self._epoch_acked = 0.0, 0.0

    @property
    def bandwidth(self) -> float:
        """Largest delivery rate of the last ten rounds (segments/s)."""
        return self._bw[0][1] if self._bw else 0.0

    def start(self, now: float, srtt: float | None):
        self._min_at = self._epoch = now
        if srtt:
            self.min_rtt = srtt
        self.rate = self.HIGH * self.cwnd / (srtt or 0.001)

    def _inflight(self, gain: float) -> float:
        """``gain`` bandwidth-delay products, and what the bursts of sender
        and receiver need on top."""
        if self.min_rtt == math.inf:
            return float(self.initial)
        burst = max(1 if (self.rate or 0.0) < 100 else 2, int((self.rate or 0.0) / 1024))    # about 1 ms of data
        w = math.ceil(self.bandwidth * self.min_rtt * gain) + 3 * burst
        w += w % 2
        return float(w + 2 if self.mode == "probe_bw" and self._phase == 0 else w)

    def on_ack(self, a: AckSample):
        new = self._measure(a)
        self._aggregation(a, new)
        self._advance(a)
        if new and not self.full and not a.idle:                      # has the rate stopped growing?
            if self.bandwidth >= 1.25 * self._full:
                self._full, self._stalls = self.bandwidth, 0
            else:
                self._stalls += 1
                self.full = self._stalls >= 3
        if self.mode == "startup" and self.full:
            self.mode, self.gain, self.window_gain = "drain", 1 / self.HIGH, self.HIGH
            self.ssthresh = self._inflight(1.0)
        if self.mode == "drain" and a.in_flight <= self._inflight(1.0):
            self._probe_bw(a.now)
        self._probe_rtt(a, new)
        rate = 0.99 * self.gain * self.bandwidth
        if rate and (self.full or rate > (self.rate or 0.0)):
            self.rate = rate
        self._window(a)

    def _measure(self, a: AckSample) -> bool:
        if a.rate is None:
            return False
        new = a.at_send >= self._next
        if new:
            self._next = a.delivered
            self.rounds += 1
            self._conserve = False
        if not a.idle or a.rate >= self.bandwidth:
            while self._bw and self._bw[-1][1] <= a.rate:
                self._bw.pop()
            self._bw.append((self.rounds, a.rate))
            while self._bw[0][0] < self.rounds - 9:                   # an old value stays until there is a new one
                self._bw.popleft()
        return new

    def _aggregation(self, a: AckSample, new: bool):
        """Acknowledgements that arrive in bunches need a larger window."""
        if a.rate is None or not a.acked:
            return
        if new:
            self._extra_rounds += 1
            if self._extra_rounds >= 5:
                self._extra_rounds, self._extra = 0, [self._extra[1], 0.0]
        expected = self.bandwidth * (a.now - self._epoch)
        if self._epoch_acked <= expected:
            self._epoch, self._epoch_acked, expected = a.now, 0.0, 0.0
        self._epoch_acked += a.acked
        self._extra[1] = max(self._extra[1], min(self._epoch_acked - expected, self.cwnd))

    def _probe_bw(self, now: float):
        self.mode, self.window_gain = "probe_bw", 2.0
        self._phase = 7 - self._rng.randrange(7)
        self._next_phase(now)

    def _next_phase(self, now: float):
        self._phase, self._phase_at = (self._phase + 1) % 8, now
        self.gain = self.CYCLE[self._phase]

    def _advance(self, a: AckSample):
        if self.mode != "probe_bw":
            return
        long = a.now - self._phase_at > self.min_rtt
        if self.gain > 1:
            go = long and (a.lost > 0 or a.before >= self._inflight(self.gain))
        elif self.gain < 1:
            go = long or a.before <= self._inflight(1.0)
        else:
            go = long
        if go:
            self._next_phase(a.now)

    def _probe_rtt(self, a: AckSample, new: bool):
        old = a.now > self._min_at + 10.0
        if a.rtt is not None and (a.rtt < self.min_rtt or old):
            self.min_rtt, self._min_at = a.rtt, a.now
        if old and not self._restart and self.mode != "probe_rtt":
            self.mode, self.gain, self.window_gain = "probe_rtt", 1.0, 1.0
            self._keep()
            self._done = None
        if self.mode == "probe_rtt":
            if self._done is None and a.in_flight <= self.MIN_WINDOW:
                self._done, self._round_done, self._next = a.now + 0.2, False, a.delivered
            elif self._done is not None:
                self._round_done |= new
                if self._round_done:
                    self._leave_probe_rtt(a.now)
        self.quiet = self.mode == "probe_rtt"
        if a.acked:
            self._restart = False

    def _leave_probe_rtt(self, now: float):
        if self._done is None or now <= self._done:
            return
        self._min_at, self.cwnd = now, max(self.cwnd, self._prior)
        if self.full:
            self._probe_bw(now)
        else:
            self.mode, self.gain, self.window_gain = "startup", self.HIGH, self.HIGH

    def _keep(self):
        """Remember the window to return to."""
        if self._state in ("open", "cwr") and self.mode != "probe_rtt":
            self._prior = self.cwnd
        else:
            self._prior = max(self._prior, self.cwnd)

    def _window(self, a: AckSample):
        w = self.cwnd
        if a.acked:
            before, self._state = self._state, a.state
            if a.lost:
                w = max(w - a.lost, 1.0)
            if a.state == "recovery" and before != "recovery":
                self._conserve, self._next, w = True, a.delivered, float(a.in_flight + a.acked)
            elif before in ("recovery", "loss") and a.state in ("open", "cwr"):
                self._conserve, w = False, max(w, self._prior)
            if self._conserve:
                w = max(w, a.in_flight + a.acked)
            else:
                target = self._inflight(self.window_gain)
                if self.full:
                    target += min(max(self._extra), 0.1 * self.bandwidth)
                    w = min(w + a.acked, target)
                elif w < target or a.delivered < self.initial:
                    w += a.acked
                w = max(w, self.MIN_WINDOW)
        self.cwnd = min(w, self.MIN_WINDOW) if self.mode == "probe_rtt" else w

    def reduce(self, now: float, ecn: bool = False):
        self._keep()                                                  # a loss alone does not change the rate

    def timeout(self, now: float):
        self._state, self._full = "loss", 0.0
        self.cwnd = 1.0

    def undo(self, now: float):
        self._full, self._stalls = 0.0, 0
        self.cwnd = max(self.cwnd, self._prior)

    def idle(self, now: float, gap: float, rto: float):
        self._restart = True
        self._epoch, self._epoch_acked = now, 0.0
        if self.mode == "probe_bw":
            self.rate = 0.99 * self.bandwidth
        elif self.mode == "probe_rtt":
            self._leave_probe_rtt(now)


class Scalable(CongestionControl):
    """A scalable congestion control for L4S (RFC 9331 Section 4): it reacts
    to the share of marked packets, so that a network that marks at a queue
    of a few milliseconds keeps the queue there. The window rule is that of
    DCTCP (RFC 8257): ``alpha``, the smoothed share of marked segments,
    changes with the weight ``g`` once per round trip, and a round trip
    with marks shrinks the window by ``alpha / 2``. A loss halves it."""
    name = "l4s"
    ecn = "l4s"

    def __init__(self, window: int = 10, paced: bool = True, g: float = 1 / 16):
        super().__init__(window, paced)
        self.alpha, self.g = 1.0, g
        self._acked = self._marks = 0
        self._cut = False

    def on_ack(self, a: AckSample):
        self._acked += a.acked
        self._marks += a.marked
        if a.new_round and self._acked:
            self.alpha += self.g * (self._marks / self._acked - self.alpha)
            self._acked = self._marks = 0
            self._cut = False
        if a.marked and not self._cut and a.state == "open":          # at most once per round trip
            self._cut = True
            self.cwnd = self.ssthresh = max(self.cwnd * (1 - self.alpha / 2), 2.0)
        elif not a.marked:
            super().on_ack(a)
        self._pace(a.srtt)


_KINDS = {c.name: c for c in (Reno, Cubic, Bbr, Scalable)}


def make_congestion(kind, **kw) -> CongestionControl:
    """A congestion control from its name (``"cubic"``, ``"bbr"``,
    ``"reno"``, ``"l4s"``), from a class, or from a function that returns
    one; ``kw``: its arguments."""
    if isinstance(kind, CongestionControl):
        raise ValueError("every connection needs its own congestion control: give its class or name")
    if not callable(kind) and kind not in _KINDS:
        raise ValueError(f"unknown congestion control {kind!r}; choose from {sorted(_KINDS)}")
    return (kind if callable(kind) else _KINDS[kind])(**kw)
