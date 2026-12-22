"""The protocol stacks of all users over a slot-based radio.

:class:`StackDriver` sits between a traffic table
(:class:`propagon.system.Packets`) and a radio that works in slots: the
network simulation :class:`propagon.system.DuplexSimulation` or the simple
:class:`propagon.stack.ProtocolBench`. For the radio it looks like two
transmit buffers, one per link direction; behind them every transport block
is a real MAC PDU. Uplink data are scheduled only after the network learns
about them from scheduling requests and buffer status reports, and RLC
status reports travel on the opposite link. Apps
(:mod:`propagon.stack.apps`) can take the place of the traffic table, or run
next to it.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from ..system.scheduler import ProportionalFair
from ..system.traffic import Packets
from .bearers import BearerConfig, UserStack, bearer_for, ip_packets, ip_tag
from .internet import Gateway, Internet
from .mac import UeMacConfig, UplinkView

__all__ = ["StackDriver", "SlotClock", "StackResult", "QosScheduler", "flow_statistics"]


@dataclass
class SlotClock:
    """When things may happen, per slot of a period of P slots and per user
    group (cell) c. ``ul`` (C, P): slots with a PUSCH; ``sr`` (C, P): slots
    with an SR occasion; ``sr_end`` (C, P): time from the slot start until
    the request has arrived (s); ``lead`` (C, P): slots between a PUSCH slot
    and the slot of its grant; ``slot_s``; ``dl`` (C, P): slots with a
    PDSCH."""
    slot_s: float
    ul: np.ndarray
    sr: np.ndarray
    sr_end: np.ndarray
    lead: np.ndarray
    dl: np.ndarray | None = None

    @classmethod
    def from_masks(cls, slot_s: float, dl, ul, k2: int, sr=None, sr_end=None) -> "SlotClock":
        """From (C, P) masks of the downlink and uplink slots and the
        smallest grant-to-PUSCH distance ``k2``."""
        dl, ul = np.atleast_2d(np.asarray(dl, bool)), np.atleast_2d(np.asarray(ul, bool))
        C, P = dl.shape
        lead = np.zeros((C, P), int)
        for c in range(C):
            for p in range(P):
                k = k2
                while dl[c].any() and not dl[c, (p - k) % P]:
                    k += 1
                lead[c, p] = k
        sr = ul if sr is None else np.atleast_2d(np.asarray(sr, bool))
        end = np.full((C, P), slot_s) if sr_end is None else np.atleast_2d(np.asarray(sr_end, float))
        return cls(slot_s, ul, sr, end, lead, dl)


class _Side:
    """One link direction as the radio sees it (the interface of the
    transmit buffers of :mod:`propagon.system.simulation`)."""

    def __init__(self, driver: "StackDriver", d: str):
        self.driver, self.d = driver, d
        self.unsent = np.zeros(driver.n_users)

    def arrive(self, t: float, drop_expired: bool = False):
        self.driver._slot(self.d, t)

    def fill(self, u: int, tbs: int, need: np.ndarray, parts: dict | None = None):
        """``parts``: resource block groups by slice, in a cell where slices
        have shares."""
        return self.driver._fill(self.d, u, int(tbs), need, parts)

    def valid(self, u: int, segs) -> bool:
        """Is a block that waits for its retransmission still of use? Not
        when the user has changed its cell."""
        return segs[2] == self.driver.epoch[u]

    def listens(self, u: int) -> bool:
        """Can the user be scheduled in this slot? Not when it sleeps."""
        return self.driver._listens(self.d, u)

    def attempt(self, u: int, segs, t_end: float, ok: bool):
        """A radio reports every transmission of a block and whether it was
        decoded."""
        self.driver._attempt(self.d, u, segs, t_end, ok)

    def acked(self, u: int, segs, t_done: float):
        self.driver._delivered(self.d, u, segs, t_done)

    def failed(self, u: int, segs):
        self.driver.lost_blocks[self.d] += 1
        self.driver._lost(self.d, u, segs)

    def result(self) -> dict:
        return self.driver.packets(self.d)


class StackDriver:
    """Protocol stacks of ``n_users`` users fed by ``traffic`` (a table of
    packets, or None) and by ``apps``.

    ``flows``: traffic flow name -> 5QI, :class:`FiveQI`, a pair of one of
    them and a network slice (:class:`Slice`), or
    :class:`BearerConfig`; flows with the same value share a bearer, and so
    do apps (:class:`propagon.stack.App`) with the same ``qos``.
    ``internet``: the way to the servers of the apps (:class:`Internet`);
    ``capture``: users whose apps' IP packets are kept for
    :func:`propagon.stack.write_ip_pcap` (True: all).
    ``mtu``: largest IP packet (bytes). Times in seconds: ``tx_delay``
    from the arrival of a packet until it can enter a transport block,
    ``rx_delay`` from the end of a transport block until it is decoded,
    ``sched_delay`` until the scheduler can use a report in it. ``k2``:
    grant-to-PUSCH distance in slots. ``sr_period``: slots between the SR
    occasions of a user; ``grant``: ``"dynamic"`` (scheduling requests and
    buffer status reports) or ``"configured"`` (uplink resources without
    asking, as with configured grants). ``harq_s``: longest time HARQ takes,
    for :func:`bearer_for`; ``sdap``: bearers carry SDAP headers;
    ``record``: users whose MAC PDUs are kept in ``log`` for
    :func:`propagon.stack.write_pcap` (True: all)."""

    def __init__(self, traffic, flows: dict | None, n_users: int, mtu: int = 1500, tx_delay: float = 0.0,
                 rx_delay: float = 0.0, sched_delay: float = 0.0, k2: int = 1, sr_period: int = 10,
                 mac: UeMacConfig | None = None, grant: str = "dynamic", sr_grant: int = 200, harq_s: float = 0.010,
                 sdap: bool = True, record=(), apps=(), internet: Internet | None = None, capture=()):
        if grant not in ("dynamic", "configured"):
            raise ValueError("grant is 'dynamic' or 'configured'")
        traffic, flows, apps = Packets.empty() if traffic is None else traffic, flows or {}, list(apps)
        missing = [n for n in traffic.names if n not in flows]
        if missing:
            raise ValueError(f"no 5QI or bearer for the flows {missing}")
        if any(getattr(a, "peer", None) is not None for a in apps):
            raise ValueError("an app with a peer needs a direct link between two devices: Sidelink(apps=[...])")
        self.pk = pk = traffic.sort()
        self.n_users, self.mtu, self.k2, self.grant = int(n_users), int(mtu), int(k2), grant
        self.tx_delay, self.rx_delay, self.sched_delay = tx_delay, rx_delay, sched_delay
        self.sr_period, self.sr_grant = int(sr_period), int(sr_grant)
        self.bearers: list[BearerConfig] = []
        keys: list = []
        self.flow_bearer = []

        def key(v):
            return id(v) if isinstance(v, BearerConfig) else v
        wanted = {key(a.qos): a.qos for a in apps}                    # the apps with the same QoS are one flow
        for v in [flows[name] for name in pk.names] + list(wanted.values()):
            if key(v) not in keys:
                keys.append(key(v))
                qi, sl = v if isinstance(v, tuple) else (v, None)
                self.bearers.append(v if isinstance(v, BearerConfig) else bearer_for(qi, harq_s, slice=sl))
            self.flow_bearer.append(keys.index(key(v)))
        app_flows = [len(pk.names) + list(wanted).index(key(a.qos)) for a in apps]
        self.stacks = [self._make_stack(u, mac, sdap) for u in range(self.n_users)]
        for s in self.stacks:
            s.on_discard = self._discard
        self.views = [UplinkView(sr_grant) for _ in range(self.n_users)]
        # packets of the traffic model and the IP packets they are cut into
        P = len(pk)
        size = np.maximum(np.ceil(pk.bits / 8).astype(np.int64), 4)
        n_ip = (-(-size // self.mtu)).astype(np.intp)                  # 32-bit platforms repeat() only by intp
        self.size, self.first = size, np.r_[0, np.cumsum(n_ip)].astype(np.int64)
        self.of_ip = np.repeat(np.arange(P), n_ip)
        self.left = n_ip.copy()
        self.done, self.drop_t = np.full(P, np.nan), np.full(P, np.nan)
        self.dropped = np.zeros(P, bool)
        self.got_bytes = np.zeros(P)
        self.ip_done = np.full(int(self.first[-1]), np.nan)
        dirs = np.array([x == "UL" for x in pk.flow_dir], bool)
        self.is_ul = dirs[pk.flow] if P else np.zeros(0, bool)
        self.ptr = 0
        self.side = {d: _Side(self, d) for d in ("DL", "UL")}
        self.lost_blocks = {"DL": 0, "UL": 0}
        self.duplicates = 0
        self.record = set(range(self.n_users)) if record is True else set(record)
        self.log: list = []
        self._air: list = []                                          # (time, number, direction, user, PDU, order)
        self.epoch = [0] * self.n_users                               # blocks of an earlier epoch are void
        self.linked = np.ones(self.n_users, bool)                     # the user is connected to its cell
        # what the scheduler learns: (time, PDU order or None for a scheduling request, BSR or None)
        self._events = [[] for _ in range(self.n_users)]
        self._busy: set = set()
        self._count = 0
        self._harq = {"DL": [0] * self.n_users, "UL": [0] * self.n_users}
        self.clock: SlotClock | None = None
        self.group = np.zeros(self.n_users, int)                      # the cell that serves every user
        self.path = self.group.copy()                                 # the cell to which the core network sends
        self.now, self.n = 0.0, 0
        self.meter = None                                             # a propagon.stack.Meter that counts
        self.gateway = Gateway(self, apps, app_flows, internet, capture) if apps else None

    def _make_stack(self, u: int, mac, sdap: bool) -> UserStack:
        return UserStack(self.bearers, self.flow_bearer, mac, self._deliver, sdap)

    def at(self, time: float, action):
        """Call ``action`` at the first slot that starts at ``time`` (s) or
        later; ``now`` is ``time`` for it."""
        self._count += 1
        heapq.heappush(self._air, (max(time, self.now), self._count, None, 0, action, None))

    # -- radio side -----------------------------------------------------------
    def attach(self, radio) -> dict:
        """Connect to a radio; called by it before the first slot. The radio
        gives a ``clock`` (:class:`SlotClock`) and ``serving`` (cell per
        user), or the frames of a :class:`DuplexSimulation`."""
        if len(radio.serving) != self.n_users:
            raise ValueError(f"the traffic is for {self.n_users} users, the radio has {len(radio.serving)}")
        self.group = np.asarray(radio.serving, int)
        self.path = self.group.copy()
        clock = getattr(radio, "clock", None)
        if clock is None:
            P = math.lcm(*[len(f.pattern) for f in radio.frames])
            dl = np.array([[f.kind(p) in "DSXF" for p in range(P)] for f in radio.frames])
            ul = np.array([[f.kind(p) in "UXF" for p in range(P)] for f in radio.frames])
            clock = SlotClock.from_masks(radio.slot_s, dl, ul, max(self.k2, radio.k2))
        self.clock = clock
        # SR occasions: every k-th uplink opportunity of the cell, users spread over them
        P = clock.sr.shape[1]
        per = clock.sr.sum(1)
        self._sr_every = np.maximum(1, np.round(self.sr_period * per / P)).astype(int)
        self._sr_index = np.cumsum(clock.sr, 1) - 1
        self._sr_per = per
        if isinstance(getattr(radio, "sched", None), QosScheduler):
            radio.sched.driver = self
        return self.side

    def where(self, u: int) -> int:
        """The cell in which user ``u`` is now."""
        return int(self.group[u])

    def routed(self, u: int):
        """The core network sends the data of user ``u`` to the cell that
        serves it now."""
        self.path[u] = self.group[u]
        if self.gateway is not None:
            self.gateway.routed(u)

    def inform(self, u: int, addresses, delay: float = 0.0):
        """The core network tells the phone that it should look for servers
        in place of those with the ``addresses``, ``delay`` seconds after it
        has decided so."""
        self.at(self.now + delay + self.tx_delay + self.rx_delay, lambda: self.gateway.rediscover(u, addresses))

    def next_event(self) -> float:
        """No slot that starts before this time (s) changes anything: 0 while
        some user has data or timers at work."""
        if not self._quiet():
            return 0.0
        t = self._air[0][0] if self._air else math.inf
        return min(t, float(self.pk.t[self.ptr]) + self.tx_delay) if self.ptr < len(self.pk) else t

    def _quiet(self) -> bool:
        """No user has data or timers at work."""
        return not (self._busy or any(self._events) or self.side["DL"].unsent.any() or self.side["UL"].unsent.any())

    def _slot(self, d: str, t: float):
        """The start of a slot at time ``t``; the downlink side is called
        first."""
        if d == "UL":
            return self._uplink_slot(t)
        self.n = int(round(t / self.clock.slot_s))
        self._until(t)
        self.now = t
        self._packets(t)
        dl = self.side["DL"].unsent
        for u in sorted(self._busy):
            s = self.stacks[u]
            s.tick(t)
            dl[u] = self._wanted(u, t)
            if s.idle():
                self._busy.discard(u)

    def _wanted(self, u: int, t: float) -> float:
        """Bits that wait for user ``u`` and may be sent now."""
        return 8.0 * self.stacks[u].demand("DL", t)

    def waiting(self, d: str, u: int) -> dict:
        """Bytes that wait for user ``u`` by network slice, as far as the
        network knows. None: signalling, and an uplink request that does not
        say what for."""
        s, v = self.stacks[u], self.views[u]
        if d == "DL" or self.grant == "configured":
            return s.waiting(d, self.now)
        of = {c.group: s.slices.get(c.lcid) for c in reversed(s.channels["UL"])}
        out, left = {}, math.ceil(v.bytes)
        for g in sorted(v.groups, reverse=True):                      # the phone sends what is most urgent first
            size = v.groups[g]
            k = left if size is None else min(math.ceil((1 + v.margin) * size), left)
            if k:
                out[of.get(g)] = out.get(of.get(g), 0) + k
                left -= k
        if left:
            first = of.get(min(v.groups)) if v.groups else None
            out[first] = out.get(first, 0) + left
        return dict(reversed(out.items()))

    def _until(self, t: float):
        """Everything that happens until ``t``: transport blocks that were
        decoded, and actions."""
        while self._air and self._air[0][0] <= t + 1e-9:
            self.now, _, way, u, pdu, order = heapq.heappop(self._air)
            if way is None:
                pdu()
            else:
                self._received(way, u, pdu, order)

    def _received(self, way: str, u: int, pdu: bytes, order):
        self._busy.add(u)
        bsr = self.stacks[u].receive(way, pdu, self.now)
        if way == "UL":
            self._events[u].append((self.now + self.sched_delay, order, bsr))

    def _packets(self, t: float):
        """Packets of the traffic model that are ready for transmission."""
        pk, P = self.pk, len(self.pk)
        while self.ptr < P and pk.t[self.ptr] + self.tx_delay <= t + 1e-9:
            i = self.ptr
            u, f, ul = int(pk.ue[i]), int(pk.flow[i]), bool(self.is_ul[i])
            for x in ip_packets(self.size[i], int(self.first[i]), self.mtu, u, f, ul):
                self._enters(u, "UL" if ul else "DL", f, x, float(pk.t[i]))
            self._busy.add(u)
            self.ptr += 1

    def _enters(self, u: int, d: str, flow: int, packet: bytes, arrival: float):
        self.stacks[u].send(d, flow, packet, arrival)

    def _app_packet(self, u: int, d: str, flow: int, packet: bytes, arrival: float):
        """A packet of an app is ready for transmission."""
        self._busy.add(u)
        self._enters(u, d, flow, packet, arrival)

    def _uplink_slot(self, t: float):
        ul, ck = self.side["UL"].unsent, self.clock
        p = self.n % ck.ul.shape[1]
        if self.grant == "configured":
            for u in range(self.n_users):
                ul[u] = 8.0 * self.stacks[u].demand("UL", t) if u in self._busy else 0.0
            return
        for u in self._busy:
            c = self.group[u]
            if ck.sr[c, p] and self._may_ask(u):
                k = (self.n // ck.sr.shape[1]) * self._sr_per[c] + self._sr_index[c, p]
                if (k - u) % self._sr_every[c] == 0 and self.stacks[u].ue_mac.scheduling_request(t):
                    if self.linked[u]:
                        self._events[u].append((t + ck.sr_end[c, p] + self.sched_delay, None, None))
                    self._requested(u)
        for u, ev in enumerate(self._events):
            c = self.group[u]
            if not ck.ul[c, p]:
                continue
            known = (self.n - ck.lead[c, p]) * ck.slot_s                  # when the grant for this slot went out
            v = self.views[u]
            if ev:
                later = []
                for e in sorted(ev, key=lambda e: e[0]):
                    if e[0] > known + 1e-9:
                        later.append(e)
                    elif e[1] is None:
                        v.request(e[0])
                    elif e[2] is None:
                        v.full(e[1], e[0])
                    else:
                        v.report(e[1], e[2], e[0])
                self._events[u] = later
            ul[u] = 8.0 * math.ceil(v.bytes)

    def _may_ask(self, u: int) -> bool:
        """Does user ``u`` have resources for scheduling requests?"""
        return True

    def _requested(self, u: int):
        """User ``u`` sent a scheduling request in this slot."""

    def _fill(self, d: str, u: int, tbs: int, need: np.ndarray, parts: dict | None = None):
        s, t = self.stacks[u], self.now
        if parts is not None:
            total = sum(parts.values())
            parts = {sl: k / total for sl, k in parts.items()}
        pdu, used = s.build(d, tbs // 8, t, parts=parts)
        order = None
        if d == "UL":
            order = self.views[u].granted(tbs // 8)
        if d == "DL" or self.grant == "configured":
            left = 8.0 * s.demand(d, t)
        else:
            left = 8.0 * math.ceil(self.views[u].bytes)
        self.side[d].unsent[u] = need[u] = left
        self._busy.add(u)
        h = self._harq[d][u]
        self._harq[d][u] = (h + 1) % 16
        if u in self.record:
            self._record(t, d, u, h, pdu)
        return (pdu, order, self.epoch[u], h), 8.0 * used

    def _record(self, t: float, d: str, u: int, harq: int, pdu: bytes):
        self.log.append((t, d, u, harq, self.n, pdu))

    def _listens(self, d: str, u: int) -> bool:
        return True

    def _attempt(self, d: str, u: int, segs, t_end: float, ok: bool):
        """A block was sent (again) in this slot."""

    def _lost(self, d: str, u: int, segs):
        """The radio gave up a block after its last retransmission."""

    def _delivered(self, d: str, u: int, segs, t_done: float):
        if segs[2] == self.epoch[u]:
            self._count += 1
            heapq.heappush(self._air, (t_done + self.rx_delay, self._count, d, u, segs[0], segs[1]))

    # -- packets --------------------------------------------------------------
    def _deliver(self, d: str, packet: bytes, now: float):
        if self.gateway is not None and len(packet) >= 28 and packet[12 if d == "DL" else 16] == 198:
            return self.gateway.delivered(d, packet)
        k = ip_tag(packet)
        i = self.of_ip[k]
        if self.ip_done[k] == self.ip_done[k]:                        # again, after a connection was resumed
            self.duplicates += 1
            return None
        self.ip_done[k] = now
        self.got_bytes[i] += len(packet)
        self.left[i] -= 1
        if self.left[i] == 0:
            self.done[i] = now
        return None

    def _discard(self, packet: bytes, now: float):
        if self.gateway is not None and len(packet) >= 28 and 198 in (packet[12], packet[16]):
            return self.gateway.dropped(packet)
        k = ip_tag(packet)
        i = self.of_ip[k]
        if not self.dropped[i] and np.isnan(self.ip_done[k]):
            self.dropped[i], self.drop_t[i] = True, now
        return None

    def finish(self, t_end: float):
        """Deliver what was decoded by ``t_end``; call after the last slot."""
        self._until(t_end)
        if self.gateway is not None:
            self.gateway.finish(t_end)

    def packets(self, d: str) -> dict:
        """The packets of one direction, in the form of
        ``SimulationResult.packets``."""
        k = self.is_ul == (d == "UL")
        pk = self.pk
        return dict(ue=pk.ue[k].astype(int), t=pk.t[k], bits=pk.bits[k].astype(float), pdb=pk.pdb[k], flow=pk.flow[k],
                    names=pk.names, done=self.done[k], dropped=self.dropped[k], drop_t=self.drop_t[k],
                    acked_bits=8.0 * self.got_bytes[k])

    def totals(self) -> dict:
        """Protocol statistics summed over all users."""
        out: dict = {}
        for s in self.stacks:
            for part, vals in s.totals().items():
                o = out.setdefault(part, {})
                for k, v in vals.items():
                    o[k] = o.get(k, 0) + v
        out["lost_blocks"] = dict(self.lost_blocks)
        return out

    def weights(self, d: str, gain: float) -> np.ndarray:
        """Urgency of every user for :class:`QosScheduler`: 1 + gain times
        the largest -log10(error rate) x waiting time / delay budget over
        its bearers with a deadline (UM bearers) that have data waiting;
        signalling goes before all data. In the uplink the network only knows
        which logical channel groups have data and since when."""
        w = np.ones(self.n_users)
        for u in np.flatnonzero(self.side[d].unsent > 0):
            if self.stacks[u].signalling(d) if d == "DL" else 0 in self.views[u].groups:
                w[u] = 1e6
                continue
            if d == "DL":
                waits = self.stacks[u].head_delay("DL", self.now)
            else:
                v = self.views[u]
                if v.since is None:
                    continue
                waits = [(self.bearers[c.lcid - 4], self.now - v.since) for c in self.stacks[u].channels["UL"]
                         if c.lcid >= 4 and (not v.groups or c.group in v.groups)]
            a = [-math.log10(b.qos.per) * h / b.qos.pdb_s for b, h in waits if b.mode != "AM"]
            if a:
                w[u] += gain * max(a)
        return w


@dataclass
class QosScheduler(ProportionalFair):
    """Proportional fair weighted by urgency (the M-LWDF rule): the metric
    of a user grows with the waiting time of its oldest packet relative to
    the delay budget and with the error rate the 5QI asks for. Works with a
    :class:`StackDriver`, which knows the bearers; users without a
    deadline keep the proportional fair metric. ``gain``: weight of the
    urgency."""
    gain: float = 10.0
    driver: object = field(default=None, repr=False)
    name = "QoS-aware proportional fair"

    def begin(self, direction: str):
        self._w = None if self.driver is None else self.driver.weights(direction, self.gain)

    def allocate(self, users, rate, avg, last, need, free, cap=None):
        w = getattr(self, "_w", None)
        if w is not None:
            avg = np.maximum(avg, 1e-9) / w[users]
        return super().allocate(users, rate, avg, last, need, free, cap)


def flow_statistics(packets: dict, t_end: float, budgets: dict | None = None, warmup: float = 0.0) -> dict:
    """Quality of every traffic flow: per flow name the number of packets,
    the share delivered within the delay budget, the latency (mean and
    percentiles, ms) of the delivered packets and the goodput (Mbit/s).
    ``packets``: from :meth:`StackDriver.packets`; ``budgets``: flow name ->
    delay budget (s), default the packets' own. Packets that arrived before
    ``warmup``, or so late that their budget ends after ``t_end``, are left
    out."""
    out = {}
    for f, name in enumerate(packets["names"]):
        k = packets["flow"] == f
        if not k.any():
            continue
        t, done = packets["t"][k], packets["done"][k]
        b = np.full(k.sum(), budgets[name]) if budgets and name in budgets else packets["pdb"][k]
        keep = (t >= warmup) & (t + np.where(np.isfinite(b), b, 0.0) <= t_end)
        lat = (done - t)[keep]
        ok = np.isfinite(lat)
        with np.errstate(invalid="ignore"):
            inside = ok & (lat <= b[keep] + 1e-9)
        q = np.percentile(lat[ok] * 1e3, [50, 95, 99]) if ok.any() else [np.nan] * 3
        out[name] = dict(packets=int(keep.sum()), delivered=float(ok.mean()) if keep.any() else float("nan"),
                         in_time=float(inside.mean()) if keep.any() else float("nan"),
                         mean_ms=float(lat[ok].mean() * 1e3) if ok.any() else float("nan"),
                         p50_ms=float(q[0]), p95_ms=float(q[1]), p99_ms=float(q[2]),
                         goodput_mbps=float(packets["acked_bits"][k].sum() / max(t_end, 1e-12) / 1e6))
    return out


@dataclass
class StackResult:
    """What a protocol stack run produced. ``driver``: the
    :class:`StackDriver` with all entities; ``duration`` (s); ``use``: share
    of the resource blocks used per direction; ``radio``: the
    :class:`DuplexResult` of a network simulation (else None)."""
    driver: StackDriver
    duration: float
    use: dict = field(default_factory=dict)
    radio: object = None

    def packets(self, direction: str = "DL") -> dict:
        """The traffic model's packets of one direction with their delivery
        times."""
        return self.driver.packets(direction.upper())

    def ip_latency(self, flow: str) -> np.ndarray:
        """Latency (s) of every IP packet of a flow, NaN when it was not
        delivered."""
        d = self.driver
        i = d.pk.names.index(flow)
        return (d.ip_done - d.pk.t[d.of_ip])[d.pk.flow[d.of_ip] == i]

    def flows(self, warmup: float = 0.0) -> dict:
        """:func:`flow_statistics` of every flow with its direction, 5QI and
        RLC mode. The delay budget is the packets' own, or for UM bearers
        that of the 5QI."""
        d, out = self.driver, {}
        budgets = {}
        for f, name in enumerate(d.pk.names):
            b = d.bearers[d.flow_bearer[f]]
            own = d.pk.pdb[d.pk.flow == f]
            if b.mode != "AM" and not (own.size and np.isfinite(own).all()):
                budgets[name] = b.qos.pdb_s
        for way in ("DL", "UL"):
            for name, row in flow_statistics(d.packets(way), self.duration, budgets, warmup).items():
                b = d.bearers[d.flow_bearer[d.pk.names.index(name)]]
                out[name] = dict(direction=way, five_qi=b.qos.value, mode=b.mode, **row)
        return out

    def overhead(self) -> dict:
        """Transport block bytes per byte of delivered IP packets, minus one,
        by direction: ``headers`` (protocol headers, control elements, RLC
        status reports and data sent twice) and ``padding``."""
        t, out = self.driver.totals()["mac"], {}
        for d in ("DL", "UL"):
            pad = t["dl_padding_bytes"] if d == "DL" else t["ue_padding_bytes"]
            total, user = t[d.lower() + "_bytes"], self.driver.packets(d)["acked_bits"].sum() / 8
            if self.driver.gateway is not None:
                user += self.driver.gateway.bytes[d]
            if user:
                out[d] = dict(headers=float((total - pad) / user - 1), padding=float(pad / user))
        return out

    @property
    def apps(self) -> dict:
        """The apps that ran, with their results, by name."""
        return {} if self.driver.gateway is None else self.driver.gateway.apps

    # -- connection control
    def _control(self):
        if not hasattr(self.driver, "links"):
            raise ValueError("in this run all users were connected from the start; give control=ControlConfig(...)")
        return self.driver

    def messages(self, user: int | None = None) -> list:
        """The RRC messages (:class:`propagon.stack.Signal`) of one phone or
        of all."""
        return self._control().signals(user)

    def connections(self, user: int | None = None) -> list:
        """All attempts to connect (:class:`propagon.stack.Connection`)."""
        return self._control().connections(user)

    def moves(self, user: int | None = None) -> list:
        """All handovers and re-establishments
        (:class:`propagon.stack.Move`)."""
        return self._control().moves(user)

    def failures(self, user: int | None = None) -> list:
        """(time, user, cause) of expired timers and other failures."""
        return self._control().failures(user)

    def states(self, user: int = 0) -> list:
        """(time, state) whenever a phone changed between ``"idle"``,
        ``"inactive"`` and ``"connected"``."""
        return list(self._control().links[user].states)

    def power(self, user: int = 0, model=None):
        """Relative power (:class:`propagon.stack.PowerResult`) of a phone
        over the run with a :class:`propagon.stack.PowerModel`."""
        return self._control().power(user, model)

    def summary(self) -> dict:
        t = self.driver.totals()
        keep = {k: t[k] for k in ("rlc_dl", "rlc_ul", "pdcp_dl", "pdcp_ul", "mac", "lost_blocks")}
        return dict(duration_s=self.duration, flows=self.flows(), apps={k: a.summary() for k, a in self.apps.items()},
                    use=self.use, overhead=self.overhead(), **keep)
