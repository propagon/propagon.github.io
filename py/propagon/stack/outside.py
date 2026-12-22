"""Packets from outside in the simulated network.

:class:`Outside` runs a :class:`propagon.stack.ProtocolBench` or
:class:`propagon.stack.DriveTest` step by step and lets another program hand
over packets at any time in between: a real application
(:class:`propagon.stack.Emulation`), or another simulator. The packets cross
the whole protocol stack and the radio, and come out with the time at which
they arrived::

    net = Outside(ProtocolBench(), {"data": 9}, on_packet=print)
    net.send(0, "DL", b"hello")
    net.advance(0.1)                   # prints 0 DL b'hello' and two times
    result = net.finish()
"""
from __future__ import annotations

import math
from collections import OrderedDict, deque
from dataclasses import replace

from ..system.mobility import DT
from ..system.traffic import Packets
from .bearers import ip_tag
from .control import ConnectionDriver
from .driver import StackDriver
from .internet import RESOLVER

__all__ = ["Outside"]


class _FromOutside:
    """Joined to a driver: tells packets of the outside from its own, and
    whose they are."""
    outside: Outside

    def _make_stack(self, u, mac, sdap):
        s = super()._make_stack(u, mac, sdap)
        inner = s.deliver

        def deliver(d, packet, now):
            self._user = u
            inner(d, packet, now)
        s.deliver = deliver
        return s

    def _deliver(self, d, packet, now):
        if not self.outside._arrives(self._user, d, packet, now) and self._own(self._user, packet):
            super()._deliver(d, packet, now)

    def _own(self, u: int, packet: bytes) -> bool:
        """Is it a packet of the simulated traffic or apps? What is left are
        packets from outside that arrive a second time, after a connection was
        resumed."""
        if self.gateway is not None and len(packet) >= 28:
            a, b = (int.from_bytes(packet[i:i + 4], "big") for i in (12, 16))
            if {a, b} & {RESOLVER, *self.gateway.servers}:
                return True
        k = ip_tag(packet)
        if k >= len(self.of_ip):
            return False
        i = int(self.of_ip[k])
        rest = int(self.size[i]) - (k - int(self.first[i])) * self.mtu
        return int(self.pk.ue[i]) == u and abs(len(packet) - min(rest, self.mtu)) <= 4

    def next_event(self) -> float:
        return 0.0                                                    # something may come at any time


class _Driver(_FromOutside, StackDriver):
    pass


class _ControlledDriver(_FromOutside, ConnectionDriver):
    pass


class Outside:
    """A simulated network that takes packets from outside.

    ``radio``: a :class:`propagon.stack.ProtocolBench` or
    :class:`propagon.stack.DriveTest`, whose own traffic and apps go on as
    usual; its ``duration`` is the longest time that can be simulated.
    ``flows``: name -> 5QI or :class:`propagon.stack.BearerConfig` (as for
    :class:`propagon.stack.StackDriver`) of the packets from outside.
    ``on_packet(user, direction, packet, time, delay)`` is called when a
    packet has crossed the network, and ``on_drop`` with the same arguments
    when the network has given one up (times in s). A packet that the radio
    has lost on a bearer without acknowledgements just never arrives.

    ``driver``: the protocol stacks; ``now``: everything up to this time (s)
    has happened."""

    def __init__(self, radio, flows: dict | None = None, on_packet=None, on_drop=None):
        ignore = lambda *_: None
        self.on_packet, self.on_drop = on_packet or ignore, on_drop or ignore
        self.radio = radio
        mine = {"outside": 9} if flows is None else dict(flows)
        old_t, old_f, control = radio.traffic, radio.flows, radio.control
        have = Packets.empty() if old_t is None else old_t
        both = set(mine) & set(have.names)
        if both:
            raise ValueError(f"the traffic of the radio has flows with the same names: {sorted(both)}")
        self._flow = {name: len(have.names) + i for i, name in enumerate(mine)}
        traffic = replace(have, names=[*have.names, *mine], flow_dir=[*have.flow_dir[:len(have.names)], *["DL"] * len(mine)])
        kind = type("Driver", (_Driver if control is None else _ControlledDriver,), {"outside": self})
        try:
            radio.traffic, radio.flows = traffic, {**(old_f or {}), **mine}
            self.driver = radio._stacks(kind)
        finally:
            radio.traffic, radio.flows = old_t, old_f
        self.flows = list(mine)
        self._way: list = [{"DL": OrderedDict(), "UL": OrderedDict()} for _ in self.driver.stacks]
        for u, s in enumerate(self.driver.stacks):
            s.on_discard = lambda packet, now, u=u: self._dropped(u, packet, now)
        self._slots = radio._slots(self.driver)
        self.now, self._next, self._done = 0.0, 0.0, False
        self._begin()

    def _begin(self):
        self._next = next(self._slots, math.inf)

    @property
    def next_time(self) -> float:
        """When the next slot begins or the next event is due (s); inf after
        the last slot."""
        air = self.driver._air
        return min(self._next, air[0][0]) if air else self._next

    @property
    def next_slot(self) -> float:
        """When the next slot begins (s); inf after the last one."""
        return self._next

    # -- packets --------------------------------------------------------------------
    @staticmethod
    def _key(packet: bytes) -> bytes:
        """What the network does not change in a packet: queues may mark the
        class of service, and that changes the checksum."""
        return packet[2:10] + packet[12:]

    def send(self, user: int, direction: str, packet: bytes, flow: str | None = None, at: float | None = None):
        """Hand over a packet for the ``"DL"`` (at the base station) or the
        ``"UL"`` (at the phone). ``flow``: its name, by default the first;
        ``at``: when it is there (s), by default now."""
        if direction not in ("DL", "UL"):
            raise ValueError("the direction is 'DL' or 'UL'")
        if not 0 <= user < self.driver.n_users:
            raise ValueError(f"there is no user {user}")
        t = self.now if at is None else at
        if t < self.now - 1e-9:
            raise ValueError(f"it is {self.now} s already, too late for a packet at {t} s")
        drv, f = self.driver, self._flow[self.flows[0] if flow is None else flow]
        self._way[user][direction].setdefault(self._key(packet), deque()).append(t)
        drv.at(t + drv.tx_delay, lambda: drv._app_packet(user, direction, f, packet, t))

    def _since(self, u: int, d: str, packet: bytes) -> float | None:
        """When a packet entered the network, None if it isn't from
        outside."""
        way, k = self._way[u][d], self._key(packet)
        times = way.get(k)
        if times is None:
            return None
        t = times.popleft()
        if not times:
            del way[k]
        return t

    def _arrives(self, u: int, d: str, packet: bytes, now: float) -> bool:
        t = self._since(u, d, packet)
        if t is None:
            return False
        self.on_packet(u, d, packet, now, now - t)
        return True

    def _dropped(self, u: int, packet: bytes, now: float):
        for d in ("DL", "UL"):
            t = self._since(u, d, packet)
            if t is not None:
                self.on_drop(u, d, packet, now, now - t)
                return
        if self.driver._own(u, packet):
            self.driver._discard(packet, now)

    def under_way(self, user: int, direction: str) -> int:
        """Number of packets that are in the network now, or that the radio
        has lost."""
        return sum(len(t) for t in self._way[user][direction].values())

    def forget(self, before: float):
        """Forget packets that entered before this time (s) and never came
        out. In a long run this keeps the memory small."""
        for ways in self._way:
            for way in ways.values():
                while way:
                    k = next(iter(way))
                    if way[k][-1] >= before:
                        break
                    del way[k]

    # -- time -------------------------------------------------------------------------
    def advance(self, t: float):
        """Simulate everything up to and including ``t`` (s), at most the
        ``duration`` of the radio."""
        t = min(t, self.radio.duration)
        while self._next <= t + 1e-12:
            begin = self._next
            self.driver._until(begin)                                 # with the time of every event
            self.now = max(self.now, begin)
            self._next = next(self._slots, math.inf)
        self.driver._until(t)
        self.now = max(self.now, t)

    def finish(self):
        """End the simulation; returns the result of the radio, as its method
        ``run`` does, for the time that was simulated."""
        if self._done:
            raise ValueError("the simulation has ended before")
        self._done, r = True, self.radio
        planned, frames = r.duration, getattr(r, "frames", None)
        n = round(min(self._next, planned) / r.slot_s)                # slots that have begun
        r.duration = n * r.slot_s
        if frames is not None:
            r.frames = min(max(math.ceil(r.duration / DT - 1e-6), 1), frames)
        try:
            return r._result(self.driver, r._finish(self.driver))
        finally:
            r.duration = planned
            if frames is not None:
                r.frames = frames
