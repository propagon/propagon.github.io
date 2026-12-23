"""Real programs on simulated phones, in real time.

An :class:`Emulation` runs a :class:`propagon.stack.ProtocolBench` or
:class:`propagon.stack.DriveTest` in step with the clock on the wall and
sends the packets of real programs through it. Every packet crosses SDAP,
PDCP, RLC, MAC, the radio, the core network and the Internet of the
simulation, and comes out when it would have come out of a real network::

    phone, server = NetworkSpace("10.45.0.2"), NetworkSpace("10.45.0.1")      # Linux
    with Emulation(ProtocolBench(duration=60), [phone.port], server.port):
        web = server.popen(["python3", "-m", "http.server", "80"])
        phone.run(["curl", "-O", "http://10.45.0.1/file"])

Packets come in through ports: a TUN device, UDP datagrams
(:mod:`propagon.stack.tunnel`), the sockets of a proxy
(:class:`propagon.stack.Proxy`), or a function (:class:`Port`).
"""
from __future__ import annotations

import gc
import ipaddress
import threading
from dataclasses import dataclass, field

from ..realtime import Lateness, Pacer, WallClock
from .drive import DriveTest
from .internet import Internet
from .ip import ICMP, TCP, UDP, ip_address, ip_text
from .outside import Outside
from .pdcp import MAX_SDU

__all__ = ["Emulation", "FlowCount", "PacketFilter", "Port"]

_PROTOCOLS = {"icmp": ICMP, "tcp": TCP, "udp": UDP}
PHONES = ip_address("10.45.0.2")                                      # phone u has the address 10.45.0.(2 + u)
SERVER = ip_address("10.45.0.1")


class Port:
    """Where packets enter and leave an emulation. This one is for programs
    that call it: ``deliver`` is a function that gets every packet that comes
    out, and :meth:`send` puts one in. Call ``send`` from ``deliver`` or from
    an action (:meth:`Emulation.at`), not from another thread.

    A subclass lists in ``sockets`` what the loop has to watch (sockets or
    file descriptors) and implements :meth:`readable`."""

    def __init__(self, deliver=None):
        self._function = deliver
        self.sockets: list = []
        self.send = None                                              # set by the emulation

    def deliver(self, packet: bytes):
        """A packet comes out of the simulated network."""
        if self._function is not None:
            self._function(packet)

    def begin(self, emulation: "Emulation"):
        """The emulation starts."""

    def readable(self, source):
        """One of the ``sockets`` has something to read."""

    def close(self):
        """The emulation is over."""


@dataclass(frozen=True)
class PacketFilter:
    """Which packets belong to a service (the packet filters of TS 23.501
    Clause 5.7.6). ``qos``: 5QI, or a
    :class:`propagon.stack.BearerConfig`; ``protocol``: ``"udp"``,
    ``"tcp"``, ``"icmp"`` or a number; ``port``: of the server, a number or
    (first, last); ``phone_port``: the same at the phone; ``address``: of the
    server, for example ``"10.45.0.1"`` or ``"192.0.2.0/24"``; ``dscp``: class of
    service in the packet. What is None fits everything."""
    qos: object
    protocol: str | int | None = None
    port: int | tuple | None = None
    phone_port: int | tuple | None = None
    address: str | None = None
    dscp: int | None = None

    def __post_init__(self):
        p = self.protocol
        if isinstance(p, str) and p.lower() not in _PROTOCOLS:
            raise ValueError(f"the protocol is one of {sorted(_PROTOCOLS)} or a number, not {p!r}")
        number = _PROTOCOLS[p.lower()] if isinstance(p, str) else p
        spans = [None if x is None else (x, x) if isinstance(x, int) else tuple(x) for x in (self.port, self.phone_port)]
        net = None
        if self.address is not None:
            n = ipaddress.ip_network(self.address, strict=False)
            net = int(n.network_address), int(n.netmask)
        object.__setattr__(self, "_test", (number, *spans, net))

    def fits(self, direction: str, packet: bytes) -> bool:
        """Does it fit an IPv4 packet?"""
        number, there, here, net = self._test
        if number is not None and packet[9] != number or self.dscp is not None and packet[1] >> 2 != self.dscp:
            return False
        up = direction == "UL"
        if net is not None and int.from_bytes(packet[16:20] if up else packet[12:16], "big") & net[1] != net[0]:
            return False
        if there is None and here is None:
            return True
        h = 4 * (packet[0] & 15)
        if packet[9] not in (TCP, UDP) or len(packet) < h + 4 or packet[6] & 31 or packet[7]:     # a later fragment
            return False
        source, target = int.from_bytes(packet[h:h + 2], "big"), int.from_bytes(packet[h + 2:h + 4], "big")
        phone, server = (source, target) if up else (target, source)
        return (there is None or there[0] <= server <= there[1]) and (here is None or here[0] <= phone <= here[1])


@dataclass
class FlowCount:
    """The packets of one phone in one direction. ``packets`` and ``bytes``
    that entered; ``arrived`` and ``arrived_bytes``; ``dropped``: given up by
    the queues of the network; ``delay``: a
    :class:`propagon.realtime.Lateness` with the time that packets needed to
    cross the radio network (s)."""
    packets: int = 0
    bytes: int = 0
    arrived: int = 0
    arrived_bytes: int = 0
    dropped: int = 0
    delay: Lateness = field(default_factory=lambda: Lateness(0.1))

    def summary(self) -> dict:
        """The numbers, delays in ms."""
        d = self.delay
        return {"packets": self.packets, "bytes": self.bytes, "arrived": self.arrived,
                "arrived_bytes": self.arrived_bytes, "dropped": self.dropped, "p50_ms": 1e3 * d.percentile(50),
                "p99_ms": 1e3 * d.percentile(99), "worst_ms": 1e3 * d.worst}


class Emulation:
    """The packets of real programs on a simulated network.

    ``radio``: a :class:`propagon.stack.ProtocolBench` or
    :class:`propagon.stack.DriveTest`; what it simulates by itself (traffic,
    apps, controllers) goes on, and its ``duration`` is the longest time that
    the emulation can last. ``phones``: a :class:`Port` for every phone, or
    {user: port}; phone ``u`` has the address 10.45.0.(2 + u).
    ``server``: the port at the other end, which gets all packets that are not
    for a phone, or {address or network: port}, the closest network first.
    Phones reach each other, too.

    ``qos``: 5QI or :class:`propagon.stack.BearerConfig` of all packets that
    no :class:`PacketFilter` in ``filters`` fits (the first one that fits
    counts). ``internet``: between the base station and the server; the
    default adds nothing but 1 ms for the core network, because real servers
    bring their own Internet along.

    ``clock``, ``tolerance`` and ``limit`` as for
    :class:`propagon.realtime.Pacer`, whose steps are the slots of the radio
    (by default a wall clock that spends the last 0.3 ms of every wait in a
    busy loop: a program that sleeps until a slot begins often misses it by
    0.1 ms, and a packet that misses its slot has to wait for the next one):
    ``pace.late`` tells how late they were, ``pace.slips`` when the computer was
    too slow and the simulated time stood still. ``release`` counts how long
    after the right time packets came out. ``capture``: keep the packets for
    :meth:`write_pcap`.

    Use it in a ``with`` statement, where it runs in a thread of its own, or
    call :meth:`run`. Afterwards ``result`` is the result of the radio and
    ``counts[user, direction]`` a :class:`FlowCount`. An emulation runs
    once."""

    def __init__(self, radio, phones=(), server=None, filters=(), qos=9, internet: Internet | None = None, clock=None,
                 tolerance: float = 1e-3, limit: float = 0.1, capture: bool = False):
        self.radio, self.filters = radio, list(filters)
        self.internet = internet or Internet(distance_km=0.0, core_delay=0.001)
        self.phones = dict(phones) if isinstance(phones, dict) else dict(enumerate(phones))
        servers = server if isinstance(server, dict) else {} if server is None else {"0.0.0.0/0": server}
        for u in self.phones:
            if not 0 <= u < radio.n_users:
                raise ValueError(f"there is no user {u}")
        nets = [(ipaddress.ip_network(a, strict=False), p) for a, p in servers.items()]
        self._servers = [(int(n.network_address), int(n.netmask), p)
                         for n, p in sorted(nets, key=lambda x: -x[0].prefixlen)]
        flows = {"default": qos, **{f"filter {i}": f.qos for i, f in enumerate(self.filters)}}
        self.net = Outside(radio, flows, self._crossed, self._dropped)
        self._prepare()
        self._flows = [(f, f"filter {i}") for i, f in enumerate(self.filters)]
        drv = self.net.driver
        self.up = [self.internet.wire(drv, self._at_core, [0, u, 0]) for u in range(radio.n_users)]
        self.down = [self.internet.wire(drv, lambda p, u=u: self._enter(u, "DL", p), [0, u, 1])
                     for u in range(radio.n_users)]
        self.pace = Pacer(WallClock(spin=3e-4) if clock is None else clock, tolerance, limit)
        self.release = Lateness(tolerance)
        self.counts = {(u, d): FlowCount() for u in range(radio.n_users) for d in ("DL", "UL")}
        self.strange = 0                                              # not IPv4, too long for the radio, or no target
        self.log: list | None = [] if capture else None
        self.result = self.error = None
        self._stop, self._thread, self._ran = threading.Event(), None, False
        self._ready = threading.Event()
        self._owner: dict = {}
        for u, p in self.phones.items():
            self._join(p, lambda packet, u=u: self._from_phone(u, packet))
        for *_, p in self._servers:
            self._join(p, self._from_server)

    def _prepare(self):
        """Fill the tables of the radio that a simulation computes when it
        needs them for the first time: 0.2 s are too long when the clock
        runs."""
        r = self.radio
        if isinstance(r, DriveTest):
            for ab in r._ab.values():
                for size in {k * int(p) for n, p in zip(r.rbgs, r.rbg_prbs) for k in range(1, int(n) + 1)}:
                    ab.thresholds_db(size, r.target_bler)
                    ab.tbs_list(size)

    def _join(self, port: Port, send):
        if port.send is not None:
            raise ValueError("a port belongs to one place in one emulation")
        port.send = send

    @staticmethod
    def address(user: int) -> str:
        """The address of a phone."""
        return ip_text(PHONES + user)

    @property
    def now(self) -> float:
        """The simulated time (s)."""
        return self.net.driver.now

    def at(self, time: float, action):
        """Call ``action`` at ``time`` (s) of the emulation. Before the start,
        from an action or from a port, not from another thread."""
        self.net.driver.at(time, action)

    # -- the way of a packet ---------------------------------------------------------
    def _time(self) -> float:
        """When a packet that is here now has entered."""
        return max(self.pace.clock.now(), self.net.now, self.net.driver.now)

    @staticmethod
    def _fits(packet: bytes) -> bool:
        """Is it an IPv4 packet that the radio network can carry?"""
        return 20 <= len(packet) < MAX_SDU and packet[0] >> 4 == 4     # SDAP adds one byte

    def _from_phone(self, u: int, packet: bytes):
        if not self._fits(packet):
            self.strange += 1
            return
        t = self._time()
        self._keep(t, "phone", packet)
        self._enter(u, "UL", packet, t)

    def _from_server(self, packet: bytes):
        u = int.from_bytes(packet[16:20], "big") - PHONES if self._fits(packet) else -1
        if not 0 <= u < len(self.down):
            self.strange += 1
            return
        t = self._time()
        self._keep(t, "server", packet)
        self.net.driver.at(t, lambda: self.down[u].send(packet))

    def _enter(self, u: int, d: str, packet: bytes, t: float | None = None):
        """A packet reaches the radio network."""
        c = self.counts[u, d]
        c.packets += 1
        c.bytes += len(packet)
        flow = next((name for f, name in self._flows if f.fits(d, packet)), "default")
        self.net.send(u, d, packet, flow, self.net.driver.now if t is None else t)

    def _crossed(self, u: int, d: str, packet: bytes, t: float, delay: float):
        c = self.counts[u, d]
        c.arrived += 1
        c.arrived_bytes += len(packet)
        c.delay.add(delay)
        if d == "UL":
            self.up[u].send(packet)
        else:
            self._out(self.phones.get(u), "phone", packet)

    def _dropped(self, u: int, d: str, packet: bytes, t: float, delay: float):
        self.counts[u, d].dropped += 1

    def _at_core(self, packet: bytes):
        """A packet of a phone has left the mobile network."""
        a = int.from_bytes(packet[16:20], "big")
        if 0 <= a - PHONES < len(self.down) and a - PHONES in self.phones:                        # to another phone
            self.down[a - PHONES].send(packet)
            return
        self._out(next((p for net, mask, p in self._servers if a & mask == net), None), "server", packet)

    def _out(self, port: Port | None, place: str, packet: bytes):
        if port is None:
            self.strange += 1
            return
        self._keep(self.now, place, packet)
        self.release.add(self.pace.clock.now() - self.now)
        port.deliver(packet)

    def _keep(self, t: float, place: str, packet: bytes):
        if self.log is not None:
            self.log.append((t, place, packet))

    # -- the loop ------------------------------------------------------------------------
    def run(self, seconds: float | None = None):
        """Work for ``seconds`` (default: the duration of the radio) or until
        :meth:`stop`; returns the result."""
        if self._ran:
            raise ValueError("an emulation runs once")
        self._ran = True
        net, pace, clock = self.net, self.pace, self.pace.clock
        ports = list(dict.fromkeys([*self.phones.values(), *(p for *_, p in self._servers)]))
        if isinstance(self.radio.ric, Port):                          # a controller in another program
            ports.append(self.radio.ric)
        end = self.radio.duration if seconds is None else min(seconds, self.radio.duration)
        prune = 10.0
        gc.collect()
        gc.freeze()                                                   # what is there will stay: shorter pauses
        try:
            for p in ports:
                p.begin(self)
            clock.start()
            self._ready.set()
            while not self._stop.is_set():
                t = net.next_time
                if t >= end:
                    break
                sockets = {s: p for p in ports for s in p.sockets}
                for s in clock.wait(t, list(sockets)):
                    if s in sockets[s].sockets:                       # not closed by the one before
                        sockets[s].readable(s)
                t = min(clock.now(), net.next_slot, end)              # one slot, then look at the ports again
                if t == net.next_slot and t < end:
                    pace.begin(t)
                net.advance(t)
                if t > prune:
                    net.forget(t - 10.0)
                    prune = t + 5.0
            self.result = net.finish()
        finally:
            gc.unfreeze()
            self._ready.set()
            for p in ports:
                p.close()
        return self.result

    def stop(self):
        """End it soon; may be called from any thread."""
        self._stop.set()

    def start(self):
        """Run in a thread of its own, and return as soon as packets are
        taken."""
        def work():
            try:
                self.run()
            except BaseException as e:                                # noqa: BLE001 - raised again by join
                self.error = e
        self._thread = threading.Thread(target=work, name="emulation", daemon=True)
        self._thread.start()
        self._ready.wait()

    def join(self):
        """Wait for the end after :meth:`start`; returns the result."""
        self._thread.join()
        if self.error is not None:
            raise self.error
        return self.result

    def __enter__(self) -> "Emulation":
        self.start()
        return self

    def __exit__(self, kind, *_):
        self.stop()
        if kind is None:
            self.join()
        else:
            self._thread.join()

    # -- afterwards --------------------------------------------------------------------------
    def write_pcap(self, path, place: str = "phone") -> int:
        """Write the packets to a pcap file for Wireshark, as a capture shows
        them on the ``"phone"`` or at the ``"server"``; needs
        ``capture=True``. Returns their number."""
        from .pcap import _write
        if self.log is None:
            raise ValueError("nothing was captured: Emulation(..., capture=True)")
        if place not in ("phone", "server"):
            raise ValueError("place is 'phone' or 'server'")
        rows = sorted((x for x in list(self.log) if x[1] == place), key=lambda x: x[0])
        return _write(path, ((t, p) for t, _, p in rows), 101)        # LINKTYPE_RAW: IP packets

    def summary(self) -> dict:
        """How punctual the emulation was, and the traffic by phone and
        direction."""
        return {"slots": self.pace.late.summary(), "release": self.release.summary(), "slips": len(self.pace.slips),
                "slipped_s": self.pace.slipped, "strange": self.strange,
                "phones": {u: {d: self.counts[u, d].summary() for d in ("DL", "UL")} for u in self.phones}}
