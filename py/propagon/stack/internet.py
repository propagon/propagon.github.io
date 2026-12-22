"""Between the base station and the servers: the core network, the
Internet, and the hosts at both ends."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, replace

import numpy as np

from .compute import Computer, Processor
from .ip import (ACK, FIN, ICMP, RST, SYN, TCP, UDP, icmp_echo, ip_address, mark_congestion, read_packet, tcp_packet,
                 udp_packet)
from .payloads import dns_answer, dns_read
from .tcp import TcpConfig, TcpEndpoint

__all__ = ["EventClock", "Gateway", "Host", "Internet", "Path", "Wire"]

RESOLVER = ip_address("198.18.0.53")                                  # 198.18.0.0/15 is for tests (RFC 2544)
_SERVERS = ip_address("198.18.1.0")
_PHONES = ip_address("10.45.0.0")
LINK_MTU = 1358                                                       # TS 23.501 Clause 5.6.10.4, NOTE 2: IPv4 in GTP-U


class EventClock:
    """Simulated time without a radio: runs actions in the order of their
    times."""

    def __init__(self):
        self.now = 0.0
        self._heap: list = []
        self._count = 0

    def at(self, time: float, action):
        """Call ``action`` at ``time`` (s)."""
        self._count += 1
        heapq.heappush(self._heap, (max(time, self.now), self._count, action))

    def run(self, until: float = math.inf):
        """Run until ``until`` or until nothing is left to do."""
        while self._heap and self._heap[0][0] <= until:
            self.now, _, action = heapq.heappop(self._heap)
            action()
        if until < math.inf:
            self.now = until


@dataclass
class Internet:
    """The way from the base station to a server and back.

    ``distance_km``: from the core network to the server, as the crow flies;
    0 for a server at the edge of the network. Cables are longer
    (:attr:`cable_km`), and light in glass needs 5 us per km (ITU-T G.114).
    ``core_delay``: between the base station and the exit of the core network
    (s); 3GPP plans with 1 to 20 ms, by service (TS 23.501 Table 5.7.4-1).
    ``jitter``, ``loss``, ``rate``, ``queue`` and ``mark``: of every
    direction, as for :class:`Wire`. Routers and servers take no time of
    their own."""
    distance_km: float = 500.0
    core_delay: float = 0.005
    jitter: float = 0.0
    loss: float = 0.0
    rate: float = math.inf
    queue: float = math.inf
    mark: float = math.inf

    @property
    def cable_km(self) -> float:
        """Length of the route (ITU-T G.826 Clause 7.2.1): 1.5 times the
        distance, 1.25 times from 1200 km on."""
        d = self.distance_km
        return 1.5 * d if d < 1000 else max(1500.0, 1.25 * d)

    @property
    def delay(self) -> float:
        """One way (s)."""
        return self.core_delay + 5e-6 * self.cable_km

    def wire(self, clock, deliver, seed=0) -> "Wire":
        """One direction of the way."""
        return Wire(clock, deliver, self.delay, self.jitter, self.loss, self.rate, self.queue, self.mark, seed)

    def path(self, gateway: "Gateway", app, k: int) -> "Path":
        """The way of one app, the ``k``-th of a simulation."""
        return Path(gateway, app, self, k)


class Wire:
    """One direction of a path through the network.

    ``deliver``: called with every packet that arrives; ``delay`` (s);
    ``jitter``: mean of an exponentially distributed extra delay (s), which
    never changes the order of the packets; ``loss``: probability;
    ``rate``: of the narrowest link (bit/s), with a queue of ``queue`` bytes
    in front of it, from which packets drop when it is full; ``mark``:
    packets that would wait longer than this (s) are marked instead, if
    they allow it (ECN). ``last``: when the last packet so far arrives."""

    def __init__(self, clock, deliver, delay: float = 0.0, jitter: float = 0.0, loss: float = 0.0,
                 rate: float = math.inf, queue: float = math.inf, mark: float = math.inf, seed=0):
        self.clock, self.deliver, self.delay, self.jitter, self.loss = clock, deliver, delay, jitter, loss
        self.rate, self.queue, self.mark = rate, queue, mark
        self._rng = np.random.default_rng(seed)
        self._free = self.last = 0.0
        self.stats = dict(packets=0, bytes=0, lost=0, dropped=0, marked=0)

    @property
    def waiting(self) -> float:
        """Time a packet would wait now for the narrowest link (s)."""
        return max(self._free - self.clock.now, 0.0)

    def send(self, packet: bytes):
        now, n, st = self.clock.now, len(packet), self.stats
        st["packets"] += 1
        st["bytes"] += n
        if self.loss and self._rng.random() < self.loss:
            st["lost"] += 1
            return
        t = now
        if self.rate < math.inf:
            wait = self.waiting
            if wait * self.rate / 8 + n > self.queue:
                st["dropped"] += 1
                return
            if wait > self.mark and packet[1] & 3:
                packet = mark_congestion(packet)
                st["marked"] += 1
            t = self._free = now + wait + 8 * n / self.rate
        t += self.delay + (self._rng.exponential(self.jitter) if self.jitter else 0.0)
        self.last = t = max(t, self.last)
        self.clock.at(t, lambda: self.deliver(packet))


class Host:
    """A computer on the network with one address: its sockets.

    ``output``: called with every packet it sends."""

    def __init__(self, clock, address, output=None, config: TcpConfig | None = None):
        self.clock, self.address, self.output = clock, ip_address(address), output
        self.config = config
        self.tcp: dict = {}                                           # (port, peer, peer port) -> endpoint
        self.listening: dict = {}                                     # port -> function that takes a new endpoint
        self.udp: dict = {}                                           # port -> function (source, port, data)
        self._port = 49152                                            # RFC 6335: first dynamic port
        self._number = 0
        self.on_echo = None

    def port(self) -> int:
        """A free port."""
        self._port = 49152 if self._port >= 65535 else self._port + 1
        return self._port

    def _initial(self) -> int:
        self._number = (self._number + 64021) & 0xFFFFFFFF            # any number will do in a simulation
        return self._number

    def connect(self, address, port: int, config: TcpConfig | None = None, **callbacks) -> TcpEndpoint:
        """Open a TCP connection; ``callbacks``: ``on_open``, ``on_data`` and
        ``on_close`` of :class:`TcpEndpoint`."""
        me, peer = self.port(), ip_address(address)
        e = TcpEndpoint(self.clock, self.output, (self.address, me), (peer, port), config or self.config,
                        number=self._initial(), **callbacks)
        self.tcp[me, peer, port] = e
        e.connect()
        return e

    def listen(self, port: int, accept, config: TcpConfig | None = None):
        """Take connections on ``port``: ``accept`` is called with every new
        :class:`TcpEndpoint` and sets its callbacks."""
        self.listening[port] = (accept, config or self.config)

    def send_udp(self, port: int, address, peer_port: int, data: bytes, **ip):
        """Send a datagram from ``port``."""
        self.output(udp_packet(self.address, port, ip_address(address), peer_port, data, **ip))

    def ping(self, address, ident: int, number: int, size: int = 56):
        """Send an ICMP echo request; the answers go to ``on_echo``, which is
        called with (identifier, number)."""
        self.output(icmp_echo(self.address, ip_address(address), ident, number, bytes(size)))

    def receive(self, packet: bytes):
        """A packet for this host has arrived."""
        p = read_packet(packet)
        if p.protocol == TCP:
            key = (p.dport, p.src, p.sport)
            e = self.tcp.get(key)
            if e is None and p.flags & SYN and not p.flags & ACK and p.dport in self.listening:
                accept, cfg = self.listening[p.dport]
                e = self.tcp[key] = TcpEndpoint(self.clock, self.output, (self.address, p.dport), (p.src, p.sport), cfg,
                                                number=self._initial())
                accept(e)
                e.listen()
            if e is not None:
                e.receive(p)
            elif not p.flags & RST:                                   # nobody is here (RFC 9293 Section 3.10.7.1)
                a = p.ack if p.flags & ACK else 0
                n = p.seq + len(p.payload) + bool(p.flags & SYN) + bool(p.flags & FIN)
                self.output(tcp_packet(self.address, p.dport, p.src, p.sport, a, n, RST | ACK, 0))
        elif p.protocol == UDP:
            f = self.udp.get(p.dport)
            if f is not None:
                f(p.src, p.sport, p.payload)
        elif p.protocol == ICMP and p.sport == 0x0800:
            self.output(icmp_echo(self.address, p.src, p.dport, p.seq, p.payload, reply=True))
        elif p.protocol == ICMP and self.on_echo is not None:
            self.on_echo(p.dport, p.seq)


class Path:
    """The way of one app between the base station and its server, and to the
    name server. ``up`` and ``down``: the :class:`Wire` objects of the two
    directions."""

    def __init__(self, gateway: "Gateway", app, net, k: int):
        clock = gateway.driver
        app.server = server = Host(clock, _SERVERS + k)
        app.hosts, gateway.servers[server.address] = {server.address: server}, app
        self.gateway, self.app = gateway, app
        self.up = net.wire(clock, gateway.tap(app, "server", server.receive), [app.seed, k, 0])
        self.down = net.wire(clock, lambda p: gateway.enter("DL", app, p), [app.seed, k, 1])
        server.output = gateway.tap(app, "server", self.down.send)

    def begin(self):
        """The app starts."""

    def send(self, packet: bytes):
        """The base station passes on a packet of the phone."""
        self.up.send(packet)

    @property
    def address(self) -> int:
        """What the name server says when it is asked for the server."""
        return self.app.server.address

    def routed(self):
        """The core network sends the data of the phone to another cell."""

    def submit(self, host: "Host", work: float, done) -> tuple:
        """The server ``host`` computes; as :meth:`Computer.submit`."""
        if self.app.computer is None:
            self.app.computer = Processor()
        return self.gateway.computer(self.app.computer).submit(work, done)


class Gateway:
    """Joins apps to the protocol stacks: at one end the sockets of the
    phones, at the other the core network, the Internet, the servers and the
    name server of the operator.

    ``driver``: the :class:`StackDriver`; ``apps``: the
    :class:`propagon.stack.App` objects, of which it runs copies; ``flows``:
    the traffic flow of every app; ``internet``: the way to the servers of
    apps that do not bring their own; ``capture``: users whose IP packets are
    kept in ``log`` as (time, ``"phone"`` or ``"server"``, packet), as seen by
    a capture at either end. ``apps`` maps names to the running copies,
    ``bytes`` counts what the stacks delivered."""

    def __init__(self, driver, apps, flows, internet: Internet | None = None, capture=()):
        self.driver, self.log, self.apps = driver, [], {}
        self.capture = set(range(driver.n_users)) if capture is True else set(capture or ())
        self.bytes = {"DL": 0, "UL": 0}
        self.servers: dict = {}                                       # address -> app
        self.paths: dict = {}                                         # name -> Path
        self._flows: dict = {}
        self._asked: dict = {}                                        # who waits for an answer of the name server
        self._names: dict = {}
        self._computers: dict = {}
        self._resolver = Host(driver, RESOLVER)
        self._resolver.udp[53] = self._resolve
        self._resolver.output = lambda p: self._asks[self._asked[p[16:20] + p[22:24]].name][1].send(p)
        self._asks: dict = {}                                         # name -> wires to and from the name server
        for k, (app, flow) in enumerate(zip(apps, flows)):
            if not 0 <= app.user < driver.n_users:
                raise ValueError(f"there is no user {app.user}")
            self._add(k, replace(app), flow, app.internet or internet or Internet())
        for name, app in self.apps.items():
            driver.at(app.start, self.paths[name].begin)
            driver.at(app.start, app.begin)

    def _add(self, k: int, app, flow: int, net):
        name, n = app.name or app.kind, 1
        while name in self.apps:
            n += 1
            name = f"{app.name or app.kind} {n}"
        app.name, app.internet, app.clock, app.gateway = name, net, self.driver, self
        cfg = app.tcp or TcpConfig()
        app.tcp = replace(cfg, mss=min(cfg.mss, LINK_MTU - 40))
        app.host = "".join(c if c.isalnum() else "-" for c in name.lower()) + ".example"
        app.phone = Host(self.driver, _PHONES + app.user)
        app.phone._port += 97 * k % 16000                             # apps of a phone use different ports
        app.counts = {d: dict(sent=0, arrived=0, dropped=0) for d in ("DL", "UL")}
        app.sessions, app.changes = {}, []
        self.apps[name] = app
        self._flows[name] = flow
        self.paths[name] = net.path(self, app, k)
        self._names[app.host] = app
        self._asks[name] = (Wire(self.driver, self._resolver.receive, net.core_delay),
                            Wire(self.driver, lambda p: self.enter("DL", app, p), net.core_delay))
        app.phone.output = self.tap(app, "phone", lambda p: self.enter("UL", app, p))
        app.arrive = self.tap(app, "phone", app.phone.receive)

    def tap(self, app, place: str, then):
        """``then``, or if the packets of the user are captured, a function
        that keeps them first."""
        if app.user not in self.capture:
            return then

        def tap(packet):
            self.log.append((self.driver.now, place, packet))
            then(packet)
        return tap

    def _resolve(self, address: int, port: int, query: bytes):
        app = self._names[dns_read(query)[1]]
        self._resolver.send_udp(53, address, port, dns_answer(query, self.paths[app.name].address))

    def enter(self, d: str, app, packet: bytes):
        """A packet reaches the protocol stack: from the phone's system
        (uplink) or from the core network (downlink)."""
        drv, now = self.driver, self.driver.now
        app.counts[d]["sent"] += 1
        if d == "UL" and packet[16:20] == RESOLVER.to_bytes(4, "big"):
            self._asked[packet[12:16] + packet[20:22]] = app
        flow = self._flows[app.name]
        drv.at(now + drv.tx_delay, lambda: drv._app_packet(app.user, d, flow, packet, now))

    def _owner(self, d: str, packet: bytes):
        far = int.from_bytes(packet[12:16] if d == "DL" else packet[16:20], "big")
        if far == RESOLVER:
            return self._asked[packet[16:20] + packet[22:24] if d == "DL" else packet[12:16] + packet[20:22]], True
        return self.servers[far], False

    def delivered(self, d: str, packet: bytes):
        """The radio network has delivered a packet of an app."""
        app, names = self._owner(d, packet)
        app.counts[d]["arrived"] += 1
        self.bytes[d] += len(packet)
        if d == "DL":
            app.arrive(packet)
        else:
            (self._asks[app.name][0] if names else self.paths[app.name]).send(packet)

    def dropped(self, packet: bytes):
        """The radio network has given up a packet of an app."""
        d = "DL" if packet[12] == 198 else "UL"
        self._owner(d, packet)[0].counts[d]["dropped"] += 1

    def wires(self, name: str) -> tuple[Wire, Wire]:
        """The way of an app to its server and back."""
        return self.paths[name].up, self.paths[name].down

    def routed(self, u: int):
        """The core network sends the data of user ``u`` to another cell."""
        for app in self.apps.values():
            if app.user == u:
                self.paths[app.name].routed()

    def rediscover(self, u: int, addresses):
        """User ``u`` learns that there are better servers than those with
        the ``addresses`` now."""
        for app in self.apps.values():
            if app.user == u and app.server.address in addresses:
                app.nearer()

    def computer(self, processor) -> Computer:
        """The :class:`Computer` that works with ``processor`` in this
        run."""
        k = id(processor)
        if k not in self._computers:
            self._computers[k] = Computer(self.driver, processor, len(self._computers))
        return self._computers[k]

    def finish(self, t_end: float):
        """The simulation has ended."""
        for app in self.apps.values():
            app.finish(t_end)
