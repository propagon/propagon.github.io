"""Servers at the edge of a mobile network, close to its cells (TS 23.548
V20.0.0), and what happens to them when a phone moves.

An :class:`EdgeNetwork` takes the place of the
:class:`propagon.stack.Internet` in a simulation or in an app: every app then
has a server at each site and talks to the one next to its phone. In a
:class:`propagon.stack.DriveTest` the phone reaches cells that belong to
another site. The server can stay where it is; the network can tell the phone
to look for the new server; or the new site takes over the connections, and
the phone does not notice.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .compute import Processor
from .internet import Host, Wire
from .ip import ip_address, replace_address

__all__ = ["EdgeNetwork", "EdgePath", "EdgeSite", "ServerChange"]

_SERVERS = ip_address("198.19.0.0")                                   # 198.18.0.0/15 is for tests (RFC 2544)


@dataclass
class EdgeSite:
    """A place with servers, where the data of the cells nearby can leave the
    mobile network.

    ``cells``: the numbers of these cells in the simulation, as in
    :attr:`propagon.stack.DriveResult.serving`; cells that no site names
    belong to the first one. ``delay``: one way between the cells and the
    servers (s); 3GPP plans with 1 ms for its most urgent services (TS 23.501
    Table 5.7.4-1, NOTE 4). ``computer``: the :class:`Processor` that all apps
    share there."""
    name: str
    cells: tuple = ()
    delay: float = 0.001
    computer: Processor = field(default_factory=Processor)


@dataclass
class EdgeNetwork:
    """A mobile network with servers at its edge.

    ``sites``: list of :class:`EdgeSite`; ``between``: one way from one site
    to another (s), a number or a function of their two names;
    ``core_delay``: one way to the name server in the core network (s).

    ``follow``: what happens when the phone has reached a cell of another
    site.

    * ``"stay"``: the server remains where it is, and the way gets longer;
    * ``"rediscover"``: the network opens a way to the new site next to the
      old one and tells the phone to ask for the servers again (Clause
      6.2.3.3). What the app does then is up to it: :class:`Video` and
      :class:`Offload` open a connection to the new server and change over
      when it is ready, a running :class:`Download` stays with the old one;
    * ``"replace"``: the server moves with its connections (Clause 6.3.3).
      The old one stops and its state goes to the new one, which has another
      address; the network exchanges the address in every packet, so that the
      phone notices nothing.

    ``latency``: the network does this only when the way to the old server
    would be longer than this (s, one way; Clause 6.3.6), None: always.
    ``decision``: from the arrival of the phone until the new way is open (s);
    ``context``: bytes of state that the new server needs, for every app;
    ``rate``: at which they travel (bit/s); ``buffer``: packets that reach the
    new site before the state wait there (Clause 6.3.5), otherwise they are
    lost. 3GPP gives no values for these times and sizes."""
    sites: list
    between: object = 0.005
    core_delay: float = 0.005
    follow: str = "rediscover"
    latency: float | None = None
    decision: float = 0.030
    context: float = 1e6
    rate: float = 10e9
    buffer: bool = True

    def __post_init__(self):
        if self.follow not in ("stay", "rediscover", "replace"):
            raise ValueError("follow is 'stay', 'rediscover' or 'replace'")
        self.sites = list(self.sites)
        self.names = [s.name for s in self.sites]
        if not self.sites or len(set(self.names)) < len(self.names) or len(self.names) > 64:
            raise ValueError("a network needs 1 to 64 edge sites with different names")
        self._of = {int(c): i for i, s in enumerate(self.sites) for c in s.cells}

    def near(self, cell: int) -> int:
        """Number of the site next to a cell."""
        return self._of.get(int(cell), 0)

    def gap(self, a: int, b: int) -> float:
        """One way between two sites, given by their numbers (s)."""
        if a == b:
            return 0.0
        return float(self.between(self.names[a], self.names[b]) if callable(self.between) else self.between)

    def way(self, cell: int, site: int) -> float:
        """One way between a cell and the servers of a site (s)."""
        here = self.near(cell)
        return self.sites[here].delay + self.gap(here, site)

    def path(self, gateway, app, k: int) -> "EdgePath":
        """The way of one app, the ``k``-th of a simulation."""
        return EdgePath(gateway, app, self, k)


@dataclass
class ServerChange:
    """The server of an app has changed its site. ``source`` and ``target``:
    names of the sites; ``asked``: when the network decided it (s);
    ``opened``: when the way to the new site was open; ``stopped``: when the
    old server stopped, None if it went on; ``ready``: when the new one had
    the state; ``used``: when it got the first packet of the phone."""
    source: str
    target: str
    asked: float
    opened: float | None = None
    stopped: float | None = None
    ready: float | None = None
    used: float | None = None

    @property
    def interruption(self) -> float:
        """Time in which no server worked for the app (s)."""
        return self.ready - self.stopped if self.stopped is not None and self.ready is not None else 0.0


class _Clock:
    """The time of a server that can be stopped: its timers wait then."""

    def __init__(self, clock):
        self.clock, self.stopped, self._late = clock, False, []

    @property
    def now(self) -> float:
        return self.clock.now

    def at(self, time: float, action):
        self.clock.at(time, lambda: self._late.append(action) if self.stopped else action())

    def go(self):
        late, self._late = self._late, []
        for action in late:
            action()


class EdgePath:
    """The way of one app to its servers at the sites of an
    :class:`EdgeNetwork`. ``site``: number of the site whose server works for
    the app, ``anchor``: of the one to which new ways lead; ``lost``: packets
    that came before the state of the server."""

    def __init__(self, gateway, app, net: EdgeNetwork, k: int):
        if k > 1023:
            raise ValueError("an edge network serves up to 1024 apps")
        self.gateway, self.app, self.net, self._k = gateway, app, net, k
        self.driver, self.clock = gateway.driver, _Clock(gateway.driver)
        self._moves = net.follow == "replace"
        self.site = self.anchor = self._home = 0
        self._sites: dict = {}                                        # address -> site
        self._begun = False
        self._wires: dict = {}                                        # (direction, site) -> Wire
        self._early: dict = {}                                        # site without the state yet -> packets there
        self._outbox: list = []                                       # what a server without state wants to send
        self._change: ServerChange | None = None
        self._new: ServerChange | None = None                         # whose server waits for its first packet
        self._note = gateway.tap(app, "server", lambda _: None)
        self.lost = 0
        self._settle(net.near(0))

    # -- places ---------------------------------------------------------------------
    def _cell(self, d: str) -> int:
        cells = getattr(self.driver, "group" if d == "UL" else "path", None)
        return 0 if cells is None else int(cells[self.app.user])

    def _address(self, site: int) -> int:
        return _SERVERS + (site << 10) + self._k

    def _host(self, site: int) -> Host:
        """The server at a site. All servers of an app run the same
        program."""
        a, hosts = self._address(site), self.app.hosts
        if a not in hosts:
            h = Host(self.clock, a, lambda p: self._leaves(site, p))
            for first in list(hosts.values())[:1]:
                h.udp, h.listening = first.udp, first.listening
            hosts[a], self._sites[a], self.gateway.servers[a] = h, site, self.app
        return hosts[a]

    def _settle(self, site: int):
        self.site = self.anchor = self._home = self._near = site      # _near: the site next to the phone
        self.app.hosts = {}
        self.app.server = self._host(site)

    def begin(self):
        """The app starts, with the server next to the phone."""
        where = getattr(self.driver, "where", None)
        self._settle(self.net.near(where(self.app.user) if where else 0))
        self._begun = True

    @property
    def address(self) -> int:
        """What the name server says when it is asked for the server."""
        return self._address(self._home if self._moves else self.anchor)

    # -- packets ----------------------------------------------------------------------
    def _wire(self, d: str, site: int) -> Wire:
        w = self._wires.get((d, site))
        if w is None:
            w = self._wires[d, site] = Wire(self.driver, (lambda p: self._arrives(site, p)) if d == "UL" else
                                            lambda p: self.gateway.enter("DL", self.app, p))
        w.delay = self.net.way(self._cell(d), site)
        return w

    @property
    def up(self) -> Wire:
        return self._wire("UL", self.site)

    @property
    def down(self) -> Wire:
        return self._wire("DL", self.site)

    def send(self, packet: bytes):
        """The base station passes on a packet of the phone."""
        far = self.anchor if self._moves else self._sites[int.from_bytes(packet[16:20], "big")]
        self._wire("UL", far).send(packet)

    def _arrives(self, site: int, packet: bytes):
        """A packet of the phone is at a site."""
        early = self._early.get(site)
        if early is None:
            self._serve(site, packet)
        elif self.net.buffer:
            early.append(packet)
        else:
            self.lost += 1

    def _serve(self, site: int, packet: bytes):
        if self._new is not None and site == self.site:
            self._new.used, self._new = self.driver.now, None
        away = self._moves and site != self._home
        self._note(replace_address(packet, dst=self._address(site)) if away else packet)
        self.app.hosts[int.from_bytes(packet[16:20], "big")].receive(packet)

    def _leaves(self, site: int, packet: bytes):
        """A server sends a packet to the phone."""
        if self.clock.stopped or site in self._early:
            self._outbox.append((site, packet))
            return
        site = self.site if self._moves else site
        away = self._moves and site != self._home
        self._note(replace_address(packet, src=self._address(site)) if away else packet)
        self._wire("DL", site).send(packet)

    # -- changes ------------------------------------------------------------------------
    def routed(self):
        """The core network sends the data of the phone to another cell. Is
        another site better now?"""
        net, cell = self.net, self._cell("DL")
        near = net.near(cell)
        if near == self._near or self._change is not None:
            return
        self._near = near
        if net.follow != "stay" and (net.latency is None or net.way(cell, self.anchor) > net.latency):
            self.relocate(near)

    def relocate(self, target: int | str):
        """Bring the app to the server of another site, given by its number or
        its name."""
        if self.net.follow == "stay":
            raise ValueError("the servers of this network stay where they are")
        target = self.net.names.index(target) if isinstance(target, str) else target
        if not self._begun or self._change is not None or target == self.anchor:
            return
        now = self.driver.now
        self._change = ServerChange(self.net.names[self.anchor], self.net.names[target], now)
        self.app.changes.append(self._change)
        self.driver.at(now + self.net.decision, lambda: self._open(target))

    def _open(self, target: int):
        """The way to the new site is open."""
        net, now, old = self.net, self.driver.now, self.anchor
        self._change.opened, self.anchor, self._early[target] = now, target, []
        copy = net.gap(old, target) + 8 * net.context / net.rate
        if self._moves:                                               # what is on the old way still arrives there
            self.driver.at(max(now, self._wire("UL", old).last), lambda: self._stop(target, copy))
        else:
            self._host(target)
            self.driver.at(now + copy, lambda: self._ready(target))
            new = self._address(target)
            self.driver.inform(self.app.user, [a for a in self.app.hosts if a != new], net.core_delay)

    def _stop(self, target: int, copy: float):
        """The old server stops, and its state is on the way."""
        self.clock.stopped, self._change.stopped = True, self.driver.now
        self.driver.at(self.driver.now + copy, lambda: self._ready(target))

    def _ready(self, target: int):
        """The new server has the state."""
        self._change.ready, self._new, self._change = self.driver.now, self._change, None
        self.site, early, outbox = target, self._early.pop(target), self._outbox
        self.clock.stopped, self._outbox = False, []
        for site, packet in outbox:
            self._leaves(site, packet)
        self.clock.go()                                               # timers that have expired in the meantime
        for packet in early:
            self._serve(target, packet)
        self.routed()                                                 # the phone may have gone on in the meantime

    # -- computing ------------------------------------------------------------------------
    def submit(self, host: Host, work: float, done) -> tuple:
        """The server ``host`` computes; as :meth:`Computer.submit`. When it
        moves in the meantime, the result follows it."""
        site = self.site if self._moves else self._sites[host.address]

        def finished():
            gap = self.net.gap(site, self.site) if self._moves else 0.0
            if gap:
                self.driver.at(self.driver.now + gap, done)
            else:
                done()
        return self.gateway.computer(self.net.sites[site].computer).submit(work, finished)
