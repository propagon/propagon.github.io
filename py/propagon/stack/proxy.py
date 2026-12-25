"""A proxy that sends what a browser does through the simulated network.

:class:`Proxy` needs no administrator rights and works on every operating
system: set a browser, a phone or any other program to use it (SOCKS5 or
HTTP), and all its connections cross an :class:`propagon.stack.Emulation`
before they reach the real Internet::

    proxy = Proxy(1080)
    with Emulation(ProtocolBench(duration=600), proxy.phones, proxy.server):
        input("SOCKS5 or HTTP proxy at 127.0.0.1, port 1080. Enter ends it. ")

A program behind a proxy sends bytes, not packets. The packets in the
simulated network are made by Propagon's TCP
(:class:`propagon.stack.TcpEndpoint`), one connection for each of the
program's: names are looked up over the network, the handshake waits for the
real server, and a sender is slowed down when the other end cannot follow.
"""
from __future__ import annotations

import socket
import threading
from collections import deque
from dataclasses import replace
from urllib.parse import urlsplit

from .emulate import Port
from .internet import LINK_MTU, RESOLVER, Host
from .ip import ACK, SYN, TCP, ip_address, ip_text, read_packet
from .payloads import dns_answer, dns_query, dns_read
from .tcp import TcpConfig

__all__ = ["Proxy"]

_FULL = 1 << 18                                                       # bytes that may wait at one place


def _host(name: str | None) -> str:
    """``name`` if a computer can have it (RFC 1035 Section 2.3.4), else a
    ValueError."""
    if name and name.isascii() and len(name) < 254 and all(0 < len(x) < 64 for x in name.removesuffix(".").split(".")):
        return name
    raise ValueError("not the name of a computer")


class _Pipe:
    """What waits for a socket of this computer that takes no more now."""

    def __init__(self, sock: socket.socket):
        self.sock, self.parts, self.size, self.ending, self.broken = sock, deque(), 0, False, False

    def write(self, data: bytes):
        if not self.broken:
            self.parts.append(memoryview(data))
            self.size += len(data)
            self.flush()

    def end(self):
        """Nothing follows."""
        self.ending = True
        self.flush()

    def flush(self):
        try:
            while self.parts:
                n = self.sock.send(self.parts[0])
                self.size -= n
                if n == len(self.parts[0]):
                    self.parts.popleft()
                else:
                    self.parts[0] = self.parts[0][n:]
            if self.ending and not self.broken:
                self.broken = True
                self.sock.shutdown(socket.SHUT_WR)
        except BlockingIOError:
            pass
        except OSError:                                               # the program is gone
            self.parts.clear()
            self.size, self.broken = 0, True


class _End:
    """A socket of this computer joined to one end of a simulated
    connection."""

    def __init__(self, port: "_ProxyPort", sock: socket.socket):
        sock.setblocking(False)
        self.port, self.sock, self.out = port, sock, _Pipe(sock)
        self.endpoint = self.partner = None
        self.reading = self.told = False                              # told: the endpoint knows that nothing follows

    def join(self, endpoint):
        self.endpoint = endpoint
        endpoint.on_data, endpoint.on_close = self.out.write, self.out.end

    def full(self) -> bool:
        """Is there enough to do without reading more?"""
        return self.endpoint.unsent > _FULL or self.partner is not None and self.partner.out.size > _FULL

    def read(self, on: bool):
        """Watch the socket, or stop that."""
        if on and not self.reading and not self.told:
            self.port.sockets.append(self.sock)
        elif not on and self.reading:
            self.port.sockets.remove(self.sock)
        self.reading = on and not self.told

    def readable(self):
        try:
            data = self.sock.recv(65536)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if data:
            self.endpoint.write(data)
            if self.full():
                self.read(False)
                self.port.proxy._wait()
        else:
            self.read(False)
            self.told = True
            self.endpoint.close()

    def over(self) -> bool:
        """Have both directions ended?"""
        return (self.told or self.endpoint.state == "CLOSED") and self.out.broken

    def close(self):
        self.read(False)
        self.sock.close()


class _ProxyPort(Port):
    """What the two ends of the simulated network have in common."""

    def __init__(self, proxy: "Proxy"):
        super().__init__()
        self.proxy = proxy
        self.ends: dict = {}                                          # socket -> _End

    def readable(self, source):
        end = self.ends.get(source)
        if end is not None and end.endpoint is not None:
            end.readable()

    def close(self):
        for e in list(self.ends.values()):
            e.sock.close()
        self.ends, self.sockets = {}, []


class _PhonePort(_ProxyPort):
    """Listens for programs and opens their connections on the phone."""

    def __init__(self, proxy, listen: tuple):
        super().__init__(proxy)
        self.listener = s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(listen)
        s.listen(128)
        s.setblocking(False)
        self.address = s.getsockname()
        self.sockets.append(s)
        self.talks: dict = {}                                         # socket -> what it has said so far
        self.host = None

    def enter(self, emulation, user: int):
        self.emulation = emulation
        self.host = Host(emulation.net.driver, emulation.address(user), lambda p: self.send(p), self.proxy.tcp)

    def deliver(self, packet):
        self.host.receive(packet)

    def readable(self, source):
        if source is self.listener:
            try:
                sock, _ = source.accept()
            except OSError:
                return
            if len(self.sockets) > 400:                               # select() watches a limited number
                sock.close()
                return
            sock.setblocking(False)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.talks[sock] = b""
            self.sockets.append(sock)
        elif source in self.talks:
            self._talk(source)
        else:
            super().readable(source)

    def close(self):
        for s in [self.listener, *self.talks]:
            s.close()
        super().close()

    # -- what the program asks for ----------------------------------------------------
    def _hang_up(self, sock, answer: bytes = b""):
        self.talks.pop(sock, None)
        if sock in self.sockets:
            self.sockets.remove(sock)
        try:
            if answer:
                sock.send(answer)
        except OSError:
            pass
        sock.close()

    def _talk(self, sock):
        try:
            data = sock.recv(65536)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        before = self.talks[sock]
        said = before + data
        if not data or len(said) > 1 << 17:
            return self._hang_up(sock)
        self.talks[sock] = said
        try:
            ask = self._socks(sock, said, len(before)) if said[0] == 5 else self._http(said)
        except (ValueError, IndexError):
            return self._hang_up(sock, b"" if said[0] == 5 else b"HTTP/1.1 400 Bad Request\r\n\r\n")
        if ask is not None:
            name, number, good, bad, rest = ask
            del self.talks[sock]
            self.sockets.remove(sock)                                 # it waits for our answer now
            self._look_up(name, lambda a: self._connect(sock, a, number, good, bad, rest))
        return None

    def _socks(self, sock, said: bytes, before: int) -> tuple | None:
        """SOCKS5 (RFC 1928) without a password. ``before``: how much of
        ``said`` was there the last time; a program may not wait for the first answer."""
        if len(said) < 2 or len(said) < 2 + said[1]:
            return None
        n = 2 + said[1]
        if 0 not in said[2:n]:
            raise ValueError("no method in common")
        if before < n:
            sock.send(b"\5\0")
        if len(said) < n + 5:
            return None
        _, command, _, kind = said[n:n + 4]
        size = {1: 4, 3: 1 + said[n + 4], 4: 16}[kind] if kind in (1, 3, 4) else 0
        end = n + 4 + size + 2
        if len(said) < end:
            return None

        def answer(code: int) -> bytes:
            return bytes([5, code, 0, 1]) + bytes(6)
        if command != 1 or kind not in (1, 3):                        # only connections, only IPv4 and names
            sock.send(answer(7 if command != 1 else 8))
            raise ValueError("not supported")
        body = said[n + 4:n + 4 + size]
        try:
            name = ip_text(int.from_bytes(body, "big")) if kind == 1 else _host(body[1:].decode("ascii"))
        except ValueError:
            sock.send(answer(4))                                      # cannot be reached
            raise
        return name, int.from_bytes(said[end - 2:end], "big"), answer(0), answer(5), said[end:]

    def _http(self, said: bytes) -> tuple | None:
        """CONNECT, or a request with a whole address (RFC 9110 Section
        9.3.6, RFC 9112 Section 3.2)."""
        head, found, rest = said.partition(b"\r\n\r\n")
        if not found:
            return None
        first, *lines = head.decode("latin-1").split("\r\n")
        method, target, version = first.split(" ")
        bad = b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        if method == "CONNECT":
            u = urlsplit("//" + target)
            return _host(u.hostname), u.port or 443, b"HTTP/1.1 200 Connection established\r\n\r\n", bad, rest
        u = urlsplit(target)
        if u.scheme != "http":
            raise ValueError("not a request for a proxy")
        path = (u.path or "/") + ("?" + u.query if u.query else "")
        fields = [(x.partition(":")[0].strip().lower(), x) for x in lines]
        ours = {"connection", *(o.strip().lower() for k, x in fields if k == "connection"       # RFC 9110 Section 7.6.1
                                for o in x.partition(":")[2].split(","))}
        keep = [x for k, x in fields if k not in ours and not k.startswith("proxy-")]
        new = "\r\n".join([f"{method} {path} {version}", *keep, "Connection: close", "", ""])
        return _host(u.hostname), u.port or 80, b"", bad, new.encode("latin-1") + rest

    # -- over the simulated network ------------------------------------------------------
    def _look_up(self, name: str, then):
        """Ask the name server, again every 2 s; ``then`` gets the address, or
        None when there is none."""
        try:
            return then(ip_address(name))
        except ValueError:
            pass
        port, open_, clock = self.host.port(), [6], self.emulation.net.driver

        def answer(_, __, data):
            if open_:
                open_.clear()
                del self.host.udp[port]
                then(dns_read(data)[2] or None)

        def ask():
            if open_:
                open_[0] -= 1
                if open_[0] < 0:
                    open_.clear()
                    del self.host.udp[port]
                    return then(None)
                self.host.send_udp(port, RESOLVER, 53, dns_query(port, name))
                clock.at(clock.now + 2.0, ask)
            return None
        self.host.udp[port] = answer
        return ask()

    def _connect(self, sock, address: int | None, number: int, good: bytes, bad: bytes, rest: bytes):
        """Open the connection on the phone."""
        if address is None:
            return self._hang_up(sock, bad)
        end = self.ends[sock] = _End(self, sock)

        def opened():
            end.join(e)
            if good:
                end.out.write(good)
            if rest:
                e.write(rest)
            end.read(True)

        def refused():
            if not e.stats["bytes_received"] and end.endpoint is None:
                self.ends.pop(sock, None)
                self._hang_up(sock, bad)
        e = self.host.connect(address, number, on_open=opened, on_close=refused)
        self.proxy._opens(self.host.address, e.local[1], address, number, end)
        return None


class _ServerPort(_ProxyPort):
    """The Internet's end: opens real connections."""

    def __init__(self, proxy):
        super().__init__(proxy)
        self.hosts: dict = {}                                         # address of a real server -> Host
        self.coming: dict = {}                                        # connection -> its SYN, until the server is there
        self._wake, self._waker = socket.socketpair()
        self._wake.setblocking(False)
        self.sockets.append(self._wake)
        self._news: deque = deque()
        self.resolver = None

    def begin(self, emulation):
        self.clock = emulation.net.driver
        self.resolver = Host(self.clock, RESOLVER, lambda p: self.send(p))
        self.resolver.udp[53] = self._asked

    def close(self):
        self._wake.close()
        self._waker.close()
        super().close()

    def deliver(self, packet):
        target = int.from_bytes(packet[16:20], "big")
        if target == RESOLVER:
            return self.resolver.receive(packet)
        if packet[9] != TCP:
            return None
        p = read_packet(packet)
        host = self.hosts.get(target)
        if host is None:
            host = self.hosts[target] = Host(self.clock, target, lambda x: self.send(x), self.proxy.tcp)
        key = (p.src, p.sport, target, p.dport)
        if p.flags & SYN and not p.flags & ACK and (p.dport, p.src, p.sport) not in host.tcp:
            if key not in self.coming:
                self.coming[key] = packet
                self._later(lambda: self._reach(target, p.dport), lambda s: self._reached(host, key, s))
            return None
        return host.receive(packet)

    # -- slow things happen in threads ----------------------------------------------------
    def _later(self, work, then):
        """``then(work())`` with the work in a thread and the rest in the loop
        of the emulation."""
        def run():
            out = work()
            self._news.append((then, out))
            try:
                self._waker.send(b"x")
            except OSError:                                           # it is over
                if isinstance(out, socket.socket):
                    out.close()
        threading.Thread(target=run, daemon=True).start()

    def readable(self, source):
        if source is not self._wake:
            return super().readable(source)
        source.recv(4096)
        while self._news:
            then, out = self._news.popleft()
            then(out)
        return None

    def _asked(self, address: int, port: int, query: bytes):
        """A phone asks for the address of a name."""
        name = dns_read(query)[1]

        def find():
            try:
                return self.proxy.resolve(name)
            except (OSError, UnicodeError):
                return "0.0.0.0"                                      # there is none
        self._later(find, lambda a: self.resolver.send_udp(53, address, port, dns_answer(query, ip_address(a))))

    def _reach(self, address: int, port: int) -> socket.socket | None:
        try:
            s = self.proxy.reach((ip_text(address), port))
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return s
        except OSError:
            return None

    def _reached(self, host: Host, key: tuple, sock: socket.socket | None):
        """The real server has answered: now it answers in the simulation,
        too."""
        syn = self.coming.pop(key)
        if sock is None:
            return host.receive(syn)                                  # nobody listens there: a reset
        end = self.ends[sock] = _End(self, sock)

        def accept(e):
            end.join(e)
            e.on_open = lambda: end.read(True)
            self.proxy._meets(key, end)
        host.listen(key[3], accept)
        host.receive(syn)
        del host.listening[key[3]]
        return None


class Proxy:
    """A SOCKS5 and HTTP proxy whose connections cross an emulation.

    ``port``: on which it listens for the programs of phone 0; phone ``u``
    has the port ``port + u`` (0: any free ones, see ``addresses``);
    ``n_phones``: their number; ``listen``: the address of this computer on
    which it listens. The default is only reached by programs on this
    computer. With ``"0.0.0.0"`` a real phone in the same Wi-Fi can use it,
    and so can everybody else there, since there is no password.
    ``tcp``: :class:`propagon.stack.TcpConfig` of the simulated connections.

    ``phones`` and ``server`` are the ports for
    :class:`propagon.stack.Emulation`. ``resolve(name)`` gives the address of
    a name as text and ``reach((address, port))`` a connected socket; replace
    them to let the phones see something else than the Internet. Only TCP
    and IPv4."""

    def __init__(self, port: int = 1080, n_phones: int = 1, listen: str = "127.0.0.1", tcp: TcpConfig | None = None):
        cfg = tcp or TcpConfig()
        self.tcp = replace(cfg, mss=min(cfg.mss, LINK_MTU - 40))
        self.phones = [_PhonePort(self, (listen, port + u if port else 0)) for u in range(n_phones)]
        self.server = _ServerPort(self)
        self.addresses = [p.address for p in self.phones]
        self._pairs: dict = {}
        self._waiting = False
        for u, p in enumerate(self.phones):
            p.begin = lambda emulation, p=p, u=u: p.enter(emulation, u)

    @staticmethod
    def resolve(name: str) -> str:
        """The IPv4 address of a name."""
        return socket.getaddrinfo(name, None, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]

    @staticmethod
    def reach(target: tuple) -> socket.socket:
        """Connect to a real server."""
        return socket.create_connection(target, timeout=10.0)

    # -- both ends of a connection know each other: they are in one program ---------------------
    def _opens(self, address: int, port: int, target: int, number: int, end: _End):
        self._pairs[address, port, target, number] = end

    def _meets(self, key: tuple, end: _End):
        other = self._pairs.pop(key, None)
        if other is not None:
            end.partner, other.partner = other, end
        self._wait()

    def _forget(self, endpoint):
        """Nothing more comes for this connection, soon."""
        (address, port), peer = endpoint.local, endpoint.remote
        hosts = [p.host for p in self.phones] + [self.server.hosts.get(address)]
        host = next(h for h in hosts if h is not None and h.address == address)
        clock = self.server.clock
        clock.at(clock.now + 10.0, lambda: host.tcp.pop((port, *peer), None))

    def _wait(self):
        """Look now and then who can go on: as long as there is something to
        do."""
        if not self._waiting:
            self._waiting = True
            clock = self.server.clock
            clock.at(clock.now + 0.002, self._look)

    def _look(self):
        self._waiting = again = False
        for port in [*self.phones, self.server]:
            for sock, e in list(port.ends.items()):
                if e.endpoint is None:
                    continue
                if e.out.size:
                    e.out.flush()
                    again = True
                if e.over():
                    e.close()
                    del port.ends[sock]
                    self._forget(e.endpoint)
                elif not e.reading and not e.told:
                    if e.full():
                        again = True
                    else:
                        e.read(True)
        if again:
            self._wait()
        elif any(p.ends for p in [*self.phones, self.server]):        # sockets to close, without a hurry
            self._waiting = True
            clock = self.server.clock

            def slowly():
                self._waiting = False
                self._look()
            clock.at(clock.now + 0.1, slowly)
