"""Ways for the packets of real programs into an
:class:`propagon.stack.Emulation`.

* :class:`NetworkSpace`: a computer of its own inside Linux, with one
  address and one network device that leads into the simulation. Any program
  can be started in it, without a change and without administrator rights
  where the system allows user namespaces;
* :class:`TunPort`: a network device of this computer (Linux, administrator
  rights);
* :class:`UdpPort`: IP packets in UDP datagrams, from any program on any
  computer.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

from . import _space
from .emulate import Port
from .internet import LINK_MTU

__all__ = ["NetworkSpace", "TunPort", "UdpPort"]

_HELPER = str(Path(_space.__file__).resolve())


class _FdPort(Port):
    """Reads and writes IP packets through a file descriptor."""

    def __init__(self, fd: int):
        super().__init__()
        self.fd, self.sockets, self.refused = fd, [fd], 0

    def readable(self, source):
        for _ in range(64):                                           # then the slots have their turn
            try:
                packet = os.read(self.fd, 65536)
            except BlockingIOError:
                return
            except OSError:                                           # the device is gone
                self.sockets = []
                return
            if packet[0] >> 4 == 4:                                   # IPv6 finds no network here
                self.send(packet)

    def deliver(self, packet):
        try:
            os.write(self.fd, packet)
        except OSError:                                               # full, or not a packet the kernel likes
            self.refused += 1

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd, self.sockets = None, []


class TunPort(_FdPort):
    """A TUN device of this computer (Linux, administrator rights), for
    example as the server's end, so that the phones reach the services of
    this computer and, if it forwards packets, the Internet.

    ``address``: of this computer in the simulated network; ``name``: of the
    device; ``prefix``: length of the network prefix; ``mtu``: largest packet
    (bytes), by default what TS 23.501 recommends; ``queue``: packets that wait
    in the device."""

    def __init__(self, address: str = "10.45.0.1", name: str = "propagon0", prefix: int = 16, mtu: int = LINK_MTU,
                 queue: int = 1000):
        super().__init__(_space.open_tun(name, address, prefix, mtu, queue, False))


class UdpPort(Port):
    """IP packets as the content of UDP datagrams, one in each.

    ``listen``: address and port of this end (port 0: any free one);
    ``peer``: the other end, or None: whoever sent the last datagram. There is
    neither a password nor encryption, so keep the default address, which
    only programs on this computer reach, unless you trust the network."""

    def __init__(self, listen: tuple = ("127.0.0.1", 0), peer: tuple | None = None):
        super().__init__()
        self.socket = s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(listen)
        s.setblocking(False)
        self.address, self.peer, self._fixed = s.getsockname(), peer, peer is not None
        self.sockets, self.refused = [s], 0

    def readable(self, source):
        for _ in range(64):
            try:
                packet, who = self.socket.recvfrom(65536)
            except BlockingIOError:
                return
            except OSError:                                           # the peer was not there for the last one
                continue
            if self._fixed and who != self.peer:
                continue
            self.peer = who
            self.send(packet)

    def deliver(self, packet):
        if self.peer is None:
            self.refused += 1
            return
        try:
            self.socket.sendto(packet, self.peer)
        except OSError:
            self.refused += 1

    def close(self):
        self.socket.close()
        self.sockets = []


class NetworkSpace:
    """A computer inside this one: a Linux network namespace whose only way
    out is ``port``, a TUN device that leads into the emulation.

    ``address``: 10.45.0.(2 + u) for phone u, any other for a server;
    ``mtu``, ``queue``: as for :class:`TunPort`. Programs in it see their own
    files, but no other network than the simulated one, not even a name
    server; servers that they start can only be reached through the
    simulation. Without administrator rights they believe to have them.

    Use it in a ``with`` statement or call :meth:`close`: that ends all
    programs that were started with :meth:`popen`."""

    def __init__(self, address: str, prefix: int = 16, mtu: int = LINK_MTU, queue: int = 1000):
        if not sys.platform.startswith("linux"):
            raise OSError("network namespaces need Linux; use propagon.stack.Proxy or UdpPort on other systems")
        self.address, self._started = address, []
        self._channel, child = socket.socketpair()
        self._holder = subprocess.Popen([sys.executable, "-I", _HELPER, "hold", str(child.fileno()), address,
                                         str(prefix), str(mtu), str(queue)], pass_fds=[child.fileno()],
                                        stdin=subprocess.DEVNULL, start_new_session=True)
        child.close()
        text, fds, _, _ = socket.recv_fds(self._channel, 1024, 1)
        if not fds:
            self.close()
            raise OSError(text.decode()[6:] or "the network namespace could not be made")
        os.set_blocking(fds[0], False)
        self.port = _FdPort(fds[0])

    def command(self, args) -> list:
        """The command line that runs ``args`` in here."""
        return [sys.executable, "-I", _HELPER, "enter", str(self._holder.pid), *map(str, args)]

    def popen(self, args, **options) -> subprocess.Popen:
        """Start a program; ``options`` of :class:`subprocess.Popen`."""
        p = subprocess.Popen(self.command(args), **options)
        self._started.append(p)
        return p

    def run(self, args, **options) -> subprocess.CompletedProcess:
        """Run a program and wait for it; ``options`` of
        :func:`subprocess.run`."""
        return subprocess.run(self.command(args), **options)          # noqa: PLW1510 - up to the caller

    def close(self):
        """End the programs that are still running, and the namespace."""
        for p in self._started:
            if p.poll() is None:
                p.terminate()
        for p in self._started:
            try:
                p.wait(2.0)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        self._started = []
        self._channel.close()
        self._holder.wait()

    def __enter__(self) -> "NetworkSpace":
        return self

    def __exit__(self, *_):
        self.close()
