"""The E2 interface over a real network: base stations of an emulation and a
controller in another program, or on another computer.

* :class:`RemoteRic` takes the place of a :class:`propagon.oran.Ric` in a radio
  that runs in a :class:`propagon.stack.Emulation`. Every simulated base
  station opens a connection to the address of a controller::

      radio = ProtocolBench(duration=600, ric=RemoteRic(("127.0.0.1", 36421)))

* :class:`RicServer` is a controller with xApps as a program of its own::

      RicServer([SliceAssurance()], ("127.0.0.1", 36421)).serve()

E2AP asks for SCTP (ETSI TS 104 038), which needs a kernel that has it. The
default is TCP, which works everywhere, with the length of every message in
front of it (four octets, the highest first); that is Propagon's own way, and
a controller of somebody else will not understand it. Over SCTP a message can
be as large as the send buffer of the system.
"""
from __future__ import annotations

import math
import socket
import struct
import threading
from collections import deque

from ..realtime import WallClock
from ..stack.emulate import Port
from ..stack.internet import EventClock
from ..stack.rrc import NrCell
from .capture import PORT, PPID
from .common import Unreadable
from .control import ControlModel
from .e2node import nodes_of
from .kpm import KpmModel
from .messages import e2ap_decode, e2ap_encode
from .ric import Ric, Subscription

__all__ = ["RemoteRic", "RicServer"]

_SCTP = 132                                                           # IP protocol, and level of its socket options
_SNDRCV = struct.Struct("=HHHxxIIIIIi")                               # struct sctp_sndrcvinfo of Linux
_LARGEST = 1 << 24


def _socket(transport: str) -> socket.socket:
    if transport == "tcp":
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s
    if transport != "sctp":
        raise ValueError("the transport is 'tcp' or 'sctp'")
    try:
        return socket.socket(socket.AF_INET, socket.SOCK_STREAM, _SCTP)
    except OSError as e:
        raise OSError(e.errno, "this system has no SCTP; use transport='tcp' at both ends") from None


def _error(cause: str) -> bytes:
    """An Error Indication of E2AP."""
    return e2ap_encode("ErrorIndication", {"Cause": {"protocol": cause}})


class _Line:
    """A connection that carries whole messages. ``take(message)`` gets every
    one, None when the other end is gone."""

    def __init__(self, sock: socket.socket, transport: str, take):
        self.sock, self.sctp, self.take = sock, transport == "sctp", take
        self._data, self._out, self.open = bytearray(), deque(), True
        sock.setblocking(False)

    def send(self, message: bytes):
        if self.open:
            self._out.append(message if self.sctp else memoryview(struct.pack(">I", len(message)) + message))
            self.flush()

    def flush(self):
        """Send what waits, as far as the other end takes it."""
        try:
            while self._out:
                x = self._out[0]
                if self.sctp:
                    info = _SNDRCV.pack(0, 0, 0, socket.htonl(PPID), 0, 0, 0, 0, 0)
                    self.sock.sendmsg([x], [(_SCTP, 1, info)])
                    n = len(x)
                else:
                    n = self.sock.send(x)
                if n == len(x):
                    self._out.popleft()
                else:
                    self._out[0] = x[n:]
        except BlockingIOError:
            pass
        except OSError:
            self._gone()

    @property
    def waits(self) -> bool:
        """Has the other end not taken everything yet?"""
        return self.open and bool(self._out)

    def readable(self):
        end = True
        try:
            if self.sctp:
                data, _, flags, _ = self.sock.recvmsg(1 << 18)
                end = bool(flags & socket.MSG_EOR)
            else:
                data = self.sock.recv(1 << 18)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if not data:
            self._gone()
            return
        self._data += data
        if self.sctp:
            if end:
                message, self._data = bytes(self._data), bytearray()
                self.take(message)
            return
        while self.open and len(self._data) >= 4:
            n = int.from_bytes(self._data[:4], "big")
            if n > _LARGEST:                                          # somebody speaks another language
                self._gone()
            if len(self._data) < 4 + n:
                return
            message = bytes(self._data[4:4 + n])
            del self._data[:4 + n]
            self.take(message)

    def _gone(self):
        if self.open:
            self.close()
            self.take(None)

    def close(self):
        self.open = False
        self.sock.close()


class RemoteRic(Port):
    """The way to a controller in another program, for the ``ric`` of a
    :class:`propagon.stack.ProtocolBench` or
    :class:`propagon.stack.DriveTest` in an
    :class:`propagon.stack.Emulation`.

    ``address``: (name, port) of the controller; ``transport``: ``"tcp"`` or
    ``"sctp"``; ``models``: the service models of the base stations;
    ``timeout``: for the connection (s). A base station whose connection is
    lost goes on alone. ``nodes``: identity -> :class:`E2Node`;
    ``messages``: number of messages to and from the controller."""

    def __init__(self, address: tuple = ("127.0.0.1", PORT), transport: str = "tcp", models=(KpmModel, ControlModel),
                 timeout: float = 5.0):
        super().__init__()
        if transport not in ("tcp", "sctp"):
            raise ValueError("the transport is 'tcp' or 'sctp'")
        self.target, self.transport, self.models, self.timeout = address, transport, models, timeout
        self.nodes: dict = {}
        self.messages = {"to": 0, "from": 0}
        self._lines: dict = {}                                        # socket -> _Line
        self._of: dict = {}                                           # identity -> _Line

    def connect(self, radio):
        """The radio calls this before its first slot."""
        self.driver = radio._driver
        self.nodes = nodes_of(radio, self.models, self._send)
        for k, node in self.nodes.items():
            s = _socket(self.transport)
            s.settimeout(self.timeout)
            try:
                s.connect(self.target)
            except OSError as e:
                s.close()
                raise OSError(e.errno, "no controller at %s, port %d: %s" % (*self.target, e)) from None
            self._of[k] = self._lines[s] = _Line(s, self.transport, lambda m, node=node: self._take(node, m))
            self.sockets.append(s)
            self.driver.at(0.0, node.set_up)

    def _send(self, node, data: bytes):
        line = self._of.get(node.station)
        if line is not None:
            self.messages["to"] += 1
            line.send(data)
            if line.waits:
                self._again(line)

    def _again(self, line: _Line):
        def flush():
            line.flush()
            if line.waits:
                self._again(line)
        self.driver.at(self.driver.now + 0.005, flush)

    def _take(self, node, message: bytes | None):
        if message is None:
            line = self._of.pop(node.station)
            self.sockets = [s for s in self.sockets if s is not line.sock]
            self.driver.at(self._time(), node.disconnect)
            return
        self.messages["from"] += 1
        self.driver.at(self._time(), lambda: node.receive(message))

    def begin(self, emulation):
        self._time = emulation._time

    def readable(self, source):
        self._lines[source].readable()

    def close(self):
        for line in self._lines.values():
            line.close()
        self.sockets = []


class _Station:
    """A base station at the end of a connection, as :class:`Ric` sees its
    base stations."""
    plmn = NrCell().plmn

    def __init__(self, station: int, line: _Line):
        self.station, self.line = station, line

    def receive(self, data: bytes):
        self.line.send(data)

    def set_up(self):
        """That is up to the base station."""

    def disconnect(self):
        """:meth:`RicServer.disconnect` closes the connection."""


class RicServer(Ric):
    """A near-RT RIC as a program of its own, for base stations that connect
    over the network. It works in real time.

    ``xapps``, ``policies``, ``hold`` and ``timeout`` as for :class:`Ric`;
    ``address``: (address, port) on which it listens (port 0: any free one,
    see ``address`` afterwards); ``transport``: ``"tcp"`` or ``"sctp"``. There is
    no password: keep the default address, which only this computer
    reaches, unless you trust the network. ``strange``: number of messages
    that made no sense; the base station is told so."""

    def __init__(self, xapps=(), address: tuple = ("127.0.0.1", PORT), policies=(), transport: str = "tcp",
                 hold: float = 2.0, timeout: float = 5.0):
        super().__init__(xapps, policies, 0.0, 0.0, hold, timeout)
        self.transport = transport
        self._listener = s = _socket(transport)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(address)
        s.listen(16)
        s.setblocking(False)
        self.address = s.getsockname()
        self._socks: dict = {}                                        # socket -> _Line
        self.strange = 0
        self._stop, self._thread, self.error = threading.Event(), None, None

    # -- connections ------------------------------------------------------------------
    def _accept(self):
        try:
            s, _ = self._listener.accept()
        except OSError:
            return
        who: list = []                                                # the base station, as soon as it has said it

        def take(message):
            if message is None:
                self._socks.pop(s, None)
                if who and self._ends.get(who[0].station) is who[0]:
                    self.disconnect(who[0].station)
                return
            try:
                m = e2ap_decode(message)
            except ValueError:
                self.strange += 1
                if who:                                               # a base station: not to anybody else
                    line.send(_error("transfer-syntax-error"))
                return
            if m.name == "E2setupRequest":
                node = m["GlobalE2node-ID"].get("gNB", {}).get("global-gNB-ID", {}).get("gnb-id", {})
                if "gnb-ID" not in node:                              # not a base station of 5G
                    line.send(e2ap_encode("E2setupFailure", {"TransactionID": m["TransactionID"],
                                                             "Cause": {"misc": "unspecified"}}))
                    return
                k = int(node["gnb-ID"], 2)
                for x in {k, *(x.station for x in who)} & set(self._lines):       # it starts again
                    if self._ends[x].line is line:
                        super(RicServer, self).disconnect(x)
                    else:                                             # and its old connection is dead
                        self.disconnect(x)
                who[:] = [_Station(k, line)]
                self._ends[k], self._lines[k] = who[0], object()
            if who:
                self._from_node(who[0], message)
        if self.transport == "tcp":
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socks[s] = line = _Line(s, self.transport, take)

    def disconnect(self, node: int | None = None):
        """Close the connection to a base station, or to all."""
        lines = [self._ends[k].line for k in ([node] if node is not None else self._lines)]
        super().disconnect(node)
        for x in lines:
            x.close()

    def subscribe(self, xapp, node: int, oid: str, trigger: bytes, actions: list, read, call) -> Subscription:
        """As :meth:`Ric.subscribe`, but a base station that has no such
        function, perhaps one of another maker, just refuses."""
        if oid in self.nodes[node].functions:
            return super().subscribe(xapp, node, oid, trigger, actions, read, call)
        return Subscription(self, node, 0, (), (), read, [(xapp, call)], "refused", f"no function {oid}")

    def _receive(self, node: int, data: bytes):
        try:
            super()._receive(node, data)
        except Unreadable:                                            # not an error in an xApp
            self.strange += 1
            self._ends[node].receive(_error("semantic-error"))

    # -- the loop ------------------------------------------------------------------------
    def serve(self, seconds: float = math.inf):
        """Work for ``seconds``, or until :meth:`stop`."""
        wall, clock = WallClock(), EventClock()
        self._reset()
        self.driver, self.run, self._ends, self._plmn = clock, self, {}, NrCell().plmn
        for x in self.xapps:
            x.ric, x._measured, x._round = self, set(), {}
            x.start()
        self.policies = {p.id: p for p in self.given}
        self._tell_policies(self.xapps)
        try:
            while not self._stop.is_set() and wall.now() < seconds:
                due = clock._heap[0][0] if clock._heap else math.inf
                if any(x.waits for x in self._socks.values()):
                    due = min(due, wall.now() + 0.005)
                ready = wall.wait(min(due, seconds, wall.now() + 0.1), [self._listener, *self._socks])
                clock.run(wall.now())
                for s in ready:
                    if s is self._listener:
                        self._accept()
                    elif s in self._socks:
                        self._socks[s].readable()
                for s, x in list(self._socks.items()):
                    if x.waits:
                        x.flush()
                    if not x.open:
                        self._socks.pop(s, None)
        finally:
            for x in list(self._socks.values()):
                x.close()
            self._listener.close()

    def stop(self):
        """End it soon; may be called from any thread."""
        self._stop.set()

    def __enter__(self) -> "RicServer":
        def work():
            try:
                self.serve()
            except BaseException as e:                                # noqa: BLE001 - raised again at the end
                self.error = e
        self._thread = threading.Thread(target=work, name="controller", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self.stop()
        self._thread.join()
        if self.error is not None:
            raise self.error
