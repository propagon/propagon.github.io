"""The other end of a co-simulation, in Python: for simulators that are
written in Python, and for tests. ns-3 and OMNeT++ have theirs in C++."""
from __future__ import annotations

import math
import os
import socket
import struct
from dataclasses import dataclass, field

import numpy as np

from . import wire
from .wire import Kind, ProtocolError, Stream, pack_text, unpack_text

__all__ = ["Client", "LiveNetwork", "PacketEvent"]


@dataclass
class PacketEvent:
    """What has become of a packet: ``number`` as given to
    :meth:`Client.send`, ``time`` and ``delay`` (s), ``user``,
    ``direction``, ``what``: ``"arrived"``, ``"marked"`` (arrived, with a
    mark for congestion) or ``"dropped"``."""
    number: int
    time: float
    delay: float
    user: int
    direction: str
    what: str


@dataclass
class Client:
    """Connects to a :class:`CoSimulation`. ``address``: ``"host:port"``, by
    default from the environment variable ``PROPAGON_COSIM``, which
    :meth:`CoSimulation.run` sets; ``name``: of the simulator; ``exchange``:
    instead of an address, a function that takes and gives (kind, body)."""
    address: str | None = None
    name: str = "Python"
    exchange: object = None
    timeout: float | None = None
    _queue: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        if self.exchange is None:
            address = self.address or os.environ.get("PROPAGON_COSIM")
            if not address:
                raise ValueError("no address, and PROPAGON_COSIM is not set")
            host, _, port = address.rpartition(":")
            self._stream = Stream(socket.create_connection((host or "127.0.0.1", int(port)), self.timeout))
            self._stream.sock.settimeout(self.timeout)
            self.exchange = self._over_stream
        else:
            self._stream = None
        self._number = 0
        b = self._ask(Kind.HELLO, struct.pack("<IH", wire.MAGIC, wire.VERSION) + pack_text(self.name))
        self.version, = struct.unpack_from("<H", b)
        self.propagon, at = unpack_text(b, 2)
        what, self.fc, self.step, self.period, self.slot, self.duration, self.n_users, self.n_cells, n = \
            struct.unpack_from("<BdddddIIH", b, at)
        at += struct.calcsize("<BdddddIIH")
        self.flows = []
        for _ in range(n):
            text, at = unpack_text(b, at)
            self.flows.append(text)
        self.has_channel, self.has_network = bool(what & wire.CHANNEL), bool(what & wire.NETWORK)
        self.wants_positions = bool(what & wire.POSITIONS)

    def _over_stream(self, kind: int, body: bytes) -> tuple[int, bytes]:
        self._stream.write(kind, body)
        got = self._stream.read()
        if got is None:
            raise ProtocolError("Propagon has hung up")
        return got

    def _ask(self, kind: int, body: bytes = b"") -> bytes:
        k, answer = self.exchange(kind, body)
        if k == Kind.ERROR:
            raise ProtocolError(unpack_text(answer)[0])
        if k != kind:
            raise ProtocolError(f"the answer to a message of kind {kind} has kind {k}")
        return answer

    # -- the channel ----------------------------------------------------------------
    @staticmethod
    def _links(t: float, fc: float, links) -> bytes:
        x = np.zeros(len(links), wire.LINK)
        for i, (a, pa, b, pb) in enumerate(links):
            x[i] = ((a, b), (pa, pb))
        return struct.pack("<ddI", t, fc, len(x)) + x.tobytes()

    def gains(self, links, time: float = 0.0, fc: float = 0.0) -> np.ndarray:
        """``links``: (first end, its position, second end, its position).
        Returns (links, 2): gain in dB and delay in s."""
        links = list(links)
        return np.frombuffer(self._ask(Kind.GAINS, self._links(time, fc, links)), "<f8").reshape(len(links), 2)

    def rays(self, a: int, at_a, b: int, at_b, time: float = 0.0, fc: float = 0.0) -> np.ndarray:
        """The rays from ``a`` to ``b``, an array of :data:`wire.RAY`."""
        x = self._ask(Kind.RAYS, self._links(time, fc, [(a, at_a, b, at_b)]))
        return np.frombuffer(x, wire.RAY, struct.unpack_from("<I", x)[0], 4)

    # -- the network -----------------------------------------------------------------
    def send(self, user: int, direction: str, packet: bytes, time: float, flow: str | int = 0) -> int:
        """A packet that enters the network at ``time``. It goes with the
        next :meth:`advance`; returns its number."""
        self._number += 1
        f = self.flows.index(flow) if isinstance(flow, str) else flow
        self._queue.append(wire.PACKET.pack(self._number, time, user, direction == "UL", f, len(packet)) + packet)
        return self._number

    def advance(self, time: float, places: dict | None = None) -> tuple[float, list[PacketEvent]]:
        """Let the network do everything up to and including ``time``.
        ``places``: phone -> position (m) at ``time`` of those that have
        moved. Returns when the next exchange is due, if no packet is sent
        before, and what has happened to the packets."""
        x = np.array([(u, tuple(p)) for u, p in (places or {}).items()], wire.PLACE)
        body = [struct.pack("<dI", time, len(x)), x.tobytes(), struct.pack("<I", len(self._queue)), *self._queue]
        self._queue = []
        b = self._ask(Kind.ADVANCE, b"".join(body))
        due, _ = struct.unpack_from("<dI", b)
        events = [PacketEvent(k, t, d, u, "UL" if ul else "DL", ("arrived", "marked", "dropped")[what])
                  for k, t, d, u, ul, what in wire.EVENT.iter_unpack(b[12:])]
        return due, events

    def due(self, time: float, next_time: float) -> float:
        """When to call :meth:`advance` after a packet was sent at ``time``,
        while ``next_time`` was the next exchange: at the beginning of the
        next slot, if that is earlier."""
        return min(next_time, max(math.ceil(time / self.slot - 1e-6) * self.slot, time))

    def state(self) -> np.ndarray:
        """Cell, RSRP and SINR of every phone, an array of
        :data:`wire.STATE`."""
        return np.frombuffer(self._ask(Kind.STATE), wire.STATE, offset=4)

    def close(self):
        """The simulation is over."""
        if self.exchange is not None:
            self._ask(Kind.BYE)
            self.exchange = None
            if self._stream is not None:
                self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if kind is None:
            self.close()
        elif self._stream is not None:
            self._stream.close()


class LiveNetwork:
    """The network as a part of an event simulator in Python: it carries
    packets, and comes along with the clock of the simulator.

    ``client``: a :class:`Client`; ``clock``: a SimPy ``Environment``, or an
    object with the time ``now`` (s) and a method ``at(time, action)``, such as
    :class:`propagon.stack.EventClock`; ``where``: function that returns a
    dictionary phone -> position (m) at this moment, for a network that asks
    for it (:class:`propagon.cosim.LiveCells`)."""

    def __init__(self, client: Client, clock, where=None):
        self.client, self.clock, self.where = client, clock, where
        self._then, self._due = {}, math.inf
        self._plan(clock.now)

    def send(self, user: int, direction: str, packet: bytes, then=None, flow: str | int = 0) -> int:
        """A packet, from its IP header on, that enters the network now, at
        the gateway (``"DL"``) or at the phone ``user`` (``"UL"``).
        ``then(event)`` is called when it has arrived or the network has given
        it up, with a :class:`PacketEvent`; returns its number."""
        now = self.clock.now
        number = self.client.send(user, direction, packet, now, flow)
        if then is not None:
            self._then[number] = then
        self._plan(self.client.due(now, self._due))
        return number

    def _plan(self, due: float):
        if due < self._due:
            self._due = due
            if hasattr(self.clock, "at"):
                self.clock.at(due, lambda: self._exchange(due))
            else:
                wait = self.clock.timeout(max(due - self.clock.now, 0.0))
                wait.callbacks.append(lambda _: self._exchange(due))

    def _exchange(self, due: float):
        if due != self._due:                                          # an earlier one took its place
            return
        self._due = math.inf
        now = max(due, self.clock.now)
        due, events = self.client.advance(now, self.where() if self.client.wants_positions else None)
        for e in events:
            then = self._then.pop(e.number, None)
            if then is not None:
                then(e)
        self._plan(due)
