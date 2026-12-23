"""The messages between Propagon and another simulator.

The other simulator is the client: it opens a TCP connection, sends a request
and waits for the answer. Then it sends the next one. A message is a
``uint32`` with the number of bytes that follow, a ``uint8`` with its kind
(:class:`Kind`), and the body. All numbers are little-endian, floating-point
numbers are 64 bits wide, times are in seconds, positions in metres (x, y, z),
and a string is its length in bytes (``uint16``) and UTF-8 text.

================= ==========================================================
Request           Body, and the body of the answer
================= ==========================================================
``HELLO``         ``uint32`` magic number, ``uint16`` version, string: name of
                  the simulator. Answer: ``uint16`` version, string: version
                  of Propagon, ``uint8`` what there is (1 a channel, 2 a
                  network, 4 the network wants positions), ``float64`` carrier
                  frequency (Hz), ``float64`` step (m) and ``float64`` period
                  (s) for which paths hold, ``float64`` length of a slot and
                  ``float64`` longest time that the network simulates (s),
                  ``uint32`` numbers of phones and of cells, ``uint16`` number
                  of flows and their names
``GAINS``         ``float64`` time, ``float64`` carrier frequency (0: that of
                  the channel), ``uint32`` number of links, and for each
                  ``uint32`` the two ends and ``float64[6]`` their positions.
                  Answer: ``float64[2]`` for each: gain (dB), delay (s)
``RAYS``          the same for one link. Answer: ``uint32`` number of rays, and
                  for each :data:`RAY`
``ADVANCE``       ``float64`` time, ``uint32`` number of positions, for each
                  ``uint32`` phone and ``float64[3]`` position,
                  ``uint32`` number of packets, for each :data:`PACKET` and its
                  bytes. Answer: ``float64`` when the next exchange is due,
                  ``uint32`` number of events, for each :data:`EVENT`
``STATE``         empty. Answer: ``uint32`` number of phones, for each
                  :data:`STATE`
``BYE``           empty. Answer: empty; the connection ends
================= ==========================================================

``ERROR`` can answer every request; its body is a string.
"""
from __future__ import annotations

import socket
import struct

import numpy as np

__all__ = ["EVENT", "Kind", "PACKET", "ProtocolError", "RAY", "STATE", "Stream", "VERSION", "pack_text", "unpack_text"]

MAGIC, VERSION = 0x4F434750, 1                                        # "PGCO"
LARGEST = 1 << 28


class Kind:
    """The kinds of messages."""
    HELLO, GAINS, RAYS, ADVANCE, STATE, BYE, ERROR = 1, 2, 3, 4, 5, 6, 255


#: What there is, in the answer to ``HELLO``.
CHANNEL, NETWORK, POSITIONS = 1, 2, 4

#: A ray from the first end to the second: ``a``: field transfer in the
#: (theta, phi) directions of the arrival (rows) and of the departure
#: (columns), with the phase of the carrier; ``delay`` (s); ``dod``: unit
#: vector of the departure; ``doa``: from the second end to where the ray comes
#: from; ``doppler``: shift by things that move on the way (Hz), without the
#: motion of the two ends; ``cluster``: rays with the same number belong
#: together.
RAY = np.dtype([("a", "<c16", (2, 2)), ("delay", "<f8"), ("dod", "<f8", 3), ("doa", "<f8", 3), ("doppler", "<f8"),
                ("cluster", "<u4")])

#: A link in a request: its ends and where they are.
LINK = np.dtype([("ends", "<u4", 2), ("at", "<f8", (2, 3))])

#: Where a phone is.
PLACE = np.dtype([("phone", "<u4"), ("at", "<f8", 3)])

#: What goes before the bytes of a packet: a number that the client chooses,
#: the time at which it enters (s), phone, direction (0 downlink, 1 uplink),
#: number of the flow, length.
PACKET = struct.Struct("<QdIBHI")

#: What has become of a packet: its number, when (s), how long it took (s),
#: phone, direction, and what: 0 it has arrived, 1 it has arrived with a mark
#: for congestion (ECN), 2 the network has given it up.
EVENT = struct.Struct("<QddIBB")

#: How a phone is: its cell (-1: none), RSRP (dBm) and SINR (dB) of the cell.
STATE = np.dtype([("cell", "<i4"), ("rsrp_dbm", "<f8"), ("sinr_db", "<f8")])


class ProtocolError(RuntimeError):
    """The other side sent something that has no place here, or reported an
    error."""


def pack_text(text: str) -> bytes:
    """A string in a message."""
    raw = text.encode()[:65535]
    return struct.pack("<H", len(raw)) + raw


def unpack_text(body, at: int = 0) -> tuple[str, int]:
    """(the string at ``at``, where it ends)."""
    n, = struct.unpack_from("<H", body, at)
    if at + 2 + n > len(body):
        raise ProtocolError("a message ends within a string")
    return bytes(body[at + 2:at + 2 + n]).decode(errors="replace"), at + 2 + n


class Stream:
    """Whole messages over a connected socket."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        if sock.family != getattr(socket, "AF_UNIX", None):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._in = sock.makefile("rb", buffering=1 << 16)

    def write(self, kind: int, body: bytes = b""):
        """Send a message."""
        self.sock.sendall(struct.pack("<IB", len(body) + 1, kind) + body)

    def read(self) -> tuple[int, bytes] | None:
        """The next message: (kind, body); None: the other side has hung
        up."""
        head = self._in.read(4)
        if not head:
            return None
        n = int.from_bytes(head, "little")
        if len(head) < 4 or not 0 < n <= LARGEST:
            raise ProtocolError("this is not a message for Propagon")
        body = self._in.read(n)
        if len(body) < n:
            raise ProtocolError("the connection broke off within a message")
        return body[0], body[1:]

    def close(self):
        """Hang up."""
        self._in.close()
        self.sock.close()
