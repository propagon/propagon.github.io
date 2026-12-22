"""What applications put into their packets: DNS messages (RFC 1035), the
messages that open a TLS 1.3 connection, its records (RFC 8446), and RTP
headers (RFC 3550).

The formats are real, so that network tools can read a capture. Keys, random
numbers and the data themselves are zeros.
"""
from __future__ import annotations

import struct

__all__ = ["dns_query", "dns_answer", "dns_read", "tls_client_hello", "tls_server_hello", "tls_records", "tls_size",
           "rtp_packet"]

_RECORD = 16384                                                       # most bytes in a TLS record


def _dns_name(name: str) -> bytes:
    return b"".join(bytes([len(x)]) + x.encode("ascii") for x in name.split(".")) + b"\0"


def dns_query(number: int, name: str) -> bytes:
    """A question for the IPv4 address of ``name``; ``number`` comes back in
    the answer."""
    return struct.pack(">6H", number & 0xFFFF, 0x0100, 1, 0, 0, 0) + _dns_name(name) + struct.pack(">HH", 1, 1)


def dns_answer(query: bytes, address: int, ttl: int = 300) -> bytes:
    """The answer to a query: ``address``, valid for ``ttl`` seconds."""
    head = struct.pack(">6H", int.from_bytes(query[:2], "big"), 0x8180, 1, 1, 0, 0)
    return head + query[12:] + struct.pack(">HHHIHI", 0xC00C, 1, 1, ttl, 4, address)


def dns_read(message: bytes) -> tuple[int, str, int | None]:
    """(number, name, address or None for a query) of a DNS message as made
    here."""
    i, parts = 12, []
    while message[i]:
        parts.append(message[i + 1:i + 1 + message[i]].decode("ascii"))
        i += 1 + message[i]
    answers = message[6] << 8 | message[7]
    return (message[0] << 8 | message[1], ".".join(parts),
            int.from_bytes(message[-4:], "big") if answers else None)


def _extension(kind: int, body: bytes) -> bytes:
    return struct.pack(">HH", kind, len(body)) + body


def _hello(kind: int, body: bytes) -> bytes:
    """A handshake message in a record of its own."""
    m = bytes([kind]) + len(body).to_bytes(3, "big") + body
    return struct.pack(">BHH", 22, 0x0301 if kind == 1 else 0x0303, len(m)) + m


def tls_client_hello(name: str, protocols=("h2", "http/1.1"), size: int = 512) -> bytes:
    """The first message of a client for the server ``name``: TLS 1.3 with a
    key for X25519. It is padded to ``size`` bytes, as browsers do."""
    host = b"\0" + struct.pack(">H", len(name)) + name.encode("ascii")
    alpn = b"".join(bytes([len(p)]) + p.encode("ascii") for p in protocols)
    ext = (_extension(0, struct.pack(">H", len(host)) + host)
           + _extension(10, struct.pack(">HHH", 4, 0x001D, 0x0017))
           + _extension(13, struct.pack(">HHHH", 6, 0x0403, 0x0804, 0x0401))
           + _extension(16, struct.pack(">H", len(alpn)) + alpn)
           + _extension(43, b"\2\3\4") + _extension(45, b"\1\1")
           + _extension(51, struct.pack(">HHH", 36, 0x001D, 32) + bytes(32)))
    front = struct.pack(">H", 0x0303) + bytes(32) + b"\x20" + bytes(32) + struct.pack(
        ">HHHHBB", 6, 0x1301, 0x1302, 0x1303, 1, 0)
    room = size - (4 + len(front) + 2 + len(ext) + 4)
    if room >= 0:
        ext += _extension(21, bytes(room))
    return _hello(1, front + struct.pack(">H", len(ext)) + ext)


def tls_server_hello() -> bytes:
    """The answer of the server; from here on everything is encrypted."""
    ext = _extension(43, b"\3\4") + _extension(51, struct.pack(">HH", 0x001D, 32) + bytes(32))
    return _hello(2, struct.pack(">H", 0x0303) + bytes(32) + b"\x20" + bytes(32) + struct.pack(">HB", 0x1301, 0)
                  + struct.pack(">H", len(ext)) + ext)


def tls_size(n: int) -> int:
    """Bytes on the connection for ``n`` bytes of data: every record of up to
    16,384 bytes has a header (5), a type (1) and a code that protects it
    (16)."""
    return n + 22 * -(-n // _RECORD)


def tls_records(n: int):
    """``n`` bytes of data as encrypted records: headers (bytes) and, in turn,
    the number of bytes that follow, as :meth:`TcpEndpoint.write` takes
    them."""
    while n > 0:
        k = min(n, _RECORD) + 17
        yield struct.pack(">BHH", 23, 0x0303, k)
        yield k
        n -= _RECORD


def rtp_packet(size: int, number: int, stamp: int, source: int, kind: int = 96, marker: bool = False) -> bytes:
    """An RTP packet with ``size`` bytes of media; ``number``: sequence
    number; ``stamp``: in the clock of the medium; ``source``: SSRC;
    ``kind``: payload type; ``marker``: the first packet of a talk spurt or
    the last one of a picture."""
    return struct.pack(">BBHII", 0x80, bool(marker) << 7 | kind, number & 0xFFFF, stamp & 0xFFFFFFFF,
                       source & 0xFFFFFFFF) + bytes(size)
