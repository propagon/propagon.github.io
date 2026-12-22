"""The traffic on the E2 interface as a capture file for Wireshark."""
from __future__ import annotations

import struct

from ..stack.pcap import _write

__all__ = ["write_e2_pcap"]

PORT = 36421                                                          # any: IANA has assigned none to E2AP
PPID = 70                                                             # payload protocol, ETSI TS 104 038 Clause 6.1


def _crc32c_table() -> list:
    out = []
    for n in range(256):
        for _ in range(8):
            n = n >> 1 ^ (0x82F63B78 if n & 1 else 0)
        out.append(n)
    return out


_TABLE = _crc32c_table()


def crc32c(data: bytes) -> int:
    """The checksum of SCTP (RFC 9260 Appendix A)."""
    c, table = 0xFFFFFFFF, _TABLE
    for b in data:
        c = c >> 8 ^ table[(c ^ b) & 255]
    return c ^ 0xFFFFFFFF


def _packet(up: bool, node: int, tsn: int, number: int, data: bytes) -> bytes:
    """One SCTP packet with one whole message. The controller has the address
    10.2.0.1, base station number k (from 0) 10.2.1.(k + 1)."""
    ric, station = bytes([10, 2, 0, 1]), bytes([10, 2, 1 + (node + 1) // 256, (node + 1) % 256])
    chunk = struct.pack(">BBHIHHI", 0, 3, 16 + len(data), tsn, 0, number % 65536, PPID) + data
    chunk += b"\0" * (-len(data) % 4)
    ports = (40000 + node, PORT) if up else (PORT, 40000 + node)
    head = struct.pack(">HHI", *ports, 0x45320000 + 2 * node + up)
    body = head + struct.pack("<I", crc32c(head + bytes(4) + chunk)) + chunk
    if len(body) > 65515:
        raise ValueError("a message of more than 64 kB does not fit in one packet")
    ip = struct.pack(">BBHHHBBH4s4s", 0x45, 0, 20 + len(body), 0, 0, 64, 132, 0, *((station, ric) if up else
                                                                                 (ric, station)))
    s = sum(struct.unpack(">10H", ip))
    s = (s & 0xFFFF) + (s >> 16)
    return ip[:10] + (~s & 0xFFFF).to_bytes(2, "big") + ip[12:] + body


def write_e2_pcap(path, ric) -> int:
    """Write all messages between a :class:`propagon.oran.Ric` and its base
    stations to a pcap file, at the times at which they were sent. Every
    message is one SCTP packet; the handshake and the acknowledgements of SCTP
    are left out. Wireshark (from 4.0) decodes E2AP and E2SM-KPM. Returns the
    number of messages."""
    nodes, count, rows = {}, {}, []
    for r in ric.log:
        k = nodes.setdefault(r.node, len(nodes))
        n = count[k, r.up] = count.get((k, r.up), -1) + 1
        rows.append((r.sent, _packet(r.up, k, n + 1, n, r.data)))
    return _write(path, rows, 101)                                    # LINKTYPE_RAW: IP packets
