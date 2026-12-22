"""IP packets as on the wire: IPv4 (RFC 791), UDP (RFC 768), TCP (RFC 9293)
and the ICMP echo (RFC 792).

Addresses are 32-bit integers inside the simulator; :func:`ip_address` and
:func:`ip_text` convert them. Packets are :class:`bytes`, with valid
checksums, so that a capture can be read by any network tool.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

__all__ = ["IpPacket", "ip_address", "ip_text", "checksum", "ipv4_packet", "udp_packet", "tcp_packet", "icmp_echo",
           "read_packet", "mark_congestion", "replace_address"]

ICMP, TCP, UDP = 1, 6, 17
FIN, SYN, RST, PSH, ACK, URG, ECE, CWR = (1 << i for i in range(8))
NOT_ECT, ECT1, ECT0, CE = range(4)                                    # the ECN field (RFC 3168 Section 5)

_IP = struct.Struct(">BBHHHBBHII")
_UDP = struct.Struct(">HHHH")
_TCP = struct.Struct(">HHIIBBHHH")
_STAMPS = struct.Struct(">HBBII")                                     # NOP NOP, timestamps


def ip_address(text: str | int) -> int:
    """``"198.18.0.1"`` as an integer."""
    if isinstance(text, int):
        return text
    parts = [int(x) for x in text.split(".")]
    if len(parts) != 4 or not all(0 <= x < 256 for x in parts):
        raise ValueError(f"{text!r} is not an IPv4 address")
    return int.from_bytes(bytes(parts), "big")


def ip_text(address: int) -> str:
    """An integer address in the usual form with four numbers."""
    return ".".join(str(b) for b in address.to_bytes(4, "big"))


def checksum(data: bytes, start: int = 0) -> int:
    """The Internet checksum (RFC 1071): the ones' complement of the ones'
    complement sum of the 16-bit words of ``data`` and of ``start``. The
    sum is the remainder of the whole number divided by 65535."""
    n = int.from_bytes(data, "big")
    return -((n << 8 if len(data) & 1 else n) + start) % 0xFFFF


def ipv4_packet(src: int, dst: int, protocol: int, payload: bytes, ident: int = 0, ecn: int = 0, dscp: int = 0,
                ttl: int = 64) -> bytes:
    """An IPv4 packet that must not be fragmented. ``ecn``: the ECN field;
    ``dscp``: the class of service."""
    h = _IP.pack(0x45, dscp << 2 | ecn, 20 + len(payload), ident & 0xFFFF, 0x4000, ttl, protocol, 0, src, dst)
    return h[:10] + checksum(h).to_bytes(2, "big") + h[12:] + payload


def _pseudo(src: int, dst: int, protocol: int, length: int) -> int:
    return (src >> 16) + (src & 0xFFFF) + (dst >> 16) + (dst & 0xFFFF) + protocol + length


def udp_packet(src: int, sport: int, dst: int, dport: int, payload: bytes, **ip) -> bytes:
    """An IPv4/UDP datagram; ``ip``: arguments of :func:`ipv4_packet`."""
    n = 8 + len(payload)
    c = checksum(_UDP.pack(sport, dport, n, 0) + payload, _pseudo(src, dst, UDP, n)) or 0xFFFF
    return ipv4_packet(src, dst, UDP, _UDP.pack(sport, dport, n, c) + payload, **ip)


def icmp_echo(src: int, dst: int, ident: int, number: int, payload: bytes = bytes(56), reply: bool = False) -> bytes:
    """The packet that ``ping`` sends, or the answer to it."""
    body = struct.pack(">HH", ident & 0xFFFF, number & 0xFFFF) + payload
    kind = bytes([0 if reply else 8, 0])
    return ipv4_packet(src, dst, ICMP, kind + checksum(kind + b"\0\0" + body).to_bytes(2, "big") + body, number)


def tcp_packet(src: int, sport: int, dst: int, dport: int, seq: int, ack: int, flags: int, window: int,
               payload: bytes = b"", mss: int | None = None, scale: int | None = None, sack_ok: bool = False,
               stamps: tuple | None = None, sack=(), **ip) -> bytes:
    """An IPv4/TCP segment. ``window``: the field in the header, not scaled.
    Options: ``mss`` (bytes), ``scale`` (window scale), ``sack_ok`` (SACK
    permitted), ``stamps`` = (TSval, TSecr), ``sack``: blocks (first, after
    the last) of sequence numbers. ``ip``: arguments of
    :func:`ipv4_packet`."""
    opt = b""
    if mss is not None:
        opt += struct.pack(">BBH", 2, 4, mss)
    if stamps is not None and sack_ok:
        opt += struct.pack(">BBBBII", 4, 2, 8, 10, *stamps)
    elif stamps is not None:
        opt += _STAMPS.pack(0x0101, 8, 10, *stamps)
    elif sack_ok:
        opt += b"\1\1\4\2"
    if scale is not None:
        opt += bytes([1, 3, 3, scale])
    if sack:
        opt += bytes([1, 1, 5, 2 + 8 * len(sack)]) + b"".join(
            struct.pack(">II", a & 0xFFFFFFFF, b & 0xFFFFFFFF) for a, b in sack)
    n = 20 + len(opt)
    if n > 60:
        raise ValueError("the options of a TCP header have at most 40 bytes")
    h = _TCP.pack(sport, dport, seq & 0xFFFFFFFF, ack & 0xFFFFFFFF, n << 2, flags, window, 0, 0) + opt
    c = checksum(h + payload, _pseudo(src, dst, TCP, n + len(payload)))
    return ipv4_packet(src, dst, TCP, h[:16] + c.to_bytes(2, "big") + h[18:] + payload, **ip)


@dataclass
class IpPacket:
    """The fields of a packet that :func:`read_packet` has read. ``ecn``:
    the ECN field; for TCP: ``seq``, ``ack``, ``flags``, ``window`` as in the
    header and the options ``mss``, ``scale``, ``sack_ok``, ``stamps`` and
    ``sack``; for ICMP, ``sport`` holds type and code, ``seq`` the number of
    the echo and ``dport`` its identifier."""
    src: int
    dst: int
    protocol: int
    ecn: int
    sport: int = 0
    dport: int = 0
    payload: bytes = b""
    seq: int = 0
    ack: int = 0
    flags: int = 0
    window: int = 0
    mss: int | None = None
    scale: int | None = None
    sack_ok: bool = False
    stamps: tuple | None = None
    sack: tuple = ()
    valid: bool = True


def read_packet(packet: bytes, check: bool = False) -> IpPacket:
    """The fields of an IPv4 packet with UDP, TCP or ICMP in it. With
    ``check`` the checksums are verified (``valid``). Raises
    :class:`ValueError` for anything else."""
    if len(packet) < 20 or packet[0] >> 4 != 4:
        raise ValueError("not an IPv4 packet")
    ihl, size = (packet[0] & 15) * 4, packet[2] << 8 | packet[3]
    if ihl < 20 or not ihl <= size <= len(packet) or (packet[6] & 0x3F or packet[7]):
        raise ValueError("a broken or fragmented IPv4 packet")
    proto, (src, dst) = packet[9], struct.unpack_from(">II", packet, 12)
    p = IpPacket(src, dst, proto, packet[1] & 3)
    body = packet[ihl:size]
    if check:
        start = _pseudo(src, dst, proto, len(body)) if proto != ICMP else 0
        free = proto == UDP and body[6:8] == b"\0\0"
        p.valid = checksum(packet[:ihl]) == 0 and (free or checksum(body, start) == 0)
    if proto == TCP and len(body) >= 20:
        p.sport, p.dport, p.seq, p.ack, off, p.flags, p.window, _, _ = _TCP.unpack_from(body)
        off = (off >> 4) * 4
        if not 20 <= off <= len(body):
            raise ValueError("a broken TCP header")
        p.payload = body[off:]
        if off == 32 and body[20:24] == b"\1\1\x08\x0a":              # the usual case
            p.stamps = struct.unpack_from(">II", body, 24)
        elif off > 20:
            _options(p, body[20:off])
    elif proto == UDP and len(body) >= 8:
        p.sport, p.dport, n, _ = _UDP.unpack_from(body)
        p.payload = body[8:n]
    elif proto == ICMP and len(body) >= 8:
        p.sport, _, p.dport, p.seq = _UDP.unpack_from(body)
        p.payload = body[8:]
    else:
        raise ValueError("not a TCP, UDP or ICMP packet")
    return p


def _options(p: IpPacket, opt: bytes):
    i = 0
    while i < len(opt) and opt[i]:
        if opt[i] == 1:
            i += 1
            continue
        n = opt[i + 1] if i + 1 < len(opt) else 0
        if n < 2 or i + n > len(opt):
            raise ValueError("a broken TCP option")
        kind, val = opt[i], opt[i + 2:i + n]
        if kind == 2 and n == 4:
            p.mss = int.from_bytes(val, "big")
        elif kind == 3 and n == 3:
            p.scale = min(val[0], 14)
        elif kind == 4:
            p.sack_ok = True
        elif kind == 5:
            v = struct.unpack(f">{len(val) // 4}I", val[:len(val) // 4 * 4])
            p.sack = tuple(zip(v[::2], v[1::2]))
        elif kind == 8 and n == 10:
            p.stamps = struct.unpack(">II", val)
        i += n


def mark_congestion(packet: bytes) -> bytes:
    """The packet with the codepoint "congestion experienced" in its ECN
    field, as a router sets it instead of dropping the packet."""
    h = bytearray(packet[:20])
    h[1] |= CE
    h[10:12] = b"\0\0"
    h[10:12] = checksum(h).to_bytes(2, "big")
    return bytes(h) + packet[20:]


def replace_address(packet: bytes, src: int | None = None, dst: int | None = None) -> bytes:
    """The packet with another source or destination address, as a gateway
    rewrites it on the way. The checksums are updated (RFC 1624)."""
    old = struct.unpack_from(">II", packet, 12)
    new = [o if a is None else a for a, o in zip((src, dst), old)]
    more = sum((a >> 16) + (a & 0xFFFF) for a in new) - sum((a >> 16) + (a & 0xFFFF) for a in old)
    out = bytearray(packet)
    struct.pack_into(">II", out, 12, *new)
    for at in (10, {TCP: 36, UDP: 26}.get(packet[9])):                # of the header, and of what is in the packet
        if at is not None and (packet[9] != UDP or at == 10 or packet[at:at + 2] != b"\0\0"):
            c = (int.from_bytes(packet[at:at + 2], "big") - more) % 0xFFFF
            out[at:at + 2] = (c or 0xFFFF * (at == 26)).to_bytes(2, "big")
    return bytes(out)
