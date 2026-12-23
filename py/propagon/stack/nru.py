"""The user plane protocol between base stations (NR-U, TS 38.425 V19.1.0)
in GTP-U tunnels (TS 29.281 V19.2.0).

When a phone uses two base stations, the one that hosts PDCP sends PDCP PDUs
to the other through a tunnel per radio bearer. Every packet carries a frame
of this protocol in a header extension: :class:`UserData` numbers the packets
and says what to discard, :class:`DeliveryStatus` comes back with what the
phone has, what was lost on the way and how much more the other base station
wants, and :class:`Assistance` tells about its radio link. :func:`encode_nru`
and :func:`decode_nru` turn frames into bytes and back, :func:`gtp_packet`
and :func:`read_gtp` do the same for the tunnel. The elements behind the "New
IE Flags" octet, for retransmissions by remaining time, are not written and
are skipped when a frame has them.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

__all__ = ["Assistance", "DeliveryStatus", "GTP_PORT", "UserData", "decode_nru", "encode_nru", "gtp_packet", "read_gtp"]

GTP_PORT = 2152                                                       # TS 29.281 Clause 4.4.2.3
_G_PDU, _NR_RAN_CONTAINER = 255, 0x84


@dataclass
class UserData:
    """DL USER DATA (PDU type 0). ``number``: of this packet in the tunnel;
    ``poll``: a status report is wanted now; ``report_at``: and one when the
    PDCP PDU with this SN has been delivered; ``flush``: discard every PDCP
    PDU up to this SN; ``discard``: (first SN, number of PDUs) blocks to
    discard; ``more``: there is more data for the bearer; ``again``: the PDU
    is sent again; ``beyond``: reports shall name PDUs delivered out of
    sequence; ``assist``: assistance information is wanted; ``burst``: size of
    the data burst (bytes); ``pause``: time to the next one (s)."""
    number: int
    poll: bool = False
    report_at: int | None = None
    flush: int | None = None
    discard: list = field(default_factory=list)
    more: bool = False
    again: bool = False
    beyond: bool = False
    assist: bool = False
    burst: int | None = None
    pause: float | None = None


@dataclass
class DeliveryStatus:
    """DL DATA DELIVERY STATUS (PDU type 1). ``buffer``: bytes that the base
    station wants to have for the bearer, counted from the last PDU that it
    reports; ``rate``: bytes per second that it wants; ``delivered``: highest
    PDCP SN up to which the phone has everything (RLC AM); ``sent``: highest
    PDCP SN given to the MAC; ``lost``: (first, last) numbers of tunnel packets
    that did not arrive; ``beyond``: (first, last) PDCP SNs delivered out of
    sequence; ``cause``: 1 the radio link is down, 2 it is up again (3 to 6:
    one direction, see Clause 5.5.3.23); ``delivered_again`` and
    ``sent_again``: the same as above for PDUs sent again; ``polled``: number
    of the packet that asked for the report, ``held``: time since it came
    (s, sent in full ms); ``final``: the last report."""
    buffer: int
    rate: int | None = None
    delivered: int | None = None
    sent: int | None = None
    lost: list = field(default_factory=list)
    beyond: list = field(default_factory=list)
    cause: int | None = None
    delivered_again: int | None = None
    sent_again: int | None = None
    polled: int | None = None
    held: float | None = None
    final: bool = False


@dataclass
class Assistance:
    """ASSISTANCE INFORMATION DATA (PDU type 2). ``duplicate``: advice to
    send every PDU over both base stations, or not; ``quality``: (type, bytes)
    pairs of Clause 5.5.3.38, such as (1, average CQI) or (4, downlink radio
    quality index); ``ul_delay`` and ``dl_delay``: measured by the base
    station (s, sent in full ms); ``ul_congestion`` and ``dl_congestion``:
    share of packets to mark; ``discard``: advice to discard packets of low
    importance, or not; ``ul_rate`` and ``dl_rate``: available bit rate
    (bit/s, sent in kbit/s)."""
    duplicate: bool | None = None
    quality: list = field(default_factory=list)
    ul_delay: float | None = None
    dl_delay: float | None = None
    ul_congestion: float | None = None
    dl_congestion: float | None = None
    discard: bool | None = None
    ul_rate: float | None = None
    dl_rate: float | None = None


def _flags(*bits) -> bytes:
    v = 0
    for b in bits:
        v = v << 1 | bool(b)
    return bytes([v])


def _u(value, size: int) -> bytes:
    return b"" if value is None else int(value).to_bytes(size, "big")


def _ms(seconds):
    return None if seconds is None else round(1e3 * seconds)


def _table(rows, *sizes) -> bytes:
    """The number of rows and the rows, if there are any."""
    if len(rows) > 255:
        raise ValueError("a frame has room for at most 255 entries")
    return b"".join([bytes([len(rows)]), *(_u(x, n) for row in rows for x, n in zip(row, sizes))]) if rows else b""


def encode_nru(f) -> bytes:
    """The bytes of a frame, padded to 4 n - 2 (Clause 5.5.3.24)."""
    if isinstance(f, UserData):
        out = (_flags(0, 0, 0, 0, 0, f.discard, f.flush is not None, f.poll)
               + _flags(0, f.burst is not None, f.pause is not None, f.beyond, f.report_at is not None, f.more,
                        f.assist, f.again)
               + _u(f.number, 3) + _u(f.flush, 3) + _table(f.discard, 3, 1) + _u(f.report_at, 3) + _u(f.burst, 3)
               + _u(None if f.pause is None else round(1e4 * f.pause), 2))
    elif isinstance(f, DeliveryStatus):
        out = (_flags(0, 0, 0, 1, f.sent is not None, f.delivered is not None, f.final, f.lost)
               + _flags(0, f.held is not None, f.polled is not None, f.beyond, f.rate is not None,
                        f.sent_again is not None, f.delivered_again is not None, f.cause is not None)
               + _u(f.buffer, 4) + _u(f.rate, 4) + _table(f.lost, 3, 3) + _u(f.delivered, 3) + _u(f.sent, 3)
               + _u(f.cause, 1) + _u(f.delivered_again, 3) + _u(f.sent_again, 3) + _table(f.beyond, 3, 3)
               + _u(f.polled, 3) + _u(_ms(f.held), 4))
    else:
        share = [None if x is None else round(1e4 * x) for x in (f.ul_congestion, f.dl_congestion)]
        rate = [None if x is None else round(x / 1e3) for x in (f.ul_rate, f.dl_rate)]
        out = (_flags(0, 0, 1, 0, f.duplicate is not None, f.quality, f.ul_delay is not None, f.dl_delay is not None)
               + _flags(0, *(x is not None for x in rate), f.discard is not None, f.discard,
                        *(x is not None for x in share), f.duplicate)
               + (bytes([len(f.quality)]) if f.quality else b"")
               + b"".join(bytes([kind, len(value)]) + value for kind, value in f.quality)
               + _u(_ms(f.ul_delay), 4) + _u(_ms(f.dl_delay), 4) + _u(share[0], 2) + _u(share[1], 2)
               + _u(rate[0], 4) + _u(rate[1], 4))
    return out + bytes((2 - len(out)) % 4)


class _Reader:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def take(self, size: int) -> bytes:
        self.pos += size
        if self.pos > len(self.data):
            raise ValueError("the frame ends too early")
        return self.data[self.pos - size:self.pos]

    def u(self, size: int, present=True):
        return int.from_bytes(self.take(size), "big") if present else None

    def table(self, present, *sizes) -> list:
        return [tuple(self.u(n) for n in sizes) for _ in range(self.u(1))] if present else []


def decode_nru(data: bytes):
    """The frame in ``data``; ValueError when it is cut off or of an unknown
    type."""
    r = _Reader(data)
    a, b = r.u(1), r.u(1)
    kind = a >> 4

    def bit(octet, k):
        return bool(octet >> k & 1)
    if kind == 0:
        f = UserData(r.u(3), poll=bit(a, 0), more=bit(b, 2), again=bit(b, 0), beyond=bit(b, 4), assist=bit(b, 1))
        f.flush = r.u(3, bit(a, 1))
        f.discard = r.table(bit(a, 2), 3, 1)
        f.report_at = r.u(3, bit(b, 3))
        f.burst = r.u(3, bit(b, 6))
        if bit(b, 5):
            f.pause = r.u(2) / 1e4
        return f
    if kind == 1:
        f = DeliveryStatus(r.u(4), r.u(4, bit(b, 3)), final=bit(a, 1))
        f.lost = r.table(bit(a, 0), 3, 3)
        f.delivered, f.sent, f.cause = r.u(3, bit(a, 2)), r.u(3, bit(a, 3)), r.u(1, bit(b, 0))
        f.delivered_again, f.sent_again = r.u(3, bit(b, 1)), r.u(3, bit(b, 2))
        f.beyond = r.table(bit(b, 4), 3, 3)
        f.polled = r.u(3, bit(b, 5))
        if bit(b, 6):
            f.held = r.u(4) / 1e3
        return f
    if kind == 2:
        f = Assistance(duplicate=bit(b, 0) if bit(a, 3) else None, discard=bit(b, 3) if bit(b, 4) else None)
        for _ in range(r.u(1) if bit(a, 2) else 0):
            what, size = r.u(1), r.u(1)
            f.quality.append((what, r.take(size)))
        ms = [r.u(4, bit(a, 1)), r.u(4, bit(a, 0))]
        share = [r.u(2, bit(b, 2)), r.u(2, bit(b, 1))]
        rate = [r.u(4, bit(b, 6)), r.u(4, bit(b, 5))]
        f.ul_delay, f.dl_delay = (None if x is None else x / 1e3 for x in ms)
        f.ul_congestion, f.dl_congestion = (None if x is None else x / 1e4 for x in share)
        f.ul_rate, f.dl_rate = (None if x is None else 1e3 * x for x in rate)
        return f
    raise ValueError(f"there is no NR-U frame of type {kind}")


# ----------------------------------------------------------------------- tunnel
def gtp_packet(tunnel: int, data: bytes = b"", frame=None) -> bytes:
    """A GTP-U packet (G-PDU) with ``data`` for the endpoint ``tunnel``
    (TEID), with a frame of the NR user plane protocol in its header if one
    is given (TS 29.281 Clauses 5.1 and 5.2.2.6)."""
    if frame is None:
        return struct.pack(">BBHI", 0x30, _G_PDU, len(data), tunnel) + data
    body = encode_nru(frame)
    ext = bytes([(len(body) + 2) // 4]) + body + b"\0"
    return struct.pack(">BBHIHBB", 0x34, _G_PDU, 4 + len(ext) + len(data), tunnel, 0, 0, _NR_RAN_CONTAINER) + ext + data


def read_gtp(packet: bytes) -> tuple:
    """(TEID, data, frame or None) of a GTP-U packet."""
    first, kind, size, tunnel = struct.unpack_from(">BBHI", packet)
    if first >> 4 != 3 or kind != _G_PDU:
        raise ValueError("not a G-PDU")
    pos, frame = 8, None
    if first & 7:
        pos, following = 12, packet[11] if first & 4 else 0
        while following:
            n = 4 * packet[pos]
            if not n or pos + n > len(packet):
                raise ValueError("a header extension is cut off")
            if following == _NR_RAN_CONTAINER:
                frame = decode_nru(packet[pos + 1:pos + n - 1])
            following = packet[pos + n - 1]
            pos += n
    return tunnel, packet[pos:8 + size], frame
