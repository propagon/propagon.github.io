"""Captures of the simulated packets for Wireshark: MAC PDUs, RRC messages
and the IP packets of the apps.

Wireshark decodes NR MAC (and the RLC, PDCP and SDAP inside) from UDP
packets that start with the text ``mac-nr``. :func:`write_pcap` writes this
framing (documented in Wireshark's ``packet-mac-nr.h``), and
:func:`wireshark_options` gives the settings that tell Wireshark which
bearers run on which logical channels, and the keys of ciphered messages.
:func:`write_rrc_pcap` writes the RRC messages alone, in the clear, and
:func:`write_ip_pcap` what a capture on the phone or at the servers shows.
"""
from __future__ import annotations

import struct
from pathlib import Path

__all__ = ["write_ip_pcap", "write_pcap", "write_rrc_pcap", "wireshark_options"]

_PORT = 9999
_TAG_PAYLOAD, _TAG_RNTI, _TAG_UEID, _TAG_SUBFRAME, _TAG_HARQ = 1, 2, 3, 4, 6


def _frame(entry, slot_s: float, tdd: bool) -> bytes:
    t, d, u, harq, n, pdu = entry[:6]
    kind, rnti, ue = entry[6:] if len(entry) > 6 else (3, 0x4601 + u, u + 1)
    ms = int(n * slot_s * 1e3 + 1e-6)
    info = b"mac-nr" + bytes([2 if tdd else 1, int(d == "DL"), kind])                     # radio, direction, RNTI type
    if rnti:
        info += bytes([_TAG_RNTI]) + struct.pack(">H", rnti)
    if ue:
        info += bytes([_TAG_UEID]) + struct.pack(">H", ue)
    info += bytes([_TAG_SUBFRAME]) + struct.pack(">H", (ms // 10 % 1024) << 4 | ms % 10)
    info += bytes([_TAG_HARQ, harq, _TAG_PAYLOAD])
    size = len(info) + len(pdu)
    if size > 65507:
        raise ValueError("a transport block of more than 64 kB does not fit in a UDP packet")
    udp = struct.pack(">HHHH", _PORT, _PORT, 8 + size, 0)
    ip = struct.pack(">BBHHHBBH4s4s", 0x45, 0, 28 + size, 0, 0, 64, 17, 0, b"\x7f\0\0\1", b"\x7f\0\0\1")
    s = sum(struct.unpack(">10H", ip))
    s = (s & 0xFFFF) + (s >> 16)
    ip = ip[:10] + (~s & 0xFFFF).to_bytes(2, "big") + ip[12:]
    return ip + udp + info + pdu


def _write(path, rows, link: int) -> int:
    """A pcap file of (time in s, packet) with the link type ``link``."""
    out, count = [struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, link)], 0
    for t, f in rows:
        us = int(round(t * 1e6))
        out += [struct.pack("<IIII", us // 1_000_000, us % 1_000_000, len(f), len(f)), f]
        count += 1
    Path(path).write_bytes(b"".join(out))
    return count


def write_pcap(path, driver, tdd: bool = True) -> int:
    """Write the MAC PDUs that ``driver`` (a :class:`StackDriver` run with
    ``record``) kept to a pcap file; transport blocks above 64 kB are left
    out. Returns the number of packets."""
    return _write(path, ((e[0], _frame(e, driver.clock.slot_s, tdd)) for e in driver.log if len(e[5]) <= 65400),
                  101)                                                # LINKTYPE_RAW: IP packets


def write_ip_pcap(path, driver, place: str = "phone", user: int | None = None) -> int:
    """Write the IP packets of the apps to a pcap file, as a capture at
    ``place`` shows them: on the ``"phone"`` or at the ``"server"``, which on
    a direct link is the other device. Run the simulation with
    ``stack=dict(capture=True)`` or with a list of users
    (``Sidelink(capture=True)``); ``user``: only this one. DNS, TCP, the TLS
    handshake and RTP can be read in Wireshark; keys and data are zeros.
    Returns the number of packets."""
    if place not in ("phone", "server"):
        raise ValueError("place is 'phone' or 'server'")
    if driver.gateway is None:
        raise ValueError("no apps ran in this simulation")
    phone = None if user is None else bytes([10, 45, *divmod(user, 256)])
    return _write(path, ((t, p) for t, at, p in driver.gateway.log
                         if at == place and phone in (None, p[12:16], p[16:20])), 101)


def _address(user: int) -> bytes:
    return bytes([10, 0, *divmod(user + 1, 256)])


def _exported(name: str, source: bytes, to: bytes, data: bytes) -> bytes:
    """An RRC message as an exported PDU for the dissector ``name``."""
    f = b""
    for tag, value in ((12, b"nr-rrc." + name.encode()), (20, source), (21, to)):                 # 12: the dissector
        value += b"\0" * (-len(value) % 4)
        f += struct.pack(">HH", tag, len(value)) + value
    return f + bytes(4) + data


def write_rrc_pcap(path, driver) -> int:
    """Write the RRC messages of a run with connection control to a pcap
    file, in the clear, one packet per message in the format of exported PDUs
    (LINKTYPE_WIRESHARK_UPPER_PDU). Wireshark opens it without settings or
    keys. Phone ``u`` has the address 10.0.0.(u + 1), the network 10.1.0.1;
    pages and the broadcast of every cell (once, at the start) go to
    255.255.255.255. For a run with direct links (:class:`SidelinkRun`) it
    writes the messages between the devices. Returns the number of
    messages."""
    if not hasattr(driver, "cells"):
        rows = [(t, _exported("scch", _address(u), _address(sum(x.devices) - u), data))
                for x in driver.links for t, u, _, data in x.signals]
        return _write(path, sorted(rows, key=lambda r: r[0]), 252)
    net, all_ = b"\x0a\1\0\1", b"\xff" * 4
    rows = [(0.0, name, net, all_, data) for c in driver.cells
            for name, data in (("bcch.bch", c.mib), ("bcch.dl.sch", c.sib1))]
    for s in driver.signals():
        phone = _address(s.user)
        if s.channel == "PCCH":
            rows.append((s.sent, "pcch", net, all_, s.data))
        elif s.direction == "DL":
            rows.append((s.sent, f"dl.{s.channel.lower()}", net, phone, s.data))
        else:                                                         # the longer resume request has its own channel
            long = s.channel == "CCCH" and len(s.data) == 8
            rows.append((s.sent, f"ul.{s.channel.lower()}{'1' if long else ''}", phone, net, s.data))
    return _write(path, ((t, _exported(*row)) for t, *row in rows), 252)


def wireshark_options(driver) -> list[str]:
    """Command line options for ``wireshark`` or ``tshark`` (from 4.0) that
    decode a capture: the MAC-NR heuristic, the RLC mode of every logical
    channel and, when all bearers have the same PDCP SN length (Wireshark
    has one setting for all), PDCP. Run the driver with ``sdap=False`` to
    see the IP packets too: Wireshark does not expect SDAP headers.

    With connection control they also hold the keys. Wireshark checks the
    integrity of every message with them (``tshark -2``), but deciphers only
    under numbers whose security handshake it has seen, and a phone gets a
    new number with every new key (resumption, handover, re-establishment).
    With ``ControlConfig(nea=0)`` it reads everything."""
    opt = ["--enable-heuristic", "mac_nr_udp", "-o", "rlc-nr.reassemble_um_frames:TRUE"]
    if hasattr(driver, "ue_keys"):
        opt += ["-o", "pdcp-nr.default_integrity_algorithm:NIA2 (AES)", "-o", "pdcp-nr.decipher_userplane:TRUE"]
        for i, (_, k) in enumerate(driver.ue_keys, 1):
            if k is not None:
                keys = ",".join(f'"{k.key(x).hex()}"' for x in ("RRC-enc", "UP-enc", "RRC-int", "UP-int"))
                opt += ["-o", f'uat:pdcp_nr_ue_keys:"{i}",{keys}']
    for i, b in enumerate(driver.bearers):
        kind = f"{b.mode}, SN Len={b.rlc.sn_bits}"
        opt += ["-o", f'uat:drb_bearerconfig:"LCID {4 + i}","{i + 1}","{kind}","{kind}"']
    bits = sorted({b.pdcp.sn_bits for b in driver.bearers})
    if len(bits) == 1:
        for d in ("ul", "dl"):
            opt += ["-o", f"rlc-nr.call_pdcp_for_{d}_drb:{bits[0]}-bit SN"]
    return opt
