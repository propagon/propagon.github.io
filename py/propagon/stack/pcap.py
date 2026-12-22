"""Captures of the simulated MAC PDUs for Wireshark.

Wireshark decodes NR MAC (and the RLC, PDCP and SDAP inside) from UDP
packets that start with the text ``mac-nr``. :func:`write_pcap` writes this
framing (documented in Wireshark's ``packet-mac-nr.h``), and
:func:`wireshark_options` gives the settings that tell Wireshark which
bearers run on which logical channels.
"""
from __future__ import annotations

import struct
from pathlib import Path

__all__ = ["write_pcap", "wireshark_options"]

_PORT = 9999
_TAG_PAYLOAD, _TAG_RNTI, _TAG_UEID, _TAG_SUBFRAME, _TAG_HARQ = 1, 2, 3, 4, 6


def _frame(entry, slot_s: float, tdd: bool) -> bytes:
    t, d, u, harq, n, pdu = entry
    ms = int(n * slot_s * 1e3 + 1e-6)
    info = b"mac-nr" + bytes([2 if tdd else 1, int(d == "DL"), 3])                        # radio, direction, C-RNTI
    info += bytes([_TAG_RNTI]) + struct.pack(">H", 0x4601 + u) + bytes([_TAG_UEID]) + struct.pack(">H", u + 1)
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


def write_pcap(path, driver, tdd: bool = True) -> int:
    """Write the MAC PDUs that ``driver`` (a :class:`StackDriver` run with
    ``record``) kept to a pcap file; transport blocks above 64 kB are left
    out. Returns the number of packets."""
    out, count = [struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 101)], 0         # LINKTYPE_RAW
    for e in driver.log:
        if len(e[5]) > 65400:
            continue
        f = _frame(e, driver.clock.slot_s, tdd)
        us = int(round(e[0] * 1e6))
        out += [struct.pack("<IIII", us // 1_000_000, us % 1_000_000, len(f), len(f)), f]
        count += 1
    Path(path).write_bytes(b"".join(out))
    return count


def wireshark_options(driver) -> list[str]:
    """Command line options for ``wireshark`` or ``tshark`` (from 4.0) that
    decode a capture: the MAC-NR heuristic, the RLC mode of every logical
    channel and, when all bearers have the same PDCP SN length (Wireshark
    has one setting for all), PDCP. Run the driver with ``sdap=False`` to
    see the IP packets too: Wireshark learns about SDAP headers only from
    RRC messages."""
    opt = ["--enable-heuristic", "mac_nr_udp", "-o", "rlc-nr.reassemble_um_frames:TRUE"]
    for i, b in enumerate(driver.bearers):
        kind = f"{b.mode}, SN Len={b.rlc.sn_bits}"
        opt += ["-o", f'uat:drb_bearerconfig:"LCID {4 + i}","{i + 1}","{kind}","{kind}"']
    bits = sorted({b.pdcp.sn_bits for b in driver.bearers})
    if len(bits) == 1:
        for d in ("ul", "dl"):
            opt += ["-o", f"rlc-nr.call_pdcp_for_{d}_drb:{bits[0]}-bit SN"]
    return opt
