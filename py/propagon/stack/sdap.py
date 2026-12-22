"""Service data adaptation protocol (TS 37.324 V19.0.0): QoS flow to data
radio bearer mapping, the one-byte SDAP headers, reflective mapping and end
markers."""
from __future__ import annotations

__all__ = ["SdapEntity", "sdap_dl_header", "sdap_ul_header", "end_marker"]


def _qfi(qfi: int) -> int:
    if not 0 <= qfi < 64:
        raise ValueError("the QoS flow identifier has 6 bits")
    return qfi


def sdap_dl_header(qfi: int, rdi: bool = False, rqi: bool = False) -> bytes:
    """Downlink header RDI | RQI | QFI (Figure 6.2.2.2-1)."""
    return bytes([rdi << 7 | rqi << 6 | _qfi(qfi)])


def sdap_ul_header(qfi: int) -> bytes:
    """Uplink header D/C = 1 | R | QFI (Figure 6.2.2.3-1)."""
    return bytes([0x80 | _qfi(qfi)])


def end_marker(qfi: int) -> bytes:
    """End-marker control PDU D/C = 0 | R | QFI (Figure 6.2.3-1)."""
    return bytes([_qfi(qfi)])


class SdapEntity:
    """SDAP entity of one PDU session at one end.

    ``mapping``: QFI -> bearer; ``default``: bearer of flows without a rule;
    ``headers``: bearers with an SDAP header (a set, or True for all);
    ``uplink``: this end is the UE. :meth:`pack` returns (bearer, PDU) and
    :meth:`unpack` (QFI, SDU). End markers wait in ``markers`` as (bearer,
    PDU); NAS indications (RQI) in ``rqi``."""

    def __init__(self, mapping=None, default=None, headers=True, uplink: bool = False):
        self.mapping = dict(mapping or {})
        self.default, self.headers, self.uplink = default, headers, uplink
        self.markers: list = []
        self.rqi: list = []

    def has_header(self, bearer) -> bool:
        return self.headers is True or (bool(self.headers) and bearer in self.headers)

    def bearer(self, qfi: int):
        """The bearer that carries a flow."""
        b = self.mapping.get(qfi, self.default)
        if b is None:
            raise ValueError(f"QoS flow {qfi} has no mapping rule and there is no default bearer")
        return b

    def pack(self, qfi: int, sdu: bytes, rdi: bool = False, rqi: bool = False) -> tuple:
        """(bearer, SDAP PDU) of an SDU; ``rdi`` / ``rqi`` ask for reflective
        mapping (downlink only)."""
        b = self.bearer(qfi)
        if not self.has_header(b):
            return b, sdu
        return b, (sdap_ul_header(qfi) if self.uplink else sdap_dl_header(qfi, rdi, rqi)) + sdu

    def unpack(self, bearer, pdu: bytes) -> tuple:
        """(QFI, SDU) of a received PDU; the QFI is None without a header,
        the SDU None for an end marker."""
        if not self.has_header(bearer):
            return None, pdu
        qfi = pdu[0] & 0x3F
        if not self.uplink:                                           # network side: uplink PDU
            return qfi, (pdu[1:] if pdu[0] & 0x80 else None)
        if pdu[0] & 0x80:                                             # RDI
            self.remap(qfi, bearer)
        if pdu[0] & 0x40:
            self.rqi.append(qfi)
        return qfi, pdu[1:]

    def remap(self, qfi: int, bearer):
        """Store an uplink mapping rule (Clauses 5.3.1 and 5.3.2); an end
        marker goes out on the bearer the flow leaves."""
        old = self.mapping.get(qfi, self.default)
        if self.uplink and old is not None and self.has_header(old) and (qfi not in self.mapping or old != bearer):
            self.markers.append((old, end_marker(qfi)))
        self.mapping[qfi] = bearer
