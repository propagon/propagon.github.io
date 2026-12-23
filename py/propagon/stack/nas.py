"""Messages between a phone and the core network, the non-access stratum
(TS 24.501 V19.9.0). RRC messages carry them.

They are integrity protected with the key ``k_amf`` that both ends share, but
not ciphered, so that network tools can read them. Without the key they are
plain."""
from __future__ import annotations

from .ip import ip_address
from .security import algorithm_key, nia2
from .tables import edge_tables, l3_tables

__all__ = ["change_answer", "change_command", "read_service_request", "read_session_message", "service_request"]

_MOBILITY, _SESSION = "5GS mobility management messages", "5GS session management messages"
_RANGE = "EAS rediscovery indication with impacted EAS IPv4 address range"
_ALL = "EAS rediscovery indication without indicated impact"


def _protocol(name: str) -> int:
    return l3_tables()["nas"]["protocol"][name]


def _mac(k_amf: bytes, count: int, downlink: bool, text: bytes) -> bytes:
    return nia2(algorithm_key(k_amf, "NAS-int"), count, 1, int(downlink), text)                    # 1: 3GPP access


def _protect(plain: bytes, k_amf: bytes | None, count: int, downlink: bool = False) -> bytes:
    """A message with integrity protection (Clause 9.1.1)."""
    if k_amf is None:
        return plain
    text = bytes([count & 255]) + plain
    kind = l3_tables()["nas"]["header"]["Integrity protected"]
    return bytes([_protocol(_MOBILITY), kind]) + _mac(k_amf, count, downlink, text) + text


def _open(data: bytes, k_amf: bytes | None, last: int, downlink: bool = False) -> tuple[bytes, int | None]:
    """The plain message and its number."""
    if data[0] != _protocol(_MOBILITY) or not data[1] & 15:
        return data, None
    mac, text = data[2:6], data[6:]
    count = last + 1 + (text[0] - last - 1) % 256
    if k_amf is not None and _mac(k_amf, count, downlink, text) != mac:
        raise ValueError("the integrity check of the NAS message failed")
    return text[1:], count


# ------------------------------------------------------------- service request
def service_request(tmsi: int, service: str = "data", ksi: int = 0, k_amf: bytes | None = None,
                    count: int = 0) -> bytes:
    """SERVICE REQUEST of the non-access stratum (TS 24.501 V19.9.0 Clause
    8.2.16). ``tmsi``: the 48-bit 5G-S-TMSI; ``service``: ``"data"``,
    ``"signalling"``, ``"mobile terminated services"`` ...; ``ksi``: key set
    identifier. With the key ``k_amf`` the message is integrity protected
    (Clause 9.1.1), and ``count`` is its number (NAS COUNT)."""
    n = l3_tables()["nas"]
    head = bytes([_protocol(_MOBILITY), 0, n["message"]["Service request"], n["service"][service] << 4 | ksi])
    identity = bytes([0xF0 | n["identity"]["5G-S-TMSI"]]) + tmsi.to_bytes(6, "big")
    return _protect(head + len(identity).to_bytes(2, "big") + identity, k_amf, count)


def read_service_request(data: bytes, k_amf: bytes | None = None, last: int = -1) -> dict:
    """``tmsi``, ``service``, ``ksi`` and ``count`` (None without protection)
    of a SERVICE REQUEST. The key ``k_amf`` checks a protected message; its
    COUNT is the first one after ``last`` that ends with the sequence number
    in the message."""
    n = l3_tables()["nas"]
    data, count = _open(data, k_amf, last)
    if data[0] != _protocol(_MOBILITY) or data[2] != n["message"]["Service request"]:
        raise ValueError("not a service request")
    service = {v: k for k, v in n["service"].items()}
    return dict(tmsi=int.from_bytes(data[7:13], "big"), service=service[data[3] >> 4], ksi=data[3] & 7, count=count)


# ------------------------------------------------------- changes of a PDU session
def _transport(name: str, message: bytes, session: int) -> bytes:
    """A session management message inside ``"DL NAS transport"`` or ``"UL
    NAS transport"`` (Clauses 8.2.10 and 8.2.11)."""
    e = edge_tables()["nas"]
    return (bytes([_protocol(_MOBILITY), 0, l3_tables()["nas"]["message"][name], e["payload"]["N1 SM information"]])
            + len(message).to_bytes(2, "big") + message + bytes([e["element"]["PDU session ID"], session]))


def _session(name: str, session: int) -> bytes:
    """The first bytes of a session management message; the network has
    started the procedure (its transaction identity is 0)."""
    return bytes([_protocol(_SESSION), session, 0, edge_tables()["nas"]["message"][name]])


def change_command(addresses=(), session: int = 1, k_amf: bytes | None = None, count: int = 0) -> bytes:
    """PDU SESSION MODIFICATION COMMAND (Clause 8.3.9) that tells the phone to
    look for its edge servers again (EAS rediscovery indication, TS 23.548
    Clause 6.2.3.3): those with one of the ``addresses`` (IPv4), without
    addresses all of them. ``session``: identity of the PDU session;
    ``k_amf`` and ``count`` as for :func:`service_request`."""
    codes = edge_tables()["containers"]["down"]
    units = b"".join(codes[_RANGE].to_bytes(2, "big") + bytes([8]) + 2 * ip_address(a).to_bytes(4, "big")
                     for a in addresses) or codes[_ALL].to_bytes(2, "big") + b"\0"
    options = b"\x80" + units                                         # TS 24.008 Clause 10.5.6.3: IP
    element = edge_tables()["nas"]["element"]["Extended protocol configuration options"]
    message = (_session("PDU session modification command", session) + bytes([element])
               + len(options).to_bytes(2, "big") + options)
    return _protect(_transport("DL NAS transport", message, session), k_amf, count, True)


def change_answer(session: int = 1, k_amf: bytes | None = None, count: int = 0) -> bytes:
    """PDU SESSION MODIFICATION COMPLETE (Clause 8.3.10), the answer of the
    phone."""
    return _protect(_transport("UL NAS transport", _session("PDU session modification complete", session), session),
                    k_amf, count)


def read_session_message(data: bytes, k_amf: bytes | None = None, last: int = -1) -> dict:
    """``name``, ``session`` and ``count`` of a message made by
    :func:`change_command` or :func:`change_answer`, and the ``servers`` to
    look for again: a list of (lowest, highest) address, None for all of
    them. ``k_amf`` and ``last`` as for :func:`read_service_request`."""
    kinds = {v: k for k, v in l3_tables()["nas"]["message"].items()}
    # the direction is part of the check, and only the plain text tells it
    down = kinds.get(data[2] if not data[1] & 15 else data[9]) == "DL NAS transport"
    data, count = _open(data, k_amf, last, down)
    e = edge_tables()
    if kinds.get(data[2]) not in ("DL NAS transport", "UL NAS transport") or data[3] != e["nas"]["payload"][
            "N1 SM information"]:
        raise ValueError("not a session management message")
    m = data[6:6 + int.from_bytes(data[4:6], "big")]
    out = dict(name={v: k for k, v in e["nas"]["message"].items()}[m[3]], session=m[1], count=count, servers=[])
    codes, i = e["containers"]["down"], 4
    while i < len(m) and m[i] == e["nas"]["element"]["Extended protocol configuration options"]:
        n = int.from_bytes(m[i + 1:i + 3], "big")
        options, i = m[i + 4:i + 3 + n], i + 3 + n
        while options:
            code, k = int.from_bytes(options[:2], "big"), options[2]
            if code == codes[_ALL]:
                out["servers"] = None
            elif code == codes[_RANGE] and out["servers"] is not None:
                out["servers"].append((int.from_bytes(options[3:7], "big"), int.from_bytes(options[7:11], "big")))
            options = options[3 + k:]
    return out
