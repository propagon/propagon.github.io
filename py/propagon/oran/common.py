"""What all E2 service models share: cells, phones, network slices and times
as the elements of ETSI TS 104 040 Clause 6.2, and the way to say no.
"""
from __future__ import annotations

from functools import wraps

from ..stack.rrc import NrCell
from ..stack.slices import Slice

__all__ = ["Refused", "cell_id", "phone_id", "read_cell_id", "read_phone_id", "read_slice", "read_time", "slice_id",
           "time_stamp"]

_EPOCH = 2208988800                                                   # 1970 in seconds since 1900 (RFC 5905)


class Refused(Exception):
    """One end of the E2 interface refuses a request. ``cause``: the
    ``Cause`` of E2AP (ETSI TS 104 039 Clause 9.2.1), a dict with one entry
    such as ``{"ricRequest": "action-not-supported"}``."""

    def __init__(self, value: str, group: str = "ricRequest"):
        super().__init__(value)
        self.cause = {group: value}


class Unreadable(ValueError):
    """What the other end of the E2 interface has sent makes no sense."""


def reader(f):
    """For a function that reads what the other end has sent: whatever goes
    wrong in it is :class:`Unreadable`."""
    @wraps(f)
    def read(*args, **named):
        try:
            return f(*args, **named)
        except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError, Refused) as e:
            raise Unreadable(f"{f.__name__}: {e!r}") from e
    return read


def plmn_octets(plmn: str) -> bytes:
    """Country and network code as in TS 38.413 Clause 9.3.3.5: two digits in
    every octet, the first one in the lower half, F for a missing third digit
    of the network."""
    mcc, mnc = plmn[:3], plmn[3:]
    order = mcc[:2] + mcc[2] + (mnc[2] if len(mnc) > 2 else "f") + mnc[:2]
    return bytes(int(order[i + 1] + order[i], 16) for i in (0, 2, 4))


class _Identity:
    """As much of a cell as its global identity needs."""
    plmn = "00101"

    def __init__(self, identity: int):
        self.identity = identity


def cell_id(cell: NrCell) -> dict:
    """The global identity of a cell (CGI)."""
    return {"nR-CGI": {"pLMNIdentity": plmn_octets(cell.plmn), "nRCellIdentity": f"{cell.identity:036b}"}}


def read_cell_id(v: dict) -> int:
    """The 36-bit identity in a CGI."""
    if "nR-CGI" not in v:
        raise Refused("control-message-invalid")
    return int(v["nR-CGI"]["nRCellIdentity"], 2)


def phone_id(user: int, plmn: str = "00101") -> dict:
    """The identity of a phone (UEID): the one that the core network uses for
    it on the interface to the base station, here the number of the user, with
    the identity of the core network's AMF."""
    return {"gNB-UEID": {"amf-UE-NGAP-ID": user, "guami": {
        "pLMNIdentity": plmn_octets(plmn), "aMFRegionID": f"{1:08b}", "aMFSetID": f"{1:010b}",
        "aMFPointer": f"{1:06b}"}}}


def read_phone_id(v: dict) -> int:
    """The number of the user in a UEID."""
    if "gNB-UEID" not in v:
        raise Refused("control-message-invalid")
    return v["gNB-UEID"]["amf-UE-NGAP-ID"]


def slice_id(s: Slice | int) -> dict:
    """An S-NSSAI. A whole number stands for all slices of a service type
    (SST); a :class:`Slice` without a differentiator gets the value FFFFFF,
    which says so (TS 23.003 Clause 28.4.2)."""
    if isinstance(s, int):
        return {"sST": bytes([s])}
    return {"sST": bytes([s.sst]), "sD": (0xFFFFFF if s.sd < 0 else s.sd).to_bytes(3, "big")}


def read_slice(v: dict) -> Slice | int:
    """A slice, or the number of a service type."""
    sst = v["sST"][0]
    if "sD" not in v:
        return sst
    sd = int.from_bytes(v["sD"], "big")
    return Slice(sst, -1 if sd == 0xFFFFFF else sd)


def time_stamp(t: float) -> bytes:
    """A time as eight octets: seconds since 1900 and the fraction of a
    second (RFC 5905 Clause 6), rounded to milliseconds. The simulation
    begins on 1 January 1970, as in the capture files."""
    ms = round(1e3 * t)
    return (_EPOCH + ms // 1000).to_bytes(4, "big") + round(ms % 1000 * 2 ** 32 / 1000).to_bytes(4, "big")


def read_time(data: bytes) -> float:
    """The time in s since the start of the simulation."""
    return int.from_bytes(data[:4], "big") - _EPOCH + round(int.from_bytes(data[4:], "big") / 2 ** 32, 6)
