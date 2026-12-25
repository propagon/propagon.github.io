"""The messages of the O-RAN E2 interface as bytes: E2AP v04.00 (ETSI
TS 104 039 V4.0.0), the elements that all E2 service models share (ETSI
TS 104 040 V4.0.0) and the measurement model E2SM-KPM v06.00 (ETSI
TS 104 300 V6.0.0), encoded in the aligned packed encoding rules.

A message is a name and a dict of its elements::

    data = e2ap_encode("RICsubscriptionDeleteRequest",
                       {"RICrequestID": dict(ricRequestorID=1, ricInstanceID=0), "RANfunctionID": 2})
    e2ap_decode(data)          # E2apMessage(name=..., elements={...})

What belongs to a service model travels inside as bytes, made by
:func:`e2sm_encode`. How values are written is described in
:mod:`propagon.stack.asn1`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

from ..stack.asn1 import Asn1

__all__ = ["E2apMessage", "e2ap_asn1", "e2ap_decode", "e2ap_describe", "e2ap_encode", "e2sm_asn1", "e2sm_decode",
           "e2sm_describe", "e2sm_encode"]

_KINDS = {"initiatingMessage": "InitiatingMessage", "successfulOutcome": "SuccessfulOutcome",
          "unsuccessfulOutcome": "UnsuccessfulOutcome"}


def _load(name: str) -> Asn1:
    return Asn1(json.loads((resources.files("propagon.oran") / "data" / name).read_text(encoding="utf-8")))


@lru_cache(maxsize=1)
def e2ap_asn1() -> Asn1:
    """The codec for E2AP v04.00 (loaded once)."""
    return _load("e2ap_asn1.json")


@lru_cache(maxsize=1)
def e2sm_asn1() -> Asn1:
    """The codec for the common elements of the service models and for
    E2SM-KPM v06.00 (loaded once)."""
    return _load("e2sm_asn1.json")


@lru_cache(maxsize=1)
def _procedures() -> dict:
    """Message name -> (kind, procedure)."""
    types = e2ap_asn1().types
    return {row[3]: (kind, row[0]) for kind, name in _KINDS.items() for row in types[name][3]}


@dataclass
class E2apMessage:
    """A message of E2AP.

    Attributes
    ----------
    name: str
        Its name, such as ``"RICindication"``.
    elements: dict
        Name of an element (without ``id-``) -> value.
    """
    name: str
    elements: dict = field(default_factory=dict)

    @property
    def procedure(self) -> str:
        """The elementary procedure that the message belongs to."""
        return _procedures()[self.name][1]

    @property
    def kind(self) -> str:
        """``initiatingMessage``, ``successfulOutcome`` or
        ``unsuccessfulOutcome``."""
        return _procedures()[self.name][0]

    def encode(self) -> bytes:
        """The message as bytes."""
        return e2ap_encode(self.name, self.elements)

    def __getitem__(self, name: str):
        return self.elements[name]

    def get(self, name: str, default=None):
        """An element, or ``default`` when it isn't there."""
        return self.elements.get(name, default)


def e2ap_encode(name: str, elements: dict) -> bytes:
    """A message of E2AP v04.00.

    Parameters
    ----------
    name: str
        Its name in ETSI TS 104 039 Clause 9.3, such as ``"E2setupRequest"``.
    elements: dict
        Its elements; a mandatory one that is missing is an error.
    """
    try:
        kind, procedure = _procedures()[name]
    except KeyError:
        raise ValueError(f"no message {name!r}; there are {', '.join(_procedures())}") from None
    return e2ap_asn1().encode("E2AP-PDU", {kind: {procedure: {"protocolIEs": elements}}})


def e2ap_decode(data: bytes) -> E2apMessage:
    """The message in ``data``; a ValueError when it is not one or lacks a
    mandatory element. Elements that this version does not know are kept as
    ``unknown<id>`` with their criticality and bytes."""
    (kind, body), = e2ap_asn1().decode("E2AP-PDU", data).items()
    if kind not in _KINDS:
        raise ValueError(f"an unknown kind of message: {kind}")
    (procedure, value), = body.items()
    for name, where in _procedures().items():
        if where == (kind, procedure):
            return E2apMessage(name, value["protocolIEs"])
    raise ValueError(f"an unknown procedure: {procedure}")


def e2ap_describe(name: str, depth: int = 1) -> str:
    """The definition of an E2AP message or element as text."""
    return e2ap_asn1().describe(name, depth)


def e2sm_encode(name: str, value) -> bytes:
    """Encode ``value`` as the type ``name`` of the common elements or of
    E2SM-KPM, for example ``"E2SM-KPM-ActionDefinition"``."""
    return e2sm_asn1().encode(name, value)


def e2sm_decode(name: str, data: bytes):
    """The value in ``data``, an encoding of the type ``name``."""
    return e2sm_asn1().decode(name, data)


def e2sm_describe(name: str, depth: int = 1) -> str:
    """The definition of a type of the service models as text."""
    return e2sm_asn1().describe(name, depth)
