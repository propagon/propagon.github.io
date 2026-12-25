"""A1 policies: what an operator wants from a controller, written down as
JSON (ETSI TS 103 988 V9.0.0, the A1 type definitions of the O-RAN ALLIANCE).

A policy has a type, for example ``ORAN_SliceSLATarget_3.0.0``, and a body
with a scope ("for this slice") and statements ("at least 20 Mbit/s"). The
body is checked against the JSON schema that the standard defines for the
type. Functions write the four types that the xApps of Propagon follow::

    p = slice_policy(Slice(1), guaranteed_dl=20e6)
    p.body        # {'scope': {'sliceId': {'sst': 1, ...}}, 'sliceSlaObjectives': {'guaDlThptPerSlice': 20000.0}}

A :class:`propagon.oran.Ric` hands policies to its xApps; how that went is in
the ``status`` of the policy.
"""
from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

from ..stack.slices import Slice

__all__ = ["Policy", "energy_policy", "load_policy", "policy_problems", "policy_types", "slice_policy",
           "steering_policy"]

_COMMON = "common_1.0.0"


@lru_cache(maxsize=1)
def _document() -> dict:
    return json.loads((resources.files("propagon.oran") / "data" / "a1_policies.json").read_text(encoding="utf-8"))


def policy_types() -> dict:
    """Identifier of an A1 policy type -> its JSON schema as a compound
    document (ETSI TS 103 988 Clause 7.2), which other validators understand,
    too."""
    d = _document()
    root = d["common"]["$id"]
    return {k: {**v, "$defs": {**v.get("$defs", {}), root: d["common"]}} for k, v in d["types"].items()}


_IS = {"object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
       "string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
       "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
       "integer": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v == int(v)}


def _problems(v, schema: dict, base: dict, at: str) -> list[str]:
    """What is wrong with ``v`` under a JSON schema (the keywords of draft
    2020-12 that occur in the A1 documents)."""
    if "$ref" in schema:
        where, name = schema["$ref"].split("#/$defs/")
        base = _document()["common"] if where == _COMMON else base
        return _problems(v, base["$defs"][name], base, at)
    out, kind = [], schema.get("type")
    if kind and not _IS[kind](v):
        return [f"{at} is not of type {kind}"]
    if "enum" in schema and v not in schema["enum"]:
        out.append(f"{at} is not one of {', '.join(map(str, schema['enum']))}")
    if isinstance(v, str) and not re.search(schema.get("pattern", ""), v):
        out.append(f"{at} does not look like {schema['pattern']}")
    if _IS["number"](v):
        if v < schema.get("minimum", v):
            out.append(f"{at} is below {schema['minimum']}")
        if v > schema.get("maximum", v):
            out.append(f"{at} is above {schema['maximum']}")
    if isinstance(v, list):
        if len(v) < schema.get("minItems", 0):
            out.append(f"{at} has fewer than {schema['minItems']} elements")
        for i, x in enumerate(v):
            out += _problems(x, schema.get("items", {}), base, f"{at}[{i}]")
    if isinstance(v, dict):
        known = schema.get("properties", {})
        out += [f"{at}.{k} is missing" for k in schema.get("required", ()) if k not in v]
        if len(v) < schema.get("minProperties", 0):
            out.append(f"{at} is empty")
        for k, x in v.items():
            if k in known:
                out += _problems(x, known[k], base, f"{at}.{k}")
            elif schema.get("additionalProperties") is False:
                out.append(f"{at}.{k} does not belong there")
    for word in ("anyOf", "oneOf"):
        if word in schema:
            tries = [_problems(v, s, base, at) for s in schema[word]]
            good = sum(not t for t in tries)
            if not good:
                out += min(tries, key=len)
            elif good > 1 and word == "oneOf":
                out.append(f"{at} fits more than one alternative")
    return out


def policy_problems(type: str, body: dict) -> list[str]:
    """What is wrong with the body of a policy; an empty list: nothing."""
    schemas = _document()["types"]
    if type not in schemas:
        return [f"no such policy type: {type!r}; there are {', '.join(schemas)}"]
    return _problems(body, schemas[type], schemas[type], "policy")


_numbers = itertools.count(1)


@dataclass
class Policy:
    """An A1 policy. ``type``: policy type identifier; ``body``: the policy
    object; ``id``: chosen by who creates it, by default a number. ``status``:
    the policy status object of the standard (``enforceStatus``,
    ``enforceReason``); ``history``: (time in s, status) for every change."""
    type: str
    body: dict
    id: str = ""
    status: dict = field(default_factory=lambda: {"enforceStatus": "NOT_ENFORCED", "enforceReason": "OTHER_REASON"},
                         compare=False)
    history: list = field(default_factory=list, compare=False, repr=False)

    def __post_init__(self):
        self.id = self.id or str(next(_numbers))
        wrong = policy_problems(self.type, self.body)
        if wrong:
            raise ValueError("; ".join(wrong))

    @classmethod
    def from_json(cls, type: str, text: str, id: str = "") -> "Policy":
        """A policy whose body is JSON text."""
        return cls(type, json.loads(text), id)

    def to_json(self, indent: int | None = None) -> str:
        """The body as JSON text."""
        return json.dumps(self.body, indent=indent)

    def set_status(self, time: float, enforced: bool, reason: str = "OTHER_REASON"):
        """What the controller reports: the policy is enforced, or not
        (``reason``: ``"SCOPE_NOT_APPLICABLE"``,
        ``"STATEMENT_NOT_APPLICABLE"`` or ``"OTHER_REASON"``)."""
        new = {"enforceStatus": "ENFORCED"} if enforced else {"enforceStatus": "NOT_ENFORCED", "enforceReason": reason}
        wrong = _problems(new, _document()["status"], {}, "status")
        if wrong:
            raise ValueError("; ".join(wrong))
        if new != self.status or not self.history:
            self.status = new
            self.history.append((time, new))

    @property
    def enforced(self) -> bool:
        """The controller follows it."""
        return self.status["enforceStatus"] == "ENFORCED"

    # -- the scope, read ------------------------------------------------------------------
    @property
    def slice(self) -> Slice | None:
        """The slice in its scope."""
        s = self.body["scope"].get("sliceId")
        return None if s is None else Slice(s["sst"], int(s["sd"], 16) if "sd" in s else -1)

    @property
    def phone(self) -> int | None:
        """The number of the phone in its scope."""
        u = self.body["scope"].get("ueId")
        return None if u is None else u["guAmfUeNgapId"]["amfUeNgapId"] if "guAmfUeNgapId" in u else None

    @property
    def cells(self) -> list | None:
        """Identities of the cells in its scope."""
        s = self.body["scope"]
        return read_cells(s["cellIdList"] if "cellIdList" in s else [s["cellId"]]
                          ) if "cellIdList" in s or "cellId" in s else None


# ------------------------------------------------------------------------------ identities
def _plmn(plmn: str) -> dict:
    return {"mcc": plmn[:3], "mnc": plmn[3:]}


def _cell(cell, plmn: str) -> dict:
    """``cell``: an :class:`propagon.stack.NrCell` or its identity."""
    identity = getattr(cell, "identity", cell)
    return {"plmnId": _plmn(getattr(cell, "plmn", plmn)), "cId": {"ncI": int(identity)}}


def read_cells(cells: list) -> list:
    """The 36-bit identities in a ``cellIdList``."""
    return [c["cId"].get("ncI") for c in cells]


def _slice(s: Slice | int, plmn: str) -> dict:
    s = Slice(s) if isinstance(s, int) else s
    return {"sst": s.sst, **({"sd": f"{s.sd:06X}"} if s.sd >= 0 else {}), "plmnId": _plmn(plmn)}


def _phone(number: int, plmn: str) -> dict:
    return {"guAmfUeNgapId": {"guAmI": {"plmnId": _plmn(plmn), "amfRegionId": "01", "amfSetId": "001",
                                        "amfPointer": "01"}, "amfUeNgapId": int(number)}}


# ------------------------------------------------------------------------------ policies, written
def slice_policy(slice: Slice | int, guaranteed_dl: float | None = None, guaranteed_ul: float | None = None,
                 max_dl: float | None = None, max_ul: float | None = None, max_dl_delay: float | None = None,
                 priority: int | None = None, cells=None, plmn: str = "00101", id: str = "", **more) -> Policy:
    """Targets for a network slice (``ORAN_SliceSLATarget_3.0.0``):
    throughput of the whole slice (bit/s), downlink delay of a packet (s),
    ``priority`` (1: highest). ``cells``: only there
    (:class:`propagon.stack.NrCell` or 36-bit identities). ``more``: further
    attributes of ``sliceSlaObjectives`` in the units of the standard."""
    v = {"guaDlThptPerSlice": guaranteed_dl and guaranteed_dl / 1e3,
         "guaUlThptPerSlice": guaranteed_ul and guaranteed_ul / 1e3, "maxDlThptPerSlice": max_dl and max_dl / 1e3,
         "maxUlThptPerSlice": max_ul and max_ul / 1e3, "maxDlPacketDelayPerUe": max_dl_delay and max_dl_delay * 1e3,
         "dlSlicePriority": priority, **more}
    body = {"scope": {"sliceId": _slice(slice, plmn)},
            "sliceSlaObjectives": {k: x for k, x in v.items() if x is not None}}
    if cells is not None:
        body["sliceSlaResources"] = {"cellIdList": [_cell(c, plmn) for c in cells]}
    return Policy("ORAN_SliceSLATarget_3.0.0", body, id)


def steering_policy(phone: int | None = None, slice: Slice | int | None = None, shall=(), prefer=(), avoid=(),
                    forbid=(), plmn: str = "00101", id: str = "") -> Policy:
    """Which cells a phone, or the phones that use a slice, shall use
    (``ORAN_TrafficSteeringPreference_4.0.1``). The cells
    (:class:`propagon.stack.NrCell` or 36-bit identities) in ``prefer`` and
    ``avoid`` come in descending order of importance."""
    scope = {**({} if phone is None else {"ueId": _phone(phone, plmn)}),
             **({} if slice is None else {"sliceId": _slice(slice, plmn)})}
    return Policy("ORAN_TrafficSteeringPreference_4.0.1", {"scope": scope, "tspResources": [
        {"cellIdList": [_cell(c, plmn) for c in cells], "preference": word, "primary": True}
        for word, cells in (("SHALL", shall), ("PREFER", prefer), ("AVOID", avoid), ("FORBID", forbid)) if cells]}, id)


def load_policy(cell, target: float, to, uplink: bool = False, plmn: str = "00101", id: str = "") -> Policy:
    """Keep the mean use of resource blocks for data in a cell at ``target``
    (0 to 1) by moving load to the cells ``to``
    (``ORAN_LoadBalancing_1.0.2``)."""
    return Policy("ORAN_LoadBalancing_1.0.2", {
        "scope": {"cellId": _cell(cell, plmn)},
        "lbObjectives": {"targetPrbUsg": 100 * target, "prbUsgType": 2 if uplink else 1},
        "lbResources": {"cellIdList": [_cell(c, plmn) for c in to]}}, id)


def energy_policy(cells, saving: float | None = None, never_off=(), rather_on=(), max_dl: float | None = None,
                  max_ul: float | None = None, plmn: str = "00101", id: str = "") -> Policy:
    """Save energy in ``cells`` (``ORAN_EnergySaving_2.0.0``): ``saving``
    (0 to 1) of what they use now; ``never_off`` cells stay on, ``rather_on``
    cells are the last to go, most important first; a cell may save only
    while its use of resource blocks is at most ``max_dl`` and ``max_ul``
    (0 to 1)."""
    use = {**({} if max_dl is None else {"prbTotalDl": round(100 * max_dl)}),
           **({} if max_ul is None else {"prbTotalUl": round(100 * max_ul)})}
    rows = [{"operationalCells": [_cell(c, plmn) for c in group], "operationalPreference": word, **use}
            for word, group in (("FORBID", never_off), ("AVOID", rather_on)) if group]
    if use and not rows:
        rows = [{"operationalCells": [], "operationalPreference": "AVOID", **use}]
    return Policy("ORAN_EnergySaving_2.0.0", {
        "scope": {"cellIdList": [_cell(c, plmn) for c in cells]},
        **({} if saving is None else {"esObjectives": {"esPercentage": round(100 * saving)}}),
        **({"esResources": rows} if rows else {})}, id)
