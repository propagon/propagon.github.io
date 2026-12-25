"""Propagon's control model for the E2 interface: which phone is where and
what it hears (REPORT), the target cell of a handover (INSERT and POLICY),
handovers, slice shares, cells that sleep and cell offsets (CONTROL), and the
state of cells (QUERY).

The O-RAN ALLIANCE's own models for this (E2SM-RC and E2SM-CCC) are not among
the documents that ETSI publishes, so this one is written for Propagon. Its
messages are defined in ``propagon/oran/data/propagon_control.asn``;
:func:`control_asn1` is the codec.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

from ..stack.asn1 import Asn1
from ..stack.asn1c import compile_asn1
from ..stack.rrc import enum_number, rrc_asn1, rsrp_dbm
from ..stack.slices import RrmPolicyRatio, Slice
from .common import (Refused, _Identity, cell_id, phone_id, read_cell_id, read_phone_id, read_slice, read_time, reader,
                     slice_id, time_stamp)
from .e2node import NodeAction, NodeSubscription, ServiceModel
from .messages import e2sm_asn1

__all__ = ["CellInfo", "ControlModel", "PhoneInfo", "Preference", "control_asn1", "control_order"]


@lru_cache(maxsize=1)
def control_asn1() -> Asn1:
    """The codec of the control model."""
    text = (resources.files("propagon.oran") / "data" / "propagon_control.asn").read_text(encoding="utf-8")
    return Asn1(compile_asn1(text, "Propagon control model, version 1", True, e2sm_asn1()))


@dataclass
class CellInfo:
    """A cell as the controller knows it. ``identity``: 36 bits; ``pci``:
    physical cell identity; ``carrier``: NR-ARFCN; ``prbs``: resource blocks;
    ``on``: it is switched on; ``node``: identity of its base station."""
    identity: int
    pci: int
    carrier: int
    prbs: int
    on: bool = True
    node: int = 0


@dataclass
class PhoneInfo:
    """A connected phone as the controller knows it. ``cell``: identity of
    its cell; ``levels``: identity of a cell -> (RSRP in dBm, age in s), as
    the phone has reported last; ``slices``: those in which it has had data;
    ``time``: of this information (s)."""
    cell: int
    levels: dict = field(default_factory=dict)
    slices: list = field(default_factory=list)
    time: float = 0.0


@dataclass
class Preference:
    """A policy for the target cells of handovers. ``kind``: ``"shall"``
    (only these), ``"prefer"`` (these first, in this order), ``"avoid"``
    (these last) or ``"forbid"`` (never these); ``cells``: their 36-bit
    identities; ``phones`` and ``slice``: only for these phones, or for
    those that have had data in this slice (a :class:`Slice` or a service
    type)."""
    kind: str
    cells: list
    phones: list | None = None
    slice: Slice | int | None = None

    def encode(self) -> bytes:
        """The action definition as bytes."""
        v = {"kind": self.kind, "cells": [_cell(c) for c in self.cells]}
        if self.phones is not None:
            v["phones"] = [phone_id(u) for u in self.phones]
        if self.slice is not None:
            v["slice"] = slice_id(self.slice)
        return control_asn1().encode("Action-Definition", {"preference": v})

    @classmethod
    def read(cls, v: dict) -> "Preference":
        """From a decoded Preference."""
        return cls(v["kind"], [read_cell_id(c) for c in v["cells"]],
                   [read_phone_id(u) for u in v["phones"]] if "phones" in v else None,
                   read_slice(v["slice"]) if "slice" in v else None)

    def sort(self, cells: list) -> list:
        """``cells`` (:class:`propagon.stack.NrCell`, best first) under this
        policy."""
        mine = [c for c in cells if c.identity in self.cells]
        others = [c for c in cells if c.identity not in self.cells]
        if self.kind == "shall":
            return mine
        if self.kind == "prefer":
            return sorted(mine, key=lambda c: self.cells.index(c.identity)) + others
        return others + (mine if self.kind == "avoid" else [])


def _cell(identity: int) -> dict:
    return cell_id(_Identity(identity))


def _share(s: Slice, r: RrmPolicyRatio | None) -> dict:
    ratio = {} if r is None else {"ratio": {k: round(getattr(r, k)) for k in ("minimum", "maximum", "dedicated")}}
    return {"slice": slice_id(s), **ratio}


def _plain(s: Slice | int) -> Slice:
    return Slice(s) if isinstance(s, int) else s


STYLES = {"handover": 1, "shares": 2, "power": 3, "offset": 4, "answer": 5}


def control_order(kind: str, **v) -> tuple[bytes, bytes]:
    """The header and the message of a control request. Cells are given by
    their 36-bit identities.

    * ``"handover"``: ``phone``, ``target``
    * ``"shares"``: ``cell``, ``direction`` (``"DL"`` or ``"UL"``),
      ``shares`` (:class:`propagon.stack.Slice` ->
      :class:`propagon.stack.RrmPolicyRatio` or None)
    * ``"power"``: ``cell``, ``on``
    * ``"offset"``: ``cell``, ``neighbour``, ``offset`` (dB)
    * ``"answer"`` to a question about a handover: ``target``, None: the phone
      stays
    """
    if kind == "handover":
        m = {"phone": phone_id(v["phone"]), "target": _cell(v["target"])}
    elif kind == "shares":
        m = {"cell": _cell(v["cell"]), "direction": {"DL": "downlink", "UL": "uplink"}[v["direction"]],
             "shares": [_share(s, r) for s, r in v["shares"].items()]}
    elif kind == "power":
        m = {"cell": _cell(v["cell"]), "on": bool(v["on"])}
    elif kind == "offset":
        m = {"cell": _cell(v["cell"]), "neighbour": _cell(v["neighbour"]), "offset": int(v["offset"])}
    elif kind == "answer":
        m = {"stay": None} if v["target"] is None else {"target": _cell(v["target"])}
    else:
        raise ValueError(f"no such order: {kind!r}; there are {', '.join(STYLES)}")
    a = control_asn1()
    return a.encode("Control-Header", {"style": STYLES[kind]}), a.encode("Control-Message", {kind: m})


# ------------------------------------------------------------------ what the controller reads
@reader
def read_function(definition: bytes, node: int) -> list[CellInfo]:
    """The cells in a RAN function definition."""
    v = control_asn1().decode("Control-Function", definition)
    return [CellInfo(read_cell_id(c["cell"]), c["pci"], c["carrier"], c["blocks"], c["on"], node) for c in v["cells"]]


@reader
def read_phones(header: bytes, message: bytes) -> dict:
    """A report about the phones of a base station: number -> :class:`PhoneInfo`."""
    a = control_asn1()
    t = read_time(a.decode("Indication-Header", header)["time"])
    return {read_phone_id(p["phone"]): PhoneInfo(
        read_cell_id(p["cell"]), {read_cell_id(x["cell"]): (rsrp_dbm(x["rsrp"]), x["age"] / 1e3) for x in p["levels"]},
        [_plain(read_slice(s)) for s in p["slices"]], t) for p in a.decode("Indication-Message", message)["phones"]}


@reader
def read_question(message: bytes) -> tuple[int, int, list]:
    """The question about a handover: (phone, identity of its cell, [(identity
    of a candidate, RSRP in dBm)], best first)."""
    v = control_asn1().decode("Indication-Message", message)["handover"]
    return read_phone_id(v["phone"]), read_cell_id(v["cell"]), [
        (read_cell_id(x["cell"]), rsrp_dbm(x["rsrp"])) for x in v["candidates"]]


@reader
def read_outcome(outcome: bytes) -> dict:
    """What a base station says when it has carried out an action: ``time``,
    and ``moved`` for a cell that was switched off."""
    return control_asn1().decode("Control-Outcome", outcome)


@reader
def read_states(outcome: bytes) -> dict:
    """The answer to a query: identity of a cell -> dict with ``on``,
    ``phones`` (connected), ``DL`` and ``UL`` (slice -> ratio) and
    ``offsets`` (identity of a neighbour -> dB)."""
    def shares(rows) -> dict:
        return {_plain(read_slice(x["slice"])): RrmPolicyRatio(**x["ratio"]) for x in rows}

    return {read_cell_id(c["cell"]): {
        "on": c["on"], "phones": c["phones"], "DL": shares(c["downlink"]), "UL": shares(c["uplink"]),
        "offsets": {read_cell_id(x["neighbour"]): x["offset"] for x in c["offsets"]}}
        for c in control_asn1().decode("Query-Outcome", outcome)}


# --------------------------------------------------------------------- the base station
class ControlModel(ServiceModel):
    """The function "Propagon control" of a base station.

    ``patience``: a cell that is told to sleep has this long to hand over its
    phones (s), else it stays on; ``floor_dbm``: it hands a phone only to a
    cell that the phone hears at least this well."""
    oid = "2.25.250502134225836605573211270783635367234"
    name = "PROPAGON-CONTROL"
    description = "Phones, handovers, slices and cells"

    def __init__(self, patience: float = 2.0, floor_dbm: float = -115.0):
        self.patience, self.floor_dbm = patience, floor_dbm

    def attach(self, node):
        super().attach(node)
        self.asn1 = control_asn1()
        self.reports, self.inserts, self.policies, self._closing = {}, [], [], {}
        self.calls, self._expired, self._number = {}, set(), 0
        drv = node.driver
        if hasattr(drv, "links"):
            self._others, drv.adviser = drv.adviser, self._advise

    def definition(self) -> bytes:
        def styles(*names) -> list:
            return [{"type": i + 1, "name": n} for i, n in enumerate(names)]

        asleep = self.node.radio.asleep
        return self.asn1.encode("Control-Function", {
            "name": {"ranFunction-ShortName": self.name, "ranFunction-E2SM-OID": self.oid,
                     "ranFunction-Description": self.description},
            "reportStyles": styles("Phones and the cells they hear"), "insertStyles": styles("Target of a handover"),
            "controlStyles": styles("Handover", "Slice shares", "Cell on or off", "Cell offset", "Answer to an insert"),
            "policyStyles": styles("Preferred cells"), "queryStyles": styles("State of cells"),
            "cells": [{"cell": cell_id(c), "pci": c.pci, "carrier": c.arfcn_dl, "blocks": c.prbs,
                       "on": not asleep[i]} for i, c in self.node.cells.items()]})

    # -- subscriptions ------------------------------------------------------------------
    def subscribe(self, s: NodeSubscription) -> dict:
        try:
            (event, value), = self.asn1.decode("Event-Trigger", s.trigger).items()
        except ValueError:
            raise Refused("eventTriggerNotSupported") from None
        refused, ready = {}, []
        for a in s.actions:
            try:
                (what, v), = self.asn1.decode("Action-Definition", a.definition).items()
                if (event, a.kind, what) not in (("periodic", "report", "phones"), ("handover", "insert", "target"),
                                                 ("handover", "policy", "preference")):
                    raise Refused("action-not-supported")
                if event == "handover" and not hasattr(self.node.driver, "links"):
                    raise Refused("action-not-supported")             # phones that never move
                if what == "target" and (self.inserts or a.then is None or [x for x in ready if x[1] == "target"]):
                    raise Refused("function-resource-limit" if self.inserts else
                                  "inconsistent-action-subsequent-action-sequence")
                ready.append((a, what, v))
            except ValueError:
                refused[a.id] = Refused("action-not-supported")
            except Refused as e:
                refused[a.id] = e
        for a, what, v in ready:
            if what == "phones":
                self.reports[s] = value / 1e3
                self._ask_phones()
                self.node.driver.at(self.node.driver.now + value / 1e3, lambda a=a: self._phones(s, a, value / 1e3))
            elif what == "target":
                self.inserts.append((s, a))
            else:
                self.policies.append((s, Preference.read(v)))
        return refused

    def unsubscribe(self, s: NodeSubscription):
        self.inserts = [x for x in self.inserts if x[0] is not s]
        self.policies = [x for x in self.policies if x[0] is not s]
        if self.reports.pop(s, None):
            self._ask_phones()

    def _ask_phones(self):
        """Phones report as often as somebody wants to know, and at the
        shortest interval while a cell looks for others to take them."""
        drv, station = self.node.driver, self.node.station
        if hasattr(drv, "links"):
            drv.reporting.pop(station, None)
            if self.reports or self._closing:
                drv.reporting[station] = min([*self.reports.values(), *([0.12] if self._closing else [])])
            for link in drv.links:
                if link.network.cell is not None and link.network.cell.station == station:
                    link.network.measure_anew()

    def _identity(self, pci: int) -> dict:
        return cell_id(self.node.driver.cell(pci).cell)

    def _phones(self, s: NodeSubscription, a: NodeAction, period: float):
        """REPORT style 1."""
        if not s.open:
            return
        drv, rows = self.node.driver, []
        for u in range(drv.n_users):
            c = self.node.serves(u, ("connected",))
            if c is None:
                continue
            heard = drv.links[u].network.heard if hasattr(drv, "links") else {}
            levels = sorted(heard.items(), key=lambda x: (-x[1][0], x[0]))[:64]
            rows.append({"phone": phone_id(u, self.node.plmn), "cell": cell_id(self.node.cells[c]),
                         "slices": [slice_id(x) for x in sorted({drv.bearers[k - 4].slice
                                                                 for k in self.node.radio.meter.used(u)})],
                         "levels": [{"cell": self._identity(p), "rsrp": i,
                                     "age": min(round(1e3 * (drv.now - t)), 65535)} for p, (i, t) in levels]})
        s.indicate(a.id, self._header(), self.asn1.encode("Indication-Message", {"phones": rows}))
        drv.at(drv.now + period, lambda: self._phones(s, a, period))

    def _header(self) -> bytes:
        return self.asn1.encode("Indication-Header", {"time": time_stamp(self.node.driver.now)})

    # -- where a handover goes --------------------------------------------------------------
    def _advise(self, u: int, cells: list, go):
        """The network has to choose one of ``cells`` for phone ``u``."""
        n = self.node.driver.links[u].network
        if n.cell.station != self.node.station:
            return self._others(u, cells, go) if self._others else go(cells[0])
        used = {self.node.driver.bearers[k - 4].slice for k in self.node.radio.meter.used(u)}
        for _, p in self.policies:
            if (p.phones is None or u in p.phones) and (p.slice is None or any(p.slice in (s, s.sst) for s in used)):
                cells = p.sort(cells)
        if not cells:
            return
        if not self.inserts:
            return go(cells[0])
        s, a = self.inserts[0]
        self._number = self._number % 0xFFFFFFFF + 1
        call = self._number.to_bytes(4, "big")
        self.calls[call] = (u, {c.identity: c for c in cells}, go)
        s.indicate(a.id, self._header(), self.asn1.encode("Indication-Message", {"handover": {
            "phone": phone_id(u, self.node.plmn), "cell": cell_id(n.cell), "candidates": [
                {"cell": cell_id(c), "rsrp": n.heard[c.pci][0],
                 "age": min(round(1e3 * (self.node.driver.now - n.heard[c.pci][1])), 65535)} for c in cells]}}),
            "insert", call)

        def nobody_answers():
            if self.calls.pop(call, None) is not None:
                self._expired.add(call)
                if a.then == "continue":
                    go(cells[0])

        self.node.driver.at(self.node.driver.now + a.wait, nobody_answers)

    # -- control -------------------------------------------------------------------------------
    def control(self, header: bytes, message: bytes, call: bytes | None, done):
        try:
            style = self.asn1.decode("Control-Header", header)["style"]
            (kind, v), = self.asn1.decode("Control-Message", message).items()
        except ValueError:
            raise Refused("control-message-invalid") from None
        if STYLES.get(kind) != style or (kind == "answer") != (call is not None):
            raise Refused("control-message-invalid")
        if kind == "answer":
            self._answered(v, call, done)
        else:
            getattr(self, "_do_" + kind)(v, done)

    def _outcome(self, **more) -> bytes:
        return self.asn1.encode("Control-Outcome", {"time": time_stamp(self.node.driver.now), **more})

    def _answered(self, v: dict, call: bytes, done):
        if call not in self.calls:
            raise Refused("control-timer-expired" if call in self._expired else "ric-call-process-id-invalid")
        u, cells, go = self.calls.pop(call)
        if "stay" in v:
            return done(self._outcome())
        target = cells.get(read_cell_id(v["target"]))
        if target is None:
            raise Refused("control-message-invalid")
        go(target)
        self._follow(u, target, done)

    def _connected(self, u: int):
        """The network's end of a phone that is connected here."""
        if u >= self.node.driver.n_users or self.node.serves(u, ("connected",)) is None or not hasattr(
                self.node.driver, "links"):
            raise Refused("control-failed-to-execute")
        return self.node.driver.links[u].network

    def _do_handover(self, v: dict, done):
        u, identity = read_phone_id(v["phone"]), read_cell_id(v["target"])
        n = self._connected(u)
        target = next((c for c in self.node.driver.cells if c.cell.identity == identity), None)
        if target is None:
            raise Refused("control-message-invalid")
        if self.node.radio.asleep[target.index] or not n.prepare(target.cell):
            raise Refused("control-failed-to-execute")
        self._follow(u, target.cell, done)

    def _follow(self, u: int, target, done):
        """Wait until phone ``u`` has arrived in the target cell, or is back
        or lost."""
        drv, n = self.node.driver, self.node.driver.links[u].network

        def look():
            if n.procedure == "handover" and n.target is target:
                drv.at(drv.now + 0.010, look)
            elif n.cell is target and n.state == "connected":
                done(self._outcome())
            else:
                done(refused=Refused("control-failed-to-execute"))

        look()

    def _do_shares(self, v: dict, done):
        shares = {}
        try:
            for x in v["shares"]:
                shares[_plain(read_slice(x["slice"]))] = RrmPolicyRatio(**x["ratio"]) if "ratio" in x else None
            self.node.radio.shares.update(shares, self.node.cell(read_cell_id(v["cell"])),
                                          {"downlink": "DL", "uplink": "UL"}[v["direction"]])
        except ValueError:
            raise Refused("control-message-invalid") from None
        done(self._outcome())

    def _do_offset(self, v: dict, done):
        drv, c = self.node.driver, self.node.cells[self.node.cell(read_cell_id(v["cell"]))]
        identity = read_cell_id(v["neighbour"])
        other = next((x.cell for x in getattr(drv, "cells", ()) if x.cell.identity == identity), None)
        if other is None or v["offset"] not in map(enum_number, rrc_asn1().enumeration("Q-OffsetRange")):
            raise Refused("control-message-invalid")
        row = drv.offsets.setdefault(c.pci, {})
        row[other.pci] = v["offset"]
        for link in drv.links:
            if link.network.cell is c:
                link.network.measure_anew()
        done(self._outcome())

    def _do_power(self, v: dict, done):
        """A cell wakes up at once. Before it sleeps it sends its connected
        phones to the best cells that they hear."""
        i, radio, drv = self.node.cell(read_cell_id(v["cell"])), self.node.radio, self.node.driver
        if v["on"] or radio.asleep[i]:
            if v["on"]:
                self._closing.pop(i, None)                            # a cell that is about to sleep stays on
                if radio.asleep[i]:
                    radio.sleep(i, False)
            return done(self._outcome(moved=0))
        if not hasattr(drv, "links") or i in self._closing:
            raise Refused("control-failed-to-execute")
        cell, end, moved, mine = drv.cells[i], drv.now + self.patience, set(), object()
        cell.closed, self._closing[i] = True, mine
        self._ask_phones()

        def end_with(asleep: bool):
            cell.closed = False
            if self._closing.get(i) is mine:
                del self._closing[i]
            self._ask_phones()
            if asleep:
                radio.sleep(i)
                done(self._outcome(moved=len(moved)))
            else:
                done(refused=Refused("control-failed-to-execute"))

        def look():
            nets = [(u, link.network) for u, link in enumerate(drv.links)]
            here = [(u, n) for u, n in nets
                    if n.cell is cell.cell and n.state in ("connecting", "connected", "leaving")]
            coming = [n for _, n in nets if n.procedure == "handover" and n.target is cell.cell]
            if self._closing.get(i) is not mine or not here and not coming or drv.now >= end:
                return end_with(self._closing.get(i) is mine and not here and not coming)
            for u, n in here:
                near = sorted(((x[0], p) for p, x in n.heard.items() if p != cell.cell.pci), reverse=True)
                for level, pci in near:
                    c = drv.cell(pci)
                    if rsrp_dbm(level) >= self.floor_dbm and not radio.asleep[c.index] and n.prepare(c.cell):
                        moved.add(u)
                        break
            drv.at(drv.now + 0.050, look)

        look()

    # -- queries -----------------------------------------------------------------------------------
    def query(self, header: bytes, definition: bytes) -> bytes:
        try:
            if self.asn1.decode("Query-Header", header)["style"] != 1:
                raise Refused("invalid-information-request")
            asked = [self.node.cell(read_cell_id(c))
                     for c in self.asn1.decode("Query-Definition", definition)["cells"]]
        except (ValueError, Refused):
            raise Refused("invalid-information-request") from None
        radio, drv, out = self.node.radio, self.node.driver, []
        at = [self.node.serves(u, ("connected",)) for u in range(drv.n_users)]
        for i in asked:
            c = self.node.cells[i]
            out.append({
                "cell": cell_id(c), "on": not radio.asleep[i], "phones": at.count(i),
                **{k: [_share(s, r) for s, r in sorted(radio.shares.table(i, d).items(), key=lambda x: x[0])]
                   for k, d in (("downlink", "DL"), ("uplink", "UL"))},
                "offsets": [{"neighbour": self._identity(p), "offset": int(x)}
                            for p, x in sorted(getattr(drv, "offsets", {}).get(c.pci, {}).items()) if x]})
        return self.asn1.encode("Query-Outcome", out)
