"""The base station's end of the E2 interface: E2AP v04.00 (ETSI TS 104 039)
with service models on top.

An :class:`E2Node` tells the controller which functions it offers, keeps the
subscriptions and hands requests to the :class:`ServiceModel` that they are
for. Everything arrives and leaves as bytes.

Not implemented: changes of a subscription, start and end times, updates of
the functions or of the configuration, several transport links, and the
removal of the interface. Such a request gets an Error Indication.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

from .common import Refused, plmn_octets
from .messages import E2apMessage, e2ap_decode, e2ap_encode

__all__ = ["E2Node", "NodeAction", "NodeSubscription", "ServiceModel"]


@dataclass
class NodeAction:
    """An action of a subscription. ``kind``: ``"report"``, ``"insert"`` or
    ``"policy"``; ``definition``: its action definition in the service model;
    ``then``: for an insert, ``"continue"`` or ``"wait"`` (what to do when no
    answer comes) and ``wait``, the time to wait for it (s)."""
    id: int
    kind: str
    definition: bytes = b""
    then: str | None = None
    wait: float = 0.0


@dataclass(eq=False)
class NodeSubscription:
    """A subscription as the base station keeps it. ``trigger``: the event
    trigger definition; ``actions``: list of :class:`NodeAction`; ``open``:
    False as soon as it is deleted."""
    node: "E2Node"
    request: tuple
    function: int
    trigger: bytes
    actions: list
    open: bool = True
    count: int = 0

    def indicate(self, action: int, header: bytes, message: bytes, kind: str = "report", call: bytes | None = None):
        """Send a RIC Indication for one of its actions. ``call``: the call
        process identifier of an insert."""
        if self.open:
            v = {"RICrequestID": _request(self.request), "RANfunctionID": self.function, "RICactionID": action,
                 "RICindicationSN": self.count % 65536, "RICindicationType": kind, "RICindicationHeader": header,
                 "RICindicationMessage": message}
            if call is not None:
                v["RICcallProcessID"] = call
            self.count += 1
            self.node.send("RICindication", v)


class ServiceModel:
    """A function of a base station that the controller can use: the base
    class of E2 service models. Every base station has an instance of its
    own; ``node`` is its :class:`E2Node`.

    A model of yours sets ``oid``, ``name`` and ``description`` and
    implements the services that it has. To say no it raises
    :class:`~propagon.oran.common.Refused`."""
    oid = ""
    name = ""
    description = ""
    revision = 1
    node: "E2Node" = None

    def attach(self, node: "E2Node"):
        """The base station starts."""
        self.node = node

    def definition(self) -> bytes:
        """The RAN function definition, which the controller gets first."""
        raise NotImplementedError

    def subscribe(self, s: NodeSubscription) -> dict:
        """Begin to serve a subscription. Returns the actions that are
        refused: {identity: :class:`Refused`}."""
        raise Refused("action-not-supported")

    def unsubscribe(self, s: NodeSubscription):
        """The subscription ``s`` has ended (``s.open`` is False)."""

    def control(self, header: bytes, message: bytes, call: bytes | None, done):
        """Carry out a control request. ``call``: the call process that it
        answers; ``done(outcome)`` (bytes or None) has to be called when it
        has been carried out, ``done(refused=...)`` when that failed."""
        raise Refused("control-message-invalid")

    def query(self, header: bytes, definition: bytes) -> bytes:
        """The answer to a query."""
        raise Refused("invalid-information-request")


def _request(r: tuple) -> dict:
    return dict(ricRequestorID=r[0], ricInstanceID=r[1])


_WAIT = {f"w{n}{u}": n * s for u, s, v in (("ms", 1e-3, (1, 2, 5, 10, 20, 30, 40, 50, 100, 200, 500)),
                                          ("s", 1.0, (1, 2, 5, 10, 20, 60))) for n in v}


def wait_name(seconds: float) -> str:
    """The shortest time to wait (RICtimeToWait) that is not below
    ``seconds``."""
    return min((n for n, s in _WAIT.items() if s >= seconds - 1e-9), key=_WAIT.get, default="w60s")


class E2Node:
    """The E2 interface of one base station.

    ``radio``: the simulation; ``station``: its 32-bit identity; ``cells``:
    index -> :class:`propagon.stack.NrCell` of its cells; ``models``: its service models, one
    after the other they get the function identities 1, 2, ...; ``out(node,
    bytes)`` sends a message to the controller."""

    def __init__(self, radio, station: int, cells: dict, models, out):
        self.radio, self.driver, self.station, self.cells, self.out = radio, radio._driver, station, cells, out
        self.plmn = next(iter(cells.values())).plmn
        self.index = {c.identity: i for i, c in cells.items()}        # 36-bit identity -> index
        self.models = {i + 1: m for i, m in enumerate(models)}
        self.subscriptions: dict = {}                                 # (requestor, instance) -> NodeSubscription
        self.ready = False
        for m in models:
            m.attach(self)

    def cell(self, identity: int) -> int:
        """The index of a cell of this base station."""
        if identity not in self.index:
            raise Refused("control-message-invalid")
        return self.index[identity]

    def serves(self, user: int, states=("connected", "inactive")) -> int | None:
        """The index of the cell where a phone is, None when it isn't
        here or in another state."""
        c, state = self.radio.meter.where(user)
        return c if c in self.cells and state in states else None

    # -- sending -----------------------------------------------------------------
    def send(self, name: str, elements: dict):
        """Send a message of E2AP."""
        self.out(self, e2ap_encode(name, elements))

    def set_up(self):
        """The transport link is up: E2 Setup (Clause 8.3.1)."""
        gnb = {"plmn-id": plmn_octets(self.plmn), "gnb-id": {"gnb-ID": f"{self.station:032b}"}}
        self.send("E2setupRequest", {
            "TransactionID": 0, "GlobalE2node-ID": {"gNB": {"global-gNB-ID": gnb}},
            "RANfunctionsAdded": [{
                "ranFunctionID": i, "ranFunctionDefinition": m.definition(), "ranFunctionRevision": m.revision,
                "ranFunctionOID": m.oid} for i, m in self.models.items()],
            # the messages of the setup with the core network belong here; the simulation has none
            "E2nodeComponentConfigAddition": [{
                "e2nodeComponentInterfaceType": "ng",
                "e2nodeComponentID": {"e2nodeComponentInterfaceTypeNG": {"amf-name": "AMF"}},
                "e2nodeComponentConfiguration": {"e2nodeComponentRequestPart": b"",
                                                 "e2nodeComponentResponsePart": b""}}]})

    def disconnect(self):
        """The transport link is lost: the base station goes on alone."""
        self.ready = False
        self._drop_all()

    def _drop_all(self):
        for s in list(self.subscriptions.values()):
            self._drop(s)

    def _drop(self, s: NodeSubscription):
        del self.subscriptions[s.request]
        s.open = False
        self.models[s.function].unsubscribe(s)

    # -- receiving ------------------------------------------------------------------
    def receive(self, data: bytes):
        """A message of the controller has arrived."""
        try:
            m = e2ap_decode(data)
        except ValueError:
            return self.send("ErrorIndication", {"Cause": {"protocol": "transfer-syntax-error"}})
        handler = {"E2setupResponse": self._accepted, "RICsubscriptionRequest": self._subscribe,
                   "RICsubscriptionDeleteRequest": self._delete, "RICcontrolRequest": self._control,
                   "RICqueryRequest": self._query, "ResetRequest": self._reset}.get(m.name)
        if handler is not None:
            handler(m)
        elif m.kind == "initiatingMessage" and m.name != "ErrorIndication":
            self.send("ErrorIndication", {**{k: m[k] for k in ("TransactionID", "RICrequestID", "RANfunctionID")
                                             if k in m.elements},
                                          "Cause": {"protocol": "message-not-compatible-with-receiver-state"}})

    def _accepted(self, m: E2apMessage):
        self.ready = True

    def _model(self, m: E2apMessage) -> ServiceModel:
        try:
            return self.models[m["RANfunctionID"]]
        except KeyError:
            raise Refused("ran-function-id-invalid") from None

    def _answer(self, m: E2apMessage, name: str, **more):
        self.send(name, {"RICrequestID": m["RICrequestID"], "RANfunctionID": m["RANfunctionID"],
                         **{k.replace("_", "-"): v for k, v in more.items()}})

    def _subscribe(self, m: E2apMessage):
        r, v = m["RICrequestID"], m["RICsubscriptionDetails"]
        request = (r["ricRequestorID"], r["ricInstanceID"])
        try:
            model = self._model(m)
            if request in self.subscriptions:
                raise Refused("duplicate-ric-request-id")
            if "RICsubscriptionStartTime" in m.elements or "RICsubscriptionEndTime" in m.elements:
                raise Refused("ric-subscription-end-time-invalid")
            actions = []
            for a in v["ricAction-ToBeSetup-List"]:
                then = a.get("ricSubsequentAction", {})
                if then and then["ricTimeToWait"] not in _WAIT:       # of a later version
                    raise Refused("inconsistent-action-subsequent-action-sequence")
                actions.append(NodeAction(a["ricActionID"], a["ricActionType"], a.get("ricActionDefinition", b""),
                                          then.get("ricSubsequentActionType"),
                                          _WAIT[then["ricTimeToWait"]] if then else 0.0))
            if len({a.id for a in actions}) < len(actions):
                raise Refused("duplicate-action")
            s = NodeSubscription(self, request, m["RANfunctionID"], v["ricEventTriggerDefinition"], actions)
            refused = model.subscribe(s)
            if len(refused) == len(actions):
                raise next(iter(refused.values()))
        except Refused as e:
            return self._answer(m, "RICsubscriptionFailure", Cause=e.cause)
        s.actions = [a for a in actions if a.id not in refused]
        self.subscriptions[request] = s
        more = {"RICactions-NotAdmitted": [{"ricActionID": i, "cause": e.cause} for i, e in refused.items()]}
        self._answer(m, "RICsubscriptionResponse", **(more if refused else {}),
                     **{"RICactions-Admitted": [{"ricActionID": a.id} for a in s.actions]})

    def _delete(self, m: E2apMessage):
        r = m["RICrequestID"]
        s = self.subscriptions.get((r["ricRequestorID"], r["ricInstanceID"]))
        if s is None or s.function != m["RANfunctionID"]:
            cause = "request-id-unknown" if m["RANfunctionID"] in self.models else "ran-function-id-invalid"
            return self._answer(m, "RICsubscriptionDeleteFailure", Cause={"ricRequest": cause})
        self._drop(s)
        self._answer(m, "RICsubscriptionDeleteResponse")

    def _control(self, m: E2apMessage):
        call = m.get("RICcallProcessID")
        same = {} if call is None else {"RICcallProcessID": call}

        def done(outcome: bytes | None = None, refused: Refused | None = None):
            if refused is not None:
                self._answer(m, "RICcontrolFailure", **same, Cause=refused.cause)
            elif m.get("RICcontrolAckRequest") != "noAck":
                self._answer(m, "RICcontrolAcknowledge", **same,
                             **({} if outcome is None else {"RICcontrolOutcome": outcome}))

        try:
            self._model(m).control(m["RICcontrolHeader"], m["RICcontrolMessage"], call, done)
        except Refused as e:
            done(refused=e)

    def _query(self, m: E2apMessage):
        try:
            out = self._model(m).query(m["RICqueryHeader"], m["RICqueryDefinition"])
        except Refused as e:
            return self._answer(m, "RICqueryFailure", Cause=e.cause)
        self._answer(m, "RICqueryResponse", RICqueryOutcome=out)

    def _reset(self, m: E2apMessage):
        self._drop_all()
        self.send("ResetResponse", {"TransactionID": m["TransactionID"]})


def nodes_of(radio, models, out) -> dict:
    """An :class:`E2Node` for every base station of a simulation: 32-bit
    identity -> node. ``models``: classes of service models, or prepared
    instances that every node gets a copy of."""
    cells = getattr(radio, "cells", None) or [radio.cell or radio._nr_cell(min(radio.rbgs * radio.rbg_prbs, 273))]
    stations: dict = {}
    for i, c in enumerate(cells):
        stations.setdefault(c.station, {})[i] = c
    return {k: E2Node(radio, k, v, [m() if isinstance(m, type) else copy.copy(m) for m in models], out)
            for k, v in stations.items()}
