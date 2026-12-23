"""A near-real-time RAN intelligent controller (near-RT RIC, ETSI TS 104 301)
for simulated networks, and the control programs on it (xApps).

A :class:`Ric` has an E2 connection with every base station of a simulation.
All that it knows about the network has arrived in a message, and all that it
wants goes out as one, with the delay of the transport network in between::

    class Swap(XApp):
        def on_node(self, node):
            for c in node.cells:
                self.measure({"DRB.UEThpDl": [Label(slice=1), Label(slice=2)]}, every=0.5, cell=c.pci)

        def on_report(self, r):
            slow = min((1, 2), key=lambda s: r.get("DRB.UEThpDl", slice=s) or 0.0)
            self.set_shares(r.cell, {Slice(s): RrmPolicyRatio(0, 90 if s == slow else 10) for s in (1, 2)})

    ProtocolBench(traffic, flows, ric=Ric([Swap()])).run()

An xApp names cells by their physical cell identity, which is unique in a
simulation, and phones by the number of the user.

The platform does for all xApps what the architecture asks for: it merges
equal subscriptions, keeps what is known about cells and phones, passes A1
policies on, and sorts out direct conflicts before an action (Annex A). Not
implemented: security, the interfaces for management, and the check
afterwards whether an action has done good.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..stack.rrc import NrCell
from .a1 import Policy
from .common import Unreadable, plmn_octets
from .control import (CellInfo, ControlModel, Preference, control_asn1, control_order, read_function, read_phones,
                      read_outcome, read_question, read_states)
from .e2node import nodes_of, wait_name
from .kpm import KpmAction, KpmModel, KpmReport, kpm_trigger, read_reports
from .messages import E2apMessage, e2ap_decode, e2ap_encode

__all__ = ["Action", "E2Record", "NodeInfo", "Ric", "Subscription", "XApp"]


@dataclass
class E2Record:
    """A message on the E2 interface. ``sent`` and ``arrives``: times (s);
    ``node``: identity of the base station; ``up``: it goes to the
    controller; ``name``: of the message; ``data``: its bytes."""
    sent: float
    arrives: float
    node: int
    up: bool
    name: str
    data: bytes

    @property
    def message(self) -> E2apMessage:
        """The decoded message."""
        return e2ap_decode(self.data)


@dataclass
class NodeInfo:
    """A base station as the controller knows it. ``id``: its 32-bit
    identity; ``cells``: list of :class:`CellInfo`; ``functions``: object
    identifier of a service model -> identity of the RAN function."""
    id: int
    cells: list
    functions: dict


@dataclass
class Action:
    """What an xApp has asked for. ``kind``: ``"handover"``, ``"shares"``,
    ``"power"``, ``"offset"`` or ``"answer"``; ``what``: its details;
    ``outcome``: ``"pending"``, ``"done"``, ``"failed"`` (the base station
    could not do it) or ``"refused"`` (it never left the controller);
    ``reason``: why not; ``finished``: when the outcome was known (s);
    ``moved``: phones that had to leave a cell before it could sleep."""
    time: float
    xapp: str
    kind: str
    what: dict
    outcome: str = "pending"
    reason: str = ""
    finished: float | None = None
    moved: int | None = None


@dataclass(eq=False)
class Subscription:
    """A subscription of one or more xApps. ``state``: ``"asked"``,
    ``"active"``, ``"refused"`` (``reason``) or ``"ended"``."""
    ric: "Ric"
    node: int
    function: int
    request: tuple
    key: tuple
    read: object
    listeners: list = field(default_factory=list)                     # (xApp, function that gets what is read)
    state: str = "asked"
    reason: str = ""

    def cancel(self, xapp: "XApp"):
        """An xApp is no longer interested; without any xApp left the
        subscription is deleted."""
        self.listeners = [x for x in self.listeners if x[0] is not xapp]
        if not self.listeners and self.state in ("asked", "active"):
            self.state = "ended"
            self.ric._send(self.node, "RICsubscriptionDeleteRequest", self.ric._head(self))


class XApp:
    """A control program: the base class. Override what you need of
    ``start``, ``on_node``, ``on_lost``, ``on_report``, ``on_phones``,
    ``on_handover``, ``on_policy`` and ``on_outcome``.

    ``priority``: while an action is fresh, only an xApp with a higher
    priority may undo it; ``policy_types``: the A1 policy types that it
    understands."""
    priority = 0
    policy_types: tuple = ()
    ric: "Ric" = None
    _measured: set                                                    # cells that it has asked about, see collect
    _round: dict

    @property
    def name(self) -> str:
        """Its name in the records."""
        return type(self).__name__

    # -- what happens ---------------------------------------------------------------
    def start(self):
        """A simulation begins: set up your variables here."""

    def on_node(self, node: NodeInfo):
        """A base station has connected: the place to subscribe."""

    def on_lost(self, node: NodeInfo):
        """The connection to a base station is lost, and with it all
        subscriptions there."""

    def on_report(self, report: KpmReport):
        """Measurements have arrived, see :meth:`measure`."""

    def on_phones(self, node: NodeInfo):
        """``phones`` has news from this base station, see
        :meth:`watch_phones`."""

    def on_handover(self, phone: int, cell: int, candidates: list):
        """A base station asks where to send a phone, see
        :meth:`ask_handovers`. ``candidates``: (cell, RSRP in dBm), best
        first. Return a cell, False (it stays) or None (no opinion)."""

    def on_policy(self, policies: list):
        """The A1 policies of your types (:class:`propagon.oran.Policy`), at
        the start and after every change. Say with :meth:`enforce` whether
        you can follow them."""

    def on_outcome(self, action: Action):
        """One of your actions has ended."""

    # -- what you know -----------------------------------------------------------------
    @property
    def now(self) -> float:
        """The time (s)."""
        return self.ric.now

    @property
    def cells(self) -> dict:
        """Physical cell identity -> :class:`CellInfo`."""
        return self.ric.cells

    @property
    def phones(self) -> dict:
        """Number of a connected phone -> :class:`PhoneInfo`, for base
        stations whose phones somebody watches."""
        return self.ric.phones

    def after(self, seconds: float, action):
        """Call ``action`` once."""
        self.ric._at(self.now + seconds, action)

    def every(self, seconds: float, action):
        """Call ``action`` again and again, for the first time after
        ``seconds``."""
        run, begin = self.ric.run, self.now

        def again(k: int):
            if self.ric.run is run:
                action()
                self.ric._at(begin + (k + 1) * seconds, lambda: again(k + 1))

        self.ric._at(begin + seconds, lambda: again(1))

    def enforce(self, policy: Policy, ok: bool = True, reason: str = "OTHER_REASON"):
        """Report whether an A1 policy is being followed, see
        :meth:`propagon.oran.Policy.set_status`."""
        policy.set_status(self.now, ok, reason)

    # -- what you can ask for --------------------------------------------------------------
    def measure(self, measurements, every: float = 1.0, cell: int | None = None, node: int | None = None,
                granularity: float | None = None, phones=None, where=None, only: dict | None = None) -> Subscription:
        """Subscribe to measurements of a cell or of a whole base station
        (``node``), which arrive at :meth:`on_report` ``every`` so many
        seconds; ``granularity``: time for one value, by default the same.
        The rest as for :class:`KpmAction`, with physical cell
        identities."""
        c = None if cell is None else self.cells[cell]
        a = KpmAction(measurements, every if granularity is None else granularity, c and c.identity, phones, where,
                      only or {})
        if c is not None and a.style == 1 and not a.only:
            self._measured.add(cell)
        return self.ric.subscribe_kpm(self, c.node if c else node, a, every)

    def collect(self, report: KpmReport) -> dict | None:
        """Wait for the others, for an xApp that compares cells and should
        not mix old and new numbers: gives {cell: report} as soon as every
        cell that you measure as a whole has sent a new report, before that
        None. If you want to know something about single phones, too,
        subscribe to that first: their values are in the same report then."""
        have = self._round.get(report.cell)
        if have is None:
            self._round[report.cell] = have = replace(report, values={})
        have.start = report.start
        for u, rows in report.values.items():
            have.values[u] = {**have.values.get(u, {}), **rows}
        if not {c for c, r in self._round.items() if None in r.values} >= self._measured & self.cells.keys():
            return None
        out, self._round = self._round, {}
        return out

    def watch_phones(self, node: int, every: float = 0.5) -> Subscription:
        """Keep ``phones`` up to date for a base station, which tells its
        phones to report the cells that they hear as often as that (0.12 s
        at least)."""
        return self.ric.subscribe_phones(self, node, every)

    def ask_handovers(self, node: int, wait: float = 0.050, otherwise: str = "continue") -> Subscription:
        """Be asked (:meth:`on_handover`) before a base station sends a phone
        to another cell. It waits ``wait`` seconds for an answer; then it
        goes on alone (``"continue"``) or leaves the phone where it is
        (``"wait"``)."""
        return self.ric.subscribe_handovers(self, node, wait, otherwise)

    def prefer(self, node: int, *preferences: Preference) -> Subscription:
        """Give a base station rules for the target cells of handovers
        (:class:`Preference`, here with physical cell identities). They hold
        until you ``cancel(self)`` the subscription."""
        return self.ric.subscribe_preferences(self, node, preferences)

    def hand_over(self, phone: int, cell: int) -> Action:
        """Send a phone to another cell."""
        at = self.phones.get(phone)
        what = dict(phone=phone, target=cell, source=at.cell if at else None)
        if at is None or at.cell not in self.cells:
            return self.ric._refuse(self, "handover", what, "nobody knows where the phone is")
        if not self.cells[cell].on:
            return self.ric._refuse(self, "handover", what, "the cell is switched off")
        return self.ric._act(self, "handover", self.cells[at.cell].node, what, {("phone", phone): True,
                                                                               ("cell", cell): False},
                             phone=phone, target=self.cells[cell].identity)

    def set_shares(self, cell: int, shares: dict, direction: str = "DL") -> Action:
        """Set the shares of network slices in a cell: :class:`Slice` ->
        :class:`RrmPolicyRatio` in whole percent, or None for no
        limits."""
        c = self.cells[cell]
        return self.ric._act(self, "shares", c.node, dict(cell=cell, direction=direction, shares=dict(shares)),
                             {("shares", cell, direction, s): True for s in shares}, cell=c.identity,
                             direction=direction, shares=shares)

    def switch(self, cell: int, on: bool) -> Action:
        """Switch a cell on or off. Before it goes off the base station hands
        its phones to other cells; when that is not possible it stays on.
        Other xApps may send phones to a cell that you have switched on, but
        not switch it off again for a while."""
        c = self.cells[cell]
        return self.ric._act(self, "power", c.node, dict(cell=cell, on=on), {("cell", cell): not on}, cell=c.identity,
                             on=on)

    def set_offset(self, cell: int, neighbour: int, offset: int) -> Action:
        """Make a neighbour look better by ``offset`` dB for the phones in a
        cell (-24 to 24, the values of TS 38.331), so that they are handed
        over earlier, or later with a negative number."""
        c = self.cells[cell]
        return self.ric._act(self, "offset", c.node, dict(cell=cell, neighbour=neighbour, offset=offset),
                             {("offset", cell, neighbour): True}, cell=c.identity,
                             neighbour=self.cells[neighbour].identity, offset=offset)

    def ask_cells(self, node: int, done):
        """Ask a base station for the state of its cells; ``done`` gets
        {physical cell identity: dict with ``on``, ``phones``, ``DL`` and
        ``UL`` (slice -> ratio), ``offsets``}, or None when it refuses."""
        self.ric._ask(self, node, done)


_WORDS = {"phone": "phone {}", "cell": "cell {}", "shares": "the {1} share of slice {2} in cell {0}",
          "offset": "the offset between cells {} and {}"}


class Ric:
    """A near-RT RIC.

    ``xapps``: list of :class:`XApp`; ``policies``: A1 policies
    (:class:`Policy`) that hold from the start; ``delay``: one way between
    the controller and a base station (s); ``processing``: time that the
    controller needs for a message (s); ``hold``: how long an action is
    protected against other xApps (s); ``timeout``: an action without an
    answer after this time has failed (s); ``models``: the service models of
    the base stations (classes or instances of :class:`ServiceModel`).

    Give it to a :class:`propagon.stack.ProtocolBench` or
    :class:`propagon.stack.DriveTest` as ``ric``. Afterwards ``log`` has all
    messages (:class:`E2Record`), ``actions`` all that the xApps have asked
    for (:class:`Action`) and ``subscriptions`` the :class:`Subscription`
    objects."""

    def __init__(self, xapps=(), policies=(), delay: float = 0.002, processing: float = 0.001, hold: float = 2.0,
                 timeout: float = 5.0, models=(KpmModel, ControlModel)):
        self.xapps, self.given, self.models = list(xapps), list(policies), models
        self.delay, self.processing, self.hold, self.timeout = delay, processing, hold, timeout
        self.driver = self.run = None
        self._reset()

    def _reset(self):
        self.nodes, self.cells, self.phones = {}, {}, {}              # what is known: base stations, cells, phones
        self.log, self.actions, self.subscriptions = [], [], []
        self.policies: dict = {}                                      # identity -> Policy
        self._waiting: dict = {}                                      # request -> (action or function, node)
        self._claims: dict = {}                                       # key -> [(xApp, time, alone, action)]
        self._numbers: dict = {}
        self._lines: dict = {}                                        # base station -> token of its connection

    # -- the start --------------------------------------------------------------------
    def connect(self, radio):
        """Connect to the base stations of a simulation; called by it before
        its first slot."""
        self._reset()
        self.driver, self.run = radio._driver, radio
        self._ends = nodes_of(radio, self.models, self._from_node)
        self._plmn = next(iter(self._ends.values())).plmn if self._ends else NrCell().plmn
        for x in self.xapps:
            x.ric, x._measured, x._round = self, set(), {}
            x.start()
        for p in self.given:
            self.policies[p.id] = p
        self._tell_policies(self.xapps)
        for k in self._ends:
            self._at(0.0, lambda k=k: self.reconnect(k))

    @property
    def now(self) -> float:
        """The time (s)."""
        return self.driver.now

    def _at(self, time: float, action):
        self.driver.at(time, action)

    def reconnect(self, node: int | None = None):
        """Bring the connection to a base station, or to all, up (again)."""
        for k in self._ends if node is None else (node,):
            if k not in self._lines:
                self._lines[k] = object()
                self._ends[k].set_up()

    def disconnect(self, node: int | None = None):
        """Cut the connection to a base station, or to all: messages on their
        way are lost, the base stations forget all subscriptions and go on
        alone."""
        for k in list(self._lines) if node is None else (node,):
            self._lines.pop(k, None)
            self._ends[k].disconnect()
            for s in self.subscriptions:
                if s.node == k and s.state in ("asked", "active"):
                    s.state = "ended"
            for request in [r for r, w in self._waiting.items() if w[1] == k]:
                self._answered(request, "failed", "the connection was lost")
            info = self.nodes.pop(k, None)
            if info is not None:
                for c in info.cells:
                    self.cells.pop(c.pci, None)
                self.phones = {u: p for u, p in self.phones.items() if p.cell in self.cells}
                for x in self.xapps:
                    x.on_lost(info)

    # -- messages ---------------------------------------------------------------------------
    def _from_node(self, end, data: bytes):
        """A base station sends a message."""
        self._carry(end.station, True, data, self.delay + self.processing, lambda: self._receive(end.station, data))

    def _send(self, node: int, name: str, elements: dict):
        data = e2ap_encode(name, elements)
        self._carry(node, False, data, self.delay, lambda: self._ends[node].receive(data), name)

    def _carry(self, node: int, up: bool, data: bytes, wait: float, deliver, name: str | None = None):
        line = self._lines.get(node)
        if line is None:
            return
        self.log.append(E2Record(self.now, self.now + self.delay, node, up, name or e2ap_decode(data).name, data))
        self._at(self.now + wait, lambda: deliver() if self._lines.get(node) is line else None)

    def _head(self, s) -> dict:
        request, function = (s.request, s.function) if isinstance(s, Subscription) else s
        return {"RICrequestID": dict(ricRequestorID=request[0], ricInstanceID=request[1]), "RANfunctionID": function}

    def _request(self, xapp: XApp) -> tuple:
        i = self.xapps.index(xapp) + 1
        self._numbers[i] = n = (self._numbers.get(i, -1) + 1) % 65536
        return i, n

    def _receive(self, node: int, data: bytes):
        m = e2ap_decode(data)
        if m.name == "E2setupRequest":
            return self._set_up(node, m)
        r = m.get("RICrequestID")
        request = r and (r["ricRequestorID"], r["ricInstanceID"])
        if m.name == "RICindication":
            s = next((s for s in self.subscriptions if s.request == request and s.node == node), None)
            if s is not None and s.state in ("asked", "active"):
                value = s.read(m)
                for x, call in list(s.listeners):
                    call(value)
        elif m.name in ("RICsubscriptionResponse", "RICsubscriptionFailure"):
            for s in self.subscriptions:
                if s.request == request and s.node == node and s.state == "asked":
                    bad = m.name.endswith("Failure") or "RICactions-NotAdmitted" in m.elements
                    s.state, s.reason = "refused" if bad else "active", _why(m) if bad else ""
                    if bad and not m.name.endswith("Failure"):        # all actions or none
                        self._send(node, "RICsubscriptionDeleteRequest", self._head(s))
        elif m.name == "RICcontrolAcknowledge":
            out = m.get("RICcontrolOutcome")
            v = read_outcome(out) if out else {}
            self._answered(request, "done", moved=v.get("moved"))
        elif m.name in ("RICcontrolFailure", "RICqueryFailure", "ErrorIndication"):
            self._answered(request, "failed", _why(m))
        elif m.name == "RICqueryResponse":
            self._answered(request, "done", value=m["RICqueryOutcome"])

    def _set_up(self, node: int, m: E2apMessage):
        """E2 Setup (ETSI TS 104 039 Clause 8.3.1)."""
        functions, cells = {}, []
        for f in m["RANfunctionsAdded"]:
            functions[f["ranFunctionOID"]] = f["ranFunctionID"]
            if f["ranFunctionOID"] == ControlModel.oid:
                cells = read_function(f["ranFunctionDefinition"], node)
        info = self.nodes[node] = NodeInfo(node, cells, functions)
        self.cells.update({c.pci: c for c in cells})
        self._send(node, "E2setupResponse", {
            "TransactionID": m["TransactionID"],
            "GlobalRIC-ID": {"pLMN-Identity": plmn_octets(self._plmn), "ric-ID": f"{1:020b}"},
            "RANfunctionsAccepted": [{k: f[k] for k in ("ranFunctionID", "ranFunctionRevision")}
                                     for f in m["RANfunctionsAdded"]],
            "E2nodeComponentConfigAdditionAck": [
                {k: c[k] for k in ("e2nodeComponentInterfaceType", "e2nodeComponentID")}
                | {"e2nodeComponentConfigurationAck": {"updateOutcome": "success"}}
                for c in m["E2nodeComponentConfigAddition"]]})
        for x in self.xapps:
            x.on_node(info)

    # -- subscriptions ----------------------------------------------------------------------------
    def subscribe(self, xapp: XApp, node: int, oid: str, trigger: bytes, actions: list, read, call) -> Subscription:
        """Subscribe to a function of a base station. ``oid``: object
        identifier of its service model; ``trigger``: event trigger
        definition; ``actions``: (kind, definition, what follows an insert or
        None) for each action; ``read(message)`` makes a value of every
        indication (:class:`E2apMessage`), which ``call(value)`` gets. An
        equal subscription of another xApp is shared."""
        if oid not in self.nodes[node].functions:
            raise ValueError(f"base station {node} has no function {oid}")
        key = (node, oid, trigger, tuple((k, d, repr(t)) for k, d, t in actions))
        for s in self.subscriptions:
            if s.key == key and s.state in ("asked", "active"):
                s.listeners.append((xapp, call))
                return s
        s = Subscription(self, node, self.nodes[node].functions[oid], self._request(xapp), key, read, [(xapp, call)])
        self.subscriptions.append(s)
        self._send(node, "RICsubscriptionRequest", {**self._head(s), "RICsubscriptionDetails": {
            "ricEventTriggerDefinition": trigger, "ricAction-ToBeSetup-List": [
                {"ricActionID": i, "ricActionType": kind, "ricActionDefinition": definition,
                 **({"ricSubsequentAction": then} if then else {})} for i, (kind, definition, then) in
                enumerate(actions)]}})
        return s

    def subscribe_kpm(self, xapp: XApp, node: int, action: KpmAction, period: float) -> Subscription:
        """Subscribe to measurements, see :meth:`XApp.measure`. ``action``
        may be a :class:`propagon.oran.KpmJobs`, too."""
        def read(m: E2apMessage) -> list:
            out = read_reports(action, m["RICindicationHeader"], m["RICindicationMessage"])
            for r in out:
                r.node, r.cell = node, self._pci(r.action.cell)
            return out

        def call(reports: list):
            for r in reports:
                xapp.on_report(r)

        return self.subscribe(xapp, node, KpmModel.oid, kpm_trigger(period), [("report", action.encode(), None)],
                              read, call)

    def subscribe_phones(self, xapp: XApp, node: int, period: float) -> Subscription:
        """See :meth:`XApp.watch_phones`."""
        def read(m: E2apMessage):
            rows, mine = read_phones(m["RICindicationHeader"], m["RICindicationMessage"]), {
                c.pci for c in self.nodes[node].cells}
            for p in rows.values():
                p.cell = self._pci(p.cell)
                p.levels = {self._pci(k): v for k, v in p.levels.items() if self._pci(k) is not None}
            self.phones = {**{u: p for u, p in self.phones.items() if p.cell not in mine}, **rows}

        a = control_asn1()
        trigger = a.encode("Event-Trigger", {"periodic": round(1e3 * period)})
        return self.subscribe(xapp, node, ControlModel.oid, trigger, [
            ("report", a.encode("Action-Definition", {"phones": None}), None)], read,
            lambda _: xapp.on_phones(self.nodes[node]))

    def subscribe_handovers(self, xapp: XApp, node: int, wait: float, otherwise: str) -> Subscription:
        """See :meth:`XApp.ask_handovers`."""
        a = control_asn1()
        then = {"ricSubsequentActionType": otherwise, "ricTimeToWait": wait_name(wait)}
        s = None

        def read(m: E2apMessage):
            phone, cell, near = read_question(m["RICindicationMessage"])
            if "RICcallProcessID" not in m.elements:
                raise Unreadable("a question without a call process")
            near = [(self._pci(i), x) for i, x in near if self._pci(i) is not None]
            for x in sorted((x for x, _ in s.listeners), key=lambda x: -x.priority):
                to = x.on_handover(phone, self._pci(cell), list(near))
                if to is None:
                    continue
                what = dict(phone=phone, target=to or None, source=self._pci(cell))
                claims = {("phone", phone): True, **({("cell", to): False} if to else {})}
                done = self._act(x, "answer", node, what, claims, m["RICcallProcessID"],
                                 target=self.cells[to].identity if to else None)
                if done.outcome != "refused":
                    return

        s = self.subscribe(xapp, node, ControlModel.oid, a.encode("Event-Trigger", {"handover": None}),
                           [("insert", a.encode("Action-Definition", {"target": None}), then)], read, lambda _: None)
        return s

    def subscribe_preferences(self, xapp: XApp, node: int, preferences) -> Subscription:
        """See :meth:`XApp.prefer`."""
        rows = [Preference(p.kind, [self.cells[c].identity for c in p.cells], p.phones, p.slice) for p in preferences]
        return self.subscribe(xapp, node, ControlModel.oid, control_asn1().encode("Event-Trigger", {"handover": None}),
                              [("policy", p.encode(), None) for p in rows], lambda m: None, lambda _: None)

    def _pci(self, identity: int | None) -> int | None:
        return next((c.pci for c in self.cells.values() if c.identity == identity), None)

    # -- actions -----------------------------------------------------------------------------------------
    def _refuse(self, xapp: XApp, kind: str, what: dict, reason: str) -> Action:
        a = Action(self.now, xapp.name, kind, what, "refused", reason, self.now)
        self.actions.append(a)
        return a

    def _conflict(self, xapp: XApp, claims: dict) -> str:
        """Why an action has to wait: another xApp has just decided
        otherwise. A claim for a key is held alone or together with others."""
        for key, alone in claims.items():
            rows = self._claims[key] = [c for c in self._claims.get(key, ()) if self.now - c[1] < self.hold]
            for who, t, theirs, _ in rows:
                if who is not xapp and (alone or theirs) and xapp.priority <= who.priority:
                    return (f"{who.name} has decided about {_WORDS[key[0]].format(*key[1:])} "
                            f"{self.now - t:.2f} s before")
        return ""

    def _act(self, xapp: XApp, kind: str, node: int, what: dict, claims: dict, call: bytes | None = None,
             **v) -> Action:
        """Send a control request for an xApp, unless it is in conflict with
        a fresh action of another one."""
        why = self._conflict(xapp, claims)
        if not why and kind == "handover" and any(
                a.outcome == "pending" and a.kind in ("handover", "answer") and a.what["phone"] == what["phone"]
                for a, _ in self._waiting.values() if isinstance(a, Action)):
            why = "the phone is already on its way"
        if why:
            return self._refuse(xapp, kind, what, why)
        a = Action(self.now, xapp.name, kind, what)
        self.actions.append(a)
        for key, alone in claims.items():
            self._claims.setdefault(key, []).append((xapp, self.now, alone, a))
        if kind == "power" and not v["on"]:
            self.cells[what["cell"]].on = False                       # nobody shall send a phone there from now on
        header, message = control_order(kind, **v)
        request = self._request(xapp)
        self._waiting[request] = (a, node)
        self._send(node, "RICcontrolRequest", {
            **self._head((request, self.nodes[node].functions[ControlModel.oid])),
            **({} if call is None else {"RICcallProcessID": call}), "RICcontrolHeader": header,
            "RICcontrolMessage": message, "RICcontrolAckRequest": "ack"})
        self._watch_time(request, node)
        return a

    def _watch_time(self, request: tuple, node: int):
        waiting = self._waiting[request]

        def late():
            if self._waiting.get(request) is waiting:
                self._send(node, "ErrorIndication", {
                    "RICrequestID": dict(ricRequestorID=request[0], ricInstanceID=request[1]),
                    "Cause": {"ricRequest": "control-timer-expired"}})
                self._answered(request, "failed", "no answer")

        self._at(self.now + self.timeout, late)

    def _answered(self, request: tuple, outcome: str, reason: str = "", moved: int | None = None, value=None):
        a, node = self._waiting.pop(request, (None, None))
        if a is None:
            return
        if not isinstance(a, Action):
            return a(value)
        a.outcome, a.reason, a.finished, a.moved = outcome, reason, self.now, moved
        if a.kind == "power" and a.what["cell"] in self.cells:
            self.cells[a.what["cell"]].on = a.what["on"] if outcome == "done" else not a.what["on"]
        if outcome != "done":                                         # it has changed nothing
            for rows in self._claims.values():
                rows[:] = [c for c in rows if c[3] is not a]
        elif a.kind in ("handover", "answer") and a.what["phone"] in self.phones and a.what["target"]:
            self.phones[a.what["phone"]].cell = a.what["target"]
        next(x for x in self.xapps if x.name == a.xapp).on_outcome(a)

    def _ask(self, xapp: XApp, node: int, done):
        """See :meth:`XApp.ask_cells`."""
        a, request = control_asn1(), self._request(xapp)

        def read(outcome):
            if outcome is None:
                return done(None)
            rows = {}
            try:
                states = read_states(outcome)
            except Unreadable:
                done(None)
                raise
            for i, v in states.items():
                if self._pci(i) is not None:
                    rows[self._pci(i)] = {**v, "offsets": {self._pci(k): x for k, x in v["offsets"].items()}}
                    self.cells[self._pci(i)].on = v["on"]
            done(rows)

        if ControlModel.oid not in self.nodes[node].functions:
            return done(None)
        self._waiting[request] = (read, node)
        self._send(node, "RICqueryRequest", {
            **self._head((request, self.nodes[node].functions[ControlModel.oid])),
            "RICqueryHeader": a.encode("Query-Header", {"style": 1}), "RICqueryDefinition": a.encode(
                "Query-Definition", {"cells": [_global(c, self._plmn) for c in self.nodes[node].cells]})})
        self._watch_time(request, node)

    # -- A1 policies -----------------------------------------------------------------------------------------
    def _tell_policies(self, xapps):
        for x in xapps:
            if x.policy_types:
                x.on_policy([p for p in self.policies.values() if p.type in x.policy_types])

    def put_policy(self, policy: Policy):
        """Create an A1 policy, or replace the one with the same
        identity."""
        old = self.policies.get(policy.id)
        self.policies[policy.id] = policy
        self._tell_policies([x for x in self.xapps if {policy.type, old and old.type} & set(x.policy_types)])

    def delete_policy(self, identity: str):
        """Delete an A1 policy."""
        p = self.policies.pop(identity)
        self._tell_policies([x for x in self.xapps if p.type in x.policy_types])

    # -- afterwards ----------------------------------------------------------------------------------------------
    def traffic(self) -> dict:
        """What the E2 interface has carried: name of a message -> (number,
        bytes)."""
        out: dict = {}
        for r in self.log:
            n, size = out.get(r.name, (0, 0))
            out[r.name] = (n + 1, size + len(r.data))
        return out


def _global(c: CellInfo, plmn: str) -> dict:
    return {"nR-CGI": {"pLMNIdentity": plmn_octets(plmn), "nRCellIdentity": f"{c.identity:036b}"}}


def _why(m: E2apMessage) -> str:
    """The cause in a message."""
    c = m.get("Cause")
    if c is None and "RICactions-NotAdmitted" in m.elements:
        c = m["RICactions-NotAdmitted"][0]["cause"]
    return next(iter(c.values())) if c else "no reason given"
