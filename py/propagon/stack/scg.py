"""A second base station that comes and goes: how the network adds, changes
and releases it while a phone moves (TS 37.340 V19.4.0 Clauses 7.7 and 10,
TS 38.331 V19.5.0 Clauses 5.3.5, 5.3.10.3 and 5.7.3).

The phone is connected to the master node and measures the cells of the
second radio. When one of them is good enough (event A4) the network sends
its configuration, inside an RRCReconfiguration of the master node. The phone
reaches the cell by random access, and its bearers have two ways. From then
on the secondary node decides what the phone measures: a better cell (event
A3) replaces the old one, a cell that has become too weak (event A2) is
released. When the radio link to the second base station fails, the phone
does not look for a new connection. It goes on with the master node, tells it
what happened and what it hears, and the network chooses.

All messages take signalling bearer 1 of the master node. :class:`ScgPhone`
and :class:`ScgNetwork` are the two ends; the network's end speaks for both
base stations. Not implemented: SRB3, conditional addition and change, a
second base station that is configured but asleep, and a change of the master
node.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .bearers import UserStack, radio_bearers
from .connection import ControlConfig, NetworkRrc, PhoneRrc
from .control import ConnectionDriver, Link, Move
from .dual import BearerPath, Follower
from .rrc import (A2_IDENTITY, NrCell, cell_group, choose, enum_number, read_channel, read_message, rrc_message,
                  rsrp_dbm, rsrp_index, watch_config)
from .tables import l3_tables

__all__ = ["ScgNetwork", "ScgPhone"]

_GROUPS = ("master", "secondary")                                     # by cellGroupId
_CAUSES = {"T310": "t310-Expiry", "random access": "randomAccessProblem", "RLC": "rlc-MaxNumRetx",
           "T304": "synchReconfigFailureSCG"}


def _deep(depth: int, value: dict) -> dict:
    """``value`` as the extension number ``depth`` of a message."""
    for _ in range(depth):
        value = {"nonCriticalExtension": value}
    return value


def _second_group(message: dict) -> dict | None:
    """mrdc-SecondaryCellGroupConfig of an RRCReconfiguration."""
    for _ in range(3):
        message = message.get("nonCriticalExtension", {})
    return message.get("mrdc-SecondaryCellGroupConfig")


# -------------------------------------------------------- the ways of the bearers
def way_config(rows, recover: bool = False) -> dict:
    """RadioBearerConfig that changes the ways of data radio bearers.
    ``rows``: (bearer, :class:`BearerPath`) pairs, where the mode
    ``"master"`` takes the second way away; ``recover``: PDCP sends again
    what was not confirmed (recoverPDCP, bearers with RLC AM)."""
    out = []
    for b, path in rows:
        p: dict = {"t-Reordering": choose(path.t_reordering, "PDCP-Config", "t-Reordering")}
        if path.mode != "master":
            of = ("PDCP-Config", "moreThanOneRLC", "ul-DataSplitThreshold")
            p["moreThanOneRLC"] = {"primaryPath": {"cellGroup": _GROUPS.index(path.primary)},
                                   "ul-DataSplitThreshold": choose(path.threshold, *of),
                                   "pdcp-Duplication": path.mode == "duplicate"}
        if not b.ciphered:
            p["cipheringDisabled"] = "true"
        out.append({"drb-Identity": b.identity, "pdcp-Config": p,
                    **({"recoverPDCP": "true"} if recover and b.rlc.mode == "AM" else {})})
    return {"drb-ToAddModList": out}


def read_ways(config: dict) -> dict:
    """Name of a bearer -> its :class:`BearerPath` as a RadioBearerConfig
    gives it; the inverse of :func:`way_config`."""
    out = {}
    for x in config.get("drb-ToAddModList", ()):
        p = x.get("pdcp-Config")
        if p is None:
            continue
        m, wait = p.get("moreThanOneRLC"), enum_number(p["t-Reordering"])
        out[f"DRB{x['drb-Identity']}"] = BearerPath("master", t_reordering=wait) if m is None else BearerPath(
            "duplicate" if m.get("pdcp-Duplication") else "split", _GROUPS[m["primaryPath"]["cellGroup"]],
            enum_number(m.get("ul-DataSplitThreshold", "infinity")), t_reordering=wait)
    return out


# ------------------------------------------------------------------------- the phone
class ScgPhone(PhoneRrc):
    """The phone's end. ``bearers``: the data bearers that it has with the
    master node.

    ``state`` is ``"alone"`` (only the master node), ``"connected"`` (to a
    second base station) or ``"failed"`` (the radio link to it is lost, and
    the network has not yet said what follows); ``procedure`` is
    ``"addition"`` or ``"change"`` until the phone has reached the cell, or
    None; ``failures`` lists (time, cause)."""
    index = 1                                                         # servCellIndex of the PSCell
    handlers = {"rrcReconfiguration": "_reconfigure"}

    def __init__(self, link, config: ControlConfig, bearers, rng):
        super().__init__(link, config, None, 0, b"", rng)
        self.state = "alone"
        self.bearers = {b.name: b for b in bearers}
        self._stored: dict | None = None                              # what the master node wants to have measured
        self._last: tuple = (0.0, None)                               # last command: its time, the cell before

    @property
    def _active(self) -> bool:
        return self.state != "failed"

    def measure(self, levels: dict):
        self._levels = levels
        super().measure(levels)

    # -- messages ----------------------------------------------------------------
    def _reconfigure(self, v, transaction):
        """RRCReconfiguration of the master node. One of the secondary node
        may be inside (Clause 5.3.5.3)."""
        group = _second_group(v)

        def done():
            answer = {}
            if group is not None and "release" in group:
                self._let_go(v.get("radioBearerConfig", {}))
            if "measConfig" in v:
                self._measure_from_now(v["measConfig"])
            if group is not None and "setup" in group:
                inside = group["setup"]["mrdc-SecondaryCellGroup"]["nr-SCG"]
                self._take(v.get("radioBearerConfig", {}), inside["criticalExtensions"]["rrcReconfiguration"])
                answer = _deep(2, {"scg-Response": {"nr-SCG-Response": {
                    "rrc-TransactionIdentifier": inside["rrc-TransactionIdentifier"],
                    "criticalExtensions": {"rrcReconfigurationComplete": {}}}}})
            self._send("rrcReconfigurationComplete", answer, transaction)

        self._process("reconfiguration" if group is None else "secondary", done)

    def _take(self, config: dict, v: dict):
        """Reconfiguration with sync of the secondary cell group (Clause
        5.3.5.5.2): the first cell, or another one. The times until the
        random access are those of TS 38.133 Clauses 8.9.2 and 8.11 for a
        cell that the phone has measured before."""
        group = v["secondaryCellGroup"]
        sync = group["spCellConfig"]["reconfigurationWithSync"]
        target = NrCell.read_common(sync["spCellConfigCommon"])
        kind, now = "addition" if self.state == "alone" else "change", self.link.now
        self._last = now, self.cell if kind == "change" else None
        self.stop()
        self.link.leaves(kind, target.pci)
        self.link.detach()
        self.c_rnti, self.cell = sync["newUE-Identity"], target
        if kind == "addition":
            self._stored, self.measurements = self.measurements, None
            ways = read_ways(config)
            for row in group["rlc-BearerToAddModList"]:
                b = self.bearers[f"DRB{row['servedRadioBearer']['drb-Identity']}"]
                self.link.add("UL", read_channel(replace(b), row), ways[b.name])
        else:
            self.link.interrupt("UL")
        self._apply({}, group)
        self._since, self._reported = {}, {}
        self._measure_from_now(v["measConfig"])
        self.procedure = kind
        self.start("T304", enum_number(sync["t304"]), lambda: self.fail("T304"))
        t, preamble = l3_tables()["mobility_ms"]["secondary"], self._own_preamble(sync)
        work = t["add"][int(target.fc > 24e9)] if kind == "addition" else t["change"]
        self.start("join", self.cfg.phone * (1e-3 * (work + t["margin"]) + target.ssb_period),
                   lambda: self.link.join(target, preamble))

    def arrived(self):
        """The random access succeeded: the second way is open."""
        if self.procedure:
            self.stop("T304")
            self.procedure = None
            self._enter("connected")
            self.link.go_on("UL")

    def _let_go(self, config: dict):
        """Release of the secondary cell group (Clauses 5.3.5.4 and
        5.3.5.10)."""
        self.stop()
        self.procedure = None
        self.link.detach()
        self.link.sleep(None)
        self.link.drop("UL", read_ways(config))
        self.cell = self.c_rnti = None
        self.measurements, self._since, self._reported = self._stored, {}, {}
        self._enter("alone")

    # -- failures ------------------------------------------------------------------
    def access_problem(self):
        self.fail("random access")

    def fail(self, cause: str):
        """The radio link to the second base station has failed (Clause
        5.3.10.3), or the phone did not reach it in time (Clause 5.3.5.8.3):
        stop to use it and tell the master node (Clause 5.7.3)."""
        if self.state != "connected" and not self.procedure:
            return
        now, (since, before) = self.link.now, self._last
        self.failures.append((now, cause))
        self.stop()
        self.procedure = None
        self.link.detach()
        self.link.interrupt("UL", recover=False)                      # what is lost waits for the next command
        self._enter("failed")
        report = {"failureType": _CAUSES[cause],
                  "measResultSCG-Failure": {"measResultPerMOList": self._heard_now()},
                  "failedPSCellId-r17": self._name(self.cell),
                  "timeSCGFailure-r17": min(int((now - since) / 0.1), 1023)}
        if before is not None:
            report["previousPSCellId-r17"] = self._name(before)
        self._send("scgFailureInformation", {"failureReportSCG": report})

    @staticmethod
    def _name(cell: NrCell) -> dict:
        return {"physCellId-r17": cell.pci, "carrierFreq-r17": cell.arfcn_dl}

    def _heard_now(self) -> list:
        """MeasResultList2NR: what the phone hears on every carrier that the
        secondary node wants to have measured (Clause 5.7.3.4)."""
        out = []
        for x in self.measurements["objects"].values():
            here = [p for p in self._levels if self.link.carrier(p) == x["arfcn"]]
            row = {"ssbFrequency": x["arfcn"]}
            if self.cell.pci in here:
                row["measResultServingCell"] = self._result(self.cell.pci)
            near = self._best([p for p in here if p != self.cell.pci], 8)
            if near:
                row["measResultNeighCellListNR"] = near
            out.append(row)
        return out

    # -- measurements ----------------------------------------------------------------
    def _results(self, i: int, cells: list, most: int) -> dict:
        if self.cell is not None:
            return super()._results(i, cells, most)
        return {"measResults": {
            "measId": i, "measResultServingMOList": [{"servCellId": 0, "measResultServingCell": self.link.anchor()}],
            "measResultNeighCells": {"measResultListNR": self._best(cells, most)}}}

    def _report(self, i: int, cells: list, most: int):
        """A MeasurementReport for the secondary node is packed into a message
        to the master node (Clause 5.5.5.3)."""
        value = self._results(i, cells, most)
        if self.cell is None:
            return self._send("measurementReport", value)
        self._send("ulInformationTransferMRDC",
                   {"ul-DCCH-MessageNR": rrc_message("UL-DCCH", "measurementReport", value)})


# ----------------------------------------------------------------------- the network
class ScgNetwork(NetworkRrc):
    """The network's end, which speaks for both base stations.
    ``bearers``: the data bearers of the phone.

    ``state`` is ``"alone"`` or ``"connected"`` (the phone has the
    configuration of a second base station); ``procedure`` is ``"addition"``,
    ``"change"``, ``"release"`` or None; ``failures`` lists (time,
    failureType) of what the phone reported."""
    handlers = {"rrcReconfigurationComplete": "_reconfigured", "measurementReport": "_report",
                "ulInformationTransferMRDC": "_passed_on", "scgFailureInformation": "_failure"}

    def __init__(self, link, config: ControlConfig, bearers):
        super().__init__(link, config, bearers, 0, b"")
        self.state = "alone"
        self.failures: list = []
        self._watch: dict = {}                                        # the measConfig of the master node
        self._ways: dict = {}                                         # name of a bearer -> BearerPath

    def begin(self):
        """Tell the phone what to look for (event A4)."""
        c = self.cfg
        self._watch = watch_config(self.link.all_cells(), c.a4_dbm, c.hysteresis_db, c.ttt, c.filter_k)
        self._send("rrcReconfiguration", {"measConfig": self._watch}, self._transaction())

    # -- reports ---------------------------------------------------------------------
    def _passed_on(self, v, _):
        """A message for the secondary node."""
        name, value, transaction = read_message("UL-DCCH", v["ul-DCCH-MessageNR"])
        if name == "measurementReport":
            self._report(value, transaction)

    def _report(self, v, _):
        """MeasurementReport: a first cell, a better one, or one that is too
        weak."""
        r = v["measResults"]
        near = r.get("measResultNeighCells", {}).get("measResultListNR", [])
        self._hear(near + [s["measResultServingCell"] for s in r["measResultServingMOList"]])
        if r["measId"] % 2 == 0 or self.procedure:
            return
        if r["measId"] == A2_IDENTITY:
            return self.release()
        self._choose([x["physCellId"] for x in near])

    def _choose(self, pcis: list) -> bool:
        """Go to one of these cells, best first."""
        own = None if self.cell is None else self.cell.pci
        cells = [c for c in map(self.link.cell, pcis) if c is not None and c.pci != own and self.link.admits(c)]
        if cells:
            self.link.choose(cells, self.prepare)
        return bool(cells)

    # -- addition and change ------------------------------------------------------------
    def prepare(self, target: NrCell) -> bool:
        """Ask a cell to become the second one of the phone, or to replace
        it. Returns False when this is not possible now."""
        if self.procedure or not self.link.admits(target):
            return False
        self.procedure, self.target = "addition" if self.state == "alone" else "change", target
        self._work(self.cfg.preparation, lambda: self._command(target))
        return True

    def _command(self, target: NrCell):
        """RRCReconfiguration with the configuration of the secondary cell
        group (TS 37.340 Clauses 10.2.2, 10.3.2 and 10.5.2)."""
        c, first = self.cfg, self.state == "alone"
        (rnti, sync), number = self._sync(target), self._transaction()
        if first:
            rows = self.link.plan()
            config = way_config(rows)
            group = cell_group([b for b, _ in rows], replace(c.mac, data_inactivity_timer=math.inf), c.drx, sync, c.rlf,
                               secondary=True)
        else:
            rows = [b for b in self.plan if b.lcid in self.link.stack.rlc["DL"]]
            config = {"drb-ToAddModList": [{"drb-Identity": b.identity, "recoverPDCP": "true"} for b in rows
                                           if b.rlc.mode == "AM"]}
            group = cell_group(sync=sync, secondary=True)
            group["rlc-BearerToAddModList"] = [{"logicalChannelIdentity": b.lcid, "reestablishRLC": "true"}
                                               for b in rows]
        inside = {"secondaryCellGroup": group, "measConfig": self._measurements(target, c.a2_dbm)}
        value: dict = _deep(3, {"mrdc-SecondaryCellGroupConfig": {"setup": {"mrdc-SecondaryCellGroup": {"nr-SCG": {
            "rrc-TransactionIdentifier": number, "criticalExtensions": {"rrcReconfiguration": inside}}}}}})
        if config.get("drb-ToAddModList"):
            value["radioBearerConfig"] = config
        if first:                                                     # the secondary node decides from now on
            value["measConfig"] = {"measIdToRemoveList": [x["measId"] for x in self._watch["measIdToAddModList"]]}
            self._ways = read_ways(config)                            # the values as they travel in the message
            for b, _ in rows:
                self.link.add("DL", b, self._ways[b.name])
            self.state = "connected"
        else:
            self.link.hold()
        self._ordered, self._target = number, (target, rnti)
        self._send("rrcReconfiguration", value, number)
        self.start("T304", c.t304 + 0.1, self.link.settled)           # the preamble is free again

    def _reconfigured(self, v, transaction):
        """RRCReconfigurationComplete: the phone does what the last command
        said."""
        if transaction != self._ordered:
            return
        self._ordered = None
        if self.procedure == "release":
            self.link.silence()
            self.link.stack.quiet()
            self.link.drop("DL", self._ways)
            self.state, self.cell, self.c_rnti, self.procedure = "alone", None, None, None
        elif self._target is None:                                    # it is there already
            self.procedure = None
        else:
            self._left()

    def _left(self):
        """The phone does not listen to its old cell any more."""
        self.stop("patience")
        if self.link.served is not None:
            self.link.silence()
            self.link.interrupt("DL")

    def arrives(self):
        """The phone reached the cell, which serves it from now on."""
        if self._target is None:
            return
        self._left()
        (self.cell, self.c_rnti), self._target = self._target, None
        if self._ordered is None:
            self.procedure = None
        self.link.serve(self.cell)
        self.link.go_on("DL")

    # -- the end -------------------------------------------------------------------------
    def release(self):
        """Go on without a second base station (TS 37.340 Clause 10.4.2)."""
        if self.state == "alone" or self.procedure:
            return

        def order():
            rows = [(b, BearerPath("master", t_reordering=b.pdcp.t_reordering)) for b in self.plan
                    if b.lcid in self.link.stack.rlc["DL"]]
            value = _deep(3, {"mrdc-SecondaryCellGroupConfig": {"release": None}})
            value["radioBearerConfig"] = config = way_config(rows, recover=True)
            self._ways = read_ways(config)                            # the values as they travel in the message
            value["measConfig"] = {"measIdToAddModList": self._watch["measIdToAddModList"]}
            self._ordered = self._transaction()
            self.link.hold()
            self._send("rrcReconfiguration", value, self._ordered)

        self.procedure = "release"
        self._work(self.cfg.network, order)

    def unreachable(self, out: bool = True):
        """The secondary node does not reach the phone any more, or again."""
        self.stop("patience")
        if out and self.cfg.patience < math.inf:
            self.start("patience", self.cfg.patience, self.release)

    def exhausted(self):
        """RLC gave up: start the radio link again in the same cell."""
        if self.state == "connected":
            self.prepare(self.cell)

    def _failure(self, v, _):
        """SCGFailureInformation: go on with the best cell that the phone
        hears, or without a second base station (TS 37.340 Clause 7.7). The
        cell that failed comes last, because what the phone measured of it
        may be old. A command that is already in work or on its way does the
        same."""
        r = v["failureReportSCG"]
        self.failures.append((self.link.now, r["failureType"]))
        self._left()
        if self._ordered is not None or (self.procedure and self._target is None):
            return
        self.procedure = self._target = None
        rows = r.get("measResultSCG-Failure", {}).get("measResultPerMOList", [])
        heard = [x for row in rows for x in (row.get("measResultServingCell"),
                                             *row.get("measResultNeighCellListNR", ())) if x is not None]
        self._hear(heard)
        good = {p: self.heard[p][0] for p in (x["physCellId"] for x in heard)
                if p in self.heard and rsrp_dbm(self.heard[p][0]) > self.cfg.a4_dbm}
        failed = r.get("failedPSCellId-r17", {}).get("physCellId-r17")
        lost, self.cell = self.cell, None                             # the old cell may be the only one
        if not self._choose(sorted(good, key=lambda p: (p == failed, -good[p]))):
            self.cell = lost
            self.release()


# ------------------------------------------------------------------------- the radio
class ScgLink(Link):
    """The two ends of the control of a second base station, its radio, and
    the signalling bearer of the master node."""

    def __init__(self, driver: "ScgDriver", u: int, bearers, tmsi: int, k_amf: bytes):
        super().__init__(driver, u, bearers, tmsi, k_amf)
        self.over, self.pair = driver.leader, driver.pair
        self.states = [(0.0, "alone")]
        driver.at(0.0, self.network.begin)

    def _ends(self, bearers, tmsi, k_amf):
        plan = radio_bearers(self.driver.bearers)
        return ScgPhone(self, self.cfg, plan, self.rng), ScgNetwork(self, self.cfg, plan)

    def _camp(self):
        """The phone always is connected to the master node."""

    def _missing(self):
        """The phone reports a lost radio link itself."""

    def entered(self, side: str, state: str):
        if side == "UL" and state != self.states[-1][1]:
            self.states.append((self.now, state))

    def leaves(self, kind: str, target: int | None):
        c = self.phone.cell
        self.moves.append(Move(self.u, kind, None if c is None else c.pci, target, self.now))

    def all_cells(self) -> list:
        return [c.cell for c in self.driver.cells]

    def anchor(self) -> dict:
        """MeasResultNR of the master node's cell, as far as its radio has
        levels."""
        r, out = self.pair.master, {"measResult": {"cellResults": {}}}
        if getattr(r, "level", None) is not None:
            c = int(self.over.group[self.u])
            out = {"physCellId": r.cells[c].pci, "measResult": {"cellResults": {"resultsSSB-Cell": {
                "rsrp": rsrp_index(r.level(self.u, c))}}}}
        return out

    # -- the bearers -----------------------------------------------------------------
    def plan(self) -> list:
        return self.pair.plan()

    def add(self, end: str, b, path: BearerPath):
        """One end of a bearer gets a second way, which is not open yet."""
        who = self.phone if end == "UL" else self.network
        self.pair.add(self.u, end, b, path, lambda *_: self.after(0.0, who.exhausted), ready=False)

    def drop(self, end: str, paths: dict):
        self.pair.drop(self.u, end, paths)

    def interrupt(self, end: str, recover: bool = True):
        self.pair.interrupt(self.u, end, recover)

    def hold(self):
        self.pair.hold(self.u)

    def go_on(self, end: str):
        self.pair.go_on(self.u, end)


class ScgDriver(Follower, ConnectionDriver):
    """The protocol stacks at the secondary nodes, for phones that get one
    of their cells when it is good enough."""
    link_type = ScgLink

    def _make_stack(self, u, mac, sdap):
        return UserStack(self.leader.bearers, None, mac, connect=False, element=lambda *a: self.links[u].element(*a))

    def attach(self, radio) -> dict:
        side = super().attach(radio)
        if not hasattr(radio, "level"):
            self.at(0.0, self._look)
        return side

    def _look(self, k: int = 0):
        """Every 10 ms in a radio without a channel: a phone that hears its
        cell hears it with the same level."""
        for link in self.links:
            here = self.radio.reaches(link.u)
            if link.tuned is not None:
                link.phone.monitor(not here, here)
            if k % 4 == 0:
                link.phone.measure({c.cell.pci: -80.0 for c in self.cells if here})
        self.at(self.now + 0.010, lambda: self._look(k + 1))
