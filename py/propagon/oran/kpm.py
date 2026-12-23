"""The measurement model of the E2 interface, E2SM-KPM v06.00 (ETSI TS 104
300 V6.0.0): what a controller asks for, and what a base station reports.

The controller describes what it wants with a :class:`KpmAction` and reads
the answers with :func:`read_reports`; the base station's side is
:class:`KpmModel`, which takes the values from a
:class:`propagon.stack.Meter`. All six report styles are there: a whole cell
(1), one phone (2), phones that meet a condition per measurement (3) or one
for all (4), a list of phones (5), and several of these in one (255).

What the standard leaves open: the subcounters that KPM has no label for,
such as the cause of a connection, stay in the name of the measurement; a
measurement without a cell is taken over all cells of the base station; a
phone belongs to the cell in which it is at the end of a granularity period.
Refused: ``min``, ``max`` and ``avg`` labels, ranges of labels, bins other
than those of the function definition, and conditions on RSRQ, CQI, the
uplink RSRP or the aggregate bit rate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..stack.meter import measurements
from ..stack.rrc import rsrp_dbm, rsrp_index
from ..stack.slices import Slice
from .common import (Refused, _Identity, cell_id, phone_id, read_cell_id, read_phone_id, read_slice, read_time, reader,
                     slice_id, time_stamp)
from .e2node import NodeAction, NodeSubscription, ServiceModel
from .messages import e2sm_decode, e2sm_encode

__all__ = ["Condition", "KpmAction", "KpmJobs", "KpmModel", "KpmReport", "Label", "kpm_trigger", "read_reports"]

_TESTS = {"=": "equal", ">": "greaterthan", "<": "lessthan", "present": "present"}
_READ = {v: k for k, v in _TESTS.items()}
# measurements whose last part is a subcounter with a label of its own: name -> (name in KPM, label)
_SUB = {**{f"TB.{x}.1": (f"TB.{x}", "layerMU-MIMO") for x in ("TotNbrDl", "ErrTotNbrDl", "TotNbrUl", "ErrTotNbrUl")},
        **{f"L1M.DL-SS-{x}.SSB": (f"L1M.DL-SS-{x}", "ssbIndex") for x in ("RSRP", "SINR")}}
_WHOLE = {v[0]: k for k, v in _SUB.items()}


@dataclass(frozen=True)
class Label:
    """Which part of a measurement. ``slice``: of one network slice, or of
    all slices of a service type (a whole number); ``five_qi``: of the flows
    with this 5QI; ``bins``: the bins of a distribution, up to three
    numbers; ``total``: everything since the start of the subscription, not
    only since the last value."""
    slice: Slice | int | None = None
    five_qi: int | None = None
    bins: tuple | None = None
    total: bool = False

    def __repr__(self) -> str:
        return f"Label({', '.join(f'{k}={v}' for k, v in vars(self).items() if v not in (None, False))})"


@dataclass(frozen=True)
class Condition:
    """A condition for phones. ``what``: ``"rsrp"`` (the last reported level
    of the serving cell, ``value`` in dBm), ``"5qi"``, ``"slice"``
    (:class:`Slice` or service type) or ``"gbr"`` (a flow with a guaranteed
    bit rate); ``test``: ``"="``, ``">"``, ``"<"`` or ``"present"``;
    ``or_next``: it is enough when this condition or the next one is met,
    otherwise both have to be. A phone has a 5QI or a slice as soon as it has
    had data there; ``present`` is true for every phone, except that
    ``"gbr"`` has no other test and is true for phones with such a flow."""
    what: str = "5qi"
    test: str = "present"
    value: object = None
    or_next: bool = False


def _listed(x) -> tuple:
    return tuple(x) if isinstance(x, (list, tuple)) else (x,)


@dataclass
class KpmAction:
    """What a controller wants to know: a KPM action definition.

    Parameters
    ----------
    measurements:
        Names (see :func:`propagon.stack.measurements`), or a dict: name ->
        :class:`Label` or a list of them.
    granularity: float
        There is one value for every period of this length (s, whole
        milliseconds).
    cell: int, optional
        36-bit identity of the cell. Default: all cells of the base station.
    phones: int or list, optional
        One phone (style 2) or several (style 5); default: the cell as a
        whole (style 1).
    where: list or dict, optional
        Only phones that meet these conditions, one after the other: a list
        of :class:`Condition` for all measurements (style 4), or a dict with
        a list for every measurement (style 3).
    only: dict, optional
        Name -> list of (test, value), all of which a value has to pass to be
        reported, for example ``{"RRU.PrbDl": [(">", 80)]}``; with a third
        entry True this test or the next one is enough. A report without any
        value is not sent. Not with style 3.
    """
    measurements: object
    granularity: float = 0.1
    cell: int | None = None
    phones: object = None
    where: object = None
    only: dict = field(default_factory=dict)

    def __post_init__(self):
        m = self.measurements
        m = m if isinstance(m, dict) else dict.fromkeys([m] if isinstance(m, str) else m, Label())
        self.measurements = {k: _listed(v or Label()) for k, v in m.items()}
        if isinstance(self.phones, (list, tuple, set, range)):
            self.phones = tuple(self.phones)
            if len(self.phones) == 1:
                self.phones = self.phones[0]
        if self.where is not None and self.phones is not None:
            raise ValueError("either name the phones or give a condition for them")
        if isinstance(self.where, dict):
            self.where = {k: _listed(v) for k, v in self.where.items()}
        elif self.where is not None:
            self.where = _listed(self.where)
        self.only = {k: tuple((*r, False)[:3] for r in v) for k, v in self.only.items()}
        if self.style == 3 and (self.only or set(self.where) != set(self.measurements)):
            raise ValueError("every measurement needs conditions of its own, and there is no reporting condition")

    @property
    def style(self) -> int:
        """The report style (Clause 7.4.1)."""
        if self.where is not None:
            return 3 if isinstance(self.where, dict) else 4
        return 1 if self.phones is None else 5 if isinstance(self.phones, tuple) else 2

    @property
    def keys(self) -> list:
        """(name, :class:`Label`) of the values, in the order of a record."""
        return [(n, x) for n, labels in self.measurements.items() for x in labels]

    # -- as an element of the service model -------------------------------------
    def element(self) -> dict:
        """The E2SM-KPM-ActionDefinition."""
        g, style = round(1e3 * self.granularity), self.style
        cell = {} if self.cell is None else {"cellGlobalID": _cell(self.cell)}
        if style == 3:
            rows = []
            for name, labels in self.measurements.items():
                for x in labels:
                    cond = [{"matchingCondChoice": {"measLabel": _label(name, x)}}] + [
                        {"matchingCondChoice": {"testCondInfo": _test(c)}, **_or(c.or_next)}
                        for c in self.where[name]]
                    rows.append({"measType": _name(name), "matchingCond": cond})
            what = {"measCondList": rows, "granulPeriod": g, **cell}
        else:
            what = {"measInfoList": self._list(), "granulPeriod": g, **cell}
            if style == 2:
                what = {"ueID": phone_id(self.phones), "subscriptInfo": what}
            elif style == 4:
                what = {"matchingUeCondList": [{"testCondInfo": _test(c), **_or(c.or_next)} for c in self.where],
                        "subscriptionInfo": what}
            elif style == 5:
                what = {"matchingUEidList": [{"ueID": phone_id(u)} for u in self.phones], "subscriptionInfo": what}
        return {"ric-Style-Type": style, "actionDefinition-formats": {f"actionDefinition-Format{style}": what}}

    def _list(self) -> list:
        return [{"measType": _name(n), "labelInfoList": [{"measLabel": _label(n, x)} for x in labels],
                 **({"matchCondReportList": [{"measValueReportCond": {"testExpr": _TESTS[t], "testValue": _number(v)},
                                              **_or(o)} for t, v, o in self.only[n]]} if n in self.only else {})}
                for n, labels in self.measurements.items()]

    def encode(self) -> bytes:
        """The action definition as bytes."""
        return e2sm_encode("E2SM-KPM-ActionDefinition", self.element())

    @classmethod
    def read(cls, v: dict) -> "KpmAction":
        """From a decoded E2SM-KPM-ActionDefinition."""
        (name, f), = v["actionDefinition-formats"].items()
        style = int(name.rsplit("Format", 1)[1])
        if style != v["ric-Style-Type"] or not 1 <= style <= 5:
            raise Refused("action-not-supported")
        info = f if style in (1, 3) else f["subscriptInfo" if style == 2 else "subscriptionInfo"]
        cell = read_cell_id(info["cellGlobalID"]) if "cellGlobalID" in info else None
        what, only, where, phones = {}, {}, None, None
        if "distMeasBinRangeInfo" in info:
            raise Refused("action-not-supported")
        if style == 3:
            where = {}
            for row in info["measCondList"]:
                labels = [c["matchingCondChoice"]["measLabel"] for c in row["matchingCond"]
                          if "measLabel" in c["matchingCondChoice"]]
                key, x = _read_label(_read_name(row["measType"]), {k: a for v in labels for k, a in v.items()})
                if key in what or "binRangeDef" in row:
                    raise Refused("action-not-supported")
                what[key] = (x,)
                where[key] = tuple(_read_test(c["matchingCondChoice"]["testCondInfo"], c) for c in row["matchingCond"]
                                   if "testCondInfo" in c["matchingCondChoice"])
        else:
            for row in info["measInfoList"]:
                for lab in row["labelInfoList"]:
                    key, x = _read_label(_read_name(row["measType"]), lab["measLabel"])
                    what[key] = (*what.get(key, ()), x)
                if "matchCondReportList" in row:
                    only[key] = _read_only(row["matchCondReportList"])
        if style == 2:
            phones = read_phone_id(f["ueID"])
        elif style == 4:
            where = tuple(_read_test(c["testCondInfo"], c) for c in f["matchingUeCondList"])
        elif style == 5:
            phones = tuple(read_phone_id(x["ueID"]) for x in f["matchingUEidList"])
        return cls(what, info["granulPeriod"] / 1e3, cell, phones, where, only)

    @classmethod
    @reader
    def decode(cls, data: bytes) -> "KpmAction | KpmJobs":
        """From bytes; an integrated report (style 255) gives
        :class:`KpmJobs`."""
        v = e2sm_decode("E2SM-KPM-ActionDefinition", data)
        return KpmJobs.read(v) if v["ric-Style-Type"] == 255 else cls.read(v)


@dataclass
class KpmJobs:
    """Several actions in one (style 255): the base station accepts all of
    them or none. ``jobs``: identity (from 1) -> :class:`KpmAction`;
    ``single``: their reports come in one message."""
    jobs: dict
    single: bool = True

    def encode(self) -> bytes:
        """The action definition as bytes."""
        return e2sm_encode("E2SM-KPM-ActionDefinition", {"ric-Style-Type": 255, "actionDefinition-formats": {
            "actionDefinition-Format255": {
                "multiReportActionDefinitionList": [{"jobID": i, "jobActionDefinition": a.element()}
                                                    for i, a in self.jobs.items()],
                "multiReportApproach": "single" if self.single else "multiple"}}})

    @classmethod
    def read(cls, v: dict) -> "KpmJobs":
        """From a decoded E2SM-KPM-ActionDefinition. A job may be the common
        definition with another cell or other phones."""
        f, jobs = v["actionDefinition-formats"]["actionDefinition-Format255"], {}
        for j in f["multiReportActionDefinitionList"]:
            if "jobActionDefinition" in j or "commonActionDefinition" not in f:
                if "jobActionDefinition" not in j:
                    raise Refused("action-not-supported")
                a = KpmAction.read(j["jobActionDefinition"])
            else:
                a = KpmAction.read(f["commonActionDefinition"])
                if "jobCellGlobalID" in j:
                    a.cell = read_cell_id(j["jobCellGlobalID"])
                if "jobUEID" in j:
                    a.phones = read_phone_id(j["jobUEID"])
                if "jobMatchingUEidList" in j:
                    a.phones = tuple(read_phone_id(x["ueID"]) for x in j["jobMatchingUEidList"])
            jobs[j["jobID"]] = a
        return cls(jobs, f["multiReportApproach"] == "single")


def kpm_trigger(period: float) -> bytes:
    """The event trigger definition for a report every ``period`` seconds
    (whole milliseconds)."""
    return e2sm_encode("E2SM-KPM-EventTriggerDefinition", {"eventDefinition-formats": {
        "eventDefinition-Format1": {"reportingPeriod": round(1e3 * period)}}})


# ------------------------------------------------------------------------ the elements
def _or(yes: bool) -> dict:
    return {"logicalOR": "true"} if yes else {}


def _cell(identity: int) -> dict:
    return cell_id(_Identity(identity))


def _name(name: str) -> dict:
    return {"measName": _SUB.get(name, (name,))[0]}


def _read_name(v: dict) -> str:
    """The name in KPM of a MeasurementType, which may be the number from the
    function definition."""
    if "measID" in v:
        names = list(measurements())
        if v["measID"] > len(names):
            raise Refused("action-not-supported")
        return _SUB.get(names[v["measID"] - 1], (names[v["measID"] - 1],))[0]
    return v["measName"]


def _label(name: str, x: Label) -> dict:
    out = {}
    if x.slice is not None:
        out["sliceID"] = slice_id(x.slice)
    if x.five_qi is not None:
        out["fiveQI"] = x.five_qi
    if x.total:
        out["sUM"] = "true"
    if x.bins:
        out.update({f"distBin{d}": int(b) for d, b in zip("XYZ", x.bins)})
    if name in _SUB:
        out[_SUB[name][1]] = 1
    return out or {"noLabel": "true"}


def _read_label(name: str, v: dict) -> tuple[str, Label]:
    """(name of the measurement, label) from the name in KPM and a
    MeasurementLabel."""
    v = dict(v)
    v.pop("noLabel", None)
    if name in _WHOLE:
        name = _WHOLE[name]
        if v.pop(_SUB[name][1], None) != 1:                           # there is one layer and one beam
            raise Refused("action-not-supported")
    m = measurements().get(name.removesuffix("_Filter"))
    x = Label(read_slice(v.pop("sliceID")) if "sliceID" in v else None, v.pop("fiveQI", None),
              tuple(v.pop(f"distBin{d}") for d in "XYZ" if f"distBin{d}" in v) or None, v.pop("sUM", None) == "true")
    bins = len(x.bins or ())
    if v or m is None or bins != len(m.bins) or ((x.slice, x.five_qi) != (None, None) and not m.bearer):
        raise Refused("action-not-supported")
    return name, x


def _number(v) -> dict:
    return {"valueInt": v} if isinstance(v, int) else {"valueReal": float(v)}


def _test(c: Condition) -> dict:
    kind = {"rsrp": "rSRP", "5qi": "fiveQI", "slice": "sNSSAI", "gbr": "gBR"}[c.what]
    out = {"testType": {kind: "true"}, "testExpr": _TESTS[c.test]}
    if c.test != "present":
        if c.what == "slice":
            s = slice_id(c.value)
            out["testValue"] = {"valueOctS": s["sST"] + s.get("sD", b"")}
        else:
            out["testValue"] = _number(rsrp_index(c.value) if c.what == "rsrp" else c.value)
    return out


def _read_test(v: dict, more: dict) -> Condition:
    (kind, _), = v["testType"].items()
    what = {"rSRP": "rsrp", "fiveQI": "5qi", "sNSSAI": "slice", "gBR": "gbr"}.get(kind)
    test, value = _READ.get(v.get("testExpr", "present")), None
    if what is None or test is None or (what in ("slice", "gbr") and test in "<>") or (what == "gbr" and test == "="):
        raise Refused("action-not-supported")
    if test != "present":
        if "testValue" not in v:
            raise Refused("action-not-supported")
        (_, value), = v["testValue"].items()
        if what == "slice":
            if not isinstance(value, bytes) or len(value) not in (1, 4):
                raise Refused("action-not-supported")
            value = read_slice({"sST": value[:1], **({"sD": value[1:]} if len(value) > 1 else {})})
        elif what == "rsrp":
            value = rsrp_dbm(value)
    return Condition(what, test, value, "logicalOR" in more)


def _read_only(rows: list) -> list:
    out = []
    for r in rows:
        c = r["measValueReportCond"]
        (_, value), = c["testValue"].items()
        if c["testExpr"] not in ("equal", "greaterthan", "lessthan") or not isinstance(value, (int, float)):
            raise Refused("action-not-supported")
        out.append((_READ[c["testExpr"]], value, "logicalOR" in r))
    return out


def _passes(test: str, x, value) -> bool:
    return x == value if test == "=" else x > value if test == ">" else x < value


def _chain(results) -> bool:
    """(true or false, is it tied to the next one by "or") from left to
    right."""
    out, by_or = True, False
    for ok, or_next in results:
        out = (out or ok) if by_or else (out and ok)
        by_or = or_next
    return out


# ------------------------------------------------------------------------ the reports
@dataclass
class KpmReport:
    """One report. ``action``: the :class:`KpmAction` that asked for it;
    ``start``: when the collection of its first value began (s);
    ``values``: phone, or None for the cell as a whole -> {(name,
    :class:`Label`): list with one value per granularity period}, where None
    says that there was nothing to report; ``job``: its number in a
    :class:`KpmJobs`. A controller adds ``node``, the identity of the base
    station, and ``cell``, the physical identity of the cell (None: the whole
    base station)."""
    action: KpmAction
    start: float
    values: dict
    job: int | None = None
    node: int | None = None
    cell: int | None = None

    @property
    def end(self) -> float:
        """When the collection of the last value ended (s)."""
        n = max((len(v) for rows in self.values.values() for v in rows.values()), default=0)
        return self.start + n * self.action.granularity

    @property
    def phones(self) -> list:
        """The phones in the report."""
        return [u for u in self.values if u is not None]

    def series(self, name: str, phone: int | None = None, **label) -> list:
        """All values of a measurement, one per granularity period;
        ``label``: the fields of :class:`Label`."""
        return self.values.get(phone, {}).get((name, Label(**label)), [])

    def get(self, name: str, phone: int | None = None, **label):
        """The last value of a measurement, None: nothing to report."""
        v = self.series(name, phone, **label)
        return v[-1] if v else None


def _read_values(rows: list) -> list:
    """Records -> one list per position, None for "no value" and "not
    satisfied"."""
    return [list(c) for c in zip(*([x.get("integer", x.get("real")) for x in r["measRecord"]] for r in rows))]


def _read_format1(v: dict, action: KpmAction) -> dict:
    keys = action.keys
    if "measInfoList" in v:
        keys = [_read_label(_read_name(r["measType"]), x["measLabel"]) for r in v["measInfoList"]
                for x in r["labelInfoList"]]
    return dict(zip(keys, _read_values(v["measData"])))


@reader
def read_reports(action: "KpmAction | KpmJobs", header: bytes, message: bytes) -> list[KpmReport]:
    """The reports in a RIC Indication that ``action`` has asked for."""
    v = e2sm_decode("E2SM-KPM-IndicationHeader", header)["indicationHeader-formats"]["indicationHeader-Format1"]
    start = read_time(v["colletStartTime"])

    def one(m: dict, a: KpmAction, job=None) -> KpmReport:
        (name, f), = m["indicationMessage-formats"].items()
        if name.endswith("1"):
            phone = a.phones if a.style == 2 else None
            return KpmReport(a, start, {phone: _read_format1(f, a)}, job)
        if name.endswith("3"):
            return KpmReport(a, start, {read_phone_id(r["ueID"]): _read_format1(r["measReport"], a)
                                        for r in f["ueMeasReportList"]}, job)
        columns, out = iter(_read_values(f["measData"])), {}
        for key, row in zip(a.keys, f["measCondUEidList"]):
            for x in row.get("matchingUEidList", ()):
                out.setdefault(read_phone_id(x["ueID"]), {})[key] = next(columns)
        return KpmReport(a, start, out, job)

    m = e2sm_decode("E2SM-KPM-IndicationMessage", message)
    if not isinstance(action, KpmJobs):
        return [one(m, action)]
    (name, f), = m["indicationMessage-formats"].items()
    if name.endswith("255"):
        return [one(x["indicationMessage"], action.jobs[x["jobID"]], x["jobID"])
                for x in f["multiReportIndicationMessageList"]]
    return [one(m, action.jobs[m["jobID"]], m["jobID"])]


# --------------------------------------------------------------------- the base station
class _Job:
    """One action at work in a base station: the records of the reporting
    period so far. ``records``: per granularity period {phone or None:
    {key: value}}; in style 3 only the keys whose conditions the phone
    meets."""

    def __init__(self, model: "KpmModel", action: KpmAction, number: int | None):
        self.model, self.action, self.number, self.records = model, action, number, []
        node = model.node
        if action.cell is not None and action.cell not in node.index:
            raise Refused("action-not-supported")
        self.cells = sorted(node.cells) if action.cell is None else [node.index[action.cell]]
        table = measurements()
        self.real = {}
        for name in action.measurements:
            m = table[name.removesuffix("_Filter")]
            if action.style > 1 and not m.phone:
                raise Refused("action-not-supported")
            self.real[name] = m.real

    def take(self, first, a, b):
        """The values between two snapshots of the meter; ``first``: the
        one from the start of the subscription."""
        act, meter = self.action, self.model.node.radio.meter

        def values(user, keys) -> dict:
            return {(n, x): meter.between(first if x.total else a, b, n, self.cells, user, x.slice, x.five_qi, x.bins)
                    for n, x in keys}

        if act.style == 1:
            return self.records.append({None: values(None, act.keys)})
        users = range(meter.driver.n_users) if act.where is not None else _listed(act.phones)
        here = [u for u in users if u < meter.driver.n_users and self.model.node.serves(u) in self.cells]
        out = {}
        for u in here:
            if act.style == 3:
                keys = [k for k in act.keys if self.model.fits(u, act.where[k[0]])]
            else:
                keys = act.keys if act.style != 4 or self.model.fits(u, act.where) else []
            if keys:
                out[u] = values(u, keys)
        self.records.append(out)

    def message(self) -> dict | None:
        """The indication message for the reporting period, None when there
        is nothing to send."""
        records, self.records = self.records, []
        act, any_value = self.action, False

        def item(key, v) -> dict:
            nonlocal any_value
            if v is None:
                return {"noValue": None}
            rules = act.only.get(key[0])
            if rules and not _chain((_passes(test, v, x), or_next) for test, x, or_next in rules):
                return {"notSatisfied": None}
            any_value = True
            return {"real": float(v)} if self.real[key[0]] else {"integer": min(int(v), 0xFFFFFFFF)}

        def format1(u) -> dict:
            out = {"measData": [{"measRecord": [item(k, r.get(u, {}).get(k)) for k in act.keys]} for r in records]}
            if self.model.names:
                out.update(measInfoList=act._list(), granulPeriod=round(1e3 * act.granularity))
            return out

        users = sorted({u for r in records for u in r if u is not None})
        if act.style > 1 and not users:
            return None
        if act.style <= 2:
            out = {"indicationMessage-Format1": format1(act.phones)}
        elif act.style == 3:
            per = {k: [u for u in users if any(k in r.get(u, {}) for r in records)] for k in act.keys}
            rows = act.element()["actionDefinition-formats"]["actionDefinition-Format3"]["measCondList"]
            for row, us in zip(rows, per.values()):
                if us:
                    row["matchingUEidList"] = [{"ueID": self.model.phone(u)} for u in us]
            out = {"indicationMessage-Format2": {
                "measData": [{"measRecord": [item(k, r.get(u, {}).get(k)) for k, us in per.items() for u in us]}
                             for r in records],
                "measCondUEidList": rows, "granulPeriod": round(1e3 * act.granularity)}}
        else:
            out = {"indicationMessage-Format3": {"ueMeasReportList": [
                {"ueID": self.model.phone(u), "measReport": format1(u)} for u in users]}}
        if act.only and not any_value:
            return None
        return {"indicationMessage-formats": out}


class KpmModel(ServiceModel):
    """The function "KPM Monitor" of a base station. ``names``: its reports
    repeat the list of measurements, as most products do; without it they
    are shorter. ``shortest``: the shortest period that it accepts (s)."""
    oid = "1.3.6.1.4.1.53148.1.2.2.2"
    name = "ORAN-E2SM-KPM"
    description = "KPM Monitor"

    def __init__(self, names: bool = True, shortest: float = 0.010):
        self.names, self.shortest = names, shortest

    def phone(self, u: int) -> dict:
        """The identity of a phone in the messages."""
        return phone_id(u, self.node.plmn)

    def definition(self) -> bytes:
        def bins(m) -> dict:
            return {"binRangeDef": {f"binRangeList{d}": [
                {"binIndex": i, "startValue": {"valueInt": a}, "endValue": {"valueInt": b}} for i, (a, b) in x.items()]
                for d, x in zip("XYZ", m.bins)}} if m.bins else {}

        every = [({"measName": _name(n)["measName"], "measID": i + 1, **bins(m)}, m.phone)
                 for i, (n, m) in enumerate(measurements().items())]
        styles = ((1, "E2 Node Measurement", 1), (2, "E2 Node Measurement for a single UE", 1),
                  (3, "Condition-based, UE-level E2 Node Measurement", 2),
                  (4, "Common Condition-based, UE-level Measurement", 3),
                  (5, "E2 Node Measurement for multiple UEs", 3))
        return e2sm_encode("E2SM-KPM-RANfunction-Description", {
            "ranFunction-Name": {"ranFunction-ShortName": self.name, "ranFunction-E2SM-OID": self.oid,
                                 "ranFunction-Description": self.description},
            "ric-EventTriggerStyle-List": [{"ric-EventTriggerStyle-Type": 1, "ric-EventTriggerStyle-Name":
                                            "Periodic Report", "ric-EventTriggerFormat-Type": 1}],
            "ric-ReportStyle-List": [
                {"ric-ReportStyle-Type": i, "ric-ReportStyle-Name": name, "ric-ActionFormat-Type": i,
                 "measInfo-Action-List": [m for m, phone in every if i == 1 or phone],
                 "ric-IndicationHeaderFormat-Type": 1, "ric-IndicationMessageFormat-Type": f} for i, name, f in styles],
            "ric-IntegratedReportStyle-List": [
                {"ric-ReportStyle-Type": 255, "ric-ReportStyle-Name": "Multiple report measurements",
                 "ric-ActionFormat-Type": 255, "ric-IndicationHeaderFormat-Type": 1,
                 "ric-IndicationMessageFormat-Type": 255, "ric-FundamentalLevelReportStyle-List": [
                     {"ric-ReportStyle-Type": i, "jobSpecificActionDefinitionSupport": "true",
                      "jobSpecificCellGlobalIDSupport": "true",
                      **({"jobSpecificUEIDSupport": "true"} if i == 2 else {}),
                      **({"jobSpecificMatchingUEidListSupport": "true"} if i == 5 else {})} for i, _, _ in styles],
                 "ric-SingleReportingApproachSupport": "true", "ric-MultipleReportingApproachSupport": "true",
                 "ric-CommonActionDefinitionSupport": "true"}]})

    def fits(self, u: int, conditions) -> bool:
        """Does a phone meet the conditions?"""
        drv, meter = self.node.driver, self.node.radio.meter
        used = [drv.bearers[k - 4] for k in meter.used(u)]

        def one(c: Condition) -> bool:
            if c.what == "gbr":
                return any(b.qos.gbr for b in used)
            if c.test == "present":
                return True
            if c.what == "slice":
                return any(c.value in (b.slice, b.slice.sst) for b in used)
            if c.what == "5qi":
                return any(_passes(c.test, b.qos.value, c.value) for b in used)
            links = getattr(drv, "links", None)
            network = links[u].network if links else None
            heard = network.heard.get(network.cell.pci) if network and network.cell else None
            return heard is not None and _passes(c.test, heard[0], rsrp_index(c.value))

        return _chain((one(c), c.or_next) for c in conditions)

    # -- subscriptions ------------------------------------------------------------------
    def subscribe(self, s: NodeSubscription) -> dict:
        try:
            period = e2sm_decode("E2SM-KPM-EventTriggerDefinition", s.trigger)["eventDefinition-formats"][
                "eventDefinition-Format1"]["reportingPeriod"] / 1e3
        except (KeyError, ValueError):
            period = 0.0
        if period < self.shortest - 1e-9:
            raise Refused("eventTriggerNotSupported")
        refused, ready = {}, []
        for a in s.actions:
            try:
                ready.append((a, *self._prepare(a, period)))
            except Refused as e:
                refused[a.id] = e
        for a, jobs, single, steps in ready:
            self._begin(s, a, jobs, single, period, steps)
        return refused

    def _prepare(self, a: NodeAction, period: float) -> tuple:
        """(jobs, do their reports come in one message, granularity periods
        in a reporting period) of an action."""
        if a.kind != "report":
            raise Refused("action-not-supported")
        try:
            what = KpmAction.decode(a.definition)
        except (KeyError, ValueError):
            raise Refused("action-not-supported") from None
        jobs = [_Job(self, x, i) for i, x in what.jobs.items()] if isinstance(what, KpmJobs) else [
            _Job(self, what, None)]
        g = jobs[0].action.granularity
        steps = round(period / g)
        if any(j.action.granularity != g for j in jobs) or abs(steps * g - period) > 1e-9 or g < self.shortest - 1e-9:
            raise Refused("action-not-supported")                     # whole numbers of equal granularity periods
        return jobs, isinstance(what, KpmJobs) and what.single, steps

    def _begin(self, s: NodeSubscription, a: NodeAction, jobs: list, single: bool, period: float, steps: int):
        drv, meter = self.node.driver, self.node.radio.meter
        begin, first, last = drv.now, meter.snapshot(), [None]
        last[0] = first

        def collect(k: int):
            if not s.open:
                return
            now = meter.snapshot()
            for j in jobs:
                j.take(first, last[0], now)
            last[0] = now
            if k % steps == 0:
                self._report(s, a, jobs, single, begin + (k // steps - 1) * period)
            drv.at(begin + (k + 1) * period / steps, lambda: collect(k + 1))

        drv.at(begin + period / steps, lambda: collect(1))

    def _report(self, s: NodeSubscription, a: NodeAction, jobs: list, single: bool, start: float):
        header = e2sm_encode("E2SM-KPM-IndicationHeader", {"indicationHeader-formats": {
            "indicationHeader-Format1": {"colletStartTime": time_stamp(start)}}})
        parts = [(j.number, m) for j in jobs if (m := j.message()) is not None]
        if single and parts:
            parts = [(None, {"indicationMessage-formats": {"indicationMessage-Format255": {
                "multiReportIndicationMessageList": [{"jobID": i, "indicationMessage": m} for i, m in parts]}}})]
        for i, m in parts:
            if i is not None:
                m["jobID"] = i
            s.indicate(a.id, header, e2sm_encode("E2SM-KPM-IndicationMessage", m))
