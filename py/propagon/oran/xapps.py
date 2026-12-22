"""Ready-made xApps for a :class:`propagon.oran.Ric`: they collect
measurements, share out load, keep what was promised to network slices, save
energy and follow the operator's wishes for the cells of phones.

They are simple rules with their thresholds as arguments, meant as
references to compare your own xApp with and as examples of how to write
one."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from ..stack.slices import RrmPolicyRatio
from .a1 import Policy, read_cells
from .control import Preference
from .kpm import Condition, Label
from .ric import XApp

__all__ = ["EnergySaver", "LoadBalancer", "Monitor", "SliceAssurance", "TrafficSteering", "share_out"]


class Monitor(XApp):
    """Collects measurements and does nothing else.

    ``measurements``: names or name -> labels as in
    :class:`propagon.oran.KpmAction`, for every cell; ``every``: seconds
    between two values; ``phones``: numbers of phones, or ``"all"`` that are
    connected: values for each of them instead of the whole cell.
    ``reports`` has all :class:`propagon.oran.KpmReport` objects."""

    def __init__(self, measurements, every: float = 1.0, phones=None):
        self.what, self.period, self.of = measurements, every, phones

    def start(self):
        self.reports = []

    def on_node(self, node):
        which = dict(where=[Condition("5qi", "present")]) if self.of == "all" else dict(phones=self.of)
        for c in node.cells:
            self.measure(self.what, self.period, c.pci, **which)

    def on_report(self, report):
        self.reports.append(report)

    def series(self, name: str, cell: int | None = None, phone: int | None = None, **label) -> tuple:
        """(end times in s, values) of a measurement in a cell, or of a
        phone in whatever cell it was; ``label``: fields of
        :class:`propagon.oran.Label`. A missing value is NaN."""
        rows = []
        for r in self.reports:
            if (cell is None or r.cell == cell) and (phone is None or phone in r.phones):
                v = r.series(name, phone, **label)
                g = r.action.granularity
                rows += [(r.start + (i + 1) * g, np.nan if x is None else float(x)) for i, x in enumerate(v)]
        rows.sort(key=lambda x: x[0])
        return tuple(np.array(rows).T) if rows else (np.zeros(0), np.zeros(0))


# --------------------------------------------------------------------------------- slices
def share_out(need: dict, rate: dict, weight: dict | None = None, total: float = 1.0, rule: str = "soft") -> dict:
    """Divide the resources of a cell between slices that need more than
    there is.

    Parameters
    ----------
    need: dict
        Slice -> resources that it needs for its target.
    rate: dict
        Slice -> throughput for one unit of resources.
    weight: dict, optional
        Slice -> importance. Default: all the same.
    total: float
        What there is.
    rule: str
        ``"soft"``: the throughput that is missing in total, weighted, gets
        as small as possible; ``"strict"``: the slices whose targets are met
        in full have the largest total weight, the others get the rest.

    Returns
    -------
    dict
        Slice -> its part of the resources, at most what it needs.
    """
    weight = weight or {}
    order = sorted(need, key=lambda s: -weight.get(s, 1.0) * rate[s])
    if rule == "strict" and sum(need.values()) > total:
        groups = (g for n in range(len(need) + 1) for g in combinations(order, n)
                  if sum(need[s] for s in g) <= total + 1e-12)
        best = max(groups, key=lambda g: (sum(weight.get(s, 1.0) for s in g), -sum(need[s] for s in g)))
        order = [*best, *(s for s in order if s not in best)]
    elif rule not in ("soft", "strict"):
        raise ValueError('rule is "soft" or "strict"')
    out = {}
    for s in order:
        out[s] = min(need[s], total)
        total -= out[s]
    return {s: out[s] for s in need}


class SliceAssurance(XApp):
    """Keeps the guaranteed downlink throughput of network slices, also when
    channels change: it measures how much data a resource block carries for
    every slice and adjusts their guaranteed shares.

    ``targets``: :class:`propagon.stack.Slice` -> bit/s for the whole slice;
    A1 policies of the type ``ORAN_SliceSLATarget_3.0.0`` add targets, a
    maximum and a priority (its inverse is the weight). ``rule``: what to do
    when the resources are not enough, see :func:`share_out`; ``every``:
    length of a control period (s); ``margin``: resources on top of the
    estimate; ``memory``: how many periods it takes the estimate to follow. A
    slice in several cells gets its target in all of them together, divided
    by the number of its active phones."""
    policy_types = ("ORAN_SliceSLATarget_3.0.0",)

    def __init__(self, targets: dict | None = None, rule: str = "soft", every: float = 0.1, margin: float = 0.05,
                 memory: float = 5.0):
        self.targets, self.rule, self.period = dict(targets or {}), rule, every
        self.margin, self.memory = margin, memory

    def start(self):
        self.policies, self._asked = [], {}
        self._rate, self._active, self._got, self._set = {}, {}, {}, {}

    def on_policy(self, policies):
        self.policies = []
        for p in policies:
            v = p.body["sliceSlaObjectives"]
            if set(v) & {"guaDlThptPerSlice", "maxDlThptPerSlice"}:
                self.policies.append(p)
            else:
                self.enforce(p, False, "STATEMENT_NOT_APPLICABLE")
        for node in self.ric.nodes.values():
            self.on_node(node)

    def _goals(self, cell: int) -> dict:
        """Slice -> (target, maximum, weight, policy) in a cell."""
        out = {s: (x, None, 1.0, None) for s, x in self.targets.items()}
        for p in self.policies:
            v, where = p.body["sliceSlaObjectives"], p.body.get("sliceSlaResources", {}).get("cellIdList")
            if where is None or self.cells[cell].identity in read_cells(where):
                top = v.get("maxDlThptPerSlice")
                out[p.slice] = (1e3 * v.get("guaDlThptPerSlice", 0.0), None if top is None else 1e3 * top,
                                1.0 / v.get("dlSlicePriority", 1), p)
        return out

    def on_node(self, node):
        for c in node.cells:
            self._set.pop(c.pci, None)
            slices = [Label(slice=s) for s in self._goals(c.pci)]
            old = self._asked.pop(c.pci, None)
            if old is not None:
                old.cancel(self)
            if slices:
                self._asked[c.pci] = self.measure({
                    "DRB.MacSduTransmittedVolumeDL": slices, "RRU.PrbUsedDl": slices, "DRB.MeanActiveUeDl": slices,
                    "RRU.PrbAvailDl": None}, self.period, c.pci)

    def on_report(self, r):
        goals, cell, all_blocks = self._goals(r.cell), r.cell, r.get("RRU.PrbAvailDl")
        if not all_blocks:
            return
        for s in goals:
            volume, used = r.get("DRB.MacSduTransmittedVolumeDL", slice=s) or 0.0, r.get("RRU.PrbUsedDl", slice=s) or 0
            self._active[cell, s] = 0.1 * (r.get("DRB.MeanActiveUeDl", slice=s) or 0)
            self._got[cell, s] = 1e3 * volume / self.period
            if volume:                                                # the number of blocks is rounded: +-0.5
                x, old = self._got[cell, s], self._rate.get((cell, s))
                low, high = x / (used + 0.5), x / (used - 0.5) if used else np.inf
                self._rate[cell, s] = x / max(used, 0.5) if old is None else (
                    old + (min(max(old, low), high) - old) / self.memory)
        rates = {s: self._rate.get((cell, s)) for s in goals}
        known = [x for x in rates.values() if x]
        if not known:
            return
        rates = {s: x or float(np.mean(known)) for s, x in rates.items()}
        need, most = {}, {}
        for s, (target, top, _, _) in goals.items():
            phones = sum(self._active.get((c, s), 0) for c in self._asked)
            part = (self._active[cell, s] / phones if phones else 1.0) / rates[s] / all_blocks
            need[s] = part * min(target * (1 + self.margin), np.inf if top is None else top)
            most[s] = 1.0 if top is None else min(part * top, 1.0)
        parts = share_out(need, rates, {s: g[2] for s, g in goals.items()}, 1.0, self.rule)
        low = {s: int(100 * x + 1e-9) for s, x in parts.items()}      # whole percent, rounded so that they fit
        for s in sorted(parts, key=lambda s: low[s] - 100 * parts[s]):
            if low[s] < 100 * parts[s] and sum(low.values()) < 100:
                low[s] += 1
        shares = {s: RrmPolicyRatio(low[s], max(low[s], round(100 * most[s]), 1)) for s in goals}
        if shares != self._set.get(cell):
            self._set[cell] = shares
            self.set_shares(cell, shares)
        self._judge(goals)

    def _judge(self, goals: dict):
        """The status of the policies: a slice has its throughput, or it has
        phones without data."""
        for s, (target, _, _, p) in goals.items():
            if p is not None:
                got = sum(v for (_, x), v in self._got.items() if x == s)
                waiting = sum(v for (_, x), v in self._active.items() if x == s)
                self.enforce(p, got >= 0.95 * target or waiting < 0.05)


# ------------------------------------------------------------------------- where phones are
class TrafficSteering(XApp):
    """Follows the operator's wishes for the cells of phones: A1 policies of
    the type ``ORAN_TrafficSteeringPreference_4.0.1`` for a phone or for the
    phones that use a slice. The base stations get them as rules for
    handovers; a connected phone in the wrong cell is sent to a better one
    that it hears with at least ``floor_dbm``. A policy counts as enforced
    while no connected phone is in a cell that it should not use."""
    policy_types = ("ORAN_TrafficSteeringPreference_4.0.1",)

    def __init__(self, floor_dbm: float = -105.0, every: float = 0.5):
        self.floor_dbm, self.period = floor_dbm, every

    def start(self):
        self.policies, self._rules, self._watch = [], {}, {}

    def on_policy(self, policies):
        self.policies = policies
        for node in self.ric.nodes.values():
            self.on_node(node)

    def _wishes(self, p: Policy) -> list:
        """The policy as :class:`Preference` objects with physical cell
        identities that this controller knows. Statements that are not about
        the primary cell are left out: a phone has only this one here."""
        pci = {c.identity: c.pci for c in self.cells.values()}
        rows = [(row, [pci[i] for i in read_cells(row["cellIdList"]) if i in pci]) for row in p.body["tspResources"]]
        return [Preference(row["preference"].lower(), cells, None if p.phone is None else [p.phone], p.slice)
                for row, cells in rows if cells and row.get("primary")]

    def on_node(self, node):
        old = self._rules.pop(node.id, None)
        if old is not None:
            old.cancel(self)
        rules = [x for p in self.policies for x in self._wishes(p)]
        if rules:
            self._rules[node.id] = self.prefer(node.id, *rules)
            if node.id not in self._watch:
                self._watch[node.id] = self.watch_phones(node.id, self.period)
        for p in self.policies:
            if not any(row.get("primary") for row in p.body["tspResources"]):
                self.enforce(p, False, "STATEMENT_NOT_APPLICABLE")
            elif not self._wishes(p):
                self.enforce(p, False)

    def on_lost(self, node):
        self._rules.pop(node.id, None)
        self._watch.pop(node.id, None)

    def on_phones(self, node):
        here, wishes = {c.pci for c in node.cells}, [(p, x) for p in self.policies for x in self._wishes(p)]
        status = {p.id: True for p, _ in wishes}
        for u, at in list(self.phones.items()):
            mine = [(p, x) for p, x in wishes if (x.phones is None or u in x.phones)
                    and (x.slice is None or x.slice in at.slices)]
            cells = sorted((c for c, (level, age) in at.levels.items() if c in self.cells and self.cells[c].on
                            and level >= self.floor_dbm and age < 3 * self.period), key=lambda c: -at.levels[c][0])
            for _, x in mine:
                cells = _sorted(cells, x)
            wrong = {p.id: False for p, x in mine if _bad(at.cell, cells, x)}
            status.update(wrong)
            if wrong and at.cell in here and cells and cells[0] != at.cell:
                self.hand_over(u, cells[0])
        for p, _ in wishes:
            self.enforce(p, status[p.id])


def _sorted(cells: list, x: Preference) -> list:
    """``cells`` in the order of a preference."""
    mine, others = [c for c in cells if c in x.cells], [c for c in cells if c not in x.cells]
    if x.kind == "shall":
        return mine
    if x.kind == "prefer":
        return sorted(mine, key=x.cells.index) + others
    return others + (sorted(mine, key=lambda c: -x.cells.index(c)) if x.kind == "avoid" else [])


def _bad(cell: int, cells: list, x: Preference) -> bool:
    """A phone should not stay in ``cell``."""
    if x.kind == "shall":
        return cell not in x.cells
    if x.kind == "prefer":
        return bool(cells) and cells[0] in x.cells and cell != cells[0]
    return cell in x.cells


class LoadBalancer(XApp):
    """Moves phones from full cells to neighbours with room.

    When the resource blocks of a cell are used above ``high`` for
    ``patience`` seconds and a phone there hears a cell that is used below
    ``low`` with at least ``floor_dbm``, the phone with the best such cell is
    sent there, one per cell and period. With the resource blocks that the
    phone uses, the other cell must stay less used than the full one is now.
    A cell on the same carrier may be weaker than the present one by
    ``margin_db`` at most. So that phones do not come straight back, the xApp
    decides about their next handovers, too: not into a full cell while they
    are fine where they are.

    A1 policies of the type ``ORAN_LoadBalancing_1.0.2`` set the limit for a
    cell and the cells that shall help it. ``every``: length of a period
    (s)."""
    policy_types = ("ORAN_LoadBalancing_1.0.2",)

    def __init__(self, high: float = 0.9, low: float = 0.5, patience: float = 5.0, margin_db: float = 3.0,
                 floor_dbm: float = -105.0, every: float = 1.0):
        self.high, self.low, self.patience, self.margin_db = high, low, patience, margin_db
        self.floor_dbm, self.period = floor_dbm, every

    def start(self):
        self.policies, self.usage, self.parts, self._since = [], {}, {}, {}

    def on_policy(self, policies):
        self.policies = []
        for p in policies:
            if p.body["lbObjectives"]["prbUsgType"] == 1 and p.slice is None:
                self.policies.append(p)
            else:
                self.enforce(p, False, "STATEMENT_NOT_APPLICABLE")

    def on_node(self, node):
        for c in node.cells:
            self.measure("RRU.PrbUsedDl", self.period, c.pci, where=[Condition("5qi", "present")])
            self.measure(["RRU.PrbUsedDl", "RRU.PrbAvailDl"], self.period, c.pci)
        self.watch_phones(node.id, self.period)
        self.ask_handovers(node.id)

    def _policy(self, cell: int) -> Policy | None:
        return next((p for p in self.policies if self.cells[cell].identity in p.cells), None)

    def limit(self, cell: int) -> float:
        """A cell above this use of resource blocks is full (0 to 1)."""
        p = self._policy(cell)
        return self.high if p is None else p.body["lbObjectives"]["targetPrbUsg"] / 100

    def on_report(self, report):
        rows = self.collect(report)
        if rows is None:
            return
        for c, r in rows.items():
            all_blocks = r.get("RRU.PrbAvailDl")
            self.usage[c] = (r.get("RRU.PrbUsedDl") or 0) / all_blocks if all_blocks else 0.0
            self.parts.update({(u, c): r.get("RRU.PrbUsedDl", u) or 0 for u in r.phones})
        busy = set()
        for c in sorted(rows, key=lambda c: -self.usage[c]):
            p = self._policy(c)
            if p is not None:
                self.enforce(p, self.usage[c] <= self.limit(c) + 0.05)
            if self.usage[c] <= self.limit(c):
                self._since.pop(c, None)
            elif self.now - self._since.setdefault(c, self.now) >= self.patience - 1e-9:
                self._relieve(c, busy, None if p is None else {k.pci for k in self.cells.values() if k.identity
                                                               in read_cells(p.body["lbResources"]["cellIdList"])})

    def _relieve(self, cell: int, busy: set, helpers: set | None):
        """Send one phone to a cell that is not ``busy`` with a new one."""
        rows = []
        for u, at in self.phones.items():
            if at.cell != cell or cell not in at.levels:
                continue
            for c, (level, age) in at.levels.items():
                if (c in busy | {cell} or helpers is not None and c not in helpers or c not in self.cells
                        or not self.cells[c].on or level < self.floor_dbm or age > 2 * self.period + 0.5):
                    continue
                there, more = self.usage.get(c, 0.0), level - at.levels[cell][0]
                if (there < min(self.low, self.limit(c))
                        and there + self.parts.get((u, cell), 0) / self.cells[c].prbs < self.usage[cell] - 0.05
                        and (self.cells[c].carrier != self.cells[cell].carrier or more >= -self.margin_db)):
                    rows.append((more, u, c))
        if rows:
            _, u, c = max(rows)
            if self.hand_over(u, c).outcome == "pending":
                busy.add(c)

    def on_handover(self, phone, cell, candidates):
        at = self.phones.get(phone)
        here = at.levels.get(cell, (None,))[0] if at else None
        for c, level in candidates:
            full = self.usage.get(c, 0.0) > min(self.limit(c), self.high) and self.usage.get(cell, 0.0) < self.high
            weak = here is None or here < self.floor_dbm or (
                self.cells[c].carrier == self.cells[cell].carrier and level > here + self.margin_db + 3.0)
            if not full or weak:
                return c
        return False if candidates else None


# --------------------------------------------------------------------------------- energy
class EnergySaver(XApp):
    """Switches cells off while others can carry their load.

    A cell goes to sleep when it has used less than ``sleep_below`` of its
    resource blocks for ``patience`` seconds, all its phones hear another
    cell that is on with at least ``floor_dbm``, and all its neighbours stay
    below ``wake_above`` with the additional load. As soon as a cell is used
    above ``wake_above``, a neighbour is switched on again and then stays on
    for ``stay_on`` seconds. Neighbours are the cells of the same base
    station and those that phones have heard together.

    ``coverage``: physical cell identities that never sleep, because phones
    without a connection need them; default: the cells on the lowest carrier,
    and all cells when there is only one. A1 policies of the type
    ``ORAN_EnergySaving_2.0.0`` say which cells take part, which must stay on
    and how much load is allowed; whether a saving in percent is reached is
    only known when the base stations report their power
    (:class:`propagon.stack.Meter` with ``watts``)."""
    policy_types = ("ORAN_EnergySaving_2.0.0",)

    def __init__(self, coverage=None, sleep_below: float = 0.1, wake_above: float = 0.6, patience: float = 5.0,
                 stay_on: float = 10.0, floor_dbm: float = -105.0, every: float = 1.0):
        self.given, self.sleep_below, self.wake_above, self.patience = coverage, sleep_below, wake_above, patience
        self.stay_on, self.floor_dbm, self.period = stay_on, floor_dbm, every

    def start(self):
        self.policies, self.usage, self.power, self._quiet, self._woken = [], {}, {}, {}, {}
        self._near, self._saved, self._busy = {}, {}, None

    def on_policy(self, policies):
        self.policies = policies

    def on_phones(self, node):
        for at in self.phones.values():
            heard = {c for c, (level, _) in at.levels.items() if level >= self.floor_dbm}
            for c in heard:
                self._near.setdefault(c, set()).update(heard - {c})

    def neighbours(self, cell: int) -> set:
        """Cells that can help each other with ``cell``."""
        return {c.pci for c in self.cells.values() if c.pci != cell
                and (c.node == self.cells[cell].node or c.pci in self._near.get(cell, ()))}

    def on_node(self, node):
        for c in node.cells:
            self.measure(["RRU.PrbUsedDl", "RRU.PrbAvailDl", "RRU.PrbUsedUl", "RRU.PrbAvailUl", "PEE.AvgPower"],
                         self.period, c.pci)
        self.watch_phones(node.id, self.period)

    def coverage(self) -> set:
        """The cells that never sleep."""
        if self.given is not None:
            return set(self.given)
        lowest = min((c.carrier for c in self.cells.values()), default=0)
        return {c.pci for c in self.cells.values() if c.carrier == lowest}

    def _allowed(self, cell: int) -> tuple:
        """What the policies say about a cell: (may it sleep, up to which
        load, how reluctantly)."""
        me, rows = self.cells[cell].identity, [p for p in self.policies]
        rows = [p for p in rows if p.cells is None or self.cells[cell].identity in p.cells]
        if not self.policies:
            return True, 1.0, 0
        if not rows:
            return False, 0.0, 0
        load, late = 1.0, 0
        for p in rows:
            for x in p.body.get("esResources", ()):
                load = min(load, x.get("prbTotalDl", 100) / 100, x.get("prbTotalUl", 100) / 100)
                named = read_cells(x.get("operationalCells", []))
                if me in named and x["operationalPreference"] == "FORBID":
                    return False, 0.0, 0
                if me in named:
                    late = max(late, len(named) - named.index(me))
        return True, load, late

    def on_report(self, report):
        rows = self.collect(report)
        if rows is None:
            return
        for c, r in rows.items():
            part = [(r.get(f"RRU.PrbUsed{d}") or 0) / n for d in ("Dl", "Ul") if (n := r.get(f"RRU.PrbAvail{d}"))]
            self.usage[c], self.power[c] = max(part, default=0.0), r.get("PEE.AvgPower")
            if self.cells[c].on and self.usage[c] < self.sleep_below:
                self._quiet.setdefault(c, self.now)
            else:
                self._quiet.pop(c, None)
        self._judge()
        if self._busy is not None and self._busy.outcome == "pending":
            return
        full = [c for c in rows if self.cells[c].on and self.usage[c] > self.wake_above]
        for c in sorted(full, key=lambda c: -self.usage[c]):
            if self._wake(c):
                return
        self._try_sleep()

    def _wake(self, cell: int) -> bool:
        """Switch a neighbour of a full cell on, rather one that phones hear
        there."""
        off = [c for c in self.neighbours(cell) if not self.cells[c].on]
        if off:
            self._busy = self.switch(max(off, key=lambda c: (c in self._near.get(cell, ()), -c)), True)
        return bool(off)

    def _try_sleep(self):
        """Send the least used cell to sleep that may."""
        rows, never = [], self.coverage()
        for c in self._quiet:
            ok, limit, late = self._allowed(c)
            if (ok and c not in never and self.usage[c] <= limit and self.now - self._quiet[c] >= self.patience - 1e-9
                    and self.now - self._woken.get(c, -1e9) >= self.stay_on):
                rows.append((late, self.usage[c], c))
        for _, usage, c in sorted(rows):
            mine = [at for at in self.phones.values() if at.cell == c]
            to = []
            for at in mine:
                near = [(level, k) for k, (level, _) in at.levels.items()
                        if k != c and k in self.cells and self.cells[k].on and level >= self.floor_dbm]
                to.append(max(near)[1] if near else None)
            if None in to:
                continue
            near = {k for k in self.neighbours(c) if self.cells[k].on}
            load = {k: usage * to.count(k) / len(to) * self.cells[c].prbs / self.cells[k].prbs for k in set(to)}
            if near and all(self.usage.get(k, 0.0) + load.get(k, 0.0) < self.wake_above for k in near | set(to)):
                self._busy = self.switch(c, False)
                return

    def on_outcome(self, a):
        if a.kind == "power" and a.outcome == "done":
            self._quiet.pop(a.what["cell"], None)
            if a.what["on"]:
                self._woken[a.what["cell"]] = self.now
                self._saved.pop(a.what["cell"], None)
            else:
                self._saved[a.what["cell"]] = self.power.get(a.what["cell"]) or 0.0

    def _judge(self):
        """The status of the policies: a saving in percent is met when the
        cells that sleep used that much of the power."""
        for p in self.policies:
            mine = [c.pci for c in self.cells.values() if p.cells is None or c.identity in p.cells]
            goal = p.body.get("esObjectives", {}).get("esPercentage")
            if not mine:
                self.enforce(p, False, "SCOPE_NOT_APPLICABLE")
            elif "targetPeeEnergy" in p.body.get("esObjectives", {}):
                self.enforce(p, False, "STATEMENT_NOT_APPLICABLE")
            else:
                saved = sum(self._saved.get(c, 0.0) - (self.power.get(c) or 0.0) for c in mine if c in self._saved)
                all_ = sum(self._saved.get(c, self.power.get(c) or 0.0) for c in mine)
                self.enforce(p, goal is None or all_ > 0 and saved >= goal / 100 * all_)
