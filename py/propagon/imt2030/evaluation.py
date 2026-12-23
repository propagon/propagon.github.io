"""One IMT-2030 evaluation from start to finish.

:class:`Evaluation` runs the methods of Report ITU-R M.2577-0 for one
:class:`~propagon.imt2030.Candidate`, keeps every result with the function,
arguments, seed and software versions that made it, compares the results with
the requirements of M.2576-0 and applies the acceptance rules of M.2578-0. A
saved evaluation can be repeated by someone else with :meth:`Evaluation.verify`.

    ev = Evaluation(nr_reference())
    ev.run(plan("quick"))
    print(ev.table())
    ev.save("evaluation.json")
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

from .candidate import Candidate, nr_reference
from .spec import DATA, _load, acceptance, meets, requirements

__all__ = ["Evaluation", "plan", "PLANS"]

FORMAT = 1
_ANALYTIC = ("peak", "latency", "interruption", "inspection", "energy_unloaded")
_SIMULATE = ("spectral_efficiency", "uplink_user_rate", "mobility", "reliability", "connection_density", "composite",
             "energy_loaded", "positioning", "sensing_uma", "sensing_factory")

_CALCULATED = [dict(function=f, args={}) for f in _ANALYTIC]
_LINKS = [dict(function="mobility", args=dict(environment=e, speed_kmh=v))
          for e, v in (("InH-IC", 10.0), ("DU-IC", 30.0), ("RU-IC", 120.0), ("RU-IC", 500.0))] + [
    dict(function="reliability", args={}), dict(function="connection_density", args={}),
    dict(function="positioning", args=dict(environment="InF-ISAC"))]


def _se(directions, drops=1, environments=("InH-IC", "DU-IC", "RU-IC"), **kw):
    return [dict(function="spectral_efficiency", args=dict(environment=e, direction=d, drops=drops, **kw))
            for e in environments for d in directions]


#: Named lists of steps for :func:`plan`
PLANS = {
    # no simulation: seconds
    "calculated": _CALCULATED,
    # one drop, few users: a first look, not for a submission
    "quick": _CALCULATED + _LINKS + _se(("UL",)) + [
        dict(function="uplink_user_rate", args={}),
        dict(function="energy_loaded", args=dict(n_slots=400)),
        dict(function="sensing_uma", args=dict(drops=2, empty=2)),
        dict(function="sensing_factory", args=dict(drops=2, empty=2))],
    # everything the package simulates; rural also with its second antenna configuration (one that meets the
    # requirements is enough) and with 4 km between the sites (optional requirements)
    "full": _CALCULATED + _LINKS + _se(("DL", "UL"), drops=3) + [
        s for k in "BD" for s in _se(("DL", "UL"), drops=3, environments=("RU-IC",), config=k)] + [
        dict(function="uplink_user_rate", args=dict(drops=3)),
        dict(function="composite", args={}),
        dict(function="energy_loaded", args={}),
        dict(function="positioning", args=dict(environment="UMa-ISAC", config="B", users=500, anchors=18)),
        dict(function="sensing_uma", args={}), dict(function="sensing_factory", args={})],
}


def plan(name: str = "full") -> list:
    """The steps of a named plan (:data:`PLANS`: ``"calculated"``,
    ``"quick"``, ``"full"``) as a new list of ``dict(function, args)`` to
    change as needed."""
    if name not in PLANS:
        raise ValueError(f"unknown plan {name!r}; choose from {sorted(PLANS)}")
    return [dict(function=s["function"], args=dict(s["args"])) for s in PLANS[name]]


def _plain(x):
    """Numbers, lists and dicts that JSON can hold (no NaN, no infinity)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else "nan" if x != x else "inf" if x > 0 else "-inf"
    return x


def _number(x):
    if isinstance(x, dict):
        return {k: _number(v) for k, v in x.items()}
    return float(x) if x in ("inf", "-inf", "nan") else x


def _file_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _versions() -> dict:
    from .. import __version__
    from ..system import __version__ as system
    return dict(propagon=__version__, propagon_system=system, numpy=np.__version__,
                python=platform.python_version(), machine=f"{platform.system()} {platform.machine()}",
                requirements_sha256=_file_hash(DATA))


def _close(a, b, tol) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, bool) or a is None or isinstance(a, str) or isinstance(a, list):
        return a == b
    return math.isclose(a, b, rel_tol=tol, abs_tol=1e-9) or (a != a and b != b)


def _call(candidate: Candidate, function: str, args: dict) -> dict:
    from . import analytic, simulate
    if function in _ANALYTIC:
        return getattr(analytic, function)(candidate, **args)
    if function in ("positioning", "sensing_uma", "sensing_factory"):                   # do not depend on the candidate
        return getattr(simulate, function)(**args)
    if function in _SIMULATE:
        return getattr(simulate, function)(candidate=candidate, **args)
    raise ValueError(f"unknown step {function!r}; choose from {sorted(_ANALYTIC + _SIMULATE)}")


def _job(job):
    t0 = time.time()
    candidate, function, args = job
    return _call(Candidate.from_dict(candidate), function, args), time.time() - t0


class Evaluation:
    """``candidate``: the technology (default: 5G NR as the reference, see
    :func:`~propagon.imt2030.nr_reference`); ``evaluator``: who evaluates,
    for the report. ``results``: {requirement id: result}; ``runs``: what
    was run."""

    def __init__(self, candidate: Candidate | None = None, evaluator: str = ""):
        self.candidate = candidate or nr_reference()
        self.evaluator = evaluator
        self.results: dict = {}
        self.runs: list = []

    # ---- running ---------------------------------------------------------- #
    def run(self, steps=None, progress=None, workers: int = 1, resume: bool = False) -> "Evaluation":
        """Run ``steps`` (a list from :func:`plan`, or a plan's name; default
        ``"full"``) one after the other, or ``workers`` at a time in separate
        processes (the dense urban downlink needs up to 11 GB, the results are
        the same). ``resume`` leaves out the steps that this evaluation has
        run before with the same arguments. A later step replaces the result
        of an earlier one for the same requirement, unless the earlier one
        belongs to another test configuration and meets the requirement:
        M.2577-0 asks for one configuration of an environment to do so. ``progress``
        is called with (step number, number of steps, step, seconds)."""
        steps = plan(steps or "full") if steps is None or isinstance(steps, str) else list(steps)
        if resume:
            done = [(r["function"], r["args"]) for r in self.runs]
            steps = [s for s in steps if (s["function"], _plain(dict(s.get("args") or {}))) not in done]
        jobs = [(self.candidate.to_dict(), s["function"], dict(s.get("args") or {})) for s in steps]
        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
                self._collect(steps, pool.map(_job, jobs), progress)
        else:
            self._collect(steps, map(_job, jobs), progress)
        return self

    def _collect(self, steps, outputs, progress):
        for i, (s, (out, seconds)) in enumerate(zip(steps, outputs)):
            self._add(s["function"], dict(s.get("args") or {}), out, seconds)
            if progress:
                progress(i + 1, len(steps), s, seconds)

    def merge(self, other: "Evaluation") -> "Evaluation":
        """Add the runs and results of another evaluation of the same
        candidate, e.g. one that ran on another computer."""
        if _plain(other.candidate.to_dict()) != _plain(self.candidate.to_dict()):
            raise ValueError("the two evaluations are of different candidates")
        for k, r in enumerate(other.runs):
            self.runs.append(dict(r))
            new = {n: dict(x, run=len(self.runs) - 1) for n, x in other.results.items()
                   if x["run"] == k and x["source"] == "propagon" and "derived_from" not in x}
            if new and not self._better_kept(new):
                self.results.update(new)
        self.results.update({n: dict(x) for n, x in other.results.items() if x["source"] == "external"})
        self._derive()
        return self

    def _add(self, function, args, out, seconds):
        k = len(self.runs)
        self.runs.append(dict(function=function, args=_plain(args), requirements=sorted(out), seconds=round(seconds, 1),
                              versions=_versions()))
        new = {n: dict(value=_plain(r["value"]), how=r["how"], inputs=_plain(r.get("inputs", {})),
                       interval=_plain(r.get("interval")), samples=_plain(r.get("samples")), run=k, source="propagon")
               for n, r in out.items()}
        if not self._better_kept(new):
            self.results.update(new)
        self._derive()

    def _better_kept(self, new) -> bool:
        """Whether earlier results of another configuration stay: they meet all
        their requirements and ``new`` does not. The results of one run
        (e.g. average and 5th percentile spectral efficiency) stay
        together."""
        old = {n: self.results.get(n) for n in new}
        if any(r is None or r["source"] != "propagon" for r in old.values()):
            return False
        if all(old[n]["inputs"].get("configuration") == new[n]["inputs"].get("configuration") for n in new):
            return False
        return all(meets(self._row(n), _number(r["value"])) for n, r in old.items()) \
            and not all(meets(self._row(n), _number(r["value"])) for n, r in new.items())

    def _derive(self):
        """Requirements calculated from simulated ones."""
        from .analytic import area_traffic_capacity, user_data_rate
        for src, f in (("p5_se/DU-IC/DL", user_data_rate), ("average_se/InH-IC/DL", area_traffic_capacity)):
            r = self.results.get(src)
            if r is None or not self.candidate.carriers:
                continue
            for name, d in f(self.candidate, r["value"]).items():
                if self.results.get(name, {}).get("source") == "external":
                    continue
                self.results[name] = dict(value=_plain(d["value"]), how=d["how"], inputs=_plain(d["inputs"]), interval=None,
                                          samples=None, run=r["run"], source=r["source"], derived_from=src)

    @staticmethod
    def _row(name) -> dict:
        for r in requirements():
            if r["id"] == name:
                return r
        raise ValueError(f"unknown requirement {name!r}; the names are in propagon.imt2030.requirements()")

    def add_external(self, name: str, value, evidence: str, **inputs) -> None:
        """Enter a result from another tool, a measurement or a calculation of
        your own. ``evidence`` (a document, a data file, a method) is
        printed in the report, where the result is marked as external."""
        self._row(name)
        if not str(evidence).strip():
            raise ValueError("an external result needs evidence: say where the value comes from")
        self.results[name] = dict(value=_plain(value), how=str(evidence), inputs=_plain(inputs), interval=None,
                                  samples=None, run=None, source="external")
        self._derive()

    # ---- judging ---------------------------------------------------------- #
    def rows(self, optional: bool = True) -> list:
        """The compliance table: every requirement row
        (:func:`~propagon.imt2030.requirements`) with ``result`` (the entry
        of :attr:`results` or None), ``value`` and ``met`` (True, False or
        None: nothing reported). ``certain`` is False when the 95 %
        interval of the result reaches across the requirement."""
        out = []
        for r in requirements(optional=optional):
            x = self.results.get(r["id"])
            value = None if x is None else _number(x["value"])
            q = dict(r, result=x, value_required=r["value"], value=value, met=meets(r, value), certain=None)
            iv = None if x is None else _number_list(x.get("interval"))
            if iv and r["op"] and not isinstance(r["value"], dict) and all(math.isfinite(v) for v in iv):
                q["certain"] = meets(r, iv[0]) == meets(r, iv[1])
            out.append(q)
        return out

    def acceptance(self) -> dict:
        """:func:`propagon.imt2030.acceptance` for the present results."""
        return acceptance({r["id"]: r["met"] for r in self.rows()})

    def summary(self) -> dict:
        """How many of the assessed requirement rows are ``met``, ``not_met``
        and ``open``, plus the acceptance."""
        rows = self.rows(optional=False)
        return dict(total=len(rows), met=sum(r["met"] is True for r in rows), not_met=sum(r["met"] is False for r in rows),
                    open=sum(r["met"] is None for r in rows), acceptance=self.acceptance())

    def table(self) -> str:
        """The compliance table as text."""
        from .report import format_required, format_value
        out = [f"{'requirement':38s} {'required':>22s} {'result':>22s}  met"]
        for r in self.rows():
            mark = {True: "yes", False: "NO", None: "open"}[r["met"]]
            if r["certain"] is False:
                mark += " (interval crosses the limit)"
            out.append(f"{r['id']:38s} {format_required(r):>22s} {format_value(r):>22s}  {mark}")
        return "\n".join(out)

    # ---- files and repetition --------------------------------------------- #
    def to_dict(self) -> dict:
        d = dict(format=FORMAT, tool="propagon.imt2030", evaluator=self.evaluator, candidate=_plain(self.candidate.to_dict()),
                 documents={k: v.get("sha256") for k, v in _load()["source"].items()}, runs=self.runs, results=self.results)
        d["sha256"] = _content_hash(d)
        return d

    def save(self, path) -> str:
        """Write everything to one JSON file with a checksum over its content."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return str(path)

    @classmethod
    def load(cls, path) -> "Evaluation":
        """Read a saved evaluation; a file that was changed after it was saved
        is refused."""
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("tool") != "propagon.imt2030" or d.get("format") != FORMAT:
            raise ValueError("not an IMT-2030 evaluation file of this version")
        if d.get("sha256") != _content_hash(d):
            raise ValueError("the checksum does not match: the file was changed after it was saved")
        ev = cls(Candidate.from_dict(d["candidate"]), d["evaluator"])
        ev.runs, ev.results = d["runs"], d["results"]
        return ev

    def verify(self, functions=None, tol: float = 1e-6, progress=None) -> list:
        """Run the recorded steps again (only those named in ``functions``)
        and compare: a list of ``dict(requirement, recorded, repeated,
        same)``. Other library versions or processors can change the last
        digits, ``tol`` is the relative difference allowed."""
        out = []
        steps = [(k, r) for k, r in enumerate(self.runs) if functions is None or r["function"] in functions]
        for i, (k, r) in enumerate(steps):
            t0 = time.time()
            again = _call(self.candidate, r["function"], dict(r["args"]))
            for name, x in again.items():
                old = self.results.get(name)
                if old is None or old["run"] != k:
                    continue
                new = _plain(x["value"])
                out.append(dict(requirement=name, recorded=old["value"], repeated=new, same=_close(old["value"], new, tol)))
            if progress:
                progress(i + 1, len(steps), r, time.time() - t0)
        return out


def _number_list(x):
    return None if x is None else [_number(v) for v in x]


def _content_hash(d: dict) -> str:
    body = {k: v for k, v in d.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
