"""Reports of an IMT-2030 evaluation.

:func:`report` writes a Markdown or HTML report: compliance table, acceptance,
how every number was made, what is missing and which documents are not
published yet. :func:`fill_template` enters the results into your copy of the
official Word file of Report ITU-R M.2578-0 (free from the ITU; this package
does not carry it)."""
from __future__ import annotations

import html
import math
import re
import zipfile
from pathlib import Path

from .linkbudget import ENVIRONMENTS as _LB_ENV
from .linkbudget import _cell, link_budget_table
from .spec import ENVIRONMENTS, PARTS, documents, requirements

__all__ = ["report", "fill_template", "format_value", "format_required", "format_where"]

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_WORDS = {"ghz": "GHz", "mhz": "MHz", "khz": "kHz", "hz": "Hz", "db": "dB", "kmh": "km/h", "mbps": "Mbit/s", "dl": "DL",
          "ul": "UL", "se": "spectral efficiency", "sinr": "SINR", "bler": "block error rate", "mcs": "MCS", "tdd": "TDD",
          "ssb": "synchronization block", "scs": "subcarrier spacing", "trxp": "TRxP", "fc": "carrier",
          "p1": "1st percentile", "p5": "5th percentile", "p99": "99th percentile"}
_INPUTS = {"p": "error rate of the first transmission", "speed_ms": "speed m/s", "trxp": "TRxPs"}


def _num(v) -> str:
    if isinstance(v, bool):
        return "supported" if v else "not supported"
    if isinstance(v, dict):
        return ", ".join(f"{k} {_num(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return "; ".join(str(x) for x in v)
    if isinstance(v, str):
        return v
    v = float(v)
    if not math.isfinite(v):
        return "no result" if v != v else "above any limit"
    if v == round(v) and abs(v) < 1e5:
        return f"{v:.0f}"
    v = float(f"{v:.4g}")                                            # four digits, more would claim too much
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"


def format_value(row: dict) -> str:
    """The result of an :meth:`Evaluation.rows <propagon.imt2030.Evaluation.rows>`
    row as text, ``"-"`` without a result."""
    v = row["value"]
    if v is None:
        return "-"
    if row["key"] == "reliability":
        miss = 1.0 - float(v)
        return "1 - " + (f"{miss:.1e}" if miss > 0 else "0")
    return _num(v)


def format_required(row: dict) -> str:
    """The requirement as text, e.g. ``">= 27"``."""
    v = row.get("value_required", row["value"])
    if row["op"] is None:
        return "reported" if row["key"] == "energy" else "supported"
    if row["key"] == "reliability":
        return f"{row['op']} 1 - {1 - v:.0e}"
    return f"{row['op']} {_num(v)}"


def _input(key: str, v) -> str:
    """One input of a result as text, e.g. ``"median SINR dB 4.838"``."""
    if isinstance(v, bool):
        v = "yes" if v else "no"
    elif isinstance(v, dict):
        v = ", ".join(f"{_num(x)} at {k}" for k, x in v.items())
    elif isinstance(v, (list, tuple)):
        v = ", ".join(_num(x) for x in v)
    name = _INPUTS.get(key) or " ".join(_WORDS.get(w, w) for w in key.split("_"))
    return f"{name}: {'-' if v is None else _num(v)}"


def _md(rows, head):
    def cell(x):
        return str(x).replace("|", "\\|").replace("\n", " ")
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
        ["| " + " | ".join(cell(x) for x in r) + " |" for r in rows]


def format_where(r: dict) -> str:
    """Test environment, direction, speed, part and load of a requirement as
    text."""
    env = r["environment"]
    out = ENVIRONMENTS[env][0] + "-" + ENVIRONMENTS[env][1] if env in ENVIRONMENTS else env or r["usage_scenario"] or ""
    out = "Rural-IC, configuration D (optional)" if env == "RU-IC-D" else "all" if out == "-" else out
    extra = [x for x in (r["direction"], f"{r['speed_kmh']:g} km/h" if r["speed_kmh"] else None,
                         PARTS[r["metric"]][0] if r["metric"] else None, r["load"]) if x]
    return ", ".join([out] + extra)


def _markdown(ev, link_budgets: bool) -> str:
    s, rows = ev.summary(), ev.rows()
    acc = s["acceptance"]
    out = [f"# IMT-2030 evaluation: {ev.candidate.name}", ""]
    if ev.evaluator:
        out += [f"Evaluator: {ev.evaluator}", ""]
    if ev.candidate.description:
        out += [ev.candidate.description, ""]
    stated = sum(r["op"] is None and r["met"] is True and not r["optional"] for r in rows)
    met = f"{s['met']} are met" + (f" ({stated} of them by a statement or a reported value)" if stated else "")
    count = f"{met}, {s['not_met']} are not met and {s['open']} have no result yet" if s["open"] else \
        f"{met} and {s['not_met']} are not met"
    out += [f"Of {s['total']} assessed requirement rows, {count}. The methods are those of Report ITU-R M.2577-0, the "
            "requirements those of M.2576-0.", "",
            "This is an evaluation made with Propagon. It is not a decision of the ITU-R, which takes that decision itself.",
            "", "## Compliance", ""]
    mark = {True: "yes", False: "no", None: "open"}
    out += _md([(r["name"], format_where(r), r["unit"] or "", format_required(r), format_value(r),
                 "stated" if r["met"] and r["op"] is None else
                 mark[r["met"]] + (" (interval crosses the limit)" if r["certain"] is False else "")) for r in rows],
               ("Requirement", "Where", "Unit", "Required", "Result", "Met"))
    out += ["", "## Acceptance (M.2578-0 clause 4.2)", ""]
    out += _md([(f"{ENVIRONMENTS[e][0]}-{ENVIRONMENTS[e][1]}", v) for e, v in acc["environments"].items()]
               + [({"UC": "Ubiquitous connectivity", "AIAC": "AI and communication"}[k], v) for k, v in acc["usage"].items()]
               + [("Submission of one technology (step 2)", acc["submission"]),
                  ("Component of a set of technologies (step 2)", acc["component"]),
                  ("Final evaluation (steps 6 and 7)", acc["final"])], ("Test environment or step", "Status"))
    out += ["", "## How each result was made", ""]
    detail = []
    for r in rows:
        x = r["result"]
        if x is None:
            continue
        iv = x.get("interval")
        iv = [_num(v) for v in iv] if iv and not any(isinstance(v, str) for v in iv) else ["", ""]
        iv = " to ".join(iv) if iv[0] != iv[1] else ""
        src = "external" if x["source"] == "external" else f"run {x['run'] + 1}"
        where = format_where(r)
        detail.append((r["name"] + (": " + where if where else ""), format_value(r), iv, src, x["how"],
                       "; ".join(_input(k, v) for k, v in x["inputs"].items())))
    out += _md(detail, ("Requirement", "Result", "95 % interval", "Source", "Method", "Inputs"))
    missing = [r for r in rows if r["met"] is None and not r["optional"]]
    if missing:
        out += ["", "## Without a result", ""] + [f"- {r['name']}: {format_where(r)} ({r['method']})" for r in missing]
    if link_budgets:
        out += ["", "## Link budgets (M.2578-0 clause 5.2.3.2)", ""]
        for e in _LB_ENV:
            t = link_budget_table(e, candidate=ev.candidate)
            out += [f"### {ENVIRONMENTS[e][0]}-{ENVIRONMENTS[e][1]}", ""]
            out += _md([(f"({r['item']})" if r["item"] else "", r["label"], _cell(r["DL"]), _cell(r["UL"])) for r in t],
                       ("Item", "", "Downlink", "Uplink")) + [""]
    out += ["", "## Runs", ""]
    out += _md([(i + 1, r["function"], ", ".join(f"{k}={v}" for k, v in r["args"].items()), f"{r['seconds']:.0f}",
                 r["versions"]["propagon"]) for i, r in enumerate(ev.runs)], ("Run", "Function", "Arguments", "Seconds", "Propagon"))
    out += ["", "## Documents", ""]
    out += _md([(d["document"], d["status"], d["used"], d["url"] or "") for d in documents()],
               ("Document", "Status on 24 December 2026", "Used for", "Address"))
    return "\n".join(out) + "\n"


_CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1b1f24;background:#fff}
div{overflow-x:auto;margin:.5rem 0 1.5rem}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border:1px solid #d0d7de;padding:.3rem .5rem;text-align:left;vertical-align:top}.short{white-space:nowrap}
th{background:#f3f5f7}.yes{background:#dff3e4}.no{background:#fbe3e1}.open,.stated{background:#eef0f2}
@media print{body{margin:0;max-width:none;font-size:11px;print-color-adjust:exact;-webkit-print-color-adjust:exact}
div{overflow:visible}table{font-size:9px}tr{break-inside:avoid}h2,h3{break-after:avoid}}"""


def _html(md: str, title: str) -> str:
    """HTML of the Markdown subset that :func:`_markdown` writes."""
    out, table, items = [], False, False
    for line in md.splitlines():
        is_row = line.startswith("|")
        if table and not is_row:
            out.append("</table></div>")
            table = False
        if items and not line.startswith("- "):
            out.append("</ul>")
            items = False
        if is_row:
            if re.fullmatch(r"\|(---\|)+", line):
                continue
            cells = [html.escape(c.strip().replace("\\|", "|")) for c in re.split(r"(?<!\\)\|", line)[1:-1]]
            tag = "td" if table else "th"
            if not table:
                out.append("<div><table>")
                table = True
            out.append("<tr>" + "".join(
                f'<{tag}{_mark_class(c, tag)}>{c}</{tag}>' for c in cells) + "</tr>")
        elif line.startswith("#"):
            n = len(line) - len(line.lstrip("#"))
            out.append(f"<h{n}>{html.escape(line[n:].strip())}</h{n}>")
        elif line.startswith("- "):
            if not items:
                out.append("<ul>")
                items = True
            out.append(f"<li>{html.escape(line[2:])}</li>")
        elif line.strip():
            out.append(f"<p>{html.escape(line)}</p>")
    out += ["</table></div>"] * table + ["</ul>"] * items
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
            f"<style>{_CSS}</style></head><body>\n" + "\n".join(out) + "\n</body></html>\n")


_MARKS = {"yes": "yes", "met": "yes", "no": "no", "not met": "no", "open": "open", "incomplete": "open", "stated": "stated"}


def _mark_class(c, tag):
    """Colour of a verdict; a short cell also stays on one line."""
    k = [_MARKS[c.split(" (interval crosses")[0]]] if tag == "td" and c.split(" (interval crosses")[0] in _MARKS else []
    k += ["short"] if 0 < len(html.unescape(c)) <= 16 else []
    return f' class="{" ".join(k)}"' if k else ""


def report(ev, path=None, format: str | None = None, link_budgets: bool = False) -> str:
    """The report of an :class:`~propagon.imt2030.Evaluation` as ``"md"``
    (default) or ``"html"`` text, written to ``path`` when given (the suffix
    then chooses the format). ``link_budgets`` adds the link budget tables
    of the five environments that have a template."""
    fmt = format or (Path(path).suffix.lstrip(".").lower() if path else "md")
    if fmt not in ("md", "html"):
        raise ValueError("format must be 'md' or 'html'")
    text = _markdown(ev, link_budgets)
    if fmt == "html":
        text = _html(text, f"IMT-2030 evaluation: {ev.candidate.name}")
    if path:
        Path(path).write_text(text, encoding="utf-8")
    return text


# --------------------------------------------------------------------------- #
# the official Word file
# --------------------------------------------------------------------------- #

def _text(cell) -> str:
    return "".join(t.text or "" for t in cell.iter(_W + "t"))


def _write(cell, text):
    """Put ``text`` into a table cell, in the cell's own paragraph style."""
    from lxml import etree
    p = cell.find(_W + "p")
    run = etree.SubElement(p, _W + "r")
    mark = p.find(f"{_W}pPr/{_W}rPr")
    if mark is not None:
        run.append(etree.fromstring(etree.tostring(mark)))
    etree.SubElement(run, _W + "t").text = text


def _answer(cell, text):
    """Add ``text`` as new paragraphs below the question in a cell."""
    import copy

    from lxml import etree
    last = cell.findall(_W + "p")[-1]
    for line in str(text).splitlines():
        p = etree.Element(_W + "p")
        style = last.find(_W + "pPr")
        if style is not None:
            p.append(copy.deepcopy(style))
        etree.SubElement(etree.SubElement(p, _W + "r"), _W + "t").text = line
        cell.insert(list(cell).index(last) + 1, p)
        last = p


def _tick(cell, yes: bool):
    """Tick the "Yes" or "No" box of a "requirement met?" cell."""
    for p in cell.findall(_W + "p"):
        want = _text(p).strip().lower() == ("yes" if yes else "no")
        for sym in list(p.iter(_W + "sym")):
            run = sym.getparent()
            box = run.makeelement(_W + "t", {})
            box.text = "\u2612" if want else "\u2610"
            run.replace(sym, box)


def _comment(r) -> str:
    x = r["result"]
    parts = [str(x["inputs"]["configuration"])] if x["inputs"].get("configuration") else []
    if x["inputs"].get("bandwidth_mhz"):
        parts.append(f"{_num(x['inputs']['bandwidth_mhz'])} MHz")
    parts.append(x["how"] if x["source"] == "external" else f"Propagon run {x['run'] + 1}")
    return "; ".join(parts)


def fill_template(ev, template, path, link_budgets: bool = True) -> dict:
    """Enter the results into a copy of the official Word file of Report ITU-R
    M.2578-0. ``template``: the file ``R-REP-M.2578-2026-MSW-E.docx`` as
    downloaded from the ITU; ``path``: the new file. Fills the compliance
    table of clause 5.2.4.3 (results, yes or no, comments) and, with
    ``link_budgets``, the link budget tables; the description template,
    which asks for text about the technology, takes the answers in the
    candidate's ``characteristics``. Rows without a result stay empty.
    Returns how many cells were filled. Needs the package ``lxml``."""
    try:
        from lxml import etree
    except ImportError as e:
        raise ImportError("fill_template needs lxml: pip install lxml") from e
    if Path(template).resolve() == Path(path).resolve():
        raise ValueError("path must be a new file, the template stays as it is")
    with zipfile.ZipFile(template) as z:
        parts = [(i, z.read(i.filename)) for i in z.infolist()]
    doc = dict((i.filename, b) for i, b in parts).get("word/document.xml")
    if doc is None:
        raise ValueError("not a Word file")
    root = etree.fromstring(doc, etree.XMLParser(resolve_entities=False, no_network=True))
    tables = [[r.findall(_W + "tc") for r in t.findall(_W + "tr")] for t in root.iter(_W + "tbl")]
    want = requirements()
    compliance = next((t for t in tables if any("5.2.4.3.1" in _text(c) for r in t for c in r)), None)
    if compliance is None:
        raise ValueError("this Word file has no compliance table: it is not Report ITU-R M.2578-0")
    head = next(i for i, r in enumerate(compliance) if "5.2.4.3.1" in _text(r[0]))
    body = [r for r in compliance[head:] if len(r) > 3]
    if len(body) != len(want):
        raise ValueError(f"the compliance table has {len(body)} rows, expected {len(want)}: another edition of the report?")
    done = dict(results=0, link_budget=0, characteristics=0)
    for cells, r in zip(body, ev.rows()):
        if r["result"] is None:
            continue
        _write(cells[-3], format_value(r))
        if not r["optional"]:
            _tick(cells[-2], bool(r["met"]))
        _write(cells[-1], _comment(r))
        done["results"] += 1
    if link_budgets:
        budget = [r for e in _LB_ENV for r in link_budget_table(e, candidate=ev.candidate)]
        slots = []
        for t in tables:
            if t and [_text(c).strip() for c in t[0]] == ["Item", "Downlink", "Uplink"]:
                slots += [r for r in t[1:] if len(r) == 3]
        i = 0
        for cells in slots:                                          # heading and footnote rows match no item
            if i == len(budget):
                break
            r, label = budget[i], re.sub(r"\s+", " ", _text(cells[0]).strip())
            start = f"({r['item']})" if r["item"] else r["label"].split(" (")[0]
            if not label.startswith(start):
                continue
            i += 1
            for c, d in ((cells[1], "DL"), (cells[2], "UL")):
                if not re.fullmatch(r"[\d.,]+|[-\u2212]\d+", _text(c).strip()):
                    if _text(c).strip():                             # "4 or 7 or 30": say which
                        _write(c, ": " + _cell(r[d]))
                    else:
                        _write(c, _cell(r[d]))
                    done["link_budget"] += 1
        if i != len(budget):
            raise ValueError(f"link budget row {budget[i]['label']!r} not found: another edition of the report?")
    answers = {str(k): v for k, v in ev.candidate.characteristics.items()}
    if answers:
        for t in tables:
            for r in t:
                k = _text(r[0]).strip() if r else ""
                if len(r) == 2 and k in answers:
                    _answer(r[1], answers.pop(k))
                    done["characteristics"] += 1
        if answers:
            raise ValueError(f"the template has no items {sorted(answers)}")
    new = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for i, b in parts:
            z.writestr(i, new if i.filename == "word/document.xml" else b)
    return done
