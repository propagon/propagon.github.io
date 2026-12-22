"""Build the public checklist of dataset-generator features.

    python3 tools/build_generator_checklist.py --src ../propagon
    python3 tools/build_docs.py

data/generator-checklist.json is a copy of docs/generator-checklist.json in the simulator
repository, where tests/test_generator_checklist.py checks that every function and test it
names exists: change it there; --src copies it here. This writes docs/src/generator-checklist.html.

Statuses: done (Propagon has it), ahead (has it and goes further), partial (has it, with the gap
stated in the note), planned (in the release plan), missing (not planned). Rows of a release that
is not out yet say so. Functions link to the API reference, and pages are linked, once they exist.
"""
import argparse
import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DATA = ROOT / "data" / "generator-checklist.json"
OUT = DOCS / "src" / "generator-checklist.html"
TESTS = "https://github.com/propagon/propagon/blob/main/tests/"
PILL = {"done": ("done", "Has it"), "ahead": ("done", "Goes further"), "partial": ("wip", "Partly"),
        "planned": ("plan", "Planned"), "missing": ("plan", "Not planned")}
MUTE = '<span style="color:var(--mute)">'


def function(name, xref):
    text = "<code>" + re.sub(r"([._])", r"\1<wbr>", html.escape(name)) + "</code>"
    href = xref.get("propagon." + name)
    return f'<a href="../{href}">{text}</a>' if href else text


def page(label, href):
    """A link to a page of the site, or nothing while that page does not exist."""
    slug = href.removeprefix("docs/").rstrip("/")
    there = (DOCS / "src" / f"{slug}.html").exists() if href.startswith("docs/") else (ROOT / href / "index.html").exists()
    return f'<a href="../../{href}">{html.escape(label)}</a>' if there else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, help="simulator repository to copy the list from")
    src = ap.parse_args().src
    if src:
        shutil.copyfile(src / "docs" / "generator-checklist.json", DATA)
    groups = json.loads(DATA.read_text(encoding="utf-8"))["groups"]
    xref = json.loads((DOCS / "api-xref.json").read_text(encoding="utf-8"))
    version = tuple(map(int, json.loads((DOCS / "nav.json").read_text(encoding="utf-8"))["version"].split(".")[:2]))
    rows = [r for g in groups for r in g["rows"]]
    count = {k: sum(r["status"] == k for r in rows) for k in PILL}
    out = ['<p>Dataset generators turn stored ray-traced scenarios into channels for machine learning and link studies. Some '
           "also add camera, LiDAR and radar data. This page lists every feature we found in the code, documentation and papers of "
           "today's generators, and what Propagon has for it.</p>",
           '<p>The list is checked by a program: <a href="' + TESTS + 'test_generator_checklist.py">a test</a> in the Propagon '
           "repository fails if a function named here does not exist, or if a row says Propagon has a feature that no test covers.</p>",
           '<div class="kpis" style="gap:28px;margin:22px 0">' + "".join(f"<div><b>{n}</b> {t}</div>" for n, t in [
               (len(rows), "features"), (count["done"] + count["ahead"], "fully covered"),
               (count["ahead"], "where Propagon goes further"), (count["partial"], "partly"),
               (count["planned"] + count["missing"], "not yet")]) + "</div>",
           '<h2 id="gaps">Where Propagon is not there yet</h2><ul>' + "".join(
               f'<li><strong>{html.escape(r["feature"])}.</strong> {r.get("note") or r["propagon"]}</li>'
               for s in ("partial", "planned", "missing") for r in rows if r["status"] == s) + "</ul>"]
    for g in groups:
        out.append(f'<h2 id="{g["id"]}">{html.escape(g["title"])}</h2><p>{g["about"]}</p>')
        out.append('<div style="overflow-x:auto"><table><thead><tr><th>Feature in other generators</th><th>In Propagon</th>'
                   '<th>Release</th><th style="min-width:210px">Functions, tests and pages</th></tr></thead><tbody>')
        for r in g["rows"]:
            cls, label = PILL[r["status"]]
            pill = f'<span class="pill {cls}">{label}</span>'
            waits = [v for v in re.findall(r"\d+\.\d+", r["release"]) if tuple(map(int, v.split("."))) > version]
            if waits and r["status"] in ("done", "ahead", "partial"):
                pill += f' <span class="pill wip" style="margin-left:12px">From v{waits[-1]}</span>'
            note = f'<br>{MUTE}{r["note"]}</span>' if r.get("note") else ""
            files = sorted({t.split("::")[0] for t in r["tests"]})
            more = ["<br>".join(function(n, xref) for n in r["api"]),
                    " ".join(f'<a href="{TESTS}{f}">{f}</a>' for f in files),
                    " · ".join(filter(None, (page(*l) for l in r["links"])))]
            out.append(f'<tr><td><strong>{html.escape(r["feature"])}</strong><br>{MUTE}{r["generators"]}</span></td>'
                       f'<td>{pill}<br>{r["propagon"]}{note}</td><td>{r["release"]}</td><td>{"<br>".join(filter(None, more))}</td></tr>')
        out.append("</tbody></table></div>")
    out.append('<p>Is a feature missing from this list? <a href="https://github.com/propagon/propagon/issues">Tell us</a> and it '
               'gets a row. The checklists for full simulators are <a href="../../parity/">QuaDRiGa parity</a> and '
               '<a href="../sionna-parity/">Sionna parity</a>, and <a href="../cross-tool-validation/">Cross-tool validation</a> '
               "compares the results themselves.</p>")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} features, {count}")


if __name__ == "__main__":
    main()
