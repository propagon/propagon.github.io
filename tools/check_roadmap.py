"""Check that the roadmap on the Releases page agrees with itself.

    python3 tools/check_roadmap.py        (tools/build_docs.py also runs it)

The roadmap says in several places how far a step is: the timeline and the phase list have a label
("Done · v2.0") and a colored mark (the class of the step), and each phase has a table with a status
of its own. They are written by hand, so a release can change one and forget the others. A step is
"Done", "In progress" or "Planned", and this check wants the same answer everywhere:

    label          mark                    status of the table
    Done           class on (green)        pill done, and nothing in the table still open
    In progress    class now (blue)        pill wip
    Planned        no class (gray)         pill plan

A timeline step belongs to the table that its label links to; a phase to the table with its number.
Returns the number of faults (0 means all good).
"""
import re
import sys

from check_links import ROOT

DOT = {"Done": "on", "In progress": "now", "Planned": ""}
PILL = {"done": "Done", "wip": "In progress", "plan": "Planned"}


def text(s):
    return " ".join(re.sub(r"<[^>]+>", " ", s).split())


def main():
    s = (ROOT / "releases" / "index.html").read_text(encoding="utf-8")
    faults = []

    tables = {}                                       # id -> (title, state)
    for m in re.finditer(r'<details class="ver" id="([^"]+)"[^>]*>\s*<summary>(.*?)</summary>(.*?)</details>', s, re.S):
        title = text(re.search(r'<span class="vt">(.*?)</span>', m[2])[1])
        state = PILL[re.search(r'class="pill (\w+)"', m[2])[1]]
        tables[m[1]] = (title, state)
        counts = re.search(r"(\d+) of (\d+)", text(m[2]))
        still_open = len(re.findall(r'class="pill (?:wip|plan)"', m[3]))
        if state == "Done" and (still_open or counts and counts[1] != counts[2]):
            faults.append(f'"{title}" is marked done, but its table or its count says that something is still open')
        if state != "Done" and counts and counts[1] == counts[2]:
            faults.append(f'"{title}" counts {counts[0]}, but is not marked done')

    line = s[s.index('id="road-line"'):s.index('class="road-key"')]
    steps = re.findall(r'<div(?: class="([^"]*)")?><i></i><span class="cap">(.*?)</span><h3>(.*?)</h3>', line, re.S)
    for cls, label, name in steps:
        state, dot = text(label).split(" · ")[0], cls.replace("past", "").strip()
        if state not in DOT:
            faults.append(f'timeline, "{text(name)}": the label starts with "{state}"; use {", ".join(DOT)}')
            continue
        if dot != DOT[state]:
            faults.append(f'timeline, "{text(name)}": the label says {state}, so its class must be "{DOT[state]}", not "{dot}"')
        link = re.search(r'href="#([^"]+)"', label)
        if link and link[1] in tables and tables[link[1]][1] != state:
            faults.append(f'timeline, "{text(name)}": the label says {state}, its table #{link[1]} says {tables[link[1]][1]}')

    phases = re.search(r'<ol class="phases">(.*?)</ol>', s, re.S)[1]
    phases = re.findall(r'<li(?: class="([^"]*)")?><b>Phase (\d+)(?: · (.*?))?</b>', phases)
    for cls, n, state in phases:
        if state not in DOT:
            faults.append(f'phase list, phase {n}: it says "{state}"; use {", ".join(DOT)}')
            continue
        if cls != DOT[state]:
            faults.append(f'phase list, phase {n}: it says {state}, so its class must be "{DOT[state]}", not "{cls}"')
        for title, there in tables.values():
            if re.match(rf"Phase {n} ·", title) and there != state:
                faults.append(f'phase list, phase {n}: it says {state}, its table says {there}')

    for f in faults:
        print("roadmap:", f)
    print(f"roadmap: checked {len(steps)} steps, {len(phases)} phases and {len(tables)} tables, {len(faults)} disagree")
    return len(faults)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
