"""Build the public Sionna parity checklist.

Reads data/sionna-parity.json (one row per Sionna feature: what Sionna 2.2.1 offers,
the Propagon equivalent, the release that added it, how it was checked against Sionna,
and links) and writes docs/src/sionna-parity.html. Then run tools/build_docs.py.

Links in the JSON are written from the site root ("docs/radar/", "demos/#radar");
the page lives one folder deep under docs/, so they get "../../" in front.
Statuses: same (Propagon has it), ahead (has it and goes further), partial (has it,
with a gap stated in the note), missing (not yet). "review": true marks rows whose
release is built but still waiting to be merged.
"""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sionna-parity.json"
OUT = ROOT / "docs" / "src" / "sionna-parity.html"
PILL = {"same": ("done", "Has it"), "ahead": ("done", "Goes further"), "partial": ("wip", "Partly"),
        "missing": ("plan", "Not yet")}


def link(label, href):
    if not href.startswith("http"):
        href = "../../" + href
    return f'<a href="{html.escape(href)}">{html.escape(label)}</a>'


def main():
    d = json.loads(DATA.read_text())
    out = [d["intro"]]
    total = {k: 0 for k in PILL}
    review = 0
    for part in d["parts"]:
        for r in part["rows"]:
            total[r["status"]] += 1
            review += bool(r.get("review"))
    n = sum(total.values())
    have = total["same"] + total["ahead"]
    out.append('<div class="kpis" style="display:flex;flex-wrap:wrap;gap:28px;margin:22px 0">'
               + "".join(f'<div><b style="font-size:28px">{v}</b> <span style="color:var(--mute)">{t}</span></div>' for v, t in [
                   (n, "Sionna features"), (have, "fully covered"), (total["ahead"], "where Propagon goes further"),
                   (total["partial"], "partly"), (total["missing"], "not yet")]) + "</div>")
    if review:
        out.append(f'<p style="color:var(--mute)">{review} rows are built and checked but still waiting to be merged; '
                   'they are marked <i>in review</i> and link to their pull request.</p>')
    gaps = [r for p in d["parts"] for r in p["rows"] if r["status"] in ("partial", "missing")]
    out.append('<h2 id="gaps">Where Sionna is still ahead</h2><ul>' + "".join(
        f'<li><strong>{html.escape(r["feature"])}.</strong> {r["note"]}</li>' for r in gaps) + "</ul>")
    for part in d["parts"]:
        out.append(f'<h2 id="{part["id"]}">{html.escape(part["title"])}</h2><p>{part["about"]}</p>')
        out.append('<div style="overflow-x:auto"><table><thead><tr><th>Sionna feature</th><th>In Propagon</th>'
                   '<th>Release</th><th>Checked against Sionna</th><th>Links</th></tr></thead><tbody>')
        for r in part["rows"]:
            cls, lab = PILL[r["status"]]
            pill = f'<span class="pill {cls}">{lab}</span>'
            if r.get("review"):
                pill += '<br><span class="pill wip">In review</span>'
            note = f'<br><span style="color:var(--mute)">{r["note"]}</span>' if r.get("note") and r["status"] not in ("missing",) else ""
            out.append(f'<tr><td><strong>{html.escape(r["feature"])}</strong><br><span style="color:var(--mute)">{r["sionna"]}</span></td>'
                       f'<td>{pill}<br>{r["propagon"]}{note}</td><td>{r["release"]}</td><td>{r["check"]}</td>'
                       f'<td>{" · ".join(link(*l) for l in r.get("links", []))}</td></tr>')
        out.append("</tbody></table></div>")
    out.append(d["outro"])
    OUT.write_text("\n".join(out) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {n} features, {have} in Propagon, {total['ahead']} further, "
          f"{total['partial']} partly, {total['missing']} not yet, {review} in review")


if __name__ == "__main__":
    main()
