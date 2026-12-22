"""Build the scenario coverage page of the docs from the simulator's catalog.

    python3 tools/build_scenario_coverage.py          # propagon must be importable

Writes docs/src/scenario-coverage.html. Run it after a simulator release that
adds a channel model, then tools/build_docs.py.
"""
import html
import re
from pathlib import Path

from propagon import multimodal as mm

OUT = Path(__file__).resolve().parent.parent / "docs" / "src" / "scenario-coverage.html"
KINDS = {"stochastic": "statistical"}
TITLES = {"arXiv:2010.01002": "Satellites, further parameter sets (arXiv:2010.01002)", "Jaeckel, Ph.D. thesis, 2017": "Measured cities (Jaeckel, Ph.D. thesis, 2017)",
          "bundled parameter table": "Measured parameter sets", "Propagon ray tracer with traffic, camera and LiDAR": "Traffic, camera and LiDAR (ray-traced)",
          "Published 0.5 to 150 GHz measurements (see the statistical model page)": "Published 0.5 to 150 GHz measurements"}


def title(source):
    if source.startswith("Propagon ray tracer, "):
        return "Indoor and factory rooms (ray-traced, ITU-R P.2040 materials)"
    return TITLES.get(source, source)


def main():
    entries = mm.scenario_catalog()
    groups = {}
    for e in entries:
        groups.setdefault(title(e.source), []).append(e)
    esc = html.escape
    out = [f"""<p>Every scenario of every channel model in Propagon gives a dataset with one call. The table below lists all {len(entries)} of them. It is written from the catalog in the package, so it always shows what the code does.</p>
<pre><code>from propagon import multimodal as mm

for e in mm.scenario_catalog():
    print(e.id, e.title, e.source)

data = mm.make_dataset("38.901/UMi", n=1000, seed=1)     # channels, positions, path gains, line of sight
data.save("umi.npz")
train, test = data.split(test=0.2)

seq = mm.make_dataset("vision/crossing", n=10)           # 10 moments with camera, LiDAR and channels</code></pre>
<p>Choose the carrier (<code>fc</code>), the bandwidth, the number of subcarriers and the arrays at both ends; otherwise the values in the table and a 4 by 4 cross-polarized panel are used. The <code>vision/</code> scenes are described in <a href="../multimodal/">Camera, LiDAR and traffic</a>.</p>
<p>A model that joins Propagon later joins the catalog too. METIS is not in the table: its parameter tables could not be obtained. Models that give a path loss only, such as the ITU-R terrain models, are on the page <a href="../other-models/">Other channel models</a>.</p>"""]
    for source, es in groups.items():
        out.append(f'<h2 id="{re.sub("[^a-z0-9]+", "-", source.lower()).strip("-")}">{esc(source)}</h2>')
        out.append('<div class="status plan" style="overflow-x:auto"><table>\n  <thead><tr><th>Scenario</th><th>What</th><th>Kind</th>'
                   '<th>Carrier</th><th>Data</th></tr></thead>\n  <tbody>')
        for e in es:
            out.append(f"    <tr><td><code>{esc(e.id)}</code></td><td>{esc(e.title)}</td><td>{esc(KINDS.get(e.kind, e.kind))}</td>"
                       f"<td>{e.fc / 1e9:g} GHz</td><td>{esc(', '.join(e.modalities))}</td></tr>")
        out.append("  </tbody></table></div>")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(len(entries), "scenarios in", len(groups), "groups")


if __name__ == "__main__":
    main()
