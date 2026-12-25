"""Build /benchmarks/ (the leaderboards) from the leaderboard of the simulator.

    python3 tools/build_benchmarks_page.py --src ../propagon

Reads propagon/benchmarks/data/leaderboard_v2.json and index_v2.json and the task list (needs NumPy),
writes benchmarks/index.html, data/benchmarks/leaderboard.json and the table in docs/src/benchmarks.html, and
checks that the data files in data/benchmarks/ are the ones of the index. Then run tools/build_docs.py.
"""
import argparse
import hashlib
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--src", default="../propagon")
a = ap.parse_args()
sys.path.insert(0, str(Path(a.src).resolve()))
from propagon import benchmarks as B                                           # noqa: E402
from propagon.benchmarks import core                                           # noqa: E402

idx = core.index()
for name, f in idx["files"].items():
    p = ROOT / "data" / "benchmarks" / f["edition"] / name
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != f["sha256"]:
        sys.exit(f"{p} is missing or is not the published file")
board = Path(a.src) / "propagon/benchmarks/data/leaderboard_v2.json"
(ROOT / "data/benchmarks/leaderboard.json").write_text(board.read_text())

DATA = {"radio-map": "Library 1 of the scenario library: 100 cities ray-traced at 3.5 GHz, three base stations each.",
        "csi-compression": "3GPP TR 38.843 feedback setup: UMa at 2 GHz, 32 ports, 80 % indoor devices.",
        "csi-prediction": "3GPP TR 38.843 prediction setup: UMa at 2 GHz, 16 ports, 2 receive antennas, 20 dB of observation SNR.",
        "beam-spatial": "3GPP TR 38.843 beam setup: UMa at 30 GHz, 32 transmit beams, best receive beam.",
        "beam-temporal": "3GPP TR 38.843 beam setup at 30 GHz, devices moving on random routes.",
        "positioning": "3GPP TR 38.843 factory hall (InF-DH, 120 x 60 m) at 3.5 GHz with 100 MHz and thermal noise.",
        "materials": "Generated street scenes with three wall classes, ray-traced, 1 dB of measurement noise.",
        "measured-rss": "POWDER outdoor signal-strength measurements at 462.7 MHz, University of Utah (CC BY 4.0)."}
LABEL = {"sgcs": "Mean SGCS", "nmse_db": "NMSE", "top1": "Best beam found", "rmse_db": "RMSE", "error_90_m": "Error, 90 % of devices",
         "eps_error_pct": "Median permittivity error"}
SCORE = {"sgcs": "Mean SGCS over the three budgets (squared cosine similarity, 1 is perfect)", "nmse_db": "NMSE in dB, against the noiseless channel",
         "top1": "Share of cases where the best beam is found", "rmse_db": "RMSE in dB",
         "error_90_m": "Position error that 90 % of the devices stay under", "eps_error_pct": "Median error of the permittivity"}
esc = html.escape


def num(v, t):
    return f"{v:.3f}" if t.unit == "SGCS" else f"{v:.1f}"


def unit(t):
    return "" if t.unit == "SGCS" else " " + t.unit


def table(t):
    rows = {sp: B.leaderboard(t.name, sp) for sp in ("test", "shift")}
    sh = {r["method"]: r for r in rows["shift"]}
    out = []
    for r in rows["test"]:
        s = sh[r["method"]]
        name = f'<a href="{esc(r["code"])}">{esc(r["title"])}</a>' if r["code"] else esc(r["title"])
        tie = ' <span class="tie">ties with 1</span>' if r["ties_first"] else ""
        out.append(f'<tr><td>{r["rank"]}</td><td>{name}<br><small>{esc(r["by"])}{tie}</small></td>'
                   f'<td><b>{num(r["value"], t)}</b>{unit(t)}<br><small>{num(r["ci95"][0], t)} to {num(r["ci95"][1], t)}</small></td>'
                   f'<td>{num(s["value"], t)}{unit(t)}<br><small>rank {s["rank"]}</small></td></tr>')
    return "\n".join(out)


def section(t):
    n = {sp: idx["files"][f"{t.name}_{sp}.npz"]["n"] for sp in core.SPLITS}
    size = sum(idx["files"][f"{t.name}_{sp}.npz"]["bytes"] for sp in core.SPLITS) / 1e6
    files = ", ".join(f'<a href="../data/benchmarks/{idx["files"][f"{t.name}_{sp}.npz"]["edition"]}/{t.name}_{sp}.npz" download>{sp}</a> ({n[sp]:,})' for sp in core.SPLITS)
    return f"""<section class="bt" id="{t.name}">
  <div class="bh"><h2>{esc(t.title)}</h2>
    <p>{esc(t.question)}</p>
    <dl><dt>Data</dt><dd>{esc(DATA[t.name])}</dd>
    <dt>Shift</dt><dd>{esc(t.shift[0].upper() + t.shift[1:])}.</dd>
    <dt>Score</dt><dd>{esc(SCORE[t.primary])}; {"higher" if t.higher else "lower"} is better.</dd>
    <dt>Files</dt><dd>{files}; {size:.1f} MB</dd></dl></div>
  <div class="atable"><table><thead><tr><th>#</th><th>Method</th><th>Test</th><th>Shift</th></tr></thead><tbody>
{table(t)}
  </tbody></table></div>
</section>"""


src = (ROOT / "atlas/index.html").read_text()
head, rest = src.split('<main class="page atlas">')
foot = rest[rest.index("</main>"):]
foot = re.sub(r'<script src="atlas[^"]*"></script>\n', "", foot)
foot = re.sub(r"<script>\n.*?a-film.*?</script>\n", "", foot, flags=re.S)       # the film of the atlas page is not on this one
head = re.sub(r"<title>.*?</title>", "<title>AI benchmarks · Propagon</title>", head)
head = re.sub(r'(<meta name="description" content=").*?(">)', r"\1Leaderboards for AI channel models: eight tasks with frozen data, fixed splits "
              r"and one scoring rule, on real cities, 3GPP scenarios and measurements. Powered by JuliaSpace LLC.\2", head)
head = head.replace('data-page="atlas"', 'data-page="demos"').replace(' aria-current="page"', "")
head = head.replace('data-nav="demos">', 'data-nav="demos" aria-current="page">')
head = head.replace('<span class="here-l">Scenario library</span>', '<span class="here-l">AI benchmarks</span>')
head = re.sub(r'<link rel="stylesheet" href="atlas\.css[^"]*">',
              '<link rel="stylesheet" href="../atlas/atlas.css">\n<link rel="stylesheet" href="benchmarks.css">', head)
total = sum(f["bytes"] for f in idx["files"].values()) / 1e6
entries = json.loads(board.read_text())["entries"]
body = f"""<main class="page atlas">
<section class="ahero">
  <div class="wrap">
    <span class="cap">AI benchmarks</span>
    <h1>One dataset, one score, one list</h1>
    <p class="lead">Eight tasks for AI channel models, from radio maps of real cities to feedback, beams, positioning and real measurements. The data is frozen, the splits are fixed and one function computes every score, so any two methods here can be compared. Each task is also scored under changed conditions, to show what a method has really learned.</p>
<pre class="acode"><code>from propagon import benchmarks as bench
train = bench.load("beam-spatial", "train")      # download once, check, open
test = bench.load("beam-spatial", "test")
pred = {{"scores": my_model(test.inputs["rsrp_b"])}}
bench.score("beam-spatial", pred)                # the scoring rule of this page</code></pre>
    <div class="astats"><span><b>{len(B.tasks())}</b>tasks</span><span><b>{len(entries)}</b>entries</span><span><b>{total:.0f} MB</b>of data</span><span><b>{idx["edition"]}</b>edition</span></div>
  </div>
</section>
<section class="abody">
  <nav class="bn" aria-label="Tasks">{"".join(f'<a href="#{t.name}">{esc(t.title)}</a>' for t in B.tasks())}</nav>
  <p class="anote">The small line under a score is its 95 % interval, from resampling the test samples (whole cities, or whole transmitter positions, where samples belong together). "Ties with 1" marks a method whose interval contains the first score. All entries so far are Propagon's own reference methods: they are the numbers to beat.</p>
{chr(10).join(section(t) for t in B.tasks())}
  <section class="bt" id="enter"><div class="bh"><h2>Add your method</h2>
    <p>Train on <b>train</b>, choose on <b>val</b>, then predict <b>test</b> and <b>shift</b> once. The labels are public, so the list rests on open, repeatable entries.</p></div>
    <div><ol class="bo"><li>Save both predictions with <code>bench.save_predictions</code>.</li>
    <li>Write the entry: <code>propagon benchmark entry TASK NAME <span class="nw">--test a.npz</span> <span class="nw">--shift b.npz</span> <span class="nw">--by "You"</span> <span class="nw">--code URL</span></code></li>
    <li>Open a pull request on <a href="https://github.com/propagon/propagon">GitHub</a> that adds the entry to <code>propagon/benchmarks/data/leaderboard_v2.json</code>, with links to the code and both prediction files.</li>
    <li>We recompute the scores with <code>propagon benchmark verify</code> and merge the entry if they match.</li></ol>
    <p class="anote">Rules, metrics and file formats: <a href="../docs/benchmarks/">benchmark guide</a>. Try five tasks in your browser: <a href="../demos/#benchmark">live demo</a>. City data: ODbL 1.0, with the sources of the <a href="../atlas/">scenario library</a> (Overture Maps Foundation, OpenStreetMap contributors, Copernicus DEM). Measurements: POWDER outdoor RSS dataset, Mitchell, Baset, Kasera and Bhaskara, University of Utah, <a href="https://doi.org/10.5281/zenodo.10962857">doi:10.5281/zenodo.10962857</a>, CC BY 4.0; surface model: State of Utah LiDAR.</p></div>
  </section>
</section>
"""
(ROOT / "benchmarks/index.html").write_text(head + body + foot)

# the short table and the size in the guide
SIMPLE = {"radio-map": "3gpp-umi", "csi-compression": "type1", "csi-prediction": "hold", "beam-spatial": "strongest-measured",
          "beam-temporal": "strongest-measured", "positioning": "strongest-station", "materials": "all-concrete",
          "measured-rss": "log-distance"}


def brief(t):
    r = {sp: {q["method"]: q for q in B.leaderboard(t.name, sp)} for sp in ("test", "shift")}
    ref = [q for q in r["test"].values() if q["method"] in B.baselines(t.name)]
    lo, hi = r["test"][SIMPLE[t.name]], ref[0]
    return (f'<tr><td><a href="../../benchmarks/#{t.name}"><code style="white-space:nowrap">{t.name}</code></a><br><small>{esc(LABEL[t.primary])}, '
            f'{"higher" if t.higher else "lower"} is better</small></td>'
            f'<td>{num(lo["value"], t)}{unit(t)}<br><small>{esc(lo["title"])}</small></td>'
            f'<td><b>{num(hi["value"], t)}</b>{unit(t)}<br><small>{esc(hi["title"])}</small></td>'
            f'<td>{num(r["shift"][hi["method"]]["value"], t)}{unit(t)}</td></tr>')


def fill(s, key, new):
    a, b = f"<!-- bench:{key} -->", f"<!-- /bench:{key} -->"
    return s[:s.index(a) + len(a)] + new + s[s.index(b):]


guide = ROOT / "docs/src/benchmarks.html"
s = guide.read_text()
s = fill(s, "mb", f"{total:.0f}")
s = fill(s, "table", '\n<div class="status" style="overflow-x:auto"><table>\n<thead><tr><th>Task</th><th>A simple rule</th>'
         '<th>Best reference method</th><th>The same method on shift</th></tr></thead>\n<tbody>\n'
         + "\n".join(brief(t) for t in B.tasks()) + "\n</tbody></table></div>\n")
guide.write_text(s)
print("benchmarks/index.html:", len(entries), "entries")
