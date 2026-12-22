"""Build the QuaDRiGa-parity checklist page (parity/index.html) and the parity block of
the Releases page from the simulator's docs/quadriga-parity.json.

Usage: python tools/build_parity.py [../propagon/docs/quadriga-parity.json]
Edit MILESTONES below when a parity milestone changes state, then rerun.
"""
import html
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASES = ROOT / "releases" / "index.html"
PAGE = ROOT / "parity" / "index.html"

# (version, title, status: done | wip | plan, what it covers, demo link or "")
MILESTONES = [
    ("1.3", "Parameter tables and simulation settings", "done",
     "About 140-parameter scenario tables (JSON or key = value text), path-loss model library, "
     "Freespace / LOSonly / Null, 3GPP baseline mode, relative delays, sample density, progress, checksum",
     '<a href="../demos/#tables" style="text-decoration:underline">Parameter-table demo</a>'),
    ("1.4", "Spatial consistency and path generation", "done",
     "3-D sum-of-sinusoids fields (exponential, Gaussian, combined), spatially consistent small-scale fading, "
     "absolute time of arrival, sub-path methods, multi-bounce drifting, scatterer channels, path mixing, LSP maps", 
     '<a href="../demos/#consistency" style="text-decoration:underline">Spatial consistency demo</a>'),
    ("1.5", "Polarization, ground reflection, multi-frequency", "done",
     "Geometric polarization (Jones matrices), TR 38.901 ground-reflection path with ground materials, "
     "TwoRayGR scenario, alternative multi-frequency method (shared delays and angles)",
     '<a href="../demos/#ground" style="text-decoration:underline">Ground reflection demo</a>'),
    ("1.6", "Antenna toolbox", "done",
     "Pattern-based arrays (any pattern, position and coupling), 19 generators, rotation, combining, "
     "sub-arrays, gain and beamwidth analysis, measured-pattern import, QDANT files",
     '<a href="../demos/#toolbox" style="text-decoration:underline">Antenna toolbox demo</a>'),
    ("1.7", "Tracks, layouts and channel tools", "done",
     "Circular and street tracks, movement profiles, segments with scenario changes, network layouts "
     "with pairing and power maps, channel interpolation, delay quantisation, split/combine/swap, KML",
     '<a href="../demos/#network" style="text-decoration:underline">Network demo</a>'),
    ("1.8", "Scenario library and TDL/CDL", "done",
     "TR 38.901 CDL-A..E / TDL-A..E with delay, K-factor and angle scaling and spatial filters, LTE EPA/EVA/ETU "
     "with 36.104 MIMO correlation, TR 36.873 3D-UMa/UMi, TR 37.885 V2X urban/highway with NLOSv and vehicle "
     "antennas, measured industrial-hall tables",
     '<a href="../demos/#linklevel" style="text-decoration:underline">Link-level demo</a>'),
    ("1.9", "Satellites, meshes, calibration", "done",
     "Keplerian orbits with J2 drift, Walker/GSO/TLE constellations as transmitter tracks, all-hit mesh "
     "intersections, Fresnel-zone diffraction and penetration loss, analysis helpers (angle estimation, "
     "XPR, fits), TR 36.873 and TR 38.821 calibrations",
     '<a href="../demos/#satellites" style="text-decoration:underline">Satellite demo</a>'),
    ("2.16", "The last scenario families", "done",
     "WINNER II A1 to D1, ITU-R M.2135, mmMAGIC with its sub-path method and building loss, the measured Berlin "
     "and Dresden cells, device-to-device links, four satellite environments and ITU-R P.681 land-mobile fading",
     '<a href="../demos/#families" style="text-decoration:underline">Scenario families demo</a>'),
    ("2.17", "Builders and spatial consistency", "done",
     "Editable builders with staged parameters, clusters at chosen places, combined scenarios, consistency at both ends, "
     "one-by-one cluster transitions, streaming of long tracks, K-factor along the track, delays per antenna pair, street statistics",
     '<a href="../demos/#builders" style="text-decoration:underline">Builder demo</a>'),
    ("2.19", "Plots, MATLAB files and the last tools", "done",
     "Channels in MATLAB files with partial loading, plots of antennas, layouts, scenes, scatterers and orbits, a beam explorer, "
     "several carriers in one simulation, building-loss options, antennas inside KML files, a probe antenna, the fast-fading calibration",
     '<a href="../demos/#replay" style="text-decoration:underline">Drive and beam demo</a>'),
]
LABEL = {"done": "Done", "wip": "Next", "plan": "Planned"}
ST = {"present": ("done", "Present"), "partial": ("wip", "Partial"), "missing": ("plan", "Missing")}


def md(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)


def progress_block(d):
    t = d["total"]
    done = sum(m[2] == "done" for m in MILESTONES)
    rows = "\n".join(
        f'        <tr><td>v{v} · {html.escape(ti)}</td><td><span class="pill {st}">{LABEL[st]}</span></td>'
        f"<td>{html.escape(what)}</td><td>{link or '<a href=\"../parity/\" style=\"text-decoration:underline\">Checklist</a>'}</td></tr>"
        for v, ti, st, what, link in MILESTONES)
    return f"""<details class="ver"{'' if done == len(MILESTONES) else ' open'}>
      <summary><span class="vt">QuaDRiGa parity · versions 1.3 to 2.19</span><span class="pill {'done' if done == len(MILESTONES) else 'wip'}">{'Done · v2.19.0' if done == len(MILESTONES) else 'In progress'}</span><span class="vn">{done} of {len(MILESTONES)} releases · {t['score']:.0f} % parity</span></summary>
      <div class="bar" role="img" aria-label="{t['score']:.0f} percent of {d['reference']} features"><i style="width:{t['score']}%"></i></div>
      <p style="color:var(--mute);margin-top:14px">Releases 1.3 to 1.9 and 2.16 to 2.19 matched {d['reference']} feature by feature as far as public sources allow: {t['present']} of {t['total']} features are present, {t['partial']} partial and {t['missing']} missing (partial counts half). The partial items have no public source: five scenario sets, each covered by the closest published model, the mesh format of a closed ray-tracing engine, and one undocumented parameter. Every item is on the <a href="../parity/" style="text-decoration:underline">parity checklist</a>. Propagon is written from the 3GPP specifications and the published papers; it contains no QuaDRiGa code.</p>
      <div class="status" style="overflow-x:auto;margin-top:24px"><table>
      <thead><tr><th>Release</th><th>Status</th><th>What it covers</th><th>Try it</th></tr></thead>
      <tbody>
{rows}
      </tbody></table></div>
    </details>"""


def page(d):
    if PAGE.exists():   # keep the page's own head, header and footer; rebuild only <main>
        cur = PAGE.read_text(encoding="utf-8")
        head = cur[:cur.index("<main")]
        foot = cur[cur.index("</main>") + len("</main>"):]
        return head + body_html(d) + foot
    tpl = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    head = tpl[:tpl.index("<main")]
    foot = tpl[tpl.index("</main>") + len("</main>"):]
    head = head.replace("<title>Docs · Propagon</title>", "<title>QuaDRiGa parity · Propagon</title>")
    head = re.sub(r'<meta name="description" content="[^"]*">',
                  '<meta name="description" content="Feature-by-feature checklist of Propagon against QuaDRiGa v2.8.1. Powered by JuliaSpace LLC.">', head)
    css = """<style>
details.ver{border-top:1px solid var(--line);padding:18px 0;margin-top:0}
details.ver:last-of-type{border-bottom:1px solid var(--line)}
details.ver>summary{list-style:none;cursor:pointer;display:flex;flex-wrap:wrap;align-items:center;gap:8px 22px}
details.ver>summary::-webkit-details-marker{display:none}
details.ver>summary::before{content:"+";font:300 24px/1 Barlow,sans-serif;width:18px;color:#fff}
details.ver[open]>summary::before{content:"\\2212"}
details.ver .vt{font-size:18px;font-weight:600}
details.ver .vn{color:var(--mute);font-size:13px;letter-spacing:.1em;text-transform:uppercase}
.status td:nth-child(3){color:var(--mute)}
</style>
</head>"""
    head = head.replace("</head>", css, 1)
    return head + body_html(d) + foot


def body_html(d):
    t = d["total"]
    secs = []
    for s in d["sections"]:
        rows = "".join(
            f'<tr><td>{md(i["feature"])}</td><td><span class="pill {ST[i["status"]][0]}">{ST[i["status"]][1]}</span></td><td>{md(i["note"])}</td></tr>'
            for i in s["items"])
        secs.append(f'''    <details class="ver"{' open' if s is d["sections"][0] else ''}>
      <summary><span class="vt">{md(s["section"])}</span><span class="vn">{s["present"]} present · {s["partial"]} partial · {s["missing"]} missing</span></summary>
      <div class="status" style="overflow-x:auto;margin-top:16px"><table><thead><tr><th>{d["reference"]} feature</th><th>Status</th><th>Propagon</th></tr></thead><tbody>{rows}</tbody></table></div>
    </details>''')
    body = f'''<main class="band page">
<div class="wrap">
  <span class="cap">QuaDRiGa parity · generated from the simulator's docs/quadriga-parity.md</span>
  <h1 style="margin-top:12px">QuaDRiGa parity checklist</h1>
  <p class="lead">Every class, method, option, scenario, antenna model and documented behaviour of {d["reference"]}, and where Propagon stands on it. Releases 1.3 to 1.9 closed the gaps that public sources allow; 2.0 is complete.</p>
  <div class="kpis" style="margin-top:32px"><span><b>{t["score"]:.0f} %</b>parity (partial counts half)</span><span><b>{t["present"]}</b>present</span><span><b>{t["partial"]}</b>partial</span><span><b>{t["missing"]}</b>missing</span><span><b>{t["total"]}</b>features audited</span></div>
  <div class="bar" role="img" aria-label="{t["score"]:.0f} percent" style="margin-top:20px"><i style="width:{t["score"]}%"></i></div>
  <div style="margin-top:40px">
{chr(10).join(secs)}
  </div>
  <p style="color:var(--mute);margin-top:40px">QuaDRiGa is developed by Fraunhofer HHI and licensed for non-commercial use. Propagon is an independent implementation written from the 3GPP specifications and the published literature, and contains no QuaDRiGa code or configuration files. See the <a href="../releases/#next" style="text-decoration:underline">release plan</a>.</p>
</div>
</main>'''
    return body


def main(src):
    d = json.loads(Path(src).read_text(encoding="utf-8"))
    shutil.copy(src, ROOT / "data" / "quadriga-parity.json")
    PAGE.write_text(page(d), encoding="utf-8")
    s = RELEASES.read_text(encoding="utf-8")
    a = s.index("<!-- parity:start -->") + len("<!-- parity:start -->")
    b = s.index("<!-- parity:end -->")
    s = s[:a] + "\n    " + progress_block(d) + "\n    " + s[b:]
    RELEASES.write_text(s, encoding="utf-8")
    print(json.dumps(d["total"]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT.parent / "propagon" / "docs" / "quadriga-parity.json"))
