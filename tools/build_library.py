"""Build the scenario and antenna library: downloadable files plus docs/src/library.html.

Needs the propagon package (pip install propagon, or pip install -e from a clone).

    python3 tools/build_library.py && python3 tools/build_docs.py

Writes
  data/library/scenarios/<table>.json   every bundled parameter table and utility table
  data/library/antennas/<kind>.qdant    every predefined antenna array (2 degree grid)
  data/library/index.json               what is in the library, with the Propagon version
  data/library/propagon-library.zip     all of the above in one file
  docs/src/library.html                 the docs page (generated: edit this script, not the page)
"""
import html
import inspect
import json
import zipfile
from pathlib import Path

import propagon as pg
from propagon import arrayant
from propagon.scenarios import generic, tr38901, tr38811, tr36873, tr37885

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "library"
RES_DEG = 2.0

# name -> (spec, environment) for the scenarios that are built into the code
BUILT_IN = [
    ("UMa", "TR 38.901", "Urban macro, 25 m BS (Rel-19 tables by default, release=18 for the old ones)"),
    ("UMi", "TR 38.901", "Urban micro street canyon, 10 m BS (alias UMi-StreetCanyon)"),
    ("RMa", "TR 38.901", "Rural macro, 35 m BS"),
    ("SMa", "TR 38.901 Rel-19", "Suburban macro, 35 m BS"),
    ("SMa-SparseVegetation", "TR 38.901 Rel-19", "Suburban macro with sparse vegetation loss"),
    ("SMa-DenseVegetation", "TR 38.901 Rel-19", "Suburban macro with dense vegetation loss"),
    ("InH-Office-Mixed", "TR 38.901", "Indoor office, mixed LOS probability (alias InH, InH-Office)"),
    ("InH-Office-Open", "TR 38.901", "Indoor office, open-plan LOS probability"),
    ("InF-SL", "TR 38.901", "Indoor factory, sparse clutter, low BS (alias InF)"),
    ("InF-DL", "TR 38.901", "Indoor factory, dense clutter, low BS"),
    ("InF-SH", "TR 38.901", "Indoor factory, sparse clutter, high BS"),
    ("InF-DH", "TR 38.901", "Indoor factory, dense clutter, high BS"),
    ("InF-HH", "TR 38.901", "Indoor factory, BS and UE both high"),
    ("3D-UMa", "TR 36.873", "LTE 3D urban macro"),
    ("3D-UMi", "TR 36.873", "LTE 3D urban micro"),
    ("V2X-Urban", "TR 37.885", "Vehicle-to-vehicle, urban grid"),
    ("V2X-Highway", "TR 37.885", "Vehicle-to-vehicle, highway"),
    ("NTN-DenseUrban", "TR 38.811", "Satellite to ground, dense urban"),
    ("NTN-Urban", "TR 38.811", "Satellite to ground, urban"),
    ("NTN-Suburban", "TR 38.811", "Satellite to ground, suburban"),
    ("NTN-Rural", "TR 38.811", "Satellite to ground, rural"),
    ("NTN-HAPS-DenseUrban", "TR 38.811", "High-altitude platform, dense urban"),
    ("NTN-HAPS-Urban", "TR 38.811", "High-altitude platform, urban"),
    ("NTN-HAPS-Suburban", "TR 38.811", "High-altitude platform, suburban"),
    ("NTN-HAPS-Rural", "TR 38.811", "High-altitude platform, rural"),
]

ANTENNAS = {
    "omni": "Isotropic radiator, vertical polarization",
    "dipole": "Short dipole (alias short-dipole)",
    "half-wave-dipole": "Half-wave dipole",
    "patch": "Patch antenna, 90 degree beamwidths",
    "custom": "Element with chosen azimuth and elevation beamwidths and rear gain",
    "parametric": "Parametric pattern A, B, C, D",
    "3gpp-macro": "Macro sector antenna, 70 degree / 10 degree beamwidths, 15 degree tilt",
    "3gpp-3d": "TR 38.901 Table 7.3-1 element (65 degree, 8 dBi), panel of M x N",
    "3gpp-mmw": "TR 38.901 multi-panel mmWave array (Mg x Ng panels of M x N, dual-polarized)",
    "xpol": "Crossed +/-45 degree element",
    "lhcp-dipole": "Left-hand circular crossed dipoles",
    "rhcp-dipole": "Right-hand circular crossed dipoles",
    "lhcp-rhcp-dipole": "Both circular polarizations, two ports",
    "ula2": "Uniform linear array of 2 dipoles",
    "ula4": "Uniform linear array of 4 dipoles",
    "ula8": "Uniform linear array of 8 dipoles",
    "multi": "Vertical column of 8 elements with electrical tilt",
    "parabolic": "Parabolic dish, 0.15 m radius at 20 GHz",
    "vehicular": "TR 37.885 vehicle antenna, front rooftop, 5.9 GHz",
}
# arrays whose pattern file would be tens of MB: generate them in Python instead
NO_FILE = {"3gpp-mmw"}


def esc(s):
    return html.escape(str(s), quote=True)


def main():
    known = set(tr38901.SCENARIOS) | set(tr38811.NTN_SCENARIOS) | set(tr36873.SCENARIOS_36873) | set(
        tr37885.SCENARIOS_37885)
    for name, _, _ in BUILT_IN:
        assert name in known, name
        pg.get_scenario(name)
    assert set(ANTENNAS) == set(arrayant.GENERATORS) - {"short-dipole"}, set(arrayant.GENERATORS) ^ set(ANTENNAS)

    (OUT / "scenarios").mkdir(parents=True, exist_ok=True)
    (OUT / "antennas").mkdir(parents=True, exist_ok=True)
    for old in list((OUT / "scenarios").glob("*")) + list((OUT / "antennas").glob("*")):
        old.unlink()

    tables = []
    for n in generic.list_tables():
        t = generic.bundled_table(n)
        t.to_json(OUT / "scenarios" / f"{n}.json")
        tables.append(dict(name=n, source=t.source, file=f"scenarios/{n}.json", kind="table"))
    for n, fn in generic.UTILITY.items():
        t = fn()
        t.to_json(OUT / "scenarios" / f"{n}.json")
        tables.append(dict(name=n, source=t.source, file=f"scenarios/{n}.json", kind="utility"))
    for t in tables:
        pg.get_scenario(str(OUT / t["file"]))  # every file loads back

    antennas = []
    for kind, desc in ANTENNAS.items():
        gen = arrayant.GENERATORS[kind]
        entry = dict(name=kind, description=desc, file=None)
        if kind not in NO_FILE:
            takes_res = "res_deg" in inspect.signature(gen).parameters or kind.startswith(("ula", "lhcp", "rhcp"))
            a = arrayant.generate(kind, res_deg=RES_DEG) if takes_res else arrayant.generate(kind)
            path = OUT / "antennas" / f"{kind}.qdant"
            arrayant.write_qdant(path, a)
            arrayant.read_qdant(path)  # loads back
            entry.update(file=f"antennas/{kind}.qdant", ports=int(a.e_theta.shape[0]),
                         kb=round(path.stat().st_size / 1024))
        antennas.append(entry)

    index = dict(propagon_version=pg.__version__, grid_deg=RES_DEG, built_in_scenarios=[
        dict(name=n, spec=s, environment=e) for n, s, e in BUILT_IN], parameter_tables=tables, antennas=antennas)
    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    zpath = OUT / "propagon-library.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUT / "index.json", "propagon-library/index.json")
        for f in sorted((OUT / "scenarios").glob("*.json")) + sorted((OUT / "antennas").glob("*.qdant")):
            z.write(f, f"propagon-library/{f.parent.name}/{f.name}")
    zmb = zpath.stat().st_size / 1e6

    base = "../../data/library/"
    rows_b = "".join(f"<tr><td><code>\"{esc(n)}\"</code></td><td>{esc(s)}</td><td>{esc(e)}</td></tr>"
                     for n, s, e in BUILT_IN)
    rows_t = "".join(
        f"<tr><td><code>\"{esc(t['name'])}\"</code></td><td>{esc(t['source'])}</td>"
        f"<td><a href=\"{base}{t['file']}\" download>JSON</a></td></tr>" for t in tables)
    rows_a = "".join(
        f"<tr><td><code>\"{esc(a['name'])}\"</code></td><td>{esc(a['description'])}</td><td>"
        + (f"<a href=\"{base}{a['file']}\" download>QDANT</a> ({a['ports']} port{'s' if a['ports'] > 1 else ''}, {a['kb']} KB)"
           if a["file"] else "Generate in Python (file would be tens of MB)") + "</td></tr>" for a in antennas)

    page = f"""<!-- Generated by tools/build_library.py from Propagon {pg.__version__}. Edit that script, not this file. -->
<p>Every scenario and antenna that ships with Propagon, in one place. Built-in scenarios are called by name. Parameter tables and antenna patterns can also be downloaded as files, opened in any text editor, changed, and loaded back.</p>
      <p><a class="btn" href="{base}propagon-library.zip" download>Download the whole library (.zip, {zmb:.1f} MB)</a></p>
      <p>The files were written by Propagon {pg.__version__}. The index of everything in the library is <a href="{base}index.json">index.json</a>.</p>

      <h2 id="built-in">Built-in scenarios</h2>
      <p>These are coded models, selected by name with <code>pg.get_scenario(name)</code> or <code>Simulation(scenario=name)</code>. Their parameters depend on frequency, distance and height. See <a href="../scenarios/">Scenarios</a>, <a href="../release-19/">Release 19</a>, <a href="../indoor-factory/">Indoor factory</a> and <a href="../ntn/">NTN</a> for the details.</p>
      <div style="overflow-x:auto"><table><thead><tr><th>Name</th><th>Specification</th><th>Environment</th></tr></thead><tbody>
        {rows_b}
      </tbody></table></div>

      <h2 id="tables">Parameter tables</h2>
      <p>Tables of large- and small-scale parameters in the QuaDRiGa-style key/value format, one file per propagation state. A family name such as <code>"3GPP_38.901_UMa"</code> loads its LOS, NLOS and O2I tables together. Edit a downloaded file and load it as your own scenario (more in <a href="../parameter-tables/">Parameter tables</a>):</p>
<pre><code>import propagon as pg
sc = pg.get_scenario("3GPP_38.901_UMa_NLOS.json")      # a downloaded or edited file
sc = pg.get_scenario(["my_LOS.json", "my_NLOS.json"])  # LOS and NLOS tables of your own</code></pre>
      <div style="overflow-x:auto"><table><thead><tr><th>Name</th><th>Source</th><th>Download</th></tr></thead><tbody>
        {rows_t}
      </tbody></table></div>

      <h2 id="antennas">Antenna arrays</h2>
      <p>Predefined arrays from <code>pg.arrayant.generate(kind, **options)</code>. The files hold the default options sampled on a {RES_DEG:g}° grid, in the QDANT XML format that QuaDRiGa also reads. Load one with <code>pg.read_qdant</code>, or generate it in Python at any resolution and with other options (more in <a href="../antenna-toolbox/">Antenna toolbox</a>):</p>
<pre><code>import propagon as pg
arrays, layout = pg.read_qdant("3gpp-3d.qdant")      # a downloaded file
a = pg.arrayant.generate("3gpp-mmw", M=4, N=8, fc=28e9)  # or build one in code</code></pre>
      <div style="overflow-x:auto"><table><thead><tr><th>Kind</th><th>Description</th><th>Download</th></tr></thead><tbody>
        {rows_a}
      </tbody></table></div>

      <h2 id="contribute">Add to the library</h2>
      <p>Measured parameter tables and antenna patterns are welcome. See the <a href="../contributing/">contribution guide</a>.</p>
"""
    (ROOT / "docs" / "src" / "library.html").write_text(page)
    print(f"{len(tables)} tables, {sum(1 for a in antennas if a['file'])} antenna files, zip {zmb:.2f} MB")


if __name__ == "__main__":
    main()
