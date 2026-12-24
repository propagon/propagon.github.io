"""Build the cross-tool validation page.

    python3 tools/build_cross_tool.py --src ../propagon     # after a release of the simulator
    python3 tools/build_docs.py

data/cross-tool.json is a copy of docs/cross-tool.json in the simulator repository, the report of
tools/cross_tool_validation.py there. Its workflow cross-tool.yml runs the comparison on every
release and prints the file at the end. The demo demos/#crosstool runs a copy of that script,
py/cross_tool_validation.py. --src updates both copies. This writes docs/src/cross-tool-validation.html.
"""
import argparse
import datetime
import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "cross-tool.json"
OUT = ROOT / "docs" / "src" / "cross-tool-validation.html"
REPO = "https://github.com/propagon/propagon/"
OTHERS = ("sionna", "matlab", "neoradium")
BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"
#: curves and marks of the charts: name, tool, key in the results, colour (one per decoder), mark
CURVES = [("Propagon, layered (its default)", "propagon", "bler", BLUE, None),
          ("Propagon, flooding", "propagon", "bler_flooding", ORANGE, None),
          ("Propagon, min-sum", "propagon", "bler_min_sum", AQUA, None),
          ("Sionna", "sionna", "bler", ORANGE, "ring"),
          ("MATLAB", "matlab", "bler", ORANGE, "square"),
          ("NeoRadium", "neoradium", "bler", AQUA, "triangle")]


def small(x):
    """0.0 -> "exact", 4.77e-16 -> "5 · 10<sup>-16</sup>"."""
    if x == 0:
        return "identical"
    m, e = f"{x:.0e}".split("e")
    return f"{m} · 10<sup>−{abs(int(e))}</sup>"


def number(x, digits=2):
    return "" if x is None else f"{x:.{digits}f}".replace("-", "−")


def code(text):
    """Escape a note and set function names, powers and roots."""
    text = re.sub(r"\b(nr[A-Z]\w+|\w+=\d+)", r"<code>\1</code>", html.escape(text))
    text = re.sub(r"\^\(([^)]*)\)|\^(-?\w+)", lambda m: f"<sup>{m[1] or m[2]}</sup>".replace("-", "−"), text)
    return text.replace("sqrt(2)", "√2").replace(" * ", " · ")


def three(values, digits, unit):
    """One number if the links agree, else one per link."""
    x = [number(v, digits).removesuffix(".0") for v in values]
    return f"{x[0] if len(set(x)) == 1 else ' · '.join(x)} {unit}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, help="simulator repository to copy the report and the script from")
    src = ap.parse_args().src
    if src:
        shutil.copyfile(src / "docs" / "cross-tool.json", DATA)
        shutil.copyfile(src / "tools" / "cross_tool_validation.py", ROOT / "py" / "cross_tool_validation.py")
    d = json.loads(DATA.read_text(encoding="utf-8"))
    tools, links, s = d["tools"], d["links"], d["scenario"]
    others = [t for t in OTHERS if t in tools]
    name = {t: tools[t]["name"] for t in tools}
    got = lambda t, k: [l["results"][t][k] for l in links]                       # noqa: E731
    blocks = s["blocks_per_point"] * sum(len(l["snr_db"]) for l in links)
    points = [len(l["snr_db"]) for l in links]
    same = min(sum(p * n for p, n in zip(got(t, "same_decision_percent"), points)) / sum(points) for t in others if t != "neoradium")
    worst = max(abs(x) for t in others for x in got(t, "snr_difference_db"))
    day = datetime.date.fromisoformat(d["date"])
    versions = ", ".join(f"{name[t]} {tools[t]['version']}" for t in ["propagon", *others])

    def equal_bits(t):
        no = [l["name"].split(",")[0] for l in links if not l["results"][t]["coded_bits_equal"]]
        yes = [l["name"].split(",")[0] for l in links if l["results"][t]["coded_bits_equal"]]
        return "identical" if not no else f'identical for {", ".join(yes)}; {" and ".join(no)} differ, see <a href="#differences">below</a>'

    def worst_error(t, key):
        """Largest error over the links whose bits agree; the others send different bits."""
        x = [l["results"][t][key] for l in links if l["results"][t]["coded_bits_equal"]]
        return "not compared" if not x or None in x else small(max(x))

    rows = [("Channel at every antenna pair and subcarrier", lambda t: small(max(got(t, "channel_error")))),
            ("Coded bits", equal_bits),
            ("Resource grid with reference signals", lambda t: worst_error(t, "grid_error")),
            ("OFDM waveform", lambda t: worst_error(t, "waveform_error")),
            ("Decoder", lambda t: links[0]["results"][t]["decoder"]),
            ("Same result for a block, same decoder", lambda t: three(got(t, "same_decision_percent"), 1, "%")),
            ("SNR difference at 10 % block errors", lambda t: three(got(t, "snr_difference_db"), 2, "dB"))]
    out = [
        "<p>One scenario runs end to end in " + (", ".join(name[t] for t in ["propagon", *others[:-1]]) + f" and {name[others[-1]]}. ").replace(
            "MATLAB", "the MATLAB")
        + "All of them get the same ray-traced city, the same data and the same noise samples, and do the rest with their own code. "
        "This lets us compare single blocks of data instead of only averages, so even small differences show up.</p>",
        f'<p>The comparison runs on GitHub for <a href="{REPO}actions/workflows/cross-tool.yml">every release</a> and fails if a '
        f"result leaves its limits; the usual tests repeat a part of it for every change. The numbers on this page are from {day.day} {day:%B %Y}: {versions}. "
        'You can <a href="../../demos/#crosstool">repeat Propagon\'s part in your browser</a> and compare it block by block.</p>',
        '<div class="kpis" style="gap:28px;margin:22px 0">' + "".join(f"<div><b>{n}</b> {t}</div>" for n, t in [
            (len(tools), "tools"), (f"{blocks:,}", "data blocks through each tool"),
            (f'{number(same).removesuffix(".00")} %', "with the same result as in Sionna and MATLAB"),
            (f"{number(worst)} dB", "largest SNR difference")]) + "</div>",
        '<h2 id="agreement">What agrees</h2>',
        "<p>Largest relative error against Propagon over all three links. Where there are three numbers, they are for "
        + ", ".join(l["name"].split(",")[0] for l in links[:-1]) + f' and {links[-1]["name"].split(",")[0]}. '
        "Errors around 10<sup>−16</sup> are the rounding of double-precision numbers.</p>",
        '<div style="overflow-x:auto"><table><thead><tr><th>Compared with Propagon Link</th>'
        + "".join(f"<th>{name[t]}</th>" for t in others) + "</tr></thead><tbody>"
        + "".join(f"<tr><td>{label}</td>" + "".join(f"<td>{cell(t)}</td>" for t in others) + "</tr>" for label, cell in rows)
        + "</tbody></table></div>",
        '<h2 id="curves">Block error rates</h2>',
        "<p>Lines are Propagon with three LDPC decoders, marks are the other tools. A mark should sit on the line of its own colour, "
        "because decoders are only comparable with their own kind: Sionna and MATLAB use flooding belief propagation, NeoRadium "
        "uses layered min-sum." + (" With " + " and ".join(l["name"].split(",")[0] for l in links if not l["results"]["neoradium"]["coded_bits_equal"])
        + ', NeoRadium sends slightly different bits (see <a href="#differences">below</a>), so other blocks fail and its marks scatter around '
        "the line." if "neoradium" in others and not all(got("neoradium", "coded_bits_equal")) else "") + "</p>",
        '<div class="tabs" id="bler"><div class="tablist" role="tablist">'
        + "".join(f'<button type="button" role="tab" data-tab="l{i}">{l["name"]}</button>' for i, l in enumerate(links)) + "</div>"
        + "".join(f'<div class="tabpanel" data-tab="l{i}"><div class="card" style="margin-top:14px"><div id="bler-{i}"></div></div></div>'
                  for i in range(len(links))) + "</div>",
        f'<p>Each point is {s["blocks_per_point"]} blocks. Points without a single block error are left out of the chart and shown as 0 in '
        "its table.</p>",
        "<p>SNR in dB where one block in ten fails, the usual working point of a 5G link:</p>",
        '<div style="overflow-x:auto"><table><thead><tr><th>Link</th><th>Propagon, layered</th><th>Propagon, flooding</th>'
        + "".join(f"<th>{name[t]}</th>" for t in others if t != "neoradium") + "<th>Propagon, min-sum</th>"
        + ("<th>NeoRadium</th>" if "neoradium" in others else "") + "</tr></thead><tbody>"
        + "".join(f'<tr><td>{l["name"]}</td>' + "".join(f"<td>{number(x)}</td>" for x in [
            l["results"]["propagon"]["snr_at_10_percent"], l["results"]["propagon"]["snr_at_10_percent_flooding"],
            *(l["results"][t]["snr_at_10_percent"] for t in others if t != "neoradium"),
            l["results"]["propagon"]["snr_at_10_percent_min_sum"],
            *(l["results"][t]["snr_at_10_percent"] for t in others if t == "neoradium")]) + "</tr>" for l in links)
        + "</tbody></table></div>",
        f'<p>Propagon\'s default, layered belief propagation, gets further in the same {s["decoder_iterations"]} iterations: it needs '
        + " to ".join(number(x, 1) for x in sorted((lambda g: (min(g), max(g)))(
            [l["results"]["propagon"]["snr_at_10_percent_flooding"] - l["results"]["propagon"]["snr_at_10_percent"] for l in links])))
        + " dB less than the flooding decoder.</p>",
        '<h2 id="differences">Where the tools differ, and why</h2>',
        "<p>The first run did not agree everywhere. We followed every difference to its cause; these are the ones that remain, and "
        "the comparison allows for them.</p><ul>"
        + "".join(f"<li><strong>{name[t]}.</strong> {code(n)}</li>" for t in others for n in tools[t]["notes"]) + "</ul>"]
    shipped = [(name[t], [(l["name"].split(",")[0], l["results"][t]["snr_at_10_percent_as_shipped"] - l["results"][t]["snr_at_10_percent"])
                          for l in links]) for t in others if "snr_at_10_percent_as_shipped" in links[0]["results"][t]]
    if shipped:
        out.append("<p>The equalizer scale costs, at 10 % block errors, " + "; ".join(
            f"in {n}: " + ", ".join(f"{number(x)} dB with {m}" for m, x in v) for n, v in shipped) + ".</p>")
    out += [
        '<h2 id="scenario">The scenario</h2><ul>'
        f'<li><strong>City.</strong> A generated city, ray traced once at {s["carrier_ghz"]} GHz with up to {s["paths"]} paths per user. '
        f'{s["users"]} users move at {s["speed_kmh"]} km/h; {s["line_of_sight"]} of them see the base station.</li>'
        f'<li><strong>Signal.</strong> The 5G downlink data channel (PDSCH) on {s["resource_blocks"]} resource blocks with '
        f'{s["subcarrier_spacing_khz"]} kHz spacing, {s["tx_antennas"]} antenna ports at the base station and {s["rx_antennas"]} at the user.</li>'
        "<li><strong>Links.</strong> " + "; ".join(f'{l["name"]} (MCS {l["mcs"]}, {l["transport_block"]:,} bits per block)' for l in links) + ".</li>"
        f'<li><strong>Receiver.</strong> The channel is known, the equalizer is LMMSE, and the LDPC decoder runs {s["decoder_iterations"]} '
        "iterations.</li></ul>",
        '<h2 id="run">Run it yourself</h2>',
        "<p>Each tool runs where it is installed, next to Propagon, and writes its results to one folder:</p>",
        "<pre><code>python tools/cross_tool_validation.py case      --dir out      # needs scipy\n"
        "python tools/cross_tool_validation.py propagon  --dir out\n"
        "python tools/cross_tool_validation.py sionna    --dir out      # environment with Sionna\n"
        "python tools/cross_tool_validation.py neoradium --dir out      # environment with NeoRadium\n"
        "matlab -batch \"addpath tools; cross_tool_matlab('out')\"         # 5G Toolbox\n"
        "python tools/cross_tool_validation.py report    --dir out</code></pre>",
        f'<p>The scripts are <a href="{REPO}blob/main/tools/cross_tool_validation.py">cross_tool_validation.py</a> and '
        f'<a href="{REPO}blob/main/tools/cross_tool_matlab.m">cross_tool_matlab.m</a>. MATLAB needs a licence on your own computer, and '
        "NeoRadium has a licence of its own that limits its use: check it before you install it.</p>",
        '<h2 id="limits">What this does not test</h2>',
        "<p>Channel estimation, retransmissions, synchronization and the control channels are not part of this comparison. "
        '<a href="../link-validation/">Link validation</a> tests the uplink receiver of Propagon Link, with channel estimation and '
        'retransmissions, against the requirements of TS 38.104, and <a href="../calibration/">Calibration</a> compares the channel '
        "models with 3GPP results.</p>",
        '<p style="font-size:14px;color:var(--mute)">Sionna is a product of NVIDIA, MATLAB and 5G Toolbox are products of The MathWorks, and '
        "NeoRadium is a product of InterDigital. Propagon is independent of these companies and not endorsed by them. Their tools were run "
        "unmodified, and Propagon contains none of their code.</p>"]
    span = lambda x: [round(x[0] - 0.04 * (x[-1] - x[0]), 3), round(x[-1] + 0.04 * (x[-1] - x[0]), 3)]     # noqa: E731
    charts = [dict(x=l["snr_db"], range=span(l["snr_db"]), series=[dict(name=n, color=c, y=l["results"][t][k], **({"shape": m} if m else {}))
                                          for n, t, k, c, m in CURVES if t in tools]) for l in links]
    out.append('<script src="../../assets/charts.js"></script>\n<script>\nfor (const [i, c] of ' + json.dumps(charts, separators=(",", ":"))
               + ".entries()) PGCharts.lineChart(document.getElementById('bler-' + i), {title: 'Block error rate over SNR', yLog: true, "
               "yRange: [0.002, 1], xRange: c.range, xLabel: 'SNR per receive antenna (dB)', yLabel: 'Block error rate', refs: [{y: 0.1, name: '10 % errors'}],\n"
               "  series: c.series.map(s => ({...s, x: c.x, raw: s.y, y: s.y.map(v => v > 0 ? v : NaN), scatter: !!s.shape}))});\n</script>")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {', '.join(tools)}, {blocks} blocks, passed = {d['passed']}")


if __name__ == "__main__":
    main()
