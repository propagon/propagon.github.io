"""Build the model hub page /models/ from the simulator's model cards.

Reads py/propagon/data/model_cards.json (copied from the simulator), copies each
model's weight file into models/files/, writes models/index.json (the index that
propagon.ai.hub.fetch reads) and models/index.html (one card per model).

    python3 tools/build_models.py
"""
from __future__ import annotations

import hashlib
import html
import json
import shutil
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
PY = SITE / "py" / "propagon"
OUT = SITE / "models"
TEMPLATE = SITE / "overview" / "index.html"

TASKS = [("channel", "Channel models"), ("radio map", "Radio maps"), ("CSI", "CSI feedback and prediction"),
         ("receiver", "Receivers")]


def e(x) -> str:
    return html.escape(str(x), quote=True)


def num(v) -> str:
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1e4 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return e(v)


def lst(v) -> str:
    return ", ".join(num(x) for x in v) if isinstance(v, (list, tuple)) else num(v)


def bench_html(c: dict) -> str:
    b = c.get("benchmarks") or []
    if not b:
        return ""
    rows = "".join(f"<tr><td>{e(r['task'])} ({e(r['method'])})</td><td>{e(r['split'])}</td><td>{num(r['value'])} {e(r['unit'])}</td>"
                   f"<td>{r['rank']} of {r['of']}</td><td>{e(r['best'])} ({num(r['best_value'])})</td></tr>" for r in b)
    return ('<p class="mh">On the <a class="t" href="../benchmarks/">benchmarks</a></p><div class="status" style="overflow-x:auto">'
            '<table><thead><tr><th>Task</th><th>Split</th><th>Score</th><th>Rank</th><th>Best method</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div>')


def card_html(c: dict, url: str) -> str:
    rows = "".join(
        f"<tr><td>{e(m['name'])}</td><td>{num(m['value'])} {e(m.get('unit', ''))}</td>"
        f"<td>{'' if m.get('reference') is None else num(m['reference']) + ' ' + e(m.get('reference_name', ''))}</td>"
        f"<td>{e(m.get('data', ''))}</td></tr>" for m in c["metrics"])
    kv = lambda d: "".join(f"<li><b>{e(k)}:</b> {lst(v)}</li>" for k, v in d.items())
    return f"""
  <article class="mcard" id="{e(c['id'])}">
    <div class="mhead"><div><span class="cap">{e(c['task'])} · since {e(c['introduced'])}</span><h3>{e(c['name'])}</h3><code>{e(c['id'])}</code></div>
      <div class="mbtn"><a class="btn" href="{e(url)}" download>Download ({c['size_bytes'] / 1e3:.0f} kB)</a><a class="t" href="../demos/?model={e(c['id'])}#modelhub">Check it in your browser</a>{f'<a class="t" href="{e(c["docs"])}">Docs</a>' if c.get('docs') else ''}</div></div>
    <p>{e(c['summary'])}</p>
    <div class="mgrid">
      <div><p class="mh">Inputs and outputs</p><ul><li><b>Inputs:</b> {e(c['inputs'])}</li><li><b>Outputs:</b> {e(c['outputs'])}</li><li><b>Weights:</b> {c['parameters']:,}</li></ul>
        <p class="mh">Training data</p><ul>{kv(c['training'])}</ul></div>
      <div><p class="mh">Valid range</p><ul>{kv(c['valid'])}</ul>
        <p class="mh">Limits</p><ul>{''.join(f'<li>{e(x)}</li>' for x in c['limits'])}</ul>
        <p class="mh">Intended uses</p><ul>{''.join(f'<li>{e(x)}</li>' for x in c['uses'])}</ul></div>
    </div>
    <p class="mh">Accuracy on data it was not trained on</p>
    <div class="status" style="overflow-x:auto"><table><thead><tr><th>Metric</th><th>Model</th><th>Reference</th><th>Test data</th></tr></thead><tbody>{rows}</tbody></table></div>
    {bench_html(c)}
    <p class="msmall">Check: {e(c['check']['what'])}, {num(c['check']['value'])} (tolerance {num(c['check']['tolerance'])}), rerun with <code>hub.verify("{e(c['id'])}")</code>. SHA-256 <code>{e(c['sha256'])}</code>. Licence: {e(c['license'])}.</p>
  </article>"""


STYLE = """<style>
.mh-page section{margin-top:clamp(48px,6vw,80px);scroll-margin-top:90px}
.mh-page .lead{max-width:820px}
.mh-page pre{margin:22px 0 0;padding:12px 14px;background:#0a0c0f;border:1px solid var(--line);overflow-x:auto;font:13.5px/1.6 "JetBrains Mono",monospace}
.mlist{margin-top:26px}
.mlist a{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,.7fr) minmax(0,1.5fr) 70px;gap:18px;padding:13px 4px;border-bottom:1px solid var(--line);align-items:center}
.mlist a span{color:var(--mute)}.mlist a:hover{background:#ffffff0d}
.mcard{border:1px solid var(--line);padding:24px 26px;margin-top:22px;scroll-margin-top:90px}
.mcard h3{margin:8px 0 4px}.mcard>p{color:#c4cad2;line-height:1.5;max-width:900px}
.mhead{display:flex;justify-content:space-between;gap:18px;flex-wrap:wrap}
.mbtn{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;font-size:14.5px;font-weight:600}
.mcard a.t{text-decoration:underline;text-underline-offset:4px;text-decoration-color:#ffffff66}
.mgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 34px}
.mcard ul{margin:0 0 8px;padding-left:18px;color:#c4cad2;line-height:1.5}
.mcard .mh{margin:14px 0 6px;font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--mute)}
.mcard .msmall{font-size:13.5px;color:var(--mute);word-break:break-word}
@media(max-width:900px){.mgrid{grid-template-columns:minmax(0,1fr)}.mlist a{grid-template-columns:minmax(0,1fr) 60px}.mlist a span{display:none}}
</style>"""


def main():
    d = json.loads((PY / "data" / "model_cards.json").read_text())
    cards = d["models"]
    files = OUT / "files"
    if files.exists():
        shutil.rmtree(files)
    files.mkdir(parents=True)
    index, urls = [], {}
    for c in cards:
        src = PY / c["file"]
        assert hashlib.sha256(src.read_bytes()).hexdigest() == c["sha256"], f"{c['id']}: weights differ from the card"
        dst = files / src.name
        if not dst.exists():
            shutil.copyfile(src, dst)
        urls[c["id"]] = f"files/{src.name}"
        index.append(dict(id=c["id"], url=urls[c["id"]], sha256=c["sha256"], size_bytes=c["size_bytes"], card=c))
    (OUT / "index.json").write_text(json.dumps(dict(format="propagon-model-index", version=1,
                                                    propagon=d["propagon"], models=index), indent=1) + "\n")

    t = TEMPLATE.read_text()
    head = t[:t.index("<style>")]
    head = head.replace("<title>Overview · Propagon</title>", "<title>Model hub · Propagon</title>")
    head = head.replace(head[head.index('<meta name="description"'):head.index('<meta charset')],
                        '<meta name="description" content="Every trained model in Propagon with its model card: training data, '
                        'valid range, accuracy on unseen data, limits and SHA-256, ready to download. Powered by JuliaSpace LLC.">\n')
    nav = t[t.index("</style>") + len("</style>"):t.index('<main class="band page ov">')]
    nav = nav.replace('data-page="overview"', 'data-page="models"').replace(' aria-current="page"', '')
    nav = nav.replace('<span class="here-l">Overview</span>', '<span class="here-l">Model hub</span>')
    foot = t[t.index("</main>"):]

    total = sum(c["parameters"] for c in cards)
    lines = "".join(f'<a href="#{e(c["id"])}"><b>{e(c["name"])}</b><span>{e(c["task"])}</span>'
                    f'<span>{e(c["metrics"][0]["name"])}: {num(c["metrics"][0]["value"])} {e(c["metrics"][0].get("unit", ""))}</span>'
                    f'<span>{c["size_bytes"] / 1e3:.0f} kB</span></a>' for c in cards)
    groups = ""
    for task, title in TASKS:
        sel = [c for c in cards if c["task"] == task]
        if sel:
            groups += f'\n  <section id="task-{task.replace(" ", "-").lower()}">\n    <h2>{e(title)}</h2>' + \
                      "".join(card_html(c, urls[c["id"]]) for c in sel) + "\n  </section>"
    body = f"""<main class="band page mh-page">
<div class="wrap">
  <span class="cap">Model hub · Propagon {e(d['propagon'])}</span>
  <h1 style="margin-top:12px">Trained models, with their cards</h1>
  <p class="lead">Every trained model in Propagon is here: {len(cards)} models with {total:,} weights in all. Each has a model card that says what it was trained on, where it is valid, how accurate it is on data it never saw (next to the classical method or the 3GPP companies), and where it fails.</p>
  <p class="lead" style="margin-top:14px">Every card also stores a short test with fixed seeds. <code>hub.verify</code> reruns it and checks the weight file's SHA-256, so you can confirm the card on your own machine, or in your browser with the <a class="t" href="../demos/#modelhub">model hub demo</a>.</p>
<pre><code>from propagon.ai import hub
print(hub.table())                         # every model and its headline result
print(hub.card("neural-radio-map").markdown())
model = hub.load("neural-radio-map")        # checks the SHA-256 on the card
hub.verify("csi-compressor-80")            # reruns the card's check
model, card = hub.fetch("csi-predictor")   # downloads from this page's index.json</code></pre>
  <div class="mlist">{lines}</div>{groups}
  <section id="your-models">
    <h2>Your own models</h2>
    <p class="lead"><code>hub.save_model(path, card, model.to_dict())</code> packs a model with its card in one JSON file, and <code>hub.load_file</code> refuses the file if the weights no longer match the card's SHA-256. <code>hub.register(folder)</code> adds a folder of such files to the hub, and <code>hub.fetch(id, index_url)</code> reads any index in the format of <a class="t" href="index.json">index.json</a>. See the <a class="t" href="../docs/model-hub/">model hub docs</a>.</p>
  </section>
</div>
"""
    (OUT / "index.html").write_text(head + STYLE + "\n</head>\n<body>" + nav.split("<body>", 1)[-1] + body + foot)
    print(f"models: {len(cards)} cards, {sum(1 for _ in files.iterdir())} files")


if __name__ == "__main__":
    main()
