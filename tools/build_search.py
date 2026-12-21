"""Build the site-wide search index assets/search.json.

    python3 tools/build_search.py        (tools/build_docs.py also runs it)

The search box in the top bar of every page (assets/search.js) loads this file. It holds:

  topic     one per docs page, per Propagon Link module and per Propagon System module:
            what Propagon does (w), how the channel or link is generated (h), the syntax
            (c, the first code block), and where to try it (l: guide, Colab tutorial,
            live demo, example script). Built from docs/src, docs/nav.json, link/index.html
            and system/index.html, so it follows the pages when they change.
  section   the h2 sections of longer docs pages (install, quick start, ...)
  demo      every live demo on /demos/, /link/ and /system/ and the home page sections
  tutorial  the Colab notebooks in notebooks/
  example   the example scripts listed on docs/examples

Extra words people type for a topic (CDL, RIS, handover, ...) are in tools/search_aliases.json.
All URLs are relative to the site root.
"""
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SRC = DOCS / "src"
COLAB = "https://colab.research.google.com/github/propagon/propagon.github.io/blob/main/notebooks/"
EXAMPLES = "https://github.com/propagon/propagon/blob/main/examples/"

# Demo sections that belong to each Propagon System module (system/index.html h2 ids)
SYSTEM_DEMOS = {
    "layouts": ["layout-demo"], "traffic": ["traffic-demo"], "scheduling": ["scheduling-demo"],
    "kpis": ["kpi-demo"], "calibration": ["calibration-demo"], "mobility": ["mobility-demo"],
    "mimo": ["mimo-demo", "cellfree-demo"], "duplex": ["duplex-demo"],
    "ntn-isac": ["sensing-demo", "satellite-demo"], "energy": ["energy-demo", "beam-demo"],
    "scale": ["scale-demo"], "twin": ["twin-demo"], "imt2030": ["imt2030-demo", "ns3-demo"], "gpu-rt": ["rtnet-demo", "batched-demo"], "ran": ["ppp-demo", "plan-demo", "carrier-demo", "v2x-demo", "mec-demo"],
}
SYSTEM_EXAMPLES = {
    "layouts": ["01_layouts"], "traffic": ["02_users_traffic"], "scheduling": ["03_scheduling"],
    "kpis": ["04_kpis"], "calibration": ["05_calibration"], "mobility": ["06_mobility"],
    "mimo": ["07_mimo"], "duplex": ["08_duplex"], "ntn-isac": ["09_sensing", "10_satellite"],
    "energy": ["11_energy", "12_ai_ran"], "scale": ["13_scale"], "twin": ["14_twin"],
    "imt2030": ["15_imt2030", "16_ns3"], "gpu-rt": ["17_gpu_rt"], "ran": ["18_planning_ran"],
}
# Propagon Link modules in page order: (demo anchor on /link/, docs heading id, example script)
LINK_MODULES = [("ofdm", "docs", "01_modulation_ofdm"), ("coding", "use-coding", "02_coding"),
                ("rs", "use-rs", "03_reference_signals"), ("rx", "use-rx", "04_receivers"),
                ("val", "use-val", "05_validation"), ("pc", "use-pc", "06_precoding"),
                ("bm", "use-bm", "07_beam_management"), ("la", "use-la", "08_link_adaptation"),
                ("hw", "use-hw", "09_impairments"), ("ab", "use-ab", "10_abstraction"),
                ("wf", "use-wf", "11_waveforms"), ("sn", "use-sn", "12_sensing"),
                ("nx", "use-nx", "13_neural_receiver"), ("nt", "use-nt", "14_ntn"), ("ri", "use-ri", "15_ris"),
                ("pt", "use-pt", "16_pytorch_engine"),
                ("fc", "use-fc", "17_codes"),
                ("ir", "use-ir", "18_iterative"),
                ("ee", "use-ee", "19_e2e")]


def strip(s):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", s)).split())


def prose(s):
    """Running text without code blocks, tables and scripts."""
    s = re.sub(r"<(pre|script|style|table|svg)\b.*?</\1>", " ", s, flags=re.S)
    return strip(s)


def first_code(s, lines=30):
    m = re.search(r"<pre[^>]*>(?:<code[^>]*>)?(.*?)(?:</code>)?</pre>", s, flags=re.S)
    if not m:
        return ""
    code = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip("\n")
    return "\n".join(code.splitlines()[:lines])


def how(s, limit=420):
    """The first paragraphs of explanation, cut at a sentence end."""
    paras = [strip(p) for p in re.findall(r"<(?:p|li)\b[^>]*>(.*?)</(?:p|li)>", re.sub(r"<pre\b.*?</pre>", " ", s, flags=re.S), flags=re.S)]
    text = " ".join((p[:-1] + "." if p.endswith(":") else p) for p in paras if len(p) > 40)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("; "))
    return cut[:end + 1] if end > 120 else cut.rsplit(" ", 1)[0] + " …"


def first_para(s, n=60):
    for p in re.findall(r"<p\b[^>]*>(.*?)</p>", s, flags=re.S):
        t = strip(p)
        if len(t) >= n:
            return t
    return ""


def page_sections(path, url):
    """Sections of a hand-written page: <section id> blocks with their h2 and first paragraph."""
    s = path.read_text()
    out = {}
    parts = re.split(r'(<section\b[^>]*\bid="[^"]+"[^>]*>)', s)
    for i in range(1, len(parts), 2):
        sid = re.search(r'id="([^"]+)"', parts[i]).group(1)
        body = parts[i + 1].split("</section>")[0]
        h = re.search(r"<h[12][^>]*>(.*?)</h[12]>", body, flags=re.S)
        title = strip(h.group(1)) if h else ""
        if not title:
            continue
        out[sid] = {"t": title, "u": f"{url}#{sid}", "d": first_para(body), "x": prose(body)[:400]}
    return out


def main():
    nav = json.loads((DOCS / "nav.json").read_text())
    aliases = json.loads((ROOT / "tools" / "search_aliases.json").read_text())
    aliases.pop("_about", None)
    errors = []
    recs = []

    # Tutorials: notebooks listed on docs/src/tutorials.html
    tut = (SRC / "tutorials.html").read_text()
    notebooks = {}
    for m in re.finditer(r'<div class="nb"><b>(.*?)</b><p>(.*?)</p>.*?notebooks/([0-9a-z_]+)\.ipynb', tut, flags=re.S):
        name = m.group(3)
        title = re.sub(r"^\d+\.\s*", "", strip(m.group(1)))
        notebooks[name] = title
        nb = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text())
        md = " ".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
        md = re.sub(r"\[!\[.*?\]\(.*?\)\]\(.*?\)", " ", md)
        code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        recs.append({"k": "tutorial", "t": title, "u": COLAB + name + ".ipynb", "s": "Colab tutorial",
                     "d": strip(m.group(2)), "x": " ".join(re.sub(r"[#*`>]", " ", md).split())[:1500],
                     "cx": " ".join(code.split())[:1500], "dl": f"notebooks/{name}.ipynb"})

    # Example scripts listed on docs/src/examples.html, with the docs page they belong to
    ex = (SRC / "examples.html").read_text()
    examples, examples_by_doc = {}, {}
    for m in re.finditer(r'<tr><td><a href="([^"]+)"><code>([^<]+)</code></a></td><td>(.*?)</td>(?:<td><a href="\.\./([a-z0-9-]+)/">)?', ex):
        url, file, desc, doc = m.group(1), m.group(2), strip(m.group(3)), m.group(4)
        key = url.replace(EXAMPLES, "").replace(".py", "")
        examples[key] = (file, url)
        if doc:
            examples_by_doc.setdefault(doc, []).append(key)
        recs.append({"k": "example", "t": file, "u": url, "s": "Example script", "d": desc, "x": desc})

    # Demos and page sections
    demos = page_sections(ROOT / "demos" / "index.html", "demos/")
    link_secs = page_sections(ROOT / "link" / "index.html", "link/")
    sys_secs = page_sections(ROOT / "system" / "index.html", "system/")
    home = page_sections(ROOT / "index.html", "")
    for label, secs in (("Live demo", demos), ("Propagon Link demo", link_secs), ("Propagon System demo", sys_secs), ("Home", home)):
        for sid, r in secs.items():
            if sid in ("docs", "roadmap") and label != "Home":
                continue
            recs.append({"k": "demo", "s": label, **r})

    def demo_link(u):
        page, _, sid = u.partition("#")
        table = {"demos/": demos, "link/": link_secs, "system/": sys_secs}.get(page)
        if table is None or sid not in table:
            return None
        return ["demo", "Live demo: " + table[sid]["t"], u]

    def nb_link(name):
        if name not in notebooks:
            errors.append(f"unknown notebook {name}")
            return None
        return ["tutorial", "Colab tutorial: " + notebooks[name], COLAB + name + ".ipynb"]

    def ex_link(key):
        if key not in examples:
            errors.append(f"unknown example {key}")
            return None
        return ["example", "Example script: " + examples[key][0], examples[key][1]]

    def topic(tid, title, sec, url, what, body, links):
        a = aliases.get(tid, {})
        for d in a.get("demo", []):
            links.append(demo_link(d))
        for n in a.get("nb", []):
            links.append(nb_link(n))
        seen, uniq = set(), []
        for l in links:
            if l and l[2] not in seen:
                seen.add(l[2])
                uniq.append(l)
        heads = [strip(h) for h in re.findall(r"<h[23][^>]*>(.*?)</h[23]>", body, flags=re.S)]
        r = {"k": "topic", "id": tid, "t": re.sub(r"\s*\([^()]*\)$", "", title), "s": sec, "u": url, "w": what,
             "h": how(body), "c": first_code(body), "l": uniq, "a": a.get("a", []), "x": prose(body)[:1500]}
        if heads:
            r["hd"] = " ".join(heads)
        recs.append(r)

    # Docs pages
    used = set()
    for g in nav["groups"]:
        for p in g["pages"]:
            if "slug" not in p:
                continue
            slug = p["slug"]
            name = slug or "overview"
            body = (SRC / f"{name}.html").read_text().replace("{{version}}", nav["version"]).replace("{{colab-icon}}", "").replace("{{cards}}", "")
            url = "docs/" + (slug + "/" if slug else "")
            links = []
            if p.get("colab"):
                links.append(nb_link(p["colab"]))
            for m in re.finditer(r'href="\.\./\.\./((?:demos|link|system)/#[a-z0-9-]+)"', body):
                links.append(demo_link(m.group(1)))
            for key in examples_by_doc.get(slug, []):
                links.append(ex_link(key))
            tid = "docs:" + name
            used.add(tid)
            topic(tid, p["title"], g["title"], url, p.get("desc", ""), body, links)
            for hid, t in re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body):
                sec = body.split(f'<h2 id="{hid}">', 1)[1].split("<h2 ", 1)[0]
                recs.append({"k": "section", "t": f'{p["title"]} · {strip(t)}', "u": f"{url}#{hid}", "s": "Docs",
                             "d": first_para(sec, 30), "c": first_code(sec, 12), "x": prose(sec)[:900]})

    # Propagon Link modules: the "Using Propagon Link" docs, split at its h3 headings
    s = (ROOT / "link" / "index.html").read_text()
    docs = s.split('<section class="demo" id="docs">', 1)[1].split("</section>", 1)[0]
    chunks = re.split(r'<h3 id="([^"]+)">(.*?)</h3>', docs)
    blocks = [("docs", "NR modulation and OFDM (module 1)", chunks[0])]
    for i in range(1, len(chunks), 3):
        blocks.append((chunks[i], strip(chunks[i + 1]), chunks[i + 2]))
    if len(blocks) != len(LINK_MODULES):
        errors.append(f"link/index.html: {len(blocks)} docs blocks, expected {len(LINK_MODULES)}")
    for (demo, hid, exkey), (bid, title, body) in zip(LINK_MODULES, blocks):
        if bid != hid:
            errors.append(f"link/index.html: block {bid} where {hid} was expected")
        d = link_secs.get(demo, {})
        tid = "link:" + demo
        used.add(tid)
        topic(tid, title, "Propagon Link", f"link/#{hid}", d.get("t", ""), body,
              [demo_link(f"link/#{demo}"), ex_link("link/" + exkey), nb_link("08_link_level")])

    # Propagon System modules: h2 blocks of the guide on system/index.html
    s = (ROOT / "system" / "index.html").read_text()
    parts = re.split(r'<h2 id="([^"]+)">(.*?)</h2>', s)
    for i in range(1, len(parts), 3):
        hid, title = parts[i], strip(parts[i + 1])
        if hid not in SYSTEM_DEMOS:
            errors.append(f"system/index.html: no demo mapping for h2 #{hid}")
            continue
        body = re.split(r"<section\b|</article>", parts[i + 2], maxsplit=1)[0]
        first = sys_secs.get(SYSTEM_DEMOS[hid][0], {})
        links = [demo_link("system/#" + d) for d in SYSTEM_DEMOS[hid]]
        links += [ex_link("system/" + k) for k in SYSTEM_EXAMPLES[hid]] + [nb_link("09_system_level")]
        tid = "system:" + hid
        used.add(tid)
        topic(tid, title, "Propagon System", f"system/#{hid}", first.get("t", ""), body, links)

    for k in aliases:
        if k not in used:
            errors.append(f"search_aliases.json: unknown topic {k}")
    out = ROOT / "assets" / "search.json"
    out.write_text(json.dumps(recs, separators=(",", ":"), ensure_ascii=False))
    if errors:
        print("\n".join(errors))
        sys.exit(1)
    kinds = {}
    for r in recs:
        kinds[r["k"]] = kinds.get(r["k"], 0) + 1
    print(f"search index: {len(recs)} entries {kinds}, {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
