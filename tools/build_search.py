"""Build the site-wide search index assets/search.json.

    python3 tools/build_search.py        (tools/build_docs.py also runs it)

The search box in the top bar of every page (assets/search.js) loads this file. It holds:

  topic     one per docs page (Propagon Link and System modules have their own pages):
            what Propagon does (w), how the channel or link is generated (h), the syntax
            (c, the first code block), and where to try it (l: guide, Colab tutorial,
            live demo, example script). Built from docs/src and docs/nav.json, so it follows
            the pages when they change.
  section   the h2 sections of longer docs pages (install, quick start, ...)
  demo      every live demo on /demos/, /link/, /system/ and /stack/ and the home page sections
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

def load_nav():
    """docs/nav.json with its {"include": file} groups replaced by the groups in that file.

    Every group gets a "section" (an id from nav["sections"], default "guides"), and the API
    modules are ordered by the topics of docs/api-topics.json: p["topic"] is the topic's name."""
    nav = json.loads((DOCS / "nav.json").read_text())
    groups = []
    for g in nav["groups"]:
        if "include" in g:
            f = DOCS / g["include"]
            if f.exists():
                groups += [{**x, "section": g.get("section", "guides")} for x in json.loads(f.read_text())["groups"]]
            else:
                print(f"warning: {g['include']} missing, its pages are left out")
        else:
            groups.append({**g, "section": g.get("section", "guides")})
    topics = json.loads((DOCS / "api-topics.json").read_text())
    for g in groups:
        if g["section"] == "api":
            order_by_topic(g, topics.get(g["title"].split("· ")[-1]))
    nav["groups"] = groups
    return nav


def order_by_topic(group, topics):
    """Sort the modules of one API group by topic; modules in no topic go last, under "More modules"."""
    if not topics:
        return
    rank = {name: (i, j, title) for i, (title, names) in enumerate(topics) for j, name in enumerate(names)}
    package = group["title"].split("· ")[-1]
    keyed = []
    for k, p in enumerate(group["pages"]):
        short = p.get("short", p["title"])
        if p["slug"] in ("api", "api/genindex", "api/" + package):
            keyed.append(((-1, 0, k), p))
            continue
        i, j, title = rank.get(short) or rank.get(short.split(".")[0] + ".*") or (len(topics), 0, "More modules")
        p["topic"] = title
        keyed.append(((i, j, k), p))
    group["pages"] = [p for _, p in sorted(keyed, key=lambda x: x[0])]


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
    nav = load_nav()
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
    stack_secs = page_sections(ROOT / "stack" / "index.html", "stack/")
    under_secs = page_sections(ROOT / "underground" / "index.html", "underground/")
    for label, secs in (("Live demo", demos), ("Propagon Link demo", link_secs), ("Propagon System demo", sys_secs), ("Network stack demo", stack_secs),
                        ("Home", page_sections(ROOT / "index.html", ""))):
        for sid, r in secs.items():
            if sid not in ("docs", "roadmap"):
                recs.append({"k": "demo", "s": label, **r})
    releases = page_sections(ROOT / "releases" / "index.html", "releases/")
    for sid, r in releases.items():
        recs.append({"k": "section", "s": "Releases", "a": aliases.get("releases:" + sid, {}).get("a", []), **r})

    recs.append({"k": "demo", "s": "Atlas", "t": "Mars and the Moon", "u": "worlds/",
                 "d": "Radio on two other worlds, with a globe, 24 places, a link to the Earth and a solar storm to try.",
                 "x": "Radio on Mars and the Moon: rover, relay satellites, link to the Earth, solar storm, ionosphere, conjunction, dust, radio maps of Jezero, Gale, Apollo 17, the lunar south pole."})
    recs.append({"k": "demo", "s": "Atlas", "t": "Satellites over real cities", "u": "satellites/",
                 "d": "Fly a satellite over 101 real places and see who can reach it from the street. Files to download.",
                 "x": "Satellite channel library: NTN, satcom, LEO pass, line of sight, elevation, skyline, Doppler, S band, Ka band, 2, 20 and 30 GHz, sat-1, dataset."})
    recs.append({"k": "demo", "s": "Atlas", "t": "Under the ground", "u": "underground/",
                 "d": "Fly through tunnels on the Moon and Mars, a metro and a real mine in 3D, with 19 places and three demos to try.",
                 "x": "Radio in tunnels, lava tubes, caves, mines, metros, road tunnels and pipes on the Earth, the Moon and Mars: settlement, colony, corner, crossing, bend, train, roof, buried sensor in soil, rescue call through rock, magnetic loop, leaky feeder."})
    recs.append({"k": "demo", "s": "Atlas", "t": "Under water and at sea", "u": "sea/",
                 "d": "How submarines, ships and underwater vehicles talk: sound, light, coils and very long waves at 28 real places. Send a text through the sea and hear it arrive.",
                 "x": "Underwater communication: submarine, ship, boat, diver, vehicle, AUV, ROV, sensor, buoy, sonar, acoustic modem, sound speed, echoes, noise of the sea, optical link, magnetic induction, "
                      "VLF, evaporation duct, radio past the horizon, Mariana Trench, Strait of Gibraltar, Dover, Singapore, Rotterdam, Bermuda, Baltic, Black Sea, Arctic."})
    # The live twin, a page with one large demo
    tw = (ROOT / "twin" / "index.html").read_text()
    recs.append({"k": "demo", "s": "Live demo", "t": "Live digital twin of a piece of Chicago", "u": "twin/",
                 "d": strip(re.search(r'<p class="lead">(.*?)</p>', tw, re.S)[1]), "x": prose(tw[tw.index("<main"):])[:900]})

    def demo_link(u):
        if u == "twin/":
            return ["demo", "Live demo: a piece of Chicago and its twin", u]
        page, _, sid = u.partition("#")
        table = {"demos/": demos, "link/": link_secs, "system/": sys_secs, "stack/": stack_secs, "underground/": under_secs}.get(page)
        if table is None or sid not in table:
            return None
        return ["demo", "Live demo: " + table[sid]["t"], u]

    def nb_link(name, title=None):
        if name.startswith("tutorials/") and (ROOT / "notebooks" / (name + ".ipynb")).exists():
            return ["tutorial", "Colab notebook: " + (title or name), COLAB + name + ".ipynb"]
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

    # The overview page
    ov = (ROOT / "overview" / "index.html").read_text()
    recs.append({"k": "section", "t": "What is Propagon? · Overview", "u": "overview/", "s": "Overview",
                 "d": strip(re.search(r'<p class="lead">(.*?)</p>', ov, re.S)[1]), "c": "", "x": prose(ov[ov.index("<main"):])[:900]})

    # Docs pages
    used = set()
    for g in nav["groups"]:
        for p in g["pages"]:
            if "slug" not in p or p["slug"] == "api" or p["slug"].startswith("api/"):
                continue                     # the API reference has its own records below
            slug = p["slug"]
            name = slug or "overview"
            body = (SRC / f"{name}.html").read_text().replace("{{version}}", nav["version"]).replace("{{year}}", nav["released"][:4]).replace("{{colab-icon}}", "").replace("{{cards}}", "")
            url = "docs/" + (slug + "/" if slug else "")
            links = []
            if p.get("colab"):
                links.append(nb_link(p["colab"], p.get("title")))
            for m in re.finditer(r'href="\.\./\.\./((?:demos|link|system|stack)/#[a-z0-9-]+|twin/)"', body):
                links.append(demo_link(m.group(1)))
            for key in examples_by_doc.get(slug, []):
                links.append(ex_link(key))
            for m in re.finditer(r'href="' + re.escape(EXAMPLES) + r'([^"]+)\.py"', body):
                links.append(ex_link(m.group(1)))
            tid = "docs:" + name
            used.add(tid)
            topic(tid, p["title"], g["title"], url, p.get("desc", ""), body, links)
            for hid, t in re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body):
                if hid in ("example", "details", "try"):   # the topic record already has these
                    continue
                if slug.startswith("tutorials/") and (hid in ("release", "next", "api") or strip(t) == "Set up"):
                    continue                     # tutorial boilerplate: only the real steps are worth finding
                sec = body.split(f'<h2 id="{hid}">', 1)[1].split("<h2 ", 1)[0]
                recs.append({"k": "section", "t": f'{p["title"]} · {strip(t)}', "u": f"{url}#{hid}", "s": "Docs",
                             "d": first_para(sec, 30), "c": first_code(sec, 12), "x": prose(sec)[:900]})

    # API reference: one record per class and function (tools/build_api.py)
    api = DOCS / "api-search.json"
    if api.exists():
        recs += json.loads(api.read_text())

    for k in aliases:
        if k not in used and k.removeprefix("releases:") not in releases:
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
