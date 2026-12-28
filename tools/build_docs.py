"""Build the multi-page docs under docs/ from docs/nav.json and docs/src/*.html.

Edit a page's content in docs/src/<slug>.html (docs/src/overview.html is the docs home),
add or move pages in docs/nav.json, then run:

    python3 tools/build_docs.py

It writes docs/<slug>/index.html for every page (header, sidebar, "on this page" list,
previous/next links and footer are generated) and docs/index.html, then runs
tools/build_search.py, which writes the site-wide search index assets/search.json. Links inside docs/src are written as seen from a page one folder deep:
"../install/" is another docs page, "../../demos/" is the demos page.
Content can use {{version}} for the current release from nav.json, and {{year}} for the year it came out.

Generated sections: a group {"include": "nav-api.json"} in nav.json is replaced by the
groups in docs/nav-api.json (written by tools/build_api.py; docs/nav-tutorials.json by
tools/build_tutorials.py). Their pages have slugs with a slash ("api/propagon.raytrace"),
so they sit two folders deep; their sources use {{docs}} (path to docs/) and {{root}}
(path to the site root) instead of fixed "../" prefixes. Groups with "collapsed": true
fold in the sidebar unless the current page is in them.
Sections: the tabs above every docs page are nav.json's "sections"; a group belongs to the one
named in its "section" (default "guides"), and the sidebar shows the groups of one section only.
The modules of the API section are grouped by the topics in docs/api-topics.json.
The menus of the top bar come from docs/menu.json (tools/build_menu.py, run by this script).
After building, tools/check_links.py checks every internal link and anchor of the site.
tools/check_markup.py checks that every page closes the containers it opens, and tools/check_roadmap.py
that the dots, labels and tables of the roadmap agree.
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
COLAB_ICON = ('<svg width="22" height="14" viewBox="0 0 44 28" aria-hidden="true"><path d="M14 4a10 10 0 1 0 7.07 17.07l-3.54-3.54A5 5 0 1 1 14 9a5 5 0 0 1 3.53 1.46l3.54-3.53A10 10 0 0 0 14 4zm16 0a10 10 0 0 0-7.07 2.93l3.54 3.53A5 5 0 1 1 30 19a5 5 0 0 1-3.53-1.46l-3.54 3.53A10 10 0 1 0 30 4z" fill="#f9ab00"/></svg>')
GH_EDIT = "https://github.com/propagon/propagon.github.io/blob/main/docs/src/"
LOGO = ('<svg width="26" height="26" viewBox="0 0 32 32" aria-hidden="true"><path d="M4 26 L16 5 L28 26" '
        'fill="none" stroke="#fff" stroke-width="2.6" stroke-linejoin="round"/><path d="M10 26 a6 6 0 0 1 12 0" '
        'fill="none" stroke="#fff" stroke-width="2"/></svg>')
FLOGO = LOGO.replace('width="26" height="26"', 'width="20" height="20"')


def header(base, page="docs", at="docs"):
    """The top bar. page: which page this is (label on phones), at: the menu it belongs to."""
    from build_menu import top_links
    label = {"docs": "Docs", "api": "API", "atlasdocs": "Atlas docs"}[page]
    return f'''<header class="site" data-page="{page}" data-base="{base}">
<nav aria-label="Main">
  <a class="logo" href="{base}" aria-label="Propagon home">
    {LOGO}<span class="wm">Propagon</span></a>
  <div class="links">
    {top_links(base, at)}
  </div>
  <div class="here"><button class="here-btn" type="button" aria-expanded="false" aria-controls="here-menu"><span class="here-t"><span class="here-l">{label}</span></span><span class="here-s"></span><span class="here-dots" aria-hidden="true"></span></button></div>
  <a class="btn" href="https://github.com/propagon/propagon">GitHub</a>
</nav>
<div class="here-menu" id="here-menu" hidden></div>
</header>'''


def footer(base):
    return f'''<footer class="site">
  <div class="foot">
    <div class="fl">
      <div class="fb">{FLOGO}<b>Propagon</b><span>Open channel simulator for 6G</span></div>
      <p>Open-source Python channel modelling. Every demo on this site runs entirely in your browser.</p>
    </div>
    <div class="pw"><span>Propagon © 2026</span><span class="sep">·</span><span class="pwj"><img class="jslogo" src="{base}assets/juliaspace-logo-white.png" alt="JuliaSpace logo" width="14" height="23">Powered by <b>JuliaSpace LLC</b></span></div>
  </div>
</footer>'''


def edit_url(p, name):
    """Where to change a page: its docs/src file, or for generated pages what they are made from."""
    e = p.get("edit")
    if not e:
        return f"{GH_EDIT}{name}.html"
    if e.startswith("propagon:"):
        return "https://github.com/propagon/propagon/blob/main/" + e.split(":", 1)[1]
    return "https://github.com/propagon/propagon.github.io/blob/main/" + e


def anchor(title):
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", " ", s))


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_known_issues
    build_known_issues.main()
    from build_search import load_nav
    nav = load_nav()
    version = nav["version"]
    pages = []                       # internal pages in reading order
    for g in nav["groups"]:
        for p in g["pages"]:
            p["group"], p["section"] = g["title"], g["section"]
            if "slug" in p:
                pages.append(p)
    sections = {s["id"]: s for s in nav["sections"]}
    by_slug = {p["slug"]: p for p in pages}
    errors = [f"nav.json: group {g['title']} is in an unknown section {g['section']}" for g in nav["groups"] if g["section"] not in sections]
    if errors:
        print("\n".join(errors))
        sys.exit(1)

    def depth(p):
        return 0 if not p["slug"] else p["slug"].count("/") + 1

    def href(p, here):
        """Link from page `here` to nav entry p."""
        up = "../" * depth(here)                    # from docs/<slug>/ up to docs/
        if "slug" in p:
            return up + (p["slug"] + "/" if p["slug"] else "")
        h = p["href"]
        return h if h.startswith("http") else up + "../" + h

    def tabs(here):
        """The docs sections, shown above the page and (on phones) on top of the docs menu."""
        out = []
        for sec in nav["sections"]:
            cur = ' aria-current="true"' if sec["id"] == here["section"] else ""
            out.append(f'<a href="{href(by_slug[sec["slug"]], here) or "./"}"{cur}>{sec["title"]}</a>')
        return "".join(out)

    def sidebar(here):
        """Menu of the current section only: its extra links, then its groups (folding when there are several)."""
        sec = sections[here["section"]]
        groups = [g for g in nav["groups"] if g["section"] == sec["id"]]
        what = "modules" if sec["id"] == "api" else "tutorials" if sec["id"] == "tutorials" else "pages"
        out = [f'<nav class="dsec-m" aria-label="Docs sections">{tabs(here)}</nav>',
               f'<div class="dsearch"><input type="search" placeholder="Filter {what}" aria-label="Filter {what} in this menu" autocomplete="off"></div>',
               '<p class="dnone" hidden>Nothing here has that name. <button type="button">Search the whole site</button></p>']
        if sec.get("links"):
            out.append('<div class="dgroup dextra">' + "".join(f'<a href="{href(x, here)}">{x["title"]}</a>' for x in sec["links"]) + "</div>")
        for i, g in enumerate(groups):
            links, topic = [], None
            for p in g["pages"]:
                if p.get("topic") != topic:
                    topic = p.get("topic")
                    links.append(f'<span class="dtopic">{topic}</span>')
                cur = ' aria-current="page"' if p is here else ""
                ext = ' class="ext"' if "href" in p and p["href"].startswith("http") else ""
                links.append(f'<a href="{href(p, here) or "./"}"{cur}{ext}>{p.get("short", p["title"])}</a>')
            title = g["title"].removeprefix("API · ").removeprefix("Tutorials: ")
            title = title[0].upper() + title[1:] if sec["id"] != "api" else f"<code>{title}</code>"
            if len(groups) > 1:
                op = " open" if i == 0 and sec["id"] != "api" or any(p is here for p in g["pages"]) or here["slug"] == "api" and i == 0 else ""
                out.append(f'<details class="dgroup dfold"{op}><summary><span>{title}</span><i>{len(g["pages"])}</i></summary>')
                out += links
                out.append("</details>")
            else:
                out.append(f'<div class="dgroup"><p>{title}</p>')
                out += links
                out.append("</div>")
        return "\n".join(out)

    def section_cards(here):
        """One card per docs section, for the docs home."""
        out = ['<div class="dcards three">']
        for sec in nav["sections"]:
            if sec["slug"] == here["slug"]:
                continue
            n = sum(len([p for p in g["pages"] if "slug" in p]) for g in nav["groups"] if g["section"] == sec["id"])
            out.append(f'<a class="dcard" href="{href(by_slug[sec["slug"]], here)}"><span class="dc-k">{n} pages</span><b>{sec["title"]}</b><span>{sec["desc"]}</span></a>')
        out.append("</div>")
        return "\n".join(out)

    def cards(here):
        """Every guide, one card per group."""
        out = ['<div class="dcards">']
        for g in nav["groups"]:
            if g["section"] != "guides":
                continue
            items = "".join(f'<a href="{href(p, here)}">{p.get("short", p["title"])}</a>' for p in g["pages"] if p.get("slug") != "")
            out.append(f'<div class="dgcard" id="{anchor(g["title"])}"><b>{g["title"]}</b>{items}</div>')
        out.append("</div>")
        return "\n".join(out)

    def api_topics(here):
        """The modules of every package by topic, for the API overview."""
        out = ['<h2 id="topics">Find a module by topic</h2>']
        for g in nav["groups"]:
            if g["section"] != "api":
                continue
            package = g["title"].split("· ")[-1]
            mods, topics = [p for p in g["pages"] if p["slug"] not in ("api", "api/genindex", "api/" + package)], {}
            for p in mods:
                topics.setdefault(p.get("topic", ""), []).append(p)
            out.append(f'<h3 class="api-pkg" id="{anchor(package)}"><a href="{href(by_slug["api/" + package], here)}">{package}</a></h3>\n<div class="dcards three">')
            for t, ps in topics.items():
                items = "".join(f'<a href="{href(p, here)}" title="{html.escape(p.get("desc", ""))}">{p.get("short", p["title"])}</a>' for p in ps)
                head = f"<b>{t}</b>" if t else ""
                out.append(f'<div class="dgcard mods" id="{anchor(package + " " + t)}">{head}{items}</div>')
            out.append("</div>")
        return "\n".join(out)

    redirects = {}
    for i, p in enumerate(pages):
        slug = p["slug"]
        name = "overview" if slug == "" else slug
        body = (SRC / f"{name}.html").read_text()
        d = depth(p)
        base = "../" * (d + 1)
        body = body.replace("{{docs}}", "../" * d).replace("{{root}}", base)
        # names of scripts in a table may break after an underscore, and only there
        body = re.sub(r"<td>(<a [^>]*>)<code>(\w+\.py)</code>", lambda m: f'<td>{m[1]}<code class="file">{m[2].replace("_", "_<wbr>")}</code>', body)
        body = body.replace("{{colab-icon}}", COLAB_ICON).replace("{{version}}", version).replace("{{year}}", nav["released"][:4])
        if slug == "":
            body = body.replace("{{sections}}", section_cards(p)).replace("{{cards}}", cards(p))
        if slug == "api":
            body = body.replace('<h2 id="top-level">', api_topics(p) + '\n<h2 id="top-level">', 1)
        heads = re.findall(r'<h2 id="([^"]+)"[^>]*>(.*?)</h2>', body)
        toc = "".join(f'<a href="#{hid}">{strip_tags(re.sub(r"<span class=.k.>.*?</span>", "", t)).strip()}</a>' for hid, t in heads)
        prev_p = pages[i - 1] if i > 0 and pages[i - 1]["section"] == p["section"] else None
        next_p = pages[i + 1] if i + 1 < len(pages) and pages[i + 1]["section"] == p["section"] else None
        pager = '<nav class="dpager" aria-label="Previous and next page">'
        pager += (f'<a class="prev" href="{href(prev_p, p)}"><span>Previous</span>{prev_p.get("short", prev_p["title"])}</a>' if prev_p else "<span></span>")
        pager += (f'<a class="next" href="{href(next_p, p)}"><span>Next</span>{next_p.get("short", next_p["title"])}</a>' if next_p else "<span></span>")
        pager += "</nav>"
        added = f' <span class="added">Added in {p["added"]}</span>' if p.get("added") else ""
        if p.get("colab"):
            added += (f' <a class="colab" href="{COLAB}{p["colab"]}.ipynb">{COLAB_ICON}Run the tutorial in Colab</a>')
        title = "Propagon documentation" if slug == "" else p["title"]
        sec = sections[p["section"]]
        trail = [f'<a href="{"../" * d}">Docs</a>']
        if slug != sec["slug"] and sec["id"] != "guides":
            trail.append(f'<a href="{href(by_slug[sec["slug"]], p)}">{sec["title"]}</a>')
        package = p["group"].split("· ")[-1]
        if sec["id"] == "api" and "api/" + package in by_slug and slug.startswith("api/propagon") and slug != "api/" + package:
            trail.append(f'<a class="mod" href="{href(by_slug["api/" + package], p)}">{package}</a>')
        elif sec["id"] in ("guides", "tutorials") and p["group"].removeprefix("Tutorials: ") != sec["title"]:
            trail.append(p["group"].removeprefix("Tutorials: "))
        if p.get("topic"):
            trail.append(p["topic"])
        crumb = "" if slug == "" else f'<p class="crumb">{"<span>/</span>".join(trail)}</p>'
        page, at = ("api", "api") if sec["id"] == "api" else ("atlasdocs", "atlas") if sec["id"] == "atlas" else ("docs", "docs")
        h1 = ' class="mod"' if slug.startswith("api/propagon") else ""
        desc = p.get("desc", "")
        head_extra = ""
        if slug == "":
            for q in pages:
                for o in q.get("old", []):
                    redirects[o] = q["slug"] + "/"
            head_extra = ("<script>(()=>{const m=" + json.dumps(redirects, separators=(",", ":")) +
                          ";const h=location.hash.slice(1);if(m[h])location.replace(m[h]);})();</script>\n")
        page_title = "Docs · Propagon" if slug == "" else f'{p["title"]} · Propagon docs'
        doc = f'''<!DOCTYPE html>
<html lang="en">
<head>
<title>{html.escape(page_title)}</title>
<meta name="description" content="{html.escape(desc + ' Propagon, the open-source Python channel model simulator for 6G. Powered by JuliaSpace LLC.')}">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#000000">
<link rel="icon" href="/favicon.ico?v=2" sizes="48x48">
<link rel="icon" href="/favicon.svg?v=2" type="image/svg+xml">
<link rel="icon" href="/assets/icons/favicon-32.png?v=2" sizes="32x32" type="image/png">
<link rel="icon" href="/assets/icons/favicon-16.png?v=2" sizes="16x16" type="image/png">
<link rel="apple-touch-icon" href="/apple-touch-icon.png?v=2">
<link rel="manifest" href="/site.webmanifest?v=2">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="{base}assets/site.css">
<link rel="stylesheet" href="{base}assets/chrome.css">
<link rel="stylesheet" href="{base}docs/docs.css">
{head_extra}</head>
<body>
{header(base, page, at)}
<main class="page dpage" data-docs-base="{"../" * d}">
<nav class="dsec" aria-label="Docs sections"><div>{tabs(p)}</div></nav>
<div class="dbar"><button class="dmenu-btn" type="button" aria-expanded="false" aria-controls="dside"><span aria-hidden="true"></span>{sec["title"]} menu</button><span class="dbar-t">{html.escape(p.get("short", p["title"]))}</span></div>
<div class="dgrid">
<aside class="dside" id="dside" aria-label="Documentation">
<div class="dver">Propagon v{version} · <a href="https://github.com/propagon/propagon/blob/main/CHANGELOG.md">Changelog</a></div>
{sidebar(p)}
</aside>
<article class="doc">
{crumb}
<h1{h1}>{html.escape(title)}</h1>{added}
{body}
<p class="dedit"><a href="{edit_url(p, name)}">{"Edit this page on GitHub" if not p.get("edit") else "Generated page · source on GitHub"}</a></p>
{pager}
</article>
<nav class="dtoc" aria-label="On this page">{"<p>On this page</p>" + toc if toc else ""}</nav>
</div>
</main>
{footer(base)}
<script src="{base}assets/chrome.js"></script>
<script src="{base}docs/docs.js"></script>
</body>
</html>
'''
        out = DOCS / "index.html" if slug == "" else DOCS / slug / "index.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc)
    print(f"built {len(pages)} pages")
    import build_menu
    build_menu.main()
    import build_search
    build_search.main()
    import build_versions
    build_versions.main()
    import check_links
    import check_markup
    import check_roadmap
    if check_links.main() + check_markup.main() + check_roadmap.main():
        sys.exit(1)


if __name__ == "__main__":
    main()
