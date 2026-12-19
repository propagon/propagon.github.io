"""Build the multi-page docs under docs/ from docs/nav.json and docs/src/*.html.

Edit a page's content in docs/src/<slug>.html (docs/src/overview.html is the docs home),
add or move pages in docs/nav.json, then run:

    python3 tools/build_docs.py

It writes docs/<slug>/index.html for every page (header, sidebar, "on this page" list,
previous/next links and footer are generated), docs/index.html, and the search index
docs/search.json. Links inside docs/src are written as seen from a page one folder deep:
"../install/" is another docs page, "../../demos/" is the demos page.
Content can use {{version}} for the current release from nav.json.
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


def header(base):
    return f'''<header class="site" data-page="docs" data-base="{base}">
<nav aria-label="Main">
  <a class="logo" href="{base}" aria-label="Propagon home">
    {LOGO}<span class="wm">Propagon</span></a>
  <div class="links">
    <a href="{base}#thz" data-nav="tech">Technology</a><a href="{base}#progress" data-nav="progress">Progress</a><a href="{base}#next" data-nav="next">Next version</a><a href="{base}demos/" data-nav="demos">Demos</a><a href="{base}docs/" data-nav="docs" aria-current="page">Docs</a><a href="{base}#cite" data-nav="pubs">Publications</a>
  </div>
  <div class="here"><button class="here-btn" type="button" aria-expanded="false" aria-controls="here-menu"><span class="here-t"><span class="here-l">Docs</span></span><span class="here-s"></span><span class="here-dots" aria-hidden="true"></span></button></div>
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


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", " ", s))


def main():
    nav = json.loads((DOCS / "nav.json").read_text())
    version = nav["version"]
    pages = []                       # internal pages in reading order
    for g in nav["groups"]:
        for p in g["pages"]:
            p["group"] = g["title"]
            if "slug" in p:
                pages.append(p)
    slugs = {p["slug"] for p in pages}
    errors = []

    def href(p, here):
        """Link from page `here` to nav entry p."""
        up = "../" if here["slug"] else ""          # from docs/<slug>/ up to docs/
        if "slug" in p:
            return up + (p["slug"] + "/" if p["slug"] else "")
        h = p["href"]
        return h if h.startswith("http") else up + "../" + h

    def sidebar(here):
        out = ['<div class="dsearch"><input type="search" placeholder="Search the docs" aria-label="Search the docs" autocomplete="off"><kbd>/</kbd><div class="dresults" role="listbox" hidden></div></div>']
        for g in nav["groups"]:
            out.append(f'<div class="dgroup"><p>{g["title"]}</p>')
            for p in g["pages"]:
                cur = ' aria-current="page"' if p is here else ""
                ext = ' class="ext"' if "href" in p and p["href"].startswith("http") else ""
                out.append(f'<a href="{href(p, here)}"{cur}{ext}>{p.get("short", p["title"])}</a>')
            out.append("</div>")
        return "\n".join(out)

    def cards(here):
        out = ['<div class="dcards">']
        for g in nav["groups"]:
            items = "".join(f'<a href="{href(p, here)}">{p.get("short", p["title"])}</a>' for p in g["pages"] if p.get("slug") != "")
            out.append(f'<div class="dgcard"><b>{g["title"]}</b>{items}</div>')
        out.append("</div>")
        return "\n".join(out)

    index = []
    redirects = {}
    for i, p in enumerate(pages):
        slug = p["slug"]
        name = "overview" if slug == "" else slug
        body = (SRC / f"{name}.html").read_text()
        base = "../" if slug == "" else "../../"
        body = body.replace("{{colab-icon}}", COLAB_ICON).replace("{{version}}", version).replace("{{cards}}", cards(p))
        # check links to other docs pages
        for m in re.finditer(r'href="([^"#]*)(#[^"]*)?"', body):
            u = m.group(1)
            target = None
            if slug and re.fullmatch(r"\.\./[a-z0-9-]+/", u):
                target = u[3:-1]
            elif not slug and re.fullmatch(r"[a-z0-9-]+/", u):
                target = u[:-1]
            if target is not None and target not in slugs:
                errors.append(f"{name}: link to missing page {u}")
        heads = re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body)
        toc = "".join(f'<a href="#{hid}">{strip_tags(t).strip()}</a>' for hid, t in heads)
        prev_p = pages[i - 1] if i > 0 else None
        next_p = pages[i + 1] if i + 1 < len(pages) else None
        pager = '<nav class="dpager" aria-label="Previous and next page">'
        pager += (f'<a class="prev" href="{href(prev_p, p)}"><span>Previous</span>{prev_p.get("short", prev_p["title"])}</a>' if prev_p else "<span></span>")
        pager += (f'<a class="next" href="{href(next_p, p)}"><span>Next</span>{next_p.get("short", next_p["title"])}</a>' if next_p else "<span></span>")
        pager += "</nav>"
        added = f' <span class="added">Added in {p["added"]}</span>' if p.get("added") else ""
        if p.get("colab"):
            added += (f' <a class="colab" href="{COLAB}{p["colab"]}.ipynb">{COLAB_ICON}Run the tutorial in Colab</a>')
        title = "Propagon documentation" if slug == "" else p["title"]
        crumb = "" if slug == "" else f'<p class="crumb"><a href="../">Docs</a><span>/</span>{p["group"]}</p>'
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
{header(base)}
<main class="page dpage" data-docs-base="{"" if slug == "" else "../"}">
<div class="dbar"><button class="dmenu-btn" type="button" aria-expanded="false" aria-controls="dside"><span aria-hidden="true"></span>Docs menu</button><span class="dbar-t">{html.escape(p.get("short", p["title"]))}</span></div>
<div class="dgrid">
<aside class="dside" id="dside" aria-label="Documentation">
<div class="dver">Propagon v{version} · <a href="https://github.com/propagon/propagon/blob/main/CHANGELOG.md">Changelog</a></div>
{sidebar(p)}
</aside>
<article class="doc">
{crumb}
<h1>{html.escape(title)}</h1>{added}
{body}
<p class="dedit"><a href="{GH_EDIT}{name}.html">Edit this page on GitHub</a></p>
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
        out.parent.mkdir(exist_ok=True)
        out.write_text(doc)
        text = " ".join(strip_tags(re.sub(r"<pre.*?</pre>", " ", body, flags=re.S)).split())
        code = " ".join(re.findall(r"<code>(.*?)</code>", body))
        index.append({"t": p["title"], "u": slug + "/" if slug else "", "g": p["group"],
                      "h": [[hid, strip_tags(t).strip()] for hid, t in heads],
                      "x": text[:6000], "c": " ".join(strip_tags(code).split())[:3000]})
    (DOCS / "search.json").write_text(json.dumps(index, separators=(",", ":"), ensure_ascii=False))
    if errors:
        print("\n".join(errors))
        sys.exit(1)
    print(f"built {len(pages)} pages, search index {len(json.dumps(index)) // 1024} KB")


if __name__ == "__main__":
    main()
