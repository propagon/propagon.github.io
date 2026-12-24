"""Build the drop-down menus of the top bar from docs/menu.json and docs/nav.json.

    python3 tools/build_menu.py        (tools/build_docs.py also runs it)

Writes assets/menu.js, which assets/chrome.js loads on every page, and puts the same top-level
links into the header of the pages that are written by hand. Columns filled from a docs group
pick up new pages from docs/nav.json by themselves. Fails when a menu link has no target.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
# hand-written pages and the menu each one belongs to
PAGES = {"index.html": None, "overview/index.html": "overview", "demos/index.html": "demos", "link/index.html": "demos", "system/index.html": "demos",
         "stack/index.html": "demos", "twin/index.html": "demos", "app/index.html": "demos", "atlas/index.html": "atlas", "benchmarks/index.html": "demos",
         "models/index.html": "demos", "releases/index.html": "releases",
         "forum/index.html": "project", "parity/index.html": "project"}


def menus():
    return json.loads((ROOT / "docs" / "menu.json").read_text())["menus"]


def top_links(base, at=None):
    """The top-level links, which also work without JavaScript."""
    return "".join(f'<a href="{base}{m["href"]}" data-nav="{m["key"]}"{" aria-current=" + chr(34) + "page" + chr(34) if m["key"] == at else ""}>{m["label"]}</a>'
                   for m in menus())


def column(col, groups):
    """One menu column with its links filled in."""
    from build_docs import anchor
    out = {"title": col["title"]}
    if "links" in col:
        out["links"] = col["links"]
    elif "group" in col:
        pages = next(g for g in groups if g["title"] == col["group"])["pages"]
        pages = [p for p in pages if p.get("slug") != ""]       # the docs home has its own link in the menu
        show = [p for p in pages if p.get("slug") in col["pick"]] if "pick" in col else pages
        if "pick" in col:
            show.sort(key=lambda p: col["pick"].index(p["slug"]))
        out["links"] = [{"label": p.get("short", p["title"]), "href": f'docs/{p["slug"]}/'} for p in show]
        if len(show) < len(pages):
            out["links"].append({"label": f"All {len(pages)} pages", "href": "docs/#" + anchor(col["group"]), "more": 1})
    elif "packages" in col:
        out["links"] = []
        for g in groups:
            if g["section"] == "api":
                name = g["title"].split("· ")[-1]
                out["links"].append({"label": name, "href": f"docs/api/{name}/", "code": 1})
    elif "topics" in col:
        name = col["topics"]
        g = next(g for g in groups if g["title"].split("· ")[-1] == name)
        topics = dict.fromkeys(p["topic"] for p in g["pages"] if p.get("topic"))
        out["links"] = [{"label": t, "href": f"docs/api/#{anchor(name + ' ' + t)}"} for t in topics]
        out["wide"] = 1
    return out


def main():
    from build_search import load_nav
    from check_links import ids_of, target
    groups = load_nav()["groups"]
    data, bad = [], []
    for m in menus():
        m = {**m, "columns": [column(c, groups) for c in m.get("columns", [])]}
        data.append(m)
        links = [m] + [x for c in m["columns"] for x in c["links"]] + m.get("row", [])
        for x in links:
            t = target(ROOT / "index.html", x["href"])
            if t and (not t[0].exists() or t[1] and t[1] not in ids_of(t[0])):
                bad.append(x["href"])
    if bad:
        print("menu.json: no such page or anchor:", ", ".join(bad))
        sys.exit(1)
    (ROOT / "assets" / "menu.js").write_text(
        "/* Written by tools/build_menu.py from docs/menu.json and docs/nav.json; loaded by assets/chrome.js. */\n"
        "window.PROPAGON_MENU = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    for name, at in PAGES.items():
        f = ROOT / name
        s = f.read_text()
        base = "../" * name.count("/")
        new, n = re.subn(r'(<div class="links">\s*).*?(\s*</div>)', lambda k: k[1] + top_links(base, at) + k[2], s, count=1, flags=re.S)
        if not n:
            print(f"{name}: no top bar found")
            sys.exit(1)
        if new != s:
            f.write_text(new)
    print(f"menu: {len(data)} menus, {sum(len(c['links']) for m in data for c in m['columns'])} links")


if __name__ == "__main__":
    main()
