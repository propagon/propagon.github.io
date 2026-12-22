"""Check every internal link and anchor on the site.

    python3 tools/check_links.py        (tools/build_docs.py also runs it)

Reads every .html file in the repository (and the URLs in assets/search.json), resolves each
relative href and src, and reports links to files that do not exist and to #anchors that no
element on the target page has. Anchors that a page turns into a redirect with JavaScript (the
old one-page docs anchors on docs/, the old guide anchors on link/ and system/) count as present:
such pages list them in a JSON map after "const m=" or in data-redirects="...", whose targets
are checked like links.
Returns the number of broken links (0 means all good).
"""
import html
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "node_modules", "notebooks"}
_ids = {}


def ids_of(path):
    if path not in _ids:
        s = path.read_text(errors="replace")
        found = set(re.findall(r'\b(?:id|name)="([^"]+)"', s))
        for m in re.finditer(r'const m=(\{.*?\});', s):
            try:
                found |= set(json.loads(m.group(1)))
            except ValueError:
                pass
        for m in re.finditer(r'data-redirects="([^"]+)"', s):
            found |= set(json.loads(html.unescape(m.group(1))))
        _ids[path] = found
    return _ids[path]


def target(base_file, url):
    """(file, fragment) for a relative URL seen from base_file, or None to skip it."""
    if not url or url.startswith(("http:", "https:", "mailto:", "javascript:", "data:", "tel:", "//", "{", "$")):
        return None
    parts = urlsplit(url)
    frag = unquote(parts.fragment)
    path = unquote(parts.path)
    if not path:
        return base_file, frag
    if path.startswith("/"):
        f = ROOT / path.lstrip("/")
    else:
        f = (base_file.parent / path)
    f = Path(*f.parts).resolve() if f.exists() else f
    if path.endswith("/") or (f.exists() and f.is_dir()):
        f = f / "index.html"
    return f, frag


def main():
    broken = []
    files = [p for p in ROOT.rglob("*.html") if not (set(p.relative_to(ROOT).parts) & SKIP_DIRS)
             and "src" not in p.relative_to(ROOT).parts[:2]]
    for f in files:
        s = f.read_text(errors="replace")
        s = re.sub(r"<(script|pre|code)\b.*?</\1>", " ", s, flags=re.S)   # URLs built by code are not links
        urls = [html.unescape(u) for u in re.findall(r'\b(?:href|src)="([^"]*)"', s)]
        for m in re.finditer(r'data-redirects="([^"]+)"', s):              # where the old anchors lead
            urls += json.loads(html.unescape(m.group(1))).values()
        for url in urls:
            t = target(f, url)
            if t is None:
                continue
            tf, frag = t
            rel = f.relative_to(ROOT)
            if not tf.exists():
                broken.append(f"{rel}: {url} (no such file)")
            elif frag and tf.suffix == ".html" and frag not in ids_of(tf):
                broken.append(f"{rel}: {url} (no #{frag} on that page)")
    sj = ROOT / "assets" / "search.json"
    if sj.exists():
        for r in json.loads(sj.read_text()):
            for u in [r.get("u")] + [l[2] for l in r.get("l", []) if l]:
                t = target(ROOT / "index.html", u)
                if t is None:
                    continue
                tf, frag = t
                if not tf.exists():
                    broken.append(f"assets/search.json: {u} (no such file)")
                elif frag and tf.suffix == ".html" and frag not in ids_of(tf):
                    broken.append(f"assets/search.json: {u} (no #{frag} on that page)")
    broken = sorted(set(broken))
    for b in broken[:200]:
        print("broken link:", b)
    if len(broken) > 200:
        print(f"... and {len(broken) - 200} more")
    print(f"links: checked {len(files)} pages, {len(broken)} broken")
    return len(broken)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
