"""Give every script and style sheet of the pages a version in its address.

    python3 tools/build_versions.py        (tools/build_docs.py also runs it)

GitHub Pages lets browsers keep a file for ten minutes. Without a version, a page of a new release could therefore run with
a script or a style of the old one. The version is the start of the file's SHA-256: a file that changed has a new address,
which no browser has kept, and all others stay in the browser. The menu, the search index and the Python package change
more often than the scripts that load them; those scripts ask the server for a newer copy every time instead.
Left alone: mobile/, where a service worker keeps the files of the app together, and py/, a copy of the simulator.
"""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "node_modules", "notebooks", "mobile", "py"}
IN_PAGE = re.compile(r'(<(?:script|link)\b[^>]*?\b(?:src|href)=")([^":?]+\.(?:js|css))(?:\?v=\w*)?(?=")')
IN_SCRIPT = re.compile(r"(')([\w/-]+\.js)(?:\?v=\w*)?(?=')")
LOADERS = ["twin/worker.js", "twin/twin.js", "assets/chrome.js"]     # scripts that load others, the innermost first


def with_versions(file, pattern, base):
    """Write the versions into ``file``, whose addresses start at the directory ``base``. Returns how many there are."""
    count = 0

    def version(m):
        nonlocal count
        target = ROOT / m[2].lstrip("/") if m[2].startswith("/") else base / m[2]
        if m[2].startswith("//") or not target.is_file():
            return m[0]                                               # a file of another site
        count += 1
        return f"{m[1]}{m[2]}?v={hashlib.sha256(target.read_bytes()).hexdigest()[:8]}"

    text = file.read_text(encoding="utf-8")
    new = pattern.sub(version, text)
    if new != text:
        file.write_text(new, encoding="utf-8")
    return count


def main():
    for name in LOADERS:                                             # chrome.js names files from the top of the site
        with_versions(ROOT / name, IN_SCRIPT, ROOT if name == "assets/chrome.js" else (ROOT / name).parent)
    pages = [p for p in ROOT.rglob("*.html") if not (set(p.relative_to(ROOT).parts) & SKIP_DIRS)
             and "src" not in p.relative_to(ROOT).parts[:2]]
    print(f"versions: {sum(with_versions(p, IN_PAGE, p.parent) for p in pages)} addresses on {len(pages)} pages")


if __name__ == "__main__":
    main()
