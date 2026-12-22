"""Check that every page of the site closes the containers it opens.

    python3 tools/check_markup.py        (tools/build_docs.py also runs it)

A browser does not complain about a missing </div> or </section>: it puts everything that follows
inside the open element. When a merge drops two such lines from the demos page, all later demos are
squeezed into a narrow column. This check walks through the container tags of each page and reports
the first one that is not closed, or that is closed in the wrong order.
Returns the number of pages with such a fault (0 means all good).
"""
import re
import sys
from pathlib import Path

from check_links import ROOT, SKIP_DIRS

CONTAINERS = "div|section|main|article|aside|nav|header|footer|details|figure|table|ul|ol|select|button|form"
_TAG = re.compile(rf"<(/?)({CONTAINERS})\b((?:\"[^\"]*\"|'[^']*'|[^>\"'])*)>", re.I)


def blank_scripts(s):
    """The page with comments and the bodies of <script> and <style> blanked (line numbers stay)."""
    keep_lines = lambda m: re.sub(r"[^\n]", " ", m.group(0))
    s = re.sub(r"<!--.*?-->", keep_lines, s, flags=re.S)
    return re.sub(r"(<(script|style)\b[^>]*>)(.*?)(</\2>)",
                  lambda m: m.group(1) + re.sub(r"[^\n]", " ", m.group(3)) + m.group(4), s, flags=re.S | re.I)


def first_fault(s):
    """Where the containers of a page stop matching, as text, or None if all of them match."""
    s = blank_scripts(s)
    line = lambda pos: s.count("\n", 0, pos) + 1
    name = lambda t: f"<{t[0]}{t[1]}> of line {line(t[2])}"
    stack = []
    for m in _TAG.finditer(s):
        tag = m.group(2).lower()
        if not m.group(1):
            i = re.search(r'\bid="([^"]+)"', m.group(3))
            stack.append((tag, f' id="{i.group(1)}"' if i else "", m.start()))
        elif not stack:
            return f"</{tag}> in line {line(m.start())} closes nothing"
        elif stack[-1][0] != tag:
            return f"</{tag}> in line {line(m.start())} comes before the end of {name(stack[-1])}"
        else:
            stack.pop()
    return f"{name(stack[-1])} is never closed" if stack else None


def main():
    files = [p for p in ROOT.rglob("*.html") if not (set(p.relative_to(ROOT).parts) & SKIP_DIRS)
             and "src" not in p.relative_to(ROOT).parts[:2]]
    faults = [(f.relative_to(ROOT), t) for f in sorted(files) if (t := first_fault(f.read_text(errors="replace")))]
    for f, t in faults[:50]:
        print(f"markup: {f}: {t}")
    print(f"markup: checked {len(files)} pages, {len(faults)} with containers that do not match")
    return len(faults)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
