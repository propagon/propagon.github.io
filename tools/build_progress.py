"""After a simulator release: write the release history on the Releases page from the simulator's
CHANGELOG.md, and the newest version on that page, on the home page and in the docs (docs/nav.json).

    python3 tools/build_progress.py ../propagon/CHANGELOG.md        (then tools/build_docs.py)

The timeline, the versions and the plan on the Releases page are written by hand.
"""
import html
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASES = ROOT / "releases" / "index.html"


def _link(m):
    to = m[2] if m[2].startswith("https:") else "https://github.com/propagon/propagon/blob/main/" + m[2]
    return f'<a href="{to}" style="text-decoration:underline">{m[1]}</a>'


def md_inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\[([^\]]+)\]\((https://[^)\s]+|(?:docs|examples|tools)/[^)\s]+)\)", _link, s)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)


NEWEST = 10         # releases listed right away; the older ones are folded
TITLES = {"0.6.0": "Near field and XL-MIMO", "0.5.0": "Reconfigurable intelligent surfaces",
          "0.4.0": "Sub-THz and molecular absorption", "0.3.0": "Long tracks, multi-frequency, dual mobility",
          "0.2.0": "Indoor factory (InF)", "0.1.0": "TR 38.901 core: scenarios, clusters, drifting, calibration"}


def bullets(text):
    items = []                          # [text, [the points under it]]
    for line in text.splitlines():
        if line.startswith("- "):
            items.append([line[2:].strip(), []])
        elif line.startswith("  - ") and items:
            items[-1][1].append(line[4:].strip())
        elif line.startswith("  ") and items:
            if items[-1][1]:
                items[-1][1][-1] += " " + line.strip()
            else:
                items[-1][0] += " " + line.strip()

    def ul(points):
        return "<ul>" + "".join(points) + "</ul>" if points else ""
    return ul([f"<li>{md_inline(i)}{ul([f'<li>{md_inline(j)}</li>' for j in under])}</li>" for i, under in items])


def sections(text):
    """The points of a release. One with headings (### ...) has an introduction before the first of them."""
    first, *rest = re.split(r"^### (.*)$", text, flags=re.M)
    if not rest:
        return bullets(text)
    intro = " ".join(re.split(r"^- ", first, maxsplit=1, flags=re.M)[0].split())
    return (f"<p>{md_inline(intro)}</p>" if intro else "") + bullets(first) + "".join(
        f"<p><b>{md_inline(name.strip())}</b></p>{bullets(what)}" for name, what in zip(rest[::2], rest[1::2]))


def changelog_html(path):
    text = Path(path).read_text(encoding="utf-8")
    out = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        ver, _, title = head.partition(" - ")
        title = title or TITLES.get(ver.strip(), "")
        # a release of several parts has a line like "Layer 2 (4.1):" before each of them
        first, *parts = re.split(r"^(\S.*) \((\d+\.\d+)\):$", body, flags=re.M)
        lists = sections(first) + "".join(f"<p><b>v{n}</b> · {md_inline(name)}</p>{bullets(what)}"
                                         for name, n, what in zip(parts[::3], parts[1::3], parts[2::3]))
        t = f" · {md_inline(title)}" if title else ""
        out.append(f'      <details class="rel"><summary><b>v{ver.strip()}</b>{t}</summary>{lists}</details>')
    if len(out) > NEWEST:
        out.insert(NEWEST, f'      <details class="rel old"><summary>{len(out) - NEWEST} earlier releases</summary>')
        out.append("      </details>")
    return "\n".join(out)


def put(path, pattern, value):
    """Replace what the pattern's second group matches; the text must be there exactly once."""
    s, n = re.subn(pattern, lambda m: m[1] + value + m[3], path.read_text(encoding="utf-8"), flags=re.S)
    if n != 1:
        sys.exit(f"{path.relative_to(ROOT)}: expected one place for {pattern}, found {n}")
    path.write_text(s, encoding="utf-8")


def main(changelog):
    put(RELEASES, r"(<!-- release-history:start -->)(.*?)(<!-- release-history:end -->)",
        "\n" + changelog_html(changelog) + "\n      ")
    version = re.search(r"^## (\d+\.\d+\.\d+)", Path(changelog).read_text(encoding="utf-8"), re.M)[1]
    today = date.today()
    for page in (RELEASES, ROOT / "index.html"):
        put(page, r"(<(?:b|span) data-latest>)(.*?)(</)", "v" + version)
    put(RELEASES, r"(<span data-updated>)(.*?)(</)", f"{today.day} {today:%b %Y}")
    nav = ROOT / "docs" / "nav.json"
    if f'"version": "{version}"' not in nav.read_text(encoding="utf-8"):     # a new release: its date gives the year to cite
        put(nav, r'("released": ")([^"]*)(")', today.isoformat())
    put(nav, r'("version": ")([^"]*)(")', version)
    print("latest release:", version)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT.parent / "propagon" / "CHANGELOG.md"))
