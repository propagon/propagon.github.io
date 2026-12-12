"""Rebuild the home-page progress section: one block per major version (2.0 open,
1.0 collapsed) and a collapsible release history generated from the simulator's
CHANGELOG.md.  Usage: python tools/build_progress.py ../propagon/CHANGELOG.md"""
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "index.html"


def md_inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)


TITLES = {"0.6.0": "Near field and XL-MIMO", "0.5.0": "Reconfigurable intelligent surfaces",
          "0.4.0": "Sub-THz and molecular absorption", "0.3.0": "Long tracks, multi-frequency, dual mobility",
          "0.2.0": "Indoor factory (InF)", "0.1.0": "TR 38.901 core: scenarios, clusters, drifting, calibration"}


def changelog_html(path):
    text = Path(path).read_text(encoding="utf-8")
    out = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        ver, _, title = head.partition(" - ")
        title = title or TITLES.get(ver.strip(), "")
        items, cur = [], None
        for line in body.splitlines():
            if line.startswith("- "):
                cur = line[2:].strip()
                items.append(cur)
            elif line.startswith("  ") and items:
                items[-1] += " " + line.strip()
        lis = "".join(f"<li>{md_inline(i)}</li>" for i in items)
        t = f" · {md_inline(title)}" if title else ""
        out.append(f'      <details class="rel"><summary><b>v{ver.strip()}</b>{t}</summary><ul>{lis}</ul></details>')
    return "\n".join(out)


def main(changelog):
    s = INDEX.read_text(encoding="utf-8")
    a = s.index("<!-- release-history:start -->") + len("<!-- release-history:start -->")
    b = s.index("<!-- release-history:end -->")
    s = s[:a] + "\n" + changelog_html(changelog) + "\n      " + s[b:]
    INDEX.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT.parent / "propagon" / "CHANGELOG.md"))
