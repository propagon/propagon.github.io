"""Copy the simulator package into py/, where the demos run it in the browser.

    python3 tools/copy_package.py ../propagon            # copy, and write the version into py/manifest.json
    python3 tools/copy_package.py ../propagon --check    # say what differs, change nothing

py/manifest.json lists the files that a page loads at the start. Every file of it under propagon/ is copied
from the simulator repository, and so are the files in py/propagon/ that a single demo loads by itself.
A module that one of them imports when it starts is added. A module that is only imported inside a function,
or a table that a module reads, stays out unless it is listed, and the tool names it: add it to the manifest
when a demo should have what it does.
"""
import argparse
import ast
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "py"


def imports(src, name):
    """Files of the package that a module imports: (file, whether it does so when it starts)."""
    out = set()

    def files(parts):
        for f in ("/".join(parts) + ".py", "/".join(parts) + "/__init__.py"):
            if (src / f).exists():
                yield f

    def walk(node, start):
        for c in ast.iter_child_nodes(node):
            mods = []
            if isinstance(c, ast.Import):
                mods = [a.name.split(".") for a in c.names if a.name.split(".")[0] == "propagon"]
            elif isinstance(c, ast.ImportFrom):
                base = list(Path(name).parent.parts)
                base = base[:len(base) - c.level + 1] if c.level else []
                base += c.module.split(".") if c.module else []
                if base[:1] == ["propagon"]:
                    mods = [base] + [base + [a.name] for a in c.names]
            out.update((f, start) for m in mods for f in files(m))
            walk(c, start and not isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)))

    walk(ast.parse((src / name).read_text(encoding="utf-8")), True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", type=Path, help="folder of the simulator repository")
    ap.add_argument("--check", action="store_true", help="change nothing, exit with 1 when a file differs")
    a = ap.parse_args()
    man = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    version = re.search(r'__version__ = "([^"]+)"', (a.source / "propagon/__init__.py").read_text(encoding="utf-8"))[1]
    files, late = list(man["files"]), {}
    for f in files:                                     # the list grows while modules are found
        if f.startswith("propagon/") and f.endswith(".py"):
            if not (a.source / f).exists():
                sys.exit(f"{f} is in py/manifest.json, but not in {a.source}: take it out, with py/{f}")
            for g, start in sorted(imports(a.source, f)):
                if g not in files:
                    files.append(g) if start else late.setdefault(g, set()).add(f)
    added = files[len(man["files"]):]
    alone = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "propagon").rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts and str(p.relative_to(ROOT)) not in files)
    own = [f for f in files if f.startswith("propagon/")] + [f for f in alone if (a.source / f).exists()]
    tables = {str(p.relative_to(a.source)) for p in (a.source / "propagon").rglob("data/*.json")} - set(own)
    for f in own:
        if f.endswith(".py"):
            text = (a.source / f).read_text(encoding="utf-8")
            for t in tables:
                if f'"{Path(t).name}"' in text:
                    late.setdefault(t, set()).add(f)
    differ = [f for f in own if not (ROOT / f).exists() or (ROOT / f).read_bytes() != (a.source / f).read_bytes()]
    print(f"version {version} (py/ had {man['version']}), {len(files)} files, {len(differ)} differ, {len(added)} new")
    for f in added:
        print("  new:", f)
    for f, by in sorted(late.items()):
        if f not in files:
            print("  not in the browser:", f, "(wanted by", ", ".join(sorted(by)[:3]) + ")")
    for f in alone:
        print("  loaded by one demo:" if (a.source / f).exists() else "  NOT IN THE PACKAGE ANY MORE:", f)
    if a.check:
        sys.exit(bool(differ or version != man["version"]))
    for f in differ:
        (ROOT / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.source / f, ROOT / f)
    man.update(version=version, files=files)
    (ROOT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
