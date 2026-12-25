"""Checks a pull request that adds a place to the community index, data/atlas/community.json.

    python3 tools/check_community.py diff --repo propagon/propagon.github.io --pr 123 --work DIR
    python3 tools/check_community.py check --work DIR [--propagon SPEC]
    python3 tools/check_community.py stage --work DIR       (the place on this copy of the site, for pictures)
    python3 tools/check_community.py report --work DIR      (prints the report; DIR/report/comment.md)
    python3 tools/check_community.py place-views DIR        (after a merge: built views into data/atlas)

``diff`` reads the pull request through the GitHub API (GH_TOKEN): it may change
data/atlas/community.json only, add at most one place, under a name that no
library and no listed place uses, and change a listed place only to withdraw or
replace it. ``--base``, ``--head`` and ``--files`` give the same from local files.
It writes DIR/diff.json and, for an added place, DIR/entry.json.

``check`` downloads the added place's file from its Zenodo record (at most
500 MB) and compares its size, MD5 and SHA-256 with the record and the entry,
installs the Propagon version that made it in a new environment (``--propagon``
installs SPEC instead, for tests), runs ``propagon atlas check`` with the entry
(format, contents, 50 links traced again, the entry against the file and the
record) and builds the top view and the 3D view. DIR/report/ then holds
check.json, the views and, after ``report``, report.md and comment.md.

The workflow takes this tool from the base branch and reads the pull request's
index as data: nothing of the pull request runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = "data/atlas/community.json"
API = "https://api.github.com"
ZENODO_API = os.environ.get("PROPAGON_ZENODO_API") or "https://zenodo.org/api"     # tests: a local stand-in
ZENODO_FILES = os.environ.get("PROPAGON_ZENODO_FILES")                             # tests: where files come from
STATUS_KEYS = {"status", "reason", "replaced_by"}
NAME_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
URL_RE = re.compile(r"https://zenodo\.org/records/(\d{1,12})/files/([A-Za-z0-9._%~-]+)\?download=1")
VERSION_RE = re.compile(r"\d{1,4}\.\d{1,4}\.\d{1,4}")
MAX_BYTES = 500_000_000
FIRST = (9, 1, 0)                     # the first Propagon with ``propagon atlas check``
# The first Propagon that gives scattered paths their right power: files whose tracer scatters must be made with it or
# a newer one, files traced without scattering may be older (for now FIRST asks the same of every file).
SCATTERING_FIXED = (9, 1, 0)
UA = {"User-Agent": "propagon-site"}
CHECKS = ("Change", "Download", "Format", "Contents", "Traced again", "Entry", "Views")


def md(s, n=300) -> str:
    """Text from the pull request or the file, safe inside a Markdown table: no links, mentions or markup."""
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", str(s))[:n]
    s = re.sub(r"([\\`*_{}\[\]()<>#|!~])", r"\\\1", s)
    return s.replace("@", "@\u2060").replace("http", "http\u2060")


def gh(path, raw=False):
    req = urllib.request.Request(API + path, headers=dict(UA, **{
        "Accept": "application/vnd.github.raw" if raw else "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"}))
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read(20_000_001)
    return data if raw else json.loads(data)


def pull_request(repo, pr):
    """Changed files, and the community index at the merge base and at the head of a pull request."""
    p = gh(f"/repos/{repo}/pulls/{int(pr)}")
    head, base = p["head"]["sha"], p["base"]["sha"]
    files = []
    for page in range(1, 31):
        got = gh(f"/repos/{repo}/pulls/{int(pr)}/files?per_page=100&page={page}")
        files += [f["filename"] for f in got]
        if len(got) < 100:
            break
    mb = gh(f"/repos/{repo}/compare/{base}...{head}")["merge_base_commit"]["sha"]

    def at(sha):
        try:
            return gh(f"/repos/{repo}/contents/{INDEX}?ref={sha}", raw=True)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
    return dict(files=files, base=at(mb), head=at(head), head_sha=head, merge_base=mb, author=p["user"]["login"])


def judge(files, base_raw, head_raw, main_doc, taken) -> dict:
    """The rules of a change to the community index."""
    bad = []
    other = sorted(f for f in files if f != INDEX)
    if other:
        bad.append(f"it changes files other than {INDEX}: " + ", ".join(md(f, 80) for f in other[:5]))
    if INDEX not in files:
        bad.append(f"it does not change {INDEX}")
    head = None
    try:
        head = json.loads(head_raw) if head_raw is not None else None
    except ValueError as exc:
        bad.append(f"{INDEX} is not JSON ({md(exc, 120)})")
    base = json.loads(base_raw) if base_raw else {"scenarios": {}}
    if head is not None and (not isinstance(head, dict) or not isinstance(head.get("scenarios"), dict)):
        bad.append(f"{INDEX} has no places")
        head = None
    added, changed = {}, {}
    if head is not None:
        rest = lambda d: {k: v for k, v in d.items() if k != "scenarios"}  # noqa: E731
        if base_raw and rest(head) != rest(base):
            bad.append("only the places change, not the rest of the index")
        b, h = base.get("scenarios", {}), head["scenarios"]
        gone = sorted(set(b) - set(h))
        if gone:
            bad.append("places taken out (withdraw them instead): " + ", ".join(md(n, 70) for n in gone[:5]))
        added = {n: e for n, e in h.items() if n not in b}
        for n in sorted(set(b) & set(h)):
            if h[n] != b[n]:
                keys = {k for k in set(b[n]) | set(h[n] if isinstance(h[n], dict) else {})
                        if not isinstance(h[n], dict) or b[n].get(k) != h[n].get(k)}
                if not isinstance(h[n], dict) or keys - STATUS_KEYS:
                    bad.append(f"{md(n, 70)}: a listed place keeps its file and its fields; only status, reason and "
                               f"replaced_by change")
                else:
                    changed[n] = h[n]
        if len(added) > 1:
            bad.append(f"one new place per pull request, not {len(added)}")
        for n, e in added.items():
            if not NAME_RE.fullmatch(n):
                bad.append(f"{md(n, 70)}: a name of lower-case letters, digits and hyphens, at most 64")
            elif n in taken:
                bad.append(f"{n}: the name is taken by a library place")
            elif n in (main_doc or {}).get("scenarios", {}):
                bad.append(f"{n}: the name is taken by a place listed since this pull request began")
            if not isinstance(e, dict) or e.get("status", "listed") != "listed":
                bad.append(f"{md(n, 70)}: a new place is an entry with the status listed")
        for n, e in changed.items():
            st = e.get("status", "listed")
            why = e.get("reason")
            if st not in ("listed", "withdrawn", "replaced"):
                bad.append(f"{n}: status is listed, withdrawn or replaced")
            if why is not None and (not isinstance(why, str) or len(why) > 300):
                bad.append(f"{n}: a reason of at most 300 characters")
            if st == "withdrawn" and not (isinstance(why, str) and why.strip()):
                bad.append(f"{n}: a withdrawn place names the reason")
            if st == "replaced" and e.get("replaced_by") not in h:
                bad.append(f"{n}: replaced_by names a place of the index")
        if not added and not changed and not bad:
            bad.append("no place is added, withdrawn or replaced")
    return dict(ok=not bad, problems=bad, added=sorted(added), changed={n: e.get("status") for n, e in changed.items()},
                entry=next(iter(added.items())) if len(added) == 1 else None)


def cmd_diff(a) -> int:
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    if a.repo:
        p = pull_request(a.repo, a.pr)
        files, base_raw, head_raw = p["files"], p["base"], p["head"]
    else:
        files = a.files or [INDEX]
        base_raw = Path(a.base).read_bytes() if a.base else None
        head_raw = Path(a.head).read_bytes()
    main_path = ROOT / INDEX
    main_doc = json.loads(main_path.read_text(encoding="utf-8")) if main_path.exists() else {}
    taken = set(json.loads((ROOT / "data/atlas/library.json").read_text(encoding="utf-8")).get("scenarios", {}))
    j = judge(files, base_raw, head_raw, main_doc, taken)
    entry = j.pop("entry")
    if entry is not None and j["ok"]:
        n, e = entry
        (work / "entry.json").write_text(json.dumps(dict(e, name=n), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (work / "diff.json").write_text(json.dumps(j, indent=1) + "\n", encoding="utf-8")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"added={j['added'][0] if j['ok'] and len(j['added']) == 1 else ''}\nok={str(j['ok']).lower()}\n")
    print("ok" if j["ok"] else "\n".join(j["problems"]))
    return 0 if j["ok"] else 1


def _record(rec_id):
    with urllib.request.urlopen(urllib.request.Request(f"{ZENODO_API}/records/{int(rec_id)}", headers=UA),
                                timeout=60) as r:
        return json.loads(r.read(20_000_000))


def _download(url, path, limit):
    """Stream ``url`` to ``path``; at most ``limit`` bytes. Returns (bytes, sha256, md5, seconds)."""
    t0 = time.time()
    sha, m5, n = hashlib.sha256(), hashlib.md5(), 0
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(path, "wb") as fh:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            n += len(chunk)
            if n > limit:
                raise ValueError(f"the file is larger than the {limit:,} bytes of the entry")
            sha.update(chunk)
            m5.update(chunk)
            fh.write(chunk)
    return n, sha.hexdigest(), m5.hexdigest(), time.time() - t0


def _made_with(path):
    """The manifest's created_by and the settings of the tracer that made the file."""
    with zipfile.ZipFile(path) as z:
        if z.getinfo("manifest.json").file_size > 50_000_000:
            raise ValueError("manifest.json larger than 50 MB")
        man = json.loads(z.read("manifest.json"))
    tracer = man.get("tracer") if isinstance(man, dict) else None
    return man.get("created_by") if isinstance(man, dict) else None, tracer if isinstance(tracer, dict) else {}


def _too_old(v, tracer):
    """Why a file made with Propagon v (a checked x.y.z) cannot be listed, or None."""
    ver = tuple(int(x) for x in v.split("."))
    if ver < FIRST:
        return (f"made with propagon {v}: trace it again with Propagon {'.'.join(map(str, FIRST))} or newer "
                f"(Scenario.retrace), which has the check")
    if SCATTERING_FIXED and tracer.get("scattering") and ver < SCATTERING_FIXED:
        return (f"made with propagon {v}, which gives scattered paths too much power: trace it again with Propagon "
                f"{'.'.join(map(str, SCATTERING_FIXED))} or newer (Scenario.retrace), or without scattering")
    return None


def _save(work, results, extra=None):
    rep = work / "report"
    rep.mkdir(parents=True, exist_ok=True)
    doc = dict(checks=[dict(check=c, ok=ok, detail=d) for c, ok, d in results], **(extra or {}))
    (rep / "result.json").write_text(json.dumps(doc, indent=1, default=str) + "\n", encoding="utf-8")


def cmd_check(a) -> int:
    work = Path(a.work)
    e = json.loads((work / "entry.json").read_text(encoding="utf-8"))
    name = e["name"]
    res = []

    def stop(check, detail):
        res.append((check, False, detail))
        _save(work, res)
        print(f"{check}: {detail}")
        return 1

    m = URL_RE.fullmatch(str(e.get("url", "")))
    key = urllib.parse.unquote(m.group(2)) if m else None
    if (not m or str(e.get("zenodo")) != m.group(1) or e.get("file") != key or not key.endswith(".pgs")
            or key.startswith(".") or "/" in key or "\\" in key):
        return stop("Download", "url: the address of the file on its Zenodo record, "
                                "https://zenodo.org/records/<record>/files/<file>.pgs?download=1")
    size = e.get("bytes")
    if not isinstance(size, int) or not 0 < size <= MAX_BYTES:
        return stop("Download", f"bytes: the size of the file, at most {MAX_BYTES:,}")
    rec_id = int(m.group(1))
    try:
        rec = _record(rec_id)
        f = next((x for x in rec.get("files") or [] if x.get("key") == key), None)
        if f is None:
            return stop("Download", f"Zenodo record {rec_id} has no file {md(key, 80)}")
        zmd5 = str(f.get("checksum", ""))[4:]
        if int(f.get("size", -1)) != size:
            return stop("Download", f"the file on Zenodo has {int(f.get('size', -1)):,} bytes, the entry says {size:,}")
        files = work / "files"
        files.mkdir(parents=True, exist_ok=True)
        path = files / f"{name}.pgs"
        url = m.group(0) if not ZENODO_FILES else m.group(0).replace("https://zenodo.org/records", ZENODO_FILES, 1)
        n, sha, m5, secs = _download(url, path, size)
    except (OSError, ValueError) as exc:
        return stop("Download", f"Zenodo record {rec_id}: {md(exc, 200)}")
    if n != size or sha != e.get("sha256") or (zmd5 and m5 != zmd5):
        return stop("Download", "the downloaded file is not the one of the entry (size, MD5 or SHA-256)")
    res.append(("Download", True, f"{n / 1e6:.1f} MB from Zenodo record {rec_id} in {secs:.0f} s; size, MD5 and "
                                  f"SHA-256 match the record and the entry"))
    try:
        made, tracer = _made_with(path)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        return stop("Format", f"no readable manifest ({md(exc, 120)})")
    v = str(e.get("propagon", ""))
    if not VERSION_RE.fullmatch(v) or made != f"propagon {v}":
        return stop("Format", f"the file was made with {md(made, 60)}, the entry names propagon {md(v, 20)}")
    why = None if a.propagon else _too_old(v, tracer)      # --propagon: a local package, for trying the check
    if why:
        return stop("Format", why)
    venv = work / "venv"
    spec = a.propagon or f"propagon=={v}"
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "venv", str(venv)], capture_output=True, text=True)
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if r.returncode == 0:
        r = subprocess.run([str(py), "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
                           + ([] if a.propagon else ["--only-binary=:all:"]) + [spec], capture_output=True, text=True)
    if r.returncode != 0:
        return stop("Format", f"could not install {md(spec, 80)} from PyPI: {md(r.stderr.strip()[-300:], 300)}")
    rep = work / "report"
    rep.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(py), "-I", "-m", "propagon", "atlas", "check", str(path), "--entry", str(work / "entry.json"),
                        "--links", str(a.links), "--json", str(rep / "check.json")], capture_output=True, text=True,
                       timeout=45 * 60)
    (rep / "check.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    try:
        got = json.loads((rep / "check.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return stop("Format", f"propagon atlas check stopped: {md((r.stderr or r.stdout).strip()[-300:], 300)}")
    for c in got.get("checks", []):
        res.append((str(c.get("check")), bool(c.get("ok")), str(c.get("detail"))))
    # the views, for the entry's link
    bare = name.split("/")[-1]
    one = work / "one.json"
    one.write_text(json.dumps(dict(format="propagon-community", scenarios={bare: dict(e, file=f"{name}.pgs")})),
                   encoding="utf-8")
    r = subprocess.run([str(py), "-I", str(ROOT / "tools" / "build_atlas_site.py"), "--community", str(one),
                        "--pgs", str(files), "--out", str(rep / "views")], capture_output=True, text=True, timeout=20 * 60)
    pv = rep / "views" / "preview" / "community" / f"{bare}.json"
    sv = rep / "views" / "scene" / "community" / f"{bare}.json"
    said = next((ln.split(": ", 1)[1] for ln in r.stdout.splitlines() if ln.startswith(f"community/{bare}: ")), "")
    if r.returncode == 0 and pv.exists() and sv.exists():
        res.append(("Views", True, f"the top view and the 3D view are built ({md(said, 200)})"))
    else:
        link = "->".join(e.get("main_link") or ["bs", "grid"])
        res.append(("Views", False, f"no views for {md(link, 60)}: its receivers must be a grid (atlas.user_grid). "
                                    f"{md((r.stderr or said).strip()[-200:], 200)}"))
    _save(work, res, dict(seconds=round(time.time() - t0), retrace=got.get("retrace")))
    ok = all(x[1] for x in res)
    print("\n".join(f"{'ok  ' if x[1] else 'FAIL'} {x[0]}: {x[2]}" for x in res))
    return 0 if ok else 1


def cmd_stage(a) -> int:
    """This copy of the site lists the added place, with its views: for the pictures of the report."""
    work = Path(a.work)
    e = json.loads((work / "entry.json").read_text(encoding="utf-8"))
    bare = e["name"].split("/")[-1]
    for part in ("preview", "scene"):
        src = work / "report" / "views" / part / "community" / f"{bare}.json"
        if src.exists():
            dst = ROOT / "data" / "atlas" / part / "community"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst / f"{bare}.json")
    p = ROOT / INDEX
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["scenarios"][bare] = {k: v for k, v in e.items() if k != "name"}
    p.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"community/{bare} staged")
    return 0


def cmd_report(a) -> int:
    work = Path(a.work)
    rows = []
    d = json.loads((work / "diff.json").read_text(encoding="utf-8")) if (work / "diff.json").exists() else None
    e = json.loads((work / "entry.json").read_text(encoding="utf-8")) if (work / "entry.json").exists() else None
    if d is None:
        rows.append(("Change", False, "the pull request could not be read"))
    elif not d["ok"]:
        rows.append(("Change", False, "; ".join(d["problems"])))
    else:
        said = [f"adds community/{d['added'][0]}"] if d["added"] else []
        said += [f"{'withdraws' if s == 'withdrawn' else 'marks as replaced' if s == 'replaced' else 'lists again'} "
                 f"community/{n}" for n, s in sorted(d["changed"].items())]
        rows.append(("Change", True, "; ".join(said) + "; nothing else changes"))
    r = work / "report" / "result.json"
    res = json.loads(r.read_text(encoding="utf-8")) if r.exists() else None
    if res:
        rows += [(c["check"], c["ok"], c["detail"]) for c in res["checks"]]
    elif d and d["ok"] and d["added"]:
        rows.append(("Download", False, "the check stopped before it wrote its results"))
    ok = all(x[1] for x in rows)
    title = f"community/{d['added'][0]}" if d and d.get("added") else "the community index"
    out = ["<!-- community-check -->",
           f"### Community place check: {md(title, 80)}: {'passed' if ok else 'failed'}", "",
           "| Check | | Result |", "|---|---|---|"]
    out += [f"| {c} | {'✅' if okk else '❌'} | {md(det, 1200)} |" for c, okk, det in rows]
    if e and isinstance(e.get("credit"), dict):
        cr = e["credit"]
        who = md(cr.get("name", ""), 120) + (f" (ORCID {md(cr['orcid'], 20)})" if cr.get("orcid") else "")
        out += ["", f"**Place:** {md(e.get('city', ''), 100)}, {md(e.get('country', ''), 100)} · "
                    f"{md(e.get('environment', ''), 30)} · {md(e.get('lat', ''), 20)}, {md(e.get('lon', ''), 20)} · "
                    f"traced by {who} · licence {md(e.get('license', ''), 20)}"
                    + (f" · Zenodo record {int(e['zenodo'])}" if isinstance(e.get("zenodo"), int) else "")]
    run = os.environ.get("RUN_URL")
    if res and run:
        out += ["", f"Pictures of the top view and the 3D view, the full report and the views are in the files "
                    f"of [this run]({run}) (community-check)."]
    if ok:
        out += ["", "Merging the pull request lists the place, and its views join the site right after. Nothing is "
                    "listed before that."]
    else:
        out += ["", "Nothing is listed until every check passes. Change the entry or the file and push again: the "
                    "check runs again."]
    text = "\n".join(out) + "\n"
    rep = work / "report"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "comment.md").write_text(text, encoding="utf-8")
    (rep / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_place_views(a) -> int:
    """Built views of listed places into data/atlas: only JSON objects under 2 MB, for names of the index."""
    doc = json.loads((ROOT / INDEX).read_text(encoding="utf-8"))
    names = {n for n, e in doc.get("scenarios", {}).items() if e.get("status", "listed") != "withdrawn"}
    n = 0
    for part in ("preview", "scene"):
        src = Path(a.dir) / part / "community"
        if not src.is_dir():
            continue
        for f in sorted(src.iterdir()):
            bare = f.name[:-5] if f.name.endswith(".json") else None
            if (bare not in names or f.is_symlink() or not f.is_file() or f.stat().st_size > 2_000_000):
                print(f"left out: {part}/{f.name}")
                continue
            try:
                if not isinstance(json.loads(f.read_text(encoding="utf-8")), dict):
                    raise ValueError("not an object")
            except ValueError as exc:
                print(f"left out: {part}/{f.name} ({exc})")
                continue
            dst = ROOT / "data" / "atlas" / part / "community"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dst / f.name)
            n += 1
    print(f"{n} views placed")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("diff")
    p.add_argument("--repo")
    p.add_argument("--pr")
    p.add_argument("--base", help="the index before (local test)")
    p.add_argument("--head", help="the index of the pull request (local test)")
    p.add_argument("--files", nargs="*", help="the files the pull request changes (local test)")
    p.add_argument("--work", required=True)
    p = sub.add_parser("check")
    p.add_argument("--work", required=True)
    p.add_argument("--propagon", help="install this instead of the version that made the file (tests)")
    p.add_argument("--links", type=int, default=50)
    for c in ("stage", "report"):
        sub.add_parser(c).add_argument("--work", required=True)
    sub.add_parser("place-views").add_argument("dir")
    a = ap.parse_args(argv)
    if a.cmd == "diff" and not (a.repo and a.pr) and not a.head:
        ap.error("diff needs --repo and --pr, or --head")
    return {"diff": cmd_diff, "check": cmd_check, "stage": cmd_stage, "report": cmd_report,
            "place-views": cmd_place_views}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
