"""Build the data behind the scenario library page (/atlas/).

    python tools/build_atlas_site.py LIBRARY_INDEX.json [MORE.json ...] --pgs DIR [DIR ...]
    python tools/build_atlas_site.py LIB1.json LIB2.json --fetch --missing

Each LIBRARY_INDEX.json is a library index written by
``propagon.atlas.make_library_index``. One index is copied to
data/atlas/library.json; several are merged into one file with a
``libraries`` list, and every scenario then carries its ``library`` and
``base_url``.
For every scenario whose .pgs file is found in one of the --pgs folders, a small
preview (building outlines, base stations and the 28 GHz path-gain map from the
best base station) is written to data/atlas/preview/<name>.json.
``--fetch`` downloads every file that is not found locally from its library's
download address, a few at a time, checks its SHA-256 against the index, builds
the preview and deletes the file again. ``--missing`` skips scenarios that
already have a preview.

Needs propagon installed (pip install propagon).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "atlas")


def preview(sc, fc_pref=28e9, max_cells=80, max_polys=1500):
    """Preview dict: half (m), map (dB rows, None where no user), lo, hi, polys, bs."""
    rx = sc.rx_sets.get("grid")
    tx = sc.tx_sets.get("bs")
    if rx is None or tx is None:
        return None
    fcs = sc.carriers
    fc = min(fcs, key=lambda f: abs(f - fc_pref))
    f = sc.link_arrays("bs", "grid", fc)
    off = f["offsets"]
    p = (np.abs(f["a"]) ** 2).reshape(len(f["a"]), -1).sum(1) / 2.0
    tot = np.zeros(len(off) - 1)
    nz = off[1:] > off[:-1]
    if len(p):
        s = np.add.reduceat(p, off[:-1].clip(max=len(p) - 1))
        tot[nz] = s[nz]
    best = tot.reshape(len(tx), len(rx)).max(0)
    with np.errstate(divide="ignore"):
        g = 10 * np.log10(best)
    g[~np.isfinite(g)] = np.nan
    grid = rx.grid or {}
    ny, nx = grid["shape"]
    m = np.full(ny * nx, np.nan)
    m[np.asarray(grid["index"], int)] = g
    m = m.reshape(ny, nx)
    k = int(np.ceil(max(ny, nx) / max_cells))
    if k > 1:   # keep the strongest value of each k x k block
        py, px = -ny % k, -nx % k
        mm = np.pad(m, ((0, py), (0, px)), constant_values=np.nan)
        mm = mm.reshape(mm.shape[0] // k, k, mm.shape[1] // k, k)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m = np.nanmax(mm, axis=(1, 3))
    xs, ys = np.asarray(grid["x"]), np.asarray(grid["y"])
    half = float(max(np.abs(xs).max(), np.abs(ys).max()) + 0.5 * grid.get("spacing", 0))
    vals = m[np.isfinite(m)]
    lo, hi = (float(np.floor(np.percentile(vals, 2))), float(np.ceil(vals.max()))) if len(vals) else (-150.0, -50.0)
    rows = [[None if not np.isfinite(v) else round(float(v), 1) for v in r] for r in m[::-1]]  # north row first
    polys = []
    try:
        xy = sc.array("scene/building_xy")
        st = sc.array("scene/building_start")
        for i in range(len(st) - 1):
            q = xy[st[i]:st[i + 1]]
            if np.abs(q).min(0).max() > half * 1.1:
                continue
            polys.append([np.round(q[:, 0], 1).tolist(), np.round(q[:, 1], 1).tolist()])
    except KeyError:
        pass
    polys = polys[:max_polys]
    bs = np.round(tx.positions[:, :3], 1).tolist()
    return dict(half=round(half, 1), fc_ghz=fc / 1e9, map=rows, lo=lo, hi=hi, polys=polys, bs=bs)


def merge_indexes(docs):
    """One library index as it is; several merged (each scenario keeps its library
    and download address). Adds ``radius_m`` from the bounding box where missing."""
    if len(docs) == 1:
        lib = docs[0]
    else:
        keys = ("library", "title", "doi", "base_url", "index_url", "license", "built_with", "n_scenarios",
                "total_bytes")
        lib = dict(libraries=[{k: d.get(k) for k in keys} for d in docs],
                   attribution=sorted({a for d in docs for a in d.get("attribution", [])}),
                   n_scenarios=sum(len(d.get("scenarios", {})) for d in docs),
                   total_bytes=sum(int(d.get("total_bytes", 0)) for d in docs), scenarios={})
        for d in docs:
            for name, e in d.get("scenarios", {}).items():
                if name in lib["scenarios"]:
                    raise ValueError(f"{name} is in two libraries")
                lib["scenarios"][name] = dict(e, library=d.get("library"), base_url=d.get("base_url"))
    for e in lib.get("scenarios", {}).values():
        b = e.get("bbox")
        if "radius_m" not in e and b:
            e["radius_m"] = int(round((b[2] - b[0]) / 2 * 111_195.0))
    return lib


def fetch(e, base_url, folder, tries=3):
    """Download one library file into ``folder`` and check its SHA-256 against the index entry."""
    import hashlib
    import time
    import urllib.request
    fn = e.get("file") or e["name"] + ".pgs"
    url = base_url.rstrip("/") + "/" + fn
    path = os.path.join(folder, fn)
    for k in range(tries):
        try:
            h = hashlib.sha256()
            req = urllib.request.Request(url, headers={"User-Agent": "propagon-site"})
            with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as fh:
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    h.update(chunk)
                    fh.write(chunk)
            if e.get("sha256") and h.hexdigest() != e["sha256"]:
                raise ValueError(f"{fn}: the checksum differs from the index")
            return path
        except (OSError, ValueError):
            if os.path.exists(path):
                os.remove(path)
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def write_preview(name, path):
    from propagon import atlas
    sc = atlas.Scenario.open(path, verify=False)
    try:
        pv = preview(sc)
    finally:
        sc.close()
    if pv is None:
        return None
    with open(os.path.join(OUT, "preview", name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(pv, fh, separators=(",", ":"))
    return pv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index", nargs="+")
    ap.add_argument("--pgs", nargs="*", default=[])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--fetch", action="store_true", help="download files not found locally (deleted after use)")
    ap.add_argument("--missing", action="store_true", help="skip scenarios that already have a preview")
    ap.add_argument("--jobs", type=int, default=4, help="downloads at once with --fetch")
    a = ap.parse_args()
    lib = merge_indexes([json.load(open(p)) for p in a.index])
    os.makedirs(os.path.join(OUT, "preview"), exist_ok=True)
    with open(os.path.join(OUT, "library.json"), "w", encoding="utf-8") as fh:
        json.dump(lib, fh, indent=1)
        fh.write("\n")
    local, remote = [], []
    for name, e in lib.get("scenarios", {}).items():
        if a.only and name not in a.only:
            continue
        if a.missing and os.path.exists(os.path.join(OUT, "preview", name + ".json")):
            continue
        fn = e.get("file") or name + ".pgs"
        path = next((os.path.join(d, fn) for d in a.pgs if os.path.exists(os.path.join(d, fn))), None)
        if path is not None:
            local.append((name, path))
        elif a.fetch:
            base = e.get("base_url") or lib.get("base_url")
            if base:
                remote.append((name, dict(e, name=name), base))
    n = 0

    def done(name, pv):
        nonlocal n
        if pv is not None:
            n += 1
            print(f"preview {name}: {len(pv['polys'])} buildings, map {len(pv['map'])}x{len(pv['map'][0])}", flush=True)

    for name, path in local:
        done(name, write_preview(name, path))
    if remote:
        import tempfile
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory(prefix="atlas-site-") as tmp, ThreadPoolExecutor(max(1, a.jobs)) as pool:
            for i in range(0, len(remote), max(1, a.jobs)):
                batch = remote[i:i + max(1, a.jobs)]
                paths = list(pool.map(lambda r: fetch(r[1], r[2], tmp), batch))
                for (name, _e, _b), path in zip(batch, paths):
                    try:
                        done(name, write_preview(name, path))
                    finally:
                        os.remove(path)
    print(f"library.json: {len(lib.get('scenarios', {}))} scenarios; {n} previews")


if __name__ == "__main__":
    main()
