"""Build the data behind the scenario library page (/atlas/).

    python tools/build_atlas_site.py LIBRARY_INDEX.json --pgs DIR [DIR ...]

LIBRARY_INDEX.json is a library index written by
``propagon.atlas.make_library_index``. It is copied to data/atlas/library.json.
For every scenario whose .pgs file is found in one of the --pgs folders, a small
preview (building outlines, base stations and the 28 GHz path-gain map from the
best base station) is written to data/atlas/preview/<name>.json.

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index")
    ap.add_argument("--pgs", nargs="*", default=[])
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    from propagon import atlas
    lib = json.load(open(a.index))
    os.makedirs(os.path.join(OUT, "preview"), exist_ok=True)
    with open(os.path.join(OUT, "library.json"), "w", encoding="utf-8") as fh:
        json.dump(lib, fh, indent=1)
        fh.write("\n")
    n = 0
    for name, e in lib.get("scenarios", {}).items():
        if a.only and name not in a.only:
            continue
        fn = e.get("file") or name + ".pgs"
        path = next((os.path.join(d, fn) for d in a.pgs if os.path.exists(os.path.join(d, fn))), None)
        if path is None:
            continue
        sc = atlas.Scenario.open(path, verify=False)
        pv = preview(sc)
        sc.close()
        if pv is None:
            continue
        with open(os.path.join(OUT, "preview", name + ".json"), "w", encoding="utf-8") as fh:
            json.dump(pv, fh, separators=(",", ":"))
        n += 1
        print(f"preview {name}: {len(pv['polys'])} buildings, map {len(pv['map'])}x{len(pv['map'][0])}")
    print(f"library.json: {len(lib.get('scenarios', {}))} scenarios; {n} previews")


if __name__ == "__main__":
    main()
