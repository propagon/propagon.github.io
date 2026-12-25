"""Build the data behind the scenario library page (/atlas/).

    python tools/build_atlas_site.py LIBRARY_INDEX.json [MORE.json ...] --pgs DIR [DIR ...]
    python tools/build_atlas_site.py LIB1.json LIB2.json --fetch --missing
    python tools/build_atlas_site.py --community data/atlas/community.json --fetch --missing

Each LIBRARY_INDEX.json is a library index written by
``propagon.atlas.make_library_index``. One index is copied to
data/atlas/library.json; several are merged into one file with a
``libraries`` list, and every scenario then carries its ``library`` and
``base_url``.
For every scenario whose .pgs file is found in one of the --pgs folders, a small
preview (building outlines, base stations and the 28 GHz path-gain map from the
best base station) is written to data/atlas/preview/<name>.json.
The data of the 3D view of the same page (buildings with their heights and
materials, the ground and its hills, base stations, the path-gain map and the
strongest paths to a lattice of sample users) goes to data/atlas/scene/<name>.json.
``--fetch`` downloads every file that is not found locally from its library's
download address, a few at a time, checks its SHA-256 against the index, builds
the preview and the 3D data and deletes the file again. ``--missing`` skips
scenarios that already have them; ``--parts`` builds only one of the two.
``--community FILE`` builds the views of the community places listed in FILE
(data/atlas/community.json), from their Zenodo records, into
data/atlas/preview/community/ and data/atlas/scene/community/, for the device
sets the entry names in ``main_link``. ``--out DIR`` writes everything there
instead of data/atlas (the check of a pull request that adds a place).

Needs propagon installed (pip install propagon).
"""
from __future__ import annotations

import argparse
import base64
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "atlas")


def _link_sets(sc, tx_set, rx_set):
    """The transmitter and receiver sets of the views, when a link joins them at some carrier."""
    tx, rx = sc.tx_sets.get(tx_set), sc.rx_sets.get(rx_set)
    fcs = [l["fc"] for l in sc.links if l["tx_set"] == tx_set and l["rx_set"] == rx_set]
    return tx, rx, fcs


def preview(sc, fc_pref=28e9, max_cells=80, max_polys=1500, tx_set="bs", rx_set="grid"):
    """Preview dict: half (m), map (dB rows, None where no user), lo, hi, polys, bs."""
    tx, rx, fcs = _link_sets(sc, tx_set, rx_set)
    if rx is None or tx is None or not fcs or not rx.grid or rx.grid.get("index") is None:
        return None
    fc = min(fcs, key=lambda f: abs(f - fc_pref))
    f = sc.link_arrays(tx_set, rx_set, fc)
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


def _pack(a, dtype):
    """A little-endian typed array as base64 text (read in the page with atob)."""
    return base64.b64encode(np.ascontiguousarray(a).astype(np.dtype(dtype).newbyteorder("<")).tobytes()).decode("ascii")


def _dm(a, what):
    """Metres to whole decimetres (Int16): the page's unit for every position."""
    d = np.round(np.asarray(a, float) * 10.0)
    if d.size and np.abs(d).max() > 32767:
        raise ValueError(f"{what} reaches {np.abs(d).max() / 10:.0f} m: beyond what the 3D data holds")
    return d.astype(np.int16)


def _inside(px, py, q):
    """Whether the point lies inside the polygon q (n, 2)."""
    x, y = q[:, 0], q[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = ((y > py) != (y2 > py)) & (px < (x2 - x) * (py - y) / (y2 - y) + x)
    return bool(np.count_nonzero(cross) % 2)


def scene3d(sc, fc_pref=28e9, user_step_m=20.0, max_paths=6, within_db=30.0, tx_set="bs", rx_set="grid"):
    """Data of the 3D view: buildings, terrain, base stations, the best-server
    path-gain map at the stored grid's spacing and the strongest paths from the
    best base station to sample users about ``user_step_m`` apart. Positions in
    decimetres, packed as little-endian typed arrays in base64."""
    tx, rx, fcs = _link_sets(sc, tx_set, rx_set)
    if rx is None or tx is None or not fcs or not rx.grid or rx.grid.get("index") is None:
        return None
    fc = min(fcs, key=lambda f: abs(f - fc_pref))
    f = sc.link_arrays(tx_set, rx_set, fc)
    off = np.asarray(f["offsets"], np.int64)
    pw = (np.abs(f["a"]) ** 2).reshape(len(f["a"]), -1).sum(1) / 2.0      # as preview(): both polarizations
    n_tx, n_rx = len(tx), len(rx)
    tot = np.zeros(len(off) - 1)
    nz = off[1:] > off[:-1]
    if len(pw):
        s = np.add.reduceat(pw, off[:-1].clip(max=len(pw) - 1))
        tot[nz] = s[nz]
    tot = tot.reshape(n_tx, n_rx)
    best_bs = tot.argmax(0)
    with np.errstate(divide="ignore"):
        g = 10 * np.log10(tot.max(0))
    ok = np.isfinite(g)
    grid = rx.grid
    ny, nx = grid["shape"]
    xs, ys = np.asarray(grid["x"], float), np.asarray(grid["y"], float)
    sp = float(grid.get("spacing") or (xs[1] - xs[0] if len(xs) > 1 else 5.0))
    idx = np.asarray(grid["index"], np.int64)
    vals = g[ok]
    lo, hi = (float(np.floor(np.percentile(vals, 2))), float(np.ceil(vals.max()))) if len(vals) else (-150.0, -50.0)
    q = np.zeros(ny * nx, np.uint8)                                          # 0: no user there
    q[idx[ok]] = np.clip(np.round(1 + (g[ok] - lo) / max(hi - lo, 1e-9) * 254), 1, 255).astype(np.uint8)
    half = float(max(np.abs(xs).max(), np.abs(ys).max()) + 0.5 * sp)
    out = dict(v=1, fc_ghz=fc / 1e9, half=round(half, 1),
               ground=round(float((sc._scene_man or {}).get("ground_z") or 0.0), 2),
               map=dict(x0=float(xs[0]), y0=float(ys[0]), d=sp, nx=int(nx), ny=int(ny), lo=lo, hi=hi, v=_pack(q, np.uint8)))

    # buildings: outlines, base, height and the materials of walls and roofs
    mats = sc.materials
    try:
        xy, st = sc.array("scene/building_xy"), np.asarray(sc.array("scene/building_start"), np.int64)
        base, height = sc.array("scene/building_base"), sc.array("scene/building_height")
        wall, roof = sc.array("scene/building_wall_material"), sc.array("scene/building_roof_material")
    except KeyError:
        xy, st = np.zeros((0, 2)), np.zeros(1, np.int64)
        base = height = wall = roof = np.zeros(0)
    cnt = np.diff(st)
    if len(cnt) and cnt.max() > 65535:
        raise ValueError("a building outline has more than 65535 corners")
    out["mats"] = mats
    out["b"] = dict(n=int(len(cnt)), cnt=_pack(cnt, np.uint16), xy=_pack(_dm(xy, "a building").ravel(), np.int16),
                    base=_pack(_dm(base, "a building base"), np.int16),
                    h=_pack(np.clip(np.round(np.asarray(height, float) * 10), 0, 65535), np.uint16),
                    wall=_pack(np.asarray(wall, int).clip(0, 255), np.uint8),
                    roof=_pack(np.asarray(roof, int).clip(0, 255), np.uint8))

    # terrain, when the place has hills: the grid the ray tracer used (same triangles)
    try:
        t_x, t_y, t_z = (np.asarray(sc.array("scene/terrain_" + k), float) for k in "xyz")
    except KeyError:
        t_x = None
    if t_x is not None and t_z.size:
        k = int(np.ceil(max(len(t_x), len(t_y)) / 97))     # at most 97 x 97 heights
        t_x, t_y, t_z = t_x[::k], t_y[::k], t_z[::k, ::k]
        out["t"] = dict(x0=float(t_x[0]), y0=float(t_y[0]), dx=float(t_x[1] - t_x[0]) if len(t_x) > 1 else 1.0,
                        dy=float(t_y[1] - t_y[0]) if len(t_y) > 1 else 1.0, nx=int(len(t_x)), ny=int(len(t_y)),
                        z=_pack(_dm(np.nan_to_num(t_z, nan=float(np.nanmin(t_z))), "the terrain").ravel(), np.int16))

    # base stations and what each stands on (a roof or the ground)
    bpos = np.asarray(tx.positions, float)[:, :3]
    feet = []
    for p in bpos:
        foot = None
        for i in range(len(cnt)):
            qq = xy[st[i]:st[i + 1]]
            if qq.size and qq[:, 0].min() <= p[0] <= qq[:, 0].max() and qq[:, 1].min() <= p[1] <= qq[:, 1].max() \
                    and _inside(p[0], p[1], qq) and base[i] + height[i] <= p[2] + 0.01:
                foot = max(foot or -1e9, float(base[i] + height[i]))
        if foot is None:
            foot = out["ground"]
            if "t" in out:
                foot = float(_terrain_at(out["t"], t_z, p[0], p[1]))
        feet.append(round(foot, 1))
    out["bs"] = np.round(bpos, 1).tolist()
    out["foot"] = feet

    # sample users on a lattice of the grid, and the strongest paths from their best base station
    k = max(1, int(round(user_step_m / sp)))
    iy, ix = idx // nx, idx % nx
    pick = np.nonzero(ok & (iy % k == k // 2) & (ix % k == k // 2))[0]
    pos = np.asarray(rx.positions, float)
    U, UB, UN, PK, PG, PD, PN, PP = [], [], [], [], [], [], [], []
    pts, kind, delay = f["points"], np.asarray(f["kind"]), np.asarray(f["delay"])
    for u in pick:
        b = int(best_bs[u])
        lk = b * n_rx + u
        a0, a1 = int(off[lk]), int(off[lk + 1])
        if a1 <= a0:
            continue
        loc = np.arange(a0, a1)
        order = np.argsort(-pw[loc], kind="stable")
        loc = loc[order]
        gl = 10 * np.log10(np.maximum(pw[loc], 1e-300))
        loc = loc[gl >= gl[0] - within_db][:max_paths]
        U.append(pos[u]); UB.append(b); UN.append(len(loc))
        for j in loc:
            pj = np.asarray(pts[j], float).reshape(-1, 3)
            pj = pj[np.isfinite(pj).all(1)]
            PK.append(int(kind[j])); PG.append(10 * np.log10(max(pw[j], 1e-300))); PD.append(delay[j] * 1e9)
            PN.append(len(pj)); PP.extend(pj.tolist())
    out["u"] = dict(n=len(U), xyz=_pack(_dm(np.reshape(U, (-1, 3)), "a user").ravel(), np.int16),
                    bs=_pack(np.asarray(UB, np.uint8), np.uint8), cnt=_pack(np.asarray(UN, np.uint8), np.uint8))
    out["p"] = dict(n=len(PK), kind=_pack(np.asarray(PK, np.uint8), np.uint8),
                    gain=_pack(np.clip(np.round(np.asarray(PG) * 10), -32768, 32767), np.int16),
                    delay=_pack(np.asarray(PD, np.float32), np.float32), npt=_pack(np.asarray(PN, np.uint8), np.uint8),
                    xyz=_pack(_dm(np.reshape(PP, (-1, 3)), "a path").ravel(), np.int16))
    return out


def _terrain_at(t, z, x, y):
    """Height of the terrain triangles (the split of propagon.terrain.Terrain.mesh) at one point."""
    fx = min(max((x - t["x0"]) / t["dx"], 0), t["nx"] - 1 - 1e-9)
    fy = min(max((y - t["y0"]) / t["dy"], 0), t["ny"] - 1 - 1e-9)
    j, i = int(fx), int(fy)
    j1, i1 = min(j + 1, t["nx"] - 1), min(i + 1, t["ny"] - 1)
    u, v = fx - j, fy - i
    za, zb, zc, zd = z[i, j], z[i, j1], z[i1, j], z[i1, j1]
    return za + u * (zb - za) + v * (zd - zb) if u >= v else za + v * (zc - za) + u * (zd - zc)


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


def fetch(e, url, folder, tries=3):
    """Download one scenario file from ``url`` into ``folder`` and check its size and SHA-256 against the index entry."""
    import hashlib
    import time
    import urllib.request
    path = os.path.join(folder, e["name"].replace("/", "_") + ".pgs")
    limit = int(e["bytes"]) + 1 if e.get("bytes") else None
    for k in range(tries):
        try:
            h, got = hashlib.sha256(), 0
            req = urllib.request.Request(url, headers={"User-Agent": "propagon-site"})
            with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as fh:
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    got += len(chunk)
                    if limit and got > limit:
                        raise ValueError(f"{e['name']}: larger than the index says")
                    h.update(chunk)
                    fh.write(chunk)
            if e.get("sha256") and h.hexdigest() != e["sha256"]:
                raise ValueError(f"{e['name']}: the checksum differs from the index")
            return path
        except (OSError, ValueError):
            if os.path.exists(path):
                os.remove(path)
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


PARTS = {"preview": preview, "scene": scene3d}


def view_path(out, part, name):
    """data/atlas/<part>/<name>.json; a community place, community/<name>, goes into the folder community/."""
    return os.path.join(out, part, *name.split("/")) + ".json"


def write_parts(name, path, parts=("preview", "scene"), out=OUT, sets=("bs", "grid")):
    """Write the preview and the 3D data of one scenario file; returns {part: dict or None}."""
    from propagon import atlas
    sc = atlas.Scenario.open(path, verify=False)
    got = {}
    try:
        for part in parts:
            d = got[part] = PARTS[part](sc, tx_set=sets[0], rx_set=sets[1])
            if d is not None:
                os.makedirs(os.path.dirname(view_path(out, part, name)), exist_ok=True)
                with open(view_path(out, part, name), "w", encoding="utf-8") as fh:
                    json.dump(d, fh, separators=(",", ":"))
    finally:
        if sc._zip is not None:
            sc._zip.close()
    return got


def community_places(path):
    """``[(community/<name>, entry)]`` of a community index, withdrawn places left out."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    return [("community/" + n, dict(e, name="community/" + n)) for n, e in sorted(doc.get("scenarios", {}).items())
            if e.get("status", "listed") != "withdrawn"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index", nargs="*", help="library indexes (written to data/atlas/library.json)")
    ap.add_argument("--community", help="community index: build the views of its places")
    ap.add_argument("--pgs", nargs="*", default=[])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--fetch", action="store_true", help="download files not found locally (deleted after use)")
    ap.add_argument("--missing", action="store_true", help="skip scenarios that already have what --parts asks for")
    ap.add_argument("--parts", nargs="+", choices=sorted(PARTS), default=["preview", "scene"],
                    help="what to build: the top view (preview) and the 3D view (scene)")
    ap.add_argument("--jobs", type=int, default=4, help="downloads at once with --fetch")
    ap.add_argument("--out", default=OUT, help="folder for the views (default data/atlas)")
    a = ap.parse_args()
    if not a.index and not a.community:
        ap.error("give library indexes, --community FILE, or both")
    todo = []                                   # (name, entry, url, device sets)
    lib = None
    if a.index:
        lib = merge_indexes([json.load(open(p)) for p in a.index])
        with open(os.path.join(a.out, "library.json"), "w", encoding="utf-8") as fh:
            json.dump(lib, fh, indent=1)
            fh.write("\n")
        for name, e in lib.get("scenarios", {}).items():
            base = e.get("base_url") or lib.get("base_url")
            fn = e.get("file") or name + ".pgs"
            todo.append((name, dict(e, name=name), base.rstrip("/") + "/" + fn if base else None, ("bs", "grid")))
    if a.community:
        for name, e in community_places(a.community):
            todo.append((name, e, e.get("url"), tuple(e.get("main_link") or ("bs", "grid"))))
    local, remote = [], []
    for name, e, url, sets in todo:
        if a.only and name not in a.only:
            continue
        if a.missing and all(os.path.exists(view_path(a.out, part, name)) for part in a.parts):
            continue
        fn = e.get("file") or name.split("/")[-1] + ".pgs"
        path = next((os.path.join(d, fn) for d in a.pgs if os.path.exists(os.path.join(d, fn))), None)
        if path is not None:
            local.append((name, path, sets))
        elif a.fetch and url:
            remote.append((name, e, url, sets))
    n = 0

    def done(name, got):
        nonlocal n
        pv, s3 = got.get("preview"), got.get("scene")
        if pv is not None or s3 is not None:
            n += 1
        said = [f"preview {len(pv['polys'])} buildings, map {len(pv['map'])}x{len(pv['map'][0])}" if pv else "",
                f"3D {s3['b']['n']} buildings, {s3['u']['n']} users, {s3['p']['n']} paths{', hills' if 't' in s3 else ''}" if s3 else ""]
        print(f"{name}: " + ("; ".join(x for x in said if x) or "no views (the receivers are not a grid)"), flush=True)

    for name, path, sets in local:
        done(name, write_parts(name, path, a.parts, a.out, sets))
    if remote:
        import tempfile
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory(prefix="atlas-site-") as tmp, ThreadPoolExecutor(max(1, a.jobs)) as pool:
            for i in range(0, len(remote), max(1, a.jobs)):
                batch = remote[i:i + max(1, a.jobs)]
                paths = list(pool.map(lambda r: fetch(r[1], r[2], tmp), batch))
                for (name, _e, _u, sets), path in zip(batch, paths):
                    try:
                        done(name, write_parts(name, path, a.parts, a.out, sets))
                    finally:
                        os.remove(path)
    total = len(todo)
    print(f"{total} scenarios" + (" (library.json written)" if lib is not None else "") + f"; {n} built ({', '.join(a.parts)})")


if __name__ == "__main__":
    main()
