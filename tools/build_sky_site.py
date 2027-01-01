"""Build the data behind the satellite page (/satellites/).

    python tools/build_sky_site.py LIBRARY_INDEX.json --pgs DIR [-j 4]

LIBRARY_INDEX.json is the index of the satellite library (library_sat-1.json) and
DIR holds its .pgs files. Writes data/sky/index.json (all places, the loss in the
air, and the comparison with the models of the 3GPP and the ITU) and one
data/sky/<name>.json per place with

* the building outlines (decimetres) and heights around the users;
* the users, and for each the skyline: how high the buildings reach in 360
  azimuths, in steps of 0.4 degrees (rounded);
* for every traced direction and user the power of all paths but the line of
  sight, in steps of 0.4 dB below free space, at 2 and 20 GHz.

The page works the pass out from these as propagon.atlas.Sky.fly does. Needs a
Propagon with propagon.atlas.sky (the release after 9.3.1).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "sky")
VIEW = 150.0                     # half side of the map (m)
CARRIERS = (2e9, 20e9)
KEEP = ("city", "country", "continent", "environment", "lat", "lon", "n_buildings", "n_paths", "bytes", "file", "los_by_elevation")


def pack(a, scale):
    return base64.b64encode(np.clip(np.round(np.asarray(a, float) / scale), 0, 255).astype(np.uint8).tobytes()).decode("ascii")


def place(job):
    path, out, name = job
    from propagon import atlas
    from propagon.scene import points_in_polygon
    warnings.filterwarnings("ignore")
    sky = atlas.Sky.open(path)
    blocks = []
    users = sky.street.positions
    for b in sky.scenario.scene().buildings:
        q = np.asarray(b.footprint, float)
        if (points_in_polygon(users[:, :2], q) & (users[:, 2] > b.top)).any():
            continue                                        # a low building that the ground covers: people stand above it
        if (q.min(0) < VIEW).all() and (q.max(0) > -VIEW).all():
            blocks.append([round(float(b.height)), np.round(q * 10).astype(int).ravel().tolist()])
    rest = {}
    for fc in CARRIERS:
        with np.errstate(divide="ignore"):
            rest[f"{fc / 1e9:g}"] = pack(np.minimum(-10 * np.log10(sky._others(fc)[0]), 102.0), 0.4)
    doc = dict(name=name, view=VIEW, blocks=blocks, users=np.round(sky.street.positions[:, :2] * 10).astype(int).ravel().tolist(),
               azimuth=[round(x, 3) for x in sky.azimuth.tolist()], elevation=sky.elevation.tolist(), skyline=pack(sky.skyline, 0.4), rest=rest)
    with open(os.path.join(out, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"))
    return name, float(np.median([b.height for b in sky.scenario.scene().buildings]))


def models(scen, height):
    """Share of users who see the satellite, per environment and elevation: the library, TR 38.811 and P.2108
    (low, mid or high-rise after the median building height of each place)."""
    from propagon.itu import slant_clutter_probabilities
    from propagon.scenarios.tr38811 import tables
    t = tables()["los_probability"]
    el = np.arange(10, 91, 10.0)
    out = {}
    for env, key in (("dense-urban", "dense_urban"), ("urban", "urban"), ("suburban", "suburban_rural"), ("rural", "suburban_rural")):
        names = [n for n, e in scen.items() if e["environment"] == env]
        kinds = ["low-rise" if height[n] <= 8 else "mid-rise" if height[n] <= 20 else "high-rise" for n in names]
        itu = {k: [float(slant_clutter_probabilities(2e9, x, 1.5, k)[0]) / 100 for x in el] for k in set(kinds)}
        out[env] = dict(n=len(names), library=np.round(np.mean([[scen[n]["los_by_elevation"][f"{x:g}"] for x in el] for n in names], 0), 3).tolist(),
                        tr38811=np.round(t[key], 3).tolist(), p2108=np.round(np.mean([itu[k] for k in kinds], 0), 3).tolist())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index")
    ap.add_argument("--pgs", required=True)
    ap.add_argument("-j", "--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    from propagon.absorption import slant_path_loss_db
    with open(a.index, encoding="utf-8") as f:
        lib = json.load(f)
    os.makedirs(OUT, exist_ok=True)
    scen = lib["scenarios"]
    with ProcessPoolExecutor(a.jobs) as pool:
        height = dict(pool.map(place, [(os.path.join(a.pgs, e["file"]), OUT, n) for n, e in scen.items()]))
    el = np.arange(1, 91, 1.0)
    doc = {k: lib[k] for k in ("library", "title", "base_url", "doi", "license", "attribution", "built_with", "n_scenarios", "total_bytes")}
    doc["air_db"] = {f"{fc / 1e9:g}": np.round(slant_path_loss_db(fc / 1e9, el), 3).tolist() for fc in CARRIERS}
    doc["models"] = models(scen, height)
    doc["scenarios"] = {n: {k: e[k] for k in KEEP if k in e} for n, e in scen.items()}
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
