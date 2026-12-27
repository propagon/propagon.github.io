#!/usr/bin/env python3
"""The site of the live twin page (/twin/) and its first answers.

    python3 tools/build_live_twin_page.py --src ../propagon

cuts a piece of Chicago out of py/data/chicago_south_loop.geojson, lays the
streets of tools/chicago_south_loop_streets.json between the buildings, puts
three masts on the roofs and writes data/live-twin/site.json. What propagon.twin.Studio
answers to the first questions of the page goes to data/live-twin/start.json, so
that the city and its map are there before Python has been loaded, and the paths
that it traced for this go to data/live-twin/paths.npz, so that Python in the
browser goes on from there.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CENTRE, HALF = (-240.0, 120.0), 230.0                       # of the piece, metres in the map of the South Loop
POINTS = 1800                                               # of the map, as twin/twin.js asks for them
# roofs that cover this piece well (greedy choice among all its roofs from 28 to 75 m)
MASTS = {"A": (72.4, -113.5, 28.9), "B": (-180.3, -33.3, 35.1), "C": (-90.0, -184.4, 40.8)}


def site():
    from propagon.multimodal import streets_from_osm
    from propagon.scene import latlon_from_enu
    from propagon.twin import SiteModel
    whole = SiteModel.load(ROOT / "py/data/chicago_south_loop.geojson")
    origin = [round(float(v), 7) for v in latlon_from_enu(*CENTRE, whole.settings["origin"])]
    s = SiteModel(name="Chicago, South Loop", ground_material=whole.settings["ground_material"], origin=origin,
                  credit=whole.settings["credit"].replace("Buildings (c)", "Buildings and streets (c)"))
    n = 0
    for b in whole.things["building"].values():
        f = np.array(b["footprint"]) - CENTRE
        if np.abs(f.mean(0)).max() < HALF:
            n += 1
            s.add("building", f"building {n}", footprint=np.round(f, 2).tolist(), height=round(b["height"], 1),
                  base=b["base"], material=b["material"])
    (x0, y0, _), (x1, y1, _) = s.scene.bounds()             # vehicles come and go where the buildings end
    net = streets_from_osm(ROOT / "tools/chicago_south_loop_streets.json", origin, (x0, y0, x1, y1))
    for i, x in enumerate(net.streets, 1):
        s.add("street", f"street {i}", name=x.name, line=np.round(x.line, 1).tolist(), lanes=[x.lanes_ab, x.lanes_ba],
              lane_width=x.lane_width, sidewalk=x.sidewalk, speed=round(x.speed, 1))
    for name, at in MASTS.items():
        for i, azimuth in enumerate((30.0, 150.0, 270.0), 1):
            s.add("cell", f"{name}-{i}", position=list(at), power_dbm=46.0, azimuth_deg=azimuth, downtilt_deg=8.0, rows=8)
    return s


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--src", default="../propagon", help="the simulator's repository")
    sys.path.insert(0, str(Path(a.parse_args().src).resolve()))
    from propagon.twin import SiteModel, Studio
    out = ROOT / "data/live-twin"
    out.mkdir(parents=True, exist_ok=True)
    s = site()
    s.save(out / "site.json")
    studio = Studio(SiteModel.load(out / "site.json"), threaded=False)
    first = {k: studio.call(k, v)["ok"] for k, v in dict(hello={}, site={}, state={}, map=dict(points=POINTS)).items()}
    (out / "start.json").write_text(json.dumps(first, separators=(",", ":"), allow_nan=False) + "\n")
    studio.twin.tracer.save(out / "paths.npz", small=True)
    m = first["map"]
    print(s, f"map {m['nx']} x {m['ny']} every {m['spacing']:g} m,", {k: v for k, v in m["summary"].items() if k != "share"})
    for f in ("site.json", "start.json", "paths.npz"):
        print(f, round((out / f).stat().st_size / 1e3), "kB")


if __name__ == "__main__":
    main()
