"""Make the data of the page /underground/ from the simulator: the places, the signal on the walls of every tunnel (a picture
that the 3D view wraps around it), the signal across the tunnels, and the curves.

    python tools/build_underground_site.py                    # all places, into data/underground/
    python tools/build_underground_site.py moon-settlement    # only some of them
    python tools/build_underground_site.py --checks ../propagon/docs    # the comparison with measurements, after tools/check_underground.py there
    python tools/build_underground_site.py --scan mesh.stl    # the mine of the 3D view, from Zenodo 18835599 (CC BY 4.0)

Needs the simulator (repository propagon/propagon, with propagon.underground), numpy and Pillow; --scan also fast-simplification.
Run it again when the places or the model change. One BLAS thread per process is fastest: OPENBLAS_NUM_THREADS=1.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from propagon import underground as ug

OUT = Path(__file__).resolve().parent.parent / "data" / "underground"
C = 299792458.0
WIDE, AROUND = 1024, 64                                                # pixels of the picture along and around a tunnel
SIDE = 256                                                             # and along a side street
VIEW = {"mars-lava-tube": 600, "sitarjevec": 45}                       # metres shown in 3D, otherwise 300
FREQUENCIES = (450e6, 900e6, 2.4e9, 5.9e9)


def ring(shape, n=AROUND):
    """The wall as a closed line: points (y, z, share of the way around), with all corners, from the middle of the floor over the left side."""
    line = shape.outline(720)
    line = np.vstack([line, line[:1]])
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    even = np.linspace(0, way[-1], n + 1)
    d = np.diff(line, axis=0)
    turn = np.abs(np.angle(np.exp(1j * (np.arctan2(d[1:, 1], d[1:, 0]) - np.arctan2(d[:-1, 1], d[:-1, 0])))))
    corners = way[1:-1][turn > 0.35]
    even = even[np.min(np.abs(even[:, None] - corners[None]), 1) > way[-1] / n / 3] if len(corners) else even
    s = np.unique(np.r_[even, corners, 0, way[-1]])
    return np.c_[np.interp(s, way, line[:, 0]), np.interp(s, way, line[:, 1]), s / way[-1]]


def before_wall(shape, off, n=AROUND):
    """Points ``off`` metres in front of the wall, at the middles of the pixels around the tunnel."""
    line = shape.outline(720)
    line = np.vstack([line, line[:1]])
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    s = (np.arange(n) + 0.5) / n * way[-1]
    y, z = np.interp(s, way, line[:, 0]), np.interp(s, way, line[:, 1])
    ty, tz = np.interp(s + 0.01, way, line[:, 0]) - y, np.interp(s + 0.01, way, line[:, 1]) - z
    size = np.hypot(ty, tz)
    y, z = y - tz / size * off, z + ty / size * off                    # the open side is to the left of the way around
    w, h = shape.width / 2, shape.height
    y, z = np.clip(y, -w + off, w - off), np.clip(z, off, h - off)
    for _ in range(40):                                                # out of corners
        bad = ~shape.contains(y, z)
        if not bad.any():
            break
        y[bad], z[bad] = y[bad] * 0.95, z[bad] + (h / 2 - z[bad]) * 0.05
    return y, z


def level(field, x, y, z, more=3):
    """Mean level (dB) of both directions of the field at ``x`` (nx,) times ``y, z`` (np,), from ``more`` places in every step of x,
    with what uneven walls scatter."""
    step = x[1] - x[0]
    xs = np.maximum((x[:, None] + step * ((np.arange(more) + 0.5) / more - 0.5)).ravel(), 0.3)
    p = power(field, xs[:, None], y[None], z[None]).reshape(len(x), more, len(y)).mean(1)
    return 10 * np.log10(p + 1e-30)


def power(field, x, y, z):
    """Power of both directions of the field at points: the guided waves and the mean of what uneven walls scatter."""
    return (np.abs(field.at(x, y, z)) ** 2).sum(-1) + sum(field.scattered(x, y, z, q) for q in "hv")


def grey(a, lo, hi):
    return np.clip((a - lo) / (hi - lo) * 254 + 1, 1, 255).astype(np.uint8)


def clean(a, digits=1):
    return [None if not np.isfinite(v) else round(float(v), digits) for v in np.atleast_1d(a)]


def tunnel(p):
    line = p.line()
    f = line.solve(p.fc, tx=p.tx)
    end = min(line.length, VIEW.get(p.id, 300))
    shape = p.shape
    off = 0.3 if shape.height < 10 else 1.0
    x = (np.arange(WIDE) + 0.5) / WIDE * end
    y, z = before_wall(shape, off)
    walls = level(f, x, y, z)
    # side streets: strips below the main picture
    sides, strips, start = [], [], 0.0
    number = -1
    pieces = []
    for q in line.pieces:
        if hasattr(q, "section"):
            stop = min(q.length, max(end - start, 0))
            if stop > 0:
                pieces.append({"length": round(stop, 2), **({"radius": q.radius} if math.isfinite(q.radius) else {})})
        else:
            number += 1
            if start < end:
                pieces.append({"length": q.width, "crossing": True})
                for side in ("left", "right"):
                    b = f.branch(number, side)
                    s = ug.rectangle(q.width, shape.height)
                    u = (np.arange(SIDE) + 0.5) / SIDE * 24
                    strips.append(level(b, u, *before_wall(s, off)))
                    sides.append({"at": round(start + q.width / 2, 2), "side": side, "length": 24, "ring": np.round(ring(s), 3).tolist()})
        start += q.length
    lo, hi = np.percentile(walls, [2, 98])
    lo, hi = 5 * math.floor((lo - (10 if strips else 0)) / 5), 5 * math.ceil(hi / 5)
    picture = np.zeros((AROUND * (1 + math.ceil(len(strips) / 4)), WIDE), np.uint8)
    picture[:AROUND] = grey(walls.T, lo, hi)
    for i, s in enumerate(strips):
        r, c = AROUND * (1 + i // 4), SIDE * (i % 4)
        picture[r:r + AROUND, c:c + SIDE] = grey(s.T, lo, hi)
    Image.fromarray(picture).save(OUT / f"{p.id}.png", optimize=True)
    # the signal across the tunnel
    cuts, at = [], [v for v in (10, 50, 200, 500) if v < min(line.length, 1000)][:3] if end > 60 else [5, 15, 40]
    ny = 120
    nz = max(int(ny * shape.height / shape.width), 40)
    yy, zz = np.meshgrid((np.arange(ny) + 0.5) / ny * shape.width - shape.width / 2, shape.height - (np.arange(nz) + 0.5) / nz * shape.height)
    inside = shape.contains(yy, zz)
    every = power(f, np.array(at, float)[:, None], yy[inside][None], zz[inside][None])                      # all distances at once: the ways of the rays are the same
    for a, values in zip(at, every):
        e = np.zeros(yy.shape)
        e[inside] = values
        d = np.where(inside, 10 * np.log10(e + 1e-30), np.nan)
        top = float(np.nanpercentile(d, 99.5))
        cuts.append((a, round(top, 1), np.where(inside, grey(np.nan_to_num(d, nan=-300), top - 30, top), 0)))
    Image.fromarray(np.concatenate([c[2] for c in cuts], 1).astype(np.uint8)).save(OUT / f"{p.id}-cuts.png", optimize=True)
    # loss along the tunnel, in the mean over 10 m
    far = min(line.length, 1500.0) - (0 if math.isinf(line.length) else 1)
    d = np.unique(np.round(np.r_[np.linspace(5, min(100, far), 40), np.linspace(min(100, far), far, 90)], 1))
    if far < 60:
        d = np.linspace(2, far, 60)
    window = 10.0 if far > 60 else 3.0
    curve = {"x": clean(d), "loss": clean(f.mean_loss(d, *p.rx, window=window)), "open": clean(20 * np.log10(4 * np.pi * d * p.fc / C)), "window": window}
    if "box" in p.data:
        t = p.line(train=(100.0, 0.0)).solve(p.fc, tx=p.tx)
        curve["other"] = {"name": f"with a train from 100 m to {100 + p.data['box'][4]:.0f} m", "loss": clean(t.mean_loss(d, *p.rx))}
    reach = [{"fc": fc, "far": [round(line.solve(fc, tx=p.tx).reach(a, *p.rx, farthest=min(line.length, 3000))) for a in (100, 140)]} for fc in FREQUENCIES]
    out = {"end": end, "ring": np.round(ring(shape), 3).tolist(), "size": [shape.width, shape.height], "pieces": pieces, "sides": sides, "range": [lo, hi],
           "cuts": [{"at": a, "top": t} for a, t, _ in cuts], "curve": curve, "reach": reach, "length": min(line.length, 1e6), "tx": p.tx, "rx": p.rx,
           "rough": p.data.get("rough")}
    if p.roof:
        out["roof"] = {"thick": p.roof, "loss": [round(ug.roof_loss(fc, p.rock, p.roof), 1) for fc in FREQUENCIES]}
    if number >= 0:                                                    # around the corner, against straight on
        out["corner"] = [{"away": a, "side": round(float(f.branch(0, "left").mean_loss(a, 0, 1.5, window=4)), 1), "main": round(float(f.mean_loss(line.starts[1] + a, 0, 1.5, window=4)), 1)} for a in (5, 10, 20)]
    return out


def ground(p):
    e, names = p.earth(), list(p.points)
    a, b = (np.array(p.points[n], float) for n in names)
    out = {"points": {n: list(v) for n, v in p.points.items()}, "loss": round(float(e.loss(p.fc, a, [b])[0]), 1)}
    if "coil" in p.data:
        out["call"] = []
        for start, stop in ((names[0], names[1]), (names[1], names[0])):
            c = ug.call(e, p.coil(start), p.points[stop], power=p.data["power"])
            out["call"].append({"from": start, "to": stop, "fc": clean(c.fc, 0), "quality": clean(c.quality), "best": round(c.best), "rate": round(c.rate(), 2 if c.rate() < 10 else 0)})
        out["coil"] = p.data["coil"]
        out["power"] = p.data["power"]
    return out


def curves():
    """What the pages of the places in the ground draw."""
    out, d = {}, np.geomspace(5, 1000, 60)
    f = ug.place("farm-field")
    out["farm-field"] = {"x": clean(d), "xLabel": "Distance to the mast (m)", "log": True, "series": [
        {"name": n, "y": clean(ug.Earth([(ug.soil(w, "loam"), None)]).loss(f.fc, (0, 0, -0.4), np.c_[d, 0 * d, 0 * d + 5.0]))}
        for n, w in (("dry, 5 % water", 0.05), ("moist, 20 %", 0.20), ("wet, 35 %", 0.35))]}
    s, d = ug.place("street-pipe"), np.geomspace(2, 300, 60)
    out["street-pipe"] = {"x": clean(d), "xLabel": "Distance along the street (m)", "log": True, "series": [
        {"name": f"{fc / 1e6:.0f} MHz", "y": clean(s.earth().loss(fc, (0, 0, -1.5), np.c_[d, 0 * d, 0 * d + 5.0]))} for fc in (169e6, 433e6, 868e6)]}
    g, d = ug.place("glacier"), np.linspace(5, 200, 40)
    out["glacier"] = {"x": clean(d), "xLabel": "Depth of the sensor (m)", "series": [
        {"name": f"{fc / 1e6:.0f} MHz", "y": clean([g.earth().loss(fc, (0, 0, -v), [(20, 0, 1.0)])[0] for v in d])} for fc in (173e6, 433e6, 868e6)]}
    m, d = ug.place("salt-mine"), np.linspace(5, 300, 60)
    out["salt-mine"] = {"x": clean(d), "xLabel": "Rock between the rooms (m)", "series": [
        {"name": f"{fc / 1e6:.0f} MHz", "y": clean(m.earth().loss(fc, (0, 0, -460.0), np.c_[d, 0 * d, 0 * d - 460.0]))} for fc in (150e6, 433e6, 900e6)]}
    return out


def place(p):
    row = {"id": p.id, "world": p.world, "group": p.group, "name": p.name, "what": p.what, "sizes": p.sizes, "source": list(p.source), "fc": p.fc, "tunnel": p.tunnel}
    row.update(tunnel(p) if p.tunnel else ground(p))
    (OUT / f"{p.id}.json").write_text(json.dumps(row, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return row


def checks(docs):
    """The road tunnel in the Massif Central, and what tools/check_underground.py of the simulator found."""
    docs = Path(docs)
    data, found = (json.loads((docs / f"underground-{n}.json").read_text(encoding="utf-8")) for n in ("measurements", "benchmark"))
    m, p = data["road tunnel"]["900 MHz"], ug.place("massif-central")
    at, level = np.array(m["m"], float), np.array(m["dB"])
    x = np.arange(5.0, 2501.0)
    ours = np.interp(at, x, -p.line().solve(900e6, tx=p.tx).loss(x, *p.rx))
    mean = lambda v: np.array([10 * np.log10(np.mean(10 ** (v[(at >= a) & (at < a + 100)] / 10))) for a in range(100, 2500, 100)])  # noqa: E731
    a, b = mean(ours), mean(level)
    b = b + np.median(a - b)
    assert abs(np.sqrt(np.mean((a - b) ** 2)) - found["road tunnel"]["900 MHz"]["rms_100m_dB"]) < 0.06
    r, r2, d = found["road tunnel"]["900 MHz"], found["road tunnel"]["2100 MHz"], found["delay spread (ns)"]
    off = max(abs(v - w) for v, w in zip(*(r["fades_m"][i] for i in (0, 1)))) if len(r["fades_m"]) == 2 else max(abs(v - w) for v, w in r["fades_m"])
    near, scan = d["Slovenia 4.0 GHz, measured"][:8], d["Slovenia 4.0 GHz, uneven as scanned"][:8]
    corners = found["corners in a dam and two coal mines"]
    dam = [v for k, v in corners.items() if k.startswith("Coulee")]
    bare, coal, full = (corners[k] for k in ("Coal mine, 90 m to the corner, smooth", "Coal mine, 90 m to the corner, walls uneven by 0.25 m over 2 m", "SRCM, 70 m to the corner, walls uneven by 0.05 m over 1 m"))
    s, soils = found["sensors in soil"], [v for k, v in found["soils in laboratories"].items() if "not used" not in k]
    deeper = [v["from_15_to_30_cm_dB"] for v in s.values() if "from_15_to_30_cm_dB" in v]
    rows = [
        ["Road tunnel in France, 900 MHz", f"The signal falls by {-r['slope_dB_per_km'][0]:.1f} dB per kilometre in the measurement and by {-r['slope_dB_per_km'][1]:.1f} dB in Propagon. "
         f"The four deepest fades lie within {off} m of where they were measured. The means over 100 m differ by {r['rms_100m_dB']:.1f} dB."],
        ["The same tunnel at 2.1 GHz", f"Less good: the means differ by {r2['rms_100m_dB']:.1f} dB, near 1.7 km by up to 13 dB. The signal falls by {-r2['slope_dB_per_km'][1]:.1f} dB per kilometre in Propagon and only by {-r2['slope_dB_per_km'][0]:.1f} dB in the measurement."],
        ["Mine in Slovenia, 4 GHz", f"Echoes last {min(near)} to {max(near)} ns up to 30 m from the antenna. Propagon finds {min(scan):.1f} to {max(scan):.1f} ns with walls as uneven as in the laser scan and {min(d['Slovenia 4.0 GHz, smooth'][:8]):.1f} to {max(d['Slovenia 4.0 GHz, smooth'][:8]):.1f} ns with smooth ones. A late echo at 35 m is missing."],
        ["Around corners in a dam and a coal mine, 455 MHz to 5.8 GHz", f"From the main tunnel into a side tunnel the loss is {min(v['rms_dB'] for v in dam):.0f} to {max(v['rms_dB'] for v in dam):.0f} dB off in the dam and {coal['rms_dB']:.0f} dB in the coal mine, with nothing fitted. We took the bumps of the mine in Slovenia, because those of the coal mine are not published. With smooth walls it is {bare['rms_dB']:.0f} dB off."],
        ["Around a corner in a small mine full of cables and rails", f"Does not fit: {full['rms_dB']:.0f} dB off. We do not model metal things in a tunnel."],
        ["Iron mine in Sweden, 2.45 GHz", "Echoes last {} to {} ns in the measurement, but only {:.1f} to {:.1f} ns in Propagon, even with walls as uneven as in the mine in Slovenia. We do not know what sends the late echoes back.".format(*d["Kiruna, measured"], *d["Kiruna, as uneven as the mine in Slovenia"])],
        ["Basement tunnel in Sweden, 3.5 GHz", "Does not fit: echoes last {} to {} ns, in Propagon {:.1f} to {:.1f} ns. The tunnel is full of metal pipes and doors, which we do not model.".format(*d["Linkoping, measured"], *d["Linkoping, without pipes and doors"])],
        ["Coal mine in India, 2.4 GHz", f"Not a test: the readings scatter so much that our model ({found['coal mine']['rms_dB']:.1f} dB off) is hardly better than open air ({found['coal mine']['free_space_rms_dB']:.1f} dB)."],
        ["Coils in a tank of dry sand, 8 MHz", "From 0.4 to 2.2 m apart, the signal differs by {:.0f} dB. This is a test of short distances only.".format(max(found["coils in sand"].values()))],
        ["Buried radios in four fields in Tasmania, 433 MHz", f"The fall with distance from 3 to 200 m fits within {s['over distance']['rms_dB']:.0f} dB. But the step from 15 to 30 cm deep cost {min(v[0] for v in deeper):.0f} to {max(v[0] for v in deeper):.0f} dB in the test and only {min(v[1] for v in deeper):.0f} to {max(v[1] for v in deeper):.0f} dB in Propagon, and from field to field we are off by {s['from field to field']['rms_dB']:.0f} dB."],
        ["Soils in laboratories, 0.3 to 19 GHz", f"{sum(v['values'] for v in soils)} values. In the middle of every band Propagon finds {min(v['loss_factor_over_measured'] for v in soils):.1f} to {max(v['loss_factor_over_measured'] for v in soils):.1f} times the measured loss factor. Single soils differ from it by a factor of two at 300 MHz, and by less at higher frequencies."],
        ["Not compared yet", "Rescue calls through rock. And nobody has measured a tunnel on the Moon or Mars."]]
    (OUT / "checks.json").write_text(json.dumps({"road": {"x": list(range(150, 2550, 100)), "computed": clean(a), "measured": clean(b)}, "list": rows}, ensure_ascii=False, indent=0), encoding="utf-8")
    print("\n".join(": ".join(r) for r in rows))


def index():
    rows = []
    for p in ug.places().values():
        rows.append({"id": p.id, "world": p.world, "group": p.group, "name": p.name, "what": p.what, "fc": p.fc, "tunnel": p.tunnel})
    (OUT / "index.json").write_text(json.dumps({"places": rows}, ensure_ascii=False, indent=0), encoding="utf-8")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="*")
    a.add_argument("--scan")
    a.add_argument("--checks")
    a = a.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.scan:
        from underground_scan import mesh
        mesh(a.scan, OUT)
        raise SystemExit
    if a.checks:
        checks(a.checks)
        raise SystemExit
    extra = curves()
    for p in ug.places().values():
        if a.names and p.id not in a.names:
            continue
        row = place(p)
        if p.id in extra:
            row["chart"] = extra[p.id]
            (OUT / f"{p.id}.json").write_text(json.dumps(row, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(p.id, "range", row.get("range"), "loss", row.get("loss"), [(r["fc"] / 1e6, r["far"]) for r in row.get("reach", [])], flush=True)
    index()
