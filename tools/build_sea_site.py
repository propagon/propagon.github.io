"""Data and pictures of the page /sea/, made with propagon.ocean.

    python3 tools/build_sea_site.py places [id ...]      # data/sea/*.json: sound maps, data rates, water (about 10 minutes on 4 cores)
    python3 tools/build_sea_site.py air                  # assets/sea/air_*.jpg: radio past the horizon
    python3 tools/build_sea_site.py globe                # assets/sea/earth.jpg: the Earth with the depths of its seas

Needs propagon with the package propagon.ocean, and Pillow for the pictures."""
import base64
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from propagon import ocean

ROOT = Path(__file__).resolve().parent.parent
TONES = (1e3, 10e3, 40e3)                       # Hz of the sound maps
COLUMNS, ROWS = 240, 100
LOSS = (40.0, 140.0)                            # dB, first and last step of a byte
FAR = np.round(np.geomspace(3, 30e3, 17), 1)


def sig(x, n=3):
    return 0.0 if not x or not math.isfinite(x) else float(f"{x:.{n}g}")


def build(name):
    p = ocean.place(name)
    first, end = float(p.depth(0)), min(30e3, 0.98 * p.length)
    far = np.append(FAR[FAR < end], round(end, 1))
    line = np.linspace(0, far[-1], 400)
    ship = min(5.0, 0.3 * first)                                                          # depth of the sound source under a ship
    deep = round(min(100.0, 0.5 * first), 1)                                              # the submarine or vehicle
    side = round(min(100.0, 0.5 * float(p.depth(line).min())), 1)                         # two vehicles, over the whole way in the water
    sea = p.sound(wind=5)
    x, z = np.linspace(p.length / COLUMNS, p.length, COLUMNS), (np.arange(ROWS) + 0.5) * p.depths.max() / ROWS
    maps = {}
    for who, depth in (("ship", ship), ("sub", deep)):
        maps[who] = {}
        for f in TONES:
            loss = sea.loss_map(depth, x, z, f)
            code = np.where(np.isfinite(loss), np.clip(np.round((loss - LOSS[0]) / (LOSS[1] - LOSS[0]) * 253), 0, 253), 254)
            maps[who][f"{f / 1e3:g}"] = base64.b64encode(code.astype(np.uint8).tobytes()).decode()
    clicks, d = {}, min(1000.0, 0.9 * end)
    for who, depth in (("ship", ship), ("sub", deep)):
        q = sea.paths(depth, ship if who == "sub" else deep, d, most=40)
        loss = -20 * np.log10(np.abs(q.gains(10e3, waves=False)[0]) + 1e-12)
        keep = loss < loss.min() + 40
        clicks[who] = dict(distance=d, first=round(float(q.delay[0]), 4), late=[round(float(v) * 1e3, 2) for v in (q.delay - q.delay[0])[keep]],
                           loss=[round(float(v), 1) for v in loss[keep]], tops=q.tops[keep].tolist(), bottoms=q.bottoms[keep].tolist())
    ways, reach = {}, {}
    for pair, (a, b) in dict(side=(side, side), ship=(deep, ship), deck=(-15.0, -10.0)).items():
        w = p.ways(a, b, far, photons=150000)
        use = ("radio",) if pair == "deck" else ("sound", "light", "magnetic")
        ways[pair] = dict(source=a, receiver=b, **{k: [sig(v) for v in w[k]] for k in use})
        reach[pair] = {k: _reach(far, w[k]) for k in use}
    t, s = (float(v) for v in p.water.at(5.0))
    hears = {}
    for km in (2000, 5000, 10000):
        depths = np.arange(0, 40.01, 0.1)
        ok = ocean.listen_below(ocean.long_wave(20e3, km * 1e3, 500e3), 20e3, depths, temperature=t, salinity=s) > 0
        hears[str(km)] = round(float(depths[ok][-1]), 1) if ok.any() else 0.0
    row = json.loads((Path(ocean.__file__).parents[1] / "data" / "sea_places.json").read_text())
    row = next(r for r in row["places"] if r["id"] == name)
    keep = np.unique(np.concatenate([np.linspace(0, len(p.water.depth) - 1, 60).astype(int), [0, len(p.water.depth) - 1]]))
    zs = np.linspace(0, p.depths.max(), 90)
    axis = float(zs[np.argmin(p.water.sound_speed(zs))])
    out = dict(id=name, name=p.name, sea=p.sea, what=p.what, start=p.start, end=p.end, length_km=p.length / 1e3, seabed=p.seabed, light=p.light,
               depths=[round(float(v), 1) for v in p.depths], ship=ship, sub=deep, loss=LOSS, columns=COLUMNS, rows=ROWS, maps=maps,
               far=far.tolist(), ways=ways, reach=reach, clicks=clicks, hears=hears, axis=round(axis), cross_s=round(float(p.length / p.water.sound_speed(axis)), 1),
               water=dict(depth=[round(float(v), 1) for v in p.water.depth[keep]], temperature=[round(float(v), 2) for v in p.water.temperature[keep]],
                          salinity=[round(float(v), 2) for v in p.water.salinity[keep]], date=row["water"]["date"], cast=row["water"]["cast"], km_away=row["water"]["km_away"]),
               speed=dict(depth=[round(float(v), 1) for v in zs], speed=[round(float(v), 2) for v in p.water.sound_speed(zs)]))
    (ROOT / "data" / "sea" / f"{name}.json").write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False) + "\n")
    return name, reach


def _reach(far, rate, least=1e3):
    """Largest distance in m with at least 1 kbit/s, between the computed ones by a straight line in the logarithms."""
    ok = np.nonzero(np.asarray(rate) >= least)[0]
    if not len(ok):
        return 0.0
    i = ok[-1]
    if i == len(far) - 1:
        return float(far[-1])
    a, b = math.log(rate[i]), math.log(max(rate[i + 1], least * 1e-6))
    return sig(far[i] * (far[i + 1] / far[i]) ** ((a - math.log(least)) / (a - b)), 2)


def places(names):
    rows = ocean.places()
    names = names or [r["id"] for r in rows]
    (ROOT / "data" / "sea").mkdir(parents=True, exist_ok=True)
    with Pool(4) as pool:
        for name, reach in pool.imap_unordered(build, names):
            print(name, {k: {a: b for a, b in v.items() if b} for k, v in reach.items()}, flush=True)
    index = []
    for r in rows:
        f = ROOT / "data" / "sea" / f"{r['id']}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        a, b = d["start"], d["end"]
        index.append(dict(id=r["id"], name=r["name"], sea=r["sea"], what=r["what"], lat=round((a[0] + b[0]) / 2, 3), lon=round((a[1] + b[1]) / 2, 3),
                          deepest=round(max(d["depths"])), km=round(d["length_km"])))
    (ROOT / "data" / "sea" / "index.json").write_text(json.dumps(dict(places=index), separators=(",", ":"), ensure_ascii=False) + "\n")


RAMP = np.array([[3, 16, 31], [11, 53, 102], [31, 111, 181], [88, 185, 216], [201, 242, 240]], float)          # as in sea.js


def air():
    """Radio at 10 GHz from a mast of 15 m over the sea: usual air, and damp air of the trade winds over warm water."""
    from PIL import Image
    wide, high, km, top = 1600, 760, 80.0, 60.0
    d, h = np.linspace(km / wide, km, wide) * 1e3, (np.arange(high)[::-1] + 0.5) * top / high
    duct = float(ocean.duct_height(28, 75, 29, 8))
    for name, a in (("usual", 0.0), ("damp", duct)):
        sea = ocean.SeaRadio(10e9, 15, wind=8, temperature=29, air=a)
        gain = -np.asarray(sea.loss_db(d, h[::-1]))
        gain = (gain if gain.shape[0] == high else gain.T)[::-1]
        k = np.clip((gain + 190) / 90, 0, 0.99999) * 4                                    # -190 to -100 dB
        i = k.astype(int)
        rgb = RAMP[i] + (RAMP[i + 1] - RAMP[i]) * (k - i)[..., None]
        out = ROOT / "assets" / "sea" / f"air_{name}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.uint8(rgb)).save(out, quality=86, optimize=True)
        print(name, "duct of", round(a, 1), "m; loss at 60 km, 10 m:", np.round(sea.loss_db(60e3, 10.0), 1), "dB;", out.stat().st_size // 1024, "kB")


def globe():
    """The Earth with the depths of its seas, from the open terrain tiles at registry.opendata.aws/terrain-tiles (sea: ETOPO1 of NOAA)."""
    import io
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    zoom, n = 4, 16

    def tile(at):
        with urllib.request.urlopen(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{zoom}/{at[0]}/{at[1]}.png", timeout=60) as r:
            p = np.asarray(Image.open(io.BytesIO(r.read())).convert("RGB")).astype(float)
        return at, p[..., 0] * 256 + p[..., 1] + p[..., 2] / 256 - 32768
    whole = np.zeros((256 * n, 256 * n))
    with ThreadPoolExecutor(16) as pool:
        for (x, y), z in pool.map(tile, [(x, y) for x in range(n) for y in range(n)]):
            whole[256 * y:256 * y + 256, 256 * x:256 * x + 256] = z
    high, wide = 1024, 2048
    lat = np.radians(90 - (np.arange(high * 2) + 0.5) * 90 / high)
    row = (0.5 - np.arcsinh(np.tan(np.clip(lat, -1.4844, 1.4844))) / (2 * np.pi)) * 256 * n
    z = whole[np.clip(row.astype(int), 0, 256 * n - 1)].reshape(2 * high, wide * 2)                 # twice as fine, for smooth coasts
    z = np.clip(z, -11000, 6500)
    for pole, rows, middle in ((-4000.0, np.arange(2 * high)[lat > 1.4835], z[lat > 1.4835][-1]), (2800.0, np.arange(2 * high)[lat < -1.4835], z[lat < -1.4835][0])):
        smooth = np.convolve(np.tile(middle, 3), np.ones(501) / 501, "same")[wide * 2:wide * 4]    # the tiles end at 85 degrees
        share = np.clip((np.abs(lat[rows]) - 1.4835) / 0.03, 0, 1)[:, None]
        z[rows] = smooth * (1 - share) + pole * share
    ground = 6.371e6 * np.pi / (2 * high)
    gy, gx = np.gradient(z, ground)
    gx = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / (2 * ground) / np.maximum(np.cos(lat), 0.1)[:, None]
    k = 22.0
    shade = (0.45 * gx * k + 0.45 * gy * k + 0.77) / np.sqrt(1 + (gx * k) ** 2 + (gy * k) ** 2) / 0.77
    steps = np.array([-11000, -7500, -5500, -4000, -2500, -1000, -200, -20, 0])
    sea = np.array([[2, 6, 22], [3, 13, 44], [6, 28, 77], [9, 45, 108], [14, 72, 140], [28, 112, 166], [74, 164, 190], [125, 200, 208], [140, 210, 214]], float)
    land = np.array([[40, 46, 50], [58, 63, 66], [86, 90, 92], [128, 131, 132]], float)
    rgb = np.where((z < 0)[..., None], np.stack([np.interp(z, steps, sea[:, c]) for c in range(3)], -1),
                   np.stack([np.interp(z, [0, 800, 2500, 5500], land[:, c]) for c in range(3)], -1))
    rgb = np.clip(rgb * np.clip(shade, 0.35, 1.6)[..., None], 0, 255)
    rgb = rgb.reshape(high, 2, wide, 2, 3).mean((1, 3))
    out = ROOT / "assets" / "sea" / "earth.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.uint8(rgb)).save(out, quality=84, optimize=True)
    print(out.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "places"
    if what == "places":
        places(sys.argv[2:])
    elif what == "air":
        air()
    else:
        globe()
