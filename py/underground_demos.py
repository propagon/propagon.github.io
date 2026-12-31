"""Demos of the page /underground/: a tunnel of your own, a buried sensor, a call through the rock."""
import base64
import math
import time

import numpy as np

from propagon import underground as ug

C = 299792458.0
WALLS = {"moon": lambda: ug.place("moon-settlement").rock, "mars": lambda: ug.place("mars-settlement").rock, "concrete": lambda: "concrete",
         "granite": lambda: ug.ohmic(6.0, 0.01), "coal": lambda: ug.place("coal-mine").rock}


def _clean(a, digits=1):
    return [round(float(v), digits) if math.isfinite(v) else None for v in np.atleast_1d(a)]


def _open(d, fc):
    return 20 * np.log10(4 * np.pi * np.asarray(d, float) * fc / C)


def tunnel(shape="round", width=5.0, height=4.2, walls="mars", rough=0.01, fc_mhz=900.0, bend=0.0):
    """Loss along 500 m of a tunnel, and the signal across it 100 m from the antenna."""
    t0 = time.perf_counter()
    w, h, fc = min(max(float(width), 1.5), 10.0), min(max(float(height), 1.5), 8.0), float(fc_mhz) * 1e6
    if shape == "round":
        h = min(max(h, 0.55 * w), w)
        section = ug.circle(w, floor=w - h)
    elif shape == "arch":
        section = ug.arch(w, h, wall=max(h - w / 2, 0.3 * h))
    else:
        section = ug.rectangle(w, h)
    pieces = [ug.Piece(500, section)] if not bend else [ug.Piece(100, section), ug.Piece(100, section, radius=float(bend)), ug.Piece(300, section)]
    many = {150.0: 60, 450.0: 90, 900.0: 150}.get(float(fc_mhz), 200)
    line = ug.Line(pieces, walls=WALLS[walls](), rough=ug.Rough(float(rough), 1.0 if rough > 0.03 else None) if rough else None, modes=many, rays=8000)
    tx, rx = (round(0.25 * w, 2), round(0.7 * h, 2)), (0.0, min(1.5, round(h / 2, 2)))
    f = line.solve(fc, tx=tx)
    d = (np.arange(1000) + (np.arange(1000) * 0.6180339887 + 0.3) % 1) / 2 + 0.3                         # two places in every metre, not evenly spaced
    d = np.minimum(d, 500.0)
    g, s = f.gain(d, *rx), f.scattered(d, *rx)                         # the guided waves, and the mean power of what rough walls scatter
    x, loss = np.arange(5.0, 500, 10), -10 * np.log10(np.mean((np.abs(g) ** 2 + s).reshape(50, 20), 1))
    draw = np.random.default_rng(1).normal(size=(2, len(d)))           # these arrive with random phases
    db = -20 * np.log10(np.abs(g + np.sqrt(s / 2) * (draw[0] + 1j * draw[1])))
    fits = np.convolve(np.pad(db <= 100, 60, mode="edge"), np.ones(121) / 121, "valid") >= 0.95               # 95 % of the places in 60 m around
    reach = 500 if fits.all() else 5 * round(float(d[np.argmin(fits)]) / 5)
    ny = 72
    nz = max(int(ny * section.height / section.width), 24)
    y, z = np.meshgrid((np.arange(ny) + 0.5) / ny * section.width - section.width / 2, section.height - (np.arange(nz) + 0.5) / nz * section.height)
    inside = section.contains(y, z)
    level = np.full(y.shape, -300.0)
    at = np.full(inside.sum(), 100.0)
    # rays to 3,000 points take a minute; the guided waves alone are within 0.3 dB in the mean at this distance
    e = f.at(at, y[inside], z[inside]) if shape == "box" or bend else f._read(f.parts[0], at, y[inside], z[inside])
    level[inside] = 10 * np.log10((np.abs(e) ** 2).sum(-1) + sum(f.scattered(at, y[inside], z[inside], q) for q in "hv") + 1e-30)
    top = np.percentile(level[inside], 99.5)
    grey = np.where(inside, np.clip((level - top + 30) / 30 * 254 + 1, 1, 255), 0).astype(np.uint8)
    basis = f.parts[0].basis
    waves = 2 * basis.n if hasattr(basis, "n") else basis.size[0] * basis.size[1]
    note = "" if h == float(height) and w == float(width) else f"The tunnel was made {w:.1f} m wide and {h:.1f} m high, since this shape needs it. "
    note += f"The antenna stands upright {tx[1]:.1f} m over the floor and {tx[0]:.1f} m beside the middle, the phone is held {rx[1]:.1f} m high in the middle."
    if min(w, h) < 2 * C / fc:
        note += f" The waves are {C / fc:.1f} m long. A tunnel this narrow hardly lets them in, and the loss is less certain than in a wider one."
    if bend:
        note += f" From 100 to 200 m the tunnel bends with a radius of {bend:.0f} m."
    return dict(ms=round(1e3 * (time.perf_counter() - t0)), per_100m=float(f"{100 * line.attenuation(fc):.2g}"), reach=reach, whole=reach == 500, waves=int(waves),
                x=_clean(x), loss=_clean(loss), open=_clean(_open(x, fc)), note=note, bend=float(bend),
                cut=dict(w=ny, h=nz, wide=section.width, high=section.height, grey=base64.b64encode(grey.tobytes()).decode()))


def buried(depth_cm=40.0, water=0.2, kind="loam", fc_mhz=868.0, height=5.0):
    """A sensor in moist soil that sends to a mast."""
    t0 = time.perf_counter()
    depth, fc, h = min(max(float(depth_cm), 5.0), 500.0) / 100, float(fc_mhz) * 1e6, min(max(float(height), 0.5), 50.0)
    ground = ug.Earth([(ug.soil(float(water), kind), None)])
    x = np.geomspace(2, 2000, 28)
    mast = np.c_[x, 0 * x, 0 * x + h]
    depths = np.linspace(0.05, max(1.0, min(1.5 * depth, 5.0)), 9)
    at100 = lambda d: float(ground.loss(fc, (0, 0, -d), [(100.0, 0, h)])[0])  # noqa: E731
    return dict(at100=round(at100(depth), 1), above100=round(float(ground.loss(fc, (0, 0, 0.1), [(100.0, 0, h)])[0]), 1), per_m=round(ug.loss_per_metre(ug.soil(float(water), kind), fc)),
                reach=round(ug.reach(ground, fc, depth, 140.0, height=h)), x=_clean(x), loss=_clean(ground.loss(fc, (0, 0, -depth), mast)), surface=_clean(ground.loss(fc, (0, 0, 0.1), mast)),
                depths=_clean(100 * depths, 0), deep=_clean([at100(d) for d in depths]), ms=round(1e3 * (time.perf_counter() - t0)))


def rescue(depth=700.0, ohm=0.001, radius=20.0, power=100.0):
    """A call from a loop on the surface to a small loop under ground, and the answer."""
    t0 = time.perf_counter()
    d, s = min(max(float(depth), 20.0), 1500.0), float(ohm)
    rock = ug.Earth([(ug.ohmic(7.0, s), None)])
    fc = np.geomspace(100, 100e3, 28)
    down = ug.call(rock, ug.Loop((0, 0, 0), float(radius), 4, wire=0.004), (0, 0, -d), power=float(power), fc=fc)
    up = ug.call(rock, ug.Loop((0, 0, -d), 0.5, 20, wire=0.002), (0, 0, 0), power=10.0, fc=fc)
    one = lambda c: dict(best=float(f"{c.best:.2g}"), top=round(float(np.max(c.quality)), 1), quality=_clean(np.maximum(c.quality, -200)))  # noqa: E731
    return dict(fc=_clean(fc, 0), down=one(down), up=one(up), skin=round(math.sqrt(2 / (2 * math.pi * 1e3 * 4e-7 * math.pi * s))), ms=round(1e3 * (time.perf_counter() - t0)))
