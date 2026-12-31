"""Demos of the page /worlds/: links from Mars and the Moon, and the ionosphere of Mars."""
import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np

from propagon import deepspace as ds
from propagon import spaceweather as sw

BANDS = {"X": (8.42e9, 100.0, 46.7), "Ka": (32e9, 35.0, 56.4)}                    # Hz, W and dBi of the Mars Reconnaissance Orbiter


def _sig(x, n=3):
    return 0.0 if not x or not math.isfinite(x) else float(f"{x:.{n}g}")


def planet_link(world="mars", day="2026-01-09", band="X", station="34 m", burst=0.0):
    """The link of one day, what helps it, and the data rate over the two years around it."""
    t0 = time.perf_counter()
    fc, power, gain = BANDS[band]
    if world == "moon":                                                            # a lander with a dish of 0.5 m and 5 W
        power, gain = 5.0, ds.dish_gain(0.5, fc)
    link = ds.Link(world, fc, power, gain, station=station if band == "X" else "34 m", burst_sfu=float(burst))
    at = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    now, v = link.budget(at), ds.view(world, at)
    span, step = (800, 4) if world == "mars" else (56, 0.25)
    days = np.arange(-span / 2, span / 2 + step / 2, step)
    q = ds.Link(world, fc, power, gain, station=link.station).budget([at + timedelta(days=float(d)) for d in days])
    help_ = ds.remedies(link, at) if world == "mars" else []
    nxt = [c for c in ds.conjunctions(at - timedelta(days=40), at + timedelta(days=860)) if c["end"] >= at] if world == "mars" else []
    m = float(now["scintillation"])
    fading = 20 * np.log10(np.abs(sw.conjunction_fading(fc, float(now["sun_angle"]), 60, 10, seed=1, m=m)) + 1e-6) if m > 0 else np.zeros(600)
    return dict(ms=round(1e3 * (time.perf_counter() - t0)), distance_km=float(now["distance"]) / 1e3, light_s=float(now["light_time"]), sun_angle=round(float(now["sun_angle"]), 2),
                behind=bool(v.behind_sun), rate=_sig(now["data_rate"]), noise=round(float(now["noise_k"]), 1), sun_noise=round(float(now["sun_noise_k"]), 1),
                moon_noise=round(float(now["moon_noise_k"]), 1), m=round(m, 2), margin=round(float(now["fade_margin_db"]), 1),
                days=days.tolist(), rates=[_sig(x) for x in q["data_rate"]], angles=np.round(q["sun_angle"], 2).tolist(),
                remedies=[dict(name=r["name"], rate=_sig(r["data_rate"]), note=r["note"], angle=round(r["sun_angle"], 1)) for r in help_],
                conjunctions=[dict(day=str(c["closest"].date()), start=str(c["start"].date()), end=str(c["end"].date()), days=round(c["days"]), angle=round(c["angle"], 2)) for c in nxt],
                fading=np.round(np.maximum(fading, -40), 1).tolist())


def mars_air(zenith=30.0, storm=0.0, fc_mhz=400.0):
    """Layers of the ionosphere of Mars, what they take from a wave, and how far short waves reach."""
    i = sw.mars_ionosphere(float(zenith), storm=float(storm))
    f = np.geomspace(1.0, 3000.0, 90)
    loss = [i.loss_db(x * 1e6) for x in f]
    fc = float(fc_mhz) * 1e6
    use = i.height <= 250e3
    best = None
    for x in np.arange(1.0, 20.0, 0.5):
        r = i.reach(x * 1e6, np.arange(3.0, 90.0, 6.0))
        if r["longest"] and r["loss_db"][0] < 60 and (best is None or r["longest"] > best[1]):
            best = (float(x), r["longest"], float(r["loss_db"][0]))
    one = i.loss_db(fc)
    return dict(height=(i.height[use][::2] / 1e3).tolist(), density=[_sig(x, 4) for x in np.maximum(i.density[use][::2], 1e5)], critical=round(i.critical_frequency / 1e6, 2),
                tec=_sig(i.electrons / 1e16), freq=[_sig(x, 4) for x in f], loss=[None if not math.isfinite(x) else _sig(min(x, 1e3), 4) for x in loss],
                one=None if not math.isfinite(one) else _sig(one), delay_m=_sig(i.delay(fc) * 299792458.0) if fc > 2 * i.critical_frequency else None,
                short=None if best is None else dict(mhz=best[0], km=round(best[1] / 1e3), loss=round(best[2], 1)))
