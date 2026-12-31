"""Demos of the page /worlds/: links from Mars and the Moon, the ionosphere of Mars, and the way down through its air."""
import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np

from propagon import deepspace as ds
from propagon import spaceweather as sw

BANDS = {"X": (8.42e9, 100.0, 46.7), "Ka": (32e9, 35.0, 56.4)}                    # Hz, W and dBi of the Mars Reconnaissance Orbiter
MOON_BANDS = {"X": 8.475e9, "Ka": 26.25e9}                                        # links from the Moon have bands of their own


def _sig(x, n=3):
    return 0.0 if not x or not math.isfinite(x) else float(f"{x:.{n}g}")


def planet_link(world="mars", day="2026-01-09", band="X", station="34 m", burst=0.0, weather=0.0):
    """The link of one day, what helps it, and the data rate over the two years around it."""
    t0 = time.perf_counter()
    fc, power, gain = BANDS[band]
    if world == "moon":                                                            # a lander with a dish of 0.5 m and 5 W
        fc = MOON_BANDS[band]
        power, gain = 5.0, ds.dish_gain(0.5, fc)
    more = dict(station=station if band == "X" else "34 m", weather=float(weather) or None, block_bits=0)      # one deep fade destroys a block of the code
    link = ds.Link(world, fc, power, gain, burst_sfu=float(burst), **more)
    at = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    now, v = link.budget(at), ds.view(world, at)
    span, step = (800, 4) if world == "mars" else (56, 0.25)
    days = np.arange(-span / 2, span / 2 + step / 2, step)
    q = ds.Link(world, fc, power, gain, **more).budget([at + timedelta(days=float(d)) for d in days])
    help_ = ds.remedies(link, at) if world == "mars" else []
    for r in help_:
        if r["name"] == "coding over 10 seconds":
            r["note"] = "the usual codes do not do this, and the receiver must still follow the phase"
    nxt = [c for c in ds.conjunctions(at - timedelta(days=40), at + timedelta(days=860)) if c["end"] >= at] if world == "mars" else []
    m = float(now["scintillation"])
    fading = 20 * np.log10(np.abs(sw.conjunction_fading(fc, float(now["sun_angle"]), 60, 10, seed=1, m=m)) + 1e-6) if m > 0 else np.zeros(600)
    return dict(ms=round(1e3 * (time.perf_counter() - t0)), distance_km=float(now["distance"]) / 1e3, light_s=float(now["light_time"]), sun_angle=round(float(now["sun_angle"]), 2),
                behind=bool(v.behind_sun), rate=_sig(now["data_rate"]), proven=bool(now["proven"]), noise=round(float(now["noise_k"]), 1), sun_noise=round(float(now["sun_noise_k"]), 1),
                moon_noise=round(float(now["body_noise_k"]), 1), air=round(float(now["air_db"]), 2), m=round(m, 2), margin=round(float(now["fade_margin_db"]), 1),
                days=days.tolist(), rates=[_sig(x) for x in q["data_rate"]], angles=np.round(q["sun_angle"], 2).tolist(),
                remedies=[dict(name=r["name"], rate=_sig(r["data_rate"]), note=r["note"], angle=round(r["sun_angle"], 1)) for r in help_],
                conjunctions=[dict(day=str(c["closest"].date()), start=str(c["start"].date()), end=str(c["end"].date()), days=round(c["days"]), angle=round(c["angle"], 2)) for c in nxt],
                fading=np.round(np.maximum(fading, -40), 1).tolist())


def rover_day(place="gale", relays="one"):
    """What a rover with 8.5 W sends in one day on Mars: through relays, and straight to the Earth."""
    t0, p, days, step = time.perf_counter(), ds.places("mars")[place], 10, 20.0
    kinds = {"one": (ds.mars_orbiters("Mars Reconnaissance Orbiter"), 0.0), "two": (ds.mars_orbiters(), 0.0),
             "still": (ds.mars_orbiters("stationary", longitudes=(p["lon"],)), 25.0)}

    def day(kind):
        c, gain = kinds[kind]
        return ds.RelayLink(power_w=8.5, tx_gain_dbi=3.0, rx_gain_dbi=gain, losses_db=0.5, radio=ds.ELECTRA).per_day(c, p["lat"], p["lon"], skyline=p["skyline"], days=days, step=step)
    runs = {k: day(k) for k in kinds}
    q = runs[relays]
    n = int(round(88775.244 / step))
    on = np.flatnonzero(np.diff(np.r_[False, q["rate"] <= 0, False].astype(int)))
    gap = float((on[1::2] - on[::2]).max() * step / 3600) if len(on) else 0.0
    # straight to the Earth: 15 W and an antenna of 25.5 dBi, as Curiosity has, in the best two hours of the day
    direct = {}
    for name, start in (("near", "2027-02-19"), ("far", "2026-05-01")):
        times = [datetime.fromisoformat(start).replace(tzinfo=timezone.utc) + timedelta(seconds=900.0 * i) for i in range(99)]
        s = ds.sky("mars", p["lat"], p["lon"], times, skyline=p["skyline"])
        b = ds.Link("mars", 8.42e9, 15.0, 25.5, losses_db=4.0, site="any").budget(times)
        direct[name] = float(np.sort(np.asarray(b["data_rate"]) * np.asarray(s["visible"]))[-8:].sum() * 900.0)
    ways = [dict(name="Straight to the Earth, Mars far away", bits=direct["far"], note="With 15 W and a small dish into a 34 m station, for two hours. Sending longer costs a rover too much power."),
            dict(name="Straight to the Earth, Mars close", bits=direct["near"], note=""),
            dict(name="One orbiter", bits=runs["one"]["volume"], note=""), dict(name="Both orbiters", bits=runs["two"]["volume"], note=""),
            dict(name="One that stands still", bits=runs["still"]["volume"], note="Not built yet.")]
    r = q["rate"][:n:3]
    return dict(ms=round(1e3 * (time.perf_counter() - t0)), volume=_sig(q["volume"]), passes=round(q["passes"], 1), minutes=round(q["minutes"], 1), gap_h=round(gap, 1),
                best=_sig(q["best_pass"]), hours=np.round(np.arange(len(r)) * 3 * step / 3600, 3).tolist(), rate=r.tolist(), ways=[dict(w, bits=_sig(w["bits"])) for w in ways])


# What JPL measured on the way down (IPN Progress Reports 42-150, 42-179, 42-197 and 42-233): seconds after the entry at which the signal was weak and lost.
SEEN = {("Pathfinder", "X"): dict(weak=[49, 80], lost=[49, 80], says="Lost."), ("Opportunity", "X"): dict(says="Nothing was lost."),
        ("Phoenix", "relay"): dict(weak=[60, 110], says="10 to 22 dB weaker, never lost."), ("Curiosity", "X"): dict(says="Nothing was lost."),
        ("Curiosity", "relay"): dict(weak=[30, 95], lost=[40, 80], says="Weaker, and lost from 40 to 80 s."),
        ("Perseverance", "relay"): dict(weak=[48, 110], lost=[60, 90], says="Weaker, and lost from about 60 to 90 s."),
        ("Schiaparelli", "relay"): dict(length=57, says="Lost. We only know how long."), ("InSight", "relay"): dict(length=52, says="Weaker, then lost. We only know how long.")}


def way_down(lander="Perseverance", band="relay", air=1.0):
    """A lander in the air of Mars: below which frequency the hot gas around it stops a wave, second by second, and when it stops this radio."""
    t0, fc = time.perf_counter(), {"relay": 401.6e6, "X": 8.43e9, "Ka": 32e9}[band]
    w = ds.landing(lander, air=float(air))
    end = 30 * math.ceil((w.silence(401.6e6)["side"][1] + 15) / 30)
    k = np.flatnonzero(w.time <= end)[::10]
    ways = {}
    for d, span in w.silence(fc).items():
        ways[d] = dict(span=None if span is None else [round(x) for x in span], height=None if span is None else [round(float(x) / 1e3) for x in np.interp(span, w.time, w.height)],
                       limit=[_sig(x, 4) for x in np.sqrt(80.6 * w.electrons(d)[k]) / 1e9])
    return dict(ms=round(1e3 * (time.perf_counter() - t0)), ghz=fc / 1e9, end=end, time=np.round(w.time[k]).tolist(), worst=_sig(w.critical_frequency() / 1e9, 2),
                kmh=round(3.6 * float(w.speed[0]), -2), braking=round(float(w.braking.max()), 1), measured=SEEN.get((lander, band)), **ways)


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
