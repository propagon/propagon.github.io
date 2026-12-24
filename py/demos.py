"""Functions behind the in-browser demos on propagon.github.io.

Each returns plain Python lists/dicts so the page can plot them. They run the
real Propagon package (loaded into Pyodide) - nothing is precomputed.
"""
import os
import warnings

import numpy as np

import propagon as pg
from propagon.calibration import reference, run_calibration


def _f(x, nd=3):
    return [round(float(v), nd) for v in np.asarray(x).ravel()]


def pathloss(scenario="UMa", fc_ghz=3.5, h_ut=1.5):
    sc = pg.get_scenario(scenario)
    h_bs = sc.h_bs_default
    dmax = 150.0 if sc.indoor else (5000.0 if sc.name in ("RMa", "SMa") else 1000.0)
    d = np.geomspace(1.0 if sc.indoor else 10.0, dmax, 160)
    d3 = np.hypot(d, h_bs - h_ut)
    los, _ = sc.pathloss(d, d3, h_bs, h_ut, fc_ghz, True)
    nlos, _ = sc.pathloss(d, d3, h_bs, h_ut, fc_ghz, False)
    fs = 20 * np.log10(4 * np.pi * d3 * fc_ghz * 1e9 / pg.SPEED_OF_LIGHT)
    return dict(d=_f(d, 2), los=_f(los, 2), nlos=_f(nlos, 2), fspl=_f(fs, 2),
                p_los=_f(sc.los_probability(d, h_ut), 4), h_bs=h_bs)


def drive(scenario="UMa", fc_ghz=3.5, speed=10.0, distance=2.0, start=150.0, seed=1,
          n_sc=64, bandwidth=20e6):
    sc = pg.get_scenario(scenario)
    sim = pg.Simulation(sc, fc=fc_ghz * 1e9, seed=int(seed))
    lam = pg.wavelength(fc_ghz * 1e9)
    spacing = max(lam / 8, distance / 800)
    bs = pg.Transmitter([0, 0, sc.h_bs_default], pg.AntennaArray(1, 1, "V", "3gpp"))
    tr = pg.Track.linear([start, -distance / 2, 1.5 if not sc.indoor else 1.0], heading=90,
                         distance=distance, speed=speed, spacing=spacing, face_heading=False)
    ch = sim.run(bs, pg.Receiver(tr, pg.AntennaArray(1, 1, "V", "omni")))
    H = ch.frequency_response(bandwidth, n_sc)[:, :, 0, 0]          # (T, F)
    s = np.linspace(0, distance, ch.n_snapshots)
    nb = 10 * np.log10(np.abs(H[:, n_sc // 2]) ** 2 + 1e-30)
    wb = 10 * np.log10(np.mean(np.abs(H) ** 2, axis=1) + 1e-30)
    step = max(1, ch.n_snapshots // 400)
    hm = 10 * np.log10(np.abs(H[::step]) ** 2 + 1e-30)
    p = ch.path_powers(0)
    tau = (ch.delays[0] - ch.delays[0].min()) * 1e9
    order = np.argsort(tau)
    # Doppler spectrum of the centre subcarrier
    x = H[:, n_sc // 2] * np.hanning(len(H))
    dt = spacing / speed
    spec = np.fft.fftshift(np.abs(np.fft.fft(x, 1024)) ** 2)
    fd = np.fft.fftshift(np.fft.fftfreq(1024, dt))
    keep = np.abs(fd) <= 1.5 * speed / lam
    return dict(s=_f(s, 3), narrowband=_f(nb, 2), wideband=_f(wb, 2),
                heatmap=[_f(r, 1) for r in hm], hm_s=_f(s[::step], 3),
                f_mhz=_f((np.arange(n_sc) - n_sc / 2) * bandwidth / n_sc / 1e6, 3),
                pdp_tau=_f(tau[order], 1), pdp_db=_f(10 * np.log10(p[order] / p.max()), 2),
                doppler_hz=_f(fd[keep], 1),
                doppler_db=_f(10 * np.log10(spec[keep] / spec.max() + 1e-12), 2),
                fd_max=round(speed / lam, 1), state=ch.state, los=bool(ch.los),
                ds_ns=round(ch.rms_delay_spread() * 1e9, 1), loss_db=round(float(ch.loss_db[0]), 1),
                n_paths=int(ch.n_paths), n_snap=int(ch.n_snapshots))


def antenna(rows=8, cols=1, tilt=102.0, element="3gpp", spacing=0.5):
    a = pg.AntennaArray(int(rows), int(cols), "V", element, v_spacing=spacing, h_spacing=spacing,
                        fc=3.5e9, electrical_tilt=None if tilt is None else float(tilt))
    th = np.linspace(0, 180, 361)
    ph = np.linspace(-180, 180, 361)
    if cols > 1:  # steer columns broadside by summing all ports
        def gain(t, p):
            d = pg.geometry.unit_vector(np.deg2rad(t), np.deg2rad(p))
            ft, fp = a.field_gcs(d, (0, 0, 0))
            pos = a.positions_gcs((0, 0, 0))
            k = 2 * np.pi / pg.wavelength(3.5e9)
            phs = np.exp(1j * k * np.einsum("...k,ek->...e", d, pos))
            W = a.port_weights()
            W = (np.eye(a.n_elements) if W is None else W).sum(axis=1) / np.sqrt(a.n_ports)
            gt, gp = (ft * phs) @ W, (fp * phs) @ W
            return 10 * np.log10(np.abs(gt) ** 2 + np.abs(gp) ** 2 + 1e-30)
    else:
        def gain(t, p):
            return pg.array_gain_db(a, t, p)
    t_peak = 90.0 if tilt is None else float(tilt)
    el = gain(th, 0.0)
    az = gain(t_peak, ph)
    return dict(theta=_f(th, 1), elevation=_f(np.maximum(el, -40), 2), phi=_f(ph, 1),
                azimuth=_f(np.maximum(az, -40), 2), peak=round(float(max(el.max(), az.max())), 2))


def calibration(scenario="UMa", fc_ghz=6, n_ue=300, seed=1, release=18):
    """``release=18``: original 38.901 campaign; ``release=19``: R1-2506406 (7 GHz, SMa)."""
    release = int(release)
    r = run_calibration(scenario, fc_ghz * 1e9, n_ue=int(n_ue), seed=int(seed), release=release)
    out = dict(percentiles=list(range(5, 100, 5)))
    for m in ("coupling_loss", "geometry", "ds", "asa"):
        ref = reference(scenario, fc_ghz, m, release=release)
        out[m] = dict(propagon=_f(r.percentiles(m), 2), ref=None if ref is None else _f(ref, 2))
    out["los_fraction"] = round(r.los_fraction, 3)
    return out


def factory(variant="SL", fc_ghz=28.0, seed=1, step=2.0):
    """InF coverage map: 18 ceiling/low BSs on a 20 m grid in a 120 x 60 m hall."""
    from propagon.random_fields import GaussianField

    sc = pg.get_scenario(f"InF-{variant}")
    rng = np.random.default_rng(int(seed))
    h_bs, h_ut = sc.h_bs_default, 1.5
    bs = np.array([(x, y) for y in (-20.0, 0.0, 20.0) for x in np.arange(-50, 51, 20.0)])
    xs = np.arange(-60 + step / 2, 60, step)
    ys = np.arange(-30 + step / 2, 30, step)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    d2d = np.linalg.norm(pts[:, None] - bs[None], axis=-1)
    d3d = np.maximum(np.hypot(d2d, h_bs - h_ut), 1.0)
    p_los = sc.los_probability(d2d, h_ut, h_bs=h_bs)
    u = np.stack([0.5 * (1 + np.vectorize(__import__("math").erf)(
        GaussianField(sc.los_corr_dist, rng)(pts) / np.sqrt(2))) for _ in bs], 1)
    los = u < p_los
    sf_std_l, sf_std_n = 4.3, sc._nlos[sc.variant][3]
    sf = np.stack([GaussianField(10.0, rng)(pts) for _ in bs], 1)
    pl, _ = sc.pathloss(d2d, d3d, h_bs, h_ut, fc_ghz, los)
    rx = -pl + np.where(los, sf_std_l, sf_std_n) * sf          # dB, 0 dBi antennas
    lin = 10 ** (rx / 10)
    best = lin.max(1)
    geom = 10 * np.log10(best / (lin.sum(1) - best))
    serving_los = los[np.arange(len(pts)), lin.argmax(1)]
    shp = X.shape
    return dict(x=_f(xs, 1), y=_f(ys, 1), bs_x=_f(bs[:, 0], 1), bs_y=_f(bs[:, 1], 1),
                power=[_f(r, 1) for r in (10 * np.log10(best)).reshape(shp)],
                geometry=[_f(r, 1) for r in geom.reshape(shp)],
                los_map=[_f(r, 0) for r in serving_los.reshape(shp).astype(float)],
                geom_cdf=_f(np.percentile(geom, np.arange(5, 100, 5)), 2),
                los_fraction=round(float(serving_los.mean()), 3),
                median_power=round(float(np.median(10 * np.log10(best))), 1),
                h_bs=h_bs, r=sc.r, d_clutter=sc.d_clutter, h_c=sc.h_c)


def long_drive(scenario="UMi", offset=30.0, distance=300.0, seed=1, segment_length=20.0,
               carriers="3.5, 28"):
    """A drive past the BS: segments with LOS/NLOS changes, at several carriers."""
    sc = pg.get_scenario(scenario)
    fcs = [float(f) * 1e9 for f in str(carriers).replace(";", ",").split(",") if f.strip()][:3]
    sim = pg.Simulation(sc, fc=fcs[0], seed=int(seed))
    spacing = max(0.25, distance / 1200)
    bs = pg.Transmitter([0, 0, sc.h_bs_default], pg.AntennaArray(1, 1, "V", "omni"))
    tr = pg.Track.linear([offset, -distance / 2, 1.5], heading=90, distance=distance,
                         speed=10.0, spacing=spacing)
    ue = pg.Receiver(tr, pg.AntennaArray(1, 1, "V", "omni"))
    chs = sim.run_multifrequency(bs, ue, fcs, segment_length=float(segment_length))
    s = np.linspace(-distance / 2, distance / 2, tr.n_snapshots)
    step = max(1, tr.n_snapshots // 300)
    power, ds = [], []
    for ch in chs:
        p = np.sum(np.abs(ch.coeff[:, 0, 0, :]) ** 2, axis=-1)
        power.append(_f(10 * np.log10(p[::step] + 1e-30), 2))
        d = ch.delays[::step] - ch.delays[::step].min(1, keepdims=True)
        pp = np.abs(ch.coeff[::step, 0, 0, :]) ** 2
        pp = pp / pp.sum(1, keepdims=True)
        m = (pp * d).sum(1)
        ds.append(_f(np.sqrt(np.maximum((pp * d ** 2).sum(1) - m ** 2, 0)) * 1e9, 1))
    ch = chs[0]
    los_w = np.zeros(tr.n_snapshots)
    for sg in ch.segments:
        if sg["state"] == "LOS":
            los_w[sg["start"]:sg["stop"]] += sg["weight"]
    states = [dict(start=round(float(s[sg["start"]]), 1), stop=round(float(s[sg["stop"] - 1]), 1),
                   state=sg["state"]) for sg in ch.segments]
    return dict(s=_f(s[::step], 2), fc_ghz=[round(f / 1e9, 2) for f in fcs], power=power,
                ds_ns=ds, los_weight=_f(los_w[::step], 3), segments=states,
                n_segments=len(ch.segments), los_segments=sum(x["state"] == "LOS" for x in states),
                n_snap=int(tr.n_snapshots))


def v2v(fc_ghz=5.9, v_tx=20.0, v_rx=20.0, gap=100.0, seed=1, scenario="UMi"):
    """Two vehicles approaching on parallel lanes; Doppler with both ends moving."""
    sc = pg.get_scenario(scenario)
    fc = fc_ghz * 1e9
    lam = pg.wavelength(fc)
    n, dt = 1024, 2.5e-4
    T = (n - 1) * dt
    tx_tr = pg.Track.linear([0, 0, 1.5], heading=0, distance=max(v_tx * T, 1e-6), speed=max(v_tx, 1e-6),
                            n_snapshots=n)
    rx_tr = pg.Track.linear([gap, 4, 1.5], heading=180, distance=max(v_rx * T, 1e-6),
                            speed=max(v_rx, 1e-6), n_snapshots=n)
    arr = pg.AntennaArray(1, 1, "V", "omni")
    sim = pg.Simulation(sc, fc=fc, seed=int(seed))
    both = sim.run(pg.Transmitter(array=arr, track=tx_tr), pg.Receiver(rx_tr, arr),
                   segment_length=None)
    fixed = pg.Track.linear([0, 0, 1.5], heading=0, distance=1e-6, speed=1.0, n_snapshots=n)
    one = sim.run(pg.Transmitter(array=arr, track=fixed), pg.Receiver(rx_tr, arr),
                  segment_length=None)
    fd = np.fft.fftshift(np.fft.fftfreq(n, dt))
    fmax = (v_tx + v_rx) / lam
    keep = np.abs(fd) <= 1.3 * max(fmax, 1.0)

    def spec(ch):
        h = ch.coeff[:, 0, 0, :].sum(-1) * np.hanning(n)
        p = np.fft.fftshift(np.abs(np.fft.fft(h)) ** 2)
        return p

    pb, po = spec(both), spec(one)
    ref = max(pb.max(), po.max())
    t = np.arange(n) * dt
    step = 4
    pw = lambda ch: _f(10 * np.log10(np.abs(ch.coeff[::step, 0, 0, :].sum(-1)) ** 2 + 1e-30), 2)
    return dict(fd=_f(fd[keep], 1), both_db=_f(10 * np.log10(pb[keep] / ref + 1e-12), 2),
                one_db=_f(10 * np.log10(po[keep] / ref + 1e-12), 2),
                t_ms=_f(t[::step] * 1e3, 2), both_pw=pw(both), one_pw=pw(one),
                fd_max=round(fmax, 1), fd_rx=round(v_rx / lam, 1), state=both.state,
                n_paths=int(both.n_paths), loss_db=round(float(both.loss_db[0]), 1))


def subthz(humidity=7.5, temperature_c=15.0, carriers="28, 140, 300", scenario="InH",
           max_distance=100.0):
    """Absorption spectrum 1-400 GHz and LOS link budget with and without absorption."""
    import warnings
    T = 273.15 + float(temperature_c)
    atm = dict(pressure_hpa=1013.25, temperature_k=T, humidity_gm3=float(humidity))
    f = np.unique(np.concatenate([np.geomspace(1, 400, 700), [22.235, 60, 118.75, 183.31, 325.15]]))
    o, w = pg.specific_attenuation(f, split=True, **atm)
    sc = pg.get_scenario(scenario)
    fcs = [float(x) for x in str(carriers).replace(";", ",").split(",") if x.strip()][:3]
    d = np.geomspace(2, float(max_distance), 120)
    h_bs, h_ut = sc.h_bs_default, 1.0 if sc.indoor else 1.5
    d3 = np.hypot(d, h_bs - h_ut)
    budget = []
    for fc in fcs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pl, _ = sc.pathloss(d, d3, h_bs, h_ut, fc, True)
        gas = pg.gaseous_loss_db(fc, d3, **atm)
        budget.append(dict(fc=fc, no_abs=_f(-pl, 2), with_abs=_f(-pl - gas, 2),
                           gamma=round(float(pg.specific_attenuation(fc, **atm)), 3)))
    return dict(f=_f(f, 3), oxygen=_f(np.maximum(o, 1e-4), 5), water=_f(np.maximum(w, 1e-4), 5),
                total=_f(np.maximum(o + w, 1e-4), 5), d=_f(d, 2), budget=budget,
                peak60=round(float(pg.specific_attenuation(60.0, **atm)), 2),
                peak183=round(float(pg.specific_attenuation(183.31, **atm)), 2))


def ris(n=32, fc_ghz=28.0, profile="focus", bits=0, target_x=40.0, target_y=-30.0, blocked=True):
    """Coverage of a wall-mounted RIS that serves a user behind a building corner.

    The BS sits at (0, 0, 10) m, the RIS (n x n cells, half-wavelength) on a
    wall at (40, 30, 6) m facing -y. The map shows the power arriving through
    the RIS (0 dBm TX, isotropic antennas); with ``blocked`` the direct path
    is removed so the map is what a shadowed area would see.
    """
    fc = fc_ghz * 1e9
    lam = pg.wavelength(fc)
    bs = np.array([0.0, 0.0, 10.0])
    srf = pg.RIS([40.0, 30.0, 6.0], rows=int(n), cols=int(n), fc=fc, orientation=(-90, 0, 0))
    tgt = np.array([float(target_x), float(target_y), 1.5])
    b = None if int(bits) <= 0 else int(bits)
    if profile == "mirror":
        srf.specular()
    elif profile == "steer":
        u_i = (bs - srf.position) / np.linalg.norm(bs - srf.position)
        u_r = (tgt - srf.position) / np.linalg.norm(tgt - srf.position)
        srf.steer(u_i, u_r, bits=b)
    else:
        srf.focus(bs, tgt, bits=b)
    xs = np.arange(-10, 90.1, 1.25)
    ys = np.arange(-60, 25.1, 1.25)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, 1.5)], 1)
    out = np.empty(len(pts))
    for i in range(0, len(pts), 800):
        g, _ = srf.cascade(np.repeat(bs[None], len(pts[i:i + 800]), 0), pts[i:i + 800], fc)
        out[i:i + 800] = np.abs(g.sum(1)) ** 2
    p_ris = 10 * np.log10(out + 1e-30)
    d = np.linalg.norm(pts - bs, axis=1)
    p_dir = 20 * np.log10(lam / (4 * np.pi * d))
    total = p_ris if blocked else 10 * np.log10(10 ** (p_ris / 10) + 10 ** (p_dir / 10))
    # cut along x through the target
    cx = np.linspace(-10, 90, 201)
    cpts = np.stack([cx, np.full_like(cx, tgt[1]), np.full_like(cx, 1.5)], 1)
    cuts = {}
    for name, fn in (("Focused", lambda s: s.focus(bs, tgt)),
                     ("Focused, 1-bit", lambda s: s.focus(bs, tgt, bits=1)),
                     ("Mirror", lambda s: s.specular())):
        s2 = pg.RIS(srf.position, rows=int(n), cols=int(n), fc=fc, orientation=(-90, 0, 0))
        fn(s2)
        g, _ = s2.cascade(np.repeat(bs[None], len(cpts), 0), cpts, fc)
        cuts[name] = _f(10 * np.log10(np.abs(g.sum(1)) ** 2 + 1e-30), 2)
    g_t, _ = srf.cascade(bs[None], tgt[None], fc)
    w, h = srf.size
    d1, d2 = np.linalg.norm(srf.position - bs), np.linalg.norm(tgt - srf.position)
    return dict(x=_f(xs, 2), y=_f(ys, 2), power=[_f(r, 1) for r in total.reshape(X.shape)],
                cut_x=_f(cx, 2), cuts=cuts,
                target_power=round(float(10 * np.log10(np.abs(g_t.sum()) ** 2)), 1),
                size_cm=f"{100 * w:.1f} x {100 * h:.1f}", cells=int(n) ** 2,
                fraunhofer=round(float(2 * (w ** 2 + h ** 2) / lam), 1),
                d_bs=round(float(d1), 1), d_ue=round(float(d2), 1),
                marks=dict(x=[0.0, 40.0, tgt[0]], y=[0.0, 30.0, tgt[1]]))


def xlmimo(n=256, fc_ghz=28.0, focus_m=10.0, angle_deg=20.0, fraction=0.5, corr_m=0.4, seed=3):
    """Near-field beam focusing and cluster visibility on a large linear array."""
    fc = fc_ghz * 1e9
    lam = pg.wavelength(fc)
    arr = pg.AntennaArray(1, int(n), "V", "omni", fc=fc)
    el = arr.positions_gcs((0, 0, 0))                    # along y, boresight +x
    a = np.deg2rad(angle_deg)
    u = np.array([np.cos(a), np.sin(a), 0.0])
    k = 2 * np.pi / lam
    focus = focus_m * u
    w_near = np.exp(1j * k * np.linalg.norm(focus - el, axis=1))       # conj of focal phases
    w_far = np.exp(-1j * k * (el @ u))
    r = np.geomspace(1.0, 4 * pg.rayleigh_distance(arr), 300)
    pts = r[:, None] * u[None]
    d = np.linalg.norm(pts[:, None] - el[None], axis=-1)                # (R, N)
    h = np.exp(-1j * k * d) / d
    norm = lambda g: 20 * np.log10(np.abs(g) / (np.sum(1 / d, 1)) + 1e-12)
    g_near = norm(h @ w_near)
    g_far = norm(h @ w_far)
    # visibility: per-element power with and without SNS (spherical waves on)
    bs = pg.Transmitter([0, 0, 10], arr)
    ue = pg.Receiver(pg.Track.static([40 * np.cos(a), 40 * np.sin(a), 1.5]),
                     pg.AntennaArray(1, 1, "V", "omni"))
    out = {}
    for name, vis in (("All visible", None),
                      ("Visibility regions", pg.Visibility(float(fraction), float(corr_m)))):
        sim = pg.Simulation("UMi", fc=fc, seed=int(seed), spherical_waves=True, visibility=vis)
        ch = sim.run(bs, ue)
        p = np.sum(np.abs(ch.coeff[0, 0]) ** 2, axis=-1)
        out[name] = _f(10 * np.log10(p), 2)
        state = ch.state
    y = el[:, 1]
    return dict(r=_f(r, 2), near=_f(g_near, 2), far=_f(g_far, 2), elem_y=_f(y, 3), elem=out,
                rayleigh=round(pg.rayleigh_distance(arr), 1), aperture=round(float(np.ptp(y)), 3),
                depth=_beam_depth(r, g_near), state=state)


def _beam_depth(r, g):
    g = np.asarray(g)
    ok = r[g >= g.max() - 3]
    return [round(float(ok.min()), 1), round(float(ok.max()), 1)]


def fr3(scenario="UMa", fc_ghz=12.0, vegetation="sparse", h_ut=1.5, seed=1, n_links=150):
    """TR 38.901 Rel-19 in 7-24 GHz: Rel-18 vs Rel-19 spreads, SMa LOS probability,
    and simulated delay spreads at one carrier."""
    import warnings
    f = np.linspace(7.0, 24.0, 35)
    states = ("LOS", "NLOS")
    curves = {}
    for rel in ((18, 19) if scenario in ("UMa", "UMi") else (19,)):
        sc = pg.get_scenario(scenario, rel if scenario in ("UMa", "UMi") else None)
        for st in states:
            ds = [1e9 * 10 ** sc.params(st, x, 300.0, 1.5, sc.h_bs_default).mu["DS"] for x in f]
            asa = [10 ** sc.params(st, x, 300.0, 1.5, sc.h_bs_default).mu["ASA"] for x in f]
            curves[f"{st} Rel-{rel}"] = dict(ds=_f(ds, 2), asa=_f(asa, 2))
    d = np.geomspace(10.0, 5000.0, 120)
    plos = {v: _f(pg.scenarios.SMa(v).los_probability(d, float(h_ut), 35.0), 4)
            for v in ("none", "sparse", "dense")}
    # simulated links at fc with the Rel-19 options switched on
    sc = pg.scenarios.SMa(vegetation) if scenario == "SMa" else pg.get_scenario(scenario)
    rng = np.random.default_rng(int(seed))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = pg.Simulation(sc, fc=float(fc_ghz) * 1e9, seed=int(seed), atmosphere=None,
                            n_clusters="random" if scenario != "SMa" else None,
                            polarization_variability=True)
    tx = pg.Transmitter([0, 0, sc.h_bs_default])
    dss, losses, states_out = [], [], []
    for k in range(int(n_links)):
        r_, a = rng.uniform(50, 1000 if scenario != "UMi" else 400), rng.uniform(0, 2 * np.pi)
        ch = sim.run(tx, pg.Receiver(position=(r_ * np.cos(a), r_ * np.sin(a), float(h_ut)),
                                     name=f"u{k}"))
        dss.append(ch.rms_delay_spread() * 1e9)
        losses.append(float(ch.loss_db[0]))
        states_out.append(ch.state)
    o2i = {m: round(float(np.mean(pg.scenarios.o2i_loss(fc_ghz, False, np.zeros(2000),
                                                          np.random.default_rng(0), model=m))), 1)
           for m in ("low", "high", "low-A")}
    return dict(f=_f(f, 2), curves=curves, d=_f(d, 1), plos=plos,
                ds_cdf=_f(np.sort(dss), 2), cdf=_f(np.arange(1, len(dss) + 1) / len(dss), 4),
                median_ds=round(float(np.median(dss)), 1), los_share=round(states_out.count("LOS") / len(states_out), 2),
                o2i=o2i, version=pg.__version__)


def ntn(environment="urban", band="S", altitude_km=600.0, max_elevation=90.0, seed=3,
        step_s=2.0):
    """TR 38.811: a LEO pass over a user (channel gain, state, Doppler, delay) plus the
    elevation-dependent path-loss budget and LOS probability."""
    from propagon import ntn as N
    fc = 2e9 if band == "S" else 20e9
    h = float(altitude_km) * 1e3
    ue = (0.0, 0.0, 1.5)
    # pass window: elevation >= 10 deg
    tt = np.arange(-1500.0, 1500.0, 1.0)
    el_all = N.elevation_of(N.satellite_pass(h, tt, float(max_elevation), ue_position=ue).positions, ue)
    vis = tt[el_all >= 10.0]
    if vis.size == 0:
        raise ValueError("the satellite never rises above 10 deg")
    t = np.arange(vis[0], vis[-1] + 1e-9, float(step_s))
    trk = N.satellite_pass(h, t, float(max_elevation), ue_position=ue)
    sat = pg.Transmitter(track=trk, array=N.satellite_antenna(10.0))
    rx = pg.Receiver(pg.Track(np.tile(ue, (t.size, 1)), t), pg.AntennaArray.omni())
    sc = N.NTN(environment, band=band)
    sim = pg.Simulation(sc, fc=fc, seed=int(seed))
    ch = sim.run(sat, rx)
    gain = 10 * np.log10((np.abs(ch.coeff) ** 2).sum(axis=(1, 2, 3)) + 1e-30)
    el = N.elevation_of(trk.positions, ue)
    r = np.linalg.norm(trk.positions - np.asarray(ue), axis=1)
    dop = -np.gradient(r, t) / pg.SPEED_OF_LIGHT * fc
    state = np.zeros(t.size)
    for s in ch.segments:
        state[s["start"]:s["stop"]] = 1.0 if s["state"] == "LOS" else 0.0
    # budget vs elevation (table steps)
    e = np.arange(10.0, 90.01, 1.0)
    d = N.slant_range(e, h)
    fs = N.free_space_loss_db(d, fc / 1e9)
    gas = pg.absorption.slant_path_loss_db(fc / 1e9, e)
    sci = N.scintillation_loss_db(fc / 1e9, e)
    t811 = N.tables()
    key = "suburban_rural" if sc.environment in ("suburban", "rural") else sc.environment
    cl = np.asarray(t811["sf_cl"][key][band]["cl_nlos"])[N.elevation_index(e)]
    plos = {k: _f(np.asarray(v)[N.elevation_index(e)], 3) for k, v in t811["los_probability"].items()}
    gmax = 10 * np.log10((2 * np.pi * 10) ** 2)
    return dict(t=_f(t, 1), el=_f(el, 2), gain=_f(gain, 2), los=_f(state, 0),
                doppler=_f(dop / 1e3, 3), delay=_f(r / pg.SPEED_OF_LIGHT * 1e3, 4),
                e=_f(e, 0), fspl=_f(fs, 2), los_pl=_f(fs + gas + sci, 2),
                nlos_pl=_f(fs + gas + sci + cl, 2), plos=plos,
                max_doppler=round(float(np.abs(dop).max() / 1e3), 1),
                doppler_rate=round(float(np.abs(np.gradient(dop, t)).max()), 1),
                duration=round(float(t[-1] - t[0]) / 60, 1),
                faraday=round(N.faraday_rotation_deg(fc / 1e9), 2),
                gas_zenith=round(float(pg.absorption.zenith_attenuation_db(fc / 1e9)), 3),
                peak_gain=round(float(gmax), 1), segments=len(ch.segments),
                speed=round(N.orbital_speed(h) / 1e3, 2), version=pg.__version__)


def isac(scenario="UMi", target="human", mode="TRP-mono", speed=1.5, wall=False, seed=1):
    """TR 38.901 Clause 7.9: range-Doppler map of a sensing target and the background,
    the delay profile of both channels, the target's monostatic RCS pattern and the
    large-scale calibration against the 3GPP ISAC campaign."""
    from propagon import isac as I
    from propagon.isac_calibration import reference, run_isac_calibration, sheet_name
    fc = {"UMi": 30e9, "UMa": 6e9, "InH": 30e9}[scenario]
    name = {"InH": "InH-Office-Open"}.get(scenario, scenario)
    h_trp = {"UMi": 10.0, "UMa": 25.0, "InH": 3.0}[scenario]
    far = 40.0 if scenario == "InH" else 80.0
    walls = [I.Wall((-200, far * 0.75), (200, far * 0.75), z=(0, 20))] if wall else []
    sim = I.ISACSimulation(name, fc, seed=int(seed), walls=walls,
                           room=120.0 if scenario == "InH" else None)
    trp = I.SensingNode([0, 0, h_trp], "trp")
    ue = I.SensingNode([far * 0.8, -far * 0.3, 1.5], "ue")
    pos = np.array([far * 0.45, far * 0.15, 0.0])
    heading = np.deg2rad(200.0)
    vel = float(speed) * np.array([np.cos(heading), np.sin(heading), 0.0])
    tg = I.SensingTarget(pos, target, velocity=vel, orientation=(np.rad2deg(heading), 0, 0))
    stx, srx = {"TRP-mono": (trp, None), "UE-mono": (ue, None), "TRP-UE": (trp, ue)}[mode]
    lam = pg.SPEED_OF_LIGHT / fc
    dt = lam / 4 / max(2 * float(speed) + 1e-3, 1.0)          # unambiguous Doppler
    T = 64
    times = np.arange(T) * dt
    ch = sim.run(stx, srx, [tg], times=times)
    bw, nsc = (400e6, 256) if fc > 10e9 else (100e6, 128)
    rng, dop, rd = ch.range_doppler(bw, nsc)
    rng = rng / 2 if srx is None else rng                        # monostatic: one-way range
    keep = rng <= (rng[-1] if srx is not None else rng[-1])
    rd = rd[:, keep]
    top = rd.max()
    hm = [_f(np.maximum(r - top, -60.0), 1) for r in rd.T]       # rows: range, cols: Doppler
    # delay profile per component (bistatic range bins)
    p = ch.path_powers()
    rr = ch.delays * pg.SPEED_OF_LIGHT / (2 if srx is None else 1)
    r_t = rr[ch.component == 0]
    edges = np.arange(0, max(2.5 * float(r_t.min()), 60.0), 0.5)
    prof, hist = {}, {}
    for c, nm in ((0, "target"), (-1, "background")):
        hist[nm], _ = np.histogram(rr[ch.component == c], edges, weights=p[ch.component == c])
    floor = 10 * np.log10(max(h_.max() for h_ in hist.values())) - 70
    for nm, h_ in hist.items():
        prof[nm] = _f(np.maximum(10 * np.log10(h_ + 1e-30), floor), 2)
    # monostatic RCS pattern vs aspect angle
    az = np.arange(0.0, 360.1, 2.0)
    dirs = np.stack([np.cos(np.deg2rad(az)), np.sin(np.deg2rad(az)), np.zeros_like(az)], -1)
    dirs = dirs * np.cos(np.deg2rad(10.0)) + np.array([0, 0, np.sin(np.deg2rad(10.0))])
    pts = tg.scattering_points()[1]
    rcs = np.zeros(az.size)
    for s in pts:
        rcs += 10 ** (I.rcs_db(target, dirs, dirs, s) / 10)
    # where the target is
    sp = tg.scattering_points()[0][0]
    d1 = np.linalg.norm(sp - stx.position)
    d2 = np.linalg.norm(sp - (srx or stx).position)
    i = int(np.argmax(np.where(ch.component == 0, p, 0)))
    # calibration (large scale), human in the chosen scenario's 3GPP case
    case = {"UMi": "Human-UMi", "UMa": "Human-UMa", "InH": "Human-InH"}[scenario]
    cfc = 30e9 if scenario != "UMa" else 6e9
    cal = run_isac_calibration(case, "TRPmo", cfc, n_drops=60, seed=int(seed), release=18)
    q = np.arange(5, 100, 5)
    ref_t = reference(case, "LS", sheet_name("TRPmo", "t", cfc), "coupling_loss")
    ref_b = reference(case, "LS", sheet_name("TRPmo", "b", cfc), "coupling_loss")
    return dict(rng=_f(rng[keep], 2), dop=_f(dop, 1), rd=hm, edges=_f(edges[:-1], 1), prof=prof,
                az=_f(az, 0), rcs=_f(10 * np.log10(rcs), 2),
                cal_q=_f(q / 100, 2), cal_t=_f(np.percentile(cal["t/coupling_loss"], q), 2),
                cal_b=_f(np.percentile(cal["b/coupling_loss"], q), 2),
                ref_t=_f(ref_t, 2), ref_b=_f(ref_b, 2), case=case, cal_fc=cfc / 1e9,
                target_db=round(ch.power_db(0), 1), background_db=round(ch.power_db(-1), 1),
                range_m=round(float((d1 + d2) / (2 if srx is None else 1)), 1),
                doppler_hz=round(float(ch.doppler[i]), 1), n_paths=int(ch.n_paths),
                los=bool(ch.info["links"][0]["los_tx"]), fc=fc / 1e9, mode=ch.mode,
                version=pg.__version__)


def gpu(bandwidth_mhz=400.0, n_sc=1650, rows=4, cols=8, precision="double", seed=1):
    """v1.0 compute backend: wideband massive-MIMO frequency response with the chunked
    batched-matrix engine, timed against the plain einsum formula and checked for the
    single-precision error. In the browser only the NumPy backend exists; on a PC the
    same call runs on PyTorch or CuPy GPUs."""
    import time
    from propagon import backend as B

    sim = pg.Simulation("UMa", fc=3.5e9, seed=int(seed))
    bs = pg.Transmitter([0, 0, 25], pg.AntennaArray(int(rows), int(cols), "X", "3gpp"))
    ue = pg.Receiver(pg.Track.linear([80, 40, 1.5], heading=0.0, distance=0.2, speed=3,
                                     spacing=0.01), pg.AntennaArray(1, 2, "X", "omni"))
    ch = sim.run(bs, ue)
    bw, n = bandwidth_mhz * 1e6, int(n_sc)
    tau = ch.delays - ch.delays.min(axis=-1, keepdims=True)
    f = B.subcarrier_frequencies(bw, n)

    def best(fn, k=2):
        out, dt = None, 1e9
        for _ in range(k):
            t0 = time.perf_counter()
            out = fn()
            dt = min(dt, time.perf_counter() - t0)
        return out, dt

    def plain():
        ph = np.exp(-2j * np.pi * f[None, :, None] * tau[:, None, :])
        return np.einsum("tusp,tfp->tfus", ch.coeff, ph)

    ref, t_einsum = best(plain)
    with pg.use_backend("numpy", precision="double"):
        h64 = ch.frequency_response(bw, n)
    with pg.use_backend("numpy", precision=precision):
        h, t_sel = best(lambda: ch.frequency_response(bw, n))
    err = np.abs(h - ref).max(axis=(0, 2, 3)) / np.abs(ref).max()
    step = max(1, n // 300)
    fk = f[::step] / 1e6
    mag = 20 * np.log10(np.abs(h64[:, ::step, 0, 0]) + 1e-30)
    p_port = 10 * np.log10(np.mean(np.abs(h64[:, ::step]) ** 2, axis=(0, 2)) + 1e-30)  # (F', S)
    mid = h64[0, n // 2]                                                                # (U, S)
    sv = np.linalg.svd(mid, compute_uv=False)
    return dict(
        shape=list(h.shape), n_paths=int(ch.n_paths), ports=int(ch.coeff.shape[2]),
        t_einsum=round(t_einsum * 1e3, 1), t_sel=round(t_sel * 1e3, 1),
        speedup=round(t_einsum / t_sel, 1), precision=precision,
        max_err=float(f"{float(np.max(np.abs(h64 - ref)) / np.abs(ref).max()):.2e}"),
        sel_err=float(f"{float(err.max()):.2e}"),
        f=_f(fk, 2), t=_f(ch.times, 3), mag=[_f(r, 2) for r in mag],
        port=[_f(p_port[:, s], 2) for s in range(min(4, p_port.shape[1]))],
        err=_f(np.log10(err[::step] + 1e-16), 2),
        sv=_f(20 * np.log10(sv / sv.max()), 2),
        backends=pg.available_backends(), version=pg.__version__)


HOME = (41.8685, -87.6244)     # 1130 S Michigan Ave, Chicago: where JuliaSpace was born


def sitemap(source="chicago", osm_text="", lat=0.0, lon=0.0, bs_h=12.0, fc_ghz=28.0,
            scenario="UMa", res=90, seed=1, radius=450.0):
    """2.0 site maps: OpenStreetMap buildings (bundled extract, a live download made
    by the page, or a generated grid city), map-based LOS from ray casting, the
    resulting path-loss map, and the LOS share by distance against the 3GPP
    LOS probability."""
    import time
    from propagon import scene as S

    t0 = time.perf_counter()
    home = None
    if source == "chicago":
        sc_map = S.from_geojson("/home/pyodide/data/chicago_south_loop.geojson", center=HOME,
                                radius_m=float(radius))
        label = "Chicago, South Loop and Grant Park (Overture Maps buildings)"
        home = next((k for k, bd in enumerate(sc_map.buildings) if bd.name == "1130 South Michigan"), None)
    elif source == "grid":
        sc_map = S.city_grid(4, 4, block=60, street=24, height=(12, 45), seed=int(seed))
        label = "Generated grid city"
    elif source == "live":
        sc_map = S.from_osm(osm_text, origin=(float(lat), float(lon)))
        label = f"OpenStreetMap around {float(lat):.5f}, {float(lon):.5f}"
    else:
        sc_map = S.from_osm("/home/pyodide/data/west_oakland.osm")
        label = "West Oakland, CA (OpenStreetMap extract)"
    t_load = time.perf_counter() - t0
    lo, hi = sc_map.bounds()
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    half = max(hi[0] - lo[0], hi[1] - lo[1]) / 2 + 10
    n = int(res)
    x = np.linspace(cx - half, cx + half, n)
    y = np.linspace(cy - half, cy + half, n)
    tx = np.array([cx, cy, float(bs_h)])
    b = int(sc_map.inside(tx)[0])
    if home is not None:                     # on the JuliaSpace roof, at the edge over Michigan Ave
        fp = sc_map.buildings[home].footprint
        tx = np.array([fp[:, 0].max() + 1.0, fp[fp[:, 0] > fp[:, 0].max() - 3, 1].mean(),
                       sc_map.buildings[home].top + 3.0])
    elif b >= 0:                             # centre is inside a building: mount on its roof
        tx[2] = sc_map.buildings[b].top + 3.0
    t0 = time.perf_counter()
    los = sc_map.los_map(tx, x, y, z=1.5)
    t_los = time.perf_counter() - t0

    sc = pg.get_scenario(scenario)
    X, Y = np.meshgrid(x, y)
    d2 = np.maximum(np.hypot(X - tx[0], Y - tx[1]), 10.0)
    d3 = np.hypot(d2, tx[2] - 1.5)
    pl_los, _ = sc.pathloss(d2.ravel(), d3.ravel(), tx[2], 1.5, float(fc_ghz), True)
    pl_nlos, _ = sc.pathloss(d2.ravel(), d3.ravel(), tx[2], 1.5, float(fc_ghz), False)
    pl = np.where(los.ravel() == 1, pl_los, pl_nlos).reshape(X.shape)
    plm = [[None if los[i, j] < 0 else round(float(pl[i, j]), 1) for j in range(n)] for i in range(n)]

    out = los >= 0
    edges = np.arange(0, d2[out].max() + 20, 20.0)
    k = np.digitize(d2[out], edges) - 1
    share, mids = [], []
    for i in range(len(edges) - 1):
        sel = k == i
        if sel.sum() >= 8:
            share.append(float((los[out][sel] == 1).mean()))
            mids.append(float(edges[i] + 10))
    p3 = sc.los_probability(np.asarray(mids), 1.5, h_bs=tx[2]) if mids else []

    polys = [[_f(bd.footprint[:, 0], 1) + [round(float(bd.footprint[0, 0]), 1)],
              _f(bd.footprint[:, 1], 1) + [round(float(bd.footprint[0, 1]), 1)]] for bd in sc_map.buildings]
    blds = [dict(x=_f(bd.footprint[:, 0], 1), y=_f(bd.footprint[:, 1], 1), h=round(bd.top, 1),
                 b=round(bd.base, 1)) for bd in sc_map.buildings]
    if home is not None:
        blds[home]["hl"] = True
    s = sc_map.summary()
    return dict(label=label, x=_f(x, 1), y=_f(y, 1), pl=plm, polys=polys, buildings=blds,
                tx=_f(tx, 1), d=mids, share=share, p3gpp=_f(p3, 3),
                n_buildings=s["n_buildings"], n_tri=s["n_triangles"],
                mean_h=round(s["mean_height_m"], 1), los_pct=round(100 * float((los == 1).mean()), 1),
                nlos_pct=round(100 * float((los == 0).mean()), 1), in_pct=round(100 * float((los < 0).mean()), 1),
                t_ms=round(1e3 * (t_load + t_los)), n_rays=int(out.sum()),
                scenario=scenario, version=pg.__version__, home=home,
                attribution=S.ATTRIBUTION["overture" if source == "chicago" else "osm"])


def tables(family="3GPP_38.901_UMa", fc_ghz=3.5, ds_shift=0.15, sf_sigma=8.0, pl_offset=3.0,
           pl_model="table", n_links=120, seed=1):
    """v1.3 parameter tables: edit a bundled 38.901 table, compare it with the original,
    export it as text, and compare the enhanced model with the 3GPP baseline mode."""
    from propagon.scenarios.generic import bundled_scenario, bundled_table
    fc = fc_ghz * 1e9
    base = bundled_scenario(family)
    los, nlos = bundled_table(family + "_LOS"), bundled_table(family + "_NLOS").copy()
    nlos.name = family.replace("3GPP_38.901_", "My") + "_NLOS"
    nlos["DS_mu"] += float(ds_shift)
    nlos["SF_sigma"] = float(sf_sigma)
    if pl_model != "table":
        nlos["PL_model"] = pl_model
        if pl_model == "logdist":
            nlos["PL_A"], nlos["PL_B"], nlos["PL_C"] = 35.3, 22.4, 21.3
    key = "PL_Bn" if nlos.pathloss.get("model") == "nlos" else "PL_B"
    nlos[key] = nlos.get(key) + float(pl_offset)
    tabs = {"LOS": los, "NLOS": nlos}
    try:
        tabs["O2I"] = bundled_table(family + "_O2I")
    except ValueError:
        pass
    mine = pg.GenericScenario(tabs, los_probability=base._p_los,
                              name="My " + family.rsplit("_", 1)[-1], h_bs_default=base.h_bs_default,
                              indoor=base.indoor)
    h_bs, h_ut = base.h_bs_default, 1.5
    d = np.geomspace(5.0 if base.indoor else 20.0, 120.0 if base.indoor else 1000.0, 120)
    d3 = np.hypot(d, h_bs - h_ut)
    pl = {}
    for nm, sc in (("bundled", base), ("edited", mine)):
        for st in (True, False):
            pl[nm + ("_los" if st else "_nlos")] = _f(sc.pathloss(d, d3, h_bs, h_ut, fc_ghz, st)[0], 2)
    fs = 20 * np.log10(4 * np.pi * d3 * fc / pg.SPEED_OF_LIGHT)

    rng = np.random.default_rng(int(seed))
    rmax = 60.0 if base.indoor else 500.0
    pos = [(r * np.cos(a), r * np.sin(a)) for r, a in
           zip(rng.uniform(10 if base.indoor else 35, rmax, int(n_links)), rng.uniform(0, 2 * np.pi, int(n_links)))]
    tx = pg.Transmitter([0, 0, h_bs])
    cdf = {}
    for nm, sc in (("bundled", base), ("edited", mine)):
        sim = pg.Simulation(sc, fc=fc, seed=int(seed))
        ds, loss = [], []
        for k, (x, y) in enumerate(pos):
            ch = sim.run(tx, pg.Receiver(position=[x, y, h_ut], name=f"u{k}"))
            ds.append(ch.lsp["DS"] * 1e9)
            loss.append(ch.loss_db[0])
        cdf[nm] = dict(ds=_f(np.sort(ds), 1), loss=_f(np.sort(loss), 2),
                       ds_med=round(float(np.median(ds))), loss_med=round(float(np.median(loss)), 1))
    q = _f((np.arange(int(n_links)) + 0.5) / int(n_links), 4)

    start = 30.0 if base.indoor else 120.0
    track = pg.Track.linear([start, 0, h_ut], heading=90, distance=20.0, spacing=0.25)
    drift, top = {}, None
    for nm, bl in (("enhanced", False), ("baseline", True)):
        sim = pg.Simulation(mine, fc=fc, seed=int(seed) + 7, use_3gpp_baseline=bl, absolute_delays=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ch = sim.run(tx, pg.Receiver(track=track, name="walk"))
        if top is None:  # same paths (same random draws) in both modes
            p = np.mean(np.abs(ch.coeff[:, 0, 0, :]) ** 2, axis=0)
            top = np.argsort(p)[::-1][:3]
        drift[nm] = [_f(ch.delays[:, i] * 1e9, 2) for i in top]
    conf = nlos.write_conf(reference="Propagon web demo")
    lines = [ln for ln in conf.splitlines() if ln.strip()]
    return dict(d=_f(d, 2), pl=pl, fspl=_f(fs, 2), q=q, cdf=cdf, s=_f(track.distances, 2),
                drift=drift, conf="\n".join(lines[:40]), n_keys=len(nlos.values),
                pl_model=nlos.pathloss.get("model"), version=pg.__version__)


def consistency(acf="comb", scenario="UMa", fc_ghz=3.5, walk=40.0, step=1.0, seed=1,
                grid=16, extent=150.0, n_sinusoids=150):
    """v1.4 spatial consistency: cluster delays along a walk with independent and
    spatially consistent small-scale draws, the generator's ACF, and an LSP map."""
    from propagon.builder import lsp_map
    from propagon.sos import SoS
    sc = pg.get_scenario(scenario)
    h_bs = sc.h_bs_default
    tx = pg.Transmitter([0, 0, h_bs])
    start = 40.0 if sc.indoor else 150.0
    xs = np.arange(0.0, float(walk) + 1e-9, float(step))
    out = dict(x=_f(xs, 2))
    for nm, on in (("independent", False), ("consistent", True)):
        sim = pg.Simulation(scenario, fc=fc_ghz * 1e9, seed=int(seed), ssf_consistency=on,
                            autocorrelation=acf, sos_dims=3, n_sinusoids=int(n_sinusoids))
        rows = []
        for i, x in enumerate(xs):
            rx = pg.Receiver(position=[start, x, 1.5], name=f"w{i}")
            ls = sim.large_scale(tx, rx, force_state="NLOS")
            rng = sim._link_rng(tx, rx)
            from propagon.clusters import generate_clusters
            from propagon.random_fields import SpatialRNG
            from propagon.consistency import ssf_corr_dist
            p0 = rx.track.positions[0]
            r = SpatialRNG(sim.fields, ("ssf", tx.key, "NLOS"), p0, ssf_corr_dist(sc, "NLOS"), rng) if on else rng
            d = p0 - tx.position
            el = np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))
            az = np.degrees(np.arctan2(d[1], d[0]))
            ang = dict(aod=az, zod=90 - el, aoa=az + 180, zoa=90 + el)
            cl = generate_clusters(ls["params"], ls["lsp"], False, ang, False, r, full_draws=on)
            top = np.sort(cl.delays)[:6] * 1e9
            rows.append(np.pad(top, (0, 6 - top.size), constant_values=np.nan))
        out[nm] = [_f(c, 1) for c in np.array(rows).T]
    s = SoS(10.0, acf, int(n_sinusoids), 3, rng=int(seed))
    d = np.linspace(0, 40, 41)
    de, re = s.acf_estimate(2000, d=d[::4], rng=0)
    out["acf"] = dict(d=_f(d, 1), target=_f(s.target_acf(d), 4), realised=_f(s.acf_approx(d), 4),
                      est_d=_f(de, 1), est=_f(re, 3))
    g = np.linspace(-float(extent), float(extent), int(grid))
    sim = pg.Simulation(scenario, fc=fc_ghz * 1e9, seed=int(seed), autocorrelation=acf, sos_dims=3,
                        n_sinusoids=int(n_sinusoids))
    m = lsp_map(sim, tx, g, g, state="NLOS")
    ds = np.log10(m["DS"])
    out["map"] = dict(x=_f(g, 1), y=_f(g, 1), z=[_f(row, 3) for row in ds])
    out["corr"] = round(float(ssf_corr_dist_safe(sc)), 1)
    out["version"] = pg.__version__
    return out


def ssf_corr_dist_safe(sc):
    from propagon.consistency import ssf_corr_dist
    return ssf_corr_dist(sc, "NLOS") or 0.0


def ground(ground="medium-dry-ground", fc_ghz=3.5, h_tx=10.0, h_rx=1.5, scenario="UMa",
           seed=2, n_dist=600):
    """v1.5: two-ray fading with the TR 38.901 Sec. 7.6.8 ground reflection, Fresnel
    coefficients of the ground, and the Sec. 7.6.5.1 multi-frequency method."""
    from propagon.geometry import SPEED_OF_LIGHT as C
    from propagon.materials import get_material
    fc = float(fc_ghz) * 1e9
    arr = pg.AntennaArray.omni("VH")
    tx = pg.Transmitter([0, 0, float(h_tx)], array=arr)
    d = np.geomspace(5.0, 1000.0, int(n_dist))
    sim = pg.Simulation("TwoRayGR", fc=fc, seed=int(seed), ground_reflection=ground)
    vv, hh = [], []
    eps = None
    for x in d:
        ch = sim.run(tx, pg.Receiver(position=[x, 0, float(h_rx)], array=arr))
        h = ch.coeff[0].sum(-1)                         # (U, S) narrowband
        fs = (C / (4 * np.pi * fc * np.hypot(x, h_tx - h_rx))) ** 2
        vv.append(10 * np.log10(abs(h[0, 0]) ** 2 / fs + 1e-12))
        hh.append(10 * np.log10(abs(h[1, 1]) ** 2 / fs + 1e-12))
        eps = ch.path_info.get("ground_permittivity", eps)
    # Fresnel coefficients against the grazing angle
    e = complex(eps) if ground == "random" else get_material(ground).permittivity(fc, warn=False)
    g = np.linspace(0.1, 90, 180)
    ct = -np.sin(np.radians(g))                        # cos of the zenith angle of the incident ray
    root = np.sqrt(e - (1 - ct ** 2))
    r_par = np.abs((e * ct + root) / (e * ct - root))
    r_per = np.abs((ct + root) / (ct - root))
    brewster = float(g[np.argmin(r_par)])
    # alternative multi-frequency method: one set of clusters, three carriers
    freqs = [2e9, 6e9, 28e9]
    chs = pg.Simulation(scenario, fc=3.5e9, seed=int(seed)).run_multifrequency(
        pg.Transmitter([0, 0, 25.0]), pg.Receiver(position=[180, 60, 1.5]), freqs,
        method="alternative")
    pdp = []
    for c in chs:
        t, p = c.clusters.delays, c.clusters.powers
        o = np.argsort(t)
        ds = float(np.sqrt((p * t ** 2).sum() - (p * t).sum() ** 2))
        pdp.append(dict(f=round(c.fc / 1e9, 1), t=_f(t[o] * 1e9, 1),
                        p=_f(10 * np.log10(np.maximum(p[o], 1e-6)), 2),
                        ds=round(ds * 1e9, 1), ds_target=round(float(c.lsp["DS"]) * 1e9, 1)))
    lam = C / fc
    return dict(d=_f(d, 2), vv=_f(vv, 2), hh=_f(hh, 2), grazing=_f(g, 2), r_par=_f(r_par, 4),
                r_per=_f(r_per, 4), brewster=round(brewster, 1),
                eps=[round(e.real, 2), round(e.imag, 2)],
                breakpoint=round(4 * h_tx * h_rx / lam, 0), pdp=pdp, state=chs[0].state,
                version=pg.__version__)


def toolbox(kind="3gpp-3d", hpbw_az=65.0, hpbw_el=30.0, rear_db=-20.0, tilt=6.0, M=4, N=4,
            steer_az=20.0, fc_ghz=3.5, res=2.0):
    """v1.6 antenna toolbox: pattern of a generated array, steered beam, cuts,
    directivity and beamwidths, and the QDANT text of the element."""
    from propagon import arrayant as aa
    fc = float(fc_ghz) * 1e9
    M, N = int(M), int(N)
    if kind == "3gpp-3d":
        a = aa.generate("3gpp-3d", M=M, N=N, fc=fc, pol=1, res_deg=res)
    elif kind == "3gpp-mmw":
        a = aa.generate("3gpp-mmw", M=M, N=N, fc=fc, pol=1, Mg=1, Ng=2, res_deg=res)
    elif kind == "custom":
        a = aa.generate("custom", hpbw_az_deg=hpbw_az, hpbw_el_deg=hpbw_el,
                        rear_gain=10 ** (rear_db / 10), res_deg=res, fc=fc)
    elif kind == "3gpp-macro":
        a = aa.generate("3gpp-macro", hpbw_az_deg=hpbw_az, hpbw_el_deg=max(hpbw_el, 2.0),
                        front_back_db=-rear_db, tilt_deg=tilt, res_deg=res, fc=fc)
    elif kind == "multi":
        a = aa.generate("multi", n=M, tilt_deg=tilt, fc=fc, res_deg=res)
    elif kind == "parabolic":
        a = aa.generate("parabolic", radius_m=max(hpbw_az, 1.0) / 100.0, fc=fc, res_deg=res)
    else:
        a = aa.generate(kind, res_deg=res, fc=fc)
    a.fc = fc
    comb = a.combine() if (a.n_elements > 1 or a.coupling is not None) else a
    E, A = np.meshgrid(comb.elevation, comb.azimuth, indexing="ij")
    if comb.n_patterns > 1:   # steer: conjugate weights towards (steer_az, -tilt)
        ft0, fp0 = comb.field_local(np.pi / 2 + np.deg2rad(tilt), np.deg2rad(steer_az))
        w = np.conj(ft0) / np.linalg.norm(ft0)
        ft = np.einsum("pea,p->ea", comb.e_theta, w)
        fp = np.einsum("pea,p->ea", comb.e_phi, w)
    else:
        ft, fp = comb.e_theta[0], comb.e_phi[0]
    P = np.abs(ft) ** 2 + np.abs(fp) ** 2
    beam = aa.PatternArray(ft[None], fp[None], comb.elevation, comb.azimuth, fc=fc)
    w_s = beam._solid_weights()
    dir_dbi = 10 * np.log10(P.max() / ((P * w_s).sum() / (4 * np.pi)))
    G = 10 * np.log10(P / ((P * w_s).sum() / (4 * np.pi)) + 1e-12)
    bw = beam.beamwidth()
    i = int(np.argmin(np.abs(comb.elevation - np.deg2rad(bw["pointing"][1]))))
    j = int(np.argmin(np.abs(comb.azimuth - np.deg2rad(bw["pointing"][0]))))
    import tempfile
    small = a.sub_array([0]).set_grid(res_deg=15)
    small.coupling = None
    with tempfile.NamedTemporaryFile("r", suffix=".qdant", delete=False) as fh:
        pass
    aa.write_qdant(fh.name, small)
    qd = open(fh.name).read()
    step = max(1, int(round(4 / res)))
    return dict(az=_f(np.rad2deg(comb.azimuth), 1), el=_f(np.rad2deg(comb.elevation), 1),
                cut_az=_f(np.maximum(G[i], -40), 2), cut_el=_f(np.maximum(G[:, j], -40), 2),
                map=dict(x=_f(np.rad2deg(comb.azimuth[::step]), 1), y=_f(np.rad2deg(comb.elevation[::step]), 1),
                         z=[_f(np.maximum(r, -30), 1) for r in G[::step, ::step]]),
                directivity=round(float(dir_dbi), 2), hpbw_az=round(bw["azimuth"], 1),
                hpbw_el=round(bw["elevation"], 1), pointing=bw["pointing"],
                elements=a.n_elements, ports=a.n_ports, qdant=qd[:4000], version=pg.__version__)


def network(isd=300.0, n_sites=7, scenario="UMa", fc_ghz=3.5, tilt=8.0, grid=21, kind="sf",
            drive=400.0, seed=1):
    """v1.7: hexagonal layout with a best-server map, and a street drive whose
    scenario changes along the way."""
    lay = pg.Layout.generate("hexagonal", n_sites=int(n_sites), isd=float(isd),
                             array=pg.AntennaArray(1, 1, "V", "3gpp"), downtilt=float(tilt),
                             fc=float(fc_ghz) * 1e9)
    lay.scenario = scenario
    ext = float(isd) * (1.2 if int(n_sites) <= 7 else 2.2)
    x = np.linspace(-ext, ext, int(grid))
    pm = lay.power_map(x, x, kind=kind, tx_power_dbm=46.0, sim_kw=dict(seed=int(seed)))
    best = pm.max(axis=0)
    server = pm.argmax(axis=0)
    tr = pg.Track.street(start=(-ext * 0.6, -ext * 0.5, 1.5), length=float(drive), speed=10.0,
                         spacing=0.5, rng=int(seed))
    tr.set_scenario([scenario, (scenario, "LOS"), "UMi"], mean_length=60, std_length=20,
                    rng=int(seed))
    rx = pg.Receiver(track=tr)
    t0 = int(np.argmax([float(np.max(pm[j][np.argmin(np.abs(x - tr.positions[0, 1])),
                                          np.argmin(np.abs(x - tr.positions[0, 0]))]))
                        for j in range(lay.n_tx)]))
    sim = pg.Simulation(scenario, fc=float(fc_ghz) * 1e9, seed=int(seed))
    ch = sim.run(lay.tx[t0], rx)
    s = tr.distances
    p = ch.received_power_db() + 46.0
    segs = [dict(start=round(float(s[d["start"]]), 1), scenario=d["scenario"], state=d["state"])
            for d in ch.segments]
    sites = np.array([t.position[:2] for t in lay.tx[::3]])
    return dict(x=_f(x, 1), best=[_f(r, 1) for r in best], server=server.tolist(),
                sites=dict(x=_f(sites[:, 0], 1), y=_f(sites[:, 1], 1)),
                drive=dict(x=_f(tr.positions[::4, 0], 1), y=_f(tr.positions[::4, 1], 1)),
                s=_f(s[::4], 1), p=_f(p[::4], 1), segs=segs, n_tx=lay.n_tx,
                serving=lay.tx[t0].name, version=pg.__version__)


def linklevel(model="CDL-C", ds_ns=100.0, asa=0.0, k_db=99.0, speed_kmh=30.0, fc_ghz=3.5,
              beam_deg=60.0, bs="4x4 X 3gpp", seed=1):
    """v1.8: TR 38.901 CDL/TDL link-level models. Cluster powers and angles
    (tabulated and scaled), a spatially filtered TDL, and the MIMO frequency
    response over time."""
    from propagon import cdl as C
    kw = {}
    if float(asa) > 0:
        kw["asa"] = float(asa)
    name = model.replace("CDL-", "")
    v2x = name.startswith("V2X")
    base = pg.CDL.from_3gpp(name)
    ds = float(ds_ns) * 1e-9 if not v2x else base.delay_spread
    cdl = pg.CDL.from_3gpp(name, delay_spread=ds)
    k_note = None
    if base.is_los and float(k_db) < 90:
        cdl = cdl.set_k_factor(float(k_db))
        k_note = float(k_db)
    base = cdl.copy()
    s = None
    if kw:
        s = cdl.scale_factor("aoa", kw["asa"])
        if s is None:
            raise ValueError(f"{cdl.name}: an AOA spread of {kw['asa']} deg cannot be reached "
                             "(Table 7.7.5.1-1 N/A)")
        cdl = cdl.scale_angles(**kw)
    tdl = cdl.spatial_filter(tx_filter=("rect", float(beam_deg)))
    fc = float(fc_ghz) * 1e9
    arr = None
    if bs.startswith("4x4"):
        arr = pg.AntennaArray(rows=4, cols=4, polarization="X", element="3gpp")
    ue = pg.AntennaArray(rows=1, cols=2, polarization="VH")
    t = np.linspace(0, 0.02, 41)
    ch = cdl.channel(fc, arr, ue, speed=float(speed_kmh) / 3.6, times=t, rng=int(seed))
    H = ch.frequency_response(20e6, 64)              # (T, F, U, S)
    g = 10 * np.log10(np.mean(np.abs(H[:, :, 0, :]) ** 2, axis=-1) + 1e-30)
    f = np.linspace(-10, 10, 64)
    p0 = base.powers
    return dict(
        name=cdl.name, ds_ns=round(cdl.rms_delay_spread() * 1e9, 1),
        k=None if not cdl.is_los else round(cdl.k_factor_db(), 2), k_set=k_note,
        asa_model=round(base.angle_spread("aoa"), 1), asa=round(cdl.angle_spread("aoa"), 1),
        s=None if s is None else round(float(s), 4),
        pdp=dict(d=_f(cdl.delays_s * 1e9, 2), p=_f(10 * np.log10(cdl.powers), 2)),
        tdl=dict(d=_f(tdl.delays_s * 1e9, 2), p=_f(10 * np.log10(tdl.powers), 2),
                 ds=round(tdl.rms_delay_spread() * 1e9, 1), n=int(len(tdl.delays))),
        aoa=dict(model=_f(base.aoa, 1), p_model=_f(10 * np.log10(p0), 2), scaled=_f(cdl.aoa, 1),
                 p=_f(10 * np.log10(cdl.powers), 2)),
        f=_f(f, 2), H=[_f(g[i], 2) for i in (0, 20, 40)], t=[0.0, 10.0, 20.0],
        shape=list(ch.coeff.shape), version=pg.__version__)


def satellites(constellation="walker-550", lat=48.14, lon=11.58, min_el=25.0, minutes=20.0,
               fc_ghz=2.0, case=6, epoch="2026-12-12T08:00:00Z"):
    """v1.9: satellite orbits seen from a user (elevation and Doppler of the
    visible satellites, serving satellite) and the TR 38.821 calibration."""
    import warnings
    warnings.simplefilter("ignore")
    from propagon import ntn_calibration as NC
    C = pg.Constellation
    if constellation == "walker-550":
        con = C.walker_delta(550e3, 53.0, 24, 22, 1, epoch=epoch)
    elif constellation == "walker-1200":
        con = C.walker_delta(1200e3, 87.9, 18, 36, 1, epoch=epoch)
    elif constellation == "walker-600-polar":
        con = C.walker_delta(600e3, 97.8, 12, 20, 1, raan_spread=180.0, epoch=epoch)
    else:
        con = C.gso(6, longitude_deg=-30.0, spacing_deg=20.0, epoch=epoch)
    t = np.arange(0.0, float(minutes) * 60 + 1, 10.0)
    v = con.ue_perspective(float(lat), float(lon), 0.0, t, min_elevation_deg=float(min_el))
    serv = con.serving(float(lat), float(lon), t, min_elevation_deg=float(min_el))
    vis = np.nonzero(v["visible"].any(1))[0]
    # most visible satellites first (time above the mask)
    vis = vis[np.argsort(-v["visible"][vis].sum(1))][:6]
    tm = t / 60
    el = [dict(name=con.names[k], y=_f(np.where(v["elevation"][k] > 0, v["elevation"][k], np.nan), 2))
          for k in vis]
    fd = -v["radial_velocity"] / 299792458.0 * float(fc_ghz) * 1e9 / 1e3       # kHz
    s_fd = np.array([fd[k, i] if k >= 0 else np.nan for i, k in enumerate(serv)])
    s_el = np.array([v["elevation"][k, i] if k >= 0 else np.nan for i, k in enumerate(serv)])
    handovers = int(np.sum((serv[1:] != serv[:-1]) & (serv[1:] >= 0) & (serv[:-1] >= 0)))
    lat_g, lon_g, _ = con.ground_track(t[::6])
    r = NC.run_ntn_calibration(int(case), ue_per_beam=60, seed=1)
    cs = NC.tables()["cases"][str(int(case))]
    cdf = {}
    for m in ("coupling_loss", "sinr"):
        x = np.sort(getattr(r, m))
        q = np.linspace(0, 1, len(x))
        cdf[m] = dict(x=_f(x[:: max(1, len(x) // 120)], 2), y=_f(q[:: max(1, len(x) // 120)], 3),
                      ref=_f(NC.reference(int(case), m), 1),
                      sim=_f(r.percentiles(m), 2))
    def nn(a):   # JSON has no NaN: gaps become null
        return [None if not np.isfinite(x) else x for x in a]

    el = [dict(name=e["name"], y=nn(e["y"])) for e in el]
    return dict(n_sat=con.n_sat, period_min=round(float(con.orbit_period()[0]) / 60, 1),
                altitude_km=round(float(con.altitude[0]) / 1e3),
                visible=int(v["visible"].any(1).sum()), handovers=handovers,
                coverage=round(100 * float(np.mean(serv >= 0)), 1),
                t=_f(tm, 3), el=el, serv_el=nn(_f(s_el, 2)), serv_fd=nn(_f(s_fd, 3)),
                max_fd=round(float(np.nanmax(np.abs(s_fd))) if np.isfinite(s_fd).any() else 0.0, 1),
                ground=dict(lat=[_f(a, 2) for a in lat_g[vis]], lon=[_f(a, 2) for a in lon_g[vis]],
                            names=[con.names[k] for k in vis]),
                case=dict(n=int(case), orbit=cs["orbit"], band=cs["band"], terminal=cs["terminal"],
                          reuse=cs["reuse_option"]),
                cdf=cdf, version=pg.__version__)


def raytrace(bs="roof", fc_ghz=28.0, max_depth=2, diffraction=True, scattering=False,
             radius=200.0, res=36, probe_x=60.0, probe_y=120.0):
    """2.0 ray tracer on the Chicago scene around 1130 S Michigan Ave: coverage map,
    the paths to one probe receiver in 3D, its power delay profile, and path gain
    against distance compared with the 3GPP UMa formulas."""
    import time
    from propagon import scene as S
    from propagon.raytrace import KIND_NAMES, RayTracer

    sc_map = S.from_geojson("/home/pyodide/data/chicago_south_loop.geojson", center=HOME, radius_m=float(radius))
    home = next((k for k, bd in enumerate(sc_map.buildings) if bd.name == "1130 South Michigan"), None)
    fp = sc_map.buildings[home].footprint
    if bs == "roof":
        tx = np.array([fp[:, 0].max() + 1.0, fp[fp[:, 0] > fp[:, 0].max() - 3, 1].mean(),
                       sc_map.buildings[home].top + 3.0])
    else:                                     # small cell on a lamp post on Michigan Ave
        tx = np.array([fp[:, 0].max() + 12.0, fp[:, 1].mean(), 10.0])
    fc = float(fc_ghz) * 1e9
    rt = RayTracer(sc_map, max_depth=int(max_depth), diffraction=bool(diffraction),
                   scattering=bool(scattering), n_rays=4000, max_tiles=150)
    n = int(res)
    x = np.linspace(-float(radius), float(radius), n)
    t0 = time.perf_counter()
    cov = rt.coverage(tx, x, x, z=1.5, fc=fc)
    t_cov = time.perf_counter() - t0
    g = cov["gain_db"]
    gm = [[None if not np.isfinite(g[i, j]) else round(float(g[i, j]), 1) for j in range(n)] for i in range(n)]
    p = cov["paths"]
    summ = p.summary()
    # probe receiver
    probe = np.array([float(probe_x), float(probe_y), 1.5])
    pp = rt.trace(tx, probe[None], fc)
    v = pp.valid[0]
    kinds = pp.kind[0, v]
    pw = 10 * np.log10(np.maximum(pp.path_gain()[0, v], 1e-30))
    dl = pp.delay[0, v] * 1e9
    rays = []
    for k in np.argsort(-pw)[:40]:
        pts = [tx.tolist()] + [q.tolist() for q in pp.points[0, v][k] if np.all(np.isfinite(q))] + [probe.tolist()]
        rays.append(dict(pts=[[round(c, 1) for c in q] for q in pts], kind=int(kinds[k]), p=round(float(pw[k]), 1)))
    pdp = {KIND_NAMES[kk]: dict(x=_f(dl[kinds == kk], 1), y=_f(pw[kinds == kk], 1)) for kk in np.unique(kinds)}
    # gain vs distance against 3GPP UMa
    pts = cov["points"][cov["outdoor"]]
    gg = p.gain_db()
    ok = np.isfinite(gg)
    d2 = np.hypot(pts[:, 0] - tx[0], pts[:, 1] - tx[1])
    sc = pg.get_scenario("UMa")
    dd = np.linspace(max(10.0, d2[ok].min() if ok.any() else 10), d2.max(), 40)
    d3 = np.hypot(dd, tx[2] - 1.5)
    pl_los, _ = sc.pathloss(dd, d3, min(tx[2], 150.0), 1.5, float(fc_ghz), True)
    pl_nlos, _ = sc.pathloss(dd, d3, min(tx[2], 150.0), 1.5, float(fc_ghz), False)
    los = p.los()
    blds = [dict(x=_f(bd.footprint[:, 0], 1), y=_f(bd.footprint[:, 1], 1), h=round(bd.top, 1),
                 b=round(bd.base, 1)) for bd in sc_map.buildings]
    blds[home]["hl"] = True
    polys = [[_f(bd.footprint[:, 0], 1) + [round(float(bd.footprint[0, 0]), 1)],
              _f(bd.footprint[:, 1], 1) + [round(float(bd.footprint[0, 1]), 1)]] for bd in sc_map.buildings]
    sel = np.nonzero(ok)[0][:: max(1, ok.sum() // 600)]
    return dict(x=_f(x, 1), y=_f(x, 1), gain=gm, polys=polys, buildings=blds, home=home, tx=_f(tx, 1),
                probe=_f(probe, 1), rays=rays, pdp=pdp, n_probe=int(v.sum()),
                probe_gain=round(float(pp.gain_db()[0]), 1) if np.isfinite(pp.gain_db()[0]) else None,
                probe_ds=round(float(pp.delay_spread()[0] * 1e9), 1) if v.any() else None,
                sc_d=_f(d2[sel], 1), sc_g=_f(gg[sel], 1), sc_los=[bool(b) for b in los[sel]],
                pl_d=_f(dd, 1), pl_los=_f(-pl_los, 1), pl_nlos=_f(-pl_nlos, 1),
                by_kind=summ["by_kind"], mean_paths=round(summ["mean_paths"], 1),
                los_pct=round(100 * summ["los_share"], 1),
                nopath_pct=round(100 * float(np.mean(~ok)), 1), n_rx=int(len(pts)),
                t_ms=round(1e3 * t_cov), n_faces=rt.info_faces if hasattr(rt, "info_faces") else len(rt.faces.normal),
                n_edges=len(rt.edges.length), version=pg.__version__,
                attribution=S.ATTRIBUTION["overture"])


def terrain(fc_ghz=3.5, mast_h=30.0, rx_h=1.5, k_factor=1.333, res=31, rx_x=1500.0, rx_y=-1200.0,
            wall="itu-glass", wall_mm=10.0):
    """2.0 materials and terrain: a 30 m DEM of Twin Peaks, San Francisco
    (Copernicus GLO-30), terrain line of sight and ITU-R P.526 Bullington
    diffraction loss from a mast on the summit, one terrain profile, and the
    ITU-R P.2040-4 material library through a wall vs frequency."""
    import json
    import time
    from propagon import terrain as T
    from propagon.materials import get_material, itu_materials, layered_material

    dem = json.load(open("/home/pyodide/data/sf_twin_peaks_dem.json"))
    nx, ny = dem["nx"], dem["ny"]
    x = dem["x0"] + dem["dx"] * np.arange(nx)
    y = dem["y0"] + dem["dx"] * np.arange(ny)
    z = np.asarray(dem["z_dm"], float).reshape(ny, nx) / 10.0
    ter = T.Terrain(x, y, z, origin=tuple(dem["origin"]), source="Copernicus DEM GLO-30")
    iz = np.unravel_index(np.argmax(z), z.shape)
    tx = np.array([x[iz[1]], y[iz[0]], float(mast_h)])            # mast on the highest point
    fc = float(fc_ghz) * 1e9
    n = int(res)
    gx = np.linspace(x[0] + 30, x[-1] - 30, n)
    gy = np.linspace(y[0] + 30, y[-1] - 30, n)
    t0 = time.perf_counter()
    loss = T.terrain_loss_map(ter, tx, gx, gy, z_rx=float(rx_h), fc=fc, n_profile=96, k_factor=float(k_factor))
    t_ms = round(1e3 * (time.perf_counter() - t0))
    GX, GY = np.meshgrid(gx, gy)
    d3 = np.sqrt((GX - tx[0]) ** 2 + (GY - tx[1]) ** 2 + 1.0)
    fspl = 20 * np.log10(4 * np.pi * d3 * fc / 299792458.0)
    gain = -(fspl + loss)
    los = loss < 0.5
    # one profile
    rx = np.array([float(rx_x), float(rx_y)])
    dist, prof = ter.profile(tx[:2], rx, n=200)
    L = dist[-1]
    Ce = 1.0 / (float(k_factor) * 6371e3)
    bulge = dist * (L - dist) * Ce / 2.0                          # effective Earth bulge (m)
    h_tx = prof[0] + tx[2]
    h_rx = prof[-1] + float(rx_h)
    lam = 299792458.0 / fc
    ray = h_tx + (h_rx - h_tx) * dist / max(L, 1e-9)
    f1 = np.sqrt(np.maximum(lam * dist * (L - dist) / max(L, 1e-9), 0.0))
    lb = float(T.bullington_loss_db(dist / 1000.0, prof, h_tx, h_rx, fc, float(k_factor)))
    # materials
    fg = np.logspace(np.log10(0.5), np.log10(300), 80)
    mats = ["itu-concrete", "itu-brick", "itu-glass", "itu-wood", "itu-plasterboard"]

    def inband(m, f):
        mm = get_material(m)
        bands = [tuple(mm.f_range_ghz)] + [tuple(b[4:6]) for b in mm.bands]
        return any(lo <= f <= hi for lo, hi in bands)

    def curve(m, fn):
        return [round(float(min(fn(f * 1e9), 100.0)), 2) if inband(m, f) else None for f in fg]
    trans = {m: curve(m, get_material(m).transmission_loss_db) for m in mats}
    w = get_material(wall)
    custom = layered_material("demo-wall", [(wall, float(wall_mm) / 1000.0)], register=False)
    trans["chosen wall"] = curve(wall, custom.transmission_loss_db)
    dg = layered_material("demo-dg", [("itu-glass", 0.004), ("itu-vacuum", 0.016), ("itu-glass", 0.004)], register=False)
    trans["double glazing 4-16-4"] = curve("itu-glass", dg.transmission_loss_db)
    ang = np.linspace(0, 89, 60)
    rte, rtm, tte, ttm = pg.slab_coefficients(custom, fc, np.cos(np.deg2rad(ang)))
    return dict(x=_f(x, 0), y=_f(y, 0), elev=[_f(row, 1) for row in z], gx=_f(gx, 0), gy=_f(gy, 0),
                loss=[_f(r, 1) for r in loss], gain=[_f(r, 1) for r in gain], tx=_f(tx, 1), rx=_f(rx, 0),
                prof_d=_f(dist, 1), prof_h=_f(prof + bulge, 1), prof_ray=_f(ray, 1),
                prof_f1lo=_f(ray - 0.6 * f1, 1), prof_lb=round(lb, 1),
                los_pct=round(100 * float(np.mean(los)), 1), loss_med=round(float(np.median(loss)), 1),
                loss_p90=round(float(np.percentile(loss, 90)), 1), relief=round(float(z.max() - z.min())),
                summit=round(float(z.max())), t_ms=t_ms, n_rx=int(n * n),
                fg=_f(fg, 3), trans=trans, ang=_f(ang, 1),
                r_te=_f(20 * np.log10(np.maximum(np.abs(rte), 1e-6)), 2),
                r_tm=_f(20 * np.log10(np.maximum(np.abs(rtm), 1e-6)), 2),
                t_te=_f(20 * np.log10(np.maximum(np.abs(tte), 1e-12)), 2),
                t_tm=_f(20 * np.log10(np.maximum(np.abs(ttm), 1e-12)), 2),
                wall=wall, wall_band=list(w._fit(fc)[4:6]), n_itu=len(itu_materials()),
                version=pg.__version__, attribution=dem["attribution"])


def coverage(engine="raytrace", fc_ghz=3.5, power_dbm=40.0, tilt=10.0, n_new=3, objective="coverage",
             threshold=-80.0, bandwidth_mhz=100.0, radius=200.0, res=22, n_cand=6):
    """2.0 coverage and site planning on the Chicago scene: a three-sector site on
    JuliaSpace's roof at 1130 S Michigan Ave, its received-power, best-server and
    SINR maps, then greedy placement of extra rooftop sites."""
    import time
    from propagon import scene as S
    from propagon.coverage import Site, coverage_map, plan_sites, roof_candidates

    sc_map = S.from_geojson("/home/pyodide/data/chicago_south_loop.geojson", center=HOME, radius_m=float(radius))
    home = next((k for k, bd in enumerate(sc_map.buildings) if bd.name == "1130 South Michigan"), None)
    hb = sc_map.buildings[home]
    c = hb.footprint.mean(0)
    pos = [float(c[0]), float(c[1]), float(hb.top + 3.0)]
    sites = Site.tri_sector(pos, power_dbm=float(power_dbm), downtilt_deg=float(tilt), name="JuliaSpace")
    n = int(res)
    x = np.linspace(-float(radius), float(radius), n)
    fc = float(fc_ghz) * 1e9
    kw = dict(n_rays=3000, max_tiles=100, max_depth=2) if engine == "raytrace" else {}
    cands = [p for p in roof_candidates(sc_map, min_height=15.0, max_sites=int(n_cand) + 1)
             if np.hypot(p[0] - pos[0], p[1] - pos[1]) > 5][: int(n_cand)]
    cand_sites = [Site(p, power_dbm=float(power_dbm), name=f"roof {i + 1}") for i, p in enumerate(cands)]
    t0 = time.perf_counter()
    allmap = coverage_map(sites + cand_sites, x, x, fc=fc, scene=sc_map, method=engine,
                          bandwidth=float(bandwidth_mhz) * 1e6, **kw)
    t_ms = round(1e3 * (time.perf_counter() - t0))
    base = allmap.subset([0, 1, 2])
    plan = plan_sites(cand_sites, x, x, n_sites=int(n_new), existing=sites, objective=objective,
                      rx_dbm=float(threshold), sinr_db=0.0, candidate_map=allmap)
    after = plan.coverage

    def grid(a):
        return [[None if not np.isfinite(v) else round(float(v), 1) for v in row] for row in a]
    bs = base.best_server.astype(float)
    bs[bs < 0] = np.nan
    s0, s1 = base.sinr_db, after.sinr_db

    def cdf(a):
        a = np.sort(a[np.isfinite(a)])
        if not len(a):
            return [], []
        q = np.linspace(0, 1, 60)
        return _f(np.quantile(a, q), 2), _f(q, 3)
    c0x, cq = cdf(s0)
    c1x, _ = cdf(s1)
    hist = [base.coverage(rx_dbm=float(threshold)) if objective == "coverage" else
            base.coverage(sinr_db=0.0) if objective == "sinr" else float(np.nanmean(base.spectral_efficiency()))]
    hist += list(plan.history)
    polys = [[_f(bd.footprint[:, 0], 1) + [round(float(bd.footprint[0, 0]), 1)],
              _f(bd.footprint[:, 1], 1) + [round(float(bd.footprint[0, 1]), 1)]] for bd in sc_map.buildings]
    sm0, sm1 = base.summary(rx_dbm=float(threshold)), after.summary(rx_dbm=float(threshold))
    picked = [cands[k] for k in plan.selected]
    return dict(x=_f(x, 1), rx=grid(base.best_rx_dbm), server=grid(bs), sinr=grid(s0), sinr_after=grid(s1),
                polys=polys, site=_f(pos, 1), cands=[_f(p, 1) for p in cands], picked=[_f(p, 1) for p in picked],
                cdf0=c0x, cdf1=c1x, q=cq, hist=_f(hist, 4), objective=objective,
                cov0=round(100 * sm0["coverage_rx"], 1), cov1=round(100 * sm1["coverage_rx"], 1),
                sinr_med0=round(sm0["median_sinr_db"], 1), sinr_med1=round(sm1["median_sinr_db"], 1),
                noise=round(sm0["noise_dbm"], 1), t_ms=t_ms, n_sites=len(sites) + len(cand_sites),
                n_pts=int((~base.indoor).sum()), engine=engine, version=pg.__version__,
                attribution=S.ATTRIBUTION["overture"])


def hybrid(scenario="UMi", fc_ghz=28.0, bs="street", no_path="3gpp", n_random=0, seed=1,
           probe_x=60.0, probe_y=120.0, radius=200.0, res=26):
    """2.0 hybrid channels (TR 38.901 Clause 8) on the Chicago scene: ray-traced
    paths plus random clusters, for one user (power delay profile, arrival
    angles) and over the map (coverage, delay-spread distribution vs 3GPP)."""
    import time
    from math import erf, sqrt
    from propagon import scene as S
    from propagon.coverage import _angular_spread_deg, _grid_points
    from propagon.hybrid import HybridModel
    from propagon.raytrace import RayTracer
    from propagon.geometry import angles_of

    sc_map = S.from_geojson("/home/pyodide/data/chicago_south_loop.geojson", center=HOME, radius_m=float(radius))
    home = next((k for k, bd in enumerate(sc_map.buildings) if bd.name == "1130 South Michigan"), None)
    fp = sc_map.buildings[home].footprint
    if bs == "roof":
        c = fp.mean(0)
        tx = np.array([float(c[0]), float(c[1]), sc_map.buildings[home].top + 3.0])
    else:
        tx = np.array([fp[:, 0].max() + 12.0, fp[:, 1].mean(), 10.0])
    fc = float(fc_ghz) * 1e9
    rt = RayTracer(sc_map, max_depth=2, diffraction=True, n_rays=3000, max_tiles=100)
    hm = HybridModel(scenario, n_random=int(n_random) or None, no_path=no_path, seed=int(seed))
    n = int(res)
    x = np.linspace(-float(radius), float(radius), n)
    shp, pts, inside = _grid_points(x, x, 1.5, sc_map, "absolute")
    out = np.nonzero(~inside)[0]
    t0 = time.perf_counter()
    P = rt.trace(tx, pts[out], fc)
    t_rt = time.perf_counter() - t0
    t0 = time.perf_counter()
    H = hm.apply(P)
    t_h = time.perf_counter() - t0

    def grid(vals):
        g = np.full(len(pts), np.nan)
        g[out] = vals
        g = g.reshape(shp)
        return [[None if not np.isfinite(v) else round(float(v), 1) for v in row] for row in g]
    g_rt, g_h = P.gain_db(), H.gain_db()
    ds_rt, ds_h = P.delay_spread() * 1e9, H.delay_spread() * 1e9
    # probe user
    probe = np.array([float(probe_x), float(probe_y), 1.5])
    pp = rt.trace(tx, probe[None], fc)
    hp = HybridModel(scenario, n_random=int(n_random) or None, no_path=no_path, seed=int(seed) + 7).apply(pp)
    v = hp.valid[0]
    det = hp.info["deterministic"][0, v]
    pw = 10 * np.log10(np.maximum(hp.path_gain()[0, v], 1e-30))
    dl = hp.delay[0, v] * 1e9
    _, phi = angles_of(hp.doa[0, v])
    aoa = np.rad2deg(phi)
    link = hp.info["links"][0]
    # 3GPP log-normal DS CDF of the scenario (NLOS, LOS) for comparison
    d2 = np.hypot(pts[out, 0] - tx[0], pts[out, 1] - tx[1])
    sc = pg.get_scenario(scenario)
    pn = sc.params("NLOS", min(fc_ghz, 100.0), float(np.median(d2)), 1.5, float(tx[2]))
    pl_ = sc.params("LOS", min(fc_ghz, 100.0), float(np.median(d2)), 1.5, float(tx[2]))
    q = np.linspace(0.01, 0.99, 60)

    def emp(a):
        a = np.sort(a[np.isfinite(a) & (a > 0)])
        return _f(np.quantile(a, q), 2) if len(a) else []

    def lognorm(p_):
        from statistics import NormalDist
        z = np.array([NormalDist().inv_cdf(float(u)) for u in q])
        return _f(10 ** (p_.mu["DS"] + p_.sigma["DS"] * z) * 1e9, 2)
    los = P.los()
    polys = [[_f(bd.footprint[:, 0], 1) + [round(float(bd.footprint[0, 0]), 1)],
              _f(bd.footprint[:, 1], 1) + [round(float(bd.footprint[0, 1]), 1)]] for bd in sc_map.buildings]
    asa = _angular_spread_deg(hp.path_gain()[0:1], hp.doa[0:1])[0]
    return dict(x=_f(x, 1), g_rt=grid(g_rt), g_h=grid(g_h), polys=polys, tx=_f(tx, 1), probe=_f(probe, 1),
                pdp_det=dict(x=_f(dl[det], 1), y=_f(pw[det], 1)), pdp_rnd=dict(x=_f(dl[~det], 1), y=_f(pw[~det], 1)),
                aoa_det=dict(x=_f(aoa[det], 1), y=_f(pw[det], 1)), aoa_rnd=dict(x=_f(aoa[~det], 1), y=_f(pw[~det], 1)),
                q=_f(q, 3), cdf_rt=emp(ds_rt), cdf_h=emp(ds_h), cdf_h_nlos=emp(ds_h[~los]),
                cdf_3gpp_nlos=lognorm(pn), cdf_3gpp_los=lognorm(pl_),
                link=dict(L_RT=link["L_RT"], L_RC=link["L_RC"], state=link["state"]),
                probe_ds=round(float(hp.delay_spread()[0] * 1e9), 1), probe_asa=round(float(asa), 1) if np.isfinite(asa) else None,
                probe_gain=round(float(hp.gain_db()[0]), 1) if np.isfinite(hp.gain_db()[0]) else None,
                nopath_rt=round(100 * float(np.mean(~np.isfinite(g_rt))), 1),
                nopath_h=round(100 * float(np.mean(~np.isfinite(g_h))), 1),
                ds_med_rt=round(float(np.nanmedian(np.where(ds_rt > 0, ds_rt, np.nan))), 1),
                ds_med_h=round(float(np.nanmedian(np.where(ds_h > 0, ds_h, np.nan))), 1),
                t_rt=round(1e3 * t_rt), t_h=round(1e3 * t_h), n_rx=int(len(out)), scenario=scenario,
                version=pg.__version__, attribution=S.ATTRIBUTION["overture"])


def rt_calibration(err_x=3.0, err_y=-2.0, sync=False, noise_db=0.2, eps_scale=2.0, fc_ghz=6.75,
                n_meas=12, map_n=13, seed=2):
    """2.0 measurement calibration on a small street canyon: a measured PDP whose
    receiver position was logged with a GPS error is matched by moving the
    receiver (loss map, PDPs before and after), then the wall permittivity is
    fitted to path-gain measurements at several locations."""
    import time
    from propagon.measurement import (_scaled, calibrate_location, calibrate_materials,
                                      measurement_from_paths, pdp_from_paths, pdp_loss)
    from propagon.raytrace import RayTracer
    from propagon.scene import Scene

    def street():
        sc = Scene()
        for x0 in (10, 45, 80):
            sc.add_building([[x0, 12], [x0 + 28, 12], [x0 + 28, 30], [x0, 30]], height=18, material="concrete")
            sc.add_building([[x0, -30], [x0 + 28, -30], [x0 + 28, -12], [x0, -12]], height=24, material="itu-brick")
        return sc
    truth = street()
    for k, m in enumerate(truth.materials):
        if m.name == "concrete":
            truth.materials[k] = _scaled(m, float(eps_scale), 1.0)
    rng = np.random.default_rng(int(seed))
    fc = float(fc_ghz) * 1e9
    kw = dict(max_depth=2, diffraction=True, n_rays=2000)
    rt_true = RayTracer(truth, **kw)
    tx = np.array([0.0, 0.0, 6.0])
    rx_true = np.array([62.0, 4.0, 1.5])
    gps = rx_true + np.array([float(err_x), float(err_y), 0.0])
    P = rt_true.trace(tx, rx_true[None], fc)
    meas = measurement_from_paths(P, 0, noise_db=float(noise_db), rx=gps, rng=rng)
    scene = street()
    rt = RayTracer(scene, **kw)
    loss_kw = dict(align="none" if sync else "auto")
    # loss landscape around the logged position
    d_max = 6.0
    g = np.linspace(-d_max, d_max, int(map_n))
    t0 = time.perf_counter()
    lm = []
    for yy in g:
        row = []
        for xx in g:
            if xx * xx + yy * yy > d_max * d_max + 1e-9:
                row.append(None)
                continue
            q = gps + [xx, yy, 0]
            d, p = pdp_from_paths(rt.trace(tx, q[None], fc), 0)
            row.append(round(float(pdp_loss(d, p, meas.delays, meas.powers_db, **loss_kw)), 3))
        lm.append(row)
    t_map = time.perf_counter() - t0
    t0 = time.perf_counter()
    loc = calibrate_location(rt, meas, "rx", d_max=d_max, coarse=1.5, fine=0.25, loss_kw=loss_kw)
    t_loc = time.perf_counter() - t0
    d0, p0 = pdp_from_paths(rt.trace(tx, gps[None], fc), 0)
    d1, p1 = pdp_from_paths(rt.trace(tx, loc.rx[None], fc), 0)
    sh0 = pdp_loss(d0, p0, meas.delays, meas.powers_db, detail=True, **loss_kw)["shift"]
    sh1 = pdp_loss(d1, p1, meas.delays, meas.powers_db, detail=True, **loss_kw)["shift"]
    # material calibration from path gain at several (known) locations
    xs = rng.uniform(20, 100, int(n_meas))
    ys = rng.uniform(-9, 9, int(n_meas))
    rxs = np.c_[xs, ys, np.full(len(xs), 1.5)]
    Pm = rt_true.trace(tx, rxs, fc)
    ms = [measurement_from_paths(Pm, i, noise_db=float(noise_db), rng=rng) for i in range(len(rxs))]
    t0 = time.perf_counter()
    res = calibrate_materials(rt, ms, ["concrete"], fit="eps", max_iter=4)
    t_mat = time.perf_counter() - t0
    polys = [[_f(bd.footprint[:, 0], 1) + [round(float(bd.footprint[0, 0]), 1)],
              _f(bd.footprint[:, 1], 1) + [round(float(bd.footprint[0, 1]), 1)]] for bd in scene.buildings]
    ref = meas.delays.min()
    return dict(grid=_f(g, 2), loss_map=lm, gps=_f(gps, 2), true=_f(rx_true, 2), found=_f(loc.rx, 2), tx=_f(tx, 1),
                err_before=round(float(np.linalg.norm(gps - rx_true)), 2),
                err_after=round(float(np.linalg.norm(loc.rx - rx_true)), 2),
                loss_before=round(loc.loss_before, 3), loss_after=round(loc.loss_after, 3), n_traces=loc.n_traces,
                meas_pdp=dict(x=_f((meas.delays - ref) * 1e9, 1), y=_f(meas.powers_db, 1)),
                pdp_before=dict(x=_f((d0 - sh0 - ref) * 1e9, 1), y=_f(p0, 1)),
                pdp_after=dict(x=_f((d1 - sh1 - ref) * 1e9, 1), y=_f(p1, 1)),
                scale_true=float(eps_scale), scale_found=round(float(res.scales["concrete"][0]), 3),
                rmse_before=round(res.rmse_before, 2), rmse_after=round(res.rmse_after, 2),
                err_mat_before=_f(res.errors_before, 2), err_mat_after=_f(res.errors_after, 2),
                rx_pts=dict(x=_f(xs, 1), y=_f(ys, 1)), polys=polys,
                t_map=round(1e3 * t_map), t_loc=round(1e3 * t_loc), t_mat=round(1e3 * t_mat),
                version=pg.__version__)


def statistical(scenario="UMi", fc_ghz=16.95, los=False, distance=100.0, hpbw=10.0, person_m=2.0,
                rain_mmh=25.0, foliage_m=0.0, n_drops=200, seed=1):
    """2.0 measurement-based statistical model: one time-cluster / spatial-lobe
    channel (omnidirectional and directional PDP, arrival directions), delay
    spread across 6.75-140 GHz against the measured means, and a path-loss
    budget with a person near the receiver, rain and foliage."""
    import time
    from propagon import environment as env
    from propagon import tcsl
    warnings.simplefilter("ignore", tcsl.ExtrapolationWarning)
    t0 = time.time()
    fc, los, d = float(fc_ghz) * 1e9, bool(int(los)), float(distance)
    m = pg.TCSLModel(scenario, seed=int(seed))
    c = m.generate(d, fc, los=los)
    t = (c.delay - c.delay.min()) * 1e9
    p_db = 10 * np.log10(c.power)
    k = int(np.argmax(c.power))
    pdir = c.directional((360.0, 360.0), (float(hpbw), float(hpbw)), rx_point=(c.aoa[k], c.eoa[k]))
    pdir_db = 10 * np.log10(pdir)
    keep = pdir_db > pdir_db.max() - 40
    # delay spread vs frequency (model median, measured mean)
    T = tcsl.tables()["measured_omni_ds_ns"][scenario]
    st = "LOS" if los else "NLOS"
    fs = np.geomspace(6.75, 142, 9)
    rng = np.random.default_rng(int(seed))
    dd = rng.uniform(40, 200, int(n_drops)) if scenario == "UMi" else rng.uniform(5, 45, int(n_drops))
    med = []
    for f in fs:
        mm = pg.TCSLModel(scenario, seed=int(seed) + 1)
        med.append(np.median([mm.generate(x, f * 1e9, los=los).delay_spread() for x in dd]) * 1e9)
    ds_drops = [pg.TCSLModel(scenario, seed=int(seed) + 2).generate(x, fc, los=los).delay_spread() * 1e9
                for x in dd]
    # loss budget vs distance
    dist = np.geomspace(5, 500 if scenario == "UMi" else 60, 40)
    pl, n_ple, sig = tcsl.ci_path_loss(dist, fc, scenario, los, shadow=False)
    rain = env.rain_loss(fc, float(rain_mmh), dist)
    fol = env.foliage_path_loss(fc, float(foliage_m), 1.0) if float(foliage_m) > 0 else 0.0
    tx = np.array([[0.0, 0.0, 10.0 if scenario == "UMi" else 3.0]])
    if float(person_m) > 0:
        blk = float(env.screen_loss(tx, np.array([d, 0, 1.5]), (d - float(person_m), 0, 0.85), 0.3, 1.7, fc)[0])
    else:
        blk = 0.0
    total = pl + rain + fol + blk
    order = np.argsort(t)
    return dict(
        version=pg.__version__, ms=round((time.time() - t0) * 1e3),
        pl=round(c.pl_db, 1), n=round(n_ple, 2), sigma=round(sig, 2), clusters=c.n_clusters,
        subpaths=int(c.delay.size), lobes=list(c.n_lobes), ds=round(c.delay_spread() * 1e9, 1),
        ds_dir=round(c.delay_spread(pdir) * 1e9, 1), asa=round(c.angular_spread("aoa"), 1),
        scale=round(c.params.get("delay_scale", 1.0), 2), band=c.params["f_ghz"],
        pdp=dict(x=_f(t[order], 2), y=_f(p_db[order] - p_db.max(), 2), cl=[int(v) for v in c.cluster[order]]),
        pdir=dict(x=_f(t[keep], 2), y=_f(pdir_db[keep] - pdir_db.max(), 2)),
        aoa=dict(x=_f(c.aoa, 1), y=_f(t, 2), p=_f(p_db - p_db.max(), 1)),
        freq=_f(fs, 2), ds_med=_f(med, 2), meas_f=T["f_ghz"], meas_ds=T[st],
        ds_cdf=dict(x=_f(np.sort(ds_drops), 2)),
        dist=_f(dist, 2), pl_ci=_f(pl, 2), pl_total=_f(total, 2),
        rain=round(float(env.rain_loss(fc, float(rain_mmh), d)), 2), foliage=round(float(fol), 1), blockage=round(blk, 1),
    )


# ---------------------------------------------------------------------------
# 3.0 module 1: AI/ML datasets with the TR 38.843 evaluation assumptions.
# ---------------------------------------------------------------------------
def _cdf(v):
    v = np.sort(np.asarray(v, float).ravel())
    return _f(v, 2), _f((np.arange(v.size) + 0.5) / max(v.size, 1), 3)


def _m(a, nd=1):
    return [[round(float(v), nd) for v in row] for row in np.asarray(a)]


def ai_dataset(use="csi", n_ue=40, seed=1):
    """Generate a small TR 38.843 dataset in the browser, show what is in it,
    score a non-AI baseline with the study's metric and return the .npz."""
    import base64
    import time
    from propagon import ai
    warnings.simplefilter("ignore")
    t0 = time.time()
    n = int(max(4, min(int(n_ue), 150)))
    seed = int(seed)
    out = dict(use=use, version=pg.__version__)
    if use in ("csi", "csi-prediction"):
        pred = use == "csi-prediction"
        kw = dict(n_snapshots=12, speed_kmh=[30.0, 60.0, 120.0], ports=16, ue_antennas=2) if pred else {}
        d = ai.csi_dataset(n, "prediction" if pred else "compression", seed=seed, **kw)
        H = d["H"]
        h0 = 20 * np.log10(np.abs(H[0, 0, :, 0, :]) + 1e-30)
        out["c1"] = dict(z=_m(h0.T - h0.max()), x=list(range(H.shape[2])), y=list(range(H.shape[4])))
        W = d["W"][:, :, :, :1, :]
        if pred:
            lag = np.arange(H.shape[1])
            per_speed = []
            for v in sorted(set(d["speed_kmh"].tolist())):
                m = d["speed_kmh"] == v
                per_speed.append(dict(name=f"{v:g} km/h", y=_f([ai.sgcs(W[m, k:k + 1], W[m, :1]).mean() for k in lag], 3)))
            out["c2"] = dict(x=_f(lag * 5.0, 1), series=per_speed)
            out["kpi_metric"] = round(float(ai.sgcs(W[:, 4:5], W[:, :1]).mean()), 3)
            out["metric_label"] = "SGCS of 20 ms old CSI (no prediction)"
        else:
            F8, F2 = np.fft.fft(np.eye(8)) / np.sqrt(8), np.fft.fft(np.eye(2)) / np.sqrt(2)
            B = np.kron(F8, np.kron(F2, np.eye(2)))
            Ks, vals = [1, 2, 4, 8, 12, 16, 24, 32], []
            for K in Ks:
                c = W[:, 0] @ B.conj()
                keep = np.argsort(-np.abs(c), axis=-1)[..., :K]
                m = np.zeros_like(c)
                np.put_along_axis(m, keep, np.take_along_axis(c, keep, -1), -1)
                vals.append(float(ai.sgcs(m @ B.T, W[:, 0]).mean()))
            out["c2"] = dict(x=Ks, series=[dict(name="keep K strongest 2-D DFT beams", y=_f(vals, 3))])
            out["kpi_metric"] = round(vals[3], 3)
            out["metric_label"] = "SGCS with 8 of 32 DFT beams"
        out["c3"] = dict(zip(("x", "y"), _cdf(d["snr_db"][:, 0])))
        xy = d["position"][:, 0, :2]
        out["c4"] = dict(x=_f(xy[:, 0], 1), y=_f(xy[:, 1], 1), sector=[int(v) for v in d["sector"]],
                         indoor=[bool(v) for v in d["indoor"]])
        out["kpis"] = dict(shape=list(H.shape), subbands=int(d["W"].shape[2]), los=round(100 * float(d["los"].mean())),
                           indoor=round(100 * float(d["indoor"].mean())), snr=round(float(np.median(d["snr_db"])), 1))
    elif use in ("beam", "beam-temporal"):
        temp = use == "beam-temporal"
        d = ai.beam_dataset(n, "temporal" if temp else "spatial", n_snapshots=15, period=0.08, seed=seed)
        R = d["rsrp_dbm"]
        cfg = d.meta["config"]
        n_az, n_ze = len(cfg["tx_azimuths_deg"]), len(cfg["tx_zeniths_deg"])
        j = int(d["best_pair"][0, 0, 1])
        z = R[0, 0, :, j].reshape(n_ze, n_az)
        out["c1"] = dict(z=_m(z - z.max()), x=_f(cfg["tx_azimuths_deg"], 1), y=_f(cfg["tx_zeniths_deg"], 1))
        if temp:
            t = np.arange(R.shape[1]) * 80.0
            out["c2"] = dict(x=_f(t, 0), series=[dict(name=f"UE {u}", y=[int(v) for v in d["best_tx"][u]]) for u in range(min(4, n))])
            prev = d["best_tx"][:, :-1]
            ok = prev == d["best_tx"][:, 1:]
            out["kpi_metric"] = round(100 * float(ok.mean()), 1)
            out["metric_label"] = "Top-1 when reusing the last best beam (80 ms old)"
        else:
            sizes, top1, diff = [], [], []
            for step in (8, 4, 2, 1):
                sb = np.arange(0, R.shape[2], step)
                sc = np.full(R.shape[::2][:1] + (R.shape[2],), -np.inf)
                sc = np.full((n, R.shape[2]), -np.inf)
                sc[:, sb] = R[:, 0, sb].max(-1)
                m = ai.beam_metrics(sc, R[:, 0])
                sizes.append(len(sb)); top1.append(m["top1"]); diff.append(m["rsrp_diff_db"])
            out["c2"] = dict(x=sizes, series=[dict(name="Top-1 (%)", y=_f(top1, 1)), dict(name="RSRP loss x 10 (dB)", y=_f(np.array(diff) * 10, 1))])
            sb = np.asarray(cfg["set_b"])
            sc = np.full((n, R.shape[2]), -np.inf)
            sc[:, sb] = R[:, 0, sb].max(-1)
            m = ai.beam_metrics(sc, R[:, 0])
            out["kpi_metric"] = m["top1"]
            out["metric_label"] = f"Top-1 of the best Set B beam ({len(sb)} of {R.shape[2]}), %"
        out["c3"] = dict(zip(("x", "y"), _cdf(R.max(axis=(2, 3))[:, 0])))
        xy = d["position"][:, :, :2]
        out["c4"] = dict(x=_f(xy[:, 0, 0], 1), y=_f(xy[:, 0, 1], 1), sector=[int(v) for v in d["sector"]],
                         indoor=[bool(v) for v in d["indoor"]],
                         tracks=[dict(x=_f(xy[u, :, 0], 1), y=_f(xy[u, :, 1], 1)) for u in range(min(n, 12))] if temp else [])
        out["kpis"] = dict(shape=list(R.shape), los=round(100 * float(d["los"].mean())),
                           indoor=round(100 * float(d["indoor"].mean())), snr=round(float(np.median(d["snr_db"])), 1))
    elif use == "positioning":
        n = min(n, 60)
        d = ai.positioning_dataset(n, n_taps=128, seed=seed)
        trp = np.asarray(d.meta["config"]["trp"])
        p = np.abs(d["cir"][:, :, 0]) ** 2
        z = 10 * np.log10(p[0] + 1e-30)
        out["c1"] = dict(z=_m(z - z.max()), x=_f(np.arange(p.shape[-1]) * 10.0, 0), y=list(range(1, 19)))
        b = int(np.argmin(d["toa_ns"][0]))
        out["c2"] = dict(x=_f(np.arange(p.shape[-1]) * 10.0, 0), y=_f(z[b] - z[b].max(), 1),
                         toa=round(float(d["toa_ns"][0, b]), 1), fp=round(float(d["first_path_ns"][0, b]), 1), trp=b + 1)
        w = p.max(-1)
        est = (w[..., None] * trp[None, :, :2]).sum(1) / w.sum(1, keepdims=True)
        err = np.linalg.norm(est - d["position"][:, :2], axis=-1)
        out["c3"] = dict(zip(("x", "y"), _cdf(err)))
        out["c4"] = dict(x=_f(d["position"][:, 0], 1), y=_f(d["position"][:, 1], 1), ex=_f(est[:, 0], 1), ey=_f(est[:, 1], 1),
                         tx=_f(trp[:, 0], 1), ty=_f(trp[:, 1], 1))
        out["kpi_metric"] = round(float(np.percentile(err, 90)), 1)
        out["metric_label"] = "90 % error of a weighted-centroid baseline (m)"
        out["kpis"] = dict(shape=list(d["cir"].shape), los=round(100 * float(d["los"].mean())), indoor=0,
                           snr=round(float(np.median(d["rsrp_dbm"])), 1))
    else:
        raise ValueError("unknown use case")
    raw = d.to_bytes()
    out["mb"] = round(len(raw) / 1e6, 2)
    out["npz"] = base64.b64encode(raw).decode() if len(raw) < 12e6 else ""
    out["summary"] = d.summary()
    out["ms"] = round((time.time() - t0) * 1e3)
    out["n"] = len(d)
    return out


def diff_channel(off_e=5.3, off_n=3.7, bandwidth_mhz=400, eps_true=6.0, steps=240):
    """3.0 module 2 in the browser. The package differentiates the channel with
    PyTorch (propagon.ai.DiffChannel); Pyodide has no PyTorch, so this demo
    holds each path set fixed for a block of steps, as the package does, moves
    every path exactly with its image point (length |rx - image| and 1/L
    spreading follow; the reflection coefficients are frozen within the
    block), adds the paths' delay profiles in power (locate's default) and
    takes the gradient by central finite differences.
    The material curve is the same loss the package's calibrate_materials
    descends with autograd."""
    import time
    from propagon.raytrace import RayTracer
    warnings.simplefilter("ignore")
    t0 = time.time()
    fc, c0 = 28e9, 299792458.0
    sc_map = pg.scene.city_grid(3, 3, block=60, street=20)
    rt = RayTracer(sc_map, max_depth=2, diffraction=False, scattering=False, penetration=False)
    tx = np.array([40.0, -40.0, 10.0])
    true = np.array([35.0, 5.0, 1.5])
    bw = float(np.clip(bandwidth_mhz, 50, 800)) * 1e6
    F = np.linspace(-bw / 2, bw / 2, 128)
    tap_m = c0 / (4 * len(F) * (F[1] - F[0]))

    def paths(rxs):
        p = rt.trace(tx, np.atleast_2d(rxs), fc)
        a = np.where(p.valid, p.a[..., 0, 0], 0)
        L = p.delay * c0
        img = np.atleast_2d(rxs)[:, None, :] + L[..., None] * p.doa
        return a, L, img

    def H_paths(a, L):          # (N, P, F) per path, with the carrier phase
        return a[:, :, None] * np.exp(-2j * np.pi * (fc + F[None, None, :]) * L[:, :, None] / c0)

    def H_from(a, L):
        return H_paths(a, L).sum(1)

    def moved(state, xy):
        a0, L0, img = state
        r = np.c_[xy, np.full(len(xy), 1.5)]
        L = np.linalg.norm(r[:, None, :] - img, axis=-1)
        a = a0 * (L0 / np.where(L > 0, L, 1))
        return model_pdp(np.where(np.abs(a0) > 0, a, 0), L)

    def pdp(H):
        return np.abs(np.fft.ifft(H, n=4 * len(F), axis=-1)) ** 2

    def model_pdp(a, L):        # paths added in power (locate's default, coherent="never")
        return pdp(H_paths(a, L)).sum(1)

    def smooth(x, w):
        if w <= 0:
            return x
        n = x.shape[-1]
        k = np.minimum(np.arange(n), n - np.arange(n)) * tap_m
        g = np.exp(-0.5 * (k / w) ** 2)
        return np.fft.ifft(np.fft.fft(x, axis=-1) * np.fft.fft(g / g.sum())).real

    tgt = pdp(H_from(*paths(true)[:2]))[0]
    tgt = tgt / tgt.sum()

    def loss_P(P, w):
        tot = P.sum(-1, keepdims=True)
        P = smooth(P / np.where(tot > 0, tot, 1), w)
        tg = smooth(tgt, w)
        v = ((P - tg) ** 2).sum(-1) / (tg ** 2).sum()
        return np.where(tot[:, 0] > 0, v, np.nan)

    def loss_at(xy, w):
        a, L, _ = paths(np.c_[xy, np.full(len(xy), 1.5)])
        return loss_P(model_pdp(a, L), w)

    start = true + np.array([float(off_e), float(off_n), 0.0])
    g = np.arange(-12, 12.01, 1.0)
    G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    Lm = loss_at(start[:2] + G, 0.0).reshape(len(g), len(g))
    lmap = np.where(np.isfinite(Lm), np.log10(np.maximum(Lm, 1e-6)), np.nan)
    # grid search with profiles smoothed over 2 m, then descent from the 3 best
    gs = np.arange(-8, 8.01, 2.0)
    C = start[:2] + np.stack(np.meshgrid(gs, gs), -1).reshape(-1, 2)
    lc = loss_at(C, 2.0)
    order = [i for i in np.argsort(np.where(np.isfinite(lc), lc, np.inf)) if np.isfinite(lc[i])][:3]
    X = C[order].copy()
    R = len(X)
    n = int(np.clip(steps, 40, 400))
    block, h, lr = 40, 1e-3, 0.2
    widths = [2.0, 2.0 / 3, 0.0]
    nb = -(-n // block)
    m, v = np.zeros_like(X), np.zeros_like(X)
    tracks, hist = [X.copy()], []
    alive = np.ones(R, bool)
    k = 0
    for b in range(nb):
        w = widths[min(2, b * 3 // nb)]
        a0, L0, img = paths(np.c_[X, np.full(R, 1.5)])
        alive &= (np.abs(a0) > 0).any(-1)
        for _ in range(min(block, n - b * block)):
            k += 1
            d = np.array([[0, 0], [h, 0], [-h, 0], [0, h], [0, -h]])
            pts = (X[:, None, :] + d[None]).reshape(-1, 2)
            st = (np.repeat(a0, 5, 0), np.repeat(L0, 5, 0), np.repeat(img, 5, 0))
            lv = np.nan_to_num(loss_P(moved(st, pts), w), nan=1e3).reshape(R, 5)
            gr = np.c_[lv[:, 1] - lv[:, 2], lv[:, 3] - lv[:, 4]] / (2 * h)
            hist.append(lv[:, 0].copy())
            m = 0.9 * m + 0.1 * gr
            v = 0.999 * v + 0.001 * gr ** 2
            step = lr * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
            X = X - np.where(alive[:, None], step, 0)
            tracks.append(X.copy())
    final = loss_at(X, 0.0)
    final = np.where(np.isfinite(final) & alive, final, np.inf)
    bi = int(np.argmin(final))
    err = float(np.linalg.norm(X[bi] - true[:2]))
    tr = np.array(tracks)[:, bi]
    hist = np.array(hist)
    # material: the calibration loss vs concrete eps_r at 4 known positions
    rxs = np.array([[35, 5, 1.5], [40, 80, 1.5], [0, -40, 1.5], [-40, 40, 1.5]])
    base = rt._eps
    e_lib = complex(base(np.array([0]), fc)[0])
    cur = {}
    rt._eps = lambda mi, f_: np.where(np.atleast_1d(mi) == 0, cur.get("e", e_lib), base(mi, f_))

    def Hmat(er):
        cur["e"] = complex(er, e_lib.imag)
        a, L, _ = paths(rxs)
        return H_from(a, L)
    try:
        Hm = Hmat(float(eps_true))
        scale = np.mean(np.abs(Hm) ** 2)
        sweep = np.linspace(2.0, 12.0, 21)
        ls = np.array([np.mean(np.abs(Hmat(e) - Hm) ** 2) / scale for e in sweep])
        j = int(np.clip(np.argmin(ls), 1, len(sweep) - 2))
        y0, y1, y2 = ls[j - 1:j + 2]
        den = y0 - 2 * y1 + y2
        e_min = float(sweep[j] + (0.5 * (y0 - y2) / den if den > 0 else 0.0) * (sweep[1] - sweep[0]))
        ls_lib = float(np.mean(np.abs(Hmat(e_lib.real) - Hm) ** 2) / scale)
    finally:
        rt._eps = base
    polys = [[_f(bd.footprint[:, 0], 1) + [round(float(bd.footprint[0, 0]), 1)],
              _f(bd.footprint[:, 1], 1) + [round(float(bd.footprint[0, 1]), 1)]] for bd in sc_map.buildings]
    rel = lambda q: _f(np.asarray(q, float) - start[:2], 2)  # noqa: E731
    return dict(version=pg.__version__, ms=round((time.time() - t0) * 1e3), err=round(err, 3),
                found=_f(X[bi], 2), true=_f(true[:2], 1), start=_f(start[:2], 1), tx=_f(tx[:2], 1),
                grid=_f(g, 0), loss_map=[[None if not np.isfinite(q) else round(float(q), 2) for q in row] for row in lmap],
                track=dict(x=_f(tr[:, 0] - start[0], 2), y=_f(tr[:, 1] - start[1], 2)),
                rel_true=rel(true[:2]), rel_found=rel(X[bi]),
                starts=dict(x=_f(C[order][:, 0] - start[0], 1), y=_f(C[order][:, 1] - start[1], 1)),
                hist=[_f(np.log10(np.maximum(hist[:, r], 1e-8)), 3) for r in range(R)],
                finals=[float(f"{f:.3g}") if np.isfinite(f) else None for f in final], best=bi, n_runs=R,
                sweep=_f(sweep, 2), sweep_loss=_f(np.log10(np.maximum(ls, 1e-12)), 3),
                eps_min=round(e_min, 2), eps_lib=round(e_lib.real, 2), eps_true=round(float(eps_true), 2),
                loss_lib=float(f"{ls_lib:.3g}"), polys=polys, rxs=dict(x=_f(rxs[:, 0], 0), y=_f(rxs[:, 1], 0)),
                bw=round(bw / 1e6), res_m=round(c0 / bw, 2), steps=n)


def generative(scenario="UMa", fc_ghz=30.0, n=1500, seed=1, compare=True):
    """3.0 module 3: sample the bundled diffusion models and compare them with the
    TR 38.901 generator (a fresh calibration drop) and, at 6, 30 and 70 GHz, with the
    3GPP calibration curves. The models were trained without 6, 30 and 70 GHz."""
    import time
    from propagon import ai
    from propagon.calibration import PERCENTILES, reference, run_calibration
    from propagon.scenarios.tr38901 import get_scenario
    warnings.simplefilter("ignore")
    fc = float(np.clip(fc_ghz, 2.0, 100.0))
    n = int(np.clip(n, 200, 4000))
    t0 = time.time()
    sm = ai.statistics_model()
    s = sm.sample(scenario, fc, n, seed=int(seed))
    t_model = time.time() - t0
    out = dict(version=pg.__version__, scenario=scenario, fc=fc, n=n, ms_model=round(t_model * 1e3),
               trained=sm.model.meta.get("train_fcs_ghz", []))
    gen = None
    if compare:
        t1 = time.time()
        gen = run_calibration(scenario, fc * 1e9, n_ue=n, seed=int(seed) + 77, release=18)
        out["ms_gen"] = round((time.time() - t1) * 1e3)
    q = np.linspace(0.01, 0.99, 41)       # 1st to 99th percentile
    for k in ("ds", "asa", "coupling_loss", "geometry", "asd", "zsa"):
        row = dict(model=_f(np.quantile(s[k], q), 2))
        if gen is not None:
            g = getattr(gen, k)
            row["gen"] = _f(np.quantile(g, q), 2)
            row["ks"] = round(ai.ks_distance(s[k], g), 3)
        ref = reference(scenario, fc, k) if abs(fc - round(fc)) < 1e-9 else None
        if ref is not None:
            row["gpp"] = _f(ref, 2)
        out[k] = row
    out["q"] = _f(q, 3)
    out["pct"] = _f(PERCENTILES / 100.0, 2)
    # link model: loss against distance for LOS and NLOS, with the TR 38.901 median path loss
    lm = ai.link_model()
    sc = get_scenario("InH-Office-Open" if scenario == "InH" else scenario, 18)
    h_bs, dmax = {"UMa": (25.0, 1000.0), "UMi": (10.0, 500.0), "InH": (3.0, 100.0)}[scenario]
    rng = np.random.default_rng(int(seed))
    d = 10 ** rng.uniform(1, np.log10(dmax), 300)
    dl = np.geomspace(10, dmax, 30)
    link = {}
    for st in ("LOS", "NLOS"):
        r = lm.sample(scenario, fc, d, 1.5 if scenario != "InH" else 1.0, st, seed=int(seed) + 5)
        hut = 1.5 if scenario != "InH" else 1.0
        pl, _ = sc.pathloss(dl, np.sqrt(dl ** 2 + (h_bs - hut) ** 2), h_bs, np.full(len(dl), hut), fc,
                            np.full(len(dl), st == "LOS"))
        link[st] = dict(d=_f(d, 1), loss=_f(r["loss_db"], 1), ds=_f(r["ds"], 1), dl=_f(dl, 1), pl=_f(pl, 1))
    out["link"] = link
    out["ms"] = round((time.time() - t0) * 1e3)
    return out


def neural_map(city_seed=7, tx_kind="rooftop", layout="random", compare=True, seed=1):
    """v2.18 neural radio maps: the bundled network predicts a 256 x 256 m path-gain
    map from the building map; with compare, the ray tracer it learned from traces
    the same map for the error map and timings. The city is generated, and the
    model never saw it (training cities used seeds 0-1279)."""
    import time
    from propagon import ai
    from propagon import scene as S
    from propagon.ai import radiomap as R
    warnings.simplefilter("ignore")
    t0 = time.time()
    m = ai.neural_radio_map()
    cs = int(np.clip(city_seed, 0, 10 ** 6)) + 1_000_000
    if layout == "grid":
        sc = S.city_grid(n_x=3, n_y=3, block=60, street=24, height=(12, 40), seed=cs)
    else:
        sc = R.random_city(seed=cs)
    rng = np.random.default_rng(int(seed))
    tx = None
    for _ in range(200):
        t = R.random_tx(sc, rng)
        if (tx_kind == "rooftop") == (t[2] > 12.5 and R._inside2d(sc, t[None, :2])[0]):
            tx = t
            break
    tx = tx if tx is not None else R.random_tx(sc, rng)
    t_load = time.time() - t0
    p = m.predict(sc, tx)
    out = dict(version=pg.__version__, x=_f(p["x"], 1), y=_f(p["y"], 1), tx=_f(tx, 1),
               ms_net=round((p["t_features"] + p["t_network"]) * 1e3), ms_load=round(t_load * 1e3),
               n_buildings=len(sc.buildings), info={k: v for k, v in m.info.items() if k != "evaluation"},
               eval=m.info.get("evaluation", {}))

    def grid(z, nd=1):
        return [[None if not np.isfinite(v) else round(float(v), nd) for v in row] for row in z]
    g_nn = np.where(p["no_path"], np.nan, p["gain_db"])
    out["g_nn"] = grid(g_nn)
    out["p_path"] = grid(p["p_path"], 2)
    out["polys"] = [[_f(bd.footprint[:, 0], 1) + [round(float(bd.footprint[0, 0]), 1)],
                     _f(bd.footprint[:, 1], 1) + [round(float(bd.footprint[0, 1]), 1)]] for bd in sc.buildings]
    if compare:
        t1 = time.time()
        _, g_rt = R.traced_excess(sc, tx, p["x"], p["y"], m.fc)
        out["ms_rt"] = round((time.time() - t1) * 1e3)
        out["g_rt"] = grid(g_rt)
        ok = np.isfinite(g_rt)
        los = p["features"][..., 2] > 0.5
        e = p["gain_db"] - g_rt
        out["err"] = grid(np.where(ok, e, np.nan))
        for nm, k in (("all", ok), ("los", ok & los), ("nlos", ok & ~los)):
            out["rmse_" + nm] = round(float(np.sqrt(np.mean(e[k] ** 2))), 1) if k.any() else None
            out["med_" + nm] = round(float(np.median(np.abs(e[k]))), 1) if k.any() else None
        outdoor = np.isfinite(p["gain_db"])
        nop = ~ok & outdoor
        out["nopath_share"] = round(float(nop.sum() / max(outdoor.sum(), 1)), 3)
        out["nopath_found"] = round(float(p["no_path"][nop].mean()), 2) if nop.any() else None
        d = np.hypot(*(np.meshgrid(p["x"], p["y"]) - tx[:2, None, None]))
        sel = ok & (np.arange(ok.size).reshape(ok.shape) % 3 == 0)
        out["scatter"] = dict(d=_f(d[sel], 1), rt=_f(g_rt[sel], 1), nn=_f(p["gain_db"][sel], 1),
                              los=[bool(v) for v in los[sel]])
    out["ms"] = round((time.time() - t0) * 1e3)
    return out


def csi_ai(task="compression", n_ue=200, speed_kmh=30.0, seed=1):
    """v2.24 CSI compression and prediction (TR 38.843): the enhanced Type II
    codebook against the bundled two-sided AI models (SGCS against payload), or
    the nearest historical CSI and a Wiener filter against the AI predictor,
    with the company results of the TR 38.843 workbooks."""
    import time
    from propagon import ai
    from propagon.ai import csi as C
    warnings.simplefilter("ignore")
    t0 = time.time()
    models = C.csi_models()
    out = dict(version=pg.__version__, task=task)
    if task == "compression":
        n = int(np.clip(n_ue, 50, 600))
        w = C.layer1(ai.csi_dataset(n, seed=int(seed) + 70_000))
        t_data = time.time() - t0
        ev = C.evaluate_compression(w, {k: models[k] for k in "XYZ"})
        cmp_ = C.compare_38843(ev)
        q = np.linspace(0.01, 0.99, 41)
        cdf = {}
        for k in "XYZ":
            m = models[k]
            s_ai = C.sgcs_subband(m(w), w).mean(1)
            lo, hi = C.PAYLOAD_RANGES[k]
            best = max([e for e in ev["etype2"] if e["bits"] <= m.payload], key=lambda e: e["sgcs"])
            wh, _ = C.etype2(w, best["param_combination"])
            s_et = C.sgcs_subband(wh, w).mean(1)
            cdf[k] = dict(ai=_f(np.quantile(s_ai, q), 3), et=_f(np.quantile(s_et, q), 3), pc=best["param_combination"],
                          et_bits=best["bits"], ai_bits=m.payload)
        out.update(etype2=ev["etype2"], ai=ev["ai"], cdf=cdf, q=_f(q, 3), n=n, ms_data=round(t_data * 1e3),
                   companies={k: dict(bench=v["companies_benchmark"], gain=v["companies_gain"])
                              for k, v in cmp_["compression"].items()})
    else:
        sp = float(speed_kmh)
        n = int(np.clip(n_ue, 10, 30))
        ds = ai.csi_dataset(n, purpose="prediction", speed_kmh=sp, seed=int(seed) + 80_000)
        past, fut = C.prediction_windows(ds)
        t_data = time.time() - t0
        r = C.evaluate_prediction(past, fut, models["predictor"], speed_kmh=sp)
        cmp_ = C.compare_38843(None, {sp: r})["prediction"].get(sp)
        # one channel coefficient over time: the strongest beam-delay tap of the first UE
        a = np.asarray(models["predictor"].info["wiener"][min(models["predictor"].info["wiener"],
                                                              key=lambda k: abs(float(k) - sp))])
        a = a[:, 0] + 1j * a[:, 1]
        Hs = C.subband_channel(ds["H"][:1])[0]                        # (T, S, rx, P)
        T = Hs.shape[0]
        win = np.stack([Hs[t:t + 4] for t in range(T - 4)])
        tgt = Hs[4:]
        pa, pw, pn = models["predictor"](win), C.predict_wiener(win, a), win[:, -1]
        k = np.unravel_index(np.argmax(np.abs(tgt[0])), tgt[0].shape)
        sel = lambda x: x[(slice(None),) + k]  # noqa: E731
        ts = np.arange(4, T) * 5.0
        sc = np.abs(sel(tgt)).max()
        out.update(r=r, n=n, speed=sp, ms_data=round(t_data * 1e3), companies=cmp_,
                   trace=dict(t=_f(ts, 1), true_re=_f(sel(tgt).real / sc, 3), ai_re=_f(sel(pa).real / sc, 3),
                              wiener_re=_f(sel(pw).real / sc, 3), nearest_re=_f(sel(pn).real / sc, 3)))
    out["ms"] = round((time.time() - t0) * 1e3)
    return out


def gpu_raytrace(blocks=6, sites=3, res=28, max_depth=2, diffraction=True, compare=True, seed=1):
    """2.4 ray-tracing engine: the same city traced with the 2.3 brute-force tests and
    the 2.4 BVH engine (same paths, timing), then all sites in one trace_many call
    for a best-server map."""
    import time
    from propagon import scene as S
    from propagon.raytrace import RayTracer
    warnings.simplefilter("ignore")
    nb = int(np.clip(blocks, 2, 10))
    ns = int(np.clip(sites, 1, 6))
    n = int(np.clip(res, 12, 40))
    sc = S.city_grid(nb, nb, block=60.0, street=20.0, seed=int(seed))
    half = nb * 80.0 / 2
    x = np.linspace(-half + 5, half - 5, n)
    X, Y = np.meshgrid(x, x)
    pts = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 1.5)]
    out_m = sc.inside(pts) < 0
    rx = pts[out_m]
    # sites on street crossings, 25 m masts, spread over the city
    cross = -half + 80.0 * np.arange(1, nb) - 10.0
    rng = np.random.default_rng(int(seed))
    cx, cy = np.meshgrid(cross, cross)
    cand = np.c_[cx.ravel(), cy.ravel()]
    pick = [len(cand) // 2]
    while len(pick) < min(ns, len(cand)):      # farthest-point choice
        d = np.min(np.linalg.norm(cand[:, None] - cand[pick][None], axis=-1), axis=1)
        pick.append(int(np.argmax(d + 1e-6 * rng.random(len(d)))))
    txs = np.c_[cand[pick], np.full(len(pick), 25.0)]
    fc = 3.5e9
    kw = dict(max_depth=int(max_depth), diffraction=bool(diffraction), n_rays=4000)
    out = dict(version=pg.__version__, triangles=int(len(sc.triangles()) if hasattr(sc, "triangles") else 0),
               n_rx=int(len(rx)), n_sites=int(len(txs)))
    rt = RayTracer(sc, engine="bvh", **kw)
    out["triangles"] = int(len(rt.tris))
    t0 = time.perf_counter()
    p_bvh = rt.trace(txs[0], rx, fc)
    out["ms_bvh"] = round(1e3 * (time.perf_counter() - t0))
    if compare:
        rb = RayTracer(sc, engine="brute", **kw)
        t0 = time.perf_counter()
        p_br = rb.trace(txs[0], rx, fc)
        out["ms_brute"] = round(1e3 * (time.perf_counter() - t0))
        ga, gb = p_bvh.gain_db(), p_br.gain_db()
        ok = np.isfinite(ga) & np.isfinite(gb)
        out["same_paths"] = bool(np.array_equal(p_bvh.n_paths, p_br.n_paths))
        out["max_diff_db"] = float(f"{np.max(np.abs(ga[ok] - gb[ok])) if ok.any() else 0.0:.2g}")
        out["pair"] = dict(old=_f(gb[ok], 2), new=_f(ga[ok], 2))
    t0 = time.perf_counter()
    allp = rt.trace_many(txs, rx, fc)
    out["ms_many"] = round(1e3 * (time.perf_counter() - t0))
    G = np.array([q.gain_db() for q in allp])                  # (sites, rx)
    best = np.max(np.where(np.isfinite(G), G, -np.inf), axis=0)
    srv = np.argmax(np.where(np.isfinite(G), G, -np.inf), axis=0)
    covd = np.isfinite(best)
    gmap = np.full(X.size, np.nan); smap = np.full(X.size, np.nan)
    gmap[np.nonzero(out_m)[0][covd]] = best[covd]
    smap[np.nonzero(out_m)[0][covd]] = srv[covd] + 1
    gm = lambda a: [[None if not np.isfinite(v) else round(float(v), 1) for v in row] for row in a.reshape(n, n)]
    out.update(x=_f(x, 1), y=_f(x, 1), gain=gm(gmap), server=gm(smap), tx=[_f(t, 1) for t in txs],
               paths=int(sum(int(q.n_paths.sum()) for q in allp)),
               covered_pct=round(100 * float(covd.mean()), 1),
               median_db=round(float(np.median(best[covd])), 1) if covd.any() else None,
               per_site=[int(np.sum(srv[covd] == k)) for k in range(len(txs))])
    out["polys"] = [[_f(np.append(b.footprint[:, 0], b.footprint[0, 0]), 1),
                     _f(np.append(b.footprint[:, 1], b.footprint[0, 1]), 1)] for b in sc.buildings]
    # CDF of best-server gain
    if covd.any():
        q = np.linspace(0, 1, 41)
        out["cdf"] = dict(q=_f(q, 3), g=_f(np.quantile(best[covd], q), 1))
    return out


def radio_maps(beams=16, fc_ghz=3.5, cell=5.0, users=40, min_sinr=0.0, max_sinr=30.0, max_dist=150.0, seed=1):
    """2.7 radio maps 2.0: a street map with a beam sweep (best beam per point),
    a map on a vertical plane beside a facade, a CDF against a single element,
    and users drawn from the map by SINR and distance."""
    import time
    from propagon import radiomap as rm
    from propagon.coverage import Site
    from propagon.raytrace import RayTracer
    warnings.simplefilter("ignore")
    sc = pg.city_grid(3, 3, seed=2)                      # streets along x, y = +-40
    fc = float(fc_ghz) * 1e9
    ant = pg.AntennaArray(4, 8, element="3gpp")
    sites = [Site([0.0, 40.0, 25.0], power_dbm=43, antenna=ant, azimuth_deg=-90, downtilt_deg=6),
             Site([-40.0, -40.0, 22.0], power_dbm=43, antenna=ant, azimuth_deg=45, downtilt_deg=6)]
    nb = int(beams)
    books = []
    for s in sites:
        o = (s.azimuth_deg, s.downtilt_deg, 0.0)
        books.append(None if nb <= 1 else rm.dft_codebook(ant, fc, n_az=nb // 2 if nb >= 4 else nb, n_el=2 if nb >= 4 else 1,
                                                          az_range=(-60, 60), el_range=(-25, -5), orientation=o))
    rt = RayTracer(sc, max_depth=2, n_rays=6000)
    n = int(np.clip(round(230 / float(cell)), 20, 70))
    x = np.linspace(-115, 115, n)
    street = rm.ground(x, x, 1.5, sc)
    t0 = time.perf_counter()
    m = rm.radio_map(sites, street, fc, tracer=rt, precoders=books)
    ms_map = round(1e3 * (time.perf_counter() - t0))
    single = rm.radio_map(sites, street, fc, tracer=rt)
    wall = rm.plane([0, 30.5, 15], (60, 30), max(1.0, float(cell) / 2), normal=(0, 1, 0), scene=sc)
    mw = rm.radio_map(sites[:1], wall, fc, tracer=rt, precoders=books[:1])
    rss = m.metric("rss")
    serve = m.tx_association("rss")
    beam = np.take_along_axis(m.best_beam, np.maximum(serve, 0)[None], 0)[0]
    beam_code = np.where(serve >= 0, serve * max(1, nb) + beam, np.nan).astype(float)
    try:
        smp = m.sample_positions(int(np.clip(users, 1, 300)), metric="sinr", min_val=float(min_sinr), max_val=float(max_sinr),
                                 max_dist=float(max_dist), seed=int(seed))
        up = dict(x=_f(smp["positions"][:, 0], 1), y=_f(smp["positions"][:, 1], 1), v=_f(smp["value"], 1),
                  tx=[int(t) for t in smp["tx"]])
    except ValueError:
        up = None

    def grid(v):
        g = street.grid(v)
        return [[None if not np.isfinite(q) else round(float(q), 1) for q in row] for row in g]

    def cdf(v):
        v = v[street.valid & np.isfinite(v)]
        if not len(v):
            return dict(x=[], y=[])
        q = np.linspace(0, 1, 101)
        return dict(x=_f(np.quantile(v, q), 2), y=_f(q, 3))
    gw = wall.grid(mw.metric("rss"))
    return dict(version=pg.__version__, n=n, x=_f(x, 1), y=_f(x, 1), rss=grid(rss), sinr=grid(m.metric("sinr")),
                beam=[[None if not np.isfinite(q) else int(q) for q in row] for row in street.grid(beam_code)],
                n_beams=max(1, nb), sites=[_f(s.position, 1) for s in sites], ms_map=ms_map, points=int(street.valid.sum()),
                cov=round(100 * m.coverage("rss", -90), 1), cov_single=round(100 * single.coverage("rss", -90), 1),
                sinr_med=round(float(np.nanmedian(np.where(np.isfinite(m.metric('sinr')), m.metric('sinr'), np.nan))), 1),
                cdf=cdf(rss), cdf_single=cdf(single.metric("rss")), users=up,
                wall=dict(u=_f(wall.u, 1), z=_f(wall.v + 15, 1),
                          g=[[None if not np.isfinite(q) else round(float(q), 1) for q in row] for row in gw]),
                polys=[[_f(np.append(b.footprint[:, 0], b.footprint[0, 0]), 1),
                        _f(np.append(b.footprint[:, 1], b.footprint[0, 1]), 1)] for b in sc.buildings])


def moving_scene(vehicles=6, speed_kmh=40.0, user_kmh=5.0, fc_ghz=28.0, duration_ms=10.0, mixed=False, seed=3):
    """2.6 moving scenes: vehicles drive along the streets of a small city, a
    roadside unit serves a walking user. Doppler of every path, the channel over
    time from one trace (Doppler) against re-tracing the moving scene, and the
    Doppler spectrum."""
    import time
    from propagon import objects as O
    from propagon.raytrace import KIND_NAMES, RayTracer
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(int(seed))
    sc = pg.city_grid(3, 3, seed=2)                       # streets along x, y = +-40
    fc = float(fc_ghz) * 1e9
    v = float(speed_kmh) / 3.6
    makes = (O.car, O.car, O.van, O.bus, O.truck)
    k = 0
    tries = 0
    while k < int(np.clip(vehicles, 0, 12)) and tries < 500:
        tries += 1
        along_x = rng.random() < 0.5
        lane = float(rng.choice([-40.0, 40.0])) + float(rng.choice([-1, 1])) * 3.0
        u = float(rng.uniform(-105, 105))
        east = rng.random() < 0.5
        heading = (0.0 if east else 180.0) + (0.0 if along_x else 90.0)
        o = makes[int(rng.integers(len(makes)))](name=f"vehicle {k + 1}", position=(u, lane, 0) if along_x else (lane, u, 0),
                                                 orientation=(heading, 0, 0),
                                                 velocity=v * np.array([np.cos(np.radians(heading)), np.sin(np.radians(heading)), 0.0]))
        if np.any(sc.inside(o.world_triangles().reshape(-1, 3) + [0, 0, 0.01]) >= 0):
            continue
        if any(np.linalg.norm(o.position[:2] - q.position[:2]) < 14 for q in sc.objects.values()):
            continue
        if np.linalg.norm(o.position[:2] - [20.0, -48.0]) < 9 or np.linalg.norm(o.position[:2] - [-100.0, -32.0]) < 9:
            continue
        sc.add_object(o)
        k += 1
    tx = np.array([-100.0, -32.0, 6.0])                   # roadside unit on a lamp post
    rx = np.array([[20.0, -48.0, 1.5]])                   # pedestrian on the sidewalk
    v_rx = np.array([float(user_kmh) / 3.6, 0.0, 0.0])
    rt = RayTracer(sc, max_depth=2, n_rays=6000, mixed=bool(mixed))
    t0 = time.perf_counter()
    p = rt.trace(tx, rx, fc, rx_velocity=v_rx)
    ms_trace = round(1e3 * (time.perf_counter() - t0))
    val = p.valid[0]
    from propagon.raytrace import path_doppler
    touch = path_doppler(p.tx, p.points, p.interactions, p.dod, p.doa, p.valid, p.fc, np.zeros(3), np.zeros(3),
                         list(sc.objects.values()))[0, val]
    g = 10 * np.log10(np.maximum(p.path_gain()[0, val], 1e-30))
    fd, tau, kind = p.doppler[0, val], p.delay[0, val] * 1e9, p.kind[0, val]
    groups = {}
    for i in range(len(fd)):
        name = "off a vehicle" if abs(touch[i]) > 1e-9 else KIND_NAMES[int(kind[i])]
        gr = groups.setdefault(name, dict(x=[], y=[], g=[]))
        gr["x"].append(round(float(tau[i]), 2)); gr["y"].append(round(float(fd[i]), 2)); gr["g"].append(round(float(g[i]), 1))
    # channel over time: one trace + Doppler, against re-tracing
    T = float(np.clip(duration_ms, 1, 200)) * 1e-3
    ts = np.linspace(0, T, 81)
    ch = p.to_channel(times=ts)[0]
    h = ch.coeff[:, 0, 0].sum(-1)
    ts_rt = np.linspace(0, T, 5 if mixed else 9)
    t0 = time.perf_counter()
    ser = rt.trace_series(tx, rx, fc, ts_rt, rx_velocity=v_rx)
    ms_series = round(1e3 * (time.perf_counter() - t0))
    h_rt = np.array([s.to_channel()[0].coeff[0, 0, 0].sum() if s.valid[0].any() else 0j for s in ser])
    h_dop = ch.coeff[:, 0, 0].sum(-1)[np.searchsorted(ts, ts_rt).clip(0, len(ts) - 1)]
    err = float(np.max(np.abs(h_dop - h_rt) / np.maximum(np.abs(h_rt), 1e-30))) if len(h_rt) else None
    # Doppler spectrum: power per Doppler bin
    pw = p.path_gain()[0, val]
    fmax = float(max(np.abs(fd).max(initial=1.0), 1.0))
    edges = np.linspace(-fmax * 1.05, fmax * 1.05, 61)
    spec = np.histogram(fd, edges, weights=pw)[0]
    spec_db = np.where(spec > 0, 10 * np.log10(np.maximum(spec, 1e-30)), np.nan)
    # top view: building outlines, vehicles, the strongest paths
    def ring(fp):
        fp = np.asarray(fp)
        return list(np.append(fp[:, 0], fp[0, 0])), list(np.append(fp[:, 1], fp[0, 1]))
    bx, by = [], []
    for b in sc.buildings:
        x, y = ring(b.footprint); bx += [*x, None]; by += [*y, None]
    vx, vy, ax, ay = [], [], [], []
    for o in sc.objects.values():
        x, y = ring(o.world_footprint()); vx += [*x, None]; vy += [*y, None]
        q = o.position[:2]; e = q + o.velocity[:2] * 2.0
        ax += [float(q[0]), float(e[0]), None]; ay += [float(q[1]), float(e[1]), None]
    order = np.argsort(-pw)[:12]
    px, py = [], []
    pts = p.points[0, val]
    for i in order:
        chain = [tx[:2]] + [q[:2] for q in pts[i] if np.all(np.isfinite(q))] + [rx[0, :2]]
        px += [float(c[0]) for c in chain] + [None]; py += [float(c[1]) for c in chain] + [None]
    r = lambda a: [None if a_ is None else round(float(a_), 2) for a_ in a]   # noqa: E731
    return dict(version=pg.__version__, n_vehicles=len(sc.objects), n_paths=int(val.sum()),
                n_vehicle_paths=int((np.abs(touch) > 1e-9).sum()), fmax=round(float(np.abs(fd).max(initial=0)), 1),
                ms_trace=ms_trace, ms_series=ms_series, n_series=len(ts_rt), err=None if err is None else float(f"{err:.2g}"),
                groups=groups, t=_f(ts * 1e3, 3), h_db=_f(20 * np.log10(np.maximum(np.abs(h), 1e-30)), 2),
                n_rt=[int(q.valid[0].sum()) for q in ser], t_rt=_f(ts_rt * 1e3, 3), h_rt_db=_f(20 * np.log10(np.maximum(np.abs(h_rt), 1e-30)), 2),
                spec_f=_f((0.5 * (edges[1:] + edges[:-1]))[spec > 0], 1), spec_db=_f(spec_db[spec > 0], 1),
                bx=r(bx), by=r(by), vx=r(vx), vy=r(vy), ax=r(ax), ay=r(ay), px=r(px), py=r(py),
                tx=_f(tx, 1), rx=_f(rx[0], 1), user_v=_f(v_rx, 2), lam_cm=round(100 * 299792458.0 / fc, 2))


def interaction_physics(refraction=True, mixed=True, scattering=False, pattern="directive", alpha_r=4.0,
                        alpha_i=4.0, lambda_=0.75, xpd=0.0, res=22, seed=1):
    """2.5 interaction physics: the same street grid traced with the 2.4 physics and
    with refraction through walls, reflections mixed with diffraction (and
    scattering), plus the chosen diffuse-scattering pattern."""
    import time
    from propagon import scene as S
    from propagon.raytrace import RayTracer
    from propagon.scattering import BackscatteringPattern, DirectivePattern, LambertianPattern
    warnings.simplefilter("ignore")
    n = int(np.clip(res, 12, 40))
    sc = S.city_grid(3, 3, block=60.0, street=20.0, seed=int(seed))
    x = np.linspace(-115, 115, n)
    X, Y = np.meshgrid(x, x)
    pts = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 1.5)]
    indoor = sc.inside(pts) >= 0
    tx = np.array([0.0, 40.0, 20.0])
    fc = 3.5e9
    pat = {"lambertian": LambertianPattern(), "directive": DirectivePattern(float(alpha_r)),
           "backscattering": BackscatteringPattern(float(alpha_r), float(alpha_i), float(lambda_))}[pattern]
    out = dict(version=pg.__version__, n=n, x=_f(x, 1), y=_f(x, 1), tx=_f(tx, 1))
    t0 = time.perf_counter()
    base = RayTracer(sc, max_depth=2, n_rays=4000).trace(tx, pts[~indoor], fc)
    out["ms_base"] = round(1e3 * (time.perf_counter() - t0))
    kw = dict(max_depth=2, n_rays=4000, refraction=bool(refraction), mixed=bool(mixed), wall_model="slab",
              scattering=bool(scattering), scattering_pattern=pat, scattering_xpd=float(xpd), max_tiles=60)
    t0 = time.perf_counter()
    rt = RayTracer(sc, **kw)
    new = rt.trace(tx, pts if refraction else pts[~indoor], fc)
    out["ms_new"] = round(1e3 * (time.perf_counter() - t0))

    def grid(p, sel):
        g = np.full(X.size, np.nan)
        g[np.nonzero(sel)[0]] = p.gain_db()
        return [[None if not np.isfinite(v) else round(float(v), 1) for v in row] for row in g.reshape(n, n)]
    out["g_base"] = grid(base, ~indoor)
    sel_new = np.ones(X.size, bool) if refraction else ~indoor
    out["g_new"] = grid(new, sel_new)
    gb, gn = base.gain_db(), new.gain_db()
    out_new = gn if not refraction else gn[~indoor]
    stats = lambda g: (round(100 * float(np.isfinite(g).mean()), 1), round(float(np.median(g[np.isfinite(g)])), 1) if np.isfinite(g).any() else None)  # noqa: E731
    out["base_cov"], out["base_med"] = stats(gb)
    out["new_cov"], out["new_med"] = stats(out_new)
    if refraction:
        out["indoor_cov"], out["indoor_med"] = stats(gn[indoor])
    v = new.valid
    ni = (new.interactions > 0).sum(-1)
    out["n_mixed"] = int((v & (ni > 1) & (new.kind != 1)).sum())
    out["n_trans"] = int((v & (new.transmissions > 0)).sum())
    out["n_scat"] = int((v & (new.kind == 4)).sum())
    out["n_paths_base"], out["n_paths_new"] = int(base.valid.sum()), int(v.sum())
    # power by path type, all receivers
    pw = (np.abs(new.a[..., 0]) ** 2).sum(-1) * v
    groups = {"LOS": v & (new.kind == 0), "reflection": v & (new.kind == 1) & (new.transmissions == 0),
              "through walls": v & (new.transmissions > 0),
              "diffraction": v & (new.kind == 2) & (ni == 1), "reflection + diffraction": v & (new.kind == 2) & (ni > 1),
              "scattering": v & (new.kind == 4) & (ni == 1), "reflection + scattering": v & (new.kind == 4) & (ni > 1)}
    tot = pw.sum()
    out["share"] = {k: round(100 * float(pw[m].sum() / tot), 2) if tot > 0 else 0.0 for k, m in groups.items()}
    out["counts"] = {k: int(m.sum()) for k, m in groups.items()}
    # pattern cut in the plane of incidence, 45 degrees incidence
    th = np.radians(np.linspace(-89, 89, 90))
    ks = np.c_[np.sin(th), np.zeros_like(th), np.cos(th)]
    t = np.radians(45.0)
    ki = np.tile([np.sin(t), 0.0, -np.cos(t)], (len(th), 1))
    nn = np.tile([0.0, 0.0, 1.0], (len(th), 1))
    out["cut"] = dict(theta=_f(np.degrees(th), 1), f=_f(pat(ki, ks, nn), 4), lam=_f(LambertianPattern()(ki, ks, nn), 4),
                      name=repr(pat))
    out["polys"] = [[_f(np.append(b.footprint[:, 0], b.footprint[0, 0]), 1),
                     _f(np.append(b.footprint[:, 1], b.footprint[0, 1]), 1)] for b in sc.buildings]
    return out


# ---------------------------------------------------------------------------
# Web app (2.0 module 8): build a setup by pointing and clicking, run it, and
# download the setup file and the results (JSON, CSV, ns-3 Q-D traces).
# ---------------------------------------------------------------------------
APP_SCENES = {
    "city": {"city_grid": {"n_x": 3, "n_y": 3, "block": 60, "street": 20}},
    "chicago": {"geojson": "data/chicago_south_loop.geojson", "center": list(HOME), "radius_m": 160},
}


def app_scene(scene="city"):
    """Building outlines and extent of an app scene (or of a setup's [scene])."""
    import json as _j
    from propagon import config as pc
    s = APP_SCENES.get(scene) if isinstance(scene, str) and scene in APP_SCENES else _j.loads(scene)
    sc = pc._scene({"scene": s}, "/home/pyodide")
    polys, hs = [], []
    for b in sc.buildings:
        f = np.asarray(b.footprint, float)
        polys.append([_f(np.append(f[:, 0], f[0, 0]), 1), _f(np.append(f[:, 1], f[0, 1]), 1)])
        hs.append(round(float(b.height), 1))
    allx = np.concatenate([np.asarray(p[0]) for p in polys]) if polys else np.array([-100.0, 100.0])
    ally = np.concatenate([np.asarray(p[1]) for p in polys]) if polys else np.array([-100.0, 100.0])
    return dict(polys=polys, heights=hs, scene=s, extent=[float(allx.min()) - 10, float(allx.max()) + 10,
                                                          float(ally.min()) - 10, float(ally.max()) + 10])


def app_toml(setup):
    import json as _j
    from propagon import config as pc
    cfg = pc.load_config(_j.loads(setup))
    return dict(toml=pc.to_toml(cfg))


def app_parse(text, name="setup.toml"):
    """Read an uploaded setup (TOML, JSON or YAML) into the app's form."""
    from propagon import config as pc
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    cfg = pc.validate(pc._parse(text, ext))
    return dict(setup=cfg)


def app_run(setup):
    """Run a setup and return link results, maps and a zip of the outputs."""
    import base64
    import io
    import json as _j
    import shutil
    import time
    import zipfile
    from propagon import config as pc
    warnings.simplefilter("ignore")
    t0 = time.time()
    cfg = pc.load_config(_j.loads(setup))
    out = "/tmp/propagon-app"
    shutil.rmtree(out, ignore_errors=True)
    cfg["output"]["dir"] = out
    res = pc.run_config(cfg, base_dir="/home/pyodide")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in res["files"]:
            z.write(f, "propagon-results/" + f[len(out) + 1:])
    r = dict(version=pg.__version__, ms=round((time.time() - t0) * 1e3), summary=res["summary"],
             toml=pc.to_toml(res["config"]), zip=base64.b64encode(buf.getvalue()).decode(),
             files=[f[len(out) + 1:] for f in res["files"]])
    links = []
    for k, p in enumerate(res.get("paths", [])):
        for i in range(p.n_rx):
            v = p.valid[i]
            g = p.path_gain()[i, v]
            ok = g > 0
            links.append(dict(tx=k, rx=i, delay=_f((p.delay[i, v][ok] - p.delay[i, v][ok].min()) * 1e9 if ok.any() else [], 2),
                              power=_f(10 * np.log10(g[ok]) if ok.any() else [], 2)))
    for k, c in enumerate(res.get("channels") or []):
        P = np.abs(c.coeff[0, 0, 0]) ** 2
        links.append(dict(tx=0, rx=k, delay=_f((c.delays[0] - c.delays[0].min()) * 1e9, 2),
                          power=_f(10 * np.log10(np.maximum(P, 1e-30)), 2)))
    r["links"] = links
    cov = res.get("coverage")
    if cov is not None:
        z = np.where(np.isfinite(cov.best_rx_dbm), cov.best_rx_dbm, np.nan)
        r["coverage"] = dict(x=_f(cov.x, 1), y=_f(cov.y, 1),
                             z=[[None if not np.isfinite(v) else round(float(v), 1) for v in row] for row in z])
    return r


# --------------------------------------------------------------------------- #
# 2.8 gradients through the ray tracer: live finite-difference check
# --------------------------------------------------------------------------- #
GD_FC = 3.5e9
GD_TX = [0.0, 40.0, 25.0]
GD_RX = [[-100.0, 38.0, 1.5], [-70.0, 44.0, 1.5], [-20.0, 36.0, 1.5], [15.0, 45.0, 1.5], [60.0, 42.0, 1.5],
         [95.0, 37.0, 1.5], [40.0, 90.0, 1.5], [38.4, 3.1, 1.5], [44.0, -70.0, 1.5], [-41.3, 80.7, 1.5],
         [-36.0, -10.0, 1.5], [41.7, 38.6, 1.5]]


def gd_tracer():
    from propagon.raytrace import RayTracer
    return RayTracer(pg.city_grid(3, 3, seed=2), max_depth=2)


def gradients_check(param="tx_z", step=1e-4):
    """Finite differences of each receiver's path gain (dB) with the NumPy ray
    tracer, for comparison with the PyTorch gradients of DiffTracer (computed
    with the same scene in tools/build_gradients_demo.py)."""
    import dataclasses
    import time
    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    rt = gd_tracer()
    sc = rt.scene
    tx = np.array(GD_TX)
    rx = np.array(GD_RX)
    h = float(step)

    def gains(tx_, rx_):
        return rt.trace(tx_, rx_, GD_FC).gain_db()

    def with_material(d_eps=0.0, d_sigma=0.0):
        m0 = sc.materials[0]
        eps = m0.permittivity(GD_FC, warn=False)
        e_r, sig = eps.real + d_eps, -eps.imag * 2 * np.pi * GD_FC * 8.8541878128e-12 + d_sigma
        sc.materials[0] = dataclasses.replace(m0, a=e_r, b=0.0, c=sig, d=0.0, bands=())   # constant over frequency
        g = gains(tx, rx)
        sc.materials[0] = m0
        return g

    if param == "tx_z":
        e = np.array([0.0, 0.0, h])
        d = (gains(tx + e, rx) - gains(tx - e, rx)) / (2 * h)
    elif param == "rx_x":
        e = np.zeros_like(rx)
        e[:, 0] = h
        d = (gains(tx, rx + e) - gains(tx, rx - e)) / (2 * h)
    elif param == "eps_r":
        d = (with_material(d_eps=h) - with_material(d_eps=-h)) / (2 * h)
    else:
        d = (with_material(d_sigma=h) - with_material(d_sigma=-h)) / (2 * h)
    g0 = gains(tx, rx)
    return dict(param=param, step=h, fd=[float(f"{v:.6g}") if np.isfinite(v) else None for v in d],
                gain_db=[round(float(v), 3) if np.isfinite(v) else None for v in g0],
                ms=round((time.perf_counter() - t0) * 1000), version=pg.__version__,
                rx=_f(rx[:, 0], 0), ry=_f(rx[:, 1], 0))


# --------------------------------------------------------------------------- #
# 2.9 scene files, 3D viewer and radar targets                                 #
# --------------------------------------------------------------------------- #

def _sv_city(vehicles=True):
    sc = pg.city_grid(3, 3, seed=2, material="itu-concrete")          # streets along x, y = +-40
    if vehicles:
        sc.add_object(pg.objects.car(name="car", position=(15.0, -38.0, 0.0), velocity=(13.9, 0.0, 0.0)))
        sc.add_object(pg.objects.bus(name="bus", position=(-40.0, 10.0, 0.0), orientation=(90.0, 0, 0)))
        sc.add_object(pg.objects.van(name="van", position=(43.0, -10.0, 0.0), orientation=(-90.0, 0, 0)))
    return sc


def _mesh_edge_count(scene):
    from propagon.raytrace import _build_edges
    return _build_edges(scene).length


def scene_viewer(fmt="xml", fc_ghz=28.0, max_depth=2, radio_map=True, vehicles=True, rx_index=-1):
    """2.9: write a city with vehicles as a scene file (Mitsuba XML or glTF),
    read it back, trace it, and return what the 3D viewer draws."""
    import os
    import tempfile
    import time
    from propagon import radiomap as rm
    from propagon import sceneio, viewer
    warnings.simplefilter("ignore")
    fc = float(fc_ghz) * 1e9
    city = _sv_city(bool(vehicles))
    d = tempfile.mkdtemp()
    t0 = time.perf_counter()
    path = os.path.join(d, "city", "scene.xml") if fmt == "xml" else os.path.join(d, "city." + fmt)
    out = sceneio.save_scene(city, path, fc=fc) if fmt == "xml" else sceneio.save_scene(city, path)
    ms_save = round(1e3 * (time.perf_counter() - t0))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)
    t0 = time.perf_counter()
    back = sceneio.load_scene(out, objects=list(city.objects))
    ms_load = round(1e3 * (time.perf_counter() - t0))
    tx = np.array([40.0, 0.0, 25.0])
    rx = np.array([[40.0, 70.0, 1.5], [-40.0, 40.0, 1.5], [0.0, -40.0, 1.5], [70.0, -40.0, 1.5], [-70.0, 40.0, 1.5]])
    t0 = time.perf_counter()
    p = pg.RayTracer(back, max_depth=int(max_depth)).trace(tx, rx, fc)
    ms_trace = round(1e3 * (time.perf_counter() - t0))
    ref = pg.RayTracer(city, max_depth=int(max_depth)).trace(tx, rx, fc)
    same = bool(np.allclose(np.sort(p.delay[p.valid]), np.sort(ref.delay[ref.valid]), atol=1e-12))
    rmap, ms_map = None, 0
    if radio_map:
        t0 = time.perf_counter()
        surf = rm.ground(np.arange(-110, 111, 5.0), np.arange(-110, 111, 5.0), 1.5, back)
        rmap = pg.radio_map([tx], surf, fc, scene=back, max_depth=1)
        ms_map = round(1e3 * (time.perf_counter() - t0))
    data = viewer.scene_data(back, paths=p, radio_map=rmap, rx_index=None if int(rx_index) < 0 else int(rx_index),
                             transmitters=[tx], receivers=rx, title="City at %g GHz" % float(fc_ghz))
    text = ""
    if fmt == "xml":
        with open(out) as fh:
            text = "".join(fh.readlines()[:28])
    else:
        import json as _json
        if fmt == "gltf":
            with open(out) as fh:
                g = _json.load(fh)
        else:
            import struct
            with open(out, "rb") as fh:
                b = fh.read()
            n = struct.unpack("<I", b[12:16])[0]
            g = _json.loads(b[20:20 + n])
        text = _json.dumps({"materials": g.get("materials", [])[:4], "meshes": [m.get("name") for m in g.get("meshes", [])][:12]},
                           indent=1)
    tri = back.triangles()[0]
    return dict(version=pg.__version__, data=data, text=text, fmt=fmt, size_kb=round(size / 1e3, 1),
                triangles=int(len(tri)), materials=sorted(m.name for m in back.materials),
                objects=sorted(back.objects), paths=int(p.valid.sum()), same=same,
                edges=int(len(_mesh_edge_count(back))),
                ms_save=ms_save, ms_load=ms_load, ms_trace=ms_trace, ms_map=ms_map)


def radar_targets(target="car", fc_ghz=77.0, speed_kmh=50.0, max_depth=1):
    """2.9 radar: the physical-optics RCS pattern of a vehicle, and the echoes a
    roadside radar receives from it through the city (range, Doppler, power)."""
    import time
    from propagon import isac, radar
    warnings.simplefilter("ignore")
    fc = float(fc_ghz) * 1e9
    v = float(speed_kmh) / 3.6
    city = _sv_city(False)
    pos = (15.0, -38.0, 10.0 if target == "drone" else 0.0)       # the drone flies 10 m up
    if target == "vehicle-5":
        obj = None
    else:
        make = getattr(pg.objects, target)
        obj = make(name="target", position=pos, velocity=(v, 0.0, 0.0))
        city.add_object(obj)
    t0 = time.perf_counter()
    az = np.arange(0.0, 360.1, 2.0)
    if obj is not None:
        S = radar.monostatic_pattern(obj, fc, az, 0.0)
        vv, hh = radar.rcs_dbsm(S, "VV"), radar.rcs_dbsm(S, "HH")
    else:
        # TR 38.901 vehicle, 5 scattering points: monostatic sum of the five sets
        d = np.stack([np.cos(np.deg2rad(az)), np.sin(np.deg2rad(az)), np.zeros_like(az)], -1)
        vv = hh = 10 * np.log10(sum(10 ** (isac.rcs_db("vehicle-5", d, d, set_index=j) / 10) for j in range(5)))
    ms_rcs = round(1e3 * (time.perf_counter() - t0))
    rt = pg.RayTracer(city, max_depth=int(max_depth))
    radar_pos = np.array([-40.0, -40.0, 6.0])
    tgt = "target" if obj is not None else isac.SensingTarget(position=(15.0, -38.0, 0.0), kind="vehicle-5",
                                                              velocity=(v, 0.0, 0.0))
    t0 = time.perf_counter()
    e = radar.radar_echoes(rt, radar_pos, [radar_pos], tgt, fc, min_gain_db=-200.0, max_facets=20000)
    ms_echo = round(1e3 * (time.perf_counter() - t0))
    g = e.gain("V", "V")[0]
    ok = e.valid[0] & (g > 0)
    order = np.argsort(-np.where(ok, g, 0))
    top = [dict(range=round(float(e.range_m[0, k] / 2), 2), doppler=round(float(e.doppler[0, k]), 1),
                power=round(float(10 * np.log10(g[k])), 1)) for k in order[:8] if ok[k]]
    lam = 3e8 / fc
    return dict(version=pg.__version__, az=_f(az, 0), vv=_f(vv, 2), hh=_f(hh, 2), ms_rcs=ms_rcs, ms_echo=ms_echo,
                n_echo=int(ok.sum()), rng=_f(e.range_m[0][ok] / 2, 2), dop=_f(e.doppler[0][ok], 1),
                pw=_f(10 * np.log10(g[ok]), 1), top=top, near_field=str(e.info.get("near_field")),
                far_km=round(float(e.info.get("far_field_distance_m", np.nan)) / 1e3, 2),
                triangles=int(e.info.get("triangles", 0) or 0), points=int(len(e.info.get("scattering_points", []))), v_max_dop=round(2 * v / lam, 1),
                total_db=round(float(10 * np.log10(g[ok].sum())), 1) if ok.any() else None,
                peak_rcs=round(float(np.nanmax(vv)), 1), median_rcs=round(float(np.nanmedian(vv)), 1))


def full_wave(antenna="dipole", neighbour="head", gap_cm=2.0, fc_ghz=0.9):
    """7.1: an antenna solved by the method of moments, alone and next to
    another body: impedance over frequency, pattern, field map."""
    import time
    from propagon import fullwave as fw
    warnings.simplefilter("ignore")
    fc, gap = float(fc_ghz) * 1e9, float(gap_cm) / 100
    lam = pg.wavelength(fc)
    t0 = time.perf_counter()
    if antenna == "yagi":
        body, port = fw.yagi(np.array([0.482, 0.442, 0.428]) * lam, np.array([0.2, 0.2]) * lam, 0.003 * lam, segments=10)
        front = 0.4 * lam
    elif antenna == "loop":
        body, port = fw.loop(1.05 * lam / (2 * np.pi), 0.002 * lam, segments=28)
        R = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])            # stand it up, its axis along x
        body, port = body.moved(rotation=R), port.moved(rotation=R)
        front = 0.0
    else:
        body, port = fw.dipole(0.47 * lam, 0.002 * lam, segments=14)
        front = 0.0
    other, outline = None, None
    if neighbour == "head":                                          # tissue-like liquid, 0.9 GHz values
        r = 0.09
        sigma = 0.97
        other = fw.sphere(r, 0.075, center=(front + gap + r, 0, 0),
                          material=41.5 - 1j * sigma / (2 * np.pi * fc * 8.854187817e-12))
        t = np.linspace(0, 2 * np.pi, 49)
        outline = (front + gap + r + r * np.cos(t), r * np.sin(t))
    elif neighbour == "plate":
        w = 0.5 * lam
        other = fw.plate(w, w, w / 6)
        other = other.moved((front + gap, 0, 0), np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
        outline = (np.full(2, front + gap), np.array([-w / 2, w / 2]))
    alone = fw.Model(body, port)
    both = alone if other is None else fw.Model([body, other], port)
    f = np.linspace(0.8, 1.2, 9) * fc
    s11, z = [], []
    for model in ((alone,) if other is None else (alone, both)):
        zz = np.array([model.solve(x).impedance() for x in f])
        z.append(zz)
        s11.append(20 * np.log10(np.abs((zz - 50) / (zz + 50))))
    sol0 = alone.solve(fc)
    sol = sol0 if other is None else both.solve(fc)
    ph = np.radians(np.arange(-180, 181, 5.0))

    def cut(q):
        F = q.far_field(np.pi / 2, ph)[..., 0]
        return 10 * np.log10(np.maximum(4 * np.pi * (np.abs(F) ** 2).sum(-1) / (2 * fw.ETA0) / q.input_power()[0], 1e-6))
    h, mid = 0.22, 0.5 * front + (0.05 if other is not None else 0.0)     # half height of the map, its centre (m)
    gy, gx = np.linspace(-h, h, 41), mid + np.linspace(-1.45 * h, 1.45 * h, 59)
    X, Y = np.meshgrid(gx, gy)
    P = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 0.03 * lam)]
    keep = np.ones(X.size, bool)
    if neighbour == "head":                                          # the solver knows the field outside
        keep = np.linalg.norm(P - [front + gap + 0.09, 0, 0], axis=1) > 0.092
    e = sol.fields(P[keep])[0][:, :, 0] / np.sqrt(2 * sol.input_power()[0])        # for 1 W into the antenna, rms
    E = np.full(X.size, np.nan)
    E[keep] = 20 * np.log10(np.linalg.norm(e, axis=1))
    ms = round(1e3 * (time.perf_counter() - t0))
    z0, z1 = sol0.impedance(), sol.impedance()
    return dict(version=pg.__version__, unknowns=both.n_unknowns, ms=ms, f_mhz=_f(f / 1e6, 1), s11=[_f(x, 2) for x in s11],
                z=[round(z1.real, 1), round(z1.imag, 1)], z0=[round(z0.real, 1), round(z0.imag, 1)],
                eff=round(100 * float(sol.efficiency()[0]), 1), az=_f(np.degrees(ph), 0), g0=_f(cut(sol0), 2),
                g=None if other is None else _f(cut(sol), 2), x=_f(100 * gx, 2), y=_f(100 * gy, 2),
                e=[[None if np.isnan(v) else round(float(v), 1) for v in row] for row in E.reshape(X.shape)],
                e_hi=round(float(np.nanpercentile(E, 99.5)), 1),
                outline=None if outline is None else [_f(100 * outline[0], 2), _f(100 * outline[1], 2)])


def object_shadow(size=1.0, fc_ghz=3.0):
    """7.1: received power behind a metal box: the ray tracer alone, and with
    the box solved by the method of moments."""
    import time
    from propagon import fullwave as fw
    warnings.simplefilter("ignore")
    fc = float(fc_ghz) * 1e9
    lam = pg.wavelength(fc)
    w, y = float(size) * lam, np.linspace(-0.8, 0.8, 65)
    tx, rx = np.array([-1.0, 0, 0]), np.c_[np.full(65, 1.0), y, np.zeros(65)]
    t0 = time.perf_counter()
    empty = pg.Scene()
    empty.ground_plane = False
    rt = pg.RayTracer(empty, max_depth=1)
    free = rt.trace(tx, rx, fc).gain_db(coherent=True)
    box = fw.FullWaveObject(fw.box((w / 2, w, w), lam / 7), fc, name="box")
    full = fw.trace_with_objects(rt, tx, rx, box, fc).gain_db(coherent=True) - free
    ms = round(1e3 * (time.perf_counter() - t0))
    plain = pg.Scene()                                               # the same box as an ordinary object of the scene
    plain.ground_plane = False
    m = fw.box((w / 2, w, w), 10.0)
    plain.add_mesh(m.vertices, fw.mom.orient(m.vertices, m.faces), material="itu-metal")
    rays = pg.RayTracer(plain, max_depth=1, diffraction=True).trace(tx, rx, fc).gain_db(coherent=True) - free
    ok = lambda v: [round(float(a), 2) if np.isfinite(a) and a > -40 else None for a in v]      # noqa: E731
    return dict(version=pg.__version__, unknowns=box.model.n_unknowns, ms=ms, y=_f(y, 3), full=ok(full), rays=ok(rays),
                width_cm=round(100 * w, 1), deepest=round(float(full.min()), 1), middle=round(float(full[32]), 1))


def wall_inside(wall="blocks", fc_ghz=3.5, pol="V", angle=30.0):
    """7.2: one period of a wall solved by finite elements: the field in and
    around it, its loss over angle and frequency next to a solid wall, and the
    directions into which it sends the power."""
    import time
    from propagon import fullwave as fw
    warnings.simplefilter("ignore")
    fc, a = float(fc_ghz) * 1e9, min(max(float(angle), 0.0), 70.0)
    c = 0 if pol == "V" else 1                                        # the holes, studs and bars stand upright
    concrete, board = "itu-concrete", ("itu-plasterboard", 0.0125)
    if wall == "studs":
        cell, plain = fw.stud_wall(), [board, (1.0, 0.075), board]
    elif wall == "bars":
        cell, plain = fw.reinforced_wall(), [(concrete, 0.20)]
    elif wall == "window":
        cell, plain = fw.coated_window(), [("itu-glass", 0.006), (1.0, 0.012), ("itu-glass", 0.006)]
    else:
        cell, plain = fw.hollow_blocks(), [(concrete, 0.19)]
    p, d = cell.period[0], cell.thickness
    kw = dict(order=3, per_wave=2.2, grade=0)                         # within about 0.1 dB of a much finer mesh
    through = lambda s: float(10 * np.log10(max(abs(s.transmission()[c, c]) ** 2, 1e-12)))                       # noqa: E731
    every = lambda s: float(10 * np.log10(max(sum(o["power"][c] for o in s.orders() if o["side"] == "transmitted"), 1e-12)))      # noqa: E731
    solid = lambda f, t: 20 * np.log10(np.abs(pg.materials.slab_coefficients(plain, f, np.cos(np.radians(np.atleast_1d(t))))[2 + c]))   # noqa: E731
    t0 = time.perf_counter()
    s = cell.solve(fc, a, **kw)
    ms1 = 1e3 * (time.perf_counter() - t0)
    q, x = np.linspace(-0.40, d + 0.50, 163), np.linspace(-0.45, 0.45, 122)
    Q, X = np.meshgrid(q, x)
    E = s.field(np.c_[X.ravel(), np.zeros(X.size), d - Q.ravel()])[:, :, c]
    z = 20 * np.log10(np.maximum(np.linalg.norm(E, axis=1), 1e-4)).reshape(X.shape)
    side = np.array([-0.45, 0.45])
    edges = [(np.array([v, v]), side) for v in (0.0, d)]              # the outline of the wall and of what is in it
    for i in range(int(np.floor(-0.45 / (p or 1.0))) - 1, int(np.ceil(0.45 / (p or 1.0))) + 1):
        for bx, _, bz, _m in cell.boxes:
            whole = p is None or bx == (0.0, p)                       # a layer: only its two faces
            lo, hi = side if whole else np.clip(np.array(bx) + i * p, *side)
            if whole and i == 0:
                edges += [(np.array([d - v, d - v]), side) for v in bz]
            elif not whole and hi > lo:
                edges.append((d - np.array([bz[0], bz[1], bz[1], bz[0], bz[0]]), np.array([lo, lo, hi, hi, lo])))
    ang = np.arange(0, 71, 5.0)
    t0 = time.perf_counter()
    sa = [cell.solve(fc, t, **kw) for t in ang]
    f = np.linspace(0.6e9, 3.8e9, 33 if wall in ("blocks", "window") else 17)
    sf = [cell.solve(v, a, **kw) for v in f]
    ms = 1e3 * (time.perf_counter() - t0)
    go = [(o["side"], float(np.degrees(np.arctan2(o["direction"][0], abs(o["direction"][2])))), 100 * float(o["power"][c])) for o in s.orders()]
    fine = np.arange(0, 71, 2.0)
    return dict(version=pg.__version__, unknowns=s.n_unknowns, ms_one=round(ms1), ms=round(ms), solves=len(ang) + len(f), thickness_cm=round(100 * d, 1),
                loss=round(-through(s), 1), loss_all=round(-every(s), 1), loss_solid=round(-float(solid(fc, a)[0]), 1),
                absorbed=round(100 * float(s.absorbed()[c]), 0), n_dir=sum(g[2] > 0.1 for g in go),
                z=[_f(r, 1) for r in z], q=_f(100 * q, 1), x=_f(100 * x, 1), edges=[[_f(100 * u, 2), _f(100 * v, 2)] for u, v in edges],
                ang=_f(ang, 0), a_wall=_f([-through(v) for v in sa], 2), a_all=_f([-every(v) for v in sa], 2), fine=_f(fine, 0), a_solid=_f(-solid(fc, fine), 2),
                f=_f(f / 1e9, 2), f_wall=_f([-through(v) for v in sf], 2), f_all=_f([-every(v) for v in sf], 2),
                f_solid=_f([-float(solid(v, a)[0]) for v in f], 2),
                go=[[g[1], g[2]] for g in go if g[0] == "transmitted" and g[2] > 0.01], back=[[g[1], g[2]] for g in go if g[0] == "reflected" and g[2] > 0.01])


def installed_antenna(platform="car", place="middle", fc_ghz=5.9):
    """7.3: an antenna on a car roof, under an aircraft or beside a tower: the
    pattern by physical optics with edge waves, next to the antenna alone."""
    import time
    from propagon import fullwave as fw
    warnings.simplefilter("ignore")
    fc = float(fc_ghz) * 1e9
    lam = pg.wavelength(fc)
    j = {"front": 0, "middle": 1, "rear": 2}[place]
    t0 = time.perf_counter()
    if platform == "tower":                                           # a dipole beside a square metal tower
        body = fw.box((0.6, 0.6, 8.0), 20.0)
        at, turn = np.array([0.3 + (0.3, 0.8, 1.5)[j], 0, 1.0]), None
        shape = [[(-0.3, -4), (0.3, -4), (0.3, 4), (-0.3, 4)]]
        alone = fw.Model(*fw.dipole(0.47 * lam, 0.004 * lam, segments=10)).solve(fc)
    else:
        if platform == "aircraft":
            body = fw.aircraft(12.0, 0.25)
            at, turn = np.array([(3.0, 0.5, -1.0)[j], 0, 0]), np.diag([1.0, -1.0, -1.0])
            v = body[0].vertices
            at[2] = v[np.abs(v[:, 0] - at[0]) < 0.2][:, 2].min()      # the lowest point of the hull there
            v = v[np.abs(v[:, 1]) < 1e-6]
            v = v[np.argsort(v[:, 0])]
            shape = [np.r_[v[v[:, 2] >= 0], v[v[:, 2] < 0][::-1]][:, [0, 2]].tolist(),              # hull and fin from the side
                     [(-5.52, 0.3), (-3.72, 0.65), (-5.28, 2.04), (-6.12, 2.04)]]
        else:
            body = fw.car_body(9.0)
            at, turn = np.array([(0.05, -0.45, -0.95)[j], 0, 1.45]), None
            shape = [[(-2.25, 0.25), (2.25, 0.25), (2.25, 0.72), (1.0, 0.92), (0.25, 1.45), (-1.15, 1.45), (-1.6, 0.92), (-2.25, 0.85)]]
        alone = fw.Model(*fw.monopole(0.24 * lam, width=0.02 * lam, segments=6), ground=True).solve(fc)
    inst = fw.Installed(alone, body, position=at, rotation=turn, gain="gain")
    db = lambda F: 10 * np.log10(np.maximum(np.sum(np.abs(F[..., 0]) ** 2, 1), 1e-4))                                 # noqa: E731
    unit = lambda t, p: np.c_[np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)]                                # noqa: E731
    a = np.radians(np.arange(-180, 181, 2.0))
    down = {"car": 85.0, "aircraft": 100.0, "tower": 90.0}[platform]
    cuts = []
    for d in (unit(a, 0 * a), unit(np.full(len(a), np.radians(down)), a)):
        F = inst.field(d, parts=True)
        cuts.append([db(F[:2].sum(0)), db(F.sum(0))])
        # the antenna alone: over an endless plane, or in free space
        if platform == "tower":
            cuts[-1].append(db(F[0]))
        else:
            q = d if turn is None else d @ turn
            X = alone.far_field(np.arccos(np.clip(q[:, 2], -1, 1)), np.arctan2(q[:, 1], q[:, 0]))[..., 0]
            g = 4 * np.pi * np.sum(np.abs(X) ** 2, -1) / (2 * fw.ETA0) / alone.input_power()[0]
            cuts[-1].append(np.where(q[:, 2] > -1e-9, 10 * np.log10(np.maximum(g, 1e-4)), np.nan))
    el, az = np.arange(-90, 91, 6.0), np.arange(-180, 181, 6.0)
    E, A = np.meshgrid(np.radians(el), np.radians(az), indexing="ij")
    z = db(inst.field(unit(np.pi / 2 - E.ravel(), A.ravel()))).reshape(E.shape)
    ms = round(1e3 * (time.perf_counter() - t0))
    i = np.unravel_index(z.argmax(), z.shape)
    hor = np.array(cuts[1][1])
    ok = lambda v: [None if np.isnan(x) else round(float(x), 2) for x in v]                                         # noqa: E731
    return dict(version=pg.__version__, ms=ms, facets=int(len(inst.facets["c"])), edges=0 if inst.w is None else int(len(inst.w)),
                a=_f(np.degrees(a), 0), down=down, vert=[ok(c) for c in cuts[0]], hor=[ok(c) for c in cuts[1]], el=_f(el, 0), az=_f(az, 0),
                shape=[[_f([q[0] for q in o], 3), _f([q[1] for q in o], 3)] for o in shape], at=_f(at[[0, 2]], 3),
                z=[_f(r, 1) for r in z], top=round(float(z.max()), 1), top_el=float(el[i[0]]), top_az=float(az[i[1]]),
                low=round(float(hor.min()), 1), high=round(float(hor.max()), 1), mean=round(float(10 * np.log10(np.mean(10 ** (hor / 10)))), 1))


def mast_shadow(radius_cm=30.0, material="itu-metal", fc_ghz=5.9, pol="V"):
    """7.3: the field around a round mast from above (reflection and creeping
    waves), and a line of receivers behind it in the ray tracer."""
    import time
    from propagon import fullwave as fw
    warnings.simplefilter("ignore")
    fc, a = float(fc_ghz) * 1e9, float(radius_cm) / 100
    k = 2 * np.pi * fc / pg.SPEED_OF_LIGHT
    t0 = time.perf_counter()
    mast = fw.Pillar((0, 0), a, 20.0, base=-10.0, material=material)
    src = np.array([-30.0, 0, 0])
    x, y = np.linspace(-1.2 * a, 7 * a, 165), np.linspace(-3.2 * a, 3.2 * a, 129)
    X, Y = np.meshgrid(x, y)
    P = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    out = np.hypot(P[:, 0], P[:, 1]) > 1.001 * a
    waves, lit = fw.pillar_field(mast, src, P[out], fc)
    R = np.linalg.norm(P[out] - src, axis=1)
    u = lit.astype(complex)                                           # 1: the field without the mast
    for q in waves:
        u += np.where(q["ok"], q["f"][:, 0 if pol == "V" else 1] * R / q["length"] * np.exp(-1j * k * (q["length"] - R)), 0)
    z = np.full(X.size, np.nan)
    z[out] = 20 * np.log10(np.maximum(np.abs(u), 1e-3))
    ms = round(1e3 * (time.perf_counter() - t0))
    t0 = time.perf_counter()
    scene = pg.Scene(ground_material="concrete")
    rt = pg.RayTracer(scene, max_depth=1)
    tx, s = np.array([-30.0, 0, 6.0]), np.linspace(-6 * a, 6 * a, 121)
    rx = np.c_[np.full(121, 3.0), s, np.full(121, 1.5)]
    c = 0 if pol == "V" else 1

    def power(p):
        return 10 * np.log10(np.sum(np.where(p.valid, np.abs(p.a[:, :, c, c]) ** 2, 0), 1))
    clear = power(rt.trace(tx, rx, fc))
    scene.add_pillar("mast", (0, 0), a, height=12, material=material)
    p = rt.trace(tx, rx, fc)
    round_ = power(p) - clear
    n_creep = int(((p.kind == 9) & p.valid).sum(1).max())
    scene.remove("mast")                                              # the same place taken by a square post
    b = fw.box((2 * a, 2 * a, 12.0), 50.0, center=(0, 0, 6.0))
    scene.add_mesh(b.vertices, b.faces, material=material)
    square = power(pg.RayTracer(scene, max_depth=1, diffraction=True).trace(tx, rx, fc)) - clear
    ms2 = round(1e3 * (time.perf_counter() - t0))
    ok = lambda v: [None if not np.isfinite(q) else round(float(max(q, -60.0)), 2) for q in v]                        # noqa: E731
    t = np.linspace(0, 2 * np.pi, 73)
    return dict(version=pg.__version__, ms=ms, ms_rt=ms2, x=_f(100 * x, 1), y=_f(100 * y, 1), z=[ok(r) for r in z.reshape(X.shape)],
                s=_f(100 * s, 1), round=ok(round_), square=ok(square), deepest=round(float(np.nanmin(round_)), 1), n_creep=n_creep,
                wide=round(2 * a / pg.wavelength(fc), 1), outline=[_f(100 * a * np.cos(t), 2), _f(100 * a * np.sin(t), 2)])


def moving_body(target="walk", speed=1.4, way="towards", street=False):
    """7.4: a 77 GHz radar looks at a moving person, cyclist, car or drone: speed and distance over time, range and
    speed at every moment, and lines that draw the body with the speed of every part."""
    import time
    from propagon import movers, radarscene
    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    fc, drone, person = 77e9, target == "drone", target in ("walk", "run")
    lam = pg.wavelength(fc)
    speed = float(np.clip(float(speed), 0.0, 3.0 if target == "walk" else 6.0 if person else 20.0))
    kw = dict(heading={"towards": 180.0, "away": 0.0, "across": 90.0}[way])
    e1 = np.array([np.cos(np.radians(kw["heading"])), np.sin(np.radians(kw["heading"])), 0.0])
    # the radar: its largest speed fits the body; the body passes the middle of the picture halfway through
    top = 72.0 if drone else max((3.6 if person else 2.3) * speed, 3.0)
    chirp = lam / (4 * top)
    n, frames = (128, 24) if drone else (64, 24 if street and not person else 40)
    gap = n * chirp if drone else max(min(0.05, 6.0 / max(frames * speed, 1e-9)), n * chirp)
    span = frames * gap
    middle = np.array([5.0, 0.0, 2.5]) if drone else np.array([10.0, 0.0, 0.0])
    kw["position"] = middle - speed * span / 2 * e1
    if person:
        body = movers.pedestrian(speed, 1.75, style=target, **kw)
    elif target == "cyclist":
        body = movers.cyclist(speed, 1.75, spokes=20, **kw)
    elif target == "car":
        body = movers.car(speed, **kw)
    else:
        body = movers.multirotor(rpm=(5300, 5500, 5600, 5800), velocity=speed * e1, **kw)
    tracer = None
    if street:                                                        # concrete ground and a wall beside the way
        sc = pg.Scene(ground_material="concrete")
        sc.add_building([[0, 6.0], [24, 6.0], [24, 9], [0, 9]], 8.0, material="concrete")
        tracer = pg.RayTracer(sc, max_depth=1)
    rad = radarscene.Radar(fc=fc, bandwidth=600e6, n_samples=96, chirp_period=chirp, n_chirps=n, frame_period=None if drone else gap,
                           position=(0, 0, 0.8), power_dbm=12.0, noise_figure_db=12.0, gain_dbi=28.0 if drone else 16.0)
    data = rad.record(body, frames=frames, tracer=tracer, spacing=0.12, update=0.1, range_db=30.0)
    ms = 1e3 * (time.perf_counter() - t0)
    s = data.spectrogram(oversample=2, **(dict(window=64, hop=32) if drone else {}))
    P, tr, r = data.range_time()
    lo, hi = (2.0, 8.0) if drone else (4.0, 20.0 if street else 16.0)
    near = (r >= lo) & (r <= hi)
    whole = lambda z: np.round(z).astype(int).tolist()                # noqa: E731
    noise = rad.noise_power
    maps, moments = [], []
    for f in range(0, frames, 2):
        q = data.range_doppler(f)
        maps.append(whole(q.db(0.0)[:, near]))
        moments.append(float(q.time))
    # the body: from the side, from the radar when it moves across, a drone from above
    tm = np.array(moments)
    look, ax = ((0, 0, -1.0), (0, 1)) if drone else ((1.0, 0, 0), (1, 2)) if way == "across" else ((0, 1.0, 0), (0, 2))
    shapes = [[] for _ in tm]
    ref = body.frame(tm)[1]
    for name, x, v, closed in body.lines(tm, look, 20):
        d = x - rad.position
        towards = -np.sum(v * d, -1) / np.linalg.norm(d, axis=-1)
        thin = any(w in name for w in ("spokes", "rim", "blade"))
        u = np.take_along_axis(towards, np.abs(towards).argmax(1)[:, None], 1)[:, 0] if thin else towards.mean(1)
        for k in range(len(tm)):
            shapes[k].append([name, int(closed), np.round(x[k, :, ax[0]] - ref[k, ax[0]], 3).tolist(),
                              np.round(x[k, :, ax[1]] - (ref[k, 1] if drone else 0), 3).tolist(), round(float(u[k]), 2)])
    R = np.linalg.norm(body.centre(tm) - rad.position, axis=1)
    low, high = s.edges(0.001 if drone else 0.01).T                   # leaves 1 % of the echo outside, as in the comparison with recordings
    fast = max(np.percentile(high, 90), -np.percentile(low, 10))
    return dict(ms=ms, speed=speed, time=s.time.round(4).tolist(), speeds=s.speed.round(3).tolist(), spectrum=whole(s.db(0.0).T), range=r[near].round(3).tolist(),
                range_time=tr.round(4).tolist(), ranges=whole(10 * np.log10(np.maximum(P[:, near] / np.median(P), 1.0)).T), map_speed=q.speed.round(3).tolist(),
                maps=maps, moments=np.round(moments, 4).tolist(), shapes=shapes, distance=R.round(2).tolist(), fast=float(fast), top=float(top),
                snr=float(s.db(0.0).max()), parts=len(body.parts), version=pg.__version__, view=["above", "radar", "side"][0 if drone else 1 if way == "across" else 2])


def tree_link(fc_ghz=28.0, plan="one", kind="oak", wind=5.0):
    """7.5: a base station 6 m high and a phone behind trees: a map of the loss, the level over the distance, the
    fading in the wind, and the directions from which the power arrives."""
    import time
    from propagon import volumes
    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    fc, wind = float(fc_ghz) * 1e9, float(np.clip(float(wind), 0, 25))
    medium = volumes.get_medium(kind)
    o = medium.optics(fc)
    tx, phone = np.array([0.0, 0.0, 6.0]), np.array([[44.0, 0.0, 1.5]])
    rng = np.random.default_rng(6)
    if plan == "one":
        spots = [(26.0, 0.7, 9.0, 7.0)]
    elif plan == "row":
        spots = [(14.0, 0.8, 8.0, 5.0), (22.0, -0.7, 9.0, 6.0), (31.0, 0.6, 9.0, 6.5)]
    else:
        spots = []
        while len(spots) < 34:
            x, y = rng.uniform((10, -17), (52, 17))
            if np.hypot(x - 44, y) > 3.6 and all(np.hypot(x - p[0], y - p[1]) > 3.4 for p in spots):
                spots.append((x, y, rng.uniform(8, 12), rng.uniform(4.0, 6.0)))
    sc = pg.Scene()
    sc.ground_plane = False                                                  # only the trees
    for x, y, h, w in spots:
        sc.add_tree((x, y), height=h, width=w, crown_base=1.2 if plan == "forest" else 2.0, medium=medium, wind=wind,
                    shape="cone" if "conifer" in kind else "ellipsoid", trunk_radius=0 if plan == "forest" else None)
    crowns = list(sc.volumes.values())
    free = lambda r: 20 * np.log10(pg.wavelength(fc) / (4 * np.pi * np.linalg.norm(r - tx, axis=-1)))     # noqa: E731
    dB = lambda v: np.maximum(10 * np.log10(np.maximum(v, 1e-30)), -200.0)     # noqa: E731
    # the map: power of all paths, beyond free space
    x, y = np.linspace(0, 60, 31), np.linspace(-16, 16, 17)
    X, Y = np.meshgrid(x, y)
    grid = np.stack([X, Y, np.full(X.shape, 1.5)], -1).reshape(-1, 3)
    p = pg.RayTracer(sc, max_depth=0, volume_walks=400, volume_rays=8).trace(tx, grid, fc)
    level = (dB(np.sum(np.where(p.valid, p.path_gain(), 0), 1)) - free(grid)).reshape(X.shape)
    alone = -o.loss_db() * sum(v.depth(tx, grid) for v in crowns).reshape(X.shape)[len(y) // 2]
    # the phone: directions, and the time in the wind
    rt = pg.RayTracer(sc, max_depth=0, volume_walks=3000, volume_rays=64)
    times, amp, first = np.arange(0, 4, 0.05), [], None
    for q in rt.trace_series(tx, phone, fc, times):
        amp.append(np.sum(q.a[0, :, 0, 0] * np.exp(-2j * np.pi * np.mod(fc * q.delay[0], 1.0)) * q.valid[0]))
        first = q if first is None else first
    on, scattered = first.valid[0], first.valid[0] & (first.kind[0] == 10)
    P = dB(first.path_gain()[0]) - free(phone)[0]
    az = np.degrees(np.arctan2(first.doa[0, :, 1], -first.doa[0, :, 0]))
    total = lambda s: round(float(dB(np.sum(10 ** (P[s] / 10)))), 1)     # noqa: E731
    wave = 20 * np.log10(np.abs(amp)) - free(phone)[0]
    turn = np.linspace(0, 2 * np.pi, 25)
    return dict(version=pg.__version__, ms=round(1e3 * (time.perf_counter() - t0)), x=x.tolist(), y=y.tolist(), z=np.round(level, 1).tolist(),
                crowns=[[(a + w / 2 * np.cos(turn)).round(2).tolist(), (b + w / 2 * np.sin(turn)).round(2).tolist()] for a, b, _, w in spots],
                tx=tx.tolist(), phone=phone[0].tolist(), depth=round(float(sum(v.depth(tx, phone)[0] for v in crowns)), 1),
                loss=round(float(o.loss_db()), 2), scattered_share=round(float(100 * o.albedo)), direct=total(on & ~scattered), scattered=total(scattered),
                all=total(on), along=np.round(level[len(y) // 2], 1).tolist(), alone=np.round(np.maximum(alone, -200), 1).tolist(),
                t=times.round(2).tolist(), wave=np.round(wave, 2).tolist(), spread=round(float(np.std(wave)), 1),
                az=np.round(az[scattered], 1).tolist(), power=np.round(P[scattered], 1).tolist(),
                direct_az=np.round(az[on & ~scattered], 1).tolist(), direct_power=np.round(P[on & ~scattered], 1).tolist())


def rain_link(rate, fc_ghz=38.0, km=1.85, margin_db=15.0, temperature_c=15.0):
    """7.5: what a recorded rain event (mm/h, one value per minute) does to a radio link of ``km`` at ``fc_ghz``."""
    import time
    from propagon import volumes
    t0 = time.perf_counter()
    fc, km = float(np.clip(float(fc_ghz), 5, 200)) * 1e9, float(np.clip(float(km), 0.05, 30))
    rate = np.asarray(rate, float)
    steps = np.unique(np.r_[0.0, np.geomspace(0.2, max(rate.max(), 1.0), 12)])
    db = np.array([[0.0, 0.0]] + [[1e3 * volumes.rain(float(r), temperature_c).optics(fc).loss_db(p) for p in "VH"] for r in steps[1:]])
    loss = np.stack([np.interp(rate, steps, db[:, i]) for i in range(2)], 1) * km
    itu = np.array([[float(pg.environment.rain_loss(fc, r, 1000.0, 0.0, p)) for p in "VH"] for r in steps])
    levels = np.linspace(0, float(np.ceil(loss.max())), 41)
    return dict(version=pg.__version__, ms=round(1e3 * (time.perf_counter() - t0)), v=np.round(loss[:, 0], 2).tolist(), h=np.round(loss[:, 1], 2).tolist(),
                largest=[round(float(q), 1) for q in loss.max(0)], out=[int(np.sum(loss[:, i] > margin_db)) for i in range(2)],
                rate_max=round(float(rate.max()), 1), mm=round(float(rate.sum() / 60), 1),
                levels=levels.round(2).tolist(), minutes=[[int(np.sum(loss[:, i] > q)) for q in levels] for i in range(2)],
                steps=steps.round(2).tolist(), db=np.round(db, 2).tolist(), itu=np.round(itu, 2).tolist())


def band_room(band="57-66", walls="itu-glass", place="room", antennas=16):
    """7.6: an access point and a phone in a room or behind the corner of a corridor, traced once for a whole band:
    impulse response, level of the strongest paths over the band, beam of the antennas, frequency response."""
    import dataclasses
    import time
    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    lo, hi = (float(x) * 1e9 for x in band.split("-"))
    fc, B, n = 0.5 * (lo + hi), hi - lo, int(antennas)
    sc = pg.Scene(ground_material="itu-concrete")
    if place == "room":
        outline, ceiling = [(0, 0), (8, 0), (8, 5), (0, 5), (0, 0)], [(0, 0, 8, 5)]
        ap, phone, depth = np.array([0.6, 0.7, 2.6]), np.array([6.2, 3.6, 1.2]), 2
    else:                                                                      # a corridor, 2 m wide, around a solid block
        outline, ceiling = [(0, 2), (0, 0), (12, 0), (12, 10), (10, 10)], [(0, 0, 12, 2), (10, 2, 12, 10)]
        ap, phone, depth = np.array([2.5, 1.2, 2.6]), np.array([11.2, 3.5, 1.2]), 3
        sc.add_building([(0, 2), (10, 2), (10, 10), (0, 10)], 3.0, material=walls)
    sheet = lambda *p, m: sc.add_mesh(np.array(p, float), np.array([[0, 1, 2], [0, 2, 3]]), material=m)     # noqa: E731
    for a, b in zip(outline[:-1], outline[1:]):
        sheet((*a, 0), (*b, 0), (*b, 3), (*a, 3), m=walls)
    for x0, y0, x1, y1 in ceiling:
        sheet((x0, y0, 3), (x0, y1, 3), (x1, y1, 3), (x1, y0, 3), m="itu-plasterboard")
    p = pg.RayTracer(sc, max_depth=depth, wall_model="slab", n_rays=4000).trace_band(ap, phone[None], (lo, hi), tol=0.02)
    on = np.nonzero(p.valid[0])[0]
    # the strongest paths, against open space of the same length, vertical polarization
    f = np.linspace(lo, hi, 181)
    level = lambda x: np.abs(p.a_at(x)[:, 0, on, 0, 0]) * 4 * np.pi * x[:, None] * p.delay[0, on]     # noqa: E731
    curve, order = 20 * np.log10(np.maximum(level(f), 1e-9)), on[np.argsort(-p.path_gain()[0, on])][:4]

    def name(j):
        z = p.points[0, j, :, 2][np.isfinite(p.points[0, j, :, 2])]
        what = ["floor" if v < 1e-3 else "ceiling" if v > 2.999 else "wall" for v in z]
        if p.kind[0, j] != 1:
            what = {0: "direct", 2: "around the corner"}.get(int(p.kind[0, j]), "corner and wall")
        else:
            what = " and ".join({1: w, 2: f"two {w}s", 3: f"three {w}s"}[what.count(w)] for w in dict.fromkeys(what))
        return f"{what.capitalize()}, {p.delay[0, j] * pg.SPEED_OF_LIGHT:.1f} m"
    # phase shifters that point the antennas along the strongest path in the middle of the band
    array = pg.AntennaArray(rows=1, cols=n, polarization="V", fc=fc)
    first = dataclasses.replace(p, valid=p.valid & (np.arange(p.valid.shape[1]) == order[0]))
    w = np.conj(first.response(np.array([fc]), array)[0, 0, 0])
    w = w / np.abs(w) / np.sqrt(n)
    # the whole channel over the band, and with one amplitude per path
    F = int(np.ceil(B * max(60e-9, 1.6 * float(np.ptp(p.delay[0, on])))))
    g = lo + (np.arange(F) + 0.5) * B / F
    H = p.response(g, array)[0, :, 0] @ w
    one, many = (p.to_channel(array, taps=k)[0] for k in (1, None))
    G, M = (c.frequency_response(1.0, carriers=g - fc, excess_delay=False)[0][:, 0] @ w for c in (one, many))
    miss = lambda x: 100 * float(np.sqrt(np.mean(np.abs(x - H) ** 2) / np.mean(np.abs(H) ** 2)))     # noqa: E731
    start = float(p.delay[0, on].min()) - 3e-9
    window = np.hanning(F + 2)[1:-1]
    t = np.arange(4 * F) / (4 * B)

    echoes = lambda x: np.abs(np.fft.ifft(x * np.exp(2j * np.pi * g * start) * window, 4 * F))     # noqa: E731
    a, b = echoes(H), echoes(G)
    keep = t < min(60e-9, float(p.delay[0, on].max()) - start + 6e-9)
    step = max(1, int(keep.sum() // 700))                                      # strongest value of every few samples
    pool = lambda x: np.maximum.reduceat(x[keep], np.arange(0, keep.sum(), step))     # noqa: E731
    top = max(a.max(), b.max())
    dB = lambda x: np.round(20 * np.log10(np.maximum(x / top, 1e-4)), 1).tolist()     # noqa: E731
    # the beam over the band
    turn, ff = np.linspace(-60, 60, 241), np.linspace(lo, hi, 41)
    look = p.dod[0, order[0]]
    y = (np.arange(n) - (n - 1) / 2) * 0.5 * pg.wavelength(fc)
    phase = 2 * np.pi / pg.SPEED_OF_LIGHT * y
    beam = np.abs(np.exp(1j * phase * (ff[:, None, None] * np.sin(np.radians(turn))[:, None] - fc * look[1])).sum(-1)) / np.sqrt(n)
    ahead = 20 * np.log10(np.abs(np.exp(1j * phase * ((ff - fc)[:, None] * look[1])).sum(-1)) / np.sqrt(n))
    near = np.linspace(hi - min(0.12 * B, 0.6e9), hi, 241)                    # a close look at the upper end of the band
    fine = p.response(near, array)[0, :, 0] @ w
    coarse = one.frequency_response(1.0, carriers=near - fc, excess_delay=False)[0][:, 0] @ w
    return dict(version=pg.__version__, ms=round(1e3 * (time.perf_counter() - t0)), paths=len(on), used=len(p.nodes), copies=int(many.path_info["taps"]),
                miss_one=round(miss(G)), miss_many=round(miss(M), 1), slope=round(float(10 * np.log10(p.power([lo])[0, 0] / p.power([hi])[0, 0])), 1),
                f=(f / 1e9).round(3).tolist(), strongest=[name(j) for j in order], curves=[curve[:, list(on).index(j)].round(1).tolist() for j in order],
                t=(1e9 * (t[keep][::step] + start)).round(3).tolist(), band=dB(pool(a)), one=dB(pool(b)),
                turn=turn.tolist(), ff=(ff / 1e9).round(3).tolist(), beam=np.round(20 * np.log10(np.maximum(beam, 1e-2)), 1).T.tolist(),
                look=round(float(np.degrees(np.arcsin(look[1]))), 1), edge=round(float(min(ahead[0], ahead[-1]) - ahead[len(ff) // 2]), 1),
                g=(near / 1e9).round(4).tolist(), H=np.round(20 * np.log10(np.abs(fine) + 1e-12), 1).tolist(),
                G=np.round(20 * np.log10(np.abs(coarse) + 1e-12), 1).tolist())


def person_in_link(fc_ghz=28, who="adult", distance=2.0):
    """7.7: somebody crosses a link of 8 m, ``distance`` m in front of the receiver: level over time, the shadow on a wall at the
    receiver and the places where the waves pass, both at the darkest moment."""
    import time
    from propagon import bodies, movers
    from propagon.environment import screen_loss
    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    fc, d, z = float(fc_ghz) * 1e9, 8.0, 1.2
    k, x = 2 * np.pi * fc / pg.SPEED_OF_LIGHT, d - float(distance)
    tx, rx, bike = np.array([0, 0, z]), np.array([d, 0, z]), who == "cyclist"
    v, height = (4.0, 1.8) if bike else (1.2, {"child": 1.2}.get(who, 1.8))
    half = (1.25 if bike else 0.66) / v                                         # s, before and after the middle
    sc = pg.Scene()
    sc.ground_plane = False
    kind = movers.cyclist if bike else movers.pedestrian
    for i, (dx, phase) in enumerate(((0, {}),) if who != "two" else ((0, {}), (-0.7, dict(phase=0.3)))):
        sc.add_body(kind(speed=v, height=height, position=(x + dx, -v * half, 0), heading=90, **phase), name=f"body {i}", roughness_m=0.003)
    rt = pg.RayTracer(sc, max_depth=0)
    t = np.linspace(0, 2 * half, 41 if who == "two" else 55)
    series = rt.trace_series(tx, rx[None], fc, t)
    free = pg.SPEED_OF_LIGHT / (4 * np.pi * fc * d)
    h = np.array([np.sum(np.where(p.valid[0], p.a[0, :, 0, 0] * np.exp(-1j * k * (pg.SPEED_OF_LIGHT * p.delay[0] - d)), 0)) for p in series]) / free
    level = 20 * np.log10(np.maximum(np.abs(h), 1e-6))
    screen = None if bike or who == "two" else -np.array([screen_loss(tx, rx, (x, v * (q - half), 0.85 * height / 1.8), 0.3, 1.7 * height / 1.8, fc)[0] for q in t])
    # the darkest moment: field on a wall at the receiver, and the waves of the link itself
    i = int(np.argmin(level))
    y, up = np.linspace(-1.6, 1.6, 53), np.linspace(0.05, 2.25, 37)
    Y, Z = np.meshgrid(y, up)
    wall, outlines, parts_seen = np.c_[np.full(Y.size, d), Y.ravel(), Z.ravel()], [], []
    U = np.ones(len(wall), complex)
    for body in sc.bodies.values():
        U = U * bodies.factor(body.mover, tx, wall, fc, time=t[i])
        parts = body.parts(t[i])
        o = bodies.outline(parts, tx, k, 0.03)
        on_wall = tx + (o.x - tx) * (d / (o.x - tx)[:, :1])
        outlines += [[on_wall[np.r_[o.a[q], o.b[q[-1]]], j].round(3).tolist() for j in (1, 2)] for q in o.loops if len(q) > 5]
        for shape, R, c in parts:
            line = bodies.shadow_lines([shape], ((tx - c) @ R)[None], 40)[0][0] @ R.T + c
            parts_seen.append([line[:, j].round(3).tolist() for j in (1, 2)])
    p = series[i]
    on = np.nonzero(p.valid[0] & (p.kind[0] == 9))[0]
    size = 20 * np.log10(np.abs(p.a[0, on, 0, 0]) / free + 1e-9)
    on, size = on[np.argsort(-size)][:9], np.sort(-size)[:9] * -1
    points, detour = p.points[0, on, 0], 100 * (pg.SPEED_OF_LIGHT * p.delay[0, on] - d)
    return dict(version=pg.__version__, ms=round(1e3 * (time.perf_counter() - t0)), t=(t - half).round(4).tolist(), level=level.round(2).tolist(),
                screen=None if screen is None else screen.round(2).tolist(), deepest=round(float(level.min()), 1), highest=round(float(level.max()), 1),
                below=round(1e3 * float(np.mean(level < -3) * 2 * half)), at=round(float(t[i] - half), 2),
                y=y.round(3).tolist(), z=up.round(3).tolist(), wall=np.round(20 * np.log10(np.maximum(np.abs(U), 1e-5)), 1).reshape(Y.shape).tolist(),
                outlines=outlines, parts=parts_seen, points=[[round(float(v), 3) for v in (q[1], q[2], s, e)] for q, s, e in zip(points, size, detour)])


def worn_antenna(place="belly", fc_ghz=2.45):
    """7.7: an antenna on a person: the level of its wave all over the skin, and at three other places while the person walks."""
    import time
    from propagon import fullwave as fw
    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    fc = float(fc_ghz) * 1e9

    def person(speed):
        sc = pg.Scene()
        sc.ground_plane = False
        anna = sc.add_person("anna", position=(0, 0), speed=speed, height=1.75)
        worn = anna.hold("browse") if place == "phone" else anna.wear(place, axis="out")
        return anna, worn, pg.RayTracer(sc, max_depth=0)

    def surface(body, h):
        b = fw.fuse(body.mover, h)
        n, T = np.zeros(b.vertices.shape), b.vertices[b.faces]
        for q in range(3):
            np.add.at(n, b.faces[:, q], np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]))
        return b.vertices, b.faces, n / np.linalg.norm(n, axis=1)[:, None]
    # small dipoles that stand up on the skin, 1.76 dBi each
    anna, worn, rt = person(0.0)
    V, F, n = surface(anna, 0.11)
    p = rt.trace(worn, V + 0.01 * n, fc)

    def seen(d, axis):                                                       # a dipole along ``axis``, seen by both polarizations of waves along d
        th, ph = np.arccos(np.clip(d[..., 2], -1, 1)), np.arctan2(d[..., 1], d[..., 0])
        e = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th), -np.sin(ph), np.cos(ph), 0 * ph], -1).reshape(d.shape[:-1] + (2, 3))
        return np.einsum("mnij,mnj->mni", e, np.broadcast_to(axis, d.shape))
    a = np.where(p.valid[..., None, None], p.a, 0) * np.exp(-2j * np.pi * fc * np.where(p.valid, p.delay, 0))[..., None, None]
    h = np.einsum("mni,mnij,mnj->m", seen(np.nan_to_num(p.doa), n[:, None]), a, seen(np.nan_to_num(p.dod), worn.orientation[:, 2]))
    level = 20 * np.log10(np.maximum(1.5 * np.abs(h), 1e-9))
    # a finer body to draw, with the levels of the nearest points on the same side
    W, G, m = surface(anna, 0.045)
    d = np.linalg.norm(W[:, None] - V, axis=2) + 0.15 * (1 - m @ n.T)
    near = np.argsort(d, 1)[:, :5]
    w = 1 / (np.take_along_axis(d, near, 1) + 0.01) ** 2
    fine = np.sum(w * level[near], 1) / w.sum(1)
    # to three other places during two steps
    others = [q for q in ("belly", "left wrist", "right ear", "left ankle") if q != place][:3]
    anna, walking, rt = person(1.3)
    t, dipole = np.linspace(0, 1.1, 14), pg.AntennaArray(element="dipole")
    series = [p.to_channel(dipole, dipole) for p in rt.trace_series(walking, [anna.wear(q, axis="out") for q in others], fc, t)]
    series = 20 * np.log10(np.maximum(np.abs([[c.coeff.sum() for c in p] for p in series]).T, 1e-9))
    return dict(version=pg.__version__, ms=round(1e3 * (time.perf_counter() - t0)), vertices=W.round(3).ravel().tolist(), faces=G.ravel().tolist(),
                level=fine.round(1).tolist(), at=np.round(worn.position, 3).tolist(), out=np.round(m[np.argmin(np.linalg.norm(W - worn.position, axis=1))], 3).tolist(), points=len(V),
                half=round(float(np.median(level)), 1),
                t=t.round(3).tolist(), others=others, series=series.round(1).tolist())


def planet_hills(world, dz, step=5.0, base=0.0, iron=8.0, fc_ghz=2.4, mast=5.0, length=3000.0):
    """8.0: the wave of a mast over real hills of the Moon or Mars: a picture of the slice, and the level 1.5 m above the ground
    against the usual formula of ITU-R P.526."""
    import time
    from propagon import fullwave as fw, planets as pp
    from propagon.itu.path_profile import PathProfile, delta_bullington
    warnings.simplefilter("ignore")
    t0, fc, hr = time.perf_counter(), float(fc_ghz) * 1e9, 1.5
    w, z = pp.MARS if world == "mars" else pp.MOON, np.cumsum(np.asarray(dz, float)) / 10
    x = step * np.arange(len(z))
    soil = pp.martian_soil() if world == "mars" else pp.lunar_soil(iron)
    ant = fw.TerrainWave(x, z, fc, float(mast), ground=soil, radius=w.effective_radius, detail=0.15, length=length + 5)
    # 1.5 m above the ground, power averaged over 24 m
    r = step * np.round(np.arange(30.0, length, 30.0) / step)
    near = (r[:, None] + (np.arange(8) / 8 - 0.4375) * 24).ravel()
    up = hr + ant.surface(near)
    level = 10 * np.log10(np.mean(np.abs(ant._radiate(near, up)[0]).reshape(len(r), -1) ** 2, 1) + 1e-30)
    seen = ant.visible(r, hr + ant.surface(r))
    # ITU-R P.526 with the profile of the same ground
    formula = []
    for d in r:
        n = max(int(d / step), 8)
        formula.append(-delta_bullington(PathProfile(x[:n + 1] / 1000, z[:n + 1] - z[:n + 1].min()), float(mast), hr, fc / 1e9, w.effective_radius / 1000)["total"])
    # the slice
    on = x <= length
    low, high = float(z[on].min()), max(float(z[on].max()), float(z[0]) + mast)
    top = high + max(20.0, 0.12 * (high - low))
    gx = np.linspace(length / 144, length * (1 - 1 / 144), 72)
    gz = np.linspace(low, top, 40)
    F = 20 * np.log10(np.abs(ant.picture(gx, gz)) + 1e-9)
    free = 20 * np.log10(pg.SPEED_OF_LIGHT / (4 * np.pi * fc * r))
    good = lambda L: round(100 * float(np.mean(30 + free + L > -110)))         # 1 W, antennas without gain
    return dict(version=pg.__version__, ms=round(1e3 * (time.perf_counter() - t0)), r=r.tolist(), level=level.round(1).tolist(), formula=np.round(formula, 1).tolist(),
                seen=round(100 * float(np.mean(seen))), good=good(level), good_formula=good(np.array(formula)), panels=len(ant._s) if hasattr(ant, "_s") else 0,
                x=x[on].tolist(), z=z[on].round(1).tolist(), gx=gx.round(1).tolist(), gz=gz.round(1).tolist(),
                field=[[None if v != v else round(float(v), 1) for v in row] for row in F], horizon=round(float(w.horizon(mast)) / 1000, 1))


def relay_view(place, orbit="LCRNS", fc_ghz=2.2, height=5.0):
    """8.0: two days of a relay satellite over a lander near the lunar south pole: where it stands over the hills around the
    lander, and the level of its wave with the reflections off the ground nearby."""
    import time
    from propagon import fullwave as fw, planets as pp
    from propagon.orbit import ecef_to_enu, lunar_relays
    warnings.simplefilter("ignore")
    t0, fc = time.perf_counter(), float(fc_ghz) * 1e9
    t = np.arange(0, 48 * 60 + 1.0, 2.0)                                        # minutes
    sat = lunar_relays([orbit])
    s = ecef_to_enu(sat.ecef(60 * t), place["lat"], place["lon"], place["base"] + height, pp.MOON.radius)[0]
    far = np.linalg.norm(s, axis=1)
    up, az = np.degrees(np.arcsin(s[:, 2] / far)), np.degrees(np.arctan2(s[:, 0], s[:, 1])) % 360
    top = np.asarray(place["top"], float) / 10
    hill = np.interp(az, 360 / len(top) * np.arange(len(top) + 1), np.r_[top, top[0]])
    seen = up > hill
    # ground around the lander: one slice in every tenth direction
    level, lines = np.full(len(t), np.nan), place["dz"]
    turn = 360 / len(lines)
    which = np.round(az / turn).astype(int) % len(lines)
    soil = pp.lunar_soil(8)
    for i in np.unique(which[seen]):
        z = np.cumsum(np.asarray(lines[i], float)) / 10
        on = seen & (which == i)
        reach = np.clip(12 * height / np.tan(np.radians(max(up[on].min(), 0.5))), 100, 799)       # low waves meet the ground further away
        wave = fw.TerrainWave(place["step"] * np.arange(len(z)), z, fc, float(height), ground=soil, radius=pp.MOON.radius, detail=0.15, length=reach)
        level[on] = 20 * np.log10(np.abs(wave.sky(up[on])) + 1e-6)
    edges = np.flatnonzero(np.diff(np.r_[0, seen.astype(int), 0]))
    gaps = np.diff(np.r_[0, edges, len(t)])[::2] / 30 if len(edges) else np.array([48.0])
    speed = np.gradient(far, 60 * t)
    keep = lambda v, d: [None if q != q else round(float(q), d) for q in v]
    a, b = np.nanpercentile(level, [5, 95]) if seen.any() else (0.0, 0.0)
    return dict(version=pg.__version__, ms=round(1e3 * (time.perf_counter() - t0)), hours=keep(t / 60, 3), up=keep(up, 2), az=keep(az, 1), seen=seen.astype(int).tolist(),
                level=keep(level, 1), distance=keep(far / 1e6, 3), top=top.tolist(), share=round(100 * float(seen.mean()), 1), gap=round(float(gaps.max()), 1),
                period=round(float(sat.orbit_period()[0]) / 3600, 1), highest=round(float(up.max())), low=round(float(a), 1), high=round(float(b), 1),
                delay=[round(float(v) / 299792.458, 1) for v in ((far[seen].min(), far[seen].max()) if seen.any() else (0, 0))],
                doppler=round(float(np.abs(speed[seen]).max()) * fc / 299792458.0 / 1e3, 1) if seen.any() else 0.0)


def images_and_maps(view="map", absorber=True, rays=200_000, azimuth=-125.0, elevation=40.0, width=480):
    """2.13.1: a perfect absorber, a shoot-and-bounce radio map and a
    ray-traced image of the city (with the map or the paths drawn in it)."""
    import base64
    import os
    import tempfile
    import time
    from propagon import radiomap as rm
    from propagon import imaging as rnd
    from propagon.coverage import Site
    warnings.simplefilter("ignore")
    fc = 3.5e9
    city = _sv_city(True)
    tx = np.array([-42.0, -42.0, 10.0])
    rx = np.array([[40.0, -40.0, 1.5], [20.0, -42.0, 1.5], [-42.0, 30.0, 1.5], [-10.0, -40.0, 1.5]])
    before = pg.RayTracer(city, max_depth=2).trace(tx, rx, fc)
    if absorber:
        city.add_object(pg.objects.box(name="absorber wall", position=(0.0, -40.0, 0.0), length=0.5, width=12.0,
                                       height=8.0, material="absorber"))
    rt = pg.RayTracer(city, max_depth=2)
    t0 = time.perf_counter()
    paths = rt.trace(tx, rx, fc)
    ms_paths = round(1e3 * (time.perf_counter() - t0))
    x = np.arange(-110.0, 110.1, 4.0)
    street = rm.ground(x, x, 1.5, city)
    t0 = time.perf_counter()
    m = rm.radio_map([Site(tx)], street, fc, tracer=pg.RayTracer(city, max_depth=2, diffraction=False),
                     method="sbr", samples=int(rays))
    ms_map = round(1e3 * (time.perf_counter() - t0))
    h = int(round(int(width) * 9 / 16))
    cam = rnd.Camera.overview(city, azimuth_deg=float(azimuth), elevation_deg=float(elevation))
    kw = dict(width=int(width), height=h, samples=1, ambient_occlusion=2, return_info=True)
    t0 = time.perf_counter()
    if view == "map":
        img, info = rnd.render(city, cam, radio_map=m, transmitters=[tx], **kw)
    elif view == "paths":
        img, info = rnd.render(city, cam, paths=paths, **kw)
    else:
        img, info = rnd.render(city, cam, transmitters=[tx], receivers=rx, **kw)
    ms_img = round(1e3 * (time.perf_counter() - t0))
    f = os.path.join(tempfile.mkdtemp(), "city.png")
    rnd.save_png(img, f)
    png = base64.b64encode(open(f, "rb").read()).decode()
    rss = m.metric("rss")[0] if m.metric("rss").ndim > 1 else m.metric("rss")
    grid = np.where(street.valid & np.isfinite(rss), rss, np.nan).reshape(len(x), len(x))
    polys = [[_f(bd.footprint[:, 0], 1) + [round(float(bd.footprint[0, 0]), 1)],
              _f(bd.footprint[:, 1], 1) + [round(float(bd.footprint[0, 1]), 1)]] for bd in city.buildings]
    return dict(version=pg.__version__, png=png, w=int(width), h=h, ms_map=ms_map, ms_img=ms_img, ms_paths=ms_paths,
                rays=int(rays), cells=int(street.valid.sum()), coverage=round(100 * float(m.coverage("rss", -100.0)), 1),
                before=[int(v) for v in before.valid.sum(1)], after=[int(v) for v in paths.valid.sum(1)],
                x=_f(x, 1), z=[[None if not np.isfinite(v) else round(float(v), 1) for v in row] for row in grid],
                polys=polys, kernels=bool(getattr(__import__("propagon.kernels", fromlist=["x"]), "HAVE_NUMBA", False)))


_FAMILIES = {
    "macro": ["UMa", "WINNER-C2", "M.2135-UMa", "Berlin-UMa", "Dresden-UMa"],
    "micro": ["UMi", "WINNER-B1", "M.2135-UMi", "mmMAGIC-UMi"],
    "indoor": ["InH-Office-Mixed", "WINNER-A1", "M.2135-InH", "mmMAGIC-Indoor"],
}


def scenario_families(group="macro", fc_ghz=2.6, state="NLOS", links=150):
    """2.16: the same place type in several channel models: path loss, LOS
    probability, and delay spreads measured on generated channels."""
    import time
    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    lo, hi, d_ds = {"macro": (50.0, 1000.0, 200.0), "micro": (15.0, 400.0, 100.0), "indoor": (3.0, 60.0, 20.0)}[group]
    d = np.geomspace(lo, hi, 70)
    out = []
    for name in _FAMILIES[group]:
        sc = pg.get_scenario(name)
        h = sc.h_bs_default
        pl, _ = sc.pathloss(d, np.hypot(d, h - 1.5), h, 1.5, fc_ghz, state == "LOS")
        ds = []
        for i in range(int(links)):
            a = 2 * np.pi * i / int(links)
            rx = pg.Receiver(position=[d_ds * np.cos(a), d_ds * np.sin(a), 1.5])
            rx.track.add_segment(0, state=state)
            ch = pg.Simulation(name, fc=fc_ghz * 1e9, seed=i).run(pg.Transmitter([0.0, 0.0, h]), rx)
            ds.append(float(np.atleast_1d(ch.rms_delay_spread())[0]) * 1e9)
        q = np.sort(ds)
        out.append(dict(name=name, h_bs=h, pl=_f(np.broadcast_to(pl, d.shape), 1),
                        plos=_f(np.broadcast_to(sc.los_probability(d, 1.5), d.shape), 3),
                        ds=_f(q, 2), cdf=_f((np.arange(len(q)) + 0.5) / len(q), 3), median=round(float(np.median(q)), 1)))
    return dict(version=pg.__version__, d=_f(d, 1), d_ds=d_ds, models=out, links=int(links),
                ms=round(1e3 * (time.perf_counter() - t0)))


def satellite_drive(environment="urban", elevation=45.0, distance=2000.0, fc_ghz=2.2, seed=1):
    """2.16: the two-state satellite fading of ITU-R P.681 along a drive."""
    lms = pg.LandMobileSatellite(environment, elevation_deg=float(elevation), fc=fc_ghz * 1e9)
    s = lms.simulate(float(distance), seed=int(seed))
    lv = np.asarray(s.level_db)
    long = np.asarray(lms.simulate(20000.0, seed=int(seed) + 100).level_db)
    x = np.arange(-40.0, 8.1, 2.0)
    good, bad = lms.state_probability()
    dur = lms.mean_durations()
    k = max(1, len(lv) // 1500)
    n = len(lv) // k * k
    low = lv[:n].reshape(-1, k).min(1)            # keep the deep fades when thinning
    dr = 20 * np.log10(np.maximum(np.abs(s.direct), 1e-3))
    return dict(version=pg.__version__, model=repr(lms), x=_f(s.distance[:n:k], 1), level=_f(low, 1), direct=_f(dr[:n].reshape(-1, k).min(1), 1),
                q=_f(x, 1), sim=_f([(long < v).mean() for v in x], 4), ref=_f(np.asarray(lms.cdf(x), dtype=float), 4),
                good=round(100 * float(good)), bad=round(100 * float(bad)), dur={a: round(float(b), 1) for a, b in dur.items()},
                fade10=round(100 * float((long < -10).mean()), 1))


def builder_studio(ds_ns=100.0, echo=True, echo_x=40.0, echo_y=70.0, echo_db=-25.0, seed=7):
    """2.17: edit one link before its channel is made: set the delay spread, add a cluster."""
    warnings.simplefilter("ignore")
    fc = 3.5e9
    sim = pg.Simulation("UMi", fc=fc, seed=int(seed), spread_matching=True)
    tx, rx = pg.Transmitter([0.0, 0.0, 10.0]), pg.Receiver(position=[100.0, 0.0, 1.5])
    b = pg.Builder(sim, tx, rx).generate("large_scale")
    drawn = float(b[0].lsp["DS"])
    b.set_values("DS", float(ds_ns) * 1e-9)
    b.generate()
    n = b[0].clusters.n_clusters
    if echo:
        b.add_clusters([float(echo_x), float(echo_y), 6.0], power_db=float(echo_db), radius=3.0)
    x = b[0]
    ch = x.channel()
    cl, g = x.clusters, x.scatterers
    M = cl.aod.shape[1]
    pw = cl.powers / cl.powers.max()
    own = np.arange(cl.n_clusters) < n
    keep = pw > 1e-3
    lb = g.last_bounce.reshape(-1, M, 3).mean(1)
    p = ch.path_powers()
    d = (ch.delays[0] - ch.delays[0].min()) * 1e9
    first = 1 if cl.k_factor > 0 else 0
    kind = np.zeros(p.size, dtype=int)
    if first:
        kind[0] = 1
    if echo:
        kind[-1] = 2
    e = np.array([float(echo_x), float(echo_y), 6.0])
    extra = np.linalg.norm(e - tx.position) + np.linalg.norm(e - x.rx_position) - x.distance
    return dict(version=pg.__version__, state=ch.state, drawn=round(drawn * 1e9), ds=round(x.lsp["DS"] * 1e9),
                loss=round(float(ch.loss_db[0]), 1), n=int(n), echo_ns=round(extra / pg.SPEED_OF_LIGHT * 1e9),
                sx=_f(lb[keep & own, 0], 1), sy=_f(lb[keep & own, 1], 1), sp=_f(10 * np.log10(pw[keep & own]), 1),
                delay=_f(d, 1), power=_f(10 * np.log10(p + 1e-30), 1), kind=kind.tolist())


def long_drive_paths(transition="paired", seed=5):
    """2.17: how the clusters of one segment replace those of the previous one."""
    warnings.simplefilter("ignore")
    sim = pg.Simulation("UMi", fc=3.5e9, seed=int(seed))
    tr = pg.Track.linear(start=[60.0, 40.0, 1.5], heading=20.0, distance=60.0, speed=10.0, spacing=0.25)
    ch = sim.run(pg.Transmitter([0.0, 0.0, 10.0]), pg.Receiver(tr), segment_length=20.0, overlap=0.6,
                 transition=transition)
    p = np.sum(np.abs(ch.coeff) ** 2, axis=(1, 2))
    k = np.ones(8) / 8
    p = np.stack([np.convolve(p[:, i], k, "same") for i in range(p.shape[1])], 1)
    local = 10 * np.log10(p / p.sum(1, keepdims=True) + 1e-12)     # share of each path in the power
    use = np.flatnonzero(local.max(0) > -15)
    first = np.array([np.argmax(local[:, i] > -25) for i in use])
    last = np.array([len(p) - np.argmax(local[::-1, i] > -25) for i in use])
    order = use[np.lexsort((last, first))]
    ref = p.sum(1).max()
    alive = (local > -25).sum(1)
    sf = {}
    step = np.array([0.0, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0])
    for mode in ("rx", "both"):
        s = pg.Simulation("UMi", fc=3.5e9, seed=int(seed), link_consistency=mode)
        P = np.stack([150.0 * np.ones(400), 40.0 * np.arange(400), np.full(400, 1.5)], 1)
        ref_tx = np.stack([np.zeros(400), 40.0 * np.arange(400), np.full(400, 10.0)], 1)
        if mode == "both":
            f = s.fields.multi(("link", "lsp", "NLOS", "SF"), 13.0, 1, dual=True)
            a = f.normal(P, ref_tx)
            sf[mode] = _f([np.corrcoef(a, f.normal(P, ref_tx + [q, 0, 0]))[0, 1] for q in step], 3)
        else:
            fs = [s.fields.get(("lsp", (q,), "NLOS", "SF"), 13.0)(P) for q in step]
            sf[mode] = _f([np.corrcoef(fs[0], v)[0, 1] for v in fs], 3)
    return dict(version=pg.__version__, s=_f(tr.distances, 2), alive=alive.tolist(), step=step.tolist(), corr=sf,
                paths=[[None if v < -30 else round(float(v), 1) for v in local[::2, i]] for i in order],
                total=_f(10 * np.log10(p.sum(1) / ref), 1))


def replay_drive(route="0 NLOS, 60 LOS, 110 NLOS, 210 LOS, 240 NLOS, 320 LOS, 345 NLOS", height=125.0, scenario="Berlin-UMa",
                 seed=4):
    """2.19: a 500 m drive with a hand-made list of LOS and NLOS stretches, and its MATLAB file."""
    import base64
    import os
    import tempfile
    warnings.simplefilter("ignore")
    states = []
    for part in str(route).replace(";", ",").split(","):
        if not part.strip():
            continue
        at, state = part.split()
        state = state.upper()
        if state not in ("LOS", "NLOS"):
            raise ValueError("write every stretch as its start in metres and LOS or NLOS, such as 60 LOS")
        states.append((min(max(float(at), 0.0), 499.0), state))
    states.sort()
    if not states or states[0][0] > 0:
        states.insert(0, (0.0, "NLOS"))
    step = 0.5
    tr = pg.Track.linear(start=[90.0, -80.0, 1.5], heading=-120.0, distance=500.0, spacing=step, speed=10.0)
    for at, state in states:
        tr.add_segment(int(at / step), state=state)
    sim = pg.Simulation(scenario, fc=2.53e9, seed=int(seed))
    ch = sim.run(pg.Transmitter([0.0, 0.0, float(height)]), pg.Receiver(track=tr))
    d = np.arange(tr.n_snapshots) * step
    p = np.asarray(ch.received_power_db())
    h = ch.frequency_response(20e6, 256, excess_delay=False)[:, :, 0, 0]
    pdp = 10 * np.log10(np.abs(np.fft.ifft(h, axis=1)) ** 2 + 1e-30)
    n = int(np.clip(np.percentile(ch.delays.max(1), 90) * 20e6 * 1.15, 40, 200))
    top = float(pdp.max())
    los = np.zeros(d.size, bool)
    ends = [a for a, _ in states[1:]] + [1e9]
    for (a, s), b in zip(states, ends):
        los[(d >= a) & (d < b)] = s == "LOS"
    k = np.ones(9) / 9                                            # average over 4.5 m of fast fading
    smooth = 10 * np.log10(np.convolve(np.pad(10 ** (p / 10), 4, "edge"), k, "valid"))
    path = os.path.join(tempfile.mkdtemp(), "drive.mat")
    pg.save_channels(path, ch, compress=True)
    with open(path, "rb") as f:
        mat = f.read()
    part = pg.load_channels(path, snapshots=slice(0, 100))[(1, 1)]
    os.remove(path)
    return dict(version=pg.__version__, d=_f(d[::4], 1), total=_f(smooth[::4], 1), delay=_f(np.arange(n) / 20.0, 2),
                pdp=[[None if v < top - 55 else round(float(v), 1) for v in row[:n]] for row in pdp[::4]],
                stretches=[dict(a=a, b=min(b, 500.0), state=s) for (a, s), b in zip(states, ends)],
                p_los=round(float(np.median(p[los])), 1) if los.any() else None,
                p_nlos=round(float(np.median(p[~los])), 1) if (~los).any() else None,
                n=int(ch.n_snapshots), paths=int(ch.n_paths), kb=round(len(mat) / 1024), part=int(part.n_snapshots),
                mat=base64.b64encode(mat).decode())


def steer_beam(rows=4, cols=8, azimuth=25.0, elevation=-10.0, spacing=0.5):
    """2.19: radiated power of a planar array steered with maximum-ratio transmission."""
    from propagon.plotting import mrt_pattern
    arr = pg.AntennaArray(int(rows), int(cols), "V", "3gpp", v_spacing=float(spacing), h_spacing=float(spacing))
    az, el = np.arange(-90.0, 90.1, 2.0), np.arange(-90.0, 90.1, 2.0)
    g = mrt_pattern(arr, float(azimuth), float(elevation), az, el, fc=3.5e9)
    ie, ia = np.unravel_index(np.argmax(g), g.shape)
    at = float(mrt_pattern(arr, float(azimuth), float(elevation), [float(azimuth)], [float(elevation)], fc=3.5e9)[0, 0])
    db = 10 * np.log10(np.maximum(g, 1e-9))
    fine = np.arange(-90.0, 90.1, 0.5)
    cut = 10 * np.log10(np.maximum(mrt_pattern(arr, float(azimuth), float(elevation), fine, [float(elevation)],
                                               fc=3.5e9)[0], 1e-9))
    return dict(version=pg.__version__, az=az.tolist(), el=el.tolist(), peak=round(float(db.max()), 1),
                at=round(10 * np.log10(at), 1), peak_az=float(az[ia]), peak_el=float(el[ie]), fine=fine.tolist(),
                cut=_f(np.maximum(cut, db.max() - 40), 1), map=[[round(float(max(v, db.max() - 35)), 1) for v in r] for r in db])


def fast_fading_calibration(scenario="UMa", config=2, metric="sv_max", n_ue=150, seed=1):
    """2.19: the fast-fading calibration of TR 38.901 against the curves of all companies."""
    from propagon.calibration import PERCENTILES, full_reference, run_full_calibration
    warnings.simplefilter("ignore")
    r = run_full_calibration(scenario, 6e9, config=int(config), n_ue=int(n_ue), seed=int(seed))
    out = {}
    for m, v in r.metrics.items():
        ref = full_reference(scenario, 6, m, int(config))
        if ref is None:
            continue
        out[m] = dict(ours=_f(r.percentiles(m), 2), median=_f(ref["median"], 2), low=_f(ref["low"], 2), high=_f(ref["high"], 2),
                      companies=int(ref["companies"]))
    return dict(version=pg.__version__, percent=[float(q) for q in PERCENTILES], metrics=out, users=int(n_ue))


def hill_link(height=90.0, at=8.0, fc_mhz=900.0, h_tx=30.0, h_rx=1.5, clutter="none"):
    """2.21: terrain models of ITU-R and NTIA behind a hill, along a 20 km route."""
    from propagon import empirical, itu
    warnings.simplefilter("ignore")
    fc, h_tx, h_rx = float(fc_mhz) * 1e6, float(h_tx), float(h_rx)
    x = np.linspace(0.0, 20.0, 201)
    ground = 100.0 + float(height) * np.exp(-((x - float(at)) / 1.5) ** 2) + 8.0 * np.sin(1.3 * x)
    ends = np.arange(20, 201, 4)
    cover = 0.0 if clutter == "none" else clutter
    out = {k: [] for k in ("ITU-R P.1812", "Longley-Rice", "Free space")}
    for n in ends:
        p = pg.PathProfile(x[:n + 1], ground[:n + 1], clutter=cover)
        d = x[n] * 1000.0
        out["ITU-R P.1812"].append(float(itu.p1812(p, fc, h_tx=h_tx, h_rx=h_rx).loss))
        out["Longley-Rice"].append(float(pg.longley_rice(p, fc, h_tx=h_tx, h_rx=h_rx).loss))
        out["Free space"].append(20 * np.log10(4 * np.pi * d * fc / pg.SPEED_OF_LIGHT))
    hata = empirical.extended_hata(x[ends] * 1000.0, fc, h_tx, h_rx, area="suburban")
    ray = np.linspace(ground[0] + h_tx, ground[-1] + h_rx, x.size)
    return dict(version=pg.__version__, x=_f(x, 2), ground=_f(ground, 1), ray=_f(ray, 1), d=_f(x[ends], 2),
                loss={**{k: _f(v, 1) for k, v in out.items()}, "Extended Hata": _f(hata, 1)},
                blocked=bool(np.any(ground[1:-1] > ray[1:-1])))


def street_walk(scenario="UMi", fc_ghz=28.0, length=60.0, los="draw", building="none", seed=7):
    """2.21: a user walks through the measurement-based model."""
    warnings.simplefilter("ignore")
    start = {"UMi": (60.0, 10.0), "UMa": (120.0, 100.0), "RMa": (400.0, 35.0), "InF": (15.0, 8.0)}[scenario]
    step = 0.25
    tr = pg.Track.linear(start=[start[0], 0.0, 1.5], heading=90.0, distance=float(length), spacing=step, speed=1.5)
    m = pg.TCSLModel(scenario, seed=int(seed), h_bs=start[1], building=None if building == "none" else building)
    ch = m.channel(pg.Transmitter([0.0, 0.0, start[1]]), pg.Receiver(track=tr), float(fc_ghz) * 1e9,
                   los={"draw": None, "LOS": True, "NLOS": False}[los])
    p = np.abs(ch.coeff[:, 0, 0]) ** 2
    d0 = np.linalg.norm(ch.rx_positions - ch.tx_position, axis=1) / pg.SPEED_OF_LIGHT
    excess = (ch.delays - d0[:, None]) * 1e9
    top = float(np.percentile(excess[p > p.max(1, keepdims=True) * 1e-2], 98))
    bins = np.linspace(0.0, max(top, 20.0), 81)
    pdp = np.zeros((len(p), 80))
    k = np.digitize(excess, bins) - 1
    for i in range(len(p)):
        ok = (k[i] >= 0) & (k[i] < 80)
        np.add.at(pdp[i], k[i][ok], p[i][ok])
    db = 10 * np.log10(pdp / pdp.max(1, keepdims=True) + 1e-30)       # relative to the strongest path of each place
    mean = (p * ch.delays).sum(1) / p.sum(1)
    ds = np.sqrt(np.maximum((p * ch.delays ** 2).sum(1) / p.sum(1) - mean ** 2, 0)) * 1e9
    s = tr.distances
    at = [0.0] + [0.5 * (s[a["stop"] - 1] + s[b["start"]]) for a, b in zip(ch.segments, ch.segments[1:])] + [s[-1]]
    return dict(version=pg.__version__, d=_f(s, 2), delay=_f(bins[:-1] + 0.5 * bins[1], 1),
                pdp=[[None if v < -30 else round(float(v), 1) for v in row] for row in db],
                loss=_f(ch.loss_db, 1), ds=_f(ds, 1), median_ds=round(float(np.median(ds)), 1),
                segments=[dict(a=round(float(a), 1), b=round(float(b), 1), state=q["state"])
                          for q, a, b in zip(ch.segments, at, at[1:])])


def cost_walk(parameters="indoor-los", length=5.0, gain=True, seed=2):
    """2.21: COST 2100 clusters seen by a walking user."""
    warnings.simplefilter("ignore")
    indoor = parameters.startswith("indoor")
    size = 6.0 if indoor else 60.0
    x0, bs = (5.0, [0.0, 0.0, 2.0]) if indoor else (70.0, [0.0, 0.0, 10.0])
    walk = float(length) * (1.0 if indoor else 10.0)
    m = pg.COST2100Model(parameters, fc=2.6e9, bs=bs, seed=int(seed), mpc_gain=bool(gain),
                         area=((x0 - size / 2, x0 + size / 2), (-size, size)))
    tr = pg.Track.linear(start=[x0, -walk / 2, 1.5], heading=90.0, distance=walk, n_snapshots=81, speed=1.0)
    q = tr.positions
    seen = m.visible(q)
    ch = m.channel(pg.Receiver(track=tr))
    p = np.abs(ch.coeff[:, 0, 0]) ** 2
    ids = np.asarray(ch.path_info["cluster"])
    share = np.stack([p[:, ids == i].sum(1) for i in np.unique(ids[ids >= 0])], 1) / p.sum(1, keepdims=True)
    order = np.argsort(-share.max(0))[:12]
    order = order[np.argsort(np.argmax(share[:, order], 0))]
    db = 10 * np.log10(np.maximum(share[:, order], 1e-9))
    keep = [int((seen[0] & seen[i]).sum()) for i in range(len(q))]
    return dict(version=pg.__version__, d=_f(tr.distances, 2), visible=seen.sum(1).astype(int).tolist(), kept=keep,
                clusters=list(range(1, len(order) + 1)), mean=round(float(m.visible_clusters), 1),
                share=[[None if v < -40 else round(float(v), 1) for v in r] for r in db], paths=int(ch.n_paths))


def benchmark(task="beam-spatial", split="test", share=1.0, folder="/home/pyodide/bench"):
    """Benchmarks: the reference methods of one task run on the frozen test data and are
    scored with the same code as the leaderboard. ``share``: part of the training set used."""
    import os
    import time
    from propagon import benchmarks as B
    os.environ[B.core.ENV_DIR] = folder
    t = B.task(task)
    s = B.load(task, split)
    methods = {"beam-spatial": ["strongest-measured", "interpolation", "knn", "network"],
               "beam-temporal": ["strongest-measured", "network-last", "network"],
               "csi-prediction": ["hold", "ar-beam"],
               "positioning": ["strongest-station", "time-of-arrival", "fingerprint-knn"],
               "measured-rss": ["station-mean", "log-distance", "twin", "live-twin"]}[task]
    info = B.baselines(task)
    tr, n_full = None, 0
    if any(info[m]["trained"] for m in methods):
        tr = B.load(task, "train")
        n_full = len(tr)
        rng = np.random.default_rng(0)
        if task == "measured-rss":                  # whole transmitter positions; a quarter at most, for speed
            ids = np.unique(tr.inputs["sample"])
            tr = tr.subset(np.isin(tr.inputs["sample"], rng.permutation(ids)[:max(40, int(len(ids) * share / 4))]))
        else:
            tr = tr.subset(np.sort(rng.permutation(n_full)[:max(150, int(n_full * share))]))
    pub = {r["method"]: r["value"] for r in B.leaderboard(task, split)}
    rows, curves = [], []
    q = np.linspace(0, 100, 101)
    for m in methods:
        t0 = time.time()
        p = B.run_baseline(task, m, s, tr)
        dt = time.time() - t0
        r = B.score(task, p, s, 100)
        if task.startswith("beam"):
            y = s.targets["rsrp"]
            i = p["scores"].argmax(-1)[..., None]
            e = (y.max(-1, keepdims=True) - np.take_along_axis(y, i, -1)).ravel()
        elif task == "positioning":
            e = np.linalg.norm(p["position"] - s.targets["position"], axis=1)
        elif task == "csi-prediction":
            h = s.targets["h"]
            e = 10 * np.log10((np.abs(p["h"] - h) ** 2).sum((1, 2, 3, 4)) / (np.abs(h) ** 2).sum((1, 2, 3, 4)))
        else:
            up = s.targets["rss_dbm"] >= s.inputs["floor_dbm"] + s.meta["margin_db"]
            e = np.abs(p["rss_dbm"] - s.targets["rss_dbm"])[up]
        rows.append(dict(method=m, title=info[m]["title"], value=round(r[t.primary], 2), ci=_f(r["ci95"], 2),
                         published=round(pub[m], 2) if m in pub else None, seconds=round(dt, 1),
                         more={k: round(v, 2) for k, v in r.items() if isinstance(v, float) and k != t.primary}))
        curves.append(dict(name=info[m]["title"], x=_f(np.percentile(e, q), 3)))
    rows.sort(key=lambda r: r["value"], reverse=t.higher)
    return dict(version=pg.__version__, title=t.title, question=t.question, primary=t.primary, unit=t.unit, higher=t.higher,
                shift=t.shift, n_test=len(s), n_train=0 if tr is None else len(tr), n_full=n_full, rows=rows, curves=curves,
                y=_f(q / 100, 2), xlabel={"beam-spatial": "RSRP lost by the chosen beam (dB)", "beam-temporal": "RSRP lost by the chosen beam (dB)",
                                          "positioning": "Position error (m)", "csi-prediction": "Prediction error of one device (NMSE, dB)",
                                          "measured-rss": "Absolute error of one link (dB)"}[task])


def learned_calibration(n_links=10, site="cnode-ustar-dd-b210", noise_floor=True, prior_factor=1.6, seed=1):
    """v2.23 learned calibration on two published measurement sets. (a) POWDER campus: the
    path loss of every fixed receiver from ``n_links`` training links each, tested on the
    dataset's own random test split against least squares per receiver. (b) 22 reflections off
    a glass wall at 234 and 318 GHz: permittivity and reflection loss with intervals."""
    import time
    from propagon import ai
    from propagon.ai import bayes
    from propagon.ai import calibration as C
    from system_demos import _twin_data
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(int(seed))
    n = int(np.clip(n_links, 2, 50))
    sampler = dict(chains=4, draws=1000, warmup=500, seed=int(seed))
    D = _twin_data()
    data, noise = D["data"], D["noise"]
    s = data.site.astype(str)
    d = np.hypot(*(data.tx[data.sample] - data.rx).T)
    floor = np.array([noise.get(v, np.nan) for v in s]) + 3
    use = np.isfinite(floor) & (d > 10)
    test = D["test"]["random"][data.sample]
    rss = np.maximum(data.rss, floor)
    below = data.rss < floor
    names = sorted(set(s[use].tolist()))
    site = site if site in names else names[0]
    tr = np.concatenate([rng.permutation(np.flatnonzero(use & ~test & (s == v)))[:n] for v in names])
    if not noise_floor:
        tr = tr[~below[tr]]
    t0 = time.time()
    p = ai.infer_pathloss(d[tr], -rss[tr], site=s[tr], censored=below[tr], **sampler)
    t_path = time.time() - t0
    fitted = [v for v in names if v in set(s[tr].tolist())]
    Y, M, L = [], [], []
    inside, total = 0, 0
    for v in fitted:
        te = use & test & (s == v)
        q = p.predict(d[te], site=v)
        lim = -floor[te]
        y = -rss[te]
        k = tr[(s[tr] == v) & ~below[tr]]
        X = np.c_[np.ones(len(k)), np.log10(d[k])]
        ls = (np.c_[np.ones(te.sum()), np.log10(d[te])] @ np.linalg.lstsq(X, -rss[k], rcond=None)[0]
              if len(k) >= 3 else np.full(te.sum(), np.nan))
        Y.append(y)
        M.append(np.minimum(q["mean"], lim))
        L.append(np.minimum(ls, lim))
        inside += int(np.sum((y >= np.minimum(q["low"], lim)) & (y <= np.minimum(q["high"], lim))))
        total += len(y)
    Y, M, L = map(np.concatenate, (Y, M, L))
    L = np.where(np.isfinite(L), L, np.nanmedian(L))
    rms = lambda e: round(float(np.sqrt(np.mean(e ** 2))), 1)                     # noqa: E731
    dd = np.geomspace(max(20.0, d[use].min()), d[use].max(), 40)
    show = site if site in fitted else fitted[0]
    q = p.predict(dd, site=show)
    te = np.flatnonzero(use & test & (s == show))
    te = rng.permutation(te)[:250]
    k = tr[s[tr] == show]
    ex = []
    for v in fitted:
        m, lo, hi = p.site(v)["exponent"]
        ex.append(dict(site=v, m=round(m, 2), lo=round(lo, 2), hi=round(hi, 2)))
    m, lo, hi = p.site(None)["exponent"]
    out = dict(version=pg.__version__, site=show, n_train=int(len(tr)), n_below=int(below[tr].sum()),
               n_test=int(total), rmse=rms(M - Y), rmse_ls=rms(L - Y), cover=round(100 * inside / total),
               sigma=round(p.median("sigma"), 1), t_path=round(t_path, 1), ok=bool(p.converged),
               rhat=round(max(p.rhat.values()), 3),
               curve=dict(d=_f(dd, 1), mean=_f(-q["mean"], 1), low=_f(-q["low"], 1), high=_f(-q["high"], 1),
                          floor=round(float(floor[k][0]), 1)),
               train=dict(d=_f(d[k], 1), y=_f(rss[k], 1)), test=dict(d=_f(d[te], 1), y=_f(rss[te], 1)),
               exponents=ex, new=[round(m, 2), round(lo, 2), round(hi, 2)])

    loss, inc, f, rx = ai.glass_wall_measurements()
    itu = pg.get_material("itu-glass")
    e0 = itu.relative_permittivity(f[0])
    pf = float(np.clip(prior_factor, 1.1, 3.0))
    prior = bayes.LogNormal(e0, pf, shift=1.0)
    t0 = time.time()
    g = ai.infer_reflections(inc, loss, f, "itu-glass", group=rx, priors={"itu-glass.eps_r": prior}, **sampler)
    x = np.linspace(2, 14, 61)
    c = 0.5 * (x[1:] + x[:-1])
    pr = 1 + (e0 - 1) * pf ** rng.standard_normal(200000)
    hist = lambda v: _f(np.histogram(v, x)[0] / len(v) / (x[1] - x[0]), 4)        # noqa: E731
    a = np.linspace(0, 80, 41)
    lo, hi = g.interval("itu-glass.eps_r")
    out["glass"] = dict(t=round(time.time() - t0, 1), eps=round(g.median("itu-glass.eps_r"), 1), lo=round(lo, 1),
                        hi=round(hi, 1), itu=round(float(e0), 1), x=_f(c, 2), prior=hist(pr),
                        post=hist(g["itu-glass.eps_r"]), learned=round(100 * g.learned("itu-glass.eps_r")),
                        sigma_learned=round(100 * g.learned("itu-glass.sigma")), a=_f(a, 1), ok=bool(g.converged),
                        bands=[])
    for fq in sorted(set(f.tolist())):
        b = g.loss("itu-glass", a, fc=fq)
        m = f == fq
        out["glass"]["bands"].append(dict(
            ghz=round(fq / 1e9), mean=_f(b["mean"], 2), low=_f(b["low"], 2), high=_f(b["high"], 2),
            itu=_f(C.reflection_loss_db(a, itu.relative_permittivity(fq), itu.conductivity(fq), fq), 2),
            inc=_f(inc[m], 1), loss=_f(loss[m], 2)))
    return out

def model_hub(model_id="neural-radio-map"):
    """v3.0 model hub: the card of one trained model, its file hash and its
    check rerun in the browser, against the value on the card."""
    import time
    from propagon.ai import hub
    warnings.simplefilter("ignore")
    t0 = time.time()
    c = hub.card(model_id)
    hash_ok = hub.sha256(c.path()) == c.sha256
    t1 = time.time()
    v = hub.run_check(model_id, hub.SPECS[model_id].load(None))
    t2 = time.time()
    ok = bool(hash_ok and abs(v - c.check["value"]) <= c.check["tolerance"])
    d = c.to_dict()
    return dict(version=pg.__version__, card=d, hash_ok=bool(hash_ok), value=float(v), expected=c.check["value"],
                ok=ok, ms_hash=round((t1 - t0) * 1e3), ms_check=round((t2 - t1) * 1e3),
                all=[dict(id=x.id, name=x.name, task=x.task) for x in hub.models()])


_MM = {}


def _mm_place(place):
    """Scene, streets and the roadside unit's place (a junction) of a demo map."""
    from propagon import multimodal as mm
    if place not in _MM:
        if place == "oakland":
            f = os.path.join(os.path.dirname(__file__), "data", "west_oakland.osm")
            scene = pg.from_osm(f)
            net = mm.streets_from_osm(f, origin=scene.origin)
            c = np.mean(np.array(scene.bounds())[:, :2], axis=0)
            junctions = np.nonzero(net.degree >= 3)[0]
            at = net.nodes[junctions[np.argmin(np.linalg.norm(net.nodes[junctions] - c, axis=1))]]
            net = net.clip((at[0] - 130, at[0] + 130), (at[1] - 130, at[1] + 130)).largest_component()
        else:
            scene, net, at = pg.city_grid(4, 4, seed=2, material="itu-brick"), mm.grid_streets(4, 4), np.zeros(2)
        _MM[place] = scene, net, at
    return _MM[place]


def multimodal_scene(place="grid", sensor="rsu", picture="rgb", vehicles=24, people=16, frame=0, fog=0.0, beams=32, seed=1):
    """3.1: traffic on streets, one camera, one LiDAR and the ray-traced
    channels to every road user at the same moment."""
    import base64
    import tempfile
    import time
    from propagon import multimodal as mm
    warnings.simplefilter("ignore")
    if int(vehicles) + int(people) < 1:
        raise ValueError("add at least one vehicle or person")
    scene, net, at = _mm_place(place)
    t0 = time.perf_counter()
    traffic = mm.simulate_traffic(net, int(vehicles), int(people), duration=10.0, dt=0.5, seed=int(seed), scene=scene)
    ms_traffic = round(1e3 * (time.perf_counter() - t0))
    i = int(np.clip(round(float(frame) / 0.5), 0, len(traffic) - 1))
    corner = np.r_[at - 9.3, 6.0]
    size = dict(width=384, height=216, samples=1)
    host = None
    if sensor == "car":
        cars = [n for k, n in enumerate(traffic.names) if traffic.kinds[k] == "car" and traffic.present[i, k]]
        if not cars:
            raise ValueError("no car is on the streets at this moment; add vehicles")
        host = min(cars, key=lambda n: np.linalg.norm(traffic.position[i, traffic.index(n), :2] - at))
        cam = mm.CameraSensor("camera", (0.3, 0, 1.6), host=host, pitch=3, fov_deg=50, **size)
        lid = mm.Lidar("lidar", (-0.3, 0, 1.9), host=host, channels=16, azimuth_step=1.0, extinction=float(fog))
    elif sensor == "drone":
        cam = mm.CameraSensor("camera", (*at, 49.5), pitch=89.9, fov_deg=60, **size)
        lid = mm.Lidar("lidar", (*at, 49.5), channels=32, fov_deg=(-89.0, -40.0), azimuth_step=2.0, extinction=float(fog))
    else:
        cam = mm.CameraSensor("camera", tuple(corner), yaw=45, pitch=18, fov_deg=65, **size)
        lid = mm.Lidar("lidar", tuple(corner), channels=24, fov_deg=(-60.0, 5.0), azimuth_step=1.0, extinction=float(fog))
    t0 = time.perf_counter()
    seq = mm.record(scene, traffic, {"rsu": tuple(corner)}, "all", 28e9, cameras=[cam], lidars=[lid], streets=net,
                    times=[traffic.times[i]], rgb=picture == "rgb", max_depth=1, diffraction=True)
    ms_record = round(1e3 * (time.perf_counter() - t0))
    shot, sweep = seq.data("camera", 0), seq.data("lidar", 0)
    if picture == "labels":
        img = mm.colorize_labels(shot["labels"])
    elif picture == "depth":
        d = shot["depth"]                                  # near is bright, on a log scale; the sky is black
        near, far = np.percentile(d[np.isfinite(d)], [1, 99]) if np.isfinite(d).any() else (1.0, 2.0)
        g = 40 + 215 * (1 - np.log(np.clip(d, near, far) / near) / max(np.log(far / near), 1e-6))
        img = np.repeat(np.where(np.isfinite(d), g, 0).astype(np.uint8)[..., None], 3, axis=2)
    else:
        img = shot["rgb"]
    f = os.path.join(tempfile.mkdtemp(), "camera.png")
    pg.save_png(img, f)
    png = base64.b64encode(open(f, "rb").read()).decode()
    t = seq.link_table("rsu")
    now = seq.traffic
    ok = t["present"][0]
    state = np.where(t["blocker"][0] == -1, 0, np.where(t["blocker"][0] == -2, 1, 2))
    P = seq.beam_powers("rsu", n_beams=int(beams), orientation=(45, 0, 0))[0]
    users = []
    for k, n in enumerate(seq.receivers):
        if not ok[k]:
            continue
        j = now.index(n)
        L, W = now.dims[j][:2]
        a = np.deg2rad(now.heading[0, j])
        c = np.array([[L, W], [L, -W], [-L, -W], [-L, W]]) / 2 @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        c = c + now.position[0, j, :2]
        g = float(t["gain_db"][0, k])
        users.append(dict(name=n, state=int(state[k]), x=_f(c[:, 0], 2), y=_f(c[:, 1], 2), d=round(float(t["distance"][0, k]), 1),
                          gain=round(g, 1) if np.isfinite(g) else None, beam=int(P[k].argmax()) if np.isfinite(P[k]).any() else None))
    lo, hi = at - 105.0, at + 105.0
    polys = []
    for b in scene.buildings:
        q = b.footprint
        if (q.max(0) > lo).all() and (q.min(0) < hi).all():
            polys.append([_f(np.r_[q[:, 0], q[0, 0]], 1), _f(np.r_[q[:, 1], q[0, 1]], 1)])
    pts = sweep["world"]
    gap = traffic.min_clearance(i)
    gap = np.inf if gap is None else float(gap)
    street = [[_f(s.line[:, 0], 1), _f(s.line[:, 1], 1), round(2 * float(s.half_width), 1)] for s in net.streets]
    return dict(png=png, users=users, polys=polys, streets=street, lo=_f(lo), hi=_f(hi), rsu=_f(corner), host=host,
                px=_f(pts[:, 0], 1), py=_f(pts[:, 1], 1), pl=[int(v) for v in sweep["labels"]], n_lidar=len(pts),
                n_boxes=len(shot["boxes"]), clearance=round(gap, 2) if np.isfinite(gap) else None,
                t=float(traffic.times[i]), ms_traffic=ms_traffic, ms_record=ms_record, version=pg.__version__)


def interop_check(tool="insite", fc_ghz=3.5, max_depth=2, change="none"):
    """3.2: write traced paths and their city in another tool's format, read them
    back, trace the imported (or a changed) city again and compare path by path."""
    import os
    import tempfile
    import time
    from propagon import atlas, interop
    warnings.simplefilter("ignore")
    fc = float(fc_ghz) * 1e9
    city = pg.city_grid(3, 3, seed=2)
    tx = np.array([[-42.0, -42.0, 10.0]])
    rx = np.array([[40.0, -40.0, 1.5], [0.0, -42.0, 1.5], [-42.0, 30.0, 1.5], [40.0, 20.0, 1.5], [-100.0, -40.0, 1.5]])
    ours = atlas.trace_scenario("city", city, {"bs": tx}, {"ue": rx}, fc, max_depth=int(max_depth), mixed=True,
                                wall_model="slab")
    d = tempfile.mkdtemp()
    t0 = time.perf_counter()
    if tool == "insite":
        interop.save_insite(ours, d)
        files = sorted((f, os.path.getsize(os.path.join(d, f))) for f in os.listdir(d))
        back = interop.load_insite(d, fc=fc)
        name = next(f for f, _ in files if ".paths." in f)
        with open(os.path.join(d, name)) as fh:
            text = "".join(fh.readlines()[21:60])
    else:
        arrays = interop.to_sionna(ours)
        f = os.path.join(d, "paths.npz")
        np.savez_compressed(f, **arrays)
        pg.save_scene(city, os.path.join(d, "scene.xml"), fc=fc)
        files = [(g, os.path.getsize(os.path.join(d, g))) for g in ("paths.npz", "scene.xml")]
        back = interop.load_sionna(f, scene=os.path.join(d, "scene.xml"))
        name = "paths.npz"
        text = "\n".join("%-13s %-22s %s" % (k, v.shape, v.dtype) for k, v in arrays.items())
    ms_io = round(1e3 * (time.perf_counter() - t0))
    link = back.links[0]
    file_paths = back.paths(link["tx_set"], link["rx_set"], link["fc"], 0)
    kept = interop.compare_paths(ours.paths("bs", "ue", fc, 0), file_paths)
    if change != "none":                                  # what a wrong scene looks like
        other = pg.city_grid(3, 3, seed=2)
        if change == "metal":
            for k in range(len(other.buildings)):
                other.set_material(k, "itu-metal")
        else:
            other.remove(4)                              # the block in the middle
        back.set_scene(other)
    t0 = time.perf_counter()
    r = interop.regenerate(back)
    ms = round(1e3 * (time.perf_counter() - t0))

    def dots(p):
        ok = p.valid & (np.abs(p.a[..., 0, 0]) > 1e-9)
        return dict(x=_f(p.delay[ok] * 1e6, 4), y=_f(20 * np.log10(np.abs(p.a[..., 0, 0][ok])), 2))
    new = r["paths"][0]
    g = [np.sum(np.where(p.valid, np.abs(p.a[..., 0, 0]) ** 2, 0), 1) for p in (file_paths, new)]
    return dict(files=[dict(name=a, kb=round(b / 1024, 1)) for a, b in files], text=text, shown=name, ms_io=ms_io, ms=ms,
                kept=kept["matched"], total=int(file_paths.valid.sum()), matched=r["matched"], only_file=r["only_a"],
                only_new=r["only_b"], max_db=r["path_gain_diff_db"]["max"], error=r["field_error"],
                imported=dots(file_paths), traced=dots(new), users=list(range(1, len(rx) + 1)),
                total_file=_f(10 * np.log10(g[0]), 2), total_new=_f(10 * np.log10(np.maximum(g[1], 1e-30)), 2),
                version=pg.__version__)


def link_tools(source="city", tool="sionna", user=1, columns=4):
    """3.3: one Propagon channel as Sionna, NeoRadium and the 5G Toolbox receive it."""
    from propagon import atlas, interop
    warnings.simplefilter("ignore")
    fc = 3.5e9
    bs, ue = pg.AntennaArray(rows=1, cols=int(columns)), pg.AntennaArray(rows=1, cols=2)
    times = np.arange(14) / 28e3
    if source == "city":
        rx = np.array([[40.0, -40.0, 1.5], [0.0, -42.0, 1.5], [-42.0, 30.0, 1.5], [40.0, 20.0, 1.5], [-100.0, -40.0, 1.5]])
        sc = atlas.trace_scenario("city", pg.city_grid(3, 3, seed=2), {"bs": np.array([[-42.0, -42.0, 10.0]])},
                                  {"ue": atlas.DeviceSet("ue", rx, velocities=[10.0, 0.0, 0.0])}, fc, max_depth=2)
        origin = sc.paths("bs", "ue", fc, 0)
        i = int(user) - 1
        ch = origin.to_channel(bs, ue, rx_index=[i], times=times)[0]
    else:
        ch = pg.Simulation("UMi", fc=fc, seed=int(user)).run(
            pg.Transmitter(position=[0, 0, 10], array=bs), pg.Receiver(position=[60, 25, 1.5], array=ue))
        origin, i = ch, 0
    a, tau = interop.cir_arrays(ch, dtype=np.complex128)
    f = (np.arange(272) - 136) * 360e3 / 4
    h = a[0, 0, 0, 0, :, 0] @ np.exp(-2j * np.pi * tau[0, 0][:, None] * f)
    d = ch.delays[0] - ch.delays[0].min()
    ref = ch.coeff[0, 0, 0] @ np.exp(-2j * np.pi * d[:, None] * f)
    gains = np.transpose(ch.coeff, (0, 3, 2, 1))
    if tool == "sionna":
        shapes = [["a", list(a.shape), "num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps"],
                  ["tau (s)", list(tau.shape), "num_rx, num_tx, num_paths"]]
    elif tool == "neoradium":
        shapes = [["path gains", [15, *ch.coeff.shape[1:]], "symbols + 1, receive antennas, transmit antennas, paths (per slot)"],
                  ["path delays (ns)", [ch.n_paths], "paths"]]
    else:
        shapes = [["pathGains", list(gains.shape), "snapshots, paths, transmit antennas, receive antennas"],
                  ["pathDelays (s)", list(ch.delays.shape), "snapshots, paths"], ["sampleTimes (s)", [len(gains), 1], "snapshots"]]
    prof = interop.cdl_profile(origin, i, fc=fc)
    n = min(len(prof["PathDelays"]), 12)
    rows = [[k + 1, *[round(float(prof[c][k]) * s, 1) for c, s in (("PathDelays", 1e9), ("AveragePathGains", 1), ("AnglesAoD", 1),
             ("AnglesAoA", 1), ("AnglesZoD", 1), ("AnglesZoA", 1))]] for k in range(n)]
    p = np.mean(np.abs(ch.coeff[0]) ** 2, axis=(0, 1))
    keep = p > p.max() * 1e-6
    return dict(shapes=shapes, rows=rows, clusters=len(prof["PathDelays"]), los=bool(prof["HasLOSCluster"]),
                delay=_f(d[keep] * 1e9, 1), power=_f(10 * np.log10(p[keep]), 2), f=_f(f / 1e6, 2),
                h=_f(20 * np.log10(np.abs(h)), 3), ref=_f(20 * np.log10(np.abs(ref)), 3), paths=int(ch.n_paths),
                error=float(np.abs(h - ref).max() / np.abs(ref).max()), version=pg.__version__)


_CROSS_TOOL = {}


def cross_tool(link=0, snr=-4.5, decoder="okfl", per_user=12):
    """Propagon's part of the four-tool comparison, run by the same script as on GitHub."""
    import hashlib
    import time

    import cross_tool_validation as ct
    t = [time.perf_counter()]
    if not _CROSS_TOOL:
        _CROSS_TOOL.update(ct.draw_case())
    case = _CROSS_TOOL
    t.append(time.perf_counter())
    per = len(case["user"]) // len(case["los"])
    blocks = np.flatnonzero(np.arange(len(case["user"])) % per < int(per_user))
    bits, _, _, llr = ct.transmit(case, int(link), [float(snr)], blocks)
    t.append(time.perf_counter())
    ok = ct.received(case, int(link), llr, blocks, **ct.DECODERS[decoder])[0]
    t.append(time.perf_counter())
    return dict(blocks=blocks.tolist(), ok=ok.astype(int).tolist(), los=case["los"].astype(int).tolist(), per_user=per,
                sha=hashlib.sha256(np.packbits(bits[:ct.SAVED].astype(np.uint8))).hexdigest(),
                seconds=[round(b - a, 1) for a, b in zip(t, t[1:])], version=pg.__version__)


def test_chamber(model="UMi", mhz=3600.0, probes=16):
    """7.0: a phone in a ring of probe antennas (TS 38.151)."""
    from propagon.hil import Chamber
    from propagon.hil.chamber import _data
    c = Chamber(model, float(mhz) * 1e6, probes=int(probes), rng=1)
    along = np.arange(0.0, 360.1, 3.0)                      # degrees between the two places on the circle
    ring, street = (np.abs(c.spatial_correlation((270.0 - along) % 360, chamber=k)) for k in (True, False))
    limits = sorted([(270.0 - a) % 360, low, high] for a, _, low, high in
                    _data()["reference"]["spatial_correlation"][model][f"{float(mhz):g}"])
    power = (np.abs(c._probe_gains()) ** 2).sum((0, 2, 3, 4))
    checks = c.check()
    return dict(version=pg.__version__, along=_f(along, 0), ring=_f(ring, 3), street=_f(street, 3),
                limits=[_f(v, 3) for v in np.array(limits).T], angles=_f(c.probes, 1), power=_f(power / power.sum(), 4),
                travel=float(c.travel), passed=all(k.passed for k in checks),
                worst=round(next(k.worst for k in checks if "spatial" in k.name), 2), street_error=round(float(np.abs(ring - street).max()), 2))


def signal_quality(model="NR-FR1-TM3.1", snr_db=30.0, backoff_db=12.0, offset_hz=300.0):
    """7.0: a test model of TS 38.141-1 through an amplifier and noise, and what a signal analyser makes of it."""
    import time
    from propagon.hil import measure, test_model
    from propagon.link.impairments import PowerAmplifier, spectrum
    rng = np.random.default_rng()
    w = test_model(model, 5, 15, duplex="FDD")
    clean = w.waveform()[0]
    x = clean if float(backoff_db) > 90 else PowerAmplifier("rapp", backoff_db=float(backoff_db))(clean)
    n, used = x.size, np.abs(w.grid[0]) ** 2
    noise = np.sqrt(used[used > 0].mean() / 10 ** (float(snr_db) / 10) / 2) * (rng.normal(size=(n, 2)) @ [1, 1j])
    y = np.roll(x, int(rng.integers(n))) * np.exp(2j * np.pi * float(offset_hz) * np.arange(n) / w.sample_rate) + noise
    t = time.perf_counter()
    q = measure(y, w, loop=True)
    ms = round(1e3 * (time.perf_counter() - t))
    scheme = max(q.evm, key=lambda s: len(q.constellation[s]))
    points = rng.permutation(q.constellation[scheme])[:1500]
    f, psd = spectrum(y, w.sample_rate, nfft=256)
    ref = spectrum(clean, w.sample_rate, nfft=256)[1]
    psd, ref = (10 * np.log10(np.maximum(v / ref.max(), 1e-9)) for v in (psd, ref))
    return dict(version=pg.__version__, scheme=scheme, evm=round(q.evm[scheme], 2), limit=q.limits[scheme],
                passed=bool(q.passed), offset=round(q.frequency_error, 1), ms=ms, re=_f(points.real, 3),
                im=_f(points.imag, 3), f=_f(f / 1e6, 3), psd=_f(psd, 1), clean=_f(ref, 1))
