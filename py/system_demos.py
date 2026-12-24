"""Functions behind the Propagon System demos on propagon.github.io/system/.

Each returns plain Python lists/dicts for the page's charts. They run the real
``propagon.system`` package in the browser (Pyodide); nothing is precomputed.
"""
import json
import math
import time
import warnings

import numpy as np

import propagon
from propagon import system as ps
from propagon.antenna import array_gain_db
from propagon.system.calibration import PERCENTILES, reference_cdf


def _f(x, nd=2):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in np.asarray(x, float).ravel()]


def _cdf(v, n=60):
    v = np.sort(np.asarray(v, float))
    q = np.linspace(0, 1, n)
    return _f(np.quantile(v, q), 2), _f(q, 3)


def _boundaries(bs, x, y):
    """Short segments on the edges between pixels served by different cells."""
    dx, dy = x[1] - x[0], y[1] - y[0]
    segs = []
    ch = bs[:, 1:] != bs[:, :-1]
    for r, c in zip(*np.nonzero(ch)):
        xm = (x[c] + x[c + 1]) / 2
        segs.append([[round(xm, 1), round(xm, 1)], [round(y[r] - dy / 2, 1), round(y[r] + dy / 2, 1)]])
    cv = bs[1:, :] != bs[:-1, :]
    for r, c in zip(*np.nonzero(cv)):
        ym = (y[r] + y[r + 1]) / 2
        segs.append([[round(x[c] - dx / 2, 1), round(x[c] + dx / 2, 1)], [round(ym, 1), round(ym, 1)]])
    return segs


def _hexagons(net):
    if net.area[0] != "hex":
        (x0, x1), (y0, y1) = net.area[1], net.area[2]
        return [[[x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0]]]
    r = net.area[2] / np.sqrt(3)
    a = np.deg2rad(np.arange(30, 391, 60))
    return [[_f(s[0] + r * np.cos(a), 1), _f(s[1] + r * np.sin(a), 1)] for s in net.area[1]]


def layout(preset="38.901-UMa", fc_ghz=0.0, ues_per_cell=10, bias_db=0.0, grid=61, seed=1, shadowing=False):
    """Build a preset network, drop users, compute the link budget and a
    spatially consistent SINR map of the central area."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    seed = int(seed)
    fc = float(fc_ghz) * 1e9 if preset.startswith("38.901") and float(fc_ghz) > 0 else None
    net = ps.Network.preset(preset, fc=fc, seed=seed)
    ues = net.drop_ues(int(max(1, min(int(ues_per_cell), 30))), seed=seed)
    bias = {"micro": float(bias_db)} if "micro" in net.layers else None
    cal = preset.startswith("38.901")
    lb = ps.link_budget(net, ues, seed=seed, bias_db=bias, association="coupling" if cal else "rsrp",
                        release=18 if cal else 19)
    out = dict(preset=preset, version=propagon.__version__, system_version=ps.__version__,
               summary=lb.summary(), source=net.info.get("source", ""))
    # ---- layout chart: sites, users, hexagons (central area) ----
    pos = net.positions
    if net.area[0] == "hex":
        isd = net.area[2]
        half = isd * (1.6 if "micro" in net.layers else 2.6)
    else:
        (x0, x1), (y0, y1) = net.area[1], net.area[2]
        half = max(x1 - x0, y1 - y0) / 2 + 2
    view = lambda p: (np.abs(p[:, 0]) <= half) & (np.abs(p[:, 1]) <= half)
    layers = {}
    for name in net.layers:
        idx = net.cells_in(name)
        p = np.unique(pos[idx, :2].round(2), axis=0)
        p = p[view(p)]
        layers[name] = dict(x=_f(p[:, 0], 1), y=_f(p[:, 1], 1))
    up = ues.position
    m = view(up)
    srv_layer = np.array([net.cells[i].layer for i in lb.serving])
    inside = ues.indoor | (net.cells[0].layer == "indoor")
    out["layout"] = dict(sites=layers, half=half, hex=_hexagons(net),
                         ue_in=dict(x=_f(up[m & inside, 0], 1), y=_f(up[m & inside, 1], 1)),
                         ue_out=dict(x=_f(up[m & ~inside, 0], 1), y=_f(up[m & ~inside, 1], 1)),
                         ue_micro=dict(x=_f(up[m & (srv_layer == "micro"), 0], 1),
                                       y=_f(up[m & (srv_layer == "micro"), 1], 1)))
    # ---- SINR map ----
    g = int(max(11, min(int(grid), 61)))
    if net.area[0] == "hex":
        mh = net.area[2] * 1.1
        xs = ys = np.linspace(-mh, mh, g)
    else:
        (x0, x1), (y0, y1) = net.area[1], net.area[2]
        xs = np.linspace(x0, x1, g)
        ys = np.linspace(y0, y1, max(5, int(round(g * (y1 - y0) / (x1 - x0)))))
    mp = ps.sinr_map(net, xs, ys, seed=seed, bias_db=bias, association="coupling" if cal else "rsrp",
                     release=18 if cal else 19, n_sinusoids=64, shadowing=bool(shadowing),
                     los_mode="random" if shadowing else "expected")
    inmap = (np.abs(pos[:, 0] - xs.mean()) <= (xs[-1] - xs[0]) / 2) & (np.abs(pos[:, 1] - ys.mean()) <= (ys[-1] - ys[0]) / 2)
    mp_s = np.unique(pos[inmap, :2].round(1), axis=0)
    out["map_sites"] = dict(x=_f(mp_s[:, 0], 1), y=_f(mp_s[:, 1], 1))
    out["map"] = dict(x=_f(xs, 1), y=_f(ys, 1), z=[_f(r, 1) for r in mp["sinr_db"]],
                      polys=_boundaries(mp["best_server"], xs, ys) if not shadowing else [],
                      n_servers=int(len(np.unique(mp["best_server"]))))
    # ---- CDFs ----
    cl = -lb.coupling_serving_db
    geo = lb.geometry_db
    sinr = lb.sinr_db()
    out["cl"] = dict(zip(("x", "y"), _cdf(cl)))
    out["geo"] = dict(zip(("x", "y"), _cdf(geo)))
    out["sinr"] = dict(zip(("x", "y"), _cdf(sinr)))
    if cal:
        f = float(net.cells[0].fc) / 1e9
        scen = preset.split("-")[1]
        ref_cl, ref_g = reference_cdf(scen, f, "coupling_loss"), reference_cdf(scen, f, "geometry")
        p = (PERCENTILES / 100).tolist()
        out["ref_cl"] = None if ref_cl is None else dict(x=_f(-np.asarray(ref_cl)[::-1]), y=p)
        out["ref_geo"] = None if ref_g is None else dict(x=_f(ref_g), y=p)
    out["per_layer"] = []
    for name in net.layers:
        mm = np.isin(lb.serving, net.cells_in(name))
        if mm.sum() > 1:
            x, y = _cdf(sinr[mm])
            out["per_layer"].append(dict(name=f"{name} ({100 * mm.mean():.0f} %)", x=x, y=y))
    out["ms"] = round((time.time() - t0) * 1e3)
    out["n_ues"] = len(ues)
    out["n_cells"] = net.n_cells
    return out


TRAFFIC = {
    "xr-vr": lambda: ps.XRTraffic("VR", rate_mbps=30),
    "xr-ar": lambda: ps.XRTraffic("AR", rate_mbps=45),
    "cg": lambda: ps.XRTraffic("CG", rate_mbps=8),
    "ftp3": lambda: ps.FTPModel3(rate=2.0),
    "ftp1": lambda: ps.FTPModel1(rate=2.0),
}


def users_traffic(scenario="UMa", fc_ghz=6, ues_per_cell=2, traffic="xr-vr", speed_kmh=3, seed=1):
    """Fast-fading channels of a TR 38.901 calibration drop (BS antenna
    configuration 1), the wideband SIR and coupling loss against the 3GPP
    full calibration, one user's channel over frequency and time, and the
    packet arrivals of a traffic model."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    seed = int(seed)
    fc = float(fc_ghz) * 1e9
    per_cell = int(max(1, min(int(ues_per_cell), 5)))
    r = ps.calibrate_full(scenario, fc, n_ue=per_cell * (57 if scenario != "InH" else 12), n_sites=7,
                          seed=seed, n_prb=13 if fc < 10e9 else 16, keep=True)
    out = dict(version=propagon.__version__, system_version=ps.__version__, scenario=scenario,
               fc_ghz=float(fc_ghz), n_ues=int(r["n"]))
    p = (PERCENTILES / 100).tolist()
    sir, cl = np.asarray(r["values"]["sir"]), -np.asarray(r["values"]["coupling_loss"])
    out["sir"] = dict(zip(("x", "y"), _cdf(sir)))
    out["cl"] = dict(zip(("x", "y"), _cdf(cl)))
    ref_s, ref_c = r["sir"]["ref"], r["coupling_loss"]["ref"]
    out["ref_sir"] = None if ref_s is None else dict(x=_f(ref_s), y=p)
    out["ref_cl"] = None if ref_c is None else dict(x=_f(-np.asarray(ref_c)[::-1]), y=p)
    out["err"] = dict(cl=None if ref_c is None else round(-r["coupling_loss"]["median_error_db"], 2),
                      sir=None if ref_s is None else round(r["sir"]["median_error_db"], 2))
    # ---- one user's serving-cell channel (BS port 0 to UE element 0) over 18 MHz ----
    ch = r["channel"]
    U = len(ch.lb.ues)
    s_last = sir[-U:]
    u = int(np.argsort(s_last)[U // 2])                                       # the median-SIR user
    v = float(speed_kmh) / 3.6
    ch.velocity[u] = [v, 0.0, 0.0]
    f_d = v * fc / 299792458.0
    k = int(round(18e6 / (12 * ch.scs)))
    freqs = (np.arange(k) - (k - 1) / 2) * 12 * ch.scs
    T = float(np.clip(8.0 / max(f_d, 1e-9), 0.005, 0.2))                    # about 8 Doppler periods
    ts = np.linspace(0.0, T, 61)
    link = int(np.where(ch.links[u] == r["serving"][u])[0][0])
    H = ch.response(ts, users=[u], freqs=freqs)[0][:, link, :, 0, 0]          # (T, K)
    g = 20 * np.log10(np.abs(H) + 1e-30)
    g -= 10 * np.log10(np.mean(np.abs(H) ** 2))
    site = int(ch.lb.network.site_of_cell[r["serving"][u]])
    out["fading"] = dict(x=_f(freqs / 1e6, 2), y=_f(ts * 1e3, 2), z=[_f(row, 1) for row in g],
                         user=u, sir=round(float(s_last[u]), 1), speed=float(speed_kmh),
                         scs_khz=ch.scs / 1e3, doppler_hz=round(f_d, 1), window_ms=round(T * 1e3, 1),
                         ds_ns=round(1e9 * ch.rays[(u, site)].ds), los=bool(ch.lb.los[u, r["serving"][u]]))
    # ---- traffic ----
    model = TRAFFIC.get(traffic, TRAFFIC["xr-vr"])()
    n_show = 10
    dur = 0.2 if isinstance(model, ps.XRTraffic) else 4.0
    n_cells = 57 if scenario != "InH" else 12
    kw = dict(n_cells=n_cells) if isinstance(model, ps.FTPModel1) else {}
    pk = model.arrivals(r["n"], dur, seed=seed, **kw)
    sel = pk.ue < n_show
    out["traffic"] = dict(name=model.name, t=_f(pk.t[sel] * 1e3, 2), ue=[int(x) for x in pk.ue[sel]],
                          kb=_f(pk.bits[sel] / 8e3, 1), duration_ms=dur * 1e3, n_show=n_show,
                          summary=pk.summary(dur),
                          per_cell_mbps=round(pk.offered_bps(dur) / n_cells / 1e6, 1))
    out["ms"] = round((time.time() - t0) * 1e3)
    return out


SCHED_TRAFFIC = {
    "full": lambda: None,
    "ftp3": lambda: ps.FTPModel3(rate=1.0),
    "cg": lambda: ps.XRTraffic("CG", rate_mbps=8),
    "vr": lambda: ps.XRTraffic("VR", rate_mbps=30),
}


def scheduling(direction="DL", scheduler="pf", traffic="full", ues_per_cell=4, slots=200, bandwidth_mhz=20, seed=1):
    """A slot-level run of a 7-site (21-cell) UMa network with wrap-around at
    3.5 GHz, BS antenna configuration 1 (46 dBm per 20 MHz): scheduling, link
    adaptation, HARQ and power control with the default link abstraction."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    seed = int(seed)
    per_cell = int(max(1, min(int(ues_per_cell), 8)))
    n_slots = int(max(50, min(int(slots), 1000)))
    direction = "UL" if str(direction).upper() == "UL" else "DL"
    bw = 100e6 if float(bandwidth_mhz) >= 100 else 20e6
    net = ps.Network.hexagonal(isd=500, n_rings=1, wrap_around=True, fc=3.5e9, bandwidth=bw,
                               power_dbm=46.0 + 10 * np.log10(bw / 20e6))
    arr = ps.config1_bs_array(3.5e9)
    for c in net.cells:
        c.antenna = arr
    ues = net.drop_ues(per_cell=per_cell, seed=seed)
    lb = ps.link_budget(net, ues, seed=seed)
    tr = SCHED_TRAFFIC.get(traffic, SCHED_TRAFFIC["full"])()
    if direction == "UL" and isinstance(tr, ps.XRTraffic):
        tr = None                                   # XR video is a downlink flow
    sim = ps.SystemSimulation(lb, traffic=tr, scheduler=scheduler, direction=direction, n_slots=n_slots,
                              seed=seed, record_cells=tuple(range(net.n_cells)))
    r = sim.run()
    s = r.summary()
    out = dict(version=propagon.__version__, system_version=ps.__version__, direction=direction,
               scheduler=r.config["scheduler"], traffic="full buffer" if tr is None else tr.name,
               n_ues=len(ues), n_cells=net.n_cells, n_slots=n_slots, slot_ms=r.slot_s * 1e3,
               n_prb=r.config["n_prb"], rbg=r.config["rbg"], n_rbg=r.config["n_rbg"], summary=s,
               se=round(s["cell_throughput_mbps"] * 1e6 / bw, 2), bandwidth_mhz=bw / 1e6)
    # ---- user throughput, or packet delays ----
    tp = r.throughput_bps() / 1e6
    out["tp"] = dict(zip(("x", "y"), _cdf(tp)))
    if r.packets is not None and len(r.packets["t"]):
        pk = r.packets
        d = (pk["done"] - pk["t"]) * 1e3
        xr = bool(np.all(np.isfinite(pk["pdb"])))
        # XR: only packets whose delay budget ended within the run; files: every file that arrived
        judged = pk["t"] + pk["pdb"] <= r.duration + 1e-9 if xr else np.ones(len(d), bool)
        dj = np.where(np.isfinite(d), d, np.inf)[judged]
        q = np.linspace(0, 1, 61)
        x = np.quantile(dj, q) if dj.size else np.zeros(0)
        keep = np.isfinite(x)                          # undelivered: the CDF stops below 1
        ok = np.isfinite(dj)
        out["delay"] = dict(kind="xr" if xr else "file", x=_f(x[keep], 2), y=_f(q[keep], 3), n=int(dj.size),
                            delivered=int(ok.sum()), pdb_ms=float(np.median(pk["pdb"]) * 1e3) if xr else None,
                            within=round(100 * float(np.mean(dj <= pk["pdb"][judged] * 1e3)), 1) if xr and dj.size else None,
                            median_ms=round(float(np.median(dj[ok])), 1) if ok.any() else None)
        out["offered_mbps"] = round(float(pk["bits"].sum()) / r.duration / net.n_cells / 1e6, 1)
    # ---- link adaptation: effective SINR and MCS of the transport blocks ----
    tb = r.tb
    n = len(tb["mcs"])
    rng = np.random.default_rng(0)
    pick = rng.choice(n, min(n, 1500), replace=False) if n else np.zeros(0, int)
    first = (tb["n_tx"] == 1) & tb["ok"]
    out["tb"] = dict(ok=dict(x=_f(tb["sinr_db"][pick][first[pick]], 1), y=[int(v) for v in tb["mcs"][pick][first[pick]]]),
                     retx=dict(x=_f(tb["sinr_db"][pick][~first[pick]], 1), y=[int(v) for v in tb["mcs"][pick][~first[pick]]]))
    n_prb = int(np.median(tb["n_prb"])) if n else 10
    thr = sim.ab.thresholds_db(n_prb, 0.1)
    out["thr"] = dict(x=_f(np.repeat(thr, 2)[1:], 2), y=[int(v) for v in np.repeat(np.arange(len(thr)), 2)[:-1]],
                      n_prb=n_prb)
    # ---- throughput per cell over time (5 ms moving average) ----
    w = max(1, int(round(5e-3 / r.slot_s)))
    sb = np.convolve(r.slot_bits, np.ones(w) / w, mode="valid") / r.slot_s / net.n_cells / 1e6
    tt = (np.arange(len(sb)) + w) * r.slot_s * 1e3
    step = max(1, len(sb) // 200)
    out["time"] = dict(x=_f(tt[::step], 2), y=_f(sb[::step], 2))
    # ---- resource grid of the busiest cell ----
    cnt = np.bincount(r.serving, minlength=net.n_cells)
    c = int(np.argmax(cnt))
    g = r.grid[c][:min(n_slots, 200)]                   # (slots, RBG)
    users = np.flatnonzero(r.serving == c)
    loc = {int(u): i + 1 for i, u in enumerate(users)}
    z = [[None if v < 0 else loc.get(int(v), None) for v in g[:, k]] for k in range(g.shape[1])]
    out["grid"] = dict(z=z, x=_f(np.arange(g.shape[0]) * r.slot_s * 1e3, 2), y=list(range(g.shape[1])),
                       cell=c, users=len(users))
    out["ms"] = round((time.time() - t0) * 1e3)
    return out


def _kpi_net(bw):
    net = ps.Network.hexagonal(isd=500, n_rings=1, wrap_around=True, fc=3.5e9, bandwidth=bw,
                               power_dbm=46.0 + 10 * np.log10(bw / 20e6))
    arr = ps.config1_bs_array(3.5e9)
    for c in net.cells:
        c.antenna = arr
    return net


XR_STREAMS = {   # TR 38.838 Table 5.1.1.1-1 streams: (application, Mbps); PDB from the application
    "xr-cg30": ("CG", 30.0),
    "xr-cg": ("CG", 8.0),
    "xr-vr": ("VR", 30.0),
}


def kpi_demo(mode="se", direction="DL", ues_per_cell=6, slots=200, seed=1):
    """KPIs of the 21-cell network of the scheduling demo. ``mode="se"``:
    full buffer on 20 MHz, spectral efficiencies per Report ITU-R M.2410-0
    next to the IMT-2020 Dense Urban requirements. ``mode`` in
    :data:`XR_STREAMS`: downlink XR on 100 MHz at three loads around
    ``ues_per_cell`` (nested drops), with the satisfied UEs and the XR
    capacity of TR 38.838 Clause 7.2."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    seed = int(seed)
    n = int(max(1, min(int(ues_per_cell), 16)))
    n_slots = int(max(100, min(int(slots), 600)))
    direction = "UL" if str(direction).upper() == "UL" else "DL"
    xr = mode in XR_STREAMS
    out = dict(version=propagon.__version__, system_version=ps.__version__, mode="xr" if xr else "se",
               direction="DL" if xr else direction, n_slots=n_slots, slot_ms=0.5)
    if not xr:
        net = _kpi_net(20e6)
        res = ps.run_drops(net, n_drops=1, per_cell=n, seed=seed, n_slots=n_slots, direction=direction)
        k = ps.kpis(res)
        s = k.summary()
        out.update(summary=s, imt=k.compare_imt2020("DenseUrban-eMBB"), n_ues=k.n_users, n_cells=k.n_cells,
                   bandwidth_mhz=k.bandwidth_hz / 1e6, ues_per_cell=n)
        x, y = k.cdf("normalized_throughput", 61)
        out["norm"] = dict(x=_f(x, 4), y=_f(y, 3))
        x, y = k.cdf("sinr", 61)
        out["sinr"] = dict(x=_f(x, 2), y=_f(y, 3))
        x, y = k.cdf("user_throughput", 61)
        out["tp"] = dict(x=_f(x / 1e6, 3), y=_f(y, 3))
        r = res[0]
        tb = r.tb
        u_sinr = np.full(len(r.delivered_bits), np.nan)
        for u in np.unique(tb["ue"]):
            u_sinr[u] = np.median(tb["sinr_db"][tb["ue"] == u])
        keep = np.isfinite(u_sinr)
        out["scatter"] = dict(x=_f(u_sinr[keep], 2), y=_f(r.throughput_bps()[keep] / k.bandwidth_hz, 4),
                              unserved=int((~keep).sum()))
    else:
        app, rate = XR_STREAMS[mode]
        net = _kpi_net(100e6)
        loads = sorted({max(1, n // 2), n, n + max(1, n // 2)})
        tr = ps.XRTraffic(app, rate)
        res = ps.run_loads(net, loads, n_drops=1, seed=seed, n_slots=n_slots, direction="DL", traffic=tr)
        rows = []
        for L in loads:
            k = ps.kpis(res[L])
            xs, ys = k.cdf("delay", 61)
            # per UE: share of its judged frames on time, against its median effective SINR
            r0 = res[L][0]
            pk, tb = r0.packets, r0.tb
            U = len(r0.delivered_bits)
            judged = np.isfinite(pk["pdb"]) & (pk["t"] + pk["pdb"] <= r0.duration + 1e-9)
            ok = judged & np.isfinite(pk["done"]) & (pk["done"] - pk["t"] <= pk["pdb"] + 1e-9)
            n_p = np.bincount(pk["ue"][judged], minlength=U)
            s_p = np.bincount(pk["ue"][judged], weights=ok[judged].astype(float), minlength=U)
            med = np.full(U, np.nan)
            for u in np.unique(tb["ue"]):
                med[u] = np.median(tb["sinr_db"][tb["ue"] == u])
            m = (n_p > 0) & np.isfinite(med)
            rows.append(dict(load=L, satisfied=k.satisfied_ues, within=k.files["within_pdb"],
                             served=k.served_cell_throughput_bps / 1e6, offered=L * rate, ru=k.resource_utilization,
                             delay=dict(x=_f(xs * 1e3, 2), y=_f(ys, 3)),
                             ue=dict(x=_f(med[m], 2), y=_f(100 * s_p[m] / n_p[m], 1),
                                     unserved=int(((n_p > 0) & ~np.isfinite(med)).sum())),
                             ues=int(len(k.xr_success)), judged=int(k.files["judged"]), bler=k.initial_bler))
        cap = ps.xr_capacity(loads, [r["satisfied"] for r in rows])
        out.update(loads=loads, rows=[{kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()}
                                      for r in rows],
                   capacity=None if not np.isfinite(cap) else round(cap, 2),
                   capacity_is_bound=bool(np.isfinite(cap) and cap >= loads[-1]), n_cells=net.n_cells,
                   bandwidth_mhz=100.0, pdb_ms=tr.pdb_ms, rate_mbps=rate, fps=tr.fps, stream=tr.name,
                   app=app, x=0.99, y=0.9)
    out["ms"] = round((time.time() - t0) * 1e3)
    return out


# ---- module 5: calibration against the IMT-2020 self-evaluation campaign ----
IMT_LABELS = {
    "InH-A-12": "Indoor Hotspot, 4 GHz, 12 TRxP",
    "InH-A-36": "Indoor Hotspot, 4 GHz, 36 TRxP",
    "DenseUrban-A": "Dense Urban, 4 GHz, 12 analog beams",
    "Rural-A": "Rural, 700 MHz, ISD 1732 m",
    "Rural-B": "Rural, 4 GHz, ISD 1732 m",
    "Rural-C": "Rural LMLC, 700 MHz, ISD 6 km",
    "UMa-mMTC-A": "Urban Macro mMTC, 700 MHz, ISD 500 m",
    "UMa-mMTC-B": "Urban Macro mMTC, 700 MHz, ISD 1732 m",
    "UMa-URLLC-A": "Urban Macro URLLC, 4 GHz",
    "UMa-URLLC-B": "Urban Macro URLLC, 700 MHz",
}


def imt2020(case="UMa-URLLC-A", ues_per_trxp=4, sites=7, seed=1):
    """One configuration of the 3GPP IMT-2020 self-evaluation calibration
    (RP-180524): Propagon's coupling gain and DL geometry CDFs next to the
    mean and the range of the companies (TR 37.910 Annex A)."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    case = case if case in ps.IMT2020_CASES else "UMa-URLLC-A"
    c = ps.IMT2020_CASES[case]
    n = int(max(1, min(int(ues_per_trxp), 10)))
    s = int(sites)
    n_sites = None if (c["env"] == "InH" or s <= 0 or s >= 19) else max(1, s)
    r = ps.calibrate_imt2020(case, drops=1, ues_per_trxp=n, n_sites=n_sites, seed=int(seed))
    q = np.arange(101)
    out = dict(version=propagon.__version__, system_version=ps.__version__, case=case,
               label=IMT_LABELS.get(case, case), n_ues=int(r.n_ues), n_sites=int(r.info["n_sites"]),
               n_beams=int(r.info["n_beams"]), n_txru=int(r.info["n_txru"]), ues_per_trxp=n,
               summary=r.summary())
    for m in ("coupling_gain", "geometry"):
        ref = r.reference(m)
        v = r.coupling_gain_db if m == "coupling_gain" else r.geometry_db
        x, y = _cdf(v, 81)
        p = r.percentiles(m, q)
        out[m] = dict(x=x, y=y, mean=_f(ref["mean"], 2), lo=_f(ref["min"], 2), hi=_f(ref["max"], 2),
                      q=_f(q / 100, 2), companies=len(ref["companies"]),
                      err=_f(p - ref["mean"], 2), err_lo=_f(ref["min"] - ref["mean"], 2),
                      err_hi=_f(ref["max"] - ref["mean"], 2))
    if r.info["n_beams"] > 1:
        out["beams"] = np.bincount(r.beam, minlength=r.info["n_beams"]).tolist()
        out["beam_dirs"] = [[round(float(np.degrees(ph)), 2), round(float(np.degrees(th)), 1)]
                           for ph, th in ps.imt2020.DU_BEAMS]
    else:   # port 0 of the BS: vertical cut through the boresight (global zenith angle)
        arr, _, _ = ps.bs_array_imt2020(case)
        arr.coupling = arr.coupling[:, :1]
        z = np.arange(0.0, 180.5, 1.0)
        g = array_gain_db(arr, z, np.zeros_like(z), orientation=(0.0, float(c["downtilt"]), 0.0))
        out["pattern"] = dict(x=_f(z, 1), y=_f(g, 2), peak=float(z[np.argmax(g)]), gmax=round(float(g.max()), 1))
    M, N, P = c["bs"]
    Mp, Np = c["txru"]
    out["params"] = dict(fc_ghz=c["fc"] / 1e9, isd=c.get("isd"), power_dbm=c["power_dbm"], scenario=c["scenario"],
                         bs=f"({M},{N},{P})", txru=f"({Mp},{Np},{P})", tilt=c["tilt"],
                         ue=f"({c['ue'][0]},{c['ue'][1]},{c['ue'][2]})", element=c["element"],
                         sheet=c["sheet"])
    out["ms"] = round((time.time() - t0) * 1e3)
    return out


# --------------------------------------------------------------------------- #
# System 2.0, module 1: mobility
# --------------------------------------------------------------------------- #

MB_LABELS = {"hotspot": "TR 36.839 hotspot (LTE, 2 GHz)", "large-area": "TR 36.839 large area, macro + 57 picos",
             "macro-only": "TR 36.839 large area, macro only", "nr": "NR 3.5 GHz, TR 38.901 UMa, 8 SSB beams"}


def _mb_map(prop, net, xy, h_ue=1.5, n=37):
    """Geometry map (best-cell RSRP over the other cells plus noise) around a trajectory."""
    lo, hi = xy.min(0), xy.max(0)
    c, half = (lo + hi) / 2, max(float((hi - lo).max()) / 2 + 40.0, 120.0)
    x = np.linspace(c[0] - half, c[0] + half, n)
    y = np.linspace(c[1] - half, c[1] + half, n)
    gx, gy = np.meshgrid(x, y)
    cpl = prop.coupling_db(np.c_[gx.ravel(), gy.ravel()], h_ue)
    p_re = np.array([cl.power_dbm - 10 * np.log10(cl.bandwidth / 15e3 * 0.9) for cl in net.cells])
    lin = 10 ** ((cpl + p_re[None]) / 10)
    best = lin.max(1)
    noise = 10 ** (ps.thermal_noise_dbm(15e3, net.ue_noise_figure_db) / 10)
    g = 10 * np.log10(best / (lin.sum(1) - best + noise))
    return dict(x=_f(x, 1), y=_f(y, 1), z=[_f(r, 1) for r in g.reshape(n, n)],
                cells=dict(x=_f(net.positions[:, 0], 1), y=_f(net.positions[:, 1], 1)))


def _mb_trace(tr, sim, max_pts=500):
    """One user's layer-3 measurements: serving cell and strongest neighbour."""
    k = np.asarray(tr["l3_steps"])
    l3 = np.asarray(tr["l3"])
    cells = list(np.asarray(tr["cells"]))
    srv = np.asarray(tr["serving"])[k]
    col = np.array([cells.index(c) if c in cells else -1 for c in srv])
    s = np.where(col >= 0, l3[np.arange(len(k)), np.maximum(col, 0)], np.nan)
    other = l3.copy()
    other[np.arange(len(k)), np.maximum(col, 0)] = -np.inf
    nb = other.max(1)
    every = max(1, len(k) // max_pts)
    t = k[::every] * ps.mobility.DT
    ev = [dict(t=round(e["t"], 2), kind=e["kind"], state=e.get("state")) for e in tr["events"]
          if e["kind"] in ("ho", "hof", "rlf", "bf", "bfr")]
    out = dict(t=_f(t, 2), serving=_f(s[::every], 1), neighbour=_f(np.where(np.isfinite(nb), nb, np.nan)[::every], 1),
               events=ev, xy=[_f(tr["xy"][::25, 0], 1), _f(tr["xy"][::25, 1], 1)])
    if "beam" in tr:
        b = np.asarray(tr["beam"])
        st = max(1, len(b) // max_pts)
        out["beam"] = dict(t=_f(np.arange(0, len(b), st) * ps.mobility.DT, 2), b=[int(v) for v in b[::st]])
    return out


def mobility(case="hotspot", speed_kmh=30, trace_set=3, n_ues=6, duration=40, seed=1):
    """Users moving through a network with the five handover parameter sets
    of TR 36.839 Table 5.3.2.1: handover failures, ping-pongs, times of stay
    and radio link failures (hotspot and large area next to the 3GPP company
    average and range), or NR with SSB beams (beam switches, beam failures)."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    M = ps.mobility
    case = case if case in MB_LABELS else "hotspot"
    n = int(max(1, min(int(n_ues), 20)))
    dur = float(max(10.0, min(float(duration), 120.0)))
    v = int(speed_kmh) if int(speed_kmh) in M.SPEEDS_36839 else 30
    k_tr = int(max(1, min(int(trace_set), 5)))
    out = dict(version=propagon.__version__, system_version=ps.__version__, case=case, label=MB_LABELS[case],
               n_ues=n, duration=dur, speed_kmh=v)
    if case == "hotspot":
        cal = M.calibrate_36839("hotspot", speeds=(v,), n_ues=n, duration=dur, seed=int(seed), tracked=5, trace=1)
        res = cal.results[v]
        rows = {}
        for r in cal.rows:
            rows.setdefault(r["metric"], []).append(r)
        pick = lambda m: dict(propagon=_f([r["propagon"] for r in rows[m]], 3), average=_f([r["average"] for r in rows[m]], 3),
                              lo=_f([r["min"] for r in rows[m]], 3), hi=_f([r["max"] for r in rows[m]], 3),
                              n=rows[m][0]["n"])
        out.update(hof=pick("HOF rate overall %"), pingpong=pick("ping-pong rate %"),
                   within=round(cal.within_range(), 3),
                   sets=[dict(set=k, ho=res[f"Set {k}"].n_ho(), hof=res[f"Set {k}"].n_hof(),
                              rlf=res[f"Set {k}"].n_events("rlf")) for k in range(1, 6)])
        sim_res = res[f"Set {k_tr}"]
        net = M.network_36839("hotspot")
        prop = M.HetNet36814(net, seed=int(seed))
    elif case in ("large-area", "macro-only"):
        cal = M.calibrate_36839(case, n_ues=n, duration=dur, seed=int(seed), tracked=5, trace=1)
        sim_res = cal.results["Set 3"]
        k_tr = 3
        if case == "macro-only":      # one handover type: show the failure states instead
            types = [r for r in cal.rows if r["metric"] in ("HOF rate %", "HOF rate state 2 %", "HOF rate state 3 %")]
            names = ["all", "state 2", "state 3"]
        else:
            types = [r for r in cal.rows if r["metric"] == "HOF rate %"]
            names = [r["type"] for r in types]
        out.update(types=dict(names=names, by="state" if case == "macro-only" else "type",
                              propagon=_f([r["propagon"] for r in types], 3),
                              average=_f([r["average"] for r in types], 3), lo=_f([r["min"] for r in types], 3),
                              hi=_f([r["max"] for r in types], 3), n=types[0]["n"]),
                   rows=[dict(metric=r["metric"], type=r["type"], propagon=round(r["propagon"], 5),
                              average=round(r["average"], 5), lo=round(r["min"], 5), hi=round(r["max"], 5))
                         for r in cal.rows if r["type"] == ("macro-macro" if case == "macro-only" and
                                                               r["metric"].startswith(("HOF", "HO/")) else "overall")],
                   within=round(cal.within_range(), 3))
        tos = {}
        for c, x in sim_res.tos:
            tos.setdefault(sim_res.layers[c], []).append(x)
        out["tos"] = {lay: dict(zip(("x", "y"), _cdf(np.minimum(vals, 30.0), 50))) for lay, vals in tos.items() if len(vals) >= 5}
        net = M.network_36839(case)
        prop = M.HetNet36814(net, seed=int(seed))
    else:
        net = ps.Network.preset("38.901-UMa", fc=3.5e9)
        prop = M.NetworkPropagation(net, seed=int(seed), n_sinusoids=64)
        hos = {f"Set {k}": M.Handover.set_36839(k, rsrp_period=0.02) for k in range(1, 6)}
        sim = M.MobilitySimulation(net, hos, propagation=prop, speed_kmh=v, duration=dur, n_ues=n, fading="EVA",
                                   beams=M.Beams(), tracked=5, seed=int(seed), trace=1)
        res = sim.run()
        rr = [res[f"Set {k}"] for k in range(1, 6)]
        out.update(nr=dict(hof=_f([r.hof_rate() for r in rr], 2), pingpong=_f([r.pingpong_rate() for r in rr], 2),
                           switches=_f([r.beam_switch_per_ue_s() for r in rr], 3),
                           failures=_f([r.beam_failure_per_ue_s() for r in rr], 4),
                           recovered=_f([r.bfr_success_rate() for r in rr], 1),
                           rlf=_f([r.rlf_per_ue_s() for r in rr], 4),
                           rlf_ra=[r.rlf_reasons()["ra"] for r in rr], rlf_t310=[r.rlf_reasons()["t310"] for r in rr],
                           ho=[r.n_ho() for r in rr]),
                   beams=dict(n=M.Beams().n_beams, hysteresis_db=M.Beams().switch_hysteresis_db))
        sim_res = res[f"Set {k_tr}"]
    out["trace_set"] = k_tr
    s = sim_res.summary()
    out["summary"] = {k: (round(x, 5) if isinstance(x, float) else x) for k, x in s.items() if k != "types"}
    if sim_res.traces:
        tr = sim_res.traces[0]
        out["trace"] = _mb_trace(tr, None)
        out["map"] = _mb_map(prop, net, np.asarray(tr["xy"]))
    out["ms"] = round((time.time() - t0) * 1e3)
    return out


# --------------------------------------------------------------------------- #
# System 2.0, module 2: multi-user MIMO and cell-free massive MIMO
# --------------------------------------------------------------------------- #

MU_ARRAYS = {8: "2 x 4 dual-polarized columns", 16: "2 x 8 dual-polarized columns",
             32: "IMT-2020 Dense Urban: 8 x 8 x 2 elements in 2 x 8 sub-arrays"}


def _mu_array(ports):
    from propagon.antenna import AntennaArray
    if ports == 32:
        from propagon.system.imt2020 import bs_array_imt2020
        from propagon.system.imt2020_se import _layout
        return bs_array_imt2020(_layout("DenseUrban-A-32T"))[0]
    return AntennaArray(2, ports // 2, "X", "3gpp", v_spacing=0.8, h_spacing=0.5, electrical_tilt=102.0)


def mu_mimo(ports=8, ues_per_cell=3, csi="srs", slots=20, seed=1):
    """Single-user against multi-user MIMO on the same fading channels: a
    7-site Dense Urban-like network (ISD 200 m, 3.5 GHz, 20 MHz TDD DDDSU,
    44 dBm) with ``ports`` BS ports, 4-port UEs, SRS-based (or ideal) CSI,
    RZF precoding and greedy user pairing on every RBG."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.antenna import AntennaArray
    from propagon.system.fading import NetworkChannel
    ports = int(ports) if int(ports) in MU_ARRAYS else 8
    n = int(max(1, min(int(ues_per_cell), 6)))
    slots = int(max(10, min(int(slots), 30)))
    csi = csi if csi in ("srs", "ideal") else "srs"
    bs = _mu_array(ports)
    net = ps.Network.hexagonal(isd=200, n_rings=1, wrap_around=True, fc=3.5e9, power_dbm=44, antenna=bs,
                               bandwidth=20e6)
    ues = net.drop_ues(per_cell=n, seed=int(seed))
    lb = ps.link_budget(net, ues, seed=int(seed))
    ue_arr = AntennaArray(1, 2, "VH", "omni", h_spacing=0.5)
    ch = NetworkChannel(lb, n_sites=3, ue_antenna=ue_arr, seed=int(seed), cache=True)
    kw = dict(n_slots=slots, seed=int(seed), ue_antenna=ue_arr, channel=ch, csi=csi)
    mu = ps.MUMIMOSimulation(lb, record_cells=tuple(range(net.n_cells)), **kw).run()
    su = ps.MUMIMOSimulation(lb, max_users=1, **kw).run()
    bw = 20e6
    out = dict(version=propagon.__version__, system_version=ps.__version__, ports=ports, array=MU_ARRAYS[ports],
               n_ues=len(ues), ues_per_cell=n, slots=slots, csi=csi, n_cells=net.n_cells,
               dl_slots=int(mu.config["dl_slots"]), n_rbg=int(mu.config["n_rbg"]), max_layers=int(mu.config["max_layers"]))
    for name, r in (("mu", mu), ("su", su)):
        s = r.summary()
        m = r.mimo
        lh = np.asarray(m["layers_hist"], float)
        uh = np.asarray(m["users_hist"], float)
        thr = np.asarray(r.throughput_bps(), float) / 1e6
        # spectral efficiency per cell over the downlink slots (bit/s/Hz)
        se = s["cell_throughput_mbps"] * 1e6 / bw * r.n_slots / max(r.config["dl_slots"], 1)
        out[name] = dict(cell_mbps=round(s["cell_throughput_mbps"], 2), cell_se=round(se, 2),
                         user=s["user_throughput_mbps"], bler=round(s["initial_bler"], 3),
                         layers=_f(lh / max(lh.sum(), 1), 4), users=_f(uh / max(uh.sum(), 1), 4),
                         mean_layers=round(float(np.arange(len(lh)) @ lh / max(lh.sum(), 1)), 2),
                         mean_users=round(float(np.arange(len(uh)) @ uh / max(uh.sum(), 1)), 2),
                         cdf=dict(zip(("x", "y"), _cdf(thr, 50))),
                         srs_nmse_db=_f(m.get("srs_nmse_db", []), 1), dmrs=round(float(m.get("dmrs_re_per_prb", 0)), 1))
    # the cell whose grid shows the most pairing: the most distinct users (users attach to the
    # strongest cell, so some cells serve one user or none)
    n_u = {c: len({int(v) for v in np.asarray(gc).ravel() if v >= 0}) for c, gc in mu.grid.items()}
    cell = max(sorted(n_u), key=lambda c: n_u[c])
    g = np.asarray(mu.grid[cell])                                     # (slots, n_rbg, layers): UE of each layer
    users = np.array([[len({int(v) for v in g[t, b] if v >= 0}) for b in range(g.shape[1])] for t in range(g.shape[0])])
    layers = (g >= 0).sum(-1)
    dl = [t for t in range(g.shape[0]) if layers[t].sum() > 0]
    out["grid"] = dict(slots=dl, users=[[int(v) for v in users[t]] for t in dl],
                       layers=[[int(v) for v in layers[t]] for t in dl],
                       ues=sorted({int(v) for v in g.ravel() if v >= 0}), cell=int(cell))
    out["ms"] = round((time.time() - t0) * 1e3)
    return out


CF_SETUPS = {"100x4": (100, 4), "400x1": (400, 1), "36x4": (36, 4), "64x2": (64, 2)}


def cellfree(aps="100x4", ues=40, pilots=10, layout="grid", n_real=40, seed=1):
    """User-centric cell-free massive MIMO (the running example of Demir,
    Bjornson and Sanguinetti 2021): pilots and AP clusters by Algorithm 4.1,
    MMSE estimation, centralized and distributed uplink and downlink, and the
    small cells on the same APs."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system.cellfree import CellFreeEvaluation, cellfree_network
    L, N = CF_SETUPS.get(aps, (100, 4))
    K = int(max(4, min(int(ues), 60)))
    tp = int(max(1, min(int(pilots), K)))
    n_real = int(max(10, min(int(n_real), 100)))
    layout = layout if layout in ("grid", "random") else "grid"
    if layout == "grid" and int(round(L ** 0.5)) ** 2 != L:
        layout = "random"
    net = cellfree_network(n_ap=L, n_ant=N, n_ue=K, tau_p=tp, ap_layout=layout, seed=int(seed))
    ev = CellFreeEvaluation(net, n_real=n_real, seed=int(seed) + 1000)
    schemes = {
        "UL centralized P-MMSE": ev.uplink("P-MMSE"),
        "UL distributed LP-MMSE": ev.uplink("LP-MMSE", distributed=True, lsfd="n-opt"),
        "UL distributed MR": ev.uplink("MR", distributed=True, lsfd="n-opt"),
        "UL small cells": ev.cellular_uplink(),
        "DL centralized P-MMSE": ev.downlink("P-MMSE"),
        "DL distributed LP-MMSE": ev.downlink("LP-MMSE", distributed=True),
        "DL distributed MR": ev.downlink("MR", distributed=True),
    }
    out = dict(version=propagon.__version__, system_version=ps.__version__, L=L, N=N, K=K, tau_p=tp, layout=layout,
               n_real=n_real, mean_serving_aps=round(net.info["mean_serving_aps"], 1))
    out["se"] = {k: dict(mean=round(float(v.mean()), 3), p10=round(float(np.percentile(v, 10)), 3),
                         cdf=dict(zip(("x", "y"), _cdf(v, 40))), ue=_f(v, 3)) for k, v in schemes.items()}
    # map: APs, UEs, and the cluster (serving APs) of the UE with the weakest small-cell SE and two others
    small = schemes["UL small cells"]
    pick = [int(np.argmin(small)), int(np.argmax(small)), int(np.argsort(small)[len(small) // 2])]
    out["map"] = dict(ap=[_f(net.ap_xy[:, 0], 1), _f(net.ap_xy[:, 1], 1)], ue=[_f(net.ue_xy[:, 0], 1), _f(net.ue_xy[:, 1], 1)],
                      side=net.side, pilot=[int(p) for p in net.pilot], picked=pick,
                      clusters=[[int(l) for l in np.flatnonzero(net.serve[k])] for k in pick],
                      master=[int(net.master[k]) for k in pick])
    off = np.array([(i * net.side, j * net.side) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    links = []
    for k in pick:                                                      # shortest wrap-around image of every serving AP
        segs = []
        for l in np.flatnonzero(net.serve[k]):
            img = net.ap_xy[l][None] + off
            j = int(np.argmin(np.linalg.norm(img - net.ue_xy[k][None], axis=1)))
            segs.append([round(float(img[j, 0]), 1), round(float(img[j, 1]), 1)])
        links.append(segs)
    out["map"]["links"] = links
    nm = ev.nmse()
    out["nmse_db"] = dict(zip(("x", "y"), _cdf(10 * np.log10(np.maximum(nm[net.serve], 1e-6)), 40)))
    gain = schemes["UL distributed LP-MMSE"]
    out["p10_gain_percent"] = round(100 * (np.percentile(gain, 10) / max(np.percentile(small, 10), 1e-9) - 1), 1)
    out["ms"] = round((time.time() - t0) * 1e3)
    return out


DX_FRAMES = {"sbfd1": (1, "SBFD Alt 1: DXXXU"), "sbfd2": (2, "SBFD Alt 2: XXXXU"), "sbfd3": (3, "SBFD Alt 3: XXXXU"),
             "sbfd4": (4, "SBFD Alt 4: XXXXX"), "dynamic": (None, "Dynamic TDD: DFFFU")}


def _dx_grid(r, sim, cell, n_show):
    """Resource grid of one cell: per PRB (rows) and slot (columns) 0 guard, 1 DL idle, 2 DL data,
    3 UL idle, 4 UL data, for the ``n_show`` slots (from a frame start) that carry the most data,
    in both directions where a window has both. Returns (grid, first slot)."""
    region = np.repeat(np.asarray(sim.region), sim.rbg_prb)                  # per PRB
    rbg = np.repeat(np.arange(len(sim.rbg_prb)), sim.rbg_prb)
    g_dl = np.asarray(r.dl.grid[cell])[:, rbg]                               # (slots, PRBs): UE or -1
    g_ul = np.asarray(r.ul.grid[cell])[:, rbg]
    n_slots = g_dl.shape[0]
    z = np.zeros((len(rbg), n_slots), int)
    for n in range(n_slots):
        k = r.kinds[n, cell]
        if k in "DS":
            col = np.where(g_dl[n] >= 0, 2, 1)
        elif k == "U":
            col = np.where(g_ul[n] >= 0, 4, 3)
        else:                                                                # X: subbands
            col = np.where(region == "G", 0, np.where(region == "U", np.where(g_ul[n] >= 0, 4, 3),
                                                      np.where(g_dl[n] >= 0, 2, 1)))
        z[:, n] = col
    n_show = min(n_show, n_slots)
    dl, ul = (z == 2).sum(0), (z == 4).sum(0)
    period = len(sim.frames[cell].pattern)

    def score(a):
        d, u = int(dl[a:a + n_show].sum()), int(ul[a:a + n_show].sum())
        return (d > 0 and u > 0, d + u)
    a = max(range(0, n_slots - n_show + 1, period), key=score)
    return [[int(v) for v in row] for row in z[:, a:a + n_show]], int(a)


def _finite(x):
    """NaN and infinity (no packet of a direction finished, for example) become None, so the
    result is valid JSON."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def duplex(frame="sbfd2", load="medium", cli="all", coord="cell", ues_per_cell=2, slots=200, seed=1):
    """Legacy TDD {DDDSU} against SBFD (TR 38.858 Alt 1 to 4) or dynamic TDD
    with the same users, channels and FTP model 3 packets in both directions:
    the TR 38.858 urban macro deployment (21 cells, 4 GHz, 100 MHz at 30 kHz)
    with gNB self-interference, gNB-gNB and UE-UE cross-link interference;
    ``coord``: who decides the direction of the dynamic TDD flexible slots
    (``"cell"``, ``"site"`` or ``"network"``)."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system import duplex_sim as DS
    frame = frame if frame in DX_FRAMES else "sbfd2"
    load = load if load in ("low", "medium", "high") else "medium"
    coord = coord if coord in ("cell", "site", "network") else "cell"
    n = int(max(1, min(int(ues_per_cell), 4)))
    slots = int(max(100, min(int(slots), 400)))
    sc = DS.sbfd_scenario("UMa-FR1", per_cell=n, seed=int(seed))
    rdl, rul = DS.SBFD_LOADS["UMa-FR1"][load]
    pk = DS.ftp3_traffic(len(sc["lb"].ues), slots * 0.5e-3, rdl * 20 / n, rul * 20 / n, seed=int(seed) + 1)
    cfg = {"all": DS.CLIConfig(), "no-ue": DS.CLIConfig(ue_ue=False), "none": DS.CLIConfig.none()}.get(cli, DS.CLIConfig())
    alt, name = DX_FRAMES[frame]
    f = DS.FrameConfig.sbfd(alt) if alt else DS.FrameConfig.dynamic("DFFFU")
    ref = DS.FrameConfig.legacy(alt) if alt else DS.FrameConfig.tdd()
    # the cell with the most users shows its resource grid
    counts = np.bincount(sc["lb"].serving, minlength=sc["lb"].network.n_cells)
    cell = int(np.argmax(counts))
    kw = dict(traffic=pk, n_slots=slots, seed=int(seed) + 2, samples_per_rbg=1, record_cells=(cell,), **sc)
    runs = {}
    for key, fr in (("tdd", ref), ("new", f)):
        sim = DS.DuplexSimulation(frame=fr, cli=cfg, flex_group=coord, **kw)
        r = sim.run()
        s = r.summary()
        lat = r.latency("UL")["packet"] * 1e3
        lat_dl = r.latency("DL")["packet"] * 1e3
        runs[key] = dict(name=fr.name, summary={d: dict(upt=s[d]["average_upt_mbps"], latency=s[d]["latency_ms"],
                                                         ru=s[d]["ru_type2"], packets=s[d]["packets"],
                                                         unfinished=s[d]["unfinished_rate"], bler=s[d]["initial_bler"])
                                               for d in ("DL", "UL")},
                         ul_latency=dict(zip(("x", "y"), _cdf(lat, 40))) if lat.size else None,
                         dl_latency=dict(zip(("x", "y"), _cdf(lat_dl, 40))) if lat_dl.size else None,
                         cli={k[:-4]: (None if v is None else round(v, 1)) for k, v in r.cli.items() if k.endswith("_dbm")},
                         ratios={k: round(100 * v, 2) for k, v in fr.ratios(sim.nprb).items()} if "F" not in fr.pattern else None)
        if key == "new":
            runs[key]["grid"], runs[key]["grid_start"] = _dx_grid(r, sim, cell, 40)
    noise = DS.thermal_noise_dbm(12 * 30e3, 0.0)
    out = dict(version=propagon.__version__, system_version=ps.__version__, frame=frame, frame_name=name, load=load,
               cli=cli, coord=coord, ues_per_cell=n, n_ues=len(sc["lb"].ues), n_cells=int(sc["lb"].network.n_cells),
               slots=slots, cell=cell, users_in_cell=int(counts[cell]),
               rates=dict(dl=round(rdl * 20 / n, 2), ul=round(rul * 20 / n, 2)),
               noise_bs_dbm=round(noise + 5.0, 1), noise_ue_dbm=round(noise + 9.0, 1), runs=runs)
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


# ---- System 2.0, module 4: ISAC and satellite networks ----
_SN_SIM = {}


def _sn_points(P):
    P = np.asarray(P, float).reshape(-1, 3)
    return dict(x=_f(P[:, 0], 1), y=_f(P[:, 1], 1), z=_f(P[:, 2], 1))


def uav_sensing(power=52, trps="single", tx_beam="quasi-omni", drops=2, seed=1):
    """Drone (UAV) detection by gNB monostatic sensing, as in the Rel-20 NR
    sensing study TR 38.765: 7 sites x 3 sectors (UMa-AV, ISD 500 m, 4 GHz,
    100 MHz), five small UAVs per sector of the centre site, every TRP
    transmitting one sensing symbol per slot and listening to the echoes over
    a 40 ms CPI; the network fuses one TRP per target or 9 TRPs."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from dataclasses import replace
    from propagon.system import sensing as SN
    power = 37.0 if float(power) < 45 else 52.0
    trps = trps if trps in ("single", "multiple") else "single"
    tx_beam = tx_beam if tx_beam in ("quasi-omni", "element", "txru") else "quasi-omni"
    n = int(max(1, min(int(drops), 3)))
    key = (power, trps, tx_beam)
    sim = _SN_SIM.get(key)
    if sim is None:                 # keep the receivers of one configuration (about 20 MB per TRP)
        _SN_SIM.clear()
        sim = _SN_SIM[key] = SN.SensingSimulation(replace(SN.BASELINE_1, power_dbm=power, trp_selection=trps,
                                                          tx_beam=tx_beam), seed=int(seed))
    sim.seed = int(seed)
    cfg, net = sim.cfg, sim.net
    runs = [sim.run_drop(k, keep=(k == 0)) for k in range(n)]
    res = SN.SensingResult(cfg, runs, [])
    s = res.summary()
    d0 = runs[0]
    pos = net.positions
    hit_t = {j for _, j in d0.pairs}
    hit_o = {i for i, _ in d0.pairs}
    T = np.array([t.position for t in d0.targets]).reshape(-1, 3)
    O = np.array([o.position for o in d0.objects]).reshape(-1, 3)
    sites = np.unique(np.round(pos[:, :2], 1), axis=0)
    arrows = []
    for c in sim.trps:
        a = math.radians(net.cells[c].azimuth)
        p = pos[c]
        arrows.append([[round(p[0], 1), round(p[0] + 90 * math.cos(a), 1)], [round(p[1], 1), round(p[1] + 90 * math.sin(a), 1)]])
    polys = [np.asarray(net.cell_polygon(c), float) for c in SN.centre_cells(net)]
    top = dict(sites=dict(x=_f(sites[:, 0], 1), y=_f(sites[:, 1], 1)), trps=arrows,
               sectors=[[_f(np.r_[p[:, 0], p[0, 0]], 1), _f(np.r_[p[:, 1], p[0, 1]], 1)] for p in polys],
               found=_sn_points(T[sorted(hit_t)]), missed=_sn_points(T[[j for j in range(len(T)) if j not in hit_t]]),
               false=_sn_points(O[[i for i in range(len(O)) if i not in hit_o]]))
    # range-Doppler map (beam maximum over the receive beams) of the TRP that sees the most targets
    ci = max(d0.maps, key=lambda c: (d0.maps[c][2], -c))
    Tm, thr, _ = d0.maps[ci]
    p_trp = pos[ci]
    mine = T if trps != "single" else T[SN._in_polygon(T[:, :2], np.asarray(net.cell_polygon(ci), float))] if len(T) else T
    rng_t = np.linalg.norm(mine - p_trp, axis=1) if len(mine) else np.zeros(0)
    vel = {tuple(np.round(t.position, 6)): np.asarray(t.velocity, float) for t in d0.targets}
    vr_t = [float((m - p_trp) @ vel[tuple(np.round(m, 6))] / max(np.linalg.norm(m - p_trp), 1e-9)) for m in mine]
    vmax = cfg.max_radial_speed
    vr_w = [((v + vmax) % (2 * vmax)) - vmax for v in vr_t]
    rb, vb = cfg.range_bin_m, cfg.velocity_bin
    R, M = Tm.shape
    r_show = max(300.0, math.ceil((float(rng_t.max()) if rng_t.size else 300.0) / 100.0 + 0.6) * 100.0)
    nr = int(min(R, math.ceil(r_show / rb)))
    g = int(max(1, math.ceil(nr / 120)))
    nr = (nr // g) * g
    pooled = Tm[:nr].reshape(nr // g, g, M).max(axis=1)
    signed = (np.arange(M) + M // 2) % M - M // 2
    vr = -signed * vb
    order = np.argsort(vr, kind="stable")
    z = 10 * np.log10(np.maximum(pooled[:, order] / thr, 1e-3))
    z = np.clip(z, -20.0, 25.0)
    rd = dict(trp=int(ci), z=[_f(row, 1) for row in z], x=_f(vr[order], 2), y=_f((np.arange(nr // g) + 0.5) * g * rb, 1),
              targets=dict(x=_f(vr_w, 2), y=_f(rng_t, 1)), n_targets=int(len(mine)), threshold_db=round(10 * math.log10(thr), 1))
    errs = dict(h=dict(zip(("x", "y"), _cdf(res._cat("h_err"), 40))) if res._cat("h_err").size else None,
                v=dict(zip(("x", "y"), _cdf(res._cat("v_err"), 40))) if res._cat("v_err").size else None,
                vel=dict(zip(("x", "y"), _cdf(res._cat("vel_err"), 40))) if res._cat("vel_err").size else None)
    per_drop = [dict(targets=d.n_targets, objects=d.n_objects, missed=d.n_missed, false=d.n_false) for d in runs]
    out = dict(version=propagon.__version__, system_version=ps.__version__, power=power, trps=trps, tx_beam=tx_beam,
               drops=n, n_trps=len(sim.trps), case=("1" if power > 45 else "2") + ("-4" if trps == "single" else "-1"),
               summary=s, objectives=res.meets_objectives(), top=top, rd=rd, errors=errs, per_drop=per_drop,
               resource_ratio=round(100 * cfg.resource_ratio, 1), range_bin_m=round(rb, 3), velocity_bin=round(vb, 3),
               max_radial_speed=round(vmax, 1))
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


# Calibrated FTP model 3 arrival rates (files/s per user) for the target resource utilization, from the
# 80,000-slot runs of examples/system/10_satellite.py (seed 1, docs/system-satellite.json of the simulator)
ST_RATES = {"6-20-full": 0.68043, "6-20-load": 1.51345, "6-50-full": 1.67983, "6-50-load": 2.21279, "7-20-full": 0.63088, "7-20-load": 0.81521, "7-50-full": 1.55332, "7-50-load": 1.8092, "9-20-full": 0.04614, "9-20-load": 0.10998, "9-50-full": 0.11809, "9-50-load": 0.17833, "10-20-full": 0.05179, "10-20-load": 0.07744, "10-50-full": 0.14169, "10-50-load": 0.18717, "14-20-full": 0.04427, "14-20-load": 0.10906, "14-50-full": 0.11668, "14-50-load": 0.17841, "15-20-full": 0.05201, "15-20-load": 0.07401, "15-50-full": 0.14022, "15-50-load": 0.1839}


def satellite(case=9, ru=20, interference="load", slots=20000, seed=1):
    """One satellite with 19 beams and wrap tiers (TR 38.821 Sec. 6.1.1):
    10 users per beam, TR 38.811 rural channel, FTP model 3 at a target
    resource utilization, proportional fair, CSI and HARQ feedback one round
    trip late; Huawei's UE throughput of TR 38.821 Table 6.1.1.3-1 next to it."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system import satellite as SA
    case = int(case) if int(case) in (6, 7, 9, 10, 14, 15) else 9
    ru = 50 if int(ru) >= 35 else 20
    interference = interference if interference in ("load", "full") else "load"
    slots = int(max(2000, min(int(slots), 80000)))
    cfg = SA.SatelliteConfig(case=case, resource_utilization=ru / 100.0, interference=interference, n_slots=slots)
    sim = SA.SatelliteSimulation(cfg, seed=int(seed))
    rate = ST_RATES.get(f"{case}-{ru}-{interference}") or sim.initial_rate()
    r = sim.run(rate=rate)
    s = r.summary()
    ref = [float(v) for v in SA.reference_38821_sls(case, ru)]
    m = sim.sinr_map(41, aspect=1.76)
    x, y = np.asarray(m["x_km"], float), np.asarray(m["y_km"], float)
    sinr_map = dict(z=[_f(row, 1) for row in m["sinr_db"]], x=_f(x, 1), y=_f(y, 1),
                    polys=_boundaries(np.asarray(m["beam"]), x, y),
                    beams=dict(x=_f(m["beam_km"][:, 0], 1), y=_f(m["beam_km"][:, 1], 1)))
    st = dict(cfg.study)
    served = np.asarray(r.served_mbps, float)
    upt = np.asarray(r.upt_mbps, float)
    out = dict(version=propagon.__version__, system_version=ps.__version__, case=case, ru_target=ru, interference=interference,
               slots=slots, seed=int(seed), rate=round(float(rate), 5), calibrated=f"{case}-{ru}-{interference}" in ST_RATES,
               orbit=cfg.orbit, band=cfg.band, terminal=cfg.terminal, frf=cfg.frf, bandwidth_mhz=float(cfg.bandwidth),
               scs_khz=float(cfg.scs), n_prb=int(cfg.n_prb), rtt_ms=round(cfg.rtt * 1e3, 2), harq=int(cfg.n_processes),
               duration_s=round(float(r.duration_s), 3), n_users=int(sim.U), n_beams=int(sim.n_inner),
               summary=s, reference=ref, elevation_deg=float(st.get("elevation_deg", 90.0)),
               served=dict(zip(("x", "y"), _cdf(served, 50))), upt=dict(zip(("x", "y"), _cdf(upt, 50))) if upt.size else None,
               geometry=dict(zip(("x", "y"), _cdf(np.asarray(r.geometry_sinr_db, float), 50))), map=sinr_map)
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


# ---- System 3.0, module 1: energy and AI-RAN ----
NE_RATE = {"low": 1.55, "light": 4.3, "medium": 7.2}     # files per user and s at 10 users per cell (energy.NES_LOADS)


def energy_savings(load="light", ssb_ms=20, txru=64, offset_db=0.0, category=1, slots=300, seed=1):
    """TR 38.864 Set 1 network (21 cells, 4 GHz, 100 MHz, 64 TxRUs at 55 dBm, DDDSU) with downlink FTP
    model 3: a baseline run and a run with fewer TxRUs and / or less power (same users, channels and
    packets), both turned into BS energy with the TR 38.864 power model; the SSB periodicity changes only
    the common signals, so its saving comes from the baseline run itself. 4 users per cell (the
    evaluation uses 10) at 10 / 4 times the files per user, so the load stays the same."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system import energy as E
    load = load if load in ("zero", "low", "light", "medium") else "light"
    txru = int(txru) if int(txru) in (64, 48, 32, 16, 8) else 64
    offset_db = float(max(-12.0, min(0.0, float(offset_db))))
    ssb_ms = int(ssb_ms) if int(ssb_ms) in (20, 40, 80, 160) else 20
    category = 2 if int(category) == 2 else 1
    slots = int(max(100, min(int(slots), 600)))
    per_cell = 4
    rate = 0.0 if load == "zero" else NE_RATE[load] * 10 / per_cell
    model = E.PowerModel(category=category)
    if load == "zero":
        base = E._zero_run(slots)
    else:
        base = E.nes_run(load, n_slots=slots, seed=int(seed), per_cell=per_cell, rate=rate)
    changed = txru != 64 or offset_db != 0.0
    if changed and load != "zero":
        sch = E.nes_run(load, txru=txru, offset_db=offset_db, n_slots=slots, seed=int(seed), per_cell=per_cell, rate=rate)
    else:
        sch = base
    if load == "zero" and changed:            # no data: only the common signals' power changes
        sch = dict(base)
        sch["activity"] = dict(base["activity"], n_ports=txru, n_ports_full=64, dl_power_offset_db=offset_db)
    sig0 = E.CommonSignals(20.0)
    sig1 = E.CommonSignals(float(ssb_ms))
    cell = 0
    e0 = E.energy(base["activity"], base["kinds"], model, sig0, trace=cell)
    e1 = E.energy(sch["activity"], sch["kinds"], model, sig1, trace=cell)
    gain = E.saving(e1, e0)
    # saving of the SSB periodicity alone, from the baseline run, both categories
    per = [20, 40, 80, 160]
    ssb_curve = {c: [round(100 * E.saving(E.energy(base["activity"], base["kinds"], E.PowerModel(category=c),
                                                  E.CommonSignals(float(p))),
                                         E.energy(base["activity"], base["kinds"], E.PowerModel(category=c), sig0)), 2)
                     for p in per] for c in (1, 2)}
    n_show = min(int(round(60 / e0.trace["symbol_ms"])), e0.trace["power"].size)          # the first 60 ms
    t_ms = np.arange(n_show) * e0.trace["symbol_ms"]
    step = max(1, n_show // 1200)
    tr = lambda rep: _f(rep.trace["power"][:n_show:step], 2)  # noqa: E731
    out = dict(version=propagon.__version__, system_version=ps.__version__, load=load, ssb_ms=ssb_ms, txru=txru,
               offset_db=offset_db, category=category, slots=slots, seed=int(seed), users_per_cell=per_cell,
               ru=round(100 * float(base["ru"]), 2), ru_scheme=round(100 * float(sch["ru"]), 2),
               gain=round(100 * gain, 2), mean_power=[round(float(e0.mean_power.mean()), 2), round(float(e1.mean_power.mean()), 2)],
               upt=[round(base.get("upt_mean", float("nan")) / 1e6, 1), round(sch.get("upt_mean", float("nan")) / 1e6, 1)],
               upt_loss=None if not base.get("upt_mean") else round(100 * (1 - sch["upt_mean"] / base["upt_mean"]), 2),
               latency_ms=[round(base.get("latency_mean", float("nan")) * 1e3, 2), round(sch.get("latency_mean", float("nan")) * 1e3, 2)],
               shares=[e0.shares(), e1.shares()], states=list(E.STATES), p=model.p,
               trace=dict(t=_f(t_ms[::step], 3), base=tr(e0), scheme=tr(e1)), ssb=dict(period=per, cat=ssb_curve))
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


def beam_prediction(case="spatial", set_b=8, n_train=800, epochs=30, seed=1):
    """TR 38.843 AI beam management: BM-Case1 (best of 32 Tx beams from 8 or 4 measured) or BM-Case2
    (best beam 80 ms ahead from the last 4 measurements) on freshly generated TR 38.843 datasets, a
    NumPy MLP trained in the browser, against the non-AI baseline (best measured beam) and the companies'
    results of the TR 38.843 workbooks."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system import ai_ran as A
    case = "temporal" if case == "temporal" else "spatial"
    epochs = int(max(5, min(int(epochs), 60)))
    if case == "spatial":
        set_b = 4 if int(set_b) == 4 else 8
        n_train = int(max(200, min(int(n_train), 2000)))
        res, model = A.bm_case1(n_train=n_train, n_test=max(200, n_train // 3), set_b=set_b, hidden=(128, 128),
                                epochs=epochs, seed=int(seed), chunk=n_train)
    else:
        set_b = 8 if int(set_b) == 8 else 32
        n_train = int(max(50, min(int(n_train) // 4, 400)))           # users (8 snapshots each)
        res, model = A.bm_case2(n_train_ue=n_train, n_test_ue=max(40, n_train // 3), set_b=set_b, hidden=(128, 128),
                                epochs=epochs, seed=int(seed), chunk=n_train)
    cmp = A.compare_38843(res)
    hist = [dict(epoch=i + 1, **{k: round(float(v), 4) for k, v in h.items() if k != "epoch"})
            for i, h in enumerate(model.history)]
    out = dict(version=propagon.__version__, system_version=ps.__version__, case=res.case, set_a=res.set_a,
               set_b=res.set_b, set_b_beams=res.config["set_b"], n_train=res.n_train, n_test=res.n_test,
               n_params=res.n_params, epochs=epochs, ai={k: round(float(v), 3) for k, v in res.ai.items()},
               nonai={k: round(float(v), 3) for k, v in res.nonai.items()},
               overhead=round(100 * res.rs_overhead_reduction, 1), compare=cmp, history=hist, seed=int(seed))
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


# ---- System 3.0, module 2: scale ----
def scale_campaign(preset="38.901-UMa", per_cell=10, drops=4, root_seed=0, order="grid"):
    """A campaign of user drops (propagon.system.scale.Campaign, run serially in the browser): every
    drop's seed comes from the root seed and the drop's own parameters, so running the jobs in another
    order (or on a cluster) gives the same results. Each drop's full-buffer user rates come from the
    batched MIESM abstraction; a subset is checked against the scalar one."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system import scale as SC
    from propagon.system.abstraction import MIESMAbstraction
    preset = preset if preset in ("38.901-UMa", "38.901-UMi", "38.901-RMa", "38.901-InH") else "38.901-UMa"
    per_cell = int(max(2, min(int(per_cell), 30)))
    drops = int(max(1, min(int(drops), 8)))
    fn = "propagon.system.scale:drop_geometry"
    camp = SC.Campaign(fn, [dict(preset=preset, per_cell=per_cell, full=True)], replicas=drops, root_seed=int(root_seed))
    seq = list(range(len(camp)))
    if order == "reverse":
        seq = seq[::-1]
    res, sec = [None] * len(camp), [0.0] * len(camp)
    for i in seq:                                          # the jobs one by one, in the chosen order
        j = camp.jobs[i]
        t = time.time()
        res[i] = SC._call(fn, j.params, j.seed, camp.seed_arg)
        sec[i] = time.time() - t
    # the batched abstraction against the scalar one on the users of the first drop
    g = np.asarray(res[0]["geometry_all_db"], float)
    n_prb = 106
    S = np.broadcast_to(10 ** (g[:, None] / 10), (len(g), n_prb))
    ab = MIESMAbstraction()
    B = SC.BatchedAbstraction(ab)
    k = min(len(g), 120)
    t = time.time()
    sel = [ab.select_mcs(S[i], n_prb) for i in range(k)]
    t_scalar = (time.time() - t) / k
    t = time.time()
    mm, _, _ = B.select_mcs(S, n_prb)
    t_batch = (time.time() - t) / len(g)
    agree = float(np.mean(np.array([s[0] for s in sel]) == mm[:k]))
    drops_out = [dict(seed=camp.jobs[i].seed, n_users=r["n_users"], geometry_db=_f(r["geometry_db"], 2),
                      rate_mbps=_f(r["rate_mbps"], 2), mean_rate_mbps=round(r["mean_rate_mbps"], 2), s=round(sec[i], 2),
                      geometry=dict(zip(("x", "y"), _cdf(r["geometry_all_db"], 50))),
                      rate=dict(zip(("x", "y"), _cdf(r["rate_all_mbps"], 50)))) for i, r in enumerate(res)]
    allg = np.concatenate([r["geometry_all_db"] for r in res])
    allr = np.concatenate([r["rate_all_mbps"] for r in res])
    out = dict(version=propagon.__version__, system_version=ps.__version__, preset=preset, per_cell=per_cell,
               drops=drops, root_seed=int(root_seed), order=order, run_order=seq, jobs=drops_out,
               pooled=dict(geometry=dict(zip(("x", "y"), _cdf(allg, 60))), rate=dict(zip(("x", "y"), _cdf(allr, 60))),
                           n=int(allg.size)),
               abstraction=dict(scalar_us=round(t_scalar * 1e6, 1), batched_us=round(t_batch * 1e6, 1), checked=k, agree=agree,
                                speedup=round(t_scalar / max(t_batch, 1e-12), 1)))
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


_TW = {}


def _twin_data():
    """The demo copy of the POWDER outdoor RSS dataset (py/data/powder_twin.json, written there by
    system.js on first use): surface model at 8 m, the 25 fixed receivers, 4,127 campus samples."""
    if "d" in _TW:
        return _TW["d"]
    import base64
    import os
    from propagon.system import twin as T
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "powder_twin.json")
    with open(p) as fh:
        j = json.load(fh)
    dec = lambda s, t: np.frombuffer(base64.b64decode(s), t)
    nx, ny, c = j["nx"], j["ny"], j["cell"]
    z = dec(j["z_dm"], np.uint16).reshape(ny, nx) / 10.0 + j["z0"]
    surf = T.SurfaceModel(j["x0"] + c * np.arange(nx), j["y0"] + c * np.arange(ny), z, ground_window_m=60)
    sites = np.array(j["sites"])
    sxy = np.array(j["site_xy"], float)
    tx = dec(j["tx"], np.float32).reshape(-1, 2).astype(float)
    R = dec(j["rss"], np.int16).reshape(len(tx), len(sites))
    si, sj = np.nonzero(R > -32768)
    data = T.RSSData(np.arange(len(tx)).astype(str), tx, si, sites[sj], sxy[sj], R[si, sj] / 10.0,
                     np.zeros(len(tx), int), np.full(len(tx), ""), 12)
    _TW["d"] = dict(surf=surf, data=data, sites=sites, sxy=sxy, noise=dict(j["noise"]), fc=j["fc_hz"],
                    test=dict(random=dec(j["random_test"], np.uint8).astype(bool),
                              grid=dec(j["grid_test"], np.uint8).astype(bool)), src=j["source"],
                    span=(j["first"], j["last"]))
    return _TW["d"]


def radio_twin(split="random", site="cnode-ustar-dd-b210", feed=100, n_loc=100, seed=1):
    """A radio digital twin of the POWDER network (University of Utah): fit a per-receiver
    log-distance model and the twin (map: diffraction and clutter) on the training samples, then
    feed ``feed`` % of them (drawn at random) to the live twin; RMSE on the test samples,
    the radio map of one receiver and transmitter localization of ``n_loc`` test samples."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system import twin as T
    D = _twin_data()
    split = split if split in ("random", "grid") else "random"
    data, surf, sites = D["data"], D["surf"], D["sites"]
    site = site if site in set(sites.tolist()) else "cnode-ustar-dd-b210"
    feed = int(max(0, min(int(feed), 100)))
    test_m = D["test"][split]
    tr = data.subset(data.key[~test_m])
    te = data.subset(data.key[test_m])
    kw = dict(n_profile=48)
    key = ("feat", split)
    if key not in _TW:
        m = T.RadioTwin(surf, D["fc"], D["noise"], **kw)
        _TW[key] = (m.features(tr.tx[tr.sample], tr.rx, tr.site), m.features(te.tx[te.sample], te.rx, te.site))
    ftr, fte = _TW[key]
    ld = T.RadioTwin(surf, D["fc"], D["noise"], model="log-distance")
    ld.fit(tr)
    tw = T.RadioTwin(surf, D["fc"], D["noise"], **kw)
    tw.fit(tr, features=ftr)
    lv = T.RadioTwin(surf, D["fc"], D["noise"], **kw)
    lv.fit(tr, features=ftr)
    n_feed = int(round(tr.n_samples * feed / 100))
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(tr.n_samples)                  # the order in which measurements reach the twin
    if n_feed:
        fed = np.zeros(tr.n_samples, bool)
        fed[order[:n_feed]] = True
        sel = fed[tr.sample]
        sub = tr.subset(tr.key[fed])                       # subset keeps the time order, as the links of sel
        lv.update(sub, features={k: v[sel] for k, v in ftr.items()})
    t_fit = time.time() - t0
    floor = tw._floor(te.site)
    above = te.rss >= floor + 3
    models = {"log-distance": (ld, False, None), "twin": (tw, False, fte), "live twin": (lv, True, fte)}
    err = {}
    for name, (m, live, f) in models.items():
        e = m.predict(te.tx[te.sample], te.rx, te.site, live=live, features=f) - te.rss
        err[name] = dict(rmse=round(float(np.sqrt(np.mean(e[above] ** 2))), 2),
                         rmse_all=round(float(np.sqrt(np.mean(e ** 2))), 2))
    # the learning curve: RMSE of the live twin fed 0 to 100 % of the training measurements
    import copy
    curve = []
    for f in (0, 5, 10, 25, 50, 100):
        if f == feed:
            curve.append([f, err["live twin"]["rmse"]])
            continue
        c = copy.copy(tw)
        c.gp, c.noise = {}, dict(tw.noise)
        c.fit_ = copy.deepcopy(tw.fit_)
        k = int(round(tr.n_samples * f / 100))
        if k:
            fed = np.zeros(tr.n_samples, bool)
            fed[order[:k]] = True
            c.update(tr.subset(tr.key[fed]), features={q: v[fed[tr.sample]] for q, v in ftr.items()})
        e = c.predict(te.tx[te.sample], te.rx, te.site, live=True, features=fte) - te.rss
        curve.append([f, round(float(np.sqrt(np.mean(e[above] ** 2))), 2)])
    # radio maps on a 40 m grid over the transmitter area
    step = 40.0
    gx = np.arange(data.tx[:, 0].min() - 60, data.tx[:, 0].max() + 60, step)
    gy = np.arange(data.tx[:, 1].min() - 60, data.tx[:, 1].max() + 60, step)
    pos = {str(n): D["sxy"][i] for i, n in enumerate(sites)}
    t1 = time.time()
    maps = {name: {n: m.radio_map(n, pos[n], gx, gy, live=live) for n in pos} for name, (m, live, _) in models.items()}
    t_maps = time.time() - t1
    pick = np.sort(rng.choice(te.n_samples, min(int(n_loc), te.n_samples), replace=False))
    loc = {k: [] for k in models}
    ex = None
    for i in pick:
        sel = te.sample == i
        if sel.sum() < 3:
            continue
        rss = {str(n): float(v) for n, v in zip(te.site[sel], te.rss[sel])}
        for name, (m, _, _) in models.items():
            p, _ = m.localize(rss, maps[name], gx, gy)
            loc[name].append(float(np.hypot(*(np.array(p) - te.tx[i]))))
            if ex is None and name == "live twin":
                ex = dict(truth=_f(te.tx[i], 1), est=_f(p, 1))
    sel_tr = (tr.site == site) & (tr.rss >= tw._floor(tr.site) + 3)
    M = maps["live twin"][site]
    return dict(
        split=split, site=site, feed=feed, n_train=int(tr.n_samples), n_test=int(te.n_samples), n_fed=n_feed,
        errors=err, n_links=int(above.sum()), curve=curve,
        fit=dict(slope=round(float(np.median(list(tw._site_slope.values()))), 1), w_diff=round(tw.fit_.w_diff, 3),
                 w_clutter=round(tw.fit_.w_clutter, 4)),
        map=dict(x=_f(gx, 0), y=_f(gy, 0), z=[_f(r, 1) for r in M], site_xy=_f(pos[site], 0),
                 lo=round(float(lv.noise.get(site, -100)), 0)),
        meas=dict(x=_f(tr.tx[tr.sample][sel_tr][:400, 0], 0), y=_f(tr.tx[tr.sample][sel_tr][:400, 1], 0)),
        loc={k: dict(median=round(float(np.median(v)), 0), cdf=dict(zip(("x", "y"), _cdf(v, 40)))) for k, v in loc.items()},
        n_loc=len(loc["twin"]), example=ex, sites=[str(s) for s in sites],
        source=D["src"], span=D["span"], s=round(time.time() - t0, 1), s_fit=round(t_fit, 1), s_maps=round(t_maps, 1))


IM_ARRAYS = {16: ((2, 4, 2), (2, 4)), 32: ((4, 4, 2), (4, 4)), 64: ((4, 8, 2), (4, 8))}


def imt2030_check(fc_ghz=7, ports=64, layers=16, ues=6, slots=30, peak_layers=8, peak_qm=10, peak_bw=100,
                  seed=1):
    """A 6G indoor hotspot against the IMT-2030 requirements of TR 38.914: the
    IMT-2020 method (full buffer, multi-user MIMO from SRS, M.2412 overhead)
    on the TR 38.914 indoor hotspot (12 TRxPs on 120 m x 50 m) with the chosen
    carrier, ports and layers, and the TS 38.306 peak rate of a configuration."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system import imt2030 as I
    fc = 7e9 if float(fc_ghz) >= 5 else 4e9
    ports = int(ports) if int(ports) in IM_ARRAYS else 64
    layers = int(max(4, min(int(layers), 16)))
    ues = int(max(2, min(int(ues), 10)))
    slots = int(max(10, min(int(slots), 60)))
    bs, txru = IM_ARRAYS[ports]
    case = dict(I.IMT2030_CASES["InH-7GHz-64T"], fc=fc, bs=bs, txru=txru, max_layers=layers,
                name=f"InH-{fc / 1e9:.0f}GHz-{ports}T")
    r = I.evaluate_imt2030(case, drops=1, n_slots=slots, warmup=max(5, slots // 3), ues_per_trxp=ues, seed=int(seed))
    der = I.derived_kpis(r.avg, r.p5, case["agg_bandwidth"], case["trxp_per_m2"])
    req = I.requirements()
    pk = {d: I.peak_rate(int(peak_layers) if d == "DL" else min(int(peak_layers), 4), int(peak_qm),
                         float(peak_bw) * 1e6, 30e3, d) for d in ("DL", "UL")}
    rows = I.scorecard(se={case["name"]: dict(avg=r.avg, p5=r.p5)}, peak={d: dict(pk[d], label=f"{pk[d]['layers']} layers, "
                       f"{2 ** int(peak_qm)}QAM, {float(peak_bw):.0f} MHz") for d in pk})
    for row in rows:
        row["value"] = None if row["value"] is None else round(float(row["value"]), 3)
    out = dict(version=propagon.__version__, system_version=ps.__version__, case=case["name"], fc_ghz=fc / 1e9,
               ports=ports, layers=layers, ues=ues, slots=slots, n_ues=int(r.n_ues), avg=round(r.avg, 2),
               p5=round(r.p5, 3), mean_layers=round(float(r.info["mean_layers"]), 2),
               bler=round(float(r.info["initial_bler"]), 3), derived={k: round(v, 2) for k, v in der.items()},
               req=dict(avg=req["average_se"]["Indoor Hotspot"]["dl"], p5=req["p5_se"]["Indoor Hotspot"]["dl"],
                        atc=req["area_traffic_capacity_mbps_m2"]["dl"]),
               peak={d: dict(rate_gbps=round(pk[d]["rate_gbps"], 2), peak_se=round(pk[d]["peak_se"], 2),
                             layers=pk[d]["layers"], n_prb=pk[d]["n_prb"]) for d in pk},
               rows=rows, cdf=dict(zip(("x", "y"), _cdf(r.user_se, 50))))
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


def imt2030_toolkit(carriers=6, bw_mhz=100, dl_layers=8, dl_qm=10, ul_layers=8, ul_qm=8, slot="mini", duplex="FDD",
                    users=20, seed=0):
    """The requirements of Report ITU-R M.2576 that can be calculated, and the
    factory positioning simulation of M.2577 with a few users, for a radio
    technology described by its carriers, layers, modulation and slots."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon import imt2030 as I
    from propagon.imt2030.report import format_required, format_value, format_where
    bw = float(bw_mhz) * 1e6
    c = I.nr_reference()
    c.name = "Your technology"
    c.description = ""
    c.carriers = [dict(bandwidth_hz=bw, scs_hz=30e3, fr="FR1") for _ in range(int(max(1, min(int(carriers), 16))))]
    c.dl_layers, c.dl_qm, c.ul_layers, c.ul_qm = int(dl_layers), int(dl_qm), int(ul_layers), int(ul_qm)
    c.latency = dict(pattern="FDD" if duplex == "FDD" else "DDDSU", scs_khz=30, capability=2 if slot == "mini" else 1,
                     mapping="B" if slot == "mini" else "A", symbols=4 if slot == "mini" else 14, p=0.1)
    ev = I.Evaluation(c).run("calculated")
    users = int(max(0, min(int(users), 60)))
    if users:
        ev.run([dict(function="positioning", args=dict(environment="InF-ISAC", users=users, seed=int(seed)))])
    rows = []
    for r in ev.rows(optional=False):
        ratio = None
        if r["met"] is not None and r["op"] and not isinstance(r["value"], dict) and not isinstance(r["value"], bool):
            v, w = float(r["value"]), float(r["value_required"])
            ratio = v / w if r["op"] == ">=" else (w / v if v else None)
        rows.append(dict(id=r["id"], name=r["name"], unit=r["unit"] or "", where=format_where(r), direction=r["direction"] or "",
                         required=format_required(r), value=format_value(r), met=r["met"],
                         ratio=None if ratio is None else round(ratio, 3)))
    rows.sort(key=lambda r: r["met"] is None)                    # what was evaluated here comes first
    s = ev.summary()
    out = dict(version=propagon.__version__, rows=rows, met=s["met"], not_met=s["not_met"], open=s["open"], total=s["total"],
               errors=ev.results["positioning/InF-ISAC"]["samples"] if users else [], users=users,
               bandwidth=c.bandwidth_hz / 1e6, report=I.report(ev, format="html"),
               documents=[dict(document=d["document"], status=d["status"]) for d in I.documents()])
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


def ns3_export(per_cell=10, shadowing=True, realizations=10, seed=1):
    """The network of examples/system/16_ns3.py (TR 38.901 UMa, 7 sites x 3 sectors, 500 m, 3.5 GHz,
    20 MHz, one 3GPP element per sector) exported for ns-3 5G-LENA: the scenario file and the ns-3
    program, and Propagon's full-load downlink SINR of the exported users (LOS states and shadow
    fading drawn ``realizations`` times, as ns3.compare pools them)."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon import AntennaArray
    from propagon.system import ns3
    per_cell = int(max(2, min(int(per_cell), 20)))
    realizations = int(max(1, min(int(realizations), 40)))
    sh = bool(shadowing) and str(shadowing) not in ("false", "0", "no")
    net = ps.Network.hexagonal(500.0, n_rings=1, sectors=3, h_bs=25.0, scenario="UMa", fc=3.5e9, bandwidth=20e6,
                               power_dbm=46.0, antenna=AntennaArray(1, 1, "V", "3gpp", fc=3.5e9), downtilt=12.0,
                               wrap_around=False, ue_rule=ps.DropRule(indoor=0.0, in_car=0.0, min_distance=35.0))
    ues = net.drop_ues(per_cell, rng=np.random.default_rng(int(seed)))
    lb = ps.link_budget(net, ues, seed=int(seed), association="rsrp")
    f = ns3.export_network(lb, "/tmp/ns3-export", sim_time_s=0.3, warmup_s=0.1, shadowing=sh, seed=int(seed))
    p = []
    for k in range(realizations):
        b = ps.link_budget(net, ues, seed=int(seed) * 1000 + k, association="rsrp", shadowing=sh)
        p.append(np.asarray(b.sinr_db(1.0), float))
    p = np.concatenate(p)
    cells = [dict(x=round(float(c.position[0]), 1), y=round(float(c.position[1]), 1), az=float(c.azimuth))
             for c in net.cells]
    P = np.asarray(ues.position, float)
    out = dict(version=propagon.__version__, system_version=ps.__version__, per_cell=per_cell, shadowing=sh,
               n_ues=int(lb.n_ues), n_cells=int(net.n_cells), realizations=realizations,
               scenario=f.read_text(), program=ns3.NS3_PROGRAM.lstrip(), cells=cells,
               ues=dict(x=_f(P[:, 0], 1), y=_f(P[:, 1], 1), serving=[int(v) for v in lb.serving]),
               percentiles=[5, 10, 25, 50, 75, 90, 95], propagon_db=_f(np.percentile(p, [5, 10, 25, 50, 75, 90, 95]), 2),
               cdf=_f(np.percentile(p, np.arange(0, 101, 2)), 2))
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


# --------------------------------------------------------------------------- #
# System 3.1: ray-traced networks and the batched (GPU) loop
# --------------------------------------------------------------------------- #

def _rt_city(blocks, sites, seed):
    """A Manhattan grid and tri-sector sites on its street crossings."""
    import propagon as pg
    from propagon.antenna import AntennaArray
    from propagon.coverage import Site
    n = 4 if int(blocks) <= 4 else 6
    sc = pg.city_grid(n, n, seed=int(seed))
    pitch = 80.0                                                  # 60 m blocks, 20 m streets
    cross = (np.arange(n - 1) - (n - 2) / 2) * pitch               # street centre lines
    if int(sites) == 1:
        xy = [(cross[len(cross) // 2], cross[len(cross) // 2])]
    else:
        lo, hi = cross[0] if n == 4 else cross[1], cross[-1] if n == 4 else cross[-2]
        xy = [(lo, lo), (hi, lo), ((lo + hi) / 2, hi)]
    ant = AntennaArray(2, 2, "X", "3gpp")
    S = []
    for k, (x, y) in enumerate(xy):
        S += Site.tri_sector((float(x), float(y), 30.0), 40.0, ant, downtilt_deg=10, name=f"site{k + 1}")
    return sc, S, [tuple(map(float, p)) for p in xy]


def rt_network(blocks=4, sites=3, users=30, power="equal", slots=150, seed=1):
    """A ray-traced city network through the System loop: users on the
    streets, every site traced to every user, the batched downlink loop on
    the traced channels, and the same sites with the stochastic TR 38.901 UMi
    channel for comparison; plus the network's SINR map."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    import propagon as pg
    from propagon.radiomap import MapSurface
    from propagon.system.batched import BatchedSimulation
    from propagon.system.rtnet import RTNetworkChannel, network_map, rt_link_budget, rt_users
    users = int(max(6, min(int(users), 60)))
    slots = int(max(50, min(int(slots), 300)))
    sc, S, xy = _rt_city(blocks, sites, seed)
    net = ps.Network.from_sites(S, fc=3.5e9, bandwidth=20e6, scenario="UMi")
    ues = rt_users(sc, n=users, seed=int(seed) + 7, min_distance_to=[(x, y, 0) for x, y in xy], min_distance=15)
    rt = pg.RayTracer(sc, max_depth=2, diffraction=True)
    t1 = time.time()
    lb = rt_link_budget(net, ues, tracer=rt, seed=int(seed))
    t_trace = time.time() - t1
    nl = min(6, net.n_cells)
    ch = RTNetworkChannel(lb, n_sites=min(3, len(xy)))
    t1 = time.time()
    r = BatchedSimulation([lb], channels=[ch], n_slots=slots, power_control=power, record=True,
                          sim_kw=dict(n_links=nl)).run()
    t_sim = time.time() - t1
    s_rt = r.results()[0].summary()
    lb38 = ps.link_budget(net, ues, seed=int(seed))
    s38r = ps.SystemSimulation(lb38, n_slots=slots, n_links=nl, seed=int(seed)).run()
    s38 = s38r.summary()
    # SINR map on a coarse grid
    half = 4 * 80 / 2 if int(blocks) <= 4 else 6 * 80 / 2
    step = 16.0
    xs = np.arange(-half + step / 2, half, step)
    X, Y = np.meshgrid(xs, xs)
    P = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 1.5)]
    surf = MapSurface(P, np.tile([0.0, 0.0, 1.0], (len(P), 1)), np.full(len(P), step * step), sc.inside(P) < 0,
                      kind="grid", shape=X.shape, u=xs, v=xs)
    nm = network_map(net, surf, tracer=rt)
    tp_rt = r.delivered_bits[0] / (slots * r.slot_s) / 1e6
    tp_38 = s38r.throughput_bps() / 1e6
    tr = r.trace
    busiest = int(np.argmax(np.bincount(lb.serving, minlength=net.n_cells)))
    g = tr["grid"][:, 0, busiest]                                          # (T, K)
    own = np.unique(g[g >= 0])
    gi = np.full(g.shape, np.nan)
    for i, u in enumerate(own):
        gi[g == u] = i
    eff = tr["eff_db"][:, 0]
    mcs = tr["mcs"][:, 0]
    ok = np.isfinite(eff) & (mcs >= 0)
    sub = np.flatnonzero(ok.ravel())[:: max(1, int(ok.sum() // 600))]
    out = dict(version=propagon.__version__, system_version=ps.__version__, n_cells=net.n_cells, users=users,
               slots=slots, power=power, trace_s=round(t_trace, 2), sim_s=round(t_sim, 2),
               rt=dict(cell=s_rt["cell_throughput_mbps"], p5=s_rt["user_throughput_mbps"]["p5"],
                       mean=s_rt["user_throughput_mbps"]["mean"], bler=s_rt["initial_bler"], mcs=s_rt["mean_mcs"]),
               umi=dict(cell=s38["cell_throughput_mbps"], p5=s38["user_throughput_mbps"]["p5"],
                        mean=s38["user_throughput_mbps"]["mean"], bler=s38["initial_bler"], mcs=s38["mean_mcs"]),
               los=round(float(lb.los[np.arange(users), lb.serving].mean()), 3),
               cdf_rt=dict(zip(("x", "y"), _cdf(tp_rt, 40))), cdf_umi=dict(zip(("x", "y"), _cdf(tp_38, 40))),
               map=dict(x=_f(xs, 1), y=_f(xs, 1), z=[_f(row, 1) for row in nm.grid(nm.sinr_db)],
                        summary={k: v for k, v in nm.summary().items() if k != "cells_serving"}),
               buildings=[[_f(np.r_[b.footprint[:, 0], b.footprint[0, 0]], 1),
                           _f(np.r_[b.footprint[:, 1], b.footprint[0, 1]], 1)] for b in sc.buildings],
               users_xy=dict(x=_f(ues.position[:, 0], 1), y=_f(ues.position[:, 1], 1),
                             cell=[int(c) for c in lb.serving]),
               sites=dict(x=[p[0] for p in xy], y=[p[1] for p in xy]),
               la=dict(x=_f(eff.ravel()[sub], 2), y=[int(v) for v in mcs.ravel()[sub]]),
               grid=dict(z=[[None if not np.isfinite(v) else int(v) for v in row] for row in gi.T],
                         cell=busiest, n_users=int(len(own))))
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


def batched_check(drops=2, ues_per_cell=2, slots=60, seed=1):
    """The batched loop against the reference loop on the same drops of a
    21-cell urban micro network: per-drop statistics, per-user throughput of
    both, and the time each takes."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system.batched import BatchedSimulation
    drops = int(max(1, min(int(drops), 4)))
    per = int(max(1, min(int(ues_per_cell), 4)))
    slots = int(max(20, min(int(slots), 200)))
    net = ps.Network.hexagonal(isd=200.0, n_rings=1, sectors=3, h_bs=10.0, scenario="UMi", fc=3.5e9,
                               bandwidth=20e6, power_dbm=44.0)
    lbs = [ps.link_budget(net, net.drop_ues(per_cell=per, seed=int(seed) + d), seed=int(seed) + d)
           for d in range(drops)]
    t1 = time.time()
    bs = BatchedSimulation(lbs, n_slots=slots)
    r = bs.run()
    t_b = time.time() - t1
    ref, t_ref = [], 0.0
    for d, lb in enumerate(lbs):
        t1 = time.time()
        ref.append(ps.SystemSimulation(lb, n_slots=slots, seed=bs.sims[d].seed).run())
        t_ref += time.time() - t1
    rows = []
    for d in range(drops):
        a, c = r.results()[d].summary(), ref[d].summary()
        rows.append(dict(drop=d + 1, cell_b=a["cell_throughput_mbps"], cell_r=c["cell_throughput_mbps"],
                         p5_b=a["user_throughput_mbps"]["p5"], p5_r=c["user_throughput_mbps"]["p5"],
                         bler_b=a["initial_bler"], bler_r=c["initial_bler"],
                         corr=round(float(np.corrcoef(r.delivered_bits[d], ref[d].delivered_bits)[0, 1]), 4)))
    dur = slots * r.slot_s
    xb = np.concatenate([r.delivered_bits[d] for d in range(drops)]) / dur / 1e6
    xr = np.concatenate([x.delivered_bits for x in ref]) / dur / 1e6
    out = dict(version=propagon.__version__, system_version=ps.__version__, drops=drops,
               users=int(r.delivered_bits.shape[1]), cells=net.n_cells, slots=slots, rows=rows,
               t_batched=round(t_b, 2), t_loop=round(r.timing["loop_s"], 2), t_setup=round(r.timing["setup_s"], 2),
               t_reference=round(t_ref, 2), scatter=dict(x=_f(xr, 2), y=_f(xb, 2)),
               cdf_b=dict(zip(("x", "y"), _cdf(xb, 40))), cdf_r=dict(zip(("x", "y"), _cdf(xr, 40))))
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


# --------------------------------------------------------------------------- #
# System 3.2: Poisson networks, planning, CA/DC, sidelink, edge computing
# --------------------------------------------------------------------------- #

def ppp_check(alpha=4.0, density=5.0, noise="off", shadow=0.0, drops=4000, seed=1):
    """Downlink coverage of a Poisson network: the closed form (Andrews,
    Baccelli and Ganti 2011, with shadowing by the displacement theorem)
    against Monte Carlo, the hexagonal lattice of the same density, and one
    drop of the Poisson network with the cells of its users."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system import stochastic as st
    a = float(max(2.5, min(float(alpha), 6.0)))
    lam = float(max(0.5, min(float(density), 50.0)))
    n = int(max(500, min(int(drops), 20000)))
    sh = float(max(0.0, min(float(shadow), 12.0)))
    snr = None if noise == "off" else 10 * a * 3 + float(noise)       # SNR at 1 km
    T = np.arange(-10.0, 21.0, 1.0)
    cf = st.ppp_coverage(T, lam, a, snr, shadow_db=sh)
    mc = st.ppp_coverage_mc(T, lam, a, snr, sh, n, seed=int(seed))
    hx = st.ppp_coverage_mc(T, lam, a, snr, sh, n, lattice="hex", seed=int(seed) + 1)
    rng = np.random.default_rng(int(seed))
    side = 1000.0 * np.sqrt(40.0 / lam)
    bs = st.ppp_points(lam, side, rng)
    ue = rng.uniform(-side / 2, side / 2, (300, 2))
    d = np.hypot(ue[:, None, 0] - bs[None, :, 0], ue[:, None, 1] - bs[None, :, 1])
    cell = np.argmin(d, 1)
    out = dict(version=propagon.__version__, system_version=ps.__version__, alpha=a, density=lam, shadow=sh,
               noise=noise, drops=n, T=_f(T, 1), closed=_f(cf, 4), mc=_f(mc, 4), hex=_f(hx, 4),
               max_error=round(float(np.nanmax(np.abs(cf - mc))), 4),
               mean_rate=round(st.mean_rate(lam, a, snr), 3) if sh == 0 else None,
               misr=round(st.misr_ppp(a), 3) if a > 2 else None,
               p0=round(float(np.interp(0.0, T, mc)), 3), p0_hex=round(float(np.interp(0.0, T, hx)), 3),
               drop=dict(bs_x=_f(bs[:, 0], 1), bs_y=_f(bs[:, 1], 1), ue_x=_f(ue[:, 0], 1), ue_y=_f(ue[:, 1], 1),
                         cell=[int(c % 6) for c in cell], side=round(side, 1)))
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


def network_plan(rings=1, channels=3, steps=4000, per_cell=10, seed=1):
    """Neighbour relations, PCIs and a frequency plan for a hexagonal urban
    macro network, with the SINR of reuse 1, the plan and the sector
    pattern."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    import dataclasses
    from propagon.system import planning as pn
    rings = int(max(1, min(int(rings), 2)))
    nch = int(max(2, min(int(channels), 4)))
    steps = int(max(500, min(int(steps), 20000)))
    net = ps.Network.hexagonal(isd=500, n_rings=rings, sectors=3)
    ues = net.drop_ues(per_cell=int(max(4, min(int(per_cell), 20))), seed=int(seed))
    lb = ps.link_budget(net, ues, seed=int(seed))
    nb = pn.neighbour_relations(lb)
    pci = pn.plan_pci(nb, net.site_of_cell, [c.azimuth for c in net.cells], seed=int(seed))
    fp = pn.plan_frequencies(lb, nch, anneal_steps=steps, seed=int(seed))
    sector = np.array([k % nch for k in range(net.n_cells)])
    cases = dict(reuse1=lb, plan=dataclasses.replace(lb, network=fp.network),
                 sector=dataclasses.replace(lb, network=pn._with_channels(net, sector, 20e6)))
    sinr = {}
    for k, v in cases.items():
        s = v.sinr_db()
        sinr[k] = dict(cdf=dict(zip(("x", "y"), _cdf(s, 40))), p5=round(float(np.percentile(s, 5)), 2),
                       p50=round(float(np.median(s)), 2), score=round(float(np.log2(10 ** (s / 10)).sum()), 1))
    cells = [dict(x=round(float(c.position[0] + 60 * np.cos(np.radians(c.azimuth))), 1),
                  y=round(float(c.position[1] + 60 * np.sin(np.radians(c.azimuth))), 1),
                  ch=int(fp.channel[k]), pci=int(pci.pci[k])) for k, c in enumerate(net.cells)]
    edges = [[int(i), int(j)] for i, j in zip(*np.nonzero(np.triu(nb.adjacency | nb.adjacency.T, 1)))]
    out = dict(version=propagon.__version__, system_version=ps.__version__, cells=cells, edges=edges,
               neighbours=nb.summary(), pci=dict(plan=pci.conflicts, random=pci.random_conflicts),
               sinr=sinr, channels=nch, steps=steps, history=_f(fp.history[:: max(1, len(fp.history) // 200)], 1))
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


def carrier_check(mode="ca", share=1.0, joint="joint", per_cell=4, slots=60, seed=1):
    """Carrier aggregation (3.5 GHz + 2.1 GHz on a 21-cell urban micro
    network) against one carrier, or dual connectivity (2.1 GHz macro + 3.5
    GHz small cells) against the better single layer."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system import carriers as ck
    per = int(max(2, min(int(per_cell), 8)))
    slots = int(max(20, min(int(slots), 200)))
    out = dict(version=propagon.__version__, system_version=ps.__version__, mode=mode, slots=slots)
    if mode == "ca":
        net = ps.Network.hexagonal(isd=200, n_rings=1, sectors=3, h_bs=10, scenario="UMi", fc=3.5e9,
                                   bandwidth=20e6, power_dbm=44)
        ues = net.drop_ues(per_cell=per, seed=int(seed))
        cars = [dict(fc=3.5e9), dict(fc=2.1e9)]
        lbs = [ps.link_budget(n, ues, seed=int(seed)) for n in ck.carrier_networks(net, cars)]
        one = ck.carrier_aggregation(net, ues, cars[:1], n_slots=slots, seed=int(seed), lbs=lbs[:1])
        two = ck.carrier_aggregation(net, ues, cars, ca_share=float(share), joint=joint == "joint",
                                     n_slots=slots, seed=int(seed), lbs=lbs)
        a, b = one.throughput_bps / 1e6, two.throughput_bps / 1e6
        out.update(single=one.summary(), ca=two.summary(), share=float(share), joint=joint,
                   cdf_a=dict(zip(("x", "y"), _cdf(a, 40))), cdf_b=dict(zip(("x", "y"), _cdf(b, 40))),
                   cdf_legacy=dict(zip(("x", "y"), _cdf(b[~two.capable], 40))) if (~two.capable).any() else None,
                   cdf_capable=dict(zip(("x", "y"), _cdf(b[two.capable], 40))) if two.capable.any() else None,
                   scatter=dict(x=_f(a, 2), y=_f(b, 2), ca=[bool(c) for c in two.capable]))
    else:
        mac = ps.Network.hexagonal(isd=500, n_rings=1, sectors=3, fc=2.1e9, scenario="UMa")
        scn = mac.add_small_cells(per_cell=2, fc=3.5e9, power_dbm=30, seed=int(seed))
        small = ps.Network([c for c in scn.cells if c.layer == "micro"], mac.area, mac.wrap, mac.ue_rule)
        ues = mac.drop_ues(per_cell=per, seed=int(seed) + 1)
        dc = ck.dual_connectivity(mac, small, ues, n_slots=slots, seed=int(seed))
        sb = ck.split_bearer(dc.mcg, dc.scg, 4e6, 5.0)
        out.update(summary=dc.summary(), info=dc.info,
                   cdf_mcg=dict(zip(("x", "y"), _cdf(dc.mcg / 1e6, 40))),
                   cdf_best=dict(zip(("x", "y"), _cdf(dc.best_layer / 1e6, 40))),
                   cdf_dc=dict(zip(("x", "y"), _cdf(dc.dc / 1e6, 40))),
                   split=dict(x=_f(dc.sinr_scg_db - dc.sinr_mcg_db, 2), y=_f(sb["split"], 3)),
                   gain_p50=round(float(np.median(sb["gain"])), 3))
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


def sidelink_check(density=0.5, period=50, duration=3, seed=1):
    """NR V2X Mode 2 broadcast on the TR 37.885 highway: PRR against
    distance for sensing-based and random resource selection."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system import sidelink as sl
    act = float(max(0.1, min(float(density), 1.0)))
    per = int(period) if int(period) in (20, 50, 100) else 50
    dur = float(max(1.5, min(float(duration), 6.0)))
    out = dict(version=propagon.__version__, system_version=ps.__version__, active=act, period=per, duration=dur)
    for sch in ("sensing", "random"):
        cfg = sl.SidelinkConfig(scheme=sch, active_share=act, period_ms=per, pdb_ms=per)
        r = sl.simulate_sidelink(cfg, duration_s=dur, warmup_s=1.0, seed=int(seed))
        out[sch] = dict(prr=_f(r.prr, 4), summary=r.summary())
        out["edges"] = _f(r.edges[:-1] + 10, 1)
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)


def mec_check(rate=2.0, kbits=200, server_ghz=20, backhaul=2, seed=1):
    """Edge computing on a 21-cell urban micro network: task latency of local
    computing, offloading everything and the best-response plan."""
    warnings.simplefilter("ignore")
    t0 = time.time()
    from propagon.system import mec as me
    net = ps.Network.hexagonal(isd=200, n_rings=1, sectors=3, h_bs=10, scenario="UMi", fc=3.5e9,
                               bandwidth=100e6, power_dbm=44)
    lb = ps.link_budget(net, net.drop_ues(per_cell=5, seed=int(seed)), seed=int(seed))
    tk = me.Tasks(rate_hz=float(max(0.2, min(float(rate), 10.0))), bits=1e3 * float(max(10, min(float(kbits), 2000))),
                  f_server_hz=1e9 * float(max(1, min(float(server_ghz), 100))),
                  backhaul_ms=float(max(0, min(float(backhaul), 50))))
    plan = me.plan_offloading(lb, tk)
    out = dict(version=propagon.__version__, system_version=ps.__version__, users=int(lb.n_ues), policies={})
    for name, o in (("Local", "local"), ("All to the edge", "edge"), ("Best response", plan.offload)):
        res = me.simulate_offloading(lb, tk, o, duration_s=20.0, seed=int(seed) + 1)
        out["policies"][name] = dict(res.summary(), cdf=dict(zip(("x", "y"), _cdf(res.latency_s * 1e3, 40))))
    out["plan"] = dict(plan.info, rounds=plan.rounds)
    out["ms"] = round((time.time() - t0) * 1e3)
    return _finite(out)
