"""Functions behind the Propagon System demos on propagon.github.io/system/.

Each returns plain Python lists/dicts for the page's charts. They run the real
``propagon.system`` package in the browser (Pyodide); nothing is precomputed.
"""
import time
import warnings

import numpy as np

import propagon
from propagon import system as ps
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
