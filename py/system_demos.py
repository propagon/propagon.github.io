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
