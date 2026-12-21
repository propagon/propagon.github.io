"""Browser demo of the Propagon scenario library tools (v2.10 to v2.13).

The page downloads a scenario file traced by the city pipeline, writes it to
the Pyodide file system, and calls :func:`atlas_demo`: open the file, generate
channels for the chosen arrays and OFDM settings, filter paths and sample users.
"""
import time

import numpy as np

from propagon import atlas

_CACHE = {}


def _f(a, nd=1):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in np.asarray(a, float).ravel()]


def _open(path):
    if path not in _CACHE:
        t0 = time.time()
        sc = atlas.load(path)
        _CACHE[path] = (sc, time.time() - t0)
    return _CACHE[path]


def atlas_demo(path="/home/pyodide/atlas-demo.pgs", carrier_ghz=28.0, bs="best", rows=4, cols=8,
               polarization="V", subcarriers=64, spacing_khz=120.0, kinds="all", max_order=3,
               users=200, weight="uniform", probe=0):
    sc, t_open = _open(path)
    t0 = time.time()
    kind_list = {"all": None, "los": ["LOS"], "los+refl": ["LOS", "reflection"],
                 "no-scat": ["LOS", "reflection", "diffraction"]}[kinds]
    params = dict(scenario=dict(tx_set="bs", rx_set="grid", carrier=carrier_ghz * 1e9),
                  tx_array=dict(rows=int(rows), cols=int(cols), polarization=polarization, element="3gpp",
                                orientation="toward_center"),
                  rx_array=dict(rows=1, cols=1, element="omni"),
                  ofdm=dict(subcarriers=int(subcarriers), spacing=spacing_khz * 1e3),
                  paths=dict(kinds=kind_list, max_order=int(max_order)))
    ds = atlas.generate(sc, params)
    t_gen = time.time() - t0
    st = ds.stats()
    # coverage map of the chosen or best base station (isotropic path gain of the kept paths)
    tx = None if bs == "best" else int(bs)
    m = ds.gain_map(tx)
    g = ds.grid
    # sampled users
    pick = ds.active().sample(int(users), "random" if weight != "uniform" else "uniform", seed=1,
                              weight=None if weight in ("uniform", "random") else weight)
    # one user: rays, power-delay profile and |H| over ports and subcarriers
    act = ds.active()
    # probe 0 is the user whose best link has the most paths, then fewer
    # (users within 40 m of every base station come last, their paths are too short to see)
    far = np.min(np.linalg.norm(act.rx_positions[None, :, :2] - act.tx_positions[:, None, :2], axis=2), 0) > 40
    rank = np.lexsort((-np.max(act.gain_db, 0), -np.max(act.n_paths, 0), ~far)) if act.n_rx else np.zeros(1, int)
    probe = int(np.clip(probe, 0, max(act.n_rx - 1, 0)))
    one = act.select([rank[probe]]) if act.n_rx else ds.select([0])
    t_best = int(np.argmax(one.gain_db[:, 0]))
    rows_, _ = one._link_rows([t_best], [0])
    P = one.paths
    rays, pdp_t, pdp_p, kinds_out = [], [], [], []
    for r in rows_:
        pts = P["points"][r]
        pts = pts[~np.isnan(pts[:, 0])]
        line = np.r_[one.tx_positions[t_best][None], pts, one.rx_positions[0][None]]
        rays.append([_f(line[:, 0]), _f(line[:, 1]), int(P["kind"][r])])
        pdp_t.append(float(P["delay"][r] * 1e9))
        pdp_p.append(float(10 * np.log10(0.5 * np.sum(np.abs(P["a"][r]) ** 2))))
    H = one.H[t_best, 0, 0] if one.H is not None else np.zeros((1, 1))           # (S, K)
    with np.errstate(divide="ignore"):
        hdb = 20 * np.log10(np.abs(H) + 1e-30)
    mesh_b = sc.scene().buildings
    polys = [[_f(np.r_[b.footprint[:, 0], b.footprint[0, 0]]), _f(np.r_[b.footprint[:, 1], b.footprint[0, 1]])]
             for b in mesh_b]
    import os
    return dict(
        name=sc.name, city=sc.meta.get("city", ""), carriers=[c / 1e9 for c in sc.carriers],
        bytes=os.path.getsize(path), n_paths_file=int(sum(l["n_paths"] for l in sc.links)),
        n_buildings=len(mesh_b), n_grid=len(sc.rx_sets["grid"]), n_bs=len(sc.tx_sets["bs"]),
        ms_open=round(t_open * 1e3), ms_gen=round(t_gen * 1e3), shape=list(ds.H.shape),
        los=round(100 * st["los_share"]), active=round(100 * st["active_share"]),
        ppl=round(st["paths_per_link"], 1), med=None if st["path_gain_db"]["median"] is None
        else round(st["path_gain_db"]["median"], 1),
        ds_ns=None if st["delay_spread_ns"]["median"] is None else round(st["delay_spread_ns"]["median"], 1),
        by_kind=st["paths_by_kind"],
        x=_f(g["x"]), y=_f(g["y"]), z=[_f(r) for r in m], polys=polys,
        sites=[_f(p) for p in ds.tx_positions],
        users=dict(x=_f(pick.rx_positions[:, 0]), y=_f(pick.rx_positions[:, 1])),
        probe=dict(i=probe, n=act.n_rx, pos=_f(one.rx_positions[0]), tx=t_best, rays=rays,
                   pdp_t=_f(pdp_t, 2), pdp_p=_f(pdp_p, 1), H=[_f(r) for r in hdb],
                   f_mhz=_f(ds.freqs / 1e6 if ds.freqs is not None else [], 2)),
        version=__import__("propagon").__version__)
