"""Data for the 2.8 gradients demo (demos/#gradients): needs propagon >= 2.8 and PyTorch.

1. Site tuning: bearing and downtilt of two sites optimised with PyTorch gradients
   for street coverage above -85 dBm (example 34, part 1): coverage per step and the
   best-server maps before and after.
2. Gradient check: PyTorch derivatives of each receiver's path gain (dB) for the
   scene that the page traces live in the browser (py/demos.py gradients_check),
   which there are compared with finite differences of the NumPy ray tracer.

    python tools/build_gradients_demo.py        # writes data/gradients-demo.json
"""
import json
import os
import sys

import numpy as np
import torch

import propagon as pg
from propagon import radiomap as rm
from propagon.difftrace import DiffArray, DiffTracer, diff_radio_map

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py"))
import demos  # noqa: E402  (the same scene as the live check)

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "gradients-demo.json")
fc = 3.5e9
scene = pg.city_grid(3, 3, seed=2)
rt = pg.RayTracer(scene, max_depth=2)
dt = DiffTracer(rt, fc)

# ---- 1. site tuning ----
x = np.linspace(-110, 110, 34)
street = rm.ground(x, x, 1.5, scene)
panel = DiffArray(pg.AntennaArray(4, 4, element="3gpp"), fc)
pos = torch.tensor([[0.0, 40.0, 25.0], [-40.0, -40.0, 22.0]])
ori = torch.tensor([[90.0, 0.0, 0.0], [90.0, 0.0, 0.0]], requires_grad=True)
opt = torch.optim.Adam([ori], lr=5.0)
valid = torch.as_tensor(street.valid)
steps, maps = [], {}
for step in range(31):
    m = diff_radio_map(dt, pos, street, antennas=panel, orientations=ori)
    rss = m.rss_dbm(power_dbm=43.0, softmax_temperature=1.0)
    best = 3.0 * torch.logsumexp(rss / 3.0, 0)
    hard = m.rss_dbm(power_dbm=43.0).max(0).values.detach()
    steps.append(dict(step=step, coverage=round(float((hard[valid] > -85).double().mean()) * 100, 2),
                      bearing=[round(float(v), 2) for v in ori[:, 0]], downtilt=[round(float(v), 2) for v in ori[:, 1]]))
    if step in (0, 30):
        g = street.grid(hard.numpy())
        maps["start" if step == 0 else "end"] = [[None if not np.isfinite(v) or v < -160 else round(float(v), 1)
                                                  for v in row] for row in g]
    if step == 30:
        break
    cover = torch.sigmoid((best - (-85.0)) / 2.0)[valid]
    loss = -cover.mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        ori[:, 1].clamp_(-5, 25)
    print(steps[-1])

# ---- 2. gradient check (same scene and receivers as py/demos.py gradients_check) ----
tx = torch.tensor(demos.GD_TX, requires_grad=True)
rx = torch.tensor(demos.GD_RX, requires_grad=True)
dt2 = DiffTracer(demos.gd_tracer(), demos.GD_FC)
dt2.parameters("eps_r", "sigma")
P = dt2.trace(tx, rx)
gdb = P.gain_db()
check = {k: [] for k in ("tx_z", "rx_x", "eps_r", "sigma")}
for i in range(len(demos.GD_RX)):
    g = torch.autograd.grad(gdb[i], [tx, rx, dt2.eps_r, dt2.sigma], retain_graph=True, allow_unused=True)
    check["tx_z"].append(float(g[0][2]))
    check["rx_x"].append(float(g[1][i, 0]))
    check["eps_r"].append(float(g[2][0]))
    check["sigma"].append(float(g[3][0]))
res = dict(version=pg.__version__, x=x.round(2).tolist(), y=x.round(2).tolist(),
           polys=[[np.append(b.footprint[:, 0], b.footprint[0, 0]).round(1).tolist(),
                   np.append(b.footprint[:, 1], b.footprint[0, 1]).round(1).tolist()] for b in scene.buildings],
           sites=pos.numpy().tolist(), steps=steps, maps=maps,
           check=dict(gain_db=[round(float(v), 3) for v in gdb.detach()], **check))
with open(OUT, "w") as f:
    json.dump(res, f, separators=(",", ":"))
print("wrote", OUT, os.path.getsize(OUT) // 1024, "kB")
