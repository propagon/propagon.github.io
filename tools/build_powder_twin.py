"""Build py/data/powder_twin.json, the small copy of the POWDER outdoor RSS
dataset that the digital twin demo on /system/ runs on.

Source: Mitchell, Baset, Kasera, Bhaskara, "A Dataset of Outdoor RSS
Measurements for Localization", University of Utah, Zenodo
10.5281/zenodo.10962857 (CC BY 4.0); surface model from State of Utah LiDAR.
Kept: the campus samples (in time order) of the random and grid splits, the fixed receivers
(not the shuttles), RSS to 0.1 dB, the surface model at 8 m (block maximum).

    python tools/build_powder_twin.py DATA_DIR    # DATA_DIR as for propagon.system.twin.fetch_powder
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

from propagon.system import twin

src = Path(sys.argv[1])
S = src / "separated_data"
T = S / "train_test_splits"
data = twin.load_powder(S / "all_data" / "single_tx.json")
noise = twin.powder_noise_floors(S / "all_data" / "no_tx.json")
keys = lambda f: set(json.loads((T / f).read_text()))
rnd_te, grd_te = keys("random_split/random_test.json"), keys("grid_split/grid_test.json")
campus = keys("random_split/random_train.json") | rnd_te
d = data.subset(sorted(campus))
fixed = sorted({str(n) for n in d.site if not str(n).startswith("bus-")})
pos = np.array([d.rx[d.site == n].mean(0) for n in fixed])
xy = np.concatenate([d.tx, pos])
lo, hi = xy.min(0) - 150, xy.max(0) + 150
s = twin.SurfaceModel.from_geotiff(src / "corrected_dsm.tif", west=lo[0], south=lo[1], east=hi[0], north=hi[1],
                                   step=16)
z0 = float(np.floor(s.z.min()))
R = np.full((d.n_samples, len(fixed)), -32768, np.int16)                 # RSS x 10, -32768 = not received
ix = {n: i for i, n in enumerate(fixed)}
m = np.array([str(n) in ix for n in d.site])
R[d.sample[m], [ix[str(n)] for n in d.site[m]]] = np.round(d.rss[m] * 10).astype(np.int16)
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
out = dict(
    source="POWDER outdoor RSS dataset, Mitchell, Baset, Kasera, Bhaskara, University of Utah, "
           "doi:10.5281/zenodo.10962857, CC BY 4.0; surface model: State of Utah LiDAR",
    fc_hz=462.7e6, zone=12, x0=float(s.x[0]), y0=float(s.y[0]), cell=s.cell, nx=len(s.x), ny=len(s.y), z0=z0,
    z_dm=b64(np.round((s.z - z0) * 10).astype(np.uint16)),
    sites=fixed, site_xy=pos.round(1).tolist(), noise={n: round(noise[n], 2) for n in fixed if n in noise},
    first=str(d.key[0]), last=str(d.key[-1]), tx=b64(d.tx.astype(np.float32)), rss=b64(R),
    random_test=b64(np.isin(d.key, sorted(rnd_te)).astype(np.uint8)),
    grid_test=b64(np.isin(d.key, sorted(grd_te)).astype(np.uint8)),
)
p = Path(__file__).resolve().parents[1] / "py" / "data" / "powder_twin.json"
p.write_text(json.dumps(out, separators=(",", ":")))
print(p, p.stat().st_size, "bytes;", d.n_samples, "samples,", len(fixed), "receivers,", s.z.shape)
