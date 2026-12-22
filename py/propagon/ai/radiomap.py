"""Neural radio maps (Propagon v2.20, AI part 2).

:class:`NeuralRadioMap` predicts the path gain on a ground grid around a
transmitter from the building map in a fraction of the ray tracer's time. The
network is fully convolutional, so one model works on any map size at the cell
size it was trained with (4 m by default). It is a stack of dilated 3 x 3
convolutions (dilations up to 32 cells, a receptive field of about 500 m at 4 m
cells) with residual blocks, built from :mod:`propagon.link.nn`, so inference
needs NumPy only and runs in the browser.

The network does not learn free-space loss. Its inputs are physics features per
cell:

* building height and inside mask,
* map line of sight to the transmitter (a ray cast in the scene),
* log10 3-D distance to the transmitter and the transmitter height,
* a blob at the transmitter position,
* how much building the direct path crosses (length) and its largest
  knife-edge parameter (ITU-R P.526),

and it predicts the *excess loss over free space*: gain = -(FSPL + excess). The
training target comes from :class:`~propagon.raytrace.RayTracer` (reflections up
to ``max_depth``, single diffraction) on generated cities (:func:`random_city`);
cells the tracer reaches with no path are labelled at the cap ``EXCESS_CAP_DB``.

The bundled model (``data/neural_radiomap.json``) is trained at 3.5 GHz with the
receiver 1.5 m above ground. :func:`evaluate` compares it with the ray tracer on
cities it has not seen.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from ..scene import Scene

__all__ = ["random_city", "map_grid", "map_features", "traced_excess", "NeuralRadioMap", "radio_map_training_data",
           "build_network", "train_network", "neural_radio_map", "evaluate", "fspl_db", "EXCESS_CAP_DB",
           "FEATURES"]

DATA = Path(__file__).resolve().parent.parent / "data"
EXCESS_CAP_DB = 80.0
FEATURES = ("height", "inside", "los", "log_distance", "tx_height", "tx_blob", "blocked_length", "knife_edge")


def fspl_db(d, fc):
    """Free-space path loss (dB) at 3-D distance ``d`` (m)."""
    return 20 * np.log10(np.maximum(d, 1.0)) + 20 * np.log10(fc) + 20 * np.log10(4 * np.pi / SPEED_OF_LIGHT)


def random_city(size: float = 256.0, seed: int | None = 0, density=(0.15, 0.45), width=(10.0, 50.0),
                height=(6.0, 45.0), rotated: float = 0.3, gap: float = 4.0, material="concrete") -> Scene:
    """A city of rectangular buildings placed at random in a ``size`` x ``size`` m
    square centred on the origin: ground coverage drawn from ``density``, sides
    from ``width``, heights from ``height``, a share ``rotated`` of buildings at a
    random angle, at least ``gap`` m between bounding boxes."""
    rng = np.random.default_rng(seed)
    s = Scene()
    boxes = []
    target = rng.uniform(*density) * size * size
    area, tries = 0.0, 0
    while area < target and tries < 3000:
        tries += 1
        w, h = rng.uniform(*width, 2)
        cx, cy = rng.uniform(-size / 2 + w / 2, size / 2 - w / 2), rng.uniform(-size / 2 + h / 2, size / 2 - h / 2)
        a = rng.uniform(0, np.pi / 2) if rng.random() < rotated else 0.0
        c, sn = math.cos(a), math.sin(a)
        pts = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 @ np.array([[c, sn], [-sn, c]]) + [cx, cy]
        lo, hi = pts.min(0) - gap, pts.max(0) + gap
        if any(not (hi[0] < b0[0] or lo[0] > b1[0] or hi[1] < b0[1] or lo[1] > b1[1]) for b0, b1 in boxes):
            continue
        boxes.append((pts.min(0), pts.max(0)))
        area += w * h
        s.add_building(pts, height=float(rng.uniform(*height)), material=material, name=f"b{len(boxes)}")
    return s


def map_grid(size: float = 256.0, cell: float = 4.0, center=(0.0, 0.0)):
    """Cell centres (x, y) of a square grid, ``size`` m wide."""
    n = int(round(size / cell))
    g = (np.arange(n) - (n - 1) / 2) * cell
    return g + center[0], g + center[1]


def _inside2d(scene, pts):
    from ..scene import points_in_polygon
    pts = np.atleast_2d(np.asarray(pts, float))[:, :2]
    idx = np.full(len(pts), -1)
    for i, b in enumerate(scene.buildings):
        fp = b.footprint
        box = np.all((pts >= fp.min(0)) & (pts <= fp.max(0)), axis=1) & (idx < 0)
        if box.any():
            sel = np.nonzero(box)[0]
            idx[sel[points_in_polygon(pts[sel], fp)]] = i
    return idx


def _heights(scene, pts):
    idx = _inside2d(scene, pts)
    h = np.zeros(len(pts))
    for i in np.unique(idx[idx >= 0]):
        b = scene.buildings[i]
        h[idx == i] = b.base + b.height
    return h, idx >= 0


def _obstruction(hgrid, x, y, tx, pts, fc, n_samples: int = 48):
    """Length of the direct path inside buildings (m) and the largest knife-edge
    parameter nu (ITU-R P.526) along it, from the height raster ``hgrid``."""
    cell = float(x[1] - x[0])
    t = (np.arange(n_samples) + 0.5) / n_samples
    sx = tx[0] + (pts[:, 0:1] - tx[0]) * t[None]
    sy = tx[1] + (pts[:, 1:2] - tx[1]) * t[None]
    sz = tx[2] + (pts[:, 2:3] - tx[2]) * t[None]
    ix = np.clip(np.round((sx - x[0]) / cell).astype(int), 0, len(x) - 1)
    iy = np.clip(np.round((sy - y[0]) / cell).astype(int), 0, len(y) - 1)
    inside = (sx >= x[0] - cell / 2) & (sx <= x[-1] + cell / 2) & (sy >= y[0] - cell / 2) & (sy <= y[-1] + cell / 2)
    hb = np.where(inside, hgrid[iy, ix], 0.0)
    d = np.linalg.norm(pts - tx, axis=1)[:, None]
    blocked = (hb > sz).sum(1) * d[:, 0] / n_samples
    lam = SPEED_OF_LIGHT / fc
    d1, d2 = d * t[None], d * (1 - t[None])
    nu = (hb - sz) * np.sqrt(2 * d / (lam * np.maximum(d1 * d2, 1e-6)))
    return blocked, np.clip(nu.max(1), -2.0, 20.0)


def map_features(scene: Scene, tx, x, y, h_rx: float = 1.5, fc: float = 3.5e9) -> np.ndarray:
    """The network input (len(y), len(x), 8) for a transmitter at ``tx`` (3,);
    channels as in :data:`FEATURES`."""
    tx = np.asarray(tx, float)
    X, Y = np.meshgrid(x, y)
    pts = np.c_[X.ravel(), Y.ravel(), np.full(X.size, h_rx)]
    h, ins = _heights(scene, pts[:, :2])
    los = np.zeros(len(pts))
    out = ~ins
    if out.any():
        los[out] = scene.is_los(np.broadcast_to(tx, (int(out.sum()), 3)), pts[out]).astype(float)
    d3 = np.linalg.norm(pts - tx, axis=1)
    d2 = np.hypot(pts[:, 0] - tx[0], pts[:, 1] - tx[1])
    blk, nu = _obstruction(h.reshape(len(y), len(x)), np.asarray(x, float), np.asarray(y, float), tx, pts, fc)
    f = np.stack([h / 50.0, ins.astype(float), los, np.log10(np.maximum(d3, 1.0)) / 3.0,
                  np.full(len(pts), tx[2] / 50.0), np.exp(-0.5 * (d2 / 8.0) ** 2),
                  blk / 100.0, nu / 5.0], 1)
    return f.reshape(len(y), len(x), len(FEATURES)).astype(np.float32)


def traced_excess(scene: Scene, tx, x, y, fc: float = 3.5e9, h_rx: float = 1.5, tracer=None, **rt_kw):
    """Ray-traced excess loss over free space (len(y), len(x)) in dB, NaN inside
    buildings, ``EXCESS_CAP_DB`` where no path arrives; also the gain in dB."""
    from ..raytrace import RayTracer
    rt = tracer or RayTracer(scene, **({"max_depth": 2, "diffraction": True} | rt_kw))
    X, Y = np.meshgrid(x, y)
    pts = np.c_[X.ravel(), Y.ravel(), np.full(X.size, h_rx)]
    g = rt.trace(np.asarray(tx, float), pts, fc).gain_db()
    _, ins = _heights(scene, pts[:, :2])
    fs = fspl_db(np.linalg.norm(pts - np.asarray(tx, float), axis=1), fc)
    ex = np.where(np.isfinite(g), -g - fs, EXCESS_CAP_DB)
    ex = np.clip(ex, -10.0, EXCESS_CAP_DB)
    ex[ins] = np.nan
    g = np.where(ins, np.nan, g)
    return ex.reshape(X.shape), g.reshape(X.shape)


def random_tx(scene: Scene, rng, size: float = 256.0, inner: float = 0.6):
    """A transmitter on a rooftop (half the draws, 3 m above the roof) or at
    street level 6-12 m high, in the inner ``inner`` share of the map."""
    lim = size * inner / 2
    if scene.buildings and rng.random() < 0.5:
        cand = [b for b in scene.buildings if np.all(np.abs(b.footprint.mean(0)) < lim)]
        if cand:
            b = cand[rng.integers(len(cand))]
            c = b.footprint.mean(0)
            return np.array([c[0], c[1], b.base + b.height + 3.0])
    for _ in range(200):
        p = rng.uniform(-lim, lim, 2)
        if _inside2d(scene, p[None])[0] < 0:
            return np.array([p[0], p[1], rng.uniform(6.0, 12.0)])
    return np.array([0.0, 0.0, 60.0])


def _one_sample(args):
    seed, size, cell, fc = args
    import warnings
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    sc = random_city(size, seed=seed)
    tx = random_tx(sc, rng, size)
    x, y = map_grid(size, cell)
    feat = map_features(sc, tx, x, y, fc=fc)
    ex, _ = traced_excess(sc, tx, x, y, fc)
    return feat, ex.astype(np.float32), tx


def radio_map_training_data(n_maps: int = 400, seed: int = 0, size: float = 256.0, cell: float = 4.0,
                            fc: float = 3.5e9, workers: int = 1):
    """``n_maps`` generated cities with a random transmitter each: features
    (n, H, W, len(FEATURES)), ray-traced excess loss (n, H, W) and transmitter positions."""
    args = [(seed + i, size, cell, fc) for i in range(int(n_maps))]
    if workers > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(workers) as pool:
            res = pool.map(_one_sample, args)
    else:
        res = [_one_sample(a) for a in args]
    return (np.stack([r[0] for r in res]), np.stack([r[1] for r in res]), np.stack([r[2] for r in res]))


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #
def build_network(channels: int = 32, dilations=(1, 2, 4, 8, 16, 32, 1), seed: int = 0):
    """The :mod:`propagon.link.nn` network: a 3 x 3 input convolution, residual
    blocks of two 3 x 3 convolutions with the given dilations, and a 1 x 1 output
    with two channels: the excess loss (in units of 20 dB) where a path arrives,
    and the logit of the probability that one does."""
    from ..link import nn
    rng = np.random.default_rng(seed)
    layers = [nn.Conv2D(len(FEATURES), channels, (3, 3), rng=rng), nn.ReLU()]
    for d in dilations:
        layers.append(nn.Residual(nn.Sequential([
            nn.Conv2D(channels, channels, (3, 3), (d, d), rng=rng), nn.ReLU(),
            nn.Conv2D(channels, channels, (3, 3), (d, d), zero=True, rng=rng)])))
        layers.append(nn.ReLU())
    layers.append(nn.Conv2D(channels, 2, (1, 1), rng=rng))      # excess / 20 dB, logit of 'a path arrives'
    return nn.Sequential(layers)


def _torch_twin(net):
    """A PyTorch module with the same layers, sharing nothing; weights copied both ways."""
    import torch
    from ..link import nn

    def conv(c):
        k, d = c.kernel, c.dilation
        m = torch.nn.Conv2d(c.c_in, c.c_out, k, dilation=d, padding=(d[0] * (k[0] - 1) // 2, d[1] * (k[1] - 1) // 2))
        w = c.w.value.reshape(k[0], k[1], c.c_in, c.c_out).transpose(3, 2, 0, 1)
        m.weight.data = torch.tensor(np.ascontiguousarray(w), dtype=torch.float32)
        m.bias.data = torch.tensor(c.b.value, dtype=torch.float32)
        return m

    class Res(torch.nn.Module):
        def __init__(self, body):
            super().__init__()
            self.body = body

        def forward(self, x):
            return x + self.body(x)

    def tw(layer):
        if isinstance(layer, nn.Conv2D):
            return conv(layer)
        if isinstance(layer, nn.ReLU):
            return torch.nn.ReLU()
        if isinstance(layer, nn.Residual):
            return Res(tw(layer.block))
        if isinstance(layer, nn.Sequential):
            return torch.nn.Sequential(*[tw(la) for la in layer.layers])
        raise TypeError(type(layer))
    return tw(net)


def _copy_back(tmod, net):
    from ..link import nn
    convs_np = [la for la in _walk(net) if isinstance(la, nn.Conv2D)]
    import torch
    convs_t = [m for m in tmod.modules() if isinstance(m, torch.nn.Conv2d)]
    for c, m in zip(convs_np, convs_t):
        k = c.kernel
        w = m.weight.detach().numpy().transpose(2, 3, 1, 0).reshape(k[0] * k[1] * c.c_in, c.c_out)
        c.w.value = np.ascontiguousarray(w, np.float32)
        c.b.value = m.bias.detach().numpy().astype(np.float32)


def _walk(layer):
    from ..link import nn
    yield layer
    if isinstance(layer, nn.Sequential):
        for la in layer.layers:
            yield from _walk(la)
    elif isinstance(layer, nn.Residual):
        yield from _walk(layer.block)


def train_network(features, excess, net=None, epochs: int = 60, batch: int = 8, lr: float = 2e-3, seed: int = 0,
                  val=None, log=None, bce_weight: float = 0.5):
    """Train ``net`` (default :func:`build_network`) on ``features`` (n, H, W, 6)
    and ``excess`` (n, H, W): mean-squared error of the excess loss on cells a
    path reaches plus ``bce_weight`` times the cross-entropy of the path / no-path
    output (cells inside buildings are skipped). Uses PyTorch (CPU or GPU) when installed, then copies
    the weights back into the NumPy network. Augments with the 8 rotations and
    flips of the square. Returns the network and the loss history."""
    import torch
    net = net or build_network()
    tm = _torch_twin(net)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tm.to(dev)
    Xt = torch.tensor(np.transpose(features, (0, 3, 1, 2)), dtype=torch.float32)
    path = np.isfinite(excess) & (excess < EXCESS_CAP_DB)
    Yt = torch.tensor(np.where(path, excess, 0.0) / 20.0, dtype=torch.float32)[:, None]
    Pt = torch.tensor(path, dtype=torch.float32)[:, None]
    Mt = torch.tensor(np.isfinite(excess), dtype=torch.float32)[:, None]
    Yt = torch.cat([Yt, Pt, Mt], 1)
    opt = torch.optim.Adam(tm.parameters(), lr=lr)
    n = len(Xt)
    steps = epochs * max(1, n // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    g = torch.Generator().manual_seed(seed)
    hist = []
    k = 0
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for s in range(0, n - batch + 1, batch):
            i = perm[s:s + batch]
            x, y = Xt[i], Yt[i]
            r = int(torch.randint(0, 4, (1,), generator=g))
            fl = bool(torch.randint(0, 2, (1,), generator=g))
            x, y = (torch.rot90(t, r, (2, 3)) for t in (x, y))
            if fl:
                x, y = (torch.flip(t, (3,)) for t in (x, y))
            x, y = x.to(dev), y.to(dev)
            out = tm(x)
            tgt, pth, m = y[:, :1], y[:, 1:2], y[:, 2:3]
            mse = ((out[:, :1] - tgt) ** 2 * pth).sum() / pth.sum().clamp_min(1)
            bce = (torch.nn.functional.binary_cross_entropy_with_logits(out[:, 1:2], pth, reduction="none") * m).sum() \
                / m.sum().clamp_min(1)
            loss = mse + bce_weight * bce
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            k += 1
            tot += float(loss.detach())
        hist.append(tot / max(1, n // batch))
        if log:
            msg = f"epoch {ep + 1}/{epochs} loss {hist[-1]:.4f}"
            if val is not None and (ep % 10 == 9 or ep == epochs - 1):
                _copy_back(tm.cpu(), net)
                tm.to(dev)
                msg += f"  val RMSE {_rmse(net, *val):.2f} dB"
            log(msg)
    _copy_back(tm.cpu(), net)
    return net, np.array(hist)


def _predict_net(net, feats):
    """Excess loss (dB) and probability that a path arrives."""
    o = net.forward(np.asarray(feats, np.float32))
    return o[..., 0] * 20.0, 1.0 / (1.0 + np.exp(-o[..., 1]))


def _rmse(net, feats, excess):
    p, _ = _predict_net(net, feats)
    m = np.isfinite(excess) & (excess < EXCESS_CAP_DB)
    return float(np.sqrt(np.mean((p[m] - excess[m]) ** 2)))


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class NeuralRadioMap:
    """A trained network plus its settings (cell size, carrier, receiver height)."""

    def __init__(self, net, cell: float = 4.0, fc: float = 3.5e9, h_rx: float = 1.5, info=None):
        self.net, self.cell, self.fc, self.h_rx = net, float(cell), float(fc), float(h_rx)
        self.info = info or {}

    def predict(self, scene: Scene, tx, size: float | None = None, center=None, x=None, y=None) -> dict:
        """Path gain (dB) on a grid around ``tx``: ``size`` m square (default 256 m)
        centred on ``center`` (default the transmitter), or explicit ``x``, ``y`` with
        the model's cell size. Returns gain_db and excess_db (NaN inside
        buildings), x, y and the run time."""
        tx = np.asarray(tx, float)
        if x is None:
            c = tx[:2] if center is None else np.asarray(center, float)
            x, y = map_grid(size or 256.0, self.cell, c)
        t0 = time.time()
        f = map_features(scene, tx, x, y, self.h_rx, self.fc)
        t1 = time.time()
        ex, pp = (a[0] for a in _predict_net(self.net, f[None]))
        X, Y = np.meshgrid(x, y)
        d = np.sqrt((X - tx[0]) ** 2 + (Y - tx[1]) ** 2 + (self.h_rx - tx[2]) ** 2)
        ins = f[..., 1] > 0.5
        ex = np.where(ins, np.nan, np.clip(ex, -10.0, EXCESS_CAP_DB))
        pp = np.where(ins, np.nan, pp)
        gain = -(fspl_db(d, self.fc) + ex)
        return dict(gain_db=gain, excess_db=ex, p_path=pp, no_path=pp < 0.5, x=np.asarray(x), y=np.asarray(y),
                    features=f, t_features=t1 - t0, t_network=time.time() - t1)

    def to_dict(self) -> dict:
        return dict(kind="propagon.NeuralRadioMap", cell=self.cell, fc=self.fc, h_rx=self.h_rx, info=self.info,
                    network=self.net.to_dict("float16"))

    @classmethod
    def from_dict(cls, d: dict) -> "NeuralRadioMap":
        from ..link import nn
        return cls(nn.Sequential.from_dict(d["network"]), d["cell"], d["fc"], d["h_rx"], d.get("info", {}))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "NeuralRadioMap":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def neural_radio_map(path=None) -> NeuralRadioMap:
    """The bundled model (``data/neural_radiomap.json``) or one saved at ``path``."""
    return NeuralRadioMap.load(path or DATA / "neural_radiomap.json")


def evaluate(model: NeuralRadioMap | None = None, n_maps: int = 10, seed: int = 100_000, size: float = 256.0,
             scenes=None) -> dict:
    """Compare the model with the ray tracer on ``n_maps`` generated cities it
    was not trained on (seeds from ``seed``), or on ``scenes`` (a list of
    (Scene, tx) pairs). Returns RMSE, median absolute error and mean error of
    the gain in dB on cells the tracer reaches (LOS and NLOS separately), how
    often the model's no-path flag agrees with the tracer (``nopath_recall``:
    no-path cells flagged; ``path_recall``: reached cells not flagged), and the
    run times per map."""
    model = model or neural_radio_map()
    if scenes is None:
        scenes = []
        for i in range(n_maps):
            rng = np.random.default_rng(seed + i)
            sc = random_city(size, seed=seed + i)
            scenes.append((sc, random_tx(sc, rng, size)))
    err_los, err_nlos, flag_np, flag_p, t_nn, t_rt = [], [], [], [], 0.0, 0.0
    for sc, tx in scenes:
        p = model.predict(sc, tx, size)
        t_nn += p["t_features"] + p["t_network"]
        t0 = time.time()
        ex, g = traced_excess(sc, tx, p["x"], p["y"], model.fc, model.h_rx)
        t_rt += time.time() - t0
        ok = np.isfinite(g)
        los = p["features"][..., 2] > 0.5
        e = p["gain_db"] - g
        err_los.append(e[ok & los])
        err_nlos.append(e[ok & ~los])
        outdoor = np.isfinite(p["gain_db"])
        flag_np.append(p["no_path"][~ok & outdoor])
        flag_p.append(~p["no_path"][ok & outdoor])
    el, en = np.concatenate(err_los), np.concatenate(err_nlos)
    ea = np.concatenate([el, en])
    fnp, fp = np.concatenate(flag_np), np.concatenate(flag_p)
    nan = float("nan")
    return dict(rmse_db=float(np.sqrt(np.mean(ea ** 2))), mean_db=float(ea.mean()),
                median_abs_db=float(np.median(np.abs(ea))),
                rmse_los_db=float(np.sqrt(np.mean(el ** 2))) if len(el) else nan,
                rmse_nlos_db=float(np.sqrt(np.mean(en ** 2))) if len(en) else nan,
                median_abs_nlos_db=float(np.median(np.abs(en))) if len(en) else nan,
                nopath_recall=float(fnp.mean()) if len(fnp) else nan,
                path_recall=float(fp.mean()) if len(fp) else nan,
                n_cells=int(len(ea)), t_model_s=t_nn / len(scenes), t_tracer_s=t_rt / len(scenes))
