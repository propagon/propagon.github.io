"""AI-RAN: AI/ML beam management in the network (System 3.0, module 1,
shipped with System 2.1).

The gNB sweeps only a few of its beams (Set B) and a neural network
predicts the best beam of the full codebook (Set A), as studied in 3GPP
TR 38.843 V19.0.0 clause 6.3 (Rel-18/19 AI/ML for the NR air interface):

* BM-Case1, spatial-domain DL Tx beam prediction: the L1-RSRPs of the Set
  B beams (each with its best UE Rx beam) of one measurement in, the Top-1
  beam of Set A out (:func:`bm_case1`);
* BM-Case2, time-domain prediction: the L1-RSRPs of ``instances`` past
  measurements of Set B in, the Top-1 beam of Set A ``horizon``
  measurement periods later out (:func:`bm_case2`).

The channels are the TR 38.843 Table 6.3.1-1 beam datasets of
:func:`propagon.ai.beam_dataset` (dense urban macro at 30 GHz, 200 m, 32 Tx
beams of a 4 x 8 cross-polarized panel, 8 Rx beams on two UE panels,
40 dBm over 80 MHz), with optional L1-RSRP reporting resolution
(``quantize_db``) and measurement error (``error_db``). The model
(:class:`BeamPredictor`) is a small multilayer perceptron in NumPy (the
layers of :mod:`propagon.link.nn`, Adam, softmax cross-entropy over the Set
A beams: option 1a of the report, "Top-1 beam probabilities"). The KPIs are
those of TR 38.843 clause 6.3.1 (:func:`propagon.ai.beam_metrics`): Top-1
and Top-2/1 accuracy against the genie-aided Top-1 Tx beam (option A), the
average L1-RSRP difference of the Top-1 predicted beam, the RS overhead
reduction 1 - N/M, and the same KPIs of the non-AI baseline (option 2: the
best beam inside Set B; BM-Case2: the best beam of the last measurement).
:func:`compare_38843` puts them next to every company's result in the
report's evaluation workbooks for the same Set A / Set B sizes
(:func:`reference_38843`, ``propagon/data/ai_bm_38843.json``).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["BeamPredictor", "bm_case1", "bm_case2", "BeamResult", "reference_38843", "compare_38843",
           "set_b_beams", "beam_features"]

DATA = Path(__file__).resolve().parent.parent / "data" / "ai_bm_38843.json"
_REF = None


def _load():
    global _REF
    if _REF is None:
        with open(DATA, encoding="utf-8") as f:
            _REF = json.load(f)
    return _REF


def set_b_beams(n: int, n_az: int = 8, n_zen: int = 4) -> np.ndarray:
    """A fixed Set B of ``n`` beams of the (zenith x azimuth) grid of Set A,
    spread evenly: 16 = every other azimuth at every zenith, 8 = every
    other azimuth at every other zenith (the default of
    :func:`propagon.ai.beam_dataset`), 4 = every fourth azimuth (offset by
    one) at every other zenith, 2 = two azimuths at the two middle zeniths."""
    if n == n_az * n_zen:
        return np.arange(n)
    pick = {16: (range(0, n_zen), range(0, n_az, 2)), 8: (range(0, n_zen, 2), range(0, n_az, 2)),
            4: (range(0, n_zen, 2), range(1, n_az, 4)), 2: (range(1, n_zen, 2), range(1, n_az, 4))}
    if n not in pick:
        raise ValueError("Set B of 2, 4, 8, 16 or all beams")
    zs, az = pick[n]
    return np.array([z * n_az + a for z in zs for a in az], int)


def beam_features(rsrp_dbm, set_b, quantize_db: float | None = 1.0, error_db: float = 0.0, rng=None,
                  floor_dbm: float = -140.0):
    """L1-RSRPs (dB) of the Set B beams, each with its best Rx beam, from
    ``rsrp_dbm`` (..., tx beams, rx beams), with a Gaussian measurement
    error (dB) and the reporting resolution; clipped at ``floor_dbm``."""
    r = np.asarray(rsrp_dbm, float)[..., set_b, :].max(-1)
    if error_db:
        rng = rng or np.random.default_rng(0)
        r = r + rng.normal(0.0, error_db, r.shape)
    if quantize_db:
        r = np.round(r / quantize_db) * quantize_db
    return np.maximum(r, floor_dbm)


def _norm(x):
    """Per-sample normalization: RSRPs relative to the strongest measured,
    plus the strongest itself (scaled), so the net sees the shape and the level."""
    top = x.max(-1, keepdims=True)
    return np.concatenate([(x - top) / 10.0, (top + 90.0) / 30.0], -1).astype(np.float32)


@dataclass
class BeamPredictor:
    """Multilayer perceptron from Set B L1-RSRPs to Set A beam scores.

    ``n_in``: inputs per sample (Set B size x measurements), ``n_out``: Set
    A size, ``hidden``: widths of the hidden layers (ReLU)."""
    n_in: int
    n_out: int
    hidden: tuple = (256, 256)
    seed: int = 0
    history: list = field(default_factory=list)

    def __post_init__(self):
        from ..link import nn
        rng = np.random.default_rng(self.seed)
        layers, c = [], self.n_in + 1
        for h in self.hidden:
            layers += [nn.Conv2D(c, h, (1, 1), rng=rng), nn.ReLU()]
            c = h
        layers.append(nn.Conv2D(c, self.n_out, (1, 1), rng=rng))
        self.net = nn.Sequential(layers)

    @property
    def n_params(self) -> int:
        return int(self.net.n_params)

    def scores(self, x, batch: int = 4096) -> np.ndarray:
        """Logits (N, n_out) for raw Set B L1-RSRPs ``x`` (N, n_in) in dBm."""
        z = _norm(np.asarray(x, float))
        out = [self.net(z[i:i + batch, None, None, :])[:, 0, 0, :] for i in range(0, len(z), batch)]
        return np.concatenate(out) if out else np.zeros((0, self.n_out), np.float32)

    def fit(self, x, y, epochs: int = 30, batch: int = 256, lr: float = 2e-3, x_val=None, y_val=None):
        """Train on raw L1-RSRPs ``x`` (N, n_in) and Top-1 Set A beams ``y``
        (N,) with softmax cross-entropy and Adam (cosine learning-rate
        decay); keeps the epoch losses and validation Top-1 in ``history``."""
        from ..link import nn
        rng = np.random.default_rng(self.seed + 1)
        z = _norm(np.asarray(x, float))
        y = np.asarray(y, int)
        opt = nn.Adam(self.net.params(), lr=lr)
        n = len(z)
        steps = epochs * max(1, n // batch)
        k = 0
        for ep in range(epochs):
            order = rng.permutation(n)
            tot = 0.0
            for i in range(0, n - batch + 1, batch):
                idx = order[i:i + batch]
                self.net.zero_grad()
                logit = self.net.forward(z[idx, None, None, :], train=True)[:, 0, 0, :]
                m = logit.max(-1, keepdims=True)
                p = np.exp(logit - m)
                p /= p.sum(-1, keepdims=True)
                tot += float(-np.log(p[np.arange(len(idx)), y[idx]] + 1e-12).sum())
                g = p
                g[np.arange(len(idx)), y[idx]] -= 1.0
                self.net.backward((g / len(idx)).astype(np.float32)[:, None, None, :])
                opt.step(lr * 0.5 * (1 + math.cos(math.pi * k / steps)))
                k += 1
            rec = dict(epoch=ep + 1, loss=tot / n)
            if x_val is not None:
                rec["val_top1"] = float(np.mean(self.scores(x_val).argmax(-1) == np.asarray(y_val)) * 100)
            self.history.append(rec)
        return self


@dataclass
class BeamResult:
    """KPIs of one beam prediction evaluation: ``ai`` and ``nonai``
    (dicts of :func:`propagon.ai.beam_metrics`: ``top1``, ``top2/1``,
    ``rsrp_diff_db``), ``rs_overhead_reduction`` (1 - N/M), sizes and
    ``config``."""
    case: str
    set_a: int
    set_b: int
    ai: dict
    nonai: dict
    rs_overhead_reduction: float
    n_train: int
    n_test: int
    n_params: int
    config: dict = field(default_factory=dict)

    def summary(self) -> dict:
        r = lambda d: {k: round(v, 3) for k, v in d.items()}  # noqa: E731
        return dict(case=self.case, set_a=self.set_a, set_b=self.set_b, ai=r(self.ai), nonai=r(self.nonai),
                    rs_overhead_reduction=round(self.rs_overhead_reduction, 4), n_train=self.n_train,
                    n_test=self.n_test, n_params=self.n_params, config=self.config)


def _datasets(n_ue, seeds, mode, processes, **kw):
    from ..ai import beam_dataset
    args = [(int(n_ue), mode, int(s), kw) for s in seeds]
    if processes > 1 and len(args) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(processes, len(args))) as pool:
            parts = pool.map(_ds_job, args)
    else:
        parts = [_ds_job(a) for a in args]
    return np.concatenate(parts)


def _ds_job(a):
    from ..ai import beam_dataset
    n, mode, s, kw = a
    return beam_dataset(n_ue=n, mode=mode, seed=s, **kw).data["rsrp_dbm"]


def _metrics(scores, rsrp_target):
    from ..ai import beam_metrics
    return beam_metrics(scores, rsrp_target, k=2)


def bm_case1(n_train: int = 20000, n_test: int = 5000, set_b: int = 8, quantize_db: float | None = 1.0,
             error_db: float = 0.0, hidden=(256, 256), epochs: int = 30, seed: int = 1, processes: int = 1,
             chunk: int = 2500, data=None) -> tuple:
    """BM-Case1 spatial Tx beam prediction from ``set_b`` of the 32 beams
    (:func:`set_b_beams`): datasets of ``n_train`` and ``n_test`` static UEs
    (80 % indoor, TR 38.843 Table 6.3.1-1) in chunks of ``chunk`` UEs with
    their own seeds (``processes`` in parallel), or ``data`` = (train
    rsrp, test rsrp) arrays. Returns (:class:`BeamResult`,
    :class:`BeamPredictor`)."""
    if data is None:
        k_tr = max(1, int(math.ceil(n_train / chunk)))
        k_te = max(1, int(math.ceil(n_test / chunk)))
        seeds = [seed * 1000 + i for i in range(k_tr + k_te)]
        R = _datasets(min(chunk, n_train), seeds[:k_tr], "spatial", processes)[:n_train, 0]
        Rt = _datasets(min(chunk, n_test), seeds[k_tr:], "spatial", processes)[:n_test, 0]
    else:
        R, Rt = (np.asarray(d) for d in data)
        R, Rt = (r[:, 0] if r.ndim == 4 else r for r in (R, Rt))
    n_a = R.shape[1]
    sb = set_b_beams(set_b, n_az=n_a // 4, n_zen=4)
    rng = np.random.default_rng(seed)
    x = beam_features(R, sb, quantize_db, error_db, rng)
    xt = beam_features(Rt, sb, quantize_db, error_db, rng)
    y = R.max(-1).argmax(-1)
    yt = Rt.max(-1).argmax(-1)
    model = BeamPredictor(len(sb), n_a, tuple(hidden), seed=seed)
    model.fit(x, y, epochs=epochs, x_val=xt[:2000], y_val=yt[:2000])
    ai = _metrics(model.scores(xt), Rt)
    base = np.full((len(xt), n_a), -np.inf)
    base[:, sb] = xt
    non = _metrics(base, Rt)
    res = BeamResult("BM-Case1", n_a, len(sb), ai, non, 1 - len(sb) / n_a, len(x), len(xt), model.n_params,
                     dict(set_b=sb.tolist(), quantize_db=quantize_db, error_db=error_db, hidden=list(hidden),
                          epochs=epochs, seed=seed))
    return res, model


def bm_case2(n_train_ue: int = 4000, n_test_ue: int = 1000, set_b: int = 32, instances: int = 4,
             horizon: int = 1, period: float = 0.08, speed_kmh: float = 30.0, quantize_db: float | None = 1.0,
             error_db: float = 0.0, hidden=(256, 256), epochs: int = 30, seed: int = 1, processes: int = 1,
             chunk: int = 500, data=None) -> tuple:
    """BM-Case2 time-domain Tx beam prediction: outdoor UEs on TR 38.843
    trajectories at ``speed_kmh``, one measurement of Set B every
    ``period`` s; ``instances`` past measurements in, the Top-1 Set A beam
    ``horizon`` periods after the last one out (every window of every
    trajectory is a sample). Returns (:class:`BeamResult`,
    :class:`BeamPredictor`)."""
    T = instances + horizon + 3
    if data is None:
        k_tr = max(1, int(math.ceil(n_train_ue / chunk)))
        k_te = max(1, int(math.ceil(n_test_ue / chunk)))
        seeds = [seed * 1000 + 500 + i for i in range(k_tr + k_te)]
        kw = dict(n_snapshots=T, period=period, speed_kmh=speed_kmh)
        R = _datasets(min(chunk, n_train_ue), seeds[:k_tr], "temporal", processes, **kw)[:n_train_ue]
        Rt = _datasets(min(chunk, n_test_ue), seeds[k_tr:], "temporal", processes, **kw)[:n_test_ue]
    else:
        R, Rt = (np.asarray(d) for d in data)
    n_a = R.shape[2]
    sb = set_b_beams(set_b, n_az=n_a // 4, n_zen=4)
    rng = np.random.default_rng(seed)

    def windows(Rr):
        F = beam_features(Rr, sb, quantize_db, error_db, rng)            # (U, T, |B|)
        xs, ts, last = [], [], []
        for s in range(Rr.shape[1] - instances - horizon + 1):
            xs.append(F[:, s:s + instances].reshape(len(Rr), -1))
            ts.append(Rr[:, s + instances - 1 + horizon])
            last.append(F[:, s + instances - 1])
        return np.concatenate(xs), np.concatenate(ts), np.concatenate(last)

    x, Rtr, _ = windows(R)
    xt, Rte, lt = windows(Rt)
    y = Rtr.max(-1).argmax(-1)
    yt = Rte.max(-1).argmax(-1)
    model = BeamPredictor(x.shape[1], n_a, tuple(hidden), seed=seed)
    model.fit(x, y, epochs=epochs, x_val=xt[:2000], y_val=yt[:2000])
    ai = _metrics(model.scores(xt), Rte)
    base = np.full((len(xt), n_a), -np.inf)
    base[:, sb] = lt
    non = _metrics(base, Rte)
    res = BeamResult("BM-Case2", n_a, len(sb), ai, non, 1 - len(sb) / n_a, len(x), len(xt), model.n_params,
                     dict(set_b=sb.tolist(), instances=instances, horizon=horizon, period_ms=period * 1e3,
                          prediction_ms=horizon * period * 1e3, speed_kmh=speed_kmh, quantize_db=quantize_db,
                          error_db=error_db, hidden=list(hidden), epochs=epochs, seed=seed))
    return res, model


def reference_38843(case: str = "BM-Case1", set_a: int = 32, set_b: int | None = 8) -> dict:
    """Spread of the companies' Top-1, Top-2/1 and L1-RSRP difference of the
    TR 38.843 workbooks for one case and Set A / Set B size: dict of
    {kpi: dict(min, median, max, n)} and the rows."""
    rows = [r for r in _load()["results"][case] if r["set_a"] == set_a and (set_b is None or r["set_b"] == set_b)]
    out = {}
    for k in ("top1", "top2", "rsrp_diff_db", "top1_nonai"):
        v = np.array([r[k] for r in rows if r.get(k) is not None], float)
        if k == "rsrp_diff_db":
            v = v[v >= 0]
        out[k] = (dict(min=float(v.min()), median=float(np.median(v)), max=float(v.max()), n=int(v.size))
                  if v.size else dict(min=None, median=None, max=None, n=0))
    out["rows"] = rows
    out["companies"] = sorted({r["company"].split("(")[0].split("\n")[0].strip() for r in rows})
    return out


def compare_38843(res: BeamResult) -> list:
    """Propagon's KPIs next to the companies' spread for the same case and
    Set A / Set B sizes: one row per KPI with ``value``, ``min``, ``median``,
    ``max``, ``n`` and ``within``."""
    ref = reference_38843(res.case, res.set_a, res.set_b)
    rows = []
    for name, k, v in (("Top-1 (%)", "top1", res.ai["top1"]), ("Top-2/1 (%)", "top2", res.ai["top2/1"]),
                       ("L1-RSRP diff (dB)", "rsrp_diff_db", res.ai["rsrp_diff_db"]),
                       ("non-AI Top-1 (%)", "top1_nonai", res.nonai["top1"])):
        r = ref[k]
        ok = r["n"] > 0 and r["min"] - 1e-9 <= v <= r["max"] + 1e-9
        rows.append(dict(kpi=name, value=float(v), min=r["min"], median=r["median"], max=r["max"], n=r["n"],
                         within=bool(ok)))
    return rows
