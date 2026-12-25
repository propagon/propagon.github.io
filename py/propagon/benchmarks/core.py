"""Benchmark tasks: data files, metrics and scoring.

A task names its inputs, the arrays a method must predict and one *primary* metric that ranks
the leaderboard. The data is a set of frozen ``.npz`` files (edition v2, built by
``tools/build_benchmarks.py``: edition v1 with new beam-spatial and beam-temporal data, because the
transmit beams of v1 pointed the wrong way; the other six tasks keep their v1 files);
:func:`load` downloads a file once and checks its SHA-256 checksum, so everyone scores on the same
bytes. :func:`score` is the only scoring code: it checks the shape of the predictions, computes every metric and gives a 95 % bootstrap interval
of the primary one, resampling whole groups (a city, a street scene, a transmitter position)
where samples of one group are related.

Test labels are public. The benchmark relies on open, repeatable entries, not on hidden data:
do not train on or select with ``test`` and ``shift``; use ``val`` for that.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass, field
from math import erf, pi, sqrt
from pathlib import Path

import numpy as np

EDITION = "v2"
SPLITS = ("train", "val", "test", "shift")
SCORED = ("test", "shift")
PAYLOADS = (64, 128, 256)              # CSI feedback budgets, bits per report
ENV_DIR = "PROPAGON_BENCH_DIR"         # folder of the data files (default ~/.cache/propagon/benchmarks)
ENV_URL = "PROPAGON_BENCH_URL"         # another download location
_NONE = -32768                         # 'no value' in int16 dB arrays


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class Split:
    """One split of one task: ``inputs`` (what a method may use), ``targets`` (what it must
    predict), ``aux`` (extra labels for analysis, not to be used by a method) and ``meta``."""

    task: str
    name: str
    inputs: dict
    targets: dict
    aux: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(next(iter(self.inputs.values())))

    def subset(self, idx) -> Split:
        """The samples ``idx`` (map arrays, which have no sample axis, are kept whole)."""
        n = len(self)

        def cut(d):
            return {k: v if k.startswith("map_") or len(v) != n else v[idx] for k, v in d.items()}
        return Split(self.task, self.name, cut(self.inputs), cut(self.targets), cut(self.aux), self.meta)

    def summary(self) -> str:
        """Names, shapes and types of the arrays, one per line."""
        out = [f"{self.task} / {self.name}: {len(self)} samples"]
        for title, d in (("input", self.inputs), ("target", self.targets), ("aux", self.aux)):
            out += [f"  {title:6s} {k}: {v.shape} {v.dtype}" for k, v in d.items()]
        return "\n".join(out)


def data_dir(edition: str = EDITION) -> Path:
    """Folder of the data files first published in ``edition``: ``$PROPAGON_BENCH_DIR`` (one folder for all)
    or ``~/.cache/propagon/benchmarks/<edition>``."""
    return Path(os.environ.get(ENV_DIR) or Path.home() / ".cache" / "propagon" / "benchmarks" / edition)


def index() -> dict:
    """The bundled index of the data files: size, SHA-256 checksum and sample count of each."""
    return json.loads((Path(__file__).parent / "data" / f"index_{EDITION}.json").read_text(encoding="utf-8"))


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(name: str, split: str) -> Path:
    """Fetch one data file into :func:`data_dir` (kept if it is already there) and check its
    SHA-256 checksum. Returns the path."""
    task(name)
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}")
    idx = index()
    fn = f"{name}_{split}.npz"
    want, edition = idx["files"][fn]["sha256"], idx["files"][fn].get("edition", EDITION)
    path = data_dir(edition) / fn
    if path.exists():
        if _sha(path) == want:
            return path
        raise OSError(f"{path} does not match the published checksum of edition {EDITION}; delete it to download again")
    path.parent.mkdir(parents=True, exist_ok=True)
    url = (os.environ.get(ENV_URL) or f"{idx['base_url']}/{edition}").rstrip("/") + "/" + fn
    part = path.with_suffix(f".{os.getpid()}.part")
    req = urllib.request.Request(url, headers={"User-Agent": "propagon-benchmarks"})
    with urllib.request.urlopen(req, timeout=120) as r:
        part.write_bytes(r.read())
    if _sha(part) != want:
        part.unlink()
        raise OSError(f"{url}: the download does not match the published checksum")
    os.replace(part, path)
    return path


def _unpack(name, a):
    if a.dtype == np.float16 and a.shape[-1] == 2:                      # (real, imag)
        return a[..., 0].astype(np.float32) + 1j * a[..., 1].astype(np.float32)
    if a.dtype == np.int16 and name != "in_site":                       # hundredths of a dB (or m)
        return np.where(a == _NONE, np.nan, a / 100.0).astype(np.float32)
    return a


def load(name: str, split: str = "train") -> Split:
    """One split of a task as arrays: ``inputs``, ``targets``, ``aux`` and ``meta``. Decibel
    values are float32 with NaN for 'no value'; channels are complex64."""
    parts = {"in": {}, "out": {}, "aux": {}}
    with np.load(download(name, split), allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        for k in z.files:
            head, _, tail = k.partition("_")
            if head in parts:
                parts[head][tail] = _unpack(k, z[k])
            elif head == "map":
                parts["in"][k] = z[k]
    return Split(name, split, parts["in"], parts["out"], parts["aux"], meta)


# --------------------------------------------------------------------------- #
# Metrics: each takes (split, predictions) and returns the metrics, one row of
# statistics per sample and the function that turns rows into the primary metric
# (the bootstrap resamples the rows)
# --------------------------------------------------------------------------- #
def _rms(e):
    return float(np.sqrt(np.mean(e ** 2))) if e.size else float("nan")


def _mean(v):
    return float(np.mean(v))


def _root_ratio(v):
    return float(np.sqrt(v[:, 0].sum() / max(v[:, 1].sum(), 1e-30)))


def _sq_rows(e, ok):
    """Sum of squares and count of the valid entries of every sample."""
    e = np.where(ok, e, 0.0).reshape(len(e), -1)
    return np.stack([(e.astype(float) ** 2).sum(1), ok.reshape(len(e), -1).sum(1)], 1)


def _m_radio_map(s, p):
    ex, los = s.targets["excess_db"], s.inputs["los"]
    out = np.isfinite(ex)
    hit = out & (ex < s.meta["cap_db"] - 0.005)
    e = p["excess_db"] - ex
    r = dict(rmse_db=_rms(e[hit]), rmse_los_db=_rms(e[hit & los]), rmse_nlos_db=_rms(e[hit & ~los]),
             median_abs_db=float(np.median(np.abs(e[hit]))), bias_db=_mean(e[hit]))
    if "path" in p:
        q = p["path"] > 0.5
        r["path_balanced_accuracy"] = float(50 * (np.mean(q[hit]) + np.mean(~q[out & ~hit])))
    return r, _sq_rows(e, hit), _root_ratio


def _sgcs(a, b):
    num = np.abs(np.sum(np.conj(a) * b, -1)) ** 2
    return num / np.maximum(np.sum(np.abs(a) ** 2, -1) * np.sum(np.abs(b) ** 2, -1), 1e-30)


def _m_csi_compression(s, p):
    v = np.stack([_sgcs(p[f"w_{b}"], s.inputs["w"]).mean(1) for b in PAYLOADS], 1)
    return dict(sgcs=_mean(v), **{f"sgcs_{b}": _mean(v[:, k]) for k, b in enumerate(PAYLOADS)}), v, _mean


def _db(v):
    return float(10 * np.log10(max(np.mean(v), 1e-12)))                  # a perfect prediction: -120 dB


def _m_csi_prediction(s, p):
    h, g = s.targets["h"], p["h"]
    ax = (2, 3, 4)
    e = np.sum(np.abs(g - h) ** 2, ax) / np.sum(np.abs(h) ** 2, ax)       # (N, horizons)

    def dominant(x):                                                     # best transmit direction per PRB
        return np.linalg.eigh(np.einsum("...rp,...rq->...pq", x.conj(), x))[1][..., -1]
    ms = s.meta["period_s"] * 1e3
    r = dict(nmse_db=_db(e), sgcs_last=_mean(_sgcs(dominant(g[:, -1]), dominant(h[:, -1]))),
             **{f"nmse_{round(ms * (k + 1))}ms_db": _db(e[:, k]) for k in range(e.shape[1])})
    return r, e, _db


def _m_beams(s, p):
    r, q = s.targets["rsrp"], p["scores"]
    best = r.argmax(-1)[..., None]
    order = np.argsort(-q, -1, kind="stable")
    hit = 100.0 * (order[..., :1] == best)
    loss = np.take_along_axis(r, best, -1) - np.take_along_axis(r, order[..., :1], -1)
    out = dict(top1=_mean(hit), top4=float(100 * np.mean((order[..., :4] == best).any(-1))),
               within_1db=float(100 * np.mean(loss <= 1.0)), rsrp_loss_db=_mean(loss))
    if r.ndim == 3:
        out["top1_last"] = _mean(hit[:, -1])
    return out, hit, _mean


def _p90(v):
    return float(np.percentile(v, 90))


def _m_positioning(s, p):
    e = np.linalg.norm(p["position"] - s.targets["position"], axis=-1)
    return dict(error_90_m=_p90(e), error_50_m=float(np.median(e)), mean_m=_mean(e)), e, _p90


def _pct(v):
    return float(100 * (np.exp(np.median(v)) - 1))


def _m_materials(s, p):
    g = s.targets["gain_new"]
    ok = np.isfinite(g)
    x = np.abs(np.log(np.maximum(p["eps"], 1e-3) / s.targets["eps"]))
    r = dict(eps_error_pct=_pct(x), gain_rmse_db=_rms((p["gain_new"] - g)[ok]),
             gain_median_abs_db=float(np.median(np.abs((p["gain_new"] - g)[ok]))))
    return r, x, _pct


def _m_measured_rss(s, p):
    y = s.targets["rss_dbm"]
    up = y >= s.inputs["floor_dbm"] + s.meta["margin_db"]                # links above the receiver's noise floor
    err = p["rss_dbm"] - y
    e = err[up]
    r = dict(rmse_db=_rms(e), median_abs_db=float(np.median(np.abs(e))), bias_db=_mean(e))
    if "std_db" in p:                                                    # Gaussian prediction with an uncertainty
        sd = np.maximum(p["std_db"][up].astype(float), 1e-3)
        z = e / sd
        cdf = 0.5 * (1 + np.vectorize(erf, otypes=[float])(z / sqrt(2)))
        r["crps_db"] = _mean(sd * (z * (2 * cdf - 1) + 2 * np.exp(-z ** 2 / 2) / sqrt(2 * pi) - 1 / sqrt(pi)))
        r["coverage_90"] = float(100 * np.mean(np.abs(z) <= 1.6449))
    return r, _sq_rows(err, up), _root_ratio


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Task:
    """A benchmark task. ``predict`` maps every array a method must return to its shape after
    the sample axis; ``optional`` arrays unlock extra metrics. ``primary`` ranks the
    leaderboard (``higher``: larger is better)."""

    name: str
    title: str
    question: str
    predict: dict
    primary: str
    unit: str
    higher: bool
    shift: str
    metric: object
    optional: dict = field(default_factory=dict)
    group: str | None = None                       # input array that names related samples

    def groups(self, s: Split):
        """The group index of every sample (its own number without a group)."""
        if self.group is None:
            return np.arange(len(s))
        return np.unique(s.inputs[self.group], return_inverse=True)[1].reshape(-1)


_W = {f"w_{b}": (14, 32) for b in PAYLOADS} | {f"payload_{b}": () for b in PAYLOADS}
TASKS = {t.name: t for t in (
    Task("radio-map", "Radio maps of real cities",
         "Given the building map and a base station, predict the excess loss over free space on a 5 m grid.",
         {"excess_db": (81, 81)}, "rmse_db", "dB", False, "cities in Africa and Oceania, none in the training data",
         _m_radio_map, {"path": (81, 81)}, "city"),
    Task("csi-compression", "CSI compression",
         "Report the best transmit direction of 14 subbands and 32 ports in 64, 128 and 256 bits.",
         _W, "sgcs", "SGCS", True, "UMi street canyon instead of UMa", _m_csi_compression),
    Task("csi-prediction", "CSI prediction",
         "From 10 noisy channel snapshots, 5 ms apart, predict the next 4.",
         {"h": (4, 4, 2, 16)}, "nmse_db", "dB", False, "60 km/h instead of 30 km/h", _m_csi_prediction),
    Task("beam-spatial", "Beam prediction in space",
         "Measure 8 of 32 transmit beams and find the best of all 32.",
         {"scores": (32,)}, "top1", "%", True, "UMi street canyon instead of UMa", _m_beams),
    Task("beam-temporal", "Beam prediction in time",
         "Measure 8 of 32 beams five times, 80 ms apart, and find the best beam at the next 4 instants.",
         {"scores": (4, 32)}, "top1", "%", True, "90 km/h instead of 30 km/h", _m_beams),
    Task("positioning", "Indoor positioning",
         "Locate a device in a factory hall from its channel to 18 base stations.",
         {"position": (2,)}, "error_90_m", "m", False, "another hall with sparser, lower clutter", _m_positioning),
    Task("materials", "Material calibration",
         "From 60 noisy path gains in a known street scene, find the permittivity of its three wall classes.",
         {"eps": (3,), "gain_new": (200,)}, "eps_error_pct", "%", False,
         "28 GHz instead of 3.5 GHz", _m_materials),
    Task("measured-rss", "Real measurements",
         "Predict the signal strength measured on a university campus for transmitters in blocks "
         "never measured before.",
         {"rss_dbm": ()}, "rmse_db", "dB", False, "measured in November, training data from April and July",
         _m_measured_rss, {"std_db": ()}, "sample"),
)}


def tasks() -> list[Task]:
    """All tasks, in leaderboard order."""
    return list(TASKS.values())


def task(name: str) -> Task:
    """The task called ``name``."""
    if name not in TASKS:
        raise KeyError(f"unknown benchmark {name!r}; known: {', '.join(TASKS)}")
    return TASKS[name]


def check(name: str, pred: dict, n: int) -> dict:
    """The predictions as arrays, after checking names, shapes, finite values and (for CSI
    compression) the payload; raises ``ValueError`` with what is wrong."""
    t = task(name)
    extra = set(pred) - set(t.predict) - set(t.optional)
    if extra:
        raise ValueError(f"{name}: unknown arrays {sorted(extra)}; expected {sorted(t.predict)}")
    out = {}
    for k, shape in {**t.predict, **t.optional}.items():
        if k not in pred:
            if k in t.optional:
                continue
            raise ValueError(f"{name}: array {k!r} is missing")
        a = np.asarray(pred[k])
        if a.shape != (n, *shape):
            raise ValueError(f"{name}: {k} has shape {a.shape}, expected {(n, *shape)}")
        if not np.isfinite(a).all():
            raise ValueError(f"{name}: {k} holds NaN or infinite values")
        out[k] = a
    if name == "csi-compression":
        for b in PAYLOADS:
            if out[f"payload_{b}"].max() > b:
                raise ValueError(f"{name}: a report uses {int(out[f'payload_{b}'].max())} bits, the budget is {b}")
    return out


def score(name: str, predictions: dict, split: str | Split = "test", n_boot: int = 200) -> dict:
    """Score ``predictions`` (``{array name: array}``, one row per sample) on ``split``.

    Returns every metric of the task plus ``primary`` (its name) and ``ci95``, the 95 %
    bootstrap interval of the primary metric over ``n_boot`` resamples of the groups (0 skips it)."""
    t = task(name)
    s = load(name, split) if isinstance(split, str) else split
    p = check(name, predictions, len(s))
    res, stat, reduce = t.metric(s, p)
    if n_boot:
        g = t.groups(s)
        order = np.argsort(g, kind="stable")
        rows = np.split(order, np.cumsum(np.bincount(g))[:-1])
        rng = np.random.default_rng(0)
        v = [reduce(stat[np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])])
             for _ in range(int(n_boot))]
        res["ci95"] = [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
    return dict(primary=t.primary, n=len(s), **res)


def evaluate_codec(codec, split: str | Split = "test") -> dict:
    """Predictions of a CSI codec with the payload counted from the bits it really sends.

    ``codec(budget)`` returns an object with ``encode(w) -> (N, B) array of 0 and 1`` and
    ``decode(bits) -> (N, 14, 32)``; the decoder sees nothing but the bits. The result goes
    to :func:`score` with task ``"csi-compression"``."""
    s = load("csi-compression", split) if isinstance(split, str) else split
    out = {}
    for b in PAYLOADS:
        c = codec(b)
        bits = np.asarray(c.encode(s.inputs["w"]))
        if bits.ndim != 2 or not np.isin(bits, (0, 1)).all():
            raise ValueError("encode must return an (N, B) array of 0 and 1")
        out[f"w_{b}"] = np.asarray(c.decode(bits.astype(np.uint8)))
        out[f"payload_{b}"] = np.full(len(bits), bits.shape[1])
    return out


def material_scene(footprint, height, material, eps, sigma):
    """The street scene of one ``materials`` sample: buildings with ``footprint`` (B, 4, 2),
    ``height`` (B,) and wall class ``material`` (B,) (-1: no building) on a concrete ground,
    with relative permittivity ``eps`` and conductivity ``sigma`` (S/m) per class."""
    from ..materials import Material
    from ..scene import Scene
    mats = [Material(f"wall-{k}", float(e), 0.0, float(q), 0.0) for k, (e, q) in enumerate(zip(eps, sigma))]
    s = Scene()
    for f, h, m in zip(np.asarray(footprint, float), height, material):
        if m >= 0:
            s.add_building(f, height=float(h), material=mats[int(m)])
    return s
