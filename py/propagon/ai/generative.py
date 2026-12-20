"""Generative channel models (Propagon 3.0, module 3).

:class:`ConditionalDiffusion` is a small denoising diffusion model (DDPM, Ho et al. 2020,
arXiv:2006.11239, with the cosine noise schedule of Nichol and Dhariwal 2021,
arXiv:2102.09672) that learns the joint distribution of a vector of channel
statistics given a condition vector. Everything is NumPy: the network is a
multilayer perceptron with an explicit backward pass, trained with Adam, and
stored as JSON, so the same model trains on a laptop and samples in the browser.

Two ready tasks are built on it:

* **Network statistics** (:func:`statistics_model`): the serving-link coupling
  loss, geometry and the five spreads (DS, ASD, ASA, ZSD, ZSA) of a TR 38.901
  calibration drop (Sec. 7.8, the layout of :func:`propagon.calibration.run_calibration`),
  conditioned on the scenario (UMa, UMi, InH) and the carrier. The bundled model
  is trained on carriers that leave out 6, 30 and 70 GHz, the carriers of the 3GPP
  calibration curves, so :func:`validate_statistics` checks it on carriers it has
  not seen, against both the generator and the 3GPP curves.
* **Link statistics** (:func:`link_model`): path loss with shadowing and the five
  spreads of one link, conditioned on scenario, carrier, 2-D distance, UT height
  and LOS / NLOS / O2I state (TR 38.901 Secs. 7.4-7.5).

:meth:`ConditionalDiffusion.fit` trains on any arrays, for example statistics
measured in the field, so the same model can learn from measurements.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np

__all__ = ["ConditionalDiffusion", "StatisticsModel", "LinkModel", "statistics_training_data", "statistics_model",
           "validate_statistics", "link_training_data", "link_model", "ks_distance", "SCENARIOS",
           "STAT_NAMES", "LINK_NAMES"]

DATA = Path(__file__).resolve().parent.parent / "data"
SCENARIOS = ("UMa", "UMi", "InH")
STAT_NAMES = ("coupling_loss", "geometry", "ds", "asd", "asa", "zsd", "zsa")
LINK_NAMES = ("loss_db", "ds", "asd", "asa", "zsd", "zsa")
_LOG = ("ds", "asd", "asa", "zsd", "zsa")        # modelled as log10
TRAIN_FCS_GHZ = (2.0, 3.5, 4.5, 8.0, 12.0, 18.0, 24.0, 40.0, 50.0, 60.0, 80.0, 100.0)


# --------------------------------------------------------------------------- #
# A small MLP with an explicit backward pass
# --------------------------------------------------------------------------- #
def _silu(x):
    s = 1.0 / (1.0 + np.exp(-x))
    return x * s, s


class _MLP:
    def __init__(self, sizes, rng):
        self.W, self.b = [], []
        for i, (a, c) in enumerate(zip(sizes[:-1], sizes[1:])):
            last = i == len(sizes) - 2
            scale = 0.0 if last else math.sqrt(2.0 / a)
            self.W.append((rng.standard_normal((a, c)) * scale).astype(np.float64))
            self.b.append(np.zeros(c))

    def forward(self, x, keep=False):
        cache = []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = x @ W + b
            if i < len(self.W) - 1:
                y, s = _silu(z)
                cache.append((x, z, s))
                x = y
            else:
                cache.append((x, None, None))
                x = z
        if keep:
            self._cache = cache
        return x

    def backward(self, dy):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in range(len(self.W) - 1, -1, -1):
            x, z, s = self._cache[i]
            if z is not None:
                dy = dy * (s * (1 + z * (1 - s)))
            gW[i] = x.T @ dy
            gb[i] = dy.sum(0)
            dy = dy @ self.W[i].T
        return gW, gb


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a, np.float32).tobytes()).decode()


def _unb64(s, shape):
    return np.frombuffer(base64.b64decode(s), np.float32).astype(np.float64).reshape(shape)


# --------------------------------------------------------------------------- #
# Conditional diffusion
# --------------------------------------------------------------------------- #
class ConditionalDiffusion:
    """DDPM for vectors ``x`` (D,) given conditions ``c`` (C,).

    The network predicts the added noise from ``[x_t, c, embedding(t)]`` (sinusoidal
    time embedding of ``n_freq`` frequencies). Inputs and conditions are
    standardised with the training data's mean and standard deviation, which are
    stored with the model. ``T`` diffusion steps, cosine schedule."""

    def __init__(self, x_dim: int, c_dim: int, hidden: int = 128, depth: int = 3, T: int = 100,
                 n_freq: int = 8, seed: int = 0):
        self.x_dim, self.c_dim, self.hidden, self.depth, self.T, self.n_freq = x_dim, c_dim, hidden, depth, T, n_freq
        rng = np.random.default_rng(seed)
        self.net = _MLP([x_dim + c_dim + 2 * n_freq] + [hidden] * depth + [x_dim], rng)
        s = np.arange(T + 1) / T
        f = np.cos((s + 0.008) / 1.008 * np.pi / 2) ** 2
        abar = f / f[0]
        self.beta = np.clip(1 - abar[1:] / abar[:-1], 1e-5, 0.999)
        self.abar = np.cumprod(1 - self.beta)
        self.x_mu = np.zeros(x_dim)
        self.x_sd = np.ones(x_dim)
        self.c_mu = np.zeros(c_dim)
        self.c_sd = np.ones(c_dim)
        self.meta: dict = {}

    def _emb(self, t):
        k = np.arange(self.n_freq)
        a = (t[:, None] / self.T) * (2.0 ** k)[None] * np.pi
        return np.concatenate([np.sin(a), np.cos(a)], 1)

    def _eps(self, xt, c, t, keep=False):
        return self.net.forward(np.concatenate([xt, c, self._emb(t)], 1), keep)

    def fit(self, X, C, steps: int = 6000, batch: int = 512, lr: float = 2e-3, seed: int = 0,
            verbose: bool = False) -> np.ndarray:
        """Train on ``X`` (N, D) and ``C`` (N, C). Returns the loss history (MSE of the
        predicted noise, per step). Adam with a cosine learning-rate decay."""
        rng = np.random.default_rng(seed)
        X = np.asarray(X, float)
        C = np.asarray(C, float).reshape(len(X), -1)
        self.x_mu, self.x_sd = X.mean(0), X.std(0) + 1e-8
        self.c_mu, self.c_sd = C.mean(0), C.std(0) + 1e-8
        Xn, Cn = (X - self.x_mu) / self.x_sd, (C - self.c_mu) / self.c_sd
        params = self.net.W + self.net.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        hist = np.zeros(int(steps))
        for k in range(int(steps)):
            i = rng.integers(0, len(Xn), batch)
            t = rng.integers(0, self.T, batch)
            e = rng.standard_normal((batch, self.x_dim))
            ab = self.abar[t][:, None]
            xt = np.sqrt(ab) * Xn[i] + np.sqrt(1 - ab) * e
            out = self._eps(xt, Cn[i], t, keep=True)
            d = out - e
            hist[k] = float((d ** 2).mean())
            gW, gb = self.net.backward(2 * d / d.size)
            lr_k = lr * 0.5 * (1 + math.cos(math.pi * k / steps))
            for j, (p, g) in enumerate(zip(params, gW + gb)):
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                p -= lr_k * (m[j] / (1 - 0.9 ** (k + 1))) / (np.sqrt(v[j] / (1 - 0.999 ** (k + 1))) + 1e-8)
            if verbose and k % 1000 == 0:
                print(k, hist[max(0, k - 200):k + 1].mean())
        return hist

    def sample(self, C, seed=None) -> np.ndarray:
        """One sample per row of ``C`` (N, C) by ancestral DDPM sampling."""
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        C = np.atleast_2d(np.asarray(C, float))
        Cn = (C - self.c_mu) / self.c_sd
        x = rng.standard_normal((len(C), self.x_dim))
        for t in range(self.T - 1, -1, -1):
            tt = np.full(len(C), t)
            e = self._eps(x, Cn, tt)
            a, ab = 1 - self.beta[t], self.abar[t]
            x = (x - self.beta[t] / math.sqrt(1 - ab) * e) / math.sqrt(a)
            if t > 0:
                sig = math.sqrt(self.beta[t] * (1 - self.abar[t - 1]) / (1 - ab))
                x = x + sig * rng.standard_normal(x.shape)
        return x * self.x_sd + self.x_mu

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        return dict(kind="propagon.ConditionalDiffusion", x_dim=self.x_dim, c_dim=self.c_dim,
                    hidden=self.hidden, depth=self.depth, T=self.T, n_freq=self.n_freq,
                    W=[_b64(w) for w in self.net.W], b=[_b64(b) for b in self.net.b],
                    norm={k: [float(v) for v in getattr(self, k)] for k in ("x_mu", "x_sd", "c_mu", "c_sd")},
                    meta=self.meta)

    @classmethod
    def from_dict(cls, d: dict) -> "ConditionalDiffusion":
        m = cls(d["x_dim"], d["c_dim"], d["hidden"], d["depth"], d["T"], d["n_freq"])
        sizes = [d["x_dim"] + d["c_dim"] + 2 * d["n_freq"]] + [d["hidden"]] * d["depth"] + [d["x_dim"]]
        m.net.W = [_unb64(w, (a, c)) for w, a, c in zip(d["W"], sizes[:-1], sizes[1:])]
        m.net.b = [_unb64(b, (c,)) for b, c in zip(d["b"], sizes[1:])]
        for k, v in d["norm"].items():
            setattr(m, k, np.asarray(v, float))
        m.meta = d.get("meta", {})
        return m

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "ConditionalDiffusion":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def ks_distance(a, b) -> float:
    """Two-sample Kolmogorov-Smirnov distance (largest CDF difference)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    v = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, v, "right") / len(a) - np.searchsorted(b, v, "right") / len(b))))


def _to_model(names, vals):
    return np.stack([np.log10(np.maximum(vals[n], 1e-3)) if n in _LOG else vals[n] for n in names], 1)


def _from_model(names, X):
    return {n: (10 ** X[:, i] if n in _LOG else X[:, i]) for i, n in enumerate(names)}


# --------------------------------------------------------------------------- #
# Task 1: network (calibration) statistics
# --------------------------------------------------------------------------- #
def _stat_cond(scenario, fc_ghz, n):
    c = np.zeros((n, len(SCENARIOS) + 1))
    c[:, SCENARIOS.index(scenario)] = 1.0
    c[:, -1] = np.log10(fc_ghz)
    return c


def statistics_training_data(scenarios=SCENARIOS, fcs_ghz=TRAIN_FCS_GHZ, n_ue: int = 2000, seed: int = 0,
                             release: int = 18):
    """Serving-link statistics of TR 38.901 calibration drops (Sec. 7.8, Table 7.8-1
    layouts, ``release`` tables) for every scenario and carrier. Returns ``X``
    (N, 7) in model units (dB, log10 ns / deg), ``C`` (N, 4) and the carrier per row."""
    from ..calibration import run_calibration
    Xs, Cs, F = [], [], []
    for si, sc in enumerate(scenarios):
        for fi, f in enumerate(fcs_ghz):
            r = run_calibration(sc, f * 1e9, n_ue=n_ue, seed=seed + 1000 * si + fi, release=release)
            Xs.append(_to_model(STAT_NAMES, {n: getattr(r, n) for n in STAT_NAMES}))
            Cs.append(_stat_cond(sc, f, n_ue))
            F.append(np.full(n_ue, f))
    return np.concatenate(Xs), np.concatenate(Cs), np.concatenate(F)


class StatisticsModel:
    """Wraps a :class:`ConditionalDiffusion` trained on calibration statistics."""

    def __init__(self, model: ConditionalDiffusion):
        self.model = model

    def sample(self, scenario: str = "UMa", fc_ghz: float = 6.0, n: int = 2000, seed=None) -> dict:
        """``n`` serving links: coupling loss and geometry (dB), DS (ns), angle
        spreads (deg), as arrays keyed by :data:`STAT_NAMES`."""
        if scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {SCENARIOS}")
        X = self.model.sample(_stat_cond(scenario, float(fc_ghz), int(n)), seed)
        return _from_model(STAT_NAMES, X)


def statistics_model(pretrained: bool = True, **train_kw) -> StatisticsModel:
    """The bundled model (``data/genchan_statistics.json``), or a new one trained
    with ``statistics_training_data(**train_kw)`` when ``pretrained=False``."""
    if pretrained:
        return StatisticsModel(ConditionalDiffusion.load(DATA / "genchan_statistics.json"))
    steps = train_kw.pop("steps", 8000)
    X, C, _ = statistics_training_data(**train_kw)
    m = ConditionalDiffusion(X.shape[1], C.shape[1])
    m.fit(X, C, steps=steps)
    m.meta = dict(task="statistics", names=list(STAT_NAMES), scenarios=list(SCENARIOS))
    return StatisticsModel(m)


def validate_statistics(model: StatisticsModel | None = None, scenario: str = "UMa", fc_ghz: float = 30.0,
                        n: int = 2000, seed: int = 7) -> dict:
    """Compare the model with a fresh generator drop and with the 3GPP calibration
    curves (5th-95th percentiles, ``reference``) at one scenario and carrier.
    Returns per metric the KS distance to the generator, the median percentile
    error (model - 3GPP and generator - 3GPP) and the percentile curves."""
    from ..calibration import PERCENTILES, reference, run_calibration
    model = model or statistics_model()
    gen = model.sample(scenario, fc_ghz, n, seed)
    ref = run_calibration(scenario, fc_ghz * 1e9, n_ue=n, seed=seed + 99, release=18)
    out = {}
    for k in STAT_NAMES:
        g, r = gen[k], getattr(ref, k)
        p3 = reference(scenario, fc_ghz, k)
        pg_, pr = np.percentile(g, PERCENTILES), np.percentile(r, PERCENTILES)
        row = dict(ks=ks_distance(g, r), model=pg_, generator=pr, gpp=p3)
        if p3 is not None:
            row["model_vs_3gpp"] = float(np.median(np.abs(pg_ - p3)))
            row["generator_vs_3gpp"] = float(np.median(np.abs(pr - p3)))
        out[k] = row
    return out


# --------------------------------------------------------------------------- #
# Task 2: link statistics conditioned on position
# --------------------------------------------------------------------------- #
STATES = ("LOS", "NLOS", "O2I")


def _link_cond(scenario, fc_ghz, d2d, h_ut, state):
    n = len(d2d)
    c = np.zeros((n, len(SCENARIOS) + 3 + len(STATES)))
    c[:, SCENARIOS.index(scenario)] = 1.0
    c[:, 3] = np.log10(fc_ghz)
    c[:, 4] = np.log10(d2d)
    c[:, 5] = h_ut
    c[np.arange(n), 6 + np.asarray(state)] = 1.0
    return c


def link_training_data(scenarios=SCENARIOS, fcs_ghz=TRAIN_FCS_GHZ, n: int = 3000, seed: int = 0,
                       release: int = 18):
    """Per-link path loss with shadowing (dB, O2I loss included) and the five
    spreads drawn from the TR 38.901 correlated LSPs (Sec. 7.5 steps 1-4) at
    random distances, UT heights and states. Returns ``X``, ``C``."""
    from ..calibration import LSP_NAMES, o2i_loss, psd_sqrt
    from ..scenarios.tr38901 import get_scenario
    rng = np.random.default_rng(seed)
    Xs, Cs = [], []
    for sc_name in scenarios:
        indoor_sc = sc_name == "InH"
        sc = get_scenario("InH-Office-Open" if indoor_sc else sc_name, release)
        h_bs, dmax = {"UMa": (25.0, 1000.0), "UMi": (10.0, 500.0), "InH": (3.0, 100.0)}[sc_name]
        for f in fcs_ghz:
            d2d = 10 ** rng.uniform(np.log10(10.0), np.log10(dmax), n)
            if indoor_sc:
                h_ut = np.ones(n)
                state = np.where(rng.random(n) < sc.los_probability(d2d, h_ut, h_bs), 0, 1)
            else:
                ind = rng.random(n) < 0.5
                h_ut = np.where(ind, 1.5 + 3 * rng.integers(0, 6, n), 1.5)
                state = np.where(ind, 2, np.where(rng.random(n) < sc.los_probability(d2d, h_ut, h_bs), 0, 1))
            d3d = np.sqrt(d2d ** 2 + (h_bs - h_ut) ** 2)
            pl, sf_sig = sc.pathloss(d2d, d3d, h_bs, h_ut, f, state == 0, u_env=rng.random((2, n)))
            x = np.zeros((n, 5))
            sf = np.zeros(n)
            for k, nm in enumerate(STATES):
                m = state == k
                if not m.any() or (indoor_sc and nm == "O2I"):
                    continue
                for i in np.nonzero(m)[0]:
                    p = sc.params(nm, f, float(d2d[i]), float(h_ut[i]), h_bs)
                    z = psd_sqrt(p.corr) @ rng.standard_normal(len(LSP_NAMES))
                    sf[i] = sf_sig[i] * z[0]
                    for j, ln in enumerate(LSP_NAMES[2:]):
                        v = p.mu[ln] + p.sigma[ln] * z[j + 2]
                        if ln == "DS":
                            x[i, j] = v + 9.0                      # log10 s -> log10 ns
                        else:
                            x[i, j] = min(v, math.log10(104.0 if ln in ("ASD", "ASA") else 52.0))
            loss = pl - sf
            if not indoor_sc:
                o2i = o2i_loss(f, rng.random(n) < 0.5, np.minimum(rng.random(n), rng.random(n)) * 25, rng,
                               release=release)
                loss = loss + np.where(state == 2, o2i, 0.0)
            Xs.append(np.c_[loss, x])
            Cs.append(_link_cond(sc_name, f, d2d, h_ut, state))
    return np.concatenate(Xs), np.concatenate(Cs)


class LinkModel:
    """Wraps a :class:`ConditionalDiffusion` trained on per-link statistics."""

    def __init__(self, model: ConditionalDiffusion):
        self.model = model

    def sample(self, scenario: str, fc_ghz: float, d2d, h_ut=1.5, state="LOS", seed=None) -> dict:
        """One draw per distance in ``d2d`` (m): ``loss_db`` (path loss minus
        shadowing, plus O2I loss), DS (ns) and angle spreads (deg)."""
        d2d = np.atleast_1d(np.asarray(d2d, float))
        h = np.broadcast_to(np.asarray(h_ut, float), d2d.shape)
        st = np.broadcast_to(np.asarray([STATES.index(s) for s in np.atleast_1d(state)]), d2d.shape)
        X = self.model.sample(_link_cond(scenario, float(fc_ghz), d2d, h, st), seed)
        return _from_model(LINK_NAMES, X)


def link_model(pretrained: bool = True, **train_kw) -> LinkModel:
    """The bundled link model (``data/genchan_link.json``) or a newly trained one."""
    if pretrained:
        return LinkModel(ConditionalDiffusion.load(DATA / "genchan_link.json"))
    steps = train_kw.pop("steps", 8000)
    X, C = link_training_data(**train_kw)
    m = ConditionalDiffusion(X.shape[1], C.shape[1])
    m.fit(X, C, steps=steps)
    m.meta = dict(task="link", names=list(LINK_NAMES), scenarios=list(SCENARIOS), states=list(STATES))
    return LinkModel(m)
