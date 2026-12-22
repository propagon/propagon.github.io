"""Reference methods for every benchmark task, from simple rules to small trained networks.

:func:`run_baseline` fits a method on the ``train`` split (where it needs one) and returns its
predictions for ``test`` or ``shift``, ready for :func:`propagon.benchmarks.score`. Everything
runs in NumPy except ``radio-map / network-real``, which trains with PyTorch.

>>> from propagon import benchmarks as bench
>>> bench.baselines("positioning")
>>> pred = bench.run_baseline("positioning", "fingerprint-knn", "test")
"""
from __future__ import annotations

import functools
import math

import numpy as np

from .core import PAYLOADS, Split, load, material_scene, task

_REG: dict = {}


def _register(tsk, name, title, trained=False):
    def deco(fn):
        _REG.setdefault(tsk, {})[name] = dict(title=title, trained=trained, fn=fn)
        return fn
    return deco


def baselines(name: str) -> dict:
    """The reference methods of a task: ``{method: {"title", "trained"}}``."""
    task(name)
    return {k: {"title": v["title"], "trained": v["trained"]} for k, v in _REG[name].items()}


def run_baseline(name: str, method: str, split: str | Split = "test", train: Split | None = None) -> dict:
    """Predictions of one reference method on ``split``. ``train`` replaces the training split."""
    if method not in _REG[task(name).name]:
        raise KeyError(f"{name} has no baseline {method!r}; known: {', '.join(_REG[name])}")
    s = load(name, split) if isinstance(split, str) else split
    b = _REG[name][method]
    if not b["trained"]:
        return b["fn"](s)
    return b["fn"](s, train if train is not None else load(name, "train"))


# --------------------------------------------------------------------------- #
# A small dense network in NumPy (propagon.link.nn, 1 x 1 convolutions)
# --------------------------------------------------------------------------- #
def _dense(sizes, seed):
    from ..link import nn
    rng = np.random.default_rng(seed)
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Conv2D(a, b, (1, 1), rng=rng), nn.ReLU()]
    return nn.Sequential(layers[:-1])


def _fit_dense(x, y, loss, sizes, epochs=30, batch=128, lr=2e-3, seed=0, augment=None):
    """Train on ``x`` (N, F), ``y``; ``loss(out, y)`` returns the gradient of the mean loss."""
    from ..link import nn
    net = _dense(sizes, seed)
    opt = nn.Adam(net.params(), lr=lr, clip=1.0)
    rng = np.random.default_rng(seed)
    steps, k = epochs * (len(x) // batch), 0
    for _ in range(epochs):
        perm = rng.permutation(len(x))
        for a in range(0, len(x) - batch + 1, batch):
            i = perm[a:a + batch]
            xb = x[i] if augment is None else augment(x[i], rng)
            out = net.forward(xb[:, None, None].astype(np.float32), True)[:, 0, 0]
            for q in opt.params:
                q.grad[...] = 0
            net.backward(loss(out, y[i])[:, None, None].astype(np.float32))
            opt.step(lr * 0.5 * (1 + math.cos(math.pi * k / steps)))
            k += 1
    return lambda z: net.forward(np.asarray(z, np.float32)[:, None, None])[:, 0, 0]


def _softmax(a):
    a = np.exp(a - a.max(-1, keepdims=True))
    return a / a.sum(-1, keepdims=True)


# --------------------------------------------------------------------------- #
# Radio maps
# --------------------------------------------------------------------------- #
def _geometry(s):
    n = s.targets["excess_db"].shape[-1] if s.targets else 81
    g = s.meta["x0"] + s.meta["cell"] * np.arange(n)
    X, Y = np.meshgrid(g, g)
    tx = s.inputs["tx"].astype(float)[:, :, None, None]
    z = s.inputs["ground"] + s.meta["h_rx"]
    d2 = np.hypot(X - tx[:, 0], Y - tx[:, 1])
    return g, X, Y, d2, np.sqrt(d2 ** 2 + (z - tx[:, 2]) ** 2)


def _outdoor(s):
    e = s.targets["excess_db"]
    return np.isfinite(e) & (e < s.meta["cap_db"] - 0.005)


@_register("radio-map", "los-nlos-mean", "Two constants (line of sight or not)", True)
def _rm_const(s, tr):
    hit, los = _outdoor(tr), tr.inputs["los"]
    e = tr.targets["excess_db"]
    return {"excess_db": np.where(s.inputs["los"], e[hit & los].mean(), e[hit & ~los].mean())}


@_register("radio-map", "3gpp-umi", "3GPP UMi path loss with the map's line of sight")
def _rm_umi(s):
    from ..ai.radiomap import fspl_db
    from ..scenarios.tr38901 import UMi
    _, _, _, d2, d3 = _geometry(s)
    d3 = np.maximum(d3, 1.0)
    h_bs = np.maximum(_tx_height(s), 2.0)[:, None, None]              # over the ground at its foot
    pl, _ = UMi().pathloss(d2, d3, h_bs, s.meta["h_rx"], s.meta["fc"] / 1e9, s.inputs["los"])
    return {"excess_db": pl - fspl_db(d3, s.meta["fc"])}


def _tx_height(s):
    g = s.meta["x0"] + s.meta["cell"] * np.arange(s.inputs["ground"].shape[-1])
    t = s.inputs["tx"]
    ix, iy = (np.clip(np.round((t[:, k] - g[0]) / s.meta["cell"]).astype(int), 0, len(g) - 1) for k in (0, 1))
    return t[:, 2] - s.inputs["ground"][np.arange(len(t)), iy, ix]


def map_inputs(s, cell=None):
    """The eight input channels of :class:`propagon.ai.NeuralRadioMap` from the rasters of the
    task, (N, n, n, 8), on the task's grid or resampled to ``cell`` metres."""
    from ..ai.radiomap import _obstruction
    g0 = s.meta["x0"] + s.meta["cell"] * np.arange(s.inputs["ground"].shape[-1])
    g = g0 if cell is None else np.arange(g0[0], g0[-1] + cell / 2, cell)
    ix = np.clip(np.round((g - g0[0]) / s.meta["cell"]).astype(int), 0, len(g0) - 1)
    pick = np.ix_(ix, ix)
    X, Y = np.meshgrid(g, g)
    ht = _tx_height(s)
    out = np.empty((len(s), len(g), len(g), 8), np.float32)
    for k in range(len(s)):
        h, gr, los = (s.inputs[n][k][pick] for n in ("height", "ground", "los"))
        tx = s.inputs["tx"][k].astype(float)
        pts = np.c_[X.ravel(), Y.ravel(), (gr + s.meta["h_rx"]).ravel()]
        d3 = np.linalg.norm(pts - tx, axis=1)
        d2 = np.hypot(pts[:, 0] - tx[0], pts[:, 1] - tx[1])
        blk, nu = _obstruction((gr + h).astype(float), g, g, tx, pts, s.meta["fc"])
        f = np.stack([h.ravel() / 50, (h > 0).ravel(), los.ravel(), np.log10(np.maximum(d3, 1)) / 3,
                      np.full(len(pts), ht[k] / 50), np.exp(-0.5 * (d2 / 8) ** 2), blk / 100, nu / 5], 1)
        out[k] = f.reshape(len(g), len(g), 8)
    return out


def _net_predict(net, f):
    from ..ai.radiomap import _predict_net
    r = [_predict_net(net, f[k:k + 1]) for k in range(len(f))]
    return np.concatenate([a for a, _ in r]), np.concatenate([b for _, b in r])


@_register("radio-map", "map-regression", "Linear regression on eight map features", True)
def _rm_ridge(s, tr):
    hit = _outdoor(tr)
    los = tr.inputs["los"]

    def x(f):
        a = f[..., [0, 3, 4, 6, 7]].reshape(-1, 5)
        return np.c_[np.ones(len(a)), a, a[:, 4] ** 2, a[:, 3] * a[:, 1]]
    ftr, fte = x(map_inputs(tr)), x(map_inputs(s))
    out = np.zeros(len(fte))
    for state in (True, False):
        m = (hit & (los == state)).ravel()
        A = ftr[m]
        w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ tr.targets["excess_db"].ravel()[m])
        k = (s.inputs["los"] == state).ravel()
        out[k] = fte[k] @ w
    return {"excess_db": out.reshape(s.inputs["los"].shape)}


@_register("radio-map", "network-generated", "Neural radio map of 2.18, trained on generated cities")
def _rm_bundled(s):
    from ..ai.radiomap import neural_radio_map
    m = neural_radio_map()
    f = map_inputs(s, m.cell)
    ex, pp = _net_predict(m.net, f)
    n = s.inputs["los"].shape[-1]
    i = np.clip(np.round(np.arange(n) * s.meta["cell"] / m.cell).astype(int), 0, f.shape[1] - 1)
    ex, pp = ex[:, i][:, :, i], pp[:, i][:, :, i]
    return {"excess_db": np.clip(ex, -10, s.meta["cap_db"]), "path": pp}


@functools.lru_cache(maxsize=1)
def _real_network(epochs=40):
    from ..ai.radiomap import build_network, train_network
    tr = load("radio-map", "train")
    return train_network(map_inputs(tr), tr.targets["excess_db"], build_network(seed=1), epochs=epochs, batch=6)[0]


@_register("radio-map", "network-real", "Neural radio map trained on the benchmark's real cities (PyTorch)")
def _rm_real(s):
    ex, pp = _net_predict(_real_network(), map_inputs(s))
    return {"excess_db": np.clip(ex, -10, s.meta["cap_db"]), "path": pp}


# --------------------------------------------------------------------------- #
# CSI compression
# --------------------------------------------------------------------------- #
def _codebook(s, report):
    """Reports of a TS 38.214 codebook: at every budget the largest configuration whose
    longest report fits. ``report(H)`` returns the reports of one device, one per configuration."""
    from ..link.precoding import panel
    p = panel(32, (8, 2))
    order = np.array([(c * 2 + r) * 2 + pol for pol in range(2) for c in range(8) for r in range(2)])
    W = s.inputs["w"].astype(complex)
    all_w, all_b = None, None
    for u in range(len(W)):
        reps = report(W[u][:, None, order].conj(), p)
        if all_w is None:
            all_w = np.zeros((len(reps), *W.shape), complex)
            all_b = np.zeros((len(reps), len(W)), int)
        for c, r in enumerate(reps):
            all_w[c, u][:, order] = np.asarray(r.W)[:, :, 0]
            all_b[c, u] = r.bits
    longest = all_b.max(1)
    out = {}
    for b in PAYLOADS:
        fit = np.flatnonzero(longest <= b)
        c = fit[np.argmax(longest[fit])] if len(fit) else int(np.argmin(longest))
        out[f"w_{b}"], out[f"payload_{b}"] = all_w[c], all_b[c]
    return out


@_register("csi-compression", "type1", "5G Type I codebook (TS 38.214)")
def _cc_type1(s):
    from ..link.precoding import select_type1
    units = [np.array([k]) for k in range(14)]
    wide = [np.arange(14)]

    def rep(H, p):
        a = select_type1(H, 0.1, 1, p, units=wide)
        a.W = np.repeat(a.W, 14, 0)
        return [a, select_type1(H, 0.1, 1, p, units=units)]
    return _codebook(s, rep)


@_register("csi-compression", "etype2", "5G enhanced Type II codebook (TS 38.214)")
def _cc_etype2(s):
    from ..link.precoding import etype2_report, select_type1
    units = [np.array([k]) for k in range(14)]
    # Type I stands in at a budget that no enhanced Type II report meets for every device
    return _codebook(s, lambda H, p: [select_type1(H, 0.1, 1, p, units=units)]
                     + [etype2_report(H, 0.1, 1, p, param_combination=c, units=units) for c in range(1, 9)])


class KLTCodec:
    """Transform coding: phases aligned over the subbands, principal components of the training set and
    uniform quantisers whose bits follow the component variances. ``encode`` returns the
    payload bits, ``decode`` rebuilds the directions from them alone."""

    def __init__(self, w_train, budget: int):
        w = self._smooth(np.asarray(w_train))
        self.port = int(np.argmax(np.mean(np.abs(w.mean(1)) ** 2, 0)))   # its phase is the reference of every report
        x = self._real(w)
        self.mean = x.mean(0)
        _, sv, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        k = min(budget, len(sv))
        self.v = vt[:k]
        self.sd = sv[:k] / math.sqrt(len(x))
        self.bits = np.zeros(k, int)
        d = self.sd ** 2
        for _ in range(int(budget)):                                 # one bit at a time where it helps most
            j = int(np.argmax(d))
            self.bits[j] += 1
            d[j] /= 4.0 if self.bits[j] > 1 else 2.75                # variance left by an optimal 1-bit quantiser
        self.k = int(np.flatnonzero(self.bits).max()) + 1
        # step of the uniform quantiser with the least Gaussian error, 1 to 8 bits
        self.step = np.array([0, 1.596, 0.996, 0.586, 0.335, 0.188, 0.104, 0.0569, 0.0308])

    @staticmethod
    def _smooth(w):
        w = w / np.linalg.norm(w, axis=-1, keepdims=True)
        for k in range(1, w.shape[1]):                               # smooth phase over the subbands
            c = np.sum(w[:, k - 1].conj() * w[:, k], -1, keepdims=True)
            w[:, k] *= np.exp(-1j * np.angle(c))
        return w

    def _real(self, w):
        w = w * np.exp(-1j * np.angle(w.mean(1)[:, self.port]))[:, None, None]
        x = w.reshape(len(w), -1)
        return np.concatenate([x.real, x.imag], 1)

    def encode(self, w):
        """Payload bits (N, budget) of the directions ``w`` (N, 14, 32)."""
        c = (self._real(self._smooth(np.asarray(w))) - self.mean) @ self.v.T / self.sd
        out = []
        for j in range(self.k):
            b = min(self.bits[j], 8)
            if b == 0:
                continue
            q = np.clip(np.floor(c[:, j] / self.step[b]) + 2 ** (b - 1), 0, 2 ** b - 1).astype(int)
            out.append((q[:, None] >> np.arange(b - 1, -1, -1)) & 1)
        return np.concatenate(out, 1).astype(np.uint8)

    def decode(self, bits):
        """Directions (N, 14, 32) from the payload bits."""
        c = np.zeros((len(bits), len(self.sd)))
        a = 0
        for j in range(self.k):
            b = min(self.bits[j], 8)
            if b == 0:
                continue
            q = bits[:, a:a + b].astype(int) @ (1 << np.arange(b - 1, -1, -1))
            c[:, j] = (q - 2 ** (b - 1) + 0.5) * self.step[b]
            a += b
        x = (c * self.sd) @ self.v + self.mean
        n = x.shape[1] // 2
        return (x[:, :n] + 1j * x[:, n:]).reshape(len(x), 14, 32)


@_register("csi-compression", "klt", "Principal components and scalar quantisers", True)
def _cc_klt(s, tr):
    from .core import evaluate_codec
    return evaluate_codec(lambda b: KLTCodec(tr.inputs["w"], b), s)


class NetworkCodec:
    """A :class:`propagon.ai.CSICompressor` with its report written out as bits: the beam group, the
    ``L`` beams and the ``M`` - 1 weaker delays relative to the strongest one (4 bits each, beams and
    delays in the order of their power), then two bits per latent value."""

    def __init__(self, model):
        self.model, self.n = model, model.L + model.M

    def encode(self, w):
        """Payload bits (N, 4 (L + M) + 2 x latent values) of the directions ``w`` (N, 14, 32)."""
        (beams, delays, _), latent = self.model.encode(w)
        # ports of one polarisation: the second is one row up, the third one column on
        row, col = (np.round(np.angle(beams[..., k] * beams[..., 0].conj()) / (2 * np.pi) * n).astype(int) % n
                    for k, n in ((1, 8), (2, 32)))
        f = np.concatenate([col[:, :1] % 4 * 4 + row[:, :1] % 4, col // 4 * 2 + row // 4,
                            (delays[:, 1:] - delays[:, :1]) % 14], 1)
        bits = [(a[..., None] >> np.arange(n - 1, -1, -1)) & 1 for a, n in ((f, 4), (latent, 2))]
        return np.concatenate([b.reshape(len(f), -1) for b in bits], 1).astype(np.uint8)

    def decode(self, bits):
        """Directions (N, 14, 32) from the payload bits."""
        f = bits[:, :4 * self.n].astype(int).reshape(len(bits), -1, 4) @ [8, 4, 2, 1]
        latent = bits[:, 4 * self.n:].astype(int).reshape(len(bits), -1, 2) @ [2, 1]
        q, b, d = np.split(f, [1, 1 + self.model.L], 1)
        col, row = b // 2 * 4 + q // 4, b % 2 * 4 + q % 4
        port = np.arange(16)
        beams = np.exp(2j * np.pi * (col[..., None] / 32 * (port // 2) + row[..., None] / 8 * (port % 2))) / 4
        k = np.arange(14)
        delays = np.concatenate([0 * q, d], 1)
        return self.model.decode((beams, delays, np.exp(-2j * np.pi * np.outer(k, k) / 14) / math.sqrt(14)), latent)


def _symmetric_copy(w, rng):
    """The same reports from equally likely channels: another phase between the polarisations, the
    polarisations swapped, directions and delays mirrored."""
    w = np.array(w, complex)
    w[..., 1::2] *= np.exp(2j * np.pi * rng.random((len(w), 1, 1)))
    k = rng.random(len(w)) < 0.5
    w[k] = w[k].reshape(-1, 14, 16, 2)[..., ::-1].reshape(-1, 14, 32)
    k = rng.random(len(w)) < 0.5
    w[k] = w[k].conj()
    return w


@functools.lru_cache(maxsize=None)
def _csi_network(budget, copies=8, epochs=30):
    from ..ai.csi import train_compressor
    L, M = {64: (2, 3), 128: (4, 5), 256: (4, 7)}[budget]             # best on the validation split
    w, rng = load("csi-compression", "train").inputs["w"], np.random.default_rng(0)
    x = np.concatenate([w] + [_symmetric_copy(w, rng) for _ in range(copies - 1)])
    return NetworkCodec(train_compressor(x, (budget - 4 * (L + M)) // 2, 2, L, M, epochs=epochs))


@_register("csi-compression", "network", "Two-sided network on the codebook's beams and delays (PyTorch)")
def _cc_net(s):
    from .core import evaluate_codec
    return evaluate_codec(_csi_network, s)


# --------------------------------------------------------------------------- #
# CSI prediction
# --------------------------------------------------------------------------- #
@_register("csi-prediction", "hold", "Keep the last snapshot")
def _cp_hold(s):
    return {"h": np.repeat(s.inputs["h"][:, -1:], 4, 1)}


@_register("csi-prediction", "wiener", "One Wiener filter over time, fitted on the training set", True)
def _cp_wiener(s, tr):
    x = np.moveaxis(tr.inputs["h"], 1, -1).reshape(-1, 10).astype(complex)
    y = np.moveaxis(tr.targets["h"], 1, -1).reshape(-1, 4).astype(complex)
    w = np.linalg.solve(x.conj().T @ x + 1e-6 * len(x) * np.eye(10), x.conj().T @ y)
    z = np.moveaxis(s.inputs["h"], 1, -1).astype(complex) @ w
    return {"h": np.moveaxis(z, -1, 1)}


def _beam_domain(h):
    """2-D DFT over the array (4 columns, 2 rows, 2 polarisations) and the UE antennas kept."""
    a = h.reshape(*h.shape[:-1], 4, 2, 2)
    return np.fft.fft2(a, axes=(-3, -2), norm="ortho").reshape(h.shape)


def _element_domain(h):
    a = h.reshape(*h.shape[:-1], 4, 2, 2)
    return np.fft.ifft2(a, axes=(-3, -2), norm="ortho").reshape(h.shape)


@_register("csi-prediction", "ar-beam", "Autoregression per device and beam direction")
def _cp_ar(s, order=4, ridge=0.03):
    # each beam of the array sees fewer Doppler shifts than an antenna: one short filter per beam,
    # shared by both polarisations, the two receive antennas and the four PRBs
    h = _beam_domain(s.inputs["h"].astype(complex))                    # (N, 10, 4, 2, 16)
    N = len(h)
    a = np.moveaxis(h.reshape(N, 10, 4, 2, 8, 2), (4, 1), (1, -1)).reshape(N, 8, 16, 10)
    X = np.concatenate([a[..., k:k + order] for k in range(10 - order)], 2)
    y = np.concatenate([a[..., k + order] for k in range(10 - order)], 2)
    R = np.einsum("nbsi,nbsj->nbij", X.conj(), X)
    q = np.einsum("nbsi,nbs->nbi", X.conj(), y)
    lam = ridge * np.einsum("nbii->nb", R).real / order + 0.05
    w = np.linalg.solve(R + lam[..., None, None] * np.eye(order), q[..., None])[..., 0]
    for _ in range(4):
        a = np.concatenate([a, np.einsum("nbsi,nbi->nbs", a[..., -order:], w)[..., None]], -1)
    p = np.moveaxis(a[..., 10:].reshape(N, 8, 4, 2, 2, 4), (1, -1), (4, 1)).reshape(N, 4, 4, 2, 16)
    return {"h": _element_domain(p)}


def _taps(h):
    """(N, T, 4, 2, 16) to beams and delay taps, (N, 4, 2, 16, T): DFT over the array and the four PRBs."""
    return np.moveaxis(np.fft.fft(_beam_domain(h.astype(complex)), axis=2, norm="ortho"), 1, -1)


def _unit(x):
    """Series of ten snapshots at unit power with a real last one, as 21 real numbers (the last is
    the level), and the complex factor taken out."""
    level = np.sqrt(np.mean(np.abs(x) ** 2, -1, keepdims=True))
    c = level * np.exp(1j * np.angle(x[..., -1:]))
    z = x / c
    return np.concatenate([z.real, z.imag, np.log10(level)], -1), c


def _random_waves(power, rng, v_max=66.0, fc=2e9):
    """One series of 14 snapshots per entry of ``power``: one to four clusters of ten waves (15
    degrees of azimuth spread) met at a random speed up to ``v_max`` km/h. Returns ten noisy
    snapshots and the four that follow."""
    n = len(power)
    p = np.exp(-3 * rng.random((n, 4, 1))) * (np.arange(4)[:, None] < rng.integers(1, 5, (n, 1, 1)))
    az = rng.uniform(0, 2 * np.pi, (n, 4, 1)) + math.radians(15) * rng.laplace(0, 0.5 ** 0.5, (n, 4, 10))
    doppler = rng.uniform(0, v_max / 3.6 * fc / 299792458.0, (n, 1, 1)) * np.cos(az)
    turn = np.exp(2j * np.pi * 5e-3 * doppler)
    a = np.sqrt(p) * np.exp(2j * np.pi * rng.random(az.shape))
    h = np.empty((n, 14), complex)
    for k in range(14):
        h[:, k] = a.sum((1, 2))
        a = a * turn
    h *= np.sqrt(np.maximum(power - 0.01, 1e-4) / (10 * p.sum((1, 2))))[:, None]
    noise = rng.standard_normal((n, 10)) + 1j * rng.standard_normal((n, 10))
    return h[:, :10] + math.sqrt(0.005) * noise, h[:, 10:]


def _cp_fit(s, tr, waves):
    # one network for all beams, delay taps and antennas: it sees the past of a single series
    x, y = (np.reshape(_taps(h), (-1, h.shape[1])) for h in (tr.inputs["h"], tr.targets["h"]))
    if waves:
        rng = np.random.default_rng(0)
        pw = rng.permutation(np.mean(np.abs(x) ** 2, -1))
        more = [_random_waves(pw[k:k + 20000], rng) for k in range(0, len(pw), 20000)]
        x = np.concatenate([x] + [a for a, _ in more])
        y = np.concatenate([y] + [b for _, b in more])
    f, c = _unit(x)
    w = np.abs(c) ** 2                                               # strong series decide the error
    t = np.concatenate([(y / c).real, (y / c).imag, np.minimum(w / w.mean(), 20)], 1)
    # the conjugate (opposite Doppler shifts) is just as likely
    f = np.concatenate([f, f * np.r_[np.ones(10), -np.ones(10), 1]]).astype(np.float32)
    t = np.concatenate([t, t * np.r_[np.ones(4), -np.ones(4), 1]]).astype(np.float32)

    def loss(o, t):
        return 2 * t[:, 8:] * (o - t[:, :8]) / len(o)
    net = _fit_dense(f, t, loss, (21, 192, 192, 8), epochs=10 if waves else 20, batch=512)
    f, c = _unit(_taps(s.inputs["h"]))
    o = net(f.reshape(-1, 21)).reshape(*f.shape[:-1], 8)
    p = np.moveaxis((o[..., :4] + 1j * o[..., 4:]) * c, -1, 1)
    return {"h": _element_domain(np.fft.ifft(p, axis=2, norm="ortho"))}


@_register("csi-prediction", "network", "Dense network per beam and delay tap, trained at 30 km/h", True)
def _cp_net(s, tr):
    return _cp_fit(s, tr, False)


@_register("csi-prediction", "network-any-speed", "Dense network per beam and delay tap, trained at 0 to 66 km/h", True)
def _cp_net_any(s, tr):
    return _cp_fit(s, tr, True)


# --------------------------------------------------------------------------- #
# Beams
# --------------------------------------------------------------------------- #
def _set_b_scores(rb, set_b):
    out = np.full((*rb.shape[:-1], 32), -1e3)
    out[..., set_b] = rb
    return out


def _ce(shape):
    def loss(o, y):
        p = _softmax(o.reshape(shape))
        np.put_along_axis(p, y.reshape(*shape[:-1], 1), np.take_along_axis(p, y.reshape(*shape[:-1], 1), -1) - 1, -1)
        return p.reshape(o.shape) / len(o)
    return loss


@_register("beam-spatial", "strongest-measured", "The strongest measured beam")
def _bs_best(s):
    return {"scores": _set_b_scores(s.inputs["rsrp_b"], s.meta["set_b"])}


@_register("beam-spatial", "interpolation", "Cubic surface through the measured beams")
def _bs_interp(s):
    # RSRP (dB) as a polynomial in the beam indices: cubic in azimuth, linear in zenith
    def basis(b):
        az, ze = np.asarray(b) % 8 / 3.5 - 1, np.asarray(b) // 8 / 1.5 - 1
        return np.stack([np.ones(len(b)), az, az ** 2, az ** 3, ze], 1)
    A = basis(s.meta["set_b"])
    return {"scores": s.inputs["rsrp_b"] @ np.linalg.pinv(A).T @ basis(np.arange(32)).T}


@_register("beam-spatial", "knn", "15 nearest training devices", True)
def _bs_knn(s, tr):
    a, b = (x - x.mean(1, keepdims=True) for x in (tr.inputs["rsrp_b"], s.inputs["rsrp_b"]))
    out = np.zeros((len(b), 32))
    best = tr.targets["rsrp"].argmax(1)
    for k in range(0, len(b), 256):
        d = ((b[k:k + 256, None] - a[None]) ** 2).sum(-1)
        nb = np.argpartition(d, 15, 1)[:, :15]
        w = 1 / (np.take_along_axis(d, nb, 1) + 1.0)
        for j in range(15):
            out[np.arange(k, k + len(d)), best[nb[:, j]]] += w[:, j]
    return {"scores": out}


@_register("beam-spatial", "network", "Dense network, 2 x 256 units", True)
def _bs_net(s, tr):
    def x(q):
        r = q.inputs["rsrp_b"]
        return (r - r.max(1, keepdims=True)) / 10
    f = _fit_dense(x(tr), tr.targets["rsrp"].argmax(1), _ce((-1, 32)), (8, 256, 256, 32), epochs=30)
    return {"scores": f(x(s))}


@_register("beam-temporal", "strongest-measured", "The strongest beam of the last measurement")
def _bt_best(s):
    return {"scores": np.repeat(_set_b_scores(s.inputs["rsrp_b"][:, -1:], s.meta["set_b"]), 4, 1)}


@_register("beam-temporal", "network-last", "Dense network on the last measurement only", True)
def _bt_net1(s, tr):
    return _bt_fit(s, tr, 1)


@_register("beam-temporal", "network", "Dense network on all five measurements", True)
def _bt_net(s, tr):
    return _bt_fit(s, tr, 5)


def _bt_fit(s, tr, n):
    def x(q):
        r = q.inputs["rsrp_b"][:, -n:].reshape(len(q), -1)
        return (r - r.max(1, keepdims=True)) / 10
    f = _fit_dense(x(tr), tr.targets["rsrp"].argmax(-1), _ce((-1, 4, 32)), (8 * n, 256, 256, 128), epochs=25)
    return {"scores": f(x(s)).reshape(-1, 4, 32)}


# --------------------------------------------------------------------------- #
# Positioning
# --------------------------------------------------------------------------- #
@_register("positioning", "strongest-station", "Position of the station with the most power")
def _po_best(s):
    p = np.sum(np.abs(s.inputs["cir"]) ** 2, -1)
    return {"position": np.asarray(s.meta["trp"])[p.argmax(1), :2]}


def first_path(cir, threshold=20.0, rel=0.1):
    """First tap above ``threshold`` times the noise power and ``rel`` times the peak, refined
    between samples with its neighbours: delay in taps and the tap's power."""
    p = np.abs(cir) ** 2
    th = np.maximum(threshold, rel * p.max(-1, keepdims=True))
    i = (p >= th).argmax(-1)
    seen = (p >= th).any(-1)
    a = np.pad(p, [(0, 0)] * (p.ndim - 1) + [(1, 1)])
    w = np.stack([np.take_along_axis(a, (i + k)[..., None], -1)[..., 0] for k in range(3)], -1)
    t = i + (w[..., 2] - w[..., 0]) / np.maximum(w.sum(-1), 1e-12)
    return np.where(seen, t, np.nan), w[..., 1]


@_register("positioning", "time-of-arrival", "First-path delays and robust least squares")
def _po_toa(s):
    trp = np.asarray(s.meta["trp"])
    t, _ = first_path(s.inputs["cir"])
    r = t * s.meta["tap_ns"] * 0.299792458
    dz = trp[0, 2] - 1.5
    X, Y = np.meshgrid(np.arange(1, 120, 2.0), np.arange(1, 60, 2.0))
    g = np.c_[X.ravel(), Y.ravel()]
    out = np.zeros((len(r), 2))
    for u in range(len(r)):
        ok = np.isfinite(r[u])
        if not ok.any():
            out[u] = 60.0, 30.0
            continue
        q, rr = trp[ok, :2], r[u, ok]

        def cost(pts, q=q, rr=rr):
            e = rr - np.sqrt(((pts[:, None] - q) ** 2).sum(-1) + dz ** 2)
            # blocked first paths arrive late, never early: late ones count little
            return np.where(e > 0, np.minimum(e, 4.0) * 0.5, -3 * e).sum(1)
        c = g[np.argmin(cost(g))]
        for step in (0.5, 0.1):
            o = np.arange(-4, 5) * step
            f = c + np.stack(np.meshgrid(o, o), -1).reshape(-1, 2)
            c = f[np.argmin(cost(f))]
        out[u] = c
    return {"position": np.clip(out, 0, [120, 60])}


def _fingerprint(s, bins=24):
    p = np.abs(s.inputs["cir"]) ** 2
    q = p[..., :bins * 4].reshape(*p.shape[:-1], bins, 4).sum(-1)
    return np.log10(q + 4.0).reshape(len(p), -1).astype(np.float32)


@_register("positioning", "fingerprint-knn", "Five nearest training fingerprints", True)
def _po_knn(s, tr):
    a, b = _fingerprint(tr), _fingerprint(s)
    d = (b ** 2).sum(1)[:, None] + (a ** 2).sum(1)[None] - 2 * b @ a.T
    nb = np.argpartition(d, 5, 1)[:, :5]
    w = 1 / np.maximum(np.take_along_axis(d, nb, 1), 1e-6)
    return {"position": (tr.targets["position"][nb] * w[..., None]).sum(1) / w.sum(1, keepdims=True)}


@_register("positioning", "network", "Dense network on delay-power profiles and first-path delays", True)
def _po_net(s, tr):
    def x(q):
        t, p = first_path(q.inputs["cir"])
        return np.c_[_fingerprint(q) / 3, np.nan_to_num(t, nan=96.0) / 50, np.log10(p + 1) / 3]
    a, b = x(tr), x(s)
    mu, sd = a.mean(0), a.std(0) + 0.05
    c, y = np.array([60.0, 30.0]), tr.targets["position"]

    def loss(o, t):                                                  # Huber
        return np.clip(o - t, -0.2, 0.2) / len(o)

    def noise(v, rng):
        return v + 0.2 * rng.standard_normal(v.shape)
    f = _fit_dense((a - mu) / sd, (y - c) / 20, loss, (a.shape[1], 384, 256, 2), epochs=60, batch=64, lr=1e-3,
                   augment=noise)
    return {"position": np.clip(f((b - mu) / sd) * 20 + c, 0, [120, 60])}


# --------------------------------------------------------------------------- #
# Material calibration
# --------------------------------------------------------------------------- #
def _tracer(s, k, eps, sigma):
    """gain(points, eps, sigma): the ray-traced gain (dB) of sample ``k``, NaN without a path."""
    from ..raytrace import RayTracer
    i = s.inputs
    args = i["footprint"][k], i["height"][k], i["material"][k]
    tx, fc = i["tx"][k].astype(float), float(i["fc"][k])

    def gain(pts, eps=eps, sigma=sigma):
        g = RayTracer(material_scene(*args, eps, sigma), max_depth=2, diffraction=True).trace(tx, pts, fc).gain_db()
        return np.where(np.isfinite(g), g, np.nan)
    return gain


def _fill(g, s, k):
    """Places the tracer does not reach get the weakest gain the task keeps (60 dB under free space)."""
    from ..ai.radiomap import fspl_db
    d = np.linalg.norm(s.inputs["rx_new"][k] - s.inputs["tx"][k], axis=1)
    return np.where(np.isfinite(g), g, -fspl_db(d, float(s.inputs["fc"][k])) - 60)


def _concrete(s):
    from ..materials import get_material
    f = float(s.inputs["fc"][0]) / 1e9
    m = get_material("concrete")
    return m.a * f ** m.b, m.c * f ** m.d


@_register("materials", "path-loss-fit", "Log-distance law fitted to the 60 gains, mid-range permittivity")
def _ma_fit(s):
    i, out = s.inputs, []
    for k in range(len(s)):
        def lg(r, k=k):
            return np.log10(np.linalg.norm(r[k] - i["tx"][k], axis=1))
        g = i["gain_obs"][k]
        ok = np.isfinite(g)
        x = np.c_[np.ones(ok.sum()), lg(i["rx_obs"])[ok]]
        w = np.linalg.solve(x.T @ x + np.diag([0, 0.1]), x.T @ g[ok] + np.array([0, 0.1 * -20]))
        out.append(w[0] + w[1] * lg(i["rx_new"]))
    return {"gain_new": np.array(out), "eps": np.full((len(s), 3), math.sqrt(2.0 * 12.0))}


@_register("materials", "all-concrete", "Ray tracer with every wall as concrete, no fit")
def _ma_nominal(s):
    e, q = _concrete(s)
    g = [_fill(_tracer(s, k, [e] * 3, [q] * 3)(s.inputs["rx_new"][k].astype(float)), s, k) for k in range(len(s))]
    return {"gain_new": np.array(g), "eps": np.full((len(s), 3), e)}


@_register("materials", "ray-tracer-fit", "Ray tracer inverted by regularised Gauss-Newton")
def _ma_cal(s, noise_db=1.0, iters=4):
    # maximum a posteriori log permittivity per wall class: prior centred in the published range
    # 2 to 12, measurement noise 1 dB, derivatives by finite differences of the tracer
    prior, spread = math.log(math.sqrt(24.0)), math.log(6.0) / math.sqrt(12.0)
    gains, eps = [], []
    for k in range(len(s)):
        obs = s.inputs["gain_obs"][k]
        rx = s.inputs["rx_obs"][k].astype(float)[np.isfinite(obs)]
        obs = obs[np.isfinite(obs)]
        gain = _tracer(s, k, None, [_concrete(s)[1]] * 3)
        x = np.full(3, prior)
        for _ in range(iters):
            g0 = gain(rx, np.exp(x))
            J = np.stack([(gain(rx, np.exp(x + 0.05 * np.eye(3)[j])) - g0) / 0.05 for j in range(3)], 1)
            ok = np.isfinite(g0) & np.isfinite(J).all(1)
            w = 1 / noise_db ** 2
            A = w * J[ok].T @ J[ok] + np.eye(3) / spread ** 2
            dx = np.linalg.solve(A, w * J[ok].T @ (obs - g0)[ok] - (x - prior) / spread ** 2)
            x = np.clip(x + np.clip(dx, -0.7, 0.7), math.log(1.5), math.log(15.0))
        eps.append(np.exp(x))
        gains.append(_fill(gain(s.inputs["rx_new"][k].astype(float), np.exp(x)), s, k))
    return {"gain_new": np.array(gains), "eps": np.array(eps)}


# --------------------------------------------------------------------------- #
# Measured signal strength
# --------------------------------------------------------------------------- #
def _rss_data(s):
    from ..system.twin import RSSData
    i = s.inputs
    names = np.array(s.meta["sites"])
    _, first, sample = np.unique(i["sample"], return_index=True, return_inverse=True)
    rss = s.targets["rss_dbm"].astype(float)
    return RSSData(np.arange(len(first)), i["tx"][first].astype(float), sample.reshape(-1), names[i["site"]],
                   i["rx"].astype(float), rss, i["month"][first], np.full(len(first), ""))


def _twin(s, tr, model, live):
    from ..system.twin import RadioTwin, SurfaceModel
    surf = SurfaceModel(*(tr.inputs[f"map_{k}"].astype(float) for k in ("x", "y", "z")),
                        ground=tr.inputs["map_ground"].astype(float))
    noise = {tr.meta["sites"][k]: float(f) for k, f in zip(tr.inputs["site"], tr.inputs["floor_dbm"])}
    tw = RadioTwin(surf, tr.meta["fc"], noise, model=model)
    d = _rss_data(tr)
    ft = tw.features(d.tx[d.sample], d.rx, d.site)
    tw.fit(d, features=ft)
    up = d.rss >= tr.inputs["floor_dbm"] + tr.meta["margin_db"]
    if live:
        # the spread of the kriged prediction comes from training blocks held back once
        block = np.floor(d.tx / 150).astype(int) @ np.array([7919, 1])
        held = (block % 5 == 0)[d.sample]
        keep = d.subset(np.flatnonzero(block % 5 != 0))
        tw.update(keep, features={k: v[~held] for k, v in ft.items()})
        p = tw.predict(d.tx[d.sample][held], d.rx[held], d.site[held], features={k: v[held] for k, v in ft.items()})
        sd = float(np.sqrt(np.mean((p - d.rss[held])[up[held]] ** 2)))
        tw.fit(d, features=ft)
        tw.update(d, features=ft)
    else:
        p = tw.predict(d.tx[d.sample], d.rx, d.site, live=False, features=ft)
        sd = float(np.sqrt(np.mean((p - d.rss)[up] ** 2)))
    names = np.array(s.meta["sites"])[s.inputs["site"]]
    out = tw.predict(s.inputs["tx"].astype(float), s.inputs["rx"].astype(float), names, live=live)
    return {"rss_dbm": out, "std_db": np.full(len(out), sd)}


@_register("measured-rss", "station-mean", "Mean of every receiver", True)
def _rs_mean(s, tr):
    y, k = tr.targets["rss_dbm"], tr.inputs["site"]
    up = y >= tr.inputs["floor_dbm"] + tr.meta["margin_db"]
    n = len(tr.meta["sites"])
    m, sd = np.full(n, y[up].mean()), np.full(n, y[up].std())
    for j in range(n):
        q = y[up & (k == j)]
        if len(q) > 5:
            m[j], sd[j] = q.mean(), q.std()
    return {"rss_dbm": m[s.inputs["site"]], "std_db": sd[s.inputs["site"]]}


@_register("measured-rss", "log-distance", "Log-distance law per receiver", True)
def _rs_ld(s, tr):
    return _twin(s, tr, "log-distance", False)


@_register("measured-rss", "twin", "Radio twin: terrain, buildings, diffraction", True)
def _rs_twin(s, tr):
    return _twin(s, tr, "twin", False)


@_register("measured-rss", "live-twin", "Radio twin plus kriging of the training residuals", True)
def _rs_live(s, tr):
    return _twin(s, tr, "twin", True)
