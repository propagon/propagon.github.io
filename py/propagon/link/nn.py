"""A small neural-network toolkit in NumPy for Propagon Link's learned receivers.

The networks are fully convolutional over the resource grid: arrays are
``(batch, subcarriers, symbols, channels)``, channels last, in float32.  Every layer has an
explicit backward pass, :class:`Adam` updates the parameters, and :meth:`Sequential.to_dict`
stores a network as plain JSON (weights as base64 text), so the same network trains here and
runs in the browser without any dependency beyond NumPy.

Layers: :class:`Conv2D` (any kernel and dilation, "same" zero padding), :class:`DepthwiseConv2D`,
:class:`SeparableConv2D`, :class:`LayerNorm` (over the channels of each resource element, or
over the whole grid of each example), :class:`ReLU`, :class:`Residual` (``x + block(x)``) and
:class:`Sequential`.  :func:`bce_with_logits` is the binary cross-entropy of bit LLRs
(Propagon's sign: a positive LLR favours bit 0), the loss of the receivers.
"""
from __future__ import annotations

import base64
import math

import numpy as np

DTYPE = np.float32

__all__ = ["Param", "Layer", "Conv2D", "DepthwiseConv2D", "SeparableConv2D", "LayerNorm", "ReLU",
           "Residual", "Sequential", "Adam", "bce_with_logits", "build", "replica", "grad_check"]


class Param:
    """A trainable array and its gradient."""

    def __init__(self, value):
        self.value = np.ascontiguousarray(value, DTYPE)
        self.grad = np.zeros_like(self.value)

    @property
    def size(self) -> int:
        return int(self.value.size)


def _pads(kernel, dilation):
    kf, kt = kernel
    df, dt = dilation
    if kf % 2 == 0 or kt % 2 == 0:
        raise ValueError("kernel sizes must be odd ('same' padding)")
    return df * (kf - 1) // 2, dt * (kt - 1) // 2


def _pad(x, pf, pt):
    if pf == 0 and pt == 0:
        return x
    B, F, T, C = x.shape
    xp = np.zeros((B, F + 2 * pf, T + 2 * pt, C), x.dtype)
    xp[:, pf:pf + F, pt:pt + T] = x
    return xp


class Layer:
    """Base class: ``forward(x, train)`` keeps what ``backward(dy)`` needs when ``train``."""

    def params(self) -> list:
        return []

    def forward(self, x, train: bool = False):
        raise NotImplementedError

    def backward(self, dy):
        raise NotImplementedError

    def config(self) -> dict:
        raise NotImplementedError

    def __call__(self, x, train: bool = False):
        return self.forward(x, train)


class Conv2D(Layer):
    """2-D convolution over (subcarrier, symbol), "same" zero padding, any odd kernel and dilation.

    Weights ``(kf * kt * c_in, c_out)`` (He initialisation; ``zero=True`` starts at zero, for
    the last layer of a residual branch), bias ``(c_out,)``.
    """

    def __init__(self, c_in: int, c_out: int, kernel=(3, 3), dilation=(1, 1), bias: bool = True,
                 zero: bool = False, rng=None):
        self.c_in, self.c_out = int(c_in), int(c_out)
        self.kernel = tuple(int(k) for k in kernel)
        self.dilation = tuple(int(d) for d in dilation)
        self.pf, self.pt = _pads(self.kernel, self.dilation)
        rng = np.random.default_rng(rng)
        fan_in = self.kernel[0] * self.kernel[1] * self.c_in
        w = np.zeros((fan_in, self.c_out)) if zero else rng.standard_normal((fan_in, self.c_out)) * math.sqrt(2.0 / fan_in)
        self.w = Param(w)
        self.b = Param(np.zeros(self.c_out)) if bias else None
        self._cache = None

    def params(self):
        return [self.w] + ([self.b] if self.b is not None else [])

    def _cols(self, x):
        B, F, T, C = x.shape
        kf, kt = self.kernel
        if kf == 1 and kt == 1:
            return x.reshape(B * F * T, C)
        df, dt = self.dilation
        xp = _pad(x, self.pf, self.pt)
        cols = np.empty((B, F, T, kf * kt, C), x.dtype)
        for i in range(kf):
            for j in range(kt):
                cols[:, :, :, i * kt + j] = xp[:, i * df:i * df + F, j * dt:j * dt + T]
        return cols.reshape(B * F * T, kf * kt * C)

    def forward(self, x, train=False):
        B, F, T, C = x.shape
        if C != self.c_in:
            raise ValueError(f"expected {self.c_in} input channels, got {C}")
        cols = self._cols(x)
        y = cols @ self.w.value
        if self.b is not None:
            y += self.b.value
        self._cache = (cols, x.shape) if train else None
        return y.reshape(B, F, T, self.c_out)

    def backward(self, dy):
        cols, shape = self._cache
        B, F, T, C = shape
        d = dy.reshape(-1, self.c_out)
        self.w.grad += cols.T @ d
        if self.b is not None:
            self.b.grad += d.sum(axis=0)
        dc = d @ self.w.value.T
        kf, kt = self.kernel
        if kf == 1 and kt == 1:
            return dc.reshape(shape)
        df, dt = self.dilation
        dc = dc.reshape(B, F, T, kf * kt, C)
        dxp = np.zeros((B, F + 2 * self.pf, T + 2 * self.pt, C), dy.dtype)
        for i in range(kf):
            for j in range(kt):
                dxp[:, i * df:i * df + F, j * dt:j * dt + T] += dc[:, :, :, i * kt + j]
        return dxp[:, self.pf:self.pf + F, self.pt:self.pt + T]

    def config(self):
        return {"type": "Conv2D", "c_in": self.c_in, "c_out": self.c_out, "kernel": list(self.kernel),
                "dilation": list(self.dilation), "bias": self.b is not None}


class DepthwiseConv2D(Layer):
    """One ``kf x kt`` filter per channel (dilated, "same" zero padding), no bias."""

    def __init__(self, channels: int, kernel=(3, 3), dilation=(1, 1), rng=None):
        self.channels = int(channels)
        self.kernel = tuple(int(k) for k in kernel)
        self.dilation = tuple(int(d) for d in dilation)
        self.pf, self.pt = _pads(self.kernel, self.dilation)
        rng = np.random.default_rng(rng)
        kf, kt = self.kernel
        self.w = Param(rng.standard_normal((kf, kt, self.channels)) * math.sqrt(1.0 / (kf * kt)))
        self._cache = None

    def params(self):
        return [self.w]

    def forward(self, x, train=False):
        _, F, T, _ = x.shape
        kf, kt = self.kernel
        df, dt = self.dilation
        xp = _pad(x, self.pf, self.pt)
        w = self.w.value
        out = xp[:, :F, :T] * w[0, 0]
        for i in range(kf):
            for j in range(kt):
                if i or j:
                    out += xp[:, i * df:i * df + F, j * dt:j * dt + T] * w[i, j]
        self._cache = (xp, x.shape) if train else None
        return out

    def backward(self, dy):
        xp, shape = self._cache
        _, F, T, C = shape
        kf, kt = self.kernel
        df, dt = self.dilation
        w = self.w.value
        dxp = np.zeros_like(xp)
        g = self.w.grad
        d2 = dy.reshape(-1, C)
        for i in range(kf):
            for j in range(kt):
                v = xp[:, i * df:i * df + F, j * dt:j * dt + T]
                g[i, j] += np.einsum("nc,nc->c", np.ascontiguousarray(v).reshape(-1, C), d2)
                dxp[:, i * df:i * df + F, j * dt:j * dt + T] += dy * w[i, j]
        return dxp[:, self.pf:self.pf + F, self.pt:self.pt + T]

    def config(self):
        return {"type": "DepthwiseConv2D", "channels": self.channels, "kernel": list(self.kernel),
                "dilation": list(self.dilation)}


class SeparableConv2D(Layer):
    """Depthwise ``kf x kt`` convolution, then a 1 x 1 convolution to ``c_out`` channels."""

    def __init__(self, c_in: int, c_out: int, kernel=(3, 3), dilation=(1, 1), zero: bool = False, rng=None):
        rng = np.random.default_rng(rng)
        self.depthwise = DepthwiseConv2D(c_in, kernel, dilation, rng=rng)
        self.pointwise = Conv2D(c_in, c_out, (1, 1), zero=zero, rng=rng)

    def params(self):
        return self.depthwise.params() + self.pointwise.params()

    def forward(self, x, train=False):
        return self.pointwise.forward(self.depthwise.forward(x, train), train)

    def backward(self, dy):
        return self.depthwise.backward(self.pointwise.backward(dy))

    def config(self):
        d = self.depthwise
        return {"type": "SeparableConv2D", "c_in": d.channels, "c_out": self.pointwise.c_out,
                "kernel": list(d.kernel), "dilation": list(d.dilation)}


class LayerNorm(Layer):
    """Layer normalisation with a gain and a bias per channel.

    ``over="channels"`` normalises the channels of each resource element; ``over="grid"``
    normalises each example over its whole grid (subcarriers, symbols and channels).
    """

    def __init__(self, channels: int, over: str = "channels", eps: float = 1e-5):
        if over not in ("channels", "grid"):
            raise ValueError("over must be 'channels' or 'grid'")
        self.channels, self.over, self.eps = int(channels), over, float(eps)
        self.g = Param(np.ones(self.channels))
        self.b = Param(np.zeros(self.channels))
        self._cache = None

    def params(self):
        return [self.g, self.b]

    def _axes(self):
        return (-1,) if self.over == "channels" else (1, 2, 3)

    def forward(self, x, train=False):
        ax = self._axes()
        mu = x.mean(axis=ax, keepdims=True)
        xc = x - mu
        inv = 1.0 / np.sqrt((xc * xc).mean(axis=ax, keepdims=True) + self.eps)
        xh = xc * inv
        self._cache = (xh, inv) if train else None
        return xh * self.g.value + self.b.value

    def backward(self, dy):
        xh, inv = self._cache
        ax = self._axes()
        self.g.grad += (dy * xh).reshape(-1, self.channels).sum(axis=0)
        self.b.grad += dy.reshape(-1, self.channels).sum(axis=0)
        dxh = dy * self.g.value
        return inv * (dxh - dxh.mean(axis=ax, keepdims=True) - xh * (dxh * xh).mean(axis=ax, keepdims=True))

    def config(self):
        return {"type": "LayerNorm", "channels": self.channels, "over": self.over}


class ReLU(Layer):
    """Rectified linear unit layer, ``max(x, 0)``."""
    def __init__(self):
        self._mask = None

    def forward(self, x, train=False):
        m = x > 0
        self._mask = m if train else None
        return x * m

    def backward(self, dy):
        return dy * self._mask

    def config(self):
        return {"type": "ReLU"}


class Sequential(Layer):
    """Layers applied in order."""

    def __init__(self, layers):
        self.layers = list(layers)

    def params(self):
        return [p for la in self.layers for p in la.params()]

    def forward(self, x, train=False):
        for la in self.layers:
            x = la.forward(x, train)
        return x

    def backward(self, dy):
        for la in reversed(self.layers):
            dy = la.backward(dy)
        return dy

    @property
    def n_params(self) -> int:
        return sum(p.size for p in self.params())

    def zero_grad(self):
        for p in self.params():
            p.grad[...] = 0

    def config(self):
        return {"type": "Sequential", "layers": [la.config() for la in self.layers]}

    def to_dict(self, precision: str = "float32") -> dict:
        """The architecture and the weights (base64, little-endian ``precision`` "float32" or
        "float16"), as JSON-ready values."""
        code = {"float32": "<f4", "float16": "<f2"}[precision]
        ps = self.params()
        raw = b"".join(p.value.astype(code).tobytes() for p in ps)
        return {"config": self.config(), "shapes": [list(p.value.shape) for p in ps], "precision": precision,
                "weights": base64.b64encode(raw).decode("ascii")}

    @classmethod
    def from_dict(cls, d: dict) -> Sequential:
        net = build(d["config"])
        ps = net.params()
        code = {"float32": "<f4", "float16": "<f2"}[d.get("precision", "float32")]
        raw = np.frombuffer(base64.b64decode(d["weights"]), code)
        shapes = [tuple(s) for s in d["shapes"]]
        if [p.value.shape for p in ps] != shapes:
            raise ValueError("weights do not match the architecture")
        i = 0
        for p in ps:
            n = p.value.size
            p.value = raw[i:i + n].reshape(p.value.shape).astype(DTYPE)
            p.grad = np.zeros_like(p.value)
            i += n
        return net


class Residual(Layer):
    """``x + block(x)``."""

    def __init__(self, block: Layer):
        self.block = block

    def params(self):
        return self.block.params()

    def forward(self, x, train=False):
        return x + self.block.forward(x, train)

    def backward(self, dy):
        return dy + self.block.backward(dy)

    def config(self):
        return {"type": "Residual", "block": self.block.config()}


def build(cfg: dict) -> Layer:
    """A layer (with fresh weights) from its :meth:`Layer.config`."""
    t = cfg["type"]
    if t == "Sequential":
        return Sequential([build(c) for c in cfg["layers"]])
    if t == "Residual":
        return Residual(build(cfg["block"]))
    if t == "ReLU":
        return ReLU()
    if t == "LayerNorm":
        return LayerNorm(cfg["channels"], cfg.get("over", "channels"))
    if t == "Conv2D":
        return Conv2D(cfg["c_in"], cfg["c_out"], cfg["kernel"], cfg["dilation"], cfg.get("bias", True))
    if t == "DepthwiseConv2D":
        return DepthwiseConv2D(cfg["channels"], cfg["kernel"], cfg["dilation"])
    if t == "SeparableConv2D":
        return SeparableConv2D(cfg["c_in"], cfg["c_out"], cfg["kernel"], cfg["dilation"])
    raise ValueError(f"unknown layer type {t!r}")


def replica(layer: Layer) -> Layer:
    """A copy of ``layer`` that shares its weights (same arrays) but keeps its own gradients and
    caches: several threads can run forward and backward passes at once, one replica each."""
    r = build(layer.config())
    for p, q in zip(r.params(), layer.params()):
        p.value = q.value
        p.grad = np.zeros_like(q.value)
    return r


class Adam:
    """Adam (Kingma and Ba) with bias correction and optional clipping of the global gradient norm."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 clip: float | None = None):
        self.params = list(params)
        self.lr, self.betas, self.eps, self.clip = float(lr), tuple(betas), float(eps), clip
        self.m = [np.zeros_like(p.value) for p in self.params]
        self.v = [np.zeros_like(p.value) for p in self.params]
        self.t = 0

    def step(self, lr: float | None = None) -> float:
        """Apply one update from the accumulated gradients; returns the gradient norm."""
        lr = self.lr if lr is None else float(lr)
        norm = math.sqrt(sum(float(np.vdot(p.grad, p.grad)) for p in self.params))
        scale = 1.0
        if self.clip is not None and norm > self.clip:
            scale = self.clip / norm
        self.t += 1
        b1, b2 = self.betas
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad * scale
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            p.value -= (lr / c1) * m / (np.sqrt(v / c2) + self.eps)
        return norm


def bce_with_logits(llr, bits, weight=None):
    """Mean binary cross-entropy (nats) of LLRs ``llr`` (positive favours bit 0) and its gradient.

    ``bits`` are 0/1 of the same shape; ``weight`` (broadcastable, e.g. a data-RE mask) weights
    each term, and the mean is over the weighted terms.  Returns ``(loss, dloss/dllr)``.
    """
    z = np.where(np.asarray(bits) > 0, llr, -llr)          # loss = softplus(z): bit 1 wants llr < 0
    loss = np.logaddexp(0.0, z)
    sig = 0.5 * (1.0 + np.tanh(0.5 * z))                    # sigmoid(z), stable
    grad = np.where(np.asarray(bits) > 0, sig, -sig)
    if weight is None:
        n = loss.size
        return float(loss.sum() / n), (grad / n).astype(DTYPE)
    w = np.broadcast_to(np.asarray(weight, DTYPE), loss.shape)
    n = max(float(w.sum()), 1.0)
    return float((loss * w).sum() / n), (grad * w / n).astype(DTYPE)


def grad_check(layer: Layer, x, rng=None, eps: float = 1e-3, n: int = 6) -> float:
    """Largest relative error between backward-pass and finite-difference gradients (float64).

    Checks the input gradient and ``n`` random entries of every parameter for the loss
    ``sum(r * layer(x))`` with a fixed random ``r``.
    """
    rng = np.random.default_rng(rng)
    x = np.asarray(x, np.float64)
    ps = layer.params()
    for p in ps:
        p.value = p.value.astype(np.float64)
        p.grad = np.zeros_like(p.value)
    y = layer.forward(x, train=True)
    r = rng.standard_normal(y.shape)
    dx = layer.backward(r)

    def f(xx):
        return float(np.sum(r * layer.forward(xx)))

    worst = 0.0
    for _ in range(n):
        idx = tuple(rng.integers(s) for s in x.shape)
        xp_, xm_ = x.copy(), x.copy()
        xp_[idx] += eps
        xm_[idx] -= eps
        num = (f(xp_) - f(xm_)) / (2 * eps)
        worst = max(worst, abs(num - dx[idx]) / max(1e-6, abs(num) + abs(dx[idx])))
    for p in ps:
        for _ in range(n):
            idx = tuple(rng.integers(s) for s in p.value.shape)
            old = p.value[idx]
            p.value[idx] = old + eps
            fp = f(x)
            p.value[idx] = old - eps
            fm = f(x)
            p.value[idx] = old
            num = (fp - fm) / (2 * eps)
            worst = max(worst, abs(num - p.grad[idx]) / max(1e-6, abs(num) + abs(p.grad[idx])))
    for p in ps:
        p.value = p.value.astype(DTYPE)
        p.grad = np.zeros_like(p.value)
    return worst
