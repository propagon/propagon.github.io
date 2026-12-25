"""Neural receivers: a fully convolutional network turns the received slot into bit LLRs.

The receiver follows the design of Aït Aoudia and Hoydis, "End-to-end learning for OFDM:
from neural receivers to pilotless communication" (IEEE Trans. Wireless Commun. 21(2), 2022,
arXiv:2009.05261) and of DeepRx (Honkala, Korpi and Huttunen, IEEE Trans. Wireless Commun.
20(6), 2021): a residual network of dilated convolutions over (subcarrier, symbol) sees the
whole slot of one PDSCH / PUSCH layer at once and replaces channel estimation, equalisation
and demapping.  Its inputs per resource element are the received samples of every antenna,
the classical channel estimate from the DM-RS (LMMSE with the measured delay profile, or LS),
matched-filter outputs, the noise variance estimated from the DM-RS and where the DM-RS and
the data are; its outputs are the LLRs of the ``Qm`` bits of the data symbol (positive
favours bit 0).  An optional second stage adds what the first one decided (soft data symbols
and data-aided channel observations), so the data symbols act as extra pilots.  Training
minimises the binary cross-entropy of the coded bits on random slots of 3GPP TDL channels
(random model, delay spread, speed and SNR), so the receiver learns the channel statistics
and how the channel changes over the slot.  The network is plain NumPy
(:mod:`propagon.link.nn`), so it trains here and runs in the browser.

:func:`train_receiver` trains a :class:`NeuralReceiver`; :meth:`NeuralReceiver.llr` gives
the LLRs of a received slot in the order :func:`propagon.link.detect` does, and
``run_coded(..., receiver=rx)`` simulates the coded link with it (common random numbers
with the classical receivers, as always).  :func:`bmd_rate` scores LLRs without decoding and
:func:`evaluate_receivers` compares receivers on the same slots.  :func:`load_receiver` loads
the receivers trained for Propagon Link (``tools/train_neural_receiver.py``).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import nn
from .channel import awgn, channel_times
from .modulation import constellation, modulate, scheme_name
from .numerology import Carrier

__all__ = ["NeuralReceiver", "TrainingResult", "train_receiver", "training_batch", "tdl_grid", "bmd_rate",
           "classical_llr", "evaluate_receivers", "load_receiver", "PRETRAINED"]

_QM = {"pi/2-bpsk": 1, "bpsk": 1, "qpsk": 2, "16qam": 4, "64qam": 6, "256qam": 8, "1024qam": 10}
PRETRAINED = ("qpsk", "16qam", "64qam")
_DATA = Path(__file__).with_name("data")


def _alloc(sg):
    k0 = 12 * sg.rb[0]
    return k0, k0 + 12 * sg.rb[1]


class NeuralReceiver:
    """A neural receiver for one layer on ``n_rx`` antennas with modulation ``scheme``.

    The network: a 3 x 3 input convolution to ``channels`` feature maps, ``len(dilations)``
    pre-activation residual blocks (layer norm, ReLU, ``kernel`` convolution with dilation
    (subcarriers, symbols), ReLU, the same convolution again; ``separable`` uses depthwise
    separable convolutions, as Aït Aoudia and Hoydis do) and, after a last layer norm and
    ReLU, a 1 x 1 output convolution to ``Qm`` LLRs.  The default dilations reach 31
    subcarriers and 13 symbols on either side, the whole slot.  ``norm`` is the layer
    normalisation (:class:`~propagon.link.nn.LayerNorm`).

    ``estimator`` (``"lmmse"`` or ``"ls"``) is the classical channel estimate among the
    inputs (:meth:`features`).

    ``stages=2`` adds a second network of the same shape that gets, besides the inputs of
    the first, what the first one decided: per resource element the soft data symbol
    ``E[x]`` from its LLRs (the DM-RS value on DM-RS REs), its variance, the soft bits and the
    data-aided channel observations ``conj(E[x]) y`` per antenna.  The data symbols then act
    as extra pilots, which is what a fast-changing channel needs when the DM-RS is sparse.
    Each stage is trained on its own cross-entropy (no gradient flows between them).
    """

    def __init__(self, n_rx: int = 2, scheme: str = "16qam", channels: int = 32,
                 dilations=((1, 1), (2, 2), (4, 2), (8, 1)), kernel=(3, 3), norm: str = "grid",
                 separable: bool = False, stages: int = 1, estimator: str = "lmmse", rng=0):
        self.n_rx = int(n_rx)
        self.scheme = scheme_name(scheme)
        if self.scheme not in _QM:
            raise ValueError(f"unknown modulation {scheme!r}")
        self.qm = _QM[self.scheme]
        self.channels = int(channels)
        self.dilations = tuple(tuple(int(v) for v in d) for d in dilations)
        self.kernel = tuple(int(k) for k in kernel)
        self.norm = norm
        self.separable = bool(separable)
        if stages not in (1, 2):
            raise ValueError("stages must be 1 or 2")
        if estimator not in ("ls", "lmmse"):
            raise ValueError("estimator must be 'ls' or 'lmmse'")
        self.estimator = estimator
        self.stages = int(stages)
        self.n_in = 6 * self.n_rx + 9
        self.n_in2 = self.n_in + 2 * self.n_rx + 3 + self.qm
        rng = np.random.default_rng(rng)
        self.net = self._network(self.n_in, rng)
        self.net2 = self._network(self.n_in2, rng) if self.stages == 2 else None
        pts, lab = constellation(self.scheme)
        self._pts = np.asarray(pts).astype(np.complex64)
        self._lab = np.asarray(lab, bool)
        self.info: dict = {}

    def _network(self, n_in, rng):
        C = self.channels
        conv = nn.SeparableConv2D if self.separable else nn.Conv2D
        layers = [nn.Conv2D(n_in, C, (3, 3), rng=rng)]
        for d in self.dilations:
            layers.append(nn.Residual(nn.Sequential([
                nn.LayerNorm(C, self.norm), nn.ReLU(), conv(C, C, self.kernel, d, rng=rng),
                nn.ReLU(), conv(C, C, self.kernel, d, zero=True, rng=rng)])))
        layers += [nn.LayerNorm(C, self.norm), nn.ReLU(), nn.Conv2D(C, self.qm, (1, 1), rng=rng)]
        return nn.Sequential(layers)

    @property
    def networks(self) -> list:
        return [self.net] + ([self.net2] if self.net2 is not None else [])

    # ---------------------------------------------------------------- inputs and outputs
    def features(self, y, sg, n0: float | None = None, H_ls=None):
        """Input planes ``(n_sc_alloc, n_symbols, 6 n_rx + 9)`` of one received slot.

        ``y`` is ``(n_rx, n_sc, n_symbols)`` of the carrier, ``sg`` the slot grid; ``n0`` the
        noise variance (None: estimated from the DM-RS, as the classical estimators do).  All
        values are scaled so that the channel estimate ``h`` (from the DM-RS by
        :func:`~propagon.link.estimate_channel` with the receiver's ``estimator``) has unit
        mean power.  The planes: real and imaginary parts of ``y`` per
        antenna, of ``h`` per antenna and of the matched-filter outputs ``conj(h) y`` per
        antenna; ``|h|^2`` summed over the antennas; the real and imaginary parts of the MMSE
        estimate of the data symbol from ``h``; log10 of the noise variance and of
        ``|h|^2 / n0``; the DM-RS REs and the data REs.
        """
        from .estimation import estimate_channel
        y = np.asarray(y)
        if y.ndim == 2:
            y = y[None]
        if y.shape[0] != self.n_rx:
            raise ValueError(f"the receiver was built for {self.n_rx} antennas, got {y.shape[0]}")
        if sg.n_layers != 1:
            raise ValueError("the neural receiver detects one layer")
        k0, k1 = _alloc(sg)
        if H_ls is None:
            est = estimate_channel(y, sg, n0=n0, method=self.estimator)
            H_ls, n0 = est.H, est.n0 if n0 is None else n0
        H = np.asarray(H_ls)[:, k0:k1, :, 0].transpose(1, 0, 2)    # (K, T, R)
        yy = y[:, k0:k1, :].transpose(1, 2, 0)                     # (K, T, R)
        g2 = float(np.mean(np.abs(H) ** 2))
        g2 = g2 if g2 > 0 else 1.0
        s = 1.0 / math.sqrt(g2)
        H, yy = H * s, yy * s
        nv = max(float(n0) / g2, 1e-12)
        R = self.n_rx
        K, T = yy.shape[0], yy.shape[1]
        f = np.empty((K, T, self.n_in), nn.DTYPE)
        u = np.conj(H) * yy
        g = np.sum(np.abs(H) ** 2, axis=-1)
        z = u.sum(axis=-1) / (g + nv)
        f[..., 0:R] = yy.real
        f[..., R:2 * R] = yy.imag
        f[..., 2 * R:3 * R] = H.real
        f[..., 3 * R:4 * R] = H.imag
        f[..., 4 * R:5 * R] = u.real
        f[..., 5 * R:6 * R] = u.imag
        f[..., 6 * R] = g
        f[..., 6 * R + 1] = z.real
        f[..., 6 * R + 2] = z.imag
        f[..., 6 * R + 3] = math.log10(nv)
        f[..., 6 * R + 4] = np.log10(np.maximum(g, 1e-6) / nv)
        p = sg.dmrs[0, k0:k1]
        f[..., 6 * R + 5] = np.abs(p) > 0
        f[..., 6 * R + 6] = sg.data[k0:k1]
        f[..., 6 * R + 7] = p.real
        f[..., 6 * R + 8] = p.imag
        return f, float(n0)

    def soft_features(self, features, llr1):
        """Inputs the second stage adds: ``conj(E[x]) y`` per antenna, ``E[x]``, ``Var[x]`` and
        the soft bits ``tanh(llr / 2)``, from the first stage's LLRs ``llr1``."""
        F = np.asarray(features)
        R = self.n_rx
        llr1 = np.asarray(llr1, nn.DTYPE)
        lp0 = -np.logaddexp(0.0, -llr1)                            # log P(b = 0)
        lp1 = -np.logaddexp(0.0, llr1)
        logp = np.where(self._lab[None], lp1[..., None, :], lp0[..., None, :]).sum(axis=-1)   # (..., M)
        P = np.exp(logp)
        xb = P @ self._pts
        var = np.maximum(P @ (np.abs(self._pts) ** 2).astype(nn.DTYPE) - np.abs(xb) ** 2, 0.0)
        dm = F[..., 6 * R + 5] > 0
        da = F[..., 6 * R + 6] > 0
        pil = F[..., 6 * R + 7] + 1j * F[..., 6 * R + 8]
        xb = np.where(da, xb, np.where(dm, pil, 0.0))
        var = np.where(da, var, 0.0)
        y = F[..., 0:R] + 1j * F[..., R:2 * R]
        u = y * np.conj(xb)[..., None]
        out = np.concatenate([u.real, u.imag, xb.real[..., None], xb.imag[..., None], var[..., None],
                              np.tanh(0.5 * llr1) * da[..., None]], axis=-1)
        return out.astype(nn.DTYPE)

    def logits(self, features, stage: int | None = None):
        """LLRs ``(..., Qm)`` for features ``(batch, K, T, n_in)`` or ``(K, T, n_in)``
        (``stage`` 1: the first stage's, default: the last stage's)."""
        x = np.asarray(features, nn.DTYPE)
        one = x.ndim == 3
        x = x[None] if one else x
        out = self.net.forward(x)
        if self.stages == 2 and stage != 1:
            out = self.net2.forward(np.concatenate([x, self.soft_features(x, out)], axis=-1))
        return out[0] if one else out

    def llr(self, y, sg, n0: float | None = None) -> np.ndarray:
        """LLRs ``(n_data_re, 1, Qm)`` of a received slot, in the data order of ``sg.extract``."""
        f, _ = self.features(y, sg, n0)
        out = self.logits(f)
        k0, _ = _alloc(sg)
        kk, ll = sg._order()
        return out[kk - k0, ll].astype(float)[:, None, :]

    # ---------------------------------------------------------------- storage
    @property
    def n_params(self) -> int:
        return sum(n.n_params for n in self.networks)

    def to_dict(self, precision: str = "float32") -> dict:
        return {"format": "propagon-link-neural-receiver", "version": 1, "n_rx": self.n_rx,
                "scheme": self.scheme, "channels": self.channels, "dilations": [list(d) for d in self.dilations],
                "kernel": list(self.kernel), "norm": self.norm, "separable": self.separable, "stages": self.stages,
                "estimator": self.estimator,
                "info": self.info, "network": self.net.to_dict(precision),
                **({"network2": self.net2.to_dict(precision)} if self.net2 is not None else {})}

    @classmethod
    def from_dict(cls, d: dict) -> NeuralReceiver:
        if d.get("format") != "propagon-link-neural-receiver":
            raise ValueError("not a Propagon Link neural receiver")
        rx = cls(d["n_rx"], d["scheme"], d["channels"], d["dilations"], d["kernel"], d.get("norm", "grid"),
                 d.get("separable", False), d.get("stages", 1), d.get("estimator", "ls"))
        rx.net = nn.Sequential.from_dict(d["network"])
        if rx.stages == 2:
            rx.net2 = nn.Sequential.from_dict(d["network2"])
        rx.info = dict(d.get("info", {}))
        return rx

    def save(self, path, precision: str = "float32") -> None:
        """Write the receiver as JSON (weights as base64 ``precision`` floats)."""
        Path(path).write_text(json.dumps(self.to_dict(precision), separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path) -> NeuralReceiver:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __repr__(self):
        return (f"NeuralReceiver(n_rx={self.n_rx}, scheme={self.scheme!r}, channels={self.channels}, "
                f"blocks={len(self.dilations)}, stages={self.stages}, params={self.n_params})")


def load_receiver(scheme: str = "16qam") -> NeuralReceiver:
    """A receiver trained for Propagon Link: ``scheme`` "qpsk", "16qam" or "64qam".

    One layer on two receive antennas, two stages with LMMSE estimates among the inputs,
    trained by ``tools/train_neural_receiver.py`` on 6 PRBs at 30 kHz and 4 GHz, TDL-B and
    TDL-C at 30 to 300 ns and 0 to 500 km/h, with one or two DM-RS symbols.  ``info`` holds
    the training settings, history and a validation table on TDL-A.
    """
    name = scheme_name(scheme)
    if name not in PRETRAINED:
        raise ValueError(f"trained receivers exist for {PRETRAINED}")
    return NeuralReceiver.load(_DATA / f"neural_rx_{name.replace('/', '')}.json")


# -------------------------------------------------------------------- training data
_TAPS: dict = {}


def _unit_taps(model: str):
    """Merged taps of TDL-``model`` for a 1 s delay spread: delays scale with the delay spread."""
    if model not in _TAPS:
        from ..cdl import TDL
        d, pw, kk = TDL.from_3gpp(model, delay_spread=1e-6).taps()
        _TAPS[model] = (d / 1e-6, pw, kk)
    return _TAPS[model]


def tdl_grid(model: str, delay_spread: float, speed: float, fc: float, times, freqs, n_rx: int = 1,
             rng=None, n_sinusoids: int = 32) -> np.ndarray:
    """A TR 38.901 TDL channel on a grid, ``(n_times, n_freqs, n_rx)`` (one transmit antenna).

    The same model as :meth:`propagon.cdl.TDL.channel` (Jakes sum of ``n_sinusoids``
    sinusoids per tap and antenna, the specular part of a Ricean tap at 0.7 f_D), evaluated
    directly on the resource grid: fast enough to draw training slots by the thousand.
    """
    from ..geometry import SPEED_OF_LIGHT
    rng = np.random.default_rng(rng)
    d, pw, kk = _unit_taps(model)
    tau = d * delay_spread
    t = np.asarray(times, float)
    fd = speed * fc / SPEED_OF_LIGHT
    L = d.size
    a = rng.uniform(-np.pi, np.pi, (L, n_rx, n_sinusoids))
    ph = rng.uniform(-np.pi, np.pi, (L, n_rx, n_sinusoids))
    g = np.exp(1j * (2 * np.pi * fd * np.cos(a)[..., None] * t + ph[..., None])).sum(axis=2) / math.sqrt(n_sinusoids)
    los = np.isfinite(kk) & (kk > 0) | np.isinf(kk)
    if los.any():
        k = np.where(np.isinf(kk), 1e300, kk)
        f_diff = np.where(np.isinf(kk), 0.0, 1.0 / (1.0 + k))
        f_spec = np.where(np.isinf(kk), 1.0, k / (1.0 + k))
        spec = np.exp(1j * (2 * np.pi * 0.7 * fd * t[None] + rng.uniform(-np.pi, np.pi, (L, 1))))
        coeff = np.sqrt(pw)[:, None, None] * (np.sqrt(f_diff)[:, None, None] * g + np.sqrt(f_spec)[:, None, None] * spec[:, None])
    else:
        coeff = np.sqrt(pw)[:, None, None] * g
    E = np.exp(-2j * np.pi * np.asarray(freqs, float)[:, None] * tau[None, :])
    return np.einsum("kp,prt->tkr", E, coeff)


def training_batch(rx: NeuralReceiver, carrier: Carrier, pdsch, n: int, rng=None, models=("B", "C"),
                   delay_spread=(30e-9, 300e-9), speed=(0.0, 500 / 3.6), fc: float = 4e9,
                   snr_db=(-2.0, 22.0), classical: bool = False):
    """``n`` random slots: features, bits and the data mask, for training or validation.

    Each slot draws a TDL model from ``models``, an RMS delay spread (log-uniform in
    ``delay_spread``, s), a speed (uniform in ``speed``, m/s at ``fc``) and an SNR (uniform in
    ``snr_db``), random data bits and noise; the channel is normalised to unit mean power over
    the slot (as ``run_coded`` does).  Returns a dict with ``features (n, K, T, n_in)``, ``bits
    (n, K, T, Qm)``, ``mask (K, T)`` (data REs), ``snr_db (n,)`` and, with ``classical``, the
    received slots and true channels for classical receivers (``y``, ``H``, ``n0``).
    """
    from .dmrs import slot_grid
    rng = np.random.default_rng(rng)
    sg = slot_grid(carrier, pdsch)
    k0, k1 = _alloc(sg)
    K, T = k1 - k0, carrier.symbols_per_slot
    times = channel_times(carrier)
    feats = np.empty((n, K, T, rx.n_in), nn.DTYPE)
    bits = np.zeros((n, K, T, rx.qm), np.int8)
    kk, ll = sg._order()
    snrs = rng.uniform(*snr_db, size=n)
    keep = {"y": [], "H": [], "n0": []} if classical else None
    lo, hi = math.log(delay_spread[0]), math.log(delay_spread[1])
    freqs = carrier.subcarrier_frequencies()
    for i in range(n):
        model = models[int(rng.integers(len(models)))]
        ds = math.exp(rng.uniform(lo, hi))
        v = float(rng.uniform(*speed))
        H = tdl_grid(model, ds, v, fc, times, freqs, rx.n_rx, rng)[..., None]       # (T, K, R, 1)
        H = H / math.sqrt(float(np.mean(np.abs(H[:, k0:k1]) ** 2)))
        b = rng.integers(0, 2, size=(sg.n_data_re, rx.qm), dtype=np.int8)
        grid = sg.map(modulate(b.reshape(-1), rx.scheme)[None])
        n0 = 10 ** (-snrs[i] / 10)
        y = awgn(np.einsum("lkrt,tkl->rkl", H, grid), n0=n0, rng=rng)
        feats[i], _ = rx.features(y, sg)
        bits[i, kk - k0, ll] = b
        if classical:
            keep["y"].append(y)
            keep["H"].append(H)
            keep["n0"].append(n0)
    out = {"features": feats, "bits": bits, "mask": sg.data[k0:k1].astype(nn.DTYPE), "snr_db": snrs, "sg": sg}
    if classical:
        out.update({k: np.asarray(v) for k, v in keep.items()})
    return out


def bmd_rate(llr, bits, weight=None, scale: str | float = 1.0) -> float:
    """Bit-metric decoding rate ``1 - BCE / ln 2`` (bits per coded bit) of LLRs against the bits.

    It is the rate a decoder of bit-interleaved coded modulation can reach with these LLRs
    (Aït Aoudia and Hoydis use it as the training objective); 1 is perfect, 0 knows nothing,
    and badly over-confident LLRs score below 0.  ``scale`` multiplies the LLRs first;
    ``"best"`` takes the scale that maximises the rate (the generalised mutual information of
    mismatched decoding), which gives receivers with miscalibrated LLRs their best score.
    """
    llr = np.asarray(llr, float)
    if scale == "best":
        scale = 2 ** _best_log_scale(llr, bits, weight)
    loss = nn.bce_with_logits(llr * float(scale), bits, weight)[0]
    return 1.0 - loss / math.log(2)


def classical_llr(y, sg, scheme: str, estimator: str = "lmmse", detector: str = "mmse", H=None,
                  n0: float | None = None) -> np.ndarray:
    """LLRs ``(n_data_re, 1, Qm)`` of the classical receiver of ``run_coded`` for one slot.

    ``estimator`` ``"perfect"`` (needs the true ``H`` and ``n0``), ``"ls"`` or ``"lmmse"``;
    ``detector`` as :func:`propagon.link.detect`.
    """
    from .detection import detect
    from .estimation import estimate_channel
    if estimator == "perfect":
        Hr, n0r = H, n0
    else:
        est = estimate_channel(y, sg, method=estimator)
        Hr, n0r = est.H, est.n0 + float(np.sum(est.err_var))
    return detect(sg.extract(y).T, sg.extract_channel(Hr), n0r, scheme_name(scheme), detector)


def evaluate_receivers(rx: NeuralReceiver, carrier: Carrier | None = None, pdsch=None, n: int = 32,
                       model: str = "A", delay_spread: float = 100e-9, speed: float = 120 / 3.6,
                       fc: float = 4e9, snr_db: float = 10.0, receivers=("perfect", "lmmse", "ls", "neural"),
                       detector: str = "mmse", scale: str | float = "best", rng=0) -> dict:
    """Uncoded comparison of the neural receiver with classical ones on ``n`` slots of one condition.

    Every receiver sees the same slots (TDL-``model`` at ``delay_spread``, ``speed`` m/s,
    ``snr_db``).  Returns ``{name: {"bmd_rate", "per_symbol", "ber"}}``: the BMD rate over all
    data bits (:func:`bmd_rate` with ``scale``; ``"best"`` scores every receiver at its best
    LLR scaling), the BMD rate of each OFDM symbol (NaN without data) and the raw bit error
    rate.  Classical receivers use the exact demapper (``detector`` after
    ``"perfect"``, ``"lmmse"`` or ``"ls"`` estimation, as in ``run_coded``).
    """
    from .detection import detect
    from .dmrs import DMRSConfig, SharedChannel
    from .estimation import estimate_channel
    carrier = Carrier(n_rb=6, scs_khz=30) if carrier is None else carrier
    pdsch = SharedChannel(dmrs=DMRSConfig(additional_position=0)) if pdsch is None else pdsch
    b = training_batch(rx, carrier, pdsch, n, rng, (model,), (delay_spread, delay_spread), (speed, speed), fc,
                       (snr_db, snr_db), classical=True)
    sg = b["sg"]
    k0, _ = _alloc(sg)
    kk, ll = sg._order()
    bits = b["bits"][:, kk - k0, ll]                                    # (n, n_re, Qm)
    out = {}
    for name in receivers:
        if name == "neural":
            L = rx.logits(b["features"])[:, kk - k0, ll].astype(float)
        else:
            L = np.empty(bits.shape)
            for i in range(n):
                if name == "perfect":
                    Hr, n0r = b["H"][i], b["n0"][i]
                else:
                    est = estimate_channel(b["y"][i], sg, method=name)
                    Hr, n0r = est.H, est.n0 + float(np.sum(est.err_var))
                L[i] = detect(sg.extract(b["y"][i]).T, sg.extract_channel(Hr), n0r, rx.scheme, detector,
                              demapper="exact")[:, 0]
        per = np.full(carrier.symbols_per_slot, np.nan)
        best = scale
        if scale == "best":
            best = 2 ** _best_log_scale(L, bits)
        for sym in np.unique(ll):
            m = ll == sym
            per[sym] = bmd_rate(L[:, m], bits[:, m], scale=best)
        out[name] = {"bmd_rate": bmd_rate(L, bits, scale=best), "per_symbol": per,
                     "ber": float(np.mean((L < 0) != (bits > 0))), "scale": float(best)}
    return out


def _best_log_scale(L, bits, weight=None) -> float:
    """log2 of the LLR scale that minimises the cross-entropy (golden section on [-6, 3])."""
    g = (math.sqrt(5) - 1) / 2
    lo, hi = -6.0, 3.0

    def f(x):
        return nn.bce_with_logits(L * 2 ** x, bits, weight)[0]
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = f(x1), f(x2)
    for _ in range(40):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = f(x2)
    return x1 if f1 < f2 else x2


# -------------------------------------------------------------------- training
@dataclass
class TrainingResult:
    steps: np.ndarray                 # step of each record
    loss: np.ndarray                  # mean training BCE (nats) since the previous record
    bmd_rate: np.ndarray              # 1 - loss / ln 2
    lr: np.ndarray
    seconds: float
    validation: dict = field(default_factory=dict)


def _lr_at(step, steps, lr, warmup):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, steps - warmup)
    return lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))


def train_receiver(rx: NeuralReceiver, carrier: Carrier | None = None, pdsch=None, steps: int = 2000,
                   batch: int = 32, lr: float = 2e-3, rng=0, models=("B", "C"),
                   delay_spread=(30e-9, 300e-9), speed=(0.0, 500 / 3.6), fc: float = 4e9,
                   snr_db=(-2.0, 22.0), dmrs_additional=(0, 1), log_every: int = 50,
                   warmup: int = 100, clip: float | None = 5.0, workers: int = 1,
                   callback=None) -> TrainingResult:
    """Train ``rx`` with Adam on random slots (:func:`training_batch`); returns the history.

    ``carrier`` (default 6 PRBs at 30 kHz) and ``pdsch`` (default port 0, DM-RS type A with
    ``dmrs_additional`` additional positions, one drawn for each batch) set the slot; the
    receiver is fully convolutional, so it then runs on any allocation size.  The learning
    rate warms up over ``warmup`` steps and follows a cosine down to 5 % of ``lr``.
    With two stages the loss recorded is the second stage's.
    ``workers`` threads each draw and process a share of every batch (with
    ``OPENBLAS_NUM_THREADS=1``, four workers train about 3.5 times faster on four cores).
    Every share draws from its own stream (``rng``, step, worker), so a run is reproducible
    for a given number of workers.  ``callback(step, record)`` is called at every record
    (``log_every`` steps).
    """
    from concurrent.futures import ThreadPoolExecutor

    from .dmrs import DMRSConfig, SharedChannel
    t0 = time.time()
    seed = int(np.random.default_rng(rng).integers(0, 1 << 62))
    pick = np.random.default_rng([seed, 1 << 40])
    carrier = Carrier(n_rb=6, scs_khz=30) if carrier is None else carrier
    if pdsch is None:
        configs = [SharedChannel(dmrs=DMRSConfig(additional_position=int(a))) for a in dmrs_additional]
    else:
        configs = [pdsch]
    workers = max(1, min(int(workers), int(batch)))
    nets = rx.networks
    reps = [nets] + [[nn.replica(n_) for n_ in nets] for _ in range(workers - 1)]
    shares = [batch // workers + (1 if w < batch % workers else 0) for w in range(workers)]
    params = [p for n_ in nets for p in n_.params()]
    opt = nn.Adam(params, lr=lr, clip=clip)
    hist = {"steps": [], "loss": [], "lr": []}
    acc, cnt = 0.0, 0

    def bce(out, bits, m, n_tot):
        z = np.where(bits > 0, out, -out)
        sig = 0.5 * (1.0 + np.tanh(0.5 * z))
        g = (np.where(bits > 0, sig, -sig) * (m / n_tot)).astype(nn.DTYPE)
        return float((np.logaddexp(0.0, z) * m).sum() / n_tot), g

    def work(w, step, cfg):
        b = training_batch(rx, carrier, cfg, shares[w], np.random.default_rng([seed, step, w]), models,
                           delay_spread, speed, fc, snr_db)
        n_tot = float(b["mask"].sum()) * rx.qm * batch
        m = b["mask"][None, :, :, None]
        x, out = b["features"], None
        loss = 0.0
        for i, net in enumerate(reps[w]):
            if i == 1:
                x = np.concatenate([x, rx.soft_features(x, out)], axis=-1)
            out = net.forward(x, train=True)
            loss, g = bce(out, b["bits"], m, n_tot)
            net.zero_grad()
            net.backward(g)
        return loss

    pool = ThreadPoolExecutor(workers) if workers > 1 else None
    try:
        for step in range(int(steps)):
            cfg = configs[int(pick.integers(len(configs)))]
            if pool is None:
                loss = work(0, step, cfg)
            else:
                loss = sum(pool.map(work, range(workers), [step] * workers, [cfg] * workers))
                for r in reps[1:]:
                    for p, q in zip(params, [q for n_ in r for q in n_.params()]):
                        p.grad += q.grad
            cur = _lr_at(step, steps, lr, warmup)
            opt.step(cur)
            acc += loss
            cnt += 1
            if (step + 1) % log_every == 0 or step + 1 == steps:
                rec = acc / cnt
                hist["steps"].append(step + 1)
                hist["loss"].append(rec)
                hist["lr"].append(cur)
                acc, cnt = 0.0, 0
                if callback is not None:
                    callback(step + 1, {"loss": rec, "bmd_rate": 1 - rec / math.log(2), "lr": cur,
                                        "seconds": time.time() - t0})
    finally:
        if pool is not None:
            pool.shutdown()
    loss = np.asarray(hist["loss"])
    rx.info.setdefault("training", {}).update({
        "steps": int(steps), "batch": int(batch), "lr": lr, "models": list(models),
        "delay_spread_ns": [round(d * 1e9, 3) for d in delay_spread],
        "speed_kmh": [round(v * 3.6, 3) for v in speed], "fc_hz": fc, "snr_db": list(snr_db),
        "n_rb": carrier.n_rb, "scs_khz": carrier.scs_khz, "dmrs_additional": list(dmrs_additional),
        "seconds": round(time.time() - t0, 1)})
    return TrainingResult(np.asarray(hist["steps"]), loss, 1 - loss / math.log(2), np.asarray(hist["lr"]),
                          time.time() - t0)
