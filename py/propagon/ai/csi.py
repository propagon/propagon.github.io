"""CSI compression and CSI prediction (AI part 2, 3GPP TR 38.843 Sec. 6.2).

Reference tasks on the :func:`propagon.ai.csi_dataset` data, the 3GPP benchmarks
and small trained models, scored with the metrics of TR 38.843 (SGCS of the
layer-1 eigenvector per subband, NMSE of the channel):

* **Compression** (two-sided model). Benchmark: the Rel-16 enhanced Type II
  codebook of TS 38.214 Sec. 5.2.2.2.5 (:func:`etype2`), with
  ``paramCombination-r16`` 1-8 (Table 5.2.2.2.5-1), the reference amplitude
  (Table 5.2.2.2.5-2), differential amplitude (Table 5.2.2.2.5-3) and 16-PSK
  phase quantizers, and the payload counted from the index ranges of that
  clause. The UE-side choice of beams, delay bases and coefficients is not
  specified by 3GPP; Propagon uses the usual strongest-power selection.
  Model: :class:`CSICompressor`, an encoder / decoder network with scalar
  quantization that compresses the coefficients of the enhanced Type II
  spatial and delay bases; bundled models for the three payload ranges of
  TR 38.843 (X <= 80, Y 100-140, Z >= 230 bits).
* **Prediction** (one-sided model). Benchmarks: the nearest historical CSI
  (benchmark 1 of TR 38.843 Table 6 workbooks) and a Wiener / auto-regressive
  predictor fitted on the training data (benchmark 2). Model:
  :class:`CSIPredictor`, a network that predicts the next channel in the
  beam-delay domain from the last ``n_obs`` CSI snapshots.

:func:`compare_38843` puts the results next to the company results of the
TR 38.843 V19.0.0 evaluation workbooks (``data/ai_csi_38843.json``, extracted
with ``tools/extract_38843_csi.py``).

Inference is NumPy only; training uses PyTorch (CPU is enough).
"""
from __future__ import annotations

import base64
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"

# TS 38.214 V19.5.0 Table 5.2.2.2.5-1: paramCombination-r16 -> (L, p_v for v in {1, 2}, beta)
PARAM_COMBINATIONS = {1: (2, 1 / 4, 1 / 4), 2: (2, 1 / 4, 1 / 2), 3: (4, 1 / 4, 1 / 4), 4: (4, 1 / 4, 1 / 2),
                      5: (4, 1 / 4, 3 / 4), 6: (4, 1 / 2, 1 / 2), 7: (6, 1 / 4, 1 / 2), 8: (6, 1 / 4, 3 / 4)}
# Table 5.2.2.2.5-2: k(1) = 1..15 -> reference amplitude (1/2)^((15 - k) / 4)
REF_AMPLITUDES = np.array([0.5 ** ((15 - k) / 4) for k in range(1, 16)])
# Table 5.2.2.2.5-3: k(2) = 0..7 -> differential amplitude (1/sqrt 2)^(7 - k)
DIFF_AMPLITUDES = np.array([2 ** (-(7 - k) / 2) for k in range(8)])


# --------------------------------------------------------------------------- #
# Metrics and preprocessing
# --------------------------------------------------------------------------- #
def sgcs_subband(w_hat, w):
    """Squared generalized cosine similarity per vector, |w_hat^H w|^2 /
    (|w_hat|^2 |w|^2), over the last axis (TR 38.843 Sec. 6.2.2)."""
    num = np.abs(np.sum(np.conj(w_hat) * w, -1)) ** 2
    den = np.sum(np.abs(w_hat) ** 2, -1) * np.sum(np.abs(w) ** 2, -1)
    return num / np.maximum(den, 1e-30)


def nmse_db(h_hat, h, axes=None):
    """NMSE in dB, averaged over samples: E[|h_hat - h|^2 / |h|^2]."""
    h_hat, h = np.asarray(h_hat), np.asarray(h)
    axes = tuple(range(1, h.ndim)) if axes is None else axes
    e = np.sum(np.abs(h_hat - h) ** 2, axes) / np.maximum(np.sum(np.abs(h) ** 2, axes), 1e-30)
    return float(10 * np.log10(np.mean(e)))


def align_phase(w):
    """Remove the arbitrary phase of each eigenvector (..., subbands, ports):
    the first subband is rotated so its strongest port is real, every next
    subband to have a real positive inner product with the previous one.
    SGCS does not change; the vectors become smooth over frequency."""
    w = np.array(w, complex)
    flat = w.reshape(-1, w.shape[-2], w.shape[-1])
    k = np.argmax(np.abs(flat[:, 0]), -1)
    ph = flat[np.arange(len(flat)), 0, k]
    flat[:, 0] *= np.conj(ph / np.maximum(np.abs(ph), 1e-30))[:, None]
    for s in range(1, flat.shape[1]):
        ip = np.sum(np.conj(flat[:, s - 1]) * flat[:, s], -1)
        flat[:, s] *= np.conj(ip / np.maximum(np.abs(ip), 1e-30))[:, None]
    flat /= np.maximum(np.linalg.norm(flat, axis=-1, keepdims=True), 1e-30)
    return flat.reshape(w.shape)


def eigenvectors(h, rank: int = 1):
    """Dominant right singular vectors of h (..., rx, ports) -> (..., rank, ports)."""
    _, _, vh = np.linalg.svd(h, full_matrices=False)
    return np.conj(vh[..., :rank, :])


def subband_channel(H, subband_prb: int = 4):
    """Mean of the PRB channel over each subband: (..., PRB, rx, ports) -> (..., S, rx, ports)."""
    n = H.shape[-3]
    s = int(math.ceil(n / subband_prb))
    out = np.stack([H[..., i * subband_prb:min(n, (i + 1) * subband_prb), :, :].mean(-3) for i in range(s)], -3)
    return out


def layer1(ds):
    """Layer-1 eigenvectors (N, subbands, ports) from a CSI :class:`Dataset`,
    phase aligned, one row per UE and snapshot."""
    W = ds["W"][:, :, :, 0, :]
    return align_phase(W.reshape(-1, W.shape[-2], W.shape[-1]))


# --------------------------------------------------------------------------- #
# Rel-16 enhanced Type II codebook (TS 38.214 Sec. 5.2.2.2.5), rank 1
# --------------------------------------------------------------------------- #
def _port_grid(n1: int, n2: int):
    """(c, m, pol) of each port in the csi_dataset order: polarization fastest,
    then the N2 vertical ports, then the N1 columns."""
    idx = np.arange(2 * n1 * n2)
    pol = idx % 2
    m = (idx // 2) % n2
    c = idx // (2 * n2)
    return c, m, pol


def _beams(n1, n2, o1, o2, q1, q2):
    """The N1 N2 orthogonal DFT beams of group (q1, q2), as (N1 N2, ports of one polarization)."""
    c, m, pol = _port_grid(n1, n2)
    c, m = c[pol == 0], m[pol == 0]
    B = []
    for b1 in range(n1):
        for b2 in range(n2):
            l1, l2 = o1 * b1 + q1, o2 * b2 + q2
            B.append(np.exp(2j * np.pi * (c * l1 / (o1 * n1) + m * l2 / (o2 * n2))) / np.sqrt(n1 * n2))
    return np.array(B)


def _ncr(n, r):
    return math.comb(int(n), int(r)) if 0 <= r <= n else 1


def etype2_payload(param_combination: int, n_subbands: int, n1: int = 8, n2: int = 2, o1: int = 4, o2: int = 4,
                   k_nz: int | None = None) -> int:
    """PMI bits of one rank-1 report, from the index ranges of TS 38.214
    Sec. 5.2.2.2.5 (N3 <= 19, R = 1): i1,1 (log2 O1 O2), i1,2 (log2 C(N1 N2, L)),
    the number of non-zero coefficients (log2 K0), i1,6 (log2 C(N3 - 1, M - 1)),
    the bitmap i1,7 (2 L M), i1,8 (log2 K_NZ), i2,3 (4 bits) and 3 + 4 bits for
    each of the K_NZ - 1 reported amplitudes and phases."""
    L, p, beta = PARAM_COMBINATIONS[param_combination]
    M = int(math.ceil(p * n_subbands))
    k0 = int(math.ceil(beta * 2 * L * M))
    k_nz = k0 if k_nz is None else int(k_nz)
    lg = lambda x: int(math.ceil(math.log2(max(x, 1))))  # noqa: E731
    bits = lg(o1 * o2) + lg(_ncr(n1 * n2, L)) + lg(k0) + lg(_ncr(n_subbands - 1, M - 1)) + 2 * L * M
    bits += lg(k_nz) + 4 + 7 * (k_nz - 1)
    return int(bits)


def _quant_nearest_log(x, levels):
    """Nearest level in dB."""
    lx = np.log(np.maximum(x, 1e-12))[..., None]
    return levels[np.argmin(np.abs(lx - np.log(levels)), -1)]


def select_bases(w, L: int, M: int, n1: int = 8, n2: int = 2, o1: int = 4, o2: int = 4):
    """The spatial and delay bases of an enhanced Type II report: the beam group
    and the L orthogonal DFT beams with the most power over both polarizations,
    and the M DFT delay bases with the most power. Returns the beams (N, L,
    N1 N2), the delay-basis indices (N, M), the coefficients (N, 2, L, M) and
    the DFT matrix (S, S); eigenvectors ``w`` must be phase aligned."""
    N, S, P = w.shape
    _, _, pol = _port_grid(n1, n2)
    wp = np.stack([w[..., pol == 0], w[..., pol == 1]], 1)          # (N, 2, S, N1 N2)
    best = np.full(N, -1.0)
    sel_b = np.zeros((N, L, n1 * n2), complex)
    coef = np.zeros((N, 2, L, S), complex)
    for q1 in range(o1):
        for q2 in range(o2):
            B = _beams(n1, n2, o1, o2, q1, q2)                      # (N1 N2, N1 N2)
            c = np.einsum("bk,npsk->npbs", np.conj(B), wp)          # (N, 2, beams, S)
            pw = np.sum(np.abs(c) ** 2, (1, 3))                      # (N, beams)
            top = np.argsort(-pw, 1)[:, :L]
            tot = np.take_along_axis(pw, top, 1).sum(1)
            better = tot > best
            if better.any():
                best[better] = tot[better]
                sel_b[better] = B[top[better]]
                coef[better] = np.take_along_axis(c[better], top[better][:, None, :, None], 2)
    F = np.exp(-2j * np.pi * np.outer(np.arange(S), np.arange(S)) / S) / np.sqrt(S)   # columns = delay bases
    a = np.einsum("nplS,Sf->nplf", coef, np.conj(F))
    fpw = np.sum(np.abs(a) ** 2, (1, 2))
    ftop = np.argsort(-fpw, 1)[:, :M]
    a = np.take_along_axis(a, ftop[:, None, None, :], 3)                 # (N, 2, L, M)
    return sel_b, ftop, a, F


def reconstruct(sel_b, ftop, a, F, n1: int = 8, n2: int = 2):
    """Eigenvectors (N, S, ports) from beams, delay bases and coefficients (N, 2, L, M)."""
    N = len(a)
    S = F.shape[0]
    _, _, pol = _port_grid(n1, n2)
    Fm = np.take_along_axis(np.broadcast_to(F[None], (N, S, S)), ftop[:, None, :], 2)    # (N, S, M)
    c = np.einsum("nplm,nsm->npls", a, Fm)
    w = np.zeros((N, S, 2 * n1 * n2), complex)
    for pp in (0, 1):
        w[..., pol == pp] = np.einsum("nls,nlk->nsk", c[:, pp], sel_b)
    return w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-30)


def etype2(w, param_combination: int = 1, n1: int = 8, n2: int = 2, o1: int = 4, o2: int = 4):
    """Rank-1 enhanced Type II report of eigenvectors ``w`` (N, subbands, ports)
    and its reconstruction at the base station. Returns (w_hat, payload_bits).

    UE-side choices (not specified by 3GPP): the beam group (q1, q2) and the L
    beams with the most power over both polarizations; the M delay (FD) bases
    with the most power after projection; the K0 strongest coefficients; the
    quantizers pick the nearest level in dB, the phase the nearest of 16."""
    w = align_phase(np.asarray(w, complex))
    N, S, P = w.shape
    L, p, beta = PARAM_COMBINATIONS[param_combination]
    M = int(math.ceil(p * S))
    k0 = int(math.ceil(beta * 2 * L * M))
    _, _, pol = _port_grid(n1, n2)
    sel_b, ftop, a, F = select_bases(w, L, M, n1, n2, o1, o2)
    # K0 strongest coefficients
    flat = a.reshape(N, -1)
    order = np.argsort(-np.abs(flat), 1)
    keep = np.zeros_like(flat, bool)
    np.put_along_axis(keep, order[:, :k0], True, 1)
    strongest = order[:, 0]
    ref = flat[np.arange(N), strongest]
    flat = flat / ref[:, None]                                            # strongest -> 1
    q = np.zeros_like(flat)
    amp = np.abs(flat)
    pol_of = np.arange(flat.shape[1]) // (L * M)
    s_pol = pol_of[strongest]
    for n in range(N):
        for pp in (0, 1):
            m_ = (pol_of == pp) & keep[n]
            if not m_.any():
                continue
            if pp == s_pol[n]:
                pref = 1.0
            else:
                pref = float(_quant_nearest_log(np.array([amp[n, m_].max()]), REF_AMPLITUDES)[0])
            rel = amp[n, m_] / pref
            diff = _quant_nearest_log(rel, DIFF_AMPLITUDES)
            diff[rel < DIFF_AMPLITUDES[0] / 2] = 0.0        # zero is closer: leave out of the bitmap
            ph = np.round(np.angle(flat[n, m_]) / (2 * np.pi / 16)) * (2 * np.pi / 16)
            q[n, m_] = pref * diff * np.exp(1j * ph)
            keep[n, np.flatnonzero(m_)[diff == 0]] = False
    q[np.arange(N), strongest] = 1.0
    keep[np.arange(N), strongest] = True
    w_hat = reconstruct(sel_b, ftop, q.reshape(N, 2, L, M), F, n1, n2)
    k_nz = int(round(np.mean(keep.sum(1))))
    return w_hat, etype2_payload(param_combination, S, n1, n2, o1, o2, k_nz)


# --------------------------------------------------------------------------- #
# Small NumPy MLP (weights trained in PyTorch)
# --------------------------------------------------------------------------- #
def _act(x, kind):
    if kind == "relu":
        return np.maximum(x, 0)
    if kind == "gelu":
        return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))
    if kind == "sigmoid":
        return 1 / (1 + np.exp(-x))
    if kind == "tanh":
        return np.tanh(x)
    return x


class MLP:
    """Dense layers ``[(W, b, activation), ...]`` evaluated in NumPy (float32)."""

    def __init__(self, layers):
        self.layers = [(np.asarray(W, np.float32), np.asarray(b, np.float32), a) for W, b, a in layers]

    def __call__(self, x):
        x = np.asarray(x, np.float32)
        for W, b, a in self.layers:
            x = _act(x @ W + b, a)
        return x

    @property
    def n_params(self):
        return int(sum(W.size + b.size for W, b, _ in self.layers))

    def to_dict(self):
        enc = lambda a: base64.b64encode(np.asarray(a, np.float16).tobytes()).decode()  # noqa: E731
        return [dict(shape=list(W.shape), W=enc(W), b=enc(b), act=a) for W, b, a in self.layers]

    @classmethod
    def from_dict(cls, d):
        dec = lambda s, shp: np.frombuffer(base64.b64decode(s), np.float16).astype(np.float32).reshape(shp)  # noqa: E731
        return cls([(dec(e["W"], e["shape"]), dec(e["b"], [e["shape"][1]]), e["act"]) for e in d])

    @classmethod
    def from_torch(cls, seq, acts):
        lin = [m for m in seq if m.__class__.__name__ == "Linear"]
        return cls([(m.weight.detach().cpu().numpy().T, m.bias.detach().cpu().numpy(), a) for m, a in zip(lin, acts)])


def _torch_mlp(sizes, acts):
    import torch.nn as tnn
    mods = []
    for i in range(len(sizes) - 1):
        mods.append(tnn.Linear(sizes[i], sizes[i + 1]))
        a = acts[i]
        if a == "relu":
            mods.append(tnn.ReLU())
        elif a == "gelu":
            mods.append(tnn.GELU(approximate="tanh"))
        elif a == "sigmoid":
            mods.append(tnn.Sigmoid())
        elif a == "tanh":
            mods.append(tnn.Tanh())
    return tnn.Sequential(*mods)


def _c2r(w):
    """Complex (N, ...) -> real (N, 2 prod(...))."""
    w = np.asarray(w).reshape(len(w), -1)
    return np.concatenate([w.real, w.imag], 1).astype(np.float32)


def _r2c(x, shape):
    x = np.asarray(x)
    n = x.shape[1] // 2
    return (x[:, :n] + 1j * x[:, n:]).reshape((len(x),) + tuple(shape))


# --------------------------------------------------------------------------- #
# Two-sided CSI compression model
# --------------------------------------------------------------------------- #
def basis_bits(L: int, M: int, n_subbands: int, n1: int = 8, n2: int = 2, o1: int = 4, o2: int = 4,
               ordered: bool = True) -> int:
    """Bits that tell the base station the beams and delay bases: i1,1, i1,2 and i1,6
    of TS 38.214 Sec. 5.2.2.2.5 (N3 <= 19), which say which ones were chosen. With
    ``ordered`` (what :class:`CSICompressor` needs, because its coefficients come
    in power order) also the order of the L beams and the M delay bases,
    ceil(log2 L!) + ceil(log2 M!) bits."""
    lg = lambda x: int(math.ceil(math.log2(max(x, 1))))  # noqa: E731
    bits = lg(o1 * o2) + lg(_ncr(n1 * n2, L)) + lg(_ncr(n_subbands - 1, M - 1))
    if ordered:
        bits += lg(math.factorial(L)) + lg(math.factorial(M))
    return bits


def _coefficients(w, L, M):
    """Phase-aligned eigenvectors -> bases and coefficients normalised by the strongest one."""
    w = align_phase(np.asarray(w, complex))
    sb, ft, a, F = select_bases(w, L, M)
    f = a.reshape(len(a), -1)
    r = f[np.arange(len(f)), np.argmax(np.abs(f), 1)]
    return w, sb, ft, F, f / r[:, None]


class CSICompressor:
    """Two-sided CSI compression of layer-1 eigenvectors (subbands x ports).

    Like several company proposals in TR 38.843, the UE first finds the
    enhanced Type II bases (L beams, M delay bases), sorted by power. They are
    reported with :func:`basis_bits` (22 bits for L = 2, M = 3, 44 for L = 4, M = 7), which counts
    which bases were chosen and their order, since the decoder needs both.
    The network then compresses the 2 L M coefficients:
    the encoder (UE) maps them to ``n_latent`` values in [0, 1], each sent with
    ``bits`` bits, and the decoder (base station) maps the bits back to
    coefficients. Payload = basis bits + n_latent x bits."""

    def __init__(self, encoder: MLP, decoder: MLP, L: int = 4, M: int = 7, n_subbands: int = 14,
                 n_latent: int = 52, bits: int = 2, info=None):
        self.encoder, self.decoder = encoder, decoder
        self.L, self.M, self.n_subbands = int(L), int(M), int(n_subbands)
        self.n_latent, self.bits = int(n_latent), int(bits)
        self.info = info or {}

    @property
    def payload(self) -> int:
        return basis_bits(self.L, self.M, self.n_subbands) + self.n_latent * self.bits

    def encode(self, w):
        """Eigenvectors (N, subbands, ports) -> (bases, latent indices (N, n_latent))."""
        _, sb, ft, F, f = _coefficients(w, self.L, self.M)
        z = self.encoder(_c2r(f))
        q = 2 ** self.bits
        return (sb, ft, F), np.clip(np.floor(z * q), 0, q - 1).astype(np.int32)

    def decode(self, bases, idx):
        sb, ft, F = bases
        z = (np.asarray(idx, np.float32) + 0.5) / 2 ** self.bits
        a = _r2c(self.decoder(z), (2, self.L, self.M))
        return reconstruct(sb, ft, a, F)

    def __call__(self, w):
        bases, idx = self.encode(w)
        return self.decode(bases, idx)

    def to_dict(self):
        return dict(kind="propagon.CSICompressor", L=self.L, M=self.M, n_subbands=self.n_subbands,
                    n_latent=self.n_latent, bits=self.bits, info=self.info,
                    encoder=self.encoder.to_dict(), decoder=self.decoder.to_dict())

    @classmethod
    def from_dict(cls, d):
        return cls(MLP.from_dict(d["encoder"]), MLP.from_dict(d["decoder"]), d["L"], d["M"], d["n_subbands"],
                   d["n_latent"], d["bits"], d.get("info", {}))


def train_compressor(w_train, n_latent: int = 52, bits: int = 2, L: int = 4, M: int = 7, hidden: int = 256,
                     epochs: int = 100, batch: int = 256, lr: float = 2e-3, w_val=None, seed: int = 0,
                     log=None) -> CSICompressor:
    """Train a :class:`CSICompressor` on eigenvectors (N, subbands, ports): the
    normalised squared error of the coefficients, with the scalar quantizer
    trained by the straight-through estimator. Needs PyTorch."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    w_train = np.asarray(w_train)
    S = w_train.shape[1]
    *_, f = _coefficients(w_train, L, M)
    X = torch.tensor(_c2r(f))
    D = X.shape[1]
    acts_e, acts_d = ["gelu", "gelu", "sigmoid"], ["gelu", "gelu", None]
    enc = _torch_mlp([D, hidden, hidden, n_latent], acts_e)
    dec = _torch_mlp([n_latent, hidden, hidden, D], acts_d)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    steps = epochs * int(math.ceil(len(X) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    g = torch.Generator().manual_seed(seed)
    q = 2 ** int(bits)
    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        tot = 0.0
        for i in range(0, len(X), batch):
            x = X[perm[i:i + batch]]
            z = enc(x)
            zq = (torch.clamp(torch.floor(z * q), 0, q - 1) + 0.5) / q
            y = dec(z + (zq - z).detach())
            loss = ((y - x) ** 2).sum(1).mean() / (x ** 2).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(x)
        if log and (ep + 1) % max(1, epochs // 10) == 0:
            msg = f"epoch {ep + 1}/{epochs} coefficient NMSE {tot / len(X):.4f}"
            if w_val is not None:
                m = CSICompressor(MLP.from_torch(enc, acts_e), MLP.from_torch(dec, acts_d), L, M, S, n_latent, bits)
                msg += f"  val SGCS {np.mean(sgcs_subband(m(w_val), align_phase(w_val))):.3f}"
            log(msg)
    return CSICompressor(MLP.from_torch(enc, acts_e), MLP.from_torch(dec, acts_d), L, M, S, n_latent, bits,
                         info=dict(n_train=int(len(X)), epochs=epochs, hidden=hidden))


# --------------------------------------------------------------------------- #
# CSI prediction
# --------------------------------------------------------------------------- #
def to_beam_delay(w, n1: int = 8, n2: int = 2):
    """(N, S, ports) -> beam-delay domain (N, S, ports): unitary 2-D DFT over
    the N1 x N2 ports of each polarization and DFT over subbands."""
    w = np.asarray(w, complex)
    N, S, P = w.shape
    _, _, pol = _port_grid(n1, n2)
    out = np.empty_like(w)
    for pp in (0, 1):
        x = w[..., pol == pp].reshape(N, S, n1, n2)
        x = np.fft.fft(np.fft.fft(np.fft.fft(x, axis=2, norm="ortho"), axis=3, norm="ortho"), axis=1, norm="ortho")
        out[..., pol == pp] = x.reshape(N, S, n1 * n2)
    return out


def from_beam_delay(y, n1: int = 8, n2: int = 2):
    """Inverse of :func:`to_beam_delay`."""
    y = np.asarray(y, complex)
    N, S, P = y.shape
    _, _, pol = _port_grid(n1, n2)
    out = np.empty_like(y)
    for pp in (0, 1):
        x = y[..., pol == pp].reshape(N, S, n1, n2)
        x = np.fft.ifft(np.fft.ifft(np.fft.ifft(x, axis=1, norm="ortho"), axis=3, norm="ortho"), axis=2, norm="ortho")
        out[..., pol == pp] = x.reshape(N, S, n1 * n2)
    return out


def prediction_windows(ds, n_obs: int = 4, horizon: int = 1, subband_prb: int = 4):
    """Observation windows and targets from a ``purpose="prediction"`` CSI
    dataset: past (N, n_obs, S, rx, ports) subband channels and the channel
    ``horizon`` CSI periods after the last one (N, S, rx, ports)."""
    Hs = subband_channel(ds["H"], subband_prb)                      # (U, T, S, rx, P)
    U, T = Hs.shape[:2]
    past, fut = [], []
    for t0 in range(0, T - n_obs - horizon + 1):
        past.append(Hs[:, t0:t0 + n_obs])
        fut.append(Hs[:, t0 + n_obs - 1 + horizon])
    return np.concatenate(past), np.concatenate(fut)


def _bd(H):
    """Subband channel (N, ..., S, rx, P) -> beam-delay domain per rx antenna (N, ..., S, rx, P)."""
    sh = H.shape
    x = np.moveaxis(H, -2, -3).reshape(-1, sh[-3], sh[-1])             # (.. rx, S, P)
    y = to_beam_delay(x)
    return np.moveaxis(y.reshape(sh[:-3] + (sh[-2], sh[-3], sh[-1])), -3, -2)


def _bd_inv(Y):
    sh = Y.shape
    x = np.moveaxis(Y, -2, -3).reshape(-1, sh[-3], sh[-1])
    h = from_beam_delay(x)
    return np.moveaxis(h.reshape(sh[:-3] + (sh[-2], sh[-3], sh[-1])), -3, -2)


def predict_nearest(past):
    """Benchmark 1: the nearest historical CSI."""
    return past[:, -1]


def fit_wiener(past, fut):
    """Benchmark 2: one complex linear predictor, h(t + 1) = sum_k a_k h(t - k),
    shared by all channel coefficients, fitted by least squares (normalised per
    sample). Returns the coefficients a (n_obs,), oldest first."""
    n_obs = past.shape[1]
    sc = np.sqrt(np.mean(np.abs(past[:, -1]) ** 2, axis=tuple(range(1, past.ndim - 1)), keepdims=True))
    A = (past / sc[:, None]).reshape(len(past), n_obs, -1).transpose(0, 2, 1).reshape(-1, n_obs)
    y = (fut / sc).reshape(-1)
    a, *_ = np.linalg.lstsq(A, y, rcond=None)
    return a


def predict_wiener(past, a):
    return np.tensordot(past, np.asarray(a), axes=([1], [0]))


def _tap_features(X):
    """Per beam-delay tap: the older values relative to the newest one (rotation
    and scale free) and the tap's power relative to the strongest tap."""
    last = X[..., -1]
    rel = X[..., :-1] / np.where(np.abs(last) > 1e-30, last, 1e-30)[..., None]
    rel = np.clip(rel.real, -4, 4) + 1j * np.clip(rel.imag, -4, 4)
    p = np.abs(last) ** 2
    pmax = p.reshape(len(p), -1).max(1).reshape((len(p),) + (1,) * (p.ndim - 1))
    lp = np.log10(np.maximum(p / pmax, 1e-8))[..., None] / 4.0
    return np.concatenate([rel.real, rel.imag, lp], -1).astype(np.float32), last


class CSIPredictor:
    """Predicts the subband channel ``horizon`` CSI periods ahead from the last
    ``n_obs`` snapshots. The channel is moved to the beam-delay domain, where
    each tap holds few paths; a small network shared by all taps maps the tap's
    recent history (relative to its newest value) to its next value."""

    def __init__(self, net: MLP, n_obs: int = 4, horizon: int = 1, info=None):
        self.net, self.n_obs, self.horizon, self.info = net, int(n_obs), int(horizon), info or {}

    def __call__(self, past):
        X = np.moveaxis(_bd(np.asarray(past)), 1, -1)                 # (N, S, rx, P, n_obs)
        f, last = _tap_features(X)
        o = self.net(f.reshape(-1, f.shape[-1])).reshape(f.shape[:-1] + (2,))
        Y = last * (o[..., 0] + 1j * o[..., 1])
        return _bd_inv(Y)

    def to_dict(self):
        return dict(kind="propagon.CSIPredictor", n_obs=self.n_obs, horizon=self.horizon, info=self.info,
                    net=self.net.to_dict())

    @classmethod
    def from_dict(cls, d):
        return cls(MLP.from_dict(d["net"]), d["n_obs"], d.get("horizon", 1), d.get("info", {}))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def train_predictor(past, fut, hidden: int = 64, epochs: int = 20, batch: int = 8192, lr: float = 3e-3,
                    seed: int = 0, log=None, horizon: int = 1) -> CSIPredictor:
    """Train a :class:`CSIPredictor` on windows from :func:`prediction_windows`
    with the power-weighted squared error of each tap (the NMSE of the channel).
    Needs PyTorch."""
    import torch
    torch.manual_seed(seed)
    n_obs = past.shape[1]
    X = np.moveaxis(_bd(past), 1, -1)
    Yt = _bd(fut)
    f, last = _tap_features(X)
    sc = np.sqrt(np.mean(np.abs(last) ** 2, axis=tuple(range(1, last.ndim)), keepdims=True))
    F = torch.tensor(f.reshape(-1, f.shape[-1]))
    Lr = torch.tensor(np.stack([(last / sc).real, (last / sc).imag], -1).reshape(-1, 2).astype(np.float32))
    T = torch.tensor(np.stack([(Yt / sc).real, (Yt / sc).imag], -1).reshape(-1, 2).astype(np.float32))
    acts = ["gelu", "gelu", None]
    net = _torch_mlp([F.shape[1], hidden, hidden, 2], acts)
    with torch.no_grad():                               # start at "no change": output 1 + 0j
        net[-1].weight.mul_(0.01)
        net[-1].bias.copy_(torch.tensor([1.0, 0.0]))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps = epochs * int(math.ceil(len(F) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(F), generator=g)
        tot = 0.0
        for i in range(0, len(F), batch):
            j = perm[i:i + batch]
            o = net(F[j])
            lr_, t = Lr[j], T[j]
            pr = torch.stack([lr_[:, 0] * o[:, 0] - lr_[:, 1] * o[:, 1], lr_[:, 0] * o[:, 1] + lr_[:, 1] * o[:, 0]], 1)
            loss = ((pr - t) ** 2).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(j)
        if log:
            log(f"epoch {ep + 1}/{epochs} loss {tot / len(F):.5f}")
    return CSIPredictor(MLP.from_torch(net, acts), n_obs, horizon,
                        info=dict(n_windows=int(len(past)), epochs=epochs, hidden=hidden))


def score_prediction(pred, fut):
    """Mean layer-1 SGCS per subband and NMSE (dB) of a predicted subband channel."""
    w_hat = eigenvectors(pred, 1)[..., 0, :]
    w = eigenvectors(fut, 1)[..., 0, :]
    return dict(sgcs=float(np.mean(sgcs_subband(w_hat, w))), nmse_db=nmse_db(pred, fut))


# --------------------------------------------------------------------------- #
# Bundled models, evaluation and the TR 38.843 company results
# --------------------------------------------------------------------------- #
PAYLOAD_RANGES = {"X": (0, 80), "Y": (100, 140), "Z": (230, 10 ** 6)}   # bits, TR 38.843 workbooks


def csi_models(path=None) -> dict:
    """The bundled models (``data/csi_models.json``): compressors ``"X"``,
    ``"Y"`` and ``"Z"`` for the three payload ranges and the ``"predictor"``,
    trained by ``tools/train_csi.py`` on :func:`propagon.ai.csi_dataset` data
    (TR 38.843 Table 6.2.1-1 UMa assumptions at 2 GHz)."""
    d = json.loads(Path(path or DATA / "csi_models.json").read_text(encoding="utf-8"))
    out = {k: CSICompressor.from_dict(v) for k, v in d["compressors"].items()}
    out["predictor"] = CSIPredictor.from_dict(d["predictor"])
    out["info"] = d.get("info", {})
    return out


def evaluate_compression(w, models=None, param_combinations=range(1, 9)) -> dict:
    """SGCS against payload for the enhanced Type II codebook and the AI models
    on eigenvectors ``w`` (N, subbands, ports)."""
    models = models or {k: v for k, v in csi_models().items() if k in PAYLOAD_RANGES}
    w = align_phase(w)
    et = []
    for pc in param_combinations:
        wh, b = etype2(w, pc)
        et.append(dict(param_combination=int(pc), bits=int(b), sgcs=float(np.mean(sgcs_subband(wh, w)))))
    ai_ = []
    for k, m in models.items():
        ai_.append(dict(range=k, bits=int(m.payload), sgcs=float(np.mean(sgcs_subband(m(w), w)))))
    eb = np.array([e["bits"] for e in et])
    es = np.array([e["sgcs"] for e in et])
    o = np.argsort(eb)
    for a in ai_:            # codebook SGCS at the same payload (best codebook setting at or below it)
        ok = eb <= a["bits"]
        a["etype2_same_payload"] = float(es[ok].max()) if ok.any() else None
        a["gain"] = a["sgcs"] - a["etype2_same_payload"] if ok.any() else None
    return dict(etype2=[et[i] for i in o], ai=ai_, n=int(len(w)))


def evaluate_prediction(past, fut, predictor=None, wiener=None, speed_kmh=None) -> dict:
    """SGCS and NMSE of the nearest historical CSI, the Wiener predictor and the
    AI predictor. ``wiener``: predictor coefficients (see :func:`fit_wiener`);
    by default those stored with the bundled model for ``speed_kmh`` (it was
    fitted separately at 10, 30 and 60 km/h)."""
    predictor = predictor or csi_models()["predictor"]
    if wiener is None:
        table = predictor.info.get("wiener", {})
        if not table:
            raise ValueError("give wiener coefficients")
        key = min(table, key=lambda k: abs(float(k) - float(speed_kmh if speed_kmh is not None else 30.0)))
        wiener = table[key]
    a = np.asarray(wiener)
    if a.ndim == 2:
        a = a[:, 0] + 1j * a[:, 1]
    return dict(nearest=score_prediction(predict_nearest(past), fut),
                wiener=score_prediction(predict_wiener(past, a), fut),
                ai=score_prediction(predictor(past), fut))


def companies_38843() -> dict:
    """Company results of the TR 38.843 V19.0.0 CSI workbooks (see
    ``tools/extract_38843_csi.py``)."""
    return json.loads((DATA / "ai_csi_38843.json").read_text(encoding="utf-8"))


def _pct(x):
    x = np.asarray([v for v in x if v is not None], float)
    return None if not len(x) else dict(n=int(len(x)), p10=float(np.percentile(x, 10)), median=float(np.median(x)),
                                        p90=float(np.percentile(x, 90)), min=float(x.min()), max=float(x.max()))


def compare_38843(compression=None, prediction=None) -> dict:
    """Propagon's results next to the spread of the company results: for each
    payload range the codebook SGCS and the AI gain; for prediction, at each UE
    speed, benchmark-1 (nearest historical CSI) SGCS and the AI gain over it.
    ``compression`` is an :func:`evaluate_compression` result; ``prediction`` a
    dict speed_kmh -> :func:`evaluate_prediction` result."""
    c = companies_38843()
    out = dict(compression={}, prediction={})
    for k in PAYLOAD_RANGES:
        row = dict(companies_benchmark=_pct([r.get("bench_" + k) for r in c["compression"]]),
                   companies_gain=_pct([r.get("gain_" + k) for r in c["compression"]]))
        if compression is not None:
            lo, hi = PAYLOAD_RANGES[k]
            et = [e for e in compression["etype2"] if lo <= e["bits"] <= hi]
            a = [x for x in compression["ai"] if x["range"] == k]
            row["propagon_benchmark"] = max(e["sgcs"] for e in et) if et else None
            row["propagon_ai"] = a[0]["sgcs"] if a else None
            row["propagon_gain"] = a[0]["gain"] if a else None
            row["propagon_ai_bits"] = a[0]["bits"] if a else None
        out["compression"][k] = row
    pr = [r for r in c["prediction"] if r["sheet"].startswith(("FTP", "Full"))]
    for sp in sorted({r["speed_kmh"] for r in pr}):
        rr = [r for r in pr if r["speed_kmh"] == sp]
        row = dict(companies_benchmark1=_pct([r["bench1"] for r in rr]),
                   companies_gain=_pct([r.get("gain1") for r in rr]),
                   companies_benchmark2=_pct([r.get("bench2") for r in rr]))
        if prediction is not None and sp in prediction:
            p = prediction[sp]
            row.update(propagon_benchmark1=p["nearest"]["sgcs"], propagon_wiener=p["wiener"]["sgcs"],
                       propagon_ai=p["ai"]["sgcs"], propagon_gain=p["ai"]["sgcs"] - p["nearest"]["sgcs"])
        out["prediction"][float(sp)] = row
    return out
