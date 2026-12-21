"""Compute backends for the heavy array stages (GPU acceleration).

The stochastic large-scale and cluster generation is cheap and stays in NumPy.
The expensive part of a wideband MIMO study is turning path coefficients into
frequency responses, impulse responses and range-Doppler maps: a
``(T, F, n_rx, n_tx, P)`` contraction. These run on the selected backend:

* ``"numpy"``  - default, CPU, no extra dependency.
* ``"torch"``  - PyTorch on CUDA, Apple MPS or CPU (``pip install propagon[torch]``).
* ``"cupy"``   - CuPy on CUDA (``pip install propagon[cupy]``).

Example::

    import propagon as pg
    pg.set_backend("torch", device="cuda", precision="single")
    H = ch.frequency_response(400e6, 3300)       # computed on the GPU, returned as NumPy
    with pg.use_backend("numpy"):
        H64 = ch.frequency_response(400e6, 3300)

Results are returned as NumPy arrays unless ``as_numpy=False`` is passed to the
calling method, in which case the backend's native array (``torch.Tensor`` or
``cupy.ndarray``) is returned and stays on the device.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np

_PRECISIONS = ("double", "single")


class _TorchToNumpy(dict):
    """torch dtype -> NumPy dtype (filled on first use, so torch stays optional)."""

    def __missing__(self, dt):
        import torch
        self.update({torch.float32: np.float32, torch.float64: np.float64,
                     torch.complex64: np.complex64, torch.complex128: np.complex128})
        return dict.__getitem__(self, dt)


_TORCH_NP = _TorchToNumpy()


@dataclass
class Backend:
    name: str = "numpy"
    device: str | None = None
    precision: str = "double"
    max_elements: int = 2**26   # complex elements per chunk of the output tensor

    # ------------------------------------------------------------------ #
    @property
    def xp(self):
        if self.name == "numpy":
            return np
        if self.name == "cupy":
            import cupy
            return cupy
        import torch
        return torch

    @property
    def cdtype(self):
        xp = self.xp
        return xp.complex128 if self.precision == "double" else xp.complex64

    @property
    def fdtype(self):
        xp = self.xp
        return xp.float64 if self.precision == "double" else xp.float32

    def asarray(self, a, complex_=False):
        dt = self.cdtype if complex_ else self.fdtype
        if self.name == "torch":
            import torch
            # convert on the host first: Apple MPS has no float64, so a float64
            # tensor cannot even be created there to be cast afterwards
            return torch.as_tensor(np.array(a, dtype=_TORCH_NP[dt], copy=True), device=self.device)
        if self.name == "cupy":
            import cupy
            with cupy.cuda.Device(int(self.device or 0)):
                return cupy.asarray(a, dtype=dt)
        return np.asarray(a, dtype=dt)

    def to_numpy(self, a):
        if self.name == "torch":
            return a.detach().cpu().numpy()
        if self.name == "cupy":
            return a.get()
        return a

    @property
    def phase_dtype(self):
        """Phases are formed in double precision (except on Apple MPS, which has
        no float64): a float32 phase of a few hundred radians would lose ~1e-5."""
        if self.name == "torch" and str(self.device).startswith("mps"):
            return self.xp.float32
        return self.xp.float64

    def asphase(self, a):
        if self.name == "torch":
            import torch
            return torch.as_tensor(np.array(a, dtype=_TORCH_NP[self.phase_dtype], copy=True), device=self.device)
        return self.xp.asarray(a, dtype=self.phase_dtype)

    def exp_j(self, phase):
        """exp(1j * phase) in the working complex precision."""
        if self.name == "torch":
            import torch
            return torch.polar(torch.ones_like(phase), phase).to(self.cdtype)
        return self.xp.exp(1j * phase).astype(self.cdtype, copy=False)

    def matmul(self, a, b):
        return a @ b

    def einsum(self, spec, *ops):
        return self.xp.einsum(spec, *ops)

    def concat(self, parts, axis=0):
        if self.name == "torch":
            import torch
            return torch.cat(parts, dim=axis)
        return self.xp.concatenate(parts, axis=axis)

    def synchronize(self):
        if self.name == "torch":
            import torch
            if self.device and str(self.device).startswith("cuda"):
                torch.cuda.synchronize()
        elif self.name == "cupy":
            import cupy
            cupy.cuda.Stream.null.synchronize()


_current = Backend()


def _default_device(name):
    if name == "torch":
        import torch
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    if name == "cupy":
        return "0"
    return None


def set_backend(name: str = "numpy", device: str | None = None, precision: str = "double",
                max_elements: int | None = None) -> Backend:
    """Select the compute backend for frequency-domain stages.

    ``device`` defaults to the best available one (CUDA, then Apple MPS, then
    CPU for torch). ``precision`` is ``"double"`` (complex128) or ``"single"``
    (complex64, about 2x faster on GPUs; relative error ~1e-6). Apple MPS only
    supports single precision. ``max_elements`` bounds the size of each
    output chunk to limit device memory.
    """
    global _current
    name = name.lower()
    if name not in ("numpy", "torch", "cupy"):
        raise ValueError("backend must be 'numpy', 'torch' or 'cupy'")
    if precision not in _PRECISIONS:
        raise ValueError(f"precision must be one of {_PRECISIONS}")
    if name == "torch":
        try:
            import torch  # noqa: F401
        except ImportError as e:  # pragma: no cover - depends on environment
            raise ImportError("PyTorch is not installed: pip install propagon[torch]") from e
    if name == "cupy":
        try:
            import cupy  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise ImportError("CuPy is not installed: pip install propagon[cupy]") from e
    device = device if device is not None else _default_device(name)
    if name == "torch" and str(device).startswith("mps") and precision == "double":
        precision = "single"
    _current = Backend(name, device, precision, max_elements or Backend.max_elements)
    return _current


def get_backend() -> Backend:
    """The active backend."""
    return _current


@contextlib.contextmanager
def use_backend(name: str = "numpy", **kw):
    """Context manager that selects a backend temporarily."""
    global _current
    old = _current
    set_backend(name, **kw)
    try:
        yield _current
    finally:
        _current = old


def available_backends() -> dict:
    """Which backends can be used here, with their devices."""
    out = {"numpy": ["cpu"]}
    try:
        import torch
        devs = ["cpu"]
        if torch.cuda.is_available():
            devs += [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            devs.append("mps")
        out["torch"] = devs
    except ImportError:
        pass
    try:
        import cupy
        n = cupy.cuda.runtime.getDeviceCount()
        if n:
            out["cupy"] = [str(i) for i in range(n)]
    except (ImportError, RuntimeError):  # not installed, or no CUDA driver
        out.pop("cupy", None)
    return out


# --------------------------------------------------------------------------- #
# Kernels
# --------------------------------------------------------------------------- #


def subcarrier_frequencies(bandwidth: float, n_subcarriers: int) -> np.ndarray:
    """Baseband subcarrier offsets centred on the carrier, in Hz."""
    return (np.arange(n_subcarriers) - n_subcarriers / 2) * bandwidth / n_subcarriers


def frequency_response(coeff, delays, freqs, backend: Backend | None = None, as_numpy=True):
    """``H[t, f, u, s] = sum_p coeff[t, u, s, p] exp(-j 2 pi f tau[t, p])``.

    ``coeff`` is ``(T, U, S, P)``; ``delays`` is ``(T, P)`` or ``(P,)``.
    Computed in chunks over T (and F if needed) so the output never exceeds
    ``backend.max_elements`` complex values per chunk.
    """
    be = backend or _current
    coeff = np.asarray(coeff)
    delays = np.asarray(delays, dtype=float)
    if delays.ndim == 1:
        delays = np.broadcast_to(delays, (coeff.shape[0], delays.size))
    T, U, S, P = coeff.shape
    freqs = np.asarray(freqs, dtype=float)
    F = freqs.size
    per_t = max(F * max(U * S, P), 1)
    tchunk = max(1, min(T, be.max_elements // per_t))
    fchunk = F if tchunk > 1 or F * max(U * S, P) <= be.max_elements else \
        max(1, be.max_elements // max(U * S, P))
    f_dev = be.asphase(freqs)
    two_pi = 2 * np.pi
    out_parts = []
    for t0 in range(0, T, tchunk):
        # (t, U, S, P) -> (t, P, U*S) so the contraction is a batched GEMM
        c = be.asarray(np.ascontiguousarray(
            coeff[t0:t0 + tchunk].reshape(-1, U * S, P).transpose(0, 2, 1)), complex_=True)
        tau = be.asphase(delays[t0:t0 + tchunk])
        fparts = []
        for f0 in range(0, F, fchunk):
            f = f_dev[f0:f0 + fchunk]
            ph = be.exp_j(-two_pi * f[None, :, None] * tau[:, None, :])     # (t, f, P)
            fparts.append(be.matmul(ph, c).reshape(ph.shape[0], ph.shape[1], U, S))
        h = fparts[0] if len(fparts) == 1 else be.concat(fparts, axis=1)
        out_parts.append(be.to_numpy(h) if as_numpy else h)
    if as_numpy:
        return out_parts[0] if len(out_parts) == 1 else np.concatenate(out_parts, axis=0)
    return out_parts[0] if len(out_parts) == 1 else be.concat(out_parts, axis=0)


def impulse_response(coeff, delays, sample_rate: float, n_taps: int,
                     backend: Backend | None = None, as_numpy=True):
    """Band-limited (sinc) tapped delay line ``(T, U, S, n_taps)``; ``delays``
    ``(T, P)`` are taken relative to each snapshot's first arrival."""
    be = backend or _current
    coeff = np.asarray(coeff)
    tau = np.asarray(delays, dtype=float)
    tau = tau - tau.min(axis=-1, keepdims=True)
    k = np.arange(n_taps)
    s = np.sinc(k[None, None, :] - tau[:, :, None] * sample_rate)   # (T, P, K)
    h = be.einsum("tusp,tpk->tusk", be.asarray(coeff, complex_=True), be.asarray(s, complex_=True))
    return be.to_numpy(h) if as_numpy else h


def batch_frequency_response(channels, bandwidth: float, n_subcarriers: int,
                             snapshot: int = 0, excess_delay: bool = True,
                             backend: Backend | None = None, as_numpy=True):
    """Frequency responses of many links at one snapshot in one device call.

    Links are zero-padded to the largest path count and stacked, giving
    ``(L, F, n_rx, n_tx)``. All links must share the antenna configuration.
    """
    chans = list(channels)
    if not chans:
        raise ValueError("no channels")
    P = max(c.coeff.shape[-1] for c in chans)
    U, S = chans[0].coeff.shape[1:3]
    co = np.zeros((len(chans), U, S, P), dtype=complex)
    de = np.zeros((len(chans), P))
    for i, c in enumerate(chans):
        if c.coeff.shape[1:3] != (U, S):
            raise ValueError("all links must have the same antenna configuration")
        n = c.coeff.shape[-1]
        co[i, ..., :n] = c.coeff[snapshot]
        t = c.delays[snapshot]
        de[i, :n] = t - t.min() if excess_delay else t
    return frequency_response(co, de, subcarrier_frequencies(bandwidth, n_subcarriers),
                              backend, as_numpy)
