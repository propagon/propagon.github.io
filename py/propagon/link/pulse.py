"""Pulse shaping, windows, resampling and spectra (Link 3.4).

Single-carrier signal processing on the last axis of NumPy arrays:

* pulses: :func:`rc_pulse` (raised cosine), :func:`rrc_pulse` (root raised cosine),
  :func:`sinc_pulse`, and :class:`Filter`, which holds any taps with an optional window and
  unit-energy normalisation and applies them by convolution (``"full"``, ``"same"`` or
  ``"valid"``), optionally conjugated (matched filter);
* windows: :func:`window` (``"hann"``, ``"hamming"``, ``"blackman"``, ``"kaiser"`` or custom
  coefficients), the periodic definitions ``w_n`` for ``0 <= n < N``;
* resampling: :func:`upsample` (``sps - 1`` zeros after every sample), :func:`downsample`
  (offset, step and an optional number of symbols);
* spectra: :func:`empirical_psd` (averaged squared unitary DFT over all leading axes),
  :func:`empirical_aclr` (out-of-band over in-band power) and :meth:`Filter.aclr` (the ACLR of
  i.i.d. symbols shaped by the filter), :func:`convolve`, unitary :func:`fft` / :func:`ifft`.

Times are in symbol durations ``T = 1``; a filter spanning ``span`` symbols at ``sps`` samples
per symbol has ``2 * (span * sps // 2) + 1`` taps (always odd, centred on ``t = 0``).

Example::

    import numpy as np
    from propagon.link import pulse

    rrc = pulse.Filter.rrc(span=16, sps=4, beta=0.22, window="hann")
    x = pulse.upsample(symbols, 4)                     # (..., n * 4)
    tx = rrc(x, "full")                                 # transmit pulse shaping
    rx = rrc(tx, "full", conjugate=True)                # matched filter
    y = pulse.downsample(rx, 4, offset=rrc.length - 1, n_symbols=symbols.shape[-1])
    f, p = pulse.empirical_psd(tx, oversampling=4)
    print(rrc.aclr(), pulse.empirical_aclr(tx, oversampling=4))
"""
from __future__ import annotations

import numpy as np

__all__ = ["Filter", "convolve", "downsample", "empirical_aclr", "empirical_psd", "fft", "ifft",
           "filter_length", "rc_pulse", "rrc_pulse", "sinc_pulse", "upsample", "window"]

_WINDOWS = ("hann", "hamming", "blackman", "kaiser")


def window(kind, n: int, beta: float = 8.0) -> np.ndarray:
    """Window of length ``n``: ``"hann"`` (sin^2(pi n / N)), ``"hamming"`` (a0 = 25/46),
    ``"blackman"`` (exact Blackman, 7938/18608, 9240/18608, 1430/18608), ``"kaiser"`` (shape
    ``beta``, symmetric) or an array of ``n`` custom coefficients."""
    if not isinstance(kind, str):
        w = np.asarray(kind)
        if w.shape[-1] != n:
            raise ValueError(f"custom window has {w.shape[-1]} coefficients, filter has {n}")
        return w
    k = np.arange(n)
    if kind == "hann":
        return np.sin(np.pi * k / n) ** 2
    if kind == "hamming":
        a0 = 25 / 46
        return a0 - (1 - a0) * np.cos(2 * np.pi * k / n)
    if kind == "blackman":
        a0, a1, a2 = 7938 / 18608, 9240 / 18608, 1430 / 18608
        return a0 - a1 * np.cos(2 * np.pi * k / n) + a2 * np.cos(4 * np.pi * k / n)
    if kind == "kaiser":
        return np.kaiser(n, beta)
    raise ValueError(f"window must be one of {_WINDOWS} or an array")


def filter_length(span: int, sps: int) -> int:
    """Taps of a filter spanning ``span`` symbols at ``sps`` samples per symbol (odd)."""
    if span <= 0 or sps <= 0:
        raise ValueError("span and sps must be positive")
    return 2 * (span * sps // 2) + 1


def _times(span, sps):
    L = filter_length(span, sps)
    return (np.arange(L) - L // 2) / sps


def rc_pulse(t, beta: float) -> np.ndarray:
    """Raised-cosine pulse at times ``t`` (in symbols), roll-off ``0 <= beta <= 1``."""
    if not 0 <= beta <= 1:
        raise ValueError("beta must be in [0, 1]")
    t = np.asarray(t, float)
    h = np.sinc(t)
    if beta == 0:
        return h
    d = 1 - (2 * beta * t) ** 2
    sing = np.abs(d) < 1e-12
    out = np.where(sing, np.pi / 4 * np.sinc(1 / (2 * beta)), h * np.cos(np.pi * beta * t) / np.where(sing, 1, d))
    return out


def rrc_pulse(t, beta: float) -> np.ndarray:
    """Root-raised-cosine pulse at times ``t`` (in symbols), roll-off ``0 < beta <= 1``
    (``beta = 0`` gives the sinc pulse)."""
    if not 0 <= beta <= 1:
        raise ValueError("beta must be in [0, 1]")
    t = np.asarray(t, float)
    if beta == 0:
        return np.sinc(t)
    out = np.empty_like(t)
    z = np.abs(t) < 1e-12
    q = np.abs(np.abs(t) - 1 / (4 * beta)) < 1e-12
    r = ~(z | q)
    tr = t[r]
    out[z] = 1 + beta * (4 / np.pi - 1)
    out[q] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
    out[r] = (np.sin(np.pi * tr * (1 - beta)) + 4 * beta * tr * np.cos(np.pi * tr * (1 + beta))) / \
        (np.pi * tr * (1 - (4 * beta * tr) ** 2))
    return out


def sinc_pulse(t) -> np.ndarray:
    """Sinc pulse ``sin(pi t) / (pi t)`` at times ``t`` (in symbols)."""
    return np.sinc(np.asarray(t, float))


def convolve(x, h, padding: str = "full", axis: int = -1) -> np.ndarray:
    """Convolve ``x`` along ``axis`` with the 1-D kernel ``h``; ``padding`` ``"full"`` (N + K - 1),
    ``"same"`` (N, centred on tap ``(K - 1) // 2`` for odd K, ``K // 2 - 1`` for even K) or
    ``"valid"`` (N - K + 1)."""
    x = np.moveaxis(np.asarray(x), axis, -1)
    h = np.asarray(h)
    N, K = x.shape[-1], h.shape[-1]
    if K > N:
        raise ValueError("the kernel must not be longer than the input")
    n = N + K - 1
    nfft = 1 << (n - 1).bit_length()
    cplx = np.iscomplexobj(x) or np.iscomplexobj(h)
    if cplx:
        y = np.fft.ifft(np.fft.fft(x, nfft) * np.fft.fft(h, nfft), nfft)[..., :n]
    else:
        y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)[..., :n]
    if padding == "full":
        pass
    elif padding == "same":
        a = (K - 1) // 2 if K % 2 else K // 2 - 1
        y = y[..., a:a + N]
    elif padding == "valid":
        y = y[..., K - 1:N]
    else:
        raise ValueError("padding must be 'full', 'same' or 'valid'")
    return np.moveaxis(y, -1, axis)


def fft(x, axis: int = -1) -> np.ndarray:
    """Unitary DFT along ``axis``."""
    return np.fft.fft(x, axis=axis, norm="ortho")


def ifft(x, axis: int = -1) -> np.ndarray:
    """Unitary inverse DFT along ``axis``."""
    return np.fft.ifft(x, axis=axis, norm="ortho")


def upsample(x, sps: int, axis: int = -1) -> np.ndarray:
    """Insert ``sps - 1`` zeros after every sample along ``axis``."""
    x = np.moveaxis(np.asarray(x), axis, -1)
    y = np.zeros(x.shape[:-1] + (x.shape[-1] * sps,), dtype=x.dtype)
    y[..., ::sps] = x
    return np.moveaxis(y, -1, axis)


def downsample(x, sps: int, offset: int = 0, n_symbols: int | None = None, axis: int = -1) -> np.ndarray:
    """Every ``sps``-th sample from ``offset`` along ``axis``, the first ``n_symbols`` of them."""
    x = np.moveaxis(np.asarray(x), axis, -1)[..., offset::sps]
    if n_symbols is not None:
        x = x[..., :n_symbols]
    return np.moveaxis(x, -1, axis)


def empirical_psd(x, oversampling: float = 1.0):
    """``(f, psd)``: the squared unitary DFT along the last axis averaged over the others,
    centred, with ``f`` from ``-oversampling / 2`` to ``oversampling / 2`` (symbol rate = 1)."""
    x = np.asarray(x)
    p = np.abs(fft(x)) ** 2
    if p.ndim > 1:
        p = p.reshape(-1, p.shape[-1]).mean(0)
    p = np.fft.fftshift(p)
    f = np.linspace(-0.5 * oversampling, 0.5 * oversampling, p.shape[-1])
    return f, p


def empirical_aclr(x, oversampling: float = 1.0, f_min: float = -0.5, f_max: float = 0.5) -> float:
    """Adjacent-channel leakage ratio (linear): power outside ``[f_min, f_max]`` over the power
    inside, from :func:`empirical_psd` (bins exactly on an edge count in neither)."""
    if oversampling <= 0 or f_min >= f_max:
        raise ValueError("need oversampling > 0 and f_min < f_max")
    f, p = empirical_psd(x, oversampling)
    inb, out = (f > f_min) & (f < f_max), (f < f_min) | (f > f_max)    # a bin on an edge counts in neither
    return float(p[out].sum() / p[inb].sum())


class Filter:
    """A pulse-shaping filter: ``taps`` (real or complex) at ``sps`` samples per symbol, an
    optional ``window`` (name or coefficients) and unit-energy normalisation.

    ``Filter.rc(span, sps, beta)``, ``Filter.rrc(span, sps, beta)`` and
    ``Filter.sinc(span, sps)`` build the standard pulses; ``Filter(taps, sps)`` any other.
    Calling it convolves the last axis (``padding`` as in :func:`convolve`, ``conjugate=True``
    for the matched filter of a complex pulse)."""

    def __init__(self, taps, sps: int, window=None, normalize: bool = True, span: int | None = None):
        self.taps = np.asarray(taps)
        self.sps = int(sps)
        self.window = window
        self.normalize = normalize
        self.span = span if span is not None else self.taps.shape[-1] // self.sps

    @classmethod
    def rc(cls, span: int, sps: int, beta: float, window=None, normalize: bool = True) -> "Filter":
        return cls(rc_pulse(_times(span, sps), beta), sps, window, normalize, span)

    @classmethod
    def rrc(cls, span: int, sps: int, beta: float, window=None, normalize: bool = True) -> "Filter":
        return cls(rrc_pulse(_times(span, sps), beta), sps, window, normalize, span)

    @classmethod
    def sinc(cls, span: int, sps: int, window=None, normalize: bool = True) -> "Filter":
        return cls(sinc_pulse(_times(span, sps)), sps, window, normalize, span)

    @property
    def length(self) -> int:
        return self.taps.shape[-1]

    @property
    def sampling_times(self) -> np.ndarray:
        """Tap times in symbol durations."""
        return (np.arange(self.length) - self.length // 2) / self.sps

    @property
    def coefficients(self) -> np.ndarray:
        """The taps after the window and the normalisation."""
        h = self.taps
        if self.window is not None:
            h = h * window(self.window, self.length)
        if self.normalize:
            h = h / np.sqrt(np.sum(np.abs(h) ** 2))
        return h

    def __call__(self, x, padding: str = "full", conjugate: bool = False, axis: int = -1) -> np.ndarray:
        h = self.coefficients
        if conjugate:
            h = np.conj(h)
        return convolve(x, h, padding, axis)

    def response(self, nfft: int = 1024):
        """``(f, H)``: frequency response from ``-sps / 2`` to ``sps / 2`` (symbol rate = 1)."""
        n = max(nfft, self.length)
        H = np.fft.fftshift(np.fft.fft(self.coefficients, n))
        return np.linspace(-self.sps / 2, self.sps / 2, n), H

    def aclr(self, f_min: float = -0.5, f_max: float = 0.5) -> float:
        """ACLR (linear) of i.i.d. unit-energy symbols shaped by this filter, in-band
        ``[f_min, f_max]`` (default the symbol rate, [-0.5, 0.5])."""
        h = self.coefficients
        n = max(1024, h.shape[-1])
        c = np.concatenate([h, np.zeros(n - h.shape[-1])]).astype(complex)
        return empirical_aclr(c, self.sps, f_min, f_max)

    def isi(self) -> float:
        """Residual inter-symbol interference power of this filter cascaded with its matched filter,
        relative to the main tap (0 for a Nyquist cascade with an infinite span)."""
        g = convolve(self.coefficients, np.conj(self.coefficients[::-1]), "full")
        c = g.shape[-1] // 2
        k = np.arange(c % self.sps, g.shape[-1], self.sps)
        side = k[k != c]
        return float(np.sum(np.abs(g[side]) ** 2) / np.abs(g[c]) ** 2)
