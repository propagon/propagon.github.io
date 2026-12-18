"""Sensing waveforms: monostatic radar on communication frames (joint communication and sensing).

Powered by JuliaSpace LLC.

The transmitter of a :mod:`~propagon.link.waveforms` frame listens to its own echoes. It knows the
frame it sent, data included, so every waveform is also a radar signal. The receiver correlates
the echoes with the frame (``processing="matched"``, any waveform), or, for waveforms with a
cyclic prefix on every block (OFDM, DFT-s-OFDM, CP-OTFS), works block by block on the
subcarriers: ``"cyclic"`` multiplies by the conjugate of the sent subcarriers (the periodic
matched filter) and ``"reciprocal"`` divides by them (the OFDM radar of Sturm and Wiesbeck, free
of data sidelobes but with noise enhancement for QAM). A two-dimensional CFAR (ordered-statistic
by default, or cell-averaging) detects targets on the range-Doppler map, and each detection is
refined by maximum likelihood (delay, Doppler and, with a receive array, angle) and compared
with the Cramer-Rao bound of the same frame (:func:`sensing_crb`).

Echo model. A point target at range ``R`` (m), moving at range rate ``v`` (m/s, positive when it
moves away) and seen at angle ``theta`` from the broadside of a half-wavelength uniform linear
receive array, returns ``a exp(2j pi nu t) s(t - tau)`` with ``tau = 2 R / c`` and ``nu = -2 v fc
/ c``, times ``exp(j pi r sin(theta))`` on antenna ``r``. Delays are band-limited
(Hann-tapered sinc) shifts as in :meth:`~propagon.link.waveforms.DDPaths.taps`, and the Doppler
turns at the receive sample time. Range migration within a frame (``v T``, centimetres for a
millisecond) is neglected. ``|a|^2`` is the echo's SNR per sample and antenna for unit noise
variance (:func:`radar_snr_db` gives it from the radar equation). TR 38.901 Clause 7.9 ISAC
channels (:class:`propagon.isac.ISACChannel`) convert with :func:`isac_paths`.

Ranging sidelobes. For a frame ``x = V s`` of i.i.d. proper symbols (``E|s|^2 = 1``, ``E s^2 =
0``, kurtosis ``mu4 = E|s|^4``) the periodic autocorrelation at lag ``k`` summed over the frame's
blocks, ``r_k = x^H (I (x) J_k) x``, has (derived in :func:`ranging_sidelobes_theory`)::

    E|r_k|^2 = |tr A_k|^2 + ||A_k||_F^2 + (mu4 - 2) sum_i |(A_k)_ii|^2,   A_k = V^H (I (x) J_k) V.

Every OFDM sidelobe is ``(mu4 - 1) N`` (none at all for PSK), every single-carrier, AFDM (with
``2 N c1`` odd and ``N`` a power of two) and OCDM sidelobe is ``N``, and OTFS has OFDM's level at
lags that are multiples of ``n_sub`` and the single-carrier level elsewhere. So OFDM has the
lowest sidelobes for QAM and PSK (``mu4 < 2``) and single carrier for super-Gaussian symbols
(``mu4 > 2``), the result of Liu et al.

Sources:

* C. Sturm, W. Wiesbeck, "Waveform design and signal processing aspects for fusion of wireless
  communications and radar sensing", Proc. IEEE 99(7), 2011, pp. 1236-1259,
  doi:10.1109/JPROC.2011.2131110 (OFDM radar by spectral division; range and velocity
  resolution; the prefix-limited range).
* F. Liu, Y. Zhang, Y. Xiong, S. Li, W. Yuan, F. Gao, S. Jin, G. Caire, "CP-OFDM achieves the
  lowest average ranging sidelobe under QAM/PSK constellations", arXiv:2407.06691 (v3, 2025):
  Propositions 1 and 2, Theorems 1 and 2, Corollary 3.
* L. Gaudio, M. Kobayashi, G. Caire, G. Colavolpe, "On the effectiveness of OTFS for joint radar
  parameter estimation and communication", IEEE Trans. Wireless Commun. 19(9), 2020,
  pp. 5951-5965, doi:10.1109/TWC.2020.2998583 (maximum likelihood range and velocity estimation
  on data frames and its Cramer-Rao bound).
* H. M. Finn, R. S. Johnson, "Adaptive detection mode with threshold control as a function of
  spatially sampled clutter-level estimates", RCA Review 29(3), 1968, pp. 414-464 (cell-averaging
  CFAR); H. Rohling, "Radar CFAR thresholding in clutter and multiple target situations", IEEE
  Trans. Aerosp. Electron. Syst. 19(4), 1983, pp. 608-621 (ordered-statistic CFAR).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .waveforms import DDPaths, DFTsOFDM, Waveform, _hann_sinc

C = 299792458.0
BOLTZMANN = 1.380649e-23
T0 = 290.0
PROCESSING = ("matched", "cyclic", "reciprocal")


# ------------------------------------------------------------------------------------- targets
@dataclass
class RadarTarget:
    """A point target of a monostatic radar.

    ``range`` in m, ``velocity`` the range rate in m/s (positive: moving away), ``angle`` in degrees
    from the broadside of the receive array, ``snr_db`` the echo's SNR per sample and receive
    antenna (see :func:`radar_snr_db`) and ``phase`` in radians (``None``: uniform at random in
    every frame).
    """

    range: float
    velocity: float = 0.0
    angle: float = 0.0
    snr_db: float = 0.0
    phase: float | None = None

    @property
    def delay(self) -> float:
        """Round-trip delay ``2 R / c`` (s)."""
        return 2.0 * self.range / C

    def doppler(self, fc: float) -> float:
        """Doppler shift ``-2 v fc / c`` (Hz) at carrier ``fc``."""
        return -2.0 * self.velocity * fc / C


def radar_snr_db(range_m, rcs_dbsm: float = 0.0, fc: float = 28e9, bandwidth: float = 100e6,
                 tx_power_dbm: float = 30.0, gain_db: float = 0.0, noise_figure_db: float = 7.0,
                 loss_db: float = 0.0):
    """Echo SNR per sample (dB) from the radar equation.

    ``P_t G_t G_r lambda^2 sigma / ((4 pi)^3 R^4 L)`` over the noise ``k T0 F B`` of the sampled
    band ``B`` (the sample rate of a critically sampled frame). ``gain_db`` is the sum of the
    transmit and receive antenna gains, ``loss_db`` any further loss.
    """
    lam = C / float(fc)
    pr = (tx_power_dbm + gain_db + 20 * np.log10(lam) + rcs_dbsm - 30 * np.log10(4 * np.pi)
          - 40 * np.log10(np.asarray(range_m, float)) - loss_db)
    noise = 10 * np.log10(BOLTZMANN * T0 * float(bandwidth)) + 30 + noise_figure_db
    return pr - noise


def radar_paths(targets, fc: float, n_rx: int = 1, rng=None) -> DDPaths:
    """The echo paths of ``targets`` (:class:`RadarTarget`) as :class:`DDPaths` with ``n_rx``
    receive antennas (half-wavelength ULA). Every target draws a phase from ``rng`` (used when its
    ``phase`` is ``None``), so equal seeds give equal phases."""
    rng = np.random.default_rng(rng)
    tg = list(targets)
    r = np.arange(int(n_rx))
    g = np.zeros((int(n_rx), len(tg)), complex)
    for p, t in enumerate(tg):
        draw = rng.uniform(0.0, 2 * np.pi)
        ph = draw if t.phase is None else float(t.phase)
        u = np.sin(np.deg2rad(t.angle))
        g[:, p] = 10 ** (t.snr_db / 20) * np.exp(1j * (ph + np.pi * r * u))
    return DDPaths(g, [t.delay for t in tg], [t.doppler(fc) for t in tg])


def isac_paths(channel, tx_weights=None, rx_weights=None, snapshot: int = 0,
               tx_power_dbm: float | None = None, noise_dbm: float | None = None, background: bool = True):
    """A TR 38.901 ISAC channel (:class:`propagon.isac.ISACChannel`) as delay-Doppler paths.

    Returns ``(paths, component)``: :class:`DDPaths` with the gains of ``snapshot`` referred to
    ``t = 0`` (transmit ports combined with ``tx_weights``, needed with more than one; receive
    ports combined with ``rx_weights`` into one, or kept as receive antennas), the channel's
    absolute delays and Dopplers, and each path's target index (``-1`` for the
    background; ``background=False`` drops those paths). With ``tx_power_dbm`` and ``noise_dbm``
    (noise power of the sampled band) the gains are in SNR units, ready for :func:`radar_echo` with
    ``n0 = 1``. Angles are estimated for a half-wavelength ULA: give the receiver a matching array.
    """
    coeff = np.asarray(channel.coeff)[snapshot]                            # (n_rx, n_tx, P)
    U = coeff.shape[1]
    if tx_weights is None:
        if U != 1:
            raise ValueError(f"the channel has {U} transmit antennas: give tx_weights")
        w = np.ones(1)
    else:
        w = np.asarray(tx_weights, complex).ravel()
    g = np.einsum("rup,u->rp", coeff, w)
    if rx_weights is not None:
        g = np.asarray(rx_weights, complex).ravel()[None] @ g                 # (1, P)
    fd = np.asarray(channel.doppler, float)
    t0 = float(np.asarray(channel.times, float).ravel()[snapshot])
    g = g * np.exp(-2j * np.pi * fd * t0)[None]
    if (tx_power_dbm is None) != (noise_dbm is None):
        raise ValueError("give both tx_power_dbm and noise_dbm, or neither")
    if tx_power_dbm is not None:
        g = g * 10 ** ((tx_power_dbm - noise_dbm) / 20)
    comp = np.asarray(channel.component).ravel()
    keep = np.ones(comp.size, bool) if background else comp >= 0
    return DDPaths(g[:, keep], np.asarray(channel.delays, float)[keep], fd[keep]), comp[keep]


def thermal_noise_dbm(bandwidth: float, noise_figure_db: float = 7.0) -> float:
    """Thermal noise power ``k T0 B`` plus the noise figure (dBm)."""
    return float(10 * np.log10(BOLTZMANN * T0 * float(bandwidth)) + 30 + noise_figure_db)


def sensing_resolution(waveform: Waveform, fc: float | None = None) -> dict:
    """Range and velocity resolution and spans of a frame.

    ``range_resolution`` ``c / (2 fs)``; ``prefix_range`` ``c T_cp / 2``, the farthest echo that
    stays inside a block's prefix (the reach of the cyclic and reciprocal processing);
    ``block_range`` ``c / (2 scs)``, the unambiguous range of one block; ``doppler_resolution`` ``1
    / T`` of the frame and ``max_doppler`` ``+-fs / (2 (n_sub + n_cp))`` of the block (chunk) rate;
    with ``fc`` the velocities ``c nu / (2 fc)``.
    """
    fs = waveform.sample_rate
    out = {"range_resolution": C / (2 * fs), "prefix_range": C * waveform.n_cp / (2 * fs),
           "block_range": C * waveform.n_sub / (2 * fs), "doppler_resolution": 1.0 / waveform.duration,
           "max_doppler": fs / (2 * (waveform.n_sub + waveform.n_cp))}
    if fc is not None:
        out["velocity_resolution"] = C * out["doppler_resolution"] / (2 * fc)
        out["max_velocity"] = C * out["max_doppler"] / (2 * fc)
    return out


# --------------------------------------------------------------------------------------- echoes
def _hann_sinc_d(x, guard: int):
    """Derivative in ``x`` of :func:`~propagon.link.waveforms._hann_sinc` (``guard > 0``)."""
    x = np.asarray(x, float)
    a = np.pi / (guard + 1)
    inside = np.abs(x) <= guard
    w = np.where(inside, 0.5 * (1 + np.cos(a * x)), 0.0)
    dw = np.where(inside, -0.5 * a * np.sin(a * x), 0.0)
    small = np.abs(x) < 1e-6
    xs = np.where(small, 1.0, x)
    ds = np.where(small, -(np.pi ** 2) * x / 3, (np.cos(np.pi * xs) - np.sinc(xs)) / xs)
    return ds * w + np.sinc(x) * dw


def _delayed(s, d: float, n_out: int, guard: int = 16, deriv: int = 0) -> np.ndarray:
    """``s`` delayed by ``d`` samples on ``n_out`` output samples, or (``deriv=1``) its derivative
    in ``d``: ``y[n] = sum_m s[m] h(n - m - d)`` with the Hann-tapered sinc ``h`` of ``guard``."""
    q = math.floor(d)
    f = d - q
    out = np.zeros(n_out, complex)
    if deriv == 0 and (f < 1e-9 or f > 1 - 1e-9):
        q += int(f > 0.5)
        lo, hi = max(q, 0), min(q + s.size, n_out)
        if hi > lo:
            out[lo:hi] = s[lo - q:hi - q]
        return out
    k = np.arange(-guard, guard + 2)
    h = _hann_sinc(k - f, guard) if deriv == 0 else -_hann_sinc_d(k - f, guard)
    full = np.convolve(s, h)                                   # full[i] = sum_j h[j] s[i - j]
    off = guard - q                                            # y[n] = full[n + off]
    lo, hi = max(0, -off), min(n_out, full.size - off)
    if hi > lo:
        out[lo:hi] = full[lo + off:hi + off]
    return out


def _convolve(a, b) -> np.ndarray:
    """Full linear convolution, by FFT for long filters."""
    if min(a.size, b.size) <= 64:
        return np.convolve(a, b)
    n = a.size + b.size - 1
    nf = 1 << math.ceil(math.log2(n))
    return np.fft.ifft(np.fft.fft(a, nf) * np.fft.fft(b, nf))[:n]


def radar_echo(waveform: Waveform, s, paths: DDPaths, n0: float = 1.0, rng=None, n_out: int | None = None,
         guard: int = 16, start_time: float = 0.0) -> np.ndarray:
    """Received echo ``(n_rx, n_out)`` of frame samples ``s`` over delay-Doppler ``paths``.

    The receive window starts with the frame and lasts ``n_out`` samples (default: until the
    latest echo has ended), so echoes later than the prefix are kept. ``n0`` is the complex
    noise variance per sample (0: no noise).
    """
    fs = waveform.sample_rate
    s = np.asarray(s, complex).ravel()
    d = np.asarray(paths.delay, float) * fs
    if d.size and d.min() < -1e-9:
        raise ValueError("echo delays cannot be negative")
    if n_out is None:
        n_out = s.size + (int(np.ceil(d.max() - 1e-9)) if d.size else 0) + guard + 1
    t = start_time + np.arange(n_out) / fs
    y = np.zeros((paths.n_rx, n_out), complex)
    nu = np.asarray(paths.doppler, float)
    for v in np.unique(nu):
        idx = np.flatnonzero(nu == v)
        rot = np.exp(2j * np.pi * v * t)
        if idx.size == 1:
            p = idx[0]
            y += paths.gain[:, p, None] * (_delayed(s, d[p], n_out, guard) * rot)[None]
            continue
        # paths with one Doppler (a static background, say) share one filter per antenna
        lo = int(np.floor(d[idx].min())) - guard
        taps = _hann_sinc(np.arange(lo, int(np.ceil(d[idx].max())) + guard + 2)[:, None] - d[idx][None], guard)
        F = paths.gain[:, idx] @ taps.T                                    # (n_rx, L)
        for r in range(paths.n_rx):
            full = _convolve(s, F[r])                                      # full[i] = sum_l F[l] s[i - l]
            lo_o, hi_o = max(0, lo), min(n_out, lo + full.size)
            if hi_o > lo_o:
                y[r, lo_o:hi_o] += full[lo_o - lo:hi_o - lo] * rot[lo_o:hi_o]
    if n0 > 0:
        rng = np.random.default_rng(rng)
        y += np.sqrt(n0 / 2) * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
    return y


def remove_static(waveform: Waveform, s, r, max_range: float | None = None, guard: int = 16):
    """Subtract the static echoes (zero Doppler) from received samples ``r (n_rx, n)``.

    The radar knows its frame, so the static scene is a least-squares filter ``h`` (lags ``-guard``
    to the end of ``max_range``, default ``c / (2 scs)``, plus ``guard``: the delay kernel's
    reach) with ``r = s * h``: ``(A^H A) h = A^H r`` with the Toeplitz autocorrelation of ``s``.
    Unlike a notch on the map this cancels the static echoes' data sidelobes too, for any
    waveform; a moving target keeps all but the zero-Doppler part of its echo (``sinc(nu T)^2``
    of its power). Returns ``(r_clean, h)``, ``h[:, j]`` at lag ``j - guard``.
    """
    fs = waveform.sample_rate
    s = np.asarray(s, complex).ravel()
    r = np.atleast_2d(np.asarray(r, complex))
    G = int(guard)
    L = (waveform.n_sub if max_range is None else int(np.ceil(2 * max_range / C * fs)) + 1) + 2 * G + 1
    n = max(r.shape[1] + G, s.size + L - 1)                  # the received samples, G later
    nf = 1 << math.ceil(math.log2(n + L))
    Sf = np.fft.fft(s, nf)
    rho = np.fft.ifft(np.abs(Sf) ** 2)                                     # rho[k] = sum s[m+k] s*[m]
    i = np.arange(L)
    A = rho[(i[:, None] - i[None, :]) % nf]
    rp = np.zeros((r.shape[0], n), complex)
    rp[:, G:G + r.shape[1]] = r
    b = np.fft.ifft(np.fft.fft(rp, nf, axis=-1) * np.conj(Sf)[None], axis=-1)[:, :L]
    h = np.linalg.solve(A + 1e-12 * np.real(A[0, 0]) * np.eye(L), b.T).T  # (n_rx, L)
    static = np.fft.ifft(np.fft.fft(h, nf, axis=-1) * Sf[None], axis=-1)[:, G:G + r.shape[1]]
    return r - static, h


# ----------------------------------------------------------------------------- range-Doppler maps
@dataclass
class RangeDopplerMap:
    """A range-Doppler map: ``values (n_rx, K, L)`` per receive antenna at Doppler ``doppler (K,)``
    Hz and delay ``delay (L,)`` s. ``noise`` is the noise variance of one cell of one antenna."""

    values: np.ndarray
    delay: np.ndarray
    doppler: np.ndarray
    noise: float
    processing: str
    fc: float | None = None
    oversample: tuple = (1, 1)                 # (Doppler, range) cells per natural bin

    @property
    def n_rx(self) -> int:
        return self.values.shape[0]

    @property
    def power(self) -> np.ndarray:
        """Power summed over the receive antennas ``(K, L)`` (non-coherent)."""
        return np.sum(np.abs(self.values) ** 2, axis=0)

    @property
    def snr_db(self) -> np.ndarray:
        """Each cell's power over the noise power (0 dB: the noise floor)."""
        return 10 * np.log10(np.maximum(self.power / (self.n_rx * self.noise), 1e-30))

    @property
    def range(self) -> np.ndarray:
        return C * self.delay / 2

    @property
    def velocity(self) -> np.ndarray:
        if self.fc is None:
            raise ValueError("the map has no carrier frequency (fc) for velocities")
        return -C * self.doppler / (2 * self.fc)


def _freq_window(n: int, hann: bool) -> np.ndarray:
    """Hann taper over the FFT bins of the sampled band (1 at DC), or ones."""
    if not hann:
        return np.ones(n)
    return np.cos(np.pi * np.fft.fftfreq(n)) ** 2


def _slow_window(n: int, hann: bool) -> np.ndarray:
    if not hann:
        return np.ones(n)
    return np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2


def _lag_ifft(G, ov: int) -> np.ndarray:
    """Inverse FFT of spectra ``G`` (last axis), interpolated ``ov`` times by zero padding."""
    if ov == 1:
        return np.fft.ifft(G, axis=-1)
    n = G.shape[-1]
    h = n // 2
    Z = np.zeros(G.shape[:-1] + (n * ov,), complex)
    Z[..., :h] = G[..., :h]
    Z[..., n * ov - (n - h):] = G[..., h:]
    return np.fft.ifft(Z, axis=-1) * ov


def _cyclic_blocks(w: Waveform) -> tuple[int, int]:
    """``(blocks, block length)`` of the frame's cyclic structure: one block per prefix."""
    return (w.n_blocks, w._block) if w._per_block else (1, w.n_core)


def range_doppler(waveform: Waveform, s, r, processing: str = "matched", n0: float = 1.0,
                  max_range: float | None = None, n_doppler: int | None = None, oversample: int = 1,
                  window: str | None = "hann", fc: float | None = None, chunk: int | None = None,
                  mti: bool = False) -> RangeDopplerMap:
    """Range-Doppler map of the received echo ``r (n_rx, n)`` of frame samples ``s``.

    ``processing``:

    * ``"matched"`` (any waveform): fast-time / slow-time matched filter. The frame is cut into
      chunks of ``chunk`` samples (default ``n_sub + n_cp``, one OFDM symbol); each chunk is
      correlated with the received samples over ``max_range`` (default ``c / (2 scs)``, i.e.
      ``n_sub`` lags), and an FFT across chunks resolves Doppler (the Doppler phase is taken as
      constant within a chunk). Echoes may be later than the prefix.
    * ``"cyclic"`` (one prefix per block: OFDM, DFT-s-OFDM, CP-OTFS): each block's subcarriers
      times the conjugate of the sent ones, an inverse FFT (range) and an FFT across blocks
      (Doppler): the periodic matched filter, exact while echoes stay inside the prefix.
    * ``"reciprocal"``: the same with division by the sent subcarriers (no data sidelobes; QAM
      raises the noise by ``E[1/|X|^2]``).

    ``window="hann"`` tapers frequency (range) and slow time (Doppler); ``oversample`` interpolates
    range by zero padding and ``n_doppler`` (default: one bin per chunk or block) pads Doppler.
    ``n0`` is the noise variance of the samples, for :attr:`RangeDopplerMap.noise`. ``mti=True``
    removes static clutter: the mean over chunks (blocks) of every range cell is subtracted before
    the Doppler FFT, a notch at zero Doppler (it cancels static echoes only where they repeat
    exactly from block to block: with the reciprocal filter, or with constant-modulus spectra).
    """
    if processing not in PROCESSING:
        raise ValueError(f"processing must be one of {PROCESSING}")
    fs = waveform.sample_rate
    s = np.asarray(s, complex).ravel()
    r = np.atleast_2d(np.asarray(r, complex))
    R = r.shape[0]
    ov = max(1, int(oversample))
    hann = window not in (None, "none", "rect")
    if processing == "matched":
        Lc = waveform.n_sub + waveform.n_cp if chunk is None else int(chunk)
        n_lag = waveform.n_sub if max_range is None else int(np.ceil(2 * max_range / C * fs)) + 1
        Q = -(-s.size // Lc)
        W = Lc + n_lag - 1
        Nf = 1 << math.ceil(math.log2(W))
        ref = np.zeros(Q * Lc, complex)
        ref[:s.size] = s
        ref = ref.reshape(Q, Lc)
        need = (Q - 1) * Lc + W
        rp = np.zeros((R, max(need, r.shape[1])), complex)
        rp[:, :r.shape[1]] = r
        idx = (np.arange(Q) * Lc)[:, None] + np.arange(W)[None, :]
        FS = np.fft.fft(ref, Nf, axis=-1)
        FY = np.fft.fft(rp[:, idx], Nf, axis=-1)                          # (R, Q, Nf)
        Wf = _freq_window(Nf, hann)
        c = _lag_ifft(FY * (np.conj(FS) * Wf)[None], ov)[..., :n_lag * ov]
        noise_slow = n0 * np.sum(np.abs(FS) ** 2 * Wf ** 2, axis=-1) / Nf
        t_slow = Lc / fs
    else:
        if not waveform._per_block:
            raise ValueError(f"{waveform.name} has one prefix per frame: use processing='matched'")
        M, B = _cyclic_blocks(waveform)
        core = waveform.layout()[0]
        if r.shape[1] <= core.max():
            r = np.concatenate([r, np.zeros((R, core.max() + 1 - r.shape[1]), complex)], axis=1)
        X = np.fft.fft(s[core].reshape(M, B), axis=-1)
        Y = np.fft.fft(r[:, core].reshape(R, M, B), axis=-1)
        Wf = _freq_window(B, hann)
        if processing == "cyclic":
            F = np.conj(X)
        else:
            mag2 = np.abs(X) ** 2
            ok = mag2 > 1e-12 * max(float(np.mean(mag2)), 1e-300)
            F = np.where(ok, 1.0 / np.where(ok, X, 1.0), 0.0)
        n_lag = B if max_range is None else min(B, int(np.ceil(2 * max_range / C * fs)) + 1)
        c = _lag_ifft(Y * (F * Wf)[None], ov)[..., :n_lag * ov]
        noise_slow = n0 * np.sum(np.abs(F) ** 2 * Wf ** 2, axis=-1) / B
        t_slow = (B + waveform.n_cp) / fs
    Q = c.shape[1]
    if mti:
        c = c - np.mean(c, axis=1, keepdims=True)
    wq = _slow_window(Q, hann)
    K = max(Q, int(n_doppler or Q))
    vals = np.fft.fftshift(np.fft.fft(c * wq[None, :, None], K, axis=1), axes=1)
    dopp = np.fft.fftshift(np.fft.fftfreq(K, t_slow))
    noise = float(np.sum(wq ** 2 * noise_slow))
    return RangeDopplerMap(values=vals, delay=np.arange(n_lag * ov) / (ov * fs), doppler=dopp,
                           noise=noise, processing=processing, fc=fc, oversample=(K / Q, ov))


# ------------------------------------------------------------------------------------- detection
def cfar_factor(p_fa: float, n_train: int, n_rx: int = 1) -> float:
    """Cell-averaging threshold factor ``T`` on the sum of ``n_train`` training cells for
    false-alarm probability ``p_fa``: a cell is a detection if it exceeds ``T`` times that sum.

    Cells are independent sums of ``n_rx`` exponential (square-law) noise powers, so with ``S``
    the training sum ``P_fa = sum_{k < n_rx} C(N n_rx + k - 1, k) T^k / (1 + T)^(N n_rx + k)``
    (``(1 + T)^-N`` for one antenna, the classic cell-averaging CFAR).
    """
    N, Rx = int(n_train), int(n_rx)
    if N < 1:
        return math.inf
    if Rx == 1:
        return p_fa ** (-1.0 / N) - 1.0
    NR = N * Rx
    lc = [math.lgamma(NR + k) - math.lgamma(k + 1) - math.lgamma(NR) for k in range(Rx)]

    def pfa(T):
        return sum(math.exp(lc[k] + k * math.log(T) - (NR + k) * math.log1p(T)) for k in range(Rx))
    return _bisect_log(pfa, p_fa)


def _bisect_log(pfa, target: float, lo: float = 1e-9, hi: float = 1e9) -> float:
    """``T`` with ``pfa(T) = target`` for a decreasing ``pfa`` (bisection in log T)."""
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if pfa(mid) > target:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-12:
            break
    return math.sqrt(lo * hi)


def _gamma_q(R: int, x):
    """Regularised upper incomplete gamma ``Q(R, x)`` for integer ``R``."""
    x = np.asarray(x, float)
    term = np.exp(-x)
    out = term.copy()
    for j in range(1, R):
        term = term * x / j
        out = out + term
    return out


_OS_CACHE: dict = {}


def os_cfar_factor(p_fa: float, n_train: int, rank: int, n_rx: int = 1) -> float:
    """Ordered-statistic threshold factor ``T``: a cell is a detection if it exceeds ``T`` times the
    ``rank``-th smallest of its ``n_train`` training cells.

    For one antenna (exponential cells) ``P_fa = prod_{i < k} (N - i) / (N - i + T)`` (Rohling);
    for ``n_rx`` antennas (gamma cells) the false-alarm probability is integrated numerically over
    the density of the order statistic.
    """
    N, k, Rx = int(n_train), int(rank), int(n_rx)
    if N < 1 or not 1 <= k <= N:
        return math.inf
    key = (p_fa, N, k, Rx)
    if key in _OS_CACHE:
        return _OS_CACHE[key]
    if Rx == 1:
        def pfa(T):
            return math.exp(sum(math.log(N - i) - math.log(N - i + T) for i in range(k)))
    else:
        y = np.geomspace(1e-6 * Rx, 60.0 * Rx, 6000)
        Q = np.clip(_gamma_q(Rx, y), 1e-300, 1.0)
        F = np.clip(1.0 - Q, 1e-300, 1.0)
        logf = (Rx - 1) * np.log(y) - y - math.lgamma(Rx)
        logc = math.log(k) + math.lgamma(N + 1) - math.lgamma(k + 1) - math.lgamma(N - k + 1)
        dens = np.exp(logc + (k - 1) * np.log(F) + (N - k) * np.log(Q) + logf)

        def pfa(T):
            return float(np.trapezoid(dens * _gamma_q(Rx, T * y), y)) if hasattr(np, "trapezoid") \
                else float(np.trapz(dens * _gamma_q(Rx, T * y), y))
    T = _bisect_log(pfa, p_fa, 1e-6, 1e6)
    _OS_CACHE[key] = T
    return T


def cfar(power, p_fa: float = 1e-5, guard=(2, 2), train=(4, 8), n_rx: int = 1, method: str = "os",
         rank: float = 0.75):
    """Two-dimensional CFAR on a power map ``(K Doppler, L range)``.

    The training cells are a ring around each cell: ``train`` cells beyond ``guard`` cells in
    Doppler (wrapping around) and in range (fewer at the edges). ``method="os"`` (default) takes
    the ``rank`` quantile of the training cells (ordered-statistic CFAR, robust to other targets
    among the training cells), ``"ca"`` their mean (cell-averaging CFAR). Returns the detection
    mask and the threshold map.
    """
    P = np.asarray(power, float)
    K, L = P.shape
    gk, gl = int(guard[0]), int(guard[1])
    ek, el = gk + int(train[0]), gl + int(train[1])
    if method not in ("os", "ca"):
        raise ValueError("method must be 'os' or 'ca'")
    if method == "ca":
        kk = np.arange(-ek, K + ek) % K
        Pp = np.zeros((K + 2 * ek, L + 2 * el))
        Pp[:, el:el + L] = P[kk]
        Op = np.zeros_like(Pp)
        Op[:, el:el + L] = 1.0

        def box(A, hk, hl):
            S = np.zeros((A.shape[0] + 1, A.shape[1] + 1))
            S[1:, 1:] = A.cumsum(0).cumsum(1)
            k0 = np.arange(K) + ek - hk
            k1 = k0 + 2 * hk + 1
            l0 = np.arange(L) + el - hl
            l1 = l0 + 2 * hl + 1
            return S[k1][:, l1] - S[k0][:, l1] - S[k1][:, l0] + S[k0][:, l0]

        tot = box(Pp, ek, el) - box(Pp, gk, gl)
        cnt = np.rint(box(Op, ek, el) - box(Op, gk, gl)).astype(int)
        T = np.empty((K, L))
        for n in np.unique(cnt):
            T[cnt == n] = cfar_factor(p_fa, int(n), n_rx)
        thr = T * np.maximum(tot, 0.0)
        return P > thr, thr
    ks, ls = np.meshgrid(np.arange(K), np.arange(L), indexing="ij")
    thr = _os_threshold(P, ks.ravel(), ls.ravel(), (gk, gl), (ek - gk, el - gl), n_rx, p_fa, rank).reshape(K, L)
    return P > thr, thr


def _os_threshold(P, ks, ls, guard, train, n_rx, p_fa, rank):
    """Ordered-statistic thresholds of the cells ``(ks, ls)`` of power map ``P``."""
    K, L = P.shape
    gk, gl = int(guard[0]), int(guard[1])
    ek, el = gk + int(train[0]), gl + int(train[1])
    dk, dl = np.meshgrid(np.arange(-ek, ek + 1), np.arange(-el, el + 1), indexing="ij")
    ring = ~((np.abs(dk) <= gk) & (np.abs(dl) <= gl))
    dk, dl = dk[ring], dl[ring]
    Pp = np.full((K, L + 2 * el), np.inf)                      # out of range: +inf, never chosen
    Pp[:, el:el + L] = P
    ks, ls = np.asarray(ks, int), np.asarray(ls, int)
    valid = np.sum(np.abs((ls[:, None] + dl[None]) - (L - 1) / 2) <= (L - 1) / 2, axis=1)
    ranks = np.clip(np.rint(rank * valid).astype(int), 1, None)
    out = np.empty(ks.size)
    step = max(1, int(1e6 // max(1, dk.size)))
    for i0 in range(0, ks.size, step):
        sl = slice(i0, i0 + step)
        A = Pp[(ks[sl, None] + dk[None]) % K, ls[sl, None] + el + dl[None]]   # (m, N)
        kth = np.unique(ranks[sl] - 1)
        A = np.partition(A, kth, axis=-1)
        out[sl] = np.take_along_axis(A, (ranks[sl] - 1)[:, None], axis=-1)[:, 0]
    T = np.empty(ks.size)
    for n, kq in set(zip(valid.tolist(), ranks.tolist())):
        T[(valid == n) & (ranks == kq)] = os_cfar_factor(p_fa, n, kq, n_rx)
    return out * T


def detect_targets(rd: RangeDopplerMap, p_fa: float = 1e-5, guard=None, train=None, max_targets: int = 16,
                   method: str = "os"):
    """CFAR detections on a map (:func:`cfar`, ``method``): cells ``(k, l)`` above the threshold that
    are the largest within their guard window, strongest first."""
    od, orr = rd.oversample
    if guard is None:
        guard = (math.ceil(2 * od), 2 * int(orr))
    if train is None:
        train = (math.ceil(4 * od), 8 * int(orr))
    P = rd.power
    K, L = P.shape
    # candidates: local maxima of their 3 x 3 neighbourhood (Doppler wraps around)
    Pl = np.pad(P, ((0, 0), (1, 1)), constant_values=-np.inf)
    loc = np.ones((K, L), bool)
    for a in (-1, 0, 1):
        Pa = np.roll(Pl, a, axis=0)
        for b in (-1, 0, 1):
            if a or b:
                loc &= P >= Pa[:, 1 + b:1 + b + L]
    ks, ls = np.nonzero(loc)
    if ks.size == 0:
        return []
    if method == "os":
        thr = _os_threshold(P, ks, ls, guard, train, rd.n_rx, p_fa, 0.75)
    else:
        thr = cfar(P, p_fa, guard, train, rd.n_rx, "ca")[1][ks, ls]
    hit = P[ks, ls] > thr
    ks, ls = ks[hit], ls[hit]
    order = np.argsort(-P[ks, ls])
    taken = np.zeros((K, L), bool)
    out = []
    gk, gl = guard
    for i in order:
        k, l_ = int(ks[i]), int(ls[i])
        if taken[k, l_]:
            continue
        kr = np.arange(k - gk, k + gk + 1) % K
        lr = np.arange(max(0, l_ - gl), min(L, l_ + gl + 1))
        taken[np.ix_(kr, lr)] = True
        out.append((k, l_))
        if len(out) >= max_targets:
            break
    return out


# ---------------------------------------------------------------------------------- estimation
@dataclass
class TargetEstimate:
    """A detected and refined target: ``range`` m, ``velocity`` m/s (NaN without ``fc``),
    ``angle`` degrees (0 with one antenna), ``snr_db`` per sample and antenna, ``delay`` s,
    ``doppler`` Hz, the complex ``amplitude`` (antenna 0) and the map ``cell``."""

    range: float
    velocity: float
    angle: float
    snr_db: float
    delay: float
    doppler: float
    amplitude: complex
    cell: tuple = ()


class _EchoModel:
    """Model echoes ``a b(u) (x) q(d, f)``: ``q[n] = exp(2j pi f n) s_d[n]``, ``b_r = exp(j pi r u)``
    (``d`` in samples, ``f`` in cycles per sample, sample times ``n + start``)."""

    def __init__(self, s, n_out: int, n_rx: int, guard: int, start: float = 0.0):
        self.s = np.asarray(s, complex).ravel()
        self.n = int(n_out)
        self.g = int(guard)
        self.t = np.arange(self.n) + float(start)
        self.r = np.arange(int(n_rx))

    def q(self, d, f, deriv: bool = False):
        rot = np.exp(2j * np.pi * f * self.t)
        q = _delayed(self.s, d, self.n, self.g) * rot
        if not deriv:
            return q
        qd = _delayed(self.s, d, self.n, self.g, deriv=1) * rot
        return q, qd, 2j * np.pi * self.t * q

    def b(self, u):
        return np.exp(1j * np.pi * self.r * u)


def _refine(model: _EchoModel, Y, d, f, u, iterations: int, use_angle: bool):
    """Gauss-Newton (variable projection) on one echo: maximise ``|<m, Y>|^2 / |m|^2``."""
    R = Y.shape[0]
    rr = model.r

    def objective(d_, f_, u_):
        q = model.q(d_, f_)
        b = model.b(u_)
        c = np.vdot(b, Y @ np.conj(q))
        return abs(c) ** 2 / (R * np.vdot(q, q).real), q
    obj, _ = objective(d, f, u)
    for _ in range(int(iterations)):
        q, qd, qf = model.q(d, f, True)
        b = model.b(u)
        bu = 1j * np.pi * rr * b
        qq = np.vdot(q, q).real
        Yq, Yqd, Yqf = Y @ np.conj(q), Y @ np.conj(qd), Y @ np.conj(qf)
        mY = np.vdot(b, Yq)
        a = mY / (R * qq)
        # directions (b_i, q_i) of the derivatives, before the factor a
        dirs = [(b, qd, Yqd), (b, qf, Yqf)]
        if use_angle:
            dirs.append((bu, q, Yq))
        n_ = len(dirs)
        JJ = np.zeros((n_, n_))
        JE = np.zeros(n_)
        m_d = [np.vdot(bi, b) * np.vdot(qi, q) for bi, qi, _ in dirs]        # <D_i, m> / a*
        for i, (bi, qi, Yi) in enumerate(dirs):
            dY = np.conj(a) * np.vdot(bi, Yi)                                  # <D_i, Y>
            dm = np.conj(a) * m_d[i]                                           # <D_i, m>
            JE[i] = (dY - a * dm).real
            for j, (bj, qj, _) in enumerate(dirs):
                dd = abs(a) ** 2 * np.vdot(bi, bj) * np.vdot(qi, qj)
                mdj = a * np.conj(m_d[j])                                      # <m, D_j>
                JJ[i, j] = (dd - dm * mdj / (R * qq)).real
        try:
            step = np.linalg.solve(JJ + 1e-12 * np.trace(JJ) * np.eye(n_), JE)
        except np.linalg.LinAlgError:
            break
        lam = 1.0
        improved = False
        for _ in range(6):
            d2, f2 = d + lam * step[0], f + lam * step[1]
            u2 = float(np.clip(u + lam * step[2], -1.0, 1.0)) if use_angle else u
            o2, _ = objective(d2, f2, u2)
            if o2 >= obj:
                d, f, u, obj, improved = d2, f2, u2, o2, True
                break
            lam *= 0.5
        if not improved or (abs(lam * step[0]) < 1e-7 and abs(lam * step[1]) < 1e-10):
            break
    return d, f, u


def _parabolic(pm, p0, pp) -> float:
    """Offset (bins) of the vertex of the parabola through three log powers."""
    a, b, c = (np.log(max(v, 1e-300)) for v in (pm, p0, pp))
    den = a - 2 * b + c
    return 0.0 if den >= 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def estimate_targets(waveform: Waveform, s, r, rd: RangeDopplerMap, cells, fc: float | None = None,
                     n0: float = 1.0, iterations: int = 6, sweeps: int = 2, guard: int = 16,
                     start_time: float = 0.0, p_fa: float | None = None) -> list:
    """Maximum-likelihood refinement of the detections ``cells`` of map ``rd``.

    Each detection starts at its cell (parabolic interpolation in range and Doppler, a beam scan
    over the antennas for the angle) and is refined by Gauss-Newton on the echo model against
    the received samples with the other targets' echoes subtracted (``sweeps`` rounds); then all
    amplitudes are fitted together. Returns :class:`TargetEstimate` per detection.

    With ``p_fa`` every estimate must also pass a likelihood-ratio test against the noise: adding
    its echo to the others must lower the residual energy by more than ``-ln(p_fa) n0``, i.e.
    ``|a_p|^2 / [G^-1]_pp > -ln(p_fa) n0`` with ``G`` the Gram matrix of the fitted echoes. This
    removes detections of the map's sidelobes (data sidelobes, window sidelobes, a second cell on
    one target), whose fitted echoes explain almost nothing; the weakest failing estimate is
    dropped and the amplitudes are fitted again until all pass.
    """
    fs = waveform.sample_rate
    Y = np.atleast_2d(np.asarray(r, complex))
    R, n = Y.shape
    model = _EchoModel(s, n, R, guard, start_time * fs)
    P = rd.power
    K, L = P.shape
    orr = rd.oversample[1]
    dbin = 1.0 / orr                                       # map cell in samples
    fbin = (rd.doppler[1] - rd.doppler[0]) / fs if K > 1 else 0.0
    params = []
    for k, l_ in cells:
        dl = _parabolic(P[k, l_ - 1], P[k, l_], P[k, l_ + 1]) if 0 < l_ < L - 1 else 0.0
        dk = _parabolic(P[(k - 1) % K, l_], P[k, l_], P[(k + 1) % K, l_]) if K > 2 else 0.0
        d0 = rd.delay[l_] * fs + dl * dbin
        f0 = rd.doppler[k] / fs + dk * fbin
        u0 = 0.0
        if R > 1:
            ug = np.linspace(-1, 1, 32 * R + 1)
            v = rd.values[:, k, l_]
            u0 = float(ug[np.argmax(np.abs(np.exp(-1j * np.pi * np.outer(ug, model.r)) @ v))])
        params.append([d0, f0, u0])
    nP = len(params)
    if nP == 0:
        return []
    comp = [None] * nP                                     # (a, b, q) of each target's echo
    for _ in range(max(1, int(sweeps))):
        for p in range(nP):
            Yp = Y.copy()
            for o in range(nP):
                if o != p and comp[o] is not None:
                    a, b, q = comp[o]
                    Yp -= a * np.outer(b, q)
            d, f, u = _refine(model, Yp, *params[p], iterations, R > 1)
            params[p] = [d, f, u]
            q = model.q(d, f)
            b = model.b(u)
            comp[p] = (np.vdot(b, Yp @ np.conj(q)) / (R * np.vdot(q, q).real), b, q)
    # joint amplitudes
    bs = [c[1] for c in comp]
    qs = [c[2] for c in comp]
    G = np.array([[np.vdot(bs[i], bs[j]) * np.vdot(qs[i], qs[j]) for j in range(nP)] for i in range(nP)])
    h = np.array([np.vdot(bs[i], Y @ np.conj(qs[i])) for i in range(nP)])
    keep = list(range(nP))
    while keep:
        Gk = G[np.ix_(keep, keep)]
        try:
            Gi = np.linalg.inv(Gk + 1e-12 * np.trace(Gk).real * np.eye(len(keep)))
        except np.linalg.LinAlgError:
            Gi = np.diag(1.0 / np.maximum(np.diag(Gk).real, 1e-300))
        amp = Gi @ h[keep]
        if p_fa is None:
            break
        lr = np.abs(amp) ** 2 / np.maximum(np.diag(Gi).real, 1e-300) / n0     # residual energy each echo removes
        j = int(np.argmin(lr))
        if lr[j] >= -math.log(float(p_fa)):
            break
        keep.pop(j)
    out = []
    for p, a_ in zip(keep, amp if keep else []):
        d, f, u = params[p]
        nu = f * fs
        out.append(TargetEstimate(
            range=C * d / (2 * fs), velocity=(-C * nu / (2 * fc)) if fc else float("nan"),
            angle=float(np.degrees(np.arcsin(np.clip(u, -1, 1)))),
            snr_db=float(10 * np.log10(max(abs(a_) ** 2 / n0, 1e-30))), delay=d / fs, doppler=nu,
            amplitude=complex(a_), cell=tuple(cells[p])))
    return out


def sensing_crb(waveform: Waveform, s, targets, fc: float, n0: float = 1.0, n_rx: int = 1,
                phases=None, n_out: int | None = None, guard: int = 16) -> np.ndarray:
    """Cramer-Rao bound of every target's range (m), velocity (m/s) and angle (degrees; NaN with
    one antenna): standard deviations ``(P, 3)``.

    The bound is conditional on the frame ``s`` (the radar knows its data) and joint over all
    targets, with unknown complex amplitudes: the Fisher information ``(2 / n0) Re(D^H D)`` of the
    echo model's derivatives in delay, Doppler, ``sin(angle)`` and amplitude.
    """
    fs = waveform.sample_rate
    tg = list(targets)
    s = np.asarray(s, complex).ravel()
    if n_out is None:
        dmax = max([t.delay * fs for t in tg] + [0.0])
        n_out = s.size + int(np.ceil(dmax)) + guard + 1
    model = _EchoModel(s, n_out, n_rx, guard)
    ph = np.zeros(len(tg)) if phases is None else np.asarray(phases, float)
    cols = []                                              # separable columns (b, q, block index)
    for p, t in enumerate(tg):
        d, f, u = t.delay * fs, t.doppler(fc) / fs, np.sin(np.deg2rad(t.angle))
        a = 10 ** (t.snr_db / 20) * np.exp(1j * ph[p])
        q, qd, qf = model.q(d, f, True)
        b = model.b(u)
        cols += [(a * b, qd), (a * b, qf)]
        if n_rx > 1:
            cols.append((a * 1j * np.pi * model.r * b, q))
        cols += [(b, q), (1j * b, q)]
    m = len(cols)
    F = np.zeros((m, m))
    for i in range(m):
        for j in range(i, m):
            F[i, j] = F[j, i] = (2.0 / n0) * (np.vdot(cols[i][0], cols[j][0]) * np.vdot(cols[i][1], cols[j][1])).real
    try:
        Ci = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        Ci = np.linalg.pinv(F)
    per = 5 if n_rx > 1 else 4
    out = np.full((len(tg), 3), np.nan)
    for p, t in enumerate(tg):
        i = p * per
        out[p, 0] = C / (2 * fs) * math.sqrt(max(Ci[i, i], 0.0))
        out[p, 1] = C * fs / (2 * fc) * math.sqrt(max(Ci[i + 1, i + 1], 0.0))
        if n_rx > 1:
            out[p, 2] = math.degrees(math.sqrt(max(Ci[i + 2, i + 2], 0.0)) / max(math.cos(math.radians(t.angle)), 1e-9))
    return out


# ------------------------------------------------------------------------------ ranging sidelobes
def random_symbols(scheme: str, n: int, rng=None, activity: float = 1.0) -> np.ndarray:
    """``n`` i.i.d. unit-power symbols: a constellation of :mod:`~propagon.link.modulation` or
    ``"gaussian"``; ``activity < 1`` leaves each symbol zero with probability ``1 - activity``
    (sparse, super-Gaussian symbols, scaled to unit power)."""
    from .modulation import bits_per_symbol, modulate

    rng = np.random.default_rng(rng)
    if scheme == "gaussian":
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    else:
        qm = bits_per_symbol(scheme)
        x = modulate(rng.integers(0, 2, n * qm, dtype=np.int8), scheme)
    if activity < 1.0:
        x = x * (rng.random(n) < activity) / math.sqrt(activity)
    return np.asarray(x, complex)


def symbol_kurtosis(scheme: str, activity: float = 1.0) -> float:
    """``mu4 = E|s|^4 / (E|s|^2)^2`` of uniformly used constellation points (``"gaussian"``: 2),
    divided by ``activity`` for sparse symbols."""
    from .modulation import constellation

    if scheme == "gaussian":
        return 2.0 / activity
    p = np.asarray(constellation(scheme)[0]).ravel()
    if abs(np.mean(p ** 2)) > 1e-9:
        raise ValueError(f"{scheme} is not proper (E s^2 != 0): the sidelobe formula needs QPSK or higher")
    return float(np.mean(np.abs(p) ** 4) / np.mean(np.abs(p) ** 2) ** 2) / activity


def ranging_sidelobes(waveform: Waveform, scheme: str = "qpsk", n_frames: int = 200,
                      activity: float = 1.0, rng=None, batch: int = 64) -> np.ndarray:
    """Mean periodic ranging sidelobe ``E|r_k|^2 / n^2`` per lag ``k = 0 .. B-1`` (Monte Carlo).

    ``r_k`` is the cyclic autocorrelation of the frame's core samples at lag ``k``, per block of
    ``B`` samples (one block per prefix: ``n_sub`` for OFDM, DFT-s-OFDM and CP-OTFS, the whole
    frame for OTFS, AFDM and OCDM) and summed over the blocks: the zero-Doppler cut of the cyclic
    matched filter. ``n`` is the number of symbols (the peak's mean).
    """
    rng = np.random.default_rng(rng)
    M, B = _cyclic_blocks(waveform)
    acc = np.zeros(B)
    done = 0
    while done < n_frames:
        nb = min(batch, n_frames - done)
        x = random_symbols(scheme, nb * waveform.n, rng, activity).reshape(nb, waveform.n)
        z = waveform.transform(x).reshape(nb, M, B)
        rk = np.sum(np.fft.ifft(np.abs(np.fft.fft(z, axis=-1)) ** 2, axis=-1), axis=1)
        acc += np.sum(np.abs(rk) ** 2, axis=0)
        done += nb
    return acc / n_frames / waveform.n ** 2


def ranging_sidelobes_theory(waveform: Waveform, scheme: str = "qpsk", activity: float = 1.0,
                             kurtosis: float | None = None, batch: int = 256) -> np.ndarray:
    """The exact mean periodic ranging sidelobe ``E|r_k|^2 / n^2`` (see :func:`ranging_sidelobes`).

    With ``r_k = s^H A_k s``, ``A_k = V^H (I (x) J_k) V`` and i.i.d. proper symbols (``E s s^H =
    I``, ``E s s^T = 0``, ``E|s|^4 = mu4``), the fourth moments ``E[s_i* s_j s_l s_m*] = d_ij d_lm
    + d_il d_jm + (mu4 - 2) d_ijlm`` give ``E|r_k|^2 = |tr A_k|^2 + ||A_k||_F^2 + (mu4 - 2) sum_i
    |(A_k)_ii|^2``; ``(A_k)_ii`` is the cyclic autocorrelation of column ``i`` of ``V``, summed over
    blocks, and ``||A_k||_F^2 = n`` when ``V V^H`` commutes with the cyclic shifts (all waveforms
    here but zero-tail DFT-s-OFDM). This is Proposition 1 of Liu et al. for one block.
    ``kurtosis`` overrides the constellation's ``mu4``.
    """
    mu4 = symbol_kurtosis(scheme, activity) if kurtosis is None else float(kurtosis)
    if waveform.n != waveform.n_core and not (isinstance(waveform, DFTsOFDM) and waveform.head == 0
                                              and waveform.tail == 0):
        raise ValueError("the closed form needs V V^H to commute with cyclic shifts (not zero-tail frames)")
    M, B = _cyclic_blocks(waveform)
    n = waveform.n
    tr = np.zeros(B, complex)
    d2 = np.zeros(B)
    for i0 in range(0, n, batch):
        nb = min(batch, n - i0)
        E = np.zeros((nb, n), complex)
        E[np.arange(nb), i0 + np.arange(nb)] = 1.0
        v = waveform.transform(E).reshape(nb, M, B)
        a = np.sum(np.fft.ifft(np.abs(np.fft.fft(v, axis=-1)) ** 2, axis=-1), axis=1)   # (nb, B)
        tr += a.sum(axis=0)
        d2 += np.sum(np.abs(a) ** 2, axis=0)
    return (np.abs(tr) ** 2 + n + (mu4 - 2.0) * d2) / n ** 2


# ----------------------------------------------------------------------------------- simulation
@dataclass
class SensingResult:
    """Radar performance of one waveform (see :func:`run_sensing`). Per SNR point and target:
    ``pd`` detection probability; ``rmse`` and ``crb`` ``(S, P, 3)`` for range (m), velocity
    (m/s) and angle (degrees), the RMSE over detections (NaN without any) and the root of the mean
    Cramer-Rao bound; ``false_alarms`` mean detections per frame that match no target."""

    name: str
    waveform: Waveform
    processing: str
    snr_db: np.ndarray
    pd: np.ndarray
    false_alarms: np.ndarray
    rmse: np.ndarray
    crb: np.ndarray
    frames: int
    bits: int
    resolution: dict = field(default_factory=dict)


def _associate(est, targets, fc, res, n_rx):
    """Greedy match of estimates to targets (strongest target first) within one resolution cell
    in range and velocity (and ``2 / n_rx`` in sine of angle). Returns ``{target: estimate}``."""
    order = sorted(range(len(targets)), key=lambda i: -targets[i].snr_db)
    free = set(range(len(est)))
    out = {}
    for i in order:
        t = targets[i]
        best, bd = None, np.inf
        for j in free:
            e = est[j]
            dr = abs(e.range - t.range) / res["range_resolution"]
            dv = abs(e.velocity - t.velocity) / res["velocity_resolution"]
            du = abs(np.sin(np.radians(e.angle)) - np.sin(np.radians(t.angle))) * n_rx / 2 if n_rx > 1 else 0.0
            if dr <= 1 and dv <= 1 and du <= 1 and dr + dv + du < bd:
                best, bd = j, dr + dv + du
        if best is not None:
            out[i] = est[best]
            free.discard(best)
    return out


def run_sensing(waveforms, targets, snr_db=None, fc: float = 28e9, scheme: str = "qpsk", n_rx: int = 1,
                processing: str = "matched", n_frames: int = 20, p_fa: float = 1e-5,
                max_range: float | None = None, n_doppler: int | None = None, window: str | None = "hann",
                activity: float = 1.0, iterations: int = 6, rng=None) -> dict:
    """Detection and estimation accuracy of several waveforms used as radar signals.

    Every frame carries new random data (``scheme``; the same bits for all waveforms of equal
    size) and new target phases, and the same noise (scaled per SNR) for all waveforms.
    ``snr_db`` sweeps the per-sample echo SNR of the first target; the others keep their power
    relative to it (default: the targets' own SNRs). Each frame is processed by
    :func:`range_doppler` (``processing``; "cyclic" and "reciprocal" are skipped for waveforms
    without a prefix per block), :func:`detect_targets` and :func:`estimate_targets` (both at
    ``p_fa``), and compared with :func:`sensing_crb`. Returns ``{name: SensingResult}``.
    """
    rng = np.random.default_rng(rng)
    if isinstance(waveforms, dict):
        names, wfs = list(waveforms), list(waveforms.values())
    else:
        wfs = list(waveforms)
        names = [w.name for w in wfs]
    tg = list(targets)
    if not tg:
        raise ValueError("give at least one target")
    snr = np.atleast_1d(np.asarray(tg[0].snr_db if snr_db is None else snr_db, float))
    S, P = snr.size, len(tg)
    n0s = 10 ** ((tg[0].snr_db - snr) / 10)
    from .modulation import bits_per_symbol

    qm = 2 if scheme == "gaussian" else bits_per_symbol(scheme)
    out = {}
    acc = {}
    for name, w in zip(names, wfs):
        acc[name] = {"det": np.zeros((S, P)), "err": np.zeros((S, P, 3)), "fa": np.zeros(S),
                     "crb": np.zeros((S, P, 3)), "res": sensing_resolution(w, fc)}
    for _ in range(int(n_frames)):
        seed = int(rng.integers(1 << 62))
        ph_rng = np.random.default_rng([seed, 0])
        phases = np.array([ph_rng.uniform(0, 2 * np.pi) if t.phase is None else t.phase for t in tg])
        fixed = [RadarTarget(t.range, t.velocity, t.angle, t.snr_db, phases[i]) for i, t in enumerate(tg)]
        paths = radar_paths(fixed, fc, n_rx)
        for name, w in zip(names, wfs):
            a = acc[name]
            if processing != "matched" and not w._per_block:
                continue
            x = random_symbols(scheme, w.n, np.random.default_rng([seed, 1]), activity)
            s = w.modulate(x)
            clean = radar_echo(w, s, paths, n0=0.0)
            g_ = np.random.default_rng([seed, 2])
            z = (g_.standard_normal(clean.shape) + 1j * g_.standard_normal(clean.shape)) / np.sqrt(2)
            crb1 = sensing_crb(w, s, fixed, fc, 1.0, n_rx, phases, n_out=clean.shape[1])
            for j in range(S):
                y = clean + np.sqrt(n0s[j]) * z
                rd = range_doppler(w, s, y, processing, n0s[j], max_range, n_doppler, 1, window, fc)
                cells = detect_targets(rd, p_fa)
                est = estimate_targets(w, s, y, rd, cells, fc, n0s[j], iterations=iterations, p_fa=p_fa)
                match = _associate(est, fixed, fc, a["res"], n_rx)
                a["fa"][j] += len(est) - len(match)
                a["crb"][j] += crb1 ** 2 * n0s[j]
                for i, e in match.items():
                    a["det"][j, i] += 1
                    a["err"][j, i] += np.array([e.range - fixed[i].range, e.velocity - fixed[i].velocity,
                                                e.angle - fixed[i].angle]) ** 2
    nf = max(int(n_frames), 1)
    for name, w in zip(names, wfs):
        a = acc[name]
        det = a["det"]
        with np.errstate(invalid="ignore", divide="ignore"):
            rmse = np.sqrt(a["err"] / det[..., None])
        rmse[det == 0] = np.nan
        if n_rx == 1:
            rmse[..., 2] = np.nan
        skipped = processing != "matched" and not w._per_block
        out[name] = SensingResult(
            name=name, waveform=w, processing=processing if not skipped else "skipped", snr_db=snr,
            pd=det / nf, false_alarms=a["fa"] / nf, rmse=rmse, crb=np.sqrt(a["crb"] / nf), frames=nf,
            bits=w.n * qm, resolution=a["res"])
    return out
