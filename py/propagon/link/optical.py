"""Optical fibre channel (Link 3.4).

The generalised nonlinear Schroedinger equation for the field ``E(t, z)`` in sqrt(W),

    dE/dz = -alpha/2 E + j beta_2/2 d^2E/dt^2 - j gamma |E|^2 E (+ noise),

or, with ``manakov=True``, the Manakov equation for two polarisations on axis ``-2``
(nonlinearity ``8/9 gamma ||E||^2``), solved with the symmetric split-step Fourier method:

* :class:`SSFM` - attenuation, chromatic dispersion, Kerr nonlinearity, ideal distributed
  Raman amplification with its noise, fixed or adaptive (nonlinear phase) step widths, and an
  optional Hamming window at the edges of the time window;
* :class:`EDFA` - lumped erbium-doped fibre amplifier with gain ``g`` and noise figure ``f``
  (amplified spontaneous emission, per polarisation when ``dual_polarization=True``);
* :func:`link` - spans of fibre, each followed by an EDFA that makes up its loss;
* :func:`cd_compensate` - linear chromatic-dispersion equaliser, :func:`dbp` - digital
  back-propagation (the SSFM with the signs of dispersion and nonlinearity reversed);
* unit helpers :func:`alpha_from_db`, :func:`beta2_from_dispersion`, :func:`time_frequency`.

Units follow a normalisation: times in ``t_norm`` seconds (default 1 ps) and lengths in km, so
``alpha`` is in 1/km, ``beta_2`` in ps^2/km and ``gamma`` in 1/(W km). The discrete Fourier
transform convention is ``X(f) = sum x(t) exp(-j 2 pi f t)``.

Example::

    from propagon.link import optical as O
    span = O.SSFM(alpha=0.046, beta_2=-21.67, gamma=1.27, length=80, n_ssfm=200,
                  sample_duration=1.0)               # 80 km of standard single-mode fibre
    amp = O.EDFA(g=np.exp(0.046 * 80), f=10 ** 0.5, dt=1e-12)
    y = O.link(x, [span], [amp], n_spans=10, rng=0)  # 800 km
"""
from __future__ import annotations

import numpy as np

__all__ = ["EDFA", "SSFM", "alpha_from_db", "beta2_from_dispersion", "cd_compensate", "dbp", "link",
           "time_frequency"]

PLANCK = 6.62607015e-34          # J s
C0 = 299792458.0                 # m/s


def alpha_from_db(db_per_km: float) -> float:
    """Field-power attenuation coefficient (1/km) from a loss in dB/km (0.2 dB/km -> 0.046)."""
    return db_per_km * np.log(10) / 10


def beta2_from_dispersion(d_ps_nm_km: float, wavelength_m: float = 1550e-9) -> float:
    """Group-velocity dispersion beta_2 (ps^2/km) from the dispersion parameter D (ps/(nm km)):
    beta_2 = -D lambda^2 / (2 pi c) (17 ps/(nm km) at 1550 nm -> -21.7 ps^2/km)."""
    d = d_ps_nm_km * 1e-6                                       # s/m^2
    return -d * wavelength_m ** 2 / (2 * np.pi * C0) * 1e27     # s^2/m -> ps^2/km


def time_frequency(n: int, dt: float):
    """``(t, f)``: times ``(k - n // 2) dt`` and the DFT frequencies in FFT order (1/dt units)."""
    t = (np.arange(n) - n // 2) * dt
    return t, np.fft.fftfreq(n, dt)


def _hamming_edges(n, half):
    if half <= 0:
        return None
    w = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(2 * half) / (2 * half))
    return np.concatenate([w[:half], np.ones(n - 2 * half), w[half:]])


class SSFM:
    """Split-step Fourier fibre model (see the module docstring for units).

    ``n_ssfm`` steps of width ``length / n_ssfm`` (symmetric: half a linear step, then
    nonlinear-linear pairs, ending with half a linear step), or ``n_ssfm="adaptive"`` with steps
    that keep the peak nonlinear phase rotation below ``phase_inc`` rad. ``amplification=True``
    adds ideal distributed Raman amplification (transparent fibre) with spontaneous emission
    factor ``n_sp`` and its noise. ``half_window_length`` > 0 tapers the edges of the time window
    with a Hamming window in every step."""

    def __init__(self, alpha: float = 0.046, beta_2: float = -21.67, f_c: float = 193.55e12, gamma: float = 1.27,
                 half_window_length: int = 0, length: float = 80.0, n_ssfm=1, n_sp: float = 1.0,
                 sample_duration: float = 1.0, t_norm: float = 1e-12, amplification: bool = False,
                 attenuation: bool = True, dispersion: bool = True, manakov: bool = False,
                 nonlinearity: bool = True, phase_inc: float = 1e-4):
        self.alpha, self.beta_2, self.f_c, self.gamma = alpha, beta_2, f_c, gamma
        self.half_window_length, self.length, self.n_ssfm, self.n_sp = half_window_length, length, n_ssfm, n_sp
        self.sample_duration, self.t_norm = sample_duration, t_norm
        self.amplification, self.attenuation, self.dispersion = amplification, attenuation, dispersion
        self.manakov, self.nonlinearity, self.phase_inc = manakov, nonlinearity, phase_inc

    @property
    def raman_noise_power(self) -> float:
        """Noise power (W) over the whole fibre in the simulation bandwidth 1 / (dt t_norm)."""
        p = PLANCK * self.f_c * self.alpha * self.length * self.n_sp / self.sample_duration / self.t_norm
        return p / 2 if self.manakov else p

    def _linear(self, q, dz, f):
        if self.dispersion:
            q = np.fft.ifft(np.fft.fft(q) * np.exp(-0.5j * self.beta_2 * dz * (2 * np.pi * f) ** 2))
        g = 0.0
        if self.attenuation:
            g -= self.alpha / 2 * dz
        if self.amplification:
            g += self.alpha / 2 * dz
        return q * np.exp(g) if g else q

    def _nonlinear(self, q, dz):
        if not self.nonlinearity:
            return q
        p = np.sum(np.abs(q) ** 2, axis=-2, keepdims=True) * (8 / 9) if self.manakov else np.abs(q) ** 2
        return q * np.exp(-1j * self.gamma * p * dz)

    def _noise(self, q, dz, rng):
        if not self.amplification:
            return q
        s = np.sqrt(self.raman_noise_power * dz / self.length / 2)
        return q + s * (rng.standard_normal(q.shape) + 1j * rng.standard_normal(q.shape))

    def __call__(self, x, rng=None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        q = np.asarray(x, complex)
        if self.manakov and (q.ndim < 2 or q.shape[-2] != 2):
            raise ValueError("Manakov mode needs the two polarisations on axis -2")
        n = q.shape[-1]
        _, f = time_frequency(n, self.sample_duration)
        w = _hamming_edges(n, self.half_window_length)
        win = (lambda v: v * w) if w is not None else (lambda v: v)
        if self.n_ssfm == "adaptive":
            rem = float(self.length)
            while rem >= 1e-3:
                dz = min(self.phase_inc / self.gamma / float(np.max(np.abs(q) ** 2)), rem)
                q = self._noise(self._nonlinear(self._linear(win(q), dz, f), dz), dz, rng)
                rem -= dz
            return q
        dz = self.length / int(self.n_ssfm)
        q = self._linear(q, dz / 2, f)
        for _ in range(int(self.n_ssfm) - 1):
            q = self._linear(self._noise(self._nonlinear(win(q), dz), dz, rng), dz, f)
        q = self._noise(self._nonlinear(q, dz), dz, rng)
        return self._linear(q, dz / 2, f)


class EDFA:
    """Erbium-doped fibre amplifier: ``y = sqrt(g) x + n`` with ASE noise of power
    ``2 n_sp (g - 1) h f_c / dt`` (halved per polarisation with ``dual_polarization``), where
    ``n_sp = f / 2 * g / (g - 1)``; ``g`` and ``f`` linear, ``dt`` the sample time in s."""

    def __init__(self, g: float = 4.0, f: float = 7.0, f_c: float = 193.55e12, dt: float = 1e-12,
                 dual_polarization: bool = False):
        self.g, self.f, self.f_c, self.dt, self.dual_polarization = g, f, f_c, dt, dual_polarization

    @property
    def n_sp(self) -> float:
        return 0.0 if self.g == 1 else self.f / 2 * self.g / (self.g - 1)

    @property
    def noise_power(self) -> float:
        p = 2 * self.n_sp * (self.g - 1) * PLANCK * self.f_c / self.dt
        return p / 2 if self.dual_polarization else p

    def __call__(self, x, rng=None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        x = np.asarray(x, complex)
        s = np.sqrt(self.noise_power / 2)
        return np.sqrt(self.g) * x + s * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))


def link(x, fibres, amplifiers, n_spans: int = 1, rng=None) -> np.ndarray:
    """``n_spans`` repetitions of every fibre followed by its amplifier (``None`` for none)."""
    rng = np.random.default_rng(rng)
    for _ in range(n_spans):
        for fib, amp in zip(fibres, amplifiers):
            x = fib(x, rng)
            if amp is not None:
                x = amp(x, rng)
    return x


def cd_compensate(x, beta_2: float, length: float, sample_duration: float = 1.0) -> np.ndarray:
    """Undo the chromatic dispersion of ``length`` of fibre with ``beta_2`` (frequency domain)."""
    x = np.asarray(x, complex)
    _, f = time_frequency(x.shape[-1], sample_duration)
    return np.fft.ifft(np.fft.fft(x) * np.exp(0.5j * beta_2 * length * (2 * np.pi * f) ** 2))


def dbp(x, fibre: SSFM, n_spans: int = 1, gain: float | None = None, steps_per_span: int | None = None) -> np.ndarray:
    """Digital back-propagation through ``n_spans`` spans of ``fibre`` (each preceded, going
    backwards, by undoing an amplifier of power gain ``gain``, default the span loss): the SSFM
    run with ``-beta_2``, ``-gamma`` and gain instead of loss, noise-free."""
    g = np.exp(fibre.alpha * fibre.length) if gain is None else gain
    steps = steps_per_span or (fibre.n_ssfm if fibre.n_ssfm != "adaptive" else 100)
    lossy = fibre.attenuation and not fibre.amplification
    back = SSFM(alpha=-fibre.alpha, beta_2=-fibre.beta_2, f_c=fibre.f_c, gamma=-fibre.gamma, length=fibre.length,
                n_ssfm=steps, sample_duration=fibre.sample_duration, t_norm=fibre.t_norm, attenuation=lossy,
                dispersion=fibre.dispersion, manakov=fibre.manakov, nonlinearity=fibre.nonlinearity)
    q = np.asarray(x, complex)
    for _ in range(n_spans):
        if lossy:
            q = q / np.sqrt(g)
        q = back(q)
    return q
