"""Sum-of-sinusoids (SoS) generators for spatially correlated random variables.

A zero-mean, unit-variance field with an isotropic autocorrelation function (ACF)
``rho(|r|)`` is approximated by

    f(x) = sqrt(2 / N) * sum_i cos(k_i . x + phi_i),

where the wave vectors ``k_i`` are samples of the normalised power spectral density of
``rho`` in 1, 2 or 3 dimensions (Wiener-Khinchin) and ``phi_i`` are uniform phases. Then
``E[f(x) f(x + r)] = E[cos(k . r)] = rho(|r|)`` exactly in expectation. Propagon
samples the radial wavenumbers at stratified quantiles and the directions on a
randomly rotated low-discrepancy grid, so a single realisation already follows the
target ACF closely (``SoS.acf_estimate`` measures it).

Supported ACFs (``acf=``):

* ``"exp"``   ``rho(d) = exp(-d / D)`` (TR 38.901 Sec. 7.6.3).
* ``"gauss"`` ``rho(d) = exp(-(d / D)^2)``.
* ``"comb"``  Gaussian up to the decorrelation distance and exponential beyond it,
  ``rho(d) = exp(-(d / D)^2)`` for ``d < D`` and ``exp(-d / D)`` otherwise; the
  smooth start avoids the infinitely fast decorrelation of the exponential ACF at
  short distances.
* a callable ``rho(d)`` or a pair of arrays ``(d, rho)`` for a user ACF.

Variates: :meth:`SoS.normal`, :meth:`SoS.uniform` (via the normal CDF) and
:meth:`SoS.integers`. :class:`DualSoS` gives reciprocal fields of a TX and an RX
position (device-to-device links, both ends moving).
"""
from __future__ import annotations

import math
import zlib

import numpy as np

from .random_fields import key_text

ACF_TYPES = ("exp", "gauss", "comb")


# ---------------------------------------------------------------------------
# autocorrelation functions and their spectra
# ---------------------------------------------------------------------------
def acf_function(acf, corr_dist: float = 1.0):
    """Return ``rho(d)`` for an ACF name, callable or ``(d, rho)`` table."""
    D = float(corr_dist)
    if callable(acf):
        return acf
    if isinstance(acf, (tuple, list)) and len(acf) == 2:
        dd, rr = (np.asarray(a, dtype=float) for a in acf)
        return lambda d: np.interp(np.asarray(d, dtype=float), dd, rr, right=0.0)
    name = str(acf).lower()
    if name == "exp":
        return lambda d: np.exp(-np.abs(np.asarray(d, dtype=float)) / D)
    if name == "gauss":
        return lambda d: np.exp(-(np.asarray(d, dtype=float) / D) ** 2)
    if name == "comb":
        def rho(d):
            d = np.abs(np.asarray(d, dtype=float))
            return np.where(d < D, np.exp(-(d / D) ** 2), np.exp(-d / D))
        return rho
    raise ValueError(f"unknown ACF {acf!r}; use one of {ACF_TYPES}, a callable or (d, rho)")


def _radial_cdf_numeric(rho, dims: int, corr_dist: float):
    """CDF of |k| for an isotropic ACF without a closed-form spectrum.

    The radial spectrum is fitted as non-negative weights on a log-spaced wavenumber
    grid so that the implied ACF (cos, J0 or sinc kernel in 1, 2 or 3 dimensions)
    matches ``rho`` on 0 .. 6 decorrelation distances in the least-squares sense
    (accelerated projected gradient). Unlike truncating a negative spectrum, this
    gives the closest valid ACF when ``rho`` is not positive definite in ``dims``
    dimensions (e.g. the combined Gaussian/exponential ACF in 3-D, max error ~2 %).
    """
    D = float(corr_dist)
    d = np.linspace(0.0, 6.0, 400)
    k = np.geomspace(1e-3, 40.0, 400)
    kd = np.outer(d, k)
    B = np.cos(kd) if dims == 1 else (_j0(kd) if dims == 2 else np.sinc(kd / np.pi))
    t = rho(d * D)
    wgt = np.where(d <= 2.0, 4.0, 1.0)
    A, b = B * wgt[:, None], t * wgt
    L = np.linalg.norm(A, 2) ** 2
    w = np.full(k.size, 1.0 / k.size)
    y, tk = w.copy(), 1.0
    for _ in range(5000):
        wn = np.clip(y - A.T @ (A @ y - b) / L, 0.0, None)
        tn = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
        y = wn + (tk - 1) / tn * (wn - w)
        w, tk = wn, tn
    cdf = np.concatenate([[0.0], np.cumsum(w)])
    cdf /= cdf[-1]
    edges = np.concatenate([[0.0], np.sqrt(k[1:] * k[:-1]), [k[-1] * 1.03]])
    keep = np.concatenate([[True], np.diff(cdf) > 0])
    return edges[keep] / D, cdf[keep]


def _j0(x):
    """Bessel J0 without SciPy (series for small x, asymptotic form for large x)."""
    x = np.abs(np.asarray(x, dtype=float))
    out = np.empty_like(x)
    s = x < 8.0
    xs = x[s]
    y = xs * xs
    num = (57568490574.0 + y * (-13362590354.0 + y * (651619640.7 + y * (-11214424.18
           + y * (77392.33017 + y * (-184.9052456))))))
    den = (57568490411.0 + y * (1029532985.0 + y * (9494680.718 + y * (59272.64853
           + y * (267.8532712 + y)))))
    out[s] = num / den
    xl = x[~s]
    z = 8.0 / xl
    y = z * z
    xx = xl - 0.785398164
    p1 = 1.0 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5
                                                                    + y * 0.2093887211e-6)))
    p2 = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6
                                                                              - y * 0.934935152e-7)))
    out[~s] = np.sqrt(0.636619772 / xl) * (np.cos(xx) * p1 - z * np.sin(xx) * p2)
    return out


def _radial_quantiles(acf, dims: int, corr_dist: float, u: np.ndarray) -> np.ndarray:
    """|k| at the probabilities ``u`` of the radial spectrum."""
    D = float(corr_dist)
    name = acf.lower() if isinstance(acf, str) else None
    if name == "exp" and dims == 1:          # Cauchy spectrum
        return np.tan(np.pi * u / 2) / D
    if name == "exp" and dims == 2:          # F(kD) = 1 - 1/sqrt(1 + (kD)^2)
        return np.sqrt(1.0 / (1.0 - u) ** 2 - 1.0) / D
    if name == "exp" and dims == 3:          # F(x) = 2/pi (atan x - x/(1+x^2))
        x = np.geomspace(1e-6, 1e6, 20001)
        F = 2 / np.pi * (np.arctan(x) - x / (1 + x * x))
        return np.interp(u, F, x) / D
    if name == "gauss":                      # k ~ N(0, 2/D^2 I): chi distribution
        x = np.linspace(0.0, 12.0, 24001)
        if dims == 1:
            F = np.array([math.erf(v / math.sqrt(2)) for v in x])
        elif dims == 2:
            F = 1 - np.exp(-x * x / 2)
        else:
            F = np.array([math.erf(v / math.sqrt(2)) for v in x]) - np.sqrt(2 / np.pi) * x * np.exp(-x * x / 2)
        return np.interp(u, F, x) * math.sqrt(2.0) / D
    if name is not None:                     # named ACF: tabulate once for D = 1
        k, cdf = _named_cdf(name, dims)
        return np.interp(u, cdf, k) / D
    k, cdf = _radial_cdf_numeric(acf_function(acf, D), dims, D)
    return np.interp(u, cdf, k)


_CDF_CACHE: dict = {}


def _named_cdf(name, dims):
    if (name, dims) not in _CDF_CACHE:
        _CDF_CACHE[(name, dims)] = _radial_cdf_numeric(acf_function(name, 1.0), dims, 1.0)
    return _CDF_CACHE[(name, dims)]


def _directions(n: int, dims: int, rng) -> np.ndarray:
    """``n`` unit vectors spread evenly over the circle/sphere, randomly rotated."""
    if dims == 1:
        return rng.choice([-1.0, 1.0], size=(n, 1))
    if dims == 2:
        a = (np.arange(n) + rng.random()) * (np.pi / n) * 2
        return np.stack([np.cos(a), np.sin(a)], axis=1)[rng.permutation(n)]
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    a = np.pi * (1 + 5 ** 0.5) * i
    s = np.sqrt(1 - z * z)
    v = np.stack([s * np.cos(a), s * np.sin(a), z], axis=1)
    q, rr = np.linalg.qr(rng.standard_normal((3, 3)))      # random rotation
    q = q * np.sign(np.diag(rr))
    return (v @ q.T)[rng.permutation(n)]


def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + _erf(x / math.sqrt(2.0)))


def _erf(x):
    # Abramowitz-Stegun 7.1.26 refined with one Newton-free correction (|err| < 1.5e-7)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-a * a)
    return s * y


# ---------------------------------------------------------------------------
class SoS:
    """Spatially correlated random fields (one or many independent ones).

    Parameters
    ----------
    corr_dist: decorrelation distance in m (the ``exp(-1)`` point of the ACF).
    acf: ``"exp"``, ``"gauss"``, ``"comb"``, a callable ``rho(d)`` or ``(d, rho)``.
    n_sinusoids: number of sinusoids per field.
    dims: 1, 2 (horizontal plane, x and y) or 3 (x, y and z).
    n_fields: number of independent fields evaluated together (output last axis).
    rng: ``numpy.random.Generator`` or seed.
    """

    def __init__(self, corr_dist: float = 10.0, acf="comb", n_sinusoids: int = 300,
                 dims: int = 3, n_fields: int = 1, rng=None):
        if corr_dist <= 0:
            raise ValueError("corr_dist must be positive")
        if dims not in (1, 2, 3):
            raise ValueError("dims must be 1, 2 or 3")
        rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.corr_dist = float(corr_dist)
        self.acf = acf
        self.dims = int(dims)
        self.n_sinusoids = N = int(n_sinusoids)
        self.n_fields = F = int(n_fields)
        u = (np.arange(N)[None, :] + rng.random((F, N))) / N        # stratified quantiles
        kr = _radial_quantiles(acf, self.dims, self.corr_dist, u.ravel()).reshape(F, N)
        dirs = np.stack([_directions(N, self.dims, rng) for _ in range(F)])   # (F, N, dims)
        self.k = kr[..., None] * dirs                                         # (F, N, dims)
        self.phase = rng.random((F, N)) * 2 * np.pi
        self.scale = math.sqrt(2.0 / N)

    # -- persistence ---------------------------------------------------------
    def save(self, path):
        """Write the generator (wave vectors, phases, bias correction) to a
        ``.npz`` file, so the same field can be evaluated again later."""
        np.savez(path, k=self.k, phase=self.phase, scale=self.scale,
                 corr_dist=self.corr_dist, dims=self.dims,
                 acf=self.acf if isinstance(self.acf, str) else "custom",
                 offset=getattr(self, "offset", 0.0), gain=getattr(self, "gain", 1.0))

    @classmethod
    def load(cls, path) -> SoS:
        """Read a generator written by :meth:`save`."""
        d = np.load(path, allow_pickle=False)
        obj = cls.__new__(cls)
        obj.k, obj.phase, obj.scale = d["k"], d["phase"], float(d["scale"])
        obj.corr_dist, obj.dims, obj.acf = float(d["corr_dist"]), int(d["dims"]), str(d["acf"])
        obj.n_fields, obj.n_sinusoids = obj.k.shape[0], obj.k.shape[1]
        obj.offset, obj.gain = np.asarray(d["offset"]), np.asarray(d["gain"])
        return obj

    def reinit_phases(self, rng=None) -> SoS:
        """New random phases with the same wave vectors (an independent
        realisation of the same ACF)."""
        rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.phase = rng.random(self.phase.shape) * 2 * np.pi
        return self

    def remove_bias(self, extent: float | None = None, n_pos: int = 20000, rng=None) -> SoS:
        """Make the field zero-mean with unit variance over a region of size
        ``extent`` (default 20 decorrelation distances): a finite sum of
        sinusoids has a small random mean and variance error per
        realisation; this estimates both from ``n_pos`` random positions and
        corrects them in all later evaluations."""
        rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        ext = 20 * self.corr_dist if extent is None else extent
        self.offset, self.gain = 0.0, 1.0
        pos = rng.uniform(-ext / 2, ext / 2, (n_pos, 3))
        v = self.normal(pos)
        self.offset = v.mean(axis=0)
        self.gain = 1.0 / np.maximum(v.std(axis=0), 1e-12)
        return self

    # -- evaluation --------------------------------------------------------
    def _arg(self, pos):
        pos = np.asarray(pos, dtype=float)
        if pos.shape[-1] < self.dims:
            raise ValueError(f"positions need {self.dims} coordinates")
        x = pos[..., :self.dims]
        return np.einsum("...d,fnd->...fn", x, self.k) + self.phase

    def normal(self, pos) -> np.ndarray:
        """Standard-normal values at ``pos`` (..., >= dims); shape ``(..., n_fields)``,
        or ``(...)`` when ``n_fields == 1``."""
        v = self.scale * np.cos(self._arg(pos)).sum(axis=-1)
        v = (v - getattr(self, "offset", 0.0)) * getattr(self, "gain", 1.0)
        return v[..., 0] if self.n_fields == 1 else v

    __call__ = normal

    def uniform(self, pos, low: float = 0.0, high: float = 1.0) -> np.ndarray:
        """Uniform values in ``[low, high)``."""
        return low + (high - low) * np.clip(_norm_cdf(self.normal(pos)), 0.0, 1.0 - 1e-12)

    def integers(self, pos, n: int) -> np.ndarray:
        """Integers in ``0 .. n-1``, each equally likely."""
        return np.floor(self.uniform(pos) * n).astype(int)

    def map(self, x, y, z=None) -> np.ndarray:
        """Values on the grid ``x`` x ``y`` (x ``z``) for the first field, shape (ny, nx[, nz])."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if z is None:
            X, Y = np.meshgrid(x, y)
            P = np.stack([X, Y, np.zeros_like(X)], axis=-1)
        else:
            X, Y, Z = np.meshgrid(x, y, np.asarray(z, dtype=float))
            P = np.stack([X, Y, Z], axis=-1)
        v = self.normal(P)
        return v if self.n_fields == 1 else v[..., 0]

    # -- diagnostics ---------------------------------------------------------
    def acf_2d(self, extent: float | None = None, n: int = 101):
        """Two-dimensional autocorrelation as an image: ``(d, target, approx)``.

        ``d`` runs from ``-extent`` to ``extent`` (default: four decorrelation
        distances) in x and y; ``target`` is the requested ACF of the distance and
        ``approx`` the exact ACF of the sinusoids of the first field, both ``(n, n)``."""
        if self.dims < 2:
            raise ValueError("a 2-D autocorrelation needs dims=2 or 3")
        ext = 4 * self.corr_dist if extent is None else float(extent)
        d = np.linspace(-ext, ext, int(n))
        kx, ky = self.k[0, :, 0], self.k[0, :, 1]
        ex, ey = np.exp(1j * np.outer(d, kx)), np.exp(1j * np.outer(d, ky))
        approx = np.real(ey @ ex.T) / kx.size
        return d, self.target_acf(np.hypot(*np.meshgrid(d, d)).ravel()).reshape(d.size, d.size), approx

    def calc_mse(self, extent: float | None = None, n_dist: int = 40, n_directions: int = 10) -> dict:
        """Mean-square error in dB of this realisation's ACF against the target.

        ``core`` covers distances up to ``extent`` (default: four decorrelation
        distances), ``tail`` the range from there to twice that distance, and ``all`` both, over
        ``n_directions`` directions and all fields."""
        ext = 4 * self.corr_dist if extent is None else float(extent)
        dirs = np.ones((1, 1)) if self.dims == 1 else \
            _directions(n_directions, self.dims, np.random.default_rng(0))
        proj = np.einsum("md,fnd->mfn", dirs, self.k)
        d = np.linspace(0, 2 * ext, 2 * n_dist)
        err = np.stack([np.cos(proj * x).mean(-1) for x in d]) - self.target_acf(d)[:, None, None]
        e2 = np.mean(err ** 2, axis=(1, 2))
        core = d <= ext
        return {k: float(10 * np.log10(max(np.mean(v), 1e-30)))
                for k, v in (("core", e2[core]), ("tail", e2[~core]), ("all", e2))}

    def target_acf(self, d) -> np.ndarray:
        return acf_function(self.acf, self.corr_dist)(d)

    def acf_approx(self, d, direction=None) -> np.ndarray:
        """ACF of this realisation along ``direction`` (default: averaged over directions)."""
        d = np.asarray(d, dtype=float)
        if direction is None:
            if self.dims == 1:
                dirs = np.array([[1.0]])
            else:
                dirs = _directions(64, self.dims, np.random.default_rng(0))
        else:
            dirs = np.atleast_2d(np.asarray(direction, dtype=float))[:, :self.dims]
            dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        proj = np.einsum("md,fnd->mfn", dirs, self.k)                   # (m, F, N)
        c = np.cos(proj[None] * d[:, None, None, None]).mean(axis=-1)   # (d, m, F)
        return c.mean(axis=(1, 2))

    def acf_estimate(self, n_pos: int = 4000, d=None, rng=None):
        """ACF of this realisation estimated from samples: ``n_pos`` random anchor
        points spread over 100 decorrelation distances, each paired with a point at
        distance ``d`` in a random direction (Pearson correlation per distance).
        Returns ``(d, rho)``."""
        rng = np.random.default_rng(rng)
        d = np.linspace(0, 3 * self.corr_dist, 16) if d is None else np.asarray(d, dtype=float)
        p = np.zeros((n_pos, 3))
        p[:, :self.dims] = (rng.random((n_pos, self.dims)) - 0.5) * 100 * self.corr_dist
        v0 = self.normal(p)
        v0 = v0 if v0.ndim == 1 else v0[:, 0]
        out = []
        for dist in d:
            u = np.zeros((n_pos, 3))
            u[:, :self.dims] = _directions(n_pos, self.dims, rng)
            v1 = self.normal(p + dist * u)
            v1 = v1 if v1.ndim == 1 else v1[:, 0]
            out.append(np.corrcoef(v0, v1)[0, 1])
        return d, np.array(out)


class DualSoS:
    """Reciprocal fields of two positions, ``f(a, b) = f(b, a)``, for links where both
    ends move (device-to-device). Moving either end by ``r`` decorrelates the value as
    the ACF of ``r`` once the two devices are a few decorrelation distances apart."""

    def __init__(self, corr_dist: float = 10.0, acf="comb", n_sinusoids: int = 300,
                 dims: int = 3, n_fields: int = 1, rng=None):
        rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.a = SoS(corr_dist, acf, n_sinusoids, dims, n_fields, rng)
        self.b = SoS(corr_dist, acf, n_sinusoids, dims, n_fields, rng)
        self.n_fields = n_fields
        self.dims = dims

    def normal(self, pos_a, pos_b) -> np.ndarray:
        pa = np.asarray(pos_a, dtype=float)[..., :self.dims]
        pb = np.asarray(pos_b, dtype=float)[..., :self.dims]
        ka, kb, ph = self.a.k, self.b.k, self.a.phase
        arg1 = np.einsum("...d,fnd->...fn", pa, ka) + np.einsum("...d,fnd->...fn", pb, kb) + ph
        arg2 = np.einsum("...d,fnd->...fn", pb, ka) + np.einsum("...d,fnd->...fn", pa, kb) + ph
        sep = np.linalg.norm(pa - pb, axis=-1)[..., None]
        rho = self.a.target_acf(sep)
        n = self.a.n_sinusoids
        v = (np.cos(arg1) + np.cos(arg2)).sum(axis=-1) / np.sqrt(n * (1.0 + rho ** 2))
        return v[..., 0] if self.n_fields == 1 else v

    __call__ = normal

    def uniform(self, pos_a, pos_b, low=0.0, high=1.0):
        return low + (high - low) * np.clip(_norm_cdf(self.normal(pos_a, pos_b)), 0.0, 1.0 - 1e-12)


# ---------------------------------------------------------------------------
def _seeded(seed, key) -> np.random.Generator:
    entropy = [zlib.crc32(key_text(k).encode()) for k in key]
    return np.random.default_rng(np.random.SeedSequence([0 if seed is None else seed] + entropy))


def randn(corr_dist, pos, acf="comb", n_sinusoids=300, dims=3, seed=None, pos_b=None):
    """Spatially correlated standard-normal numbers, one row per decorrelation distance:
    shape ``(len(corr_dist), n_positions)``. ``pos_b`` (same shape as ``pos``) gives
    reciprocal two-position values for device-to-device links."""
    cds = np.atleast_1d(np.asarray(corr_dist, dtype=float))
    pos = np.atleast_2d(np.asarray(pos, dtype=float))
    out = []
    for i, cd in enumerate(cds):
        rng = _seeded(seed, ("randn", i, float(cd)))
        if pos_b is None:
            out.append(SoS(cd, acf, n_sinusoids, dims, 1, rng).normal(pos))
        else:
            out.append(DualSoS(cd, acf, n_sinusoids, dims, 1, rng).normal(pos, np.atleast_2d(pos_b)))
    return np.array(out)


def rand(corr_dist, pos, acf="comb", n_sinusoids=300, dims=3, seed=None, pos_b=None):
    """Spatially correlated uniform numbers in [0, 1); see :func:`randn`."""
    return np.clip(_norm_cdf(randn(corr_dist, pos, acf, n_sinusoids, dims, seed, pos_b)), 0, 1 - 1e-12)


def randi(corr_dist, pos, imax: int, acf="comb", n_sinusoids=300, dims=3, seed=None, pos_b=None):
    """Spatially correlated integers in 1 .. imax; see :func:`randn`."""
    return np.floor(rand(corr_dist, pos, acf, n_sinusoids, dims, seed, pos_b) * imax).astype(int) + 1
