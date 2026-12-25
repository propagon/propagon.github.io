"""Spatially correlated Gaussian random fields.

Large-scale parameters, shadow fading and the LOS/NLOS state must vary smoothly
when a terminal moves, and two terminals close to each other must see similar
values (TR 38.901 Sec. 7.6.3). Propagon evaluates these quantities on
continuous random fields built as a sum of sinusoids (SoS). With wave vectors
drawn from the 2-D spectrum of the exponential autocorrelation function,

    E[f(x) f(x + r)] = exp(-|r| / d_corr),

exactly in expectation, for any ``d_corr``. Unlike a gridded filter, the field
can be evaluated at any position, so tracks of any length and resolution are
spatially consistent at no extra cost.
"""
from __future__ import annotations

import zlib

import numpy as np


def key_text(x) -> str:
    """``repr`` as NumPy 2 writes it, also with older versions: seeds are made
    from it, and the same seed has to give the same channels everywhere."""
    if int(np.__version__.split(".")[0]) >= 2:
        return repr(x)
    if isinstance(x, np.bool_):
        return f"np.{bool(x)}_"
    if isinstance(x, np.generic):
        return f"np.{type(x).__name__}({x!r})"
    if type(x) is tuple:
        return "(" + ", ".join(map(key_text, x)) + (",)" if len(x) == 1 else ")")
    if type(x) is list:
        return "[" + ", ".join(map(key_text, x)) + "]"
    if type(x) is dict:
        return "{" + ", ".join(f"{key_text(k)}: {key_text(v)}" for k, v in x.items()) + "}"
    return repr(x)



class GaussianField:
    """Zero-mean, unit-variance 2-D Gaussian field with exponential ACF.

    Parameters
    ----------
    corr_dist:
        Decorrelation distance in metres (``exp(-1)`` correlation point).
    rng:
        ``numpy.random.Generator`` used to draw the field.
    n_sinusoids:
        Number of sinusoids. 512 gives a distribution that is Gaussian to
        within about 1 % in the tails relevant for channel modelling.
    """

    def __init__(self, corr_dist: float, rng: np.random.Generator, n_sinusoids: int = 512):
        self.corr_dist = float(corr_dist)
        n = n_sinusoids
        u = rng.random(n)
        # radial wavenumber CDF for the 2-D exponential ACF: F(k) = 1 - 1/sqrt(1+(k d)^2)
        kd = np.sqrt(1.0 / (1.0 - u) ** 2 - 1.0)
        k = kd / max(self.corr_dist, 1e-9)
        a = rng.random(n) * 2 * np.pi
        self.k = np.stack([k * np.cos(a), k * np.sin(a)], axis=1)
        self.phase = rng.random(n) * 2 * np.pi
        self.scale = np.sqrt(2.0 / n)

    def __call__(self, xy) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)[..., :2]
        if self.corr_dist <= 0:
            raise ValueError("corr_dist must be positive")
        arg = xy @ self.k.T + self.phase
        return self.scale * np.cos(arg).sum(axis=-1)


class FieldBank:
    """Lazily created, reproducible fields keyed by a tuple (e.g. tx, state, name).

    ``acf``, ``n_sinusoids`` and ``dims`` choose the generator: the default
    (exponential ACF, 512 sinusoids, horizontal plane) is :class:`GaussianField`
    as in Propagon 1.0-1.3; anything else uses :class:`propagon.sos.SoS`.
    """

    def __init__(self, seed: int | None, acf="exp", n_sinusoids: int = 512, dims: int = 2):
        self.seed = seed
        self.acf = acf
        self.n_sinusoids = int(n_sinusoids)
        self.dims = int(dims)
        self._fields: dict = {}

    @property
    def legacy(self) -> bool:
        return self.acf == "exp" and self.n_sinusoids == 512 and self.dims == 2

    def _rng(self, full):
        entropy = [zlib.crc32(key_text(k).encode()) for k in full]
        ss = np.random.SeedSequence([0 if self.seed is None else self.seed] + entropy)
        return np.random.default_rng(ss)

    def get(self, key: tuple, corr_dist: float):
        full = key + (float(corr_dist),)
        if full not in self._fields:
            if self.legacy:
                self._fields[full] = GaussianField(corr_dist, self._rng(full))
            else:
                from .sos import SoS
                self._fields[full] = SoS(corr_dist, self.acf, self.n_sinusoids, self.dims, 1,
                                         self._rng(full))
        return self._fields[full]

    def multi(self, key: tuple, corr_dist: float, n_fields: int, dual: bool = False):
        """``n_fields`` independent fields in one generator (small-scale variables)."""
        from .sos import SoS, DualSoS
        full = ("multi",) + key + (float(corr_dist), int(n_fields), bool(dual))
        if full not in self._fields:
            acf = "exp" if self.legacy else self.acf
            n_sin = 300 if self.legacy else self.n_sinusoids
            cls = DualSoS if dual else SoS
            self._fields[full] = cls(corr_dist, acf, n_sin, self.dims, n_fields, self._rng(full))
        return self._fields[full]


def _phi(x):
    from .sos import _norm_cdf
    return np.clip(_norm_cdf(x), 0.0, 1.0 - 1e-12)


class SpatialRNG:
    """Drop-in for the few ``numpy.random.Generator`` methods used to draw clusters,
    returning spatially consistent values (TR 38.901 Sec. 7.6.3.1).

    The k-th call returns values of the k-th set of independent fields evaluated
    at ``pos`` (and ``pos_b`` for links where both ends move), so two nearby
    receivers, or one receiver at two nearby positions, draw similar clusters.
    ``integers`` (used only to seed auxiliary generators) falls back to ``rng``.
    """

    def __init__(self, bank: FieldBank, key: tuple, pos, corr_dist: float, rng,
                 pos_b=None):
        self.bank, self.key, self.corr = bank, key, float(corr_dist)
        self.pos = np.asarray(pos, dtype=float)
        self.pos_b = None if pos_b is None else np.asarray(pos_b, dtype=float)
        self.rng = rng
        self.k = 0

    def _normal(self, size):
        shape = (size,) if np.isscalar(size) else tuple(size)
        n = int(np.prod(shape)) if shape else 1
        f = self.bank.multi(self.key + (self.k,), self.corr, n, dual=self.pos_b is not None)
        self.k += 1
        v = f.normal(self.pos, self.pos_b) if self.pos_b is not None else f.normal(self.pos)
        return np.asarray(v, dtype=float).reshape(shape)

    def standard_normal(self, size=None):
        return self._normal(1 if size is None else size)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return loc + scale * self.standard_normal(size)

    def random(self, size=None):
        return _phi(self.standard_normal(size))

    def uniform(self, low=0.0, high=1.0, size=None):
        return low + (high - low) * self.random(size)

    def choice(self, a, size=None):
        a = np.asarray(a)
        u = self.random(size)
        return a[np.minimum((u * a.size).astype(int), a.size - 1)]

    def permutation(self, x):
        x = np.asarray(x)
        return x[np.argsort(self.random(x.shape[0]))]

    def integers(self, *args, **kw):
        return self.rng.integers(*args, **kw)

    def beta(self, *args, **kw):
        return self.rng.beta(*args, **kw)
