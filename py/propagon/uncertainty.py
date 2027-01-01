"""How uncertain a result is (error bars).

Two different things make a simulated number uncertain, and Propagon never adds them up silently:

* **Random runs** (``kind="runs"``). Another seed gives another number: fewer users, drops or transport blocks, a wider
  interval. More runs make it as narrow as you like. It says how well the *simulation* is known, not how close it is to
  the real world. :func:`proportion_interval` for error rates, :func:`mean_interval` for one value per independent
  repeat, :func:`paired_difference` for two variants run with the same seeds, :func:`pooled_interval` for anything else,
  such as a percentile over pooled users.
* **Model error** (``kind="model"``). The real level at a place differs from the prediction. More runs do not make it
  smaller. A :class:`ModelError` states it: a mean and a spread in dB, and where they come from. The 3GPP models carry
  theirs, the shadow fading of the scenario (:meth:`ModelError.from_scenario`). A ray tracer has none of its own. It has
  to come from a comparison with measurements (:meth:`ModelError.from_comparison`), so Propagon asks for it and does not
  assume one.

::

    kpis(run_drops(net, n_drops=8)).intervals()["se_avg"]          # 5.31 (5.12 to 5.50, 95 %)
    link = run_coded(carrier, n_blocks=200); link.bler_interval()  # (low, high) per SNR

    err = pg.ModelError.from_comparison(predicted_dbm, measured_dbm, positions=xy)
    bars = coverage_map(sites, x, y, scene=scene).error_bars(err)
    bars.low_dbm, bars.high_dbm                                    # per point
    bars.coverage(rx_dbm=-100)                                     # share of the area, with its interval
    bars.probability(rx_dbm=-100)                                  # per point: chance that the level is reached
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import numpy as np

__all__ = ["Estimate", "ModelError", "MapErrorBars", "mean_interval", "measured_errors", "paired_difference",
           "pooled_interval", "proportion_interval", "rare_rate_interval", "student_t"]


# --------------------------------------------------------------------------- #
# Random runs
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Estimate:
    """A number with its interval ``low`` to ``high`` at confidence ``level``.

    ``kind`` says what the interval covers: ``"runs"`` (the spread between random runs) or ``"model"`` (the error of the
    model against the real world). ``n`` is the number of independent repeats or draws behind it. Without an interval
    ``low`` and ``high`` are NaN, and ``note`` says why."""

    value: float
    low: float
    high: float
    level: float = 0.95
    n: int = 0
    kind: str = "runs"
    note: str = ""

    def __float__(self) -> float:
        return float(self.value)

    @property
    def known(self) -> bool:
        """Whether there is an interval."""
        return math.isfinite(self.low) and math.isfinite(self.high)

    def __str__(self) -> str:
        if not self.known:
            return f"{self.value:.4g} (no interval: {self.note})" if self.note else f"{self.value:.4g} (no interval)"
        return f"{self.value:.4g} ({self.low:.4g} to {self.high:.4g}, {100 * self.level:g} %)"

    def as_dict(self) -> dict:
        """For JSON: numbers that are not finite become ``None``."""
        f = lambda v: float(v) if math.isfinite(v) else None                       # noqa: E731
        out = dict(value=f(self.value), low=f(self.low), high=f(self.high), level=self.level, n=self.n, kind=self.kind)
        return dict(out, note=self.note) if self.note else out


def _level(level: float) -> float:
    if not 0.0 < level < 1.0:
        raise ValueError("level is a probability between 0 and 1, such as 0.95")
    return float(level)


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function (continued fraction, modified Lentz)."""
    if x <= 0.0 or x >= 1.0:
        return float(x >= 1.0)
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc(b, a, 1.0 - x)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)) / a
    tiny = 1e-300
    c, d = 1.0, 1.0 / (1.0 - (a + b) * x / (a + 1.0) or tiny)
    h = d
    for m in range(1, 500):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 / (1.0 + num * d or tiny)
            c = 1.0 + num / c or tiny
            h *= c * d
        if abs(c * d - 1.0) < 1e-14:
            break
    return front * h


@lru_cache(maxsize=256)
def student_t(level: float, dof: float) -> float:
    """Half width of the central interval that holds ``level`` of Student's t distribution with ``dof`` degrees of freedom
    (``dof=math.inf``: the normal distribution)."""
    level = _level(level)
    if not dof > 0:
        return float("nan")
    if math.isinf(dof):
        return NormalDist().inv_cdf(0.5 + level / 2)
    lo, hi = 0.0, 1.0                                        # x = dof / (dof + t^2): P(|t| > T) = I_x(dof / 2, 1 / 2)
    for _ in range(200):
        x = 0.5 * (lo + hi)
        lo, hi = (x, hi) if _betainc(dof / 2, 0.5, x) < 1.0 - level else (lo, x)
    x = 0.5 * (lo + hi)
    return math.sqrt(dof * (1.0 - x) / x)


def proportion_interval(k, n, level: float = 0.95) -> tuple:
    """``(low, high)`` of a rate of ``k`` out of ``n`` independent trials (Wilson score interval; arrays allowed).

    Unlike ``k / n`` plus or minus a standard error it stays right for rates close to 0 and 1: with no error in 100
    blocks the block error rate is between 0 and 3.7 %, and not "0". ``n = 0`` gives 0 to 1."""
    z2 = student_t(level, math.inf) ** 2
    k, n = np.broadcast_arrays(np.asarray(k, float), np.asarray(n, float))
    if np.any(k < 0) or np.any(k > n * (1 + 1e-12)):
        raise ValueError("k counts some of the n trials: 0 <= k <= n")
    m = np.where(n > 0, n, 1.0)
    p = np.minimum(k / m, 1.0)
    mid = (p + z2 / (2 * m)) / (1 + z2 / m)
    half = np.sqrt(z2 * (p * (1 - p) / m + z2 / (4 * m * m))) / (1 + z2 / m)
    low = np.where((k <= 0) | (n <= 0), 0.0, np.clip(mid - half, 0, 1))
    high = np.where((k >= n) | (n <= 0), 1.0, np.clip(mid + half, 0, 1))
    return (float(low), float(high)) if low.ndim == 0 else (low, high)


def mean_interval(values, level: float = 0.95) -> Estimate:
    """Mean of one value per *independent* repeat, with its Student t interval.

    A repeat is a whole simulation with its own seed. The users of one simulation are not repeats: they share the cells
    and the interference, thus they are not independent of each other. Repeats that all give the same value, such as an
    error rate of 0, show no spread and get no interval: rare errors need more of them, not the claim that there are none."""
    level = _level(level)
    v = np.asarray(values, float).ravel()
    n = v.size
    if not n:
        raise ValueError("no values")
    m = float(v.mean())
    if n < 2:
        return Estimate(m, math.nan, math.nan, level, n, note="one repeat: run at least two, better five or more")
    if not np.isfinite(v).all():
        return Estimate(m, math.nan, math.nan, level, n, note="a repeat has no finite value")
    if np.ptp(v) == 0:                                       # such as no lost block in any drop: not "certainly 0"
        return Estimate(m, math.nan, math.nan, level, n, note="the same in every repeat: they show no spread")
    half = student_t(level, n - 1) * float(v.std(ddof=1)) / math.sqrt(n)
    return Estimate(m, m - half, m + half, level, n)


def paired_difference(a, b, level: float = 0.95) -> Estimate:
    """Mean of ``a - b`` over repeats in which both variants ran with the same seeds (``a[j]`` and ``b[j]`` belong
    together). Users, shadowing and fading are then the same for both, and most of the spread between the repeats
    cancels: a much narrower interval than that of two separate means. If it does not contain 0, the difference is more
    than chance at this ``level``."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.shape != b.shape:
        raise ValueError("a and b need one value each per repeat, from the same seeds")
    return mean_interval(a - b, level)


def pooled_interval(statistic, repeats, level: float = 0.95, bounds: tuple = (-math.inf, math.inf)) -> Estimate:
    """``statistic(repeats)`` with an interval over the independent ``repeats`` (a list, for example one entry per drop).

    For numbers that are not a mean over the repeats, such as a percentile of the pooled users. The value comes from all
    repeats together, and the half width from the spread of ``statistic([one repeat])`` (Student t). For a mean over equal
    repeats it is exactly :func:`mean_interval`. ``bounds`` cuts the interval to possible values, such as ``(0, 1)``."""
    items = list(repeats)
    if not items:
        raise ValueError("no repeats")
    return _around(float(statistic(items)), [float(statistic([r])) for r in items], level, bounds)


def _around(value, singles, level, bounds=(-math.inf, math.inf)) -> Estimate:
    e = mean_interval(singles, level)
    if not e.known or not math.isfinite(value):
        return Estimate(value, math.nan, math.nan, e.level, e.n, note=e.note or "the value is not finite")
    half = (e.high - e.low) / 2
    return Estimate(value, max(value - half, bounds[0]), min(value + half, bounds[1]), e.level, e.n)


def rare_rate_interval(rates, largest: float = 1.0, level: float = 0.95) -> tuple:
    """``(low, high)`` of the mean of one error rate per independent repeat, when a few bad repeats make most of the
    errors, as deep fades do for bit errors. ``rates`` has the repeats along its first axis.

    The usual interval is then far too narrow, because the worst repeats have most often not been seen yet. Here the mean
    follows a gamma distribution, and the upper end adds one more repeat with the rate ``largest`` (0.5 for bit errors):
    the idea of Fay and Feuer (Statistics in Medicine 16, 1997), with the variance of the sample. It errs on the wide
    side. NaN with a single repeat."""
    r = np.asarray(rates, float)
    n = r.shape[0]
    y = r.mean(axis=0)
    if n < 2:
        return np.full(y.shape, math.nan), np.full(y.shape, math.nan)
    t, v, w = student_t(level, n - 1), r.var(axis=0, ddof=1) / n, largest / n

    def quantile(m, var, z):                                 # gamma distribution (Wilson and Hilferty)
        k = 9 * m * m / np.maximum(var, 1e-300)
        return m * np.maximum(1 - 1 / k + z / np.sqrt(k), 0.0) ** 3
    low = np.where(y > 0, quantile(np.maximum(y, 1e-150), v, -t), 0.0)
    return low, np.minimum(quantile(y + w, v + w * w, t), largest)


# --------------------------------------------------------------------------- #
# Model error
# --------------------------------------------------------------------------- #

def _pair(v) -> tuple:
    """(LOS, NLOS) from one number or a pair."""
    a = np.asarray(v, float).ravel()
    if a.size not in (1, 2) or not np.isfinite(a).all():
        raise ValueError("give one number, or a pair (with line of sight, without)")
    return float(a[0]), float(a[-1])


@dataclass(frozen=True)
class ModelError:
    """How far a predicted level is from the real one, in dB.

    ``mean_db`` is the average of prediction minus measurement (positive: the prediction is too strong) and ``sd_db`` the
    spread around it from point to point. Both take one number, or a pair ``(with line of sight, without)``. Neighbouring
    points err alike: ``corr_distance_m`` is the distance at which the correlation has fallen to 1/e (also a pair).
    ``site_correlation`` is the share that all base stations have in common at a point, because it comes from the
    surroundings of the phone.

    ``place_db`` is the spread of the average error from place to place, found over ``places`` places. An error measured
    in one place says nothing about it. ``source`` names the comparison, and ``n`` its number of points.

    The defaults of ``corr_distance_m`` and ``site_correlation`` are choices of Propagon. They do not change the band at
    a point much, but they do change the interval of a whole area: errors that vary from point to point average out over
    an area, and errors that all points share do not."""

    sd_db: float | tuple
    mean_db: float | tuple = 0.0
    corr_distance_m: float | tuple = 50.0
    site_correlation: float = 0.5
    place_db: float = 0.0
    places: int = 1
    n: int = 0
    source: str = ""
    note: str = ""

    def __post_init__(self):
        if min(_pair(self.sd_db)) < 0 or self.place_db < 0:
            raise ValueError("a spread in dB cannot be negative")
        if min(_pair(self.corr_distance_m)) <= 0:
            raise ValueError("corr_distance_m must be positive")
        if not 0.0 <= self.site_correlation <= 1.0:
            raise ValueError("site_correlation is between 0 and 1")
        _pair(self.mean_db)

    @property
    def by_los(self) -> bool:
        """Whether the error differs with and without line of sight."""
        return any(a != b for a, b in map(_pair, (self.sd_db, self.mean_db, self.corr_distance_m)))

    @classmethod
    def from_scenario(cls, scenario="UMa", fc: float = 3.5e9, h_bs: float | None = None, h_ut: float = 1.5,
                      distance: float = 200.0) -> "ModelError":
        """The spread that a 3GPP scenario itself states around its median loss: the shadow fading of its path loss
        table, with its decorrelation distance, independent from site to site. Take it for maps of the path loss
        formulas in the kind of place the scenario describes. A particular city can also differ in the mean."""
        sc = _scenario(scenario)
        h = float(sc.h_bs_default if h_bs is None else h_bs)
        d3 = math.hypot(distance, h - h_ut)
        sd = tuple(float(np.max(sc.pathloss(np.array([distance]), np.array([d3]), h, np.array([h_ut]), fc / 1e9, los)[1]))
                   for los in (True, False))
        return cls(sd, 0.0, _sf_distance(sc, fc, distance, h, h_ut), site_correlation=0.0,
                   source=f"shadow fading of scenario {getattr(sc, 'name', scenario)}")

    @classmethod
    def from_comparison(cls, predicted, measured, los=None, positions=None, place=None, corr_distance_m=None,
                        site_correlation: float = 0.5, source: str = "", min_points: int = 20) -> "ModelError":
        """The error found in a comparison: ``predicted`` and ``measured`` levels of the same points, both in dBm or both
        as path gain in dB.

        ``los`` (one bool per point) separates points with and without line of sight. ``positions (n, 2)`` in metres
        give the distance over which errors stay alike. ``place`` (one label per point) names the city or area of every
        point: with two or more, the spread between places is found too, and it is what matters for a new place.
        Points without a predicted or measured level are left out, and ``note`` counts them.

        If the prediction was fitted to these same measurements, the error comes out too small for any other place."""
        p, m = np.asarray(predicted, float).ravel(), np.asarray(measured, float).ravel()
        if p.shape != m.shape:
            raise ValueError("predicted and measured need the same points")
        ok = np.isfinite(p) & np.isfinite(m)
        e = (p - m)[ok]
        if e.size < min_points:
            raise ValueError(f"{e.size} points with both levels: too few to state an error (min_points={min_points})")
        lab = np.zeros(e.size, int) if place is None else np.unique(np.asarray(place).ravel()[ok], return_inverse=True)[1].ravel()
        K = int(lab.max()) + 1
        masks = [np.ones(e.size, bool)] * 2
        if los is not None:
            v = np.asarray(los, bool).ravel()[ok]
            if min(v.sum(), (~v).sum()) < min_points:
                raise ValueError(f"fewer than {min_points} points with or without line of sight: leave los out")
            masks = [v, ~v]
        mean, sd, dist = [], [], []
        xy = None if positions is None else np.asarray(positions, float).reshape(p.size, -1)[ok, :2]
        for q in masks:
            in_place = [e[q & (lab == k)] for k in range(K)]
            in_place = [g for g in in_place if g.size > 1]
            if not in_place:
                raise ValueError("every place needs at least two points")
            mean.append(float(np.mean([g.mean() for g in in_place])))
            sd.append(float(np.sqrt(np.mean([g.var(ddof=1) for g in in_place]))))
            dist.append(_error_distance(e[q], xy[q], lab[q]) if xy is not None else None)
        given = _pair(corr_distance_m) if corr_distance_m is not None else (50.0, 50.0)
        dist = given if corr_distance_m is not None or None in dist else tuple(dist)
        between = 0.0
        if K > 1:                                            # a new place: spread of the means, and that of their average
            rest = e - np.where(masks[0], mean[0], mean[1])
            between = float(np.std([rest[lab == k].mean() for k in range(K)], ddof=1)) * math.sqrt(1 + 1 / K)
        notes = []
        if (~ok).any():
            notes.append(f"{int((~ok).sum())} of {ok.size} points had no predicted or measured level and are left out")
        if K == 1:
            notes.append("from one place: other places can differ by more")
        one = lambda t: t[0] if los is None else tuple(t)                         # noqa: E731
        return cls(one(sd), one(mean), one(dist), site_correlation, between, K, int(e.size), source, "; ".join(notes))

    def band(self, los=False, level: float = 0.95) -> tuple:
        """``(low, high)`` in dB to add to a predicted level: the real level lies between with probability ``level``.
        ``los`` can be an array."""
        i = np.where(np.asarray(los, bool), 0, 1)
        mean, sd = np.array(_pair(self.mean_db))[i], np.array(_pair(self.sd_db))[i]
        if self.place_db > 0:                                # normal spread plus the scaled t of a new place
            rng = np.random.default_rng(0)
            z, t = rng.standard_normal(200_000), self._offset(rng, 200_000)
            half = np.array([np.quantile(np.abs(s * z + t), _level(level)) for s in _pair(self.sd_db)])[i]
        else:
            half = student_t(level, math.inf) * sd
        lo, hi = -mean - half, -mean + half
        return (float(lo), float(hi)) if np.ndim(lo) == 0 else (lo, hi)

    def _offset(self, rng, size=None):
        """Error of the average level at a new place: scaled t with few places, normal if ``place_db`` was only stated."""
        if self.place_db <= 0:
            return 0.0 if size is None else np.zeros(size)
        return self.place_db * (rng.standard_t(self.places - 1, size) if self.places > 1 else rng.standard_normal(size))


def _scenario(scenario):
    from .scenarios import get_scenario
    return get_scenario(scenario) if isinstance(scenario, str) else scenario


def _sf_distance(sc, fc, d2d, h_bs, h_ut) -> tuple:
    """Decorrelation distance of the shadow fading (LOS, NLOS)."""
    out = []
    for state in ("LOS", "NLOS"):
        cd = sc.params(state, fc / 1e9, d2d, h_ut, h_bs).corr_dist
        out.append(float(cd.get("SF", 10.0)) if isinstance(cd, dict) else 10.0)
    return tuple(out)


def _error_distance(e, xy, lab, max_points: int = 2000) -> float | None:
    """Distance (m) at which the correlation of the errors falls below 1/e; ``None`` if the points do not show it."""
    acc: dict = {}
    for k in np.unique(lab):
        q = np.flatnonzero(lab == k)
        if q.size < 20:
            continue
        if q.size > max_points:
            q = np.random.default_rng(0).choice(q, max_points, replace=False)
        r = e[q] - e[q].mean()
        i, j = np.triu_indices(q.size, 1)
        d = np.hypot(*(xy[q[i]] - xy[q[j]]).T)
        b = np.floor(np.log2(np.maximum(d, 1.0)) * 2).astype(int)               # two bins per doubling
        c = r[i] * r[j] / max(float(np.mean(r * r)), 1e-30)
        for h in np.unique(b):
            m = b == h
            s = acc.setdefault(int(h), [0.0, 0.0, 0])
            s[0] += float(c[m].sum())
            s[1] += float(d[m].sum())
            s[2] += int(m.sum())
    last = (0.0, 1.0)
    for h in sorted(acc):
        c, d, n = acc[h]
        if n < 30:
            continue
        c, d = c / n, d / n
        if c < math.exp(-1):
            w = (last[1] - math.exp(-1)) / max(last[1] - c, 1e-12)
            return float(max(last[0] + w * (d - last[0]), 1.0))
        last = (d, c)
    return None


def measured_errors() -> dict:
    """Errors against real measurements that Propagon's own comparisons found, as :class:`ModelError` by name.

    ``source`` and ``note`` say what was measured, where and in which band. None of them is ever chosen for you: an error
    holds for the kind of place, the frequencies and the model it was measured with."""
    d = json.loads((Path(__file__).parent / "data" / "measured_errors.json").read_text(encoding="utf-8"))
    keys = ("sd_db", "mean_db", "corr_distance_m", "site_correlation", "place_db", "places", "n", "source", "note")
    fix = lambda v: tuple(v) if isinstance(v, list) else v                        # noqa: E731
    return {name: ModelError(**{k: fix(v[k]) for k in keys if k in v}) for name, v in d["errors"].items()}


# --------------------------------------------------------------------------- #
# Error bars of maps
# --------------------------------------------------------------------------- #

class _Fields:
    """Independent draws of a normal random field at fixed points, correlation ``exp(-distance / d)``.

    Made on a torus with the fast Fourier transform, in steps of a fifth of ``d``; every point takes the nearest cell."""

    def __init__(self, points, d: float, rng, max_cells: int = 4_000_000):
        p = np.asarray(points, float)
        self.rng, self.spare = rng, None
        step = d / 5
        size = np.ptp(p, axis=0) if len(p) else np.zeros(p.shape[1])
        p, size = p[:, size > step], size[size > step]
        if not size.size:
            self.shape = None                                # all points within one cell
            self.n = len(p)
            return
        while np.prod(np.ceil((size + 3 * d) / step) + 1) > max_cells:
            step *= 1.2
        n = np.ceil((size + 3 * d) / step).astype(int) + 1
        self.shape = tuple(int(v) for v in n)
        ax = [np.minimum(np.arange(k), k - np.arange(k)) * step for k in self.shape]
        r = np.sqrt(sum(np.square(a) for a in np.meshgrid(*ax, indexing="ij", sparse=True)))
        ev = np.maximum(np.fft.fftn(np.exp(-r / d)).real, 0.0)
        self.root = np.sqrt(ev / ev.sum())
        self.idx = np.ravel_multi_index(tuple(np.rint((p - p.min(0)) / step).astype(int).T), self.shape)

    def draw(self) -> np.ndarray:
        if self.shape is None:
            return np.full(self.n, self.rng.standard_normal())
        if self.spare is not None:
            out, self.spare = self.spare, None
            return out
        w = self.rng.standard_normal(self.shape) + 1j * self.rng.standard_normal(self.shape)
        f = np.fft.fftn(self.root * w).ravel()[self.idx]     # the real and the imaginary part are independent fields
        self.spare = f.imag
        return f.real


@dataclass
class MapErrorBars:
    """Error bars of a map: ``draws`` possible real levels at every point, made from the map and a :class:`ModelError`.

    ``low_dbm`` and ``high_dbm`` bound the received power of the best server at every point with probability ``level``,
    ``low_sinr_db`` and ``high_sinr_db`` its SINR (arrays of the shape of the map, NaN where it has no points). They are
    bands for one point at a time. For an area use :meth:`coverage`: its interval takes into account that neighbouring
    points err alike.

    A point without any path stays without signal: no error in dB can bring it back. ``no_signal`` is their share."""

    error: ModelError
    level: float
    rx: np.ndarray
    sinr: np.ndarray
    index: np.ndarray
    shape: tuple
    weights: np.ndarray
    no_signal: float = 0.0
    info: dict = field(default_factory=dict)

    @property
    def draws(self) -> int:
        return self.rx.shape[0]

    def _full(self, v):
        out = np.full(int(np.prod(self.shape)), np.nan)
        out[self.index] = v
        return out.reshape(self.shape)

    def _edge(self, a, upper):
        q = 0.5 + self.level / 2 if upper else 0.5 - self.level / 2
        return self._full(np.quantile(a, q, axis=0, method="nearest"))

    @property
    def low_dbm(self) -> np.ndarray:
        return self._edge(self.rx, False)

    @property
    def high_dbm(self) -> np.ndarray:
        return self._edge(self.rx, True)

    @property
    def low_sinr_db(self) -> np.ndarray:
        return self._edge(self.sinr, False)

    @property
    def high_sinr_db(self) -> np.ndarray:
        return self._edge(self.sinr, True)

    def _reached(self, rx_dbm, sinr_db):
        ok = np.ones(self.rx.shape, bool)
        if rx_dbm is not None:
            ok &= self.rx >= rx_dbm
        if sinr_db is not None:
            ok &= self.sinr >= sinr_db
        return ok

    def probability(self, rx_dbm: float | None = None, sinr_db: float | None = None) -> np.ndarray:
        """Per point: the probability that the real level reaches ``rx_dbm`` and/or the SINR ``sinr_db``."""
        return self._full(self._reached(rx_dbm, sinr_db).mean(0))

    def _estimate(self, v) -> Estimate:
        v = v[np.isfinite(v)]
        if not v.size:
            return Estimate(math.nan, math.nan, math.nan, self.level, 0, "model", "no signal")
        lo, hi = np.quantile(v, [0.5 - self.level / 2, 0.5 + self.level / 2])
        return Estimate(float(v.mean()), float(lo), float(hi), self.level, int(v.size), "model", self.error.note)

    def coverage(self, rx_dbm: float | None = None, sinr_db: float | None = None) -> Estimate:
        """Share of the area that reaches ``rx_dbm`` and/or ``sinr_db``, with its interval. The value is the expected
        share. It can differ from the share of the map itself, which has no spread around the predicted level."""
        return self._estimate(self._reached(rx_dbm, sinr_db) @ self.weights)

    def _over_area(self, a, q):
        fin = np.where(np.isfinite(a), a, np.nan)
        with np.errstate(all="ignore"):
            return np.nanquantile(fin, q, axis=1) if np.isfinite(a).any(1).all() else np.full(len(a), np.nan)

    def summary(self, rx_dbm: float = -100.0, sinr_db: float = 0.0) -> dict:
        """The numbers of the map's own ``summary``, each as an :class:`Estimate`, and where the error comes from."""
        return dict(coverage_rx=self.coverage(rx_dbm=rx_dbm), coverage_sinr=self.coverage(sinr_db=sinr_db),
                    median_rx_dbm=self._estimate(self._over_area(self.rx, 0.5)),
                    median_sinr_db=self._estimate(self._over_area(self.sinr, 0.5)),
                    sinr_5pct_db=self._estimate(self._over_area(self.sinr, 0.05)),
                    no_signal=self.no_signal, level=self.level, error_source=self.error.source, note=self.error.note)


def _db(p):
    with np.errstate(divide="ignore"):
        return 10 * np.log10(p)


def map_error_bars(rx_dbm, points, noise_dbm: float, error: ModelError, positions, los=None, shape=None, index=None,
                   weights=None, level: float = 0.95, draws: int | None = None, seed: int = 0,
                   redraw_los: dict | None = None) -> MapErrorBars:
    """The engine behind ``CoverageMap.error_bars`` and ``RadioMap.error_bars``.

    ``rx_dbm (S, N)``: predicted level of every transmitter at ``points (N, 2 or 3)``; ``positions (S, 3)`` of the
    transmitters: those at one position share their error. ``los (S, N)`` is needed for an error that depends on it.
    ``redraw_los`` (maps with a random line of sight): ``p (S, N)``, ``other (S, N)`` = the change in dB when the state
    of a link flips, and ``corr_distance_m``."""
    level = _level(level)
    r = np.asarray(rx_dbm, float)
    S, N = r.shape
    if error.by_los and los is None:
        raise ValueError("this map does not keep the line of sight: give an error with one number for both states")
    los = np.zeros((S, N), bool) if los is None else np.asarray(los, bool)
    draws = int(np.clip(1e8 // max(N, 1), 100, 400)) if draws is None else int(draws)
    if draws < 2:
        raise ValueError("draws must be at least 2")
    rng = np.random.default_rng(seed)
    points = np.asarray(points, float)
    mean, sd, dist = _pair(error.mean_db), _pair(error.sd_db), _pair(error.corr_distance_m)
    _, group = np.unique(np.round(np.asarray(positions, float).reshape(S, -1), 3), axis=0, return_inverse=True)
    group = np.ravel(group)
    G = int(group.max()) + 1 if S else 0
    own = [_Fields(points, dist[0], rng)] + ([_Fields(points, dist[1], rng)] if dist[0] != dist[1] else [])
    see = _Fields(points, redraw_los["corr_distance_m"], rng) if redraw_los is not None else None
    if see is not None:
        with np.errstate(invalid="ignore"):
            edge = np.array([[NormalDist().inv_cdf(min(max(v, 1e-12), 1 - 1e-12)) for v in row]
                             for row in np.asarray(redraw_los["p"], float)])
    a, b = math.sqrt(error.site_correlation), math.sqrt(1.0 - error.site_correlation)
    out_r, out_s = np.empty((draws, N), np.float32), np.empty((draws, N), np.float32)
    noise = 10 ** (noise_dbm / 10)
    for t in range(draws):
        offset = float(error._offset(rng))
        common = [f.draw() for f in own] if a > 0 else [0.0] * len(own)
        total, best = np.zeros(N), np.zeros(N)
        per_group = [[a * c + b * f.draw() if b > 0 else a * c for f, c in zip(own, common)] for _ in range(G)]
        seen = [see.draw() for _ in range(G)] if see is not None else None
        for s in range(S):
            state, level_s = los[s], r[s]
            if see is not None:
                state = seen[group[s]] < edge[s]
                level_s = np.where(state == los[s], level_s, level_s + redraw_los["other"][s])
            z = per_group[group[s]]
            e = np.where(state, sd[0] * z[0] - mean[0], sd[1] * z[-1] - mean[1]) + offset
            p = np.where(np.isfinite(level_s), 10 ** ((np.where(np.isfinite(level_s), level_s, 0.0) + e) / 10), 0.0)
            total += p
            np.maximum(best, p, out=best)
        out_r[t] = _db(best)
        out_s[t] = _db(best / (total - best + noise))
    w = np.ones(N) if weights is None else np.asarray(weights, float)
    dark = ~np.isfinite(r).any(0) if S else np.ones(N, bool)
    w = w / max(w.sum(), 1e-30)
    return MapErrorBars(error, level, out_r, out_s, np.arange(N) if index is None else np.asarray(index),
                        (N,) if shape is None else tuple(shape), w, float(w @ dark), dict(seed=seed))
