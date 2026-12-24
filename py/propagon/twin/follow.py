"""Keep a prediction in step with measurements (6.0).

A model (a ray tracer, or anything else that predicts levels) is never exact:
a cell sends a little more or less than its data sheet, walls are not quite the
material on the map, and trees are missing. :class:`Follower` learns the
difference from every measurement as it comes, for one cell:

    measured - predicted = offset of the cell + local difference + noise

The offset and the local difference are Gaussian processes in time and
space: a measurement counts fully where and when it was taken, less further
away, and fades with age. So the corrected prediction has an honest standard
deviation: small where phones have just been, and the model's own error where
nobody has measured.

:meth:`Follower.test` asks whether the newest measurements still fit the cell
as the twin knows it. It compares explanations (the power changed, the antenna
was turned or tilted) by their likelihood, with the correlation of nearby
measurements taken into account: ten phones behind the same tree are not ten
witnesses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["FollowConfig", "Follower", "Finding"]

# A BLAS library gives larger matrices to several threads, which wait for each
# other. Beside a program that keeps the cores busy, 2 ms then become half a
# second, so everything here is worked out in pieces that stay in one thread.
_TILE = 48


def _whiten(K, b):
    """``L^-1 b`` for the Cholesky factor ``L`` of ``K``, tile by tile."""
    n, m = len(K), -(-len(K) // _TILE)
    A, y = np.eye(m * _TILE), np.zeros((m * _TILE, b.shape[1]))
    A[:n, :n], y[:n] = K, b
    A, y = A.reshape(m, _TILE, m, _TILE).transpose(0, 2, 1, 3).copy(), y.reshape(m, _TILE, -1)
    for j in range(m):
        inverse = np.linalg.inv(np.linalg.cholesky(A[j, j]))
        y[j] = inverse @ y[j]
        P = A[j + 1:, j] @ inverse.T
        y[j + 1:] -= P @ y[j]
        i, k = np.tril_indices(m - j - 1)
        A[j + 1 + i, j + 1 + k] -= P[i] @ P[k].transpose(0, 2, 1)
    return y.reshape(m * _TILE, -1)[:n]


def _times(a, b):
    """``a @ b``, a few rows at a time."""
    rows = max(1, 200_000 // b.size)
    return np.concatenate([a[k:k + rows] @ b for k in range(0, max(len(a), 1), rows)])


@dataclass
class FollowConfig:
    """What the follower expects of a cell (standard deviations in dB, distances
    in metres, times in seconds).

    ``offset_db``: how far a cell's power may be from what the twin knows;
    ``offset_time``: how long an offset stays as it is. ``local_db``: the local
    error of the model where it is blocked (``local_los_db`` in line of
    sight), alike within ``distance`` metres and for ``local_time`` seconds.
    ``noise_db``: what is left, fading and measurement error. ``memory``:
    measurements kept. ``near``: how many of them a prediction uses.
    ``window``: how many of the newest :meth:`Follower.test` looks at, and
    ``evidence``: how sure it must be that a cell changed. A lower value finds
    smaller changes with fewer phones, and raises false alarms sooner."""
    offset_db: float = 4.0
    offset_time: float = 7 * 86400.0
    local_db: float = 7.0
    local_los_db: float = 3.0
    distance: float = 40.0
    local_time: float = 86400.0
    noise_db: float = 2.5
    memory: int = 4000
    near: int = 40
    window: int = 80
    evidence: float = 25.0


@dataclass
class Finding:
    """An explanation of the newest measurements: ``what`` (``"power"``,
    ``"azimuth"`` or ``"tilt"``), the change (dB or degrees), since which
    measurement, and the ``evidence``: twice the log-likelihood ratio
    against "nothing changed", less the price of its free parameters."""
    what: str
    change: float
    since: float
    n: int
    evidence: float


class Follower:
    """The difference between a cell's measured and predicted levels.

    >>> f = Follower()
    >>> f.add(t, xy, measured - predicted, los=los)
    >>> mean, sd = f.predict(xy_new, t_now, los=los_new)      # add mean to the prediction
    """

    def __init__(self, config: FollowConfig | None = None):
        self.config = config or FollowConfig()
        self.forget()

    def forget(self):
        """Start over, without any measurement."""
        self.t = np.zeros(0)
        self.xy = np.zeros((0, 2))
        self.r = np.zeros(0)
        self.s = np.zeros(0)                                # local standard deviation at the point
        self.v = np.zeros(0)                                # noise variance
        self._offset, self._K, self._new = None, np.zeros((0, 0)), 0

    def __len__(self):
        return len(self.t)

    def _local(self, los, n):
        c = self.config
        if los is None:
            return np.full(n, c.local_db)
        return np.where(np.broadcast_to(np.asarray(los, bool), (n,)), c.local_los_db, c.local_db).astype(float)

    def add(self, t, xy, difference, los=None, noise_db=None):
        """Measurements: times, positions (N, 2) and measured minus predicted
        level (dB); ``los``: whether the model sees the cell from there."""
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        n = len(xy)
        t = np.broadcast_to(np.asarray(t, float), (n,))
        r = np.broadcast_to(np.asarray(difference, float), (n,))
        v = np.broadcast_to(np.asarray(self.config.noise_db if noise_db is None else noise_db, float) ** 2, (n,))
        ok = np.isfinite(r) & np.isfinite(xy).all(1)
        m = self.config.memory
        for k, x in (("t", t), ("xy", xy), ("r", r), ("s", self._local(los, n)), ("v", v)):
            setattr(self, k, np.concatenate([getattr(self, k), x[ok]])[-m:])
        self._offset = None
        self._new += int(ok.sum())

    # ------------------------------------------------------------------ #
    def _k_local(self, xa, ta, sa, xb, tb, sb):
        c = self.config
        d = np.sqrt(np.maximum(np.sum((xa[..., :, None, :] - xb[..., None, :, :]) ** 2, -1), 0))
        dt = np.abs(ta[..., :, None] - tb[..., None, :])
        return sa[..., :, None] * sb[..., None, :] * np.exp(-d / c.distance - dt / c.local_time)

    def _k_offset(self, ta, tb):
        c = self.config
        return c.offset_db ** 2 * np.exp(-np.abs(ta[:, None] - tb[None]) / c.offset_time)

    def _covariance(self, m):
        """Of the newest ``m`` measurements, without their noise. It is kept, and
        only the rows of new measurements are worked out."""
        n = min(len(self), max(400, 2 * self.config.window + 300))
        if self._new or len(self._K) < n:
            old = min(max(n - self._new, 0), len(self._K))
            x, t, s = self.xy[-n:], self.t[-n:], self.s[-n:]
            rows = self._k_local(x[old:], t[old:], s[old:], x, t, s) + self._k_offset(t[old:], t)
            K = np.empty((n, n))
            K[:old, :old] = self._K[len(self._K) - old:, len(self._K) - old:]
            K[old:], K[:, old:] = rows, rows.T
            self._K, self._new = K, 0
        return self._K[len(self._K) - m:, len(self._K) - m:].copy()

    def _robust(self, i):
        """Noise variances of measurements ``i``, larger for outliers."""
        r = self.r[i]
        if len(r) < 8:
            return self.v[i]
        z = np.abs(r - np.median(r)) / np.sqrt(self.v[i] + self.s[i] ** 2 + 1.0)
        return self.v[i] * np.maximum(1.0, z / 3.0) ** 4

    def offset(self, t: float | None = None) -> tuple[float, float]:
        """The cell's offset at time ``t`` (default: the last measurement, and
        no earlier than that) and its standard deviation, dB."""
        n = min(len(self), 400)
        if not n:
            return 0.0, self.config.offset_db
        if self._offset is None:
            i = np.arange(len(self) - n, len(self))
            last = float(self.t[i].max())
            k = self._k_offset(self.t[i], np.array([last]))[:, 0]
            r, k = _whiten(self._covariance(n) + np.diag(self._robust(i)), np.c_[self.r[i], k]).T
            self._offset = last, float(k @ r), float(k @ k)
        last, mean, known = self._offset
        w = 1.0 if t is None else float(np.exp(-max(0.0, float(t) - last) / self.config.offset_time))
        return w * mean, float(np.sqrt(max(self.config.offset_db ** 2 - w * w * known, 0.0)))

    def predict(self, xy, t: float, los=None, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
        """What to add to the model's level at ``xy (N, 2)`` at time ``t``, and
        the standard deviation of the corrected level (without the noise of a
        single measurement), both ``(N,)`` in dB."""
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        N, n, c = len(xy), len(self), self.config
        s = self._local(los, N)
        b, sb = self.offset(t)
        mean, var = np.full(N, b), s ** 2 + sb ** 2
        if not n:
            return mean, np.sqrt(var)
        k = min(c.near, n)
        age = np.abs(t - self.t) / c.local_time
        noise = self._robust(np.arange(n))
        for a in range(0, N, chunk):
            q = xy[a:a + chunk]
            far = np.sqrt(np.maximum(np.sum(q ** 2, 1)[:, None] + np.sum(self.xy ** 2, 1)[None] - 2 * _times(q, self.xy.T), 0))
            far = far / c.distance + age
            use = np.flatnonzero(far.min(1) < 5)            # beyond that a measurement says nothing locally
            if not len(use):
                continue
            i = np.argpartition(far[use], k - 1, 1)[:, :k] if k < n else np.tile(np.arange(n), (len(use), 1))
            X, T, S = self.xy[i], self.t[i], self.s[i]
            K = self._k_local(X, T, S, X, T, S)
            K[:, np.arange(k), np.arange(k)] += noise[i]
            q_ = q[use][:, None]
            kq = self._k_local(q_, np.full((len(use), 1), float(t)), s[a + use][:, None], X, T, S)[:, 0]
            w = np.linalg.solve(K, kq[..., None])[..., 0]
            mean[a + use] += np.sum(w * (self.r[i] - b), 1)
            # an offset that is not certain is less certain still where measurements were used to find it
            var[a + use] = np.maximum(s[a + use] ** 2 - np.sum(w * kq, 1), 0) + (sb * (1 - w.sum(1))) ** 2
        return mean, np.sqrt(var)

    # ------------------------------------------------------------------ #
    def _surprise(self, W, before: int = 300):
        """The newest ``W`` measurements as independent standard normal
        surprises ``z``, given up to ``before`` earlier ones, and the matrix that
        turns a change of their levels (dB) into a change of ``z``."""
        n = len(self)
        i = np.arange(max(0, n - W - before), n)
        K = self._covariance(len(i))
        K[np.arange(len(i)), np.arange(len(i))] += self.v[i]
        x = _whiten(K, np.c_[self.r[i], np.eye(len(i))[:, -W:]])[-W:]
        return np.clip(x[:, 0], -4, 4), x[:, 1:]            # one wild value convinces nobody

    def _starts(self, W, least: int = 8, step: float = 1.2) -> list:
        """Where among the newest ``W`` measurements a change may have begun:
        between two of different times, the last stretch ``least`` or more long
        and each ``step`` times the one before."""
        sizes = W - np.r_[0, np.flatnonzero(np.diff(self.t[-W:])) + 1]
        out, last = [], 0
        for k in sizes[::-1]:
            if k >= max(least, step * last) or k == W and k > last:
                out.append(int(W - k))
                last = k
        return out

    def test(self, shifts=None, min_power_db: float = 3.0) -> Finding | None:
        """Has the cell changed? Looks at the newest ``window`` measurements,
        given all earlier ones. While there are no more than that, a data sheet
        that was wrong from the beginning shows as well.

        ``shifts``: other explanations, ``{what: (values, D)}`` with ``D (V,
        W)`` the change (dB) of the model's level at the last ``W``
        measurements for each value (an antenna turned by 5, 10, ...
        degrees), or a function that returns this dict, called only when the
        measurements do look odd. Returns the best :class:`Finding` whose evidence exceeds
        that of the configuration, or ``None``."""
        W, evidence = min(self.config.window, len(self)), self.config.evidence
        starts = self._starts(W) if W >= 8 else []
        if not starts:
            return None
        z, white = self._surprise(W)
        best = None
        if callable(shifts):
            # whatever explains a change well also makes the unexplained rest large
            shifts = shifts() if any(z[a:] @ z[a:] > (W - a) + 0.4 * evidence for a in starts) else None

        def judge(what, value, gain, a, params):
            nonlocal best
            e = gain - params * np.log(W - a) - 2 * np.log(len(starts))
            if e > evidence and (best is None or e > best.evidence):
                best = Finding(what, float(value), float(self.t[len(self) - W + a]), W - a, float(e))
        for a in starts:
            u = white[:, a:].sum(1)                         # a step of 1 dB from measurement a on
            d = (u @ z) / (u @ u)
            if abs(d) >= min_power_db:
                judge("power", d, d * d * (u @ u), a, 1)
            for what, (values, D) in (shifts or {}).items():
                D = np.asarray(D, float)[:, a - W:]
                if D.shape[1] < W - a:                      # directions are not known that far back
                    continue
                gain = self._gain(z, white[:, a:], D)
                j = int(np.argmax(gain))
                judge(what, np.asarray(values)[j], gain[j], a, 1.5)
        return best

    @staticmethod
    def _gain(z, white, D):
        G = _times(D, white.T)
        return 2 * G @ z - np.sum(G * G, 1)

    def gain(self, D) -> np.ndarray:
        """How much better the newest ``W`` measurements would fit all earlier
        ones if the model's levels there were ``D (V, W)`` dB higher: twice the
        log-likelihood ratio for each of the ``V`` rows."""
        D = np.atleast_2d(np.asarray(D, float))
        z, white = self._surprise(D.shape[1])
        return self._gain(z, white, D)

    def shift(self, change, last: int):
        """The model's level at the last ``last`` measurements went up by
        ``change`` (dB, one or one per measurement): the twin has been corrected."""
        if last:
            self.r = self.r.copy()
            self.r[-last:] -= change
            self._offset = None
