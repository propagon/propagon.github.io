"""Bayesian inference for calibration problems, in NumPy.

The pieces that :mod:`propagon.ai.calibration` is built on, usable for any
model with a log-likelihood and its gradient:

* **Priors** :class:`Normal`, :class:`LogNormal` and :class:`Uniform`. Each
  maps an unbounded variable ``u`` to the parameter, so every fit runs without
  bounds and positive parameters stay positive.
* :class:`Problem`: named parameters, their priors and a function that returns
  the log-likelihood and its gradient.
* :func:`fit` in two flavours. ``method="gradient"`` climbs to the most
  probable parameters by gradient descent (BFGS) and takes the uncertainty from
  the curvature there (Laplace approximation): fast, right when the posterior
  is close to Gaussian. ``method="hmc"`` draws samples of the full posterior by
  Hamiltonian Monte Carlo (Neal, "MCMC using Hamiltonian dynamics", 2011), with
  the step size tuned by dual averaging (Hoffman and Gelman, "The No-U-Turn
  Sampler", 2014) and random trajectory lengths: exact up to sampling error,
  also when parameters trade off against each other along a curved ridge.
* :class:`Posterior`: samples, medians, credible intervals, correlations, and
  the convergence checks split R-hat and effective sample size (Gelman et al.,
  "Bayesian Data Analysis", 3rd ed., Sec. 11.4-11.5).
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np

__all__ = ["Normal", "LogNormal", "Uniform", "Flat", "Problem", "Posterior", "fit", "log_ndtr", "check_gradient"]


# --------------------------------------------------------------------------- #
# Priors
# --------------------------------------------------------------------------- #
class Normal:
    """Normal prior with ``mean`` and standard deviation ``sd``."""

    kind = 0

    def __init__(self, mean: float, sd: float):
        if not sd > 0:
            raise ValueError("sd must be positive")
        self.a, self.b, self.shift = float(mean), float(sd), 0.0

    def __repr__(self):
        return f"Normal({self.a:g}, {self.b:g})"


class LogNormal:
    """Log-normal prior: median ``median``, and a spread ``factor`` (> 1), so
    that 68 % of the prior lies between ``median / factor`` and ``median *
    factor``. With ``shift`` the parameter minus ``shift`` is log-normal
    (``shift=1`` keeps a relative permittivity above 1)."""

    kind = 1

    def __init__(self, median: float, factor: float, shift: float = 0.0):
        if not median > shift or not factor > 1:
            raise ValueError("LogNormal needs median > shift and factor > 1")
        self.a, self.b, self.shift = math.log(median - shift), math.log(factor), float(shift)

    def __repr__(self):
        s = f", shift={self.shift:g}" if self.shift else ""
        return f"LogNormal({math.exp(self.a) + self.shift:g}, {math.exp(self.b):g}{s})"


class Uniform:
    """Uniform prior between ``low`` and ``high``."""

    kind = 2

    def __init__(self, low: float, high: float):
        if not high > low:
            raise ValueError("Uniform needs high > low")
        self.a, self.b, self.shift = float(low), float(high) - float(low), 0.0

    def __repr__(self):
        return f"Uniform({self.a:g}, {self.a + self.b:g})"


class Flat:
    """No prior of its own: the parameter gets its prior inside the likelihood
    function (e.g. the level of one site, whose distribution over the sites is
    fitted too). ``centre`` and ``scale`` only set where and how finely to look."""

    kind = 3

    def __init__(self, centre: float, scale: float):
        self.a, self.b, self.shift = float(centre), float(scale), 0.0

    def __repr__(self):
        return f"Flat({self.a:g}, {self.b:g})"


class Problem:
    """Parameters with priors and a likelihood.

    ``priors``: ``{name: prior}``. ``loglike(theta)`` takes the parameter vector
    in that order and returns ``(log-likelihood, gradient)``."""

    def __init__(self, priors: dict, loglike):
        self.names = list(priors)
        self.priors = dict(priors)
        p = list(priors.values())
        self._kind = np.array([q.kind for q in p])
        self._a = np.array([q.a for q in p])
        self._b = np.array([q.b for q in p])
        self._s = np.array([q.shift for q in p])
        self.loglike = loglike

    def values(self, u):
        """Parameters of the unbounded ``u`` (..., n)."""
        u = np.asarray(u, float)
        lin = self._a + self._b * u
        with np.errstate(over="ignore"):
            exp = self._s + np.exp(np.where(self._kind == 1, lin, 0.0))
            uni = self._a + self._b / (1 + np.exp(np.where(self._kind == 2, -u, 0.0)))
        return np.choose(self._kind, [lin, exp, uni, lin])

    def unbounded(self, theta):
        """Inverse of :meth:`values`."""
        t = np.asarray(theta, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            lin = (t - self._a) / self._b
            log = (np.log(t - self._s) - self._a) / self._b
            q = np.clip((t - self._a) / self._b, 1e-12, 1 - 1e-12)
            lgt = np.log(q / (1 - q))
        return np.choose(self._kind, [lin, log, lgt, lin])

    def logpost(self, u):
        """Log posterior density over ``u`` (up to a constant) and its gradient."""
        th = self.values(u)
        if not np.all(np.isfinite(th)) or np.any((self._kind == 1) & (th - self._s < 1e-200)):
            return -np.inf, np.zeros(len(u))
        with np.errstate(all="ignore"):                    # a trial step may leave the range of floats
            ll, g = self.loglike(th)
        if not np.isfinite(ll) or not np.all(np.isfinite(g)):
            return -np.inf, np.zeros(len(u))
        q = np.where(self._kind == 2, (th - self._a) / self._b, 0.5)
        dth = np.choose(self._kind, [self._b, self._b * (th - self._s), self._b * q * (1 - q), self._b])
        uni = self._kind == 2
        own = self._kind < 2
        lp = -0.5 * np.sum(u[own] ** 2)
        dlp = np.where(own, -u, 0.0)
        if uni.any():
            lp += np.sum(np.log(np.maximum(q[uni] * (1 - q[uni]), 1e-300)))
            dlp[uni] = 1 - 2 * q[uni]
        return float(ll + lp), g * dth + dlp


def check_gradient(problem: Problem, u=None, step: float = 1e-5) -> float:
    """Largest difference between the gradient of ``problem`` and central
    finite differences at ``u``, relative to the largest gradient entry."""
    u = np.zeros(len(problem.names)) + 0.1 if u is None else np.asarray(u, float)
    g = problem.logpost(u)[1]
    fd = np.empty_like(g)
    for k in range(len(u)):
        e = np.zeros(len(u))
        e[k] = step
        fd[k] = (problem.logpost(u + e)[0] - problem.logpost(u - e)[0]) / (2 * step)
    return float(np.abs(g - fd).max() / max(np.abs(fd).max(), 1e-12))


# --------------------------------------------------------------------------- #
# Gradient descent and the Laplace approximation
# --------------------------------------------------------------------------- #
def _maximize(problem, u0, max_iter=300, tol=1e-6):
    """BFGS ascent of the log posterior with a backtracking line search."""
    u = np.asarray(u0, float).copy()
    f, g = problem.logpost(u)
    n = len(u)
    H = np.eye(n) / max(1.0, np.linalg.norm(g))
    hist = [f]
    for _ in range(max_iter):
        if np.abs(g).max() < tol * max(1.0, abs(f)) ** 0.5:
            break
        d = H @ g
        if d @ g <= 0:
            H = np.eye(n) / max(1.0, np.linalg.norm(g))
            d = H @ g
        size = np.linalg.norm(d)
        if size > 5.0:
            d *= 5.0 / size
        t, slope = 1.0, d @ g
        while True:
            fn, gn = problem.logpost(u + t * d)
            if np.isfinite(fn) and fn >= f + 1e-4 * t * slope:
                break
            t *= 0.5
            if t < 1e-12:
                return u, f, hist
        s, y = t * d, g - gn
        u = u + s
        done = abs(fn - f) < 1e-11 * max(1.0, abs(f))
        f, g = fn, gn
        hist.append(f)
        sy = s @ y
        if sy > 1e-12:
            rho = 1 / sy
            V = np.eye(n) - rho * np.outer(s, y)
            H = V @ H @ V.T + rho * np.outer(s, s)
        if done:
            break
    return u, f, hist


def _laplace(problem, u, step=1e-4):
    """Matrix ``L`` with ``L L'`` the inverse of the negative Hessian at ``u``
    (from differences of gradients); directions flatter than the prior are
    capped at a standard deviation of 3."""
    n = len(u)
    A = np.empty((n, n))
    for k in range(n):
        e = np.zeros(n)
        e[k] = step
        A[:, k] = (problem.logpost(u - e)[1] - problem.logpost(u + e)[1]) / (2 * step)
    w, V = np.linalg.eigh(0.5 * (A + A.T))
    w = np.maximum(w, 1 / 9.0)
    return V / np.sqrt(w)


# --------------------------------------------------------------------------- #
# Hamiltonian Monte Carlo
# --------------------------------------------------------------------------- #
class _Chain:
    def __init__(self, problem, u, rng, step=0.3, target=0.9):
        self.p, self.u, self.rng, self.target = problem, u, rng, target
        self.f, self.g = problem.logpost(u)
        self.reset(step)

    def reset(self, step):
        self.eps = step
        self.mu, self.hbar, self.lbar, self.m = math.log(10 * step), 0.0, 0.0, 0

    def tune(self, a):
        """Dual averaging (Hoffman and Gelman 2014, eqs. 6-7)."""
        self.m += 1
        eta = 1 / (self.m + 10)
        self.hbar = (1 - eta) * self.hbar + eta * (self.target - a)
        le = self.mu - math.sqrt(self.m) / 0.05 * self.hbar
        w = self.m ** -0.75
        self.lbar = w * le + (1 - w) * self.lbar
        self.eps = min(math.exp(le), 2.0)

    def step(self, L, max_leap=48):
        """One transition in coordinates whitened by ``L`` (covariance = L L')."""
        rng = self.rng
        v = rng.standard_normal(len(self.u))
        T = rng.uniform(0.4, 1.4) * math.pi / 2
        n = int(min(max(1, math.ceil(T / self.eps)), max_leap))
        u, f, g, h0 = self.u, self.f, self.g, self.f - 0.5 * v @ v
        with np.errstate(all="ignore"):                       # a diverging trajectory is rejected below
            for _ in range(n):
                v = v + 0.5 * self.eps * (L.T @ g)
                u = u + self.eps * (L @ v)
                f, g = self.p.logpost(u)
                if not np.isfinite(f):
                    return 0.0, True
                v = v + 0.5 * self.eps * (L.T @ g)
            dh = (f - 0.5 * v @ v) - h0
        a = math.exp(min(0.0, dh)) if np.isfinite(dh) else 0.0
        if rng.random() < a:
            self.u, self.f, self.g = u, f, g
        return a, dh < -1000


def _split_rhat(x):
    """Split R-hat of draws ``x`` (chains, draws)."""
    n = x.shape[1] // 2
    y = np.concatenate([x[:, :n], x[:, -n:]])
    w = y.var(1, ddof=1).mean()
    b = n * y.mean(1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * w + b / n) / w)) if w > 0 else 1.0


def _ess(x):
    """Effective sample size (autocorrelations summed in pairs until negative)."""
    m, n = x.shape
    y = x - x.mean(1, keepdims=True)
    F = np.fft.rfft(y, 2 * n, axis=1)
    ac = np.fft.irfft(F * F.conj(), axis=1)[:, :n].real / n
    w = (ac[:, 0] * n / (n - 1)).mean()
    vp = (n - 1) / n * w + (x.mean(1).var(ddof=1) if m > 1 else 0.0)
    if vp <= 0:
        return float(m * n)
    rho = 1 - (w - ac.mean(0) * n / (n - 1)) / vp
    pairs = rho[:n // 2 * 2].reshape(-1, 2).sum(1)
    stop = np.flatnonzero(pairs < 0)
    pairs = np.minimum.accumulate(pairs[:stop[0] if len(stop) else None])
    return float(m * n / max(2 * pairs.sum() - 1, 1 / math.log10(max(m * n, 10))))


# --------------------------------------------------------------------------- #
class Posterior:
    """Result of :func:`fit`.

    ``samples`` (chains, draws, parameters) in natural units, ``names``,
    ``map`` the most probable parameters, ``method``, ``rhat`` and ``ess`` per
    parameter (HMC), ``divergences`` and ``history`` (log posterior during the
    gradient descent). ``post["name"]`` gives the pooled draws of a parameter."""

    def __init__(self, names, samples, map_, method, problem=None, history=(), accept=np.nan, divergences=0):
        self.names = list(names)
        self.samples = np.asarray(samples, float)
        self.map = dict(zip(self.names, map(float, map_)))
        self.method, self.problem = method, problem
        self.history = np.asarray(history, float)
        self.accept, self.divergences = float(accept), int(divergences)
        if method == "hmc":
            self.rhat = {n: _split_rhat(self.samples[..., k]) for k, n in enumerate(self.names)}
            self.ess = {n: _ess(self.samples[..., k]) for k, n in enumerate(self.names)}
        else:
            self.rhat = self.ess = {}

    @property
    def draws(self) -> np.ndarray:
        """All draws pooled ``(chains * draws, parameters)``."""
        return self.samples.reshape(-1, self.samples.shape[-1])

    def __getitem__(self, name):
        return self.draws[:, self.names.index(name)]

    def __contains__(self, name):
        return name in self.names

    def median(self, name) -> float:
        return float(np.median(self[name]))

    def interval(self, name, level: float = 0.9) -> tuple:
        """Central credible interval that holds the parameter with probability ``level``."""
        lo, hi = np.quantile(self[name], [(1 - level) / 2, (1 + level) / 2])
        return float(lo), float(hi)

    def correlation(self, a, b) -> float:
        """Posterior correlation of two parameters (near +-1: the data cannot tell them apart)."""
        return float(np.corrcoef(self[a], self[b])[0, 1])

    def learned(self, name) -> float:
        """How much the data narrowed a parameter: 1 minus the ratio of the
        posterior to the prior standard deviation of its unbounded variable
        (0: the measurements say nothing about it, 1: known exactly)."""
        k = self.names.index(name)
        u = self.problem.unbounded(self.draws)[:, k]
        prior = math.pi / math.sqrt(3) if self.problem._kind[k] == 2 else 1.0
        return float(1 - min(1.0, u.std() / prior))

    @property
    def converged(self) -> bool:
        """R-hat below 1.05 and 100 effective draws for every parameter, under 1 % divergences."""
        if self.method != "hmc":
            return True
        return (max(self.rhat.values()) < 1.05 and min(self.ess.values()) > 100
                and self.divergences <= 0.01 * self.samples.shape[0] * self.samples.shape[1])

    def table(self, level: float = 0.9, names=None) -> list:
        """Rows ``dict(name, median, low, high, map[, rhat, ess])``."""
        rows = []
        for n in names or self.names:
            lo, hi = self.interval(n, level)
            r = dict(name=n, median=self.median(n), low=lo, high=hi, map=self.map[n])
            if self.rhat:
                r.update(rhat=self.rhat[n], ess=self.ess[n])
            rows.append(r)
        return rows

    def summary(self, level: float = 0.9, names=None) -> str:
        """A printable table of :meth:`table`."""
        rows = self.table(level, names)
        w = max(len(r["name"]) for r in rows)
        pc = f"{100 * level:.0f}%"
        head = f"{'':{w}s} {'median':>10s} {pc + ' low':>10s} {pc + ' high':>10s}"
        out = [head + (f" {'R-hat':>6s} {'ESS':>6s}" if self.rhat else "")]
        for r in rows:
            t = f"{r['name']:{w}s} {r['median']:10.4g} {r['low']:10.4g} {r['high']:10.4g}"
            out.append(t + (f" {r['rhat']:6.3f} {r['ess']:6.0f}" if self.rhat else ""))
        return "\n".join(out)

    def save(self, path, max_draws: int = 1000):
        """Write names, most probable values and up to ``max_draws`` draws to JSON."""
        d = self.draws
        d = d[np.linspace(0, len(d) - 1, min(max_draws, len(d))).astype(int)]
        Path(path).write_text(json.dumps(dict(names=self.names, method=self.method, map=self.map,
                                              draws=d.tolist())), encoding="utf-8")


def fit(problem: Problem, method: str = "hmc", start=None, chains: int = 4, draws: int = 1000, warmup: int = 500,
        seed: int = 0, n_starts: int = 1, init: Posterior | None = None) -> Posterior:
    """Posterior of ``problem``.

    ``method="gradient"``: gradient descent to the most probable parameters and
    a Gaussian around them. ``method="hmc"``: the same start, then ``chains``
    independent chains with ``warmup`` tuning steps and ``draws`` kept draws
    each; a warning is given if they do not agree. ``start`` (parameter values)
    defaults to the prior medians; ``n_starts > 1`` also climbs from random
    prior draws and keeps the best. ``init``: start the chains from the draws of
    this posterior (the same parameters, e.g. from a ``"gradient"`` fit of the
    problem written in another way) and skip the gradient descent."""
    if method not in ("hmc", "gradient"):
        raise ValueError("method must be 'hmc' or 'gradient'")
    rng = np.random.default_rng(seed)
    n = len(problem.names)
    if init is not None:
        U = problem.unbounded(init.draws)
        um, hist, map_ = U.mean(0), init.history, np.array([init.map[k] for k in problem.names])
        return _hmc(problem, um, np.linalg.cholesky(np.cov(U.T).reshape(n, n) + 1e-9 * np.eye(n)), map_, hist, rng,
                    chains, draws, warmup)
    u0 = np.zeros(n) if start is None else problem.unbounded(start)
    best = None
    for s in range(max(1, int(n_starts))):
        r = _maximize(problem, u0 if s == 0 else rng.standard_normal(n))
        if best is None or r[1] > best[1]:
            best = r
    um, fm, hist = best
    if not np.isfinite(fm):
        raise ValueError("the likelihood is not finite at the start; give other start values or priors")
    L = _laplace(problem, um)
    map_ = problem.values(um)
    if method == "gradient":
        u = um + rng.standard_normal((chains * draws, n)) @ L.T
        return Posterior(problem.names, problem.values(u).reshape(chains, draws, n), map_, method, problem, hist)
    return _hmc(problem, um, L, map_, hist, rng, chains, draws, warmup)


def _hmc(problem, um, L, map_, hist, rng, chains, draws, warmup):
    """Chains started around ``um`` with the covariance ``L L'``."""
    n = len(um)
    streams = [np.random.default_rng(k) for k in rng.integers(1 << 62, size=chains)]
    ch = []
    for r in streams:
        u = um + 1.2 * L @ r.standard_normal(n)
        while not np.isfinite(problem.logpost(u)[0]):
            u = 0.5 * (u + um)
        ch.append(_Chain(problem, u, r, step=min(0.5, 1.0 / n ** 0.25)))
    # warm-up: tune the step, then twice re-learn the covariance from all chains
    ends = [int(warmup * q) for q in (0.35, 0.7, 1.0)]
    begin = 0
    for b, end in enumerate(ends):
        hold = []
        for it in range(begin, end):
            for c in ch:
                c.tune(c.step(L)[0])
            if it >= begin + (end - begin) // 4:
                hold.append([c.u for c in ch])
        begin = end
        if b < len(ends) - 1 and len(hold) * chains > 5 * n:
            H = np.array(hold)
            S = np.mean([np.cov(H[:, k].T).reshape(n, n) for k in range(chains)], 0)
            m = len(hold) * chains
            S = m / (m + 5 * n) * S + 5 * n / (m + 5 * n) * L @ L.T       # keeps strong correlations, unlike a diagonal
            try:
                L = np.linalg.cholesky(S + 1e-10 * np.eye(n))
            except np.linalg.LinAlgError:  # pragma: no cover
                pass
            for c in ch:
                c.reset(math.exp(c.lbar))
    for c in ch:
        c.eps = math.exp(c.lbar)
    out = np.empty((chains, draws, n))
    acc, div = 0.0, 0
    for i in range(draws):
        for k, c in enumerate(ch):
            a, bad = c.step(L)
            acc += a
            div += bad
            out[k, i] = c.u
    post = Posterior(problem.names, problem.values(out), map_, "hmc", problem, hist, acc / (chains * draws), div)
    if not post.converged:
        worst = max(post.rhat, key=post.rhat.get)
        warnings.warn(f"the chains have not converged (R-hat {post.rhat[worst]:.2f} for {worst}, smallest effective "
                      f"sample size {min(post.ess.values()):.0f}, {div} divergences); use more warmup and draws, or "
                      "tighter priors", stacklevel=3)
    return post


# --------------------------------------------------------------------------- #
def log_ndtr(z):
    """Logarithm of the standard normal distribution function and its
    derivative, accurate far into the lower tail (rational form of erfc, Press
    et al., "Numerical Recipes", Sec. 6.2; relative error below 1.2e-7)."""
    z = np.asarray(z, float)
    x = np.abs(z) / math.sqrt(2)
    t = 1 / (1 + 0.5 * x)
    c = (-1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807, -1.13520398, 1.48851587,
         -0.82215223, 0.17087277)
    s = np.zeros_like(t)
    for q in c[::-1]:
        s = s * t + q
    tail = np.log(0.5 * t) - x ** 2 + s                       # log Phi(-|z|)
    out = np.where(z < 0, tail, np.log1p(-np.exp(tail)))
    return out, np.exp(-0.5 * z ** 2 - 0.5 * math.log(2 * math.pi) - out)
