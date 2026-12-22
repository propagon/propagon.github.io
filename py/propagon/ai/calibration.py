"""Learned calibration: model parameters and wall materials fitted to
measurements, with their uncertainty.

:func:`propagon.measurement.calibrate_materials` and
:func:`propagon.ai.diff.calibrate_materials` return one best value. The
functions here return a :class:`~propagon.ai.bayes.Posterior`: every parameter
value that agrees with the measurements, weighted by how well it does. That
says how far a fitted value can be trusted, which parameters the measurements
cannot tell apart, and how uncertain the prediction at a new place is.

* :func:`infer_materials`: relative permittivity, conductivity (and with
  ``engine="full"`` also wall thickness, roughness and the scattering
  coefficient) of the materials of a ray-traced scene, from measured path gains
  or from the powers of single multipath components.
* :func:`infer_reflections`: the same material parameters from measured
  reflection losses at known angles, without a scene.
* :func:`infer_pathloss`: distance law, weights of extra terms and shadow
  fading of one or many sites, with partial pooling between sites, links below
  the noise floor and shadowing that is correlated along the route.
* :func:`infer_table`: the delay-spread, angular-spread, K-factor and XPR
  distributions of a scenario parameter table, starting from a 3GPP table.

Each takes ``method="gradient"`` (gradient descent, Gaussian uncertainty) or
``method="hmc"`` (Hamiltonian Monte Carlo, the default) and the sampler
settings of :func:`propagon.ai.bayes.fit`. Gradients are analytic and
everything runs in NumPy; only ``engine="full"`` needs PyTorch, because it
differentiates through :class:`propagon.difftrace.DiffTracer`.

    post = infer_materials(rt, measurements, ["concrete", "itu-glass"])
    print(post.summary())                       # median and 90 % interval of each parameter
    post.apply(rt)                              # put the fitted materials into the scene
    p = post.predict(rt, tx, rx)                # path gain at new places, with intervals
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from ..materials import EPS0
from ..raytrace import GROUND, KIND_LOS, KIND_REFLECTION
from .bayes import Flat, LogNormal, Normal, Posterior, Problem, Uniform, fit, log_ndtr

__all__ = ["infer_materials", "infer_reflections", "infer_pathloss", "infer_table", "MaterialPosterior",
           "ReflectionPosterior", "PathLossPosterior", "TablePosterior", "reflection_loss_db",
           "glass_wall_measurements"]

_DB = 10 / math.log(10)


# --------------------------------------------------------------------------- #
# Likelihoods of residuals in dB
# --------------------------------------------------------------------------- #
def _residual_loglike(r, s, dof):
    """Sum of log densities of residuals ``r`` with scale ``s``; derivatives
    with respect to the model value (-r) and to ``s``. ``dof`` None: Gaussian,
    else Student-t."""
    z = r / s
    if dof is None:
        return (-0.5 * z @ z - len(r) * math.log(s * math.sqrt(2 * math.pi)), z / s, (z @ z - len(r)) / s)
    q = 1 + z ** 2 / dof
    c = math.lgamma((dof + 1) / 2) - math.lgamma(dof / 2) - 0.5 * math.log(dof * math.pi)
    w = (dof + 1) / dof * z / q
    return (len(r) * (c - math.log(s)) - (dof + 1) / 2 * np.sum(np.log(q)), w / s, (np.sum(w * z) - len(r)) / s)


def _noise(rng, shape, s, dof):
    return s * (rng.standard_normal(shape) if dof is None else rng.standard_t(dof, shape))


def _wrap(cls, post, **extra):
    """``post`` as the subclass ``cls`` of :class:`Posterior` with extra attributes."""
    out = cls.__new__(cls)
    out.__dict__.update(post.__dict__)
    out.__dict__.update(extra)
    return out


def _pick(draws, n):
    return draws[np.linspace(0, len(draws) - 1, min(n, len(draws))).astype(int)]


def _band(x, level):
    lo, hi = np.quantile(x, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return dict(mean=x.mean(0), sd=x.std(0), low=lo, high=hi, samples=x)


# --------------------------------------------------------------------------- #
# Reflection coefficients with derivatives
# --------------------------------------------------------------------------- #
def _fresnel_d(eps, c):
    """TE and TM coefficients of a half-space (ITU-R P.2040 eqs. 31-32) and
    their derivatives with respect to the complex permittivity."""
    r = np.sqrt(eps - (1 - c ** 2))
    dr = 0.5 / r
    dte = -2 * c * dr / (c + r) ** 2
    d = eps * c + r
    return (c - r) / (c + r), (eps * c - r) / d, dte, 2 * c * (r - eps * dr) / d ** 2


def _responds(paths, obs_rx, obs_slot):
    """Which paths the half-space engine recomputes: line of sight and pure reflections."""
    ok = np.isin(paths.kind[obs_rx, obs_slot], (KIND_LOS, KIND_REFLECTION))
    if paths.transmissions is not None:
        ok &= paths.transmissions[obs_rx, obs_slot] == 0
    return ok


class _HalfSpace:
    """Path gains of traced line-of-sight and reflected paths as a function of
    the material permittivities (half-space Fresnel reflection), with analytic
    derivatives. Paths of other kinds keep the power the ray tracer gave them.

    Path row ``s`` is slot ``slot[s]`` of receiver ``rx[s]`` and adds to
    observation ``row_obs[s]`` (of ``n``)."""

    def __init__(self, rt, paths, obs_rx, obs_slot, row_obs, n, names, tx_pol):
        sc = rt.scene
        self.fc, self.n, self._row_obs = paths.fc, n, row_obs
        self.w = -1j / (2 * math.pi * self.fc * EPS0)
        mats = [m.name for m in sc.materials] + [sc.ground_material.name]
        self.base = np.array([m.permittivity(self.fc, warn=False)
                              for m in list(sc.materials) + [sc.ground_material]])
        self.sel = np.array([names.index(m) if m in names else -1 for m in mats])      # material -> parameter
        self.K = len(names)
        lam = SPEED_OF_LIGHT / self.fc
        ok = _responds(paths, obs_rx, obs_slot)
        col = 0 if tx_pol.upper() == "V" else 1
        g = (np.abs(paths.a[obs_rx, obs_slot, :, col]) ** 2).sum(-1)
        self.groups = []
        self.fixed = np.bincount(row_obs[~ok], g[~ok], minlength=n).astype(float)
        self.fixed_power = float(g[~ok].sum() / max(g.sum(), 1e-300))
        nrm = np.vstack([rt.faces.normal.reshape(-1, 3), [[0.0, 0.0, 1.0]]])
        fmat = np.r_[rt.faces.material, len(mats) - 1].astype(int)
        every = np.r_[np.arange(len(sc.materials)), -1]
        rough, scat = rt._sigma(every), rt._scat(every)
        k0 = 2 * math.pi / lam
        order = paths.order[obs_rx, obs_slot]
        for m in np.unique(order[ok]):
            s = np.flatnonzero(ok & (order == m))
            i, j = obs_rx[s], obs_slot[s]
            pts = paths.points[i, j, :m] if m else np.zeros((len(s), 0, 3))
            chain = np.concatenate([np.broadcast_to(paths.tx, (len(s), 1, 3)), pts, paths.rx[i][:, None]], 1)
            seg = np.diff(chain, axis=1)
            ln = np.linalg.norm(seg, axis=-1)
            k = seg / ln[..., None]
            th, ph = np.arccos(np.clip(k[:, 0, 2], -1, 1)), np.arctan2(k[:, 0, 1], k[:, 0, 0])
            e0 = (np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], -1) if col == 0
                  else np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], -1))
            f = paths.faces[i, j, :m].astype(int) if m else np.zeros((len(s), 0), int)
            f = np.where(f == GROUND, len(nrm) - 1, f)
            bounce = []
            for b in range(m):
                n = nrm[f[:, b]]
                c = np.abs((k[:, b] * n).sum(-1))
                es = np.cross(k[:, b], n)
                q = np.linalg.norm(es, axis=-1, keepdims=True)
                alt = np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
                es = np.where(q > 1e-9, es / np.maximum(q, 1e-15), alt / np.linalg.norm(alt, axis=-1, keepdims=True))
                mat = fmat[f[:, b]]
                loss = np.exp(-2 * (k0 * rough[mat] * c) ** 2) * np.sqrt(1 - scat[mat] ** 2)
                bounce.append((mat, c, es, np.cross(es, k[:, b]), np.cross(es, k[:, b + 1]), loss))
            self.groups.append((s, e0, (lam / (4 * math.pi * ln.sum(1))) ** 2, bounce))

    def __call__(self, eps_r, sigma):
        """Power per observation ``(n,)`` and derivatives ``(n, K)`` with
        respect to ``eps_r`` and to ``sigma`` of the ``K`` fitted materials."""
        eps = self.base.copy()
        fit_ = self.sel >= 0
        eps[fit_] = eps_r[self.sel[fit_]] + self.w * sigma[self.sel[fit_]]
        P = self.fixed.copy()
        De, Ds = np.zeros((self.n, self.K)), np.zeros((self.n, self.K))
        for s, e0, spread, bounce in self.groups:
            e = e0.astype(complex)
            de = np.zeros((self.K,) + e.shape, complex)
            for mat, c, es, pi_, pr, loss in bounce:
                te, tm, dte, dtm = _fresnel_d(eps[mat], c)
                a, b = (es * e).sum(-1), (pi_ * e).sum(-1)
                da, db = (es * de).sum(-1), (pi_ * de).sum(-1)
                de = ((loss * te * da)[..., None] * es + (loss * tm * db)[..., None] * pr)
                k = self.sel[mat]
                r = np.flatnonzero(k >= 0)
                de[k[r], r] += ((loss * dte * a)[r, None] * es[r] + (loss * dtm * b)[r, None] * pr[r])
                e = (loss * te * a)[:, None] * es + (loss * tm * b)[:, None] * pr
            o = self._row_obs[s]
            P += np.bincount(o, spread * (np.abs(e) ** 2).sum(-1), minlength=self.n)
            z = 2 * spread * (e.conj() * de).sum(-1)                              # (K, S)
            for q in range(self.K):
                De[:, q] += np.bincount(o, z[q].real, minlength=self.n)
                Ds[:, q] += np.bincount(o, (z[q] * self.w).real, minlength=self.n)
        return P, De, Ds


_FULL = ("eps_r", "sigma", "thickness", "roughness", "scattering_coefficient")


class _Full:
    """The same through :class:`propagon.difftrace.DiffTracer` (every path kind
    and every material parameter; the path set is held fixed)."""

    def __init__(self, dt, paths, geo, obs_rx, obs_slot, row_obs, n, names, quantities, tx_pol):
        import torch
        self.dt, self.p, self.geo, self.pol = dt, paths, geo, tx_pol
        self.idx = [[i for i, m in enumerate(dt.material_names) if m == n] for n in names]
        self.q = quantities
        row = {(int(i), int(j)): s for s, (i, j) in enumerate(zip(*np.nonzero(paths.valid)))}
        self.n = n
        self.take = torch.as_tensor([row[(int(i), int(j))] for i, j in zip(obs_rx, obs_slot)], dtype=torch.long)
        self.to = torch.as_tensor(row_obs, dtype=torch.long)

    def __call__(self, values):
        import torch
        dt = self.dt
        x = torch.tensor(np.asarray(values, float), dtype=dt.dtype, requires_grad=True)     # (Q, K)
        keep = {q: getattr(dt, q) for q in self.q}
        try:
            for a, q in enumerate(self.q):
                t = keep[q].detach().clone()
                for k, ix in enumerate(self.idx):
                    t[ix] = x[a, k]
                setattr(dt, q, t)
            z = torch.zeros(3, dtype=dt.dtype)
            rx = torch.as_tensor(self.p.rx, dtype=dt.dtype)
            d = dt._rebuild(self.p, torch.as_tensor(self.p.tx, dtype=dt.dtype), rx, z, z.expand(len(rx), 3), self.geo)
            P = torch.zeros(self.n, dtype=dt.dtype).index_add(0, self.to, d.path_gain(self.pol)[self.take])
        finally:
            for q, t in keep.items():
                setattr(dt, q, t)

        def pull(w):
            return torch.autograd.grad(P, x, torch.as_tensor(w, dtype=dt.dtype))[0].numpy()
        return P.detach().numpy(), pull


# --------------------------------------------------------------------------- #
# Materials from ray-traced links
# --------------------------------------------------------------------------- #
class _MaterialModel:
    """All links of a material fit: predicted dB per observation and the pull
    back of a gradient to the material parameters."""

    def __init__(self, rt, names, quantities, engine, tx_pol):
        self.rt, self.names, self.q, self.engine, self.pol = rt, names, quantities, engine, tx_pol
        self.parts, self.n = [], 0
        sc = rt.scene
        self.lib = {m.name: m for m in list(sc.materials) + [sc.ground_material]}
        self.fc0 = None

    def ratios(self, fc):
        """Library frequency law of permittivity and conductivity relative to ``fc0``."""
        r = np.ones((len(self.q), len(self.names)))
        for k, n in enumerate(self.names):
            m = self.lib[n]
            if "eps_r" in self.q:
                r[self.q.index("eps_r"), k] = m.relative_permittivity(fc) / m.relative_permittivity(self.fc0)
            if "sigma" in self.q:
                r[self.q.index("sigma"), k] = m.conductivity(fc) / max(m.conductivity(self.fc0), 1e-300)
        return r

    def add(self, tx, rx, fc, select):
        """Trace one transmitter. ``select(paths, i)`` returns, for receiver
        ``i``, the list of (slots) of each observation."""
        if self.fc0 is None:
            self.fc0 = fc
        if self.engine == "full":
            import torch

            from ..difftrace import DiffTracer
            dt = DiffTracer(self.rt, fc)
            with torch.no_grad():
                p = dt.trace(tx, rx).reference
                geo = dt._geometry()
        else:
            p = self.rt.trace(tx, rx, fc)
        oi, oj, ro, n = [], [], [], 0
        for i in range(len(rx)):
            for slots in select(p, i):
                oi += [i] * len(slots)
                oj += list(slots)
                ro += [n] * len(slots)
                n += 1
        if n == 0:
            return p
        oi, oj, ro = (np.array(v, int) for v in (oi, oj, ro))
        if self.engine == "full":
            f = _Full(dt, p, geo, oi, oj, ro, n, self.names, self.q, self.pol)
        else:
            f = _HalfSpace(self.rt, p, oi, oj, ro, n, self.names, self.pol)
        self.parts.append((f, self.ratios(fc), slice(self.n, self.n + n)))
        self.n += n
        return p

    def __call__(self, x):
        """``x`` (Q, K) parameters at ``fc0`` -> dB (n,), pull(w) -> (Q, K)."""
        out = np.empty(self.n)
        pulls = []
        for f, ratio, sl in self.parts:
            v = x * ratio
            if self.engine == "full":
                P, pl = f(v)
                pulls.append((lambda w, pl=pl, P=P, ratio=ratio, sl=sl: ratio * pl(w[sl] * _DB / P)))
            else:
                i_s = self.q.index("sigma") if "sigma" in self.q else None
                sig = v[i_s] if i_s is not None else np.array([self.lib[n].conductivity(f.fc) for n in self.names])
                P, De, Ds = f(v[self.q.index("eps_r")], sig)

                def pl(w, P=P, De=De, Ds=Ds, ratio=ratio, sl=sl, i_s=i_s):
                    a = w[sl] * _DB / P
                    g = np.zeros_like(ratio)
                    g[self.q.index("eps_r")] = a @ De
                    if i_s is not None:
                        g[i_s] = a @ Ds
                    return g * ratio
                pulls.append(pl)
            out[sl] = _DB * np.log(np.maximum(P, 1e-300))
        return out, lambda w: sum(p(w) for p in pulls)


def _match(d_model, d_meas, tol):
    """One-to-one pairs (model, measured) of the closest delays within ``tol``."""
    if not len(d_model) or not len(d_meas):
        return []
    c = np.abs(d_model[:, None] - d_meas[None])
    out = []
    while True:
        a, b = np.unravel_index(np.argmin(c), c.shape)
        if not c[a, b] <= tol:
            return out
        out.append((int(a), int(b)))
        c[a], c[:, b] = np.inf, np.inf


class MaterialPosterior(Posterior):
    """Posterior of :func:`infer_materials`. Parameters are named
    ``"<material>.eps_r"``, ``"<material>.sigma"`` (S/m) at ``fc`` (Hz, the
    carrier of the first measurement), plus ``"noise_db"`` and, if fitted,
    ``"offset_db"``. ``n_used`` observations, ``n_unmatched`` measurements that
    no modelled path explains, ``fixed_power``: share of the modelled power in
    paths whose strength does not depend on the fitted parameters by this engine."""

    def material(self, name, draw=None):
        """The :class:`~propagon.materials.Material` ``name`` with the median
        parameters, or with those of posterior draw number ``draw``. The
        library's frequency law is kept and scaled."""
        import dataclasses

        from ..measurement import _scaled
        m = self.library[name]
        row = self.draws[draw] if draw is not None else np.median(self.draws, 0)
        get = lambda q: row[self.names.index(f"{name}.{q}")] if f"{name}.{q}" in self.names else None  # noqa: E731
        se = get("eps_r") / m.relative_permittivity(self.fc) if get("eps_r") is not None else 1.0
        ss = get("sigma") / m.conductivity(self.fc) if get("sigma") is not None else 1.0
        out = _scaled(m, se, ss)
        return dataclasses.replace(out, thickness=float(get("thickness"))) if get("thickness") is not None else out

    def apply(self, rt, draw=None):
        """Put the fitted materials (median, or one posterior draw) into the
        scene of the ray tracer ``rt``; fitted roughness and scattering
        coefficients go into the tracer's settings. Returns ``rt``."""
        sc = rt.scene
        for name in self.materials:
            m = self.material(name, draw)
            for k, old in enumerate(sc.materials):
                if old.name == name:
                    sc.materials[k] = m
            if sc.ground_material.name == name:
                sc.ground_material = m
            row = self.draws[draw] if draw is not None else np.median(self.draws, 0)
            for q, attr in (("roughness", "roughness"), ("scattering_coefficient", "scattering_coefficient")):
                key = f"{name}.{q}"
                if key in self.names:
                    cur = getattr(rt, attr)
                    if not isinstance(cur, dict):
                        cur = {o.name: float(cur) for o in sc.materials}
                    setattr(rt, attr, {**cur, name: float(row[self.names.index(key)])})
        return rt

    def predict(self, rt, tx, rx, fc: float | None = None, n: int = 200, level: float = 0.9, noise: bool = True,
                seed: int = 0) -> dict:
        """Path gain (dB) at receivers ``rx`` (N, 3) from ``tx`` for ``n``
        posterior draws: ``mean``, ``sd`` and the ``level`` interval ``low`` to
        ``high`` (NaN without a path) and the ``samples`` (n, N). ``noise``
        adds the measurement and model error found in the fit, which is what
        a new measurement would show; without it the interval is that of the
        model alone. ``rt`` must hold the same materials as in the fit."""
        rx = np.atleast_2d(np.asarray(rx, float))
        K = len(self.materials)
        mod = _MaterialModel(rt, list(self.materials), list(self.quantities), self.engine, self.tx_pol)
        mod.lib = {**mod.lib, **self.library}
        mod.fc0 = self.fc
        seen = []

        def select(p, i):
            s = np.flatnonzero(p.valid[i])
            seen.append(len(s) > 0)
            return [s] if len(s) else []
        mod.add(np.asarray(tx, float), rx, self.fc if fc is None else float(fc), select)
        seen = np.array(seen)
        D = _pick(self.draws, n)
        Y = np.full((len(D), len(rx)), np.nan)
        for a, row in enumerate(D):
            if seen.any():
                Y[a, seen] = mod(row[:len(self.quantities) * K].reshape(len(self.quantities), K))[0]
        if noise:
            Y += _noise(np.random.default_rng(seed), Y.shape, 1.0, self.dof) * D[:, [self.names.index("noise_db")]]
        return _band(Y, level)


def _material_priors(lib, names, quantities, fc, priors):
    out = {}
    for q in quantities:
        for n in names:
            m = lib[n]
            key = f"{n}.{q}"
            if priors and key in priors:
                out[key] = priors[key]
            elif q == "eps_r":
                out[key] = LogNormal(max(m.relative_permittivity(fc), 1.2), 1.6, shift=1.0)
            elif q == "sigma":
                out[key] = LogNormal(min(max(m.conductivity(fc), 1e-4), 1e3), 3.0)
            elif q == "thickness":
                out[key] = LogNormal(max(m.thickness, 1e-3), 1.5)
            elif q == "roughness":
                out[key] = LogNormal(SPEED_OF_LIGHT / fc / 40, 3.0)
            else:
                out[key] = Uniform(0.0, 0.95)
    return out


def infer_materials(rt, measurements, materials=None, quantities=("eps_r", "sigma"), observable: str = "gain",
                    priors: dict | None = None, offset=None, robust: bool = False, engine: str = "auto",
                    tx_pol: str = "V", delay_tol: float = 2e-9, method: str = "hmc", **sampler) -> MaterialPosterior:
    """Posterior of the material parameters of a ray-traced scene.

    ``rt``: the :class:`~propagon.raytrace.RayTracer`; its settings decide which
    paths exist, and the path set is held fixed during the fit (materials do
    not move paths). ``measurements``: :class:`~propagon.measurement.Measurement`
    list, at any number of transmitters and carriers (the library frequency law
    links the carriers). ``materials``: names to fit (default: every material
    that a traced reflection meets).

    ``observable="gain"`` compares the total path gain of every link.
    ``"paths"`` compares single multipath components, paired with the traced
    paths by absolute delay within ``delay_tol`` seconds: far more information
    per link, but it needs a sounder with a known time zero. The half-space
    engine then uses the line of sight and the reflections only, and leaves out
    diffracted, scattered and transmitted components (``n_left_out``).

    ``priors``: ``{"concrete.eps_r": LogNormal(5, 1.3), ...}`` overrides the
    defaults (log-normal around the library value: a factor 1.6 on ``eps_r - 1``,
    a factor 3 on the conductivity); ``"noise_db"`` is the standard deviation of
    measurement and model error together. ``offset``: a prior on an unknown
    constant gain error in dB, e.g. ``Normal(0, 3)`` for an uncalibrated
    receiver (default: none). ``robust``: Student-t errors with 4 degrees of
    freedom, so single bad links do not steer the fit.

    ``engine``: ``"half-space"`` (NumPy; line of sight and reflections respond
    to the materials, other paths keep their traced power), ``"full"`` (PyTorch:
    every path kind, slab walls, and the ``quantities`` ``"thickness"``,
    ``"roughness"`` and ``"scattering_coefficient"``) or ``"auto"``."""
    meas = list(measurements)
    if not meas:
        raise ValueError("no measurements")
    quantities = tuple(quantities)
    if set(quantities) - set(_FULL) or "eps_r" not in quantities:
        raise ValueError(f"quantities: 'eps_r' and any of {_FULL[1:]}")
    need_full = rt.wall_model == "slab" or bool(set(quantities) - {"eps_r", "sigma"})
    if engine == "auto":
        engine = "full" if need_full else "half-space"
    if engine not in ("half-space", "full"):
        raise ValueError("engine must be 'auto', 'half-space' or 'full'")
    if engine == "half-space" and need_full:
        raise ValueError("slab walls and thickness, roughness or scattering need engine='full'")
    if observable not in ("gain", "paths"):
        raise ValueError("observable must be 'gain' or 'paths'")
    groups = {}
    for j, m in enumerate(meas):
        groups.setdefault((tuple(np.round(m.tx, 6)), float(m.fc)), []).append(j)
    sc = rt.scene
    lib = {m.name: m for m in list(sc.materials) + [sc.ground_material]}
    if materials is None:
        met = set()
        for (tx, fc), js in groups.items():
            p = rt.trace(np.array(tx), np.array([meas[j].rx for j in js]), fc)
            f = p.faces[p.valid & (p.kind == KIND_REFLECTION)].ravel()
            met |= {sc.materials[int(rt.faces.material[q])].name for q in np.unique(f[f >= 0])}
            if (f == GROUND).any():
                met.add(sc.ground_material.name)
        materials = sorted(met)
    names = list(dict.fromkeys(materials))
    if not names:
        raise ValueError("no traced reflection meets a material: nothing to fit")
    for n in names:
        if n not in lib:
            raise ValueError(f"material {n!r} is not used in the scene (it has {sorted(lib)})")

    model = _MaterialModel(rt, names, list(quantities), engine, tx_pol)
    y, unmatched, left_out = [], 0, 0
    for (tx, fc), js in groups.items():
        def select(p, i, js=js):
            nonlocal unmatched, left_out
            m = meas[js[i]]
            s = np.flatnonzero(p.valid[i])
            if observable == "gain":
                if not len(s) or not np.isfinite(m.path_gain_db):
                    unmatched += 1
                    return []
                y.append(m.path_gain_db)
                return [s]
            pairs = _match(p.delay[i, s], m.delays, delay_tol)
            unmatched += len(m.delays) - len(pairs)
            if engine == "half-space":      # the traced power of other paths belongs to the library materials
                ok = _responds(p, i, s)
                left_out += sum(not ok[a] for a, _ in pairs)
                pairs = [(a, b) for a, b in pairs if ok[a]]
            y.extend(m.powers_db[b] for _, b in pairs)
            return [[s[a]] for a, _ in pairs]
        model.add(np.array(tx), np.array([meas[j].rx for j in js]), fc, select)
    y = np.array(y, float)
    if len(y) == 0:
        raise ValueError("no measurement matches a traced path")

    pri = _material_priors(lib, names, quantities, model.fc0, priors)
    pri["noise_db"] = (priors or {}).get("noise_db", LogNormal(3.0, 2.0))
    if offset is not None:
        pri["offset_db"] = offset
    Q, K = len(quantities), len(names)
    dof = 4 if robust else None

    def loglike(t):
        mu, pull = model(t[:Q * K].reshape(Q, K))
        s = t[Q * K]
        r = y - mu - (t[Q * K + 1] if offset is not None else 0.0)
        ll, dmu, ds = _residual_loglike(r, s, dof)
        g = [pull(dmu).ravel(), [ds]]
        if offset is not None:
            g.append([dmu.sum()])
        return ll, np.concatenate(g)

    post = fit(Problem(pri, loglike), method, **sampler)
    fixed = float(np.mean([f.fixed_power for f, _, _ in model.parts])) if engine == "half-space" else 0.0
    if fixed > 0.5:
        warnings.warn(f"{100 * fixed:.0f} % of the modelled power is in diffracted, scattered or transmitted paths, "
                      "which the half-space engine keeps fixed; use engine='full'", stacklevel=2)
    return _wrap(MaterialPosterior, post, materials=names, quantities=quantities, fc=model.fc0, library=lib,
                 engine=engine, tx_pol=tx_pol, dof=dof, n_used=len(y), n_unmatched=unmatched, n_left_out=left_out, fixed_power=fixed)


# --------------------------------------------------------------------------- #
# Materials from reflection losses
# --------------------------------------------------------------------------- #
def reflection_loss_db(incidence_deg, eps_r, sigma, fc, pol: str = "TE", roughness: float = 0.0):
    """Loss (dB) of a specular reflection off a thick wall at an angle from the
    normal. ``pol``: ``"TE"`` (field parallel to the wall and across the plane
    of incidence, as for vertical antennas and a vertical wall) or ``"TM"``.
    ``roughness``: RMS height (m) in the Rayleigh factor of ITU-R P.2040."""
    return _reflection(np.cos(np.radians(np.asarray(incidence_deg, float))), eps_r, sigma, fc, pol, roughness)[0]


def _reflection(c, eps_r, sigma, fc, pol, h):
    w = -1j / (2 * math.pi * fc * EPS0)
    te, tm, dte, dtm = _fresnel_d(eps_r + w * sigma, c)
    r, dr = (te, dte) if pol.upper() == "TE" else (tm, dtm)
    k = 2 * math.pi * fc / SPEED_OF_LIGHT * c
    z = -2 * _DB * dr / r                                       # d loss / d eps (complex): -20 log10 |r|
    return (-2 * _DB * np.log(np.abs(r)) + 4 * _DB * (k * h) ** 2, z.real, (z * w).real, 8 * _DB * k ** 2 * h)


def glass_wall_measurements():
    """22 measured reflections off the glass wall of a university hall at 234
    and 318 GHz: ``(loss_db, incidence_deg, fc, receiver)``, input for
    :func:`infer_reflections`. Derived from the double-directional channel
    sounder data of Lafir et al., University of Oulu (Zenodo
    10.5281/zenodo.22924163, CC BY 4.0) by ``tools/extract_hall_reflections.py``."""
    import json
    from pathlib import Path
    r = json.loads((Path(__file__).parents[1] / "data" / "hall_reflections.json").read_text(encoding="utf-8"))["rows"]
    col = lambda k: np.array([q[k] for q in r], float)                      # noqa: E731
    return col("loss_db"), col("incidence_deg"), col("fc_ghz") * 1e9, col("rx").astype(int)


class ReflectionPosterior(Posterior):
    """Posterior of :func:`infer_reflections`; parameters are named as in
    :class:`MaterialPosterior`, ``eps_r`` and ``sigma`` at ``fc`` Hz."""

    def loss(self, material, incidence_deg, fc: float | None = None, level: float = 0.9, n: int = 500) -> dict:
        """Reflection loss (dB) of ``material`` over ``incidence_deg``: ``mean``,
        ``sd``, ``low`` and ``high`` of the posterior (model only, no noise)."""
        D = _pick(self.draws, n)
        fc = self.fc if fc is None else fc
        re, rs = self._law(material, fc)
        g = lambda q: D[:, self.names.index(f"{material}.{q}"), None]          # noqa: E731
        h = g("roughness") if f"{material}.roughness" in self.names else 0.0
        return _band(reflection_loss_db(np.atleast_1d(incidence_deg)[None], g("eps_r") * re, g("sigma") * rs, fc,
                                        self.pol, h), level)


def infer_reflections(incidence_deg, loss_db, fc, material, pol: str = "TE", roughness: bool = False,
                      priors: dict | None = None, group=None, robust: bool = True, method: str = "hmc",
                      **sampler) -> ReflectionPosterior:
    """Posterior of material parameters from measured reflection losses.

    ``incidence_deg`` (from the wall normal), ``loss_db`` (loss of the
    reflection beyond spreading), ``fc`` (Hz, one or per value) and ``material``
    (library name, one or per value). The library frequency law links carriers.
    ``roughness`` also fits the RMS surface height of every material.

    ``group``: a label per value for measurements that share an unknown error,
    e.g. the receiver position whose line-of-sight power is the reference; the
    shared errors are drawn from a common distribution (``"group_db"``).
    ``robust``: Student-t errors (4 degrees of freedom)."""
    from ..materials import MATERIALS
    y = np.asarray(loss_db, float).ravel()
    c = np.cos(np.radians(np.broadcast_to(np.asarray(incidence_deg, float), y.shape)))
    f = np.broadcast_to(np.asarray(fc, float), y.shape)
    mat = np.broadcast_to(np.asarray(material), y.shape)
    names = sorted(set(mat.tolist()))
    k = np.array([names.index(m) for m in mat])
    lib = {n: MATERIALS[n] for n in names}
    f0 = float(f[0])

    def law(n, fq):
        m = lib[n]
        return (m.relative_permittivity(fq) / m.relative_permittivity(f0),
                m.conductivity(fq) / m.conductivity(f0))
    ratio = np.array([law(n, fq) for n, fq in zip(mat, f)])
    qs = ("eps_r", "sigma") + (("roughness",) if roughness else ())
    pri = _material_priors(lib, names, qs, f0, priors)
    pri["noise_db"] = (priors or {}).get("noise_db", LogNormal(2.0, 2.0))
    K = len(names)
    n0 = len(qs) * K
    if group is not None:
        glab, gi = np.unique(np.asarray(group), return_inverse=True)
        pri["group_db"] = (priors or {}).get("group_db", LogNormal(1.0, 2.0))
        pri.update({f"z[{g}]": Normal(0, 1) for g in glab})
    dof = 4 if robust else None

    def loglike(t):
        x = t[:n0].reshape(len(qs), K)
        h = x[2][k] if roughness else 0.0
        mu, de, ds, dh = _reflection(c, x[0][k] * ratio[:, 0], x[1][k] * ratio[:, 1], f, pol, h)
        if group is not None:
            mu = mu + t[n0 + 1] * t[n0 + 2:][gi]
        ll, w, dn = _residual_loglike(y - mu, t[n0], dof)
        g = [np.bincount(k, w * de * ratio[:, 0], K), np.bincount(k, w * ds * ratio[:, 1], K)]
        if roughness:
            g.append(np.bincount(k, w * dh, K))
        g.append([dn])
        if group is not None:
            z = t[n0 + 2:]
            gz = np.bincount(gi, w, len(z))
            g += [[gz @ z], t[n0 + 1] * gz]
        return ll, np.concatenate(g)

    post = fit(Problem(pri, loglike), method, **sampler)
    return _wrap(ReflectionPosterior, post, fc=f0, pol=pol, materials=names, _law=law, dof=dof)


# --------------------------------------------------------------------------- #
# Path loss and shadow fading
# --------------------------------------------------------------------------- #
class PathLossPosterior(Posterior):
    """Posterior of :func:`infer_pathloss`. ``"intercept"`` (dB at ``d0``),
    ``"exponent"``, ``"sigma"`` (shadow fading, dB), one entry per extra term,
    and with sites the spreads ``"intercept_spread"`` and ``"exponent_spread"``
    between them and ``"intercept[<site>]"``, ``"exponent[<site>]"`` of each."""

    def _site_draws(self, site, D, rng):
        ix = {n: i for i, n in enumerate(self.names)}
        B, n = D[:, ix["intercept"]], D[:, ix["exponent"]]
        if self.sites is None:
            return B, n
        if site is not None and site not in self.sites:
            raise ValueError(f"unknown site {site!r}")
        if site is None:                                      # a site that was never measured
            zb, zn = rng.standard_normal((2, len(D)))
            return B + D[:, ix["intercept_spread"]] * zb, n + D[:, ix["exponent_spread"]] * zn
        return D[:, ix[f"intercept[{site}]"]], D[:, ix[f"exponent[{site}]"]]

    def learned(self, name) -> float:
        if "[" in name:
            raise ValueError("the prior of one site is fitted too; compare its interval with site(None)")
        return super().learned(name)

    def site(self, site=None, level: float = 0.9) -> dict:
        """``dict(intercept=(median, low, high), exponent=...)`` of ``site``
        (None: of a new site, not in the data)."""
        B, n = self._site_draws(site, self.draws, np.random.default_rng(0))
        q = lambda x: tuple(float(v) for v in np.quantile(x, [0.5, (1 - level) / 2, (1 + level) / 2]))  # noqa: E731
        return dict(intercept=q(B), exponent=q(n))

    def predict(self, distance, site=None, terms=None, n: int = 1000, level: float = 0.9, shadowing: bool = True,
                seed: int = 0) -> dict:
        """Path loss (dB) at ``distance`` (m): ``mean``, ``sd``, ``low``,
        ``high`` and ``samples``. ``site`` a measured site, or None for a new
        one. ``shadowing`` includes shadow fading, which gives the range a new
        measurement falls into; without it the band is that of the mean law."""
        rng = np.random.default_rng(seed)
        d = np.atleast_1d(np.asarray(distance, float))
        D = _pick(self.draws, n)
        B, e = self._site_draws(site, D, rng)
        Y = B[:, None] + 10 * e[:, None] * np.log10(d / self.d0)[None]
        for name in self.terms:
            Y = Y + D[:, [self.names.index(name)]] * np.asarray(terms[name], float)[None]
        if shadowing:
            Y = Y + D[:, [self.names.index("sigma")]] * rng.standard_normal(Y.shape)
        return _band(Y, level)

    def parameters(self, base, fc: float, draw=None):
        """A copy of the scenario table ``base`` (:class:`~propagon.params.ScenarioParameters`)
        with this distance law, shadow fading and, if fitted, decorrelation
        distance: the median, or posterior draw number ``draw``. Free-space
        frequency dependence (20 dB per decade) is assumed around ``fc``."""
        if self.terms:
            raise ValueError("a table has no place for the extra terms " + ", ".join(self.terms))
        row = self.draws[draw] if draw is not None else np.median(self.draws, 0)
        v = dict(zip(self.names, row))
        t = base.copy()
        a = 10 * v["exponent"]
        for key in [k for k in t.values if k.startswith("PL_")]:
            del t.values[key]
        t["PL_model"] = "logdist"
        t["PL_A"] = float(a)
        t["PL_B"] = float(v["intercept"] - a * math.log10(self.d0) - 20 * math.log10(fc / 1e9))
        t["PL_C"] = 20.0
        t["SF_sigma"] = float(v["sigma"])
        if "decorrelation" in v:
            t["SF_lambda"] = float(v["decorrelation"])
        t.name = base.name + "_fitted"
        t.source = "path loss fitted to measurements; rest: " + (base.source or base.name)
        return t


def infer_pathloss(distance, loss_db, site=None, censored=None, terms: dict | None = None, xy=None,
                   d0: float | None = None, priors: dict | None = None, block: int = 200, method: str = "hmc",
                   **sampler) -> PathLossPosterior:
    """Posterior of a distance-dependent path loss with shadow fading,

    ``loss = intercept + 10 exponent log10(d / d0) + sum(weight * term) + shadow``.

    ``distance`` (m), ``loss_db`` (dB; minus the received power works too when
    the transmit power is unknown, the intercept then absorbs it).

    ``site``: a label per value (base station or receiver). Every site gets its
    own intercept and exponent, drawn from a common distribution that is fitted
    along with them (partial pooling): a site with thousands of values keeps its
    own law, a site with three borrows from the others.
    ``censored``: True where the signal was below the noise floor; ``loss_db``
    then holds the largest loss that could have been measured, and the fit
    only uses that the true loss is higher. Leaving such links out makes the
    exponent too small.
    ``terms``: ``{name: values}`` of further predictors with fitted weights,
    e.g. a diffraction loss or the metres inside buildings.
    ``xy`` (N, 2): positions of the moving end, in the order of the route.
    Shadow fading is then correlated as ``exp(-distance / decorrelation)`` with
    an uncorrelated share ``"nugget"``, in blocks of up to ``block`` values per
    site. Without it, dense samples along a street count as independent and the
    intervals come out too narrow. (Censored values enter without correlation.)
    ``d0``: reference distance (default: the geometric mean distance, which
    keeps intercept and exponent apart).

    Default priors: exponent ``Normal(3, 1)``, shadow fading ``LogNormal(7, 1.6)``
    dB, intercept wide around the data, weights ``Normal(0, 10 dB / spread of the
    term)``; ``priors`` overrides them by parameter name."""
    d = np.asarray(distance, float).ravel()
    y = np.asarray(loss_db, float).ravel()
    if len(d) != len(y) or np.any(d <= 0):
        raise ValueError("distance and loss_db must have the same length and distances must be positive")
    cen = np.zeros(len(y), bool) if censored is None else np.asarray(censored, bool).ravel()
    d0 = float(d0 or 10 ** np.mean(np.log10(d)))
    x = 10 * np.log10(d / d0)
    terms = {k: np.asarray(v, float).ravel() for k, v in (terms or {}).items()}
    X = np.array(list(terms.values())).reshape(len(terms), len(y))
    P = dict(priors or {})
    pri = {"intercept": Normal(float(np.median(y)), 30.0), "exponent": Normal(3.0, 1.0), "sigma": LogNormal(7.0, 1.6)}
    for k, v in terms.items():
        pri[k] = Normal(0.0, 10.0 / max(float(v.std()), 1e-9))
    sites = None
    if xy is not None:
        pri["decorrelation"], pri["nugget"] = LogNormal(30.0, 3.0), Uniform(0.0, 1.0)
    if site is not None:
        lab = np.asarray(site).astype(str).ravel()
        sites, si = np.unique(lab, return_inverse=True)
        sites = sites.tolist()
        pri["intercept_spread"], pri["exponent_spread"] = LogNormal(5.0, 2.0), LogNormal(0.4, 2.0)
        S = len(sites)
        # A site with enough data is sampled by its own level, one with little data by its
        # deviation from the mean in units of the spread: each is well behaved only there.
        # Gradient descent uses the deviations throughout and gives the chains their start.
        own = (np.bincount(si[~cen], minlength=S) >= 8) & (method == "hmc")
        yc = float(np.median(y))
        pri.update({f"intercept[{s}]": Flat(yc, 5.0) if o else Normal(0, 1) for s, o in zip(sites, own)})
        pri.update({f"exponent[{s}]": Flat(3.0, 0.5) if o else Normal(0, 1) for s, o in zip(sites, own)})
    unknown = set(P) - set(pri)
    if unknown:
        raise ValueError(f"priors for unknown parameters {sorted(unknown)}")
    pri = {k: P.get(k, v) for k, v in pri.items()}
    ix = {k: i for i, k in enumerate(pri)}
    T = slice(3, 3 + len(terms))
    obs = np.flatnonzero(~cen)
    blocks = []
    if xy is not None:
        xy = np.asarray(xy, float).reshape(len(y), 2)
        for s in (range(len(sites)) if sites else [0]):
            r = obs[si[obs] == s] if sites else obs
            for a in range(0, len(r), int(block)):
                b = r[a:a + int(block)]
                blocks.append((b, np.hypot(*(xy[b, None] - xy[None, b]).transpose(2, 0, 1))))
    n_par = len(pri)

    def loglike(t):
        B, e, s = t[0], t[1], t[2]
        if sites:
            ib = ix["intercept_spread"]
            vb, vn = t[ib + 2:ib + 2 + S], t[ib + 2 + S:]
            zb, zn = np.where(own, (vb - B) / t[ib], vb), np.where(own, (vn - e) / t[ib + 1], vn)
            B, e = (B + t[ib] * zb)[si], (e + t[ib + 1] * zn)[si]
        mu = B + e * x + t[T] @ X
        g = np.zeros(n_par)
        w = np.zeros(len(y))                                   # d loglike / d mu
        r = y - mu
        if xy is None:
            z = r[obs] / s
            ll = -0.5 * z @ z - len(obs) * math.log(s * math.sqrt(2 * math.pi))
            w[obs] = z / s
            g[2] = (z @ z - len(obs)) / s
        else:
            ll, lam, q = 0.0, t[ix["decorrelation"]], t[ix["nugget"]]
            for b, D in blocks:
                E = np.exp(-D / lam)
                C = (1 - q) * E
                C[np.diag_indices(len(b))] += q + 1e-9
                try:
                    Lc = np.linalg.cholesky(C)
                except np.linalg.LinAlgError:
                    return -np.inf, g
                Ci = np.linalg.inv(C)
                a = Ci @ r[b]
                qf = r[b] @ a / s ** 2
                ll += -0.5 * qf - np.log(np.diag(Lc)).sum() - len(b) * math.log(s * math.sqrt(2 * math.pi))
                w[b] = a / s ** 2
                g[2] += (qf - len(b)) / s
                dl, dq = (1 - q) * E * D / lam ** 2, np.eye(len(b)) - E
                g[ix["decorrelation"]] += 0.5 * (a @ dl @ a / s ** 2 - np.sum(Ci * dl))
                g[ix["nugget"]] += 0.5 * (a @ dq @ a / s ** 2 - np.sum(Ci * dq))
        if cen.any():
            z = -r[cen] / s                                    # P(true loss > limit) = Phi((mu - limit) / s)
            lp, dlp = log_ndtr(z)
            ll += lp.sum()
            w[cen] = dlp / s
            g[2] += -(dlp @ z) / s
        g[0], g[1], g[T] = w.sum(), w @ x, X @ w
        if sites:
            for q, (z, gs) in enumerate(((zb, np.bincount(si, w, S)), (zn, np.bincount(si, w * x, S)))):
                sp, k = t[ib + q], slice(ib + 2 + q * S, ib + 2 + (q + 1) * S)
                ll -= 0.5 * z[own] @ z[own] + own.sum() * math.log(sp)
                g[q] = gs[~own].sum() + z[own].sum() / sp
                g[ib + q] = gs[~own] @ z[~own] + (z[own] @ z[own] - own.sum()) / sp
                g[k] = np.where(own, gs - z / sp, sp * gs)
        return ll, g

    def rewrite(p, which):
        """``p`` with the deviations of the sites ``which`` replaced by their own values."""
        def actual(v):
            v, ib = np.array(v, float), ix["intercept_spread"]
            for q in (0, 1):
                k = ib + 2 + q * S + np.flatnonzero(which)
                v[..., k] = v[..., [q]] + v[..., [ib + q]] * v[..., k]
            return v
        return Posterior(p.names, actual(p.samples), actual(list(p.map.values())), p.method, p.problem, p.history,
                         p.accept, p.divergences)

    problem = Problem(pri, loglike)
    if sites and own.any():
        hold, own = own, np.zeros(S, bool)
        plain = {k: Normal(0, 1) if isinstance(v, Flat) else v for k, v in pri.items()}
        first = fit(Problem(plain, loglike), "gradient", chains=4, draws=1000, seed=sampler.get("seed", 0),
                    n_starts=sampler.pop("n_starts", 1), start=sampler.pop("start", None))
        own = hold
        post = fit(problem, method, init=rewrite(first, own), **sampler)
    else:
        post = fit(problem, method, **sampler)
    if sites:
        post = rewrite(post, ~own)
    return _wrap(PathLossPosterior, post, d0=d0, sites=sites, terms=list(terms), n_used=len(y),
                 n_censored=int(cen.sum()))


# --------------------------------------------------------------------------- #
# Scenario parameter tables
# --------------------------------------------------------------------------- #
class TablePosterior(Posterior):
    """Posterior of :func:`infer_table`: per fitted quantity ``X`` the shift
    ``"X.shift"`` of its mean and the factor ``"X.spread"`` on its standard
    deviation, relative to the base table."""

    def parameters(self, draw=None):
        """The fitted :class:`~propagon.params.ScenarioParameters` (median, or
        posterior draw number ``draw``). Tables of several draws carry the
        uncertainty of the measurements into a simulation."""
        row = self.draws[draw] if draw is not None else np.median(self.draws, 0)
        t = self.base.copy()
        for k, q in enumerate(self.quantities):
            t[f"{q}_mu"] = float(t[f"{q}_mu"] + row[2 * k])
            for c in ("sigma", "delta", "kappa", "tau", "beta"):
                if t.get(f"{q}_{c}"):
                    t[f"{q}_{c}"] = float(t[f"{q}_{c}"] * row[2 * k + 1])
        t.name = self.base.name + "_fitted"
        t.source = ("fitted to measurements: " + ", ".join(self.quantities) + "; rest: "
                    + (self.base.source or self.base.name))
        return t


def infer_table(base, observations: dict, fc: float, distance=None, h_bs: float = 25.0, prior_shift: float = 1.0,
                method: str = "hmc", **sampler) -> TablePosterior:
    """Fit the large-scale parameter distributions of a scenario table.

    ``base``: a :class:`~propagon.params.ScenarioParameters` table (e.g.
    ``bundled_table("3GPP_38.901_UMa_NLOS")``), which serves as the prior.
    ``observations``: ``{"DS": values, "AS_A": values, "KF": values, ...}``
    measured per link, in the units of the table (``DS`` log10 s, spreads log10
    degrees, ``KF`` and ``XPR`` dB). ``distance`` (m): per link, needed when the
    table depends on it. The mean of every quantity may move by about
    ``prior_shift`` standard deviations of the table (a wider prior trusts the
    table less), its spread by a factor of about 1.5. With few measurements
    the result stays near the table; with many it follows them. Frequency
    and distance trends and the correlations between quantities are kept."""
    qs, data, pri = list(observations), [], {}
    for q in qs:
        v = np.asarray(observations[q], float).ravel()
        d = np.broadcast_to(np.asarray(1.0 if distance is None else distance, float), v.shape)
        ok = np.isfinite(v)
        m, s = base.lsp_moments(q, fc / 1e9, d2d=d[ok], h_bs=h_bs)
        m, s = np.broadcast_to(m, v[ok].shape), np.broadcast_to(s, v[ok].shape)
        if len(v[ok]) == 0 or not np.all(np.isfinite(m)) or not np.all(s > 0):
            raise ValueError(f"{q}: no finite values, or the base table gives it no distribution")
        data.append((v[ok] - m, s))
        pri[f"{q}.shift"] = Normal(0.0, prior_shift * float(np.mean(s)))
        pri[f"{q}.spread"] = LogNormal(1.0, 1.5)

    def loglike(t):
        ll, g = 0.0, np.zeros(len(t))
        for k, (r, s) in enumerate(data):
            sc = s * t[2 * k + 1]
            z = (r - t[2 * k]) / sc
            ll += -0.5 * z @ z - np.log(sc).sum() - 0.5 * len(r) * math.log(2 * math.pi)
            g[2 * k], g[2 * k + 1] = (z / sc).sum(), (z @ z - len(r)) / t[2 * k + 1]
        return ll, g

    post = fit(Problem(pri, loglike), method, **sampler)
    return _wrap(TablePosterior, post, base=base, quantities=qs)
