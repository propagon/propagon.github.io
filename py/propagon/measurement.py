"""Measurement-based calibration of ray-traced scenes (2.0, module 6).

Two calibrations that make a digital twin agree with channel measurements:

* **Location calibration.** GPS logs of transmitter and receiver positions are
  often several metres off, and a few metres change which paths a ray tracer
  finds. :func:`calibrate_location` moves the TX and/or RX within a radius to
  align the simulated power delay profile (PDP) with the measured one, with a
  coarse grid search, a fine grid around the best point and a bounded Powell
  conjugate-direction search, alternating TX and RX until both move less than
  10 cm (after Ying et al., "Multi-Stage Location Optimization Through Power
  Delay Profile Alignment Using Site-Specific Wireless Ray Tracing", 2025).
* **Material calibration.** :func:`calibrate_materials` scales the relative
  permittivity and conductivity of chosen materials so that the ray-traced path
  gain (and optionally the PDP) matches the measurements at many locations.

PDPs are compared with :func:`pdp_loss`: delays are aligned (strongest peak or
cross-correlation), then a peak-matching term (delay and normalised power
differences, earlier paths weighted more), a peak-count term and a PDP-shape
term (1 - correlation) are combined.

    meas = [pg.Measurement(tx, rx, 6.75e9, delays=d, powers_db=p) for ...]
    loc = pg.calibrate_location(rt, meas[0], d_max=7.0)          # corrected positions
    mat = pg.calibrate_materials(rt, meas, ["concrete", "itu-glass"])
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

C0 = 299792458.0


# --------------------------------------------------------------------------- #
# Measured and simulated PDPs
# --------------------------------------------------------------------------- #

@dataclass
class Measurement:
    """One measured link: logged ``tx`` and ``rx`` positions (m, scene frame),
    carrier ``fc`` and the omnidirectional PDP as multipath components
    (``delays`` s, ``powers_db`` dB, absolute or relative). ``path_gain_db``
    (total omnidirectional path gain) defaults to the PDP sum."""

    tx: np.ndarray
    rx: np.ndarray
    fc: float
    delays: np.ndarray
    powers_db: np.ndarray
    path_gain_db: float | None = None
    name: str = ""

    def __post_init__(self):
        self.tx = np.asarray(self.tx, float).reshape(3)
        self.rx = np.asarray(self.rx, float).reshape(3)
        self.delays = np.asarray(self.delays, float).ravel()
        self.powers_db = np.asarray(self.powers_db, float).ravel()
        if self.path_gain_db is None:
            self.path_gain_db = float(10 * np.log10(np.sum(10 ** (self.powers_db / 10)) + 1e-300))


def pdp_from_paths(paths, i: int = 0, tx_pol: str = "V"):
    """Delays (s) and powers (dB) of the valid paths of receiver ``i``."""
    v = paths.valid[i]
    p = paths.path_gain(tx_pol)[i, v]
    ok = p > 0
    return paths.delay[i, v][ok], 10 * np.log10(p[ok])


def measurement_from_paths(paths, i: int = 0, noise_db: float = 0.0, floor_db: float = 30.0,
                           tx=None, rx=None, rng=None, name: str = "") -> Measurement:
    """A synthetic measurement from traced paths: components within
    ``floor_db`` of the strongest, with ``noise_db`` Gaussian power error.
    ``tx``/``rx`` override the logged positions (to emulate GPS errors)."""
    rng = rng or np.random.default_rng(0)
    d, p = pdp_from_paths(paths, i)
    keep = p >= p.max() - floor_db if len(p) else np.zeros(0, bool)
    d, p = d[keep], p[keep] + noise_db * rng.standard_normal(keep.sum())
    return Measurement(paths.tx if tx is None else tx, paths.rx[i] if rx is None else rx, paths.fc, d, p,
                       name=name)


def _peaks(delays, powers_db, threshold_db):
    if not len(delays):
        return np.zeros(0), np.zeros(0)
    keep = powers_db >= powers_db.max() - threshold_db
    o = np.argsort(delays[keep])
    return delays[keep][o], powers_db[keep][o]


def _binned(delays, powers_db, t0, dt, n):
    b = np.zeros(n)
    idx = np.clip(np.round((delays - t0) / dt).astype(int), 0, n - 1)
    np.add.at(b, idx, 10 ** (powers_db / 10))
    return b


def align_delays(sim_d, sim_p, meas_d, meas_p, method: str = "auto", dt: float = 1e-9,
                 threshold_db: float = 25.0):
    """Delay shift (s) to add to the measured delays so they line up with the
    simulated ones, and the method used. ``"peak"``: strongest components
    coincide; ``"correlation"``: maximum cross-correlation of the binned PDPs
    (dB above a floor ``threshold_db`` below the peak); ``"auto"``: correlation
    if its coefficient exceeds 0.5, else peak; ``"none"``: 0."""
    if method == "none" or not len(sim_d) or not len(meas_d):
        return 0.0, "none"
    peak_shift = float(sim_d[np.argmax(sim_p)] - meas_d[np.argmax(meas_p)])
    if method == "peak":
        return peak_shift, "peak"
    lo = min(sim_d.min(), meas_d.min() + peak_shift) - 50 * dt
    hi = max(sim_d.max(), meas_d.max() + peak_shift) + 50 * dt
    n = int(min(max((hi - lo) / dt, 8), 20000))

    def shape(d, p):
        b = _binned(d, p, lo, dt, n)
        db = 10 * np.log10(b + 1e-300)
        return np.maximum(db - (db.max() - threshold_db), 0.0)
    s = shape(sim_d, sim_p)
    m = shape(meas_d + peak_shift, meas_p)
    s0, m0 = s - s.mean(), m - m.mean()
    xc = np.correlate(s0, m0, mode="full")
    k = int(np.argmax(xc)) - (n - 1)
    den = np.sqrt((s0 ** 2).sum() * (m0 ** 2).sum())
    rho = float(xc.max() / den) if den > 0 else 0.0
    if method == "correlation" or (method == "auto" and rho > 0.5):
        return peak_shift + k * dt, "correlation"
    return peak_shift, "peak"


def pdp_loss(sim_d, sim_p, meas_d, meas_p, align: str = "auto", threshold_db: float = 25.0,
             tau_ref: float = 500e-9, t_norm: float = 100e-9, w_unmatched: float = 0.5,
             alpha: float = 0.7, dt: float = 1e-9, detail: bool = False):
    """Dissimilarity of a simulated and a measured PDP (0 = identical).

    After :func:`align_delays`, components within ``threshold_db`` of each
    PDP's strongest are peaks. ``L_peak``: for every simulated peak the best
    measured match of ``|dtau|/t_norm + |P'_sim - P'_meas|`` (powers relative
    to each PDP's strongest, linear 0..1), weighted by ``exp(-tau/tau_ref)``
    (delay from the first simulated peak) and averaged; ``L_count``:
    ``w_unmatched |N_sim - N_meas| / max(N)``; ``L_shape``: 1 - correlation of
    the aligned binned PDPs (dB above the floor). Total
    ``alpha (L_peak + L_count) + (1 - alpha) L_shape``; no simulated path
    gives 10."""
    sd, sp = _peaks(np.asarray(sim_d, float), np.asarray(sim_p, float), threshold_db)
    md, mp = _peaks(np.asarray(meas_d, float), np.asarray(meas_p, float), threshold_db)
    if not len(sd) or not len(md):
        out = dict(total=10.0, peak=np.nan, count=np.nan, shape=np.nan, shift=0.0, method="none")
        return out if detail else out["total"]
    shift, how = align_delays(sd, sp, md, mp, align, dt, threshold_db)
    md = md + shift
    ps = 10 ** ((sp - sp.max()) / 10)
    pm = 10 ** ((mp - mp.max()) / 10)
    w = np.exp(-(sd - sd[0]) / tau_ref)
    cost = np.abs(sd[:, None] - md[None]) / t_norm + np.abs(ps[:, None] - pm[None])
    l_peak = float(np.sum(w * cost.min(1)) / len(sd))
    l_count = w_unmatched * abs(len(sd) - len(md)) / max(len(sd), len(md))
    lo = min(sd.min(), md.min()) - 20 * dt
    hi = max(sd.max(), md.max()) + 20 * dt
    n = int(min(max((hi - lo) / dt, 8), 20000))

    def shape(d, p):
        db = 10 * np.log10(_binned(d, p, lo, dt, n) + 1e-300)
        return np.maximum(db - (db.max() - threshold_db), 0.0)
    a, b = shape(sd, sp), shape(md, mp)
    # tolerate small delay errors: smooth with a 5 ns window
    k = np.ones(max(1, int(round(5e-9 / dt))))
    a, b = np.convolve(a, k, "same"), np.convolve(b, k, "same")
    a0, b0 = a - a.mean(), b - b.mean()
    den = np.sqrt((a0 ** 2).sum() * (b0 ** 2).sum())
    rho = float((a0 * b0).sum() / den) if den > 0 else 0.0
    l_shape = 1.0 - rho
    total = alpha * (l_peak + l_count) + (1 - alpha) * l_shape
    out = dict(total=float(total), peak=l_peak, count=l_count, shape=l_shape, shift=shift, method=how)
    return out if detail else out["total"]


# --------------------------------------------------------------------------- #
# Bounded gradient-free optimisation
# --------------------------------------------------------------------------- #

def _golden(f, lo, hi, tol, fa=None):
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while abs(b - a) > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return (c, fc) if fc < fd else (d, fd)


def powell(f, x0, radius=None, lower=None, upper=None, centre=None, step: float = 1.0,
           xtol: float = 0.1, ftol: float = 1e-3, max_iter: int = 10):
    """Powell's conjugate-direction method with golden-section line searches,
    constrained to a ball (``radius`` around ``centre``) and/or a box. Returns
    ``(x, f(x), n_evaluations)``."""
    x = np.asarray(x0, float).copy()
    n = len(x)
    centre = x.copy() if centre is None else np.asarray(centre, float)
    lower = None if lower is None else np.asarray(lower, float)
    upper = None if upper is None else np.asarray(upper, float)
    evals = [0]

    def ok(y):
        if radius is not None and np.linalg.norm(y - centre) > radius + 1e-9:
            return False
        if lower is not None and np.any(y < lower - 1e-12):
            return False
        if upper is not None and np.any(y > upper + 1e-12):
            return False
        return True

    def F(y):
        evals[0] += 1
        return f(y) if ok(y) else np.inf

    def span(p, u):
        """Largest feasible step interval along u from p."""
        lo, hi = -step * 4, step * 4
        for s in (1, -1):
            t = step * 4
            while t > 1e-6 and not ok(p + s * t * u):
                t *= 0.5
            if s > 0:
                hi = t
            else:
                lo = -t
        return lo, hi

    fx = F(x)
    dirs = [np.eye(n)[k] for k in range(n)]
    for _ in range(max_iter):
        x_start, f_start = x.copy(), fx
        best_drop, best_k = 0.0, 0
        for k, u in enumerate(dirs):
            lo, hi = span(x, u)
            t, ft = _golden(lambda s: F(x + s * u), lo, hi, xtol / 2)
            if ft < fx:
                if fx - ft > best_drop:
                    best_drop, best_k = fx - ft, k
                x, fx = x + t * u, ft
        new = x - x_start
        if np.linalg.norm(new) > 1e-9:
            u = new / np.linalg.norm(new)
            lo, hi = span(x, u)
            t, ft = _golden(lambda s: F(x + s * u), lo, hi, xtol / 2)
            if ft < fx:
                x, fx = x + t * u, ft
            dirs.pop(best_k)
            dirs.append(u)
        if np.linalg.norm(x - x_start) < xtol and abs(f_start - fx) <= ftol * max(abs(f_start), 1e-12):
            break
    return x, fx, evals[0]


# --------------------------------------------------------------------------- #
# Location calibration
# --------------------------------------------------------------------------- #

@dataclass
class LocationResult:
    tx: np.ndarray
    rx: np.ndarray
    loss_before: float
    loss_after: float
    moved_tx: float
    moved_rx: float
    n_traces: int
    history: list = field(default_factory=list)

    @property
    def improvement(self):
        return 1 - self.loss_after / self.loss_before if self.loss_before > 0 else 0.0


def _grid(centre, half, step, d_max, origin):
    g = np.arange(-half, half + 1e-9, step)
    X, Y = np.meshgrid(g, g)
    pts = np.c_[X.ravel(), Y.ravel()] + centre
    return pts[np.linalg.norm(pts - origin, axis=1) <= d_max + 1e-9]


def calibrate_location(tracer, meas: Measurement, which: str = "rx", d_max: float = 7.0,
                       coarse: float = 1.0, fine: float = 0.25, fine_half: float = 1.5,
                       tol: float = 0.1, max_rounds: int = 3, loss_kw: dict | None = None,
                       powell_iter: int = 4) -> LocationResult:
    """Correct the logged TX and/or RX position of ``meas`` (``which`` =
    ``"rx"``, ``"tx"`` or ``"both"``) in the horizontal plane within ``d_max``
    metres: coarse grid (``coarse`` spacing over the whole disc), fine grid
    (``fine`` spacing, +-``fine_half``) and bounded Powell refinement,
    alternating TX and RX for ``"both"`` until both move less than ``tol``."""
    loss_kw = dict(loss_kw or {})
    fc = meas.fc
    n = [0]

    def L(tx, rx):
        n[0] += 1
        P = tracer.trace(tx, rx[None], fc)
        d, p = pdp_from_paths(P, 0)
        return pdp_loss(d, p, meas.delays, meas.powers_db, **loss_kw)

    tx, rx = meas.tx.copy(), meas.rx.copy()
    l0 = L(tx, rx)
    hist = [dict(stage="start", tx=tx.copy(), rx=rx.copy(), loss=l0)]
    ends = ["rx", "tx"] if which == "both" else [which]
    cur = l0
    for _ in range(max_rounds if which == "both" else 1):
        moved = 0.0
        for end in ends:
            base = (rx if end == "rx" else tx).copy()
            orig = (meas.rx if end == "rx" else meas.tx)[:2]

            def f(xy, end=end, base=base):
                q = base.copy()
                q[:2] = xy
                return L(tx, q) if end == "rx" else L(q, rx)
            best_xy, best = base[:2].copy(), cur
            for stage, (half, stp) in (("coarse", (d_max, coarse)), ("fine", (fine_half, fine))):
                ctr = best_xy.copy()
                for xy in _grid(ctr, half, stp, d_max, orig):
                    v = f(xy)
                    if v < best - 1e-12:
                        best, best_xy = v, xy.copy()
                hist.append(dict(stage=f"{end} {stage}", xy=best_xy.copy(), loss=best))
            xy, v, _ = powell(f, best_xy, radius=d_max, centre=orig, step=fine, xtol=tol / 2,
                              max_iter=powell_iter)
            if v < best:
                best, best_xy = v, xy
            hist.append(dict(stage=f"{end} powell", xy=best_xy.copy(), loss=best))
            new = base.copy()
            new[:2] = best_xy
            moved = max(moved, float(np.linalg.norm(new - base)))
            if end == "rx":
                rx = new
            else:
                tx = new
            cur = best
        if moved < tol:
            break
    return LocationResult(tx, rx, float(l0), float(cur), float(np.linalg.norm(tx - meas.tx)),
                          float(np.linalg.norm(rx - meas.rx)), n[0], hist)


# --------------------------------------------------------------------------- #
# Material calibration
# --------------------------------------------------------------------------- #

@dataclass
class MaterialResult:
    materials: dict            # name -> calibrated Material
    scales: dict               # name -> (permittivity scale, conductivity scale)
    rmse_before: float         # dB, path gain
    rmse_after: float
    errors_before: np.ndarray  # dB per measurement (sim - meas)
    errors_after: np.ndarray
    n_traces: int


def _scaled(m, se, sc):
    """Material with every permittivity fit multiplied by ``se`` and every
    conductivity fit by ``sc`` (all frequency bands)."""
    bands = tuple((b[0] * se, b[1], b[2] * sc, b[3], b[4], b[5]) for b in m.bands)
    return dataclasses.replace(m, a=m.a * se, c=m.c * sc, bands=bands)


def calibrate_materials(tracer, measurements, materials, fit: str = "both", log_range: float = 1.0,
                        pdp_weight: float = 0.0, loss_kw: dict | None = None, max_iter: int = 6,
                        apply: bool = True) -> MaterialResult:
    """Fit material parameters of ``tracer.scene`` to measurements.

    For every name in ``materials`` the relative permittivity (``fit`` =
    ``"eps"``), the conductivity (``"sigma"``) or both are scaled by a factor in
    ``10**[-log_range, log_range]``. The objective is the RMS error (dB) of the
    ray-traced against the measured path gain over all ``measurements`` plus
    ``pdp_weight`` times the mean :func:`pdp_loss` (in dB-equivalent units of
    10 dB per unit). Bounded Powell search in log space. ``apply`` leaves the
    calibrated materials in the scene."""
    scene = tracer.scene
    loss_kw = dict(loss_kw or {})
    idx = {}
    for name in materials:
        hits = [k for k, m in enumerate(scene.materials) if m.name == name]
        if not hits:
            raise ValueError(f"material {name!r} is not used in the scene")
        idx[name] = hits[0]
    orig = {name: scene.materials[k] for name, k in idx.items()}
    per = {"eps": 1, "sigma": 1, "both": 2}[fit]
    n = [0]
    meas = list(measurements)
    by_tx = {}
    for j, m in enumerate(meas):
        by_tx.setdefault((tuple(np.round(m.tx, 6)), m.fc), []).append(j)

    def set_scales(x):
        for k, name in enumerate(materials):
            xs = x[per * k: per * (k + 1)]
            se = 10 ** xs[0] if fit in ("eps", "both") else 1.0
            sc = 10 ** (xs[-1] if fit == "both" else xs[0]) if fit in ("sigma", "both") else 1.0
            scene.materials[idx[name]] = _scaled(orig[name], se, sc)

    def evaluate(x):
        set_scales(x)
        err = np.zeros(len(meas))
        pl = np.zeros(len(meas))
        for (txk, fc), js in by_tx.items():
            n[0] += 1
            P = tracer.trace(np.array(txk), np.array([meas[j].rx for j in js]), fc)
            g = P.gain_db()
            for q, j in enumerate(js):
                err[j] = (g[q] if np.isfinite(g[q]) else -300.0) - meas[j].path_gain_db
                if pdp_weight:
                    d, p = pdp_from_paths(P, q)
                    pl[j] = pdp_loss(d, p, meas[j].delays, meas[j].powers_db, **loss_kw)
        return err, pl

    def objective(x):
        err, pl = evaluate(x)
        return float(np.sqrt(np.mean(err ** 2)) + pdp_weight * 10 * pl.mean())

    x0 = np.zeros(per * len(materials))
    err0, _ = evaluate(x0)
    x, _, _ = powell(objective, x0, lower=-log_range * np.ones_like(x0), upper=log_range * np.ones_like(x0),
                     step=log_range / 2, xtol=0.01, ftol=1e-4, max_iter=max_iter)
    err1, _ = evaluate(x)
    scales = {}
    for k, name in enumerate(materials):
        xs = x[per * k: per * (k + 1)]
        scales[name] = (10 ** xs[0] if fit in ("eps", "both") else 1.0,
                        10 ** (xs[-1] if fit == "both" else xs[0]) if fit in ("sigma", "both") else 1.0)
    cal = {name: scene.materials[idx[name]] for name in materials}
    if not apply:
        for name in materials:
            scene.materials[idx[name]] = orig[name]
    return MaterialResult(cal, scales, float(np.sqrt(np.mean(err0 ** 2))), float(np.sqrt(np.mean(err1 ** 2))),
                          err0, err1, n[0])
