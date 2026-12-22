"""Analysis helpers: statistics, fits, polarization metrics and angle estimation.

* :func:`acdf`: empirical CDFs of several repetitions on common bins, with
  the mean CDF and its spread.
* :func:`log2dfit`: fit ``v = a log10(x) + b log10(y) + c`` (plus the
  residual spread), the two-variable dependency used by parameter tables
  (e.g. a spread depending on frequency and distance).
* :func:`regression`: N-variable linear regression of the mean *and* of the
  standard deviation, ``mu = X b_mu``, ``sigma = X b_sigma``.
* :func:`calc_xpr`: linear and circular cross-polarization ratios and the
  co-polar ratio from Jones matrices or a :class:`ClusterSet`.
* :func:`angular_spreads_sphere`: azimuth/elevation spreads on the sphere,
  after rotating the power-weighted mean direction to the horizon (no
  distortion near the poles), with the optional bank angle that maximizes
  the azimuth spread.
* :func:`pack_sphere`: N nearly equidistant directions (Fibonacci lattice).
* :func:`estimate_angles`: arrival (or departure) angles of every path of a
  :class:`~propagon.simulation.Channel` from its coefficients on a known
  array, by beam scanning over a sphere grid with local refinement.
* :func:`phase_center`: phase-centre (element position) estimate from a
  measured complex pattern.
* :func:`check_los`: LOS / ground-reflection state of a channel;
  :func:`los_channels`: a quick LOS-only preview of links.
* :func:`slerp`, :func:`xcorrcoeff`.
"""
from __future__ import annotations

import numpy as np

C0 = 299792458.0


def acdf(values, bins=None, n_bins: int = 201):
    """Empirical CDFs of the columns of ``values`` (samples x repetitions)
    on common ``bins``. Returns ``(bins, cdfs, mean_cdf, std_cdf)``; NaNs
    are ignored."""
    v = np.asarray(values, dtype=float)
    if v.ndim == 1:
        v = v[:, None]
    if bins is None:
        lo, hi = np.nanmin(v), np.nanmax(v)
        bins = np.linspace(lo, hi, n_bins)
    bins = np.asarray(bins, dtype=float)
    cdfs = np.empty((len(bins), v.shape[1]))
    for k in range(v.shape[1]):
        x = np.sort(v[:, k][np.isfinite(v[:, k])])
        cdfs[:, k] = np.searchsorted(x, bins, side="right") / max(len(x), 1)
    return bins, cdfs, cdfs.mean(1), cdfs.std(1)


def log2dfit(x, y, values, weights=None) -> dict:
    """Least-squares fit of ``values = a log10(x) + b log10(y) + c``.

    Returns ``a``, ``b``, ``c`` and the residual standard deviation ``sigma``.
    Pass ``y=None`` for a one-variable fit (``b`` = 0)."""
    x = np.asarray(x, dtype=float).ravel()
    v = np.asarray(values, dtype=float).ravel()
    cols = [np.log10(x)]
    if y is not None:
        cols.append(np.log10(np.asarray(y, dtype=float).ravel()))
    A = np.column_stack(cols + [np.ones_like(x)])
    ok = np.all(np.isfinite(A), 1) & np.isfinite(v)
    w = np.ones(len(v)) if weights is None else np.asarray(weights, float).ravel()
    sw = np.sqrt(w[ok])
    coef, *_ = np.linalg.lstsq(A[ok] * sw[:, None], v[ok] * sw, rcond=None)
    res = v[ok] - A[ok] @ coef
    out = dict(a=float(coef[0]), b=float(coef[1]) if y is not None else 0.0, c=float(coef[-1]),
               sigma=float(np.sqrt(np.average(res ** 2, weights=w[ok]))))
    return out


def regression(X, y, model_sigma: bool = True) -> dict:
    """Linear regression of ``y`` on the columns of ``X`` (an intercept is
    added). With ``model_sigma`` the standard deviation is modelled too:
    ``E|residual| * sqrt(pi / 2)`` is regressed on the same variables (exact
    for Gaussian residuals). Returns ``beta_mu``, ``beta_sigma`` (intercept
    first), ``sigma`` (overall residual std) and ``r2``."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] != np.size(y):
        X = X.T
    yv = np.asarray(y, dtype=float).ravel()
    A = np.column_stack([np.ones(len(yv)), X])
    ok = np.all(np.isfinite(A), 1) & np.isfinite(yv)
    b, *_ = np.linalg.lstsq(A[ok], yv[ok], rcond=None)
    res = yv[ok] - A[ok] @ b
    out = dict(beta_mu=b, sigma=float(res.std()),
               r2=float(1 - res.var() / max(yv[ok].var(), 1e-300)))
    if model_sigma:
        bs, *_ = np.linalg.lstsq(A[ok], np.abs(res) * np.sqrt(np.pi / 2), rcond=None)
        out["beta_sigma"] = bs
    return out


def calc_xpr(jones, powers=None) -> dict:
    """Cross-polarization metrics of Jones matrices ``(..., 2, 2)`` (or
    ``(..., 4)`` as (tt, tp, pt, pp), or a ClusterSet with ``jones``).

    ``xpr_linear`` = (|tt|^2 + |pp|^2) / (|tp|^2 + |pt|^2), ``xpr_circular``
    the same in the LHCP/RHCP basis, and ``cpr`` = |tt|^2 / |pp|^2 (V/H
    co-polar ratio), all in dB and power-weighted over the leading axes."""
    if hasattr(jones, "jones"):
        cs = jones
        powers = cs.ray_powers() if powers is None else powers
        jones = cs.jones
    J = np.asarray(jones, dtype=complex)
    if J.shape[-1] == 4:
        J = J.reshape(J.shape[:-1] + (2, 2))
    J = J.reshape(-1, 2, 2)
    w = np.ones(len(J)) if powers is None else np.asarray(powers, float).ravel()
    T = np.array([[1, 1j], [1, -1j]]) / np.sqrt(2)
    Jc = np.conj(T).T[None] @ J @ T[None]

    def ratio(M):
        co = np.sum(w * (np.abs(M[:, 0, 0]) ** 2 + np.abs(M[:, 1, 1]) ** 2))
        cr = np.sum(w * (np.abs(M[:, 0, 1]) ** 2 + np.abs(M[:, 1, 0]) ** 2))
        return 10 * np.log10(co / max(cr, 1e-300))

    cpr = 10 * np.log10(np.sum(w * np.abs(J[:, 0, 0]) ** 2) / max(np.sum(w * np.abs(J[:, 1, 1]) ** 2), 1e-300))
    return dict(xpr_linear=float(ratio(J)), xpr_circular=float(ratio(Jc)), cpr=float(cpr))


def _unit(az, el):
    a, e = np.deg2rad(az), np.deg2rad(el)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def _wrapped_spread(a_deg, w):
    a = np.deg2rad(a_deg)
    m = np.angle(np.sum(w * np.exp(1j * a)))
    d = np.angle(np.exp(1j * (a - m)))
    return float(np.rad2deg(np.sqrt(np.sum(w * d ** 2) / np.sum(w))))


def angular_spreads_sphere(az_deg, el_deg, powers, bank: bool = True) -> dict:
    """Azimuth and elevation spreads (deg) of paths on the sphere.

    The power-weighted mean direction is rotated to (az, el) = (0, 0), so
    paths near the zenith are not distorted; with ``bank`` the bundle is
    also rolled about the mean direction by the angle that maximizes the
    azimuth spread (the elevation spread is then the minor spread). Returns
    ``as``, ``es``, the mean ``az``, ``el`` and the ``bank`` angle."""
    w = np.asarray(powers, float).ravel()
    v = _unit(np.asarray(az_deg, float).ravel(), np.asarray(el_deg, float).ravel())
    m = np.sum(w[:, None] * v, 0)
    m /= max(np.linalg.norm(m), 1e-300)
    az0 = np.arctan2(m[1], m[0])
    el0 = np.arcsin(np.clip(m[2], -1, 1))
    Rz = np.array([[np.cos(-az0), -np.sin(-az0), 0], [np.sin(-az0), np.cos(-az0), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(el0), 0, np.sin(el0)], [0, 1, 0], [-np.sin(el0), 0, np.cos(el0)]])
    u = v @ (Ry @ Rz).T

    def spreads(uu):
        a = np.rad2deg(np.arctan2(uu[:, 1], uu[:, 0]))
        e = np.rad2deg(np.arcsin(np.clip(uu[:, 2], -1, 1)))
        return _wrapped_spread(a, w), _wrapped_spread(e, w)

    best = (*spreads(u), 0.0)
    if bank:
        for b in np.arange(1.0, 180.0, 1.0):
            c, s = np.cos(np.deg2rad(b)), np.sin(np.deg2rad(b))
            Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            a_s, e_s = spreads(u @ Rx.T)
            if a_s > best[0] + 1e-12:
                best = (a_s, e_s, b)
    return {"as": best[0], "es": best[1], "az": float(np.rad2deg(az0)),
            "el": float(np.rad2deg(el0)), "bank": best[2]}


def pack_sphere(n: int):
    """``n`` nearly equidistant unit vectors (Fibonacci lattice); returns
    ``(vectors (n, 3), azimuth_deg, elevation_deg)``."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z ** 2)
    v = np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)
    return v, np.rad2deg(np.arctan2(v[:, 1], v[:, 0])), np.rad2deg(np.arcsin(z))


def slerp(a, b, t):
    """Spherical linear interpolation between (complex) vectors ``a`` and
    ``b`` at ``t`` in [0, 1] (keeps the norm when both have the same norm)."""
    a = np.asarray(a)
    b = np.asarray(b)
    t = np.asarray(t, dtype=float)[..., None] if np.ndim(t) else float(t)
    na, nb = np.linalg.norm(a, axis=-1, keepdims=True), np.linalg.norm(b, axis=-1, keepdims=True)
    dot = np.real(np.sum(np.conj(a) * b, -1, keepdims=True)) / np.maximum(na * nb, 1e-300)
    om = np.arccos(np.clip(dot, -1, 1))
    so = np.sin(om)
    lin = so < 1e-9
    with np.errstate(invalid="ignore", divide="ignore"):
        ca = np.where(lin, 1 - t, np.sin((1 - t) * om) / so)
        cb = np.where(lin, t, np.sin(t * om) / so)
    return ca * a + cb * b


def xcorrcoeff(a, b, axis=None):
    """Complex correlation coefficient sum(a conj b) / sqrt(sum|a|^2 sum|b|^2)
    of zero-mean versions of ``a`` and ``b``."""
    a = np.asarray(a)
    b = np.asarray(b)
    a = a - a.mean(axis=axis, keepdims=axis is not None)
    b = b - b.mean(axis=axis, keepdims=axis is not None)
    num = np.sum(a * np.conj(b), axis=axis)
    return num / np.sqrt(np.sum(np.abs(a) ** 2, axis=axis) * np.sum(np.abs(b) ** 2, axis=axis))


def _steering(array, dirs, orientation, fc):
    arr = array.with_fc(fc) if hasattr(array, "with_fc") else array
    ft, fp = arr.field_gcs(dirs, orientation)
    k0 = 2 * np.pi * fc / C0
    ph = np.exp(1j * k0 * dirs @ arr.positions_gcs(orientation).T)
    return ft * ph, fp * ph


def phase_difference(array, threshold_db: float = 20.0) -> np.ndarray:
    """Largest phase step in degrees between neighbouring samples of every element
    pattern of a :class:`~propagon.arrayant.PatternArray`.

    Samples weaker than ``threshold_db`` below the element's peak are ignored. Steps
    above roughly 15 degrees call for spherical instead of linear interpolation
    (``interpolation="slerp"``) or a finer grid."""
    P = np.stack([array.e_theta, array.e_phi])
    pw = np.abs(P) ** 2
    floor = pw.sum(0).max(axis=(1, 2)) * 10 ** (-threshold_db / 10)
    ok = pw >= floor[None, :, None, None]
    out = np.zeros(P.shape[1])
    wrap = np.isclose((array.azimuth[0] + 2 * np.pi - array.azimuth[-1]),
                      np.median(np.diff(array.azimuth))) if array.azimuth.size > 2 else False
    for ax in (2, 3):
        a, b = P, np.roll(P, -1, ax)
        m = ok & np.roll(ok, -1, ax)
        if ax == 2 or not wrap:
            m[(slice(None),) * ax + (-1,)] = False
        step = np.where(m, np.abs(np.angle(a * np.conj(b))), 0.0)
        out = np.maximum(out, step.max(axis=(0, 2, 3)))
    return np.rad2deg(out)


def sphere_test_array(fc: float | None = None, n: int = 28, res_deg: float = 2.0):
    """Probe antenna that separates directions and polarizations of single paths.

    ``n`` directional elements at one point look in ``n`` nearly equidistant directions, each
    with the power pattern ``((1 + cos psi) / 2)^4`` and once per polarization (``n`` vertical, then
    ``n`` horizontal elements), so paths of any polarization can be located. Use it as
    transmit or receive array and hand the channel to :func:`estimate_angles` and
    :func:`estimate_xpr`. Returns a :class:`~propagon.arrayant.PatternArray` with ``2 n`` elements."""
    from .arrayant import PatternArray, _grid
    el, az = _grid(res_deg)
    E, A = np.meshgrid(el, az, indexing="ij")
    u = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
    g = ((1 + np.clip(u @ pack_sphere(n)[0].T, -1, 1)) / 2) ** 2
    g = np.moveaxis(g, -1, 0).astype(complex)
    return PatternArray(np.concatenate([g, 0 * g]), np.concatenate([0 * g, g]), el, az, fc=fc,
                        positions=np.zeros((2 * n, 3)), name="sphere-test")


def estimate_xpr(channel, array, angles: dict | None = None, orientation=(0.0, 0.0, 0.0),
                 side: str = "rx", snapshot: int = 0) -> dict:
    """Polarization of every path, from the coefficients of a multi-element array.

    With the path directions of :func:`estimate_angles` (computed when ``angles`` is
    ``None``) the vertical and horizontal field components are fitted by least squares.
    Returns per path the linear ratio ``vertical / horizontal`` and the circular ratio
    ``right / left`` in dB, and the two complex ``components``."""
    ang = estimate_angles(channel, array, orientation, side, snapshot) if angles is None else angles
    c = channel.coeff[snapshot]
    if side == "rx":
        h = c[:, np.argmax(np.sum(np.abs(c) ** 2, axis=(0, 2))), :]
    else:
        h = c[np.argmax(np.sum(np.abs(c) ** 2, axis=(1, 2))), :, :]
    az, el = np.deg2rad(ang["azimuth"]), np.deg2rad(ang["elevation"])
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    ft, fp = _steering(array, d, orientation, channel.fc)
    comp = np.zeros((h.shape[-1], 2), complex)
    for i in range(h.shape[-1]):
        comp[i] = np.linalg.lstsq(np.stack([ft[i], fp[i]], 1), h[:, i], rcond=None)[0]

    def db(a, b):
        return 10 * np.log10(np.maximum(np.abs(a) ** 2, 1e-60) / np.maximum(np.abs(b) ** 2, 1e-60))
    v, w = comp[:, 0], comp[:, 1]
    return dict(linear=db(v, w), circular=db(v + 1j * w, v - 1j * w), components=comp)


def estimate_angles(channel, array, orientation=(0.0, 0.0, 0.0), side: str = "rx",
                    snapshot: int = 0, n_grid: int = 4000, refine: int = 3) -> dict:
    """Angles of every path of ``channel`` estimated from its coefficients.

    ``array`` is the receive (``side="rx"``) or transmit array the channel
    was computed with, ``orientation`` its orientation. For each path the
    coefficient vector over that side's elements (summed coherently over
    the other side) is matched against the array response of every
    direction of a :func:`pack_sphere` grid, for both polarizations; the
    best direction is refined ``refine`` times on a finer local grid. Works
    best with many elements spread in 3-D (e.g. a cube or sphere of dipoles
    or patches). Returns azimuth and elevation (deg) and the matching
    quality (normalized correlation 0..1) per path."""
    c = channel.coeff[snapshot]                                   # (rx, tx, P)
    if side == "rx":
        h = c[:, np.argmax(np.sum(np.abs(c) ** 2, axis=(0, 2))), :]   # strongest tx port
    else:
        h = c[np.argmax(np.sum(np.abs(c) ** 2, axis=(1, 2))), :, :]
    fc = channel.fc
    v, _, _ = pack_sphere(n_grid)

    gref = [None]

    def score(dirs, hp, prefer_gain=True):
        at, ap = _steering(array, dirs, orientation, fc)
        # best combination of the two polarization responses (least squares)
        G = np.stack([at, ap], -1)                               # (D, E, 2)
        GH = np.conj(np.swapaxes(G, 1, 2))
        Q = GH @ G + 1e-12 * np.eye(2)
        bvec = GH @ hp
        x = np.linalg.solve(Q, bvec[..., None])[..., 0]
        fit = np.einsum("dei,di->de", G, x)
        corr = np.abs(np.sum(np.conj(fit) * hp[None], 1)) ** 2 / (
            np.sum(np.abs(fit) ** 2, 1) * np.sum(np.abs(hp) ** 2) + 1e-300)
        # mirror-symmetric arrays: among equally good directions prefer the one
        # where the elements have more gain (front side of directional elements)
        if not prefer_gain:
            return corr
        g = np.real(np.einsum("dei,dei->d", np.conj(G), G))
        if gref[0] is None:
            gref[0] = max(g.max(), 1e-300)    # set on the coarse grid, then fixed
        return corr + 3e-3 * g / gref[0]

    from .antenna import _as_rotation
    R = _as_rotation(orientation)

    def refine_from(best, hp):
        sc = score(best[None], hp, False)[0]
        step = np.sqrt(4 * np.pi / n_grid)
        for _ in range(refine):
            loc, _, _ = pack_sphere(400)
            cand = best[None] + step * loc
            cand /= np.linalg.norm(cand, axis=1, keepdims=True)
            s2 = score(cand, hp, False)
            if s2.max() > sc:
                best, sc = cand[np.argmax(s2)], s2.max()
            step /= 4
        return best, score(best[None], hp)[0]

    az, el, q = [], [], []
    for p in range(h.shape[-1]):
        hp = h[:, p]
        if not np.any(hp):
            az.append(np.nan), el.append(np.nan), q.append(0.0)
            continue
        s = score(v, hp)
        b0 = v[np.argmax(s)]
        # planar arrays cannot tell a direction from its mirror image in the
        # array plane: refine both and keep the better one (ties: more gain)
        loc = R.T @ b0
        b1 = R @ (loc * np.array([-1.0, 1.0, 1.0]))
        best, sc = max((refine_from(b0, hp), refine_from(b1, hp)), key=lambda t: t[1])
        az.append(np.rad2deg(np.arctan2(best[1], best[0])))
        el.append(np.rad2deg(np.arcsin(np.clip(best[2], -1, 1))))
        q.append(float(min(sc, 1.0)))
    return dict(azimuth=np.asarray(az), elevation=np.asarray(el), quality=np.asarray(q))


def phase_center(theta_deg, phi_deg, field, fc: float, min_rel_power_db: float = -10.0):
    """Phase centre (m, local frame) of an element from its complex far-field
    pattern ``field`` sampled on ``theta_deg`` x ``phi_deg`` (zenith and
    azimuth grids, field shape (n_theta, n_phi)).

    The far-field phase of an element at position p contains
    ``k r(theta, phi) . p``. The phase differences between neighbouring
    samples (above ``min_rel_power_db`` of the peak) are fitted by least
    squares, which needs no phase unwrapping."""
    th, ph = np.meshgrid(np.deg2rad(theta_deg), np.deg2rad(phi_deg), indexing="ij")
    r = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    F = np.asarray(field, dtype=complex)
    pw = np.abs(F) ** 2
    ok = pw >= pw.max() * 10 ** (min_rel_power_db / 10)
    k0 = 2 * np.pi * fc / C0
    rows, rhs = [], []
    for ax in (0, 1):
        a = [slice(None), slice(None)]
        b = [slice(None), slice(None)]
        a[ax], b[ax] = slice(None, -1), slice(1, None)
        m = ok[tuple(a)] & ok[tuple(b)]
        dphi = np.angle(F[tuple(b)] * np.conj(F[tuple(a)]))[m]
        dr = (r[tuple(b)] - r[tuple(a)])[m]
        rows.append(k0 * dr)
        rhs.append(dphi)
    A, y = np.vstack(rows), np.concatenate(rhs)
    p, *_ = np.linalg.lstsq(A, y, rcond=None)
    return p


def check_los(channel) -> dict:
    """LOS and ground-reflection state of a :class:`Channel`.

    Returns ``state``: 0 no direct path (NLOS/O2I), 1 LOS path, 2 LOS path
    and ground reflection, 3 ground reflection without a LOS path; plus the
    column indices ``los_path`` and ``ground_path`` (-1 when absent) and the
    LOS share of the received power per snapshot."""
    info = channel.path_info or {}
    gr = int(info.get("ground_reflection", -1))
    los = 0 if channel.los else -1
    p = np.sum(np.abs(channel.coeff) ** 2, axis=(1, 2))           # (T, P)
    tot = np.maximum(p.sum(1), 1e-300)
    share = p[:, los] / tot if los >= 0 else np.zeros(len(tot))
    state = (1 if los >= 0 else 0) + (2 if gr >= 0 else 0)
    state = {0: 0, 1: 1, 2: 3, 3: 2}[state]
    return dict(state=state, los_path=los, ground_path=gr, los_power_share=share)


def los_channels(sim, tx, rx, include_loss: bool = True):
    """LOS-only channel of a link (direct path with antenna patterns,
    polarization and spherical-wave geometry, no scattering): a fast preview,
    like QuaDRiGa's ``get_los_channels``. Uses the ``Freespace`` scenario at
    the simulation's frequency; with ``include_loss=False`` the free-space
    loss is removed (coefficients carry only the antenna response and the
    phase)."""
    from .simulation import Simulation
    s = Simulation("Freespace", fc=sim.fc, seed=getattr(sim, "seed", None))
    ch = s.run(tx, rx)
    if not include_loss:
        g = 10 ** (np.asarray(ch.loss_db, float) / 20)
        ch.coeff = ch.coeff * np.reshape(g, (-1, 1, 1, 1))
        ch.loss_db = np.zeros_like(np.asarray(ch.loss_db, float))
    return ch
