"""Shared pieces of the ray-tracer converters: building :class:`~propagon.Paths`
from another tool's path list, wrapping them in a scenario, and comparing two
sets of paths (3.2)."""
from __future__ import annotations

import warnings

import numpy as np

from ..raytrace import (INTER_DIFFRACTION, INTER_REFLECTION, INTER_SCATTERING, KIND_DIFFRACTION, KIND_LOS,
                        KIND_PENETRATION, KIND_REFLECTION, KIND_SCATTERING, Paths)

#: code of a wall crossing while reading a file. Propagon counts crossings in
#: ``Paths.transmissions`` instead of listing them as interaction points.
INTER_TRANSMISSION = 9


class InteropWarning(UserWarning):
    """Something in an imported file could not be taken over exactly."""


def warn(msg: str):
    warnings.warn(msg, InteropWarning, stacklevel=3)


def need(module: str, extra: str = "interop"):
    """Import an optional dependency or say how to install it."""
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(f"this converter needs {module.split('.')[0]}: pip install 'propagon[{extra}]'") from e


def unit_from_zenith_azimuth(zenith, azimuth):
    """Unit vectors from zenith and azimuth in radians."""
    zenith, azimuth = np.asarray(zenith, float), np.asarray(azimuth, float)
    s = np.sin(zenith)
    return np.stack([s * np.cos(azimuth), s * np.sin(azimuth), np.cos(zenith)], -1)


def zenith_azimuth(v):
    """Zenith and azimuth in radians of (unit) vectors."""
    v = np.asarray(v, float)
    r = np.maximum(np.linalg.norm(v, axis=-1), 1e-300)
    return np.arccos(np.clip(v[..., 2] / r, -1, 1)), np.arctan2(v[..., 1], v[..., 0])


def split_transmissions(points, codes):
    """Move wall crossings (code :data:`INTER_TRANSMISSION`) out of the
    interaction lists ``points (M, D, 3)``, ``codes (M, D)``. Returns the points
    and codes with the remaining interactions packed to the front, and the
    number of crossings per path."""
    codes = np.asarray(codes, int)
    points = np.asarray(points, float)
    M, D = codes.shape
    trans = codes == INTER_TRANSMISSION
    keep = (codes != 0) & ~trans
    n_max = max(int(keep.sum(1).max()) if M else 0, 1)
    pts = np.full((M, n_max, 3), np.nan)
    out = np.zeros((M, n_max), int)
    r, c = np.nonzero(keep)
    slot = np.cumsum(keep, axis=1)[r, c] - 1
    pts[r, slot] = points[r, c]
    out[r, slot] = codes[r, c]
    return pts, out, trans.sum(1)


def path_length(tx, rx, points, codes):
    """Length in metres of polylines TX - interaction points - RX, ``(M,)``.
    ``tx`` and ``rx`` broadcast to ``(M, 3)``."""
    points = np.asarray(points, float)
    M = len(points)
    last = np.broadcast_to(np.asarray(tx, float), (M, 3)).copy()
    rx = np.broadcast_to(np.asarray(rx, float), (M, 3))
    total = np.zeros(M)
    for d in range(points.shape[1]):
        on = codes[:, d] != 0
        total[on] += np.linalg.norm(points[on, d] - last[on], axis=1)
        last[on] = points[on, d]
    return total + np.linalg.norm(rx - last, axis=1)


def end_directions(tx, rx, points, codes):
    """Departure and arrival unit vectors of polylines (arrival points from the
    receiver to the last interaction)."""
    points = np.asarray(points, float)
    M = len(points)
    tx = np.broadcast_to(np.asarray(tx, float), (M, 3))
    rx = np.broadcast_to(np.asarray(rx, float), (M, 3))
    first, last = rx.copy(), tx.copy()
    seen = np.zeros(M, bool)
    for d in range(points.shape[1]):
        on = codes[:, d] != 0
        new = on & ~seen
        first[new] = points[new, d]
        last[on] = points[on, d]
        seen |= on

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-300)
    return unit(first - tx), unit(last - rx)


def single_polarization(gain):
    """2x2 field matrices from one complex gain per path measured between
    vertically polarized antennas. The file says nothing about the other three
    entries: cross-polarization is set to zero and the horizontal entry gets the
    same strength with the sign of a line-of-sight path."""
    gain = np.asarray(gain, complex)
    a = np.zeros(gain.shape + (2, 2), complex)
    a[..., 0, 0] = gain
    a[..., 1, 1] = -gain
    return a


def build_paths(tx, rx, fc, rx_index, a, delay, dod, doa, points, codes, transmissions=None, doppler=None,
                tx_velocity=None, rx_velocity=None, info=None) -> Paths:
    """A :class:`~propagon.Paths` from flat lists of ``M`` paths (``rx_index``
    gives the receiver of each). Paths are sorted by delay per receiver."""
    rx = np.atleast_2d(np.asarray(rx, float))
    N = len(rx)
    rx_index = np.asarray(rx_index, int)
    codes = np.asarray(codes, int)
    points = np.asarray(points, float)
    M = len(rx_index)
    ntr = np.zeros(M, int) if transmissions is None else np.asarray(transmissions, int)
    fd = np.zeros(M) if doppler is None else np.asarray(doppler, float)
    kind = np.full(M, KIND_LOS)
    kind[ntr > 0] = KIND_PENETRATION
    kind[np.any(codes == INTER_REFLECTION, axis=1)] = KIND_REFLECTION
    kind[np.any(codes == INTER_DIFFRACTION, axis=1)] = KIND_DIFFRACTION
    kind[np.any(codes == INTER_SCATTERING, axis=1)] = KIND_SCATTERING
    order = np.lexsort((delay, rx_index))
    cnt = np.bincount(rx_index, minlength=N)
    P = int(cnt.max()) if N else 0
    r = rx_index[order]
    slot = np.arange(M) - np.r_[0, np.cumsum(cnt)[:-1]][r] if N else order

    def pad(x, fill, dtype=None):
        x = np.asarray(x)
        out = np.full((N, P) + x.shape[1:], fill, dtype=dtype or x.dtype)
        out[r, slot] = x[order]
        return out

    return Paths(tx=np.asarray(tx, float), rx=rx, fc=float(fc), a=pad(np.asarray(a, complex), 0),
                 delay=pad(np.asarray(delay, float), 0.0), dod=pad(np.asarray(dod, float), 0.0),
                 doa=pad(np.asarray(doa, float), 0.0), kind=pad(kind, -1), order=pad((codes != 0).sum(1), 0),
                 points=pad(points, np.nan), faces=pad(np.full(codes.shape, -1), -1),
                 valid=pad(np.ones(M, bool), False), info=dict(info or {}), interactions=pad(codes, 0),
                 transmissions=pad(ntr, 0), doppler=pad(fd, 0.0),
                 tx_velocity=np.zeros(3) if tx_velocity is None else np.asarray(tx_velocity, float),
                 rx_velocity=np.zeros((N, 3)) if rx_velocity is None else np.asarray(rx_velocity, float))


def carrier_phase_sign(gain, delay, los, fc):
    """How the propagation phase appears in complex path gains, judged by the
    line-of-sight paths ``los`` (their field has no other phase than 0 or 180
    degrees): ``-1`` for ``exp(-j 2 pi fc tau)``, ``+1`` for the conjugate
    convention, ``0`` when it is not included, ``None`` if that cannot be told."""
    gain, delay = np.asarray(gain)[los], np.asarray(delay)[los]
    gain, delay = gain[np.abs(gain) > 0], delay[np.abs(gain) > 0]
    if len(gain) < 3:
        return None
    u, turn = gain / np.abs(gain), np.exp(2j * np.pi * fc * delay)
    score = {-1: abs(np.mean(u * turn)), 1: abs(np.mean(u * turn.conj())), 0: abs(np.mean(u))}
    best = max(score, key=score.get)
    second = max(v for k, v in score.items() if k != best)
    return best if score[best] >= 0.9 and score[best] - second >= 0.1 else None


def guess_tracer(paths_list) -> dict:
    """Ray tracer settings that look for the kinds of paths in ``paths_list``
    (at most three interactions, the most Propagon traces)."""
    codes = [p.interactions[p.valid] for p in paths_list]
    depth = max([int((c != 0).sum(1).max()) if len(c) else 0 for c in codes] + [0])
    has = {k: any(np.any(c == k) for c in codes) for k in (INTER_REFLECTION, INTER_DIFFRACTION, INTER_SCATTERING)}
    several = any(np.any((c != 0).sum(1) > 1) and np.any((c == INTER_DIFFRACTION) | (c == INTER_SCATTERING))
                  for c in codes)
    ntr = max([int(p.transmissions[p.valid].max()) if p.valid.any() else 0 for p in paths_list] + [0])
    out = dict(max_depth=min(max(depth, 1), 3), reflection=has[INTER_REFLECTION], diffraction=has[INTER_DIFFRACTION],
               scattering=has[INTER_SCATTERING], mixed=bool(several), wall_model="slab")
    if ntr:
        out.update(refraction=True, max_transmissions=ntr)
    return out


def make_scenario(name, scene, links, tx_sets, rx_sets, source, report=None, tracer=None, meta=None):
    """An :class:`propagon.atlas.Scenario` from converted parts. ``links`` is a
    list of ``(tx set, rx set, fc, [Paths per transmitter])``; the sets map a
    name to positions or a :class:`propagon.atlas.DeviceSet`."""
    from ..atlas import Scenario
    sc = Scenario(name, dict(meta or {}, imported_from=source, import_report=report or {}))
    if scene is not None:
        sc.set_scene(scene)
    for k, v in tx_sets.items():
        sc.add_transmitters(k, v)
    for k, v in rx_sets.items():
        sc.add_receivers(k, v)
    for ts, rs, fc, plist in links:
        sc.add_paths(ts, rs, fc, plist)
    sc.tracer = tracer or guess_tracer([p for li in links for p in li[3]])
    return sc


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #

def _match_one(da, ua, db, ub, tol, cos_tol):
    """Pairs of paths with equal delay (within ``tol``) and arrival direction,
    closest first, each path used once."""
    if not len(da) or not len(db):
        return np.zeros(0, int), np.zeros(0, int)
    dt = np.abs(da[:, None] - db[None])
    # the angle term separates paths of equal delay, e.g. off symmetric walls
    ang = 1.0 - np.clip(ua @ ub.T, -1, 1)
    i, j = np.nonzero((dt <= tol) & (ang <= cos_tol))
    order = np.argsort(dt[i, j] / tol + ang[i, j] / cos_tol, kind="stable")
    ua_, ub_, out = np.zeros(len(da), bool), np.zeros(len(db), bool), []
    for k in order:
        if not ua_[i[k]] and not ub_[j[k]]:
            ua_[i[k]] = ub_[j[k]] = True
            out.append((i[k], j[k]))
    out = np.array(out, int).reshape(-1, 2)
    return out[:, 0], out[:, 1]


def compare_paths(a, b, delay_tol: float = 1e-10, angle_tol_deg: float = 1.0, polarization: str = "vv") -> dict:
    """Compare two sets of paths between the same transmitter(s) and receivers.

    ``a`` and ``b`` are :class:`~propagon.Paths` or equally long lists of them
    (one per transmitter). Paths are paired by delay (``delay_tol`` seconds) and
    arrival direction (``angle_tol_deg``). ``polarization="vv"`` compares the
    vertical to vertical entry of the field matrices (all that single-gain files
    hold), ``"full"`` the whole 2x2 matrix.

    Returns ``matched``, ``only_a``, ``only_b`` (path counts), the median, 90 %
    and largest absolute gain difference of matched paths and of the total gain
    per receiver in dB, the largest delay difference (s), and ``field_error``:
    the RMS difference of the complex fields of matched paths over their RMS
    strength."""
    if polarization not in ("vv", "full"):
        raise ValueError('polarization must be "vv" or "full"')
    a = [a] if isinstance(a, Paths) else list(a)
    b = [b] if isinstance(b, Paths) else list(b)
    if len(a) != len(b) or any(p.n_rx != q.n_rx for p, q in zip(a, b)):
        raise ValueError("a and b must hold the same transmitters and receivers")
    cos_tol = 1.0 - np.cos(np.deg2rad(angle_tol_deg))

    def field(p, i):
        f = p.a[i, p.valid[i]]
        return f[:, :1, 0] if polarization == "vv" else f.reshape(len(f), 4) / np.sqrt(2)
    n = dict(matched=0, only_a=0, only_b=0)
    gd, td, dd, err, ref = [], [], [0.0], 0.0, 0.0
    for p, q in zip(a, b):
        for i in range(p.n_rx):
            fa, fb = field(p, i), field(q, i)
            ta, tb = p.delay[i, p.valid[i]], q.delay[i, q.valid[i]]
            ia, ib = _match_one(ta, p.doa[i, p.valid[i]], tb, q.doa[i, q.valid[i]], delay_tol, cos_tol)
            n["matched"] += len(ia)
            n["only_a"] += len(ta) - len(ia)
            n["only_b"] += len(tb) - len(ib)
            ga, gb = np.sum(np.abs(fa) ** 2, 1), np.sum(np.abs(fb) ** 2, 1)
            ok = (ga[ia] > 0) & (gb[ib] > 0)
            gd.append(10 * np.log10(ga[ia][ok] / gb[ib][ok]))
            if ga.sum() > 0 and gb.sum() > 0:
                td.append(10 * np.log10(ga.sum() / gb.sum()))
            if len(ia):
                dd.append(float(np.abs(ta[ia] - tb[ib]).max()))
                err += float(np.sum(np.abs(fa[ia] - fb[ib]) ** 2))
                ref += float(np.sum(np.abs(fa[ia]) ** 2))

    def stats(x):
        x = np.abs(np.asarray(x))
        if not len(x):
            return dict(median=float("nan"), p90=float("nan"), max=float("nan"))
        return dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)), max=float(x.max()))
    return dict(**n, path_gain_diff_db=stats(np.concatenate(gd) if gd else []), total_gain_diff_db=stats(td),
                max_delay_diff_s=float(max(dd)), field_error=float(np.sqrt(err / ref)) if ref > 0 else float("nan"))


def regenerate(scenario, fc: float | None = None, tx_set: str | None = None, rx_set: str | None = None,
               delay_tol: float = 1e-10, angle_tol_deg: float = 1.0, polarization: str = "vv", **tracer) -> dict:
    """Check an imported scenario: trace its scene again with Propagon and
    compare with the imported paths (:func:`compare_paths`; ``a`` is the import,
    ``b`` is Propagon). ``tracer`` overrides the ray tracer settings guessed from
    the imported paths. The traced paths are returned under ``"paths"``."""
    links = [l for l in scenario.links if (fc is None or abs(l["fc"] - fc) <= 1e-6 * fc)
             and tx_set in (None, l["tx_set"]) and rx_set in (None, l["rx_set"])]
    if not links:
        raise ValueError("no stored link matches")
    rt = scenario.make_tracer(**tracer)
    old, new = [], []
    for l in links:
        ts, rs = scenario.device_set(l["tx_set"]), scenario.device_set(l["rx_set"])
        for j in range(len(ts)):
            old.append(scenario.paths(l["tx_set"], l["rx_set"], l["fc"], j))
            new.append(rt.trace(ts.positions[j], rs.positions, l["fc"], tx_velocity=ts.velocities[j],
                                rx_velocity=rs.velocities))
    return dict(compare_paths(old, new, delay_tol, angle_tol_deg, polarization), paths=new)

