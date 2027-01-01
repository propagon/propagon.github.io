"""Real ground in the ray tracer: hills, craters and dunes (8.0).

::

    site = pp.fetch_heights("moon", -89.45, -137.3, 8000, spacing=5)      # or propagon.fetch_dem(...) on Earth
    scene = pg.Scene()
    site.add_to(scene, mesh=False)
    scene.add_building(...)                                               # a habitat, a lander, a mast ...
    paths = pg.RayTracer(scene, terrain_waves=True).trace(tx, rx, 2.4e9)

Rays see a height map as thousands of flat triangles: each one reflects, each
crest has several edges, and the sum depends on where the corners happen to
lie. With ``terrain_waves`` the ray tracer solves the wave equation on the slice
of ground below each path instead (:class:`~propagon.fullwave.TerrainWave`), and
keeps rays for buildings, vehicles, trees and people. Every receiver then gets

* the straight path if it sees the antenna. As long as the wave off the ground
  takes less than one wavelength longer, both are one path (kind ``"LOS"``) with
  their common field, since nothing can tell them apart;
* otherwise a second path (kind ``"terrain"``) with everything that the ground
  adds. It points to the place where the shortest way touches the ground;
* behind a hill only the path of kind ``"terrain"``. Its delay and directions are
  those of a string stretched over the crests.

A transmitter far above or beyond the map, such as a relay satellite, works too: then every
receiver gets its own slice of ground, from the receiver to the hills on its horizon.
"""
from __future__ import annotations

from collections import OrderedDict
from threading import Lock

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from .overland import TerrainWave, _fast, side_by_side

__all__ = ["over_terrain", "terrain_slice", "Hills"]

KIND_TERRAIN = 11
_lock = Lock()


class Hills:
    """What a ray tracer keeps between traces: the things that are not ground, and the slices solved last."""

    def __init__(self, triangles, most: int = 400_000):
        from ..rtcore import BVH
        self.others = BVH(triangles) if len(triangles) else None
        self.waves, self.most = OrderedDict(), most

    def blocked(self, a, b):
        """Whether buildings and objects stand between ``a`` and ``b``."""
        if self.others is None or not len(a):
            return np.zeros(len(a), bool)
        return self.others.any_hit(a, b, 1e-3)

    def wave(self, key, reach, solve):
        """The slice ``key``, solved up to ``reach`` m or further."""
        with _lock:
            w = self.waves.pop(key, None)
        if w is None or w.end < reach:
            w = solve()
        with _lock:
            self.waves[key] = w
            while len(self.waves) > 1 and sum(q.panels for q in self.waves.values()) > self.most:
                self.waves.popitem(last=False)
        return w


def terrain_slice(terrain, start, azimuth: float, length: float, before: float = 0.0, step: float | None = None):
    """Distances and heights of the ground along a line of a :class:`~propagon.terrain.Terrain`,
    from ``before`` m behind ``start (x, y)`` to ``length`` m ahead. ``azimuth``: angle in
    radians from the x axis (east) towards the y axis."""
    step = step or min(terrain.resolution)
    s = np.arange(-int(np.ceil(before / step)), int(np.ceil(length / step)) + 2) * step
    return s, terrain.height(start[0] + s * np.cos(azimuth), start[1] + s * np.sin(azimuth), smooth=True)


@_fast
def _strings(X, Z, xs, zs, xr, zr):
    """A string stretched from the antenna over the ground ``X, Z`` to each place (sorted by
    distance): first and last point of the ground that it touches (-1: none) and its length."""
    M = len(xr)
    first, last, length = np.full(M, -1), np.full(M, -1), np.empty(M)
    hull, run, top, i = np.full(len(X) + 1, -1), np.zeros(len(X) + 1), 0, 0           # hull[0] is the antenna
    for m in range(M + 1):
        while i < len(X) and (m == M or X[i] < xr[m]):
            if m == M:
                break
            while top > 0:
                b = hull[top]
                xa, za = (xs, zs) if top == 1 else (X[hull[top - 1]], Z[hull[top - 1]])
                if (Z[b] - za) * (X[i] - xa) > (Z[i] - za) * (X[b] - xa):
                    break
                top -= 1
            xa, za = (xs, zs) if top == 0 else (X[hull[top]], Z[hull[top]])
            top += 1
            hull[top], run[top] = i, run[top - 1] + np.hypot(X[i] - xa, Z[i] - za)
            i += 1
        if m == M:
            break
        t = top
        while t > 0:
            b = hull[t]
            xa, za = (xs, zs) if t == 1 else (X[hull[t - 1]], Z[hull[t - 1]])
            if (Z[b] - za) * (xr[m] - xa) > (zr[m] - za) * (X[b] - xa):
                break
            t -= 1
        xa, za = (xs, zs) if t == 0 else (X[hull[t]], Z[hull[t]])
        length[m] = run[t] + np.hypot(xr[m] - xa, zr[m] - za)
        if t > 0:
            first[m], last[m] = hull[1], hull[t]
    return first, last, length


def _shortest(X, Z, xs, zs, xr, zr):
    """Place on the ground (its fraction along ``X``) that makes the way antenna - ground - receiver shortest."""
    down, at = np.hypot(X - xs, Z - zs), np.empty(len(xr))
    for m in range(len(xr)):
        n = max(int(np.searchsorted(X, xr[m])), 2)
        way = down[:n] + np.hypot(X[:n] - xr[m], Z[:n] - zr[m])
        i = int(np.argmin(way))
        at[m] = i
        if 0 < i < n - 1:                                                      # the lowest point of a parabola through three
            (a, b, c), h, g = way[i - 1:i + 2], X[i] - X[i - 1], X[i + 1] - X[i]
            u, v = (b - a) / h, (c - b) / g
            if v > u:
                t = -(u * g + v * h) / (2 * (v - u))
                at[m] = i + (t / g if t > 0 else t / h)
    return at


def _groups(distance, azimuth, side):
    """Share slices: receivers at most ``side`` m beside a common line."""
    order = np.argsort(azimuth, kind="stable")
    out, i = [], 0
    while i < len(order):
        j, far = i + 1, distance[order[i]]
        while j < len(order):
            far_ = max(far, distance[order[j]])
            if (azimuth[order[j]] - azimuth[order[i]]) * far_ > 2 * side + 1e-9:
                break
            j, far = j + 1, far_
        out.append((0.5 * (azimuth[order[i]] + azimuth[order[j - 1]]), order[i:j]))
        i = j
    return out


def _ground_of(scene, terrain):
    """The material of the terrain as :class:`TerrainWave` takes it."""
    m = next((q for q in scene.materials if q.name == terrain.material), None)
    if m is None:
        from ..materials import get_material
        m = get_material(terrain.material)
    return m.surface.ground if getattr(getattr(m, "surface", None), "always", False) else m


def over_terrain(rt, tx, rx, fc, recs, side: float | None = None, detail: float = 0.15, average: float = 0.0, afar: bool | None = None):
    """The path records of a :class:`~propagon.raytrace.RayTracer` with the waves over its terrain.

    The options are those of ``RayTracer(terrain_waves={...})``. ``side``: receivers
    at most this far (m) beside a common line share one slice of ground (default: a
    tenth of the spacing of the height map; maps use half a cell). ``detail``: as in
    :class:`TerrainWave`. ``average``: length in m along the way over which the power
    at a receiver is averaged, for maps without the small ripples. ``afar``: solve from each receiver
    towards the transmitter (default: when that is outside the map or higher than half its size)."""
    from ..raytrace import INTER_DIFFRACTION, INTER_REFLECTION, KIND_LOS, KIND_PENETRATION, _select
    ter, hills = rt.scene.terrain, rt._hills
    k, band = 2 * np.pi * fc / SPEED_OF_LIGHT, getattr(rt, "_band", None)
    whole = 2 * SPEED_OF_LIGHT / (band[0] + band[1]) if band is not None else SPEED_OF_LIGHT / fc
    side = side if side is not None else max(rt._side or 0.0, 0.1 * min(ter.resolution))
    # rays that only meet ground give way
    kept = []
    for r in recs:
        if r is None or not len(r["rx"]):
            continue
        f, order = np.asarray(r["faces"], int), np.asarray(r["order"])[:, None]
        inter = r.get("inter", np.full(f.shape, INTER_REFLECTION if r["kind"][0] == 1 else INTER_DIFFRACTION))
        soil = (inter == INTER_REFLECTION) & (f >= 0)                           # at an edge ``f`` is the number of the edge, not of a face
        soil[soil] = rt._ground_face[f[soil]]
        only = (soil | (np.arange(f.shape[1]) >= order)).all(1)
        r = _select(r, ~(only & (r["order"] > 0)) & (r["kind"] != KIND_LOS))
        if r is not None:
            kept.append(r)
    level = ter.height(rx[:, 0], rx[:, 1])
    up, mast = rx[:, 2] - level, tx[2] - float(ter.height(tx[0], tx[1]))
    inside = ter.x[0] <= tx[0] <= ter.x[-1] and ter.y[0] <= tx[1] <= ter.y[-1]
    if mast <= 0 and inside:
        raise ValueError("the transmitter is below the ground")
    d = rx[:, :2] - tx[:2]
    far, az = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    use = np.nonzero(up > 0)[0]
    ground = _ground_of(rt.scene, ter)
    rough = rt.roughness.get(ter.material, 0.0) if isinstance(rt.roughness, dict) else rt.roughness
    lam, step = SPEED_OF_LIGHT / fc, min(ter.resolution)
    if afar is None:
        size = np.hypot(np.ptp(ter.x), np.ptp(ter.y))
        afar = not inside or mast > 0.5 * size
    if not inside:                                                             # a satellite that has set
        up = np.where(_set(ter, tx, rx), 0.0, up)
        use = np.nonzero(up > 0)[0]
        kept = [r for r in (_select(r, up[r["rx"]] > 0) for r in kept) if r is not None]
    before, beyond = max(4 * lam + mast, 2 * step), 8 * lam + 2 * step + average
    out = {name: np.zeros((len(rx),) + shape, kind) for name, shape, kind in
           (("field", (2,), complex), ("seen", (), bool), ("way", (), float), ("direct", (), float), ("out", (3,), float), ("back", (3,), float),
            ("out0", (3,), float), ("back0", (3,), float), ("points", (2, 3), float))}

    def slice_(job):
        angle, who = job[0], use[job[1]]
        x = np.maximum(far[who], 0.5 * lam)
        reach = float(x.max())

        def solve():
            s, z = terrain_slice(ter, tx, angle, reach + beyond, before)
            return TerrainWave(s, z, fc, mast, ground=ground, radius=ter.radius, detail=detail, length=reach + beyond, roughness=rough)
        w = hills.wave((round(fc), *np.round(tx, 6), round(angle, 9), detail, rough), reach + 4 * lam + 0.5 * average, solve)      # some ground behind the last one
        _measure(w, x, up[who], step, average, who, out, az[who], tx, rx)
    if afar:
        side_by_side(lambda i: _towards(ter, ground, fc, tx, rx[i], up[i], i, out, detail, rough), use)
    else:
        side_by_side(slice_, _groups(far[use], az[use], side))
    if not ter.radius:                                                         # the straight way is known exactly
        away = np.linalg.norm(rx - tx, axis=1)
        out["way"] += away - out["direct"]
        out["direct"], out["out0"] = away, (rx - tx) / np.maximum(away, 1e-9)[:, None]
        out["back0"] = -out["out0"]
    # what stands between
    seen, u = out["seen"], np.zeros(len(rx), bool)
    u[use] = True
    lift = np.array([0, 0, 0.05])
    free0 = ~hills.blocked(np.repeat(tx[None], len(rx), 0), rx)
    one = seen & (out["way"] - out["direct"] < whole) & rt.use_los
    P, Q = out["points"][:, 0] + lift, out["points"][:, 1] + lift
    free1 = ~(hills.blocked(np.repeat(tx[None], len(rx), 0), P) | hills.blocked(Q, rx))
    amp = lam / (4 * np.pi * np.maximum(out["direct"], 1e-3))
    turn = np.exp(1j * k * (out["way"] - out["direct"]))                       # the record's delay is that of the way over the ground

    def record(sel, field, delay, dod, doa, kind, points):
        a = np.zeros((len(sel), 2, 2), complex)
        a[:, 0, 0], a[:, 1, 1] = field[:, 0], -field[:, 1]
        return dict(rx=sel, a=a * amp[sel, None, None], delay=delay[sel] / SPEED_OF_LIGHT, dod=dod[sel], doa=doa[sel], kind=np.full(len(sel), kind),
                    order=np.full(len(sel), points.shape[1]), points=points, faces=np.full(points.shape[:2], -1),
                    inter=np.full(points.shape[:2], INTER_DIFFRACTION if points.shape[1] == 2 else INTER_REFLECTION))
    none = np.zeros((len(rx), 0, 3))
    i = np.nonzero(u & seen & free0 & rt.use_los)[0]
    if len(i):
        kept.append(record(i, np.where(one[i, None], out["field"][i], 1.0), out["direct"], out["out0"], out["back0"], KIND_LOS, none[i]))
    i = np.nonzero(u & seen & ~one & free1)[0]
    if len(i):
        kept.append(record(i, (out["field"][i] - 1) * turn[i, None], out["way"], out["out"], out["back"], KIND_TERRAIN, out["points"][i, :1]))
    i = np.nonzero(u & ~seen & free1)[0]
    if len(i):
        kept.append(record(i, out["field"][i] * turn[i, None], out["way"], out["out"], out["back"], KIND_TERRAIN, out["points"][i]))
    kept = [_select(r, seen[r["rx"]] | (r["kind"] != KIND_PENETRATION)) for r in kept]        # nothing passes through a hill
    return [r for r in kept if r is not None]


def _measure(w, x, h, step, average, who, out, az, tx, rx):
    """Field, ways and directions at the receivers ``who`` of one slice."""
    field = np.stack(w._radiate(x, h + w.surface(x)))
    if average > 0:                                                            # the power around the place, with the phase at the place
        t = (np.arange(8) + 0.5) / 8 - 0.5
        xx = np.maximum(x[:, None] + average * t, 0.5 * w.wavelength)
        power = np.mean(np.abs(np.stack(w._radiate(xx.ravel(), (h[:, None] + w.surface(xx)).ravel())).reshape(2, len(x), -1)) ** 2, -1)
        field = np.sqrt(power) * np.exp(1j * np.angle(field))
    xr, zr = w._plane(x, h + w.surface(x))
    seen, way, direct, at, px, pz, along, ground = _ways(w, xr, zr, x.max(), step)
    tilt = x / w.radius if w.radius else np.zeros(len(x))                      # level at the receiver against level at the antenna
    flat = np.stack([np.cos(az), np.sin(az)], 1)

    out["field"][who], out["seen"][who], out["way"][who], out["direct"][who] = field.T, seen, way, direct
    (xs, zs), no = w.source, np.zeros(len(x))
    out["out0"][who], out["back0"][who] = _unit(flat, xr - xs, zr - zs, no), _unit(flat, xs - xr, zs - zr, tilt)
    out["out"][who], out["back"][who] = _unit(flat, px[:, 0] - xs, pz[:, 0] - zs, no), _unit(flat, px[:, 1] - xr, pz[:, 1] - zr, tilt)
    base = tx[2] - w.height - float(w.surface(0.0))                            # slice heights to those of the scene
    for j in range(2):
        out["points"][who, j] = np.c_[tx[:2] + flat * along[:, j:j + 1], base + ground[:, j]]


def _ways(w, xr, zr, reach, step):
    """Whether the places see the antenna, the length of the way over the ground and of the direct one, and where the way touches the
    ground first and last (or once, if it is seen): index, plane coordinates, distance and height."""
    q = np.r_[np.arange(1, int(np.ceil(reach / step)) * 2 + 1) * step / 2, w.height * np.geomspace(0.05, 20, 60)]
    q = np.unique(q[q <= max(reach, step / 2)])
    X, Z = w._plane(q, w.surface(q))
    xs, zs = w.source
    order = np.argsort(xr, kind="stable")
    first, last, way = (np.empty(len(xr), t) for t in (int, int, float))
    first[order], last[order], way[order] = _strings(X, Z, xs, zs, xr[order], zr[order])
    seen = first < 0
    at = np.stack([first, last], 1).astype(float)
    if seen.any():
        at[seen] = _shortest(X, Z, xs, zs, xr[seen], zr[seen])[:, None]
    n = np.arange(len(X))
    px, pz, along, ground = (np.interp(at, n, v) for v in (X, Z, q, w.surface(q)))
    way = np.where(seen, np.hypot(px[:, 0] - xs, pz[:, 0] - zs) + np.hypot(xr - px[:, 0], zr - pz[:, 0]), way)
    return seen, way, np.hypot(xr - xs, zr - zs), at, px, pz, along, ground


def _unit(flat, dx, dz, tilt):
    """Unit vectors for steps in the slice, in the frame of a place whose level is tilted by ``tilt`` (radians)."""
    ahead, up = dx * np.cos(tilt) - dz * np.sin(tilt), dx * np.sin(tilt) + dz * np.cos(tilt)
    r = np.maximum(np.hypot(ahead, up), 1e-12)
    return np.c_[flat * (ahead / r)[:, None], up / r]


def _edge(ter, p, u):
    """Distance from ``p`` along the level direction ``u`` to the edge of the map."""
    with np.errstate(divide="ignore", invalid="ignore"):
        room = [np.where(np.abs(u[..., a]) > 1e-12, ((g[-1] if side else g[0]) - p[..., a]) / u[..., a], np.inf)
                for a, g in enumerate((ter.x, ter.y)) for side in (0, 1)]
    return np.min(np.where(np.array(room) >= 0, room, np.inf), 0)


def _set(ter, tx, rx):
    """Which receivers have the world itself, beyond the edge of the map, between them and ``tx``. The ground goes
    on there at the height of the edge: level, or round if the terrain knows the radius of its world."""
    d = tx[:2] - rx[:, :2]
    dist = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    u = d / dist[:, None]
    e = np.minimum(_edge(ter, rx[:, :2], u), dist)
    q = rx[:, :2] + u * e[:, None]
    z = ter.height(q[:, 0], q[:, 1])
    if ter.radius or not ter.curve:
        reach = ter.radius * np.arccos(np.clip(ter.radius / (ter.radius + np.maximum(tx[2] - z, 0)), -1, 1)) if ter.radius else np.inf
        return (tx[2] <= z) | (dist - e > reach)
    centre = np.array([0.0, 0.0, -ter.curve])
    way = tx - rx
    n = way / np.linalg.norm(way, axis=1)[:, None]
    near = np.einsum("ij,ij->i", centre - rx, n)                               # the point of the straight way next to the centre
    miss = np.linalg.norm(rx + n * near[:, None] - centre, axis=1)
    return (near > e) & (miss < np.linalg.norm(np.c_[q, z] - centre, axis=1)) & (near < np.linalg.norm(way, axis=1)) | (np.linalg.norm(tx - centre) < ter.curve + ter.z.min())


def _towards(ter, ground, fc, tx, rx, height, i, out, detail, rough):
    """The same as :func:`_measure` for one receiver and a transmitter far above or beyond the map: the slice starts at the receiver
    and ends behind the hills on its horizon. The way back is the same as the way there."""
    d = tx[:2] - rx[:2]
    dist = max(float(np.hypot(*d)), 0.5 * SPEED_OF_LIGHT / fc)
    az = float(np.arctan2(d[1], d[0]))
    u, step, lam = np.array([np.cos(az), np.sin(az)]), min(ter.resolution), SPEED_OF_LIGHT / fc
    edge = max(min(float(_edge(ter, rx, u)), dist), 4 * step)
    s, z = terrain_slice(ter, rx[:2], az, edge)
    drop = s * s / (2 * ter.radius) if ter.radius else 0.0
    z = z - drop - z[0] - height                                               # against the antenna
    slope = (tx[2] - rx[2]) / dist - (dist / (2 * ter.radius) if ter.radius else 0.0)
    rise = np.where(s > 0, z / np.maximum(s, 1e-9), -np.inf)
    c = int(np.argmax(rise))
    (sc, zc) = (s[c], z[c]) if rise[c] > slope else (0.0, 0.0)                  # the hill on the horizon, if it hides the transmitter
    t = np.maximum(s - sc, 0.0)
    last = float(s[(s <= sc) | (z > zc + slope * t - 1.5 * np.sqrt(lam * t))].max())      # ground that is close to the wave
    way = np.hypot(s, z) + np.hypot(dist - s, slope * dist - z)
    last = max(last, float(s[1:][np.diff(way) <= 0].max(initial=0.0)))          # and slopes that send it to the receiver
    reach = min(max(1.25 * last + 50, 5 * height / max(slope, 0.02), 40 * lam, 200.0), edge)
    s, z = terrain_slice(ter, rx[:2], az, reach, max(4 * lam + height, 2 * step))
    if sc > edge - max(0.05 * edge, 10 * step):                                # the map ends on the way up: level ground beyond it, or the loss would
        more = np.arange(step, max(0.3 * edge, 20 * step), step)               # follow from the open end of the hill
        s, z, reach = np.r_[s, s[-1] + more], np.r_[z, np.full(len(more), z[-1])], reach + more[-1]
    w = TerrainWave(s, z, fc, height, ground=ground, radius=ter.radius, detail=detail, length=reach, roughness=rough)
    base = rx[2] - height - float(w.surface(0.0))
    xt, zt = (np.atleast_1d(np.asarray(v, float)) for v in w._plane(dist, tx[2] - base))
    seen, way, direct, _, px, pz, along, floor = _ways(w, xt, zt, reach, step)
    tilt, no, flat, (xs, zs) = np.array([dist / w.radius if w.radius else 0.0]), np.zeros(1), u[None], w.source
    out["field"][i], out["seen"][i], out["way"][i], out["direct"][i] = w.beyond(xt, zt)[:, 0], seen[0], way[0], direct[0]
    out["out0"][i], out["back0"][i] = _unit(flat, xs - xt, zs - zt, tilt)[0], _unit(flat, xt - xs, zt - zs, no)[0]
    out["out"][i], out["back"][i] = _unit(flat, px[:, 1] - xt, pz[:, 1] - zt, tilt)[0], _unit(flat, px[:, 0] - xs, pz[:, 0] - zs, no)[0]
    for j, q in enumerate((1, 0)):
        out["points"][i, j] = np.r_[rx[:2] + u * along[0, q], base + floor[0, q]]
