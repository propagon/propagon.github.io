"""Signals that touch several surfaces and scatter on at least one of them.

``RayTracer(scattering=True, scattering_depth=3)`` adds paths with two and three contacts, in any order of mirror
reflection and diffuse scattering. They reach places that a single scattering does not: streets that no wall in sight of the
transmitter lights. There are far too many to list, so they are drawn at random, each with the weight that keeps
the expected power right:

1. Rays from the transmitter reflect or scatter wherever they hit. This is done once per transmitter.
2. Rays from each receiver go back over mirrors only. Each point they reach on a scattering surface sees either the transmitter
   itself or the rays of step 1 that came down close by (within ``tile_size``). Just as many straight lines go from the receiver to
   contacts of step 1, more of them to bright and close walls. They find what the rays seldom hit: a bright wall far down the street.
3. Of all these pairs ``scattering_paths`` are drawn for each receiver, the more often the more power a quick estimate gives them.

A drawn path is traced exactly afterwards: mirror points by the image method, Fresnel coefficients, the scattering pattern and
both polarizations at the carrier in use. The draw does not depend on the carrier nor on the other receivers.
What is left out: edges, and walls that waves pass through.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .geometry import SPEED_OF_LIGHT, angles_of, phi_hat, theta_hat, wavelength

NOMINAL_HZ = 3e9          # carrier of the quick estimate: every carrier draws the same paths
BLOCK = 32.0              # contacts of the transmitter's rays are chosen by blocks of this size (m)
SCATTER_SHARE = 0.3       # share of the rays from the transmitter that scatter at a contact, more on very rough walls; the others reflect
MIRROR, SCATTER = 1, 3    # as INTER_REFLECTION and INTER_SCATTERING


def _random(n: int, *parts) -> np.ndarray:
    """``n`` numbers in [0, 1) that depend on nothing but ``parts``."""
    h = hashlib.blake2b(b"".join(p if isinstance(p, bytes) else np.asarray(p).tobytes() for p in parts), digest_size=8 * n).digest()
    return (np.frombuffer(h, "<u8") >> np.uint64(11)) / 2.0 ** 53


def _turns(u):
    """Rotation matrices ``(N, 3, 3)`` from three numbers in [0, 1) each, evenly over all rotations."""
    a, b, c = np.sqrt(1 - u[:, 0]), np.sqrt(u[:, 0]), 2 * np.pi * u[:, 1:]
    x, y, z, w = a * np.sin(c[:, 0]), a * np.cos(c[:, 0]), b * np.sin(c[:, 1]), b * np.cos(c[:, 1])
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                     2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


class _Surfaces:
    """What the drawing needs to know of the triangles of a scene."""

    def __init__(self, rt):
        F = rt.faces
        self.tris = np.asarray(rt.tris, float).reshape(-1, 3, 3)
        self.face = np.asarray(F.tri_face, int) if len(self.tris) else np.zeros(0, int)
        self.e1, self.e2 = self.tris[:, 1] - self.tris[:, 0], self.tris[:, 2] - self.tris[:, 0]
        n = np.cross(self.e1, self.e2)
        self.area2 = np.linalg.norm(n, axis=1)
        self.n = n / np.maximum(self.area2, 1e-300)[:, None]
        self.mat = np.asarray(F.material, int)[self.face] if len(self.tris) else np.zeros(0, int)
        self.nu, self.nw = (np.maximum(1, np.ceil(np.linalg.norm(e, axis=1) / rt.tile_size)).astype(np.int64) for e in (self.e1, self.e2))
        self.first = np.r_[0, np.cumsum(self.nu * self.nw)]
        self.box = rt.scattering_box
        # reflected share of the power at the nominal carrier, by material (last: the ground plane) and cosine
        self.cos, M = np.linspace(0, 1, 65), len(rt.scene.materials)
        absorbs = rt._absorbing_materials()
        self.scat = np.array([0.0 if absorbs[m] else float(rt._scat(np.array([m if m < M else -1]))[0]) for m in range(M + 1)])
        self.R = np.zeros((M + 1, len(self.cos)))
        used = set(np.unique(self.mat).tolist()) | ({-1} if rt.use_ground else set())
        for m in used:
            if not absorbs[m]:
                te, tm = rt._reflection_coefficients(np.full(len(self.cos), m), np.maximum(self.cos, 1e-3), NOMINAL_HZ)
                self.R[m] = (np.abs(te) ** 2 + np.abs(tm) ** 2) / 2

    def scatters(self, tri, p):
        """Material and scattering coefficient at contacts."""
        mat = np.where(tri >= 0, self.mat[np.maximum(tri, 0)] if len(self.mat) else -1, -1)
        s = np.where(tri >= 0, self.scat[mat], 0.0)                      # the ground plane has no tiles and does not scatter
        if self.box is not None:
            s = np.where(np.all((p[:, :2] >= self.box[:2]) & (p[:, :2] <= self.box[2:]), 1), s, 0.0)
        return mat, s

    def reflected(self, mat, cos):
        x = np.clip(cos, 0, 1) * (len(self.cos) - 1)
        i = np.minimum(x.astype(int), len(self.cos) - 2)
        return self.R[mat, i] * (1 - x + i) + self.R[mat, i + 1] * (x - i)

    def cells(self, tri, side, p):
        """Number of the cell (a square of ``tile_size`` on one side of a triangle) around the points ``p``, and its area."""
        v, a, b = p - self.tris[tri, 0], self.e1[tri], self.e2[tri]
        aa, bb, ab, va, vb = _dot(a, a), _dot(b, b), _dot(a, b), _dot(v, a), _dot(v, b)
        det = np.maximum(aa * bb - ab * ab, 1e-300)
        nu, nw = self.nu[tri], self.nw[tri]
        i, j = (np.clip(q / det * n, 0, n - 1).astype(np.int64) for q, n in ((bb * va - ab * vb, nu), (aa * vb - ab * va, nw)))
        du, dw = 1.0 / nu, 1.0 / nw
        c = 1 - i * du - j * dw                                          # the part of the cell below the long side of the triangle
        sq = lambda x: np.maximum(x, 0) ** 2                             # noqa: E731
        part = (sq(c) - sq(c - du) - sq(c - dw) + sq(c - du - dw)) / 2
        return ((self.first[tri] + i * nw + j) * 2 + side), np.maximum(part, 1e-3 * du * dw) * self.area2[tri]


def _surfaces(rt) -> _Surfaces:
    if rt._bounce_cache is None:
        rt._bounce_cache = (_Surfaces(rt), {})
    return rt._bounce_cache[0]


def _cast(rt, S, o, d):
    """The next contact of rays: ``(hit rows, points, triangle, face, side, normal towards the ray, cosine)``; the ground plane is triangle -1."""
    from .raytrace import GROUND
    t, tri = rt._ask_cast(o, d, None)
    tri = np.where(np.isfinite(t), np.asarray(tri, int), -1)
    ground = np.zeros(len(o), bool)
    if rt.use_ground:
        with np.errstate(divide="ignore", invalid="ignore"):
            tg = (rt.scene.ground_z - o[:, 2]) / d[:, 2]
        ground = (tg > 1e-6) & (tg < np.where(tri >= 0, t, np.inf))
        t, tri = np.where(ground, tg, t), np.where(ground, -1, tri)
    hit = np.flatnonzero((tri >= 0) | ground)
    o, d, t, tri, ground = o[hit], d[hit], t[hit], tri[hit], ground[hit]
    n = np.tile([0.0, 0.0, 1.0], (len(hit), 1))
    n[~ground] = S.n[tri[~ground]]
    into = _dot(d, n)
    side = (into > 0).astype(np.int64)
    face = np.full(len(hit), GROUND)
    face[~ground] = S.face[tri[~ground]]
    return hit, o + t[:, None] * d, tri, face, side, n * np.where(into > 0, -1.0, 1.0)[:, None], np.abs(into)


def _around(n, u):
    """Directions with a cosine law around the normals ``n`` from two numbers in [0, 1) each."""
    a = _unit(np.cross(n, np.where(np.abs(n[:, :1]) > 0.7, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])))
    r, f = np.sqrt(u[:, 0]), 2 * np.pi * u[:, 1]
    return _unit((r * np.cos(f))[:, None] * a + (r * np.sin(f))[:, None] * np.cross(n, a) + np.sqrt(np.maximum(1 - u[:, 0], 1e-12))[:, None] * n)


def _light(rt, tx):
    """The rays from the transmitter: a list with the contacts of each depth, and all contacts of depth 2 and more sorted by cell.
    Kept for the last transmitters."""
    from .raytrace import FAR, _fibonacci_sphere
    S = _surfaces(rt)
    kept, key = rt._bounce_cache[1], tx.tobytes()
    if key in kept:
        return kept[key]
    n, depth = rt.scattering_rays[0], rt.scattering_depth
    seed = _random(4, tx, np.int64(rt.seed or 0), np.int64(n), b"light")
    rng = np.random.default_rng((seed * 2 ** 32).astype(np.uint64).tolist())
    d, power = _fibonacci_sphere(n) @ _turns(seed[None, :3])[0].T, 1.0 / n
    if len(S.tris):
        lo, hi = S.tris.reshape(-1, 3).min(0), S.tris.reshape(-1, 3).max(0)
        mid, R = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2
        far = np.linalg.norm(mid - tx)
        if far > FAR * R:                                                # a satellite or an aircraft: only rays that meet the scene
            axis = (mid - tx) / far
            a = _unit(np.cross(axis, [0.0, 1.0, 0.0] if abs(axis[0]) > 0.7 else [1.0, 0.0, 0.0]))
            r, f = R * np.sqrt((np.arange(n) + 0.5) / n), 2 * np.pi * (np.arange(n) * 0.6180339887498949 + seed[3])
            d = _unit(mid + (r * np.cos(f))[:, None] * a + (r * np.sin(f))[:, None] * np.cross(axis, a) - tx)
            power = R ** 2 / (4 * far ** 2) / n                          # of the power sent in all directions
    o, parent = np.repeat(tx[None], n, 0), np.full(n, -1)
    geo, est = np.full(n, power), np.full(n, power)                      # without and with the estimated losses
    out = []
    for k in range(depth):
        hit, p, tri, face, side, nn, cos = _cast(rt, S, o, d)
        d, parent, geo, est = d[hit], parent[hit], geo[hit], est[hit]
        mat, scat = S.scatters(tri, p)
        rows = dict(p=p, tri=tri, face=face, side=side, parent=parent, geo=geo, est=est, gives=scat > 0, event=np.zeros(len(p), int))
        out.append(rows)
        if k == depth - 1:
            break
        refl = S.reflected(mat, cos)
        share = np.where(scat > 0, np.maximum(SCATTER_SHARE, scat ** 2), 0.0)
        u = rng.random((len(p), 3))
        dif = u[:, 0] < share
        rows["event"][:] = np.where(dif, SCATTER, MIRROR)
        part = np.maximum(np.where(dif, share, 1 - share), 1e-9)
        geo = geo / part
        est = est * refl * np.where(dif, scat ** 2, 1 - scat ** 2) / part
        new = d + 2 * cos[:, None] * nn
        new[dif] = _around(nn[dif], u[dif, 1:])
        go = np.flatnonzero(est > 0)
        o, d, parent, geo, est = (p + 1e-3 * nn)[go], new[go], go, geo[go], est[go]
    # contacts that a scattering surface sends on, by cell and depth
    at = [np.flatnonzero(r["gives"]) for r in out[1:]]
    level = np.concatenate([np.full(len(i), k + 1) for k, i in enumerate(at)] or [np.zeros(0, int)])
    row = np.concatenate(at or [np.zeros(0, int)])
    get = lambda name: np.concatenate([r[name][i] for r, i in zip(out[1:], at)]) if at else np.zeros(0)      # noqa: E731
    if len(row):
        cell, area = S.cells(get("tri").astype(int), get("side").astype(int), get("p"))
        order = np.argsort(cell * 16 + level, kind="stable")
        level, row, cell, area = level[order], row[order], cell[order], area[order]
        bright = dict(key=cell * 16 + level, level=level, row=row, geo=get("geo")[order] / area, est=get("est")[order] / area,
                      p=get("p")[order], tri=get("tri")[order].astype(int), side=get("side")[order].astype(int), area=area)
    else:
        bright = dict(key=np.zeros(0, np.int64), level=level, row=row, geo=np.zeros(0), est=np.zeros(0))
    bright["sum"] = np.r_[0.0, np.cumsum(bright["est"])]
    bright["cells"] = _blocks(S, bright) if len(row) else None
    while len(kept) >= 2:
        kept.pop(next(iter(kept)))
    kept[key] = (out, bright)
    return kept[key]


def _blocks(S, bright) -> dict:
    """The lit cells: number, first contact and the one after the last, middle of the light, normal, area and power sent on (all sorted
    by block). A block is a cube of ``BLOCK`` metres with the walls that face about the same way."""
    cell, a = np.unique(bright["key"] // 16, return_index=True)
    b, tri, side = np.r_[a[1:], len(bright["key"])], bright["tri"][a], bright["side"][a]
    light, area, n = bright["sum"][b] - bright["sum"][a], bright["area"][a], S.n[tri] * np.where(side == 1, -1.0, 1.0)[:, None]
    p = np.add.reduceat(bright["p"], a, axis=0) / (b - a)[:, None]
    power = light * area * S.scatters(tri, bright["p"][a])[1] ** 2 * S.reflected(S.mat[tri], np.full(len(a), 0.5))
    way = np.argmax(np.abs(n), 1)
    way = way * 2 + (n[np.arange(len(n)), way] > 0)
    _, block = np.unique(np.c_[np.floor(p / BLOCK).astype(np.int64), way], axis=0, return_inverse=True)
    o = np.argsort(block.ravel(), kind="stable")
    block = block.ravel()[o]
    first = np.flatnonzero(np.r_[True, np.diff(block) != 0])
    share = power[o] / np.maximum(np.repeat(np.add.reduceat(power[o], first), np.diff(np.r_[first, len(o)])), 1e-300)
    mean = lambda v: np.add.reduceat(v[o] * share[:, None], first)             # noqa: E731
    where = np.empty(len(o), int)
    where[o] = np.arange(len(o))
    return dict(number=cell, where=where, a=a[o], b=b[o], p=p[o], n=n[o], area=area[o], power=power[o], block=block, sum=np.r_[0.0, np.cumsum(power[o])],
                mid=mean(p), facing=mean(n), total=np.add.reduceat(power[o], first))


def _connect(rt, S, bright, rx, u, n):
    """``n`` straight lines from each receiver to contacts of the transmitter's rays. Returns rows as those of the receivers' own rays,
    and a function that says which part of the light of a cell is left to these."""
    C, M = bright["cells"], len(rx)
    v = rx[:, None] - C["mid"]
    d2 = _dot(v, v)
    # blocks: more often if bright, close and turned towards the receiver
    w = C["total"] * np.clip((_dot(v, C["facing"]) + BLOCK / 2) / np.sqrt(d2 + 1e-9), 0.05, 1) / (d2 + BLOCK ** 2 / 4)
    w /= w.sum(1, keepdims=True)

    def rays(i, c):
        """Of all the rays and lines from receiver ``i`` to cell ``c`` the expected part that are rays."""
        d = rx[i] - C["p"][c]
        r2 = _dot(d, d)
        ray = np.maximum(_dot(d, C["n"][c]), 0) / np.sqrt(r2 + 1e-9) * C["area"][c] / (4 * np.pi * (r2 + C["area"][c]))
        line = w[i, C["block"][c]] * C["power"][c] / C["total"][C["block"][c]]
        return ray / np.maximum(ray + line, 1e-300)
    q = (np.arange(M)[:, None] + (u[:, None] + np.arange(n)) / n).ravel()
    W = np.r_[0.0, np.cumsum(w.ravel())]
    k = np.clip(np.searchsorted(W, q, side="right") - 1, 0, w.size - 1)
    i, block = np.divmod(k, w.shape[1])
    first = np.searchsorted(C["block"], block)
    z = C["sum"][first] + np.clip((q - W[k]) / np.maximum(w.ravel()[k], 1e-300), 0, 1) * C["total"][block]
    c = np.clip(np.searchsorted(C["sum"], z, side="right") - 1, first, np.searchsorted(C["block"], block, side="right") - 1)
    a, b = C["a"][c], C["b"][c]
    z = bright["sum"][a] + np.clip((z - C["sum"][c]) / np.maximum(C["power"][c], 1e-300), 0, 1) * (bright["sum"][b] - bright["sum"][a])
    j = np.clip(np.searchsorted(bright["sum"], z, side="right") - 1, a, b - 1)
    d = rx[i] - bright["p"][j]
    r2 = np.maximum(_dot(d, d), 1e-6)
    cos = _dot(d, C["n"][c]) / np.sqrt(r2)
    see = np.flatnonzero((cos > 1e-3) & (bright["est"][j] > 0))
    if len(see):
        see = see[~rt._ask_blocked(rx[i[see]], bright["p"][j[see]] + 0.01 * C["n"][c[see]], 1e-3)]
    i, c, j, cos, r2 = i[see], c[see], j[see], cos[see], r2[see]
    chance = n * w[i, C["block"][c]] * C["power"][c] / C["total"][C["block"][c]] * bright["est"][j] / (bright["sum"][C["b"][c]] - bright["sum"][C["a"][c]])
    return i, j, (1 - rays(i, c)) * cos * bright["area"][j] / (4 * np.pi ** 2 * r2 * chance), rays


def _draw(rt, tx, rx):
    """The drawn paths of all receivers: ``(receiver, points, kinds, faces, triangles, contacts, weight)``."""
    from .raytrace import _fibonacci_sphere
    S, (light, bright) = _surfaces(rt), _light(rt, tx)
    D, n_ray, K = rt.scattering_depth, rt.scattering_rays[1], rt.scattering_paths
    sphere, salt = _fibonacci_sphere(n_ray), (tx, np.int64(rt.seed or 0), np.int64(n_ray), np.int64(K))
    u, cells = np.array([_random(5, *salt, r) for r in rx]).reshape(-1, 5), bright["cells"]
    parts, B = [], max(1, 200_000 // n_ray)
    for lo in range(0, len(rx), B):
        m = np.arange(lo, min(lo + B, len(rx)))
        d = np.einsum("nij,rj->nri", _turns(u[m, :3]), sphere).reshape(-1, 3)
        who, o, g = np.repeat(m, n_ray), np.repeat(rx[m], n_ray, 0), np.full(len(m) * n_ray, 1.0 / (np.pi * n_ray))
        parent = np.full(len(who), -1)
        levels = []
        if cells is not None:
            line, j, by_line, rays = _connect(rt, S, bright, rx[m], u[m, 4], n_ray)
        for s in range(D):                                               # s mirrors between here and the receiver
            hit, p, tri, face, side, nn, cos = _cast(rt, S, o, d)
            who, d, g, parent = who[hit], d[hit], g[hit], parent[hit]
            mat, scat = S.scatters(tri, p)
            sends = scat ** 2 * S.reflected(mat, np.full(len(mat), 0.5))          # of the light that falls on the point
            give, base = g * sends, np.full(len(p), 1.0 / (np.pi * n_ray))
            direct, lo_, hi_ = np.zeros(len(p)), np.zeros(len(p), int), np.zeros(len(p), int)
            can = np.flatnonzero(give > 0)
            if s and len(can):
                v = tx - p[can]
                r2 = _dot(v, v)
                c = _dot(v, nn[can]) / np.sqrt(np.maximum(r2, 1e-12))
                see = np.flatnonzero(c > 1e-3)
                see = see[~rt._ask_blocked(np.repeat(tx[None], len(see), 0), p[can[see]] + 0.01 * nn[can[see]], 1e-3)] if len(see) else see
                direct[can[see]] = c[see] / (4 * np.pi * r2[see])
            if len(can) and len(bright["key"]) and D - s >= 2:
                key = S.cells(tri[can], side[can], p[can])[0] * 16
                lo_[can], hi_[can] = np.searchsorted(bright["key"], key), np.searchsorted(bright["key"], key + D - s)      # depth 2 to D - s
                if s == 0:                                               # a share of these is left to the lines
                    w = np.flatnonzero(hi_[can] > lo_[can])
                    part = rays(who[can[w]] - lo, cells["where"][np.searchsorted(cells["number"], key[w] // 16)])
                    give[can[w]] *= part
                    base[can[w]] *= part
            levels.append(dict(p=p, tri=tri, face=face, parent=parent, who=who, give=give, base=base, direct=direct, lo=lo_, hi=hi_))
            if s == 0 and cells is not None:
                q, t = bright["p"][j], bright["tri"][j]
                mat_, scat_ = S.scatters(t, q)
                more = dict(p=q, tri=t, face=np.full(len(j), -1), parent=np.full(len(j), -1), who=line + lo, base=by_line, direct=np.zeros(len(j)), lo=j, hi=j + 1,
                            give=by_line * scat_ ** 2 * S.reflected(mat_, np.full(len(j), 0.5)))
                levels[0] = {k: np.concatenate([v, more[k]]) for k, v in levels[0].items()}
            if s == D - 1:
                break
            g = g * S.reflected(mat, cos) * (1 - scat ** 2)
            go = np.flatnonzero(g > 0)
            o, d, who, g, parent = (p + 1e-3 * nn)[go], (d + 2 * cos[:, None] * nn)[go], who[go], g[go], go
        cat = lambda name: np.concatenate([v[name] for v in levels])     # noqa: E731
        s_of, at = np.concatenate([np.full(len(v["p"]), s) for s, v in enumerate(levels)]), np.concatenate([np.arange(len(v["p"])) for v in levels])
        who, give, base, direct, a, b = map(cat, ("who", "give", "base", "direct", "lo", "hi"))
        lit = bright["sum"][b] - bright["sum"][a]
        W = give * (direct + lit)
        some = np.flatnonzero(W > 0)
        if not len(some):
            continue
        some = some[np.argsort(who[some], kind="stable")]
        who, give, base, direct, a, b, W, s_of, at, lit = (x[some] for x in (who, give, base, direct, a, b, W, s_of, at, lit))
        C = np.r_[0.0, np.cumsum(W)]
        rows, first, count = np.unique(who, return_index=True, return_counts=True)
        begin, tot = C[first], C[first + count] - C[first]
        ends = np.repeat(first + count - 1, K)
        q = (begin[:, None] + (u[rows, 3][:, None] + np.arange(K)) / K * tot[:, None]).ravel()
        v = np.clip(np.searchsorted(C, q, side="right") - 1, np.repeat(first, K), ends)
        rest = np.clip((q - C[v]) / W[v], 0, 1 - 1e-12) * (direct[v] + lit[v])
        beam = np.full(len(v), -1)                                       # -1: the transmitter itself lights the point
        far = np.flatnonzero(rest >= direct[v])
        far = far[lit[v[far]] > 0]
        if len(far):
            z = bright["sum"][a[v[far]]] + (rest[far] - direct[v[far]])
            beam[far] = np.clip(np.searchsorted(bright["sum"], z, side="right") - 1, a[v[far]], b[v[far]] - 1)
        pair, n = np.unique(np.c_[v, beam], axis=0, return_counts=True)
        v, beam = pair[:, 0], pair[:, 1]
        near = beam < 0
        est = np.where(near, direct[v], bright["est"][np.maximum(beam, 0)] if len(bright["est"]) else 0.0)
        geo = np.where(near, direct[v], bright["geo"][np.maximum(beam, 0)] if len(bright["geo"]) else 0.0)
        prob = give[v] * est / np.repeat(tot, count)[v]
        weight = geo * base[v] * n / (K * prob)
        # the points of each path
        P, kinds, faces, tris = np.full((len(v), D, 3), np.nan), np.zeros((len(v), D), int), np.full((len(v), D), -1), np.full((len(v), D), -1)
        before = np.where(near, 0, bright["level"][np.maximum(beam, 0)] if len(bright["level"]) else 0)
        for s in range(D):
            for p_ in range(0, D - s):
                w = np.flatnonzero((s_of[v] == s) & (before == p_))
                if not len(w):
                    continue
                i = at[v[w]]
                P[w, p_], kinds[w, p_], tris[w, p_] = levels[s]["p"][i], SCATTER, levels[s]["tri"][i]
                for k in range(s):                                       # mirrors on the way to the receiver
                    i = levels[s - k]["parent"][i]
                    P[w, p_ + 1 + k], faces[w, p_ + 1 + k], kinds[w, p_ + 1 + k] = levels[s - k - 1]["p"][i], levels[s - k - 1]["face"][i], MIRROR
                if p_:
                    i = bright["row"][beam[w]]
                    for k in range(p_, 0, -1):                           # contacts of the ray from the transmitter
                        i = light[k]["parent"][i]
                        P[w, k - 1], kinds[w, k - 1], tris[w, k - 1] = light[k - 1]["p"][i], light[k - 1]["event"][i], light[k - 1]["tri"][i]
                        faces[w, k - 1] = np.where(kinds[w, k - 1] == MIRROR, light[k - 1]["face"][i], -1)
                    P[w] = _mirror_points(rt, tx, P[w], kinds[w], faces[w], p_)
        parts.append((who[v], P, kinds, faces, tris, before + 1 + s_of[v], weight))
    if not parts:
        none = np.zeros((0, D), int)
        return np.zeros(0, int), np.zeros((0, D, 3)), none, none, none, np.zeros(0, int), np.zeros(0)
    return tuple(np.concatenate(x) for x in zip(*parts))


def _mirror_points(rt, tx, P, kinds, faces, last):
    """The points ``P`` with the mirrors just before the scattering point number ``last`` where the image method puts them.

    The ray from the transmitter came down up to a cell away from this point. Where the exact mirror point misses its wall or is
    hidden, the point of the ray stays."""
    P = P.copy()
    for m in range(1, last + 1):
        w = np.all(kinds[:, last - m:last] == MIRROR, 1)
        if m < last:
            w &= kinds[:, last - m - 1] == SCATTER
        w = np.flatnonzero(w)
        if not len(w):
            continue
        start = np.repeat(tx[None], len(w), 0) if m == last else P[w, last - m - 1]
        images = [start]
        for k in range(last - m, last):
            images.append(rt._image(images[-1], faces[w, k]))
        to, ok, new = P[w, last], np.ones(len(w), bool), []
        for k in range(last - 1, last - m - 1, -1):
            to, on = rt._plane_point(images.pop(), to, faces[w, k])
            ok &= on
            new.insert(0, to)
        way = [start, *new, P[w, last]]
        for a, b in zip(way[:-1], way[1:]):
            i = np.flatnonzero(ok)
            if len(i):
                ok[i] = ~rt._ask_blocked(a[i], b[i], 1e-3)
        P[w[ok], last - m:last] = np.stack(new, 1)[ok]
    return P


def several_bounces(rt, tx, rx, fc):
    """The path record of all receivers at the carrier ``fc``, or None."""
    who, P, kinds, faces, tris, count, weight = rt._keep("bounces", lambda a, b: _draw(rt, a, b), tx, rx)
    n = len(who)
    if not n:
        return None
    from .raytrace import KIND_SCATTERING
    S, lam, D, rows = _surfaces(rt), wavelength(fc), P.shape[1], np.arange(n)
    ends = np.concatenate([P, np.full((n, 1, 3), np.nan)], 1)
    ends[rows, count] = rx[who]
    leg = ends - np.concatenate([np.broadcast_to(tx, (n, 1, 3)), P], 1)
    length = np.linalg.norm(leg, axis=2)
    way = leg / np.maximum(length, 1e-12)[..., None]
    th, ph = angles_of(way[:, 0])
    M = np.stack([theta_hat(th, ph), phi_hat(ph)], -1).astype(complex)
    unit = np.sqrt(lam / (4 * np.pi))                                    # distances that leave the amplitude of _scatter_field as it is
    for j in range(D):
        w = np.flatnonzero(kinds[:, j] == MIRROR)
        if len(w):
            M[w] = rt._reflect_at(M[w], way[w, j], way[w, j + 1], faces[w, j], fc)
        w = np.flatnonzero(kinds[:, j] == SCATTER)
        if len(w):
            ki, ko, nn = way[w, j], way[w, j + 1], S.n[tris[w, j]]
            nn = nn * -np.sign(_dot(ki, nn))[:, None]
            size = np.pi / np.maximum(-_dot(ki, nn), 1e-3) / np.maximum(_dot(ko, nn), 1e-3)
            M[w] = rt._scatter_field(M[w], ki, ko, nn, size, S.mat[tris[w, j]], unit, unit, fc, salt=10 + j)
    end = way[rows, count]
    th, ph = angles_of(-end)
    A = np.einsum("sri,sic->src", np.stack([theta_hat(th, ph), phi_hat(ph)], 1), M) * (lam * np.sqrt(weight))[:, None, None]
    return dict(rx=who, a=A, delay=np.nansum(length, 1) / SPEED_OF_LIGHT, dod=way[:, 0], doa=-end, kind=np.full(n, KIND_SCATTERING),
                order=count, points=P, faces=faces, inter=kinds, ntrans=np.zeros(n, int), tiles=np.full((n, D), -1))
