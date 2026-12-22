"""Ray-traced images of a scene, its paths and radio maps (2.13.1).

>>> import propagon as pg
>>> scene = pg.city_grid(4, 4)
>>> rt = pg.RayTracer(scene, max_depth=2)
>>> paths = rt.trace([0, 0, 25], [[60, 35, 1.5], [-70, -40, 1.5]], 3.5e9)
>>> cam = pg.Camera(position=[-160, -220, 140], look_at=[0, 0, 0])
>>> img = pg.render(scene, cam, paths=paths, filename="city.png")   # (H, W, 3) uint8

:func:`render` shoots one ray per pixel and sample through the scene's BVH
(the same one the radio ray tracer uses) and shades what it hits: material
colours, sunlight with ray-traced shadows, light from the sky with ambient
occlusion, a sky gradient and haze with distance. Radio maps are drawn on
their own surface (street level, facades, roofs, any mesh), hidden where
buildings stand in front of them, and paths are drawn as lines coloured by
what they do (line of sight, reflection, diffraction, scattering, through
walls) with the same colours as :func:`propagon.show`. Images are written as
PNG without any imaging library.

With numba installed (``pip install propagon[fast]``) a 960 by 540 image
with 4 samples per pixel takes about a second on a laptop CPU; without it the
same image is drawn by the array traversal, several times slower.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

__all__ = ["Camera", "render", "save_png"]

_G = 2.2                                         # display colours are shaded in linear light
_SKY_TOP = np.array([0.36, 0.55, 0.85]) ** _G
_SKY_HORIZON = np.array([0.80, 0.86, 0.93]) ** _G
_SUN = np.array([1.0, 0.95, 0.86]) ** _G


@dataclass
class Camera:
    """Pinhole camera: ``position`` and ``look_at`` in scene metres, vertical
    field of view ``fov_deg``, ``up`` the world up direction."""
    position: tuple = (-150.0, -200.0, 120.0)
    look_at: tuple = (0.0, 0.0, 0.0)
    fov_deg: float = 45.0
    up: tuple = (0.0, 0.0, 1.0)

    def basis(self):
        p = np.asarray(self.position, float)
        f = np.asarray(self.look_at, float) - p
        f /= max(np.linalg.norm(f), 1e-12)
        r = np.cross(f, np.asarray(self.up, float))
        if np.linalg.norm(r) < 1e-9:
            r = np.cross(f, [0.0, 1.0, 0.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        return p, f, r, u

    def rays(self, width, height, jitter=None):
        """Ray directions ``(H*W, 3)`` through pixel centres (plus ``jitter``
        ``(H*W, 2)`` in pixels)."""
        p, f, r, u = self.basis()
        th = np.tan(np.radians(self.fov_deg) / 2)
        jj, ii = np.meshgrid(np.arange(width), np.arange(height))
        x = jj.ravel() + 0.5
        y = ii.ravel() + 0.5
        if jitter is not None:
            x = x + jitter[:, 0]
            y = y + jitter[:, 1]
        sx = (2 * x / width - 1) * th * width / height
        sy = (1 - 2 * y / height) * th
        d = f[None] + sx[:, None] * r[None] + sy[:, None] * u[None]
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def project(self, X, width, height):
        """Pixel coordinates ``(N, 2)`` and depth along the view ``(N,)``."""
        p, f, r, u = self.basis()
        v = np.atleast_2d(X) - p
        z = v @ f
        th = np.tan(np.radians(self.fov_deg) / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            sx = (v @ r) / z / (th * width / height)
            sy = (v @ u) / z / th
        return np.c_[(sx + 1) * width / 2, (1 - sy) * height / 2], z

    @classmethod
    def overview(cls, scene, azimuth_deg: float = -125.0, elevation_deg: float = 35.0, distance: float | None = None,
                 fov_deg: float = 45.0):
        """A camera that frames the whole scene from ``azimuth_deg`` (0 = from
        +x) and ``elevation_deg`` above the horizon."""
        lo, hi = scene.bounds() if len(scene.triangles()[0]) else (np.array([-50.0, -50, 0]), np.array([50.0, 50, 10]))
        c = 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))
        c[2] = float(np.asarray(lo)[2])
        rad = 0.5 * float(np.linalg.norm(np.asarray(hi, float) - np.asarray(lo, float)))
        dist = distance if distance is not None else 0.8 * rad / np.sin(np.radians(fov_deg) / 2)
        a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
        pos = c + dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        return cls(position=tuple(pos), look_at=tuple(c), fov_deg=fov_deg)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def save_png(img, filename):
    """Write an ``(H, W, 3)`` or ``(H, W, 4)`` uint8 image as PNG."""
    a = np.ascontiguousarray(np.asarray(img, np.uint8))
    h, w, ch = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, {3: 2, 4: 6}[ch], 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    with open(filename, "wb") as fh:
        fh.write(png)
    return filename


def _material_color(mat, kind):
    """Display colour of a material: the viewer's palette, matched by name."""
    from .sceneio import _PALETTE, _color
    if kind == "ground":
        return np.array(_PALETTE["ground"])
    if getattr(mat, "absorber", False):
        return np.array([0.16, 0.16, 0.18])
    name = mat.name.lower()
    for key, c in _PALETTE.items():
        if key != "ground" and key.replace("itu-", "") in name:
            return np.array(c)
    return np.array(_color(mat, kind))


def _sky(d):
    t = np.clip(d[:, 2], 0, 1)[:, None] ** 0.6
    return (1 - t) * _SKY_HORIZON + t * _SKY_TOP


def _hemisphere(n, rng):
    """Cosine-weighted directions around normals ``n (N, 3)``."""
    u1, u2 = rng.random(len(n)), rng.random(len(n))
    r, ph = np.sqrt(u1), 2 * np.pi * u2
    a = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    t = np.cross(n, a)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(n, t)
    return (r * np.cos(ph))[:, None] * t + (r * np.sin(ph))[:, None] * b + np.sqrt(np.maximum(0, 1 - u1))[:, None] * n


def _map_quads(radio_map, metric, values, vmin, vmax):
    from .viewer import _cmap
    if values is None:
        values = np.asarray(radio_map.metric(metric), float)
        if values.ndim > 1:
            values = np.nanmax(values, axis=0)
    surf = radio_map.surface if hasattr(radio_map, "surface") else radio_map
    v = np.asarray(values, float).ravel().copy()
    fin = surf.valid & np.isfinite(v)
    if not fin.any():
        return None
    lo = float(np.nanpercentile(v[fin], 2)) if vmin is None else float(vmin)
    hi = float(np.nanpercentile(v[fin], 98)) if vmax is None else float(vmax)
    v[np.isneginf(v)] = lo
    ok = surf.valid & np.isfinite(v)
    P, N, A = surf.points[ok], surf.normals[ok], surf.areas[ok]
    side = np.where(A > 0, np.sqrt(np.maximum(A, 0)), 1.0)
    t1 = np.cross(N, [0.0, 0.0, 1.0])
    flat = np.linalg.norm(t1, axis=1) < 1e-6
    t1[flat] = [1.0, 0.0, 0.0]
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(N, t1)
    h = 0.5 * side[:, None]
    c = P + 0.05 * N
    q = [c - h * t1 - h * t2, c + h * t1 - h * t2, c + h * t1 + h * t2, c - h * t1 + h * t2]
    tris = np.concatenate([np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)])
    col = _cmap((v[ok] - lo) / max(hi - lo, 1e-9))
    return tris, np.concatenate([col, col]), (lo, hi)


def _path_segments(paths, rx_index, max_paths, dyn_db):
    from .viewer import _KINDS, _path_class
    g = np.where(paths.valid, np.sum(np.abs(paths.a[..., :, 0]) ** 2, -1), 0.0)
    rows = np.arange(paths.valid.shape[0]) if rx_index is None else np.atleast_1d(np.asarray(rx_index, int))
    cand = sorted(((g[i, p], i, p) for i in rows for p in np.nonzero(paths.valid[i])[0]), key=lambda c: -c[0])
    cand = cand[:max_paths]
    if not cand:
        return []
    top = 10 * np.log10(max(cand[0][0], 1e-300))
    out = []
    for gp, i, p in cand:
        pts = paths.points[i, p]
        pts = pts[np.all(np.isfinite(pts), axis=1)][: int(paths.order[i, p])] if paths.order[i, p] > 0 else pts[:0]
        chain = np.vstack([paths.tx, pts, paths.rx[i]])
        b = 0.55 + 0.45 * np.clip(1 + (10 * np.log10(max(gp, 1e-300)) - top) / dyn_db, 0, 1)
        out.append((chain, np.array(_KINDS[_path_class(paths, i, p)][1]) * b))
    return out


# --------------------------------------------------------------------------- #
# render
# --------------------------------------------------------------------------- #

def render(scene, camera: Camera | None = None, paths=None, radio_map=None, width: int = 960, height: int = 540,
           samples: int = 4, shadows: bool = True, ambient_occlusion: int = 4, ao_distance: float = 25.0,
           sun_azimuth_deg: float = 135.0, sun_elevation_deg: float = 50.0, ground: bool = True,
           metric: str = "rss", values=None, vmin=None, vmax=None, rx_index=None, max_paths: int = 400,
           dynamic_range_db: float = 40.0, line_width: float = 2.0, transmitters=None, receivers=None,
           device_radius_px: float = 5.0, haze: float = 0.0004, seed: int = 0, filename: str | None = None,
           return_info: bool = False, object_colors: dict | None = None, ground_colors=None):
    """Ray-traced image ``(height, width, 3)`` uint8 of ``scene``.

    ``camera``: a :class:`Camera` (default :meth:`Camera.overview`).
    ``samples``: rays per pixel (anti-aliasing and soft ambient occlusion).
    ``ambient_occlusion``: hemisphere rays per sample (0 = off) within
    ``ao_distance`` metres. ``paths``: :class:`~propagon.raytrace.Paths` to draw
    (the ``max_paths`` strongest, of receivers ``rx_index``). ``radio_map``: a
    :class:`~propagon.radiomap.RadioMap` (``metric`` ``"rss"``, ``"sinr"`` or
    ``"path_gain"``, or your own ``values``) drawn with the viridis scale from
    ``vmin`` to ``vmax`` (default the 2nd to 98th percentile).
    ``transmitters``/``receivers``: extra ``(N, 3)`` positions drawn as dots
    (red and white; a path set's transmitter and receivers are added). With
    ``filename`` the image is also saved as PNG; ``return_info`` also returns
    the colour range and timings. ``object_colors``: ``{object name: (r, g, b)}``
    from 0 to 1, paint for scene objects. ``ground_colors``: a function from
    ground points ``(N, 2)`` to colours ``(N, 3)`` from 0 to 1 (streets and
    crosswalks, see :mod:`propagon.multimodal`), on the ground plane or terrain."""
    import time

    from .rtcore import BVH

    t_start = time.perf_counter()
    cam = camera or Camera.overview(scene)
    rng = np.random.default_rng(seed)
    tris, mats, kinds, _ = scene.triangles()
    n_scene = len(tris)
    cache = {}
    colors = np.zeros((n_scene, 3))
    for k in range(n_scene):
        key = (int(mats[k]), int(kinds[k]))
        if key not in cache:
            cache[key] = _material_color(scene.materials[key[0]], "roof" if key[1] == 1 else "wall")
        colors[k] = cache[key]
    # roofs a little lighter
    colors = np.where((kinds == 1)[:, None], np.minimum(colors * 1.08, 1), colors)
    if object_colors and n_scene:
        names = list(scene.objects)
        tob = scene.triangle_objects()
        for k, c in object_colors.items():
            if k in names:
                colors[tob == names.index(k)] = c
    spec = np.array([("glass" in scene.materials[int(m)].name or "metal" in scene.materials[int(m)].name)
                     for m in mats], bool) if n_scene else np.zeros(0, bool)
    info = {}
    mq = _map_quads(radio_map, metric, values, vmin, vmax) if radio_map is not None else None
    if mq is not None:
        all_tris = np.concatenate([tris, mq[0]]) if n_scene else mq[0]
        all_col = np.concatenate([colors, mq[1]]) if n_scene else mq[1]
        info["range"] = mq[2]
    else:
        all_tris, all_col = tris, colors
    all_col = np.asarray(all_col, float) ** _G
    ground_col = _material_color(scene.ground_material, "ground") ** _G
    is_map = np.r_[np.zeros(n_scene, bool), np.ones(len(all_tris) - n_scene, bool)]
    spec = np.r_[spec, np.zeros(len(all_tris) - n_scene, bool)]
    is_terrain = np.zeros(len(all_tris), bool)
    terrain = getattr(scene, "terrain", None)
    if ground_colors is not None and terrain is not None and n_scene:
        is_terrain[:n_scene] = (kinds == 2) & np.all(np.abs(tris[..., 2] - terrain.height(tris[..., 0], tris[..., 1])) < 1e-6, axis=1)
    occ = BVH(tris) if n_scene else None                     # shadows / occlusion: buildings only
    vis = BVH(all_tris) if len(all_tris) else None
    nrm = np.cross(all_tris[:, 1] - all_tris[:, 0], all_tris[:, 2] - all_tris[:, 0]) if len(all_tris) else np.zeros((0, 3))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-15)
    sa, se = np.radians(sun_azimuth_deg), np.radians(sun_elevation_deg)
    L = np.array([np.cos(se) * np.cos(sa), np.cos(se) * np.sin(sa), np.sin(se)])
    gz = float(getattr(scene, "ground_z", 0.0))
    o_cam = np.asarray(cam.position, float)
    N = width * height
    acc = np.zeros((N, 3))
    depth = np.full(N, np.inf)
    t_trace = 0.0
    for s in range(max(1, int(samples))):
        jit = (rng.random((N, 2)) - 0.5) if s > 0 else np.zeros((N, 2))
        d = cam.rays(width, height, jit)
        O = np.broadcast_to(o_cam, d.shape)
        t0 = time.perf_counter()
        if vis is not None:
            t, tri = vis.closest_hit(O, d, min_distance=1e-3)
        else:
            t, tri = np.full(N, np.inf), np.full(N, -1)
        t_trace += time.perf_counter() - t0
        hitg = np.zeros(N, bool)
        if ground:
            with np.errstate(divide="ignore", invalid="ignore"):
                tg = (gz - o_cam[2]) / d[:, 2]
            hitg = (tg > 0) & (tg < t)
            t = np.where(hitg, tg, t)
            tri = np.where(hitg, -2, tri)
        hit = tri != -1
        col = _sky(d)
        if s == 0:
            depth = np.where(hit, t, np.inf)
        if hit.any():
            ii = np.nonzero(hit)[0]
            P = O[ii] + t[ii, None] * d[ii]
            tr = tri[ii]
            g = tr == -2
            n = np.where(g[:, None], [[0.0, 0.0, 1.0]], nrm[np.maximum(tr, 0)])
            n = np.where((np.sum(n * d[ii], 1) > 0)[:, None], -n, n)
            base = np.where(g[:, None], ground_col, all_col[np.maximum(tr, 0)] if len(all_col) else ground_col)
            if ground_colors is not None:
                gt = g | is_terrain[np.maximum(tr, 0)] if n_scene else g
                if gt.any():
                    base[gt] = np.asarray(ground_colors(P[gt, :2]), float) ** _G
            mapped = ~g & is_map[np.maximum(tr, 0)]
            Po = P + 1e-2 * n
            lit = np.clip(n @ L, 0, None)
            if shadows and occ is not None:
                t0 = time.perf_counter()
                sh = occ.any_hit(Po, Po + 2000.0 * L, margin=1e-3)
                t_trace += time.perf_counter() - t0
                lit = np.where(sh, 0.0, lit)
            ao = np.ones(len(ii))
            if ambient_occlusion > 0 and occ is not None:
                k = int(ambient_occlusion)
                Pr = np.repeat(Po, k, 0)
                hd = _hemisphere(np.repeat(n, k, 0), rng)
                t0 = time.perf_counter()
                blk = occ.any_hit(Pr, Pr + ao_distance * hd, margin=1e-3)
                t_trace += time.perf_counter() - t0
                if ground:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        tgr = (gz - Pr[:, 2]) / hd[:, 2]
                    blk |= (tgr > 1e-3) & (tgr < ao_distance) & ~np.repeat(g, k)
                ao = 1.0 - blk.reshape(-1, k).mean(1)
            sky_amb = (0.55 + 0.45 * n[:, 2])[:, None] * _SKY_HORIZON
            shade = base * (1.25 * lit[:, None] * _SUN + 0.32 * ao[:, None] * sky_amb)
            # radio map cells: their own colour, lightly shaded so the city stays readable
            shade = np.where(mapped[:, None], base * (0.8 + 0.2 * ao)[:, None] * (0.75 + 0.25 * (lit > 0))[:, None], shade)
            # glass and metal: a little sky in them
            sp = spec[np.maximum(tr, 0)] & ~g & ~mapped
            if sp.any():
                rdir = d[ii][sp] - 2 * np.sum(d[ii][sp] * n[sp], 1)[:, None] * n[sp]
                fres = 0.08 + 0.5 * (1 - np.abs(np.sum(d[ii][sp] * n[sp], 1))) ** 5
                shade[sp] = (1 - fres[:, None]) * shade[sp] + fres[:, None] * _sky(rdir)
            fog = 1 - np.exp(-haze * t[ii])
            col[ii] = (1 - fog[:, None]) * shade + fog[:, None] * _SKY_HORIZON
        acc += col
    img = acc / max(1, int(samples))
    img = img.reshape(height, width, 3)
    # overlays: paths and devices, depth-tested against the first sample
    zbuf = depth.reshape(height, width)
    p_, f_, _, _ = cam.basis()

    def plot(X, c, radius, alpha=1.0, bias=0.5):
        uv, z = cam.project(X, width, height)
        ok = (z > 0) & np.all(np.isfinite(uv), 1)
        uv, z, X = uv[ok], z[ok], X[ok]
        c = np.asarray(c, float) ** _G
        c = c[ok] if c.ndim == 2 else c
        rr = int(np.ceil(radius))
        for dx in range(-rr, rr + 1):
            for dy in range(-rr, rr + 1):
                if dx * dx + dy * dy > radius * radius + 0.25:
                    continue
                x = np.floor(uv[:, 0]).astype(int) + dx
                y = np.floor(uv[:, 1]).astype(int) + dy
                inn = (x >= 0) & (x < width) & (y >= 0) & (y < height)
                xi, yi = x[inn], y[inn]
                dist = np.linalg.norm(X[inn] - p_, axis=1)
                front = dist <= zbuf[yi, xi] + bias + 0.002 * dist
                xi, yi = xi[front], yi[front]
                cc = c[inn][front] if np.ndim(c) == 2 else c
                img[yi, xi] = (1 - alpha) * img[yi, xi] + alpha * cc

    if paths is not None:
        segs = _path_segments(paths, rx_index, max_paths, dynamic_range_db)
        pts, cols = [], []
        for chain, c in segs[::-1]:                              # strongest drawn last (on top)
            for a, b in zip(chain[:-1], chain[1:]):
                ua, za = cam.project(a, width, height)
                ub, zb = cam.project(b, width, height)
                px = np.linalg.norm(ua - ub) if np.all(np.isfinite(np.r_[ua.ravel(), ub.ravel()])) else 2000
                k = int(np.clip(px * 1.5, 2, 6000))
                s_ = np.linspace(0, 1, k)[:, None]
                pts.append(a + s_ * (b - a))
                cols.append(np.repeat(c[None], k, 0))
        if pts:
            plot(np.concatenate(pts), np.concatenate(cols), line_width / 2)
        transmitters = np.atleast_2d(paths.tx) if transmitters is None else np.vstack([transmitters, paths.tx])
        rxs = paths.rx if rx_index is None else paths.rx[np.atleast_1d(rx_index)]
        receivers = rxs if receivers is None else np.vstack([receivers, rxs])
    if receivers is not None and len(np.atleast_2d(receivers)):
        R = np.atleast_2d(np.asarray(receivers, float))
        plot(R, (0.1, 0.1, 0.1), device_radius_px * 0.75 + 1, bias=2.0)
        plot(R, (1.0, 1.0, 1.0), device_radius_px * 0.75, bias=2.0)
    if transmitters is not None and len(np.atleast_2d(transmitters)):
        T = np.atleast_2d(np.asarray(transmitters, float))
        plot(T, (0.1, 0.1, 0.1), device_radius_px + 1, bias=3.0)
        plot(T, (0.9, 0.15, 0.15), device_radius_px, bias=3.0)
    # tone and gamma
    img = img * 1.1 / (1 + 0.1 * img)
    out = (np.clip(img, 0, 1) ** (1 / _G) * 255 + 0.5).astype(np.uint8)
    if filename:
        save_png(out, filename)
    info.update(seconds=time.perf_counter() - t_start, trace_seconds=t_trace, rays_per_pixel=int(samples))
    return (out, info) if return_info else out
