"""Interactive 3D view of a scene, its ray-traced paths and radio maps.

>>> import propagon as pg
>>> scene = pg.city_grid(4, 4)
>>> rt = pg.RayTracer(scene, max_depth=2)
>>> paths = rt.trace([0, 0, 25], [[60, 35, 1.5], [-70, -40, 1.5]], 3.5e9)
>>> v = pg.show(scene, paths=paths)        # in Jupyter or Colab the view appears in the cell
>>> v.save("city.html")                    # or a standalone page to open in any browser

The view is a single HTML page with a small WebGL viewer (no other library,
no internet needed): drag to orbit, right-drag or shift-drag to pan, wheel or
pinch to zoom, double-click to reset; checkboxes switch layers on and off.
Paths are coloured by what they do (line of sight, reflection, diffraction,
scattering, through walls) and dimmed with their power; radio maps are drawn
on their own surface (street level, facades, roofs, any mesh) with a colour
bar.
"""
from __future__ import annotations

import base64
import html
import json
from importlib import resources

import numpy as np

from .sceneio import _color, scene_meshes

__all__ = ["show", "scene_data", "Viewer", "viewer_js"]

_VIRIDIS = ["#440154", "#414487", "#2a788e", "#22a884", "#7ad151", "#fde725"]
_KINDS = [("line of sight", (1.0, 1.0, 1.0)), ("reflection", (0.25, 0.62, 1.0)),
          ("diffraction", (1.0, 0.6, 0.15)), ("scattering", (0.35, 0.85, 0.4)),
          ("through walls", (0.78, 0.45, 1.0))]


def viewer_js() -> str:
    """The viewer's JavaScript source (``window.PropagonViewer``)."""
    return resources.files("propagon").joinpath("data/viewer.js").read_text(encoding="utf-8")


def _b64(a, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def _cmap(x):
    """Viridis-like colours ``(N, 3)`` in 0..1 for ``x`` in 0..1."""
    stops = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in _VIRIDIS])
    t = np.clip(np.asarray(x, float), 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    f = (t - i)[:, None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def _path_class(paths, i, p):
    tr = paths.transmissions[i, p] if paths.transmissions is not None else 0
    if tr > 0:
        return 4
    if paths.order[i, p] == 0:
        return 0
    if paths.interactions is not None:
        it = paths.interactions[i, p]
        if np.any(it == 2):
            return 2
        if np.any(it == 3):
            return 3
        return 1
    return {1: 1, 2: 2, 3: 4}.get(int(paths.kind[i, p]), 1)


def _paths_data(paths, rx_index, max_paths, dyn_db):
    g = np.where(paths.valid, np.abs(paths.a[..., 0, 0]) ** 2 + np.abs(paths.a[..., 1, 0]) ** 2, 0.0)
    rows = np.arange(paths.valid.shape[0]) if rx_index is None else np.atleast_1d(np.asarray(rx_index, int))
    cand = [(g[i, p], i, p) for i in rows for p in np.nonzero(paths.valid[i])[0]]
    if not cand:
        return None
    cand.sort(key=lambda c: -c[0])
    cand = cand[:max(max_paths, 0)]
    if not cand:
        return None
    top = 10 * np.log10(max(cand[0][0], 1e-300))
    seg, col = [], []
    for gp, i, p in cand:
        pts = paths.points[i, p]
        pts = pts[np.all(np.isfinite(pts), axis=1)][: int(paths.order[i, p])] if paths.order[i, p] > 0 else pts[:0]
        chain = np.vstack([paths.tx, pts, paths.rx[i]])
        k = _path_class(paths, i, p)
        db = 10 * np.log10(max(gp, 1e-300))
        b = 0.3 + 0.7 * np.clip(1 + (db - top) / dyn_db, 0, 1)
        c = np.array(_KINDS[k][1]) * b
        for j in range(len(chain) - 1):
            seg += [chain[j], chain[j + 1]]
            col += [c, c]
    used = sorted({_path_class(paths, i, p) for _, i, p in cand})
    return dict(pos=_b64(np.array(seg), "<f4"), col=_b64(np.round(np.array(col) * 255), "u1"),
                legend=[[_KINDS[k][0], list(_KINDS[k][1])] for k in used], count=len(cand))


def _map_data(radio_map, metric, values, vmin, vmax, label, radius):
    if values is None:
        values = np.asarray(radio_map.metric(metric), float)
        if values.ndim > 1:
            values = np.nanmax(values, axis=0)
        label = label or {"rss": "Received power (dBm)", "sinr": "SINR (dB)", "path_gain": "Path gain (dB)"}.get(metric, metric)
    surf = radio_map.surface if hasattr(radio_map, "surface") else radio_map
    v = np.asarray(values, float).ravel().copy()
    fin = surf.valid & np.isfinite(v)
    if not fin.any():
        return None
    lo = float(np.nanpercentile(v[fin], 2)) if vmin is None else float(vmin)
    hi = float(np.nanpercentile(v[fin], 98)) if vmax is None else float(vmax)
    v[np.isneginf(v)] = lo                       # no signal: bottom of the scale
    ok = surf.valid & np.isfinite(v)
    P, N = surf.points[ok], surf.normals[ok]
    A = surf.areas[ok]
    side = np.where(A > 0, np.sqrt(np.maximum(A, 0)), 0.01 * radius)
    z = np.array([0.0, 0.0, 1.0])
    t1 = np.cross(N, z)
    flat = np.linalg.norm(t1, axis=1) < 1e-6
    t1[flat] = [1.0, 0.0, 0.0]
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t1[flat] = [1.0, 0.0, 0.0]
    t2 = np.cross(N, t1)
    h = 0.5 * side[:, None]
    c = P + 0.05 * N
    q = [c - h * t1 - h * t2, c + h * t1 - h * t2, c + h * t1 + h * t2, c - h * t1 + h * t2]
    tris = np.stack([q[0], q[1], q[2], q[0], q[2], q[3]], axis=1)          # (M, 6, 3)
    colr = _cmap((v[ok] - lo) / max(hi - lo, 1e-9))
    cols = np.repeat(colr[:, None], 6, axis=1)
    return dict(pos=_b64(tris.reshape(-1, 3), "<f4"), col=_b64(np.round(cols.reshape(-1, 3) * 255), "u1"),
                legend=dict(label=label or "value", min=f"{lo:.0f}", max=f"{hi:.0f}", stops=_VIRIDIS))


def _bodies(scene):
    """Tree crowns, forests, rain cells, round pillars, people and cars of a scene: name, color, material and mesh of each."""
    from .volumes import Volume
    for p in getattr(scene, "pillars", {}).values():
        a = np.radians(p.heading)
        t = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        v, f = Volume.cylinder(None, (0, 0), 2.0, p.base, p.base + p.height).mesh()
        v[:, :2] = (v[:, :2] * p.axes) @ t + p.center
        yield p.name, [0.45, 0.33, 0.22] if "wood" in p.material.name else [0.62, 0.65, 0.68], p.material.name, (v, f)
    for k in getattr(scene, "volumes", {}).values():
        m = k.mesh()
        if m is not None:
            yield k.name, [0.62, 0.70, 0.78] if k.medium.falling is not None else [0.24, 0.52, 0.27], k.medium.name, m
    for b in getattr(scene, "bodies", {}).values():
        skin = b.mover.parts[0].shape.material
        yield b.name, [0.88, 0.55, 0.36], skin if isinstance(skin, str) else "metal" if skin is None else "body", b.mover.mesh(b.time)


def scene_data(scene=None, paths=None, radio_map=None, metric: str = "rss", values=None,
               vmin=None, vmax=None, label=None, rx_index=None, max_paths: int = 3000,
               dynamic_range_db: float = 40.0, transmitters=None, receivers=None,
               title: str | None = None, ground_size="auto", mesh_alpha: float = 1.0) -> dict:
    """Everything the viewer draws, as a JSON-ready dict (used by :func:`show`
    and by the web demos).

    ``paths``: a :class:`~propagon.raytrace.Paths`; the ``max_paths`` strongest
    paths of the receivers in ``rx_index`` (default all) are drawn.
    ``radio_map``: a :class:`~propagon.radiomap.RadioMap` drawn with
    ``radio_map.metric(metric)`` (strongest site), or any per-point ``values``
    on a :class:`~propagon.radiomap.MapSurface`; ``vmin``/``vmax`` fix the
    colour range (default the 2nd to 98th percentile). ``transmitters`` and
    ``receivers``: extra ``(K, 3)`` markers (paths add their own)."""
    meshes = scene_meshes(scene, ground_size) if scene is not None else []
    out = dict(meshes=[], title=title, mesh_alpha=float(mesh_alpha))
    pts_all = []
    for m in meshes:
        tris = np.asarray(m["vertices"], float)[np.asarray(m["faces"], int)]
        out["meshes"].append(dict(name=m["name"], kind=m["kind"], color=list(_color(m["material"], m["kind"])),
                                  material=m["material"].name, pos=_b64(tris.reshape(-1, 3), "<f4")))
        if m["kind"] != "ground":
            pts_all.append(tris.reshape(-1, 3))
    for name, color, material, (v, f) in _bodies(scene):
        tris = v[f]
        out["meshes"].append(dict(name=name, kind="object", color=color, material=material, pos=_b64(tris.reshape(-1, 3), "<f4")))
        pts_all.append(tris.reshape(-1, 3))
    tx = [] if transmitters is None else np.atleast_2d(np.asarray(transmitters, float)).tolist()
    rx = [] if receivers is None else np.atleast_2d(np.asarray(receivers, float)).tolist()
    if paths is not None:
        tx.append(np.asarray(paths.tx, float).tolist())
        rows = range(len(paths.rx)) if rx_index is None else np.atleast_1d(rx_index)
        rx += [np.asarray(paths.rx[i], float).tolist() for i in rows]
    if radio_map is not None and hasattr(radio_map, "sites"):
        for s in radio_map.sites:
            p = getattr(s, "position", None)
            if p is not None:
                tx.append(np.asarray(p, float).tolist())
    out["tx"], out["rx"] = tx, rx
    for group in (tx, rx):
        if group:
            pts_all.append(np.asarray(group, float))
    if radio_map is not None:
        surf = radio_map.surface if hasattr(radio_map, "surface") else radio_map
        pts_all.append(surf.points[surf.valid])
    if pts_all:
        P = np.concatenate(pts_all)
        lo, hi = P.min(0), P.max(0)
    else:
        lo, hi = np.array([-50.0, -50, 0]), np.array([50.0, 50, 10])
    center = 0.5 * (lo + hi)
    radius = float(max(0.5 * np.linalg.norm(hi - lo), 5.0))
    out["center"], out["radius"] = center.tolist(), radius
    if paths is not None:
        out["paths"] = _paths_data(paths, rx_index, int(max_paths), float(dynamic_range_db))
    if radio_map is not None:
        out["map"] = _map_data(radio_map, metric, values, vmin, vmax, label, radius)
    return out


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>html,body{{margin:0;height:100%;background:#0b0f14}}#v{{width:100%;height:100%}}</style></head>
<body><div id="v"></div>
<script>{js}</script>
<script>PropagonViewer(document.getElementById("v"), {data});</script>
</body></html>
"""


class Viewer:
    """A rendered view: ``html`` (a standalone page), :meth:`save`, and it
    shows itself in Jupyter, JupyterLab, VS Code and Colab."""

    def __init__(self, data: dict, width: int = 900, height: int = 560):
        self.data = data
        self.width, self.height = int(width), int(height)

    @property
    def html(self) -> str:
        js = viewer_js()
        data = json.dumps(self.data, separators=(",", ":")).replace("</", "<\\/")
        return _PAGE.format(title=html.escape(self.data.get("title") or "Propagon scene"), js=js, data=data)

    def save(self, filename) -> str:
        """Write the standalone HTML page; returns the file name."""
        with open(filename, "w", encoding="utf-8") as f:
            f.write(self.html)
        return str(filename)

    def _repr_html_(self) -> str:
        return (f'<iframe srcdoc="{html.escape(self.html, quote=True)}" width="100%" height="{self.height}" '
                f'style="border:0;max-width:{self.width}px" sandbox="allow-scripts"></iframe>')


def show(scene=None, paths=None, radio_map=None, filename: str | None = None, width: int = 900,
         height: int = 560, **kw) -> Viewer:
    """3D view of a scene with optional paths and radio map (arguments as in
    :func:`scene_data`). Returns a :class:`Viewer`; with ``filename`` the page
    is also saved."""
    v = Viewer(scene_data(scene, paths=paths, radio_map=radio_map, **kw), width, height)
    if filename:
        v.save(filename)
    return v
