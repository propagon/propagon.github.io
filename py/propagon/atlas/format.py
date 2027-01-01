"""The Propagon scenario file (2.10): one open file per ray-traced scenario.

A scenario file is a ZIP archive with

* ``manifest.json``: name, place (map origin, bounding box, city, country),
  environment, licence and attribution, the materials, the transmitter and
  receiver sets, the carriers, the ray-tracer settings that made the paths,
  the Propagon version, and a SHA-256 checksum of every array;
* ``*.npy`` arrays (NumPy's open array format, readable from any language):
  the exact 3D scene (building footprints and heights, every other mesh, the
  terrain grid, moving objects), the full triangle mesh with a material and a
  category per face (for viewers and other tools), device positions,
  orientations and velocities, and every traced path with its interactions.

Paths are stored flat ("ragged"): for each link (transmitter set, receiver
set, carrier) the paths of transmitter ``t`` to receiver ``r`` are the rows
``offsets[t * n_rx + r] : offsets[t * n_rx + r + 1]``. Each path keeps its full
2x2 polarimetric transfer matrix (both polarizations), delay, departure and
arrival directions, Doppler shift, path kind, the type, point and face or edge
of every interaction, and the walls it crosses. :meth:`Scenario.paths` turns
a link back into a :class:`propagon.raytrace.Paths`, so every tool that takes
traced paths (``to_channel``, ``gain_db``, radio maps, the dataset generator)
works on a stored scenario exactly as on a fresh trace.

Arrays are read lazily, one link at a time, so a 6-carrier city with tens of
thousands of receivers opens instantly.
"""
from __future__ import annotations

import collections
import datetime as _dt
import hashlib
import io
import json
import os
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

FORMAT_NAME = "propagon-scenario"
FORMAT_VERSION = 1
SUFFIX = ".pgs"

# face categories of the stored mesh
FACE_WALL, FACE_ROOF, FACE_MESH, FACE_TERRAIN, FACE_OBJECT = 0, 1, 2, 3, 4
FACE_KINDS = {0: "wall", 1: "roof", 2: "mesh", 3: "terrain", 4: "object"}

# RayTracer keyword arguments stored with a scenario (JSON values only)
TRACER_KEYS = ("max_depth", "los", "reflection", "diffraction", "penetration", "ground", "n_rays",
               "roughness", "max_edge_distance", "scattering", "scattering_coefficient", "tile_size",
               "max_tiles", "seed", "wall_model", "engine", "refraction", "max_transmissions", "mixed",
               "diffraction_lit_region", "scattering_pattern", "scattering_xpd", "mixed_rays", "mixed_band",
               "tiles_per_user", "scattering_box", "volume_rays", "volume_walks", "body_rays", "terrain_waves",
               "roof_waves", "scattering_depth", "scattering_rays", "scattering_paths")

_TRACER_ATTR = {"los": "use_los", "reflection": "use_reflection", "diffraction": "use_diffraction",
                "penetration": "use_penetration", "ground": "use_ground", "scattering": "use_scattering",
                "refraction": "use_refraction", "mixed": "use_mixed"}


def tracer_settings(tracer) -> dict:
    """The keyword arguments that rebuild ``tracer`` (a :class:`~propagon.RayTracer`)."""
    out = {}
    for k in TRACER_KEYS:
        v = getattr(tracer, _TRACER_ATTR.get(k, k), None)
        if k == "scattering_pattern":
            v = getattr(v, "name", None) or (v if isinstance(v, str) else "lambertian")
            if isinstance(getattr(tracer, "scattering_pattern", None), dict):
                v = {m: getattr(p, "name", "lambertian") for m, p in tracer.scattering_pattern.items()}
        if k == "reflection" and v is False and getattr(tracer, "max_depth", 0) == 0:
            v = True
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        if isinstance(v, float) and not np.isfinite(v):
            v = None if k != "max_edge_distance" else "inf"
        if k == "roof_waves" and not v or k.startswith(("scattering_depth", "scattering_rays", "scattering_paths")) and getattr(tracer, "scattering_depth", 1) == 1:
            v = None                               # newer than 9.3.1: not named where not used, so that earlier versions can read the file
        if v is not None:
            out[k] = list(v) if isinstance(v, tuple) else v
    return out


def _tracer_kwargs(settings: dict) -> dict:
    kw = dict(settings)
    if kw.get("max_edge_distance") in ("inf", None):
        kw.pop("max_edge_distance", None)
    return kw


def material_record(m) -> dict:
    """The JSON record of a :class:`~propagon.materials.Material` as stored in a scenario file."""
    from ..materials import Material
    r = dict(name=m.name, a=m.a, b=m.b, c=m.c, d=m.d, f_range_ghz=list(m.f_range_ghz),
                thickness=m.thickness, permeability=m.permeability,
                bands=[list(b) for b in m.bands],
                layers=[[getattr(x, "name", x), float(t)] for x, t in m.layers], source=m.source)
    if m.absorber:
        r["absorber"] = True
    own = [material_record(x) if isinstance(x, Material) else None for x, _ in m.layers]
    if any(own):                             # the values of layers given as materials, not by name
        r["layer_materials"] = own
    return r


def material_from_record(r):
    """Return the registered material of that name when its values match,
    otherwise register (and return) the stored definition."""
    from ..materials import MATERIALS, Material, register_material
    m = Material(r["name"], r["a"], r["b"], r["c"], r["d"], tuple(r["f_range_ghz"]), r.get("thickness", 0.2),
                 r.get("permeability", 1.0), tuple(tuple(b) for b in r.get("bands", ())),
                 tuple((x if o is None else material_from_record(o), t) for (x, t), o in
                       zip(r.get("layers", ()), r.get("layer_materials") or [None] * len(r.get("layers", ())))),
                 r.get("source", ""), bool(r.get("absorber", False)))
    known = MATERIALS.get(m.name)
    if known is not None and material_record(known) == material_record(m):
        return known
    if known is None:
        register_material(m)
    return m


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"cannot store {type(o).__name__} in a scenario manifest")


def _key(s: str) -> str:
    s = "".join(c if c.isalnum() or c in "-_." else "-" for c in str(s))
    return s.strip("-") or "set"


def fc_key(fc: float) -> str:
    """Name of a carrier in file paths, e.g. ``3.5GHz``, ``140GHz``."""
    g = float(fc) / 1e9
    return (f"{g:.6f}".rstrip("0").rstrip(".")) + "GHz"


# --------------------------------------------------------------------------- #
# Device sets
# --------------------------------------------------------------------------- #

@dataclass
class DeviceSet:
    """Transmitters or receivers of one kind: ``positions (n, 3)`` in local
    metres, ``orientations (n, 3)`` (bearing, downtilt, slant in degrees, as
    :meth:`propagon.Paths.to_channel`), ``velocities (n, 3)`` m/s.

    ``kind`` is ``"bs"``, ``"ue"``, ``"grid"``, ``"route"``, ``"drone"`` or any
    label. ``grid`` describes a regular grid: ``{"x": [...], "y": [...], "z": h,
    "shape": [ny, nx], "index": (n,) flat grid index of each point}`` (points
    inside buildings are left out, so ``index`` maps them back). ``times`` gives
    the timestamp of each point of a route."""

    name: str
    positions: np.ndarray
    kind: str = "ue"
    orientations: np.ndarray | None = None
    velocities: np.ndarray | None = None
    grid: dict | None = None
    times: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.positions = np.atleast_2d(np.asarray(self.positions, float)).reshape(-1, 3)
        n = len(self.positions)
        self.orientations = (np.zeros((n, 3)) if self.orientations is None
                             else np.broadcast_to(np.asarray(self.orientations, float), (n, 3)).copy())
        self.velocities = (np.zeros((n, 3)) if self.velocities is None
                           else np.broadcast_to(np.asarray(self.velocities, float), (n, 3)).copy())
        if self.times is not None:
            self.times = np.asarray(self.times, float).reshape(n)

    def __len__(self):
        return len(self.positions)

    def record(self) -> dict:
        r = dict(name=self.name, kind=self.kind, n=len(self), info=self.info)
        if self.grid is not None:
            r["grid"] = {k: v for k, v in self.grid.items() if k != "index"}
        return r


# --------------------------------------------------------------------------- #
# Scene <-> arrays
# --------------------------------------------------------------------------- #

def scene_arrays(scene) -> tuple[dict, dict]:
    """Arrays and manifest entries that store ``scene`` exactly."""
    from ..scene import Scene  # noqa: F401  (type only)
    mats = list(scene.materials)
    names = {n: list(v) for n, v in scene._mat_index.items()}
    trees = scene.tree_map
    lost = [n for n, have in (("trees and weather", scene.volumes), ("round pillars", scene.pillars), ("people", scene.bodies),
                              ("the inside of patterned walls", any(m.surface is not None for m in mats)),
                              ("what the trees of the map are made of", trees is not None and trees.medium is not None and trees.medium_name is None))
            if have]
    if lost:
        import warnings
        warnings.warn(f"scenario files do not hold {', '.join(lost)}: the stored paths keep their effect, but the "
                      "scene read from the file is without them", stacklevel=2)

    def mi(m):
        from ..materials import get_material
        m = get_material(m)
        known = names.setdefault(m.name, [])
        for given, i in known:
            if given is m or given == m:
                return i
        known.append((m, len(mats)))
        mats.append(m)
        return known[-1][1]

    gi = mi(scene.ground_material)
    arr = {}
    B = scene.buildings
    if B:
        fp = [b.footprint for b in B]
        arr["scene/building_xy"] = np.concatenate(fp).astype(np.float64)
        arr["scene/building_start"] = np.r_[0, np.cumsum([len(f) for f in fp])].astype(np.int64)
        arr["scene/building_base"] = np.array([b.base for b in B])
        arr["scene/building_height"] = np.array([b.height for b in B])
        arr["scene/building_wall_material"] = np.array([mi(b.material) for b in B], np.int16)
        arr["scene/building_roof_material"] = np.array([mi(b.roof_material or b.material) for b in B], np.int16)
    # extra meshes (not buildings, not terrain): blocks with building == -1
    terrain = getattr(scene, "terrain", None)
    mesh_tris, mesh_mat = [], []
    for blk in scene._blocks:
        if blk["building"] >= 0:
            continue
        mesh_tris.append(blk["tris"])
        mesh_mat.append(blk["mats"])
    n_terrain = 0
    if terrain is not None:
        V, F = terrain.mesh()
        n_terrain = len(F)
        arr["scene/terrain_x"] = terrain.x
        arr["scene/terrain_y"] = terrain.y
        arr["scene/terrain_z"] = terrain.z.astype(np.float32)
    if mesh_tris:
        T = np.concatenate(mesh_tris)
        M = np.concatenate(mesh_mat)
        if terrain is not None:
            # terrain triangles were added through add_mesh: drop them (stored as a grid)
            tm = mi(terrain.material)
            is_t = np.zeros(len(T), bool)
            if n_terrain:
                zt = terrain.height(T[..., 0], T[..., 1])
                is_t = (M == tm) & np.all(np.abs(T[..., 2] - zt) < 1e-6, axis=1)
            T, M = T[~is_t], M[~is_t]
        if len(T):
            arr["scene/mesh_triangles"] = T.astype(np.float64)
            arr["scene/mesh_material"] = M.astype(np.int16)
    objs = []
    for o in scene.objects.values():
        r = dict(name=o.name, material=mi(o.material), height=o.height, base=o.base,
                 position=o.position, orientation=o.orientation, scale=o.scale, velocity=o.velocity,
                 angular_velocity=o.angular_velocity)
        k = f"scene/object_{len(objs)}"
        if o.footprint is not None:
            arr[k + "_footprint"] = o.footprint
        else:
            arr[k + "_vertices"] = o.vertices
            arr[k + "_faces"] = o.faces.astype(np.int32)
        objs.append(r)
    # the whole triangle mesh with materials and categories, for viewers
    tris, tmat, tkind, _ = scene.triangles()
    tobj = scene.triangle_objects() if len(tris) else np.zeros(0, int)
    cat = np.where(tkind == 0, FACE_WALL, np.where(tkind == 1, FACE_ROOF, FACE_MESH))
    if terrain is not None and len(tris):
        tm = mi(terrain.material)
        zt = terrain.height(tris[..., 0], tris[..., 1])
        cat = np.where((cat == FACE_MESH) & (tmat == tm) & np.all(np.abs(tris[..., 2] - zt) < 1e-6, axis=1),
                       FACE_TERRAIN, cat)
    cat = np.where(tobj >= 0, FACE_OBJECT, cat)
    bidx = np.concatenate([np.full(len(b["tris"]), b["building"] if b.get("obj", -1) < 0 else -1)
                           for b in scene._all_blocks()]) if len(tris) else np.zeros(0, int)
    if len(tris):
        flat = tris.reshape(-1, 3).astype(np.float32)
        verts, inv = np.unique(flat, axis=0, return_inverse=True)
        arr["mesh/vertices"] = verts
        arr["mesh/faces"] = inv.reshape(-1, 3).astype(np.int32)
        arr["mesh/face_material"] = tmat.astype(np.int16)
        arr["mesh/face_kind"] = cat.astype(np.int8)
        arr["mesh/face_building"] = bidx.astype(np.int32)
    man = dict(materials=[material_record(m) for m in mats], ground_material=gi, ground_z=scene.ground_z,
               ground_plane=bool(getattr(scene, "ground_plane", True)), origin=list(scene.origin) if scene.origin is not None else None,
               n_buildings=len(B), n_triangles=int(len(tris)), objects=objs,
               building_names=[b.name for b in B] if any(b.name for b in B) else None,
               building_height_source=[b.height_source for b in B] if any(b.height_source for b in B) else None,
               building_ids=[b.osm_id for b in B] if any(b.osm_id for b in B) else None,
               terrain=None if terrain is None else dict(
                   material=mi(terrain.material), origin=list(terrain.origin) if terrain.origin else None,
                   elevation_at_origin=terrain.elevation_at_origin, source=terrain.source, radius=terrain.radius, curve=terrain.curve,
                   mesh=bool(getattr(scene, "terrain_mesh", True))))
    man["materials"] = [material_record(m) for m in mats]
    if trees is not None:                                  # newer than 9.3.1: earlier versions leave them out
        arr["scene/tree_top"], arr["scene/tree_low"] = trees.top, np.where(np.isfinite(trees.top), trees.low, 0).astype(np.float32)
        man["trees"] = dict(x0=trees.x0, y0=trees.y0, step=trees.step, medium=trees.medium_name)
    return arr, man


def scene_from_arrays(get, man):
    """Rebuild a :class:`~propagon.scene.Scene` from stored arrays (``get(name)``)."""
    from ..objects import SceneObject
    from ..scene import Building, Scene
    from ..terrain import Terrain
    mats = [material_from_record(r) for r in man["materials"]]
    sc = Scene(origin=man.get("origin"), ground_z=man.get("ground_z", 0.0),
               ground_material=mats[man["ground_material"]])
    sc.ground_plane = bool(man.get("ground_plane", True))              # not in files before 9.3.2
    if man.get("n_buildings"):
        xy, st = get("scene/building_xy"), get("scene/building_start").astype(np.intp)
        base, h = get("scene/building_base"), get("scene/building_height")
        wm, rm = get("scene/building_wall_material"), get("scene/building_roof_material")
        names = man.get("building_names") or [""] * len(base)
        src = man.get("building_height_source") or [""] * len(base)
        ids = man.get("building_ids") or [""] * len(base)
        for i in range(len(base)):
            sc.add_building(Building(xy[st[i]:st[i + 1]], float(h[i]), float(base[i]), mats[wm[i]],
                                     mats[rm[i]] if rm[i] != wm[i] else None, name=names[i] or "", osm_id=ids[i] or "",
                                     height_source=src[i] or ""))
    t = man.get("terrain")
    if t is not None:
        from ..materials import MATERIALS
        tm = mats[t["material"]]
        ter = Terrain(get("scene/terrain_x"), get("scene/terrain_y"), get("scene/terrain_z").astype(float),
                      origin=tuple(t["origin"]) if t.get("origin") else None, material=tm.name if MATERIALS.get(tm.name) == tm else tm,
                      elevation_at_origin=t.get("elevation_at_origin", 0.0), source=t.get("source", ""),
                      radius=t.get("radius"), curve=t.get("curve"))              # these and "mesh": not in files before 9.3.2
        ter.add_to(sc, mesh=t.get("mesh", True))
        sc.ground_z = man.get("ground_z", sc.ground_z)
    t = man.get("trees")
    if t is not None:
        from ..treemap import TreeMap
        sc.tree_map = TreeMap(get("scene/tree_top"), get("scene/tree_low"), t["x0"], t["y0"], t["step"], t.get("medium"))
    if man.get("_has_mesh"):
        T, M = get("scene/mesh_triangles"), get("scene/mesh_material")
        for m in np.unique(M):
            sel = T[M == m]
            V = sel.reshape(-1, 3)
            sc.add_mesh(V, np.arange(len(V)).reshape(-1, 3), material=mats[int(m)])
    for j, r in enumerate(man.get("objects") or []):
        k = f"scene/object_{j}"
        kw = dict(name=r["name"], material=mats[r["material"]], height=r["height"], base=r["base"],
                  position=r["position"], orientation=r["orientation"], scale=r["scale"],
                  velocity=r["velocity"], angular_velocity=r["angular_velocity"])
        if man.get("_object_kinds", {}).get(str(j)) == "mesh":
            o = SceneObject(vertices=get(k + "_vertices"), faces=get(k + "_faces"), **kw)
        else:
            o = SceneObject(footprint=get(k + "_footprint"), **kw)
        sc.add_object(o)
    return sc


# --------------------------------------------------------------------------- #
# Paths <-> arrays
# --------------------------------------------------------------------------- #

PATH_FIELDS = ("a", "delay", "dod", "doa", "doppler", "kind", "order", "interactions", "points",
               "faces", "transmissions")


def prune_paths(p, max_paths: int | None = None, threshold_db: float | None = None,
                keep_scattered_power: bool = False):
    """Keep, per receiver, the ``max_paths`` strongest paths and those within
    ``threshold_db`` of the strongest (power of both polarizations), in delay
    order. Returns ``p`` changed in place.

    ``keep_scattered_power`` (for paths drawn per receiver, ``RayTracer(tiles_per_user=...)`` or ``scattering_depth``):
    the kept scattering paths of a receiver are scaled up to the power of all its scattering
    paths, as each drawn path stands for a share of it. When none would be kept, the scattering
    paths together take the place of the weakest kept path if they are stronger than it (their
    strongest one stays, scaled up)."""
    if max_paths is None and threshold_db is None:
        return p
    pw = np.where(p.valid, 0.5 * np.sum(np.abs(p.a) ** 2, axis=(-2, -1)), -1.0)
    keep = p.valid.copy()
    ref = pw.max(1, keepdims=True) if pw.shape[1] else None
    if threshold_db is not None and pw.shape[1]:
        keep &= pw >= ref * 10 ** (-threshold_db / 10)
    if max_paths is not None and pw.shape[1] > max_paths:
        rank = np.argsort(np.argsort(-np.where(keep, pw, -1.0), axis=1), axis=1)
        keep &= rank < max_paths
    if keep_scattered_power and pw.shape[1]:
        from ..raytrace import KIND_SCATTERING
        scat = p.valid & (p.kind == KIND_SCATTERING)
        total = np.where(scat, pw, 0.0).sum(1)
        for r in np.flatnonzero((total > 0) & ~np.any(scat & keep, 1)):
            if threshold_db is not None and total[r] < ref[r, 0] * 10 ** (-threshold_db / 10):
                continue
            kept = np.flatnonzero(keep[r])
            if max_paths is not None and len(kept) >= max_paths:
                weakest = kept[np.argmin(pw[r, kept])]
                if pw[r, weakest] >= total[r]:
                    continue
                keep[r, weakest] = False
            keep[r, np.argmax(np.where(scat[r], pw[r], -1.0))] = True
        held = np.where(scat & keep, pw, 0.0).sum(1)
        gain = np.sqrt(np.divide(total, held, out=np.ones_like(total), where=held > 0))
        p.a = np.where((scat & keep)[..., None, None], p.a * gain[:, None, None, None], p.a).astype(p.a.dtype, copy=False)
    p.valid = keep
    return p


def _draws(rt) -> bool:
    """True for a tracer that draws scattered paths at random: each of them stands for a share of the power."""
    return bool(getattr(rt, "tiles_per_user", None)) or bool(getattr(rt, "use_scattering", False) and getattr(rt, "scattering_depth", 1) > 1)


def _pruning(meta) -> dict:
    """The keyword arguments of :func:`prune_paths` stored in a scenario's ``meta``."""
    got = (meta or {}).get("pruning") or {}
    return dict(max_paths=got.get("max_paths"), threshold_db=got.get("threshold_db"),
                keep_scattered_power=bool(got.get("keep_scattered_power", False)))


def _insert_receiver(p, j, pos, vel):
    """``p`` with an empty receiver inserted at index ``j``."""
    import dataclasses
    kw = {}
    for f in dataclasses.fields(p):
        v = getattr(p, f.name)
        if f.name in ("tx", "fc", "info", "tx_velocity") or v is None:
            kw[f.name] = v
        elif f.name == "rx":
            kw[f.name] = np.insert(v, j, pos, axis=0)
        elif f.name == "rx_velocity":
            kw[f.name] = np.insert(v, j, vel, axis=0)
        else:
            fill = {"valid": False, "kind": -1, "faces": -1, "tiles": -1, "crossings": -1,
                    "points": np.nan, "scatter_phase": 1.0}.get(f.name, 0)
            row = np.full((1,) + v.shape[1:], fill, dtype=v.dtype)
            kw[f.name] = np.concatenate([v[:j], row, v[j:]])
    return type(p)(**kw)


def flatten_paths(paths_list) -> dict:
    """Flat arrays for a list of :class:`Paths`, one per transmitter (all with
    the same receivers)."""
    n_rx = paths_list[0].n_rx if paths_list else 0
    D = max([max(p.points.shape[2], 1) for p in paths_list] + [1])
    chunks = {k: [] for k in PATH_FIELDS}
    counts = []
    for p in paths_list:
        v = p.valid
        counts.append(v.sum(1))
        m = int(v.sum())
        d = p.points.shape[2]
        pts = np.full((m, D, 3), np.nan, np.float32)
        fcs = np.full((m, D), -1, np.int32)
        its = np.zeros((m, D), np.int8)
        pts[:, :d] = p.points[v]
        fcs[:, :d] = p.faces[v]
        if p.interactions is not None:
            its[:, :d] = p.interactions[v]
        chunks["a"].append(p.a[v].astype(np.complex64))
        chunks["delay"].append(p.delay[v].astype(np.float64))
        chunks["dod"].append(p.dod[v].astype(np.float32))
        chunks["doa"].append(p.doa[v].astype(np.float32))
        chunks["doppler"].append((p.doppler[v] if p.doppler is not None else np.zeros(m)).astype(np.float32))
        chunks["kind"].append(p.kind[v].astype(np.int8))
        chunks["order"].append(p.order[v].astype(np.int8))
        chunks["interactions"].append(its)
        chunks["points"].append(pts)
        chunks["faces"].append(fcs)
        chunks["transmissions"].append((p.transmissions[v] if p.transmissions is not None
                                        else np.zeros(m)).astype(np.int8))
    out = {}
    for k, c in chunks.items():
        out[k] = np.concatenate(c) if c else np.zeros(0)
    cnt = np.concatenate(counts) if counts else np.zeros(0, int)
    out["offsets"] = np.r_[0, np.cumsum(cnt)].astype(np.int64)
    out["n_rx"] = np.array(n_rx)
    return out


def merge_flat(flats) -> dict:
    """Join flat path arrays of consecutive (transmitter, receiver block) parts
    in transmitter-major order into one link."""
    D = max(f["points"].shape[1] if f["points"].ndim == 3 else 1 for f in flats)
    out = {}
    for k in PATH_FIELDS:
        parts = []
        for f in flats:
            x = f[k]
            if k in ("points", "faces", "interactions") and x.ndim >= 2 and x.shape[1] < D:
                fill = {"points": np.nan, "faces": -1, "interactions": 0}[k]
                pad = np.full((x.shape[0], D - x.shape[1]) + x.shape[2:], fill, x.dtype)
                x = np.concatenate([x, pad], axis=1)
            parts.append(x)
        out[k] = np.concatenate(parts)
    offs, base = [np.zeros(1, np.int64)], 0
    for f in flats:
        offs.append(f["offsets"][1:] + base)
        base += int(f["offsets"][-1])
    out["offsets"] = np.concatenate(offs)
    return out


def unflatten_paths(flat: dict, tx, rx, fc: float, t: int, rx_index=None, tx_velocity=None, rx_velocity=None):
    """A :class:`Paths` for transmitter ``t`` of a stored link."""
    from ..raytrace import Paths
    rx = np.asarray(rx, float)
    n_rx = len(rx)
    sel = np.arange(n_rx) if rx_index is None else np.atleast_1d(np.asarray(rx_index, int))
    off = np.asarray(flat["offsets"]).astype(np.intp, copy=False)
    lo, hi = off[t * n_rx + sel], off[t * n_rx + sel + 1]
    cnt = hi - lo
    N, P = len(sel), int(cnt.max()) if len(cnt) else 0
    rows = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if N else np.zeros(0, int)
    ridx = np.repeat(np.arange(N), cnt)
    slot = np.arange(len(rows)) - np.repeat(np.r_[0, np.cumsum(cnt)[:-1]], cnt) if N else rows

    def pad(name, fill, dtype=None, shape=()):
        x = flat[name]
        out = np.full((N, P) + (x.shape[1:] if not shape else shape), fill, dtype=dtype or x.dtype)
        if len(rows):
            out[ridx, slot] = x[rows]
        return out

    valid = np.zeros((N, P), bool)
    valid[ridx, slot] = True
    a = pad("a", 0, np.complex128)
    tvel = np.zeros(3) if tx_velocity is None else np.asarray(tx_velocity, float)
    rvel = None if rx_velocity is None else np.asarray(rx_velocity, float)[sel]
    return Paths(tx=np.asarray(tx, float), rx=rx[sel], fc=float(fc), a=a, delay=pad("delay", 0.0, np.float64),
                 dod=pad("dod", 0.0, np.float64), doa=pad("doa", 0.0, np.float64), kind=pad("kind", -1, np.int64),
                 order=pad("order", 0, np.int64), points=pad("points", np.nan, np.float64),
                 faces=pad("faces", -1, np.int64), valid=valid, info={"from_scenario": True},
                 interactions=pad("interactions", 0, np.int64), transmissions=pad("transmissions", 0, np.int64),
                 doppler=pad("doppler", 0.0, np.float64), tx_velocity=tvel,
                 rx_velocity=rvel if rvel is not None else np.zeros((N, 3)))


# --------------------------------------------------------------------------- #
# The scenario
# --------------------------------------------------------------------------- #

class Scenario:
    """A ray-traced scenario: scene, devices and paths at one or more carriers.

    Make one with :func:`propagon.atlas.trace_scenario` (or
    :func:`propagon.atlas.city_scenario`, which also fetches the map), save it
    with :meth:`save`, open it with :func:`propagon.atlas.load`.

    >>> sc = atlas.load("chicago-loop.pgs")
    >>> p = sc.paths("bs", "grid", 28e9)      # a propagon.Paths for the first BS
    >>> ch = p.to_channel(tx_array=..., rx_index=[0, 1, 2])
    """

    def __init__(self, name: str, meta: dict | None = None):
        self.name = _key(name)
        self.meta = dict(meta or {})
        self.tx_sets: dict[str, DeviceSet] = {}
        self.rx_sets: dict[str, DeviceSet] = {}
        self.links: list[dict] = []          # tx_set, rx_set, fc, key, n_paths
        self.tracer: dict = {}               # RayTracer settings
        self._arrays: dict = {}              # in-memory arrays (new or loaded)
        self._scene_man: dict | None = None
        self._scene = None
        self._zip = None                     # lazy reader of a file
        self._path = None
        self._checksums: dict = {}

    # ---------------------------------------------------------------- devices
    def add_transmitters(self, name, positions, kind="bs", **kw) -> DeviceSet:
        s = positions if isinstance(positions, DeviceSet) else DeviceSet(name, positions, kind, **kw)
        s.name = _key(name)
        self.tx_sets[s.name] = s
        return s

    def add_receivers(self, name, positions, kind="ue", **kw) -> DeviceSet:
        s = positions if isinstance(positions, DeviceSet) else DeviceSet(name, positions, kind, **kw)
        s.name = _key(name)
        self.rx_sets[s.name] = s
        return s

    def device_set(self, name) -> DeviceSet:
        if name in self.tx_sets:
            return self.tx_sets[name]
        if name in self.rx_sets:
            return self.rx_sets[name]
        raise KeyError(f"no device set {name!r}; have {list(self.tx_sets) + list(self.rx_sets)}")

    # ---------------------------------------------------------------- scene
    def set_scene(self, scene):
        arr, man = scene_arrays(scene)
        for k in [k for k in self._arrays if k.startswith(("scene/", "mesh/"))]:
            del self._arrays[k]
        self._arrays.update(arr)
        man["_has_mesh"] = "scene/mesh_triangles" in arr
        man["_object_kinds"] = {str(j): ("mesh" if f"scene/object_{j}_vertices" in arr else "prism")
                                for j in range(len(man["objects"]))}
        self._scene_man = man
        self._scene = scene
        if scene.origin is not None:
            self.meta.setdefault("origin", list(scene.origin))

    def scene(self):
        """The :class:`~propagon.scene.Scene` (rebuilt from the file on first use)."""
        if self._scene is None:
            if self._scene_man is None:
                raise ValueError("this scenario has no scene")
            self._scene = scene_from_arrays(self.array, self._scene_man)
        return self._scene

    @property
    def materials(self) -> list[str]:
        return [m["name"] for m in (self._scene_man or {}).get("materials", [])]

    def mesh(self) -> dict:
        """The full triangle mesh: ``vertices (V, 3)``, ``faces (F, 3)``,
        ``material (F,)`` index into :attr:`materials`, ``kind (F,)`` (0 wall,
        1 roof, 2 mesh, 3 terrain, 4 object) and ``building (F,)``."""
        if "mesh/vertices" not in self._names():
            return dict(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), int), material=np.zeros(0, int),
                        kind=np.zeros(0, int), building=np.zeros(0, int))
        return dict(vertices=self.array("mesh/vertices"), faces=self.array("mesh/faces"),
                    material=self.array("mesh/face_material"), kind=self.array("mesh/face_kind"),
                    building=self.array("mesh/face_building"))

    def make_tracer(self, **override):
        """A :class:`~propagon.RayTracer` on :meth:`scene` with the stored settings."""
        from ..raytrace import RayTracer
        kw = _tracer_kwargs(self.tracer)
        kw.update(override)
        return RayTracer(self.scene(), **kw)

    # ---------------------------------------------------------------- paths
    @property
    def carriers(self) -> list[float]:
        return sorted({float(l["fc"]) for l in self.links})

    def _link(self, tx_set, rx_set, fc):
        for l in self.links:
            if l["tx_set"] == tx_set and l["rx_set"] == rx_set and abs(l["fc"] - float(fc)) <= 1e-6 * float(fc):
                return l
        have = ", ".join(f"{l['tx_set']}->{l['rx_set']} @ {fc_key(l['fc'])}" for l in self.links)
        raise KeyError(f"no link {tx_set}->{rx_set} at {fc_key(fc)}; stored: {have}")

    def add_paths(self, tx_set: str, rx_set: str, fc: float, paths_list, tracer=None):
        """Store traced paths: one :class:`Paths` per transmitter of ``tx_set``,
        each to every receiver of ``rx_set``."""
        tx, rx = self.device_set(tx_set), self.device_set(rx_set)
        if len(paths_list) != len(tx):
            raise ValueError(f"{tx_set} has {len(tx)} transmitters but {len(paths_list)} Paths were given")
        for p in paths_list:
            if p.n_rx != len(rx):
                raise ValueError(f"{rx_set} has {len(rx)} receivers but a Paths has {p.n_rx}")
        self.add_flat(tx_set, rx_set, fc, flatten_paths(paths_list))
        if tracer is not None and not self.tracer:
            self.tracer = tracer_settings(tracer)

    def add_flat(self, tx_set: str, rx_set: str, fc: float, flat: dict):
        """Store a link given as flat path arrays (see the module notes)."""
        tx, rx = self.device_set(tx_set), self.device_set(rx_set)
        if len(flat["offsets"]) != len(tx) * len(rx) + 1:
            raise ValueError("offsets do not match the transmitter and receiver sets")
        key = f"paths/{tx.name}/{rx.name}/{fc_key(fc)}"
        for k in PATH_FIELDS + ("offsets",):
            self._arrays[f"{key}/{k}"] = flat[k]
        self.links = [l for l in self.links if l["key"] != key]
        self.links.append(dict(tx_set=tx.name, rx_set=rx.name, fc=float(fc), key=key,
                               n_paths=int(flat["offsets"][-1]), max_interactions=int(flat["points"].shape[1])
                               if flat["points"].ndim == 3 else 0))

    def link_arrays(self, tx_set, rx_set, fc) -> dict:
        """The flat path arrays of one link (see the module notes)."""
        l = self._link(tx_set, rx_set, fc)
        out = {k: self.array(f"{l['key']}/{k}") for k in PATH_FIELDS + ("offsets",)}
        out["offsets"] = out["offsets"].astype(np.intp, copy=False)     # 32-bit platforms (browser)
        return out

    def paths(self, tx_set: str, rx_set: str, fc: float, tx_index: int = 0, rx_index=None):
        """Stored paths of transmitter ``tx_index`` of ``tx_set`` to the receivers
        of ``rx_set`` (all, or ``rx_index``) at carrier ``fc``, as a
        :class:`propagon.raytrace.Paths`."""
        tx, rx = self.device_set(tx_set), self.device_set(rx_set)
        flat = self.link_arrays(tx_set, rx_set, fc)
        return unflatten_paths(flat, tx.positions[tx_index], rx.positions, fc, int(tx_index), rx_index,
                               tx.velocities[tx_index], rx.velocities)

    def retrace(self, fc, tx_set: str | None = None, rx_set: str | None = None, **tracer_override):
        """Trace (again) with the stored scene and settings, at any carrier or a list of
        carriers (traced together, sharing the geometry), and store the result. Without
        sets, every stored pair is traced. Settings in ``tracer_override`` become those of
        the scenario when all of its links are traced again; a warning tells when some
        links keep paths of the old settings."""
        pairs = sorted({(l["tx_set"], l["rx_set"]) for l in self.links}) if tx_set is None else [(tx_set, rx_set)]
        rt = self.make_tracer(**tracer_override)
        prune = _pruning(self.meta)
        if _draws(rt) and self.meta.get("pruning"):
            prune["keep_scattered_power"] = True                # as trace_scenario
        fcs = [float(f) for f in np.atleast_1d(np.asarray(fc, float))]
        # the same tracing as trace_scenario: no self links within one set, same pruning, same groups of receivers
        got = {(ts, rs): _trace_pair(self, rt, ts, rs, fcs, prune, int(self.meta.get("rx_chunk") or 500)) for ts, rs in pairs}
        if tracer_override:
            old = [l for l in self.links if (l["tx_set"], l["rx_set"]) not in got or not np.isclose(l["fc"], fcs, rtol=1e-6, atol=0).any()]
            if old:
                import warnings
                warnings.warn(f"{len(old)} links keep the paths of the settings before: the scenario still names those", stacklevel=2)
            else:
                self.tracer = tracer_settings(rt)
                if prune["keep_scattered_power"]:
                    self.meta["pruning"]["keep_scattered_power"] = True
        for f in fcs:                                    # links stored in the order of one carrier at a time
            for ts, rs in pairs:
                self.add_flat(ts, rs, f, got[ts, rs][f])
        return self

    def set_object_velocities(self, velocities: dict):
        """New velocities (m/s) of scene objects by name, for example ``{"car": (0, 14, 0)}``.
        The paths stay and their Doppler shifts follow, as in a new trace. Changes this
        scenario and returns it."""
        from ..raytrace import path_doppler
        objects = self.scene().objects
        missing = sorted(set(velocities) - set(objects))
        if missing:
            raise KeyError(f"no scene object {', '.join(missing)}; this scene has: {', '.join(objects) or 'none'}")
        before = [o.copy() for o in objects.values()]
        for name, v in velocities.items():
            objects[name].velocity = v
        zero = np.zeros(3)
        for l in self.links:
            change = []
            for t in range(len(self.device_set(l["tx_set"]))):
                p = self.paths(l["tx_set"], l["rx_set"], l["fc"], t)
                old, new = (path_doppler(p.tx, p.points, p.interactions, p.dod, p.doa, p.valid, p.fc, zero, zero, objs)
                            for objs in (before, objects.values()))
                change.append((new - old)[p.valid])
            key = l["key"] + "/doppler"
            self._arrays[key] = (self.array(key) + np.concatenate(change)).astype(np.float32)
        self.set_scene(self.scene())
        return self

    def objects_at(self, points, tol: float = 5e-3) -> list[str]:
        """What lies at ``points (N, 3)``, such as the points where a path meets the scene:
        the name of a scene object, the name of a building or ``"building 3"`` (its index),
        ``"mesh"``, ``"terrain"``, ``"ground"``, or ``""`` for a point in the air. ``tol`` in metres."""
        from ..raytrace import _on_triangles
        scene, points = self.scene(), np.asarray(points, float).reshape(-1, 3)
        terrain, names = getattr(scene, "terrain", None), np.full(len(points), "", object)
        if terrain is not None:
            names[np.abs(points[:, 2] - terrain.height(points[:, 0], points[:, 1])) <= tol] = "terrain"
        else:
            names[np.abs(points[:, 2] - scene.ground_z) <= tol] = "ground"
        objects = list(scene.objects)
        for block in scene._all_blocks():
            corners = block["tris"].reshape(-1, 3)
            near = np.nonzero(np.all((points >= corners.min(0) - tol) & (points <= corners.max(0) + tol), axis=1))[0]
            hit = near[_on_triangles(points[near], block["tris"], tol)]
            if block.get("obj", -1) >= 0:
                names[hit] = objects[block["obj"]]
            elif block["building"] >= 0:
                names[hit] = scene.buildings[block["building"]].name or f"building {block['building']}"
            else:
                names[hit[names[hit] == ""]] = "mesh"
        return names.tolist()

    # ---------------------------------------------------------------- summary
    def summary(self) -> dict:
        s = dict(name=self.name, carriers_ghz=[c / 1e9 for c in self.carriers],
                 tx_sets={k: len(v) for k, v in self.tx_sets.items()},
                 rx_sets={k: len(v) for k, v in self.rx_sets.items()},
                 n_links=len(self.links), n_paths=int(sum(l["n_paths"] for l in self.links)))
        if self._scene_man:
            s.update(n_buildings=self._scene_man["n_buildings"], n_triangles=self._scene_man["n_triangles"],
                     materials=self.materials)
        for k in ("city", "country", "environment", "bbox"):
            if k in self.meta:
                s[k] = self.meta[k]
        return s

    def scene_stats(self) -> dict:
        """Buildings of the scene in numbers: count, heights (m), footprint areas (m2),
        volume (m3), the share of the ground they cover inside their bounding box, and
        the relief of the terrain (m)."""
        scene = self.scene()
        if scene is None:
            raise ValueError("this scenario holds no scene")
        out = dict(n_buildings=scene.n_buildings, n_triangles=scene.n_triangles, n_objects=len(scene.objects))
        if scene.buildings:
            h = np.array([b.height for b in scene.buildings])
            a = np.abs([b.area for b in scene.buildings])
            xy = np.concatenate([b.footprint for b in scene.buildings])
            span = np.ptp(xy, axis=0)
            stat = lambda x: dict(min=float(x.min()), median=float(np.median(x)), mean=float(x.mean()), max=float(x.max()))  # noqa: E731
            out.update(height_m=stat(h), footprint_m2=stat(a), volume_m3=float(a @ h), size_m=span.tolist(),
                       built_up_share=float(a.sum() / span.prod()))
        if getattr(scene, "terrain", None) is not None:
            z = np.asarray(scene.terrain.z)
            out["terrain_relief_m"] = float(np.nanmax(z) - np.nanmin(z))
        return out

    def __repr__(self):
        s = self.summary()
        return (f"Scenario({s['name']!r}, {s.get('n_buildings', 0)} buildings, carriers {s['carriers_ghz']} GHz, "
                f"tx {s['tx_sets']}, rx {s['rx_sets']}, {s['n_paths']} paths)")

    # ---------------------------------------------------------------- arrays / io
    def _names(self) -> set:
        n = set(self._arrays)
        if self._zip is not None:
            n |= {m[:-4] for m in self._zip.namelist() if m.endswith(".npy")}
        return n

    def array(self, name: str) -> np.ndarray:
        if name in self._arrays:
            return self._arrays[name]
        if self._zip is None:
            raise KeyError(name)
        with self._zip.open(name + ".npy") as f:
            data = f.read()
        if self._checksums.get(name) and hashlib.sha256(data).hexdigest() != self._checksums[name]:
            raise IOError(f"{self._path}: checksum mismatch in {name} (damaged file)")
        a = np.lib.format.read_array(io.BytesIO(data), allow_pickle=False)
        self._arrays[name] = a
        return a

    def manifest(self) -> dict:
        from .. import __version__
        m = dict(format=FORMAT_NAME, format_version=FORMAT_VERSION, name=self.name,
                 created_by=f"propagon {__version__}",
                 created=self.meta.get("created") or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        m["meta"] = {k: v for k, v in self.meta.items() if k != "created"}
        m["scene"] = self._scene_man
        m["tx_sets"] = [s.record() for s in self.tx_sets.values()]
        m["rx_sets"] = [s.record() for s in self.rx_sets.values()]
        m["links"] = self.links
        m["carriers"] = self.carriers
        m["tracer"] = self.tracer
        return m

    def _device_arrays(self):
        out = {}
        for role, sets in (("tx", self.tx_sets), ("rx", self.rx_sets)):
            for s in sets.values():
                k = f"devices/{role}/{s.name}"
                out[k + "/positions"] = s.positions
                out[k + "/orientations"] = s.orientations
                out[k + "/velocities"] = s.velocities
                if s.grid is not None and s.grid.get("index") is not None:
                    out[k + "/grid_index"] = np.asarray(s.grid["index"], np.int64)
                if s.times is not None:
                    out[k + "/times"] = s.times
        return out

    def save(self, path) -> str:
        """Write the scenario file (``.pgs``: a ZIP of ``manifest.json`` and
        ``.npy`` arrays). Returns the path."""
        path = os.fspath(path)
        if not os.path.splitext(path)[1]:
            path += SUFFIX
        arrays = {}
        for n in sorted(self._names()):
            if n.startswith("devices/"):
                continue
            arrays[n] = self.array(n)
        arrays.update(self._device_arrays())
        checks = {}
        tmp = path + ".part"
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for n, info, check, data in _packed(arrays):
                checks[n] = check
                _add_packed(z, info, data)
            man = self.manifest()
            man["checksums"] = checks
            z.writestr("manifest.json", json.dumps(man, indent=1, default=_json_default))
        os.replace(tmp, path)
        return path

    @classmethod
    def open(cls, path, verify: bool = True) -> Scenario:
        path = os.fspath(path)
        z = zipfile.ZipFile(path)
        man = json.loads(z.read("manifest.json"))
        if man.get("format") != FORMAT_NAME:
            raise ValueError(f"{path} is not a Propagon scenario file")
        if int(man.get("format_version", 0)) > FORMAT_VERSION:
            raise ValueError(f"{path} uses scenario format {man['format_version']}; "
                             f"this Propagon reads up to {FORMAT_VERSION}: upgrade Propagon")
        sc = cls(man["name"], dict(man.get("meta", {}), created=man.get("created")))
        sc._zip, sc._path = z, path
        sc._checksums = man.get("checksums", {}) if verify else {}
        sc._scene_man = man.get("scene")
        sc.tracer = man.get("tracer", {})
        sc.links = man.get("links", [])
        sc.created_by = man.get("created_by")
        for role, sets, store in (("tx", man.get("tx_sets", []), sc.tx_sets),
                                  ("rx", man.get("rx_sets", []), sc.rx_sets)):
            for r in sets:
                k = f"devices/{role}/{r['name']}"
                g = r.get("grid")
                names = sc._names()
                if g is not None and k + "/grid_index" in names:
                    g = dict(g, index=sc.array(k + "/grid_index").astype(np.intp))
                store[r["name"]] = DeviceSet(r["name"], sc.array(k + "/positions"), r.get("kind", "ue"),
                                             sc.array(k + "/orientations"), sc.array(k + "/velocities"), g,
                                             sc.array(k + "/times") if k + "/times" in names else None,
                                             r.get("info", {}))
        return sc

    def verify(self) -> bool:
        """Read every array and check its checksum (raises on a damaged file)."""
        for n in list(self._checksums):
            self._arrays.pop(n, None)
            self.array(n)
        return True

    def close(self):
        if self._zip is not None:
            for n in self._names():
                if n not in self._arrays:
                    self.array(n)
            self._zip.close()
            self._zip = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        if self._zip is not None:
            self._zip.close()
            self._zip = None


def _pack_array(item):
    """One array as a compressed member of a ZIP file: name, its record, SHA-256 and the compressed bytes."""
    n, a = item
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.ascontiguousarray(a), allow_pickle=False)
    data = buf.getbuffer()
    info = zipfile.ZipInfo(n + ".npy", date_time=time.localtime(time.time())[:6])
    info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o600 << 16
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    packed = c.compress(data) + c.flush()
    info.CRC, info.file_size, info.compress_size = zlib.crc32(data), len(data), len(packed)
    return n, info, hashlib.sha256(data).hexdigest(), packed


def _packed(arrays: dict):
    """:func:`_pack_array` of every array in order, on several cores: compressing the paths of a
    city takes longer than tracing them. A few arrays at a time bound the memory; in the browser,
    which has no threads, one after the other."""
    items, n = list(arrays.items()), min(8, os.cpu_count() or 1)
    if n > 1 and sys.platform != "emscripten" and sum(np.asarray(a).nbytes for a in arrays.values()) > 1_000_000:
        with ThreadPoolExecutor(n) as pool:
            waiting = collections.deque()
            for it in items:
                waiting.append(pool.submit(_pack_array, it))
                if len(waiting) >= 2 * n:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()
    else:
        yield from map(_pack_array, items)


def _add_packed(z: zipfile.ZipFile, info: zipfile.ZipInfo, data: bytes):
    """Append an already compressed member to an open ZIP file (``zipfile`` only takes uncompressed ones)."""
    z.fp.seek(z.start_dir)
    info.header_offset = z.fp.tell()
    z.fp.write(info.FileHeader())
    z.fp.write(data)
    z.start_dir = z.fp.tell()
    z.filelist.append(info)
    z.NameToInfo[info.filename] = info
    z._didModify = True


def load(path, verify: bool = True) -> Scenario:
    """Open a scenario file (arrays are read when first used), a library
    scenario by name (2.14: downloaded once into the cache, see
    :func:`propagon.atlas.search`; a place that several libraries hold opens
    from the newest, ``"atlas-2/havana"`` from the one named), or a community
    place, ``community/<name>`` (from its uploader's Zenodo record, see
    :mod:`propagon.atlas.community`)."""
    from . import community, library
    if community.is_community_name(path):
        path = community.download(str(path))
    elif library.is_library_name(path):
        path = library.download(str(path))
    return Scenario.open(path, verify=verify)


def trace_scenario(name: str, scene, transmitters: dict, receivers: dict, carriers, tracer=None,
                   pairs=None, meta: dict | None = None, progress=None, max_paths: int | None = None,
                   threshold_db: float | None = None, rx_chunk: int = 500, **tracer_kw) -> Scenario:
    """Trace a scene and package it as a :class:`Scenario`.

    ``transmitters`` / ``receivers``: ``{set name: positions (n, 3) or
    DeviceSet}``. ``carriers``: one or more frequencies (Hz). ``tracer``: a
    :class:`~propagon.RayTracer` on ``scene`` or ``None`` to build one from
    ``tracer_kw``. ``pairs``: list of ``(tx set, rx set)`` to trace (default
    every transmitter set to every receiver set; add ``("bs", "bs")`` with the
    BS set also among the receivers for base-station to base-station paths).
    ``max_paths`` / ``threshold_db`` keep only the strongest paths per link
    (see :func:`prune_paths`; recorded in the manifest). With tiles drawn for each
    receiver (``tiles_per_user``, ``scattering_depth``), pruning keeps the scattered power. Receivers are traced
    ``rx_chunk`` at a time to bound memory, each group for all ``carriers`` at once: the
    geometry is the same at every carrier, so its answers are kept between them. A wall that
    reflects towards one receiver of a group is also tried together with the ground for the
    others, so the paths of a receiver can depend on its group: ``rx_chunk`` is recorded in the
    manifest (``meta["rx_chunk"]``, 9.3.1), and the file check traces receivers again in theirs.
    ``progress(i, n, text)`` is called after each trace."""
    from ..raytrace import RayTracer
    sc = Scenario(name, meta)
    rt = tracer or RayTracer(scene, **tracer_kw)
    sc.meta["rx_chunk"] = int(rx_chunk)             # the groups: the check of the file traces them so (9.3.1)
    if max_paths is not None or threshold_db is not None:
        sc.meta["pruning"] = dict(max_paths=max_paths, threshold_db=threshold_db)
        if _draws(rt):
            sc.meta["pruning"]["keep_scattered_power"] = True
    sc.set_scene(scene)
    for k, v in transmitters.items():
        sc.add_transmitters(k, v) if not isinstance(v, DeviceSet) else sc.add_transmitters(k, v)
    for k, v in receivers.items():
        sc.add_receivers(k, v) if not isinstance(v, DeviceSet) else sc.add_receivers(k, v)
    sc.tracer = tracer_settings(rt)
    pairs = pairs or [(t, r) for t in sc.tx_sets for r in sc.rx_sets]
    fcs = [float(f) for f in np.atleast_1d(np.asarray(carriers, float))]
    n_total = len(fcs) * sum(len(sc.device_set(t)) for t, _ in pairs)
    i = 0
    prune = _pruning(sc.meta)
    flats = {}
    for ts, rs in pairs:
        def step(j, fc, ts=ts, rs=rs):
            nonlocal i
            i += 1
            if progress:
                progress(i, n_total, f"{ts}[{j}] -> {rs} at {fc_key(fc)}")
        flats[ts, rs] = _trace_pair(sc, rt, ts, rs, fcs, prune, rx_chunk, step)
    for fc in fcs:                                   # stored in the order of 9.1: carrier, then pair
        for ts, rs in pairs:
            sc.add_flat(ts, rs, fc, flats[ts, rs][fc])
    return sc


def _trace_pair(sc, rt, ts, rs, fcs, prune=None, rx_chunk=500, step=None):
    """Flat paths from every device of set ``ts`` to every device of set ``rs``, ``{carrier: flat}``.

    Each transmitter and group of receivers is traced at all carriers ``fcs`` in turn, with the
    answers of the geometry queries kept between them (as :meth:`~propagon.RayTracer.trace_band`
    does within a band): the paths are the same as tracing each carrier on its own."""
    from ..wideband import _Memo
    tx, rx = sc.device_set(ts), sc.device_set(rs)
    prune = prune or {}
    flats = {fc: [] for fc in fcs}
    before = rt._memo
    for j in range(len(tx)):
        memo = _Memo()                                   # what depends on the transmitter alone is kept for all groups
        for lo in range(0, max(len(rx), 1), rx_chunk):
            sel = np.arange(lo, min(lo + rx_chunk, len(rx)))
            me = sel[sel == j] if ts == rs else sel[:0]
            others = sel[sel != j] if ts == rs else sel
            if before is None and (len(fcs) > 1 or len(rx) > rx_chunk):
                memo.next_receivers()
                rt._memo = memo
            try:
                for fc in fcs:
                    # BS-BS: no self link (it would be a zero-length path)
                    q = rt.trace(tx.positions[j], rx.positions[others], fc, tx_velocity=tx.velocities[j],
                                 rx_velocity=rx.velocities[others])
                    if len(me):
                        q = _insert_receiver(q, int(np.searchsorted(others, j)), rx.positions[j], rx.velocities[j])
                    flats[fc].append(flatten_paths([prune_paths(q, **prune)]))
            finally:
                rt._memo = before
        if step:
            for fc in fcs:
                step(j, fc)
    return {fc: merge_flat(v) for fc, v in flats.items()}
