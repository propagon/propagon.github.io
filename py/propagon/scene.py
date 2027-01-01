"""Site-specific 3D scenes: buildings from OpenStreetMap, user meshes, materials.

A :class:`Scene` holds triangles grouped into blocks (one block per building,
or spatial groups of a user mesh), each block with an axis-aligned bounding
box and every triangle with a material and a surface kind (wall, roof, mesh).
It answers the geometric questions a site-specific channel needs:

* line of sight between points (:meth:`Scene.is_los`, :meth:`Scene.los_map`),
  vectorised with a bounding-box pre-filter and a Moller-Trumbore triangle test;
* ray casting (:meth:`Scene.cast`), the building block for the ray tracer;
* whether a point is inside a building (:meth:`Scene.inside`) and how deep.

Scenes come from OpenStreetMap (:func:`from_osm` for ``.osm`` XML or Overpass
JSON, :func:`fetch_osm` to download around a coordinate), from meshes
(:func:`from_mesh` for OBJ and PLY), or from :func:`city_grid`. Coordinates
are local east-north-up metres around an origin (latitude, longitude).
``Simulation(scene=...)`` uses the scene for the LOS state and for indoor
users. Large areas: :func:`fetch_osm_bbox` downloads any lat/lon box as
cached tiles; :func:`fetch_overture` reads Overture Maps buildings (worldwide,
with lidar heights where available) and :func:`from_geojson` builds a scene from
GeoJSON footprints. Map data: (c) OpenStreetMap contributors, ODbL; Overture
Maps Foundation buildings, ODbL (see :data:`ATTRIBUTION`).
"""
from __future__ import annotations

import bz2
import gzip
import json
import math
import re
import struct
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .materials import Material, get_material

EARTH_RADIUS = 6378137.0
_WGS84_E2 = 6.69437999014e-3


# --------------------------------------------------------------------------- #
# Projection
# --------------------------------------------------------------------------- #


def enu_from_latlon(lat, lon, origin):
    """Local east/north metres around ``origin = (lat0, lon0)`` (tangent-plane
    approximation on the WGS84 ellipsoid; < 1 cm error over 1 km)."""
    lat0, lon0 = origin
    p0 = math.radians(lat0)
    s = math.sin(p0)
    rn = EARTH_RADIUS / math.sqrt(1 - _WGS84_E2 * s * s)              # prime vertical
    rm = rn * (1 - _WGS84_E2) / (1 - _WGS84_E2 * s * s)               # meridian
    x = np.radians(np.asarray(lon, dtype=float) - lon0) * rn * math.cos(p0)
    y = np.radians(np.asarray(lat, dtype=float) - lat0) * rm
    return x, y


def latlon_from_enu(x, y, origin):
    """Latitude and longitude (degrees) of local east-north offsets ``x``, ``y`` (m) from ``origin = (lat, lon)`` on the WGS 84 ellipsoid; the inverse of :func:`enu_from_latlon`."""
    lat0, lon0 = origin
    p0 = math.radians(lat0)
    s = math.sin(p0)
    rn = EARTH_RADIUS / math.sqrt(1 - _WGS84_E2 * s * s)
    rm = rn * (1 - _WGS84_E2) / (1 - _WGS84_E2 * s * s)
    return (lat0 + np.degrees(np.asarray(y) / rm),
            lon0 + np.degrees(np.asarray(x) / (rn * math.cos(p0))))


# --------------------------------------------------------------------------- #
# Polygons
# --------------------------------------------------------------------------- #


def _signed_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def clean_polygon(p, tol=1e-6):
    """Drop the closing vertex and repeated/collinear vertices; make it counter-clockwise."""
    p = np.asarray(p, dtype=float)[:, :2]
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    keep = [0] + [i for i in range(1, len(p)) if np.hypot(*(p[i] - p[i - 1])) > tol]
    p = p[keep]
    if len(p) > 2 and np.hypot(*(p[0] - p[-1])) <= tol:
        p = p[:-1]
    changed = True
    while changed and len(p) > 3:
        changed = False
        for i in range(len(p)):
            a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
            if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) <= tol * tol:
                p = np.delete(p, i, axis=0)
                changed = True
                break
    if len(p) >= 3 and _signed_area(p) < 0:
        p = p[::-1]
    return p


def triangulate(poly):
    """Ear-clipping triangulation of a simple counter-clockwise polygon. Returns
    index triples."""
    n = len(poly)
    idx = list(range(n))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        return cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0

    guard = 0
    while len(idx) > 3 and guard < 10 * n * n:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if cross(a, b, c) <= 0:
                continue
            if any(inside(poly[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:  # not simple: fall back to a fan
            break
    for k in range(1, len(idx) - 1):
        tris.append((idx[0], idx[k], idx[k + 1]))
    return tris


def polygon_faces(v, ids) -> list:
    """Triangles of the polygon with the corners ``v[ids]`` in 3D, keeping its
    winding. A polygon with a notch, such as a wall around a door, keeps it."""
    n = len(ids)
    if n > 3:
        p = [tuple(map(float, v[i])) for i in ids]
        o = p[0]
        q = [(x - o[0], y - o[1], z - o[2]) for x, y, z in p]
        normal = [0.0, 0.0, 0.0]                                 # Newell's
        for (x0, y0, z0), (x1, y1, z1) in zip(q, q[1:] + q[:1]):
            normal[0] += y0 * z1 - z0 * y1
            normal[1] += z0 * x1 - x0 * z1
            normal[2] += x0 * y1 - y0 * x1
        k = max(range(3), key=lambda i: abs(normal[i]))
        a, b = ((1, 2), (2, 0), (0, 1))[k]
        if normal[k] < 0:
            a, b = b, a
        flat = [(x[a], x[b]) for x in q]
        turns = [(q1[0] - q0[0]) * (q2[1] - q1[1]) - (q1[1] - q0[1]) * (q2[0] - q1[0])
                 for q0, q1, q2 in zip(flat, flat[1:] + flat[:1], flat[2:] + flat[:2])]
        if min(turns) < -1e-9 * abs(normal[k]):
            return [[ids[i] for i in t] for t in triangulate(flat)]
    return [[ids[0], ids[k], ids[k + 1]] for k in range(1, n - 1)]


def points_in_polygon(pts, poly):
    """Even-odd rule, vectorised over points ``(N, 2)``."""
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x1, y1 = poly[:, 0][None], poly[:, 1][None]
    x2, y2 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return np.count_nonzero(cross, axis=1) % 2 == 1


# --------------------------------------------------------------------------- #
# Scene
# --------------------------------------------------------------------------- #


@dataclass
class Building:
    """An extruded footprint: ``footprint`` (N, 2) in local metres, walls from
    ``base`` to ``base + height``, a flat roof."""

    footprint: np.ndarray
    height: float = 10.0
    base: float = 0.0
    material: str | Material = "concrete"
    roof_material: str | Material | None = None
    name: str = ""
    osm_id: str = ""
    tags: dict = field(default_factory=dict)
    height_source: str = ""              # "height" or "levels" of the map, "assumed" (``default_height``), "" unknown

    def __post_init__(self):
        self.footprint = clean_polygon(self.footprint)
        if len(self.footprint) < 3:
            raise ValueError("a building footprint needs at least 3 distinct vertices")
        self.height = float(self.height)
        self.base = float(self.base)

    @property
    def assumed_height(self) -> bool:
        """True when the map has no height for the building and ``default_height`` was used."""
        return self.height_source == "assumed"

    @property
    def top(self):
        return self.base + self.height

    @property
    def area(self):
        return _signed_area(self.footprint)

    def triangles(self):
        """Wall and roof triangles ``(K, 3, 3)`` and kinds (0 wall, 1 roof)."""
        p = self.footprint
        q = np.roll(p, -1, axis=0)
        z0, z1 = self.base, self.top
        n = len(p)
        a = np.c_[p, np.full(n, z0)]
        b = np.c_[q, np.full(n, z0)]
        c = np.c_[q, np.full(n, z1)]
        d = np.c_[p, np.full(n, z1)]
        walls = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
        roof = np.array([[[*p[i], z1], [*p[j], z1], [*p[k], z1]] for i, j, k in triangulate(p)])
        tris = np.concatenate([walls, roof]) if len(roof) else walls
        kinds = np.r_[np.zeros(len(walls), int), np.ones(len(roof), int)]
        return tris, kinds

    def underside(self):
        """Triangles ``(K, 3, 3)`` of the bottom, facing down. The scene adds them to
        buildings and objects that hang in the air."""
        p = self.footprint
        return np.array([[[*p[i], self.base], [*p[k], self.base], [*p[j], self.base]] for i, j, k in triangulate(p)]).reshape(-1, 3, 3)


class Scene:
    """A 3D environment made of triangles grouped in blocks with bounding boxes.

    Build it with :meth:`add_building`, :meth:`add_mesh`, :func:`from_osm`,
    :func:`fetch_osm`, :func:`from_mesh` or :func:`city_grid`.
    """

    def __init__(self, origin=None, ground_z: float = 0.0, ground_material="medium-dry-ground"):
        self.origin = tuple(origin) if origin is not None else None
        self.ground_z = float(ground_z)
        self.ground_material = get_material(ground_material)
        self.ground_plane = True             # False: no ground plane (e.g. a scene file with its own ground mesh)
        self.buildings: list[Building] = []
        self.materials: list[Material] = []
        self._mat_index: dict[str, list] = {}   # name -> [(material as given, index)]
        self._blocks: list[dict] = []        # tris, kinds, mats, building index (-1 for mesh)
        self._packed = None
        self.terrain = None                  # a propagon.terrain.Terrain once added
        self.terrain_mesh = True             # its triangles are in the scene too (8.0)
        self.objects: dict = {}              # name -> propagon.objects.SceneObject (2.6)
        self.pillars: dict = {}              # name -> propagon.fullwave.creeping.Pillar (7.3)
        self.volumes: dict = {}              # name -> propagon.volumes.Volume (7.5)
        self.bodies: dict = {}               # name -> propagon.bodies.Body (7.7)
        self.tree_map = None                 # propagon.treemap.TreeMap: the trees of a town
        self._version = 0                    # bumped on every geometry change
        self._static_version = 0             # bumped when anything but the movable objects changes (6.0)
        self._obj_blocks = None
        self._floor_blocks = None            # undersides of raised buildings

    # ------------------------------------------------------------------ #
    def _mat(self, m) -> int:
        m = get_material(m)
        known = self._mat_index.setdefault(m.name, [])
        for given, i in known:               # as it was given: calibration may have changed the scene's own copy since
            if given is m or given == m:
                return i
        known.append((m, len(self.materials)))
        self.materials.append(m)
        return known[-1][1]

    def add_building(self, footprint, height=10.0, base=0.0, material="concrete",
                     roof_material=None, **kw) -> Building:
        b = footprint if isinstance(footprint, Building) else Building(
            footprint, height, base, material, roof_material, **kw)
        tris, kinds = b.triangles()
        mw = self._mat(b.material)
        mr = self._mat(b.roof_material or b.material)
        self._blocks.append(dict(tris=tris, kinds=kinds, mats=np.where(kinds == 1, mr, mw),
                                 building=len(self.buildings)))
        self.buildings.append(b)
        self._touch()
        return b

    def add_mesh(self, vertices, faces, material="concrete", group_size: int = 64, name: str = ""):
        """Add a triangle mesh (``vertices`` (V, 3) in local metres, ``faces``
        (F, 3) indices). Triangles are grouped spatially into blocks of
        ``group_size`` for the bounding-box pre-filter. ``name`` labels the
        mesh (kept by :func:`propagon.sceneio.save_scene` and the viewer)."""
        v = np.asarray(vertices, dtype=float)
        f = np.asarray(faces, dtype=int)
        tris = v[f]
        area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
        tris = tris[area > 1e-12]
        if not len(tris):
            return
        m = self._mat(material)
        c = tris.mean(axis=1)
        # order along a Morton-like key so groups are compact
        lo, hi = c.min(0), c.max(0)
        g = np.floor((c - lo) / np.maximum(hi - lo, 1e-9) * 1023).astype(np.int64)
        key = np.zeros(len(c), np.int64)
        for bit in range(10):
            for ax in range(3):
                key |= ((g[:, ax] >> bit) & 1) << (3 * bit + ax)
        order = np.argsort(key)
        for s in range(0, len(order), group_size):
            sel = order[s:s + group_size]
            self._blocks.append(dict(tris=tris[sel], kinds=np.full(len(sel), 2),
                                     mats=np.full(len(sel), m), building=-1, name=str(name)))
        self._touch()

    # ------------------------------------------------------------------ #
    # Editing and moving objects (2.6)
    # ------------------------------------------------------------------ #
    @property
    def version(self) -> int:
        """Counter that changes whenever the geometry or a material changes."""
        return self._version

    def _touch(self, static: bool = True):
        self._version += 1
        if static:
            self._static_version += 1
            self._floor_blocks = None
        self._packed = None
        self._obj_blocks = None

    def add_object(self, obj, name: str | None = None):
        """Add a :class:`propagon.objects.SceneObject` (a car, bus, drone, mesh,
        ...). Its name must be unique in the scene; returns the object."""
        from .objects import SceneObject
        if not isinstance(obj, SceneObject):
            raise TypeError("add a propagon.objects.SceneObject (see objects.box, objects.car, objects.mesh_object)")
        if name is not None:
            obj.name = str(name)
        if not obj.name:
            obj.name = f"object {len(self.objects)}"
        if obj.name in self.objects or any(b.name == obj.name for b in self.buildings if b.name):
            raise ValueError(f"the scene already has something named {obj.name!r}")
        if obj._scene is not None and obj._scene is not self:
            raise ValueError("this object belongs to another scene; add obj.copy()")
        object.__setattr__(obj, "_scene", self)
        self.objects[obj.name] = obj
        self._mat(obj.material)
        self._touch(static=False)
        return obj

    def floor(self, x: float, y: float) -> float:
        """Height of the ground at a place: the terrain, or the flat ground."""
        return self.ground_z if self.terrain is None else float(self.terrain.height(x, y))

    def add_pillar(self, name: str = "", center=(0.0, 0.0), radius=0.3, height: float = 3.0, base: float | None = None,
                   material="itu-metal", heading: float = 0.0, velocity=(0.0, 0.0, 0.0)):
        """Add a smooth upright pillar (a column, mast, tank or person) with a
        circular or elliptic section: rays reflect off it and creep around it
        (:mod:`propagon.fullwave.creeping`). ``radius``: metres, or two half axes.
        It stands on the ground unless ``base`` is given. Returns the pillar."""
        from .fullwave.creeping import Pillar
        name = str(name) or f"pillar {len(self.pillars)}"
        if name in self.pillars or name in self.objects:
            raise ValueError(f"the scene already has something named {name!r}")
        p = Pillar(center, radius, height, self.floor(*center) if base is None else float(base), get_material(material), heading,
                   velocity, name)
        self.pillars[name] = p
        self._touch()
        return p

    def add_body(self, mover, name: str | None = None, roughness_m: float = 0.0):
        """Add a moving body: a :class:`propagon.movers.Mover` (a cyclist, a car, your own) or a
        :class:`propagon.bodies.Body`. Paths are blocked, bend around its outline and reflect off its parts.
        ``roughness_m``: height of the folds of its surface. Returns the body."""
        from .bodies import Body
        body = mover if isinstance(mover, Body) else Body(mover, roughness_m=roughness_m)
        name = str(name or body.name) or f"body {len(self.bodies)}"
        if any(name in q for q in (self.bodies, self.volumes, self.pillars, self.objects)):
            raise ValueError(f"the scene already has something named {name!r}")
        body.name = name
        self.bodies[name] = body
        self._touch(static=False)
        return body

    def add_person(self, name: str = "", position=(0.0, 0.0), heading: float = 0.0, speed: float = 0.0, height: float = 1.8,
                   roughness_m: float = 0.003, **kw):
        """Add a person who stands (``speed = 0``) or walks with ``speed`` m/s towards ``heading`` (degrees from the x axis),
        from ``position (x, y)`` or ``(x, y, z of the feet)``. :meth:`step` and
        :meth:`RayTracer.trace_series <propagon.raytrace.RayTracer.trace_series>` move the body with its arms and legs.
        ``roughness_m``: height of the folds of the clothes; other options go to :func:`propagon.movers.pedestrian`.
        Returns the :class:`propagon.bodies.Body`."""
        from .movers import pedestrian
        p = np.asarray(position, float).ravel()
        p = np.r_[p, self.floor(p[0], p[1])][:3]
        number = 1 + sum(1 for b in self.bodies.values() if b.mover.name == "pedestrian")
        return self.add_body(pedestrian(speed=speed, height=height, position=tuple(p), heading=heading, **kw),
                             str(name) or f"person {number}", roughness_m)

    def add_volume(self, volume, name: str | None = None):
        """Add a :class:`propagon.volumes.Volume`: a tree crown, a forest, a rain
        cell. Waves lose power inside and scatter on its particles. Returns the volume."""
        from .volumes import Volume
        if not isinstance(volume, Volume):
            raise TypeError("add a propagon.volumes.Volume, for example Volume.box(rain(20), low, high)")
        name = str(name or volume.name) or f"volume {len(self.volumes)}"
        if name in self.volumes or name in self.pillars or name in self.objects:
            raise ValueError(f"the scene already has something named {name!r}")
        volume.name = name
        self.volumes[name] = volume
        self._touch()
        return volume

    def add_tree(self, position, height: float = 10.0, width: float = 6.0, crown_base: float | None = None, medium="oak",
                 shape: str = "ellipsoid", trunk_radius: float | None = None, wind=0.0, name: str = ""):
        """Add a tree at ``position (x, y)``: a crown of leaves and branches on a trunk.

        ``width``: across the crown; ``crown_base``: height of its lower
        end (default: a quarter of the ``height``); ``medium``: ``"oak"``,
        ``"oak out of leaf"``, ``"conifer"``, a species of
        :func:`propagon.volumes.vegetation_species` or a
        :class:`propagon.volumes.Medium`; ``shape``: ``"ellipsoid"``, ``"cone"``
        or ``"cylinder"``; ``trunk_radius``: in metres (default: 1/60 of the
        height, 0 for none); ``wind``: m/s. Returns the crown."""
        from . import volumes as v
        x, y = map(float, np.asarray(position, float)[:2])
        z0 = self.floor(x, y)
        base = z0 + (0.25 * height if crown_base is None else float(crown_base))
        top = z0 + float(height)
        name = str(name) or f"tree {len(self.volumes)}"
        medium = v.get_medium(medium)
        if shape == "ellipsoid":
            crown = v.Volume.ellipsoid(medium, (x, y, (base + top) / 2), (width, width, top - base), name=name, wind=wind)
        elif shape in ("cone", "cylinder"):
            crown = getattr(v.Volume, shape)(medium, (x, y), width, base, top, name=name, wind=wind)
        else:
            raise ValueError("shape is 'ellipsoid', 'cone' or 'cylinder'")
        self.add_volume(crown)
        r = height / 60 if trunk_radius is None else float(trunk_radius)
        if r > 0 and base > z0:
            crown.trunk = self.add_pillar(f"{name} trunk", (x, y), r, base - z0 + 0.25 * (top - base), z0, v.living_wood())
        return crown

    def add_forest(self, footprint, height: float = 15.0, base: float = 0.0, medium="oak", wind=0.0, name: str = ""):
        """Fill the space above the polygon ``footprint`` up to ``height`` with
        leaves and branches, from ``base`` metres above the ground. ``medium`` as in :meth:`add_tree`."""
        from . import volumes as v
        z0 = self.floor(*np.asarray(footprint, float)[:, :2].mean(0))
        return self.add_volume(v.Volume.block(v.get_medium(medium), footprint, z0 + base, z0 + height,
                                              name=str(name) or f"forest {len(self.volumes)}", wind=wind))

    def set_tree_map(self, heights, x=None, y=None, base: float = 2.5, least: float = 3.0, clear: float = 3.0, medium=None):
        """The trees of a whole town: ``heights (len(y), len(x))`` in metres above the ground at the places
        ``x``, ``y``, which rise in even steps, such as 2 m. Every straight piece of a path loses power in the
        leaves and over the crowns (:mod:`propagon.treemap`).

        ``base``: height of the lowest leaves; ``least``: what is lower does not count as a tree; ``clear``: no tree this
        close to the outline of a building, where such maps often show the building; ``medium``: what the crowns are made
        of, as in :meth:`add_tree` (default: Weissberger's fit for trees in leaf). ``set_tree_map(None)`` takes the trees away.
        Returns the :class:`propagon.treemap.TreeMap`."""
        from .treemap import tree_map
        self.tree_map = None if heights is None else tree_map(self, heights, x, y, base, least, clear, medium)
        self._version += 1
        return self.tree_map

    def fetch_tree_map(self, step: float = 2.0, cache_dir=None, box=None, **kw):
        """:meth:`set_tree_map` with the open map of Meta and the World Resources Institute
        (:func:`propagon.terrain.fetch_tree_heights`, with its attribution). The scene needs an ``origin``.
        ``box``: ``(x0, y0, x1, y1)`` in metres, without it the whole scene."""
        from .terrain import fetch_tree_heights
        if self.origin is None:
            raise ValueError("the scene has no origin (latitude, longitude)")
        lo, hi = self.bounds() if box is None else (box[:2], box[2:])
        x, y = (np.arange(np.floor(lo[k] / step), np.ceil(hi[k] / step) + 1) * step for k in (0, 1))
        X, Y = np.meshgrid(x, y)
        lat, lon = latlon_from_enu(X.ravel(), Y.ravel(), self.origin)
        return self.set_tree_map(fetch_tree_heights(lat, lon, cache_dir=cache_dir).reshape(X.shape), x, y, **kw)

    def set_weather(self, rain: float = 0.0, fog: float = 0.0, snow: float = 0.0, gases: bool = False, temperature_c: float = 15.0,
                    wind=0.0, scatter: bool = False):
        """Fill the whole scene with weather: ``rain`` in mm/h, ``fog`` in grams of
        droplets per m3, ``snow`` in mm/h of melted water, ``gases``: oxygen and
        water vapour. With ``scatter`` the drops also send scattered paths. Calling it again
        replaces the weather, with no arguments it clears it. Returns the volume or ``None``."""
        from . import volumes as v
        self.volumes.pop("weather", None)
        self._touch()
        parts = ([v.rain(rain, temperature_c)] if rain > 0 else []) + ([v.fog(fog, temperature_c)] if fog > 0 else []) + (
            [v.snowfall(snow, temperature_c=min(temperature_c, 0.0))] if snow > 0 else []) + (
            [v.air(temperature_k=temperature_c + 273.15)] if gases else [])
        if not parts:
            return None
        medium = parts[0]
        for p in parts[1:]:
            medium = medium + p
        return self.add_volume(v.Volume.everywhere(medium, name="weather", wind=wind, scatter=scatter))

    def remove(self, *items):
        """Remove objects, pillars, volumes, bodies or buildings, given as objects, buildings,
        names or building indices."""
        drop_b = set()
        for it in items:
            if self.bodies and (it if isinstance(it, str) else getattr(it, "name", None)) in self.bodies:
                del self.bodies[it if isinstance(it, str) else it.name]
                continue
            if self.volumes and (it if isinstance(it, str) else getattr(it, "name", None)) in self.volumes:
                v = self.volumes.pop(it if isinstance(it, str) else it.name)
                if getattr(v, "trunk", None) is not None:
                    self.pillars.pop(v.trunk.name, None)
                continue
            if self.pillars and (it if isinstance(it, str) else getattr(it, "name", None)) in self.pillars:
                del self.pillars[it if isinstance(it, str) else it.name]
                continue
            if hasattr(it, "point_velocity"):
                it = it.name
            if isinstance(it, Building):
                drop_b.add(next(i for i, b in enumerate(self.buildings) if b is it))
            elif isinstance(it, (int, np.integer)):
                if not 0 <= int(it) < len(self.buildings):
                    raise IndexError(f"no building {it}")
                drop_b.add(int(it))
            elif it in self.objects:
                o = self.objects.pop(it)
                object.__setattr__(o, "_scene", None)
            else:
                idx = [i for i, b in enumerate(self.buildings) if b.name == it]
                if not idx:
                    raise KeyError(f"nothing named {it!r} in the scene")
                drop_b.update(idx)
        if drop_b:
            remap = {}
            keep = [b for i, b in enumerate(self.buildings) if i not in drop_b]
            for i in range(len(self.buildings)):
                if i not in drop_b:
                    remap[i] = len(remap)
            blocks = []
            for blk in self._blocks:
                if blk["building"] in drop_b:
                    continue
                if blk["building"] >= 0:
                    blk = dict(blk, building=remap[blk["building"]])
                blocks.append(blk)
            self._blocks, self.buildings = blocks, keep
        self._touch(static=bool(drop_b))

    def set_building_heights(self, heights: dict):
        """Change the heights of buildings, ``{index: height}`` (m above their base):
        their walls and roofs are made again. Setting ``Building.height`` alone
        leaves the triangles that the ray tracer sees as they were."""
        if not heights:
            return
        blocks = {blk["building"]: blk for blk in self._blocks if blk["building"] >= 0}
        for i, h in heights.items():
            b = self.buildings[int(i)]
            b.height = float(h)
            tris, kinds = b.triangles()
            blk = blocks[int(i)]
            mw, mr = self._mat(b.material), self._mat(b.roof_material or b.material)
            blk.update(tris=tris, kinds=kinds, mats=np.where(kinds == 1, mr, mw))
        self._touch()

    def edit(self, add=(), remove=()):
        """Add and remove several things in one change: ``add`` objects (or
        ``(footprint, height)`` building tuples / :class:`Building`), ``remove``
        as in :meth:`remove`."""
        if remove:
            self.remove(*(remove if isinstance(remove, (list, tuple)) else [remove]))
        for it in (add if isinstance(add, (list, tuple)) else [add]):
            if hasattr(it, "point_velocity"):
                self.add_object(it)
            elif isinstance(it, Building):
                self.add_building(it)
            else:
                self.add_building(*it)

    def set_material(self, target, material, roof_material=None):
        """Change the material of a building (index, name or object) or of a
        scene object (name or object)."""
        if hasattr(target, "point_velocity") or (isinstance(target, str) and target in self.objects):
            o = self.objects[target] if isinstance(target, str) else target
            self._mat(material)
            o.material = material
            return
        if isinstance(target, Building):
            idx = [next(i for i, b in enumerate(self.buildings) if b is target)]
        elif isinstance(target, (int, np.integer)):
            idx = [int(target)]
        else:
            idx = [i for i, b in enumerate(self.buildings) if b.name == target]
            if not idx:
                raise KeyError(f"nothing named {target!r} in the scene")
        for i in idx:
            b = self.buildings[i]
            b.material = material
            b.roof_material = roof_material
            mw, mr = self._mat(b.material), self._mat(b.roof_material or b.material)
            for blk in self._blocks:
                if blk["building"] == i:
                    blk["mats"] = np.where(blk["kinds"] == 1, mr, mw)
        self._touch()

    def step(self, dt: float):
        """Move every object along its velocity (and angular velocity) for ``dt`` seconds."""
        for o in list(self.objects.values()) + list(self.pillars.values()) + list(self.volumes.values()) + list(self.bodies.values()):
            if o.moving:
                o.step(dt)

    def prisms(self):
        """Upright extruded shapes with diffracting edges: the buildings, then the
        upright prism objects, as ``(footprint, base, height, material,
        roof_material, object name or None)``."""
        out = [(b.footprint, b.base, b.top - b.base, b.material, b.roof_material or b.material, None)
               for b in self.buildings]
        for o in self.objects.values():
            if o.is_prism:
                fp, base, h = o.world_prism()
                out.append((fp, base, h, o.material, o.material, o.name))
        return out

    def _all_blocks(self) -> list:
        """Static blocks, the undersides of raised buildings, then one block per
        object (triangles in scene coordinates)."""
        if self._floor_blocks is None:
            fb = []
            for i in np.nonzero(self._raised_buildings())[0]:
                b = self.buildings[i]
                tris = b.underside()
                fb.append(dict(tris=tris, kinds=np.ones(len(tris), int),
                               mats=np.full(len(tris), self._mat(b.roof_material or b.material)), building=int(i)))
            self._floor_blocks = fb
        still = self._blocks + self._floor_blocks if self._floor_blocks else self._blocks
        if not self.objects:
            return still
        if self._obj_blocks is None:
            ob = []
            raised = self._raised_objects()
            nb = len(self.buildings)
            k = 0
            for j, o in enumerate(self.objects.values()):
                tris = o.world_triangles()
                kinds = np.full(len(tris), 2)
                if o.is_prism:
                    n_wall = 2 * len(o.footprint)
                    kinds = np.r_[np.zeros(n_wall, int), np.ones(len(tris) - n_wall, int)]
                if raised[j]:
                    under = o.underside()
                    tris, kinds = np.concatenate([tris, under]), np.r_[kinds, np.full(len(under), 1 if o.is_prism else 2)]
                ob.append(dict(tris=tris, kinds=kinds, mats=np.full(len(tris), self._mat(o.material)),
                               building=(nb + k) if o.is_prism else -1, obj=j))
                k += o.is_prism
            self._obj_blocks = ob
        return still + self._obj_blocks

    def _above_ground(self, xy, z, tol: float = 0.05) -> np.ndarray:
        """Which undersides at height ``z (K,)`` over ``xy (K, 2)`` hang in the air: more than
        ``tol`` above the ground and not on top of a building."""
        xy, z = np.asarray(xy, float).reshape(-1, 2), np.asarray(z, float)
        g = self.ground_z if self.terrain is None else self.terrain.height(xy[:, 0], xy[:, 1])
        up = z > g + tol
        if up.any() and self.buildings:
            up[up] = self.inside(np.c_[xy, z - tol][up]) < 0
        return up

    def _raised_buildings(self) -> np.ndarray:
        """Mask ``(B,)`` of the buildings with an underside in the air (bridges, overhangs)."""
        if not self.buildings:
            return np.zeros(0, bool)
        n = [len(b.footprint) for b in self.buildings]
        p = np.concatenate([b.footprint + 1e-3 * (b.footprint.mean(0) - b.footprint) for b in self.buildings])
        up = self._above_ground(p, np.repeat([b.base for b in self.buildings], n))
        return np.logical_or.reduceat(up, np.r_[0, np.cumsum(n)[:-1]])

    def _raised_objects(self) -> np.ndarray:
        """The same for the extruded objects ``(O,)`` (a drone, a box on a hoist)."""
        obj = list(self.objects.values())
        out = np.zeros(len(obj), bool)
        k = [j for j, o in enumerate(obj) if o.footprint is not None]
        if k:
            low = np.array([o.underside().reshape(-1, 3).min(0)[2] for o in (obj[j] for j in k)])
            out[k] = self._above_ground(np.array([obj[j].underside().reshape(-1, 3).mean(0)[:2] for j in k]), low)
        return out

    def triangle_objects(self) -> np.ndarray:
        """Index into ``list(scene.objects)`` of each triangle's object (-1 for
        buildings, meshes and the ground)."""
        return np.concatenate([np.full(len(b["tris"]), b.get("obj", -1)) for b in self._all_blocks()]) \
            if self._all_blocks() else np.zeros(0, int)

    # ------------------------------------------------------------------ #
    @property
    def n_triangles(self):
        return int(sum(len(b["tris"]) for b in self._all_blocks()))

    @property
    def n_buildings(self):
        return len(self.buildings)

    def triangles(self):
        """All triangles ``(T, 3, 3)``, material index ``(T,)``, kind ``(T,)``
        (0 wall, 1 roof, 2 mesh) and block index ``(T,)``."""
        blocks = self._all_blocks()
        if not blocks:
            return np.zeros((0, 3, 3)), np.zeros(0, int), np.zeros(0, int), np.zeros(0, int)
        tris = np.concatenate([b["tris"] for b in blocks])
        mats = np.concatenate([b["mats"] for b in blocks])
        kinds = np.concatenate([b["kinds"] for b in blocks])
        blk = np.concatenate([np.full(len(b["tris"]), i) for i, b in enumerate(blocks)])
        return tris, mats, kinds, blk

    def bounds(self):
        """``(min xyz, max xyz)`` of all geometry."""
        t = self.triangles()[0].reshape(-1, 3)
        if not len(t):
            return np.zeros(3), np.zeros(3)
        return t.min(0), t.max(0)

    def _pack(self):
        if self._packed is None:
            blocks = self._all_blocks()
            B = len(blocks)
            K = max((len(b["tris"]) for b in blocks), default=1)
            T = np.zeros((B, K, 3, 3))
            valid = np.zeros((B, K), bool)
            lo = np.zeros((B, 3))
            hi = np.zeros((B, 3))
            for i, b in enumerate(blocks):
                n = len(b["tris"])
                T[i, :n] = b["tris"]
                valid[i, :n] = True
                pts = b["tris"].reshape(-1, 3)
                lo[i], hi[i] = pts.min(0), pts.max(0)
            self._packed = dict(T=T, valid=valid, lo=lo, hi=hi,
                                e1=T[:, :, 1] - T[:, :, 0], e2=T[:, :, 2] - T[:, :, 0])
        return self._packed

    # ------------------------------------------------------------------ #
    @staticmethod
    def _slab(o, inv, lo, hi, tmax):
        """Ray-box overlap for rays ``o + t / inv`` with t in (0, tmax): (N, B)."""
        t1 = (lo[None] - o[:, None]) * inv[:, None]
        t2 = (hi[None] - o[:, None]) * inv[:, None]
        tn = np.nanmax(np.minimum(t1, t2), axis=-1)
        tf = np.nanmin(np.maximum(t1, t2), axis=-1)
        return (tf >= np.maximum(tn, 0.0)) & (tn <= tmax[:, None])

    def cast(self, origins, directions, t_max=None, chunk: int = 2_000_000):
        """Nearest hit of rays ``origins + t * directions`` (directions need not
        be unit length; t is in units of ``|direction|``).

        Returns ``(t, triangle_index)``; misses give ``t = inf`` and index -1.
        Triangle indices refer to :meth:`triangles`. Hits closer than 1 mm to
        the origin are ignored.
        """
        o = np.atleast_2d(np.asarray(origins, dtype=float))
        d = np.atleast_2d(np.asarray(directions, dtype=float))
        o, d = np.broadcast_arrays(o, d)
        N = len(o)
        tmax = np.full(N, np.inf) if t_max is None else np.broadcast_to(np.asarray(t_max, float), (N,)).copy()
        t_hit = np.full(N, np.inf)
        idx = np.full(N, -1)
        if not self._all_blocks() or N == 0:
            return t_hit, idx
        P = self._pack()
        offs = np.cumsum([0] + [len(b["tris"]) for b in self._all_blocks()])
        K = P["T"].shape[1]
        L = np.linalg.norm(d, axis=1)
        eps = 1e-3 / np.maximum(L, 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / d
        rows_per = max(1, chunk // max(len(self._all_blocks()), 1))
        for s in range(0, N, rows_per):
            sl = slice(s, s + rows_per)
            cand = self._slab(o[sl], inv[sl], P["lo"] - 1e-6, P["hi"] + 1e-6, tmax[sl])
            ri, bi = np.nonzero(cand)
            if not len(ri):
                continue
            step = max(1, chunk // (K * 3))
            for c0 in range(0, len(ri), step):
                r = ri[c0:c0 + step] + s
                b = bi[c0:c0 + step]
                e1, e2, v0 = P["e1"][b], P["e2"][b], P["T"][b, :, 0]
                dd = d[r][:, None]
                pv = np.cross(dd, e2)
                det = np.einsum("ckx,ckx->ck", e1, pv)
                ok = (np.abs(det) > 1e-14) & P["valid"][b]
                with np.errstate(divide="ignore", invalid="ignore"):
                    invdet = np.where(ok, 1.0 / det, 0.0)
                    tv = o[r][:, None] - v0
                    u = np.einsum("ckx,ckx->ck", tv, pv) * invdet
                    qv = np.cross(tv, e1)
                    v = np.einsum("ckx,ckx->ck", dd, qv) * invdet
                    t = np.einsum("ckx,ckx->ck", e2, qv) * invdet
                hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > eps[r][:, None]) & (t < tmax[r][:, None])
                t = np.where(hit, t, np.inf)
                k = np.argmin(t, axis=1)
                tb = t[np.arange(len(r)), k]
                # several candidates may share a ray: resolve with a minimum-reduction
                order = np.lexsort((tb, r))
                r_s, tb_s, b_s, k_s = r[order], tb[order], b[order], k[order]
                first = np.r_[True, r_s[1:] != r_s[:-1]]
                r_s, tb_s, b_s, k_s = r_s[first], tb_s[first], b_s[first], k_s[first]
                better = tb_s < t_hit[r_s]
                t_hit[r_s[better]] = tb_s[better]
                idx[r_s[better]] = offs[b_s[better]] + k_s[better]
        return t_hit, idx

    def is_los(self, a, b):
        """True where the straight segment ``a -> b`` is not blocked. ``a``, ``b``
        are (3,) or (N, 3) and broadcast."""
        a = np.atleast_2d(np.asarray(a, dtype=float))
        b = np.atleast_2d(np.asarray(b, dtype=float))
        a, b = np.broadcast_arrays(a, b)
        d = b - a
        L = np.linalg.norm(d, axis=1)
        t, _ = self.cast(a, d, t_max=1.0 - 1e-3 / np.maximum(L, 1e-9))
        out = ~np.isfinite(t)
        return out if len(out) > 1 else bool(out[0])

    def inside(self, points):
        """Index of the building containing each point (-1 outdoors)."""
        p = np.atleast_2d(np.asarray(points, dtype=float))
        res = np.full(len(p), -1)
        for i, bd in enumerate(self.buildings):
            fp = bd.footprint
            box = ((p[:, 0] >= fp[:, 0].min()) & (p[:, 0] <= fp[:, 0].max())
                   & (p[:, 1] >= fp[:, 1].min()) & (p[:, 1] <= fp[:, 1].max())
                   & (p[:, 2] >= bd.base) & (p[:, 2] <= bd.top) & (res < 0))
            if box.any():
                sel = np.nonzero(box)[0]
                res[sel[points_in_polygon(p[sel, :2], fp)]] = i
        return res

    def depth_inside(self, point) -> float:
        """2D distance from an indoor point to the nearest wall of its building (0 outdoors)."""
        i = int(self.inside(point)[0])
        if i < 0:
            return 0.0
        fp = self.buildings[i].footprint
        p = np.asarray(point, float)[:2]
        a, b = fp, np.roll(fp, -1, axis=0)
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
        return float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))

    def los_map(self, tx, x, y, z: float = 1.5):
        """LOS from ``tx`` to a grid of receivers at height ``z`` above the ground.

        Returns an int array ``(len(y), len(x))``: 1 LOS, 0 NLOS, -1 inside a building.
        """
        X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
        P = np.c_[X.ravel(), Y.ravel(), np.full(X.size, float(z))]
        # z is the height above the ground
        P[:, 2] += self.ground_z if self.terrain is None else self.terrain.height(P[:, 0], P[:, 1])
        ins = self.inside(P) >= 0
        los = np.zeros(len(P), int)
        out = ~ins
        los[out] = self.is_los(np.asarray(tx, float)[None], P[out]).astype(int) if out.any() else 0
        los[ins] = -1
        return los.reshape(X.shape)

    # ------------------------------------------------------------------ #
    def to_obj(self, path):
        """Write the scene as a Wavefront OBJ with one group per material."""
        tris, mats, _, _ = self.triangles()
        lines = ["# Propagon scene"]
        if self.origin:
            lines.append(f"# origin lat lon {self.origin[0]:.8f} {self.origin[1]:.8f}")
        lines += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in tris.reshape(-1, 3)]
        for m in np.unique(mats):
            lines.append(f"g {self.materials[m].name}")
            lines.append(f"usemtl {self.materials[m].name}")
            lines += [f"f {3 * i + 1} {3 * i + 2} {3 * i + 3}" for i in np.nonzero(mats == m)[0]]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def summary(self) -> dict:
        lo, hi = self.bounds()
        h = np.array([b.height for b in self.buildings]) if self.buildings else np.zeros(0)
        return dict(n_buildings=self.n_buildings, n_objects=len(self.objects), n_triangles=self.n_triangles,
                    extent_m=[float(v) for v in (hi - lo)[:2]],
                    mean_height_m=float(h.mean()) if len(h) else 0.0,
                    max_height_m=float(h.max()) if len(h) else 0.0,
                    materials=[m.name for m in self.materials],
                    origin=None if self.origin is None else [float(v) for v in self.origin])


# --------------------------------------------------------------------------- #
# OpenStreetMap
# --------------------------------------------------------------------------- #


def _parse_length(v):
    """OSM length tag ('12', '12 m', '40 ft', "12'6\"") in metres, or None."""
    if v is None:
        return None
    s = str(v).strip().lower().replace(",", ".")
    try:
        if s.endswith("ft"):
            return float(s[:-2]) * 0.3048
        if "'" in s:
            ft, _, inch = s.partition("'")
            return float(ft) * 0.3048 + (float(inch.strip('"') or 0) * 0.0254)
        return float(s.rstrip("m").strip())
    except ValueError:
        return None


_OSM_MATERIAL = {"concrete": "concrete", "brick": "brick", "wood": "wood", "timber_framing": "wood",
                 "metal": "metal", "steel": "metal", "plaster": "plasterboard", "glass": "itu-glass"}


def building_height(tags: dict, default_height: float = 10.0, level_height: float = 3.0):
    """Height and base from OSM tags (``height``, ``building:levels``, ``roof:levels``,
    ``min_height``, ``building:min_level``)."""
    h = _parse_length(tags.get("height") or tags.get("building:height"))
    if h is None:
        lv = _parse_length(tags.get("building:levels") or tags.get("levels"))
        if lv is not None:
            h = lv * level_height + (_parse_length(tags.get("roof:levels")) or 0) * level_height
    base = _parse_length(tags.get("min_height"))
    if base is None:
        ml = _parse_length(tags.get("building:min_level"))
        base = ml * level_height if ml is not None else 0.0
    if h is None or h <= base:
        h = base + default_height
    return h - base, base


def _load_text(src):
    if isinstance(src, (bytes, bytearray)):
        data = bytes(src)
    elif isinstance(src, str) and (src.lstrip().startswith("<") or src.lstrip().startswith("{")):
        return src
    else:
        p = Path(src)
        data = p.read_bytes()
        if p.suffix == ".bz2":
            data = bz2.decompress(data)
        elif p.suffix == ".gz":
            data = gzip.decompress(data)
    return data.decode("utf-8")


def parse_osm(src):
    """Read OSM XML or Overpass JSON. Returns ``(nodes {id: (lat, lon)},
    ways [(id, [node ids], tags, geometry or None)], relations [(id, members, tags)])``."""
    text = _load_text(src)
    nodes, ways, rels = {}, [], []
    if text.lstrip().startswith("{"):
        doc = json.loads(text)
        for e in doc.get("elements", []):
            if e["type"] == "node":
                nodes[e["id"]] = (e["lat"], e["lon"])
            elif e["type"] == "way":
                geom = [(g["lat"], g["lon"]) for g in e["geometry"]] if "geometry" in e else None
                ways.append((e["id"], e.get("nodes", []), e.get("tags", {}), geom))
            elif e["type"] == "relation":
                mem = [(m["type"], m["ref"], m.get("role", ""),
                        [(g["lat"], g["lon"]) for g in m["geometry"]] if "geometry" in m else None)
                       for m in e.get("members", [])]
                rels.append((e["id"], mem, e.get("tags", {})))
        return nodes, ways, rels
    root = ET.fromstring(text)
    for n in root.iter("node"):
        nodes[int(n.get("id"))] = (float(n.get("lat")), float(n.get("lon")))
    for w in root.iter("way"):
        ways.append((int(w.get("id")), [int(nd.get("ref")) for nd in w.iter("nd")],
                     {t.get("k"): t.get("v") for t in w.iter("tag")}, None))
    for r in root.iter("relation"):
        rels.append((int(r.get("id")),
                     [(m.get("type"), int(m.get("ref")), m.get("role", ""), None) for m in r.iter("member")],
                     {t.get("k"): t.get("v") for t in r.iter("tag")}))
    return nodes, ways, rels


def from_osm(src, origin=None, default_height: float = 10.0, level_height: float = 3.0,
             material="concrete", use_osm_materials: bool = True, ground_material="medium-dry-ground",
             bbox=None, terrain=None) -> Scene:
    """Build a :class:`Scene` from OpenStreetMap buildings.

    ``src`` is a path (``.osm``, ``.json``, optionally ``.bz2``/``.gz``), the
    XML or JSON text itself, bytes, or a list of these (tiles are merged). ``origin`` (lat, lon) defaults to the
    centre of the buildings. Heights come from ``height`` / ``building:levels``
    tags, otherwise ``default_height``. Building parts and multipolygon
    relations are supported (outer rings; courtyards are filled). ``bbox`` =
    ``(xmin, ymin, xmax, ymax)`` in local metres keeps only buildings whose
    centroid lies inside. ``terrain`` puts each building on the ground (see
    :func:`from_geojson`).
    """
    if isinstance(src, (list, tuple)):          # several files or tiles: merge, drop duplicates
        nodes, ways, rels, seen_w, seen_r = {}, [], [], set(), set()
        for one in src:
            n1, w1, r1 = parse_osm(one)
            nodes.update(n1)
            ways += [w for w in w1 if w[0] not in seen_w and not seen_w.add(w[0])]
            rels += [r for r in r1 if r[0] not in seen_r and not seen_r.add(r[0])]
    else:
        nodes, ways, rels = parse_osm(src)
    way_geom = {}
    for wid, nds, _tags, geom in ways:
        if geom is not None:
            way_geom[wid] = geom
        else:
            pts = [nodes[n] for n in nds if n in nodes]
            if len(pts) == len(nds):
                way_geom[wid] = pts
    shapes = []   # (latlon ring, tags, id)
    parts_of = set()
    for wid, _nds, tags, _g in ways:
        if "building:part" in tags and tags.get("building:part") != "no":
            parts_of.add(wid)
    outlines = {ref for _, members, tags in rels       # the relation describes these: not a second building
                if tags.get("type") == "multipolygon" and "building" in tags
                for mtype, ref, role, geom in members if mtype == "way" and role in ("outer", "")
                and len(geom or way_geom.get(ref) or ()) >= 4}
    own_tags = {wid: tags for wid, _nds, tags, _g in ways if wid in outlines and wid not in parts_of and "building" in tags}
    for wid, _nds, tags, _g in ways:
        if wid in own_tags:
            continue
        is_b = ("building" in tags and tags["building"] != "no") or wid in parts_of
        if is_b and wid in way_geom and len(way_geom[wid]) >= 4:
            shapes.append((way_geom[wid], tags, f"way/{wid}"))
    for rid, members, tags in rels:
        if tags.get("type") != "multipolygon" or not ("building" in tags or "building:part" in tags):
            continue
        pieces = []                                    # an outline can be cut into several ways
        for mtype, ref, role, geom in members:
            if mtype != "way" or role not in ("outer", ""):
                continue
            g = geom or way_geom.get(ref)
            if g and len(g) >= 4 and _same_place(g[0], g[-1]):
                shapes.append((g, {**own_tags.get(ref, {}), **tags} if "building" in tags else tags, f"relation/{rid}"))
            elif g and len(g) >= 2:
                pieces.append(g)
        shapes += [(g, tags, f"relation/{rid}") for g in _join_ways(pieces)]
    if not shapes:
        raise ValueError("no buildings found in the OSM data")
    if origin is None:
        allp = np.array([p for g, _, _ in shapes for p in g])
        origin = (float(allp[:, 0].min() + allp[:, 0].max()) / 2, float(allp[:, 1].min() + allp[:, 1].max()) / 2)
    scene = Scene(origin=origin, ground_material=ground_material)
    # if a building has parts, the parts describe it: drop the outline
    parts = _part_points(shapes)
    for g, tags, oid in shapes:
        if parts and "building" in tags and "building:part" not in tags and _covered_by_parts(g, parts):
            continue
        lat = np.array([p[0] for p in g])
        lon = np.array([p[1] for p in g])
        x, y = enu_from_latlon(lat, lon, origin)
        fp = np.c_[x, y]
        if bbox is not None:
            c = fp.mean(0)
            if not (bbox[0] <= c[0] <= bbox[2] and bbox[1] <= c[1] <= bbox[3]):
                continue
        h, base = building_height(tags, default_height, level_height)
        if terrain is not None:
            g = float(np.min(terrain.height(fp[:, 0], fp[:, 1])))
            base = base + g
        mat = material
        if use_osm_materials:
            mat = _OSM_MATERIAL.get(str(tags.get("building:material", "")).lower(), material)
        try:
            scene.add_building(fp, height=h, base=base, material=mat, name=tags.get("name", ""),
                               osm_id=oid, tags=dict(tags), height_source=_height_source(tags))
        except ValueError:
            continue
    _tell_assumed(scene, default_height)
    return scene


def _height_source(tags) -> str:
    """Where :func:`building_height` takes the height from."""
    if building_height(tags, 10.0)[0] != building_height(tags, 20.0)[0]:
        return "assumed"
    return "levels" if _parse_length(tags.get("height") or tags.get("building:height")) is None else "height"


def _tell_assumed(scene, default_height):
    n = sum(b.assumed_height for b in scene.buildings)
    if n:
        warnings.warn(f"{n} of {scene.n_buildings} buildings have no height in the map data and were made "
                      f"{default_height:g} m high (Building.height_source)", stacklevel=3)


def _same_place(a, b) -> bool:
    return abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-9


def _join_ways(pieces) -> list:
    """Closed rings from open ways that meet at their ends (what stays open is left out)."""
    pieces, rings = [list(p) for p in pieces], []
    while pieces:
        ring = pieces.pop(0)
        while not _same_place(ring[0], ring[-1]):
            for k, p in enumerate(pieces):
                if _same_place(ring[-1], p[0]) or _same_place(ring[-1], p[-1]):
                    ring += (p if _same_place(ring[-1], p[0]) else p[::-1])[1:]
                    del pieces[k]
                    break
            else:
                break
        if len(ring) >= 4 and _same_place(ring[0], ring[-1]):
            rings.append(ring)
    return rings


def _shoelace(p) -> float:
    return 0.5 * abs(float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])))


def _part_points(shapes) -> list:
    """A point inside every building part, and its area (in square degrees)."""
    out = []
    for g, tags, _ in shapes:
        if "building:part" in tags:
            p = np.array(g, float)
            o = p.min(0)
            p = clean_polygon((p - o) * 1e5, tol=1e-3)           # about metres
            if len(p) < 3:
                continue
            t = p[np.array(triangulate(p))]
            size = np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
            out.append((*(t[np.argmax(size)].mean(0) * 1e-5 + o), _shoelace(p) * 1e-10))
    return out


def _covered_by_parts(ring, parts, share: float = 0.5) -> bool:
    """Whether the parts that lie inside ``ring`` make up at least ``share`` of it."""
    p, q = np.array(ring, float), np.array(parts)
    o = p.min(0)
    return q[points_in_polygon(q[:, :2] - o, p - o), 2].sum() >= share * _shoelace(p - o)


OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_MIRRORS = ("https://overpass-api.de/api/interpreter",
                    "https://overpass.private.coffee/api/interpreter",
                    "https://maps.mail.ru/osm/tools/overpass/api/interpreter")
"""Public Overpass API servers with worldwide data, tried in turn when one is busy
(see the OpenStreetMap wiki page "Overpass API" for the current list)."""


def overpass_post(query: str, url: str = OVERPASS_URL, mirrors=None, retries: int = 3, timeout: float = 180.0,
                  backoff: float = 15.0) -> str:
    """Send an Overpass QL ``query`` and return the response text.

    Busy servers (HTTP 429, 502, 503, 504), timeouts and dropped connections are
    retried ``retries`` times with a growing wait, then the next server of
    ``mirrors`` (default :data:`OVERPASS_MIRRORS`) is tried. A JSON answer that
    reports a server-side runtime error counts as a failure, so it is never cached."""
    import time
    import urllib.error
    import urllib.parse
    import urllib.request

    servers = [url] + [m for m in (OVERPASS_MIRRORS if mirrors is None else mirrors) if m != url]
    data = urllib.parse.urlencode({"data": query}).encode()
    last = None
    for server in servers:
        for attempt in range(max(1, int(retries))):
            try:
                req = urllib.request.Request(server, data=data, headers={"User-Agent": "propagon"})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    text = r.read().decode("utf-8")
                if text.lstrip().startswith("{"):
                    remark = str(json.loads(text).get("remark", ""))
                    if "runtime error" in remark.lower():
                        raise RuntimeError(f"Overpass server error: {remark}")
                return text
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code not in (429, 502, 503, 504):
                    break                                   # not a busy server: try the next one
            except (urllib.error.URLError, TimeoutError, ConnectionError, RuntimeError) as exc:
                last = exc
            if attempt + 1 < retries:
                time.sleep(backoff * (attempt + 1))
    raise RuntimeError(f"no Overpass server answered ({len(servers)} tried): {last}")


def overpass_query(lat: float, lon: float, radius_m: float = 300.0) -> str:
    """Overpass QL for all buildings and building parts within ``radius_m``."""
    r = float(radius_m)
    return (f"[out:json][timeout:60];(way[\"building\"](around:{r:.0f},{lat:.7f},{lon:.7f});"
            f"way[\"building:part\"](around:{r:.0f},{lat:.7f},{lon:.7f});"
            f"relation[\"building\"][\"type\"=\"multipolygon\"](around:{r:.0f},{lat:.7f},{lon:.7f}););"
            "out geom;")


def fetch_osm(lat: float, lon: float, radius_m: float = 300.0, url: str = OVERPASS_URL,
              cache: str | None = None, **kw) -> Scene:
    """Download buildings around (``lat``, ``lon``) from the Overpass API and
    build a scene with the origin at that point. ``cache`` names a file to
    save the response to (and to reuse if it exists). Needs internet access."""
    if cache and Path(cache).exists():
        text = Path(cache).read_text(encoding="utf-8")
    else:
        text = overpass_post(overpass_query(lat, lon, radius_m), url=url, timeout=90)
        if cache:
            Path(cache).write_text(text, encoding="utf-8")
    return from_osm(text, origin=(lat, lon), **kw)


ATTRIBUTION = {
    "osm": "Map data (c) OpenStreetMap contributors, available under the Open Database License (ODbL).",
    "overture": ("Buildings (c) OpenStreetMap contributors, Overture Maps Foundation (ODbL); includes "
                 "Microsoft Global ML Building Footprints (ODbL), Esri Community Maps and Google Open "
                 "Buildings (CC BY 4.0) and USGS 3DEP heights where used."),
}
"""Attribution lines to show with scenes built from downloaded map data."""


def _default_cache(sub):
    base = Path.home() / ".cache" / "propagon" / sub
    base.mkdir(parents=True, exist_ok=True)
    return base


def osm_tiles(south: float, west: float, north: float, east: float, tile_deg: float = 0.01):
    """Tiles ``(s, w, n, e)`` on a fixed ``tile_deg`` grid that cover a lat/lon box.
    The grid is global, so the same tile is reused by every box that needs it."""
    if not (south < north and west < east):
        raise ValueError("need south < north and west < east")
    i0, i1 = math.floor(south / tile_deg), math.ceil(north / tile_deg)
    j0, j1 = math.floor(west / tile_deg), math.ceil(east / tile_deg)
    return [(round(i * tile_deg, 6), round(j * tile_deg, 6), round((i + 1) * tile_deg, 6),
             round((j + 1) * tile_deg, 6)) for i in range(i0, i1) for j in range(j0, j1)]


def osm_tile_files(south: float, west: float, north: float, east: float, tile_deg: float = 0.01,
                   cache_dir: str | None = None, url: str = OVERPASS_URL, max_tiles: int = 400,
                   mirrors=None) -> list[str]:
    """The cached OpenStreetMap building tiles (JSON files) that cover a lat/lon
    box, downloading the missing ones (see :func:`fetch_osm_bbox`)."""
    tiles = osm_tiles(south, west, north, east, tile_deg)
    if len(tiles) > max_tiles:
        raise ValueError(f"{len(tiles)} tiles; raise max_tiles or tile_deg for such a large box")
    cache = Path(cache_dir) if cache_dir else _default_cache("osm")
    cache.mkdir(parents=True, exist_ok=True)
    files = []
    for s, w, n, e in tiles:
        f = cache / f"osm_{s:+.6f}_{w:+.6f}_{tile_deg:g}.json"
        if not f.exists():
            q = f"[out:json][timeout:120];(way[\"building\"]({s},{w},{n},{e});" \
                f"way[\"building:part\"]({s},{w},{n},{e});relation[\"building\"]({s},{w},{n},{e}););out geom;"
            text = overpass_post(q, url=url, mirrors=mirrors)
            part = f.with_suffix(".part")
            part.write_text(text, encoding="utf-8")
            part.replace(f)                                 # never leave a half-written tile
        files.append(str(f))
    return files


def fetch_osm_bbox(south: float, west: float, north: float, east: float, tile_deg: float = 0.01,
                   cache_dir: str | None = None, url: str = OVERPASS_URL, max_tiles: int = 400,
                   origin=None, mirrors=None, **kw) -> Scene:
    """Buildings in any lat/lon box, anywhere on Earth, from OpenStreetMap.

    The box is cut into ``tile_deg`` tiles (0.01 deg is about 1.1 km north-south);
    each tile is downloaded once from the Overpass API and kept in ``cache_dir``
    (default ``~/.cache/propagon/osm``), so later runs and overlapping boxes work
    offline. A busy server is retried and then the next of ``mirrors`` (default
    :data:`OVERPASS_MIRRORS`) is used. The origin defaults to the box centre.
    Remaining keywords go to :func:`from_osm`. Needs internet access for tiles
    not yet cached."""
    files = osm_tile_files(south, west, north, east, tile_deg, cache_dir, url, max_tiles, mirrors)
    if origin is None:
        origin = ((south + north) / 2, (west + east) / 2)
    return from_osm(files, origin=origin, **kw)


_OVERTURE_MATERIAL = {"brick": "brick", "concrete": "concrete", "cement_block": "concrete",
                      "stone": "concrete", "wood": "wood", "timber": "wood", "metal": "metal",
                      "plaster": "plasterboard", "glass": "itu-glass"}


def _geojson_rings(geom):
    if geom is None:
        return []
    if geom["type"] == "Polygon":
        return [geom["coordinates"][0]]
    if geom["type"] == "MultiPolygon":
        return [p[0] for p in geom["coordinates"]]
    return []


def from_geojson(src, origin=None, default_height: float = 10.0, level_height: float = 3.0,
                 material="concrete", use_materials: bool = True, ground_material="medium-dry-ground",
                 bbox=None, center=None, radius_m: float | None = None, terrain=None) -> Scene:
    """Build a :class:`Scene` from building footprints in GeoJSON.

    ``src`` is a FeatureCollection (dict), its text, or a path (``.geojson``,
    ``.json``, optionally ``.gz``/``.bz2``). Polygon and MultiPolygon outer rings
    are used. Heights come from the properties ``height`` (m) or ``num_floors``
    / ``building:levels`` times ``level_height``, the base from ``min_height`` or
    ``min_floor``; this covers Overture Maps exports and most city open-data
    sets. ``center`` (lat, lon) with ``radius_m`` keeps buildings whose centroid
    is within that distance (``center`` is then also the default origin);
    ``bbox`` = ``(xmin, ymin, xmax, ymax)`` in local metres works as in
    :func:`from_osm`. ``Building.name`` / ``osm_id`` hold the feature's name and id.
    ``terrain`` (a :class:`~propagon.terrain.Terrain` with the same origin) puts
    each building on the ground (its base at the lowest terrain point under it);
    add the terrain itself with ``terrain.add_to(scene)``.
    """
    doc = src if isinstance(src, dict) else json.loads(_load_text(src))
    feats = doc["features"] if doc.get("type") == "FeatureCollection" else [doc]
    items = []
    for ft in feats:
        props = ft.get("properties") or {}
        for ring in _geojson_rings(ft.get("geometry")):
            if len(ring) >= 4:
                items.append((np.asarray(ring, float)[:, :2], props, ft.get("id", props.get("id", ""))))
    if not items:
        raise ValueError("no polygons found in the GeoJSON data")
    if origin is None:
        if center is not None:
            origin = (float(center[0]), float(center[1]))
        else:
            allp = np.vstack([r for r, _, _ in items])
            origin = (float(allp[:, 1].min() + allp[:, 1].max()) / 2, float(allp[:, 0].min() + allp[:, 0].max()) / 2)
    cxy = None
    if center is not None and radius_m is not None:
        cxy = np.array(enu_from_latlon(np.array([center[0]]), np.array([center[1]]), origin)).ravel()
    scene = Scene(origin=origin, ground_material=ground_material)
    for ring, props, fid in items:
        x, y = enu_from_latlon(ring[:, 1], ring[:, 0], origin)
        fp = np.c_[x, y]
        c = fp.mean(0)
        if cxy is not None and math.hypot(c[0] - cxy[0], c[1] - cxy[1]) > radius_m:
            continue
        if bbox is not None and not (bbox[0] <= c[0] <= bbox[2] and bbox[1] <= c[1] <= bbox[3]):
            continue
        h = _parse_length(props.get("height"))
        source = "height"
        if h is None:
            lv = _parse_length(props.get("num_floors") or props.get("building:levels"))
            h = lv * level_height if lv is not None else default_height
            source = "levels" if lv is not None else "assumed"
        base = _parse_length(props.get("min_height"))
        if base is None:
            mf = _parse_length(props.get("min_floor"))
            base = mf * level_height if mf is not None else 0.0
        if h <= base and source == "assumed":              # a raised part of unknown height, as in from_osm
            h = base + default_height
        if h <= base:
            continue
        mat = material
        if use_materials:
            mat = _OVERTURE_MATERIAL.get(str(props.get("facade_material") or "").lower(), material)
        name = props.get("name") or ""
        if not name and isinstance(props.get("names"), dict):
            name = props["names"].get("primary") or ""
        try:
            g = float(np.min(terrain.height(fp[:, 0], fp[:, 1]))) if terrain is not None else 0.0
            scene.add_building(fp, height=h - base, base=base + g, material=mat, name=str(name),
                               osm_id=str(fid), tags=dict(props), height_source=source)
        except ValueError:
            continue
    _tell_assumed(scene, default_height)
    return scene


OVERTURE_S3 = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com"


def overture_releases(url: str = OVERTURE_S3):
    """Overture Maps releases available in the public bucket (newest last)."""
    import re
    import urllib.request

    with urllib.request.urlopen(f"{url}/?list-type=2&prefix=release/&delimiter=/", timeout=60) as r:
        text = r.read().decode()
    return sorted(re.findall(r"<Prefix>release/([^/<]+)/</Prefix>", text))


def _read_url(req, timeout: float = 120.0, tries: int = 4) -> bytes:
    """``urlopen(req).read()``, tried again after a dropped connection or a server error
    (5xx), waiting 1, 2 and 4 s. Other HTTP errors (a missing file) are raised at once."""
    import http.client
    import time
    import urllib.error
    import urllib.request

    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500 or k + 1 == tries:
                raise
        except (OSError, http.client.HTTPException):
            if k + 1 == tries:
                raise
        time.sleep(2 ** k)
    raise AssertionError("not reached")


class _HTTPRange:
    """Seekable read-only file over HTTP range requests (for parquet footers and row groups)."""

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        import urllib.request

        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        data = _read_url(req)
        self.pos += len(data)
        return data

    def readable(self):
        return True

    def seekable(self):
        return True

    @property
    def closed(self):
        return False


def fetch_overture(south: float, west: float, north: float, east: float, release: str | None = None,
                   out: str | None = None, cache_dir: str | None = None, url: str = OVERTURE_S3) -> dict:
    """Overture Maps buildings in a lat/lon box, anywhere on Earth, as GeoJSON.

    Reads the public GeoParquet release directly with HTTP range requests (needs
    ``pyarrow`` and ``shapely``: ``pip install pyarrow shapely``). The first call
    for a release builds an index of row-group bounding boxes (one footer read
    per file, about ten minutes) and caches it in ``cache_dir`` (default
    ``~/.cache/propagon/overture``); later boxes only download the row groups
    they need. Returns a FeatureCollection for :func:`from_geojson` and writes it
    to ``out`` if given. Data: see ``ATTRIBUTION["overture"]``.
    """
    import re
    import urllib.request

    try:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        import shapely
    except ImportError as e:            # pragma: no cover - optional dependency
        raise ImportError("fetch_overture needs pyarrow and shapely: pip install pyarrow shapely") from e
    release = release or overture_releases(url)[-1]
    cache = Path(cache_dir) if cache_dir else _default_cache("overture")
    cache.mkdir(parents=True, exist_ok=True)
    idx_file = cache / f"index_{release}.json"
    prefix = f"release/{release}/theme=buildings/type=building/"
    if idx_file.exists():
        index = json.loads(idx_file.read_text(encoding="utf-8"))
    else:
        keys, token = [], None
        while True:
            q = f"{url}/?list-type=2&prefix={prefix}"
            if token:
                import urllib.parse
                q += "&continuation-token=" + urllib.parse.quote(token, safe="")
            with urllib.request.urlopen(q, timeout=60) as r:
                text = r.read().decode()
            for blk in re.findall(r"<Contents>(.*?)</Contents>", text):
                keys.append((re.search(r"<Key>([^<]+)", blk).group(1), int(re.search(r"<Size>(\d+)", blk).group(1))))
            m = re.search(r"<NextContinuationToken>([^<]+)", text)
            if not m:
                break
            token = m.group(1)
        index = []
        for key, size in keys:
            md = pq.ParquetFile(_HTTPRange(f"{url}/{key}", size)).metadata
            names = [md.schema.column(i).path for i in range(md.num_columns)]
            ci = [names.index(f"bbox.{c}") for c in ("xmin", "ymin", "xmax", "ymax")]
            groups = []
            for g in range(md.num_row_groups):
                rg = md.row_group(g)
                st = [rg.column(i).statistics for i in ci]
                groups.append([st[0].min, st[1].min, st[2].max, st[3].max])
            index.append([key, size, groups])
        idx_file.write_text(json.dumps(index), encoding="utf-8")
    cols = ["id", "geometry", "bbox", "height", "min_height", "num_floors", "min_floor", "names",
            "facade_material", "roof_material"]
    feats = []
    for key, size, groups in index:
        sel = [g for g, b in enumerate(groups) if b[2] >= west and b[0] <= east and b[3] >= south and b[1] <= north]
        if not sel:
            continue
        t = pq.ParquetFile(_HTTPRange(f"{url}/{key}", size)).read_row_groups(sel, columns=cols)
        bb = t.column("bbox")
        m = pc.and_(pc.and_(pc.greater_equal(pc.struct_field(bb, "xmax"), west), pc.less_equal(pc.struct_field(bb, "xmin"), east)),
                    pc.and_(pc.greater_equal(pc.struct_field(bb, "ymax"), south), pc.less_equal(pc.struct_field(bb, "ymin"), north)))
        for r in t.filter(m).to_pylist():
            geom = shapely.geometry.mapping(shapely.from_wkb(r["geometry"]))
            props = {k: r[k] for k in ("height", "min_height", "num_floors", "min_floor",
                                        "facade_material", "roof_material") if r.get(k) is not None}
            if r.get("names") and r["names"].get("primary"):
                props["name"] = r["names"]["primary"]
            feats.append({"type": "Feature", "id": r["id"], "properties": props,
                          "geometry": json.loads(json.dumps(geom))})
    doc = {"type": "FeatureCollection", "features": feats,
           "attribution": ATTRIBUTION["overture"], "release": release}
    if out:
        Path(out).write_text(json.dumps(doc), encoding="utf-8")
    return doc


# --------------------------------------------------------------------------- #
# Meshes and generated cities
# --------------------------------------------------------------------------- #


def read_obj(path):
    """Vertices and triangle faces of a Wavefront OBJ (polygons are cut into triangles)."""
    v, f = [], []
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    for line in re.sub(r"\\[ \t]*\r?\n", " ", text).splitlines():
        s = line.split()
        if not s:
            continue
        if s[0] == "v":
            v.append([float(c) for c in s[1:4]])
        elif s[0] == "f":
            ids = [int(t.split("/")[0]) for t in s[1:]]
            ids = [i - 1 if i > 0 else len(v) + i for i in ids]
            f.append(ids)
    v = np.array(v, float)
    return v, np.array([t for ids in f for t in polygon_faces(v, ids)], int).reshape(-1, 3)


def read_ply(path):
    """Vertices and triangle faces of an ASCII or binary little/big-endian PLY."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end = raw.index(b"\n", end) + 1
    header = raw[:end].decode("ascii", errors="replace").splitlines()
    fmt = next(h.split()[1] for h in header if h.startswith("format"))
    elems, cur = [], None
    for h in header:
        s = h.split()
        if s and s[0] == "element":
            cur = [s[1], int(s[2]), []]
            elems.append(cur)
        elif s and s[0] == "property" and cur is not None:
            cur[2].append(s[1:])
    types = {"char": "b", "int8": "b", "uchar": "B", "uint8": "B", "short": "h", "int16": "h",
             "ushort": "H", "uint16": "H", "int": "i", "int32": "i", "uint": "I", "uint32": "I",
             "float": "f", "float32": "f", "double": "d", "float64": "d"}
    verts, faces = None, []

    def corners(props):
        """Which property lists the corners of a face (others hold texture coordinates)."""
        lists = [k for k, p in enumerate(props) if p[0] == "list"]
        named = [k for k in lists if props[k][-1] in ("vertex_indices", "vertex_index")]
        return (named or lists or [None])[0]

    if fmt == "ascii":
        rows = raw[end:].decode("ascii", errors="replace").split("\n")
        k = 0
        for name, n, props in elems:
            if name == "vertex":
                at = [[p[-1] for p in props].index(c) for c in "xyz"]
                verts = np.array([[float(s[c]) for c in at] for s in (r.split() for r in rows[k:k + n])]).reshape(-1, 3)
            elif name == "face":
                which = corners(props)
                for row in rows[k:k + n]:
                    s, pos = row.split(), 0
                    for j, p in enumerate(props):
                        size = int(s[pos]) if p[0] == "list" else 0
                        if j == which:
                            faces.append([int(x) for x in s[pos + 1:pos + 1 + size]])
                            break
                        pos += 1 + size
            k += n
    else:
        bo = "<" if "little" in fmt else ">"
        off = end
        for name, n, props in elems:
            if any(p[0] == "list" for p in props):
                which = corners(props) if name == "face" else None
                for _ in range(n):
                    for j, p in enumerate(props):
                        if p[0] == "list":
                            cnt_t, it = types[p[1]], types[p[2]]
                            (cnt,) = struct.unpack_from(bo + cnt_t, raw, off)
                            off += struct.calcsize(cnt_t)
                            if j == which:
                                faces.append(struct.unpack_from(bo + it * cnt, raw, off))
                            off += struct.calcsize(it) * cnt
                        else:
                            off += struct.calcsize(types[p[0]])
            else:
                dt = np.dtype([(p[-1], bo + types[p[0]]) for p in props])
                arr = np.frombuffer(raw, dtype=dt, count=n, offset=off)
                off += dt.itemsize * n
                if name == "vertex":
                    verts = np.c_[arr["x"], arr["y"], arr["z"]].astype(float)
    return verts, np.array([t for ids in faces for t in polygon_faces(verts, ids)], int).reshape(-1, 3)


def from_mesh(path, material="concrete", scale: float = 1.0, offset=(0.0, 0.0, 0.0),
              z_up: bool = True, origin=None) -> Scene:
    """Scene from an OBJ, PLY or STL mesh in metres. ``z_up=False`` converts a
    Y-up model (common in Blender/glTF exports) to Z-up."""
    p = Path(path)
    if p.suffix.lower() == ".stl":
        from .mesh import read_stl
        v, f = read_stl(p)
    else:
        v, f = read_ply(p) if p.suffix.lower() == ".ply" else read_obj(p)
    if not z_up:
        v = v[:, [0, 2, 1]] * np.array([1, -1, 1])
    v = v * scale + np.asarray(offset, float)
    s = Scene(origin=origin)
    s.add_mesh(v, f, material=material)
    return s


def city_grid(n_x: int = 4, n_y: int = 4, block: float = 60.0, street: float = 20.0,
              height=(12.0, 40.0), seed: int | None = 0, material="concrete") -> Scene:
    """A Manhattan-style grid of rectangular blocks, ``block`` metres wide,
    separated by ``street`` metre streets, centred on the origin. ``height`` is
    a fixed value or a (min, max) range drawn uniformly per block."""
    rng = np.random.default_rng(seed)
    s = Scene()
    pitch = block + street
    x0 = -(n_x * pitch - street) / 2
    y0 = -(n_y * pitch - street) / 2
    for i in range(n_x):
        for j in range(n_y):
            h = float(rng.uniform(*height)) if np.ndim(height) else float(height)
            x, y = x0 + i * pitch, y0 + j * pitch
            s.add_building([[x, y], [x + block, y], [x + block, y + block], [x, y + block]],
                           height=h, material=material, name=f"block {i},{j}")
    return s
