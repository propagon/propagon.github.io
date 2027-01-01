"""Scene files: Mitsuba XML (the format Sionna RT and Blender's Mitsuba add-on
use), glTF 2.0 (``.gltf`` / ``.glb``) and plain meshes, in and out.

>>> import propagon as pg
>>> scene = pg.load_scene("street_canyon/scene.xml")   # Mitsuba XML + PLY meshes
>>> scene = pg.load_scene("campus.glb")               # glTF 2.0 from Blender, SketchUp, ...
>>> pg.save_scene(scene, "out/scene.xml", fc=3.5e9)   # back to Mitsuba XML (Sionna RT can read it)
>>> pg.save_scene(scene, "out/scene.glb")             # glTF for Blender or a web viewer

Materials
---------
* Mitsuba ``itu-radio-material`` (``type`` = ``concrete``, ``glass``, ...,
  optional ``thickness``) maps to Propagon's ITU-R P.2040 materials
  ``"itu-concrete"``, ``"itu-glass"``, ... A thickness other than the default
  gives a copy named ``"itu-glass 0.1 m"``.
* Mitsuba ``radio-material`` with ``relative_permittivity``, ``conductivity``
  and ``thickness`` becomes a frequency-flat :class:`~propagon.materials.Material`
  named after the bsdf id.
* Any other bsdf or glTF material is matched by name: a known Propagon
  material name, or a word such as ``concrete``, ``brick``, ``glass``,
  ``metal``, ``wood``, ``marble``, ``ground`` in it. Unmatched names get
  ``default_material`` and are listed in ``scene.import_report["unmatched"]``.
* ``scattering_coefficient`` and ``xpd_coefficient`` found in the file are
  kept in ``scene.import_report`` so they can be passed to the ray tracer.

Ground
------
Propagon scenes normally have an infinite ground plane at ``scene.ground_z``.
Scene files usually model the ground as a mesh. With ``ground="auto"`` the
largest flat horizontal shape at the bottom of the scene that covers at least
half of its footprint becomes the ground plane (its height and material) and
is not added as a mesh; a file without such a shape gets no ground plane
(``scene.ground_plane = False``), like in Sionna RT. ``ground="keep"`` keeps
every shape as a mesh and adds no plane; ``ground="plane"`` adds a plane at the
lowest point when no ground shape is found.
"""
from __future__ import annotations

import base64
import dataclasses
import json
import math
import re
import struct
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .materials import MATERIALS, Material, get_material, material_from_dict, material_to_dict
from .scene import Scene, read_obj, read_ply

__all__ = ["load_scene", "save_scene", "load_mitsuba", "save_mitsuba", "load_gltf", "save_gltf",
           "scene_meshes", "material_for"]

# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
_KEYWORDS = [  # (word in a name, Propagon material), first match wins
    ("very_dry_ground", "itu-very-dry-ground"), ("medium_dry_ground", "itu-medium-dry-ground"),
    ("wet_ground", "itu-wet-ground"), ("ceiling_board", "itu-ceiling-board"),
    ("ceilingboard", "itu-ceiling-board"), ("plasterboard", "itu-plasterboard"),
    ("chipboard", "itu-chipboard"), ("plywood", "itu-plywood"), ("floorboard", "itu-floorboard"),
    ("vinyl", "itu-vinyl-tile"), ("carpet", "itu-carpet-tile"), ("acrylic", "itu-clear-acrylic"),
    ("asphalt", "itu-asphalt-concrete"), ("concrete", "itu-concrete"), ("brick", "itu-brick"),
    ("glass", "itu-glass"), ("window", "itu-glass"), ("metal", "itu-metal"), ("steel", "itu-metal"),
    ("alumin", "itu-metal"), ("iron", "itu-metal"), ("wood", "itu-wood"), ("marble", "itu-marble"),
    ("stone", "itu-marble"), ("ground", "itu-medium-dry-ground"), ("terrain", "itu-medium-dry-ground"),
    ("grass", "itu-medium-dry-ground"), ("soil", "itu-medium-dry-ground"), ("road", "itu-asphalt-concrete"),
]


def _itu(type_name: str) -> Material:
    key = "itu-" + str(type_name).strip().lower().replace("_", "-").replace(" ", "-")
    if key not in MATERIALS:
        raise KeyError(f"unknown ITU material type {type_name!r}")
    return MATERIALS[key]


def _with_thickness(m: Material, thickness) -> Material:
    if thickness is None or abs(float(thickness) - m.thickness) < 1e-12:
        return m
    return dataclasses.replace(m, name=f"{m.name} {float(thickness):g} m", thickness=float(thickness))


def material_for(name: str, default="itu-concrete"):
    """Propagon material for a material name found in a scene file, or
    ``None`` if nothing matches (see the module notes)."""
    s = str(name or "").strip()
    low = s.lower()
    for cand in (low, low.replace("_", "-"), re.sub(r"^(mat[-_])", "", low).replace("_", "-")):
        if cand in MATERIALS:
            return MATERIALS[cand]
        if cand.startswith("itu-") and cand in MATERIALS:
            return MATERIALS[cand]
    flat = low.replace("-", "_").replace(" ", "_")
    for word, mat in _KEYWORDS:
        if word in flat:
            return MATERIALS[mat]
    return None


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _floats(v) -> list:
    return [float(t) for t in re.split(r"[,\s]+", str(v).strip()) if t]


def _rot(axis, angle_deg) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = math.radians(float(angle_deg))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
    M = np.eye(4)
    M[:3, :3] = R
    return M


def _apply(M, v):
    v = np.asarray(v, float)
    return v @ M[:3, :3].T + M[:3, 3]


def _icosphere(sub=3):
    from .mesh import icosphere
    return icosphere(sub)


def _primitive(kind: str, params: dict):
    """Vertices and faces of a Mitsuba built-in shape in its own frame."""
    if kind == "rectangle":
        v = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
        return v, np.array([[0, 1, 2], [0, 2, 3]])
    if kind == "cube":
        v = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], float)
        f = [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
             [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]
        return v, np.array(f)
    if kind == "disk":
        n = 48
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        v = np.r_[[[0, 0, 0]], np.c_[np.cos(t), np.sin(t), np.zeros(n)]]
        return v, np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)])
    if kind == "sphere":
        v, f = _icosphere(3)
        r = float(params.get("radius", 1.0))
        c = np.asarray(params.get("center", (0, 0, 0)), float)
        return v * r + c, f
    if kind == "cylinder":
        n = 48
        p0 = np.asarray(params.get("p0", (0, 0, 0)), float)
        p1 = np.asarray(params.get("p1", (0, 0, 1)), float)
        r = float(params.get("radius", 1.0))
        ax = p1 - p0
        ax_n = ax / np.linalg.norm(ax)
        u = np.cross(ax_n, [1, 0, 0] if abs(ax_n[0]) < 0.9 else [0, 1, 0])
        u /= np.linalg.norm(u)
        w = np.cross(ax_n, u)
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w)
        v = np.r_[p0 + ring, p1 + ring]
        f = []
        for i in range(n):
            j = (i + 1) % n
            f += [[i, j, n + j], [i, n + j, n + i]]
        return v, np.array(f)
    raise ValueError(f"unsupported Mitsuba shape type {kind!r}")


# ---------------------------------------------------------------------------
# Mitsuba XML
# ---------------------------------------------------------------------------
class _MitsubaReader:
    def __init__(self, path, default_material, variables):
        self.path = Path(path)
        self.base = self.path.parent
        self.defaults = dict(variables or {})
        self.default_material = default_material
        self.bsdfs: dict = {}
        self.report = {"unmatched": [], "skipped": [], "scattering_coefficient": {}, "xpd_coefficient": {}}

    def sub(self, s):
        if s is None:
            return s
        return re.sub(r"\$(\w+)", lambda m: str(self.defaults.get(m.group(1), m.group(0))), str(s))

    def props(self, el) -> dict:
        out = {}
        for c in el:
            name = c.get("name")
            if name is None:
                continue
            val = self.sub(c.get("value"))
            tag = c.tag
            if tag in ("float", "integer"):
                out[name] = float(val)
            elif tag == "boolean":
                out[name] = str(val).lower() == "true"
            elif tag in ("point", "vector"):
                out[name] = _floats(val) if val is not None else [float(self.sub(c.get(k, 0))) for k in "xyz"]
            elif tag in ("rgb", "spectrum"):
                out[name] = val
            elif tag == "string":
                out[name] = val
        return out

    def transform(self, el) -> np.ndarray:
        M = np.eye(4)
        for op in el:
            T = np.eye(4)
            g = lambda k, d=0.0: float(self.sub(op.get(k, d)))   # noqa: E731
            if op.tag == "translate":
                v = _floats(self.sub(op.get("value"))) if op.get("value") else [g("x"), g("y"), g("z")]
                T[:3, 3] = v
            elif op.tag == "scale":
                if op.get("value") is not None:
                    v = _floats(self.sub(op.get("value")))
                    v = v * 3 if len(v) == 1 else v
                else:
                    v = [g("x", 1.0), g("y", 1.0), g("z", 1.0)]
                T[:3, :3] = np.diag(v)
            elif op.tag == "rotate":
                axis = _floats(self.sub(op.get("value"))) if op.get("value") else [g("x"), g("y"), g("z")]
                T = _rot(axis, g("angle"))
            elif op.tag == "matrix":
                m = _floats(self.sub(op.get("value")))
                T = np.array(m[:16]).reshape(4, 4) if len(m) >= 16 else np.eye(4)
                if len(m) == 9:
                    T = np.eye(4)
                    T[:3, :3] = np.array(m).reshape(3, 3)
            elif op.tag == "lookat":
                o = np.array(_floats(self.sub(op.get("origin"))))
                t = np.array(_floats(self.sub(op.get("target"))))
                up = np.array(_floats(self.sub(op.get("up", "0 0 1"))))
                d = (t - o) / np.linalg.norm(t - o)
                left = np.cross(up, d)
                left /= np.linalg.norm(left)
                nu = np.cross(d, left)
                T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = left, nu, d, o
            M = T @ M
        return M

    def material(self, el):
        """Material of a bsdf element (follows twosided/mask wrappers)."""
        bid = el.get("id", "")
        typ = el.get("type", "")
        inner = [c for c in el if c.tag == "bsdf"]
        if typ == "absorber-radio-material":
            from .materials import MATERIALS
            nm = re.sub(r"^mat[-_]", "", bid) or "absorber"
            return MATERIALS["absorber"] if nm == "absorber" else dataclasses.replace(MATERIALS["absorber"], name=nm)
        if typ not in ("itu-radio-material", "radio-material"):
            m = material_for(bid)
            if m is not None:
                return m
            if inner:
                return self.material(inner[0]) if inner[0].get("id") or inner[0].get("type") in (
                    "itu-radio-material", "radio-material", "twosided", "mask") else self._by_name(bid)
        p = self.props(el)
        for key in ("scattering_coefficient", "xpd_coefficient"):
            if key in p:
                self.report[key][bid] = float(p[key])
        if typ == "itu-radio-material":
            return _with_thickness(_itu(p.get("type", "concrete")), p.get("thickness"))
        if typ == "radio-material":
            if "type" in p and p["type"] not in (None, "", "custom"):
                return _with_thickness(_itu(p["type"]), p.get("thickness"))
            return Material(name=bid or "radio-material", a=float(p.get("relative_permittivity", 1.0)), b=0.0,
                            c=float(p.get("conductivity", 0.0)), d=0.0, thickness=float(p.get("thickness", 0.1)),
                            source="Mitsuba radio-material")
        return self._by_name(bid)

    def _by_name(self, name):
        m = material_for(name)
        if m is None:
            if name not in self.report["unmatched"]:
                self.report["unmatched"].append(name)
            m = get_material(self.default_material)
        return m

    def read(self, root):
        shapes = []
        for el in root:
            if el.tag == "default":
                self.defaults.setdefault(el.get("name"), el.get("value"))
        for el in root.iter("bsdf"):
            if el.get("id"):
                self.bsdfs[el.get("id")] = el
        for el in root:
            if el.tag == "shape":
                shapes.append(self.shape(el))
            elif el.tag == "include":
                sub = _MitsubaReader(self.base / self.sub(el.get("filename")), self.default_material, self.defaults)
                sub.bsdfs = dict(self.bsdfs)
                shapes += sub.read(ET.parse(sub.path).getroot())
                for k in self.report:
                    if isinstance(self.report[k], list):
                        self.report[k] += sub.report[k]
                    else:
                        self.report[k].update(sub.report[k])
        return [s for s in shapes if s is not None]

    def shape(self, el):
        kind = el.get("type")
        sid = el.get("id") or el.get("name") or ""
        p = self.props(el)
        try:
            if kind in ("ply", "obj", "stl"):
                fn = self.base / p["filename"]
                if kind == "ply":
                    v, f = read_ply(fn)
                elif kind == "obj":
                    v, f = read_obj(fn)
                else:
                    from .mesh import read_stl
                    v, f = read_stl(fn)
            elif kind in ("rectangle", "cube", "disk", "sphere", "cylinder"):
                v, f = _primitive(kind, p)
            else:
                self.report["skipped"].append(f"{sid or '?'} (type {kind})")
                return None
        except (OSError, KeyError, ValueError) as e:
            self.report["skipped"].append(f"{sid or '?'} ({e})")
            return None
        M = np.eye(4)
        for c in el:
            if c.tag == "transform":
                M = self.transform(c) @ M
        v = _apply(M, v)
        mat = None
        for c in el:
            if c.tag == "ref" and (c.get("name") in (None, "bsdf")) and c.get("id") in self.bsdfs:
                mat = self.material(self.bsdfs[c.get("id")])
            elif c.tag == "ref" and c.get("id") not in self.bsdfs:
                mat = self._by_name(c.get("id"))
            elif c.tag == "bsdf" and (c.get("id") or c.get("type") in ("itu-radio-material", "radio-material", "absorber-radio-material")
                                      or any(x.tag == "bsdf" for x in c)):
                mat = self.material(c)
        if mat is None:
            mat = self._by_name(sid)
        name = re.sub(r"^mesh-", "", sid)
        return dict(name=name, vertices=v, faces=np.asarray(f, int), material=mat)


def _flat_ground(shapes):
    """Index of the shape to use as the ground plane, or None."""
    if not shapes:
        return None
    allv = np.concatenate([s["vertices"] for s in shapes])
    lo, hi = allv.min(0), allv.max(0)
    full = max((hi[0] - lo[0]) * (hi[1] - lo[1]), 1e-9)
    best, area_best = None, 0.0
    for i, s in enumerate(shapes):
        v = s["vertices"]
        if not len(v):
            continue
        zspan = v[:, 2].max() - v[:, 2].min()
        ext = max(np.ptp(v[:, 0]), np.ptp(v[:, 1]), 1.0)
        if zspan > 1e-3 * ext + 1e-6 or v[:, 2].mean() > lo[2] + 0.5:
            continue
        a = np.ptp(v[:, 0]) * np.ptp(v[:, 1])
        if a >= 0.5 * full and a > area_best:
            best, area_best = i, a
    return best


def _build(shapes, ground, objects, origin, report, default_ground):
    scene = Scene(origin=origin, ground_material=default_ground)
    if ground not in ("auto", "keep", "plane"):
        raise ValueError('ground must be "auto", "keep" or "plane"')
    gi = _flat_ground(shapes) if ground in ("auto", "plane") else None
    if gi is not None:
        g = shapes[gi]
        scene.ground_z = float(g["vertices"][:, 2].mean())
        scene.ground_material = g["material"]
        report["ground"] = dict(shape=g["name"], z=scene.ground_z, material=g["material"].name)
    elif shapes and ground in ("auto", "plane", "keep"):
        scene.ground_z = float(min(s["vertices"][:, 2].min() for s in shapes if len(s["vertices"])))
        scene.ground_plane = ground == "plane"
        report["ground"] = dict(shape=None, z=scene.ground_z,
                                material=scene.ground_material.name if scene.ground_plane else None)
    want = set()
    if objects is True or objects == "all":
        want = {s["name"] for s in shapes}
    elif callable(objects):
        want = {s["name"] for s in shapes if objects(s["name"])}
    elif objects:
        want = set(objects)
    from .objects import mesh_object
    seen = set()
    for i, s in enumerate(shapes):
        if i == gi or not len(s["faces"]):
            continue
        if s["name"] in want:
            nm = s["name"]
            k = 2
            while nm in seen:
                nm = f"{s['name']} {k}"
                k += 1
            seen.add(nm)
            v = s["vertices"]
            c = v.mean(0)
            c[2] = v[:, 2].min()
            scene.add_object(mesh_object(v - c, s["faces"], name=nm, material=s["material"], position=c))
        else:
            scene.add_mesh(s["vertices"], s["faces"], material=s["material"], name=s["name"])
    scene.import_report = report
    return scene


def load_mitsuba(path, ground: str = "auto", objects=None, default_material="itu-concrete",
                 variables: dict | None = None, origin=None) -> Scene:
    """Scene from a Mitsuba 3 XML file (Sionna RT scenes, Blender + Mitsuba add-on).

    Reads ``ply``, ``obj`` and ``stl`` shapes and the built-in ``rectangle``,
    ``cube``, ``disk``, ``sphere`` and ``cylinder`` with their ``transform``
    (translate, rotate, scale, matrix, lookat), ``<default>``/``$name``
    variables, ``<include>`` and ``bsdf`` materials (see the module notes).

    ``objects``: shape names (without Sionna's ``mesh-`` prefix), ``"all"`` or
    a function of the name; those shapes become movable
    :class:`~propagon.objects.SceneObject` s, the rest static meshes.
    ``scene.import_report`` lists unmatched materials, skipped shapes, the
    ground plane used and any scattering/XPD coefficients.
    """
    r = _MitsubaReader(path, default_material, variables)
    root = ET.parse(path).getroot()
    shapes = r.read(root)
    return _build(shapes, ground, objects, origin, r.report, "itu-medium-dry-ground")


def _write_ply(path, v, f):
    v = np.asarray(v, "<f4")
    f = np.asarray(f, "<i4")
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            f"element face {len(f)}\nproperty list uchar int vertex_index\nend_header\n").encode()
    face = np.zeros(len(f), dtype=[("n", "u1"), ("i", "<i4", 3)])
    face["n"] = 3
    face["i"] = f
    with open(path, "wb") as fh:
        fh.write(head)
        fh.write(v.tobytes())
        fh.write(face.tobytes())


def _weld(tris):
    from .mesh import weld
    v = tris.reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    return weld(v, f, tol=1e-6)


def scene_meshes(scene: Scene, ground_size="auto"):
    """The scene as a list of named meshes ``dict(name, slug, vertices, faces,
    material, kind)``: one per building material, one per named mesh, one per
    object, and a square ground (``ground_size`` metres, ``"auto"`` = scene
    footprint plus 20 %, ``None`` = no ground). A terrain that the scene holds
    without triangles (``mesh=False``) is one more mesh, thinned out to at most
    about 500,000 triangles. Used by :func:`save_scene` and the viewer."""
    groups: dict = {}
    order = []

    def put(key, tris, mat, kind, name):
        if key not in groups:
            groups[key] = dict(name=name, tris=[], material=mat, kind=kind)
            order.append(key)
        groups[key]["tris"].append(tris)

    objs = list(scene.objects.values())
    for b in scene._all_blocks():
        mats = b["mats"]
        if "obj" in b:
            o = objs[b["obj"]]
            put(("obj", o.name), b["tris"], scene.materials[mats[0]], "object", o.name)
            continue
        for m in np.unique(mats):
            sel = mats == m
            mat = scene.materials[m]
            if b["building"] >= 0:
                put(("bld", int(m)), b["tris"][sel], mat, "building", f"buildings {mat.name}")
            else:
                nm = b.get("name") or f"mesh {mat.name}"
                put(("mesh", nm, int(m)), b["tris"][sel], mat, "mesh", nm)
    ter = getattr(scene, "terrain", None)
    if ter is not None and not getattr(scene, "terrain_mesh", True):
        v, f = ter.mesh(max(1, int(np.ceil(np.sqrt(ter.z.size / 250_000)))))
        put(("terrain",), v[f], next((q for q in scene.materials if q.name == ter.material), None) or get_material(ter.material),
            "mesh", "terrain")
    out = []
    used = set()
    for k in order:
        g = groups[k]
        v, f = _weld(np.concatenate(g["tris"]))
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", g["name"]).strip("_") or "mesh"
        base, i = slug, 2
        while slug in used:
            slug = f"{base}_{i}"
            i += 1
        used.add(slug)
        out.append(dict(name=g["name"], slug=slug, vertices=v, faces=f, material=g["material"], kind=g["kind"]))
    if ground_size is not None and getattr(scene, "ground_plane", True):
        lo, hi = scene.bounds() if out else (np.array([-50.0, -50, 0]), np.array([50.0, 50, 0]))
        c = 0.5 * (lo[:2] + hi[:2])
        if ground_size == "auto":
            h = 0.6 * max(hi[0] - lo[0], hi[1] - lo[1], 10.0)
        else:
            h = 0.5 * float(ground_size)
        z = scene.ground_z
        v = np.array([[c[0] - h, c[1] - h, z], [c[0] + h, c[1] - h, z], [c[0] + h, c[1] + h, z],
                      [c[0] - h, c[1] + h, z]])
        out.append(dict(name="ground", slug="ground" if "ground" not in used else "ground_plane", vertices=v, faces=np.array([[0, 1, 2], [0, 2, 3]]),
                        material=scene.ground_material, kind="ground"))
    return out


def _place(known: list, m: Material) -> int:
    """Index of a material in ``known``, which grows. Materials that share a name can differ."""
    for i, x in enumerate(known):
        if x is m or x == m:
            return i
    known.append(m)
    return len(known) - 1


def _itu_type(m: Material):
    """(type, thickness) if ``m`` is an ITU material Sionna knows by name."""
    base = m.name.split(" ")[0]
    if base.startswith("itu-") and base in MATERIALS and base != "itu-vacuum":
        ref = MATERIALS[base]
        if (ref.a, ref.b, ref.c, ref.d, ref.bands) == (m.a, m.b, m.c, m.d, m.bands) and not m.layers and m.permeability == 1.0:
            return base[4:].replace("-", "_"), m.thickness
    return None


def save_mitsuba(scene: Scene, path, fc: float | None = None, ground_size="auto",
                 scattering_coefficient: dict | None = None) -> Path:
    """Write the scene as Mitsuba XML with binary PLY meshes in ``meshes/``
    next to it, readable by Sionna RT's ``load_scene`` (use
    ``merge_shapes=False`` there to keep objects separate).

    ITU-R P.2040 materials are written as ``itu-radio-material``; any other
    material as a ``radio-material`` with its permittivity and conductivity at
    ``fc`` (needed then). Each object keeps its name; buildings are grouped by
    material. ``scattering_coefficient`` (material name -> S) is written into
    the materials. The format has no layered or magnetic walls: a warning names
    those that are written with their outer layer or as not magnetic."""
    path = Path(path)
    mesh_dir = path.parent / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    meshes = scene_meshes(scene, ground_size)
    S = scattering_coefficient or {}
    known, ids, lines = [], [], []
    for m in meshes:
        mat = m["material"]
        if _place(known, mat) < len(ids):
            continue
        lost = [what for what, x in (("layers", mat.layers), ("permeability", mat.permeability != 1.0),
                                     ("inner structure", mat.surface is not None)) if x]
        if lost:
            warnings.warn(f"a Mitsuba file cannot hold the {' and '.join(lost)} of the material {mat.name!r}", stacklevel=2)
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", mat.name)
        if "itu-" + slug.replace("_", "-") in MATERIALS:      # Sionna RT refuses "mat-concrete" and the like
            slug = "propagon-" + slug
        mid = base = "mat-" + slug
        k = 2
        while mid in ids:
            mid, k = f"{base}_{k}", k + 1
        ids.append(mid)
        extra = f'    <float name="scattering_coefficient" value="{float(S[mat.name]):g}"/>\n' if mat.name in S else ""
        it = _itu_type(mat)
        if getattr(mat, "absorber", False):
            lines.append(f'  <bsdf type="absorber-radio-material" id="{mid}"/>\n')
        elif it:
            lines.append(f'  <bsdf type="itu-radio-material" id="{mid}">\n'
                         f'    <string name="type" value="{it[0]}"/>\n'
                         f'    <float name="thickness" value="{it[1]:g}"/>\n{extra}  </bsdf>\n')
        else:
            if fc is None:
                raise ValueError(f"material {mat.name!r} is not an ITU-R P.2040 material: give fc to "
                                 "write its permittivity and conductivity")
            lines.append(f'  <bsdf type="radio-material" id="{mid}">\n'
                         f'    <float name="relative_permittivity" value="{mat.relative_permittivity(fc):.8g}"/>\n'
                         f'    <float name="conductivity" value="{mat.conductivity(fc):.8g}"/>\n'
                         f'    <float name="thickness" value="{mat.thickness:g}"/>\n{extra}  </bsdf>\n')
    shapes = []
    for m in meshes:
        fn = f"meshes/{m['slug']}.ply"
        _write_ply(path.parent / fn, m["vertices"], m["faces"])
        shapes.append(f'  <shape type="ply" id="mesh-{m["slug"]}">\n'
                      f'    <string name="filename" value="{fn}"/>\n'
                      f'    <boolean name="face_normals" value="true"/>\n'
                      f'    <ref id="{ids[_place(known, m["material"])]}" name="bsdf"/>\n  </shape>\n')
    path.write_text('<scene version="2.1.0">\n  <!-- written by Propagon -->\n' + "".join(lines)
                    + "".join(shapes) + "</scene>\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# glTF 2.0
# ---------------------------------------------------------------------------
_CT = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_LOOKS = ("KHR_materials_", "KHR_texture_", "KHR_lights_", "EXT_texture_", "KHR_xmp")   # extensions without shapes
_Y2Z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)   # glTF Y-up -> Z-up


def _quat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T     # column-major
    M = np.eye(4)
    S = np.diag(n.get("scale", [1, 1, 1]))
    R = _quat(n.get("rotation", [0, 0, 0, 1]))
    M[:3, :3] = R @ S
    M[:3, 3] = n.get("translation", [0, 0, 0])
    return M


def load_gltf(path, ground: str = "auto", objects=None, default_material="itu-concrete",
              z_up: bool = False, origin=None) -> Scene:
    """Scene from a glTF 2.0 file (``.gltf`` with its buffers, or ``.glb``).

    glTF is Y-up; the model is turned to Propagon's Z-up unless ``z_up=True``
    (for files already exported Z-up). Triangle, strip and fan primitives of
    every node of the default scene are read with their transforms. Each
    primitive's material is matched by name, or by ``extras.propagon_material``
    as written by :func:`save_gltf`. Mesh (node) names are kept; ``objects``
    and ``ground`` work as in :func:`load_mitsuba`."""
    path = Path(path)
    raw = path.read_bytes()
    bin_chunk = None
    if raw[:4] == b"glTF":
        off, js = 12, None
        while off < len(raw):
            ln, typ = struct.unpack_from("<I4s", raw, off)
            data = raw[off + 8: off + 8 + ln]
            if typ == b"JSON":
                js = json.loads(data.decode("utf-8"))
            elif typ == b"BIN\x00":
                bin_chunk = data
            off += 8 + ln
        g = js
    else:
        g = json.loads(raw.decode("utf-8"))
    missing = [x for x in g.get("extensionsRequired", []) if not x.startswith(_LOOKS) and x != "KHR_mesh_quantization"]
    if missing:
        raise ValueError(f"{path.name} needs {', '.join(missing)}, which Propagon cannot read: "
                         "export the model without mesh compression")
    buffers = []
    for b in g.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(bin_chunk)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            from urllib.parse import unquote
            buffers.append((path.parent / unquote(uri)).read_bytes())

    def accessor(i):
        a = g["accessors"][i]
        nc = _NC[a["type"]]
        ct = _CT[a["componentType"]]
        cnt = a["count"]

        def values(view, offset, ct, nc, cnt):
            bv = g["bufferViews"][view]
            buf = buffers[bv["buffer"]]
            start = bv.get("byteOffset", 0) + offset
            size = struct.calcsize(ct)
            stride = bv.get("byteStride", size * nc)
            if stride == size * nc:
                return np.frombuffer(buf, dtype="<" + ct, count=cnt * nc, offset=start).reshape(cnt, nc)
            return np.stack([np.frombuffer(buf, dtype="<" + ct, count=nc, offset=start + k * stride)
                             for k in range(cnt)])
        arr = values(a["bufferView"], a.get("byteOffset", 0), ct, nc, cnt) if "bufferView" in a else np.zeros((cnt, nc), ct)
        if "sparse" in a:                                       # some elements have other values
            sp = a["sparse"]
            at, to = sp["indices"], sp["values"]
            arr = arr.copy()
            arr[values(at["bufferView"], at.get("byteOffset", 0), _CT[at["componentType"]], 1, sp["count"]).ravel()] = \
                values(to["bufferView"], to.get("byteOffset", 0), ct, nc, sp["count"])
        if ct == "f":
            return arr.astype(float)
        if a.get("normalized"):                                 # integers that stand for -1..1 or 0..1
            return np.maximum(arr / float(np.iinfo(ct).max), -1.0)
        return arr.astype(np.int64)

    report = {"unmatched": [], "skipped": [], "scattering_coefficient": {}, "xpd_coefficient": {}}

    def mat_of(prim):
        if "material" not in prim:
            return get_material(default_material)
        gm = g["materials"][prim["material"]]
        ex = gm.get("extras", {}) or {}
        if "propagon_material" in ex:
            p = ex["propagon_material"]
            if isinstance(p, dict) and "f_range_ghz" in p:                  # all values
                m = material_from_dict(p)
                return MATERIALS[m.name] if MATERIALS.get(m.name) == m else m
            if isinstance(p, dict):
                if p.get("absorber"):
                    return dataclasses.replace(MATERIALS["absorber"], name=p["name"])
                known = MATERIALS.get(p["name"].split(" ")[0])
                if known is not None and (known.a, known.b, known.c, known.d) == (p["a"], p["b"], p["c"], p["d"]):
                    return _with_thickness(known, p.get("thickness"))
                return Material(name=p["name"], a=p["a"], b=p["b"], c=p["c"], d=p["d"],
                                thickness=p.get("thickness", 0.2), source=p.get("source", "glTF"))
            m = material_for(p)
            if m is not None:
                return m
        name = gm.get("name", "")
        m = material_for(name)
        if m is None:
            if name not in report["unmatched"]:
                report["unmatched"].append(name)
            m = get_material(default_material)
        return m

    shapes = []
    W = np.eye(4) if z_up else _Y2Z

    def visit(ni, M):
        n = g["nodes"][ni]
        M = M @ _node_matrix(n)
        if "mesh" in n:
            mesh = g["meshes"][n["mesh"]]
            name = n.get("name") or mesh.get("name") or f"mesh {n['mesh']}"
            for prim in mesh.get("primitives", []):
                mode = prim.get("mode", 4)
                if mode not in (4, 5, 6) or "POSITION" not in prim.get("attributes", {}):
                    report["skipped"].append(f"{name} (primitive mode {mode})")
                    continue
                v = accessor(prim["attributes"]["POSITION"])[:, :3]
                idx = accessor(prim["indices"]).ravel() if "indices" in prim else np.arange(len(v))
                if mode == 4:
                    f = idx[: len(idx) // 3 * 3].reshape(-1, 3)
                elif mode == 5:
                    f = np.array([[idx[k], idx[k + 1], idx[k + 2]] if k % 2 == 0 else
                                  [idx[k + 1], idx[k], idx[k + 2]] for k in range(len(idx) - 2)])
                else:
                    f = np.array([[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)])
                shapes.append(dict(name=name, vertices=_apply(M, v), faces=f.reshape(-1, 3), material=mat_of(prim)))
        for c in n.get("children", []):
            visit(c, M)

    sc = g.get("scenes", [{"nodes": list(range(len(g.get("nodes", []))))}])[g.get("scene", 0)]
    for ni in sc.get("nodes", []):
        visit(ni, W)
    return _build(shapes, ground, objects, origin, report, "itu-medium-dry-ground")


_PALETTE = {"itu-concrete": (0.62, 0.62, 0.60), "itu-brick": (0.66, 0.36, 0.28), "itu-glass": (0.55, 0.75, 0.85),
            "itu-metal": (0.72, 0.74, 0.78), "itu-wood": (0.60, 0.45, 0.30), "itu-marble": (0.85, 0.84, 0.80),
            "ground": (0.35, 0.40, 0.33)}


def _color(mat: Material, kind: str):
    if kind == "ground":
        return _PALETTE["ground"]
    base = mat.name.split(" ")[0]
    if base not in _PALETTE:
        m = material_for(base)
        base = m.name if m is not None else base
    if base in _PALETTE:
        return _PALETTE[base]
    h = sum(ord(c) for c in mat.name) % 360 / 360.0
    import colorsys
    return colorsys.hls_to_rgb(h, 0.6, 0.35)


def save_gltf(scene: Scene, path, ground_size="auto") -> Path:
    """Write the scene as glTF 2.0 (``.glb`` binary or ``.gltf`` with the
    buffer embedded), Y-up as the format requires. Each mesh keeps its name;
    each material stores its Propagon parameters in ``extras`` so
    :func:`load_gltf` reads them back exactly."""
    path = Path(path)
    meshes = scene_meshes(scene, ground_size)
    blob = bytearray()
    g = {"asset": {"version": "2.0", "generator": "Propagon"}, "scene": 0, "scenes": [{"nodes": []}],
         "nodes": [], "meshes": [], "materials": [], "accessors": [], "bufferViews": [], "buffers": []}
    known, mat_idx = [], {}
    Zi = np.linalg.inv(_Y2Z)
    for m in meshes:
        mat = m["material"]
        key = (_place(known, mat), m["kind"] == "ground")
        if key not in mat_idx:
            mat_idx[key] = len(g["materials"])
            col = _color(mat, m["kind"])
            g["materials"].append({
                "name": mat.name, "doubleSided": True,
                "pbrMetallicRoughness": {"baseColorFactor": [*col, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9},
                "extras": {"propagon_material": material_to_dict(mat)}})
        v = _apply(Zi, m["vertices"]).astype("<f4")
        f = np.asarray(m["faces"], "<u4")
        for arr, target in ((v, 34962), (f, 34963)):
            while len(blob) % 4:
                blob.append(0)
            g["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": arr.nbytes, "target": target})
            blob += arr.tobytes()
        nv = len(g["bufferViews"])
        g["accessors"].append({"bufferView": nv - 2, "componentType": 5126, "count": len(v), "type": "VEC3",
                               "min": v.min(0).tolist(), "max": v.max(0).tolist()})
        g["accessors"].append({"bufferView": nv - 1, "componentType": 5125, "count": f.size, "type": "SCALAR"})
        na = len(g["accessors"])
        g["meshes"].append({"name": m["name"], "primitives": [
            {"attributes": {"POSITION": na - 2}, "indices": na - 1, "material": mat_idx[key], "mode": 4}]})
        g["nodes"].append({"name": m["name"], "mesh": len(g["meshes"]) - 1, "extras": {"kind": m["kind"]}})
        g["scenes"][0]["nodes"].append(len(g["nodes"]) - 1)
    while len(blob) % 4:
        blob.append(0)
    if path.suffix.lower() == ".gltf":
        g["buffers"].append({"byteLength": len(blob),
                             "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(blob)).decode()})
        path.write_text(json.dumps(g), encoding="utf-8")
        return path
    g["buffers"].append({"byteLength": len(blob)})
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(js), b"JSON") + js)
        fh.write(struct.pack("<I4s", len(blob), b"BIN\x00") + bytes(blob))
    return path


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
def _is_osm(path) -> bool:
    """Data of OpenStreetMap, also when an answer of its Overpass API was kept as ``.json`` or ``.xml``."""
    p = Path(path)
    if p.suffix.lower() in (".xml", ".json"):
        with open(p, encoding="utf-8", errors="replace") as f:
            head = f.read(4000)
        return "<osm" in head or '"elements"' in head
    return p.suffix.lower() == ".osm"


def load_scene(path, **kw) -> Scene:
    """Load a scene by file type: ``.xml`` (Mitsuba / Sionna RT), ``.gltf`` /
    ``.glb``, ``.obj`` / ``.ply`` / ``.stl`` meshes, ``.osm`` (OpenStreetMap)
    or ``.geojson`` building footprints. Data of OpenStreetMap in an ``.xml``
    or ``.json`` file is recognized. Keywords go to the reader."""
    p = Path(path)
    ext = p.suffix.lower()
    if _is_osm(p):
        from .scene import from_osm
        return from_osm(p, **kw)
    if ext == ".xml":
        return load_mitsuba(p, **kw)
    if ext in (".gltf", ".glb"):
        return load_gltf(p, **kw)
    if ext in (".obj", ".ply", ".stl"):
        from .scene import from_mesh
        return from_mesh(p, **kw)
    if ext in (".geojson", ".json"):
        from .scene import from_geojson
        return from_geojson(p, **kw)
    raise ValueError(f"unknown scene file type {ext!r}")


def save_scene(scene: Scene, path, **kw) -> Path:
    """Save a scene by file type: ``.xml`` (Mitsuba, see :func:`save_mitsuba`),
    ``.glb`` / ``.gltf`` (:func:`save_gltf`), or one ``.ply`` / ``.obj`` mesh
    of all triangles (no materials)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".xml":
        return save_mitsuba(scene, p, **kw)
    if ext in (".gltf", ".glb"):
        return save_gltf(scene, p, **kw)
    if ext in (".ply", ".obj"):
        tris = scene.triangles()[0]
        v, f = _weld(tris) if len(tris) else (np.zeros((0, 3)), np.zeros((0, 3), int))
        if ext == ".ply":
            _write_ply(p, v, f)
        else:
            with open(p, "w") as fh:
                fh.write("# written by Propagon\n")
                fh.writelines(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v)
                fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)
        return p
    raise ValueError(f"unknown scene file type {ext!r}")
