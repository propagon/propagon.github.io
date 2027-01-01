"""A site you can edit (6.0): buildings, streets, objects and cells as one document.

:class:`SiteModel` holds everything that describes a place and its network in
plain values, so that the 3D editor, a file and your own program can work on
the same thing. Every change is a small operation::

    {"op": "add", "what": "building", "value": {"footprint": [[0, 0], [20, 0], [20, 12], [0, 12]], "height": 18}}
    {"op": "set", "what": "cell", "id": "north-1", "value": {"azimuth_deg": 120}}
    {"op": "remove", "what": "object", "id": "bus 7"}

:meth:`SiteModel.apply` checks the operations, carries them out together or
not at all, and can undo them. The :class:`~propagon.Scene` for the ray
tracer (:attr:`SiteModel.scene`) follows every change by itself.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..antenna import AntennaArray
from ..coverage import Site
from ..materials import BUILT_IN, MATERIALS, Material, get_material, material_from_dict, material_to_dict
from ..objects import SceneObject, box, bus, car, drone, truck, van
from ..scene import Building, Scene, clean_polygon

__all__ = ["SiteModel", "KINDS", "OBJECT_KINDS"]

OBJECT_KINDS = {"car": car, "van": van, "bus": bus, "truck": truck, "drone": drone, "box": box}
_LIMIT = 1e6                                                # metres; anything beyond is a mistake


def _number(lo=-_LIMIT, hi=_LIMIT):
    def f(v, name):
        if isinstance(v, bool) or not isinstance(v, (int, float, np.number)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"{name} is a number from {lo:g} to {hi:g}, not {v!r}")
        return float(v)
    return f


def _whole(lo, hi):
    def f(v, name):
        x = _number(lo, hi)(v, name)
        if x != int(x):
            raise ValueError(f"{name} is a whole number, not {v!r}")
        return int(x)
    return f


def _vector(n):
    def f(v, name):
        if isinstance(v, (str, dict)) or not hasattr(v, "__len__") or len(v) != n:
            raise ValueError(f"{name} has {n} numbers")
        return [_number()(x, name) for x in v]
    return f


def _text(v, name, most=200):
    if not isinstance(v, str) or len(v) > most:
        raise ValueError(f"{name} is a text of at most {most} characters")
    return v


def _material(v, name):
    if v is None and name == "roof_material":
        return None
    try:
        return get_material(v).name
    except KeyError:
        raise ValueError(f"unknown material {v!r}") from None


def _outline(v, name):
    if not isinstance(v, (list, tuple, np.ndarray)) or not 3 <= len(v) <= 5000:
        raise ValueError("a footprint has 3 to 5000 corners")
    p = clean_polygon(np.round([_vector(2)(x, name) for x in v], 4))
    if len(p) < 3:
        raise ValueError("a footprint needs three corners that are not on one line")
    return p.tolist()


def _line(v, name):
    if not isinstance(v, (list, tuple, np.ndarray)) or not 2 <= len(v) <= 5000:
        raise ValueError(f"the {name} of a street has 2 to 5000 points")
    return np.round([_vector(2)(x, name) for x in v], 3).tolist()


def _lanes(v, name):
    n = [_whole(0, 8)(x, name) for x in _vector(2)(v, name)]
    if not sum(n):
        raise ValueError("a street has at least one lane")
    return n


def _crosses(p) -> bool:
    """Whether two sides of a polygon that are not neighbours cross."""
    a = np.asarray(p, float)
    n = len(a)
    b = np.roll(a, -1, 0)
    i, j = np.triu_indices(n, 2)
    ok = ~((i == 0) & (j == n - 1))
    i, j = i[ok], j[ok]

    def side(p, q, r):
        return np.sign((q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0]))
    return bool(np.any((side(a[i], b[i], a[j]) * side(a[i], b[i], b[j]) < 0)
                       & (side(a[j], b[j], a[i]) * side(a[j], b[j], b[i]) < 0)))


def _choice(*names):
    def f(v, name):
        if v not in names:
            raise ValueError(f"{name} is one of {', '.join(map(str, names))}, not {v!r}")
        return v
    return f


#: what a document holds: for every kind of thing its fields, as (check, default); no default means required
KINDS = {
    "building": dict(name=(_text, ""), footprint=(_outline,), height=(_number(0.1, 2000), 10.0), base=(_number(), 0.0),
                     material=(_material, "concrete"), roof_material=(_material, None)),
    "object": dict(kind=(_choice(*OBJECT_KINDS), "car"), position=(_vector(3), [0.0, 0.0, 0.0]),
                   heading=(_number(-3600, 3600), 0.0), velocity=(_vector(3), [0.0, 0.0, 0.0]),
                   size=(lambda v, n: None if v is None else [_number(0.05, 500)(x, n) for x in _vector(3)(v, n)], None),
                   material=(_material, "itu-metal")),
    "cell": dict(position=(_vector(3),), power_dbm=(_number(-50, 90), 46.0), azimuth_deg=(_number(-3600, 3600), 0.0),
                 downtilt_deg=(_number(-90, 90), 6.0), element=(_choice("3gpp", "omni"), "3gpp"),
                 rows=(_whole(1, 64), 8), cols=(_whole(1, 64), 1), on=(lambda v, n: bool(v), True)),
    "mesh": dict(vertices=(lambda v, n: np.asarray(v, float).reshape(-1, 3).tolist(),),
                 faces=(lambda v, n: np.asarray(v, int).reshape(-1, 3).tolist(),), material=(_material, "concrete")),
    # its middle line, and the lanes along the line and against it (0: a one-way street)
    "street": dict(name=(_text, ""), line=(_line,), lanes=(_lanes, [1, 1]), lane_width=(_number(2, 10), 3.25),
                   sidewalk=(_number(0, 100), 3.0), speed=(_number(0.5, 100), 13.9)),
}
_SETTINGS = dict(name=(_text, "site"), fc=(_number(1e8, 1e12), 3.5e9), bandwidth=(_number(1e5, 1e11), 100e6),
                 ground_z=(_number(), 0.0), ground_material=(_material, "medium-dry-ground"),
                 origin=(lambda v, n: None if v is None else _vector(2)(v, n), None),
                 credit=(lambda v, n: _text(v, n, 1000), ""))


def _credit(path) -> str:
    """Whom to name with a map file."""
    from ..scene import ATTRIBUTION
    from ..sceneio import _is_osm
    if _is_osm(path):
        return ATTRIBUTION["osm"]
    if path.suffix.lower() not in (".json", ".geojson"):
        return ""
    said = json.loads(path.read_text(encoding="utf-8")).get("attribution") or ""
    return ("; ".join(map(str, said)) if isinstance(said, list) else str(said))[:1000]


def _streets(path, scene):
    """The streets of a map file, as far as its buildings reach."""
    from ..multimodal.streets import streets_from_osm
    lo, hi = scene.bounds()
    try:
        net = streets_from_osm(path, scene.origin).clip((lo[0], hi[0]), (lo[1], hi[1]), junctions=True).largest_component()
    except ValueError:                                      # it has none
        return None
    return net if net.streets else None


class SiteModel:
    """A place and its network as an editable document.

    ``settings`` (name, carrier ``fc``, ``bandwidth``, ground, geographic
    ``origin``, and the ``credit`` that the maker of the map asks for), and
    ``things``: ``{"building": {id: {...}}, "object": ..., "cell": ..., "mesh": ..., "street": ...}``. Read them freely;
    change them with :meth:`apply` (or its shorthands :meth:`add`, :meth:`set`, :meth:`remove`).
    ``version`` counts the changes."""

    def __init__(self, **settings):
        self.settings = {k: copy.deepcopy(d) for k, (_, d) in _SETTINGS.items()}
        self.settings.update(self._check(_SETTINGS, settings, "settings"))
        self.things = {k: {} for k in KINDS}
        self.version = 0
        self.file: Path | None = None                       # the saved site that this was loaded from
        self._undo, self._redo, self._scene = [], [], None

    def __repr__(self):
        n = ", ".join(f"{len(v)} {k}{'es' if k == 'mesh' else 's'}" for k, v in self.things.items() if v)
        return f"SiteModel({self.settings['name']!r}: {n or 'empty'})"

    # ------------------------------------------------------------------ changes
    @staticmethod
    def _check(table, value, what):
        if not isinstance(value, dict):
            raise ValueError(f"the value of a {what} is an object")
        unknown = set(value) - set(table)
        if unknown:
            raise ValueError(f"a {what} has no {', '.join(sorted(map(str, unknown)))}")
        return {k: table[k][0](v, k) for k, v in value.items()}

    @staticmethod
    def _fits(what, v):
        if what == "mesh" and v["faces"]:
            f = np.asarray(v["faces"])
            if f.min() < 0 or f.max() >= len(v["vertices"]):
                raise ValueError("a face of the mesh names a corner that is not there")

    def _new_id(self, what):
        n = len(self.things[what]) + 1
        while f"{what} {n}" in self._ids():
            n += 1
        return f"{what} {n}"

    def _ids(self):
        return {i for v in self.things.values() for i in v}

    def _one(self, op) -> dict:
        """Carry out one operation on the plain values; returns its inverse."""
        if not isinstance(op, dict):
            raise ValueError("an operation is an object")
        do, what, value = op.get("op"), op.get("what"), op.get("value", {})
        if do == "settings":
            new = self._check(_SETTINGS, value, "setting")
            old = {k: self.settings[k] for k in new}
            self.settings.update(new)
            return dict(op="settings", value=old)
        if what not in KINDS:
            raise ValueError(f"what is one of {', '.join(KINDS)}, not {what!r}")
        table, all_ = KINDS[what], self.things[what]
        if do == "add":
            i = op.get("id") or self._new_id(what)
            if _text(i, "id") in self._ids():
                raise ValueError(f"there is already something called {i!r}")
            v = {k: copy.deepcopy(c[1]) for k, c in table.items() if len(c) > 1}
            v.update(self._check(table, value, what))
            missing = [k for k, c in table.items() if k not in v]
            if missing:
                raise ValueError(f"a {what} needs {', '.join(missing)}")
            self._fits(what, v)
            all_[i] = v
            op["id"] = i
            return dict(op="remove", what=what, id=i)
        i = op.get("id")
        if i not in all_:
            raise ValueError(f"there is no {what} {i!r}")
        if do == "remove":
            return dict(op="add", what=what, id=i, value=all_.pop(i))
        if do == "set":
            new = self._check(table, value, what)
            old = {k: all_[i][k] for k in new}
            self._fits(what, {**all_[i], **new})
            all_[i] = {**all_[i], **new}
            return dict(op="set", what=what, id=i, value=old)
        raise ValueError(f"op is add, set, remove or settings, not {do!r}")

    def apply(self, *ops, undoable: bool = True) -> list:
        """Carry out operations, all of them or none; returns them with the ids
        that new things got. One call is one step of :meth:`undo`."""
        ops = [copy.deepcopy(o) for o in ops]
        done = []
        try:
            for o in ops:
                done.append(self._one(o))
                if undoable and o.get("what") == "building" and "footprint" in o.get("value", {}) and _crosses(
                        o["value"]["footprint"]):            # maps do have such outlines; nobody draws one on purpose
                    raise ValueError("the outline crosses itself")
        except (ValueError, TypeError, OverflowError) as e:
            for o in reversed(done):
                self._one(o)
            raise ValueError(str(e)) from None
        self.version += 1
        self._follow(ops)
        if undoable and ops:
            self._undo.append(done[::-1])
            self._redo.clear()
        return ops

    def _step(self, a, b) -> list:
        if not a:
            return []
        ops, back = [], []
        for o in a.pop():
            try:
                back.append(self._one(copy.deepcopy(o)))
                ops.append(o)
            except ValueError:                              # a live feed took the thing away meanwhile
                pass
        b.append(back[::-1])
        self.version += 1
        self._follow(ops)
        return ops

    def undo(self) -> list:
        """Take back the last :meth:`apply`; returns the operations that did it."""
        return self._step(self._undo, self._redo)

    def redo(self) -> list:
        return self._step(self._redo, self._undo)

    def add(self, what: str, id: str | None = None, **value) -> str:
        """Add a thing and return its id: ``site.add("cell", position=[0, 0, 30], azimuth_deg=90)``."""
        return self.apply(dict(op="add", what=what, value=value, **({"id": id} if id else {})))[0]["id"]

    def set(self, what: str, id: str, **value):
        self.apply(dict(op="set", what=what, id=id, value=value))

    def remove(self, what: str, id: str):
        self.apply(dict(op="remove", what=what, id=id))

    # ------------------------------------------------------------------ the scene
    @staticmethod
    def _building(i, v) -> Building:
        return Building(v["footprint"], v["height"], v["base"], v["material"], v["roof_material"], name=i)

    @staticmethod
    def _object(i, v) -> SceneObject:
        kw = dict(name=i, material=v["material"], position=v["position"], orientation=(v["heading"], 0, 0),
                  velocity=v["velocity"])
        if v["size"]:
            return box(*v["size"], **kw)
        return OBJECT_KINDS[v["kind"]](**kw)

    def _build(self) -> Scene:
        s = Scene(self.settings["origin"], self.settings["ground_z"], self.settings["ground_material"])
        for i, v in self.things["building"].items():
            s.add_building(self._building(i, v))
        for i, v in self.things["mesh"].items():
            s.add_mesh(v["vertices"], v["faces"], v["material"], name=i)
        for i, v in self.things["object"].items():
            s.add_object(self._object(i, v))
        return s

    @property
    def scene(self) -> Scene:
        """The scene for the ray tracer. It stays the same object while buildings
        and objects change, so tracers built on it notice every edit."""
        if self._scene is None:
            self._scene = self._build()
        return self._scene

    def _follow(self, ops):
        """Make the changes in the scene too, without building it anew."""
        s = self._scene
        if s is None:
            return
        for o in ops:
            what, i = o.get("what"), o.get("id")
            if o["op"] == "settings":
                if {"ground_z", "ground_material", "origin"} & set(o["value"]):
                    s.ground_z = self.settings["ground_z"]
                    s.ground_material = get_material(self.settings["ground_material"])
                    s.origin = tuple(self.settings["origin"]) if self.settings["origin"] else None
                    s._touch()
            elif what == "building":
                if o["op"] != "add":
                    if o["op"] == "set" and not set(o["value"]) - {"name"}:
                        continue
                    s.remove(i)
                if i in self.things[what] and o["op"] != "remove":
                    s.add_building(self._building(i, self.things[what][i]))
            elif what == "object":
                v = self.things[what].get(i)
                if o["op"] == "set" and i in s.objects and not set(o["value"]) - {"position", "heading", "velocity", "material"}:
                    x = s.objects[i]
                    x.position, x.orientation, x.velocity = v["position"], (v["heading"], 0, 0), v["velocity"]
                    if x.material.name != v["material"]:
                        s.set_material(i, v["material"])
                    continue
                if i in s.objects:
                    s.remove(i)
                if v is not None and o["op"] != "remove":
                    s.add_object(self._object(i, v))
            elif what == "mesh":
                s._blocks = [b for b in s._blocks if not (b["building"] < 0 and b.get("name") == i)]
                if i in self.things[what] and o["op"] != "remove":
                    v = self.things[what][i]
                    s.add_mesh(v["vertices"], v["faces"], v["material"], name=i)
                s._touch()

    @property
    def cells(self) -> dict:
        """The cells as :class:`~propagon.coverage.Site` objects, by id."""
        out = {}
        for i, v in self.things["cell"].items():
            # a column of elements is one port with a narrow beam, tilted by turning the whole antenna
            ant = AntennaArray(v["rows"], v["cols"], element=v["element"], fc=self.settings["fc"],
                               electrical_tilt=90.0 if v["rows"] > 1 else None)
            out[i] = Site(v["position"], v["power_dbm"], ant, v["azimuth_deg"], v["downtilt_deg"], i)
        return out

    @property
    def streets(self):
        """The streets as a :class:`~propagon.multimodal.StreetNetwork` (``None``
        without any). Streets meet where their ends are less than half a metre apart."""
        from ..multimodal.streets import _assemble
        if not self.things["street"]:
            return None
        return _assemble([(np.array(v["line"]), dict(lanes_ab=v["lanes"][0], lanes_ba=v["lanes"][1], lane_width=v["lane_width"],
                                                     sidewalk=v["sidewalk"], speed=v["speed"], name=v["name"]))
                          for v in self.things["street"].values()])

    def copy(self) -> SiteModel:
        """An independent copy (without the undo history)."""
        s = SiteModel()
        s.settings, s.things = copy.deepcopy(self.settings), copy.deepcopy(self.things)
        return s

    # ------------------------------------------------------------------ files
    def to_dict(self) -> dict:
        used = {v.get(k) for t in self.things.values() for v in t.values() for k in ("material", "roof_material")}
        used.add(self.settings["ground_material"])
        own = {m: material_to_dict(get_material(m)) for m in sorted(x for x in used if x and x not in BUILT_IN)}
        return dict(propagon="site", format=1, settings=copy.deepcopy(self.settings),
                    **({"materials": own} if own else {}), **{k: copy.deepcopy(v) for k, v in self.things.items() if v})

    @classmethod
    def from_dict(cls, d: dict) -> SiteModel:
        if not isinstance(d, dict) or d.get("propagon") != "site":
            raise ValueError("this is not a Propagon site")
        if d.get("format", 1) > 1:
            raise ValueError("this site was written by a newer version of Propagon")
        names = {name: _own_material(material_from_dict({**m, "name": name})) for name, m in d.get("materials", {}).items()}
        if any(k != v for k, v in names.items()):          # taken by another site or map of this session
            d = copy.deepcopy(d)
            for v in (d.get("settings", {}), *(v for k in KINDS for v in d.get(k, {}).values())):
                for key in ("material", "roof_material", "ground_material"):
                    if isinstance(v, dict) and isinstance(v.get(key), str):
                        v[key] = names.get(v[key], v[key])
        s = cls(**d.get("settings", {}))
        s.apply(*(dict(op="add", what=k, id=i, value=v) for k in KINDS for i, v in d.get(k, {}).items()), undoable=False)
        s.version = 0
        return s

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path, **kw) -> SiteModel:
        """A saved site, whose ``file`` is then this path, or any scene file that
        :func:`propagon.load_scene` reads (OpenStreetMap, GeoJSON, glTF, Mitsuba, OBJ, PLY, STL).
        The streets of an OpenStreetMap file come along."""
        from ..sceneio import _is_osm, load_scene
        path = Path(path)
        try:
            if path.suffix.lower() == ".json":
                d = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(d, dict) and d.get("propagon") == "site":
                    s = cls.from_dict(d)
                    s.file = path
                    return s
            scene = load_scene(path, **kw)
            s = cls.from_scene(scene, streets=_streets(path, scene) if _is_osm(path) else None)
        except OSError:
            raise
        except Exception as e:                              # a file can be broken in any way
            raise ValueError(f"cannot read {path.name}: {e}") from e
        s.settings.update(name=path.stem[:200], credit=_credit(path))
        return s

    @classmethod
    def from_scene(cls, scene: Scene, cells=(), streets=None, **settings) -> SiteModel:
        """A document of an existing scene, its :class:`~propagon.coverage.Site`
        cells and its streets (a :class:`~propagon.multimodal.StreetNetwork`).
        Names are kept; things without a name, or with one that is taken, get one.
        An object that is not an upright box becomes a mesh, which stays where it is, or
        the box around it if it moves."""
        own = _own_material
        kw = dict(ground_z=scene.ground_z, ground_material=own(scene.ground_material),
                  origin=list(scene.origin) if scene.origin else None)
        s = cls(**{**kw, **settings})
        ops, taken = [], set()

        def name(x, what):
            base = str(x or "").strip()[:190] or f"{what} {len(ops) + 1}"
            i, k = base, 2
            while i in taken:
                i, k = f"{base} ({k})", k + 1
            taken.add(i)
            return i
        for b in scene.buildings:
            v = dict(footprint=b.footprint, height=max(b.height, 0.1), base=b.base, material=own(get_material(b.material)),
                     name=str(b.name or "")[:200])
            if b.roof_material is not None:
                v["roof_material"] = own(get_material(b.roof_material))
            ops.append(dict(op="add", what="building", id=name(b.name or b.osm_id, "building"), value=v))
        for o in scene.objects.values():
            t = o.local_triangles().reshape(-1, 3)
            lo, hi = t.min(0), t.max(0)
            f = o.footprint
            upright = np.all(np.abs(o.orientation[1:]) < 1e-12)
            is_box = f is not None and len(f) == 4 and np.all(np.isclose(f, lo[:2]) | np.isclose(f, hi[:2]))
            if not upright or not (is_box or o.moving):
                t = np.concatenate([o.world_triangles()] + ([o.underside()] if o.footprint is not None else [])).reshape(-1, 3)
                v, f = np.unique(np.round(t, 5), axis=0, return_inverse=True)
                ops.append(dict(op="add", what="mesh", id=name(o.name, "mesh"), value=dict(
                    vertices=v, faces=f.reshape(-1, 3), material=own(o.material))))
                continue
            size = (hi - lo) * o.scale
            middle = o.rotation @ (np.r_[0.5 * (lo + hi)[:2], lo[2]] * o.scale) + o.position
            ops.append(dict(op="add", what="object", id=name(o.name, "object"), value=dict(
                kind="box", size=size.tolist(), position=middle.tolist(), heading=float(o.orientation[0]),
                velocity=o.velocity.tolist(), material=own(o.material))))
        groups = {}
        for b in scene._blocks:
            if b["building"] < 0:
                for m in np.unique(b["mats"]):
                    groups.setdefault((b.get("name", ""), int(m)), []).append(b["tris"][b["mats"] == m])
        for (n, m), tris in groups.items():
            t = np.concatenate(tris).reshape(-1, 3)
            v, f = np.unique(np.round(t, 5), axis=0, return_inverse=True)
            ops.append(dict(op="add", what="mesh", id=name(n, "mesh"), value=dict(
                vertices=v, faces=f.reshape(-1, 3), material=own(scene.materials[m]))))
        for c in cells:
            a = c.antenna
            column = a is not None and a.electrical_tilt is not None      # otherwise the levels are those of one element
            tilt = c.downtilt_deg + (a.electrical_tilt - 90.0 if column else 0.0)
            ops.append(dict(op="add", what="cell", id=name(c.name, "cell"), value=dict(
                position=c.position.tolist(), power_dbm=c.power_dbm, azimuth_deg=c.azimuth_deg,
                downtilt_deg=tilt, element="omni" if a is None or a.element != "3gpp" else "3gpp",
                rows=a.rows if column else 1, cols=a.cols if a is not None else 1)))
        for x in streets.streets if streets is not None else ():
            ops.append(dict(op="add", what="street", id=name(x.name, "street"), value=dict(
                name=str(x.name)[:200], line=x.line, lanes=[int(x.lanes_ab), int(x.lanes_ba)], lane_width=float(x.lane_width),
                sidewalk=float(x.sidewalk), speed=float(x.speed))))
        s.apply(*ops, undoable=False)
        s.version = 0
        return s


def _own_material(m: Material) -> str:
    """The name under which a site finds ``m``. Sites name their materials, so
    one whose name is taken by another material gets a number."""
    name, k = m.name, 2
    while name in MATERIALS and not _alike(MATERIALS[name], m):
        name, k = f"{m.name} ({k})", k + 1
    if name not in MATERIALS:
        MATERIALS[name] = m if name == m.name else replace(m, name=name)
    return name


def _alike(a: Material, b: Material) -> bool:
    return a is b or replace(a, name="", source="") == replace(b, name="", source="")
