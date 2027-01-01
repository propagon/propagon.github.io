"""Ray tracing that keeps up with a moving scene (6.0).

In a city only a few things move. :class:`LiveTracer` traces the still part of
the scene once, keeps its paths, and at every update

* drops the kept paths that a moving object blocks now (and brings them back
  when the object has gone),
* traces the paths that touch a moving object: reflections on it, before or
  after reflections on buildings and the ground, and diffraction at its edges,
* traces the still scene again only for the receivers and transmitters that
  moved.

The paths are the ones that :class:`~propagon.raytrace.RayTracer` finds in the
whole scene, with the same field equations (the code of the ray tracer itself
computes them), not an approximation. Reflections on objects are searched with
rays aimed at every face of every object, so distant or small objects are not
missed, as they can be by rays launched evenly in all directions.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from ..raytrace import (GROUND, INTER_DIFFRACTION, INTER_REFLECTION, KIND_DIFFRACTION, Paths, RayTracer, _build_edges, _build_faces, _canon_normal, _Edges, _Faces,
                        _on_triangles, _select, path_doppler)
from ..rtcore import BVH
from ..scene import Scene

__all__ = ["LiveTracer"]


def _still_part(scene: Scene) -> Scene:
    """A view of ``scene`` without its objects. Buildings, blocks and the
    material list are shared, not copied."""
    s = Scene.__new__(Scene)
    s.__dict__.update(scene.__dict__)
    s._packed = s._obj_blocks = None
    s.objects = {}
    return s


def _cat_faces(a: _Faces, b: _Faces, n_tri: int) -> _Faces:
    k = max(a.tri.shape[1], b.tri.shape[1])

    def pad(t, off):
        out = np.full((len(t), k), -1)
        out[:, :t.shape[1]] = np.where(t >= 0, t + off, -1)
        return out
    return _Faces(np.r_[a.normal, b.normal], np.r_[a.offset, b.offset], np.r_[a.material, b.material],
                  np.r_[pad(a.tri, 0), pad(b.tri, n_tri)], np.r_[a.lo, b.lo], np.r_[a.hi, b.hi],
                  np.r_[a.tri_face, b.tri_face + len(a.normal)])


def _cat_edges(a: _Edges, b: _Edges) -> _Edges:
    return _Edges(**{k: np.concatenate([getattr(a, k), getattr(b, k)]) for k in _Edges.__dataclass_fields__})


def _no_faces() -> _Faces:
    z = np.zeros((0, 3))
    return _Faces(z, np.zeros(0), np.zeros(0, int), np.zeros((0, 1), int), z, z, np.zeros(0, int))


class _Shape:
    """Faces, edges, triangles and aiming points of one object in its own frame."""

    def __init__(self, obj, rays: int, raised: bool = False):
        one = Scene(ground_z=-1e6 if raised else 0.0)            # in the air: with an underside
        flat = obj.copy(position=(0, 0, 0), orientation=(0, 0, 0) if obj.is_prism else (0, 1e-9, 0),
                        velocity=(0, 0, 0), angular_velocity=(0, 0, 0))
        one.add_object(flat)
        self.tris = one.triangles()[0]
        self.faces = _build_faces(one)
        self.edges = _build_edges(one)
        side = max(1, int(round(np.sqrt(rays))))
        u = (np.arange(side) + 0.5) / side
        F, P, W = self.faces, [], []
        for f in range(len(F.normal)):                     # a grid over the face, kept where it lies on the face
            n = F.normal[f]
            T = self.tris[F.tri[f][F.tri[f] >= 0]]
            e = T[0, 1] - T[0, 0]
            e = e / np.linalg.norm(e)
            g = np.cross(n, e)
            a, b = T.reshape(-1, 3) @ e, T.reshape(-1, 3) @ g
            A, B = np.meshgrid(a.min() + u * np.ptp(a), b.min() + u * np.ptp(b))
            p = A.reshape(-1, 1) * e + B.reshape(-1, 1) * g + F.offset[f] * n
            p = p[_on_triangles(p, T)]
            p = p if len(p) else T.mean(1)
            P.append(p)
            W.append(np.full(len(p), f))
        self.points, self.point_face = np.concatenate(P), np.concatenate(W)


class _Objects:
    """The movable objects of a scene, placed: arrays over all of them, made
    from shapes that are worked out once."""

    def __init__(self, rays):
        self.rays, self.shapes, self.key = rays, {}, None

    def place(self, scene: Scene):
        objs = list(scene.objects.values())
        shapes, key = [], []
        for o, up in zip(objs, scene._raised_objects()):
            k = (id(o.footprint), id(o.vertices), id(o.faces), o.height, o.base, tuple(o.scale), o.is_prism, bool(up))
            got = self.shapes.get(k)
            if got is None:                                  # the arrays are kept, so their ids stay theirs
                got = self.shapes[k] = (_Shape(o, self.rays, bool(up)), o.footprint, o.vertices, o.faces)
            shapes.append(got[0])
            key.append(k)
        if key != self.key:
            self._stack(shapes, len(scene.buildings))
            self.key = key
        R = np.array([o.rotation for o in objs])
        x = np.array([o.position for o in objs])
        mat = np.array([scene._mat(o.material) for o in objs])
        turn = lambda v, i: np.einsum("nij,nj->ni", R[i], v)                                 # noqa: E731
        tri_o = np.repeat(self.tri_obj, 3)
        self.tris = (turn(self._tris.reshape(-1, 3), tri_o) + x[tri_o]).reshape(-1, 3, 3)
        self.points = turn(self._points, self.point_obj) + x[self.point_obj]
        f, e = self._faces, self._edges
        n = _canon_normal(turn(f.normal, self.face_obj))
        T = self.tris[np.maximum(f.tri, 0)]
        use = (f.tri >= 0)[:, :, None, None]
        self.faces = _Faces(n, np.sum(n * T[:, 0, 0], 1), mat[self.face_obj], f.tri,
                            np.where(use, T, np.inf).min((1, 2)) - 1e-6, np.where(use, T, -np.inf).max((1, 2)) + 1e-6,
                            f.tri_face)
        i = self.edge_obj
        self.edges = _Edges(turn(e.p0, i) + x[i], turn(e.e, i), e.length, e.n, turn(e.t0, i), turn(e.n0, i),
                            turn(e.out, i), mat[i], mat[i], e.building)
        self.bvh = BVH(self.tris)
        return self

    def _stack(self, shapes, n_buildings):
        o = np.arange(len(shapes))
        nt = np.array([len(s.tris) for s in shapes])
        nf = np.array([len(s.faces.normal) for s in shapes])
        self.tri_obj = np.repeat(o, nt)
        self.face_obj = np.repeat(o, nf)
        self.edge_obj = np.repeat(o, [len(s.edges.length) for s in shapes])
        self.point_obj = np.repeat(o, [len(s.points) for s in shapes])
        self._tris = np.concatenate([s.tris for s in shapes])
        self._points = np.concatenate([s.points for s in shapes])
        f0 = np.r_[0, np.cumsum(nf)[:-1]]
        self.point_face = np.concatenate([s.point_face + a for s, a in zip(shapes, f0)])
        faces, t0 = _no_faces(), 0
        parts = []
        k = max(s.faces.tri.shape[1] for s in shapes)
        for s, n in zip(shapes, nt):
            t = np.full((len(s.faces.tri), k), -1)
            t[:, :s.faces.tri.shape[1]] = np.where(s.faces.tri >= 0, s.faces.tri + t0, -1)
            parts.append(t)
            t0 += n
        faces.normal = np.concatenate([s.faces.normal for s in shapes])
        faces.tri = np.concatenate(parts)
        faces.tri_face = np.concatenate([s.faces.tri_face + a for s, a in zip(shapes, f0)])
        self._faces = faces
        self._edges = _Edges(**{a: np.concatenate([getattr(s.edges, a) for s in shapes])
                                for a in _Edges.__dataclass_fields__})
        self._edges.building = n_buildings + self.edge_obj


# what the paths depend on besides the scene
_SETTINGS = ("max_depth", "use_los", "use_reflection", "use_diffraction", "use_ground", "n_rays", "roughness",
             "max_edge_distance", "wall_model", "diffraction_lit_region")


class _TwoLevel(RayTracer):
    """A ray tracer over a still scene and its objects, each with its own
    hierarchy, so moving an object does not rebuild the city."""

    object_rays = 16

    def _geometry(self):
        sc = self.scene
        if getattr(self, "_still_version", None) != sc._static_version:
            still = _still_part(sc)
            self._still_faces = _build_faces(still) if still._blocks else _no_faces()
            self._still_edges = _build_edges(still)
            self._still_tris = still.triangles()[0]
            ground = [np.full(len(b["tris"]), bool(b.get("terrain"))) for b in still._all_blocks()]
            self._still_ground = np.zeros(len(self._still_faces.normal), bool)       # faces that belong to the terrain
            if ground:
                self._still_ground[self._still_faces.tri_face[np.concatenate(ground)]] = True
            self._still_bvh = BVH(self._still_tris)
            self._still_version = sc._static_version
        nf, ne = len(self._still_faces.normal), len(self._still_edges.length)
        if sc.objects:
            if not hasattr(self, "placed"):
                self.placed = _Objects(self.object_rays)
            obj = self.placed.place(sc)
            self.faces = _cat_faces(self._still_faces, obj.faces, len(self._still_tris))
            self.edges = _cat_edges(self._still_edges, obj.edges)
            self.tris = np.concatenate([self._still_tris, obj.tris])
            self.moving_bvh = obj.bvh
        else:
            self.faces, self.edges, self.tris = self._still_faces, self._still_edges, self._still_tris
            self.moving_bvh = None
        self.object_faces = np.arange(nf, len(self.faces.normal))
        self._ground_face = np.r_[self._still_ground, np.zeros(len(self.object_faces), bool)]
        self.object_edges = np.arange(ne, len(self.edges.length))
        self.blocker, self.bvh = None, None
        self._edge_fan_cache = self._tile_cache = self._cover_cache = None
        self._scene_version = sc.version

    def _blocked(self, a, b, margin: float = 1e-3):
        a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
        if not len(a) or not len(b):
            return np.zeros(max(len(a), len(b)) if min(len(a), len(b)) else 0, bool)
        a, b = np.broadcast_arrays(a, b)
        # the few objects first: segments they block need no look at the city
        hit = np.zeros(len(a), bool) if self.moving_bvh is None else np.array(self.moving_bvh.any_hit(a, b, margin))
        rest = np.flatnonzero(~hit)
        if len(rest) and len(self._still_tris):
            hit[rest] = self._still_bvh.any_hit(a[rest], b[rest], margin)
        return hit

    def _cast(self, o, d, t_max=None):
        n = len(self._still_tris)
        if n:
            t, i = self._still_bvh.closest_hit(o, d, t_max=t_max)
        else:
            t, i = np.full(len(o), np.inf), np.full(len(o), -1)
        if self.moving_bvh is not None:
            lim = t if t_max is None else np.minimum(t, t_max)
            t2, i2 = self.moving_bvh.closest_hit(o, d, t_max=lim)
            near = i2 >= 0
            t, i = np.where(near, t2, t), np.where(near, i2 + n, i)
        return t, i


class LiveTracer:
    """Paths of a scene with moving objects, updated step by step.

    ``scene`` is the :class:`~propagon.Scene`; its movable
    :class:`~propagon.objects.SceneObject` are the part expected to move. The
    other arguments are those of :class:`~propagon.raytrace.RayTracer`
    (``max_depth``, ``reflection``, ``diffraction``, ``ground``, ``n_rays``,
    ``roughness``, ``wall_model``, ...). Scattering, refraction, penetration and
    mixed paths are not available here; use the ray tracer for them.

    ``object_rays`` rays are aimed at every object face from the transmitter and
    from each of its images, to find the walls behind a reflection on the object.

    >>> live = LiveTracer(scene, max_depth=2)
    >>> paths = live.trace(tx, rx, 3.5e9)          # the first call traces everything
    >>> scene.objects["bus 7"].position = [12, 3, 0]
    >>> paths = live.trace(tx, rx, 3.5e9)          # later calls only what changed
    >>> live.stats                                  # what the last call did, and its time
    >>> live.save("city.npz")                       # LiveTracer(scene).load("city.npz") goes on from here
    """

    def __init__(self, scene: Scene, max_depth: int = 2, object_rays: int = 16, **kw):
        for k in ("scattering", "refraction", "penetration", "mixed"):
            if kw.get(k):
                raise ValueError(f"LiveTracer has no {k}; use propagon.RayTracer")
        self.scene = scene
        self.tracer = _TwoLevel.__new__(_TwoLevel)
        self.tracer.object_rays = int(object_rays)
        self.tracer.__init__(scene, max_depth=max_depth, **kw)
        self._still = {}                         # (transmitter position, carrier, group) -> kept paths and sequences
        self._still_version = scene._static_version
        self._other = self._alike = self._lately = None      # another tracer to ask; whether its scene is like this one; what others may ask for
        self.stats = {}

    # ------------------------------------------------------------------ #
    def trace(self, tx, rx, fc: float, tx_velocity=None, rx_velocity=None, group: str = "") -> Paths:
        """The paths from ``tx`` (3,) to the receivers ``rx`` (N, 3) now, as
        :meth:`RayTracer.trace` returns them (Doppler shifts included)."""
        return self.trace_many([tx], rx, fc, tx_velocity, rx_velocity, group)[0]

    def trace_many(self, txs, rx, fc: float, tx_velocity=None, rx_velocity=None, group: str = "") -> list:
        """One :class:`~propagon.raytrace.Paths` per transmitter in ``txs`` (M,
        3). Paths are kept per ``group``: give phones and the points of a map
        different groups, and neither pushes out the other's."""
        t0 = time.perf_counter()
        rt = self.tracer
        rt.update()
        if self.scene._static_version != self._still_version:         # a building changed: start over
            self._still.clear()
            self._still_version = self.scene._static_version
        txs = np.atleast_2d(np.asarray(txs, float))
        rx = np.atleast_2d(np.asarray(rx, float))
        vt = np.zeros(txs.shape) if tx_velocity is None else np.broadcast_to(np.asarray(tx_velocity, float), txs.shape)
        self.stats = dict(retraced=0, kept=0, blocked=0, on_objects=0)
        out, used = [], set()
        for tx, v in zip(txs, vt):
            key = (tx.tobytes(), float(fc), group)
            used.add(key)
            still = self._still_paths(key, tx, rx, fc)
            recs = self._unblocked(tx, rx, still) + self._on_objects(tx, rx, fc, still)
            info = dict(n_faces=len(rt.faces.normal), n_edges=len(rt.edges.length))
            out.append(self._doppler(rt._assemble(tx, rx, fc, recs, info), v, rx_velocity))
        # a moving transmitter leaves entries behind that nobody will ask for again
        if len(self._still) > 4 * len(used) + 16:
            self._still = {k: e for k, e in self._still.items() if k in used or k[2] != group}
        self.stats["seconds"] = time.perf_counter() - t0
        return out

    def _doppler(self, p: Paths, v_tx, v_rx) -> Paths:
        """Doppler shifts, with the object of every interaction point known from its face or edge."""
        rt = self.tracer
        vr = np.zeros((p.n_rx, 3)) if v_rx is None else np.broadcast_to(np.asarray(v_rx, float), (p.n_rx, 3)).copy()
        p.tx_velocity, p.rx_velocity = np.array(v_tx, float), vr
        V = np.zeros(p.points.shape)
        objs = list(self.scene.objects.values())
        if objs and any(o.moving for o in objs):
            for code, first, owner in ((INTER_REFLECTION, rt.object_faces, rt.placed.face_obj),
                                       (INTER_DIFFRACTION, rt.object_edges, rt.placed.edge_obj)):
                if not len(first):
                    continue
                at = np.nonzero((p.interactions == code) & (p.faces >= first[0]) & p.valid[..., None])
                who = owner[p.faces[at] - first[0]]
                v = np.array([o.velocity for o in objs])
                w = np.array([o.angular_velocity for o in objs])
                x = np.array([o.position for o in objs])
                V[at] = v[who] + np.cross(w[who], p.points[at] - x[who])
        p.doppler = path_doppler(p.tx, p.points, p.interactions, p.dod, p.doa, p.valid, p.fc, p.tx_velocity, vr, (),
                                 point_velocity=V)
        return p

    def bounds(self):
        """``(min xyz, max xyz)`` of everything that stands still."""
        self.tracer.update()
        t = self.tracer._still_tris.reshape(-1, 3)
        return (t.min(0), t.max(0)) if len(t) else (np.zeros(3), np.zeros(3))

    # ------------------------------------------------------------------ #
    # what is known of the still scene, for the next start
    # ------------------------------------------------------------------ #
    def _fingerprint(self) -> str:
        """The same for equal still scenes and settings."""
        rt = self.tracer
        rt.update()
        still = [rt._still_faces.material[rt._still_faces.tri_face], *(getattr(rt._still_edges, k) for k in ("mat0", "matn"))]
        h = hashlib.sha256((np.round(rt._still_tris, 4) + 0.0).tobytes())
        for x in still:
            h.update(np.asarray(x, np.int64).tobytes())
        h.update(repr([self.scene.materials, self.scene.ground_material, self.scene.ground_z,
                       [(k, getattr(rt, k)) for k in _SETTINGS]]).encode())
        return h.hexdigest()

    def save(self, path, small: bool = False) -> Path:
        """Write down the paths of the still scene that are known now, so that
        :meth:`load` need not trace them again after a restart. ``small``:
        rounded to single precision, in half the space."""
        path, data, keys = Path(path), {}, []

        def put(name, x):
            x = np.asarray(x)
            if small and x.dtype.kind in "fc":
                x = x.astype(np.float32 if x.dtype.kind == "f" else np.complex64)
            elif x.dtype.kind == "i":
                x = x.astype(np.result_type(np.min_scalar_type(int(x.min(initial=0))), np.min_scalar_type(int(x.max(initial=0)))))
            data[name] = x
        for i, ((tx, fc, group), e) in enumerate(self._still.items()):
            data[f"{i}/tx"], data[f"{i}/rx"] = np.frombuffer(tx, float), e["rx"]    # places are compared bit by bit
            keys.append(dict(fc=fc, group=group, street=e["seqs"]["street"], faces=sorted(e["seqs"]["faces"]), recs=len(e["recs"])))
            put(f"{i}/edges", e["seqs"]["edges"])
            for m, f in e["seqs"]["faces"].items():
                put(f"{i}/faces/{m}", f)
            for j, r in enumerate(e["recs"]):
                for k, x in r.items():
                    put(f"{i}/rec/{j}/{k}", x)
        about = json.dumps(dict(format="propagon paths", version=1, scene=self._fingerprint(), entries=keys))
        with open(path, "wb") as f:
            np.savez_compressed(f, about=np.frombuffer(about.encode(), np.uint8), **data)
        return path

    def load(self, path) -> LiveTracer:
        """Take up what :meth:`save` wrote for the same scene and settings."""
        wide = {"f": np.float64, "c": np.complex128, "i": np.int64, "u": np.int64}
        with np.load(path, allow_pickle=False) as z:
            about = json.loads(bytes(z["about"])) if "about" in z else {}
            if about.get("format") != "propagon paths" or about.get("version") != 1:
                raise ValueError(f"{Path(path).name} does not hold the paths of a scene")
            if about["scene"] != self._fingerprint():
                raise ValueError(f"{Path(path).name} was made for another scene or other settings")
            parts = {}
            for name in z.files:
                if name == "about":
                    continue
                i, rest = name.split("/", 1)
                x = z[name]
                parts.setdefault(int(i), {})[rest] = x.astype(wide[x.dtype.kind])
        for i, k in enumerate(about["entries"]):
            p = parts[i]
            recs = [{} for _ in range(k["recs"])]
            for name, x in p.items():
                if name.startswith("rec/"):
                    _, j, field = name.split("/")
                    recs[int(j)][field] = x
            still = {m: (p[f"faces/{m}"] < len(self.tracer._still_faces.normal)).all(1) for m in k["faces"]}       # 9.3 wrote others too
            seqs = dict(faces={m: p[f"faces/{m}"][ok] for m, ok in still.items()}, edges=p["edges"], street=k["street"])
            self._still[p["tx"].tobytes(), float(k["fc"]), k["group"]] = dict(seqs=seqs, rx=p["rx"], recs=recs)
        self._still_version = self.scene._static_version
        return self

    # ------------------------------------------------------------------ #
    # the still scene
    # ------------------------------------------------------------------ #
    def take_over(self, other: LiveTracer) -> bool:
        """Start with what ``other`` found out about its scene, when this one
        is the same (a copy of it, say) but for the objects: which walls and
        edges its transmitters light up. Returns whether it could."""
        mine, its = self.tracer, other.tracer
        for t in (mine, its):
            t.update()
        if any(getattr(mine, k) != getattr(its, k) for k in _SETTINGS) or not np.array_equal(mine._still_tris, its._still_tris) or other._still_version != other.scene._static_version:
            return False
        self._still = {k: dict(seqs=e["seqs"], rx=np.zeros((0, 3)), recs=[]) for k, e in other._still.items()}
        self._still_version = self.scene._static_version
        return True

    def ask(self, other: LiveTracer | None):
        """Take from ``other`` what it has just traced for the same transmitter
        and receivers, as long as its scene is the same but for the objects:
        two copies of a site then cost little more than one. ``None``: ask nobody."""
        self._other, self._alike = other, None
        if other is not None and other._lately is None:
            other._lately = deque(maxlen=64)
        return self

    def _like(self, other) -> bool:
        """Whether the still scene and the settings of another tracer are the same."""
        a, b, mine, its = self.tracer, other.tracer, self.scene, other.scene
        if (any(getattr(a, k) != getattr(b, k) for k in _SETTINGS) or not np.array_equal(a._still_tris, b._still_tris)
                or (mine.ground_z, mine.ground_material) != (its.ground_z, its.ground_material)):
            return False
        at = np.array([its.materials.index(m) if m in its.materials else -1 for m in mine.materials] + [-1])    # they may come in another order
        return all(np.array_equal(at[x], y) for x, y in ((a._still_faces.material, b._still_faces.material), (a._still_edges.mat0, b._still_edges.mat0),
                                                         (a._still_edges.matn, b._still_edges.matn)))

    def _ask_other(self, key, rx, moved, recs):
        """Add to ``recs`` the paths that the other tracer knows for the receivers
        ``moved``. Returns those that are left to trace."""
        its = self._other
        if its is None or its._still_version != its.scene._static_version:
            return moved
        versions = self._still_version, its._still_version
        if self._alike is None or self._alike[0] != versions:
            self._alike = versions, self._like(its)
        for k, places, paths in reversed(its._lately) if self._alike[1] else ():
            if k != key or not len(moved):
                continue
            who, row = np.nonzero((rx[moved][:, None] == places).all(2))
            who, first = np.unique(who, return_index=True)
            for r in paths:
                i, j = np.nonzero(row[first][:, None] == r["rx"])
                if len(j):
                    n = len(r["rx"])
                    recs.append({f: x[j] if isinstance(x, np.ndarray) and len(x) == n else x for f, x in r.items()} | dict(rx=moved[who[i]]))
            moved = np.delete(moved, who)
        return moved

    def _still_paths(self, key, tx, rx, fc):
        """The kept paths of the scene without objects, updated for the
        receivers that moved since the last call."""
        street = len(rx) == 0 or float(rx[:, 2].max()) < self._lowest_roof()
        e = self._still.get(key)
        if e is None or e["seqs"]["street"] and not street:
            # what the transmitter lights up is the same for every group
            seqs = next((x["seqs"] for k, x in self._still.items()
                         if k[0] == key[0] and (street or not x["seqs"]["street"])), None)
            e = self._still[key] = dict(seqs=seqs or self._still_sequences(tx, street), rx=np.zeros((0, 3)), recs=[])
        old = e["rx"]
        n = min(len(old), len(rx))
        same = np.zeros(max(len(old), len(rx)), bool)
        same[:n] = np.all(old[:n] == rx[:n], axis=1)
        moved = np.flatnonzero(~same[:len(rx)])
        if len(moved) or len(old) != len(rx):
            recs = [_select(r, same[r["rx"]]) for r in e["recs"]]
            moved = self._ask_other(key, rx, moved, recs)
            if len(moved):
                for r in self._trace_still(tx, rx[moved], fc, e["seqs"]):
                    r["rx"] = moved[r["rx"]]
                    recs.append(r)
            e["recs"], e["rx"] = [r for r in recs if r is not None and len(r["rx"])], rx.copy()
        self.stats["retraced"] += len(moved)
        if self._lately is not None:
            self._lately.append((key, e["rx"], e["recs"]))
        return e

    def _without_objects(self, f):
        """Run ``f`` as if the scene had no objects."""
        rt = self.tracer
        keep, rt.moving_bvh = rt.moving_bvh, None
        try:
            return f()
        finally:
            rt.moving_bvh = keep

    def _level(self) -> bool:
        """Whether the still scene is upright buildings on level ground and nothing else."""
        b = [b.base for b in self.scene.buildings]
        return bool(b) and len(self.scene._blocks) == len(b) and max(b) - min(b) < 1e-6

    def _lowest_roof(self) -> float:
        """Below this height no path comes by way of a roof: from there it goes
        up, and walls do not turn it down again."""
        return min(b.top for b in self.scene.buildings) if self._level() else -np.inf

    def _still_sequences(self, tx, street: bool = False):
        """The faces, pairs of faces and edges by way of which a path can go.
        ``street``: only to receivers below every roof."""
        rt = self.tracer
        roof = np.abs(rt._still_faces.normal[:, 2]) >= 1e-6 if street else np.zeros(len(rt._still_faces.normal), bool)
        # the still faces that light from here reaches; a path over any other face is blocked anyway
        seen = [int(f) for f in np.flatnonzero(self._seen_faces(tx, ~roof))] if rt.use_reflection else []
        first = seen + ([GROUND] if rt.use_ground else [])
        groups = {1: np.array(first, int).reshape(-1, 1)} if rt.use_reflection else {}
        if rt.use_reflection and rt.max_depth >= 2:
            seqs = self._without_objects(lambda: rt._launch(tx[None]))[0]
            if rt.use_ground:
                for f in seen:
                    seqs.add((f, GROUND))
                    seqs.add((GROUND, f))
            roof, still = set(np.flatnonzero(roof).tolist()), len(rt._still_faces.normal)         # faces from there on belong to objects
            seqs = [s for s in seqs if max(s) < still and all(a != b for a, b in zip(s, s[1:])) and not roof.intersection(s)]
            for m in {len(s) for s in seqs}:
                groups[m] = np.array(sorted(s for s in seqs if len(s) == m), int)
        lit = np.zeros(0, int)
        if rt.use_diffraction and len(rt._still_edges.length):
            lit = np.asarray(self._without_objects(lambda: rt._lit_edges(tx)), int)
            lit = lit[lit < len(rt._still_edges.length)]
        return dict(faces=groups, edges=lit, street=street)

    def _seen_faces(self, tx, look=None, spacing: float = 2.0, most: int = 24):
        """Whether anything of each still face (in ``look``) is visible from
        ``tx`` in the still scene, looked up on points ``spacing`` metres apart."""
        F = self.tracer._still_faces
        seen = np.zeros(len(F.normal), bool)
        look = np.ones(len(F.normal), bool) if look is None else look
        if self._level():
            # nothing to see by looking under something: a wall that hides its
            # top edge hides the rest too, and a roof is seen from above
            upright = np.abs(F.normal[:, 2]) < 1e-6
            wall = np.flatnonzero(upright & look)
            seen[wall] = self._seen_walls(tx, wall, spacing)
            look = look & ~upright & (F.lo[:, 2] < tx[2])
        if look.any():
            self._seen_triangles(tx, seen, look, spacing, most)
        return seen

    def _seen_walls(self, tx, wall, spacing):
        """Whether the top edge of each upright face in ``wall`` is visible anywhere."""
        F = self.tracer._still_faces
        lo, hi, n = F.lo[wall], F.hi[wall], F.normal[wall]
        up = n[:, 0] * n[:, 1] <= 0                          # y grows with x along the wall
        a = np.c_[lo[:, 0], np.where(up, lo[:, 1], hi[:, 1])]
        b = np.c_[hi[:, 0], np.where(up, hi[:, 1], lo[:, 1])]
        parts = np.ceil(np.linalg.norm(b - a, axis=1) / spacing).astype(int) + 1
        of = np.repeat(np.arange(len(wall)), parts)
        k = np.arange(len(of)) - np.repeat(np.cumsum(parts) - parts, parts)
        f = (0.005 + 0.99 * k / np.maximum(parts[of] - 1, 1))[:, None]
        P = np.c_[a[of] + f * (b - a)[of], hi[of, 2] - 0.02]
        free = ~np.asarray(self.tracer._still_bvh.any_hit(np.broadcast_to(tx, P.shape), P))
        return np.bincount(of[free], minlength=len(wall)) > 0

    def _seen_triangles(self, tx, seen, look, spacing, most):
        """Mark in ``seen`` the faces among ``look`` with a visible point."""
        rt = self.tracer
        F = rt._still_faces
        T = rt._still_tris
        size = np.maximum(np.linalg.norm(T[:, 1] - T[:, 0], axis=1),
                          np.maximum(np.linalg.norm(T[:, 2] - T[:, 0], axis=1), np.linalg.norm(T[:, 2] - T[:, 1], axis=1)))
        level = np.clip(np.ceil(size / spacing), 2, most).astype(int)
        steps = [(2, look[F.tri_face])]                      # most faces that are visible show at a first glance
        steps += [(n, (level == n) & look[F.tri_face]) for n in np.unique(level[look[F.tri_face]]) if n > 2]
        for n, which in steps:
            which = np.flatnonzero(which)
            i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
            i, j = i[i + j <= n] / n, j[i + j <= n] / n
            c = 0.02 / n                                     # a little inside the triangle
            u, v = c + i * (1 - 3 * c), c + j * (1 - 3 * c)
            for a in range(0, len(which), 200_000 // len(u) + 1):
                w = which[a:a + 200_000 // len(u) + 1]
                w = w[~seen[F.tri_face[w]]]
                t = T[w]
                P = t[:, None, 0] + u[None, :, None] * (t[:, 1] - t[:, 0])[:, None] \
                    + v[None, :, None] * (t[:, 2] - t[:, 0])[:, None]
                hit = rt._still_bvh.any_hit(np.repeat(tx[None], P.shape[0] * P.shape[1], 0), P.reshape(-1, 3))
                seen[F.tri_face[w[~hit.reshape(P.shape[:2]).all(1)]]] = True

    def _trace_still(self, tx, rx, fc, seqs):
        rt = self.tracer

        def run():
            recs = []
            if rt.use_los:
                recs.append(rt._los(tx, rx, fc)[0])
            recs += [rt._trace_sequences(tx, rx, g, fc) for g in seqs["faces"].values()]
            if len(seqs["edges"]):
                recs += rt._diffraction(tx, rx, fc, seqs["edges"])
            return [r for r in recs if r is not None and len(r["rx"])]
        return self._without_objects(run)

    def _unblocked(self, tx, rx, still):
        """The kept paths that no object blocks now."""
        bvh = self.tracer.moving_bvh
        n = sum(len(r["rx"]) for r in still["recs"])
        self.stats["kept"] += n
        if bvh is None or not n:
            return [dict(r) for r in still["recs"]]
        out = []
        for r in still["recs"]:
            pts = r["points"]
            if r["kind"][0] == KIND_DIFFRACTION:               # tested just outside the edge, as the ray tracer does
                pts = pts + 0.01 * self.tracer.edges.out[r["faces"]]
            m = pts.shape[1]
            chain = np.concatenate([np.repeat(tx[None, None], len(pts), 0), pts, rx[r["rx"]][:, None]], 1)
            hit = bvh.any_hit(chain[:, :-1].reshape(-1, 3), chain[:, 1:].reshape(-1, 3)).reshape(-1, m + 1).any(1)
            self.stats["blocked"] += int(hit.sum())
            out.append(_select(r, ~hit))
        return [r for r in out if r is not None]

    # ------------------------------------------------------------------ #
    # paths on moving objects
    # ------------------------------------------------------------------ #
    def _on_objects(self, tx, rx, fc, still):
        rt = self.tracer
        if rt.moving_bvh is None:
            return []
        recs = []
        if rt.use_reflection:
            for g in self._object_sequences(tx, still["seqs"]["faces"]).values():
                recs.append(rt._trace_sequences(tx, rx, g, fc))
        if rt.use_diffraction and len(rt.object_edges):
            e = rt.object_edges
            mid = rt.edges.p0[e] + 0.5 * rt.edges.length[e, None] * rt.edges.e[e]
            reach = np.linalg.norm(mid - tx, axis=1) - 0.5 * rt.edges.length[e] <= rt.max_edge_distance
            recs += rt._diffraction(tx, rx, fc, e[reach])
        recs = [r for r in recs if r is not None and len(r["rx"])]
        self.stats["on_objects"] += sum(len(r["rx"]) for r in recs)
        return recs

    def _object_sequences(self, tx, still) -> dict:
        """Face sequences with at least one object face, by order. Reflections
        that end on an object: every still sequence whose light can fall on it.
        Reflections that go on from an object: rays aimed at the object's faces,
        directly and over still faces, and followed from there."""
        rt = self.tracer
        found = {(int(f),) for f in rt.object_faces}
        top = rt.max_depth
        O, D, H = [], [], []
        last = np.zeros((0, top), int)
        for m in range(top):                                # m still faces before the object
            pre = np.zeros((1, 0), int) if m == 0 else still.get(m, np.zeros((0, m), int))
            seq, images = self._lit_pairs(tx, pre)
            if m == top - 1:
                last = seq
            else:
                if m:
                    found.update(map(tuple, seq.tolist()))
                o, d, h = self._aim(seq, images)
                O.append(o), D.append(d)
                H.append(np.c_[h, np.full((len(h), top - h.shape[1]), -1)])
        if O:
            self._bounce(np.concatenate(O), np.concatenate(D), np.concatenate(H), found)
        if rt.use_ground:                                   # low walls and the ground next to them are easy to miss
            for q in [q for q in found if 1 < len(q) < top and q[0] in rt.object_faces]:
                found.update(q[:i] + (GROUND,) + q[i:] for i in range(1, len(q) + 1) if GROUND not in q[i - 1:i + 1])
        out = {}
        for m in {len(s) for s in found}:
            out[m] = np.array(sorted(s for s in found if len(s) == m), int)
        if len(last) and top > 1:
            out[top] = np.unique(np.concatenate([out.get(top, last[:0]), last]), axis=0)
        return out

    def _lit_pairs(self, tx, pre, chunk: int = 2_000_000):
        """Which object faces can the light reach over the still faces ``pre
        (K, m)``? Returns the face sequences ``(S, m + 1)``, object last, and the
        images of the transmitter for each, ``(S, m + 1, 3)``.

        The light that falls on one object face is a narrow bundle, so the test
        is whether its middle crosses each still face, or passes it by less than
        the radius of the object face (the bundle is narrower there). The
        blockage and the exact crossing are tested later, path by path."""
        rt, ob = self.tracer, self.tracer.placed
        K, m = pre.shape
        nf = len(rt.object_faces)
        first = rt.object_faces[0] if nf else 0
        lo, hi = rt.faces.lo[first:], rt.faces.hi[first:]
        centre, radius = 0.5 * (lo + hi), 0.5 * np.linalg.norm(hi - lo, axis=1) + 1e-3
        normal, offset = rt.faces.normal[first:], rt.faces.offset[first:]
        # which side of its plane the rest of the object is on: that side is never lit
        mid = np.zeros((int(ob.tri_obj.max()) + 1, 3)) if nf else np.zeros((0, 3))
        for a in range(3):
            c = ob.tris[:, :, a].mean(1)
            mid[:, a] = np.bincount(ob.tri_obj, c) / np.bincount(ob.tri_obj)
        convex = np.array([o.is_prism and len(o.footprint) <= 4 for o in self.scene.objects.values()], bool)
        inner = np.where(convex[ob.face_obj], np.sign(np.sum(mid[ob.face_obj] * normal, 1) - offset), 0.0)
        images = np.empty((K, m + 1, 3))
        images[:, 0] = tx
        geo = [rt._face_geom(pre[:, j])[:2] for j in range(m)]
        for j, (n, off) in enumerate(geo):
            I = images[:, j]
            images[:, j + 1] = I - 2 * (np.sum(I * n, 1) - off)[:, None] * n
        S, G = [], []
        step = max(1, chunk // max(nf, 1))
        for a in range(0, K, step):
            I = images[a:a + step, m]
            side = I @ normal.T - offset
            k, q = np.nonzero((side * inner <= 0) & (np.abs(side) > 1e-9))
            k = k + a
            target = centre[q]
            for j in range(m - 1, -1, -1):
                n, off = geo[j][0][k], geo[j][1][k]
                I = images[k, j + 1]
                v = target - I
                h0, h1 = np.sum(I * n, 1) - off, np.sum(target * n, 1) - off
                r = radius[q]
                # the object face reaches across the plane of the still face: its middle says little, keep it
                close = np.abs(h1) <= r
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = -h0 / (h1 - h0)
                X = I + np.where(np.isfinite(t), t, 0)[:, None] * v
                f = pre[k, j]
                g = f == GROUND
                fi = np.where(g, 0, f)
                on = np.all((X >= rt.faces.lo[fi] - r[:, None]) & (X <= rt.faces.hi[fi] + r[:, None]), 1) | g
                far = np.all((target >= rt.faces.lo[fi] - 2 * r[:, None]) & (target <= rt.faces.hi[fi] + 2 * r[:, None]), 1)
                ok = np.where(close, far | g, on & np.isfinite(t) & (t > 0) & (t < 1))
                k, q = k[ok], q[ok]
                target = np.where(close[ok, None], target[ok], X[ok])
            S.append(np.c_[pre[k], q + first])
            G.append(images[k])
        if not S:
            return np.zeros((0, m + 1), int), np.zeros((0, m + 1, 3))
        return np.concatenate(S), np.concatenate(G)

    def _aim(self, seq, images):
        """Rays over the still faces of ``seq`` to the points of its object
        face, as far as nothing blocks them: where they leave the object, the
        direction there, and the faces met."""
        rt, ob = self.tracer, self.tracer.placed
        m = seq.shape[1] - 1
        first = rt.object_faces[0]
        begin = np.searchsorted(ob.point_face, seq[:, -1] - first)
        count = np.searchsorted(ob.point_face, seq[:, -1] - first, side="right") - begin
        s = np.repeat(np.arange(len(seq)), count)
        P = ob.points[np.repeat(begin - np.r_[0, np.cumsum(count)[:-1]], count) + np.arange(len(s))]
        legs, target = [], P
        for j in range(m - 1, -1, -1):
            n, off, _ = rt._face_geom(seq[s, j])
            I = images[s, j + 1]
            v = target - I
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (off - np.sum(I * n, 1)) / np.sum(v * n, 1)
            ok = np.flatnonzero(np.isfinite(t) & (t > 1e-9) & (t < 1 - 1e-9))
            X = I[ok] + t[ok, None] * v[ok]
            on = rt._inside_face(seq[s[ok], j], X)
            ok, X = ok[on], X[on]
            legs = [(a[ok], b[ok]) for a, b in legs] + [(X, target[ok])]
            s, P, target = s[ok], P[ok], X
        legs.append((images[s, 0], target))
        free = np.ones(len(s), bool)
        for a, b in legs:
            q = np.flatnonzero(free)
            free[q] = ~rt._blocked(a[q], b[q])
        s, P, start = s[free], P[free], legs[0][0][free]
        d = P - start
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        n = rt.faces.normal[seq[s, -1]]
        return P, d - 2 * np.sum(d * n, 1, keepdims=True) * n, seq[s]

    def _bounce(self, o, d, hist, found):
        """Follow the rays that left an object and note the faces they meet."""
        rt = self.tracer
        n_met = (hist != -1).sum(1)
        for _ in range(rt.max_depth - 1):
            go = n_met < rt.max_depth
            o, d, hist, n_met = o[go], d[go], hist[go], n_met[go]
            if not len(o):
                return
            tg = np.full(len(o), np.inf)
            if rt.use_ground:
                with np.errstate(divide="ignore", invalid="ignore"):
                    tg = (rt.scene.ground_z - o[:, 2]) / d[:, 2]
                tg = np.where((tg > 1e-6) & np.isfinite(tg), tg, np.inf)
            t, tri = rt._cast(o, d, t_max=tg)
            face = np.where(tri >= 0, rt.faces.tri_face[np.maximum(tri, 0)], -1)
            if rt.use_ground:
                g = tg < t
                t, face = np.where(g, tg, t), np.where(g, GROUND, face)
            hit = np.isfinite(t)
            o, d, hist, n_met, t, face = o[hit], d[hit], hist[hit], n_met[hit], t[hit], face[hit]
            hist[np.arange(len(hist)), n_met] = face
            n_met = n_met + 1
            for row in np.unique(hist, axis=0).tolist():
                s = tuple(x for x in row if x != -1)
                if all(a != b for a, b in zip(s, s[1:])):
                    found.add(s)
            n = rt._face_geom(face)[0]
            o = o + t[:, None] * d
            d = d - 2 * np.sum(d * n, 1, keepdims=True) * n
