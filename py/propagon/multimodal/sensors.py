"""Cameras, depth cameras and LiDAR in the scene the channels are traced in (3.1).

A sensor stands at a fixed place or rides on a road user (``host``). It looks
at a :class:`View` of the scene, one frozen moment of it, with the triangles of
the same buildings, vehicles and people that reflect and block the radio paths.

>>> view = mm.View(scene, streets=net)
>>> cam = mm.CameraSensor("cam", position=(-40, -46, 6), yaw=20, pitch=10)
>>> shot = cam.capture(view)            # rgb, depth, distance, labels, instances, boxes
>>> lidar = mm.Lidar("lidar", host="car 3", position=(0, 0, 1.8))
>>> cloud = lidar.scan(view)            # points, range, intensity, labels, instances, ring, time
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry import rotation_matrix
from ..imaging import Camera, render
from .streets import StreetNetwork

LABELS = {"sky": 0, "ground": 1, "road": 2, "sidewalk": 3, "crosswalk": 4, "building": 5, "structure": 6,
          "car": 10, "van": 11, "bus": 12, "truck": 13, "pedestrian": 14, "child": 15, "object": 20}
LABEL_NAMES = {v: k for k, v in LABELS.items()}

_GROUND_RGB = {1: (0.45, 0.50, 0.38), 2: (0.27, 0.28, 0.30), 3: (0.62, 0.61, 0.58), 4: (0.90, 0.90, 0.88)}
_PAINT = np.array([(0.80, 0.82, 0.84), (0.12, 0.13, 0.15), (0.55, 0.57, 0.60), (0.62, 0.10, 0.10), (0.12, 0.25, 0.50),
                   (0.90, 0.90, 0.88), (0.20, 0.35, 0.28), (0.72, 0.55, 0.20)])
_CLOTHES = np.array([(0.15, 0.20, 0.45), (0.60, 0.15, 0.20), (0.20, 0.45, 0.30), (0.75, 0.60, 0.20), (0.35, 0.20, 0.45),
                     (0.85, 0.45, 0.20)])
LABEL_COLORS = {0: (135, 175, 225), 1: (120, 140, 90), 2: (90, 70, 110), 3: (225, 150, 215), 4: (240, 240, 240),
                5: (110, 110, 115), 6: (165, 135, 105), 10: (30, 100, 235), 11: (30, 170, 215), 12: (20, 190, 130),
                13: (105, 70, 220), 14: (235, 45, 60), 15: (255, 130, 40), 20: (245, 205, 50)}

# Diffuse reflectivity in the near infrared by label. Propagon's round numbers for
# telling surfaces apart, not measured values: pass your own with ``reflectivity=``.
DEFAULT_REFLECTIVITY = {"ground": 0.3, "road": 0.15, "sidewalk": 0.35, "crosswalk": 0.6, "building": 0.4,
                        "structure": 0.4, "car": 0.5, "van": 0.5, "bus": 0.5, "truck": 0.5, "pedestrian": 0.4,
                        "child": 0.4, "object": 0.4}


def colorize_labels(labels) -> np.ndarray:
    """A label image as an RGB picture (uint8)."""
    lut = np.zeros((256, 3), np.uint8)
    for k, c in LABEL_COLORS.items():
        lut[k] = c
    return lut[np.asarray(labels, np.uint8)]


def _category(o) -> str:
    c = getattr(o, "category", None) or o.name.split(" ")[0].lower()
    return c if c in LABELS else "object"


class View:
    """A frozen moment of a scene, ready for sensors: all sensors of one moment
    share its ray-tracing structure. ``streets`` (a :class:`StreetNetwork`)
    marks road, sidewalk and crosswalk on the ground plane."""

    def __init__(self, scene, streets: StreetNetwork | None = None):
        from ..rtcore import BVH
        self.scene, self.streets = scene, streets
        tris, _, kinds, blk = scene.triangles()
        self.triangles = tris
        self.instance = scene.triangle_objects() if len(tris) else np.zeros(0, int)
        self.objects = list(scene.objects.values())
        lab = np.full(len(tris), LABELS["structure"], np.uint8)
        blocks = scene._all_blocks()
        if len(tris):
            building = np.array([b["building"] >= 0 for b in blocks])[blk]
            lab[building] = LABELS["building"]
            terrain = getattr(scene, "terrain", None)
            if terrain is not None:
                z = terrain.height(tris[..., 0], tris[..., 1])
                lab[(kinds == 2) & np.all(np.abs(tris[..., 2] - z) < 1e-6, axis=1)] = LABELS["ground"]
            cat = np.array([LABELS[_category(o)] for o in self.objects] + [0], np.uint8)
            lab = np.where(self.instance >= 0, cat[self.instance], lab)
        self.label = lab
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]) if len(tris) else np.zeros((0, 3))
        self.normal = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
        self.bvh = BVH(tris) if len(tris) else None
        self.ground = bool(getattr(scene, "ground_plane", True)) and getattr(scene, "terrain", None) is None
        self.ground_z = float(getattr(scene, "ground_z", 0.0))

    def cast(self, origins, directions) -> dict:
        """First surface along each ray (unit ``directions``): ``range`` (m, inf
        = sky), ``label``, ``instance`` (index of the scene object, -1 = none)
        and ``cos`` of the angle of incidence."""
        o, d = np.broadcast_arrays(np.atleast_2d(np.asarray(origins, float)), np.atleast_2d(np.asarray(directions, float)))
        if self.bvh is not None:
            t, tri = self.bvh.closest_hit(o, d, min_distance=1e-3)
            t, tri = np.asarray(t, float).copy(), np.asarray(tri).copy()
        else:
            t, tri = np.full(len(d), np.inf), np.full(len(d), -1)
        hit = tri >= 0
        lab = np.zeros(len(d), np.uint8)
        inst = np.full(len(d), -1, int)
        cos = np.zeros(len(d))
        lab[hit], inst[hit] = self.label[tri[hit]], self.instance[tri[hit]]
        cos[hit] = np.abs(np.sum(self.normal[tri[hit]] * d[hit], 1))
        t[~hit] = np.inf
        if self.ground:
            with np.errstate(divide="ignore", invalid="ignore"):
                tg = (self.ground_z - o[:, 2]) / d[:, 2]
            g = (tg > 1e-6) & (tg < t)
            t[g], inst[g], cos[g] = tg[g], -1, np.abs(d[g, 2])
            p = o[g, :2] + tg[g, None] * d[g, :2]
            lab[g] = self.streets.ground_labels(p) if self.streets is not None else LABELS["ground"]
        elif self.streets is not None:                               # terrain: streets drawn on it
            g = lab == LABELS["ground"]
            lab[g] = self.streets.ground_labels((o + np.where(np.isfinite(t), t, 0)[:, None] * d)[g, :2])
        return dict(range=t, label=lab, instance=inst, cos=cos)

    def visible(self, a, b) -> np.ndarray:
        """Is the straight line from ``a`` to each ``b (N, 3)`` free?"""
        b = np.atleast_2d(np.asarray(b, float))
        a = np.broadcast_to(np.asarray(a, float), b.shape)
        return np.ones(len(b), bool) if self.bvh is None else ~np.asarray(self.bvh.any_hit(a, b))

    def boxes(self) -> list:
        """3D bounding box of every road user and object: ``name``, ``category``,
        ``center`` (3), ``size`` (length, width, height), ``yaw`` (deg), ``velocity`` (3)."""
        out = []
        for o in self.objects:
            v = (o.vertices if o.vertices is not None else
                 np.vstack([np.c_[o.footprint, np.full(len(o.footprint), z)] for z in (o.base, o.base + o.height)])) * o.scale
            lo, hi = v.min(0), v.max(0)
            if getattr(o, "dims", None) is not None:                  # wheels' gap below a body belongs to the box
                lo, hi = np.r_[-np.array(o.dims[:2]) / 2, 0.0] * o.scale, np.r_[np.array(o.dims[:2]) / 2, o.dims[2]] * o.scale
            out.append(dict(name=o.name, category=_category(o), center=(o.rotation @ (0.5 * (lo + hi)) + o.position).tolist(),
                            size=(hi - lo).tolist(), yaw=float(o.orientation[0]), velocity=o.velocity.tolist()))
        return out

    def _pose(self, sensor):
        """World position, rotation (sensor to world) and velocity of a mounted sensor."""
        R = rotation_matrix(sensor.yaw, sensor.pitch, sensor.roll)
        p = np.asarray(sensor.position, float)
        if sensor.host is None:
            return p, R, np.zeros(3), np.zeros(3)
        o = self.scene.objects.get(sensor.host)
        if o is None:
            raise KeyError(f"sensor {sensor.name!r} rides on {sensor.host!r}, which is not in the scene")
        q = o.rotation @ p + o.position
        return q, o.rotation @ R, o.point_velocity(q)[0], o.angular_velocity


def box_corners(box) -> np.ndarray:
    """The 8 corners ``(8, 3)`` of a box from :meth:`View.boxes`."""
    s = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * box["size"]
    return s @ rotation_matrix(box["yaw"], 0, 0).T + box["center"]


# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #

@dataclass
class CameraSensor:
    """An RGB, depth and segmentation camera.

    ``position`` (m) and the angles ``yaw``, ``pitch`` (positive looks down) and
    ``roll`` (deg) are in the scene, or in the frame of the road user ``host``
    (x forward, y left, z up from the ground under its centre). ``fov_deg`` is
    the vertical field of view, ``samples`` the rays per pixel of the RGB image."""

    name: str = "camera"
    position: tuple = (0.0, 0.0, 6.0)
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    host: str | None = None
    width: int = 640
    height: int = 360
    fov_deg: float = 50.0
    samples: int = 2
    ambient_occlusion: int = 2

    def camera(self, view: View) -> Camera:
        """The :class:`propagon.Camera` at its place in the scene."""
        p, R, _, _ = view._pose(self)
        return Camera(position=tuple(p), look_at=tuple(p + R[:, 0]), fov_deg=self.fov_deg, up=tuple(R[:, 2]))

    def intrinsics(self) -> np.ndarray:
        """3 by 3 matrix (pixels; x right, y down, z forward)."""
        f = self.height / 2 / np.tan(np.radians(self.fov_deg) / 2)
        return np.array([[f, 0, self.width / 2], [0, f, self.height / 2], [0, 0, 1.0]])

    def extrinsics(self, view: View) -> np.ndarray:
        """4 by 4 matrix from scene to camera coordinates (x right, y down, z forward)."""
        p, f, r, u = self.camera(view).basis()
        R = np.stack([r, -u, f])
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R, -R @ p
        return M

    def capture(self, view: View, rgb: bool = True) -> dict:
        """One shot: ``rgb (H, W, 3)`` uint8, ``depth`` (m along the optical axis,
        inf = sky), ``distance`` (m along the ray), ``labels``, ``instances``
        (index into ``view.objects``, -1 = none), ``boxes`` (visible objects
        with their pixel box, visible pixels and 3D box), ``intrinsics`` and
        ``extrinsics``."""
        cam = self.camera(view)
        d = cam.rays(self.width, self.height)
        h = view.cast(np.asarray(cam.position, float)[None], d)
        shape = (self.height, self.width)
        dist = h["range"].reshape(shape)
        inst = h["instance"].reshape(shape)
        out = dict(depth=(dist * (d @ cam.basis()[1]).reshape(shape)).astype(np.float32), distance=dist.astype(np.float32),
                   labels=h["label"].reshape(shape), instances=inst.astype(np.int32), intrinsics=self.intrinsics(),
                   extrinsics=self.extrinsics(view), boxes=[])
        box = view.boxes()
        for k in np.unique(inst[inst >= 0]):
            y, x = np.nonzero(inst == k)
            out["boxes"].append(dict(box[k], instance=int(k), pixels=int(len(x)),
                                     bbox=[int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]))
        if rgb:
            colors = {}
            for o in view.objects:
                c = _category(o)
                pal = _CLOTHES if c in ("pedestrian", "child") else _PAINT
                colors[o.name] = pal[sum(map(ord, o.name)) % len(pal)]
            ground = None
            if view.streets is not None:
                lut = np.array([_GROUND_RGB[k] for k in (1, 1, 2, 3, 4)])

                def ground(xy):
                    return lut[view.streets.ground_labels(xy)]
            out["rgb"] = render(view.scene, cam, width=self.width, height=self.height, samples=self.samples,
                                ambient_occlusion=self.ambient_occlusion, object_colors=colors, ground_colors=ground,
                                ground=view.ground)
        return out


# --------------------------------------------------------------------------- #
# LiDAR
# --------------------------------------------------------------------------- #

@dataclass
class Lidar:
    """A spinning LiDAR with ``channels`` lasers between the elevations ``fov_deg``
    (down, up) and one shot every ``azimuth_step`` degrees.

    A return is kept when its strength ``reflectivity * cos(incidence) *
    exp(-2 extinction R) / R^2`` reaches that of a surface of 10 % reflectivity
    facing the sensor at ``range_10`` metres, and its range lies between
    ``min_range`` and ``max_range``. ``extinction`` (1/m) stands for fog or rain.
    ``noise`` is the standard deviation of the range (m), ``dropout`` the share of
    returns lost at random. With ``motion=True`` a LiDAR on a moving host
    drives on during its sweep of ``1 / rate`` seconds, as real ones do.

    ``reflectivity``: ``{label: value}`` over ``DEFAULT_REFLECTIVITY``. Those
    defaults are assumed values, not measurements, and mirror-like surfaces
    such as glass are treated as matt."""

    name: str = "lidar"
    position: tuple = (0.0, 0.0, 1.8)
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    host: str | None = None
    channels: int = 32
    fov_deg: tuple = (-25.0, 15.0)
    azimuth_step: float = 0.4
    rate: float = 10.0
    range_10: float = 80.0
    min_range: float = 0.5
    max_range: float = 200.0
    noise: float = 0.02
    dropout: float = 0.0
    extinction: float = 0.0
    motion: bool = False
    reflectivity: dict = field(default_factory=dict)

    def rays(self):
        """Directions ``(N, 3)`` in the sensor frame, ring and firing time (s) of each shot."""
        az = np.radians(np.arange(0.0, 360.0 - 1e-9, self.azimuth_step))
        el = np.radians(np.linspace(self.fov_deg[0], self.fov_deg[1], self.channels))
        A, E = np.meshgrid(az, el, indexing="ij")
        d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
        ring = np.tile(np.arange(self.channels), len(az))
        t = np.repeat(np.arange(len(az)) / len(az) / self.rate, self.channels)
        return d, ring, t

    def scan(self, view: View, seed: int = 0) -> dict:
        """One sweep: ``points (N, 3)`` in the sensor frame at each shot, ``world
        (N, 3)`` in the scene (without range noise), ``range``, ``intensity``
        (0 to 1), ``labels``, ``instances``, ``ring``, ``time``, and the sensor's
        ``position`` and ``rotation`` (sensor to scene) at the start of the sweep."""
        rng = np.random.default_rng(seed)
        d, ring, t = self.rays()
        p, R, v, w = view._pose(self)
        if self.motion and self.host is not None:
            # the host turns about its vertical axis while it drives
            a = w[2] * t
            D = d @ R.T
            c, s = np.cos(a), np.sin(a)
            D = np.c_[c * D[:, 0] - s * D[:, 1], s * D[:, 0] + c * D[:, 1], D[:, 2]]
            O = p + t[:, None] * v
        else:
            D, O = d @ R.T, np.broadcast_to(p, d.shape)
        h = view.cast(O, D)
        refl = np.zeros(256)
        for k, x in {**DEFAULT_REFLECTIVITY, **self.reflectivity}.items():
            refl[LABELS[k]] = x
        r = h["range"]
        with np.errstate(over="ignore", invalid="ignore"):
            inten = refl[h["label"]] * h["cos"] * np.exp(-2 * self.extinction * np.where(np.isfinite(r), r, 0))
            ok = np.isfinite(r) & (r >= self.min_range) & (r <= self.max_range) & (inten / r ** 2 >= 0.1 / self.range_10 ** 2)
        if self.dropout > 0:
            ok &= rng.random(len(r)) >= self.dropout
        rn = r[ok] + (rng.normal(0, self.noise, ok.sum()) if self.noise > 0 else 0.0)
        return dict(points=(rn[:, None] * d[ok]).astype(np.float32), world=(O[ok] + r[ok, None] * D[ok]).astype(np.float32),
                    range=rn.astype(np.float32), intensity=inten[ok].astype(np.float32), labels=h["label"][ok],
                    instances=h["instance"][ok].astype(np.int32), ring=ring[ok].astype(np.int16),
                    time=t[ok].astype(np.float32), position=p, rotation=R)


def depth_to_points(depth, intrinsics, extrinsics) -> np.ndarray:
    """Scene coordinates ``(N, 3)`` of the finite pixels of a depth image."""
    y, x = np.nonzero(np.isfinite(depth))
    z = np.asarray(depth, float)[y, x]
    K = np.asarray(intrinsics)
    c = np.c_[(x + 0.5 - K[0, 2]) / K[0, 0] * z, (y + 0.5 - K[1, 2]) / K[1, 1] * z, z]
    M = np.asarray(extrinsics)
    return (c - M[:3, 3]) @ M[:3, :3]
