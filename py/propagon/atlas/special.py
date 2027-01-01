"""More kinds of scenario for library 2 (2.15): indoor offices, factory halls,
aerial users at several heights (drones), vehicle routes, moving traffic and
satellites above a city.

Indoor and factory scenes are built from the TR 38.901 layouts (InH office
120 m by 50 m, InF hall), with ITU-R P.2040 materials; outdoor variants add
receiver or transmitter sets to a city scene from :mod:`propagon.atlas.city`.
"""
from __future__ import annotations

import math

import numpy as np

from .format import DeviceSet


# --------------------------------------------------------------------------- #
# Indoor scenes
# --------------------------------------------------------------------------- #

def _slab(scene, x0, y0, x1, y1, z0, z1, material):
    """A wall from (x0, y0) to (x1, y1), as one sheet: the ray tracer gives every surface
    that a wave crosses the thickness of its material, thus a box of two would count twice."""
    if math.hypot(x1 - x0, y1 - y0) < 1e-6:
        return
    scene.add_mesh([[x0, y0, z0], [x1, y1, z0], [x1, y1, z1], [x0, y0, z1]], [[0, 1, 2], [0, 2, 3]], material=material)


def _occupied(scene, p, gap: float = 0.1):
    """Which points ``p (N, 3)`` lie in a machine or closer than ``gap`` metres to a wall."""
    out = scene.inside(p) >= 0 if scene.n_buildings else np.zeros(len(p), bool)
    T = np.concatenate([b["tris"] for b in scene._blocks if b["building"] < 0] or [np.zeros((0, 3, 3))])
    T = T[np.ptp(T[:, :, 2], axis=1) > 1e-6]                                   # the walls, not the ceiling
    lo, hi = T.min(1), T.max(1)
    for wall in np.unique(np.c_[T[:, 0, :2], T[:, 1, :2], T[:, 2, :2], lo[:, 2], hi[:, 2]], axis=0):
        q = wall[:6].reshape(3, 2)
        far = np.linalg.norm(q[:, None] - q[None], axis=-1)
        a, b = (q[k] for k in np.unravel_index(np.argmax(far), far.shape))
        t = np.clip((p[:, :2] - a) @ (b - a) / far.max() ** 2, 0, 1)
        near = np.linalg.norm(p[:, :2] - a - t[:, None] * (b - a), axis=1) < gap
        out |= near & (p[:, 2] >= wall[6]) & (p[:, 2] <= wall[7])
    return out


def _plane(scene, x0, y0, x1, y1, z, material, step=10.0):
    """A horizontal rectangle at height ``z`` (ceiling) as a mesh."""
    xs = np.linspace(x0, x1, max(2, int(round((x1 - x0) / step)) + 1))
    ys = np.linspace(y0, y1, max(2, int(round((y1 - y0) / step)) + 1))
    X, Y = np.meshgrid(xs, ys)
    V = np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)]
    ny, nx = X.shape
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    scene.add_mesh(V, np.r_[np.c_[a, d, b], np.c_[a, c, d]], material=material)


def office_scene(length: float = 120.0, width: float = 50.0, height: float = 3.0, room: float = 10.0,
                 corridor: float = 4.0, seed: int = 0):
    """An open-plan and cellular office floor in the TR 38.901 InH layout
    (``length`` by ``width`` by ``height`` m): glass outer walls, a central
    corridor, plasterboard rooms along both sides with door gaps, concrete
    floor and ceiling-board ceiling. Origin at the floor centre."""
    from ..scene import Scene
    rng = np.random.default_rng(seed)
    sc = Scene(ground_material="itu-concrete")
    L, W = length / 2, width / 2
    for (x0, y0, x1, y1) in ((-L, -W, L, -W), (L, -W, L, W), (L, W, -L, W), (-L, W, -L, -W)):
        _slab(sc, x0, y0, x1, y1, 0.0, height, "itu-glass")
    c = corridor / 2
    for side in (-1, 1):
        yw = side * c
        y_out = side * W
        xs = np.arange(-L, L + 1e-9, room)
        for xa, xb in zip(xs[:-1], xs[1:]):
            door = rng.uniform(xa + 1.0, xb - 2.0)
            _slab(sc, xa, yw, door, yw, 0.0, height, "itu-plasterboard")         # corridor wall with a door
            _slab(sc, door + 1.0, yw, xb, yw, 0.0, height, "itu-plasterboard")
        for x in xs[1:-1]:
            _slab(sc, x, yw, x, y_out, 0.0, height, "itu-plasterboard")         # walls between rooms
    _plane(sc, -L, -W, L, W, height, "itu-ceiling-board")
    return sc


def factory_scene(length: float = 120.0, width: float = 60.0, height: float = 10.0, clutter_density: float = 0.4,
                  clutter_size: float = 4.0, clutter_height: float = 3.0, seed: int = 0):
    """A factory hall in the TR 38.901 InF layout: concrete outer walls, metal
    roof, and metal machines (boxes ``clutter_size`` wide, ``clutter_height``
    high) covering ``clutter_density`` of the floor on a jittered grid."""
    from ..scene import Building, Scene
    rng = np.random.default_rng(seed)
    sc = Scene(ground_material="itu-concrete")
    L, W = length / 2, width / 2
    for (x0, y0, x1, y1) in ((-L, -W, L, -W), (L, -W, L, W), (L, W, -L, W), (-L, W, -L, -W)):
        _slab(sc, x0, y0, x1, y1, 0.0, height, "itu-concrete")
    pitch = clutter_size / math.sqrt(max(clutter_density, 1e-3))
    for x in np.arange(-L + pitch / 2, L - clutter_size / 2, pitch):
        for y in np.arange(-W + pitch / 2, W - clutter_size / 2, pitch):
            if abs(y) < 3.0:                                                  # a central aisle
                continue
            cx, cy = x + rng.uniform(-0.2, 0.2) * pitch, y + rng.uniform(-0.2, 0.2) * pitch
            s = clutter_size / 2 * rng.uniform(0.7, 1.0)
            h = clutter_height * rng.uniform(0.6, 1.0)
            sc.add_building(Building(np.array([[cx - s, cy - s], [cx + s, cy - s], [cx + s, cy + s], [cx - s, cy + s]]),
                                     h, 0.0, "itu-metal"))
    _plane(sc, -L, -W, L, W, height, "itu-metal")
    return sc


def ceiling_grid(length, width, height, pitch=20.0, drop=0.3, name="ap", xs=None, ys=None, scene=None):
    """Access points on a ``pitch`` grid (or at ``xs`` x ``ys``) ``drop``
    metres below the ceiling; an AP that would sit inside a wall or a machine
    moves 1.5 m along x."""
    xs = np.arange(-length / 2 + pitch / 2, length / 2, pitch) if xs is None else np.asarray(xs, float)
    ys = np.arange(-width / 2 + pitch / 2, width / 2, pitch) if ys is None else np.asarray(ys, float)
    X, Y = np.meshgrid(xs, ys)
    p = np.c_[X.ravel(), Y.ravel(), np.full(X.size, height - drop)]
    if scene is not None:
        p[_occupied(scene, p), 0] += 1.5
    return DeviceSet(name, p, "bs")


def floor_grid(scene, length, width, spacing=2.0, height=1.0, margin=0.5, name="grid"):
    """Users on a grid over the floor, outside walls and machines."""
    x = np.arange(-length / 2 + margin, length / 2 - margin + 1e-9, spacing)
    y = np.arange(-width / 2 + margin, width / 2 - margin + 1e-9, spacing)
    X, Y = np.meshgrid(x, y)
    p = np.c_[X.ravel(), Y.ravel(), np.full(X.size, height)]
    idx = np.arange(len(p))
    keep = ~_occupied(scene, p)
    return DeviceSet(name, p[keep], "grid", grid=dict(x=x.tolist(), y=y.tolist(), z=float(height),
                                                       spacing=float(spacing), shape=[len(y), len(x)],
                                                       index=idx[keep]))


def indoor_scenario(name: str, kind: str = "office", carriers=(3.5e9, 7e9, 28e9, 60e9, 140e9), spacing: float = 2.0,
                    max_paths: int = 32, tracer: dict | None = None, out=None, progress=None, seed: int = 0):
    """An indoor office (``kind="office"``) or factory (``"factory"``) scenario
    with ceiling access points, a user grid, AP-to-user and AP-to-AP paths."""
    from .format import trace_scenario
    if kind == "office":
        L, W, H = 120.0, 50.0, 3.0
        scene = office_scene(L, W, H, seed=seed)
        # one AP every 20 m along the corridor and in the middle of the room rows
        aps = ceiling_grid(L, W, H, xs=np.arange(-L / 2 + 5.0, L / 2, 20.0), ys=[-13.5, 0.0, 13.5], scene=scene)
        uz = 1.0
    elif kind == "factory":
        L, W, H = 120.0, 60.0, 10.0
        scene = factory_scene(L, W, H, seed=seed)
        aps = ceiling_grid(L, W, H, pitch=20.0, drop=2.0, scene=scene)
        uz = 1.5
    else:
        raise ValueError("kind is 'office' or 'factory'")
    grid = floor_grid(scene, L, W, spacing, uz)
    settings = dict(max_depth=2, diffraction=True, scattering=False, wall_model="slab", refraction=True,
                    max_transmissions=4, ground=True)
    settings.update(tracer or {})
    meta = dict(environment="indoor-office" if kind == "office" else "indoor-factory", city="Generic",
                country="", continent="", layout=f"TR 38.901 {'InH' if kind == 'office' else 'InF'} "
                f"{L:g} m x {W:g} m x {H:g} m", setup=dict(kind=kind, spacing=spacing, seed=seed, tracer=settings))
    sc = trace_scenario(name, scene, {"ap": aps}, {"grid": grid, "ap": aps}, list(carriers),
                        pairs=[("ap", "grid"), ("ap", "ap")], meta=meta, progress=progress, max_paths=max_paths,
                        **settings)
    if out:
        sc.save(out)
    return sc


# --------------------------------------------------------------------------- #
# Outdoor variants on a city scene
# --------------------------------------------------------------------------- #

def aerial_grids(scene, half_size: float, heights=(30.0, 60.0, 120.0), spacing: float = 10.0) -> dict:
    """Receiver grids for drones at several heights above the ground (outside buildings)."""
    from .city import user_grid
    out = {}
    for h in heights:
        g = user_grid(scene, half_size, spacing, h, center=(0.0, 0.0))
        g.name, g.kind = f"uav{int(round(h))}", "drone"
        out[g.name] = g
    return out


def free_route(scene, half_size: float, step: float = 2.0, height: float = 1.5, n_angles: int = 36,
               speed: float = 13.9, name: str = "route") -> DeviceSet:
    """The longest straight run of free ground (no building) through the area,
    tried at ``n_angles`` headings and several offsets, sampled every ``step``
    metres, with velocity ``speed`` m/s along it and a time per point."""
    best = None
    t = np.arange(-half_size, half_size + 1e-9, step)
    for a in np.linspace(0, np.pi, n_angles, endpoint=False):
        d = np.array([np.cos(a), np.sin(a)])
        n = np.array([-d[1], d[0]])
        for off in np.linspace(-0.6 * half_size, 0.6 * half_size, 13):
            p = np.c_[off * n[0] + t * d[0], off * n[1] + t * d[1], np.full(len(t), height)]
            inside = np.abs(p[:, 0]) > half_size
            inside |= np.abs(p[:, 1]) > half_size
            if scene.n_buildings:
                inside |= scene.inside(p) >= 0
            # longest run of free points
            run, lo, best_run = 0, 0, (0, 0)
            for i, bad in enumerate(np.r_[inside, True]):
                if bad:
                    if run > best_run[1] - best_run[0]:
                        best_run = (lo, i)
                    run, lo = 0, i + 1
                else:
                    run += 1
            if best is None or best_run[1] - best_run[0] > best[0]:
                best = (best_run[1] - best_run[0], p[best_run[0]:best_run[1]], d)
    _, pts, d = best
    terrain = getattr(scene, "terrain", None)
    if terrain is not None:
        pts = pts.copy()
        pts[:, 2] = height + terrain.height(pts[:, 0], pts[:, 1])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))]
    v = np.broadcast_to(np.r_[d * speed, 0.0], (len(pts), 3))
    return DeviceSet(name, pts, "route", velocities=v, times=s / speed, info=dict(speed=speed, step=step))


def add_traffic(scene, route: DeviceSet, n: int = 6, speed: float = 13.9, seed: int = 0):
    """Cars and buses driving along ``route`` (both directions, 3.5 m apart
    sideways), as moving scene objects: their paths get their own Doppler."""
    from .. import objects
    rng = np.random.default_rng(seed)
    p = route.positions
    if len(p) < 2:
        return []
    d = p[-1, :2] - p[0, :2]
    d /= np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    head = math.degrees(math.atan2(d[1], d[0]))
    out = []
    for k in range(n):
        i = int(rng.integers(0, len(p)))
        sgn = 1 if k % 2 == 0 else -1
        pos = p[i, :2] + sgn * 3.5 * nrm
        make = objects.bus if k % 4 == 3 else objects.car
        o = make(name=f"vehicle {k}", position=(pos[0], pos[1], scene.floor(*pos)),
                 orientation=(head if sgn > 0 else head + 180.0, 0.0, 0.0),
                 velocity=(sgn * speed * d[0], sgn * speed * d[1], 0.0))
        if scene.n_buildings and np.any(scene.inside(np.r_[pos, 1.0][None]) >= 0):
            continue
        scene.add_object(o)
        out.append(o)
    return out


def satellites(center_lat: float, elevations=(30.0, 60.0, 90.0), azimuth: float = 180.0, altitude_km: float = 600.0,
               name: str = "sat") -> DeviceSet:
    """Satellites at ``altitude_km`` seen from the area centre at the given
    elevations (local coordinates, metres; spherical Earth)."""
    Re = 6_371_000.0
    h = altitude_km * 1e3
    pos = []
    for el in elevations:
        e = math.radians(el)
        slant = -Re * math.sin(e) + math.sqrt((Re * math.sin(e)) ** 2 + h * h + 2 * Re * h)
        az = math.radians(azimuth)
        horiz = slant * math.cos(e)
        pos.append([horiz * math.sin(az), horiz * math.cos(az), slant * math.sin(e)])
    return DeviceSet(name, np.array(pos), "satellite", info=dict(altitude_km=altitude_km, elevations=list(elevations)))
