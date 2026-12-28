"""Traffic (3.1): cars, buses, trucks and pedestrians that follow streets, signals and each other.

>>> net = mm.grid_streets(4, 4)                       # the streets of pg.city_grid(4, 4)
>>> tr = mm.simulate_traffic(net, vehicles=30, pedestrians=20, duration=20, dt=0.1, seed=1)
>>> tr.place(scene, 0)                                # every road user as a scene object at t = 0

Vehicles follow the intelligent driver model (IDM) of Treiber, Hennecke and
Helbing (Phys. Rev. E 62, 1805, 2000; parameters of its Table I, with the
desired speed set by the street). Pedestrians follow the social force model of
Helbing and Molnar (Phys. Rev. E 51, 4282, 1995; its parameters) along
sidewalks and crosswalks. What the papers do not cover is Propagon's own and
kept simple: fixed-time signals at junctions of three or more streets, one
vehicle movement per conflict area at a time, turn choice at random (buses and
trucks go straight on where they can), no lane changes, and sidewalk edges as
hard limits. Vehicles and people wait for each other where their ways cross.
Buses and trucks are rigid, so in a tight turn their tail can cut a corner, but
not one on which people walk.

For larger studies run SUMO and read its floating-car data with
:func:`read_sumo_fcd`; :meth:`StreetNetwork.to_sumo` writes the same streets
for SUMO.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ..scene import points_in_polygon
from .streets import StreetNetwork, _distance

# length, width, height (m): propagon.objects, and TR 38.901 Table 7.9.1 sizes for people
DIMENSIONS = {"car": (4.5, 1.8, 1.5), "van": (5.5, 2.0, 2.5), "bus": (12.0, 2.55, 3.2),
              "truck": (16.5, 2.55, 4.0), "pedestrian": (0.5, 0.5, 1.75), "child": (0.2, 0.3, 1.0)}
VEHICLES = ("car", "van", "bus", "truck")
DEFAULT_MIX = {"car": 0.80, "van": 0.12, "bus": 0.04, "truck": 0.04}


@dataclass
class IDM:
    """Intelligent driver model, Table I of Treiber et al. (2000). The desired
    speed is the street's limit. ``lateral`` (m/s^2, Propagon's choice) limits
    the speed in turns to ``sqrt(lateral * radius)``."""

    headway: float = 1.6        # T (s)
    accel: float = 0.73         # a (m/s^2)
    decel: float = 1.67         # b (m/s^2)
    exponent: float = 4.0       # delta
    gap: float = 2.0            # s0 (m)
    lateral: float = 2.0

    def acceleration(self, v, v0, gap=np.inf, v_leader=0.0):
        """``dv/dt`` at speed ``v``, desired speed ``v0``, bumper-to-bumper
        ``gap`` and leader speed ``v_leader`` (eqs. 6 and 7 with s1 = 0)."""
        s = self.gap + np.maximum(0.0, self.headway * v + v * (v - v_leader) / (2 * math.sqrt(self.accel * self.decel)))
        return self.accel * (1 - (v / v0) ** self.exponent - (s / np.maximum(gap, 0.01)) ** 2)

    def equilibrium_gap(self, v, v0):
        """Gap (m) at which a platoon drives at constant speed ``v``."""
        return (self.gap + self.headway * v) / np.sqrt(1 - (v / v0) ** self.exponent)


@dataclass
class SocialForce:
    """Social force model with the parameters of Helbing and Molnar (1995)."""

    speed: float = 1.34         # mean desired speed (m/s)
    speed_std: float = 0.26
    max_factor: float = 1.3     # top speed over desired speed
    relaxation: float = 0.5     # tau (s)
    v0: float = 2.1             # repulsion potential (m^2/s^2)
    sigma: float = 0.3          # its range (m)
    step: float = 2.0           # Delta t of the elliptical potential (s)
    sight_deg: float = 200.0    # angle of sight 2 phi
    behind: float = 0.5         # influence c of people out of sight

    def repulsion(self, pos, vel, heading):
        """Repulsive acceleration ``(N, 2)`` of every pedestrian from all others (eqs. 3, 4, 7, 13)."""
        n = len(pos)
        if n < 2:
            return np.zeros((n, 2))
        r = pos[:, None] - pos[None]                              # r_ab = r_a - r_b
        y = vel[None] * self.step
        a = np.linalg.norm(r, axis=-1) + 1e-9
        q = r - y
        c = np.linalg.norm(q, axis=-1) + 1e-9
        b = 0.5 * np.sqrt(np.maximum((a + c) ** 2 - np.sum(y ** 2, -1), 1e-6))
        f = (self.v0 / self.sigma * np.exp(-b / self.sigma) * (a + c) / (4 * b))[..., None] * (r / a[..., None] + q / c[..., None])
        mag = np.linalg.norm(f, axis=-1)
        seen = np.einsum("ik,ijk->ij", heading, -f) >= mag * math.cos(math.radians(self.sight_deg / 2))
        w = np.where(seen, 1.0, self.behind)
        w[np.arange(n), np.arange(n)] = 0.0
        return np.sum(w[..., None] * f, axis=1)


# --------------------------------------------------------------------------- #
# Trajectories
# --------------------------------------------------------------------------- #

@dataclass
class Trajectories:
    """Motion of every road user: ``times (T,)``, ``position (T, N, 3)`` (centre
    of the footprint, on the ground), ``heading (T, N)`` in degrees (0 = +x,
    counter-clockwise) and ``speed (T, N)`` m/s. NaN where a road user is not
    in the area. ``dims (N, 3)`` are length, width and height."""

    times: np.ndarray
    names: list
    kinds: list
    dims: np.ndarray
    position: np.ndarray
    heading: np.ndarray
    speed: np.ndarray
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.times = np.asarray(self.times, float).reshape(-1)
        T, N = len(self.times), len(self.names)
        self.dims = np.asarray(self.dims, float).reshape(N, 3)
        self.position = np.asarray(self.position, float).reshape(T, N, 3)
        self.heading = np.asarray(self.heading, float).reshape(T, N)
        self.speed = np.asarray(self.speed, float).reshape(T, N)

    def __len__(self):
        return len(self.times)

    def __repr__(self):
        c = {k: self.kinds.count(k) for k in dict.fromkeys(self.kinds)}
        return f"Trajectories({len(self)} times, {', '.join(f'{v} {k}' for k, v in c.items()) or 'empty'})"

    @property
    def present(self) -> np.ndarray:
        """``(T, N)``: which road users are in the area."""
        return np.isfinite(self.position[..., 0])

    @property
    def velocity(self) -> np.ndarray:
        """``(T, N, 3)`` m/s, along the heading."""
        a = np.radians(self.heading)
        return np.stack([self.speed * np.cos(a), self.speed * np.sin(a), np.where(self.present, 0.0, np.nan)], -1)

    @property
    def yaw_rate(self) -> np.ndarray:
        """``(T, N)`` rad/s from the headings (0 where a neighbour in time is missing)."""
        out = np.zeros_like(self.heading)
        if len(self) > 1:
            d = np.radians((np.diff(self.heading, axis=0) + 180) % 360 - 180) / np.diff(self.times)[:, None]
            d = np.where(np.isfinite(d), d, 0.0)
            out[:-1] += 0.5 * d
            out[1:] += 0.5 * d
            out[0], out[-1] = d[0], d[-1]
        return out

    def index(self, name) -> int:
        return name if isinstance(name, (int, np.integer)) else self.names.index(name)

    def select(self, users) -> Trajectories:
        """Only the given road users (names, indices or a kind)."""
        if isinstance(users, str) and users not in self.names:
            idx = [i for i, k in enumerate(self.kinds) if k == users or (users == "vehicle" and k in VEHICLES)]
        else:
            idx = [self.index(u) for u in ([users] if isinstance(users, (str, int)) else users)]
        return Trajectories(self.times, [self.names[i] for i in idx], [self.kinds[i] for i in idx], self.dims[idx],
                            self.position[:, idx], self.heading[:, idx], self.speed[:, idx], dict(self.info))

    def resample(self, times) -> Trajectories:
        """Linear interpolation at new ``times`` (headings along the shorter turn)."""
        t = np.atleast_1d(np.asarray(times, float))
        if t.min() < self.times[0] - 1e-9 or t.max() > self.times[-1] + 1e-9:
            raise ValueError("times lie outside the recorded interval")
        j = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, max(len(self) - 2, 0))
        k = np.minimum(j + 1, len(self) - 1)
        w = np.where(k > j, (t - self.times[j]) / np.maximum(self.times[k] - self.times[j], 1e-12), 0.0)

        def mix(x, turn=False):
            ww = w.reshape((-1,) + (1,) * (x.ndim - 1))
            d = x[k] - x[j]
            if turn:
                d = (d + 180) % 360 - 180
            # exactly on a sample: do not let a missing neighbour spoil it
            return np.where(ww <= 1e-9, x[j], np.where(ww >= 1 - 1e-9, x[k], x[j] + ww * d))
        return Trajectories(t, list(self.names), list(self.kinds), self.dims, mix(self.position),
                            mix(self.heading, True), mix(self.speed), dict(self.info))

    # ------------------------------------------------------------------ #
    def objects(self, i: int, shape: str = "body") -> list:
        """The road users present at time index ``i`` as :class:`propagon.SceneObject`,
        with their velocity and yaw rate. ``shape``: ``"body"`` (a car with bonnet,
        windscreen and roof, see :func:`propagon.multimodal.road_user`) or ``"box"``."""
        from .bodies import road_user
        v, w = self.velocity[i], self.yaw_rate[i]
        return [road_user(self.kinds[n], self.names[n], self.dims[n], shape, position=self.position[i, n],
                          orientation=(self.heading[i, n], 0, 0), velocity=v[n], angular_velocity=(0, 0, w[n]))
                for n in np.nonzero(self.present[i])[0]]

    def place(self, scene, i: int, shape: str = "body") -> list:
        """Put the road users of time index ``i`` into ``scene`` (replacing the
        ones placed before) and return them."""
        old = [o for o in list(scene.objects.values()) if getattr(o, "road_user", False)]
        if old:
            scene.remove(*old)
        terrain = getattr(scene, "terrain", None)
        gz = float(getattr(scene, "ground_z", 0.0))
        out = []
        for o in self.objects(i, shape):
            z = float(np.ravel(terrain.height(o.position[0], o.position[1]))[0]) if terrain is not None else gz
            o.position = (o.position[0], o.position[1], z + o.position[2])
            out.append(scene.add_object(o))
        return out

    # ------------------------------------------------------------------ #
    def min_clearance(self, i: int) -> float:
        """Smallest distance (m) between two vehicle footprints at time index
        ``i`` (negative = overlap)."""
        idx = [n for n in np.nonzero(self.present[i])[0] if self.kinds[n] in VEHICLES]
        best = np.inf
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                p, q = idx[a], idx[b]
                if np.hypot(*(self.position[i, p, :2] - self.position[i, q, :2])) < 0.5 * (self.dims[p, 0] + self.dims[q, 0]) + 3:
                    best = min(best, _separation(self._corners(i, p), self._corners(i, q)))
        return float(best)

    def _corners(self, i, n):
        L, W = self.dims[n, 0] / 2, self.dims[n, 1] / 2
        a = math.radians(self.heading[i, n])
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        return np.array([[-L, -W], [L, -W], [L, W], [-L, W]]) @ R.T + self.position[i, n, :2]

    def to_sumo_fcd(self, path) -> str:
        """Write SUMO floating-car data (``fcd-export``)."""
        from xml.sax.saxutils import quoteattr
        out = ['<?xml version="1.0" encoding="UTF-8"?>', "<fcd-export>"]
        for i, t in enumerate(self.times):
            out.append(f'  <timestep time="{t:.3f}">')
            for n in np.nonzero(self.present[i])[0]:
                a = math.radians(self.heading[i, n])
                person = self.kinds[n] in ("pedestrian", "child")
                f = 0.0 if person else self.dims[n, 0] / 2
                x, y = self.position[i, n, 0] + f * math.cos(a), self.position[i, n, 1] + f * math.sin(a)
                out.append(f'    <{"person" if person else "vehicle"} id={quoteattr(self.names[n])} x="{x:.3f}" y="{y:.3f}" '
                           f'angle="{(90 - self.heading[i, n]) % 360:.3f}" type="{self.kinds[n]}" speed="{self.speed[i, n]:.3f}"/>')
            out.append("  </timestep>")
        out.append("</fcd-export>")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(out) + "\n")
        return str(path)


def _separation(A, B):
    """Separating-axis distance of two convex quadrilaterals (negative = overlap depth)."""
    best = -np.inf
    for P in (A, B):
        for k in range(len(P)):
            e = P[(k + 1) % len(P)] - P[k]
            n = np.array([e[1], -e[0]]) / np.hypot(*e)
            a, b = A @ n, B @ n
            best = max(best, b.min() - a.max(), a.min() - b.max())
    return best


def _kind_of(type_name: str, person: bool) -> str:
    s = (type_name or "").lower()
    if person:
        return "child" if "child" in s else "pedestrian"
    for key, kind in (("bus", "bus"), ("coach", "bus"), ("truck", "truck"), ("trailer", "truck"), ("deliver", "van"), ("van", "van")):
        if key in s:
            return kind
    return "car"


def read_sumo_fcd(src, kinds: dict | None = None, dims: dict | None = None, offset=(0.0, 0.0), geo: bool = False,
                  origin=None, every: int = 1) -> Trajectories:
    """Trajectories from SUMO floating-car data (``sumo --fcd-output``, XML or
    ``.gz``). SUMO gives the middle of the front bumper of a vehicle and a
    compass heading; both are converted. ``kinds`` maps SUMO vehicle types to
    ``car``, ``van``, ``bus``, ``truck`` (default by name), ``dims`` a kind or
    type to (length, width, height). ``offset`` (m) is added to the positions,
    e.g. minus netconvert's ``netOffset``. With ``geo=True`` (``--fcd-output.geo``)
    x and y are longitude and latitude and ``origin`` the scene's (lat, lon)."""
    import gzip
    import xml.etree.ElementTree as ET

    from ..scene import enu_from_latlon
    if geo and origin is None:
        raise ValueError("geo=True needs the scene's origin (lat, lon)")
    fh = gzip.open(src, "rb") if str(src).endswith(".gz") else open(src, "rb")
    times, rows, who = [], [], {}
    with fh:
        k = -1
        for _, el in ET.iterparse(fh, events=("end",)):
            if el.tag != "timestep":
                continue
            k += 1
            if k % every == 0:
                i = len(times)
                times.append(float(el.get("time")))
                for v in el:
                    if v.tag not in ("vehicle", "person"):
                        continue
                    t = v.get("type", "")
                    kind = (kinds or {}).get(t) or _kind_of(t, v.tag == "person")
                    n = who.setdefault((v.tag, v.get("id")), (len(who), kind, t))[0]
                    rows.append((i, n, float(v.get("x")), float(v.get("y")), float(v.get("z", 0) or 0),
                                 float(v.get("angle", 90)), float(v.get("speed", 0))))
            el.clear()
    size = {**DIMENSIONS, **(dims or {})}
    # SUMO numbers vehicles and persons apart: a person with the id of a vehicle gets another name
    names, meta = [i if tag == "vehicle" or ("vehicle", i) not in who else f"person {i}" for tag, i in who], list(who.values())
    D = np.array([size.get(t, size[k]) for _, k, t in meta], float).reshape(-1, 3)
    P = np.full((len(times), len(names), 3), np.nan)
    H, S = np.full(P.shape[:2], np.nan), np.full(P.shape[:2], np.nan)
    if rows:
        R = np.array(rows)
        i, n = R[:, 0].astype(int), R[:, 1].astype(int)
        x, y = (enu_from_latlon(R[:, 3], R[:, 2], origin) if geo else (R[:, 2] + offset[0], R[:, 3] + offset[1]))
        h = (90 - R[:, 5] + 180) % 360 - 180
        back = np.array([0.0 if k in ("pedestrian", "child") else 0.5 for _, k, _ in meta])[n] * D[n, 0]
        P[i, n] = np.c_[x - back * np.cos(np.radians(h)), y - back * np.sin(np.radians(h)), np.zeros(len(x))]
        H[i, n], S[i, n] = h, R[:, 6]
    return Trajectories(np.array(times), names, [k for _, k, _ in meta], D, P, H, S, dict(source="SUMO FCD"))


# --------------------------------------------------------------------------- #
# Lanes and junction movements
# --------------------------------------------------------------------------- #

class _Path:
    """A lane or a movement through a junction: points, arc length, speed limit."""

    __slots__ = ("pts", "s", "length", "speed", "node", "out", "approach", "conflicts", "target", "start", "turn", "diverge")

    def __init__(self, pts, speed):
        pts = np.asarray(pts, float)
        self.pts = pts[np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6]]
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.pts, axis=0), axis=1))]
        self.length = float(self.s[-1])
        self.speed = float(speed)
        self.node, self.approach, self.target, self.start, self.turn, self.diverge = -1, None, None, None, 0.0, {}
        self.out, self.conflicts = [], set()

    def at(self, s):
        if s <= 0:                                    # straight extension beyond the ends
            d = self.pts[1] - self.pts[0]
            return self.pts[0] + d / np.hypot(*d) * s
        k = min(int(np.searchsorted(self.s, s, side="right")) - 1, len(self.s) - 2)
        t = (s - self.s[k]) / (self.s[k + 1] - self.s[k])
        return self.pts[k] + t * (self.pts[k + 1] - self.pts[k])


def _points(path, s) -> np.ndarray:
    """The points ``(N, 2)`` at the arc lengths ``s`` of a path, straight on beyond its ends."""
    k = np.clip(np.searchsorted(path.s, s, side="right") - 1, 0, len(path.s) - 2)
    return path.pts[k] + ((s - path.s[k]) / (path.s[k + 1] - path.s[k]))[:, None] * (path.pts[k + 1] - path.pts[k])


def _offset(line, off):
    """Polyline moved ``off`` metres to its right (mitred, limited at sharp bends)."""
    d = np.diff(line, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.c_[d[:, 1], -d[:, 0]]
    m = np.vstack([n[:1], n[:-1] + n[1:], n[-1:]])
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    c = np.r_[1.0, np.maximum(np.sum(m[1:-1] * n[1:], axis=1), 0.5), 1.0]
    return line + off * m / c[:, None]


def _trim(line, a, b):
    """The part of a polyline between ``a`` metres from its start and ``b`` from its end."""
    p = _Path(line, 1.0)
    lo, hi = a, p.length - b
    if hi - lo < 0.5:
        mid = 0.5 * p.length
        lo, hi = max(mid - 0.25, 0.0), min(mid + 0.25, p.length)
    keep = (p.s > lo + 1e-6) & (p.s < hi - 1e-6)
    return np.vstack([p.at(lo), p.pts[keep], p.at(hi)])


def _curve(p0, t0, p1, t1, n=14):
    """Smooth turn from ``p0`` (direction ``t0``) to ``p1`` (direction ``t1``) and its smallest radius."""
    k = 0.55 * np.hypot(*(p1 - p0)) * (1.0 if t0 @ t1 < 0.95 else 0.6)
    u = np.linspace(0, 1, n)[:, None]
    c = [p0, p0 + k * t0 * 0.7, p1 - k * t1 * 0.7, p1]
    P = (1 - u) ** 3 * c[0] + 3 * u * (1 - u) ** 2 * c[1] + 3 * u ** 2 * (1 - u) * c[2] + u ** 3 * c[3]
    d = np.diff(P, axis=0)
    L = np.linalg.norm(d, axis=1)
    a = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs((np.diff(a) + np.pi) % (2 * np.pi) - np.pi)
    r = np.min(0.5 * (L[1:] + L[:-1]) / np.maximum(turn, 1e-6)) if len(turn) else np.inf
    return P, float(r)


def _build_lanes(net: StreetNetwork, idm: IDM):
    """Lanes of every street and the movements that join them."""
    side = 1.0 if net.drive_on == "right" else -1.0
    ends = net._ends()
    rad = [net._radius(e) for e in ends]
    deg = net.degree
    lanes = {}
    for i, s in enumerate(net.streets):
        for fwd, n, line, a, b in ((True, s.lanes_ab, s.line, s.a, s.b), (False, s.lanes_ba, s.line[::-1], s.b, s.a)):
            for j in range(n):
                off = side * (s.half_width - (j + 0.5) * s.lane_width)
                p = _Path(_trim(_offset(line, off), rad[a], rad[b]), s.speed)
                p.node, p.approach, p.start = b, (i, fwd), a
                lanes[(i, fwd, j)] = p
    moves = []
    for (i, fwd, j), p in lanes.items():
        node = p.node
        if deg[node] < 2:
            continue
        nin = net.streets[i].lanes_ab if fwd else net.streets[i].lanes_ba
        d = p.pts[-1] - p.pts[-2]
        h0 = math.atan2(d[1], d[0])
        opts = []
        for k, start, h in ends[node]:
            s = net.streets[k]
            if k == i and start != fwd:                              # back where it came from
                continue
            nout = s.lanes_ab if start else s.lanes_ba
            if nout:
                t = side * ((h - h0 + math.pi) % (2 * math.pi) - math.pi)          # > 0: across the oncoming side
                opts.append((k, start, nout, t))
        want = []
        for k, start, nout, t in opts:
            kerb, far = t < -0.7, t > 0.7
            if nin > 1 and ((kerb and j != 0) or (far and j != nin - 1)):
                continue
            want.append((k, start, nout, t))
        for k, start, nout, t in want or opts:
            jo = nout - 1 - min(nin - 1 - j, nout - 1) if t > 0.7 else min(j, nout - 1)
            q = lanes[(k, start, jo)]
            d1 = q.pts[1] - q.pts[0]
            P, r = _curve(p.pts[-1], d / np.hypot(*d), q.pts[0], d1 / np.hypot(*d1))
            m = _Path(P, min(max(p.speed, q.speed), max(math.sqrt(idm.lateral * r), 2.0)))
            m.node, m.approach, m.target, m.start, m.turn = node, p.approach, q, p, t
            p.out.append(m)
            moves.append(m)
    by_node = {}
    for m in moves:
        by_node.setdefault(m.node, []).append(m)
    for ms in by_node.values():
        dense = [np.array([m.at(s) for s in np.linspace(0, m.length, 25)]) for m in ms]
        for a in range(len(ms)):
            for b in range(a + 1, len(ms)):
                D = np.linalg.norm(dense[a][:, None] - dense[b][None], axis=-1)
                if ms[a].start is ms[b].start:
                    apart = np.nonzero(np.diag(D) > 2.8)[0]
                    s = ms[a].length if not len(apart) else apart[0] / 24 * max(ms[a].length, ms[b].length)
                    ms[a].diverge[ms[b]] = ms[b].diverge[ms[a]] = s
                elif D.min() < 3.0:
                    ms[a].conflicts.add(ms[b])
                    ms[b].conflicts.add(ms[a])
    return lanes, by_node


def _obstacles(scene, height: float = DIMENSIONS["truck"][2] + 0.5) -> list:
    """The outlines of the buildings that stand in the way: higher than a kerb, and
    not so far above the street that something of this ``height`` (m) fits under them."""
    terrain = getattr(scene, "terrain", None)
    out = []
    for b in scene.buildings:
        g = scene.ground_z if terrain is None else float(np.ravel(terrain.height(*np.mean(b.footprint, axis=0)))[0])
        if b.base < g + height and b.top > g + 0.2:
            out.append(np.asarray(b.footprint, float))
    return out


def _clearance(P, outlines, far: float) -> np.ndarray:
    """Distance ``(N,)`` of the points to the nearest outline: 0 inside, at most ``far``."""
    out = np.full(len(P), float(far))
    order = np.argsort(P[:, 0])
    x = P[order, 0]
    for q in outlines:
        lo, hi = q.min(0) - far, q.max(0) + far
        near = order[np.searchsorted(x, lo[0]):np.searchsorted(x, hi[0])]
        near = near[(P[near, 1] > lo[1]) & (P[near, 1] < hi[1])]
        if len(near):
            d = np.where(points_in_polygon(P[near], q), 0.0, _distance(P[near], np.vstack([q, q[:1]]))[0])
            out[near] = np.minimum(out[near], d)
    return out


class _Sweeps:
    """The ground that vehicles cover: ``at (M, 2)`` is the middle of a body and ``ahead``
    its direction, about every metre and a half on each lane and through each junction,
    for every kind of vehicle. ``group`` says for how many of them in a row they are
    on the same way: ``(lane or movement, kind)``."""

    def __init__(self, lanes, moves, kinds):
        self.lanes, self.moves, self.kinds = lanes, moves, kinds
        into: dict = {}
        for m in moves:
            into.setdefault(m.target, []).append(m)
        size = {k: DIMENSIONS[k][:2] for k in kinds}
        longest = max((L for L, _ in size.values()), default=0.0)

        def behind(p, need):
            """The ways, each at least ``need`` metres long, that end where lane ``p`` ends."""
            if p.length >= need or p not in into:
                return [p.pts]
            return [np.vstack([w, m.pts, p.pts]) for m in into[p] for w in behind(m.start, need - p.length - m.length)]

        at, ahead, self.group = [], [], []

        def sweep(owner, way, a, b, only=kinds):
            """The bodies whose front moves along ``way`` from ``a`` to ``b`` metres."""
            for k in only:
                L = size[k][0]
                first, last = a(L), b(L)
                if last < first:
                    continue
                s = np.linspace(first, last, int(math.ceil((last - first) / 1.5)) + 1)
                f, r = _points(way, s), _points(way, s - L)
                ahead.append((f - r) / np.maximum(np.linalg.norm(f - r, axis=1, keepdims=True), 1e-9))
                at.append(0.5 * (f + r))
                self.group.append((owner, k))

        for p in lanes:
            sweep(p, p, lambda L: L if p in into else 0.0, lambda L: p.length + (0.0 if p.out else L))
        for m in moves:
            for w in behind(m.start, longest):
                way = _Path(np.vstack([w, m.pts, m.target.pts]), 1.0)
                end = way.length - m.target.length
                sweep(m, way, lambda L: end - m.length, lambda L: end + min(L, m.target.length))
        self.at, self.ahead = np.concatenate(at), np.concatenate(ahead)
        self.count = np.array([len(x) for x in at])
        self.size = np.repeat([size[k] for _, k in self.group], self.count, axis=0)

    def near_walls(self, outlines, margin: float) -> set:
        """The ``(way, kind)`` on which a body comes closer than ``margin`` to one of the ``outlines``."""
        P, count, radius = [], [], []                     # points along the middle of a body, and its half width
        for at, d, (_, k) in zip(*(np.split(x, np.cumsum(self.count)[:-1]) for x in (self.at, self.ahead)), self.group):
            L, W = DIMENSIONS[k][:2]
            n = int(math.ceil(L / 1.5))
            u = ((np.arange(n) + 0.5) / n - 0.5) * L
            P.append((at[:, None] + u[:, None] * d[:, None]).reshape(-1, 2))
            count.append(len(P[-1]))
            radius.append(math.hypot(W / 2, L / n / 2) + margin)
        d = _clearance(np.concatenate(P), outlines, max(radius) + 0.1)
        d = np.minimum.reduceat(d, np.r_[0, np.cumsum(count)[:-1]])
        return {g for g, x, r in zip(self.group, d, radius) if x < r}

    def near_lines(self, lines, room) -> list:
        """For each of the ``lines`` (polylines) the ``(way, kind)`` on which a body comes
        closer to it than its ``room`` metres."""
        out = [set() for _ in lines]
        if not out:
            return out
        owner, of = np.repeat(np.arange(len(self.group)), self.count), np.repeat(np.arange(len(lines)), [len(x) - 1 for x in lines])
        P, Q, r = np.concatenate([x[:-1] for x in lines]), np.concatenate([x[1:] for x in lines]), np.asarray(room, float)[of]
        far = (r + 0.5 * math.hypot(*self.size.max(0)))[:, None]
        lo, hi = np.minimum(P, Q) - far, np.maximum(P, Q) + far
        order = np.argsort(self.at[:, 0])
        x = self.at[order, 0]
        first = np.searchsorted(x, lo[:, 0])
        n = np.searchsorted(x, hi[:, 0]) - first          # those from x to x of each straight line
        k = 0
        while k < len(n):
            m = k + max(1, int(np.searchsorted(np.cumsum(n[k:]), 200_000)))                       # not too many at once
            i = np.repeat(np.arange(k, m), n[k:m])
            j = order[np.arange(len(i)) + np.repeat(first[k:m] + n[k:m] - np.cumsum(n[k:m]), n[k:m])]
            near = (self.at[j, 1] > lo[i, 1]) & (self.at[j, 1] < hi[i, 1])
            i, j = i[near], j[near]
            hit = _apart(self.at[j], self.ahead[j], self.size[j], P[i], Q[i]) < r[i]
            for line, g in np.unique(np.c_[of[i[hit]], owner[j[hit]]], axis=0).tolist():
                out[line].add(self.group[g])
            k = m
        return out


def _apart(at, ahead, size, p, q) -> np.ndarray:
    """Distances ``(M,)`` between rectangles (middle, direction, length and width) and
    the straight lines from ``p`` to ``q``, one for all or one for each: 0 where they touch."""
    half = 0.5 * size
    side = np.c_[-ahead[:, 1], ahead[:, 0]]
    P, Q = (np.c_[np.sum((e - at) * ahead, 1), np.sum((e - at) * side, 1)] for e in (p, q))     # as each of them sees it
    d = Q - P
    best = np.minimum(*(np.linalg.norm(np.maximum(np.abs(e) - half, 0.0), axis=1) for e in (P, Q)))
    for corner in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        c = half * corner
        t = np.clip(np.sum((c - P) * d, 1) / np.maximum(np.sum(d * d, 1), 1e-12), 0, 1)
        best = np.minimum(best, np.linalg.norm(P + t[:, None] * d - c, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (-half - P) / d, (half - P) / d
    inside = np.maximum(np.fmin(a, b).max(1), 0) <= np.minimum(np.fmax(a, b).min(1), 1)
    return np.where(inside, 0.0, best)


def _room(sweeps, tight: set, ends) -> dict:
    """``{kind: the lanes and movements it can take}``: those that are not ``tight``
    (pairs of way and kind), and whose way goes on until one of the lanes ``ends``,
    where vehicles leave the network."""
    out = {}
    for k in sweeps.kinds:
        out[k] = {w for w in (*sweeps.lanes, *sweeps.moves) if (w, k) not in tight}
        while True:                                       # nor into a lane that does not go on
            stuck = {m for m in out[k] if m.target is not None and m.target not in out[k]}
            stuck |= {p for p in out[k] if p.target is None and p not in ends and not any(m in out[k] for m in p.out)}
            if not stuck:
                break
            out[k] -= stuck
    return out


class _Signals:
    """Fixed-time phases: opposing approaches together, then pedestrians."""

    def __init__(self, net, green, walk, rng, on=True):
        self.green, self.walk = green, walk
        self.phase = {}
        for node in np.nonzero(net.degree > 2)[0] if on else ():
            groups = []
            for k, start, h in net.ends(int(node)):
                s = net.streets[k]
                if not (s.lanes_ba if start else s.lanes_ab):
                    continue
                key = (k, not start)
                for g in groups:
                    if len(g) == 1 and abs(abs((h - g[0][1] + math.pi) % (2 * math.pi) - math.pi) - math.pi) < 0.6:
                        g.append((key, h))
                        break
                else:
                    groups.append([(key, h)])
            self.phase[int(node)] = ([{k for k, _ in g} for g in groups], float(rng.uniform(0, len(groups) * green + walk)))

    def state(self, node, t):
        """``(approaches with green, seconds of walk time left)``."""
        if node not in self.phase:
            return None, np.inf
        groups, t0 = self.phase[node]
        x = (t + t0) % (len(groups) * self.green + self.walk)
        k = int(x // self.green)
        return (groups[k], 0.0) if k < len(groups) else (set(), len(groups) * self.green + self.walk - x)


class _Vehicle:
    __slots__ = ("name", "kind", "L", "seg", "s", "v", "trail", "moves", "grants", "left", "v0", "since")

    def __init__(self, name, kind, seg, s, v, v0):
        self.name, self.kind, self.seg, self.s, self.v, self.v0 = name, kind, seg, s, v, v0
        self.L = DIMENSIONS[kind][0]
        self.trail, self.moves, self.grants = [], [], []             # behind it, ahead, and those it may drive
        self.left: list = []                                         # movements on which only its tail is still
        self.since = None                                            # when it began to wait for people

    def past(self, m) -> float:
        """How far its front is beyond the end of the movement ``m``, which it drove last."""
        d = self.s
        for seg in reversed(self.trail):
            if seg is m:
                return d
            d += seg.length
        return -np.inf


# --------------------------------------------------------------------------- #
# Walkways
# --------------------------------------------------------------------------- #

class _Walkways:
    """Sidewalks, corners and crosswalks as a graph of polylines, or of straight
    lines no longer than ``piece`` metres. ``edges``: from which to which of the
    points ``pts``, the line, how far people keep from its middle at most, and
    for a crosswalk the junction. With ``lateral=False`` everybody walks in the middle."""

    person = 0.4                                          # half the room that somebody takes (m), with a little air
    median = 12.0                                         # what is narrower between two carriageways is no sidewalk (m)

    def __init__(self, net, scene=None, piece: float | None = None, lateral: bool = True):
        self.pts, self.edges, self.corners, self.lateral = [], [], {}, lateral
        corner = {}
        deg = net.degree
        ends = {n: net.ends(n) for n in range(len(net.nodes))}
        sides = []
        for i, s in enumerate(net.streets):
            ra, rb = (max(net.junction_radius(n) - 2.0, 0.0) if deg[n] > 1 else 0.0 for n in (s.a, s.b))
            for sd in (1, -1):
                line = _trim(_offset(s.line, sd * (s.half_width + s.sidewalk / 2)), ra, rb)
                a, b = self._node(line[0]), self._node(line[-1])
                # sides named as seen when looking out of the junction: right = +1
                corner[(i, True, sd)], corner[(i, False, -sd)] = a, b
                self._edge(a, b, line, max(s.sidewalk / 2 - 0.35, 0.1), None, piece)
                sides += [sd] * (len(self.edges) - len(sides))
        walls = _obstacles(scene, 2.0) if scene is not None else []
        self.keep(~self._between_roads(net, sides, walls))
        for n, e in ends.items():
            if len(e) < 2:
                continue
            for k in range(len(e)):
                i, j = e[k], e[(k + 1) % len(e)]                      # j is next counter-clockwise: left of i, right of j
                a, b = corner[(i[0], i[1], -1)], corner[(j[0], j[1], 1)]
                self._edge(a, b, np.array([self.pts[a], self.pts[b]]), 0.5, None)
                if deg[n] > 2:
                    a, b = corner[(i[0], i[1], 1)], corner[(i[0], i[1], -1)]
                    self._edge(a, b, np.array([self.pts[a], self.pts[b]]), 1.0, n)
            self.corners[n] = np.array([self.pts[corner[(i[0], i[1], side)]] for i in e for side in (1, -1)])
        self._join()
        if walls and self.edges:
            self._walls(walls)

    def _node(self, p):
        self.pts.append(np.asarray(p, float))
        return len(self.pts) - 1

    def _edge(self, a, b, line, half, node, piece=None):
        if np.linalg.norm(line[-1] - line[0]) < 1e-3:
            line = np.array([line[0], line[0] + [0.01, 0]])
        if piece is not None:
            cut = [np.linspace(p, q, int(math.ceil(np.hypot(*(q - p)) / piece)) + 1)[1:] for p, q in zip(line[:-1], line[1:])]
            line = np.vstack([line[:1], *cut])
            k = [a, *(self._node(p) for p in line[1:-1]), b]
            for i in range(len(line) - 1):
                self._edge(k[i], k[i + 1], line[i:i + 2], half, node)
            return
        self.edges.append((a, b, _Path(line, 1.0), half, node))

    def _between_roads(self, net, sides, walls) -> np.ndarray:
        """Which edges, all of them sidewalks on the right (1) or left (-1) of their
        street, lie on the narrow strip between two carriageways."""
        at = [np.linspace(0, e[2].length, int(e[2].length / 10) + 3)[1:-1] for e in self.edges]
        x = np.concatenate([_points(e[2], s) for e, s in zip(self.edges, at)])
        d = np.concatenate([_points(e[2], s + 0.1) - _points(e[2], s - 0.1) for e, s in zip(self.edges, at)])
        n = np.c_[d[:, 1], -d[:, 0]] * np.repeat(sides, [len(s) for s in at])[:, None]
        far = np.arange(1.0, self.median)
        X = (x[:, None] + far[:, None] * (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9))[:, None]).reshape(-1, 2)

        def first(shapes):
            """How far it is to the first of them, seen from the street."""
            hit = np.zeros(len(X), bool)
            for q, on in shapes:
                near = np.flatnonzero(np.all((X > q.min(0) - 20.0) & (X < q.max(0) + 20.0), axis=1))
                hit[near] |= on(X[near])
            hit = hit.reshape(len(x), -1)
            return np.where(hit.any(1), hit.argmax(1), len(far))
        road = first((s.line, lambda P, s=s: _distance(P, s.line)[0] < s.half_width) for s in net.streets)
        wall = first((q, lambda P, q=q: points_in_polygon(P, q)) for q in walls)
        return np.add.reduceat((road < wall).astype(float), np.r_[0, np.cumsum([len(s) for s in at])[:-1]]) > [0.5 * len(s) for s in at]

    def _walls(self, outlines):
        """Leave out what runs through a building or right along its wall, and let
        people keep away from the walls elsewhere."""
        P = [_points(p, np.linspace(0, p.length, int(p.length) + 2)) for _, _, p, *_ in self.edges]
        free = _clearance(np.concatenate(P), outlines, max(e[3] for e in self.edges) + 0.3) - 0.3
        free = np.minimum.reduceat(free, np.r_[0, np.cumsum([len(q) for q in P])[:-1]])
        self.edges = [(a, b, p, min(half, float(f)), node) for (a, b, p, half, node), f in zip(self.edges, free)]
        self.keep(free > 0)

    def room(self, edge) -> float:
        """How far from the middle of an edge people reach near its ends, where vehicles turn."""
        return self.person + (min(edge[3], 0.5) if self.lateral else 0.0)

    def _join(self):
        self.adj = {}
        for k, (a, b, *_) in enumerate(self.edges):
            self.adj.setdefault(a, []).append(k)
            self.adj.setdefault(b, []).append(k)

    def keep(self, good):
        """Only the edges that are ``good``."""
        self.edges = [e for e, g in zip(self.edges, good) if g]
        self._join()

    def cut(self, which, piece: float):
        """The edges with the numbers ``which`` in pieces."""
        edges, self.edges = self.edges, []
        for k, (a, b, p, half, node) in enumerate(edges):
            if k in which:
                self._edge(a, b, p.pts, half, node, piece)
            else:
                self.edges.append(edges[k])
        self._join()


class _Walker:
    __slots__ = ("name", "kind", "pos", "vel", "head", "v0", "edge", "fwd", "lat", "waiting")


class _Zone:
    """Ground that people and vehicles share, as a crosswalk: ``moves`` lead over it.
    ``on``: who walks there now. ``asked``: until when somebody at the kerb keeps
    further vehicles from it. ``closed``: until when nobody steps on it, because
    a vehicle has waited long enough."""

    __slots__ = ("moves", "on", "asked", "closed")

    def __init__(self, moves):
        self.moves, self.on, self.asked, self.closed = moves, set(), -np.inf, -np.inf


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #

class RoadUser(NamedTuple):
    """A road user at one moment: the middle of its footprint ``x``, ``y`` (m),
    its ``heading`` in degrees (0 = +x, counter-clockwise) and ``speed`` (m/s)."""

    name: str
    kind: str
    x: float
    y: float
    heading: float
    speed: float


class Traffic:
    """Traffic step by step, for programs that need it as it happens
    (:func:`simulate_traffic` records it, and explains the arguments).

    >>> traffic = mm.Traffic(net, vehicles=12, scene=scene, seed=1)
    >>> traffic.advance(30.0)                             # half a minute after the start
    >>> for u in traffic.users:                           # RoadUser(name, kind, x, y, heading, speed)
    ...     print(u.name, u.x, u.y)

    ``time`` counts the seconds from the start, when everybody stands still.
    ``closed``: the numbers of nodes at which a street ends, but vehicles
    neither come nor go. They do not drive into such a street then."""

    def __init__(self, net: StreetNetwork, vehicles: int = 20, pedestrians: int = 0, seed: int = 0, mix: dict | None = None,
                 idm: IDM | None = None, walking: SocialForce | None = None, green: float = 15.0, walk: float = 8.0,
                 children: float = 0.1, scene=None, step: float = 0.1, signals: bool = True, margin: float = 0.3,
                 closed=(), walkways: _Walkways | None = None):
        if not net.streets:
            raise ValueError("the street network is empty")
        if step <= 0:
            raise ValueError("step must be positive")
        rng = self.rng = np.random.default_rng(seed)
        self.net, self.idm, self.walking = net, idm or IDM(), walking or SocialForce()
        self.vehicles, self.step, self.time = vehicles, step, 0.0
        mix = dict(mix or DEFAULT_MIX)
        if set(mix) - set(VEHICLES) or sum(mix.values()) <= 0:
            raise ValueError(f"mix takes shares of {VEHICLES}")
        self._kinds, share = list(mix), np.array(list(mix.values()), float)
        self._share = share / share.sum()
        lanes, moves = _build_lanes(net, self.idm)
        self._lanes, self._moves = list(lanes.values()), [m for ms in moves.values() for m in ms]
        self._signals = _Signals(net, green, walk, rng, signals)
        self._count, self._margin = 0, margin
        self._fleet: list[_Vehicle] = []
        self._on: dict = {}                               # path -> vehicles, front first
        self._crossing: dict = {}                         # junction -> people on its crosswalks
        self._free = None                                 # kind -> the lanes and turns it has room for
        self._closed, self._off = frozenset(closed), set()              # nodes, and what long vehicles leave to people
        self._zones: list[_Zone] = []
        self._over: dict = {}                             # movement -> the zones it leads over
        self._ways = walkways or (_Walkways(net, scene) if pedestrians else None)
        self._sweeps = None
        if vehicles and (scene is not None or self._closed or self._ways is not None):
            self._sweeps = _Sweeps(self._lanes, self._moves, [k for k, x in zip(self._kinds, self._share) if x > 0])
        if self._sweeps is not None and self._ways is not None:
            self._share_ground(self._ways)
        lanes = self._look(scene)
        # first placement: random free places on the lanes
        slots = [(p, s) for p in lanes for s in np.arange(18.0, p.length - 2.0, 24.0)]
        for k in rng.permutation(len(slots))[:vehicles]:
            self._fleet.append(self._new(slots[k][0], slots[k][1], 0.0))
        for o in self._fleet:
            self._on.setdefault(o.seg, []).append(o)
        self._people: list[_Walker] = []
        if pedestrians and self._ways.edges:
            ways = self._ways
            L = np.array([e[2].length if e[4] is None else 0.0 for e in ways.edges])
            for k in range(pedestrians):
                q = _Walker()
                q.kind = "child" if rng.random() < children else "pedestrian"
                q.name = f"{q.kind} {k}"
                q.edge, q.fwd = int(rng.choice(len(L), p=L / L.sum())), bool(rng.random() < 0.5)
                e = ways.edges[q.edge]
                q.lat = float(rng.uniform(-1, 1))
                q.pos = e[2].at(rng.uniform(0, e[2].length)) + rng.uniform(-0.2, 0.2, 2)
                q.v0 = float(np.clip(rng.normal(self.walking.speed, self.walking.speed_std), 0.5, 2.2))
                q.vel, q.head, q.waiting = np.zeros(2), np.array([1.0, 0.0]), False
                self._people.append(q)

    def _look(self, scene) -> list:
        """See which way is free between the buildings of ``scene``; returns the lanes in use."""
        lanes, deg = self._lanes, self.net.degree
        if self._sweeps is not None:
            tight = self._off if scene is None else self._off | self._sweeps.near_walls(_obstacles(scene), self._margin)
            self._free = _room(self._sweeps, tight, {p for p in lanes if deg[p.node] == 1 and p.node not in self._closed})
            lanes = [p for p in lanes if any(p in f for f in self._free.values()) and p.start not in self._closed]
        self._entries = [p for p in lanes if deg[p.start] == 1]
        if not lanes:
            raise ValueError("no vehicle gets past the buildings on these streets")
        return lanes

    def _share_ground(self, ways):
        """See where vehicles cross the ``ways`` of people. Buses and trucks do not
        cut a corner on which people walk. Where any other vehicle does, and on
        every crosswalk, people and vehicles wait for each other: that is a zone
        (``ways.zone`` has its number for every edge, or None)."""
        small = {k for k in self._sweeps.kinds if DIMENSIONS[k][0] < 10} or set(self._sweeps.kinds)

        def look():
            return self._sweeps.near_lines([e[2].pts for e in ways.edges], [ways.room(e) for e in ways.edges])
        touch = look()
        long = {i for i, (e, t) in enumerate(zip(ways.edges, touch)) if e[4] is None and e[2].length > 5 and any(k in small for _, k in t)}
        if long:                                          # so that little of a sidewalk is lost
            ways.cut(long, 5.0)
            touch = look()
        good = [not any(w.target is None and k in small for w, k in t) for t in touch]              # not beside a lane without room
        ways.keep(good)
        touch = [t for t, g in zip(touch, good) if g]
        self._off = {(w, k) for e, t in zip(ways.edges, touch) for w, k in t if k not in small and (e[4] is None or w.target is None)}
        over = [{w for w, k in t if (w, k) not in self._off} for t in touch]
        # where two such edges meet at a place at which nobody can wait, they are one zone
        at = sorted({n for e, o in zip(ways.edges, over) if o for n in e[:2]})
        busy = [n for n, t in zip(at, self._sweeps.near_lines([np.array([ways.pts[n]] * 2) for n in at], [ways.person] * len(at))) if t - self._off]
        zone = list(range(len(ways.edges)))
        for n in busy:
            first, *others = {zone[k] for k in ways.adj[n]}
            zone = [first if z in others else z for z in zone]
        moves: dict = {}
        for z, o in zip(zone, over):
            moves.setdefault(z, set()).update(o)
        number = {z: k for k, z in enumerate(z for z, o in moves.items() if o)}
        ways.zone, ways.busy = [number.get(z) for z in zone], set(busy)
        ways.edges = [(a, b, p, half, next(iter(o)).node if node is None and o else node) for (a, b, p, half, node), o in zip(ways.edges, over)]
        self._zones = [_Zone(moves[z]) for z in number]
        for z in self._zones:
            for m in z.moves:
                self._over.setdefault(m, []).append(z)

    def rebuild(self, scene):
        """The buildings of ``scene`` have changed: vehicles look for another
        way, and those in the middle of a way that is closed now are gone."""
        try:
            self._look(scene)
        except ValueError:                                # every way is closed
            pass
        for o in list(self._fleet):
            free, under, d = self._free[o.kind], [o.seg], o.s
            for seg in reversed(o.trail):                 # its tail can still be on the way before
                if d >= o.L:
                    break
                under.append(seg)
                d += seg.length
            if any(p not in free for p in (*under, *o.grants)):
                self._fleet.remove(o)
                self._on[o.seg].remove(o)
            else:
                n = next((i for i, m in enumerate(o.moves) if m not in free), len(o.moves))
                o.moves = o.moves[:n]

    @property
    def users(self) -> list:
        """Everybody in the area now, as :class:`RoadUser`."""
        out = []
        for o in self._fleet:
            f, b = o.seg.at(o.s), _behind(o, o.L)
            d, (x, y) = f - b, 0.5 * (f + b)
            out.append(RoadUser(o.name, o.kind, float(x), float(y), math.degrees(math.atan2(d[1], d[0])), float(o.v)))
        for q in self._people:
            out.append(RoadUser(q.name, q.kind, float(q.pos[0]), float(q.pos[1]),
                                math.degrees(math.atan2(q.head[1], q.head[0])), float(np.hypot(*q.vel))))
        return out

    def advance(self, until: float):
        """Let the time go on to ``until`` (s)."""
        while until - self.time > 1e-9:
            left = until - self.time
            self._go(left if left < self.step - 1e-9 else self.step)             # whole steps are all the same
        self.time = max(self.time, until)

    def _new(self, seg, s, v):
        """A new vehicle on ``seg``, of a kind that has room there."""
        k = self._kinds[int(self.rng.choice(len(self._kinds), p=self._share))]
        if self._free is not None and seg not in self._free.get(k, ()):
            k = max((x for x, f in self._free.items() if seg in f), key=lambda x: DIMENSIONS[x][0])
        o = _Vehicle(f"{k} {self._count}", k, seg, s, v, float(self.rng.uniform(0.9, 1.1)))
        self._count += 1
        return o

    def _stops(self, o, lane) -> bool:
        """Whether a vehicle can wait at the end of ``lane`` with its tail out of the junction before."""
        return not lane.out or lane.length >= o.L + self.idm.gap + 2.0

    def _plan(self, o):
        """Keep the next two movements of a vehicle chosen, and those up to the
        next lane on which it can stop."""
        seg = o.seg.target if o.seg.target is not None else o.seg
        for m in o.moves:
            seg = m.target
        while seg.out and (len(o.moves) < 2 or len(o.moves) < 8 and not self._stops(o, seg)):
            out = seg.out if self._free is None else [m for m in seg.out if m in self._free[o.kind]]
            # long vehicles turn only where the street leaves them no other way
            w = np.array([3.0 if abs(m.turn) < 0.3 else 1e-6 if o.L > 10 else 1.0 for m in out])
            m = out[int(self.rng.choice(len(out), p=w / w.sum()))]
            o.moves.append(m)
            seg = m.target

    def _people_let(self, o, moves) -> bool:
        """Whether nobody is on the way of a vehicle that has the right to drive ``moves``.
        It also lets those at the kerb go first, but not for longer than ten seconds."""
        zones = [z for m in moves for z in self._over.get(m, ())]
        wait = 0.0 if o.since is None else self.time - o.since
        if any(z.on or z.asked > self.time and wait < 10.0 for z in zones):
            o.since = self.time - wait
            if wait >= 10.0:
                for z in zones:
                    z.closed = self.time + 1.0
            return False
        o.since = None
        return True

    def step_on(self, zone: int, who: str) -> bool:
        """Whether ``who`` can step on the ``zone`` now. Vehicles then wait until
        :meth:`step_off`. For people that another program moves (``walkways``)."""
        z = self._zones[zone]
        if who in z.on:
            return True
        if z.closed > self.time:
            return False
        if any(m in z.moves for o in self._fleet for m in (*o.left, *o.grants)):
            z.asked = self.time + 0.75                    # until they ask again
            return False
        z.on.add(who)
        return True

    def step_off(self, zone: int, who: str):
        self._zones[zone].on.discard(who)

    def clear_of_vehicles(self, lines, room: float) -> np.ndarray:
        """Which of the ``lines (K, 2, 2)`` no vehicle ever comes closer to than ``room`` metres."""
        return np.array([not t - self._off for t in self._sweeps.near_lines(lines, [room] * len(lines))], bool)

    def _go(self, h):
        """Everybody moves on by ``h`` seconds."""
        idm, fleet, on, signals, t = self.idm, self._fleet, self._on, self._signals, self.time
        # the movements that may be driven at each junction, and the room still free on each lane
        held: dict = {}
        promised: dict = {}

        def grant(o, m, new=True):
            held.setdefault(m.node, []).append(m)
            if new or o.seg is m or m in o.moves:
                promised[m.target] = promised.get(m.target, 0.0) + o.L + idm.gap

        def empty(lane):
            return not on.get(lane) and not promised.get(lane)

        def clear(m):
            return not self._crossing.get(m.node) and not any(g in m.conflicts for g in held.get(m.node, ()))
        for o in fleet:
            for m in o.left:
                held.setdefault(m.node, []).append(m)
            for m in o.grants:
                grant(o, m, False)
        acc = np.zeros(len(fleet))
        for k, o in enumerate(fleet):
            self._plan(o)
            # permission to enter the next junction, and also those behind it where it could not stop between them
            if not o.grants and not o.left and o.moves and o.seg.target is None:
                d = o.seg.length - o.s
                if d < o.v ** 2 / (2 * idm.decel) + 1.5 * o.v + 5.0 and _first(on, o):
                    n = next((i for i, m in enumerate(o.moves, 1) if self._stops(o, m.target)), len(o.moves))
                    g, _ = signals.state(o.moves[0].node, t)
                    ok = g is None or o.moves[0].approach in g
                    ok = ok and all(clear(m) for m in o.moves[:n]) and all(empty(m.target) for m in o.moves[:n - 1])
                    if ok:
                        lane = o.moves[n - 1].target
                        last = min((p.s - p.L for p in on.get(lane, ())), default=np.inf)
                        free = min(last, lane.length) - promised.get(lane, 0.0)
                        ok = free >= o.L + idm.gap or (empty(lane) and lane.length < o.L + idm.gap)
                    if ok and self._over:
                        ok = self._people_let(o, o.moves[:n])
                    if ok:
                        o.grants = o.moves[:n]
                        for m in o.grants:
                            grant(o, m)
            v0 = o.v0 * o.seg.speed
            gap, vl = _leader(o, on, idm)
            # slow down ahead of a turn
            if o.moves and o.seg.target is None:
                d = max(o.seg.length - o.s, 0.0)
                v0 = min(v0, math.sqrt((o.v0 * o.moves[0].speed) ** 2 + 2 * 0.7 * idm.decel * d))
            a = float(idm.acceleration(o.v, max(v0, 0.5), max(gap, 0.01), vl))
            acc[k] = max(a, -8.0)
        gone = []
        for k, o in enumerate(fleet):
            v1 = max(0.0, o.v + acc[k] * h)
            o.s += 0.5 * (o.v + v1) * h
            o.v = v1
            while o.s > o.seg.length:
                if o.seg.target is not None:
                    nxt = o.seg.target
                    o.grants.remove(o.seg)
                    o.left.append(o.seg)
                elif o.moves and o.moves[0] in o.grants:
                    nxt = o.moves.pop(0)
                elif not o.seg.out:
                    if o.s - o.L > o.seg.length:
                        gone.append(o)
                    break
                else:                                                 # must not pass a stop line without permission
                    o.s, o.v = o.seg.length, 0.0
                    break
                on[o.seg].remove(o)
                o.trail = (o.trail + [o.seg])[-12:]
                o.s -= o.seg.length
                o.seg = nxt
                on.setdefault(nxt, []).append(o)
            o.left = [m for m in o.left if o.past(m) < o.L]
        for o in gone:
            on[o.seg].remove(o)
            fleet.remove(o)
        if len(fleet) < self.vehicles and self._entries:
            for e in self.rng.permutation(len(self._entries)):
                p = self._entries[e]
                rear = min((x.s - x.L for x in on.get(p, ())), default=np.inf)
                if rear > 4.0:
                    v = min(p.speed, max(0.0, (min(rear, 60.0) - idm.gap) / idm.headway / 2))
                    o = self._new(p, 0.0, v)
                    fleet.append(o)
                    on.setdefault(p, []).append(o)
                    break
        if self._people:
            _walk(self._people, self._ways, self.walking, signals, held, self._crossing, t, h, self.rng)
        self.time += h


def simulate_traffic(net: StreetNetwork, vehicles: int = 20, pedestrians: int = 0, duration: float = 20.0, dt: float = 0.1,
                     warmup: float = 30.0, seed: int = 0, mix: dict | None = None, idm: IDM | None = None,
                     walking: SocialForce | None = None, green: float = 15.0, walk: float = 8.0,
                     children: float = 0.1, scene=None, step: float = 0.1, signals: bool = True,
                     margin: float = 0.3) -> Trajectories:
    """Drive ``vehicles`` and walk ``pedestrians`` on a street network.

    The number of vehicles is kept: one that leaves at an open street end is
    replaced by a new one at another entry as soon as there is room. ``duration``
    seconds are recorded every ``dt`` seconds after ``warmup`` seconds.
    ``mix``: shares of ``car``, ``van``, ``bus`` and ``truck``. ``green`` and
    ``walk``: seconds of each vehicle phase and of the pedestrian phase at
    signals; with ``signals=False`` there are none, and who comes first goes
    first. ``children``: share of pedestrians of child size. ``scene``: keep
    clear of its buildings. A vehicle then takes only lanes and turns on which
    all of it stays ``margin`` metres away from their walls, and sidewalks that
    run through a building are left out. ``step``: internal time step.
    The same seed gives the same traffic."""
    if not net.streets:
        raise ValueError("the street network is empty")
    if step <= 0 or dt <= 0 or duration < 0:
        raise ValueError("step and dt must be positive and duration not negative")
    traffic = Traffic(net, vehicles, pedestrians, seed, mix, idm, walking, green, walk, children, scene, step, signals, margin)
    T = int(round(duration / dt)) + 1
    log = {}                                                          # name -> [kind, {i: (x, y, heading, v)}]
    for i in range(T):
        traffic.advance(warmup + i * dt)
        for u in traffic.users:
            log.setdefault(u.name, [u.kind, {}])[1][i] = u[2:]
    names = list(log)
    N = len(names)
    P, H, S = np.full((T, N, 3), np.nan), np.full((T, N), np.nan), np.full((T, N), np.nan)
    for n, name in enumerate(names):
        for i, (x, y, hd, v) in log[name][1].items():
            P[i, n] = (x, y, 0.0)
            H[i, n], S[i, n] = hd, v
    K = [log[n][0] for n in names]
    return Trajectories(np.arange(T) * dt, names, K, np.array([DIMENSIONS[k] for k in K]).reshape(-1, 3), P, H, S,
                        dict(source="propagon.multimodal.simulate_traffic", seed=seed))


def _behind(o, L):
    """Point ``L`` metres behind the front bumper along the path driven."""
    s, seg, k = o.s - L, o.seg, len(o.trail)
    while s < 0 and k > 0:
        k -= 1
        seg = o.trail[k]
        s += seg.length
    return seg.at(s)


def _first(on, o):
    """No other vehicle between this one and the end of its lane."""
    return not any(p is not o and p.s > o.s for p in on[o.seg])


def _leader(o, on, idm, look=120.0):
    """Gap to and speed of what is ahead: a vehicle, or a stop line not cleared."""
    seg, base, k = o.seg, -o.s, 0
    while True:
        best = None
        for p in on.get(seg, ()):
            if p is not o and (seg is not o.seg or p.s > o.s) and (best is None or p.s < best.s):
                best = p
        gap, v = (base + best.s - best.L, best.v) if best is not None else (np.inf, 0.0)
        # vehicles turning off from the same lane are still in the way until they have moved aside
        for m, far in seg.diverge.items():
            for p in on.get(m, ()):
                if p.s - p.L < far and base + p.s > 0 and base + p.s - p.L < gap and p is not o:
                    gap, v = base + p.s - p.L, p.v
        # the tail of a vehicle that has already left this path (its front is on the next one)
        if best is None and seg.target is None:
            for m in seg.out:
                for p in on.get(m, ()):
                    if p.s - p.L < 0 and p is not o:
                        g = base + seg.length + p.s - p.L
                        if g < gap:
                            gap, v = g, p.v
        if gap < np.inf:
            return gap, v
        base += seg.length
        if base > look:
            return np.inf, 0.0
        if seg.target is not None:
            seg = seg.target
        elif k < len(o.moves):
            if o.moves[k] not in o.grants:
                return base, 0.0                                      # stop line
            seg = o.moves[k]
            k += 1
        else:
            return np.inf, 0.0                                        # open end


def _walk(people, ways, model, signals, held, crossing, t, h, rng):
    pos = np.array([q.pos for q in people])
    vel = np.array([q.vel for q in people])
    head = np.array([q.head for q in people])
    want = np.zeros_like(pos)
    for k, q in enumerate(people):
        a, b, p, half, node = ways.edges[q.edge]
        s = _distance(q.pos[None], p.pts)[1][0]
        left = p.length - s if q.fwd else s
        if left < 0.6:                                                # next edge
            at = b if q.fwd else a
            opts = [e for e in ways.adj[at] if e != q.edge]
            q.waiting = False
            if not opts:
                q.fwd = not q.fwd
            else:
                e = opts[int(rng.integers(len(opts)))]
                nd = ways.edges[e][4]
                if nd is not None and q.name not in crossing.get(nd, ()):
                    _, walk_left = signals.state(nd, t)
                    need = ways.edges[e][2].length / q.v0
                    if walk_left < min(need, signals.walk - 1.0) or held.get(nd):
                        q.waiting = True                              # red: stand at the kerb
                if not q.waiting:
                    if node is not None and q.name in crossing.get(node, ()):
                        crossing[node].discard(q.name)
                    if nd is not None:
                        crossing.setdefault(nd, set()).add(q.name)
                    q.edge, q.fwd = e, ways.edges[e][0] == at
            if q.waiting:
                continue
            a, b, p, half, node = ways.edges[q.edge]
            s = _distance(q.pos[None], p.pts)[1][0]
        q.waiting = False
        ahead = min(s + 2.0, p.length) if q.fwd else max(s - 2.0, 0.0)
        g = p.at(ahead)
        c = p.at(min(ahead + 0.1, p.length)) - p.at(max(ahead - 0.1, 0.0))
        c = c / max(np.hypot(*c), 1e-9)
        fade = min(1.0, (p.length - ahead) / 3.0, ahead / 3.0)
        g = g + q.lat * half * max(fade, 0.0) * np.array([c[1], -c[0]])
        d = g - q.pos
        want[k] = d / max(np.hypot(*d), 1e-6)
    v0 = np.array([q.v0 for q in people])
    f = (v0[:, None] * want - vel) / model.relaxation + model.repulsion(pos, vel, np.where(np.any(want, 1)[:, None], want, head))
    vel = vel + f * h
    sp = np.linalg.norm(vel, axis=1)
    vel *= np.minimum(1.0, model.max_factor * v0 / np.maximum(sp, 1e-9))[:, None]
    for k, q in enumerate(people):
        new = q.pos + vel[k] * h
        _, _, p, half, _ = ways.edges[q.edge]
        d, s = _distance(new[None], p.pts)
        lim = half + 0.6 if q.waiting else half
        if d[0] > lim:                                                # stay on the sidewalk or crosswalk
            c = p.at(s[0])
            back = c + (new - c) * lim / d[0]
            jump = np.hypot(*(back - new))
            new = back if jump < 0.3 else new + (back - new) * 0.3 / jump
        q.vel = (new - q.pos) / h
        sp = np.hypot(*q.vel)
        top = model.max_factor * q.v0
        if sp > top:
            q.vel *= top / sp
            new = q.pos + q.vel * h
        q.pos = new
        if np.hypot(*q.vel) > 0.2:
            u = 0.6 * q.head + 0.4 * q.vel / np.hypot(*q.vel)
            q.head = u / max(np.hypot(*u), 1e-9)
