"""Transmitters, receivers, tracks and network layouts."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .antenna import AntennaArray


@dataclass
class Track:
    """Positions (and optional orientations) of a terminal over time.

    ``positions`` has shape ``(T, 3)`` in metres, ``times`` shape ``(T,)`` in
    seconds and ``orientations`` shape ``(T, 3)`` with bearing, downtilt and
    slant in degrees.
    """

    positions: np.ndarray
    times: np.ndarray | None = None
    orientations: np.ndarray | None = None
    segments: list | None = None
    closed: bool = False
    name: str = "track"
    par: dict = field(default_factory=dict)

    def __post_init__(self):
        self.positions = np.atleast_2d(np.asarray(self.positions, dtype=float))
        if self.positions.shape[1] != 3:
            raise ValueError("positions must have shape (T, 3)")
        T = len(self.positions)
        if self.times is None:
            self.times = np.zeros(T) if T == 1 else np.arange(T, dtype=float)
        self.times = np.asarray(self.times, dtype=float)
        if self.orientations is None:
            self.orientations = np.zeros((T, 3))
        self.orientations = np.broadcast_to(
            np.asarray(self.orientations, dtype=float), (T, 3)).copy()
        if self.segments is not None:
            self.segments = sorted((dict(s) for s in self.segments), key=lambda d: d["index"])
            if not self.segments or self.segments[0]["index"] != 0:
                self.segments.insert(0, dict(index=0, scenario=None, state=None))

    @property
    def n_snapshots(self) -> int:
        return len(self.positions)

    @property
    def distances(self) -> np.ndarray:
        """Distance of each snapshot from the start of the track [m]."""
        steps = np.linalg.norm(np.diff(self.positions, axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(steps)])

    @property
    def length(self) -> float:
        """Track length [m]."""
        return float(self.distances[-1])

    # ------------------------------------------------------------ segments
    def add_segment(self, at, scenario=None, state: str | None = None) -> "Track":
        """Start a new segment at snapshot index ``at`` (int) or at the snapshot
        closest to position ``at`` (x, y, z). ``scenario`` switches the scenario
        (name or object) from there on; ``state`` forces ``"LOS"``/``"NLOS"``.
        Returns ``self``."""
        if np.ndim(at) == 0:
            i = int(at)
        else:
            i = int(np.argmin(np.linalg.norm(self.positions - np.asarray(at, float), axis=1)))
        if not 0 <= i < self.n_snapshots:
            raise ValueError("segment start outside the track")
        segs = [d for d in (self.segments or [dict(index=0, scenario=None, state=None)])
                if d["index"] != i]
        segs.append(dict(index=i, scenario=scenario, state=state))
        self.segments = sorted(segs, key=lambda d: d["index"])
        return self

    @property
    def segment_index(self) -> np.ndarray:
        return np.array([d["index"] for d in (self.segments or [dict(index=0)])], int)

    def split_segments(self, min_length: float = 10.0, max_length: float = 40.0,
                       mean_length: float = 20.0, std_length: float = 10.0, rng=None) -> "Track":
        """Split every segment into sub-segments with normally distributed
        lengths (clipped to [min_length, max_length]) that keep the segment's
        scenario and state. Returns ``self``."""
        rng = np.random.default_rng(rng)
        s = self.distances
        old = self.segments or [dict(index=0, scenario=None, state=None)]
        bounds = [d["index"] for d in old] + [self.n_snapshots - 1]
        new = []
        for d, i1 in zip(old, bounds[1:]):
            new.append(dict(d))
            pos = s[d["index"]]
            while True:
                step = float(np.clip(rng.normal(mean_length, std_length), min_length, max_length))
                pos += step
                if pos > s[i1] - min_length:
                    break
                j = int(np.searchsorted(s, pos))
                if j > new[-1]["index"]:
                    new.append(dict(index=j, scenario=d.get("scenario"), state=d.get("state")))
        self.segments = new
        return self

    def set_scenario(self, scenarios, probabilities=None, min_length: float = 10.0,
                     mean_length: float = 30.0, std_length: float = 15.0, rng=None) -> "Track":
        """Random sequence of scenarios along the track: segment lengths are
        normal (at least ``min_length``) and each segment draws a scenario
        (name, or ``(name, state)``) with the given probabilities, never the
        same twice in a row when there is a choice. One name alone sets the
        whole track to it. Returns ``self``."""
        rng = np.random.default_rng(rng)
        sc = [scenarios] if isinstance(scenarios, str) else list(scenarios)
        p = np.full(len(sc), 1 / len(sc)) if probabilities is None else np.asarray(probabilities, float)
        p = p / p.sum()
        s = self.distances
        segs, pos, last = [], 0.0, None
        while pos < s[-1] - min_length or not segs:
            i = int(np.searchsorted(s, pos))
            cand = [k for k in range(len(sc)) if k != last] if len(sc) > 1 else [0]
            pk = p[cand] / p[cand].sum()
            k = int(rng.choice(cand, p=pk))
            name, state = (sc[k] if isinstance(sc[k], tuple) else (sc[k], None))
            segs.append(dict(index=i, scenario=name, state=state))
            last = k
            pos += max(min_length, rng.normal(mean_length, std_length))
        self.segments = segs
        return self

    def correct_overlap(self, overlap: float = 0.5) -> "Track":
        """Move each segment start back by half the cross-fade length
        (``overlap`` x segment length) so that the transition between two
        segments is centred on the nominal start (QuaDRiGa ``correct_overlap``).
        Returns ``self``."""
        if not self.segments or len(self.segments) < 2:
            return self
        s = self.distances
        idx = [d["index"] for d in self.segments] + [self.n_snapshots - 1]
        out = [dict(self.segments[0])]
        for k in range(1, len(self.segments)):
            L = s[idx[k + 1]] - s[idx[k]]
            target = max(s[idx[k]] - overlap * L / 2, s[out[-1]["index"]] + 1e-9)
            j = int(np.searchsorted(s, target))
            d = dict(self.segments[k])
            d["index"] = max(j, out[-1]["index"] + 1)
            out.append(d)
        self.segments = out
        return self

    def get_subtrack(self, k: int) -> "Track":
        """Track of segment ``k`` (positions up to the next segment start)."""
        idx = self.segment_index
        i0 = idx[k]
        i1 = idx[k + 1] if k + 1 < idx.size else self.n_snapshots - 1
        sl = slice(i0, i1 + 1)
        d = dict((self.segments or [dict(index=0, scenario=None, state=None)])[k])
        d["index"] = 0
        return Track(self.positions[sl].copy(), self.times[sl] - self.times[i0],
                     self.orientations[sl].copy(), segments=[d], name=f"{self.name}-{k}")

    # ------------------------------------------------------- motion profile
    def set_speed(self, speed: float) -> "Track":
        """Constant speed [m/s]: times = distance / speed. Returns ``self``."""
        self.times = self.distances / max(float(speed), 1e-12)
        return self

    def set_movement_profile(self, times, distances) -> "Track":
        """Variable speed (and stops): ``times``/``distances`` give the
        distance travelled along the track at given times (monotonic). Snapshot
        times are interpolated from it (a snapshot at a stop gets the time the
        stop ends). Returns ``self``."""
        t = np.asarray(times, float)
        d = np.asarray(distances, float)
        if np.any(np.diff(d) < 0) or np.any(np.diff(t) <= 0):
            raise ValueError("the movement profile must be monotonic")
        s = self.distances
        # time at each snapshot distance; during a stop (flat d) take the first time
        self.times = np.interp(s, d, t)
        self.par["movement_profile"] = (t, d)
        return self

    def at_times(self, times) -> "Track":
        """Positions and orientations at the given times (linear interpolation,
        angles on the shortest arc); with a movement profile, stops repeat the
        position."""
        t = np.asarray(times, float)
        if "movement_profile" in self.par:
            pt, pd = self.par["movement_profile"]
            si = np.interp(t, pt, pd)
        else:
            keep = np.concatenate([[True], np.diff(self.times) > 0])
            si = np.interp(t, self.times[keep], self.distances[keep])
        return self.at_distances(si, times=t)

    def at_distances(self, distances, times=None) -> "Track":
        """Positions and orientations at distances along the track."""
        s = self.distances
        keep = np.concatenate([[True], np.diff(s) > 0])
        si = np.asarray(distances, float)
        pos = np.stack([np.interp(si, s[keep], self.positions[keep, i]) for i in range(3)], 1)
        ori_u = np.unwrap(np.deg2rad(self.orientations[keep]), axis=0)
        ori = np.rad2deg(np.stack([np.interp(si, s[keep], ori_u[:, i]) for i in range(3)], 1))
        ori = (ori + 180.0) % 360.0 - 180.0
        if times is None:
            times = np.interp(si, s[keep], self.times[keep])
        return Track(pos, times, ori, name=self.name)

    def calc_orientation(self, roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> "Track":
        """Point the terminal along the direction of travel (bearing from the
        horizontal direction, downtilt from the slope) plus fixed offsets in
        degrees. Returns ``self``."""
        if self.n_snapshots < 2:
            return self
        d = np.gradient(self.positions, axis=0)
        if self.closed:
            d[0] = d[-1] = self.positions[1] - self.positions[-2]
        h = np.rad2deg(np.arctan2(d[:, 1], d[:, 0]))
        tilt = -np.rad2deg(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
        self.orientations = np.stack([(h + yaw + 180) % 360 - 180, tilt + pitch,
                                      np.full_like(h, roll)], 1)
        return self

    def copy(self) -> "Track":
        import copy as _c
        return _c.deepcopy(self)

    def checksum(self) -> int:
        import zlib
        b = (self.positions.tobytes() + self.times.tobytes() + self.orientations.tobytes()
             + repr(self.segments).encode())
        return zlib.crc32(b)

    def resample(self, samples_per_meter: float) -> "Track":
        """Equally spaced positions along the track at ``samples_per_meter``
        (e.g. :attr:`Simulation.samples_per_meter`). Times and orientations are
        interpolated linearly (angles unwrapped)."""
        s = self.distances
        if s[-1] <= 0:
            return Track(self.positions.copy(), self.times.copy(), self.orientations.copy())
        n = int(np.ceil(s[-1] * samples_per_meter)) + 1
        si = np.linspace(0.0, s[-1], n)
        keep = np.concatenate([[True], np.diff(s) > 0])
        s_k = s[keep]
        pos = np.stack([np.interp(si, s_k, self.positions[keep, i]) for i in range(3)], axis=1)
        times = np.interp(si, s_k, self.times[keep])
        ori_u = np.unwrap(np.deg2rad(self.orientations[keep]), axis=0)
        ori = np.rad2deg(np.stack([np.interp(si, s_k, ori_u[:, i]) for i in range(3)], axis=1))
        ori = (ori + 180.0) % 360.0 - 180.0
        return Track(pos, times, ori)

    @classmethod
    def static(cls, position, orientation=(0.0, 0.0, 0.0)):
        return cls(np.asarray(position, dtype=float)[None], np.zeros(1),
                   np.asarray(orientation, dtype=float)[None])

    @classmethod
    def linear(cls, start, heading: float = 0.0, distance: float = 10.0, speed: float = 1.0,
               n_snapshots: int | None = None, spacing: float | None = None,
               face_heading: bool = True):
        """Straight-line track.

        Parameters
        ----------
        start: start position (x, y, z) in metres.
        heading: direction of travel, degrees counter-clockwise from +x.
        distance: track length in metres.
        speed: speed in m/s (sets ``times``).
        n_snapshots / spacing: number of samples, or sample spacing in metres.
        face_heading: point the terminal's array boresight along the heading.
        """
        if n_snapshots is None:
            spacing = spacing or 0.1
            n_snapshots = int(np.floor(distance / spacing)) + 1
        s = np.linspace(0.0, distance, n_snapshots)
        h = np.deg2rad(heading)
        direction = np.array([np.cos(h), np.sin(h), 0.0])
        pos = np.asarray(start, dtype=float)[None] + s[:, None] * direction
        ori = np.zeros((n_snapshots, 3))
        if face_heading:
            ori[:, 0] = heading
        return cls(pos, s / max(speed, 1e-12), ori)

    @classmethod
    def from_waypoints(cls, waypoints, speed: float = 1.0, spacing: float = 0.1,
                       face_heading: bool = True):
        """Piecewise-linear track through ``waypoints`` sampled every ``spacing`` metres."""
        wp = np.asarray(waypoints, dtype=float)
        seg = np.linalg.norm(np.diff(wp, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        s = np.arange(0.0, cum[-1] + 1e-9, spacing)
        pos = np.stack([np.interp(s, cum, wp[:, i]) for i in range(3)], axis=1)
        ori = np.zeros((len(s), 3))
        if face_heading:
            d = np.gradient(pos, axis=0) if len(s) > 1 else np.array([[1.0, 0, 0]])
            ori[:, 0] = np.rad2deg(np.arctan2(d[:, 1], d[:, 0]))
        return cls(pos, s / max(speed, 1e-12), ori)


    @classmethod
    def circular(cls, radius: float = 10.0, center=(0.0, 0.0, 1.5), start_angle: float = 0.0,
                 arc: float = 360.0, spacing: float = 0.1, speed: float = 1.0,
                 face_heading: bool = True, clockwise: bool = False):
        """Circle (or arc) of ``radius`` metres around ``center``, starting at
        ``start_angle`` deg; a full circle is a closed track."""
        L = 2 * np.pi * radius * abs(arc) / 360.0
        n = max(int(np.ceil(L / spacing)), 1) + 1
        a = np.deg2rad(start_angle) + np.linspace(0.0, np.deg2rad(arc), n) * (-1 if clockwise else 1)
        c = np.asarray(center, float)
        pos = np.stack([c[0] + radius * np.cos(a), c[1] + radius * np.sin(a), np.full(n, c[2])], 1)
        tr = cls(pos, np.linspace(0, L, n) / max(speed, 1e-12), closed=abs(abs(arc) - 360) < 1e-9,
                 name="circular")
        if face_heading:
            tr.calc_orientation()
        return tr

    @classmethod
    def street(cls, start=(0.0, 0.0, 1.5), length: float = 500.0, street_length=(50.0, 300.0),
               turn_probability: float = 0.6, curve_radius: float = 10.0, heading: float = 0.0,
               spacing: float = 0.1, speed: float = 10.0, rng=None):
        """Drive through a street grid: straight streets, then a 90 deg turn left or right
        (probability ``turn_probability``, otherwise straight on through the crossing) on an
        arc of ``curve_radius`` metres, until ``length`` metres.

        ``street_length`` is the way from one crossing to the next [m]: a range
        ``(min, max)`` for a uniform draw, a function ``f(rng)``, or ``"berlin"`` for the streets
        of central Berlin: lognormal with a median of 126 m and a log-standard deviation
        of 0.586, measured on 7,475 streets of the open Overture Maps road network by
        ``tools/measure_street_lengths.py`` and limited to 30-600 m."""
        rng = np.random.default_rng(rng)
        if isinstance(street_length, str):
            if street_length != "berlin":
                raise ValueError("street_length must be (min, max), a function or 'berlin'")

            def draw_length():
                return float(np.clip(126.4 * np.exp(0.586 * rng.standard_normal()), 30.0, 600.0))
        elif callable(street_length):
            def draw_length():
                return float(street_length(rng))
        else:
            def draw_length():
                return rng.uniform(*street_length)
        p = np.asarray(start, float)
        h = np.deg2rad(heading)
        pts = [p.copy()]
        total = 0.0
        while total < length:
            seg = min(draw_length(), length - total)
            n = max(int(seg / spacing), 1)
            for k in range(1, n + 1):
                pts.append(p + k * seg / n * np.array([np.cos(h), np.sin(h), 0.0]))
            p = pts[-1].copy()
            total += seg
            if total >= length:
                break
            if rng.random() < turn_probability:
                sgn = rng.choice([-1.0, 1.0])
                arc_len = np.pi / 2 * curve_radius
                c = p + curve_radius * np.array([-np.sin(h), np.cos(h), 0.0]) * sgn
                a0 = h - sgn * np.pi / 2
                m = max(int(arc_len / spacing), 2)
                for k in range(1, m + 1):
                    a = a0 + sgn * (np.pi / 2) * k / m
                    pts.append(c + curve_radius * np.array([np.cos(a), np.sin(a), 0.0]))
                p = pts[-1].copy()
                h = h + sgn * np.pi / 2
                total += arc_len
        pos = np.array(pts)
        tr = cls(pos, name="street")
        tr.set_speed(speed)
        return tr.calc_orientation()

    @classmethod
    def random_walk(cls, start=(0.0, 0.0, 1.5), duration: float = 60.0, speed=1.4,
                    leg_time: float = 10.0, max_turn: float = 180.0, area=None,
                    spacing: float = 0.1, rng=None):
        """Random walk (random direction) mobility: the user walks in legs of
        ``leg_time`` seconds; each leg turns by an angle drawn uniformly from
        ``[-max_turn, max_turn]`` degrees (180 = a new uniform direction every
        leg, the classic random walk; small values give a smoother, correlated
        walk) and, if ``speed`` is a pair ``(v_min, v_max)``, a speed drawn
        uniformly from it. ``area = ((x_min, x_max), (y_min, y_max))`` keeps the
        user inside a rectangle by reflecting off its edges. The height stays at
        ``start[2]``. Positions are spaced ``spacing`` metres along the path, and
        times follow from the speed of each leg."""
        rng = np.random.default_rng(rng)
        p = np.asarray(start, float).copy()
        lo = hi = None
        if area is not None:
            (x0, x1), (y0, y1) = area
            lo, hi = np.array([x0, y0]), np.array([x1, y1])
            if np.any(p[:2] < lo) or np.any(p[:2] > hi):
                raise ValueError("start must be inside area")
        v_rng = (float(speed), float(speed)) if np.ndim(speed) == 0 else tuple(map(float, speed))
        if min(v_rng) <= 0:
            raise ValueError("speed must be positive")
        h = rng.uniform(-np.pi, np.pi)
        pts, ts, t = [p.copy()], [0.0], 0.0
        while t < duration - 1e-9:
            if len(pts) > 1:
                h += np.deg2rad(rng.uniform(-max_turn, max_turn))
            v = rng.uniform(*v_rng)
            dt_leg = min(leg_time, duration - t)
            n = max(int(np.ceil(v * dt_leg / spacing)), 1)
            step = v * dt_leg / n
            for _ in range(n):
                d = np.array([np.cos(h), np.sin(h)])
                q = p[:2] + step * d
                if lo is not None:                       # reflect off the area edges
                    for k in range(2):
                        if q[k] < lo[k] or q[k] > hi[k]:
                            q[k] = 2 * lo[k] - q[k] if q[k] < lo[k] else 2 * hi[k] - q[k]
                            d[k] = -d[k]
                    h = np.arctan2(d[1], d[0])
                p = np.array([q[0], q[1], p[2]])
                t += step / v
                pts.append(p.copy()); ts.append(t)
        tr = cls(np.array(pts), np.array(ts), name="random_walk",
                 par={"mobility": "random_walk", "leg_time": leg_time, "max_turn": max_turn})
        return tr.calc_orientation()

    @classmethod
    def random_waypoint(cls, area=((-100.0, 100.0), (-100.0, 100.0)), n_waypoints: int = 5,
                        speed=(0.5, 1.5), pause: float = 0.0, start=None, height: float = 1.5,
                        spacing: float = 0.1, rng=None):
        """Random waypoint mobility: the user walks in straight lines to
        ``n_waypoints`` points drawn uniformly in ``area = ((x_min, x_max),
        (y_min, y_max))``, at a speed drawn per leg from ``speed`` (a number or
        ``(v_min, v_max)``), and waits ``pause`` seconds at each waypoint (the
        position repeats during the pause). ``start`` defaults to a random point."""
        rng = np.random.default_rng(rng)
        (x0, x1), (y0, y1) = area
        v_rng = (float(speed), float(speed)) if np.ndim(speed) == 0 else tuple(map(float, speed))
        if min(v_rng) <= 0:
            raise ValueError("speed must be positive")
        p = (np.array([rng.uniform(x0, x1), rng.uniform(y0, y1), height]) if start is None
             else np.asarray(start, float))
        wps = np.column_stack([rng.uniform(x0, x1, n_waypoints), rng.uniform(y0, y1, n_waypoints),
                               np.full(n_waypoints, p[2])])
        pts, ts, t = [p.copy()], [0.0], 0.0
        for w in wps:
            v = rng.uniform(*v_rng)
            L = float(np.linalg.norm(w - p))
            n = max(int(np.ceil(L / spacing)), 1)
            for k in range(1, n + 1):
                pts.append(p + (w - p) * k / n); ts.append(t + L * k / n / v)
            t += L / v
            p = w
            if pause > 0:
                t += pause
                pts.append(p.copy()); ts.append(t)
        tr = cls(np.array(pts), np.array(ts), name="random_waypoint",
                 par={"mobility": "random_waypoint", "waypoints": wps, "pause": pause})
        ori = tr.copy().calc_orientation().orientations
        if pause > 0:                                    # keep the heading while paused
            still = np.concatenate([[False], np.linalg.norm(np.diff(tr.positions, axis=0), axis=1) < 1e-12])
            for i in np.nonzero(still)[0]:
                ori[i] = ori[i - 1]
        tr.orientations = ori
        return tr


@dataclass
class Transmitter:
    """A base station sector, or any transmitting node.

    Give ``track`` instead of a fixed ``position`` for a moving transmitter
    (dual mobility, e.g. vehicle-to-vehicle). A moving transmitter's track
    must have one snapshot per receiver snapshot.
    """

    position: np.ndarray | None = None
    array: AntennaArray = field(default_factory=AntennaArray.omni)
    orientation: tuple = (0.0, 0.0, 0.0)  # bearing, downtilt, slant [deg]
    name: str = "tx"
    track: Track | None = None

    def __post_init__(self):
        if self.track is None:
            if self.position is None:
                raise ValueError("give a position or a track")
            self.position = np.asarray(self.position, dtype=float)
        else:
            self.position = self.track.positions[0]

    @property
    def moving(self) -> bool:
        return self.track is not None and self.track.n_snapshots > 1

    def positions(self, n: int) -> np.ndarray:
        """Positions for ``n`` snapshots, shape ``(n, 3)``."""
        if not self.moving:
            return np.repeat(self.position[None], n, axis=0)
        if self.track.n_snapshots != n:
            raise ValueError("a moving transmitter needs as many snapshots as the receiver")
        return self.track.positions

    def orientations(self, n: int) -> np.ndarray:
        if not self.moving:
            return np.repeat(np.asarray(self.orientation, dtype=float)[None], n, axis=0)
        return self.track.orientations

    @property
    def key(self):
        return tuple(np.round(self.position, 3).tolist())


@dataclass
class Receiver:
    """A user terminal on a :class:`Track` (or at a fixed position).

    ``indoor`` marks outdoor-to-indoor users; ``d2d_in`` is the indoor
    distance (drawn per TR 38.901 when ``None``) and ``high_loss`` selects the
    high-loss building model. ``o2i_model`` (``"low"``, ``"high"`` or
    ``"low-A"``) overrides ``high_loss``. ``building`` (``"residential"`` or
    ``"commercial"``) sets the SMa indoor-distance range (10 m or 25 m).
    ``element_loss_db`` (one value per antenna element) applies a fixed
    per-element power loss, e.g. hand-grip attenuation from
    :func:`propagon.xlmimo.grip_attenuation_db` (TR 38.901 Sec. 7.6.14.2).
    ``in_car`` adds the O2I car penetration loss of Sec. 7.4.3.2 to an outdoor
    user: ``"standard"`` (N(9, 5^2) dB) or ``"metallized"`` windows (N(20, 5^2)).
    """

    track: Track | None = None
    array: AntennaArray = field(default_factory=AntennaArray.omni)
    indoor: bool = False
    high_loss: bool = False
    d2d_in: float | None = None
    o2i_model: str | None = None
    building: str | None = None
    in_car: str | None = None
    element_loss_db: np.ndarray | None = None
    name: str = "rx"
    position: np.ndarray | None = None
    orientation: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        if self.track is None:
            if self.position is None:
                raise ValueError("give a track or a position")
            self.track = Track.static(self.position, self.orientation)
        self.position = self.track.positions[0]
        if self.building not in (None, "residential", "commercial"):
            raise ValueError("building must be 'residential' or 'commercial'")
        if self.in_car not in (None, "standard", "metallized"):
            raise ValueError("in_car must be 'standard' or 'metallized'")


# --------------------------------------------------------------------------- #
# Hexagonal layouts
# --------------------------------------------------------------------------- #


def hex_sites(n_rings: int = 2, isd: float = 500.0) -> np.ndarray:
    """Site (x, y) positions of a hexagonal grid; 2 rings give 19 sites."""
    b1 = np.array([1.0, 0.0]) * isd
    b2 = np.array([0.5, np.sqrt(3) / 2]) * isd
    sites = []
    for i in range(-n_rings, n_rings + 1):
        for j in range(-n_rings, n_rings + 1):
            k = -i - j
            if max(abs(i), abs(j), abs(k)) <= n_rings:
                sites.append(i * b1 + j * b2)
    sites = np.array(sites)
    order = np.lexsort((np.arctan2(sites[:, 1], sites[:, 0]), np.round(np.hypot(*sites.T), 6)))
    return sites[order]


def wraparound_offsets(isd: float) -> np.ndarray:
    """Translation vectors of the 6 mirror clusters of a 19-site layout (plus 0)."""
    b1 = np.array([1.0, 0.0]) * isd
    b2 = np.array([0.5, np.sqrt(3) / 2]) * isd
    t = 3 * b1 + 2 * b2  # |t|^2 = 19 isd^2
    out = [np.zeros(2)]
    for k in range(6):
        a = k * np.pi / 3
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        out.append(R @ t)
    return np.array(out)


def drop_in_hexagon(n: int, isd: float, rng: np.random.Generator, min_dist: float = 0.0):
    """Uniform points inside the hexagonal cell (circumradius isd/sqrt(3)) of a site at 0."""
    r = isd / np.sqrt(3)  # pointy-top hexagon: flat sides face the neighbours on +/-x
    pts = np.empty((0, 2))
    while len(pts) < n:
        c = rng.uniform(-r, r, size=(4 * n, 2))
        x, y = np.abs(c[:, 0]), np.abs(c[:, 1])
        inside = (x <= np.sqrt(3) / 2 * r) & (y + x / np.sqrt(3) <= r)
        inside &= np.hypot(c[:, 0], c[:, 1]) >= min_dist
        pts = np.vstack([pts, c[inside]])
    return pts[:n]
