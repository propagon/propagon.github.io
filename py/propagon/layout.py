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
