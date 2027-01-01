"""Radio maps 2.0 (2.7): maps on any surface, precoded and beam-swept maps,
received power, SINR and best server, and sampling user positions from a map.

A radio map is the ray-traced received power of one or more transmitters on a
set of points: a :class:`MapSurface`. Surfaces come from

* :func:`plane` - a grid of cells on any plane (horizontal, tilted or vertical),
* :func:`ground` - a grid that follows the ground or the terrain at a height,
* :func:`facades` - points on building walls (one row per floor), just outside,
* :func:`roofs` - points above the roofs (rooftop site search, drones),
* :func:`mesh` - one point per triangle of any mesh (a road surface, a stadium),
* :func:`route` - points every few metres along a polyline (a road, a drive test).

:func:`radio_map` traces every transmitter to every point once and weights each
path with the transmit array and precoder: a single precoder per transmitter, or
a codebook of beams (a beam sweep) that gives one map per beam and the best beam
per point. Path powers add incoherently (the local mean, as in most radio-map
tools); ``coherent=True`` keeps the carrier phase of each path and shows the
small-scale fading. On planar surfaces ``cell_samples=k`` averages ``k x k``
points per cell, the mean over the cell's area.

The :class:`RadioMap` result gives path gain, received power, SINR (every other
transmitter interferes), the serving transmitter and beam, CDFs and coverage, and
:meth:`RadioMap.sample_positions` draws user positions from the map, by metric
range and distance from the serving transmitter.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import rotation_matrix, wavelength

_METRICS = ("path_gain", "rss", "sinr")


# --------------------------------------------------------------------------- #
# Surfaces
# --------------------------------------------------------------------------- #

@dataclass
class MapSurface:
    """Points of a radio map.

    ``points (M, 3)`` cell centres, ``normals (M, 3)``, ``areas (M,)`` in m^2
    (0 for points of a route), ``valid (M,)`` False where a point is inside a
    building, ``shape`` ``(ny, nx)`` for grids (``None`` otherwise), ``u, v``
    the grid axes in metres for plots, ``samples`` ``(M, K, 3)`` extra points per
    cell for cell averages (``None``: the centre only) and ``kind``."""

    points: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    valid: np.ndarray
    kind: str = "points"
    shape: tuple | None = None
    u: np.ndarray | None = None
    v: np.ndarray | None = None
    samples: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.points)

    def grid(self, values) -> np.ndarray:
        """Reshape per-point ``values (..., M)`` to the grid ``(..., ny, nx)``."""
        if self.shape is None:
            raise ValueError("this surface is not a grid")
        v = np.asarray(values)
        return v.reshape(v.shape[:-1] + tuple(self.shape))


def _mask(scene, pts):
    if scene is None or not getattr(scene, "n_buildings", 0):
        return np.ones(len(pts), bool)
    return scene.inside(pts) < 0


def _plane_axes(normal, rotation_deg=0.0):
    n = np.asarray(normal, float).reshape(3)
    n = n / np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0])
    ex = np.cross(ref, n) if abs(n[2]) < 1 - 1e-9 else np.array([1.0, 0.0, 0.0]) * np.sign(n[2] or 1.0)
    ex = ex / np.linalg.norm(ex)
    ey = np.cross(n, ex)
    r = np.radians(float(rotation_deg))
    ex, ey = np.cos(r) * ex + np.sin(r) * ey, -np.sin(r) * ex + np.cos(r) * ey
    return ex, ey, n


def plane(center, size, cell_size=2.0, normal=(0.0, 0.0, 1.0), rotation_deg: float = 0.0, scene=None,
          cell_samples: int = 1) -> MapSurface:
    """A grid of cells on the plane through ``center`` with unit ``normal``.
    ``size`` is (width, height) in metres along the plane's axes: for a
    horizontal plane (normal up) the x and y axes, for a vertical plane the
    horizontal direction along it and the vertical. ``rotation_deg`` turns the
    grid about the normal. ``cell_size`` is one value or (du, dv);
    ``cell_samples=k`` adds ``k x k`` points per cell for cell averages. Points
    inside buildings of ``scene`` are invalid."""
    c = np.asarray(center, float).reshape(3)
    W, H = (float(size), float(size)) if np.ndim(size) == 0 else map(float, size)
    dx, dy = (float(cell_size), float(cell_size)) if np.ndim(cell_size) == 0 else map(float, cell_size)
    nx, ny = max(1, int(round(W / dx))), max(1, int(round(H / dy)))
    u = (np.arange(nx) - (nx - 1) / 2) * dx
    v = (np.arange(ny) - (ny - 1) / 2) * dy
    ex, ey, ez = _plane_axes(normal, rotation_deg)
    U, V = np.meshgrid(u, v)
    pts = c + U.reshape(-1, 1) * ex + V.reshape(-1, 1) * ey
    k = int(max(1, cell_samples))
    smp = None
    if k > 1:
        o = ((np.arange(k) + 0.5) / k - 0.5)
        ou, ov = np.meshgrid(o * dx, o * dy)
        smp = pts[:, None] + ou.reshape(1, -1, 1) * ex + ov.reshape(1, -1, 1) * ey
    nrm = np.broadcast_to(ez, pts.shape).copy()
    return MapSurface(pts, nrm, np.full(len(pts), dx * dy), _mask(scene, pts), "plane", (ny, nx), u, v, smp,
                      dict(center=c, axes=np.array([ex, ey, ez]), cell_size=(dx, dy)))


def ground(x, y, height: float = 1.5, scene=None, cell_samples: int = 1) -> MapSurface:
    """A horizontal grid ``x (nx,)`` by ``y (ny,)`` at ``height`` above the
    ground, following the terrain of ``scene`` if it has one."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    X, Y = np.meshgrid(x, y)
    pts = np.c_[X.ravel(), Y.ravel(), np.full(X.size, float(height))]
    ter = getattr(scene, "terrain", None) if scene is not None else None
    if ter is not None:
        pts[:, 2] += ter.height(pts[:, 0], pts[:, 1])
    elif scene is not None:
        pts[:, 2] += scene.ground_z
    dx = float(np.diff(x).mean()) if len(x) > 1 else 1.0
    dy = float(np.diff(y).mean()) if len(y) > 1 else 1.0
    k = int(max(1, cell_samples))
    smp = None
    if k > 1:
        o = ((np.arange(k) + 0.5) / k - 0.5)
        ou, ov = np.meshgrid(o * dx, o * dy)
        smp = pts[:, None] + np.stack([ou.ravel(), ov.ravel(), np.zeros(k * k)], -1)[None]
        if ter is not None:
            smp[..., 2] = ter.height(smp[..., 0], smp[..., 1]) + float(height)
    nrm = np.tile([0.0, 0.0, 1.0], (len(pts), 1))
    return MapSurface(pts, nrm, np.full(len(pts), dx * dy), _mask(scene, pts), "ground", X.shape, x, y, smp,
                      dict(height=float(height)))


def facades(scene, spacing: float = 3.0, floor_height: float = 3.0, first: float = 1.5, offset: float = 0.5,
            buildings=None) -> MapSurface:
    """Points on the outside of every wall: along each wall every ``spacing``
    metres, one row per floor (``first`` m up, then every ``floor_height``),
    ``offset`` metres out from the wall. ``buildings`` limits the walls to some
    building indices. ``info["building"]`` holds each point's building."""
    pts, nrm, area, bld = [], [], [], []
    idx = range(scene.n_buildings) if buildings is None else buildings
    for bi in idx:
        b = scene.buildings[bi]
        fp = np.asarray(b.footprint, float)
        ccw = 0.5 * np.sum(fp[:, 0] * np.roll(fp[:, 1], -1) - np.roll(fp[:, 0], -1) * fp[:, 1]) > 0
        zs = np.arange(b.base + first, b.top, floor_height)
        for i in range(len(fp)):
            a, c = fp[i], fp[(i + 1) % len(fp)]
            L = float(np.hypot(*(c - a)))
            if L < 1e-6 or not len(zs):
                continue
            t = (c - a) / L
            n = np.array([t[1], -t[0]]) if ccw else np.array([-t[1], t[0]])
            m = max(1, int(round(L / spacing)))
            s = (np.arange(m) + 0.5) / m * L
            for z in zs:
                q = a + s[:, None] * t + offset * n
                pts.append(np.c_[q, np.full(m, z)])
                nrm.append(np.tile(np.r_[n, 0.0], (m, 1)))
                area.append(np.full(m, (L / m) * floor_height))
                bld.append(np.full(m, bi))
    if not pts:
        z = np.zeros((0, 3))
        return MapSurface(z, z, np.zeros(0), np.zeros(0, bool), "facades", info=dict(building=np.zeros(0, int)))
    P = np.concatenate(pts)
    return MapSurface(P, np.concatenate(nrm), np.concatenate(area), _mask(scene, P), "facades",
                      info=dict(building=np.concatenate(bld)))


def roofs(scene, spacing: float = 4.0, height: float = 1.5, buildings=None) -> MapSurface:
    """Points ``height`` metres above every roof on a ``spacing`` grid."""
    from .scene import points_in_polygon
    pts, bld = [], []
    idx = range(scene.n_buildings) if buildings is None else buildings
    for bi in idx:
        b = scene.buildings[bi]
        fp = np.asarray(b.footprint, float)
        lo, hi = fp.min(0), fp.max(0)
        xs = np.arange(lo[0] + spacing / 2, hi[0], spacing)
        ys = np.arange(lo[1] + spacing / 2, hi[1], spacing)
        if not len(xs) or not len(ys):
            xs, ys = np.array([fp[:, 0].mean()]), np.array([fp[:, 1].mean()])
        X, Y = np.meshgrid(xs, ys)
        q = np.c_[X.ravel(), Y.ravel()]
        q = q[points_in_polygon(q, fp)]
        pts.append(np.c_[q, np.full(len(q), b.top + height)])
        bld.append(np.full(len(q), bi))
    P = np.concatenate(pts) if pts else np.zeros((0, 3))
    return MapSurface(P, np.tile([0.0, 0.0, 1.0], (len(P), 1)), np.full(len(P), spacing ** 2), np.ones(len(P), bool),
                      "roofs", info=dict(building=np.concatenate(bld) if bld else np.zeros(0, int)))


def mesh(vertices, faces, offset: float = 0.0, max_cell: float | None = None, scene=None) -> MapSurface:
    """One point per triangle of a mesh (``vertices (V, 3)``, ``faces (F, 3)``),
    ``offset`` metres along the triangle normal. Triangles longer than
    ``max_cell`` metres are split first."""
    v = np.asarray(vertices, float)
    tris = v[np.asarray(faces, int)]
    if max_cell:
        while True:
            e = np.linalg.norm(tris - np.roll(tris, -1, axis=1), axis=-1).max(1)
            big = e > max_cell
            if not big.any():
                break
            t = tris[big]
            m01, m12, m20 = (t[:, 0] + t[:, 1]) / 2, (t[:, 1] + t[:, 2]) / 2, (t[:, 2] + t[:, 0]) / 2
            new = np.concatenate([np.stack([t[:, 0], m01, m20], 1), np.stack([m01, t[:, 1], m12], 1),
                                  np.stack([m20, m12, t[:, 2]], 1), np.stack([m01, m12, m20], 1)])
            tris = np.concatenate([tris[~big], new])
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    a = 0.5 * np.linalg.norm(n, axis=1)
    n = n / np.maximum(2 * a[:, None], 1e-15)
    P = tris.mean(1) + offset * n
    return MapSurface(P, n, a, _mask(scene, P), "mesh", info=dict(triangles=tris))


def route(points, spacing: float = 2.0, height: float | None = None, scene=None) -> MapSurface:
    """Points every ``spacing`` metres along a polyline ``points (K, 2 or 3)``
    (a road, a drive-test route). ``height`` sets z for 2D points (default 1.5 m).
    ``info["distance"]`` is the distance along the route."""
    p = np.asarray(points, float)
    if p.shape[1] == 2:
        p = np.c_[p, np.full(len(p), 1.5 if height is None else float(height))]
    elif height is not None:
        p = p.copy()
        p[:, 2] = float(height)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    d = np.arange(0.0, s[-1] + 1e-9, float(spacing))
    P = np.stack([np.interp(d, s, p[:, k]) for k in range(3)], 1)
    return MapSurface(P, np.tile([0.0, 0.0, 1.0], (len(P), 1)), np.zeros(len(P)), _mask(scene, P), "route",
                      u=d, info=dict(distance=d))


# --------------------------------------------------------------------------- #
# Precoders
# --------------------------------------------------------------------------- #

def steering_precoder(antenna, direction, fc: float, orientation=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Unit-norm matched-filter precoder of ``antenna`` (ports, port weights
    applied) towards a global unit ``direction`` (or (theta, phi) in degrees)."""
    d = np.asarray(direction, float)
    if d.shape == (2,):
        t, p = np.radians(d)
        d = np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
    ant = antenna.with_fc(fc)
    a = _port_response(ant, d[None], orientation)[0]           # (2, ports)
    w = np.conj(a[0] if np.linalg.norm(a[0]) >= np.linalg.norm(a[1]) else a[1])
    return w / max(np.linalg.norm(w), 1e-30)


def dft_codebook(antenna, fc: float, n_az: int = 8, n_el: int = 1, az_range=(-60.0, 60.0), el_range=(0.0, 0.0),
                 orientation=(0.0, 0.0, 0.0)) -> np.ndarray:
    """A beam-sweep codebook ``(n_az * n_el, ports)``: steering precoders over
    azimuths and elevations (degrees, in the antenna's own frame: azimuth 0 is
    boresight, elevation positive up)."""
    R = rotation_matrix(*orientation)
    az = np.linspace(*az_range, n_az) if n_az > 1 else np.array([np.mean(az_range)])
    el = np.linspace(*el_range, n_el) if n_el > 1 else np.array([np.mean(el_range)])
    W = []
    for e in np.radians(el):
        for a in np.radians(az):
            dl = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            W.append(steering_precoder(antenna, R @ dl, fc, orientation))
    return np.array(W)


def _port_response(ant, dirs, orientation):
    """Field of each port towards global ``dirs (..., 3)``: ``(..., 2, ports)``
    in the (theta, phi) basis, element phases included."""
    ft, fp = ant.field_gcs(dirs, orientation)                           # (..., E)
    k = 2 * np.pi / wavelength(ant.fc)
    ph = np.exp(1j * k * np.einsum("...k,ek->...e", dirs, ant.positions_gcs(orientation)))
    F = np.stack([ft * ph, fp * ph], -2)                               # (..., 2, E)
    W = ant.port_weights()
    return F if W is None else np.einsum("...pe,eq->...pq", F, W)


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #

def _db(x):
    with np.errstate(divide="ignore"):
        return 10 * np.log10(x)


@dataclass
class RadioMap:
    """Radio map of ``S`` transmitters on a :class:`MapSurface`.

    ``beam_gain (S, B, M)`` linear path gain of every transmitter with each of
    its ``B`` precoders (``B = 1`` without a sweep; transmitters with fewer beams
    are padded with zeros); ``beams (S,)`` how many each has. The map of a
    transmitter is its best beam per point (:attr:`path_gain`)."""

    surface: MapSurface
    sites: list
    fc: float
    beam_gain: np.ndarray
    beams: np.ndarray
    bandwidth: float = 20e6
    noise_figure_db: float = 7.0
    coherent: bool = False
    info: dict = field(default_factory=dict)

    @property
    def n_tx(self) -> int:
        return len(self.sites)

    @property
    def best_beam(self) -> np.ndarray:
        """Best beam of every transmitter at every point ``(S, M)``."""
        return np.argmax(self.beam_gain, axis=1)

    @property
    def path_gain(self) -> np.ndarray:
        """Linear path gain ``(S, M)`` with each transmitter's best beam (NaN at invalid points)."""
        g = self.beam_gain.max(1)
        return np.where(self.surface.valid, g, np.nan)

    @property
    def path_gain_db(self) -> np.ndarray:
        return _db(self.path_gain)

    @property
    def power_dbm(self) -> np.ndarray:
        return np.array([getattr(s, "power_dbm", 46.0) for s in self.sites], float)

    @property
    def rss_dbm(self) -> np.ndarray:
        """Received power ``(S, M)`` in dBm."""
        return self.path_gain_db + self.power_dbm[:, None]

    @property
    def noise_dbm(self) -> float:
        return -174.0 + 10 * np.log10(self.bandwidth) + self.noise_figure_db

    def _rss_lin(self):
        g = np.nan_to_num(self.path_gain, nan=0.0)
        return g * 10 ** (self.power_dbm[:, None] / 10)

    def tx_association(self, metric: str = "rss") -> np.ndarray:
        """Serving transmitter of every point (-1 where invalid or no signal),
        by ``"path_gain"`` or ``"rss"`` (``"sinr"`` serves by RSS too)."""
        v = self._rss_lin() if metric in ("rss", "sinr") else np.nan_to_num(self.path_gain, nan=0.0)
        b = np.argmax(v, axis=0)
        return np.where((v.max(0) > 0) & self.surface.valid, b, -1)

    @property
    def sinr_db(self) -> np.ndarray:
        """SINR ``(S, M)`` of every transmitter, all others interfering."""
        p = self._rss_lin()
        n = 10 ** (self.noise_dbm / 10)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = _db(p / (p.sum(0, keepdims=True) - p + n))
        return np.where(self.surface.valid, s, np.nan)

    def metric(self, name: str, serving: bool = True) -> np.ndarray:
        """``"path_gain"`` (dB), ``"rss"`` (dBm) or ``"sinr"`` (dB): ``(M,)`` of the
        serving transmitter (``serving=True``) or ``(S, M)`` of all."""
        if name not in _METRICS:
            raise ValueError(f"metric is one of {_METRICS}")
        a = {"path_gain": self.path_gain_db, "rss": self.rss_dbm, "sinr": self.sinr_db}[name]
        if not serving:
            return a
        t = self.tx_association("path_gain" if name == "path_gain" else "rss")
        out = np.take_along_axis(a, np.maximum(t, 0)[None], 0)[0]
        return np.where(t >= 0, out, np.where(self.surface.valid, -np.inf, np.nan))

    def cdf(self, name: str = "rss", tx: int | None = None):
        """``(values, probabilities)`` of a metric over valid points (serving
        transmitter, or transmitter ``tx``)."""
        v = self.metric(name) if tx is None else self.metric(name, serving=False)[tx]
        v = np.sort(v[self.surface.valid])
        return v, (np.arange(1, len(v) + 1)) / max(len(v), 1)

    def coverage(self, name: str = "rss", threshold: float = -100.0) -> float:
        """Share of valid points (area-weighted on surfaces with areas) whose
        serving metric reaches ``threshold``."""
        v = self.metric(name)
        ok = self.surface.valid
        w = self.surface.areas if np.all(self.surface.areas[ok] > 0) else np.ones(self.surface.n)
        good = ok & (np.nan_to_num(v, nan=-np.inf) >= threshold)
        return float((w * good).sum() / max((w * ok).sum(), 1e-30))

    def error_bars(self, error, level: float = 0.95, draws: int | None = None, seed: int = 0):
        """How far the real levels can be from this map: a :class:`~propagon.uncertainty.MapErrorBars` with a band per
        point, the interval of the covered share and the probability of coverage at every point.

        ``error`` is a :class:`~propagon.uncertainty.ModelError` with one number for all points, because a radio map does
        not keep the line of sight. It comes from a comparison with measurements: the ray tracer has no built-in
        accuracy. Every transmitter keeps the beam that the map chose for it."""
        from .uncertainty import map_error_bars
        idx = np.flatnonzero(self.surface.valid)
        a = self.surface.areas[idx]
        return map_error_bars(self.rss_dbm[:, idx], self.surface.points[idx], self.noise_dbm, error,
                              [np.asarray(s.position, float) for s in self.sites], None, (self.surface.n,), idx,
                              a if len(a) and np.all(a > 0) else None, level, draws, seed)

    def sample_positions(self, n: int, metric: str = "path_gain", min_val: float | None = None,
                         max_val: float | None = None, min_dist: float | None = None,
                         max_dist: float | None = None, tx_association: bool = True, tx: int | None = None,
                         jitter: bool = True, seed: int | None = None) -> dict:
        """Draw ``n`` user positions from the map's points (uniformly over
        area): points whose ``metric`` (dB or dBm) is in ``[min_val, max_val]``
        and whose distance from the transmitter is in ``[min_dist, max_dist]``.
        With ``tx_association`` the metric and distance are those of the serving
        transmitter; otherwise of ``tx`` (default 0). ``jitter`` moves each
        position uniformly within its cell (grid surfaces). Returns
        ``positions (n, 3)``, ``cell (n,)``, ``tx (n,)`` and ``value (n,)``."""
        rng = np.random.default_rng(seed)
        if tx_association:
            val = self.metric(metric)
            t = self.tx_association("path_gain" if metric == "path_gain" else "rss")
        else:
            k = 0 if tx is None else int(tx)
            val = self.metric(metric, serving=False)[k]
            t = np.full(self.surface.n, k)
        ok = self.surface.valid & (t >= 0) & np.isfinite(val)
        if min_val is not None:
            ok &= val >= min_val
        if max_val is not None:
            ok &= val <= max_val
        pos_tx = np.array([np.asarray(s.position, float) for s in self.sites])
        d = np.linalg.norm(self.surface.points - pos_tx[np.maximum(t, 0)], axis=1)
        if min_dist is not None:
            ok &= d >= min_dist
        if max_dist is not None:
            ok &= d <= max_dist
        cand = np.nonzero(ok)[0]
        if not len(cand):
            raise ValueError("no point of the map meets the conditions")
        w = self.surface.areas[cand] if np.all(self.surface.areas[cand] > 0) else np.ones(len(cand))
        cell = rng.choice(cand, size=int(n), replace=True, p=w / w.sum())
        P = self.surface.points[cell].copy()
        cs = self.surface.info.get("cell_size")
        if jitter and self.surface.shape is not None and self.surface.kind in ("plane", "ground"):
            if self.surface.kind == "plane":
                ex, ey, _ = self.surface.info["axes"]
                dx, dy = cs
                P += (rng.uniform(-0.5, 0.5, (len(P), 1)) * dx * ex
                      + rng.uniform(-0.5, 0.5, (len(P), 1)) * dy * ey)
            else:
                u, v = self.surface.u, self.surface.v
                dx = float(np.diff(u).mean()) if len(u) > 1 else 0.0
                dy = float(np.diff(v).mean()) if len(v) > 1 else 0.0
                P[:, 0] += rng.uniform(-0.5, 0.5, len(P)) * dx
                P[:, 1] += rng.uniform(-0.5, 0.5, len(P)) * dy
        return dict(positions=P, cell=cell, tx=t[cell], value=val[cell])

    def summary(self, rss_dbm: float = -100.0, sinr_db: float = 0.0) -> dict:
        ok = self.surface.valid
        r, s = self.metric("rss")[ok], self.metric("sinr")[ok]
        fin = lambda a: a[np.isfinite(a)]                                    # noqa: E731
        return dict(kind=self.surface.kind, points=int(ok.sum()), transmitters=self.n_tx,
                    beams=[int(b) for b in self.beams],
                    coverage_rss=self.coverage("rss", rss_dbm), coverage_sinr=self.coverage("sinr", sinr_db),
                    median_rss_dbm=float(np.median(fin(r))) if fin(r).size else float("nan"),
                    median_sinr_db=float(np.median(fin(s))) if fin(s).size else float("nan"),
                    noise_dbm=self.noise_dbm)


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #

def radio_map(sites, surface: MapSurface, fc: float = 3.5e9, scene=None, tracer=None, precoders=None,
              rx_antenna=None, coherent: bool = False, bandwidth: float = 20e6, noise_figure_db: float = 7.0,
              chunk: int = 2000, method: str = "paths", samples: int = 2_000_000, engine: str = "auto",
              **tracer_kw) -> RadioMap:
    """Ray-traced radio map of ``sites`` (:class:`propagon.coverage.Site`, a list
    of them, or ``(S, 3)`` positions of isotropic 46 dBm transmitters) on
    ``surface``.

    ``precoders``: ``None`` (each site's antenna with its first port, as
    :func:`propagon.coverage.coverage_map`), one precoder ``(ports,)`` for all
    sites, or a list with one entry per site: ``None``, a precoder ``(ports,)``
    or a codebook ``(B, ports)`` for a beam sweep. Precoders are normalised to
    unit power. ``rx_antenna``: an :class:`~propagon.AntennaArray` with one
    port (its pattern and polarization in the global frame, orientation (0, 0,
    0)); ``None`` collects both polarizations isotropically. ``coherent`` adds
    the paths with their carrier phase (small-scale fading) instead of their
    powers. On surfaces with ``samples`` the gain is the mean over each cell's
    points.

    ``method="paths"`` (default) traces the exact paths to every point.
    ``method="sbr"`` shoots ``samples`` rays per site instead and adds the
    power of every ray that crosses a cell (shoot and bounce, see
    :mod:`propagon.sbr`): the mean gain over each cell, with Monte Carlo
    noise, at a cost that does not grow with the number of cells. It follows
    line of sight, reflections (``max_depth``) and wall crossings
    (``refraction=True``), on planar and flat ground grids and meshes;
    ``coherent`` and terrain need ``"paths"``. ``engine``: ``"numba"`` (all
    cores, ``pip install propagon[fast]``), ``"numpy"`` or ``"auto"``."""
    from .coverage import Site
    from .raytrace import RayTracer

    if isinstance(sites, Site):
        sites = [sites]
    elif isinstance(sites, np.ndarray) or (len(sites) and not isinstance(sites[0], Site)):
        sites = [Site(p) for p in np.atleast_2d(np.asarray(sites, float))]
    sites = list(sites)
    S = len(sites)
    if tracer is None:
        if scene is None:
            raise ValueError("radio_map needs a scene or a tracer")
        tracer = RayTracer(scene, **tracer_kw)
    if precoders is None or (isinstance(precoders, np.ndarray) and precoders.ndim == 1):
        precs = [precoders] * S
    else:
        precs = list(precoders)
        if len(precs) != S:
            raise ValueError("give one precoder entry per site")
    if method not in ("paths", "sbr"):
        raise ValueError("method is 'paths' or 'sbr'")
    if method == "sbr":
        return _radio_map_sbr(sites, surface, fc, tracer, precs, rx_antenna, coherent, bandwidth, noise_figure_db,
                              int(samples), engine)
    M = surface.n
    pts = surface.points if surface.samples is None else surface.samples.reshape(-1, 3)
    K = 1 if surface.samples is None else surface.samples.shape[1]
    sel = np.repeat(surface.valid, K)
    rx = pts[sel]
    # one trace per distinct site position, all in one batch
    keys, uniq = [], {}
    for s in sites:
        k = tuple(np.round(s.position, 6))
        keys.append(k)
        uniq.setdefault(k, np.asarray(s.position, float))
    traced = dict(zip(uniq, tracer.trace_many(np.array(list(uniq.values())), rx, fc))) if len(rx) else {}
    B = max(1 if (w is None or np.ndim(w) == 1) else len(w) for w in precs)
    gain = np.zeros((S, B, M))
    nb = np.zeros(S, int)
    lam = wavelength(fc)
    if rx_antenna is not None:
        rx_ant = rx_antenna.with_fc(fc)
        if rx_ant.n_ports != 1:
            raise ValueError("rx_antenna must have one port")
    for si, site in enumerate(sites):
        W = precs[si]
        ant = site.antenna.with_fc(fc) if site.antenna is not None else None
        if W is None:
            Wm = None
        else:
            Wm = np.atleast_2d(np.asarray(W, complex))
            Wm = Wm / np.maximum(np.linalg.norm(Wm, axis=1, keepdims=True), 1e-30)
            if ant is None:
                raise ValueError("a precoder needs a site antenna")
            if Wm.shape[1] != ant.n_ports:
                raise ValueError(f"precoder length {Wm.shape[1]} != {ant.n_ports} antenna ports")
        nbeam = 1 if Wm is None else len(Wm)
        nb[si] = nbeam
        if not len(rx):
            continue
        P = traced[keys[si]]
        orient = (getattr(site, "azimuth_deg", 0.0), getattr(site, "downtilt_deg", 0.0), 0.0)
        g_all = np.zeros((nbeam, len(rx)))
        for c0 in range(0, len(rx), chunk):
            sl = slice(c0, c0 + chunk)
            v = P.valid[sl]
            A = P.a[sl]                                                       # (n, p, 2, 2)
            dod = np.where(v[..., None], P.dod[sl], [1.0, 0.0, 0.0])
            if ant is None:
                T = np.zeros(dod.shape[:2] + (2, 1), complex)
                T[..., 0, 0] = 1.0                                            # isotropic, theta polarised
                Tw = T[None]                                                  # (1, n, p, 2, 1)
            else:
                F = _port_response(ant, dod, orient)                         # (n, p, 2, ports)
                if Wm is None:
                    Tw = F[None, ..., :1]
                else:
                    Tw = np.einsum("npjq,bq->bnpj", F, Wm)[..., None]        # (B, n, p, 2, 1)
            E = np.einsum("npij,bnpjk->bnpi", A, Tw)                         # field at the receiver (B, n, p, 2)
            if rx_antenna is not None:
                ft, fp = rx_ant.field_gcs(np.where(v[..., None], P.doa[sl], [1.0, 0.0, 0.0]), (0.0, 0.0, 0.0))
                y = E[..., 0] * ft[..., 0] + E[..., 1] * fp[..., 0]          # (B, n, p)
                y = y[..., None]
            else:
                y = E
            y = np.where(v[None, ..., None], y, 0)
            if coherent:
                ph = np.exp(-2j * np.pi * fc * P.delay[sl])[None, ..., None]
                g = (np.abs((y * ph).sum(2)) ** 2).sum(-1)
            else:
                g = (np.abs(y) ** 2).sum((2, 3))
            g_all[:, sl] = g
        full = np.zeros((nbeam, len(pts)))
        full[:, sel] = g_all
        gain[si, :nbeam] = full.reshape(nbeam, M, K).mean(-1)
    info = dict(n_traces=len(uniq), wavelength=lam, cell_samples=K)
    return RadioMap(surface, sites, float(fc), gain, nb, float(bandwidth), float(noise_figure_db), bool(coherent), info)


def _radio_map_sbr(sites, surface, fc, tracer, precs, rx_antenna, coherent, bandwidth, noise_figure_db,
                   samples, engine):
    from .sbr import sbr_gains
    if coherent:
        raise ValueError("method='sbr' adds ray powers: coherent=True needs method='paths'")
    sc = tracer.scene
    left = [n for n, have in (("trees and weather", sc.volumes), ("round pillars", sc.pillars), ("people", sc.bodies),
                              ("the inside of patterned walls", any(m.surface is not None for m in sc.materials)),
                              ("waves over the terrain", tracer.terrain_waves is not None), ("the map of trees", sc.tree_map is not None),
                              ("waves over several roofs", tracer.roof_waves)) if have]
    if left:
        import warnings
        warnings.warn(f"method='sbr' leaves out {', '.join(left)}: use method='paths'", stacklevel=3)
    S = len(sites)
    acc = [sbr_gains(tracer, site, surface, fc, precoders=w, rx_antenna=rx_antenna, samples=samples, engine=engine)
           for site, w in zip(sites, precs)]
    nb = np.array([len(a) for a in acc], int)
    gain = np.zeros((S, int(nb.max()), surface.n))
    for si, a in enumerate(acc):
        gain[si, :len(a)] = np.where(surface.valid, a, 0.0)
    info = dict(method="sbr", samples=samples, wavelength=wavelength(fc), cell_samples=1)
    return RadioMap(surface, sites, float(fc), gain, nb, float(bandwidth), float(noise_figure_db), False, info)
