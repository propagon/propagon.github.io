"""Satellite channels of real cities: the sky over a place, traced once.

A satellite is so far away that its wave reaches a few city blocks as a plane
wave. Two satellites in the same direction then give the same paths between the
buildings, whatever their orbit: only the distance, the delay and the Doppler
shift differ, and these follow from geometry. :func:`city_sky` therefore traces
a place once from directions all over the sky, and :class:`Sky` puts any
satellite into it: a pass, a whole constellation, a geostationary satellite or a
high-altitude platform, without tracing again.

A sky file is a Propagon scenario file (:mod:`propagon.atlas.format`) with

* the transmitter set ``"sky"``: one satellite per direction, at 600 km;
* the receiver set ``"street"``: users outdoors around the centre of the place.
  The buildings go on well beyond them, as a low satellite is shadowed by
  buildings a few streets away;
* the paths of every direction and user at 2, 20 and 30 GHz (the S band and the
  two directions of the Ka band);
* the array ``sky/skyline``: how high the buildings reach (degrees) for every user
  in each of 360 azimuths, so line of sight is exact for every direction and not
  only for the traced ones.

>>> from propagon import atlas, Constellation
>>> sky = atlas.Sky.open("havana-sky.pgs")
>>> con = atlas.example_constellation("leo-550")
>>> f = sky.fly(con, 2e9, times=range(0, 600))     # the highest satellite, every second for ten minutes
>>> f.gain_db.shape, f.los.mean(), f.doppler_hz    # (users, times)
>>> ch = f.paths(120).to_channel(rx_array=...)     # the paths of all users after 120 s

Azimuths run counter-clockwise from east, as in :mod:`propagon.orbit`. The stored
paths are clear sky without the air; :meth:`Sky.fly` adds the gas loss (ITU-R P.676).
Not included: trees, vehicles and people, rain and clouds, the ionosphere, and users indoors.
"""
from __future__ import annotations

import dataclasses
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from .format import DeviceSet, Scenario, load, trace_scenario

SKY_CARRIERS = (2e9, 20e9, 30e9)
SKY_ELEVATIONS = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0)
SKY_ALTITUDE_KM = 600.0
SKYLINE = "sky/skyline"

#: Example constellations: altitude (km), inclination (deg), planes, satellites per plane, phasing, spread of the planes (deg).
#: The first two are the main shells of Starlink's first generation and of Amazon Kuiper as filed with the FCC; ``"leo-1200"``
#: is a near-polar one like OneWeb's. The phasings are choices of this module: an example, not the satellites of today.
CONSTELLATIONS = {"leo-550": (550.0, 53.0, 72, 22, 39, 360.0), "leo-630": (630.0, 51.9, 34, 34, 17, 360.0),
                  "leo-1200": (1200.0, 87.9, 12, 49, 6, 180.0)}


def example_constellation(name: str = "leo-550", epoch="2027-01-01T00:00:00Z"):
    """One of :data:`CONSTELLATIONS` as a :class:`~propagon.orbit.Constellation`, for passes that look real."""
    from ..orbit import Constellation
    if name not in CONSTELLATIONS:
        raise ValueError(f"one of {', '.join(CONSTELLATIONS)}")
    alt, inc, planes, per, phasing, spread = CONSTELLATIONS[name]
    return Constellation.walker_delta(alt * 1e3, inc, planes, per, phasing, raan_spread=spread, epoch=epoch)


def _toward(azimuth_deg, elevation_deg):
    """Unit vectors towards ``(azimuth, elevation)`` in degrees, east-north-up."""
    a, e = np.broadcast_arrays(np.radians(azimuth_deg), np.radians(elevation_deg))
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def sky_directions(elevations=SKY_ELEVATIONS, n_azimuth: int = 24, zenith: bool = True):
    """``(azimuth, elevation)`` in degrees of the directions to trace: ``n_azimuth`` near the horizon and fewer higher up, where
    they lie closer together (at least 6), so that neighbours are about ``360 / n_azimuth`` degrees apart; and the zenith."""
    az, el = [], []
    for e in np.asarray(elevations, float).ravel():
        n = min(n_azimuth, max(6, int(np.ceil(n_azimuth * np.cos(np.radians(e)) - 1e-9))))
        az.append(np.arange(n) * 360.0 / n)
        el.append(np.full(n, e))
    if zenith:
        az.append([0.0]), el.append([90.0])
    return np.concatenate(az), np.concatenate(el)


def sky_satellites(azimuth, elevation, altitude_km: float = SKY_ALTITUDE_KM, name: str = "sky") -> DeviceSet:
    """One satellite at ``altitude_km`` in every direction, seen from the centre of the place (spherical Earth)."""
    from ..scenarios.tr38811 import slant_range
    az, el = np.broadcast_arrays(np.asarray(azimuth, float), np.asarray(elevation, float))
    pos = _toward(az, el) * np.asarray(slant_range(el, altitude_km * 1e3))[:, None]
    return DeviceSet(name, pos, "satellite", info=dict(altitude_km=float(altitude_km), azimuth=az.tolist(), elevation=el.tolist()))


def skyline(tracer, users, n_azimuth: int = 360, resolution: float = 0.1, reach: float = 5000.0) -> np.ndarray:
    """The highest elevation (degrees) at which something stands in the way, for every user and azimuth, ``(users, n_azimuth)``;
    0 where the view is free down to the horizon. ``tracer``: a :class:`~propagon.RayTracer`."""
    tracer.update()
    users = np.atleast_2d(np.asarray(users, float))
    az = np.arange(n_azimuth) * 360.0 / n_azimuth
    U, A = (x.ravel() for x in np.meshgrid(np.arange(len(users)), az, indexing="ij"))

    def shut(sel, el):
        a = users[U[sel]]
        return tracer._blocked(a, a + reach * _toward(A[sel], el))
    top = np.zeros(len(U))
    todo = np.arange(len(U))
    step = 5.0
    for el in np.arange(90.0 - step, 0.0, -step):         # from the top down: the first elevation that is blocked
        hit = shut(todo, np.full(len(todo), el))
        top[todo[hit]] = el
        todo = todo[~hit]
        if not len(todo):
            break
    lo, hi = top.copy(), top + step                       # blocked at lo (or the horizon), free at hi
    while np.max(hi - lo) > resolution:
        mid = 0.5 * (lo + hi)
        b = shut(np.arange(len(U)), mid)
        lo, hi = np.where(b, mid, lo), np.where(b, hi, mid)
    return np.where(lo > 0, 0.5 * (lo + hi), 0.0).reshape(len(users), n_azimuth).astype(np.float32)


def street_users(scene, radius_m: float = 100.0, n: int = 120, height: float = 1.5, spacing: float = 4.0, seed: int = 0) -> DeviceSet:
    """Up to ``n`` users outdoors within ``radius_m`` of the centre, drawn from a grid."""
    from .city import user_grid
    g = user_grid(scene, radius_m, spacing, height, center=(0.0, 0.0))
    p = g.positions[np.hypot(g.positions[:, 0], g.positions[:, 1]) <= radius_m]
    if not len(p):
        raise ValueError(f"no free ground within {radius_m:g} m of the centre")
    if len(p) > n:
        p = p[np.sort(np.random.default_rng(seed).choice(len(p), n, replace=False))]
    return DeviceSet("street", p, "ue", info=dict(radius_m=radius_m, height=height))


def city_sky(name: str, lat: float, lon: float, *, reach_m: float = 400.0, radius_m: float = 100.0, n_users: int = 120,
             carriers=SKY_CARRIERS, elevations=SKY_ELEVATIONS, n_azimuth: int = 24, heights="library", glass_height: float = 40.0,
             tracer: dict | None = None, max_paths: int = 10, threshold_db: float = 30.0, scene=None, attribution=(), meta=None,
             cache_dir=None, seed: int = 0, progress=None, out=None) -> Scenario:
    """Trace the sky over a place (see the module notes) and return it as a :class:`~propagon.atlas.Scenario`.

    The scene is a square of half side ``reach_m`` with its terrain and real building heights where open data
    has them (``heights``, as in :func:`~propagon.atlas.city_scene`), and the users stand within ``radius_m`` of its
    centre. ``scene`` takes a scene of your own. Each link keeps its ``max_paths`` strongest paths within ``threshold_db``
    of the strongest one, with the power of the scattered paths left out put on those that stay."""
    from ..raytrace import RayTracer
    from .city import LIBRARY_TRACER, bbox_around, city_scene, height_sources
    from .heights import LIBRARY_HEIGHTS
    t0 = time.time()
    heights = LIBRARY_HEIGHTS if heights == "library" else heights
    attribution = list(attribution)
    if scene is None:
        scene, attribution = city_scene(lat, lon, reach_m, heights=heights, glass_height=glass_height, cache_dir=cache_dir)
    box = [-radius_m - 120.0, -radius_m - 120.0, radius_m + 120.0, radius_m + 120.0]     # diffuse scattering from farther away is lost in the rest
    settings = dict(LIBRARY_TRACER, **dict(dict(n_rays=200_000, tiles_per_user=200, scattering_box=box), **(tracer or {})))
    rt = RayTracer(scene, **settings)
    users = street_users(scene, radius_m, n_users, seed=seed)
    sats = sky_satellites(*sky_directions(elevations, n_azimuth))
    s, w, n, e = bbox_around(lat, lon, reach_m)
    m = dict(meta or {}, kind="satellite", origin=[lat, lon], bbox=[s, w, n, e], radius_m=radius_m, attribution=attribution,
             height_sources=height_sources(scene),
             setup=dict(kind="sky", lat=lat, lon=lon, reach_m=reach_m, radius_m=radius_m, n_users=n_users, carriers=[float(c) for c in carriers],
                        elevations=[float(x) for x in elevations], n_azimuth=n_azimuth, heights=list(heights) if heights else None,
                        glass_height=glass_height, tracer=settings, max_paths=max_paths, threshold_db=threshold_db, seed=seed))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*extrapolated.*")
        sc = trace_scenario(name, scene, {"sky": sats}, {"street": users}, carriers, tracer=rt, meta=m, max_paths=max_paths,
                            threshold_db=threshold_db, progress=progress)
    sc._arrays[SKYLINE] = skyline(rt, users.positions)
    sc.meta["trace_seconds"] = round(time.time() - t0, 1)
    if out:
        sc.save(out)
    return sc


class Sky:
    """A sky file, ready for any satellite. ``Sky(scenario)`` or ``Sky.open(name or path)``."""

    def __init__(self, scenario: Scenario):
        if "sky" not in scenario.tx_sets or SKYLINE not in scenario._names():
            raise ValueError(f"{scenario.name} is not a sky file (see propagon.atlas.city_sky)")
        self.scenario = scenario
        self.sky, self.street = scenario.tx_sets["sky"], scenario.rx_sets["street"]
        self.azimuth, self.elevation = (np.array(self.sky.info[k], float) for k in ("azimuth", "elevation"))
        self.skyline = scenario.array(SKYLINE).astype(float)
        self.lat, self.lon = scenario.meta["origin"][:2]
        self._rest = {}

    @classmethod
    def open(cls, path, **kw) -> "Sky":
        return cls(load(path, **kw))

    def __repr__(self):
        return (f"Sky({self.scenario.name!r}, {len(self.sky)} directions, {len(self.street)} users, "
                f"{[c / 1e9 for c in self.scenario.carriers]} GHz)")

    @property
    def carriers(self) -> list:
        return self.scenario.carriers

    def los(self, azimuth, elevation) -> np.ndarray:
        """Whether each user sees a satellite at ``azimuth``, ``elevation`` (degrees, scalars or ``(T,)``): ``(users, T)``."""
        az, el = np.broadcast_arrays(np.atleast_1d(np.asarray(azimuth, float)), np.asarray(elevation, float))
        n = self.skyline.shape[1]
        return el[None] > self.skyline[:, np.round(az * n / 360.0).astype(int) % n]

    def _fc(self, fc):
        return float(self.scenario._link("sky", "street", fc)["fc"])

    def _others(self, fc):
        """Per direction and user: the power of all paths but the line of sight, relative to free space, and the first two
        moments of their extra delay weighted with it, ``(D, U)`` each; and whether the traced link has a line of sight."""
        fc = self._fc(fc)
        if fc not in self._rest:
            f = self.scenario.link_arrays("sky", "street", fc)
            D, U = len(self.sky), len(self.street)
            link = np.repeat(np.arange(D * U), np.diff(f["offsets"]))
            dist = np.linalg.norm(self.sky.positions[:, None] - self.street.positions[None], axis=-1).ravel()
            pw = 0.5 * np.sum(np.abs(f["a"]) ** 2, (1, 2)) * (4 * np.pi * dist[link] * fc / SPEED_OF_LIGHT) ** 2
            extra = np.maximum(f["delay"] - dist[link] / SPEED_OF_LIGHT, 0.0)
            direct = f["kind"] == 0
            pw = np.where(direct, 0.0, pw)
            tot, m1, m2 = (np.bincount(link, pw * extra ** k, D * U).reshape(D, U) for k in range(3))
            self._rest[fc] = tot, m1, m2, np.bincount(link, direct, D * U).reshape(D, U) > 0
        return self._rest[fc]

    def nearest(self, azimuth, elevation, los=None) -> np.ndarray:
        """The traced direction that stands for each satellite direction and user, ``(users, T)``: the closest one
        where the user has the same line of sight (or none), if there is one less than 20 degrees further away."""
        az, el = np.broadcast_arrays(np.atleast_1d(np.asarray(azimuth, float)), np.asarray(elevation, float))
        apart = np.degrees(np.arccos(np.clip(_toward(az, el) @ _toward(self.azimuth, self.elevation).T, -1.0, 1.0)))     # (T, D)
        los = self.los(az, el) if los is None else np.asarray(los, bool)
        seen = self.los(self.azimuth, self.elevation)                                   # (U, D)
        out = np.empty((len(self.street), len(az)), int)
        for u in range(len(out)):
            out[u] = np.argmin(apart + 20.0 * (seen[u][None] != los[u][:, None]), axis=1)
        return out

    def view(self, satellites, times=0.0, min_elevation_deg: float = 10.0) -> dict:
        """The serving satellite over time: the highest one of a :class:`~propagon.orbit.Constellation` at ``times`` (seconds after
        its epoch, or UTC times), ``dict(index, position (T, 3), velocity (T, 3), azimuth, elevation, times)`` in local metres."""
        t = np.atleast_1d(times)
        v = satellites.ue_perspective(self.lat, self.lon, 0.0, t, min_elevation_deg)
        el = np.where(v["visible"], v["elevation"], -np.inf)
        k = np.argmax(el, 0)
        j = np.arange(el.shape[1])
        return dict(index=np.where(np.isfinite(el[k, j]), k, -1), position=v["enu"][k, j], velocity=v["velocity"][k, j],
                    azimuth=v["azimuth"][k, j], elevation=v["elevation"][k, j], times=v["times"])

    def fly(self, satellites, fc: float, times=0.0, min_elevation_deg: float = 10.0, gas: bool = True, user_velocity=(0.0, 0.0, 0.0)):
        """The channels of all users while satellites pass, as a :class:`Flight`.

        ``satellites``: a :class:`~propagon.orbit.Constellation` (the highest satellite above ``min_elevation_deg`` serves), or a
        ``dict(position=(T, 3), velocity=(T, 3))`` in local metres east, north and up of the centre of the place, for one satellite
        or platform. ``fc``: one of the traced carriers. ``gas``: add the loss in the air. ``user_velocity``: m/s, for the Doppler shift
        (the users stay where they are)."""
        fc = self._fc(fc)
        if isinstance(satellites, dict):
            pos = np.atleast_2d(np.asarray(satellites["position"], float))
            r = np.linalg.norm(pos, axis=1)
            t = np.atleast_1d(np.asarray(times, float))
            v = dict(position=pos, velocity=np.broadcast_to(np.asarray(satellites.get("velocity", (0, 0, 0)), float), pos.shape),
                     elevation=np.degrees(np.arcsin(pos[:, 2] / r)), azimuth=np.degrees(np.arctan2(pos[:, 1], pos[:, 0])),
                     times=t if len(t) == len(pos) else np.arange(len(pos), dtype=float))
            v["index"] = np.where(v["elevation"] >= min_elevation_deg, 0, -1)
        else:
            v = self.view(satellites, times, min_elevation_deg)
        up = v["index"] >= 0
        el = np.maximum(v["elevation"], 1.0)
        los = self.los(v["azimuth"], v["elevation"]) & up
        near = self.nearest(v["azimuth"], v["elevation"], los)
        away = self.street.positions[:, None] - v["position"][None]                    # (U, T, 3) from the satellite to the user
        dist = np.linalg.norm(away, axis=-1)
        air = np.zeros(len(up))
        if gas:
            from ..absorption import slant_path_loss_db
            air = np.asarray(slant_path_loss_db(fc / 1e9, el))
        u = np.arange(len(dist))[:, None]
        tot, m1, m2 = (x[near, u] for x in self._others(fc)[:3])
        power = los + tot
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = 10 * np.log10(power) - 20 * np.log10(4 * np.pi * dist * fc / SPEED_OF_LIGHT) - air
            spread = np.where(power > 0, np.sqrt(np.maximum(m2 / power - (m1 / power) ** 2, 0.0)), np.nan)
            k = np.where(los, 10 * np.log10(1.0 / tot), -np.inf)
        ko = away / dist[..., None]
        uv = np.asarray(user_velocity, float)
        dop = fc / SPEED_OF_LIGHT * (np.sum(v["velocity"][None] * ko, -1) - ko @ uv)
        gain, dop = np.where(up, gain, -np.inf), np.where(up, dop, np.nan)
        return Flight(self, fc, v["times"], v["index"], v["azimuth"], v["elevation"], v["position"], v["velocity"], los, gain,
                      dist / SPEED_OF_LIGHT, dop, spread, k, near, air, uv)

    def statistics(self, fc: float) -> list:
        """Per traced elevation, over all azimuths and users: share of line of sight and the loss in excess of free space
        (dB, without the air) of all users and of those without line of sight, 10, 50 and 90 % points."""
        tot, _, _, los = self._others(fc)
        out = []
        for e in np.unique(self.elevation):
            w = self.elevation == e
            with np.errstate(divide="ignore"):
                x = -10 * np.log10(los[w] + tot[w])
            hid = x[~los[w]]
            pct = lambda y: [round(float(np.percentile(np.minimum(y, 99.0), q)), 1) for q in (10, 50, 90)] if len(y) else None  # noqa: E731
            out.append(dict(elevation=float(e), los=round(float(los[w].mean()), 4), excess_db=pct(x.ravel()), blocked_excess_db=pct(hid)))
        return out


@dataclass
class Flight:
    """What the users of a :class:`Sky` receive from the serving satellite over time. Arrays are ``(users, times)`` or ``(times,)``.

    ``gain_db``: path gain with isotropic antennas (powers of all paths added, both polarizations averaged); ``los``; ``delay_s`` of the
    straight way; ``doppler_hz``; ``delay_spread_s``; ``k_factor_db``: line of sight over all other paths; ``satellite``: index of the
    serving satellite (-1: none in view, gain ``-inf``); ``air_db``: gas loss, part of ``gain_db``. :meth:`paths` gives the full paths."""

    sky: Sky = field(repr=False)
    fc: float
    times: np.ndarray = field(repr=False)
    satellite: np.ndarray = field(repr=False)
    azimuth: np.ndarray = field(repr=False)
    elevation: np.ndarray = field(repr=False)
    position: np.ndarray = field(repr=False)
    velocity: np.ndarray = field(repr=False)
    los: np.ndarray = field(repr=False)
    gain_db: np.ndarray = field(repr=False)
    delay_s: np.ndarray = field(repr=False)
    doppler_hz: np.ndarray = field(repr=False)
    delay_spread_s: np.ndarray = field(repr=False)
    k_factor_db: np.ndarray = field(repr=False)
    direction: np.ndarray = field(repr=False)
    air_db: np.ndarray = field(repr=False)
    user_velocity: np.ndarray = field(repr=False)

    def handovers(self) -> int:
        """How often the serving satellite changes to another one."""
        s = self.satellite
        return int(np.sum((s[1:] != s[:-1]) & (s[1:] >= 0) & (s[:-1] >= 0)))

    def paths(self, t: int):
        """The paths of all users at time index ``t``, as a :class:`propagon.raytrace.Paths` (``to_channel`` applies antenna arrays).

        The paths around the buildings are those of the traced direction, moved to the distance of this satellite; the
        line of sight is exact. The gas loss is in the amplitudes."""
        from ..raytrace import KIND_LOS
        sky, sc = self.sky, self.sky.scenario
        rx = sky.street.positions
        if self.satellite[t] < 0:
            raise ValueError(f"no satellite in view at time index {t}")
        parts, order = [], []
        for d in np.unique(self.direction[:, t]):
            who = np.flatnonzero(self.direction[:, t] == d)
            parts.append(sc.paths("sky", "street", self.fc, int(d), who))
            order.append(who)
        width = 1 + max(p.a.shape[1] for p in parts)
        first = parts[0]
        kw = {}
        for f in dataclasses.fields(first):                       # one table for all users; slot 0 is kept for the line of sight
            x = getattr(first, f.name)
            if not isinstance(x, np.ndarray) or x.ndim < 2 or f.name in ("rx", "rx_velocity"):
                continue
            fill = {"valid": False, "kind": -1, "faces": -1, "points": np.nan}.get(f.name, 0)
            y = np.full((len(rx), width) + x.shape[2:], fill, x.dtype)
            for p, who in zip(parts, order):
                v = getattr(p, f.name)
                y[who, 1:1 + v.shape[1]] = v
            kw[f.name] = y
        old = np.linalg.norm(sky.sky.positions[self.direction[:, t]] - rx, axis=1)
        away = rx - self.position[t]
        dist = np.linalg.norm(away, axis=1)
        k = away / dist[:, None]
        loss = 10 ** (-self.air_db[t] / 20)
        kw["valid"] &= kw["kind"] != KIND_LOS
        kw["a"] = kw["a"] * (old / dist)[:, None, None, None] * loss
        kw["delay"] = kw["delay"] + ((dist - old) / SPEED_OF_LIGHT)[:, None]
        kw["dod"] = np.where(kw["valid"][..., None], k[:, None], kw["dod"])
        see = self.los[:, t]
        lam = SPEED_OF_LIGHT / self.fc
        kw["a"][:, 0] = (lam / (4 * np.pi * dist) * loss)[:, None, None] * np.diag([1.0, -1.0])
        kw["delay"][:, 0], kw["dod"][:, 0], kw["doa"][:, 0] = dist / SPEED_OF_LIGHT, k, -k
        kw["kind"][:, 0], kw["order"][:, 0], kw["valid"][:, 0] = KIND_LOS, 0, see
        kw["doppler"] = np.where(kw["valid"], self.fc / SPEED_OF_LIGHT * (kw["dod"] @ self.velocity[t] + kw["doa"] @ self.user_velocity), 0.0)
        return dataclasses.replace(first, tx=self.position[t], rx=rx, fc=self.fc, info={"from_sky": sc.name}, tx_velocity=self.velocity[t],
                                   rx_velocity=np.broadcast_to(self.user_velocity, rx.shape).copy(), **kw)
