"""City pipeline (2.13, started early for the library build): any place on Earth
to a finished, ray-traced scenario file in one call, and batches of cities.

Steps of :func:`city_scenario`:

1. buildings in a square around ``(lat, lon)`` from Overture Maps (default),
   OpenStreetMap or a GeoJSON file;
2. terrain from the Copernicus DEM (optional), with every building put on it;
3. materials: ITU-R P.2040 concrete walls and roofs, glass facades on tall
   buildings (``glass_height``), P.2040 ground;
4. base stations on the tallest roofs, spread apart (farthest-point choice),
   ``mast`` metres above the roof, or on street poles;
5. a regular user grid at ``rx_height`` outside buildings;
6. ray tracing at every carrier (BS to grid and BS to BS) and packaging as a
   :class:`~propagon.atlas.Scenario` with the setup that made it.

:func:`build_cities` runs a list of cities, skips finished files (so an
interrupted batch resumes), and keeps an ``index.json`` with the summary, size
and SHA-256 checksum of every file.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import warnings
from pathlib import Path

import numpy as np

from .format import DeviceSet, Scenario, fc_key, tracer_settings

LIBRARY_CARRIERS = (3.5e9, 7e9, 15e9, 28e9, 60e9, 140e9)

# default tracer for library scenarios
LIBRARY_TRACER = dict(max_depth=2, los=True, reflection=True, diffraction=True, scattering=True,
                      n_rays=20000, wall_model="slab", refraction=False, mixed=False, max_tiles=400,
                      tile_size=4.0, engine="bvh", tiles_per_user=400)

# the same with paths that scatter after other bounces and waves over several roofs. With the trees too (``city_scene(...,
# trees=True)``) it came closest to the measurements in London and Vienna, see docs/model.md.
TOWN_TRACER = dict(LIBRARY_TRACER, scattering_depth=3, scattering_rays=(1_000_000, 4_000), roof_waves=True)

ATTRIBUTION = {
    "overture": "Buildings: Overture Maps Foundation (ODbL 1.0, includes OpenStreetMap contributors)",
    "osm": "Buildings: (c) OpenStreetMap contributors (ODbL 1.0)",
    "dem": "Terrain: Copernicus DEM GLO-30, (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH "
           "2014-2018, provided under COPERNICUS by the European Union and ESA",
}


def bbox_around(lat: float, lon: float, radius_m: float):
    """``(south, west, north, east)`` of the square of half-side ``radius_m``."""
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    return (lat - dlat, lon - dlon, lat + dlat, lon + dlon)


def height_sources(scene) -> dict:
    """Share of the buildings by where their height comes from (``Building.height_source``):
    ``"height"`` or ``"levels"`` of the map, ``"assumed"``, or ``"unknown"``."""
    src = [b.height_source or "unknown" for b in scene.buildings]
    return {k: round(src.count(k) / len(src), 4) for k in sorted(set(src))}


def assign_materials(scene, glass_height: float = 40.0, wall="itu-concrete", roof="itu-concrete",
                     glass="itu-glass"):
    """Concrete walls and roofs; glass facades on buildings at least
    ``glass_height`` metres tall (``None`` for none)."""
    for i, b in enumerate(scene.buildings):
        w = glass if glass_height is not None and b.height >= glass_height else wall
        scene.set_material(i, w, roof_material=roof)
    return scene


def _spread(points, k, weights=None):
    """Farthest-point choice of ``k`` of ``points`` starting at the best weight."""
    pts = np.asarray(points, float)
    if len(pts) <= k:
        return np.arange(len(pts))
    w = np.zeros(len(pts)) if weights is None else np.asarray(weights, float)
    chosen = [int(np.argmax(w))]
    d = np.linalg.norm(pts[:, :2] - pts[chosen[0], :2], axis=1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, np.linalg.norm(pts[:, :2] - pts[j, :2], axis=1))
    return np.array(chosen)


def place_base_stations(scene, n: int = 3, method: str = "roof", mast: float = 3.0, inner: float = 0.6,
                        pole_height: float = 10.0, min_height: float = 6.0, half_size: float | None = None,
                        target_height: float = 30.0):
    """``n`` base-station positions.

    ``"roof"``: roofs at least ``min_height`` tall, closest to ``target_height``,
    whose centre lies in the inner ``inner`` share of the area, spread apart;
    the mast (``mast`` m) stands at the roof corner nearest the area centre.
    ``"pole"``: street-level poles of ``pole_height`` on free ground, spread
    apart. Falls back to poles when there are not enough roofs."""
    lo, hi = scene.bounds()
    c = 0.5 * (lo[:2] + hi[:2])
    hs = half_size or 0.5 * float(np.max(hi[:2] - lo[:2]))
    lim = inner * hs
    terrain = getattr(scene, "terrain", None)
    out = []
    if method == "roof" and scene.n_buildings:
        # roof corners facing the area centre, 1 m in from the edge: a mast in
        # the middle of a large roof would only see the roof (its edges block
        # the street). Mid-rise roofs near ``target_height`` are preferred.
        cand, score = [], []
        for b in scene.buildings:
            fp = b.footprint
            if b.height < min_height or not np.all(np.abs(fp.mean(0) - c) <= lim):
                continue
            k = int(np.argmin(np.linalg.norm(fp - c, axis=1)))
            v = fp[k]
            inward = fp.mean(0) - v
            v = v + inward / max(np.linalg.norm(inward), 1e-9) * min(1.0, 0.25 * np.linalg.norm(inward))
            cand.append([v[0], v[1], b.top + mast])
            score.append(-abs(b.height - target_height))
        if cand:
            cand, score = np.array(cand), np.array(score)
            # stable: roofs of equal height keep the map's order, so every computer picks the same ones
            order = np.argsort(-score, kind="stable")[:max(4 * n, int(0.3 * len(score)))]
            order = order[scene.inside(cand[order]) < 0]              # not where a taller building stands over the roof
            sel = order[_spread(cand[order], n, score[order])]
            out = list(cand[sel])
    if len(out) < n:
        g = np.linspace(-lim, lim, 15)
        X, Y = np.meshgrid(c[0] + g, c[1] + g)
        p = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
        if terrain is not None:
            p[:, 2] = terrain.height(p[:, 0], p[:, 1])
        p[:, 2] += pole_height
        if scene.n_buildings:
            p = p[scene.inside(p - [0, 0, pole_height - 1.0]) < 0]
        d0 = np.linalg.norm(p[:, :2] - c, axis=1)
        sel = _spread(p, n - len(out), -d0)
        out += list(p[sel])
    return np.array(out[:n]).reshape(-1, 3)


def user_grid(scene, half_size: float, spacing: float = 5.0, height: float = 1.5, center=None) -> DeviceSet:
    """Receivers on a square grid (``spacing`` m) at ``height`` above ground,
    outside buildings, as a :class:`DeviceSet` with its grid description."""
    lo, hi = scene.bounds()
    c = 0.5 * (lo[:2] + hi[:2]) if center is None else np.asarray(center, float)[:2]
    n = int(math.floor(half_size / spacing))
    x = c[0] + spacing * np.arange(-n, n + 1)
    y = c[1] + spacing * np.arange(-n, n + 1)
    X, Y = np.meshgrid(x, y)
    p = np.c_[X.ravel(), Y.ravel(), np.full(X.size, float(height))]
    terrain = getattr(scene, "terrain", None)
    if terrain is not None:
        p[:, 2] += terrain.height(p[:, 0], p[:, 1])
    idx = np.arange(len(p))
    if scene.n_buildings:
        keep = scene.inside(p) < 0
        p, idx = p[keep], idx[keep]
    return DeviceSet("grid", p, "grid", grid=dict(x=x.tolist(), y=y.tolist(), z=float(height),
                                                  spacing=float(spacing), shape=[len(y), len(x)], index=idx))


def ground_from_dsm(terrain, footprints, buffer_m: float = 20.0, open_m: float = 300.0, flat_m: float = 6.0):
    """Bare ground from a surface model (the Copernicus DEM includes buildings
    and trees): cells under or within ``buffer_m`` of a building footprint are
    filled from the free ground around them (harmonic fill), then a
    grey-level opening of ``open_m`` removes trees and leftovers. Returns
    ``None`` when the ground varies less than ``flat_m`` (a flat ground plane
    is then exact and cheaper)."""
    from ..scene import points_in_polygon
    from ..terrain import Terrain, morphological_opening
    X, Y = np.meshgrid(terrain.x, terrain.y)
    pts = np.c_[X.ravel(), Y.ravel()]
    mask = np.zeros(len(pts), bool)
    for fp in footprints:
        lo, hi = fp.min(0) - buffer_m, fp.max(0) + buffer_m
        near = np.all((pts >= lo) & (pts <= hi), axis=1)
        if not near.any():
            continue
        q = pts[near]
        inside = points_in_polygon(q, fp)
        if buffer_m > 0 and not inside.all():
            # distance to the polygon edges for points outside
            a, b = fp, np.roll(fp, -1, axis=0)
            ab = b - a
            t = np.clip(np.einsum("qke,ke->qk", q[:, None] - a[None], ab) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
            d = np.linalg.norm(q[:, None] - (a[None] + t[..., None] * ab[None]), axis=2).min(1)
            inside |= d <= buffer_m
        mask[np.nonzero(near)[0][inside]] = True
    z = terrain.z.copy()
    m = mask.reshape(z.shape)
    if m.all():
        return None
    if m.any():
        z[m] = np.median(z[~m])
        for _ in range(300):
            zp = np.pad(z, 1, mode="edge")
            avg = 0.25 * (zp[:-2, 1:-1] + zp[2:, 1:-1] + zp[1:-1, :-2] + zp[1:-1, 2:])
            z[m] = avg[m]
    dx = float(np.mean(np.diff(terrain.x))) if len(terrain.x) > 1 else 10.0
    k = max(1, int(round(open_m / dx)) | 1)
    if k > 1:
        z = morphological_opening(z, k)
    if np.ptp(z) < flat_m:
        return None
    return Terrain(terrain.x, terrain.y, z, origin=terrain.origin, material=terrain.material,
                   elevation_at_origin=terrain.elevation_at_origin,
                   source=terrain.source + " (buildings and trees removed)")


def city_scene(lat: float, lon: float, radius_m: float = 250.0, source: str = "overture", terrain: bool = True,
               geojson=None, glass_height: float | None = 40.0, cache_dir=None, overture_release=None,
               heights=None, trees: bool = False):
    """The :class:`~propagon.scene.Scene` of a square of half-side ``radius_m``
    around ``(lat, lon)`` (origin at the centre) and the attribution list.
    ``heights``: open data sets for the buildings that the map gives no height,
    in order (see :mod:`propagon.atlas.heights`; the libraries use
    :data:`~propagon.atlas.heights.LIBRARY_HEIGHTS`). Without it they stay at
    the importer's 10 m, marked ``"assumed"``. ``trees`` adds the open map of
    tree heights (:meth:`Scene.fetch_tree_map <propagon.scene.Scene.fetch_tree_map>`)."""
    from .. import scene as _scene
    from ..terrain import fetch_dem
    s, w, n, e = bbox_around(lat, lon, radius_m)
    attrib = []
    ter = None
    if terrain:
        try:
            # a wider box, so the opening sees free ground around big buildings
            ter = fetch_dem(*bbox_around(lat, lon, radius_m + 300.0), origin=(lat, lon), spacing=10.0,
                            material="itu-medium-dry-ground")
            attrib.append(ATTRIBUTION["dem"])
        except Exception as exc:  # noqa: BLE001 - keep going on a flat ground
            warnings.warn(f"no terrain for this place ({exc}); using a flat ground")
            ter = None
    box = (-radius_m, -radius_m, radius_m, radius_m)
    if geojson is not None:
        doc = geojson
        build = lambda t: _scene.from_geojson(doc, origin=(lat, lon), bbox=box, terrain=t,  # noqa: E731
                                              ground_material="itu-medium-dry-ground")
    elif source == "overture":
        doc = _scene.fetch_overture(s, w, n, e, release=overture_release, cache_dir=cache_dir)
        build = lambda t: _scene.from_geojson(doc, origin=(lat, lon), bbox=box, terrain=t,  # noqa: E731
                                              ground_material="itu-medium-dry-ground")
        attrib.append(ATTRIBUTION["overture"])
    elif source == "osm":
        files = _scene.osm_tile_files(s, w, n, e, cache_dir=cache_dir)
        build = lambda t: _scene.from_osm(files, origin=(lat, lon), bbox=box, terrain=t,  # noqa: E731
                                          ground_material="itu-medium-dry-ground")
        attrib.append(ATTRIBUTION["osm"])
    else:
        raise ValueError("source is 'overture', 'osm' or a geojson= file")
    sc = build(None)
    if sc.n_buildings == 0:
        raise ValueError(f"no buildings in the {2 * radius_m:.0f} m square around ({lat:.5f}, {lon:.5f}): "
                         "the point is on open land or water; move it onto built-up ground "
                         "(atlas.city.snap_to_buildings)")
    if ter is not None:
        ter = ground_from_dsm(ter, [b.footprint for b in sc.buildings])
        if ter is not None:
            from ..terrain import Terrain
            kx = np.abs(ter.x) <= radius_m + 30.0
            ky = np.abs(ter.y) <= radius_m + 30.0
            ter = Terrain(ter.x[kx], ter.y[ky], ter.z[np.ix_(ky, kx)], origin=ter.origin, material=ter.material,
                          elevation_at_origin=ter.elevation_at_origin, source=ter.source)
            if np.ptp(ter.z) < 6.0:
                ter = None
        if ter is None:
            attrib = [a for a in attrib if a != ATTRIBUTION["dem"]]
        else:
            sc = build(ter)                  # buildings stand on the cleaned ground
            ter.add_to(sc)
    if heights:
        from . import heights as _heights
        _heights.fill_heights(sc, heights, cache_dir=Path(cache_dir) / "heights" if cache_dir else None)
        attrib += _heights.attribution(sc)
    assign_materials(sc, glass_height)        # after the heights: glass goes on the tall buildings
    if trees:
        from ..terrain import TREE_HEIGHTS_ATTRIBUTION
        sc.fetch_tree_map(cache_dir=Path(cache_dir) / "trees" if cache_dir else None, box=box)
        attrib.append(TREE_HEIGHTS_ATTRIBUTION)
    return sc, attrib


def building_centres(lat: float, lon: float, search_m: float = 3000.0, source: str = "overture",
                     cache_dir=None) -> np.ndarray:
    """Local east/north metres ``(N, 2)`` of the centre of every building within
    ``search_m`` of ``(lat, lon)``, from Overture or OpenStreetMap (for
    OpenStreetMap one light query that returns centres only)."""
    from .. import scene as _scene
    pts = []
    if source == "osm":
        r = f"around:{search_m:.0f},{lat:.7f},{lon:.7f}"
        q = f'[out:json][timeout:180];(way["building"]({r});relation["building"]({r}););out center;'
        for el in json.loads(_scene.overpass_post(q)).get("elements", []):
            c = el.get("center")
            if c is not None:
                pts.append((c["lat"], c["lon"]))
    elif source == "overture":
        doc = _scene.fetch_overture(*bbox_around(lat, lon, search_m), cache_dir=cache_dir)
        for f in doc.get("features", []):
            rings = _scene._geojson_rings(f.get("geometry"))
            if rings:
                ring = np.asarray(rings[0], float)                 # (lon, lat) pairs
                pts.append((ring[:, 1].mean(), ring[:, 0].mean()))
    else:
        raise ValueError("source is 'overture' or 'osm'")
    if not pts:
        return np.zeros((0, 2))
    la, lo = np.asarray(pts, float).T
    x, y = _scene.enu_from_latlon(la, lo, (lat, lon))
    return np.column_stack([x, y])


def snap_to_buildings(lat: float, lon: float, radius_m: float = 200.0, search_m: float = 3000.0,
                      source: str = "overture", min_buildings: int = 20, cell_m: float = 25.0,
                      centres=None, cache_dir=None) -> dict:
    """Move a place onto built-up ground.

    Counts the buildings of every square of half side ``radius_m`` whose centre
    lies within ``search_m`` of ``(lat, lon)`` (centres on a ``cell_m`` grid).
    A point whose own square already holds ``min_buildings`` stays. Otherwise,
    among the squares holding at least half the best count (and at least
    ``min_buildings``), the one nearest to the point is taken, and then the square
    with the most buildings within ``radius_m`` of it. ``centres``
    (local metres) skips the download. Returns ``dict(lat, lon, n_buildings,
    n_before, moved_m)``; raises ``ValueError`` when no square is built up."""
    from .. import scene as _scene
    c = building_centres(lat, lon, search_m, source, cache_dir) if centres is None else np.asarray(centres, float)
    c = c.reshape(-1, 2)

    def count(x, y):
        return int(np.sum((np.abs(c[:, 0] - x) <= radius_m) & (np.abs(c[:, 1] - y) <= radius_m)))

    n0 = count(0.0, 0.0)
    if n0 >= min_buildings:
        return dict(lat=float(lat), lon=float(lon), n_buildings=n0, n_before=n0, moved_m=0.0)
    k = max(1, int(round(radius_m / cell_m)))
    half = math.ceil((search_m + radius_m) / cell_m) * cell_m
    edges = np.arange(-half, half + cell_m / 2, cell_m)
    h, _, _ = np.histogram2d(c[:, 0], c[:, 1], bins=[edges, edges]) if len(c) else (
        np.zeros((len(edges) - 1, len(edges) - 1)), None, None)
    S = np.zeros((len(edges), len(edges)))
    S[1:, 1:] = h.cumsum(0).cumsum(1)
    p = np.arange(k, len(edges) - k)
    P, Q = np.meshgrid(p, p, indexing="ij")
    n = S[P + k, Q + k] - S[P - k, Q + k] - S[P + k, Q - k] + S[P - k, Q - k]
    X, Y = edges[P], edges[Q]
    d = np.hypot(X, Y)
    n = np.where(d <= search_m, n, 0)
    best = n.max() if n.size else 0
    if best < min_buildings:
        raise ValueError(f"no square with {min_buildings} buildings within {search_m:.0f} m of "
                         f"({lat:.5f}, {lon:.5f}) (best {int(best)})")
    nf, df, Xf, Yf = n.ravel(), d.ravel(), X.ravel(), Y.ravel()
    ok = np.flatnonzero(nf >= max(min_buildings, 0.5 * best))
    i = ok[np.lexsort((-nf[ok], df[ok]))[0]]             # the nearest well built-up square
    near = np.flatnonzero(np.hypot(Xf - Xf[i], Yf - Yf[i]) <= radius_m)
    i = near[np.lexsort((df[near], -nf[near]))[0]]       # then the fullest square close by
    x, y = float(Xf[i]), float(Yf[i])
    la, lo = _scene.latlon_from_enu(x, y, (lat, lon))
    return dict(lat=round(float(la), 5), lon=round(float(lo), 5), n_buildings=count(x, y), n_before=n0,
                moved_m=round(math.hypot(x, y), 1))


def city_scenario(name: str, lat: float, lon: float, radius_m: float = 250.0, carriers=LIBRARY_CARRIERS,
                  n_bs: int = 3, bs_method: str = "roof", mast: float = 3.0, grid_spacing: float = 5.0,
                  rx_height: float = 1.5, bs_to_bs: bool = True, source: str = "overture", terrain: bool = True,
                  geojson=None, glass_height: float | None = 40.0, tracer: dict | None = None,
                  meta: dict | None = None, out: str | None = None, progress=None, cache_dir=None,
                  scene=None, max_paths: int | None = 32, threshold_db: float | None = None,
                  variants=(), heights=None, trees: bool = False) -> Scenario:
    """Map area to finished scenario in one call (see the module notes).

    ``tracer`` overrides :data:`LIBRARY_TRACER`, for example :data:`TOWN_TRACER`. ``meta`` adds fields such as
    ``city``, ``country``, ``continent``, ``environment``. ``out``: write the
    file there. ``scene``: use this scene instead of fetching one.
    ``max_paths`` (default 32) keeps the strongest paths per link.
    ``variants`` (2.15) adds more receivers and transmitters: ``"drone"``
    (grids at 30, 60 and 120 m), ``"vehicle"`` (a straight drive through the
    area with velocities and times), ``"traffic"`` (moving cars and buses along
    that road, with their Doppler), ``"satellite"`` (LEO satellites at 30, 60 and
    90 degrees elevation to the street grid). ``heights``: open data for the
    buildings without a height in the map, and ``trees``, as in :func:`city_scene`."""
    t0 = time.time()
    attrib = []
    if scene is None:
        scene, attrib = city_scene(lat, lon, radius_m, source, terrain, geojson, glass_height, cache_dir,
                                   heights=heights, trees=trees)
    bs = place_base_stations(scene, n_bs, bs_method, mast, half_size=radius_m)
    grid = user_grid(scene, radius_m, grid_spacing, rx_height, center=(0.0, 0.0))
    settings = dict(LIBRARY_TRACER, **(tracer or {}))
    from ..raytrace import RayTracer
    rt = RayTracer(scene, **settings)
    receivers = {"grid": grid}
    pairs = [("bs", "grid")]
    tx = DeviceSet("bs", bs, "bs")
    if bs_to_bs and len(bs) > 1:
        receivers["bs"] = tx
        pairs.append(("bs", "bs"))
    from . import special
    variants = tuple(variants or ())
    route = None
    if "vehicle" in variants or "traffic" in variants:
        route = special.free_route(scene, radius_m)
        if "vehicle" in variants:
            receivers["route"] = route
            pairs.append(("bs", "route"))
        if "traffic" in variants:
            special.add_traffic(scene, route)
            rt = RayTracer(scene, **settings)          # the scene changed
    if "drone" in variants:
        for k, g in special.aerial_grids(scene, radius_m, spacing=max(grid_spacing, 10.0)).items():
            receivers[k] = g
            pairs.append(("bs", k))
    transmitters = {"bs": tx}
    if "satellite" in variants:
        transmitters["sat"] = special.satellites(lat)
        pairs.append(("sat", "grid"))
    s, w, n, e = bbox_around(lat, lon, radius_m)
    m = dict(meta or {})
    m.setdefault("height_sources", height_sources(scene))
    m.update(origin=[lat, lon], bbox=[s, w, n, e], radius_m=radius_m, attribution=attrib + m.get("attribution", []),
             setup=dict(lat=lat, lon=lon, radius_m=radius_m, carriers=list(np.atleast_1d(carriers).astype(float)),
                        n_bs=n_bs, bs_method=bs_method, mast=mast, grid_spacing=grid_spacing, rx_height=rx_height,
                        bs_to_bs=bs_to_bs, source=source if geojson is None else "geojson", terrain=terrain,
                        glass_height=glass_height, tracer=settings, max_paths=max_paths,
                        threshold_db=threshold_db, variants=list(variants),
                        heights=list(heights) if heights else None, **({"trees": True} if trees else {})))
    from .format import trace_scenario
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*extrapolated.*")
        sc = trace_scenario(name, scene, transmitters, receivers, carriers, tracer=rt, pairs=pairs, meta=m,
                            progress=progress, max_paths=max_paths, threshold_db=threshold_db)
    sc.tracer = tracer_settings(rt)
    sc.meta["trace_seconds"] = round(time.time() - t0, 1)
    if out:
        sc.save(out)
    return sc


#: Fields of a stored scenario's ``meta`` that :func:`remake_scenario` writes again.
_REMAKE_SETS = ("setup", "height_sources", "trace_seconds", "retraced", "remade", "pruning", "attribution")


def remake_scenario(old: Scenario, heights=None, tracer: dict | None = None, cache_dir=None, fetch=None,
                    progress=None, out: str | None = None) -> Scenario:
    """A stored library place made again with the pipeline of this version.

    The buildings keep their footprints, and the terrain and the user grid stay
    as stored. Buildings without a height in the map (``"assumed"``; in files
    made before the heights were recorded, those exactly 10 m high) get one from
    ``heights`` (default :data:`~propagon.atlas.heights.LIBRARY_HEIGHTS`, empty
    for none), the materials are set again (glass on the tall buildings), the
    base stations are placed again on the roofs, and every pair is traced at the
    stored carriers with :data:`LIBRARY_TRACER` (``tracer`` overrides) and the
    stored pruning. ``fetch`` replaces the readers of the data sets (see
    :func:`~propagon.atlas.heights.fill_heights`). ``meta["remade"]`` records
    the version, the height sources and the share of guessed heights before,
    how many buildings each source gave a height and where the base stations
    stood before."""
    from .. import __version__
    from ..raytrace import RayTracer
    from . import heights as _heights
    from .format import trace_scenario
    t0 = time.time()
    setup = dict(old.meta.get("setup") or {})
    missing = [k for k in ("lat", "lon", "radius_m", "n_bs", "bs_method", "mast", "bs_to_bs", "glass_height",
                           "max_paths") if k not in setup]
    if missing:
        raise ValueError(f"{old.name}: the file does not say how it was made ({', '.join(missing)} missing "
                         "from meta['setup'])")
    if setup.get("variants"):
        raise ValueError(f"{old.name}: places with variants ({', '.join(setup['variants'])}) cannot be remade yet")
    if "bs" not in old.tx_sets or "grid" not in old.rx_sets:
        raise ValueError(f"{old.name}: a library place has the transmitters 'bs' and the receivers 'grid'")
    heights = _heights.LIBRARY_HEIGHTS if heights is None else tuple(heights)
    scene = old.scene()
    before = height_sources(scene)
    marked = _heights.mark_assumed(scene)
    assumed = round(sum(b.height_source == "assumed" for b in scene.buildings) / max(scene.n_buildings, 1), 4)
    filled = {}
    if heights:
        filled = _heights.fill_heights(scene, heights, cache_dir=cache_dir, fetch=fetch)
    assign_materials(scene, setup["glass_height"])        # glass goes on the buildings that are tall now
    bs = place_base_stations(scene, int(setup["n_bs"]), setup["bs_method"], setup["mast"],
                             half_size=setup["radius_m"])
    tx = DeviceSet("bs", bs, "bs")
    receivers, pairs = {"grid": old.rx_sets["grid"]}, [("bs", "grid")]
    if setup["bs_to_bs"] and len(bs) > 1:
        receivers["bs"] = tx
        pairs.append(("bs", "bs"))
    settings = dict(LIBRARY_TRACER, **(tracer or {}))
    rt = RayTracer(scene, **settings)
    attrib = list(old.meta.get("attribution", []))
    attrib += [a for a in _heights.attribution(scene) if a not in attrib]
    m = {k: v for k, v in old.meta.items() if k not in _REMAKE_SETS}
    m.update(attribution=attrib, height_sources=height_sources(scene),
             setup=dict(setup, tracer=settings, heights=list(heights) or None),
             remade=dict(by=f"propagon {__version__}", height_sources_before=before, marked_assumed=marked,
                         assumed_before=assumed, heights=filled,
                         bs_before=np.round(old.tx_sets["bs"].positions, 2).tolist()))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*extrapolated.*")
        sc = trace_scenario(old.name, scene, {"bs": tx}, receivers, old.carriers, tracer=rt, pairs=pairs, meta=m,
                            progress=progress, max_paths=setup["max_paths"], threshold_db=setup.get("threshold_db"))
    sc.tracer = tracer_settings(rt)
    sc.meta["trace_seconds"] = round(time.time() - t0, 1)
    if out:
        sc.save(out)
    return sc


def sha256_file(path, chunk: int = 1 << 20) -> str:
    """SHA-256 hex digest of a file, read in chunks of ``chunk`` bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def build_cities(cities, out_dir: str, skip_existing: bool = True, log=print, **kw) -> dict:
    """Build many cities. ``cities``: list of dicts with ``name``, ``lat``,
    ``lon`` and optional ``radius_m``, ``city``, ``country``, ``continent``,
    ``environment`` and any :func:`city_scenario` keyword. Finished files are
    skipped, so a stopped batch resumes. Returns the index (also written to
    ``out_dir/index.json``)."""
    os.makedirs(out_dir, exist_ok=True)
    idx_path = os.path.join(out_dir, "index.json")
    index = json.load(open(idx_path)) if os.path.exists(idx_path) else {"scenarios": {}}
    meta_keys = ("city", "country", "continent", "environment", "region", "population", "notes")
    for c in cities:
        c = dict(c)
        name = c.pop("name")
        path = os.path.join(out_dir, name + ".pgs")
        if skip_existing and os.path.exists(path) and name in index["scenarios"]:
            log(f"[skip] {name}")
            continue
        meta = {k: c.pop(k) for k in meta_keys if k in c}
        lat, lon = c.pop("lat"), c.pop("lon")
        args = dict(kw, **c)
        t0 = time.time()
        log(f"[start] {name} ({lat:.4f}, {lon:.4f})")
        try:
            last = [0.0]

            def prog(i, n, text):
                if time.time() - last[0] > 30 or i == n:
                    last[0] = time.time()
                    log(f"  {name}: {i}/{n} {text} ({time.time() - t0:.0f} s)")
            sc = city_scenario(name, lat, lon, meta=meta, out=path, progress=prog, **args)
        except Exception as exc:  # noqa: BLE001 - one bad city must not stop the batch
            log(f"[fail] {name}: {type(exc).__name__}: {exc}")
            index.setdefault("failed", {})[name] = f"{type(exc).__name__}: {exc}"
            json.dump(index, open(idx_path, "w"), indent=1)
            continue
        s = sc.summary()
        s.update(meta, lat=lat, lon=lon, file=os.path.basename(path), bytes=os.path.getsize(path),
                 sha256=sha256_file(path), seconds=round(time.time() - t0, 1),
                 los_share={fc_key(f): _los_share(sc, f) for f in sc.carriers})
        index["scenarios"][name] = s
        index.get("failed", {}).pop(name, None)
        json.dump(index, open(idx_path, "w"), indent=1, default=float)
        log(f"[done] {name}: {s['n_paths']} paths, {s['bytes'] / 1e6:.1f} MB, {s['seconds']:.0f} s")
    return index


def _los_share(sc, fc):
    try:
        f = sc.link_arrays("bs", "grid", fc)
    except KeyError:
        return None
    n_rx = len(sc.rx_sets["grid"])
    n_tx = len(sc.tx_sets["bs"])
    off = f["offsets"]
    los = np.zeros(n_tx * n_rx, bool)
    k = f["kind"]
    starts = off[:-1]
    has = np.add.reduceat((k == 0).astype(int), starts.clip(max=max(len(k) - 1, 0))) if len(k) else np.zeros(len(starts))
    has = np.where(off[1:] > off[:-1], has, 0)
    los = has > 0
    return float(los.reshape(n_tx, n_rx).any(0).mean())
