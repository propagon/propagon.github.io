"""Terrain from open elevation data (2.0, module 3).

:class:`Terrain` is a regular height grid in the local east-north-up frame of a
:class:`~propagon.scene.Scene`. It can be

* downloaded for any latitude/longitude box with :func:`fetch_dem` from the
  Copernicus DEM (GLO-30, 1 arc-second, about 30 m, or GLO-90) published as
  cloud-optimised GeoTIFFs on AWS Open Data; only the 1024 x 1024 blocks that
  cover the box are read (HTTP range requests) and kept in a disk cache;
* read from any local GeoTIFF in geographic coordinates with :func:`read_geotiff`
  (float32/float64/int16 samples, tiled or striped, uncompressed or DEFLATE with
  horizontal or floating-point predictor);
* built from an array with :class:`Terrain` directly.

``terrain.add_to(scene)`` adds the surface as triangles (material ``ground``) so
that line of sight, the ray tracer (reflections from slopes) and penetration
see hills, and ``from_osm(..., terrain=)`` / ``from_geojson(..., terrain=)`` put
buildings on the ground. Heights are relative to the terrain at the scene
origin (z = 0 there).

The Copernicus DEM is a surface model: it includes buildings and trees.
``fetch_dem(..., remove_objects_m=...)`` applies a morphological opening
(minimum then maximum filter of that width) that strips objects narrower
than the window, a common first approximation of the bare ground.

Data notice (required by the Copernicus DEM licence when results are shown):
``ATTRIBUTION`` - "produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014
and (c) Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by
the European Union and ESA; all rights reserved".
"""
from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .scene import _default_cache, enu_from_latlon, latlon_from_enu

ATTRIBUTION = ("produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and "
               "Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved")

DEM_URLS = {
    "glo30": ("https://copernicus-dem-30m.s3.amazonaws.com", 10),
    "glo90": ("https://copernicus-dem-90m.s3.amazonaws.com", 30),
}


# --------------------------------------------------------------------------- #
# Minimal GeoTIFF reader
# --------------------------------------------------------------------------- #

class _Source:
    """Byte source: local file or HTTP(S) URL with range requests."""

    def __init__(self, src):
        self.src = str(src)
        self.http = self.src.startswith(("http://", "https://"))
        self._fh = None if self.http else open(self.src, "rb")

    def read(self, offset: int, n: int) -> bytes:
        if n <= 0:
            return b""
        if not self.http:
            self._fh.seek(offset)
            return self._fh.read(n)
        import urllib.request

        req = urllib.request.Request(self.src, headers={"Range": f"bytes={offset}-{offset + n - 1}",
                                                        "User-Agent": "propagon"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    def close(self):
        if self._fh:
            self._fh.close()


_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8), 6: ("b", 1), 7: ("B", 1),
          8: ("h", 2), 9: ("i", 4), 10: ("ii", 8), 11: ("f", 4), 12: ("d", 8), 16: ("Q", 8), 17: ("q", 8)}


def _read_ifd(src: _Source):
    head = src.read(0, 16)
    end = {b"II": "<", b"MM": ">"}[head[:2]]
    magic = struct.unpack(end + "H", head[2:4])[0]
    big = magic == 43
    off = struct.unpack(end + "Q", head[8:16])[0] if big else struct.unpack(end + "I", head[4:8])[0]
    nsz, esz, cnt_fmt = (8, 20, "Q") if big else (2, 12, "H")
    n = struct.unpack(end + cnt_fmt, src.read(off, nsz))[0]
    raw = src.read(off + nsz, n * esz)
    tags = {}
    for i in range(n):
        e = raw[i * esz:(i + 1) * esz]
        tag, typ = struct.unpack(end + "HH", e[:4])
        count = struct.unpack(end + ("Q" if big else "I"), e[4:12] if big else e[4:8])[0]
        fmt, size = _TYPES.get(typ, ("B", 1))
        nbytes = count * size
        inline = 8 if big else 4
        data = e[12:20] if big else e[8:12]
        if nbytes > inline:
            ptr = struct.unpack(end + ("Q" if big else "I"), data)[0]
            data = src.read(ptr, nbytes)
        if typ == 2:
            tags[tag] = data[:nbytes].split(b"\0")[0].decode("latin-1")
        else:
            vals = struct.unpack(end + fmt[0] * (count * len(fmt)), data[:nbytes])
            tags[tag] = vals
    return end, tags


def _undo_predictor(buf: bytes, w: int, h: int, dtype: np.dtype, predictor: int, end: str):
    bps = dtype.itemsize
    if predictor == 3:                                 # floating-point predictor (byte planes)
        a = np.frombuffer(buf, np.uint8)[: w * h * bps].reshape(h, w * bps)
        a = np.cumsum(a, axis=1, dtype=np.uint8)
        a = a.reshape(h, bps, w).transpose(0, 2, 1)    # big-endian byte order per sample
        return a.copy().view(">" + dtype.str[1:]).reshape(h, w).astype(dtype.newbyteorder("="))
    arr = np.frombuffer(buf, end + dtype.str[1:])[: w * h].reshape(h, w).astype(dtype.newbyteorder("="))
    if predictor == 2:
        arr = np.cumsum(arr, axis=1, dtype=arr.dtype)
    return arr


def _dtype(tags):
    bits = tags.get(258, (16,))[0]
    fmt = tags.get(339, (1,))[0]
    kind = {1: "u", 2: "i", 3: "f"}[fmt]
    return np.dtype(f"{kind}{bits // 8}")


def geotiff_info(src) -> dict:
    """Size, georeferencing and layout of a GeoTIFF (path or URL)."""
    s = _Source(src)
    try:
        end, tags = _read_ifd(s)
    finally:
        s.close()
    scale = tags.get(33550)
    tie = tags.get(33922)
    if scale is None or tie is None:
        raise ValueError("not a georeferenced GeoTIFF (no ModelPixelScale / ModelTiepoint)")
    nodata = tags.get(42113)
    pixel_is_point = False
    if 34735 in tags:                                   # GeoKeyDirectory: RasterPixelIsPoint
        gk = tags[34735]
        for i in range(4, len(gk), 4):
            if gk[i] == 1025 and gk[i + 3] == 2:
                pixel_is_point = True
    return dict(end=end, tags=tags, width=tags[256][0], height=tags[257][0], dtype=_dtype(tags),
                compression=tags.get(259, (1,))[0], predictor=tags.get(317, (1,))[0],
                tile=(tags[322][0], tags[323][0]) if 322 in tags else None,
                rows_per_strip=tags.get(278, (tags[257][0],))[0],
                dx=scale[0], dy=scale[1], x0=tie[3] - tie[0] * scale[0], y0=tie[4] + tie[1] * scale[1],
                nodata=float(nodata) if nodata not in (None, "") else None, pixel_is_point=pixel_is_point)


def _read_block(s: _Source, info, offset: int, count: int, w: int, h: int):
    raw = s.read(offset, count)
    comp = info["compression"]
    if comp in (8, 32946):
        raw = zlib.decompress(raw)
    elif comp != 1:
        raise NotImplementedError(f"TIFF compression {comp} is not supported (only none and DEFLATE)")
    return _undo_predictor(raw, w, h, info["dtype"], info["predictor"], info["end"])


def read_geotiff(src, south=None, west=None, north=None, east=None, cache_dir=None):
    """Read a window of a GeoTIFF in geographic coordinates (EPSG:4326).

    Returns ``(lat (ny,), lon (nx,), z (ny, nx))`` for pixel centres, north to
    south rows flipped to increasing latitude. Without a box the whole raster is
    read. Blocks are cached as ``.npy`` in ``cache_dir`` when given."""
    info = geotiff_info(src)
    W, H = info["width"], info["height"]
    dx, dy = info["dx"], info["dy"]
    off = 0.0 if info["pixel_is_point"] else 0.5
    lon_c = info["x0"] + (np.arange(W) + off) * dx
    lat_c = info["y0"] - (np.arange(H) + off) * dy
    if south is None:
        c0, c1, r0, r1 = 0, W, 0, H
    else:
        c0 = max(0, int(np.floor((west - info["x0"]) / dx - off)) - 1)
        c1 = min(W, int(np.ceil((east - info["x0"]) / dx - off)) + 2)
        r0 = max(0, int(np.floor((info["y0"] - north) / dy - off)) - 1)
        r1 = min(H, int(np.ceil((info["y0"] - south) / dy - off)) + 2)
        if c1 <= c0 or r1 <= r0:
            raise ValueError("the box does not overlap the raster")
    out = np.empty((r1 - r0, c1 - c0), dtype=float)
    tags = info["tags"]
    cache = Path(cache_dir) if cache_dir else None
    s = _Source(src)
    try:
        if info["tile"]:
            tw, th = info["tile"]
            nx_t = math.ceil(W / tw)
            offsets, counts = tags[324], tags[325]
            for ty in range(r0 // th, (r1 - 1) // th + 1):
                for tx in range(c0 // tw, (c1 - 1) // tw + 1):
                    k = ty * nx_t + tx
                    f = cache / f"{Path(str(src)).stem}_{k}.npy" if cache else None
                    if f is not None and f.exists():
                        blk = np.load(f)
                    else:
                        blk = _read_block(s, info, offsets[k], counts[k], tw, th)
                        if f is not None:
                            cache.mkdir(parents=True, exist_ok=True)
                            np.save(f, blk)
                    ya, yb = max(r0, ty * th), min(r1, (ty + 1) * th)
                    xa, xb = max(c0, tx * tw), min(c1, (tx + 1) * tw)
                    out[ya - r0:yb - r0, xa - c0:xb - c0] = blk[ya - ty * th:yb - ty * th, xa - tx * tw:xb - tx * tw]
        else:
            rps = info["rows_per_strip"]
            offsets, counts = tags[273], tags[279]
            for k in range(r0 // rps, (r1 - 1) // rps + 1):
                h = min(rps, H - k * rps)
                blk = _read_block(s, info, offsets[k], counts[k], W, h)
                ya, yb = max(r0, k * rps), min(r1, k * rps + h)
                out[ya - r0:yb - r0] = blk[ya - k * rps:yb - k * rps, c0:c1]
    finally:
        s.close()
    if info["nodata"] is not None:
        out[out == info["nodata"]] = np.nan
    lat, lon = lat_c[r0:r1], lon_c[c0:c1]
    return lat[::-1].copy(), lon.copy(), out[::-1].copy()


# --------------------------------------------------------------------------- #
# Terrain
# --------------------------------------------------------------------------- #

def _sliding(a, k, fn, axis):
    if k <= 1:
        return a
    pad = k // 2
    ap = np.pad(a, [(pad, pad) if i == axis else (0, 0) for i in range(a.ndim)], mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(ap, k, axis=axis)
    return fn(win, axis=-1)


def morphological_opening(z, k: int):
    """Grey-level opening (minimum then maximum filter, square window of ``k`` cells)."""
    e = _sliding(_sliding(z, k, np.min, 0), k, np.min, 1)
    return _sliding(_sliding(e, k, np.max, 0), k, np.max, 1)


@dataclass
class Terrain:
    """Heights ``z (ny, nx)`` in metres on the grid ``x (nx,)`` east, ``y (ny,)``
    north (local metres, increasing). ``origin`` (lat, lon) ties it to a scene;
    ``z`` is relative to the ground at the origin."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    origin: tuple | None = None
    material: str = "medium-dry-ground"
    elevation_at_origin: float = 0.0
    source: str = ""

    def __post_init__(self):
        self.x = np.asarray(self.x, float)
        self.y = np.asarray(self.y, float)
        self.z = np.asarray(self.z, float)
        if self.z.shape != (len(self.y), len(self.x)):
            raise ValueError("z must have shape (len(y), len(x))")
        if np.isnan(self.z).any():
            self.z = np.where(np.isnan(self.z), np.nanmin(self.z) if np.isfinite(self.z).any() else 0.0, self.z)

    def height(self, x, y):
        """Bilinear terrain height at local points (clamped at the edges)."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        fx = np.clip(np.interp(x, self.x, np.arange(len(self.x))), 0, len(self.x) - 1 - 1e-9)
        fy = np.clip(np.interp(y, self.y, np.arange(len(self.y))), 0, len(self.y) - 1 - 1e-9)
        i, j = np.floor(fy).astype(int), np.floor(fx).astype(int)
        i1, j1 = np.minimum(i + 1, len(self.y) - 1), np.minimum(j + 1, len(self.x) - 1)
        ty, tx = fy - i, fx - j
        z = self.z
        return ((1 - ty) * ((1 - tx) * z[i, j] + tx * z[i, j1]) + ty * ((1 - tx) * z[i1, j] + tx * z[i1, j1]))

    def mesh(self, step: int = 1):
        """Vertices ``(V, 3)`` and triangle faces ``(F, 3)`` of the surface."""
        xs, ys = self.x[::step], self.y[::step]
        zz = self.z[::step, ::step]
        X, Y = np.meshgrid(xs, ys)
        V = np.c_[X.ravel(), Y.ravel(), zz.ravel()]
        ny, nx = zz.shape
        idx = np.arange(ny * nx).reshape(ny, nx)
        a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
        c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
        F = np.r_[np.c_[a, b, d], np.c_[a, d, c]]
        return V, F

    def add_to(self, scene, step: int = 1, group_size: int = 64):
        """Add the surface to ``scene`` as ground triangles and attach it as
        ``scene.terrain`` (the ray tracer then uses it instead of the flat ground)."""
        V, F = self.mesh(step)
        scene.add_mesh(V, F, material=self.material, group_size=group_size)
        scene.terrain = self
        scene.ground_z = float(np.min(self.z)) - 1.0     # flat ground plane below everything
        return scene

    def profile(self, a, b, n: int = 200):
        """Distance (m) and terrain height along the horizontal line ``a -> b``."""
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        t = np.linspace(0, 1, n)
        p = a[None] + t[:, None] * (b - a)[None]
        return t * np.linalg.norm(b - a), self.height(p[:, 0], p[:, 1])

    @property
    def resolution(self):
        return float(np.mean(np.diff(self.x))), float(np.mean(np.diff(self.y)))

    def to_dict(self):
        return dict(x=self.x, y=self.y, z=self.z, origin=self.origin, elevation_at_origin=self.elevation_at_origin)


def terrain_from_latlon(lat, lon, z, origin=None, spacing: float | None = None, material="medium-dry-ground",
                        source: str = "") -> Terrain:
    """Resample a geographic height grid ``z (len(lat), len(lon))`` onto a local
    metric grid around ``origin`` (default: centre) with ``spacing`` metres
    (default: the native spacing)."""
    lat, lon, z = np.asarray(lat, float), np.asarray(lon, float), np.asarray(z, float)
    if origin is None:
        origin = (float(lat.mean()), float(lon.mean()))
    xe, yn = enu_from_latlon(np.array([lat[0], lat[-1]]), np.array([lon[0], lon[-1]]), origin)
    if spacing is None:
        spacing = min(abs(xe[1] - xe[0]) / max(len(lon) - 1, 1), abs(yn[1] - yn[0]) / max(len(lat) - 1, 1))
    x = np.arange(np.ceil(min(xe) / spacing), np.floor(max(xe) / spacing) + 1) * spacing
    y = np.arange(np.ceil(min(yn) / spacing), np.floor(max(yn) / spacing) + 1) * spacing
    X, Y = np.meshgrid(x, y)
    la, lo = latlon_from_enu(X, Y, origin)
    fi = np.interp(la, lat, np.arange(len(lat)))
    fj = np.interp(lo, lon, np.arange(len(lon)))
    i, j = np.clip(np.floor(fi).astype(int), 0, len(lat) - 2), np.clip(np.floor(fj).astype(int), 0, len(lon) - 2)
    ti, tj = fi - i, fj - j
    zz = ((1 - ti) * ((1 - tj) * z[i, j] + tj * z[i, j + 1]) + ti * ((1 - tj) * z[i + 1, j] + tj * z[i + 1, j + 1]))
    t = Terrain(x, y, zz, origin=tuple(origin), material=material, source=source)
    z0 = float(t.height(0.0, 0.0))
    t.z = t.z - z0
    t.elevation_at_origin = z0
    return t


def dem_tiles(south, west, north, east, source="glo30"):
    """Copernicus DEM tile URLs (one per 1 x 1 degree cell) covering a box."""
    base, res = DEM_URLS[source]
    out = []
    for la in range(math.floor(south), math.ceil(north)):
        for lo in range(math.floor(west), math.ceil(east)):
            ns = f"{'N' if la >= 0 else 'S'}{abs(la):02d}_00"
            ew = f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00"
            name = f"Copernicus_DSM_COG_{res}_{ns}_{ew}_DEM"
            out.append(((la, lo), f"{base}/{name}/{name}.tif"))
    return out


def fetch_dem(south: float, west: float, north: float, east: float, source: str = "glo30",
              origin=None, spacing: float | None = None, remove_objects_m: float = 0.0,
              cache_dir: str | None = None, material: str = "medium-dry-ground") -> Terrain:
    """Terrain for any lat/lon box from the Copernicus DEM on AWS Open Data.

    ``source`` ``"glo30"`` (1 arc-second) or ``"glo90"`` (3 arc-seconds). Only
    the GeoTIFF blocks that cover the box are downloaded and they are cached
    in ``cache_dir`` (default ``~/.cache/propagon/dem``). Ocean cells without a
    tile are 0 m. ``remove_objects_m`` > 0 strips buildings and trees narrower
    than that width (morphological opening) from this surface model. Show
    :data:`ATTRIBUTION` with results."""
    cache = Path(cache_dir) if cache_dir else _default_cache("dem")
    lat_all, lon_all, parts = None, None, []
    rows = {}
    for (la, lo), url in dem_tiles(south, west, north, east, source):
        s, n = max(south, la), min(north, la + 1)
        w, e = max(west, lo), min(east, lo + 1)
        try:
            lat, lon, z = read_geotiff(url, s, w, n, e, cache_dir=cache)
        except Exception as exc:          # noqa: BLE001 - missing ocean tiles answer 403/404
            if "403" in str(exc) or "404" in str(exc):
                continue
            raise
        rows.setdefault(la, []).append((lo, lat, lon, z))
    if not rows:
        raise ValueError("no DEM tiles for this box (open ocean?)")
    strips = []
    for la in sorted(rows):
        parts = sorted(rows[la], key=lambda r: r[0])
        lat = parts[0][1]
        lon = np.concatenate([p[2] for p in parts])
        z = np.concatenate([p[3][:, : len(p[2])] for p in parts], axis=1)
        strips.append((lat, lon, z))
    lon_all = strips[0][1]
    lat_all = np.concatenate([s[0] for s in strips])
    z_all = np.concatenate([s[2][:, : len(lon_all)] for s in strips], axis=0)
    if remove_objects_m > 0:
        cell = 30.0 if source == "glo30" else 90.0
        k = max(1, int(round(remove_objects_m / cell)) | 1)
        z_all = morphological_opening(z_all, k)
    return terrain_from_latlon(lat_all, lon_all, z_all, origin=origin, spacing=spacing, material=material,
                               source=f"Copernicus DEM {source.upper()}")


# --------------------------------------------------------------------------- #
# Terrain diffraction: ITU-R P.526-16 Sec. 4.5.1 (Bullington)
# --------------------------------------------------------------------------- #

def bullington_loss_db(d_km, h_m, hts: float, hrs: float, fc: float, k_factor: float = 4.0 / 3.0):
    """Diffraction loss (dB) over a terrain profile, ITU-R P.526-16 eqs. (49)-(57).

    ``d_km`` (n,) distances from the transmitter (first point 0, last the
    receiver), ``h_m`` (n,) terrain heights, ``hts`` / ``hrs`` antenna heights
    above the same datum (m), ``fc`` [Hz]. Effective Earth radius
    ``k_factor * 6371 km``. Returns ``L_b`` of eq. (57) (the Bullington part
    of the complete method of Sec. 4.5; the smooth-Earth correction of
    Sec. 4.5.2 is not applied)."""
    from .mesh import knife_edge_loss_db

    d_km = np.asarray(d_km, float)
    h = np.asarray(h_m, float)
    lam = 299792458.0 / fc
    d = d_km[-1]
    if len(d_km) < 3 or d <= 0:
        return 0.0
    di, hi = d_km[1:-1], h[1:-1]
    Ce = 1.0 / (k_factor * 6371.0)
    hc = hi + 500 * Ce * di * (d - di)
    stim = np.max((hc - hts) / di)                                       # (49)
    str_ = (hrs - hts) / d                                               # (50)
    if stim < str_:                                                      # LoS, (51)-(52)
        nu = np.max((hc - (hts * (d - di) + hrs * di) / d) * np.sqrt(0.002 * d / (lam * di * (d - di))))
    else:                                                                # trans-horizon, (53)-(56)
        srim = np.max((hc - hrs) / (d - di))
        db = (hrs - hts + srim * d) / (stim + srim)
        nu = (hts + stim * db - (hts * (d - db) + hrs * db) / d) * np.sqrt(0.002 * d / (lam * db * (d - db)))
    luc = float(knife_edge_loss_db(nu))
    return luc + (1 - np.exp(-luc / 6)) * (10 + 0.02 * d)                # (57)


def terrain_loss_map(terrain: Terrain, tx, x, y, z_rx: float = 1.5, fc: float = 3.5e9,
                     n_profile: int = 128, k_factor: float = 4.0 / 3.0):
    """Bullington terrain-diffraction loss (dB) from ``tx`` (x, y, height above
    terrain) to every point of the grid ``x`` by ``y`` at ``z_rx`` above terrain."""
    tx = np.asarray(tx, float)
    X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
    h_tx = float(terrain.height(tx[0], tx[1])) + tx[2]
    out = np.zeros(X.shape)
    t = np.linspace(0, 1, n_profile)
    for idx in np.ndindex(X.shape):
        px, py = X[idx], Y[idx]
        L = math.hypot(px - tx[0], py - tx[1])
        if L < 1.0:
            continue
        prof = terrain.height(tx[0] + t * (px - tx[0]), tx[1] + t * (py - tx[1]))
        out[idx] = bullington_loss_db(t * L / 1000.0, prof, h_tx, prof[-1] + z_rx, fc, k_factor)
    return out
