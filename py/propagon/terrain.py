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
* read for the Moon and Mars with :func:`propagon.planets.fetch_heights`;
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
import re
import struct
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .scene import _default_cache, _read_url, enu_from_latlon, latlon_from_enu

ATTRIBUTION = ("produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and "
               "Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved")

DEM_URLS = {
    "glo30": ("https://copernicus-dem-30m.s3.amazonaws.com", 10),
    "glo90": ("https://copernicus-dem-90m.s3.amazonaws.com", 30),
}


# --------------------------------------------------------------------------- #
# Minimal GeoTIFF reader
# --------------------------------------------------------------------------- #

def http_errors():
    from http.client import HTTPException
    return HTTPException


class _Source:
    """Byte source: local file or HTTP(S) URL with range requests."""

    def __init__(self, src):
        self.src = str(src)
        self.http = self.src.startswith(("http://", "https://"))
        self._fh = None if self.http else open(self.src, "rb")
        self._local, self._open = threading.local(), []

    def _connection(self):
        """A connection of this thread that stays open for the next request."""
        import http.client
        import urllib.request
        from urllib.parse import urlsplit
        c = getattr(self._local, "connection", None)
        if c is None:
            u = urlsplit(self.src)
            secure = u.scheme == "https"
            kind = http.client.HTTPSConnection if secure else http.client.HTTPConnection
            proxy = None if urllib.request.proxy_bypass(u.hostname) else urllib.request.getproxies().get(u.scheme)
            if proxy:
                v = urlsplit(proxy if "//" in proxy else "//" + proxy)
                if not secure or v.username or v.scheme == "https":
                    return None                                # leave these to urllib
                c = kind(v.hostname, v.port or 80, timeout=60)
                c.set_tunnel(u.hostname, u.port or 443)
            else:
                c = kind(u.hostname, u.port, timeout=60)
            self._local.connection = c
            self._open.append(c)
        return c

    def read_piece(self, offset: int, n: int) -> bytes:
        """:meth:`read` for many small pieces: the connection stays open (8.0)."""
        if self.http and n > 0:
            from urllib.parse import urlsplit
            u = urlsplit(self.src)
            for _ in range(2):                                 # a server may have closed the connection meanwhile
                c = self._connection()
                if c is None:
                    break
                try:
                    c.request("GET", u.path + ("?" + u.query if u.query else ""),
                              headers={"Range": f"bytes={offset}-{offset + n - 1}", "User-Agent": "propagon"})
                    r = c.getresponse()
                    data = r.read()
                    if r.status == 206 and len(data) == n:
                        return data
                except (OSError, http_errors()):
                    pass
                c.close()
                self._local.connection = None
        return self.read(offset, n)

    def read(self, offset: int, n: int) -> bytes:
        if n <= 0:
            return b""
        if not self.http:
            self._fh.seek(offset)
            return self._fh.read(n)
        import urllib.request

        req = urllib.request.Request(self.src, headers={"Range": f"bytes={offset}-{offset + n - 1}",
                                                        "User-Agent": "propagon"})
        return _read_url(req)

    def close(self):
        if self._fh:
            self._fh.close()
        for c in self._open:
            c.close()


_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8), 6: ("b", 1), 7: ("B", 1),
          8: ("h", 2), 9: ("i", 4), 10: ("ii", 8), 11: ("f", 4), 12: ("d", 8), 16: ("Q", 8), 17: ("q", 8)}


def _read_ifd(src: _Source, at=None):
    """Tags of the first image of a TIFF, or of the one at ``at = (byte order, big, offset)``, and ``at`` of the next (``None``: last)."""
    if at is None:
        head = src.read(0, 16)
        end = {b"II": "<", b"MM": ">"}[head[:2]]
        big = struct.unpack(end + "H", head[2:4])[0] == 43
        off = struct.unpack(end + "Q", head[8:16])[0] if big else struct.unpack(end + "I", head[4:8])[0]
    else:
        end, big, off = at
    nsz, esz, cnt_fmt = (8, 20, "Q") if big else (2, 12, "H")
    n = struct.unpack(end + cnt_fmt, src.read(off, nsz))[0]
    raw = src.read(off + nsz, n * esz + (8 if big else 4))
    after = struct.unpack(end + ("Q" if big else "I"), raw[n * esz:])[0]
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
    return end, tags, (end, big, after) if after else None


def _undo_predictor(buf: bytes, w: int, h: int, dtype: np.dtype, predictor: int, end: str):
    bps = dtype.itemsize
    if predictor == 3:                                 # floating-point predictor (byte planes)
        a = np.frombuffer(buf, np.uint8)[: w * h * bps].reshape(h, w * bps)
        a = np.cumsum(a, axis=1, dtype=np.uint8)
        a = a.reshape(h, bps, w).transpose(0, 2, 1)    # big-endian byte order per sample
        return a.copy().view(">" + dtype.str[1:]).reshape(h, w).astype(dtype.newbyteorder("="))
    if predictor == 2:                                 # differences of whole samples, also for floating point
        whole = np.dtype(f"u{bps}")
        arr = np.frombuffer(buf, end + whole.str[1:])[: w * h].reshape(h, w).astype(whole)
        return np.cumsum(arr, axis=1, dtype=whole).view(dtype.newbyteorder("="))
    return np.frombuffer(buf, end + dtype.str[1:])[: w * h].reshape(h, w).astype(dtype.newbyteorder("="))


def _dtype(tags):
    bits = tags.get(258, (16,))[0]
    fmt = tags.get(339, (1,))[0]
    kind = {1: "u", 2: "i", 3: "f"}[fmt]
    return np.dtype(f"{kind}{bits // 8}")


def geotiff_info(src) -> dict:
    """Size, georeferencing and layout of a GeoTIFF (path or URL)."""
    s = _Source(src)
    try:
        end, tags, after = _read_ifd(s)
    finally:
        s.close()
    scale = tags.get(33550)
    tie = tags.get(33922)
    if scale is None or tie is None:
        raise ValueError("not a georeferenced GeoTIFF (no ModelPixelScale / ModelTiepoint)")
    nodata = tags.get(42113)
    keys, gk = {}, tags.get(34735, ())                  # GeoKeyDirectory
    for i in range(4, len(gk) - 3, 4):
        if gk[i + 1] == 0:
            keys[gk[i]] = gk[i + 3]
        elif gk[i + 1] == 34736:
            keys[gk[i]] = tags[34736][gk[i + 3]]
    pixel_is_point = keys.get(1025) == 2                # RasterPixelIsPoint
    item = dict(re.findall(r'<Item name="(SCALE|OFFSET)"[^>]*>([^<]+)<', tags.get(42112) or ""))      # GDAL's metadata
    metres = math.radians(float(keys.get(2057, 6378137.0))) if keys.get(1024) == 2 else 1.0      # length of a unit of the map
    return dict(end=end, metres=metres, dx=scale[0], dy=scale[1], x0=tie[3] - tie[0] * scale[0], y0=tie[4] + tie[1] * scale[1],
                nodata=float(nodata) if nodata not in (None, "") else None, pixel_is_point=pixel_is_point,
                keys=keys, z_scale=float(item.get("SCALE", 1)), z_offset=float(item.get("OFFSET", 0)), copy="", after=after, copies=[], **_layout(tags))


def _layout(tags):
    """Size and storage of one image of a TIFF."""
    return dict(tags=tags, width=tags[256][0], height=tags[257][0], dtype=_dtype(tags), compression=tags.get(259, (1,))[0],
                predictor=tags.get(317, (1,))[0], tile=(tags[322][0], tags[323][0]) if 322 in tags else None,
                rows_per_strip=tags.get(278, (tags[257][0],))[0])


def coarser_copy(src, info: dict, spacing: float | None) -> dict:
    """Many map files hold smaller copies of the map. This returns the layout of
    the smallest one whose pixels are not larger than ``spacing``. In a file
    without copies and compression it returns the layout of every n-th row."""
    spacing = (spacing or 0.0) / info["metres"]
    if spacing < 1.9 * info["dy"]:
        return info
    copies, s, half = info["copies"], None, 0.5 if info["pixel_is_point"] else 0.0
    try:
        while info["after"] and (not copies or copies[-1]["dx"] <= spacing):
            s = s or _Source(src)
            _, tags, info["after"] = _read_ifd(s, info["after"])
            if tags.get(254, (0,))[0] & 1:                                             # a copy at reduced size, not a mask
                q = _layout(tags)
                dx, dy = info["dx"] * info["width"] / q["width"], info["dy"] * info["height"] / q["height"]
                copies.append(dict(info, **q, dx=dx, dy=dy, x0=info["x0"] + half * (dx - info["dx"]), y0=info["y0"] - half * (dy - info["dy"]),
                                   copy=f"{q['width']}px_", after=None, copies=[]))
    finally:
        if s is not None:
            s.close()
    if not copies and not info["tile"] and info["compression"] == 1 and info["predictor"] == 1:
        m, off = int(spacing / info["dy"] + 1e-6), 0.5 - half
        r, rps = np.arange(m // 2, info["height"], m), info["rows_per_strip"]
        row = info["width"] * info["dtype"].itemsize
        at = np.asarray(info["tags"][273], np.int64)[r // rps] + (r % rps) * row
        return dict(info, tags={**info["tags"], 273: at, 279: np.full(len(r), row)}, height=len(r), rows_per_strip=1, dy=m * info["dy"],
                    y0=info["y0"] + info["dy"] * (off * (m - 1) - m // 2), copy=f"every{m}_", after=None, copies=[])
    return max((c for c in copies if c["dx"] <= 1.001 * spacing), key=lambda c: c["dx"], default=info)


def _read_block(s: _Source, info, offset: int, count: int, w: int, h: int):
    raw = s.read(offset, count)
    comp = info["compression"]
    if comp in (8, 32946):
        raw = zlib.decompress(raw)
    elif comp != 1:
        raise NotImplementedError(f"TIFF compression {comp} is not supported (only none and DEFLATE)")
    return _undo_predictor(raw, w, h, info["dtype"], info["predictor"], info["end"])


def read_window(src, r0: int, r1: int, c0: int, c1: int, info=None, cache_dir=None, threads: int = 16, spans=None,
                band: int = 0):
    """Samples of rows ``r0`` to ``r1`` and columns ``c0`` to ``c1`` (ends not
    included) as floats, NaN without data. What was read is kept in ``cache_dir``. Of
    uncompressed strips only the columns needed are read, on several connections.
    ``spans (rows, 2)``: read only these columns of each row, for a line across a
    large map; the rest stays NaN. ``band``: which band of a tiled file that keeps
    its bands one after another (PlanarConfiguration 2), counted from 0."""
    info = info or geotiff_info(src)
    W, H, tags = info["width"], info["height"], info["tags"]
    if not (0 <= r0 < r1 <= H and 0 <= c0 < c1 <= W):
        raise ValueError("the window is outside the raster")
    bands = tags.get(277, (1,))[0]
    if not 0 <= band < bands:
        raise ValueError(f"band {band} of a file with {bands}")
    if bands > 1 and (tags.get(284, (1,))[0] != 2 or not info["tile"]):
        raise NotImplementedError("files with several bands are read only when tiled with the bands one after another")
    out = np.full((r1 - r0, c1 - c0), np.nan, dtype=float if spans is None else np.float32)
    spans = np.tile([c0, c1], (r1 - r0, 1)) if spans is None else np.asarray(spans, int)
    cache = Path(cache_dir) if cache_dir else None
    s = _Source(src)

    def touched(ty, tx):                               # does any row of this tile need its columns?
        a, b = max(r0, ty * th) - r0, min(r1, (ty + 1) * th) - r0
        return bool(np.any((spans[a:b, 0] < (tx + 1) * tw) & (spans[a:b, 1] > tx * tw) & (spans[a:b, 1] > spans[a:b, 0])))

    def kept(name, read):
        f = cache / f"{Path(str(src)).stem}_{info.get('copy', '')}{name}.npy" if cache else None
        if f is not None and f.exists():
            return np.load(f)
        block = read()
        if f is not None:
            cache.mkdir(parents=True, exist_ok=True)
            np.save(f, block)
        return block

    def run(jobs):
        if s.http and threads > 1 and len(jobs) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(threads) as pool:
                for done in [pool.submit(*job) for job in jobs]:
                    done.result()
        else:
            for job in jobs:
                job[0](*job[1:])
    try:
        jobs = []
        if info["tile"]:
            tw, th = info["tile"]
            nx_t = math.ceil(W / tw)
            offsets, counts = tags[324], tags[325]
            first = band * nx_t * math.ceil(H / th)            # the tiles of band 0 come first, then band 1, ...

            def tile(ty, tx):
                k = first + ty * nx_t + tx
                blk = kept(k, lambda: _read_block(s, info, offsets[k], counts[k], tw, th))
                ya, yb = max(r0, ty * th), min(r1, (ty + 1) * th)
                xa, xb = max(c0, tx * tw), min(c1, (tx + 1) * tw)
                out[ya - r0:yb - r0, xa - c0:xb - c0] = blk[ya - ty * th:yb - ty * th, xa - tx * tw:xb - tx * tw]
            jobs = [(tile, ty, tx) for ty in range(r0 // th, (r1 - 1) // th + 1) for tx in range(c0 // tw, (c1 - 1) // tw + 1)
                    if touched(ty, tx)]
        else:
            rps, offsets, counts = info["rows_per_strip"], tags[273], tags[279]
            if info["compression"] == 1 and info["predictor"] == 1:
                size, kind = info["dtype"].itemsize, info["end"] + info["dtype"].str[1:]
                use = np.nonzero(spans[:, 1] > spans[:, 0])[0]
                ends = np.r_[0, np.cumsum(spans[use, 1] - spans[use, 0])]

                def rows():
                    line = np.empty(ends[-1], kind)

                    def row(n):
                        r, a = r0 + use[n], spans[use[n], 0]
                        at = offsets[r // rps] + ((r % rps) * W + a) * size
                        line[ends[n]:ends[n + 1]] = np.frombuffer(s.read_piece(int(at), int(ends[n + 1] - ends[n]) * size), kind)
                    run([(row, n) for n in range(len(use))])
                    return line
                line = kept(f"rows_{zlib.crc32(np.r_[r0, spans.ravel()].astype('<i8').tobytes()):08x}", rows)
                for n, i in enumerate(use):
                    out[i, spans[i, 0] - c0:spans[i, 1] - c0] = line[ends[n]:ends[n + 1]]
            else:
                def strip(k):
                    h = min(rps, H - k * rps)
                    blk = kept(k, lambda: _read_block(s, info, offsets[k], counts[k], W, h))
                    ya, yb = max(r0, k * rps), min(r1, k * rps + h)
                    out[ya - r0:yb - r0] = blk[ya - k * rps:yb - k * rps, c0:c1]
                jobs = [(strip, k) for k in range(r0 // rps, (r1 - 1) // rps + 1)]
        run(jobs)
    finally:
        s.close()
    if info["nodata"] is not None:
        out[np.isclose(out, info["nodata"], rtol=1e-6, atol=0)] = np.nan
    return out * info["z_scale"] + info["z_offset"]


def _cubic(t):
    """Weights of the four samples around a place, ``t`` after the second (Keys' cubic convolution)."""
    return np.stack([((-0.5 * t + 1) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1, ((-1.5 * t + 2) * t + 0.5) * t, (0.5 * t - 0.5) * t * t])


def goes_around(info: dict) -> tuple:
    """Whether a projected GeoTIFF covers every longitude, so that its last column meets its first one, and
    whether it does so from pole to pole."""
    p = MapProjection(info)
    around = p.kind == "equirectangular" and abs(2 * math.pi * p.radius * math.cos(p.lat0) / info["dx"] - info["width"]) < 1.5
    return around, around and abs(math.pi * p.radius / info["dy"] - info["height"]) < 1.5


def _without_spikes(z, i, j, pitch, limit):
    """Samples ``z[i, j]`` of a height map, where a single wrong one, more than ``limit`` m above or below the ground around it on all sides, gets the median of that
    ground. ``pitch``: per row, the columns that are as far apart as two rows, many near the poles of a map in degrees. Such rows hold stripes of single laser
    tracks: where ``pitch`` is above 2, each sample becomes the mean of nine over that distance."""
    k = pitch[i]
    half = np.where(k > 2, k // 2, 0)
    c = j + np.rint(np.linspace(-1, 1, 9)[:, None] * half).astype(int) if half.any() else j[None]
    i, k = np.broadcast_to(i, c.shape), np.broadcast_to(k, c.shape)

    def at(a, b, i=i, c=c, k=k):                                                          # a rows down and b row distances to the right
        y, x = i + a, c + b * k
        ok = (y >= 0) & (y < z.shape[0]) & (x >= 0) & (x < z.shape[1])
        return np.where(ok, z[np.where(ok, y, 0), np.where(ok, x, 0)], np.nan)
    out = at(0, 0)
    with np.errstate(invalid="ignore"):
        odd = np.logical_or.reduce([np.abs(out - at(a, b)) > limit / 2 for a, b in ((0, -1), (0, 1), (-1, 0), (1, 0))])
        if odd.any():
            v, sides = out[odd], ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))
            rings = [np.array([at(a * n, b * n, i[odd], c[odd], k[odd]) for a, b in sides]) for n in (1, 2)]
            near, far = (np.where(np.isfinite(q).sum(0) > 4, np.ma.median(np.ma.masked_invalid(q), 0).filled(np.nan), np.nan) for q in rings)
            wrong = (np.abs(v - near) > limit) | (np.abs(v - far) > 1.5 * limit)
            out[odd] = np.where(wrong, np.where(np.isfinite(far), far, near), v)
    ok = np.isfinite(out)
    return np.where(ok[len(out) // 2], np.where(ok, out, 0).sum(0) / np.maximum(ok.sum(0), 1), np.nan)


def sample_map(src, lat, lon, info=None, cache_dir=None, spacing: float | None = None, spikes: float | None = None):
    """Heights of a projected GeoTIFF (path or URL) at any places, by cubic
    interpolation. Only the parts of the file around the places are read, from a
    smaller copy of the map in the file if samples every ``spacing`` m are enough.
    ``spikes``: single samples more than this many metres above or below the ground around them are
    wrong and get the median of that ground. Near the poles of a map in degrees, samples closer together
    along a row than the rows are also averaged."""
    info = coarser_copy(src, info or geotiff_info(src), spacing)
    lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
    x, y = MapProjection(info).to_map(lat.ravel(), lon.ravel())
    off, W = 0.0 if info["pixel_is_point"] else 0.5, info["width"]
    c, r = (x - info["x0"]) / info["dx"] - off, (info["y0"] - y) / info["dy"] - off
    around, poles = goes_around(info)
    if around:                                             # the map of a whole world has no edge in the east or west
        c = c % W
        if c.max() - c.min() > W / 2:
            c = np.where(c < W / 2, c + W, c)
        c = c + W * (c.min() < 1)
    if poles:
        r = np.clip(r, 1, info["height"] - 3)
    j, i = np.floor(c).astype(int) - 1, np.floor(r).astype(int) - 1
    if j.min() < 0 or i.min() < 0 or (j.max() + 4 > W and not around) or i.max() + 4 > info["height"]:
        raise ValueError("a place is outside the map")
    r0, r1, c0, c1 = i.min(), i.max() + 4, j.min(), j.max() + 4
    if (r1 - r0) * (c1 - c0) > 1.2e8:
        raise ValueError("this area has too many samples; use a coarser map or a smaller area")
    spans = np.tile([c1, c0], (r1 - r0, 1))
    for m in range(4):
        np.minimum.at(spans[:, 0], i + m - r0, j)
        np.maximum.at(spans[:, 1], i + m - r0, j + 4)
    if spikes:                                             # with the ground around
        a, b, p = max(r0 - 2, 0), min(r1 + 2, info["height"]), MapProjection(info)
        pitch = np.ones(b - a, int)
        if p.kind == "equirectangular":                    # there, columns come closer together towards the poles
            down = np.cos(np.radians(np.clip(p.to_latlon(np.zeros(b - a), info["y0"] - (np.arange(a, b) + off) * info["dy"])[0], -90, 90)))
            pitch = np.clip(np.rint(abs(info["dy"] / info["dx"]) * math.cos(p.lat0) / np.maximum(down, 1e-9)), 1, max(W // 16, 1)).astype(int)
        spans = np.pad(spans, ((r0 - a, b - r1), (0, 0)), "edge") + 3 * pitch[:, None] * np.array([-1, 1])
        for m in range(2):                                 # a row needs what its neighbours need
            wide = np.pad(spans, ((1, 1), (0, 0)), "edge")
            spans = np.stack([np.minimum(np.minimum(wide[:-2, 0], wide[1:-1, 0]), wide[2:, 0]), np.maximum(np.maximum(wide[:-2, 1], wide[1:-1, 1]), wide[2:, 1])], 1)
        r0, r1, c0, c1 = a, b, int(spans[:, 0].min()), int(spans[:, 1].max())
        if not around:
            c0, c1 = max(c0, 0), min(c1, W)
            spans = np.clip(spans, c0, c1)
    # columns beyond the last one come again from the first one
    z = np.concatenate([read_window(src, r0, r1, max(c0 - q, 0), min(c1 - q, W), info, cache_dir, spans=np.clip(spans - q, max(c0 - q, 0), min(c1 - q, W)))
                        for q in range(c0 // W * W, c1, W)], 1)
    if spikes:
        need = np.zeros(z.shape, bool)
        for m in range(16):
            need[i - r0 + m // 4, j - c0 + m % 4] = True
        y, x = np.nonzero(need)
        z[y, x] = np.concatenate([_without_spikes(z, y[n:n + 200_000], x[n:n + 200_000], pitch, spikes) for n in range(0, len(y), 200_000)])

    wr, wc = _cubic(r - i - 1), _cubic(c - j - 1)
    out = sum(wr[a] * wc[b] * z[i - r0 + a, j - c0 + b] for a in range(4) for b in range(4))
    return out.reshape(lat.shape)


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
    out = read_window(src, r0, r1, c0, c1, info, cache_dir)
    lat, lon = lat_c[r0:r1], lon_c[c0:c1]
    return lat[::-1].copy(), lon.copy(), out[::-1].copy()


class MapProjection:
    """Map coordinates of a GeoTIFF on a sphere, as used for the Moon and Mars:
    metres (equirectangular, polar stereographic or transverse Mercator), or degrees."""

    def __init__(self, info: dict):
        k = info["keys"]
        if k.get(1024) == 2:                                                               # latitude and longitude
            k = {3075: 17, 2057: math.degrees(1.0)}
        self.kind = {17: "equirectangular", 15: "polar", 1: "mercator"}.get(k.get(3075))
        if self.kind is None or 2057 not in k:
            raise NotImplementedError("map projection not supported (equirectangular, polar stereographic and transverse Mercator are)")
        self.radius = float(k[2057])
        self.lat0 = math.radians(k.get(3078, 0.0) if self.kind == "equirectangular" else k.get(3081, 0.0))
        self.lon0 = math.radians(k.get(3088, k.get(3095, k.get(3080, 0.0))))
        self.scale, self.east, self.north = k.get(3092, 1.0), k.get(3082, 0.0), k.get(3083, 0.0)

    def to_map(self, lat, lon):
        """Latitude and longitude in degrees to map coordinates."""
        la, lo, R = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float)) - self.lon0, self.radius
        lo = (lo + np.pi) % (2 * np.pi) - np.pi
        if self.kind == "equirectangular":
            x, y = R * lo * math.cos(self.lat0), R * la
        elif self.kind == "polar":
            s = math.copysign(1, self.lat0)
            r = 2 * R * self.scale * np.tan(np.pi / 4 - s * la / 2)
            x, y = r * np.sin(lo), -s * r * np.cos(lo)
        else:
            x = R * self.scale * np.arctanh(np.cos(la) * np.sin(lo))
            y = R * self.scale * (np.arctan2(np.tan(la), np.cos(lo)) - self.lat0)
        return x + self.east, y + self.north

    def to_latlon(self, x, y):
        x, y, R = np.asarray(x, float) - self.east, np.asarray(y, float) - self.north, self.radius
        if self.kind == "equirectangular":
            la, lo = y / R, x / (R * math.cos(self.lat0))
        elif self.kind == "polar":
            s = math.copysign(1, self.lat0)
            la, lo = s * (np.pi / 2 - 2 * np.arctan(np.hypot(x, y) / (2 * R * self.scale))), np.arctan2(x, -s * y)
        else:
            u, v = x / (R * self.scale), y / (R * self.scale) + self.lat0
            la, lo = np.arcsin(np.sin(v) / np.cosh(u)), np.arctan2(np.sinh(u), np.cos(v))
        return np.degrees(la), (np.degrees(lo + self.lon0) + 180) % 360 - 180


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
    ``z`` is relative to the ground at the origin. ``radius``: (8.0) set when ``z``
    counts from the level surface of a round planet of that radius in m; ``None``
    when ``x``, ``y``, ``z`` are plain straight coordinates. ``curve``: then the radius
    of the world under the origin, which hides satellites that have set."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    origin: tuple | None = None
    material: str = "medium-dry-ground"
    elevation_at_origin: float = 0.0
    source: str = ""
    radius: float | None = None
    curve: float | None = None

    def __post_init__(self):
        self.x = np.asarray(self.x, float)
        self.y = np.asarray(self.y, float)
        self.z = np.asarray(self.z, float)
        if self.z.shape != (len(self.y), len(self.x)):
            raise ValueError("z must have shape (len(y), len(x))")
        if np.isnan(self.z).any():
            self.z = np.where(np.isnan(self.z), np.nanmin(self.z) if np.isfinite(self.z).any() else 0.0, self.z)

    def height(self, x, y, smooth: bool = False):
        """Terrain height at local points (clamped at the edges): bilinear, as the
        triangles of a scene, or with ``smooth=True`` cubic, without kinks (8.0)."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        fx = np.clip(np.interp(x, self.x, np.arange(len(self.x))), 0, len(self.x) - 1 - 1e-9)
        fy = np.clip(np.interp(y, self.y, np.arange(len(self.y))), 0, len(self.y) - 1 - 1e-9)
        i, j = np.floor(fy).astype(int), np.floor(fx).astype(int)
        i1, j1 = np.minimum(i + 1, len(self.y) - 1), np.minimum(j + 1, len(self.x) - 1)
        ty, tx = fy - i, fx - j
        z = self.z
        if smooth:
            rows, cols = (np.clip(np.stack([q - 1, q, q + 1, q + 2]), 0, n - 1) for q, n in ((i, len(self.y)), (j, len(self.x))))
            wy, wx = _cubic(ty), _cubic(tx)
            return sum(wy[a] * wx[b] * z[rows[a], cols[b]] for a in range(4) for b in range(4))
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

    def add_to(self, scene, step: int = 1, group_size: int = 64, mesh: bool = True):
        """Add the surface to ``scene`` as ground triangles and attach it as
        ``scene.terrain`` (the ray tracer then uses it instead of the flat ground).
        ``mesh=False`` (8.0) leaves out the triangles: enough for
        ``RayTracer(scene, terrain_waves=True)`` where nothing but the ground reflects."""
        if mesh:
            V, F = self.mesh(step)
            before = len(scene._blocks)
            scene.add_mesh(V, F, material=self.material, group_size=group_size)
            for b in scene._blocks[before:]:
                b["terrain"] = True
        else:
            scene._mat(self.material)
            scene._touch()
        scene.terrain, scene.terrain_mesh = self, mesh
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


TREE_HEIGHTS_URL = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm"
TREE_HEIGHTS_ATTRIBUTION = ("Tree heights: High Resolution Canopy Height Maps (c) Meta and World Resources Institute, CC BY 4.0, "
                            "source imagery (c) 2016-2020 Maxar")


def _web_mercator(lat, lon):
    R = 6378137.0
    return R * np.radians(lon), R * np.arcsinh(np.tan(np.radians(lat)))


def fetch_tree_heights(lat, lon, cache_dir: str | None = None, url: str = TREE_HEIGHTS_URL) -> np.ndarray:
    """Height in m of the trees at places given by latitude and longitude, anywhere on Earth (0: no trees).

    From the open map of Meta and the World Resources Institute (Tolan et al., Remote Sens. Environ. 300, 2024), which has
    a point about every metre, read from satellite pictures of 2009 to 2020 with a typical error of 3 m. Meant for the
    places along a link (:func:`propagon.fullwave.cover_from_heights`): 10 km take some 10 MB. Show
    :data:`TREE_HEIGHTS_ATTRIBUTION` with results."""
    lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
    x, y = _web_mercator(lat.ravel(), lon.ravel())
    side = math.pi * 6378137.0
    tx, ty = (np.clip(np.floor((side + s * v) / (2 * side) * 512).astype(int), 0, 511) for s, v in ((1, x), (-1, y)))
    out = np.zeros(lat.size)
    cache = Path(cache_dir) if cache_dir else _default_cache("trees")
    for a, b in sorted(set(zip(tx.tolist(), ty.tolist()))):
        here = np.flatnonzero((tx == a) & (ty == b))
        key = "".join(str((a >> i & 1) + 2 * (b >> i & 1)) for i in range(8, -1, -1))              # the tile's quadkey, level 9
        kept = cache / f"{key}_{zlib.crc32(np.r_[x[here], y[here]].round(2).tobytes()):08x}.npy"
        if kept.exists():
            out[here] = np.load(kept)
            continue
        src = f"{str(url).rstrip('/')}/{key}.tif"
        try:
            info = geotiff_info(src)
        except (OSError, ValueError) as e:
            if getattr(e, "code", None) in (403, 404) or isinstance(e, FileNotFoundError):
                continue                                                           # open sea
            raise
        col = np.clip(((x[here] - info["x0"]) / info["dx"]).astype(int), 0, info["width"] - 1)
        row = np.clip(((info["y0"] - y[here]) / info["dy"]).astype(int), 0, info["height"] - 1)
        out[here] = _scattered(src, info, row, col)
        cache.mkdir(parents=True, exist_ok=True)
        np.save(kept, out[here])
    return out.reshape(lat.shape)


def _scattered(src, info, row, col, most: int = 4_000_000):
    """Samples of a GeoTIFF in strips at single places: neighbouring strips are read together."""
    if info["tile"]:
        r0, c0 = row.min(), col.min()
        return read_window(src, r0, row.max() + 1, c0, col.max() + 1, info)[row - r0, col - c0]
    rps, W, H = info["rows_per_strip"], info["width"], info["height"]
    start, size = info["tags"][273], info["tags"][279]
    strips = np.unique(row // rps)
    groups, last = [[int(strips[0])]], int(strips[0])
    for k in strips[1:].tolist():
        first = groups[-1][0]
        if start[k] == start[last] + sum(size[last:k]) and start[k] + size[k] - start[first] < most and k - last < 20:
            groups[-1].append(k)
        else:
            groups.append([k])
        last = k
    s, out = _Source(src), np.empty(len(row))

    def read(group):
        a, b = start[group[0]], start[group[-1]] + size[group[-1]]
        raw = s.read_piece(a, b - a)
        for k in group:
            piece = raw[start[k] - a:start[k] - a + size[k]]
            if info["compression"] in (8, 32946):
                piece = zlib.decompress(piece)
            elif info["compression"] != 1:
                raise NotImplementedError(f"TIFF compression {info['compression']} is not supported (only none and DEFLATE)")
            z = _undo_predictor(piece, W, min(rps, H - k * rps), info["dtype"], info["predictor"], info["end"])
            m = np.flatnonzero(row // rps == k)
            out[m] = z[row[m] - k * rps, col[m]]
    try:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(read, groups))
    finally:
        s.close()
    return out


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
