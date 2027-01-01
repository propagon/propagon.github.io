"""Scenario library: search the published scenarios and download them by name.

Library 1 (``atlas-1``, 2.14): 100 cities. Library 2 (``atlas-2``, 7.0.1): 508
places in 136 countries, with urban cores, suburbs and rural towns. A newer
library that holds a place of the same name takes its place in searches and
when the place is opened by name; the earlier files stay where they were, as
``library="atlas-2"`` or ``"atlas-2/<name>"``.

>>> from propagon import atlas
>>> atlas.search(continent="Africa", environment="urban")
>>> atlas.search(library="atlas-2", environment="rural")
>>> sc = atlas.load("nairobi-cbd")          # downloads once, then opens from the cache
>>> old = atlas.load("atlas-1/nairobi-cbd") # the file of library 1 itself
>>> atlas.search(library="community")       # places that Propagon users published (9.1)

The index of every library scenario (place, carriers, sizes, SHA-256 checksums,
summary statistics) ships with Propagon as ``atlas/data/library_*.json``; a
newer index can be fetched with ``refresh=True``. Downloads go to
``~/.cache/propagon/atlas`` (or ``PROPAGON_ATLAS_CACHE``), resume where they
stopped, and are checked against the checksum before use. Community places
(``community/<name>``, see :mod:`propagon.atlas.community`) come from their
uploaders' Zenodo records and are checked the same way.
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from importlib import resources
from pathlib import Path

from .city import sha256_file

ENV_CACHE = "PROPAGON_ATLAS_CACHE"
ENV_URL = "PROPAGON_ATLAS_URL"            # override the download base (mirrors, tests)

_INDEX = None


def cache_dir() -> Path:
    """Folder for downloaded scenarios: ``$PROPAGON_ATLAS_CACHE`` or ``~/.cache/propagon/atlas`` (created if missing)."""
    d = Path(os.environ.get(ENV_CACHE) or Path.home() / ".cache" / "propagon" / "atlas")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _order(name) -> list:
    """Sort key of a library name or file in number order: ``atlas-2`` before ``atlas-10``."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(name))]


def _bundled_indexes() -> list[dict]:
    out = []
    root = resources.files("propagon.atlas").joinpath("data")
    for f in sorted(root.iterdir(), key=lambda p: _order(p.name)):
        if f.name.startswith("library_") and f.name.endswith(".json"):
            out.append(json.loads(f.read_text(encoding="utf-8")))
    return out


def library_index(refresh: bool = False, url: str | None = None) -> dict:
    """All library scenarios: ``{"libraries": [...], "scenarios": {name: entry},
    "by_library": {library: {name: entry}}}``. A place that several libraries
    hold is listed under ``scenarios`` from the newest of them (``atlas-3``
    before ``atlas-2``); ``by_library`` keeps every library whole.
    ``refresh=True`` downloads the newest index (from ``url`` or the URL in the
    bundled index) and caches it."""
    global _INDEX
    if _INDEX is not None and not refresh:
        return _INDEX
    docs = _bundled_indexes()
    cached = cache_dir() / "index.json"
    if refresh:
        src = url or next((d["index_url"] for d in reversed(docs) if d.get("index_url") and d.get("kind") != "satellite"), None)
        if src is None:
            raise ValueError("no index URL known; pass url=")
        with urllib.request.urlopen(src, timeout=60) as r:
            data = r.read()
        cached.write_bytes(data)
    if cached.exists():
        try:
            docs.append(json.loads(cached.read_text(encoding="utf-8")))
        except ValueError:
            pass
    libs, by_lib = {}, {}                      # one entry per library: a later index replaces an earlier one
    for d in docs:
        key = d.get("library") or f"index-{len(libs)}"
        libs[key] = {k: v for k, v in d.items() if k != "scenarios"}
        by_lib[key] = {name: dict(e, library=d.get("library"), base_url=d.get("base_url"))
                       for name, e in d.get("scenarios", {}).items()}
    merged = {"libraries": list(libs.values()), "scenarios": {}, "by_library": by_lib}
    for key in sorted(by_lib, key=_order):     # the newest library that holds a place gives its entry
        merged["scenarios"].update(by_lib[key])
    _INDEX = merged
    return merged


def _entry(name: str, library: str | None = None) -> tuple[str, dict]:
    """``(name, index entry)`` of a library place: from ``library``, from a
    ``<library>/<name>`` prefix, or else from the newest library that holds it."""
    idx = library_index()
    lib, sep, rest = str(name).partition("/")
    if library is None and sep and lib in idx["by_library"]:
        library, name = lib, rest
    pool = idx["scenarios"] if library is None else idx["by_library"].get(library)
    if pool is None:
        raise KeyError(f"no library {library!r}: one of {', '.join(sorted(idx['by_library'], key=_order))}")
    if name not in pool:
        near = [n for n in pool if str(name).lower() in n]
        hint = f"; did you mean {', '.join(near[:5])}?" if near else ""
        raise KeyError(f"no library scenario {name!r}{hint}")
    return name, pool[name]


def _dist_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 12742.0 * math.asin(math.sqrt(min(1.0, a)))


def search(text: str | None = None, city=None, country=None, continent=None, environment=None, carrier=None,
           near=None, bbox=None, min_los=None, max_los=None, min_buildings=None, min_users=None,
           min_transmitters=None, bs_to_bs=None, max_bytes=None, library=None, community: bool = False,
           satellite: bool = False, sort: str = "name") -> list[dict]:
    """Library scenarios matching every given filter.

    ``text``: words found in the name, city or country; ``carrier``: Hz (or GHz
    when below 1000) that the scenario holds; ``near=(lat, lon, km)``;
    ``bbox=(south, west, north, east)``; ``min_los`` / ``max_los``: share of
    users in line of sight at ``carrier`` (or at any carrier);
    ``bs_to_bs=True``: with paths between base stations; ``max_bytes``: file size;
    ``library``: ``"atlas-1"``, ``"atlas-2"``, ``"atlas-3"`` or ``"community"``
    (places that Propagon users published, named ``community/<name>``;
    ``community=True`` adds them to the libraries); without it, a place that
    several libraries hold comes from the newest. ``satellite=True``: the sky files
    of the satellite library in place of the cities (:mod:`propagon.atlas.sky`).
    ``sort``: ``"name"``,
    ``"distance"`` (with ``near``), ``"size"`` or ``"los"``."""
    def low(v):
        return None if v is None else str(v).lower()

    def match(field, want):
        if want is None:
            return True
        if isinstance(want, (list, tuple, set)):
            return low(field) in {low(w) for w in want}
        return low(field) == low(want)

    fc = None if carrier is None else (float(carrier) * 1e9 if float(carrier) < 1e3 else float(carrier))
    idx = library_index()
    libs = {low(x) for x in library} if isinstance(library, (list, tuple, set)) else {low(library)}
    if library is None:
        entries = [(n, e) for n, e in idx["scenarios"].items() if (e.get("kind") == "satellite") == bool(satellite)]
    else:                                       # every place of the libraries asked for, also those a newer one holds
        entries = [(n, e) for key, pool in idx["by_library"].items() if low(key) in libs for n, e in pool.items()]
    if community or "community" in libs:
        from .community import community_entries
        entries += list(community_entries().items())
    out = []
    for name, e in entries:
        if text and not all(w in f"{name} {e.get('city', '')} {e.get('country', '')}".lower()
                            for w in text.lower().split()):
            continue
        if not (match(e.get("city"), city) and match(e.get("country"), country) and match(e.get("continent"), continent)
                and match(e.get("environment"), environment) and match(e.get("library"), library)):
            continue
        if fc is not None and not any(abs(c * 1e9 - fc) < 1e-3 * fc for c in e.get("carriers_ghz", [])):
            continue
        lat, lon = e.get("lat"), e.get("lon")
        d = None
        if near is not None:
            d = _dist_km(near[0], near[1], lat, lon)
            if len(near) > 2 and d > near[2]:
                continue
        if bbox is not None and not (bbox[0] <= lat <= bbox[2] and bbox[1] <= lon <= bbox[3]):
            continue
        los = e.get("los_share") or {}
        if fc is not None:
            from .format import fc_key
            lv = los.get(fc_key(fc))
            lv = [] if lv is None else [lv]
        else:
            lv = [v for v in los.values() if v is not None]
        if min_los is not None and not any(v >= min_los for v in lv):
            continue
        if max_los is not None and not any(v <= max_los for v in lv):
            continue
        if min_buildings is not None and e.get("n_buildings", 0) < min_buildings:
            continue
        if min_users is not None and e.get("users", e.get("rx_sets", {}).get("grid", 0)) < min_users:
            continue
        if min_transmitters is not None and sum(e.get("tx_sets", {}).values()) < min_transmitters:
            continue
        if bs_to_bs is not None and bool(set(e.get("tx_sets", {})) & set(e.get("rx_sets", {}))) != bool(bs_to_bs):
            continue
        if max_bytes is not None and e.get("bytes", 0) > max_bytes:
            continue
        r = dict(e, name=name)
        if d is not None:
            r["distance_km"] = round(d, 2)
        out.append(r)
    key = {"name": lambda r: r["name"], "distance": lambda r: r.get("distance_km", 0.0),
           "size": lambda r: r.get("bytes", 0), "los": lambda r: -max((v for v in (r.get("los_share") or {}).values()
                                                                        if v is not None), default=0)}[sort]
    return sorted(out, key=key)


def scenario_url(name: str, library: str | None = None) -> str:
    """Download URL of the library scenario ``name`` (the index entry's base URL, or ``$PROPAGON_ATLAS_URL``, plus its
    file name). ``library`` (or a ``<library>/<name>`` name) takes it from that library instead of the newest."""
    name, e = _entry(name, library)
    base = os.environ.get(ENV_URL) or e.get("base_url")
    if not base:
        raise ValueError(f"{name}: the index gives no download location")
    return base.rstrip("/") + "/" + e.get("file", name + ".pgs")


def fetch_file(url: str, path, sha256: str | None, total: int | None = None, force: bool = False, progress=None,
               chunk: int = 1 << 20) -> str:
    """Download ``url`` to ``path`` (resuming a partial file) and check its
    SHA-256 checksum; a file already there with that checksum is kept. Returns
    the path as a string."""
    path = Path(path)
    if path.exists() and not force:
        if not sha256 or sha256_file(path) == sha256:
            return str(path)
        path.unlink()
    part = path.with_suffix(path.suffix + ".part")
    for _attempt in range(2):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "propagon-atlas"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        with urllib.request.urlopen(req, timeout=120) as r:
            mode = "ab" if have and r.status == 206 else "wb"
            done = have if mode == "ab" else 0
            with open(part, mode) as f:
                while True:
                    b = r.read(chunk)
                    if not b:
                        break
                    f.write(b)
                    done += len(b)
                    if progress:
                        progress(done, total)
        if not sha256 or sha256_file(part) == sha256:
            os.replace(part, path)
            return str(path)
        part.unlink()                               # damaged: start over once
    raise IOError(f"{path.name}: checksum does not match after download")


def download(name: str, force: bool = False, progress=None, chunk: int = 1 << 20, library: str | None = None) -> str:
    """Download a library scenario (or a community place, ``community/<name>``)
    into the cache, resuming a partial file, and check its SHA-256 checksum.
    A place that several libraries hold comes from the newest, unless
    ``library`` or a ``<library>/<name>`` name (``"atlas-2/havana"``) says which.
    Returns the local path."""
    if str(name).startswith("community/"):
        from . import community
        return community.download(name, force=force, progress=progress)
    name, e = _entry(name, library)
    lib = e.get("library")
    # each library's files in a folder of its own: the remade places keep the names of the earlier ones
    folder = cache_dir() if lib in (None, "atlas-1", "atlas-2") else cache_dir() / lib
    folder.mkdir(parents=True, exist_ok=True)
    try:
        return fetch_file(scenario_url(name, lib), folder / e.get("file", name + ".pgs"), e.get("sha256"),
                          e.get("bytes"), force=force, progress=progress, chunk=chunk)
    except IOError as exc:
        raise IOError(f"{name}: checksum does not match after download") from exc


def is_library_name(name) -> bool:
    """A bare name (no file of that name, no folder, no ``.pgs``) means a library scenario, and so does
    ``<library>/<name>`` for a library that Propagon knows (``"atlas-2/havana"``)."""
    s = os.fspath(name) if isinstance(name, os.PathLike) else str(name)
    if os.path.exists(s) or s.endswith(".pgs"):
        return False
    if "/" not in s and os.sep not in s:
        return True
    lib, _, rest = s.partition("/")
    return bool(rest) and "/" not in rest and os.sep not in rest and lib in library_index()["by_library"]


def make_library_index(build_indexes, library: str, base_url: str, out=None, index_url: str | None = None,
                       doi: str | None = None, title: str = "", license: str = "ODbL-1.0") -> dict:
    """Join the ``index.json`` files written by :func:`build_cities` into one
    library index (for ``atlas/data/library_<name>.json`` or the download site)."""
    from .. import __version__
    scen = {}
    for p in build_indexes:
        d = json.load(open(p))
        for name, e in d.get("scenarios", {}).items():
            scen[name] = {k: v for k, v in e.items() if k not in ("materials",)}
    doc = dict(library=library, title=title, base_url=base_url, index_url=index_url, doi=doi, license=license,
               attribution=["Buildings: Overture Maps Foundation and OpenStreetMap contributors (ODbL 1.0)",
                            "Terrain: Copernicus DEM GLO-30, (c) DLR e.V. 2010-2014 and (c) Airbus Defence and "
                            "Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA"],
               built_with=f"propagon {__version__}", n_scenarios=len(scen),
               total_bytes=int(sum(e.get("bytes", 0) for e in scen.values())),
               scenarios=dict(sorted(scen.items())))
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")
    return doc
