"""Community places in the scenario library: scenarios that Propagon users traced
and published on their own Zenodo records, listed after a check.

>>> from propagon import atlas
>>> atlas.search(library="community")
>>> sc = atlas.load("community/havana-old-town")       # from its Zenodo record, checked

The index of community places is ``data/atlas/community.json`` on
propagon.github.io (or ``$PROPAGON_COMMUNITY_URL``), cached for a day. Each
entry names the uploader's Zenodo record, the file's size and SHA-256, the
licence and the credit; files are downloaded from Zenodo into the library cache
and checked against the checksum before use.

Adding a place (https://propagon.github.io/docs/atlas-community/):

    propagon atlas check myplace.pgs                     # the checks of the pull request
    propagon atlas submit myplace.pgs --zenodo 1234567   # after publishing it on Zenodo

:func:`check_upload` runs the checks: the format (only a manifest and NumPy
arrays, every checksum, nothing pickled), the contents (finite gains and
delays, devices and interactions inside the scene), a sample of links traced
again with the stored settings, which must agree within 0.5 dB with the same
strongest path type, and, given an entry, every field of the entry against the
file and its Zenodo record. :func:`community_entry` writes that entry.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
import secrets
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile

import numpy as np

from . import library
from .city import sha256_file

COMMUNITY_URL = "https://propagon.github.io/data/atlas/community.json"
ENV_COMMUNITY_URL = "PROPAGON_COMMUNITY_URL"
ENV_ZENODO_API = "PROPAGON_ZENODO_API"      # tests and mirrors
ZENODO_API = "https://zenodo.org/api"
ZENODO_RECORDS = "https://zenodo.org/records"
PREFIX = "community/"
INDEX_FORMAT = "propagon-community"
MAX_BYTES = 500_000_000                     # largest file a community place may have
MAX_UNPACKED = 4_000_000_000                # members together, unpacked
MAX_MEMBER = 2_000_000_000
MAX_MEMBERS = 20_000
MAX_MANIFEST = 50_000_000
MAX_INDEX = 20_000_000
INDEX_MAX_AGE = 86400.0                     # seconds before the cached index is fetched again
TOLERANCE_DB = 0.5
SAME_PATHS = "9.3.0"                        # the ray tracer gives the same paths since: the check traces their files
RX_GROUP = 500                              # receivers traced together when a file does not say (rx_chunk)
LICENSES = {"ODbL-1.0": "odc-odbl", "CC-BY-4.0": "cc-by-4.0", "CC0-1.0": "cc0-1.0"}   # SPDX: Zenodo id
SHARE_ALIKE = ("openstreetmap", "overture")  # map data under the ODbL: the scenario stays under it
CONTINENTS = ("Africa", "Antarctica", "Asia", "Europe", "North America", "Oceania", "South America")
ENVIRONMENTS = ("dense-urban", "urban", "suburban", "rural", "campus", "industrial", "indoor-office",
                "indoor-factory", "indoor", "road", "rail", "other")
STATUSES = ("listed", "withdrawn", "replaced")
FAR_KINDS = ("satellite", "sat")            # device kinds that may be far outside the scene
NAME_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
ORCID_RE = re.compile(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]")
GITHUB_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
VERSION_RE = re.compile(r"propagon (\d+\.\d+\.\d+)")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
ENTRY_KEYS = frozenset(("name", "city", "country", "continent", "environment", "lat", "lon", "bbox", "radius_m", "about",
                        "carriers_ghz", "tx_sets", "rx_sets", "n_links", "n_paths", "n_buildings", "n_triangles",
                        "main_link", "users", "los_share", "file", "bytes", "sha256", "zenodo", "doi", "url", "license",
                        "attribution", "credit", "propagon", "added", "status", "reason", "replaced_by"))
CREDIT_KEYS = frozenset(("name", "orcid", "github", "affiliation"))
_UA = {"User-Agent": "propagon-atlas"}


# --------------------------------------------------------------------------- #
# The index and downloads
# --------------------------------------------------------------------------- #
def is_community_name(name) -> bool:
    """``community/<name>`` (and no file of that name) means a community place."""
    s = os.fspath(name) if isinstance(name, os.PathLike) else str(name)
    return s.startswith(PREFIX) and bool(NAME_RE.fullmatch(s[len(PREFIX):])) and not os.path.exists(s)


def _bare(name: str) -> str:
    return name[len(PREFIX):] if name.startswith(PREFIX) else name


def _check_index(doc) -> dict:
    if not isinstance(doc, dict) or doc.get("format") != INDEX_FORMAT or not isinstance(doc.get("scenarios"), dict):
        raise ValueError("not a community index of the Propagon Atlas")
    return doc


def community_index(refresh: bool = False, url: str | None = None, max_age: float = INDEX_MAX_AGE) -> dict:
    """The community index: ``{"format": ..., "scenarios": {name: entry}}``.

    Fetched from ``url`` (default ``$PROPAGON_COMMUNITY_URL`` or
    :data:`COMMUNITY_URL`) and cached in the library cache; the cached copy is
    used for ``max_age`` seconds, and when the site cannot be reached."""
    src = url or os.environ.get(ENV_COMMUNITY_URL) or COMMUNITY_URL
    cached = library.cache_dir() / f"community-{hashlib.sha1(src.encode()).hexdigest()[:10]}.json"
    if refresh or not cached.exists() or time.time() - cached.stat().st_mtime > max_age:
        try:
            with urllib.request.urlopen(urllib.request.Request(src, headers=_UA), timeout=60) as r:
                data = r.read(MAX_INDEX + 1)
            if len(data) > MAX_INDEX:
                raise ValueError(f"the community index is larger than {MAX_INDEX // 1_000_000} MB")
            doc = _check_index(json.loads(data))
            tmp = cached.with_suffix(".part")
            tmp.write_bytes(data)
            os.replace(tmp, cached)
            return doc
        except (OSError, ValueError) as exc:
            if refresh or not cached.exists():
                raise
            when = _dt.datetime.fromtimestamp(cached.stat().st_mtime, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            warnings.warn(f"community index not refreshed ({exc}); using the copy of {when}", stacklevel=2)
    return _check_index(json.loads(cached.read_text(encoding="utf-8")))


def community_entries(include_withdrawn: bool = False, refresh: bool = False) -> dict:
    """``{"community/<name>": entry}`` for every community place (withdrawn ones
    only with ``include_withdrawn=True``)."""
    out = {}
    for n, e in community_index(refresh).get("scenarios", {}).items():
        if isinstance(e, dict) and (include_withdrawn or e.get("status") != "withdrawn"):
            out[PREFIX + n] = dict(e, name=PREFIX + n, library="community")
    return out


def download(name: str, force: bool = False, progress=None) -> str:
    """Download the community place ``community/<name>`` from its Zenodo record
    into the cache and check its SHA-256 checksum. Returns the local path.
    A withdrawn place raises :class:`LookupError` with the reason."""
    bare = _bare(str(name))
    e = community_index().get("scenarios", {}).get(bare)
    if e is None:                              # listed since the cached copy
        scen = community_index(refresh=True).get("scenarios", {})
        e = scen.get(bare)
        if e is None:
            near = [n for n in scen if bare.lower() in n]
            hint = f"; did you mean {', '.join(PREFIX + n for n in near[:5])}?" if near else ""
            raise KeyError(f"no community place {PREFIX + bare!r}{hint}")
    status = e.get("status", "listed")
    if status == "withdrawn":
        raise LookupError(f"{PREFIX}{bare} was withdrawn: {e.get('reason') or 'no reason given'}")
    if status == "replaced":
        new = e.get("replaced_by")
        warnings.warn(f"{PREFIX}{bare} is replaced" + (f" by {PREFIX}{new}" if new else "")
                      + (f": {e['reason']}" if e.get("reason") else ""), stacklevel=2)
    if not e.get("url") or not e.get("sha256"):
        raise ValueError(f"{PREFIX}{bare}: the index gives no download address or checksum")
    folder = library.cache_dir() / "community"
    folder.mkdir(exist_ok=True)
    return library.fetch_file(e["url"], folder / f"{bare}.pgs", e["sha256"], e.get("bytes"), force=force,
                              progress=progress)


# --------------------------------------------------------------------------- #
# Zenodo
# --------------------------------------------------------------------------- #
def zenodo_record(record: int, timeout: float = 60.0) -> dict:
    """The metadata of a published Zenodo record (the REST API's JSON)."""
    api = (os.environ.get(ENV_ZENODO_API) or ZENODO_API).rstrip("/")
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{api}/records/{int(record)}", headers=_UA),
                                    timeout=timeout) as r:
            return json.loads(r.read(MAX_INDEX))
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 410):
            raise LookupError(f"Zenodo record {record} is not published (or does not exist)") from None
        raise


def zenodo_url(record: int, key: str) -> str:
    """The public download address of file ``key`` of a Zenodo record."""
    return f"{ZENODO_RECORDS}/{int(record)}/files/{urllib.parse.quote(key)}?download=1"


def zenodo_file(rec: dict, key: str) -> dict:
    """``{key, size, md5, url}`` of file ``key`` of a Zenodo record."""
    files = rec.get("files") or []
    if isinstance(files, dict):                 # newer API layout
        files = list((files.get("entries") or {}).values())
    for f in files:
        if f.get("key") == key:
            ck = str(f.get("checksum") or "")
            return dict(key=key, size=int(f.get("size", -1)), md5=ck[4:] if ck.startswith("md5:") else None,
                        url=zenodo_url(rec["id"], key))
    have = ", ".join(str(f.get("key")) for f in files) or "none"
    raise LookupError(f"Zenodo record {rec.get('id')} has no file {key!r} (it has {have})")


def _zenodo_license(rec: dict):
    lic = ((rec.get("metadata") or {}).get("license") or {})
    lic = lic.get("id") if isinstance(lic, dict) else lic
    return next((k for k, v in LICENSES.items() if v == str(lic).lower()), None), lic


def _words(name) -> frozenset:
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode().casefold()
    return frozenset(w for w in re.split(r"[^a-z0-9]+", s) if w)


def _person(c: dict) -> dict:
    """``{name, orcid, affiliation}`` of a Zenodo creator (either API layout)."""
    po = c.get("person_or_org") or {}
    orcid = c.get("orcid") or next((i.get("identifier") for i in po.get("identifiers") or []
                                    if i.get("scheme") == "orcid"), None)
    aff = c.get("affiliation") or ", ".join(a.get("name", "") for a in c.get("affiliations") or [] if a.get("name"))
    return dict(name=c.get("name") or po.get("name"), orcid=orcid or None, affiliation=aff or None)


def _creator(rec: dict, name: str):
    """The creator of the record who has this name (``Last, First`` or ``First Last``)."""
    want = _words(name)
    for c in (rec.get("metadata") or {}).get("creators") or []:
        p = _person(c)
        if want and _words(p["name"]) == want:
            return p
    return None


def orcid_ok(orcid: str) -> bool:
    """An ORCID iD with a correct check digit (ISO 7064 11,2)."""
    if not isinstance(orcid, str) or not ORCID_RE.fullmatch(orcid):
        return False
    total = 0
    for ch in orcid.replace("-", "")[:-1]:
        total = (total + int(ch)) * 2
    check = (12 - total % 11) % 11
    return orcid[-1] == ("X" if check == 10 else str(check))


def md5_file(path, chunk: int = 1 << 20) -> str:
    """MD5 hex digest of a file (the checksum Zenodo lists)."""
    try:
        h = hashlib.md5(usedforsecurity=False)
    except TypeError:                           # Python built without the argument
        h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# What a file holds
# --------------------------------------------------------------------------- #
def _main_pair(sc):
    """The link that a place is shown by: ``bs -> grid`` when stored, otherwise
    the one with the most receivers (between two different sets)."""
    pairs = sorted({(l["tx_set"], l["rx_set"]) for l in sc.links if l["tx_set"] in sc.tx_sets
                    and l["rx_set"] in sc.rx_sets})
    if ("bs", "grid") in pairs:
        return "bs", "grid"
    other = [p for p in pairs if p[0] != p[1]] or pairs
    return max(other, key=lambda p: (len(sc.rx_sets[p[1]]), p[0] == "bs")) if other else (None, None)


def _los_share(sc, ts, rs, fc):
    """Share of the receivers of ``rs`` with a line-of-sight path from any transmitter of ``ts``."""
    f = sc.link_arrays(ts, rs, fc)
    n_tx, n_rx = len(sc.tx_sets[ts]), len(sc.rx_sets[rs])
    if not n_rx:
        return None
    off = np.asarray(f["offsets"], np.int64)
    los = np.zeros(n_tx * n_rx, bool)
    k = np.flatnonzero(np.asarray(f["kind"]) == 0)
    if len(k):
        los[np.searchsorted(off, k, side="right") - 1] = True
    return float(los.reshape(n_tx, n_rx).any(0).mean())


def place_summary(sc) -> dict:
    """The fields of an index entry that come from the file."""
    from .format import fc_key
    s = sc.summary()
    ts, rs = _main_pair(sc)
    out = dict(carriers_ghz=s["carriers_ghz"], tx_sets=s["tx_sets"], rx_sets=s["rx_sets"], n_links=s["n_links"],
               n_paths=s["n_paths"], n_buildings=s.get("n_buildings", 0), n_triangles=s.get("n_triangles", 0))
    if ts is not None:
        out.update(main_link=[ts, rs], users=len(sc.rx_sets[rs]),
                   los_share={fc_key(l["fc"]): _los_share(sc, ts, rs, l["fc"]) for l in sorted(sc.links, key=lambda l: l["fc"])
                              if l["tx_set"] == ts and l["rx_set"] == rs})
    return out


def _scene_box(sc):
    """(lo, hi) corners of the scene's triangles, or ``None`` without any."""
    names = sc._names()
    if "mesh/vertices" in names:
        v = np.asarray(sc.array("mesh/vertices"), float).reshape(-1, 3)
        if len(v):
            return v.min(0), v.max(0)
    if "scene/building_xy" in names:
        xy = np.asarray(sc.array("scene/building_xy"), float).reshape(-1, 2)
        if len(xy):
            base = np.asarray(sc.array("scene/building_base"), float)
            top = base + np.asarray(sc.array("scene/building_height"), float)
            return np.r_[xy.min(0), base.min()], np.r_[xy.max(0), top.max()]
    return None


# --------------------------------------------------------------------------- #
# The checks
# --------------------------------------------------------------------------- #
def _add(rep, check, ok, detail):
    rep["checks"].append(dict(check=check, ok=bool(ok), detail=detail))


def _check_format(path, rep):
    """Members, manifest and every array: the scenario, or ``None`` when it fails."""
    from .format import FORMAT_NAME, FORMAT_VERSION, Scenario
    bad = []
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        _add(rep, "Format", False, f"not a ZIP archive ({exc})")
        return None
    man = None
    with z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        if len(infos) > MAX_MEMBERS:
            bad.append(f"{len(infos)} members (at most {MAX_MEMBERS})")
        odd = sorted(n for n in names if n != "manifest.json" and not n.endswith(".npy"))
        if odd:
            bad.append("members other than manifest.json and .npy arrays: " + ", ".join(odd[:5]))
        unsafe = sorted(n for n in names if n.startswith(("/", "\\")) or "\\" in n or ":" in n or "\x00" in n
                        or ".." in n.split("/"))
        if unsafe:
            bad.append("unsafe member names: " + ", ".join(repr(n) for n in unsafe[:5]))
        if len(set(names)) != len(names):
            bad.append("two members with the same name")
        if any(i.flag_bits & 0x1 for i in infos):
            bad.append("encrypted members")
        if any(i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) for i in infos):
            bad.append("members packed other than with deflate")
        unpacked = sum(i.file_size for i in infos)
        if unpacked > MAX_UNPACKED or any(i.file_size > MAX_MEMBER for i in infos):
            bad.append(f"{unpacked / 1e9:.1f} GB unpacked (at most {MAX_UNPACKED / 1e9:.0f} GB, "
                       f"{MAX_MEMBER / 1e9:.0f} GB a member)")
        arrays = {n[:-4] for n in names if n.endswith(".npy")}
        if "manifest.json" not in names:
            bad.append("no manifest.json")
        elif z.getinfo("manifest.json").file_size > MAX_MANIFEST:
            bad.append(f"manifest.json larger than {MAX_MANIFEST // 1_000_000} MB")
        elif not bad:
            try:
                man = json.loads(z.read("manifest.json"))
            except ValueError as exc:
                bad.append(f"manifest.json is not JSON ({exc})")
            if man is not None and (not isinstance(man, dict) or man.get("format") != FORMAT_NAME):
                bad.append("manifest.json is not that of a Propagon scenario")
            elif man is not None:
                if not isinstance(man.get("format_version"), int) or not 1 <= man["format_version"] <= FORMAT_VERSION:
                    bad.append(f"format version {man.get('format_version')!r}: this Propagon reads 1 to {FORMAT_VERSION}")
                checks = man.get("checksums")
                checks = checks if isinstance(checks, dict) else {}
                missing, extra = sorted(arrays - set(checks)), sorted(set(checks) - arrays)
                if missing:
                    bad.append(f"{len(missing)} arrays without a checksum, such as {missing[0]}")
                if extra:
                    bad.append(f"{len(extra)} checksums of arrays that are not in the file, such as {extra[0]}")
    if bad:
        _add(rep, "Format", False, "; ".join(bad))
        return None
    sc = None
    try:
        sc = Scenario.open(path, verify=True)
        sc.verify()                              # every array read and checked; nothing pickled is ever loaded
    except Exception as exc:  # noqa: BLE001 - any failure to read the file fails the check
        if sc is not None and sc._zip is not None:
            sc._zip.close()                      # an open file cannot be deleted on Windows
        _add(rep, "Format", False, f"Propagon cannot read it: {type(exc).__name__}: {exc}")
        return None
    odd = sorted(n for n, a in sc._arrays.items() if a.dtype.kind not in "biufc" or a.dtype.fields)
    if odd:
        sc._zip.close()
        _add(rep, "Format", False, "arrays that do not hold plain numbers: " + ", ".join(odd[:5]))
        return None
    rep["created_by"] = sc.created_by
    _add(rep, "Format", True, f"{len(arrays)} arrays, every checksum verified, nothing pickled, "
                              f"format version {man['format_version']}")
    return sc


def _check_contents(sc, rep):
    from .format import PATH_FIELDS, fc_key
    bad = []
    if not sc.tx_sets or not sc.rx_sets or not sc.links:
        bad.append("no transmitter set, receiver set or link")
    near = []
    for role, sets in (("transmitters", sc.tx_sets), ("receivers", sc.rx_sets)):
        for s in sets.values():
            for what, a in (("positions", s.positions), ("orientations", s.orientations), ("velocities", s.velocities)):
                if not np.isfinite(a).all():
                    bad.append(f"{role} {s.name}: {what} that are not finite numbers")
            if s.kind not in FAR_KINDS and len(s):
                near.append(np.asarray(s.positions, float))
    dev = np.concatenate(near) if near else np.zeros((0, 3))
    dev = dev[np.isfinite(dev).all(1)]
    box = _scene_box(sc)
    if box is not None and len(dev):
        lo, hi = box
        m = np.maximum(0.05 * (hi - lo), 10.0)
        out = ((dev[:, :2] < lo[:2] - m[:2]) | (dev[:, :2] > hi[:2] + m[:2])).any(1) | (dev[:, 2] < lo[2] - 10.0)
        if out.any():
            bad.append(f"{int(out.sum())} devices outside the scene (more than 5 % of its size beside it, or under it)")
    parts = ([box[0], box[1]] if box is not None else []) + ([dev.min(0), dev.max(0)] if len(dev) else [])
    plo = np.min(parts, axis=0) - 2.0 if parts else None
    phi = np.max(parts, axis=0) + 2.0 if parts else None
    n_paths = 0
    for l in sc.links:
        name = f"{l.get('tx_set')} -> {l.get('rx_set')} at {fc_key(l.get('fc', 0))}"
        try:
            f = sc.link_arrays(l["tx_set"], l["rx_set"], l["fc"])
            n_tx, n_rx = len(sc.tx_sets[l["tx_set"]]), len(sc.rx_sets[l["rx_set"]])
        except (KeyError, TypeError) as exc:
            bad.append(f"{name}: {exc}")
            continue
        off = np.asarray(f["offsets"], np.int64)
        n = len(f["a"])
        n_paths += n
        if (off.ndim != 1 or len(off) != n_tx * n_rx + 1 or off[0] != 0 or off[-1] != n
                or (np.diff(off) < 0).any()):
            bad.append(f"{name}: the path offsets do not match {n_tx} x {n_rx} links of {n} paths")
            continue
        if l.get("n_paths") != n:
            bad.append(f"{name}: the manifest says {l.get('n_paths')} paths, the arrays hold {n}")
        short = [k for k in PATH_FIELDS if len(f[k]) != n]
        if short:
            bad.append(f"{name}: {', '.join(short)} do not hold one row per path")
            continue
        if not np.isfinite(f["a"]).all():
            bad.append(f"{name}: gains that are not finite numbers")
        d = np.asarray(f["delay"])
        if not np.isfinite(d).all() or (d < 0).any():
            bad.append(f"{name}: delays that are negative or not finite")
        if any(not np.isfinite(f[k]).all() for k in ("dod", "doa", "doppler")):
            bad.append(f"{name}: directions or Doppler shifts that are not finite")
        if (np.asarray(f["kind"]) < 0).any():
            bad.append(f"{name}: paths without a type")
        p = np.asarray(f["points"], float)
        if p.size and p.ndim == 3 and p.shape[-1] == 3:
            fin = np.isfinite(p)
            if (fin.any(-1) & ~fin.all(-1)).any():
                bad.append(f"{name}: interaction points with a missing coordinate")
            q = p[fin.all(-1)]
            if plo is not None and len(q):
                out = ((q < plo) | (q > phi)).any(1)
                if out.any():
                    bad.append(f"{name}: {int(out.sum())} interaction points outside the scene")
    ts, rs = _main_pair(sc)
    shares = {}
    if ts is not None and not bad:
        for l in sc.links:
            if l["tx_set"] == ts and l["rx_set"] == rs:
                shares[fc_key(l["fc"])] = _los_share(sc, ts, rs, l["fc"])
        if any(v is not None and not 0.0 <= v <= 1.0 for v in shares.values()):
            bad.append("a line-of-sight share outside 0 to 1")
    if bad:
        _add(rep, "Contents", False, "; ".join(bad[:8]) + (f"; and {len(bad) - 8} more" if len(bad) > 8 else ""))
        return
    los = sorted({round(100 * v) for v in shares.values() if v is not None})
    los_txt = (f"; {ts} -> {rs} in line of sight: " + (f"{los[0]} %" if len(los) == 1 else f"{los[0]} to {los[-1]} %")
               if los else "")
    _add(rep, "Contents", True, f"{len(sc.tx_sets)} transmitter and {len(sc.rx_sets)} receiver sets, {len(sc.links)} "
                                f"links, {n_paths:,} paths, all finite and inside the scene{los_txt}")


def _power(a):
    """Power of each path, both polarizations (as :func:`prune_paths`)."""
    a = np.asarray(a)
    return 0.5 * (np.abs(a) ** 2).sum(axis=tuple(range(1, a.ndim))) if a.ndim > 1 else 0.5 * np.abs(a) ** 2


def _strong_kinds(pw, kind, tol_db):
    if not len(pw):
        return frozenset([-1])
    top = pw.max()
    return frozenset(int(k) for k in kind[pw >= top * 10 ** (-tol_db / 10)])


def _version(v: str) -> tuple:
    return tuple(int(x) for x in re.match(r"(\d+)\.(\d+)\.(\d+)", v).groups())


def _check_retrace(sc, rep, links=50, seed=None, tol_db=TOLERANCE_DB):
    from .. import __version__
    from .format import _pruning, flatten_paths, prune_paths
    want = f"propagon {__version__}"
    v = VERSION_RE.fullmatch(str(sc.created_by or ""))
    if sc.created_by != want and not (v and _version(SAME_PATHS) <= _version(v.group(1)) <= _version(__version__)):
        how = f"pip install propagon=={v.group(1)}" if v else "the Propagon version that made it"
        _add(rep, "Traced again", False, f"the file was made with {sc.created_by or 'an unnamed version'} and this is "
                                         f"{want}: run the check with that version ({how})")
        return
    seed = secrets.randbits(31) if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    groups = []
    for l in sc.links:
        n_tx, n_rx = len(sc.tx_sets[l["tx_set"]]), len(sc.rx_sets[l["rx_set"]])
        groups.append((l, n_tx, n_rx))
    sizes = np.array([g[1] * g[2] for g in groups], np.int64)
    total = int(sizes.sum())
    starts = np.r_[0, np.cumsum(sizes)]
    picks, tries = set(), 0
    while len(picks) < links and tries < 100 * max(links, 1) and total:
        i = int(rng.integers(total))
        tries += 1
        g = int(np.searchsorted(starts, i, side="right") - 1)
        l, n_tx, n_rx = groups[g]
        t, r = divmod(i - int(starts[g]), n_rx)
        if l["tx_set"] == l["rx_set"] and t == r:      # no link from a device to itself
            continue
        picks.add((g, t, r))
    if not picks:
        _add(rep, "Traced again", False, "the file holds no link to trace again")
        return
    t0 = time.time()
    rt = sc.make_tracer()
    prune = _pruning(sc.meta)
    rows, worst, same = [], 0.0, 0
    # A file is traced in groups of receivers, and a wall that reflects towards one receiver of a
    # group is also tried with the ground for the others: each receiver is traced as in its group.
    size = int(sc.meta.get("rx_chunk") or RX_GROUP)
    walls = rt.use_reflection and ((rt.max_depth >= 2 and rt.use_ground) or
                                   (rt.use_mixed and (rt.use_diffraction or rt.use_scattering)))
    by, seen = {}, {}
    for g, t, r in sorted(picks):
        by.setdefault((g, t, r // size), []).append(r)
    for (g, t, c), rr in by.items():
        l, n_tx, n_rx = groups[g]
        tx, rx = sc.device_set(l["tx_set"]), sc.device_set(l["rx_set"])
        sel = np.array(sorted(rr), np.intp)
        first = None
        if walls:
            key = (l["tx_set"], t, l["rx_set"], c)          # where paths go is the same at every carrier
            if key not in seen:
                grp = np.arange(c * size, min((c + 1) * size, n_rx))
                grp = grp[grp != t] if l["tx_set"] == l["rx_set"] else grp
                seen[key] = rt._reflecting_faces(tx.positions[t], rx.positions[grp], float(l["fc"]))
            first = seen[key]
        q = rt._with_doppler(rt._trace_one(tx.positions[t], rx.positions[sel], float(l["fc"]), first_faces=first),
                             tx.velocities[t], rx.velocities[sel], tx.positions[t], rx.positions[sel])
        new = flatten_paths([prune_paths(q, **prune)])
        old = sc.link_arrays(l["tx_set"], l["rx_set"], l["fc"])
        pw_old, pw_new = _power(old["a"]), _power(new["a"])
        o1, o2 = np.asarray(old["offsets"], np.int64), np.asarray(new["offsets"], np.int64)
        for k, r in enumerate(sel):
            a0, a1 = o1[t * n_rx + r], o1[t * n_rx + r + 1]
            b0, b1 = o2[k], o2[k + 1]
            p1, p2 = float(pw_old[a0:a1].sum()), float(pw_new[b0:b1].sum())
            if p1 <= 0 and p2 <= 0:
                d = 0.0
            elif p1 <= 0 or p2 <= 0:
                d = math.inf
            else:
                d = abs(10 * math.log10(p2 / p1))
            kinds_ok = bool(_strong_kinds(pw_old[a0:a1], old["kind"][a0:a1], tol_db)
                            & _strong_kinds(pw_new[b0:b1], new["kind"][b0:b1], tol_db))
            same += kinds_ok
            worst = max(worst, d)
            row = dict(tx_set=l["tx_set"], rx_set=l["rx_set"], fc_ghz=float(l["fc"]) / 1e9, tx=int(t), rx=int(r),
                       stored_db=round(10 * math.log10(p1), 3) if p1 > 0 else None,
                       traced_db=round(10 * math.log10(p2), 3) if p2 > 0 else None,
                       stored_paths=int(a1 - a0), traced_paths=int(b1 - b0), same_type=kinds_ok,
                       ok=bool(d <= tol_db and kinds_ok))
            rows.append(row)
    n = len(rows)
    fails = [r for r in rows if not r["ok"]]
    fcs = sorted({r["fc_ghz"] for r in rows})
    rep["retrace"] = dict(links=n, seed=seed, tolerance_db=tol_db, carriers_ghz=fcs, worst_db=worst, same_type=same,
                          seconds=round(time.time() - t0, 1), failed=fails[:20])
    worst_txt = "no difference" if worst == 0 else ("a link lost or gained all its paths" if math.isinf(worst)
                                                    else f"worst {worst:.2f} dB")
    detail = (f"{n} random links at {', '.join(f'{c:g}' for c in fcs)} GHz traced again: {worst_txt}, the same "
              f"strongest path type in {same} of {n} (seed {seed})")
    if fails:
        f0 = fails[0]
        detail += (f"; {len(fails)} links differ, such as {f0['tx_set']} {f0['tx']} -> {f0['rx_set']} {f0['rx']} at "
                   f"{f0['fc_ghz']:g} GHz: stored {f0['stored_db']} dB, traced {f0['traced_db']} dB")
    _add(rep, "Traced again", not fails, detail)


def _check_entry(sc, entry, rep, path, record=None, online=True):
    """Every field of an index entry against the file, the libraries and the Zenodo record."""
    bad = []
    e = dict(entry or {})
    extra = sorted(set(e) - ENTRY_KEYS)
    if extra:
        bad.append(f"fields that an entry does not have: {', '.join(extra[:5])}")
    name = e.get("name", "")
    name = _bare(name) if isinstance(name, str) else ""
    if not NAME_RE.fullmatch(name):
        bad.append(f"name {e.get('name')!r}: lower-case letters, digits and hyphens, at most 64")
    elif name in library.library_index()["scenarios"]:
        bad.append(f"name {name!r} is taken by a library place")
    for k, n in (("city", 100), ("country", 100)):
        if not isinstance(e.get(k), str) or not e[k].strip() or len(e[k]) > n:
            bad.append(f"{k}: a name of at most {n} characters")
    if e.get("continent") not in CONTINENTS:
        bad.append(f"continent {e.get('continent')!r}: one of {', '.join(CONTINENTS)}")
    if e.get("environment") not in ENVIRONMENTS:
        bad.append(f"environment {e.get('environment')!r}: one of {', '.join(ENVIRONMENTS)}")
    lat, lon = e.get("lat"), e.get("lon")
    if not (isinstance(lat, (int, float)) and isinstance(lon, (int, float)) and -90 <= lat <= 90 and -180 <= lon <= 180):
        bad.append("lat and lon: the place's coordinates in degrees")
        lat = lon = None
    bbox = sc.meta.get("bbox")
    if lat is not None and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        s_, w_, n_, e_ = (float(x) for x in bbox)
        if not (s_ - 1e-6 <= lat <= n_ + 1e-6 and w_ - 1e-6 <= lon <= e_ + 1e-6):
            bad.append(f"the coordinates {lat}, {lon} are outside the file's map box {bbox}")
    if e.get("about") is not None and (not isinstance(e["about"], str) or len(e["about"]) > 500):
        bad.append("about: at most 500 characters")
    if e.get("status", "listed") not in STATUSES:
        bad.append(f"status: one of {', '.join(STATUSES)}")
    if not isinstance(e.get("added"), str) or not DATE_RE.fullmatch(e["added"]):
        bad.append("added: the date, YYYY-MM-DD")
    # the file
    v = VERSION_RE.fullmatch(str(sc.created_by or ""))
    if not v:
        bad.append(f"the file was made with {sc.created_by!r}, not a released Propagon version")
    elif e.get("propagon") != v.group(1):
        bad.append(f"propagon: the file was made with {v.group(1)}, the entry says {e.get('propagon')!r}")
    size, sha = os.path.getsize(path), sha256_file(path)
    if e.get("bytes") != size or e.get("sha256") != sha:
        bad.append("bytes and sha256 do not match the file")
    if size > MAX_BYTES:
        bad.append(f"the file has {size / 1e6:.0f} MB (at most {MAX_BYTES / 1e6:.0f} MB)")
    have = place_summary(sc)
    for k, want in have.items():
        got = e.get(k)
        if k == "los_share":
            same = isinstance(got, dict) and set(got) == set(want) and all(
                (got[c] is None) == (want[c] is None) and (want[c] is None or abs(got[c] - want[c]) < 1e-9)
                for c in want)
        elif k == "carriers_ghz":
            same = isinstance(got, list) and len(got) == len(want) and all(abs(a - b) < 1e-9 for a, b in zip(got, want))
        else:
            same = got == want
        if not same:
            bad.append(f"{k} does not match the file ({want})")
    for k in ("bbox", "radius_m"):
        if e.get(k) != sc.meta.get(k):
            bad.append(f"{k} does not match the file ({sc.meta.get(k)})")
    attrib = sc.meta.get("attribution") or []
    if e.get("attribution", []) != attrib:
        bad.append("attribution: the lines stored in the file")
    lic = e.get("license")
    if lic not in LICENSES:
        bad.append(f"license {lic!r}: one of {', '.join(LICENSES)}")
    elif lic != "ODbL-1.0" and any(w in " ".join(map(str, attrib)).lower() for w in SHARE_ALIKE):
        bad.append(f"license {lic}: map data from OpenStreetMap or Overture is under the ODbL, so the scenario is too")
    credit = e.get("credit") if isinstance(e.get("credit"), dict) else {}
    if set(credit) - CREDIT_KEYS:
        bad.append(f"credit: only {', '.join(sorted(CREDIT_KEYS))}")
    if credit.get("affiliation") is not None and (not isinstance(credit["affiliation"], str)
                                                  or len(credit["affiliation"]) > 200):
        bad.append("credit: affiliation of at most 200 characters")
    if not isinstance(credit.get("name"), str) or not credit["name"].strip() or len(credit["name"]) > 200:
        bad.append("credit: the name of who traced the place")
    if credit.get("orcid") is not None and not orcid_ok(credit["orcid"]):
        bad.append(f"credit: {credit['orcid']!r} is not an ORCID iD")
    if credit.get("github") is not None and not (isinstance(credit["github"], str) and GITHUB_RE.fullmatch(credit["github"])):
        bad.append("credit: github is a GitHub login")
    rec_id = e.get("zenodo")
    if not isinstance(rec_id, int) or rec_id <= 0:
        bad.append("zenodo: the number of the Zenodo record")
    else:
        if e.get("doi") != f"10.5281/zenodo.{rec_id}":
            bad.append(f"doi: 10.5281/zenodo.{rec_id}")
        key = e.get("file")
        if not isinstance(key, str) or not key.endswith(".pgs") or "/" in key:
            bad.append("file: the name of the .pgs file on Zenodo")
        elif e.get("url") != zenodo_url(rec_id, key):
            bad.append(f"url: {zenodo_url(rec_id, key)}")
    zen = ""
    if online and not bad:
        try:
            rec = record or zenodo_record(rec_id)
            if int(rec.get("id", -1)) != rec_id or rec.get("doi") != e["doi"]:
                bad.append(f"Zenodo record {rec_id} has another DOI ({rec.get('doi')})")
            acc = rec.get("access") or {}
            if acc and (acc.get("record") != "public" or acc.get("files") != "public"):
                bad.append(f"Zenodo record {rec_id}: the record and its files must be public")
            zl, raw = _zenodo_license(rec)
            if zl != lic:
                bad.append(f"license: Zenodo record {rec_id} has {raw!r}, the entry {lic}")
            zf = zenodo_file(rec, e["file"])
            if zf["size"] != size or (zf["md5"] and zf["md5"] != md5_file(path)):
                bad.append(f"the file {e['file']} on Zenodo record {rec_id} is not this file")
            c = _creator(rec, credit.get("name"))
            if c is None:
                bad.append(f"credit: {credit.get('name')!r} is not a creator of Zenodo record {rec_id}")
            elif credit.get("orcid") and c.get("orcid") != credit["orcid"]:
                bad.append(f"credit: Zenodo record {rec_id} gives {credit.get('name')} the ORCID {c.get('orcid')!r}")
            zen = f"; Zenodo record {rec_id} public, with the same file, licence and creator"
        except (OSError, ValueError, LookupError) as exc:
            bad.append(f"Zenodo record {rec_id}: {exc}")
    if bad:
        _add(rep, "Entry", False, "; ".join(bad[:8]) + (f"; and {len(bad) - 8} more" if len(bad) > 8 else ""))
        return
    who = credit["name"] + (f" (ORCID {credit['orcid']})" if credit.get("orcid") else "")
    box = "" if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else " (the file has no map box: coordinates as given)"
    _add(rep, "Entry", True, f"{PREFIX}{name}: {e['city']}, {e['country']}{box}; {lic}; credit {who}; "
                             f"every field matches the file{zen}")


def check_upload(path, entry: dict | None = None, links: int = 50, seed: int | None = None, record: dict | None = None,
                 online: bool = True, retrace: bool = True) -> dict:
    """The checks of a community upload; returns the report
    ``{"ok", "file", "bytes", "sha256", "propagon", "created_by", "checks": [{"check", "ok", "detail"}], "retrace"}``.

    ``links`` random links (with ``seed``, else a fresh one) are traced again,
    which needs the Propagon version that made the file. ``entry``: also check
    an index entry (with its Zenodo record unless ``online=False``; ``record``
    gives that record's metadata instead of fetching it)."""
    from .. import __version__
    path = os.fspath(path)
    rep = dict(file=os.path.basename(path), bytes=os.path.getsize(path), sha256=sha256_file(path),
               propagon=__version__, created_by=None, checks=[])
    if rep["bytes"] > MAX_BYTES:
        _add(rep, "Size", False, f"{rep['bytes'] / 1e6:.0f} MB: at most {MAX_BYTES / 1e6:.0f} MB")
    sc = _check_format(path, rep)
    if sc is not None:
        try:
            _check_contents(sc, rep)
            if rep["checks"][-1]["ok"]:              # the other checks read the paths as the contents say
                if retrace:
                    _check_retrace(sc, rep, links, seed)
                if entry is not None:
                    _check_entry(sc, entry, rep, path, record, online)
        except Exception as exc:  # noqa: BLE001 - a file that breaks a check fails it
            _add(rep, "Contents", False, f"the checks stopped: {type(exc).__name__}: {exc}")
        finally:
            if sc._zip is not None:
                sc._zip.close()
                sc._zip = None
    rep["ok"] = bool(rep["checks"]) and all(c["ok"] for c in rep["checks"])
    return rep


def format_report(rep: dict) -> str:
    """The report of :func:`check_upload` as text."""
    size = f"{rep['bytes'] / 1e6:.1f} MB"
    made = f", made with {rep['created_by']}" if rep.get("created_by") else ""
    lines = [f"{rep['file']} ({size}{made}), checked with propagon {rep['propagon']}"]
    for c in rep["checks"]:
        lines.append(f"  {'ok  ' if c['ok'] else 'FAIL'}  {c['check']:<13s} {c['detail']}")
    n_bad = sum(not c["ok"] for c in rep["checks"])
    lines.append("All checks passed." if rep["ok"] else f"{n_bad} check{'s' if n_bad != 1 else ''} failed.")
    return "\n".join(lines)


def community_entry(path, zenodo: int, name: str | None = None, record: dict | None = None, file: str | None = None,
                    city=None, country=None, continent=None, environment=None, lat=None, lon=None, license=None,
                    by=None, orcid=None, github=None, about=None, added=None) -> dict:
    """The index entry of a scenario file published on Zenodo record ``zenodo``.

    Place fields come from the file (as :func:`city_scenario` stores them) unless
    given; the licence and the credit from the record (``by``: which creator,
    default the first). Check the result with :func:`check_upload`."""
    from .format import Scenario
    path = os.fspath(path)
    rec = record or zenodo_record(zenodo)
    key = file or os.path.basename(path)
    zenodo_file(rec, key)                       # raises when the record lacks the file
    sc = Scenario.open(path)
    try:
        meta = sc.meta
        origin = meta.get("origin") if isinstance(meta.get("origin"), (list, tuple)) else None
        creators = (rec.get("metadata") or {}).get("creators") or []
        c = _creator(rec, by) if by else (_person(creators[0]) if creators else None)
        credit = {"name": by or (c or {}).get("name")}
        if orcid or (c or {}).get("orcid"):
            credit["orcid"] = orcid or c.get("orcid")
        if github:
            credit["github"] = github
        if (c or {}).get("affiliation"):
            credit["affiliation"] = c["affiliation"]
        v = VERSION_RE.fullmatch(str(sc.created_by or ""))
        e = dict(name=(name or sc.name).lower(), city=city or meta.get("city"), country=country or meta.get("country"),
                 continent=continent or meta.get("continent"), environment=environment or meta.get("environment"),
                 lat=float(lat if lat is not None else origin[0]) if (lat is not None or origin) else None,
                 lon=float(lon if lon is not None else origin[1]) if (lon is not None or origin) else None,
                 bbox=meta.get("bbox"), radius_m=meta.get("radius_m"), about=about)
        e.update(place_summary(sc))
        e.update(file=key, bytes=os.path.getsize(path), sha256=sha256_file(path), zenodo=int(rec.get("id", zenodo)),
                 doi=rec.get("doi"), url=zenodo_url(rec.get("id", zenodo), key),
                 license=license or _zenodo_license(rec)[0], attribution=list(meta.get("attribution") or []),
                 credit=credit, propagon=v.group(1) if v else sc.created_by,
                 added=added or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d"), status="listed")
    finally:
        if sc._zip is not None:
            sc._zip.close()
            sc._zip = None
    return {k: v for k, v in e.items() if v is not None}


def add_to_index(entry: dict, index_path) -> dict:
    """Put ``entry`` into a community index file (made when missing), in name order."""
    index_path = os.fspath(index_path)
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            doc = _check_index(json.load(f))
    else:
        doc = dict(format=INDEX_FORMAT, version=1, title="Propagon Atlas: community places",
                   about="Places traced and published by Propagon users. Each file stays on its uploader's Zenodo "
                         "record. Add yours: https://propagon.github.io/docs/atlas-community/",
                   scenarios={})
    e = dict(entry)
    name = _bare(e.pop("name"))
    if name in doc["scenarios"]:
        raise ValueError(f"{index_path} already lists {name}: a new version needs a new name")
    doc["scenarios"][name] = e
    doc["scenarios"] = dict(sorted(doc["scenarios"].items()))
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return doc
