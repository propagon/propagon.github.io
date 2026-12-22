"""Wireless InSite: scene files and path results in and out (3.2).

Read
----
* Path results ``<project>.paths.t<tx point>_<tx set>.r<rx set>.p2m``: one block
  per receiver with received power (dBm), phase (degrees, from release 3.3),
  time of arrival (s), arrival and departure angles (zenith and azimuth, both
  pointing away from the antenna) and the interaction points. Interactions:
  ``R`` reflection, ``D`` diffraction, ``DS`` diffuse scattering, ``T``
  transmission, ``F`` and ``X`` foliage.
* Receiver positions of receivers without paths from ``<project>.pl.*.p2m``.
* Carrier, transmit power and transmitter and receiver sets from the
  study-area ``.xml`` or, without it, the ``.setup`` and ``.txrx`` files.
* Scenes: ``.city``, ``.ter``, ``.flp``, ``.object`` and ``.obj`` keyword files
  with their materials (permittivity, conductivity and thickness as written in
  the file, perfect conductors) and exact faces. Foliage (``.veg``) is skipped and
  listed in ``import_report``.

A ``.p2m`` file holds one complex gain per path, for the antennas of that run. It is
taken as the gain between vertical isotropic antennas, and transmit power is
removed. Delays in the file have five or six digits, too few for the carrier
phase, so they are recomputed from the interaction points when both agree.

Write
-----
:func:`save_insite` writes the scene as ``.city`` and ``.ter``, the devices as
``.txrx`` and the paths as ``.p2m`` with the layout above.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from ..materials import MATERIALS, Material
from ..raytrace import INTER_DIFFRACTION, INTER_REFLECTION, INTER_SCATTERING
from .base import (INTER_TRANSMISSION, build_paths, carrier_phase_sign, make_scenario, path_length,
                   single_polarization, split_transmissions, unit_from_zenith_azimuth, warn, zenith_azimuth)

_CODES = {"R": INTER_REFLECTION, "D": INTER_DIFFRACTION, "DS": INTER_SCATTERING, "T": INTER_TRANSMISSION,
          "F": INTER_TRANSMISSION, "X": INTER_TRANSMISSION}
_LETTERS = {INTER_REFLECTION: "R", INTER_DIFFRACTION: "D", INTER_SCATTERING: "DS"}
_P2M = re.compile(r"^(?P<project>.+)\.paths\.t(?P<point>\d+)_(?P<tx>\d+)\.r(?P<rx>\d+)\.p2m$", re.I)
_SCENE_EXT = (".city", ".ter", ".flp", ".object", ".obj")
_BEGIN = re.compile(r"^begin_<(?P<kind>[^>]*)>\s*(?P<name>.*)$")
_END = re.compile(r"^end_<(?P<kind>[^>]*)>")


# --------------------------------------------------------------------------- #
# Keyword files (.city, .ter, .txrx, .setup)
# --------------------------------------------------------------------------- #

class _Block:
    """A ``begin_<kind> name ... end_<kind>`` block: its lines and sub-blocks."""

    def __init__(self, kind="", name=""):
        self.kind, self.name, self.lines, self.blocks = kind, name, [], []

    def find(self, *kinds):
        """All sub-blocks of these kinds at any depth, in file order."""
        for b in self.blocks:
            if b.kind.lower() in kinds:
                yield b
            yield from b.find(*kinds)

    def value(self, key, default=None):
        """Rest of the first line starting with ``key``."""
        for ln in self.lines:
            w = ln.split(None, 1)
            if w and w[0].lower() == key.lower():
                return w[1].strip() if len(w) > 1 else ""
        return default

    def number(self, key, default=0.0):
        v = self.value(key)
        try:
            return float(v.split()[0])
        except (AttributeError, IndexError, ValueError):
            return default

    def vertices(self):
        n = int(self.number("nVertices", 0))
        for i, ln in enumerate(self.lines):
            if ln.lower().startswith("nvertices"):
                rows = [ln_.split()[:3] for ln_ in self.lines[i + 1:i + 1 + n]]
                return np.array(rows, float).reshape(-1, 3)
        return np.zeros((0, 3))


def _read_blocks(path) -> _Block:
    root = _Block()
    stack = [root]
    with open(path, encoding="utf-8", errors="replace") as f:
        for no, line in enumerate(f, 1):
            line = line.strip()
            m = _BEGIN.match(line)
            if m:
                b = _Block(m["kind"].strip(), m["name"].strip())
                stack[-1].blocks.append(b)
                stack.append(b)
            elif _END.match(line):
                kind = _END.match(line)["kind"].strip()
                if len(stack) < 2 or stack[-1].kind != kind:
                    raise ValueError(f"{path}, line {no}: end_<{kind}> does not close begin_<{stack[-1].kind}>")
                stack.pop()
            elif line:
                stack[-1].lines.append(line)
    if len(stack) > 1:
        raise ValueError(f"{path}: begin_<{stack[-1].kind}> is never closed (cut-off file?)")
    return root


# --------------------------------------------------------------------------- #
# Scene
# --------------------------------------------------------------------------- #

def _material(b: _Block) -> Material:
    name = b.name or f"insite material {int(b.number('Material', 0))}"
    if any(ln.upper() == "PEC" for ln in b.lines):
        eps, sigma, d, src = 1.0, 1e7, 0.0, "perfect conductor"
    else:
        layers = list(b.find("dielectriclayer"))
        if not layers:
            raise ValueError(f"material {name!r} has no DielectricLayer")
        eps, sigma, d = (layers[0].number(k) for k in ("permittivity", "conductivity", "thickness"))
        src = "outer layer" if len(layers) > 1 else "one layer"
    known = MATERIALS.get(name)
    if known is not None and (known.a, known.b, known.c, known.d) != (eps, 0.0, sigma, 0.0):
        name += " (InSite)"
    return Material(name=name, a=eps, b=0.0, c=sigma, d=0.0, thickness=d or 0.2, source=f"Wireless InSite, {src}")


def _face_triangles(v):
    """Triangles of a planar polygon in 3D, keeping its winding."""
    if len(v) == 3:
        return [(0, 1, 2)]
    from ..scene import triangulate
    w = np.roll(v, -1, 0)
    n = np.cross(v, w).sum(0)                           # Newell normal
    ax = int(np.argmax(np.abs(n)))
    q = np.delete(v, ax, axis=1)
    if ax == 1:
        q = q[:, ::-1]
    if n[ax] >= 0:
        return triangulate(q)
    m = len(v) - 1
    return [(m - a, m - b, m - c) for a, b, c in triangulate(q[::-1])]


def load_insite_scene(source, ground: str = "auto"):
    """The scene of a Wireless InSite project: every ``.city``, ``.ter``,
    ``.flp``, ``.object`` and ``.obj`` keyword file of a folder, or one such file.

    Faces and material constants are kept as written. ``ground`` works as in
    :func:`propagon.load_scene`: with ``"auto"`` a flat terrain becomes the ground
    plane. ``scene.import_report`` lists the materials with their scattering
    settings and everything that was skipped."""
    from ..sceneio import _build
    source = Path(source)
    files = [source] if source.is_file() else sorted(p for p in source.iterdir() if p.suffix.lower() in _SCENE_EXT)
    report = dict(files=[], skipped=[], scattering={}, unmatched=[])
    if source.is_dir():
        report["skipped"] = [f"{p.name} (foliage)" for p in sorted(source.iterdir()) if p.suffix.lower() == ".veg"]
    shapes, origin = [], None
    for f in files:
        with open(f, "rb") as fh:
            if b"begin_<" not in fh.read(4096):          # e.g. a Wavefront .obj
                report["skipped"].append(f"{f.name} (not a keyword file)")
                continue
        doc = _read_blocks(f)
        report["files"].append(f.name)
        for ref in doc.find("reference"):
            lat, lon = ref.number("latitude"), ref.number("longitude")
            if origin is None and (abs(lat) > 1e-9 or abs(lon) > 1e-9):
                origin = (lat, lon)
            break
        mats = {}
        for b in doc.find("material"):
            m = mats[int(b.number("Material", len(mats)))] = _material(b)
            model = b.value("diffuse_scattering_model", "none")
            if model.lower() not in ("", "none"):
                report["scattering"][m.name] = dict(
                    model=model, S=b.number("fields_diffusively_scattered"), cross=b.number("cross_polarized_power"),
                    alpha=b.number("directive_alpha", 4), beta=b.number("directive_beta", 4),
                    backscatter_share=b.number("directive_lambda", 0.5))
        structures = list(doc.find("structure")) or [doc]
        for si, st in enumerate(structures):
            parts = {}
            for face in st.find("face"):
                v = face.vertices()
                if len(v) < 3:
                    report["skipped"].append(f"{f.name}: a face with {len(v)} vertices")
                    continue
                mi = int(face.number("Material", 0))
                if mi not in mats:
                    raise ValueError(f"{f}: a face uses material {mi}, which the file does not define")
                vs, fs = parts.setdefault(mi, ([], []))
                base = sum(map(len, vs))
                vs.append(v)
                fs += [(a + base, b + base, c + base) for a, b, c in _face_triangles(v)]
            for mi, (vs, fs) in parts.items():
                shapes.append(dict(name=st.name or f"{f.stem} {si + 1}", vertices=np.concatenate(vs),
                                   faces=np.array(fs), material=mats[mi]))
    if not shapes:
        raise ValueError(f"no Wireless InSite geometry in {source}")
    if report["skipped"]:
        warn("parts of the Wireless InSite scene were left out: " + "; ".join(report["skipped"][:5]))
    return _build(shapes, ground, None, origin, report, "itu-medium-dry-ground")


# --------------------------------------------------------------------------- #
# Devices and carrier
# --------------------------------------------------------------------------- #

def _grid(origin, lx, ly, spacing):
    nx, ny = int(lx / spacing + 1e-6) + 1, int(ly / spacing + 1e-6) + 1
    x, y = np.meshgrid(origin[0] + spacing * np.arange(nx), origin[1] + spacing * np.arange(ny))
    return np.column_stack([x.ravel(), y.ravel(), np.full(nx * ny, origin[2])])


def _read_xml(path) -> dict:
    """Carrier and device sets of a study-area XML file."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(text.replace("remcom::rxapi::", ""))

    def val(el, tag, default=None):
        e = el.find(f".//{tag}")
        v = None if e is None else next((c.get("Value") for c in e.iter() if c.get("Value") is not None), None)
        return default if v is None else v
    out = dict(sets={})
    fc = val(root, "CarrierFrequency")
    if fc is not None:
        out["fc"] = float(fc)
    for holder in root.iter("TxRxSet"):
        for s in holder:
            pts = np.array([[float(val(p, k, 0)) for k in "XYZ"] for p in s.iter("CartesianPoint")]).reshape(-1, 3)
            if s.tag == "GridSet" and len(pts):
                pts = _grid(pts[0], *(float(val(s, k)) for k in ("LengthX", "LengthY", "Spacing")))
            elif s.tag != "PointSet":
                pts = np.zeros((0, 3))                   # routes, arcs, ...: positions come from the results
            tx = s.find("Transmitter")
            out["sets"][int(val(s, "OutputID", len(out["sets"]) + 1))] = dict(
                name=val(s, "ShortDescription", ""), points=pts, terrain=val(s, "ConformToTerrain", "false") == "true",
                power_dbm=None if tx is None else float(val(tx, "InputPower", 0.0)),
                polarization=val(s, "Polarization"))
    return out


def _read_txrx(folder) -> dict:
    out = dict(sets={})
    for f in sorted(folder.glob("*.setup")):
        for w in _read_blocks(f).find("waveform"):
            if w.value("CarrierFrequency") is not None:
                out.setdefault("fc", w.number("CarrierFrequency"))
    for f in sorted(folder.glob("*.txrx")):
        for b in _read_blocks(f).blocks:
            loc = next(b.find("location"), None)
            pts = np.zeros((0, 3)) if loc is None else loc.vertices()
            if b.kind == "grid" and len(pts):
                pts = _grid(pts[0], loc.number("side1"), loc.number("side2"), loc.number("spacing", 1.0))
            elif b.kind != "points":
                pts = np.zeros((0, 3))
            ref = None if loc is None else next(loc.find("reference"), None)
            tx = next(b.find("transmitter"), None)
            out["sets"][int(b.number("project_id", len(out["sets"]) + 1))] = dict(
                name=b.name, points=pts, terrain=ref is not None and "terrain" in ref.lines,
                power_dbm=None if tx is None else tx.number("power"), polarization=None)
    return out


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

def _read_paths_p2m(path) -> dict:
    """Flat arrays of one ``.paths`` file."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    it = iter(lines)
    rows, inter, verts, rx_i, ids = [], [], [], [], []
    try:
        n_rx = int(next(it).split()[0])
        for r in range(n_rx):
            rid, n = (int(x) for x in next(it).split()[:2])
            ids.append(rid)
            if n == 0:
                continue
            next(it)                                    # totals of this receiver
            for _ in range(n):
                w = next(it).split()
                if len(w) not in (8, 9):
                    raise ValueError(f"a path line with {len(w)} values")
                rows.append([float(x) for x in w[2:]] if len(w) == 9 else
                            [float(w[2]), np.nan] + [float(x) for x in w[3:]])
                names = next(it).strip().split("-")[1:-1]
                pts = [[float(x) for x in next(it).split()[:3]] for _ in range(int(w[1]) + 2)]
                if len(names) != int(w[1]):
                    raise ValueError(f"{w[1]} interactions but {len(names)} names")
                inter.append([_CODES[k.upper()] for k in names])
                verts.append(pts)
                rx_i.append(r)
    except (StopIteration, KeyError, ValueError) as e:
        what = "the file ends too early" if isinstance(e, StopIteration) else f"cannot read it ({e})"
        raise ValueError(f"{path}: {what}") from e
    M, D = len(rows), max([len(k) for k in inter] + [1])
    codes, pts, ends = np.zeros((M, D), int), np.full((M, D, 3), np.nan), np.zeros((M, 2, 3))
    for m, (k, v) in enumerate(zip(inter, verts)):
        codes[m, :len(k)] = k
        pts[m, :len(k)] = np.array(v[1:-1]).reshape(-1, 3)
        ends[m] = v[0], v[-1]
    R = np.array(rows, float).reshape(-1, 7)
    return dict(n_rx=n_rx, ids=np.array(ids, int), rx=np.array(rx_i, int), power_dbm=R[:, 0], phase_deg=R[:, 1],
                toa=R[:, 2], zoa=R[:, 3], aoa=R[:, 4], zod=R[:, 5], aod=R[:, 6], codes=codes, points=pts,
                tx_pos=ends[:, 0], rx_pos=ends[:, 1])


def _read_positions(path):
    """Receiver positions of a ``.pl`` (path loss) file by receiver number."""
    out = {}
    if path.exists():
        with open(path, encoding="utf-8", errors="replace") as f:
            for ln in f:
                w = ln.split()
                if len(w) >= 4 and not w[0].startswith("#"):
                    out[int(w[0])] = [float(x) for x in w[1:4]]
    return out


def load_insite(folder, fc: float | None = None, scene=None, name: str | None = None, tx_power_dbm: float | None = None,
                phase: str = "auto", ground: str = "auto"):
    """A Wireless InSite project folder as a scenario.

    ``folder`` holds the project files; the ``.p2m`` results may be in it or in
    study-area folders below it. ``fc`` (Hz) and ``tx_power_dbm`` replace the
    values of the ``.xml`` or ``.setup`` and ``.txrx`` files, and are needed when
    those are missing. ``scene``: ``None`` reads the project's geometry files if
    there are any, ``False`` leaves the scene out, or give a
    :class:`~propagon.scene.Scene`.

    ``phase``: ``"total"`` when the phases of the file include the propagation
    phase ``-2 pi fc tau``, ``"path"`` when they do not, ``"auto"`` decides from
    the line-of-sight paths (``"total"`` if there are too few). What was decided
    is in ``scenario.meta["import_report"]``.

    Each transmitter set becomes a set ``tx<number>``, each receiver set
    ``rx<number>``. Receivers whose position no file gives are left out."""
    from ..atlas import DeviceSet
    if phase not in ("auto", "total", "path"):
        raise ValueError('phase must be "auto", "total" or "path"')
    folder = Path(folder)
    found = {}
    for f in sorted(folder.rglob("*.p2m")):
        m = _P2M.match(f.name)
        if m:
            key = (int(m["tx"]), int(m["rx"]), int(m["point"]))
            if key in found:
                raise ValueError(f"{found[key][0]} and {f} hold the same link: load one study area at a time")
            found[key] = (f, m)
    if not found:
        raise FileNotFoundError(f"no *.paths.t*_*.r*.p2m results in {folder} (request the Paths output in InSite)")
    xml = sorted(folder.glob("*.xml")) or sorted(folder.rglob("*.xml"))
    if len(xml) > 1 and (fc is None or tx_power_dbm is None):
        raise ValueError(f"several study areas in {folder}: {[x.name for x in xml]}; load one at a time, or give "
                         "fc and tx_power_dbm")
    setup = _read_xml(xml[0]) if len(xml) == 1 else _read_txrx(folder)
    fc = fc or setup.get("fc")
    if fc is None:
        raise ValueError("no carrier frequency in the project files: give fc")
    fc = float(fc)
    report = dict(phase={}, dropped_receivers={}, polarization="vertical only")
    if scene is None:
        try:
            scene = load_insite_scene(folder, ground)
        except ValueError as e:
            if "no Wireless InSite geometry" not in str(e):
                raise
    elif scene is False:
        scene = None
    if scene is not None:
        report["scene"] = getattr(scene, "import_report", {})
    pol = {s["polarization"] for s in setup["sets"].values()} - {None, "Vertical"}
    if pol:
        warn(f"antennas with polarization {sorted(pol)}: their gains are stored as if they were vertical")
        report["antenna_polarization"] = sorted(pol)

    data = {k: _read_paths_p2m(f) for k, (f, _) in found.items()}
    tx_ids, rx_ids = sorted({k[0] for k in found}), sorted({k[1] for k in found})
    # receiver positions: from the path end points, the path-loss files, then the set definition
    rx_pos = {}
    for r in rx_ids:
        ks = [k for k in data if k[1] == r]
        n = {data[k]["n_rx"] for k in ks}
        if len(n) > 1:
            raise ValueError(f"the files of receiver set {r} have different numbers of receivers: {sorted(n)}")
        pos = np.full((n.pop(), 3), np.nan)
        for k in ks:
            f, m = found[k]
            pl = _read_positions(f.with_name(re.sub(r"\.paths\.", ".pl.", f.name, flags=re.I)))
            for i, rid in enumerate(data[k]["ids"]):
                if rid in pl:
                    pos[i] = pl[rid]
            pos[data[k]["rx"]] = data[k]["rx_pos"]
        s = setup["sets"].get(r)
        if s is not None and len(s["points"]) == len(pos) and not s["terrain"]:
            hole = ~np.isfinite(pos[:, 0])
            pos[hole] = s["points"][hole]
        rx_pos[r] = pos
    tx_sets, rx_sets, links, keep = {}, {}, [], {}
    for r, pos in rx_pos.items():
        keep[r] = np.nonzero(np.isfinite(pos[:, 0]))[0]
        lost = len(pos) - len(keep[r])
        if lost:
            warn(f"receiver set {r}: {lost} of {len(pos)} receivers have no paths and no known position; left out")
            report["dropped_receivers"][f"rx{r}"] = [int(i) for i in np.nonzero(~np.isfinite(pos[:, 0]))[0]]
        rx_sets[f"rx{r}"] = DeviceSet(f"rx{r}", pos[keep[r]],
                                      info=dict(insite_name=setup["sets"].get(r, {}).get("name", "")))
    for t in tx_ids:
        points = sorted({k[2] for k in found if k[0] == t})
        pos = []
        s = setup["sets"].get(t)
        for q in points:
            p = next((data[k]["tx_pos"][0] for k in data if k[0] == t and k[2] == q and len(data[k]["tx_pos"])), None)
            if p is None and s is not None and not s["terrain"] and q <= len(s["points"]):
                p = s["points"][q - 1]
            if p is None:
                raise ValueError(f"transmitter {q} of set {t} has no paths and no known position")
            pos.append(p)
        power = tx_power_dbm if tx_power_dbm is not None else (s or {}).get("power_dbm")
        if power is None:
            power = 0.0
            warn(f"transmitter set {t}: no transmit power in the project files, 0 dBm assumed (give tx_power_dbm)")
        tx_sets[f"tx{t}"] = DeviceSet(f"tx{t}", np.array(pos), kind="bs",
                                      info=dict(insite_name=(s or {}).get("name", ""), power_dbm=float(power)))
        for r in rx_ids:
            if not any((t, r, q) in data for q in points):
                continue
            plist = []
            for q, p in zip(points, pos):
                d = data.get((t, r, q))
                if d is None:
                    raise ValueError(f"no result file for transmitter {q} of set {t} and receiver set {r}")
                plist.append(_to_paths(d, p, rx_pos[r], keep[r], fc, power, phase, report, f"tx{t}[{q}]-rx{r}"))
            links.append((f"tx{t}", f"rx{r}", fc, plist))
    project = next(iter(found.values()))[1]["project"]
    return make_scenario(name or project, scene, links, tx_sets, rx_sets, "Wireless InSite", report)


def _to_paths(d, tx, rx, keep, fc, power, phase, report, label):
    delay = path_length(d["tx_pos"], d["rx_pos"], d["points"], d["codes"]) / SPEED_OF_LIGHT
    # digits of the file: 1e-5 of the value, or 1e-5 of its decade
    ok = np.abs(delay - d["toa"]) <= np.maximum(2e-4 * np.abs(d["toa"]), 1e-11)
    if not np.all(ok):
        report.setdefault("delay_from_file", {})[label] = int((~ok).sum())
        delay = np.where(ok, delay, d["toa"])
    has_phase = np.isfinite(d["phase_deg"])
    mode = phase
    if phase == "auto":
        los = ~np.any(d["codes"] != 0, axis=1) & has_phase
        sign = carrier_phase_sign(np.exp(1j * np.deg2rad(np.where(has_phase, d["phase_deg"], 0.0))), delay, los, fc)
        mode = "path" if sign == 0 else "total"
    report["phase"][label] = mode if has_phase.all() else "none in the file"
    ph = np.deg2rad(np.where(has_phase, d["phase_deg"], 0.0))
    if mode == "total":
        ph = np.where(has_phase, ph + 2 * np.pi * fc * delay, 0.0)
    gain = 10 ** ((d["power_dbm"] - power) / 20) * np.exp(1j * ph)
    pts, codes, ntr = split_transmissions(d["points"], d["codes"])
    new = np.full(len(rx), -1)
    new[keep] = np.arange(len(keep))
    dod, doa = (unit_from_zenith_azimuth(np.deg2rad(d[a]), np.deg2rad(d[b])) for a, b in (("zod", "aod"), ("zoa", "aoa")))
    return build_paths(tx, rx[keep], fc, new[d["rx"]], single_polarization(gain), delay, dod, doa, pts, codes, ntr)


# --------------------------------------------------------------------------- #
# Writer
# --------------------------------------------------------------------------- #

_REFERENCE = ("begin_<reference>\ncartesian\nlongitude {lon:.15f}\nlatitude {lat:.15f}\nvisible no\n{level}\n"
              "end_<reference>\n")


def _write_geometry(path, kind, name, meshes, fc, origin):
    lat, lon = origin or (0.0, 0.0)
    out = ["Format type:keyword version: 1.1.0\n", f"begin_<{kind}> {name}\n",
           _REFERENCE.format(lat=lat, lon=lon, level="sealevel" if kind == "terrain" else "terrain")]
    index = {}
    for m in meshes:
        mat = m["material"]
        if mat.name in index:
            continue
        index[mat.name] = i = len(index) + 1
        out.append(f"begin_<Material> {mat.name}\nMaterial {i}\nDielectricHalfspace\n"
                   "diffuse_scattering_model none\nbegin_<DielectricLayer>\n"
                   f"conductivity {mat.conductivity(fc):.6e}\npermittivity {mat.relative_permittivity(fc):.6f}\n"
                   f"roughness 0.000e+00\nthickness {mat.thickness:.3e}\nend_<DielectricLayer>\nend_<Material>\n")
    out.append("begin_<structure_group>\n")
    for m in meshes:
        out.append(f"begin_<structure> {m['name']}\nbegin_<sub_structure>\n")
        for tri in np.asarray(m["vertices"])[np.asarray(m["faces"])]:
            out.append(f"begin_<face>\nMaterial {index[m['material'].name]}\nnVertices 3\n"
                       + "".join("{:.10f} {:.10f} {:.10f}\n".format(*v) for v in tri) + "end_<face>\n")
        out.append("end_<sub_structure>\nend_<structure>\n")
    out.append(f"end_<structure_group>\nend_<{kind}>\n")
    path.write_text("".join(out), encoding="utf-8")


def _write_txrx(path, sets):
    out = []
    for i, (name, pos, is_tx, power) in sets.items():
        yn = {True: "yes", False: "no"}
        out.append(f"begin_<points> {name}\nproject_id {i}\nactive\nbegin_<location>\n"
                   + _REFERENCE.format(lat=0.0, lon=0.0, level="sealevel") + f"nVertices {len(pos)}\n"
                   + "".join("{:.6f} {:.6f} {:.6f}\n".format(*p) for p in pos) + "end_<location>\n"
                   f"is_transmitter {yn[is_tx]}\nis_receiver {yn[not is_tx]}\n")
        if is_tx:
            out.append(f"begin_<transmitter>\npower {power:.5f}\nend_<transmitter>\n")
        out.append("end_<points>\n")
    path.write_text("".join(out), encoding="utf-8")


def _write_paths_p2m(path, p, label, power):
    head = ["Wireless InSite path file written by Propagon", f"Receiver Set: {label}", f"Carrier {p.fc:.0f} Hz",
            "Number of receiver points, then for each receiver:", "<receiver> <number of paths>",
            "<total power (dBm)> <mean time of arrival (s)> <delay spread (s)>", "for each path:",
            "<path> <interactions> <power (dBm)> <phase (deg)> <time of arrival (s)> "
            "<arrival theta> <arrival phi> <departure theta> <departure phi> (deg)",
            "<interaction list>", "<x> <y> <z> of the transmitter, every interaction and the receiver"]
    head += [""] * (21 - len(head))                     # the header of InSite 3.3 has 21 lines
    out = [f"# {h}\n" for h in head] + [f"{p.n_rx}\n"]
    e = p.a[..., 0, 0] * np.exp(-2j * np.pi * p.fc * p.delay)
    zd, ad = np.rad2deg(zenith_azimuth(p.dod))
    za, aa = np.rad2deg(zenith_azimuth(p.doa))
    for i in range(p.n_rx):
        idx = np.nonzero(p.valid[i] & (np.abs(e[i]) > 0))[0]
        idx = idx[np.argsort(-np.abs(e[i, idx]), kind="stable")]
        out.append(f"{i + 1} {len(idx)}\n")
        if not len(idx):
            continue
        w = np.abs(e[i, idx]) ** 2
        mean = float(np.sum(w * p.delay[i, idx]) / w.sum())
        ds = float(np.sqrt(max(np.sum(w * (p.delay[i, idx] - mean) ** 2) / w.sum(), 0.0)))
        out.append(f"{10 * np.log10(w.sum()) + power:.4f} {mean:.8E} {ds:.8E}\n")
        for n, j in enumerate(idx, 1):
            codes = [] if p.interactions is None else [int(c) for c in p.interactions[i, j] if c]
            out.append(f"{n} {len(codes)} {20 * np.log10(abs(e[i, j])) + power:.4f} {np.rad2deg(np.angle(e[i, j])):.4f} "
                       f"{p.delay[i, j]:.8E} {za[i, j]:.4f} {aa[i, j]:.4f} {zd[i, j]:.4f} {ad[i, j]:.4f}\n")
            out.append("-".join(["Tx"] + [_LETTERS[c] for c in codes] + ["Rx"]) + "\n")
            pts = [p.tx] + [q for q, c in zip(p.points[i, j], codes)] + [p.rx[i]]
            out += ["{:.7E} {:.7E} {:.7E}\n".format(*q) for q in pts]
    path.write_text("".join(out), encoding="utf-8")


def save_insite(scenario, folder, fc: float | None = None, power_dbm: float = 0.0) -> Path:
    """Write a scenario as Wireless InSite files: ``<name>.city`` (buildings,
    meshes and objects) and ``<name>.ter`` (ground) with the material constants at
    the carrier, ``<name>.txrx`` with the devices as point sets, and one
    ``.paths`` and ``.pl`` result file per transmitter and receiver set.

    ``fc`` picks the carrier when the scenario has several. The files hold the
    vertical to vertical gain of each path. The number of walls a path passes
    through is not written (Propagon does not store where it crosses them)."""
    from ..sceneio import scene_meshes
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    carriers = scenario.carriers
    if fc is None:
        if len(carriers) != 1:
            raise ValueError(f"the scenario has carriers {[c / 1e9 for c in carriers]} GHz: give fc")
        fc = carriers[0]
    links = [l for l in scenario.links if abs(l["fc"] - fc) <= 1e-6 * fc]
    if not links:
        raise ValueError(f"no paths at {fc / 1e9:g} GHz")
    name = scenario.name
    if scenario._scene_man is not None:
        sc = scenario.scene()
        # mesh() stores 32-bit vertices; scene_meshes keeps full precision
        meshes = scene_meshes(sc, "auto" if getattr(sc, "ground_plane", True) else None)
        for kind, ext, ms in (("city", ".city", [m for m in meshes if m["kind"] != "ground"]),
                              ("terrain", ".ter", [m for m in meshes if m["kind"] == "ground"])):
            if ms:
                _write_geometry(folder / (name + ext), kind, name, ms, fc, sc.origin)
    num, sets = {}, {}
    for role, key in (("tx", "tx_set"), ("rx", "rx_set")):
        for l in links:
            if (role, l[key]) not in num:
                i = num[role, l[key]] = len(num) + 1
                sets[i] = (l[key], scenario.device_set(l[key]).positions, role == "tx", power_dbm)
    _write_txrx(folder / f"{name}.txrx", sets)
    for l in links:
        t, r = num["tx", l["tx_set"]], num["rx", l["rx_set"]]
        for j in range(len(scenario.device_set(l["tx_set"]))):
            p = scenario.paths(l["tx_set"], l["rx_set"], l["fc"], j)
            tail = f"t{j + 1:03d}_{t:02d}.r{r:03d}.p2m"
            _write_paths_p2m(folder / f"{name}.paths.{tail}", p, l["rx_set"], power_dbm)
            g = np.where(p.valid, np.abs(p.a[..., 0, 0]) ** 2, 0.0).sum(1)
            pl = np.where(g > 0, -10 * np.log10(np.maximum(g, 1e-25)), 250.0)
            dist = np.linalg.norm(p.rx - p.tx, axis=1)
            (folder / f"{name}.pl.{tail}").write_text(
                f"# Receiver Set: {l['rx_set']}\n# <receiver> <x> <y> <z> <distance (m)> <path loss (dB)>\n"
                + "".join(f"{i + 1} {x:.7E} {y:.7E} {z:.7E} {d:.4f} {v:.4f}\n"
                          for i, ((x, y, z), d, v) in enumerate(zip(p.rx, dist, pl))), encoding="utf-8")
    return folder
