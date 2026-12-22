"""MATLAB's ray tracer (Communications and Antenna Toolbox): rays in and out (3.2).

``comm.Ray`` objects cannot be read from a MAT-file outside MATLAB, so two small
MATLAB functions come with Propagon; :func:`matlab_tools` copies them to a folder.

In MATLAB::

    rays = raytrace(tx, rx, propagationModel("raytracing", MaxNumReflections=2));
    propagon_export_rays("rays.mat", rays, tx, rx)
    rays = propagon_import_rays("from_propagon.mat");      % comm.Ray objects

In Python::

    sc = propagon.interop.load_matlab("rays.mat", scene="scene.glb")
    propagon.interop.save_matlab(sc, "from_propagon.mat")

A ray holds one path loss ``PL`` (dB) and one phase shift ``phi`` (rad): its gain
is ``10^(-PL/20) exp(j phi)`` in MATLAB's time convention ``exp(-j w t)``, the
complex conjugate of Propagon's. It is stored as the vertical to vertical entry
of the field matrix. Scenes: MATLAB and Propagon both read glTF (``.glb``).
Needs SciPy.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from ..raytrace import GROUND, INTER_DIFFRACTION, INTER_REFLECTION, INTER_SCATTERING, RayTracer
from .base import (INTER_TRANSMISSION, build_paths, carrier_phase_sign, make_scenario, need, path_length,
                   single_polarization, split_transmissions, unit_from_zenith_azimuth, warn, zenith_azimuth)

FORMAT = "propagon-matlab-rays-1"
_CODES = {0: 0, 1: INTER_REFLECTION, 2: INTER_DIFFRACTION, 3: INTER_SCATTERING, 9: INTER_TRANSMISSION}
# names MATLAB's raypl and comm.RayTracingChannel know; soils become loam
_MATERIALS = ("concrete", "brick", "wood", "glass", "metal", "plasterboard", "ceiling-board", "chipboard", "floorboard",
              "marble", "plywood", "loam")


def matlab_tools(folder) -> list:
    """Copy Propagon's MATLAB functions to ``folder``; add that folder to
    MATLAB's path. ``propagon_export_rays`` and ``propagon_import_rays`` exchange
    rays, ``propagon_read_scenario`` reads ``.pgs`` files, ``propagon_nr_channel``,
    ``propagon_apply_channel`` and ``propagon_channel_grid`` use the files of
    :func:`propagon.interop.save_matlab_channel` with the 5G Toolbox."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return [Path(shutil.copy(f, folder)) for f in sorted((Path(__file__).parent / "matlab").glob("*.m"))]


def _read(source):
    if isinstance(source, dict):
        return dict(source)
    return need("scipy.io").loadmat(os.fspath(source), squeeze_me=False)


def load_matlab(source, scene=None, name: str = "matlab", origin=None, phase: str = "auto", tx_set: str = "tx",
                rx_set: str = "rx"):
    """Rays saved in MATLAB with ``propagon_export_rays`` as a scenario.

    ``source``: the MAT-file (or a dict with its variables). ``scene``: the scene
    of the rays, a :class:`~propagon.scene.Scene` or a file for
    :func:`propagon.load_scene`. ``origin``: ``(latitude, longitude, height)`` of
    the local origin for rays in geographic coordinates (default: below the first
    transmitter, at height 0 of the WGS 84 ellipsoid).

    ``phase``: ``"matlab"`` reads phase shifts in MATLAB's convention,
    ``"total"`` as ``-2 pi fc tau`` plus the phases of the interactions, ``"path"`` as
    those of the interactions only; ``"auto"`` decides from the line-of-sight
    rays and takes ``"matlab"`` if there are fewer than three.

    Transmitters and receivers without any ray keep their position when the file
    has it. Rays of several carriers become one link per carrier."""
    if phase not in ("auto", "matlab", "total", "path"):
        raise ValueError('phase must be "auto", "matlab", "total" or "path"')
    d = _read(source)
    if "".join(np.ravel(d.get("format", "")).astype(str)) != FORMAT:
        raise ValueError("not a file of propagon_export_rays.m (copy it with propagon.interop.matlab_tools)")

    def row(k, dtype=float):
        return np.ravel(d[k]).astype(dtype)
    tx, rx = np.asarray(d["tx"], float).reshape(3, -1).T, np.asarray(d["rx"], float).reshape(3, -1).T
    M = len(row("delay"))
    if not M:
        raise ValueError("the file holds no rays")
    types = np.asarray(d["types"], int).reshape(-1, M).T
    points = np.moveaxis(np.asarray(d["points"], float).reshape(3, -1, M), (0, 1, 2), (2, 1, 0))
    codes = np.zeros(types.shape, int)
    for k, v in _CODES.items():
        codes[types == k] = v
    report = dict(polarization="vertical only", phase={})
    meta = {}
    if "".join(np.ravel(d["coordinates"]).astype(str)) == "geographic":
        from ..network import geodetic_to_enu
        if origin is None:
            origin = (*tx[np.isfinite(tx[:, 0])][0, :2], 0.0)
        origin = tuple(float(v) for v in origin)
        origin = origin if len(origin) == 3 else (*origin, 0.0)
        tx, rx, points = (geodetic_to_enu(p[..., 0], p[..., 1], p[..., 2], origin) for p in (tx, rx, points))
        report["origin"] = list(origin)
    it, ir = row("path_tx", int) - 1, row("path_rx", int) - 1
    keep = []
    for what, pos, idx in (("transmitters", tx, it), ("receivers", rx, ir)):
        ok = np.isfinite(pos).all(1)
        if not ok.all():
            warn(f"{int((~ok).sum())} {what} without rays have no known position and are left out")
        keep.append((pos[ok], (np.cumsum(ok) - 1)[idx]))
    (tx, it), (rx, ir) = keep
    if isinstance(scene, (str, os.PathLike)):
        from ..sceneio import load_scene
        scene = load_scene(scene)

    fc, tau = row("frequency"), row("delay")
    delay = path_length(tx[it], rx[ir], points, codes) / SPEED_OF_LIGHT
    ok = np.abs(delay - tau) <= np.maximum(1e-4 * tau, 1e-11)
    if not ok.all():                                     # e.g. scattered paths kept as delay and angles
        report["delay_from_file"] = int((~ok).sum())
        delay = np.where(ok, delay, tau)
    gain = 10 ** (-row("path_loss") / 20) * np.exp(1j * row("phase_shift"))
    gain[~np.isfinite(gain)] = 0
    los = ~np.any(codes != 0, axis=1)
    (za, aa), (zd, ad) = ((np.pi / 2 - np.deg2rad(v[1]), np.deg2rad(v[0]))
                          for v in (np.asarray(d[k], float).reshape(2, M) for k in ("aoa", "aod")))
    dod, doa = unit_from_zenith_azimuth(zd, ad), unit_from_zenith_azimuth(za, aa)
    pts, codes, ntr = split_transmissions(points, codes)
    links = []
    for f in np.unique(fc):
        on = fc == f
        sign = {"auto": carrier_phase_sign(gain[on], delay[on], los[on], f), "matlab": 1, "total": -1, "path": 0}[phase]
        sign = 1 if sign is None else sign
        report["phase"][f"{f / 1e9:g} GHz"] = {1: "matlab", -1: "total", 0: "path"}[sign]
        g = gain.conj() if sign == 1 else gain
        g = g * np.exp(2j * np.pi * f * delay) if sign else g
        a = single_polarization(g)
        plist = []
        for t in range(len(tx)):
            s = on & (it == t)
            plist.append(build_paths(tx[t], rx, f, ir[s], a[s], delay[s], dod[s], doa[s], pts[s], codes[s], ntr[s]))
        links.append((tx_set, rx_set, float(f), plist))
    return make_scenario(name, scene, links, {tx_set: tx}, {rx_set: rx}, "MATLAB ray tracing", report, meta=meta)


def _material_codes(scene, faces):
    """1-based index into :data:`_MATERIALS` of reflecting faces (ids of the ray
    tracer); concrete where the surface or a match is unknown."""
    codes = np.ones(faces.shape)
    if scene is None or not faces.size:
        return codes

    def code(material):
        n = material.name.removeprefix("itu-")
        return 1 + _MATERIALS.index("loam" if n.endswith("-ground") else n if n in _MATERIALS else "concrete")
    of_face = RayTracer(scene).faces.material
    table = np.array([code(m) for m in scene.materials] or [1])
    walls = (faces >= 0) & (faces < len(of_face))
    codes[walls] = table[np.asarray(of_face, int)[faces[walls]]]
    codes[faces == GROUND] = code(scene.ground_material)
    return codes


def save_matlab(scenario, filename, fc: float | None = None, tx_set: str | None = None, rx_set: str | None = None):
    """Write one link of a scenario to a MAT-file that ``propagon_import_rays.m``
    turns into ``comm.Ray`` objects (and :func:`load_matlab` reads back).

    Path loss and phase shift are those of the vertical to vertical gain, in
    MATLAB's convention; the variable ``field`` holds the whole 2x2 matrices.
    Reflections carry the name of MATLAB's material closest to the surface
    (``"concrete"`` if there is none), because ``comm.RayTracingChannel``
    computes the loss of reflections again from it.
    Paths without vertical gain are left out. ``comm.Ray`` cannot hold walls a
    path passes through (their loss is kept) or scattering points (such paths
    become delay and angles)."""
    links = [l for l in scenario.links if (fc is None or abs(l["fc"] - fc) <= 1e-6 * fc)
             and tx_set in (None, l["tx_set"]) and rx_set in (None, l["rx_set"])]
    if len(links) != 1:
        raise ValueError(f"{len(links)} stored links match: give tx_set, rx_set and fc")
    l = links[0]
    plist = [scenario.paths(l["tx_set"], l["rx_set"], l["fc"], j) for j in range(len(scenario.device_set(l["tx_set"])))]
    parts = {k: [] for k in ("t", "r", "a", "delay", "dod", "doa", "points", "codes", "faces")}
    D = max(p.points.shape[2] for p in plist)
    for t, p in enumerate(plist):
        r, s = np.nonzero(p.valid & (np.abs(p.a[..., 0, 0]) > 0))
        pad = D - p.points.shape[2]
        for k, v in dict(t=np.full(len(r), t), r=r, a=p.a[r, s], delay=p.delay[r, s], dod=p.dod[r, s], doa=p.doa[r, s],
                         points=np.pad(p.points[r, s], ((0, 0), (0, pad), (0, 0)), constant_values=np.nan),
                         faces=np.pad(p.faces[r, s], ((0, 0), (0, D - p.faces.shape[2])), constant_values=-1),
                         codes=np.pad(p.interactions[r, s], ((0, 0), (0, pad)))).items():
            parts[k].append(v)
    q = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.lexsort((q["delay"], q["t"], q["r"]))     # receivers outside, as the MATLAB function writes
    q = {k: v[order] for k, v in q.items()}
    total = q["a"][:, 0, 0] * np.exp(-2j * np.pi * l["fc"] * q["delay"])

    def az_el(v):
        z, a = zenith_azimuth(v)
        return np.stack([np.rad2deg(a), 90 - np.rad2deg(z)])
    M = len(total)
    out = dict(format=FORMAT, coordinates="cartesian", tx=np.array([p.tx for p in plist]).T, rx=plist[0].rx.T,
               frequency=np.full((1, M), float(l["fc"])), path_loss=-20 * np.log10(np.abs(total))[None],
               phase_shift=np.mod(-np.angle(total), 2 * np.pi)[None], delay=q["delay"][None], aod=az_el(q["dod"]),
               aoa=az_el(q["doa"]), path_tx=q["t"][None] + 1.0, path_rx=q["r"][None] + 1.0,
               types=q["codes"].T.astype(float), points=np.moveaxis(q["points"], (0, 1, 2), (2, 1, 0)),
               materials=_material_codes(scenario.scene(), np.where(q["codes"] == INTER_REFLECTION, q["faces"], -1)).T,
               material_names=np.array(_MATERIALS, object)[:, None], field=np.moveaxis(q["a"], 0, 2))
    need("scipy.io").savemat(os.fspath(filename), out, do_compression=True)
    return Path(filename)
