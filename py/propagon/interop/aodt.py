"""NVIDIA Aerial Omniverse Digital Twin (AODT): result tables in and out (3.2).

AODT writes its results as Parquet tables. :func:`load_aodt` reads

* ``raypaths``: every path with its points, interaction types and the complex
  amplitudes of the 2x2 antenna polarizations;
* ``rus``, ``ues``, ``panels`` and ``patterns``: carrier, radiated power and
  antennas;
* ``cirs`` (optional): delays, used to find the length unit of the points.

Amplitudes are ``lambda / (4 pi) sqrt(P) ... exp(-j k r)``: radiated power and
propagation phase are both taken out. Whether a run contains them is checked on
its line-of-sight paths and written to ``import_report``.

The scene is an OpenUSD stage: give it as ``scene=`` (read by
:func:`~propagon.interop.usd.load_usd`). :func:`save_aodt` writes the same tables
and stage. Needs ``pyarrow`` (and ``usd-core`` for scenes):
``pip install 'propagon[interop]'``.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from ..raytrace import INTER_DIFFRACTION, INTER_REFLECTION, INTER_SCATTERING
from .base import (INTER_TRANSMISSION, build_paths, carrier_phase_sign, end_directions, make_scenario, need,
                   path_length, single_polarization, split_transmissions, warn)

_CODES = {"reflection": INTER_REFLECTION, "diffraction": INTER_DIFFRACTION, "diffuse": INTER_SCATTERING,
          "transmission": INTER_TRANSMISSION, "diffuse_vegetation": INTER_SCATTERING,
          "transmission_vegetation_in": INTER_TRANSMISSION, "transmission_vegetation_out": 0}
# the database of releases up to 1.4 numbers them
_NUMBERS = ("emission", "reflection", "diffraction", "diffuse", "reception", "transmission", "diffuse_vegetation",
            "transmission_vegetation_in", "transmission_vegetation_out")
_NAMES = {INTER_REFLECTION: "reflection", INTER_DIFFRACTION: "diffraction", INTER_SCATTERING: "diffuse"}
POLARIZED_ISOTROPIC = 5


def _table(source, name, columns=None):
    """Rows of one table as a list of dicts, or ``None`` if it is not there."""
    if isinstance(source, dict):
        t = source.get(name)
        if t is None:
            return None
        if hasattr(t, "to_pylist"):
            return t.to_pylist()
        if hasattr(t, "to_dict"):                       # pandas
            return t.to_dict("records")
        if isinstance(t, dict):
            return [dict(zip(t, row)) for row in zip(*t.values())]
        return list(t)
    pq = need("pyarrow.parquet")
    root = Path(source)
    files = [f for f in (root / f"{name}.parquet",) if f.is_file()]
    if not files and (root / name).is_dir():
        files = sorted((root / name).rglob("*.parquet"))
    if not files:
        files = sorted(root.glob(f"{name}[-_.]*.parquet"))
    rows = []
    for f in files:
        pf = pq.ParquetFile(f)
        have = set(pf.schema_arrow.names)
        rows += pf.read(columns=[c for c in columns if c in have] if columns else None).to_pylist()
    return rows if files else None


def _tuple(t):
    """A tuple column: Parquet stores it as a list or as a struct."""
    return tuple(t.values()) if isinstance(t, dict) else tuple(t)


def _kind(t):
    return _NUMBERS[t] if isinstance(t, (int, np.integer)) else str(t).lower()


def _antennas(rows, panels, patterns, what, report):
    """Jones vectors (theta, phi) of the polarizations of one side, or ``None``
    when only the first one can be used, as vertical."""
    used = {int(p) for r in rows for p in (r.get("panel") or [])}
    ps = [p for p in panels or [] if int(p["panel_id"]) in used]
    if not ps:
        warn(f"no antenna panel for the {what}: the first polarization is taken as vertical")
        return None
    kinds = {int(p["pattern_id"]): int(p["pattern_type"]) for p in patterns or []}
    types = sorted({kinds.get(int(i), int(i)) for p in ps for i in p.get("antenna_pattern_indices") or []})
    report["pattern_types"][what] = types
    if set(types) - {0, POLARIZED_ISOTROPIC}:
        warn(f"the {what} antennas are not isotropic (pattern types {types}): their patterns stay in the path gains. "
             "Use isotropic antennas in AODT and apply antennas in Propagon")
    rolls = {(int(p.get("dual_polarized") or 0), float(p.get("antenna_roll_angle_first_polz") or 0.0),
              float(p.get("antenna_roll_angle_second_polz") or 0.0)) for p in ps}
    if len(rolls) == 1:
        dual, r1, r2 = rolls.pop()
        if dual and types == [POLARIZED_ISOTROPIC] and abs(np.sin(r2 - r1)) > 0.1:
            return np.array([[np.cos(r1), np.sin(r1)], [np.cos(r2), np.sin(r2)]])
        if abs(np.sin(r1)) < 1e-3:
            return None
    warn(f"the first polarization of the {what} antennas is not vertical: its gain is stored as if it were")
    return None


def load_aodt(source, scene=None, fc: float | None = None, time: int | None = None, name: str = "aodt",
              meters_per_unit: float | None = None, remove_power: bool | str = "auto", tx_set: str = "ru",
              rx_set: str = "ue"):
    """AODT results as a scenario: radio units become the transmitter set
    ``tx_set``, user terminals the receiver set ``rx_set``.

    ``source``: a folder with one Parquet file ``<table>.parquet`` (or a folder
    ``<table>/`` of them) per table, or a dict of tables (Arrow, pandas or lists
    of rows) as read from the catalog. ``scene``: a USD file or a
    :class:`~propagon.scene.Scene`.

    One time step is loaded: ``time`` is its ``time_idx`` (default: the first).
    ``fc`` replaces the reference frequency of the panels. ``meters_per_unit``:
    length unit of the points; found from the USD stage or the ``cirs`` delays
    if not given. ``remove_power``: whether amplitudes contain the square root of
    the radiated power (``"auto"``: decided from line-of-sight paths).

    Panels with several elements store paths per element pair. The first pair is
    used: Propagon adds arrays afterwards. The full 2x2 field matrix is known
    when both ends have two polarized isotropic antennas (pattern type 5);
    otherwise only its vertical entry."""
    from ..atlas import DeviceSet
    rays = _table(source, "raypaths", ["time_idx", "ru_id", "ue_id", "ru_ant_el", "ue_ant_el", "interaction_types",
                                       "points", "ampl_re", "ampl_im"])
    if not rays:
        raise FileNotFoundError("no raypaths table (or an empty one): enable the raypaths output in AODT")
    rus, ues = _table(source, "rus") or [], _table(source, "ues") or []
    panels, patterns = _table(source, "panels"), _table(source, "patterns")
    report = dict(pattern_types={})
    times = sorted({int(r["time_idx"]) for r in rays})
    if time is None:
        time = times[0]
        if len(times) > 1:
            warn(f"the tables hold {len(times)} time steps: loading time_idx {time} (choose with time=)")
    rays = [r for r in rays if int(r["time_idx"]) == time]
    if not rays:
        raise ValueError(f"no paths at time_idx {time}; available: {times[0]} ... {times[-1]}")
    report["time_idx"] = int(time)

    if fc is None:
        freqs = {float(p["reference_freq"]) for p in panels or [] if p.get("reference_freq")
                 and any(int(p["panel_id"]) in (r.get("panel") or []) for r in rus)}
        if len(freqs) != 1:
            raise ValueError(f"no single carrier in the panels table ({sorted(freqs)}): give fc")
        fc = freqs.pop()
    fc = float(fc)

    # first element pair of every link
    first, pairs = {}, set()
    for r in rays:
        el = _tuple(r["ru_ant_el"]) + _tuple(r["ue_ant_el"])
        pairs.add(el)
        k = (int(r["ru_id"]), int(r["ue_id"]))
        first[k] = min(first.get(k, el), el)
    report["element_pairs"] = len(pairs)
    rays = [r for r in rays if _tuple(r["ru_ant_el"]) + _tuple(r["ue_ant_el"]) == first[int(r["ru_id"]), int(r["ue_id"])]]

    M = len(rays)
    D = max(max(len(r["points"]) for r in rays) - 2, 1)
    pts, codes = np.full((M, D, 3), np.nan), np.zeros((M, D), int)
    ends = np.zeros((M, 2, 3))
    ampl = np.zeros((M, 4), complex)
    for m, r in enumerate(rays):
        p = np.array([_tuple(q) for q in r["points"]], float)
        kinds = [_kind(t) for t in r["interaction_types"]]
        if len(kinds) != len(p) or len(p) < 2 or kinds[0] != "emission" or kinds[-1] != "reception":
            raise ValueError(f"path {m}: expected points from emission to reception, got {kinds}")
        ends[m] = p[0], p[-1]
        pts[m, :len(p) - 2] = p[1:-1]
        for d, k in enumerate(kinds[1:-1]):
            if k not in _CODES:
                raise ValueError(f"unknown interaction type {k!r}")
            codes[m, d] = _CODES[k]
        re_, im_ = np.asarray(r["ampl_re"], float), np.asarray(r["ampl_im"], float)
        ampl[m, :len(re_)] = re_ + 1j * im_

    ids_t, it = np.unique([int(r["ru_id"]) for r in rays], return_inverse=True)
    ids_r, ir = np.unique([int(r["ue_id"]) for r in rays], return_inverse=True)
    unit = _length_unit(source, meters_per_unit, scene, time, ends, pts, codes, report)
    ends, pts = ends * unit, pts * unit
    if isinstance(scene, (str, os.PathLike)):
        from .usd import load_usd
        scene = load_usd(scene)
    if scene is not None:
        report["scene"] = getattr(scene, "import_report", {})

    tx = np.array([ends[it == k, 0][0] for k in range(len(ids_t))])
    rx = np.array([ends[ir == k, 1][0] for k in range(len(ids_r))])
    extra = _silent_terminals(ues, dict(zip(ids_r.tolist(), rx)), unit)
    lost = sorted({int(u["ID"]) for u in ues} - set(ids_r.tolist()) - set(extra))
    if lost:
        warn(f"{len(lost)} moving terminals without paths at this time step are left out")
        report["terminals_left_out"] = lost
    if extra:                                            # keep identifiers in increasing order
        every = np.r_[ids_r, list(extra)]
        order = np.argsort(every)
        rx = np.vstack([rx, list(extra.values())])[order]
        ir = np.argsort(order)[ir]
        ids_r = every[order]
    delay = path_length(ends[:, 0], ends[:, 1], pts, codes) / SPEED_OF_LIGHT

    by_id = {int(r["ID"]): r for r in rus}
    Jt = _antennas([by_id[i] for i in ids_t.tolist() if i in by_id], panels, patterns, "RU", report)
    Jr = _antennas([u for u in ues if int(u["ID"]) in set(ids_r.tolist())], panels, patterns, "UE", report)
    A = ampl.reshape(M, 2, 2)
    full = Jt is not None and Jr is not None and np.any(A[:, 1, 1])
    report["polarization"] = "full" if full else "vertical only"
    a = (np.linalg.inv(Jr) @ A @ np.linalg.inv(Jt).T) if full else single_polarization(A[:, 0, 0])

    los = ~np.any(codes != 0, axis=1)
    sign = carrier_phase_sign(a[:, 0, 0], delay, los, fc)
    report["propagation_phase"] = {None: "assumed", 0: "not in the file"}.get(sign, "removed")
    if sign == 1:
        a = a.conj()
    if sign != 0:
        a = a * np.exp(2j * np.pi * fc * delay)[:, None, None]
    if set(by_id) - set(ids_t.tolist()):
        warn(f"radio units {sorted(set(by_id) - set(ids_t.tolist()))} have no paths and are left out")
    power = np.array([float((by_id.get(int(i)) or {}).get("radiated_power") or 1.0) for i in ids_t])
    a = a / np.sqrt(_power_in_amplitudes(a, delay, los, fc, power[it], remove_power, report))[:, None, None]

    pts, codes, ntr = split_transmissions(pts, codes)
    plist = []
    for t in range(len(ids_t)):
        on = it == t
        dod, doa = end_directions(tx[t], rx[ir[on]], pts[on], codes[on])
        plist.append(build_paths(tx[t], rx, fc, ir[on], a[on], delay[on], dod, doa, pts[on], codes[on], ntr[on]))
    sets = ({tx_set: DeviceSet(tx_set, tx, kind="bs", info=dict(aodt_ids=ids_t.tolist(), radiated_power_w=power.tolist()))},
            {rx_set: DeviceSet(rx_set, rx, info=dict(aodt_ids=ids_r.tolist()))})
    return make_scenario(name, scene, [(tx_set, rx_set, fc, plist)], *sets, "NVIDIA Aerial Omniverse Digital Twin",
                         report)


def _silent_terminals(ues, seen, unit):
    """Antenna positions of standing terminals without any path: their route
    point plus the offset between route point and antenna of the others."""
    at = {}
    for u in ues:
        route = np.array([_tuple(q) for b in u.get("route_positions") or [] for q in b], float).reshape(-1, 3) * unit
        if len(route) and np.ptp(route, axis=0).max() < 1e-3:
            at[int(u["ID"])] = route[0]
    off = np.array([seen[i] - at[i] for i in at if i in seen])
    if not len(off) or np.ptp(off, axis=0).max() > 0.02:
        return {}
    return {i: p + np.median(off, axis=0) for i, p in at.items() if i not in seen}


def _length_unit(source, given, scene, time, ends, pts, codes, report):
    """Metres per unit of the points."""
    def done(u, how):
        report["meters_per_unit"], report["unit_from"] = float(u), how
        return float(u)
    if given is not None:
        return done(given, "argument")
    if isinstance(scene, (str, os.PathLike)):
        need("pxr")
        from pxr import Usd, UsdGeom
        return done(UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(str(scene))), "stage")
    cirs = _table(source, "cirs", ["time_idx", "cir_delay"])
    tau = [min(c["cir_delay"]) for c in cirs or [] if int(c["time_idx"]) == time and len(c["cir_delay"])]
    if tau:
        # shortest path of all in both tables
        u = min(tau) * SPEED_OF_LIGHT / path_length(ends[:, 0], ends[:, 1], pts, codes).min()
        for nice in (1.0, 0.01, 0.001, 0.0254, 0.3048):
            if abs(u / nice - 1) < 0.02:
                return done(nice, "cirs delays")
        return done(u, "cirs delays")
    warn("the length unit of the points is not known: centimetres assumed, the default of USD (give meters_per_unit)")
    return done(0.01, "assumed")


def _power_in_amplitudes(a, delay, los, fc, power, remove, report):
    if remove is True or remove is False:
        report["radiated_power"] = "removed" if remove else "kept"
        return power if remove else np.ones_like(power)
    if np.allclose(power, 1.0):
        report["radiated_power"] = "1 W"
        return power
    g = np.abs(a[los, 0, 0]) ** 2
    if len(g):
        ratio = g * (4 * np.pi * fc * delay[los]) ** 2
        off = [abs(np.median(10 * np.log10(np.maximum(ratio / p, 1e-30)))) for p in (power[los], 1.0)]
        if min(off) < 1.0:
            report["radiated_power"] = "removed" if off[0] <= off[1] else "not in the file"
            return power if off[0] <= off[1] else np.ones_like(power)
        warn(f"line-of-sight gains are {min(off):.1f} dB away from free space with isotropic antennas: antenna "
             "patterns or a power split are still in the path gains")
    report["radiated_power"] = "removed"
    return power


def save_aodt(scenario, folder, fc: float | None = None, power_w: float = 1.0) -> Path:
    """Write a scenario as AODT result tables: ``raypaths``, ``cirs``, ``rus``,
    ``ues``, ``panels``, ``patterns`` and ``time_info`` (Parquet), and the scene as
    ``scene.usd``. Points are in centimetres, antennas are one pair of polarized
    isotropic elements (0 and 90 degrees) at both ends. All transmitter and
    receiver sets of the carrier ``fc`` are written with running identifiers."""
    pa, pq = need("pyarrow"), need("pyarrow.parquet")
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
    ids = {}
    for role, key in (("tx", "tx_set"), ("rx", "rx_set")):
        n = 0
        for l in links:
            if (role, l[key]) not in ids:
                ids[role, l[key]] = n
                n += len(scenario.device_set(l[key]))
    rays, cirs = [], []
    for l in links:
        for t in range(len(scenario.device_set(l["tx_set"]))):
            p = scenario.paths(l["tx_set"], l["rx_set"], l["fc"], t)
            amp = np.sqrt(power_w) * p.a * np.exp(-2j * np.pi * p.fc * p.delay)[..., None, None]
            for i in range(p.n_rx):
                idx = np.nonzero(p.valid[i])[0]
                key = dict(time_idx=0, ru_id=ids["tx", l["tx_set"]] + t, ue_id=ids["rx", l["rx_set"]] + i)
                for j in idx:
                    c = [int(x) for x in p.interactions[i, j] if x]
                    xyz = np.vstack([p.tx, p.points[i, j][:len(c)], p.rx[i]]) * 100.0
                    e = amp[i, j].ravel()
                    rays.append(dict(key, ru_ant_el=[0, 0], ue_ant_el=[0, 0],
                                     interaction_types=["emission"] + [_NAMES[x] for x in c] + ["reception"],
                                     points=xyz.tolist(), ampl_re=e.real.tolist(), ampl_im=e.imag.tolist()))
                for q in range(4):
                    e = amp[i, idx, q // 2, q % 2]
                    cirs.append(dict(key, ru_ant_el=[0, 0, q % 2], ue_ant_el=[0, 0, q // 2], cir_re=e.real.tolist(),
                                     cir_im=e.imag.tolist(), cir_delay=p.delay[i, idx].tolist()))
    pos = {role: np.vstack([scenario.device_set(k).positions for r, k in ids if r == role]) for role in ("tx", "rx")}
    panel = dict(panel_id=0, panel_name="panel_0", antenna_names=["polarized_isotropic"], antenna_pattern_indices=[0],
                 reference_freq=float(fc), dual_polarized=1, num_loc_antenna_horz=1, num_loc_antenna_vert=1,
                 antenna_spacing_horz=50 * SPEED_OF_LIGHT / fc, antenna_spacing_vert=50 * SPEED_OF_LIGHT / fc,
                 antenna_roll_angle_first_polz=0.0, antenna_roll_angle_second_polz=np.pi / 2)
    f32, u32 = pa.float32(), pa.uint32()
    ints, floats, xyz = pa.list_(u32), pa.list_(f32), pa.list_(pa.list_(f32))
    link = [("time_idx", u32), ("ru_id", u32), ("ue_id", u32), ("ru_ant_el", ints), ("ue_ant_el", ints)]
    tables = {
        "raypaths": (rays, link + [("interaction_types", pa.list_(pa.string())), ("points", xyz), ("ampl_re", floats),
                                   ("ampl_im", floats)]),
        "cirs": (cirs, link + [("cir_re", floats), ("cir_im", floats), ("cir_delay", floats)]),
        "rus": ([dict(ID=i, subcarrier_spacing=30e3, fft_size=4096, radiated_power=power_w, height=0.0, mech_azimuth=0.0,
                      mech_tilt=0.0, panel=[0], position=(q * 100).tolist()) for i, q in enumerate(pos["tx"])],
                [("ID", u32), ("subcarrier_spacing", f32), ("fft_size", u32), ("radiated_power", f32), ("height", f32),
                 ("mech_azimuth", f32), ("mech_tilt", f32), ("panel", ints), ("position", floats)]),
        "ues": ([dict(ID=i, is_manual=True, radiated_power=0.2, height=float(q[2]), mech_tilt=0.0, panel=[0],
                      batch_indices=[0], route_positions=[[(q * 100).tolist()]], route_speeds=[[0.0]],
                      route_times=[[0.0]]) for i, q in enumerate(pos["rx"])],
                [("ID", u32), ("is_manual", pa.bool_()), ("radiated_power", f32), ("height", f32), ("mech_tilt", f32),
                 ("panel", ints), ("batch_indices", ints), ("route_positions", pa.list_(xyz)),
                 ("route_speeds", pa.list_(floats)), ("route_times", pa.list_(floats))]),
        "panels": ([panel], [("panel_id", u32), ("panel_name", pa.string()), ("antenna_names", pa.list_(pa.string())),
                             ("antenna_pattern_indices", ints), ("reference_freq", f32), ("dual_polarized", pa.uint8()),
                             ("num_loc_antenna_horz", u32), ("num_loc_antenna_vert", u32),
                             ("antenna_spacing_horz", f32), ("antenna_spacing_vert", f32),
                             ("antenna_roll_angle_first_polz", f32), ("antenna_roll_angle_second_polz", f32)]),
        "patterns": ([dict(pattern_id=0, pattern_type=POLARIZED_ISOTROPIC)], [("pattern_id", u32), ("pattern_type", u32)]),
        "time_info": ([dict(time_idx=0, batch_idx=0, slot_idx=0, symbol_idx=0)],
                      [(k, u32) for k in ("time_idx", "batch_idx", "slot_idx", "symbol_idx")]),
    }
    for k, (rows, schema) in tables.items():
        pq.write_table(pa.Table.from_pylist(rows, schema=pa.schema(schema)), folder / f"{k}.parquet")
    if scenario._scene_man is not None:
        from .usd import save_usd
        save_usd(scenario.scene(), folder / "scene.usd")
    return folder
