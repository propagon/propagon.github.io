"""Dataset generator (2.11): trace once, compute many times.

A parameter file (TOML, JSON, YAML or a dict) turns a stored scenario into
channels for any antenna arrays, orientations, OFDM numerology and bandwidth.
Nothing is random, so the same scenario and parameters always give the same
channels, bit for bit.

.. code-block:: toml

    [scenario]
    tx_set = "bs"          # transmitter set of the scenario
    rx_set = "grid"        # receiver set
    carrier = 28e9         # one of the stored carriers (Hz)
    tx_index = [0]         # transmitters to use ("all" for every one)
    rx_index = "all"       # receivers: "all", a list, or {"start": 0, "stop": 1000, "step": 2}

    [tx_array]             # propagon.AntennaArray keywords
    rows = 4
    cols = 8
    polarization = "X"
    element = "3gpp"
    orientation = [0, 10, 0]   # bearing, downtilt, slant (deg), or "toward_center", or "stored"

    [rx_array]
    rows = 1
    cols = 2

    [ofdm]
    subcarriers = 64       # number of subcarriers kept
    spacing = 120e3        # subcarrier spacing (Hz); or bandwidth = 100e6
    selected = "all"       # or a list of subcarrier indices
    excess_delay = true    # time reference at the first path of each link

    [output]
    kind = "ofdm"          # "ofdm" (H per subcarrier), "cir" (band-limited taps) or "paths"
    taps = 32              # for "cir"
    dtype = "complex64"

Instead of ``AntennaArray`` keywords, an array table can hold

* ``kind = "3gpp-mmw"`` (or ``"dipole"``, ``"patch"``, ...) with the keywords of that
  array of :mod:`propagon.arrayant`;
* ``file = "antenna.xml"``: a measured or simulated array in a QDANT file (``number``
  picks one of several in the file, from 0);
* in Python, ``array = ...`` with any array object, or the object in place of the table.

``H`` has the shape ``(n_tx, n_rx, n_rx_ports, n_tx_ports, n_subcarriers)``.
The channel of every path is exactly the one of
:meth:`propagon.Paths.to_channel` (antenna field patterns, array phases, the
2x2 polarization matrix, the carrier phase), so a generated dataset matches a
fresh trace.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from ..config import _parse
from ..geometry import SPEED_OF_LIGHT

DEFAULTS = {
    "scenario": {"tx_set": None, "rx_set": None, "carrier": None, "tx_index": "all", "rx_index": "all"},
    "tx_array": {"rows": 1, "cols": 1, "polarization": "V", "element": "omni", "orientation": "stored"},
    "rx_array": {"rows": 1, "cols": 1, "polarization": "V", "element": "omni", "orientation": "stored"},
    "ofdm": {"subcarriers": 64, "spacing": None, "bandwidth": 100e6, "selected": "all", "excess_delay": True},
    "output": {"kind": "ofdm", "taps": 32, "dtype": "complex64"},
    "paths": {"kinds": None, "max_order": None, "min_power_db": None, "max_paths": None,
              "tx_fov": None, "rx_fov": None},
}


def merge_section(p: dict, sec: str, vals):
    """Update section ``sec`` of the parameters ``p``. An array given by its ``kind``,
    ``file`` or ``array`` replaces the previous one, except for its orientation."""
    if sec in ("tx_array", "rx_array"):
        if hasattr(vals, "field_gcs"):
            vals = {"array": vals}
        if isinstance(vals, dict) and any(vals.get(k) is not None for k in ("kind", "file", "array")):
            p[sec] = {"orientation": p.get(sec, {}).get("orientation", "stored")}
    if not isinstance(vals, dict):
        raise ValueError(f"parameter section {sec!r} must be a table")
    p.setdefault(sec, {}).update(vals)


def copy_params(p: dict) -> dict:
    """An independent copy of the parameters (array objects are shared)."""
    return {sec: {k: v if k == "array" else copy.deepcopy(v) for k, v in vals.items()} for sec, vals in p.items()}


def read_params(params=None, **overrides) -> dict:
    """Merge a parameter file (path to TOML/JSON/YAML, or dict) with the defaults.
    ``overrides`` like ``ofdm={"subcarriers": 128}`` update single sections."""
    p = copy.deepcopy(DEFAULTS)
    src = {}
    if isinstance(params, dict):
        src = params
    elif params is not None:
        src = _parse(Path(params).read_text(encoding="utf-8"), Path(params).suffix.lower())
    for sec, vals in list(src.items()) + list(overrides.items()):
        merge_section(p, sec, vals)
    return p


def make_array(spec: dict, fc: float):
    """An antenna array from a parameter table (``orientation`` is ignored here)."""
    from .. import arrayant
    from ..antenna import AntennaArray
    s = {k: v for k, v in spec.items() if k != "orientation" and not (k in ("kind", "file", "array") and v is None)}
    if "array" in s:
        if not hasattr(s["array"], "field_gcs"):
            raise ValueError("this dataset was made with an antenna array object, which its file does not hold: "
                             "pass the array again, ds.with_params(tx_array=...)")
        return s["array"].with_fc(fc)
    if "file" in s:
        arrays, _ = arrayant.read_qdant(s["file"])
        return arrays[int(s.get("number", 0))].with_fc(fc)
    if "kind" in s:
        s.setdefault("fc", fc)
        return arrayant.generate(s.pop("kind"), **s).with_fc(fc)
    if "spacing" in s:
        sp = s.pop("spacing")
        s.setdefault("v_spacing", sp)
        s.setdefault("h_spacing", sp)
    return AntennaArray(**s).with_fc(fc)


def _index(spec, n):
    if spec in (None, "all"):
        return np.arange(n)
    if isinstance(spec, dict):
        return np.arange(n)[slice(spec.get("start"), spec.get("stop"), spec.get("step"))]
    idx = np.atleast_1d(np.asarray(spec, int))
    if idx.size and (idx.min() < -n or idx.max() >= n):
        raise IndexError(f"index out of range for {n} devices")
    return idx % n if idx.size else idx


def _orientations(spec, devices, other, idx):
    """``(len(idx), 3)`` orientations from a parameter value."""
    if spec is None or isinstance(spec, str) and spec == "stored":
        return devices.orientations[idx]
    if isinstance(spec, str) and spec == "toward_center":
        c = other.positions.mean(0)
        d = c[None] - devices.positions[idx]
        bearing = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        down = np.degrees(np.arctan2(-d[:, 2], np.hypot(d[:, 0], d[:, 1])))
        return np.c_[bearing, np.clip(down, -90, 90), np.zeros(len(idx))]
    o = np.asarray(spec, float)
    return np.broadcast_to(o, (len(idx), 3)).copy() if o.ndim == 1 else o[idx]


def subcarrier_offsets(ofdm: dict) -> np.ndarray:
    """Baseband subcarrier frequencies (Hz) relative to the carrier."""
    n = int(ofdm["subcarriers"])
    if ofdm.get("spacing"):
        df = float(ofdm["spacing"])
    else:
        df = float(ofdm["bandwidth"]) / n
    f = (np.arange(n) - n / 2) * df
    sel = ofdm.get("selected", "all")
    if sel not in (None, "all"):
        f = f[np.atleast_1d(np.asarray(sel, int))]
    return f


def path_mask(flat: dict, spec: dict, tx_pos=None, rx_pos=None, ridx=None) -> np.ndarray:
    """Rows of ``flat`` kept by the ``[paths]`` filters: ``kinds`` (names or
    codes), ``max_order``, ``min_power_db`` (path gain), ``tx_fov`` /
    ``rx_fov`` = ``[azimuth centre, azimuth width, elevation centre,
    elevation width]`` in degrees (departure / arrival directions)."""
    from ..raytrace import KIND_NAMES
    m = np.ones(len(flat["delay"]), bool)
    if spec.get("kinds") is not None:
        codes = {v.lower(): k for k, v in KIND_NAMES.items()}
        want = [codes[k.lower()] if isinstance(k, str) else int(k) for k in spec["kinds"]]
        m &= np.isin(flat["kind"], want)
    if spec.get("max_order") is not None:
        m &= flat["order"] <= int(spec["max_order"])
    if spec.get("min_power_db") is not None:
        g = 0.5 * np.sum(np.abs(flat["a"]) ** 2, axis=(1, 2))
        with np.errstate(divide="ignore"):
            m &= 10 * np.log10(g) >= float(spec["min_power_db"])
    for key, d in (("tx_fov", "dod"), ("rx_fov", "doa")):
        fov = spec.get(key)
        if fov is None:
            continue
        v = flat[d].astype(float)
        az = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        el = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
        a0, aw, e0, ew = (list(fov) + [0.0, 180.0])[:4]
        daz = (az - a0 + 180) % 360 - 180
        m &= (np.abs(daz) <= aw / 2) & (np.abs(el - e0) <= ew / 2)
    return m


def path_channels(flat, rows, tx_array, rx_array, tx_orient, rx_orient, fc):
    """Per-path MIMO coefficients ``(M, U, S)`` (as :meth:`Paths.to_channel`,
    carrier phase included) for the given rows of a flat link. ``tx_orient`` /
    ``rx_orient``: ``(M, 3)`` orientation of the transmitter / receiver of each row."""
    dod = flat["dod"][rows].astype(float)
    doa = flat["doa"][rows].astype(float)
    A = flat["a"][rows].astype(complex)
    tau = flat["delay"][rows]
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    M = len(rows)
    S, U = tx_array.positions_gcs((0, 0, 0)).shape[0], rx_array.positions_gcs((0, 0, 0)).shape[0]
    G = np.zeros((M, U, S), complex)
    # group rows by orientation (one per device), so each pattern call is vectorised
    keys = np.c_[tx_orient, rx_orient]
    uk, inv = np.unique(keys, axis=0, return_inverse=True)
    for g, key in enumerate(uk):
        sel = np.nonzero(inv.ravel() == g)[0]
        ot, orr = tuple(key[:3]), tuple(key[3:])
        Ft_t, Ft_p = tx_array.field_gcs(dod[sel], ot)
        Fr_t, Fr_p = rx_array.field_gcs(doa[sel], orr)
        ph_t = np.exp(1j * k * dod[sel] @ tx_array.positions_gcs(ot).T)
        ph_r = np.exp(1j * k * doa[sel] @ rx_array.positions_gcs(orr).T)
        a = A[sel]
        Gs = (Fr_t[:, :, None] * (a[:, 0, 0, None, None] * Ft_t[:, None] + a[:, 0, 1, None, None] * Ft_p[:, None])
              + Fr_p[:, :, None] * (a[:, 1, 0, None, None] * Ft_t[:, None] + a[:, 1, 1, None, None] * Ft_p[:, None]))
        G[sel] = Gs * ph_r[:, :, None] * ph_t[:, None, :]
    G *= np.exp(-2j * np.pi * fc * tau)[:, None, None]
    W_tx, W_rx = tx_array.port_weights(), rx_array.port_weights()
    if W_tx is not None:
        G = np.einsum("mus,sb->mub", G, W_tx)
    if W_rx is not None:
        G = np.einsum("mus,ua->mas", G, W_rx)
    return G


def generate(scenario, params=None, max_elements: int = 20_000_000, **overrides):
    """Channels from a stored scenario (see the module notes); returns a
    :class:`propagon.atlas.Dataset`."""
    from .dataset import Dataset
    p = read_params(params, **overrides)
    s = p["scenario"]
    tx_set = s["tx_set"] or next(iter(scenario.tx_sets))
    rx_set = s["rx_set"] or next((r for r in scenario.rx_sets if r != tx_set), next(iter(scenario.rx_sets)))
    fc = float(s["carrier"] or scenario.carriers[0])
    link = scenario._link(tx_set, rx_set, fc)
    fc = float(link["fc"])
    tx, rx = scenario.device_set(tx_set), scenario.device_set(rx_set)
    ti, ri = _index(s.get("tx_index"), len(tx)), _index(s.get("rx_index"), len(rx))
    flat = scenario.link_arrays(tx_set, rx_set, fc)
    off = flat["offsets"]
    n_rx_all = len(rx)
    # rows of the selected links, in (tx, rx) order
    lo = off[(ti[:, None] * n_rx_all + ri[None]).ravel()]
    hi = off[(ti[:, None] * n_rx_all + ri[None]).ravel() + 1]
    rows = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if len(lo) else np.zeros(0, int)
    link_of_row = np.repeat(np.arange(len(lo)), hi - lo)
    sub = {k: flat[k][rows] for k in flat if k != "offsets"}
    keep = path_mask(sub, p["paths"])
    if p["paths"].get("max_paths"):
        g = 0.5 * np.sum(np.abs(sub["a"]) ** 2, axis=(1, 2))
        g = np.where(keep, g, -1)
        order = np.lexsort((-g, link_of_row))
        rank = np.empty(len(order), int)
        starts = np.r_[0, np.cumsum(np.bincount(link_of_row, minlength=len(lo)))[:-1]]
        rank[order] = np.arange(len(order)) - starts[link_of_row[order]]
        keep &= rank < int(p["paths"]["max_paths"])
    sub = {k: v[keep] for k, v in sub.items()}
    link_of_row = link_of_row[keep]
    counts = np.bincount(link_of_row, minlength=len(lo))
    sub["offsets"] = np.r_[0, np.cumsum(counts)].astype(np.intp)
    ds = Dataset._from_selection(scenario.name, scenario.meta.get("sha256"), p, tx_set, rx_set, fc,
                                 ti, ri, tx, rx, sub, max_elements=max_elements)
    ds.origin = scenario.meta.get("origin")
    return ds


def compute_channels(ds, max_elements: int = 20_000_000):
    """Fill ``ds.H`` from its paths and parameters (used by :func:`generate`
    and after dataset tools change the paths)."""
    p = ds.params
    kind = p["output"]["kind"]
    if kind == "paths":
        ds.H = None
        return ds
    fc = ds.fc
    tx_arr, rx_arr = make_array(p["tx_array"], fc), make_array(p["rx_array"], fc)
    n_tx, n_rx = len(ds.tx_index), len(ds.rx_index)
    S = tx_arr.n_ports if hasattr(tx_arr, "n_ports") else tx_arr.positions_gcs((0, 0, 0)).shape[0]
    U = rx_arr.n_ports if hasattr(rx_arr, "n_ports") else rx_arr.positions_gcs((0, 0, 0)).shape[0]
    to = ds.tx_orientations
    ro = ds.rx_orientations
    f = subcarrier_offsets(p["ofdm"])
    if kind == "cir":
        n_taps = int(p["output"].get("taps", 32))
        bw = float(p["ofdm"]["spacing"]) * int(p["ofdm"]["subcarriers"]) if p["ofdm"].get("spacing") \
            else float(p["ofdm"]["bandwidth"])
        K = n_taps
    else:
        K = len(f)
    dtype = np.dtype(p["output"].get("dtype", "complex64"))
    H = np.zeros((n_tx, n_rx, U, S, K), dtype)
    off = ds.paths["offsets"]
    n_links = n_tx * n_rx
    per_link = max(1, int(np.mean(np.diff(off)))) if len(off) > 1 and off[-1] else 1
    step = max(1, max_elements // max(per_link * U * S * K, 1))
    excess = bool(p["ofdm"].get("excess_delay", True))
    for l0 in range(0, n_links, step):
        l1 = min(n_links, l0 + step)
        r0, r1 = off[l0], off[l1]
        if r1 == r0:
            continue
        rows = np.arange(r0, r1)
        lnk = np.repeat(np.arange(l0, l1), np.diff(off[l0:l1 + 1]))
        t_of, r_of = lnk // n_rx, lnk % n_rx
        G = path_channels(ds.paths, rows, tx_arr, rx_arr, to[t_of], ro[r_of], fc)     # (m, U, S)
        tau = ds.paths["delay"][rows]
        if excess:
            first = np.full(n_links, np.inf)
            np.minimum.at(first, lnk, tau)
            tau = tau - first[lnk]
        if kind == "cir":
            n = np.arange(K)
            ker = np.sinc(bw * tau[:, None] - n[None])                            # (m, K)
        else:
            ker = np.exp(-2j * np.pi * f[None] * tau[:, None])                     # (m, K)
        contrib = G[..., None] * ker[:, None, None, :]
        acc = np.zeros((l1 - l0, U, S, K), complex)
        np.add.at(acc, lnk - l0, contrib)
        flat_idx = np.arange(l0, l1)
        H.reshape(n_links, U, S, K)[flat_idx] = acc.astype(dtype)
    ds.H = H
    ds.freqs = f if kind != "cir" else None
    return ds
