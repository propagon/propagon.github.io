"""Export channels to network simulators and plain files.

* :func:`export_ns3_qd` writes the quasi-deterministic (Q-D) trace layout read
  by the ns-3 ``QdChannelModel`` (SIGNET ``qd-channel`` module, used with
  ns-3's 3GPP spectrum and NR/mmWave modules). Layout, as that reader expects
  it (the format is documented here from the reader's behaviour; no code is
  copied)::

      <folder>/<scenario>Input/paraCfgCurrent.txt     tab separated, header line, then
                                                       numberOfTimeDivisions, totalTimeDuration [s],
                                                       carrierFrequency [Hz]
      <folder>/<scenario>Output/Ns3/NodesPosition/NodesPosition.csv   x,y,z per node (no header)
      <folder>/<scenario>Output/Ns3/QdFiles/Tx<i>Rx<j>.txt            per time step:
          number of paths
          delays [s]                    (comma separated, omitted when there are no paths)
          path gains [dB, power]
          phases [rad]                  (ns-3 adds -2 pi f tau itself)
          zenith of departure [deg]     (ns-3 "inclination")
          azimuth of departure [deg]
          zenith of arrival [deg]
          azimuth of arrival [deg]

  Node ``i`` is row ``i`` of NodesPosition.csv; ns-3 matches it to the node
  installed at exactly that position. Both directions ``TxiRxj`` and
  ``TxjRxi`` are written (angles swapped). Antenna patterns are not included:
  ns-3 applies its own arrays.
* :func:`export_paths_csv` writes one row per path (any :class:`Paths`).
* :func:`read_paths_csv` turns such a table, from Propagon or any other ray
  tracer, into channels.
* :func:`read_ns3_qd` reads the layout back (round trip, checks).
"""
from __future__ import annotations

import csv
import os

import numpy as np

from .geometry import angles_of


def _fmt(v):
    return ",".join(repr(float(x)) for x in v)


def _rays_from_paths(paths, i):
    v = paths.valid[i]
    g = paths.path_gain()[i, v]
    th_d, ph_d = angles_of(paths.dod[i, v])
    th_a, ph_a = angles_of(paths.doa[i, v])
    keep = g > 0
    with np.errstate(divide="ignore"):
        return dict(delay=paths.delay[i, v][keep], gain_db=10 * np.log10(g[keep]),
                    phase=np.angle(paths.a[i, v, 0, 0])[keep],
                    zod=np.rad2deg(th_d)[keep], aod=np.rad2deg(ph_d)[keep],
                    zoa=np.rad2deg(th_a)[keep], aoa=np.rad2deg(ph_a)[keep])


def _rays_from_channel(ch, t):
    """Single-port channel (omni arrays): path gain and phase from the
    coefficients (propagation phase removed), angles from ``path_info``."""
    c = ch.coeff[t, 0, 0]
    tau = ch.delays[t]
    info = ch.path_info

    def ang(k):
        a = np.asarray(info[k], float)
        return a[t] if a.ndim == 2 else a
    g = np.abs(c) ** 2
    keep = g > 0
    with np.errstate(divide="ignore"):
        return dict(delay=tau[keep], gain_db=10 * np.log10(g[keep]),
                    phase=np.angle(c * np.exp(2j * np.pi * ch.fc * tau))[keep],
                    zod=ang("zod")[keep], aod=ang("aod")[keep], zoa=ang("zoa")[keep], aoa=ang("aoa")[keep])


def _block(r):
    n = len(r["delay"])
    if n == 0:
        return "0\n"
    return "\n".join([str(n), _fmt(r["delay"]), _fmt(r["gain_db"]), _fmt(r["phase"]), _fmt(r["zod"]),
                      _fmt(r["aod"]), _fmt(r["zoa"]), _fmt(r["aoa"])]) + "\n"


def _reverse(r):
    return dict(r, zod=r["zoa"], aod=r["aoa"], zoa=r["zod"], aoa=r["aod"])


def export_ns3_qd(source, folder, scenario: str = "propagon", total_time: float | None = None,
                  reciprocal: bool = True) -> dict:
    """Write ``source`` in the ns-3 Q-D layout under ``folder``.

    ``source`` is a :class:`~propagon.raytrace.Paths` (one TX, N RX; one time
    step), a list of ``Paths`` for the same nodes (one per time step, e.g. a
    moving receiver traced at each position; positions from the first), or a
    list of :class:`~propagon.simulation.Channel` objects from
    :class:`~propagon.Simulation` with single-port (omni) arrays, one per link,
    all with the same number of snapshots (the snapshots are the time steps;
    links that share a TX position share its node).

    ``total_time``: seconds covered by the time steps (default: from the
    channel snapshot times, or 1 ms per step). Returns a dict with the node
    positions, file names and step count."""
    from .raytrace import Paths
    steps = None
    if isinstance(source, Paths):
        source = [source]
    if isinstance(source, (list, tuple)) and source and isinstance(source[0], Paths):
        p0 = source[0]
        nodes = np.vstack([p0.tx[None], p0.rx])
        links = {(0, k + 1): [_rays_from_paths(p, k) for p in source] for k in range(p0.n_rx)}
        steps = len(source)
        fc = p0.fc
        dt = 1e-3
    else:
        chans = list(source)
        if not chans:
            raise ValueError("nothing to export")
        if any(c.coeff.shape[1:3] != (1, 1) for c in chans):
            raise ValueError("export Channels made with single-port (omni) TX and RX arrays")
        steps = chans[0].coeff.shape[0]
        if any(c.coeff.shape[0] != steps for c in chans):
            raise ValueError("all channels need the same number of snapshots")
        fc = chans[0].fc
        nodes, links = [], {}

        def node(p):
            p = np.asarray(p, float)
            for i, q in enumerate(nodes):
                if np.allclose(q, p):
                    return i
            nodes.append(p)
            return len(nodes) - 1
        for c in chans:
            a = node(c.tx_position)
            b = node(c.rx_positions[0])
            links[(a, b)] = [_rays_from_channel(c, t) for t in range(steps)]
        nodes = np.array(nodes)
        tt = np.asarray(chans[0].times, float)
        dt = float(np.mean(np.diff(tt))) if tt.size > 1 else 1e-3
    if total_time is None:
        total_time = dt * steps
    inp = os.path.join(folder, f"{scenario}Input")
    out = os.path.join(folder, f"{scenario}Output", "Ns3")
    os.makedirs(inp, exist_ok=True)
    os.makedirs(os.path.join(out, "NodesPosition"), exist_ok=True)
    os.makedirs(os.path.join(out, "QdFiles"), exist_ok=True)
    cfg_file = os.path.join(inp, "paraCfgCurrent.txt")
    pos_file = os.path.join(out, "NodesPosition", "NodesPosition.csv")
    with open(cfg_file, "w", encoding="utf-8") as f:
        f.write("ParameterName\tParameterValue\n")
        f.write(f"numberOfTimeDivisions\t{steps}\n")
        f.write(f"totalTimeDuration\t{total_time!r}\n")
        f.write(f"carrierFrequency\t{float(fc)!r}\n")
    with open(pos_file, "w", encoding="utf-8") as f:
        for p in nodes:
            f.write(_fmt(p) + "\n")
    files = [cfg_file, pos_file]
    for (a, b), rays in links.items():
        pairs = [((a, b), rays)] + ([((b, a), [_reverse(r) for r in rays])] if reciprocal else [])
        for (i, j), rr in pairs:
            name = os.path.join(out, "QdFiles", f"Tx{i}Rx{j}.txt")
            with open(name, "w", encoding="utf-8") as f:
                for r in rr:
                    f.write(_block(r))
            files.append(name)
    return dict(nodes=nodes, files=files, steps=steps, fc=fc, total_time=total_time)


def read_ns3_qd(folder, scenario: str = "propagon") -> dict:
    """Read a Q-D layout: ``{"config": {...}, "nodes": (K, 3), "links": {(i,
    j): [step dicts]}}``."""
    cfg = {}
    with open(os.path.join(folder, f"{scenario}Input", "paraCfgCurrent.txt"), encoding="utf-8") as f:
        next(f)
        for line in f:
            if line.strip():
                k, v = line.rstrip("\n").split("\t")[:2]
                cfg[k] = float(v)
    out = os.path.join(folder, f"{scenario}Output", "Ns3")
    nodes = np.loadtxt(os.path.join(out, "NodesPosition", "NodesPosition.csv"), delimiter=",", ndmin=2)
    links = {}
    qd = os.path.join(out, "QdFiles")
    keys = ("delay", "gain_db", "phase", "zod", "aod", "zoa", "aoa")
    for fn in sorted(os.listdir(qd)):
        i, j = fn[2:-4].split("Rx")
        with open(os.path.join(qd, fn), encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        steps, k = [], 0
        while k < len(lines):
            n = int(lines[k])
            k += 1
            if n == 0:
                steps.append({key: np.zeros(0) for key in keys})
                continue
            steps.append({key: np.array([float(x) for x in lines[k + m].split(",")]) for m, key in enumerate(keys)})
            k += 7
        links[(int(i), int(j))] = steps
    return dict(config=cfg, nodes=nodes, links=links)


def read_paths_csv(filename, fc: float, tx=(0.0, 0.0, 0.0), snapshot_interval: float = 0.0) -> dict:
    """Channels from the path list of any ray tracer: ``{receiver index: Channel}``.

    The CSV file needs a header with ``delay_s`` and ``gain_db``; ``phase_rad``, ``zod_deg``,
    ``aod_deg``, ``zoa_deg``, ``aoa_deg`` (0 when absent), ``rx``, ``rx_x``, ``rx_y``, ``rx_z``, ``kind``
    and ``snapshot`` are optional, in any order: the columns of :func:`export_paths_csv`
    plus the time step of a moving receiver. ``gain_db`` is the path gain between isotropic
    antennas and ``phase_rad`` the phase without the propagation term
    ``exp(-j 2 pi fc delay)``, which is added here. Paths keep their number over the
    snapshots; missing ones get zero amplitude. The channels are single-antenna."""
    from .simulation import Channel
    with open(filename, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    if not rows or not {"delay_s", "gain_db"} <= set(rows[0]):
        raise ValueError("the file needs a header line with at least delay_s and gain_db")
    links: dict = {}
    for r in rows:
        links.setdefault(int(float(r.get("rx") or 0)), {}).setdefault(
            int(float(r.get("snapshot") or 0)), []).append(r)
    out = {}
    for i, snaps in links.items():
        steps = sorted(snaps)
        T, n = len(steps), max(len(v) for v in snaps.values())
        num = {k: np.zeros((T, n)) for k in ("delay_s", "phase_rad", "zod_deg", "aod_deg", "zoa_deg",
                                            "aoa_deg")}
        gain, pos = np.zeros((T, n)), np.zeros((T, 3))
        los = np.zeros(T, bool)
        for t, s in enumerate(steps):
            for m, r in enumerate(snaps[s]):
                for k, v in num.items():
                    v[t, m] = float(r.get(k) or 0.0)
                gain[t, m] = 10 ** (float(r["gain_db"]) / 10)
                los[t] |= (r.get("kind") or "").strip().lower() == "los"
            num["delay_s"][t, len(snaps[s]):] = num["delay_s"][t, 0]
            pos[t] = [float(snaps[s][0].get(k) or 0.0) for k in ("rx_x", "rx_y", "rx_z")]
        tau = num["delay_s"]
        coeff = np.sqrt(gain) * np.exp(1j * (num["phase_rad"] - 2 * np.pi * fc * tau))
        info = {k: num[f"{k}_deg"] if T > 1 else num[f"{k}_deg"][0] for k in ("zod", "aod", "zoa", "aoa")}
        info["power"] = gain[0] / max(gain[0].sum(), 1e-300)
        out[i] = Channel(coeff=coeff[:, None, None, :], delays=tau, fc=float(fc),
                         times=np.asarray(steps, float) * (snapshot_interval or 1.0), rx_positions=pos,
                         tx_position=np.asarray(tx, float), state="LOS" if los[0] else "NLOS",
                         los=bool(los[0]), loss_db=-10 * np.log10(np.maximum(gain.sum(1), 1e-300)),
                         lsp={}, path_info=info, name=f"rx{i}")
    return out


def export_paths_csv(paths, filename) -> int:
    """One row per valid path: rx index, kind, delay (s), gain (dB), phase
    (rad), departure/arrival zenith and azimuth (deg). Returns the row count."""
    from .raytrace import KIND_NAMES
    n = 0
    with open(filename, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rx", "rx_x", "rx_y", "rx_z", "kind", "delay_s", "gain_db", "phase_rad",
                    "zod_deg", "aod_deg", "zoa_deg", "aoa_deg"])
        for i in range(paths.n_rx):
            r = _rays_from_paths(paths, i)
            kinds = paths.kind[i, paths.valid[i]][paths.path_gain()[i, paths.valid[i]] > 0]
            for m in range(len(r["delay"])):
                w.writerow([i, *map(float, paths.rx[i]), KIND_NAMES.get(int(kinds[m]), str(kinds[m])),
                            float(r["delay"][m]), float(r["gain_db"][m]), float(r["phase"][m]),
                            float(r["zod"][m]), float(r["aod"][m]), float(r["zoa"][m]), float(r["aoa"][m])])
                n += 1
    return n
