"""One-file simulation setups and the ``propagon`` command line.

A configuration (TOML, JSON or YAML) describes a whole run: the model, the
carrier, the site map, transmitters, receivers and the outputs. The same file
reproduces the same results (seeded), so setups can be shared and versioned.

Example (TOML)::

    [simulation]
    model = "raytrace"          # "3gpp", "raytrace", "hybrid", "tcsl", "coverage"
    scenario = "UMi"            # 3GPP scenario (3gpp, hybrid, coverage) or "UMi"/"InH" (tcsl)
    fc = 28e9
    bandwidth = 400e6
    seed = 1

    [scene]                     # for raytrace, hybrid and coverage
    city_grid = { n_x = 3, n_y = 3, block = 60, street = 20 }
    # geojson = "buildings.geojson"; center = [41.8685, -87.6244]; radius_m = 150

    [raytrace]
    max_depth = 2
    diffraction = true

    [[transmitters]]
    position = [40, -40, 10]

    [receivers]
    positions = [[40, 80, 1.5], [0, -40, 1.5]]
    # grid = { x = [-100, 100, 21], y = [-100, 100, 21], z = 1.5 }

    [output]
    dir = "results"
    formats = ["json", "csv", "npz", "ns3-qd"]

Run it with ``propagon run setup.toml`` or :func:`run_config`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

MODELS = ("3gpp", "raytrace", "hybrid", "tcsl", "coverage")
FORMATS = ("json", "csv", "npz", "ns3-qd")

EXAMPLE = """# Propagon simulation setup
[simulation]
model = "raytrace"      # "3gpp", "raytrace", "hybrid", "tcsl", "coverage"
scenario = "UMi"
fc = 28e9
bandwidth = 400e6
seed = 1

[scene]
city_grid = { n_x = 3, n_y = 3, block = 60, street = 20 }

[raytrace]
max_depth = 2
diffraction = true

[[transmitters]]
position = [40.0, -40.0, 10.0]   # street corner, 10 m mast

[receivers]
positions = [[40.0, 80.0, 1.5], [0.0, -40.0, 1.5], [-40.0, 40.0, 1.5]]   # in the streets

[output]
dir = "propagon-results"
formats = ["json", "csv", "ns3-qd"]
"""


# --------------------------------------------------------------------------- #
# reading and writing
# --------------------------------------------------------------------------- #
def load_config(src) -> dict:
    """Read a setup from a file path (``.toml``, ``.json``, ``.yaml``/``.yml``),
    a TOML/JSON string, or a dict. Returns a validated dict with defaults."""
    if isinstance(src, dict):
        cfg = json.loads(json.dumps(src))
    else:
        text, ext = None, ""
        if isinstance(src, (str, os.PathLike)) and os.path.exists(src):
            ext = os.path.splitext(str(src))[1].lower()
            with open(src) as f:
                text = f.read()
        else:
            text = str(src)
        cfg = _parse(text, ext)
    return validate(cfg)


def _parse(text, ext):
    if ext == ".json" or (not ext and text.lstrip().startswith("{")):
        return json.loads(text)
    if ext in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:   # pragma: no cover
            raise ImportError("YAML setups need PyYAML (pip install pyyaml); TOML and JSON need nothing") from e
        return yaml.safe_load(text)
    try:
        import tomllib
    except ImportError:   # Python 3.10
        import tomli as tomllib
    return tomllib.loads(text)


def validate(cfg: dict) -> dict:
    """Check a setup and fill defaults; raises ``ValueError`` with the field."""
    sim = cfg.setdefault("simulation", {})
    model = sim.setdefault("model", "3gpp")
    if model not in MODELS:
        raise ValueError(f"simulation.model must be one of {MODELS}, not {model!r}")
    sim.setdefault("scenario", "UMi")
    sim["fc"] = float(sim.get("fc", 3.5e9))
    sim["bandwidth"] = float(sim.get("bandwidth", 100e6))
    sim.setdefault("seed", 0)
    if model in ("raytrace", "hybrid") and "scene" not in cfg:
        raise ValueError(f"model {model!r} needs a [scene] section")
    txs = cfg.get("transmitters") or []
    if isinstance(txs, dict):
        txs = [txs]
    if not txs:
        raise ValueError("at least one [[transmitters]] entry with a position is needed")
    for t in txs:
        if len(t.get("position", [])) != 3:
            raise ValueError("every transmitter needs position = [x, y, z]")
    cfg["transmitters"] = txs
    rx = cfg.get("receivers") or {}
    if "positions" not in rx and "grid" not in rx:
        raise ValueError("[receivers] needs positions = [[x, y, z], ...] or grid = {x=[a,b,n], y=[a,b,n], z=h}")
    out = cfg.setdefault("output", {})
    out.setdefault("dir", "propagon-results")
    fm = out.setdefault("formats", ["json"])
    bad = [f for f in fm if f not in FORMATS]
    if bad:
        raise ValueError(f"unknown output formats {bad}; use {FORMATS}")
    return cfg


def to_toml(cfg: dict) -> str:
    """Write a setup dict as TOML (tables, arrays of tables, inline tables)."""
    def val(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float, np.integer, np.floating)):
            return repr(float(v)) if isinstance(v, (float, np.floating)) else str(int(v))
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{k} = {val(x)}" for k, x in v.items()) + " }"
        return "[" + ", ".join(val(x) for x in v) + "]"
    lines = []
    for sec, body in cfg.items():
        if isinstance(body, list) and body and all(isinstance(b, dict) for b in body):
            for b in body:
                lines.append(f"[[{sec}]]")
                lines += [f"{k} = {val(x)}" for k, x in b.items()]
                lines.append("")
        elif isinstance(body, dict):
            lines.append(f"[{sec}]")
            lines += [f"{k} = {val(x)}" for k, x in body.items()]
            lines.append("")
    return "\n".join(lines)


def save_config(cfg: dict, path) -> None:
    """Write a setup dictionary to ``path`` as JSON (``.json``) or TOML (any other extension)."""
    ext = os.path.splitext(str(path))[1].lower()
    with open(path, "w") as f:
        f.write(json.dumps(cfg, indent=2) if ext == ".json" else to_toml(cfg))


# --------------------------------------------------------------------------- #
# running
# --------------------------------------------------------------------------- #
def _scene(cfg, base):
    from .scene import city_grid, from_geojson, from_mesh, from_osm
    s = cfg.get("scene", {})
    if "city_grid" in s:
        return city_grid(**s["city_grid"])

    def path(p):
        return p if os.path.isabs(p) else os.path.join(base, p)
    kw = {k: s[k] for k in ("center", "radius_m", "default_height") if k in s}
    if "geojson" in s:
        return from_geojson(path(s["geojson"]), **kw)
    if "osm" in s:
        return from_osm(path(s["osm"]), **kw)
    if "mesh" in s:
        return from_mesh(path(s["mesh"]))
    raise ValueError("[scene] needs city_grid, geojson, osm or mesh")


def _receivers(cfg):
    r = cfg["receivers"]
    if "positions" in r:
        return np.atleast_2d(np.asarray(r["positions"], float)), None
    g = r["grid"]
    x = np.linspace(*g["x"][:2], int(g["x"][2]))
    y = np.linspace(*g["y"][:2], int(g["y"][2]))
    X, Y = np.meshgrid(x, y)
    return np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, float(g.get("z", 1.5)))]), (x, y)


def run_config(src, base_dir=None, write: bool = True) -> dict:
    """Run a setup (path, string or dict). Returns ``{"config", "summary",
    "paths" | "channels" | "coverage", "files"}``; with ``write`` the outputs
    listed in ``[output]`` go to ``output.dir`` (relative to the setup file)."""
    from . import __version__
    base = base_dir or (os.path.dirname(os.path.abspath(src)) if isinstance(src, (str, os.PathLike))
                        and os.path.exists(src) else os.getcwd())
    cfg = load_config(src)
    sim = cfg["simulation"]
    model, fc, seed = sim["model"], sim["fc"], int(sim["seed"])
    rx, grid = _receivers(cfg)
    res = dict(config=cfg, files=[])
    summary = dict(propagon=__version__, model=model, fc=fc, n_tx=len(cfg["transmitters"]), n_rx=len(rx))
    if model == "coverage":
        from .coverage import Site, coverage_map
        if grid is None:
            raise ValueError("model 'coverage' needs receivers.grid")
        sites = [Site(np.asarray(t["position"], float), power_dbm=float(t.get("power_dbm", 30.0)))
                 for t in cfg["transmitters"]]
        scene = _scene(cfg, base) if "scene" in cfg else None
        cov = coverage_map(sites, grid[0], grid[1], z=float(cfg["receivers"]["grid"].get("z", 1.5)), fc=fc,
                           scene=scene, method=cfg.get("coverage", {}).get("method", "raytrace" if scene else "3gpp"),
                           scenario=sim["scenario"], bandwidth=sim["bandwidth"], seed=seed,
                           **cfg.get("raytrace", {}))
        res["coverage"] = cov
        summary["coverage"] = {k: (v if isinstance(v, str) else float(v)) for k, v in cov.summary().items()
                               if isinstance(v, (int, float, np.floating, np.integer, str))}
    elif model == "3gpp":
        from .layout import Receiver, Transmitter
        from .simulation import Simulation
        s = Simulation(sim["scenario"], fc=fc, seed=seed)
        chans = [s.run(Transmitter(position=np.asarray(t["position"], float)), Receiver(position=p))
                 for t in cfg["transmitters"] for p in rx]
        res["channels"] = chans
        summary["links"] = [dict(state=c.state, loss_db=float(np.mean(c.loss_db)), n_paths=int(c.delays.shape[-1]),
                                 delay_spread_ns=float(c.lsp.get("DS", np.nan)) * 1e9) for c in chans]
    else:
        out_paths = []
        for k, t in enumerate(cfg["transmitters"]):
            tx = np.asarray(t["position"], float)
            if model == "tcsl":
                from .tcsl import TCSLModel
                kw = cfg.get("tcsl", {})
                p = TCSLModel(sim["scenario"], bandwidth=sim["bandwidth"], seed=seed + k,
                              **{a: kw[a] for a in ("atmosphere", "delay_scaling", "apply_threshold") if a in kw}
                              ).paths(tx, rx, fc, los=kw.get("los"), xpr_db=kw.get("xpr_db"))
            else:
                from .raytrace import RayTracer
                p = RayTracer(_scene(cfg, base), seed=seed, **cfg.get("raytrace", {})).trace(tx, rx, fc)
                if model == "hybrid":
                    from .hybrid import HybridModel
                    hk = cfg.get("hybrid", {})
                    p = HybridModel(sim["scenario"], seed=seed + k, **hk).apply(p)
            out_paths.append(p)
        res["paths"] = out_paths
        summary["links"] = [dict(tx=k, rx=i, gain_db=float(p.gain_db()[i]), n_paths=int(p.n_paths[i]),
                                 los=bool(p.los()[i]), delay_spread_ns=float(p.delay_spread()[i] * 1e9))
                            for k, p in enumerate(out_paths) for i in range(p.n_rx)]
    res["summary"] = summary
    if write:
        res["files"] = write_outputs(res, os.path.join(base, cfg["output"]["dir"]))
    return res


def write_outputs(res: dict, out_dir) -> list:
    """Write the results of :func:`run_config` to ``out_dir`` in the formats the setup asks for; returns the paths written."""
    from .export import export_ns3_qd, export_paths_csv
    cfg = res["config"]
    os.makedirs(out_dir, exist_ok=True)
    files = []
    fm = cfg["output"]["formats"]
    if "json" in fm:
        fn = os.path.join(out_dir, "summary.json")
        with open(fn, "w") as f:
            json.dump(dict(res["summary"], config=cfg), f, indent=2, default=float)
        files.append(fn)
    with open(os.path.join(out_dir, "setup.toml"), "w") as f:
        f.write(to_toml(cfg))
    files.append(os.path.join(out_dir, "setup.toml"))
    for k, p in enumerate(res.get("paths", [])):
        if "csv" in fm:
            fn = os.path.join(out_dir, f"paths_tx{k}.csv")
            export_paths_csv(p, fn)
            files.append(fn)
        if "npz" in fm:
            fn = os.path.join(out_dir, f"paths_tx{k}.npz")
            np.savez_compressed(fn, a=p.a, delay=p.delay, dod=p.dod, doa=p.doa, kind=p.kind, valid=p.valid,
                                tx=p.tx, rx=p.rx, fc=p.fc)
            files.append(fn)
        if "ns3-qd" in fm:
            files += export_ns3_qd(p, os.path.join(out_dir, "ns3"), scenario=f"tx{k}")["files"]
    if res.get("channels") is not None:
        if "npz" in fm:
            for k, c in enumerate(res["channels"]):
                fn = os.path.join(out_dir, f"channel_{k}.npz")
                c.save(fn)
                files.append(fn)
        if "ns3-qd" in fm:
            files += export_ns3_qd(res["channels"], os.path.join(out_dir, "ns3"), scenario="propagon")["files"]
    if res.get("coverage") is not None and ("npz" in fm or "csv" in fm):
        cov = res["coverage"]
        fn = os.path.join(out_dir, "coverage.npz")
        np.savez_compressed(fn, x=cov.x, y=cov.y, rx_dbm=cov.rx_dbm, best_rx_dbm=cov.best_rx_dbm,
                            best_server=cov.best_server, sinr_db=cov.sinr_db)
        files.append(fn)
    return files


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    """The ``propagon`` command line: run, example, check, version, dataset, benchmark, emulate, cosim, edit, twin.

    ``propagon imt2030`` evaluates a radio technology; ``propagon atlas`` searches the scenario library and checks
    and submits community places. Returns the exit code."""
    from . import __version__
    ap = argparse.ArgumentParser(prog="propagon", description="Propagon channel simulator")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="run a setup file (TOML, JSON or YAML)")
    r.add_argument("setup")
    r.add_argument("--out", help="output folder (overrides output.dir)")
    r.add_argument("--format", action="append", choices=FORMATS, help="output format (repeatable)")
    sub.add_parser("example", help="print an example setup")
    c = sub.add_parser("check", help="validate a setup without running it")
    c.add_argument("setup")
    sub.add_parser("version", help="print the version")
    g = sub.add_parser("dataset", help="generate a TR 38.843 AI/ML dataset (.npz)")
    g.add_argument("kind", choices=["csi", "csi-prediction", "beam", "beam-temporal", "positioning"])
    g.add_argument("-n", "--samples", type=int, default=200, help="number of UEs")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default=None, help="output file (default <kind>.npz)")
    from .imt2030.cli import add_parser as add_imt2030, run as run_imt2030
    add_imt2030(sub)
    from .benchmarks.cli import add_parser as add_benchmark, run as run_benchmark
    add_benchmark(sub)
    from .stack.cli import add_parser as add_emulate, run as run_emulate
    add_emulate(sub)
    from .cosim.cli import add_parser as add_cosim, run as run_cosim
    add_cosim(sub)
    from .twin.studio import add_parsers as add_studio, run_command as run_studio
    add_studio(sub)
    from .atlas.cli import add_parser as add_atlas, run as run_atlas
    add_atlas(sub)
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if argv[:1] == ["cosim"] and "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    if a.cmd == "cosim":
        return run_cosim(a, argv[cut + 1:])
    if a.cmd == "emulate":
        return run_emulate(a)
    if a.cmd in ("edit", "twin"):
        return run_studio(a)
    if a.cmd == "benchmark":
        return run_benchmark(a)
    if a.cmd == "imt2030":
        return run_imt2030(a)
    if a.cmd == "atlas":
        return run_atlas(a)
    if a.cmd == "version":
        print(__version__)
    elif a.cmd == "example":
        print(EXAMPLE)
    elif a.cmd == "check":
        cfg = load_config(a.setup)
        print(f"ok: model {cfg['simulation']['model']}, {len(cfg['transmitters'])} transmitter(s)")
    elif a.cmd == "dataset":
        from . import ai
        k = a.kind
        if k.startswith("csi"):
            d = ai.csi_dataset(a.samples, "prediction" if k.endswith("prediction") else "compression",
                               seed=a.seed, progress=True)
        elif k.startswith("beam"):
            d = ai.beam_dataset(a.samples, "temporal" if k.endswith("temporal") else "spatial",
                                seed=a.seed, progress=True)
        else:
            d = ai.positioning_dataset(a.samples, seed=a.seed, progress=True)
        path = d.save(a.out or f"{k}.npz")
        print(d.summary())
        print(f"written to {path}")
    elif a.cmd == "run":
        cfg = load_config(a.setup)
        if a.out:
            cfg["output"]["dir"] = os.path.abspath(a.out)
        if a.format:
            cfg["output"]["formats"] = a.format
        base = os.path.dirname(os.path.abspath(a.setup))
        res = run_config(cfg, base_dir=base)
        s = res["summary"]
        print(f"Propagon {s['propagon']}: {s['model']} at {s['fc'] / 1e9:g} GHz, {s['n_tx']} TX, {s['n_rx']} RX")
        for L in s.get("links", [])[:20]:
            print("  " + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in L.items()))
        print(f"{len(res['files'])} files in {os.path.join(base, cfg['output']['dir'])}")
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":   # pragma: no cover
    sys.exit(main())
