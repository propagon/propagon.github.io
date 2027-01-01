"""One-file simulation setups and the ``propagon`` command line.

A configuration (TOML, JSON or YAML) describes a whole run: the model, the
carrier, the site map, transmitters, receivers and the outputs. The same file
reproduces the same results (seeded), so setups can be shared and versioned.

Example (TOML)::

    [simulation]
    model = "raytrace"          # "3gpp", "raytrace", "hybrid", "tcsl", "coverage", "paths"
    scenario = "UMi"            # 3GPP scenario (3gpp, hybrid, coverage), "UMi"/"InH" (tcsl) or a model of your own (propagon.models)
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
import difflib
import json
import math
import os
import re
import sys
import warnings

import numpy as np

MODELS = ("3gpp", "raytrace", "hybrid", "tcsl", "coverage", "paths")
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
            with open(src, encoding="utf-8-sig") as f:             # Notepad of Windows may put a mark in front
                text = f.read()
        else:
            text = str(src)
            if isinstance(src, os.PathLike) or "\n" not in text and re.search(r"\.(toml|json|ya?ml)\s*$", text, re.I):
                raise FileNotFoundError(f"there is no setup file {text}")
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


_KEYS = {"simulation": ("model", "scenario", "fc", "bandwidth", "seed"),
         "scene": ("city_grid", "geojson", "osm", "mesh", "center", "radius_m", "default_height"),
         "coverage": ("method", "error_bars", "error_mean_db", "error_sd_db", "error_corr_distance_m"),
         "tcsl": ("atmosphere", "delay_scaling", "apply_threshold", "los", "xpr_db"),
         "transmitters": ("position", "power_dbm", "name"),
         "receivers": ("positions", "grid", "name"),
         "output": ("dir", "formats")}


def unknown_keys(cfg: dict) -> list:
    """The settings of a setup that Propagon does not know, one sentence each.
    A misspelled setting would otherwise have no effect."""
    import inspect

    from .coverage import coverage_map
    from .hybrid import HybridModel
    from .raytrace import RayTracer
    from .scene import city_grid

    def options(*functions, without=()):
        return tuple(p for f in functions for p, v in inspect.signature(f).parameters.items()
                     if p not in without and v.kind != v.VAR_KEYWORD)
    keys = dict(_KEYS, raytrace=options(RayTracer, without=("scene", "seed")), hybrid=options(HybridModel, without=("scenario", "seed")))
    if (cfg.get("simulation") or {}).get("model") == "coverage":
        keys["raytrace"] += options(coverage_map, without=("sites", "x", "y", "z", "fc", "scene", "method", "tracer",
                                                           "scenario", "bandwidth", "seed", "hybrid"))
    out = []

    def check(where, d, known):
        for k in d if isinstance(d, dict) else ():
            if k not in known:
                near = difflib.get_close_matches(str(k), known, 1, 0.5)
                out.append(f"unknown setting {where}{k}" + (f" (did you mean {near[0]}?)" if near else ""))
    check("", cfg, tuple(keys))
    for sec, known in keys.items():
        for d in cfg[sec] if isinstance(cfg.get(sec), list) else [cfg.get(sec)]:
            check(f"{sec}.", d, known)
    scene, rx = cfg.get("scene"), cfg.get("receivers")
    check("scene.city_grid.", scene.get("city_grid") if isinstance(scene, dict) else None, options(city_grid))
    check("receivers.grid.", rx.get("grid") if isinstance(rx, dict) else None, ("x", "y", "z"))
    return out


def validate(cfg: dict) -> dict:
    """Check a setup and fill defaults; raises ``ValueError`` with the field
    and warns about settings that it does not know."""
    for text in unknown_keys(cfg):
        warnings.warn(text, stacklevel=3)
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
    pos = rx.get("positions", [])
    if isinstance(pos, list) and pos and isinstance(pos[0], (int, float)):               # one receiver
        pos = [pos]
    if not isinstance(pos, list) or any(not isinstance(p, list) or len(p) != 3 for p in pos):
        raise ValueError("every receiver needs a position [x, y, z]")
    out = cfg.setdefault("output", {})
    out.setdefault("dir", "propagon-results")
    fm = out.setdefault("formats", ["json"])
    bad = [f for f in fm if f not in FORMATS]
    if bad:
        raise ValueError(f"unknown output formats {bad}; use {FORMATS}")
    return cfg


def to_toml(cfg: dict) -> str:
    """Write a setup dict as TOML (tables, arrays of tables, inline tables).
    TOML has no empty value: settings that are ``None`` are left out."""
    def val(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float, np.integer, np.floating)):
            return repr(float(v)) if isinstance(v, (float, np.floating)) else str(int(v))
        if isinstance(v, str):
            return json.dumps(v, ensure_ascii=False).replace("\x7f", "\\u007f")
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{key(k)} = {val(x)}" for k, x in v.items() if x is not None) + " }"
        return "[" + ", ".join(val(x) for x in v) + "]"

    def key(k):
        return k if re.fullmatch(r"[A-Za-z0-9_-]+", str(k)) else val(str(k))
    lines = []
    for sec, body in cfg.items():
        if isinstance(body, list) and body and all(isinstance(b, dict) for b in body):
            for b in body:
                lines.append(f"[[{key(sec)}]]")
                lines += [f"{key(k)} = {val(x)}" for k, x in b.items() if x is not None]
                lines.append("")
        elif isinstance(body, dict):
            lines.append(f"[{key(sec)}]")
            lines += [f"{key(k)} = {val(x)}" for k, x in body.items() if x is not None]
            lines.append("")
    return "\n".join(lines)


def save_config(cfg: dict, path) -> None:
    """Write a setup dictionary to ``path`` as JSON (``.json``) or TOML (any other extension)."""
    ext = os.path.splitext(str(path))[1].lower()
    with open(path, "w", encoding="utf-8") as f:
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
        method, how = cfg.get("coverage", {}).get("method", "raytrace" if scene else "3gpp"), {}
        if method == "paths":                                      # a path model of your own in the place of the ray tracer
            from .models import tracer
            method, how = "raytrace", dict(tracer=tracer(sim["scenario"], seed, scene))
        cov = coverage_map(sites, grid[0], grid[1], z=float(cfg["receivers"]["grid"].get("z", 1.5)), fc=fc,
                           scene=scene, method=method, **how,
                           scenario=sim["scenario"], bandwidth=sim["bandwidth"], seed=seed,
                           **cfg.get("raytrace", {}))
        res["coverage"] = cov
        bars = _error_bars(cov, cfg.get("coverage", {}))
        summary["coverage"] = {k: (v if isinstance(v, str) else float(v)) for k, v in cov.summary().items()
                               if isinstance(v, (int, float, np.floating, np.integer, str))}
        if bars is not None:
            res["error_bars"] = bars
            summary["error_bars"] = {k: v.as_dict() if hasattr(v, "as_dict") else v for k, v in bars.summary().items()}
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
            elif model == "paths":
                from .models import tracer
                p = tracer(sim["scenario"], seed).trace(tx, rx, fc)
            else:
                from .raytrace import RayTracer
                p = RayTracer(_scene(cfg, base), seed=seed, **cfg.get("raytrace", {})).trace(tx, rx, fc)
                if model == "hybrid":
                    from .hybrid import HybridModel
                    hk = cfg.get("hybrid", {})
                    p = HybridModel(sim["scenario"], seed=seed + k, **hk).apply(p)
            out_paths.append(p)
        res["paths"] = out_paths
        summary["links"] = [dict(tx=k, rx=i, gain_db=float(g), n_paths=int(n), los=bool(los), delay_spread_ns=float(ds * 1e9))
                            for k, p in enumerate(out_paths)
                            for i, (g, n, los, ds) in enumerate(zip(p.gain_db(), p.n_paths, p.los(), p.delay_spread()))]
    res["summary"] = summary
    if write:
        res["files"] = write_outputs(res, os.path.join(base, cfg["output"]["dir"]))
    return res


def _error_bars(cov, opt: dict):
    """Error bars of a coverage map as the ``[coverage]`` section asks for them, or ``None``: with ``error_sd_db`` (and
    ``error_mean_db``, ``error_corr_distance_m``) from an error that the user states, with ``error_bars = true`` alone
    from the shadow fading of the 3GPP scenario."""
    from .uncertainty import ModelError
    stated = {k: opt[f"error_{k}"] for k in ("sd_db", "mean_db", "corr_distance_m") if f"error_{k}" in opt}
    if not opt.get("error_bars", bool(stated)):
        return None
    if stated and "sd_db" not in stated:
        raise ValueError("coverage.error_mean_db and error_corr_distance_m need coverage.error_sd_db too")
    if not stated and cov.method != "3gpp":
        raise ValueError("coverage.error_bars of a ray-traced map need coverage.error_sd_db: the error in dB found in a "
                         "comparison with measurements")
    fix = {k: tuple(v) if isinstance(v, list) else float(v) for k, v in stated.items()}
    return cov.error_bars(ModelError(**fix, source="stated in the setup") if fix else None)


def _finite(x):
    """JSON has no infinite numbers and no NaN: the gain of a link without a path is ``null``."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, (float, np.floating)) and not math.isfinite(x):
        return None
    return x


def write_outputs(res: dict, out_dir) -> list:
    """Write the results of :func:`run_config` to ``out_dir`` in the formats the setup asks for; returns the paths written."""
    from .export import export_ns3_qd, export_paths_csv
    cfg = res["config"]
    os.makedirs(out_dir, exist_ok=True)
    files = []
    fm = cfg["output"]["formats"]
    if "json" in fm:
        fn = os.path.join(out_dir, "summary.json")
        with open(fn, "w", encoding="utf-8") as f:
            json.dump(_finite(dict(res["summary"], config=cfg)), f, indent=2, default=float)
        files.append(fn)
    with open(os.path.join(out_dir, "setup.toml"), "w", encoding="utf-8") as f:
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
        if "csv" in fm:
            import csv
            fn = os.path.join(out_dir, "links.csv")
            with open(fn, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, ["tx", "rx", *res["summary"]["links"][0]])
                w.writeheader()
                n_rx = res["summary"]["n_rx"]
                w.writerows(dict(tx=i // n_rx, rx=i % n_rx, **x) for i, x in enumerate(res["summary"]["links"]))
            files.append(fn)
        if "npz" in fm:
            for k, c in enumerate(res["channels"]):
                fn = os.path.join(out_dir, f"channel_{k}.npz")
                c.save(fn)
                files.append(fn)
        if "ns3-qd" in fm:
            files += export_ns3_qd(res["channels"], os.path.join(out_dir, "ns3"), scenario="propagon")["files"]
    if res.get("coverage") is not None and "csv" in fm:
        cov = res["coverage"]
        X, Y = np.meshgrid(cov.x, cov.y)
        fn = os.path.join(out_dir, "coverage.csv")
        cols, bars = (X, Y, cov.best_rx_dbm, cov.best_server, cov.sinr_db), res.get("error_bars")
        fmt, head = ["%.3f", "%.3f", "%.3f", "%d", "%.3f"], "x,y,best_rx_dbm,best_server,sinr_db"
        if bars is not None:
            cols += (bars.low_dbm, bars.high_dbm, bars.low_sinr_db, bars.high_sinr_db)
            fmt, head = fmt + ["%.3f"] * 4, head + ",low_rx_dbm,high_rx_dbm,low_sinr_db,high_sinr_db"
        np.savetxt(fn, np.column_stack([np.ravel(v) for v in cols]), fmt=fmt, delimiter=",", comments="",
                   header=head, encoding="utf-8")
        files.append(fn)
    if res.get("coverage") is not None and "npz" in fm:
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
    and submits community places; ``propagon study`` runs ready-made studies;
    ``propagon model`` makes and checks channel models of your own. Returns the exit code."""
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
    for q in (r, c):
        q.add_argument("--models", action="append", default=[], metavar="FILE", help="Python file with channel models of your own (repeatable)")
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
    from .studies.cli import add_parser as add_study, run as run_study
    add_study(sub)
    from .models import ModelError, add_parser as add_model, run_command as run_model, use
    add_model(sub)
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
    if a.cmd == "model":
        return run_model(a)
    if a.cmd in ("run", "check"):
        try:
            for f in a.models:
                use(f)
        except (ModelError, FileNotFoundError) as e:
            print(e, file=sys.stderr)
            return 1
    if a.cmd == "study":
        return run_study(a)
    if a.cmd == "version":
        print(__version__)
    elif a.cmd == "example":
        print(EXAMPLE)
    elif a.cmd == "check":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                        # printed below
            cfg = load_config(a.setup)
        wrong = unknown_keys(cfg)
        base = os.path.dirname(os.path.abspath(a.setup))
        wrong += [f"there is no file {cfg['scene'][k]} (scene.{k})" for k in ("geojson", "osm", "mesh")
                  if isinstance(cfg.get("scene", {}).get(k), str) and not os.path.exists(os.path.join(base, cfg["scene"][k]))]
        if wrong:
            print("\n".join(wrong))
            return 1
        print(f"ok: model {cfg['simulation']['model']}, {len(cfg['transmitters'])} transmitter(s)")
    elif a.cmd == "dataset":
        from . import ai
        k = a.kind
        folder = os.path.dirname(os.path.abspath(a.out or "."))
        if a.samples < 1:
            ap.error("--samples must be at least 1")
        if not os.path.isdir(folder):
            ap.error(f"there is no folder {folder}")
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
