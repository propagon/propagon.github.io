"""One dataset for every scenario of every channel model (3.1).

>>> for e in mm.scenario_catalog():           # the coverage table
...     print(e.id, e.source, e.modalities)
>>> d = mm.make_dataset("38.901/UMa", n=100, seed=1)      # a propagon.ai Dataset
>>> s = mm.make_dataset("vision/crossing", seed=1)        # a multimodal Sequence

Datasets of stochastic models have one row per link: channel matrices over
frequency ``H (n, F, rx, tx)``, the strongest ``delay`` and ``power`` of its
paths, positions, ``los``, ``loss_db`` and ``delay_spread``. Scenarios of
``propagon.SCENARIOS`` and bundled parameter families without an entry of
their own are added by themselves, so the table grows with the models.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

CHANNELS, IMAGES = ("channels",), ("channels", "camera", "depth", "labels", "lidar", "traffic")


@dataclass(frozen=True)
class CatalogEntry:
    """One scenario: ``id``, what it is (``title``), the document it comes from
    (``source``), the kind of model (``"stochastic"``, ``"link-level"``,
    ``"measurement-based"``, ``"sensing"``, ``"ray-traced"``), the data it
    gives (``modalities``) and its default carrier ``fc`` (Hz)."""

    id: str
    title: str
    source: str
    kind: str
    fc: float
    modalities: tuple = CHANNELS
    make: Callable = field(default=None, repr=False, compare=False)

    @property
    def family(self) -> str:
        return self.id.split("/")[0]


# --------------------------------------------------------------------------- #
# From channels to a dataset
# --------------------------------------------------------------------------- #

def _pack(entry, channels, tx, rx, bandwidth, subcarriers, n_paths=32, **meta):
    """A :class:`propagon.ai.datasets.Dataset` from one single-snapshot channel per link."""
    from .. import __version__
    from ..ai.datasets import Dataset
    n = len(channels)
    H, tau, pw = [], np.full((n, n_paths), np.nan), np.zeros((n, n_paths))
    ds, loss, los = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    for i, c in enumerate(channels):
        H.append(c.frequency_response(bandwidth, subcarriers)[0])
        p = np.sum(np.abs(c.coeff[0]) ** 2, axis=(0, 1)) / c.coeff.shape[2]
        t = np.broadcast_to(c.delays, (c.coeff.shape[0], c.coeff.shape[-1]))[0]
        k = np.argsort(-p, kind="stable")[:n_paths]
        k = k[np.argsort(t[k], kind="stable")]
        tau[i, :len(k)], pw[i, :len(k)] = t[k], p[k]
        s = p.sum()
        if s > 0:
            m = np.sum(p * t) / s
            ds[i] = np.sqrt(max(np.sum(p * (t - m) ** 2) / s, 0.0))
        loss[i], los[i] = float(np.ravel(c.loss_db)[0]), bool(c.los)
    data = dict(H=np.array(H).astype(np.complex64), delay=tau, power=pw.astype(np.float32), los=los, loss_db=loss.astype(np.float32),
                delay_spread=ds, tx_position=np.asarray(tx, float).reshape(-1, 3) * np.ones((n, 1)),
                rx_position=np.asarray(rx, float).reshape(-1, 3) * np.ones((n, 1)))
    return Dataset(entry.id, data, dict(kind=entry.id, title=entry.title, references=[entry.source], propagon=__version__,
                                        config=dict(bandwidth=bandwidth, subcarriers=subcarriers, **meta)))


def _ring(rng, n, lo, hi, height):
    """``n`` positions uniform in area between radii ``lo`` and ``hi``."""
    r = np.sqrt(rng.uniform(lo ** 2, hi ** 2, n))
    a = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(*height, n) if np.ndim(height) else np.full(n, float(height))
    return np.c_[r * np.cos(a), r * np.sin(a), z]


def _arrays(tx_array, rx_array):
    from ..antenna import AntennaArray
    return tx_array or AntennaArray(4, 4, "X", "3gpp"), rx_array or AntennaArray(1, 1, "VH", "omni")


def _drop(scenario, h_bs, r, h_ut, kw=None, device=False):
    """Users around one base station whose panel looks at the user's sector
    (``device``: around another terminal with one antenna)."""
    def make(entry, n, fc, seed, bandwidth, subcarriers, tx_array, rx_array):
        from ..antenna import AntennaArray
        from ..layout import Receiver, Transmitter
        from ..simulation import Simulation
        rng = np.random.default_rng(seed)
        ta, ra = _arrays(tx_array or (AntennaArray(1, 1, "VH", "omni") if device else None), rx_array)
        rx = _ring(rng, n, *r, h_ut)
        sc = scenario() if callable(scenario) else scenario
        sim = Simulation(sc, fc=fc, seed=seed, **(kw or {}))
        sectors = np.array([30.0, 150.0, 270.0])
        ch = []
        for i, p in enumerate(rx):
            az = np.degrees(np.arctan2(p[1], p[0]))
            b = sectors[np.argmin(np.abs((az - sectors + 180) % 360 - 180))]
            ch.append(sim.run(Transmitter([0, 0, h_bs], ta, (b, 5.0 if h_ut == 1.5 else 0.0, 0)), Receiver(position=p, array=ra, name=f"u{i}")))
        return _pack(entry, ch, [0, 0, h_bs], rx, bandwidth, subcarriers, scenario=getattr(sc, "name", str(sc)), fc=fc, seed=seed)
    return make


def _satellite(scenario, altitude, elevation):
    def make(entry, n, fc, seed, bandwidth, subcarriers, tx_array, rx_array):
        from .. import ntn
        from ..layout import Receiver
        from ..simulation import Simulation
        rng = np.random.default_rng(seed)
        sim = Simulation(scenario, fc=fc, seed=seed)
        rx = _ring(rng, n, 0, 5000.0, 1.5)
        sat = ntn.satellite_transmitter(elevation, 0.0, altitude, (0, 0, 1.5), array=tx_array)
        ch = [sim.run(sat, Receiver(position=p, array=_arrays(None, rx_array)[1], name=f"u{i}")) for i, p in enumerate(rx)]
        return _pack(entry, ch, sat.position if hasattr(sat, "position") else sat.positions(1)[0], rx, bandwidth, subcarriers,
                     scenario=scenario, fc=fc, seed=seed, altitude_m=altitude, elevation_deg=elevation)
    return make


def _v2v(scenario):
    def make(entry, n, fc, seed, bandwidth, subcarriers, tx_array, rx_array):
        from ..antenna import AntennaArray
        from ..layout import Receiver, Transmitter
        from ..simulation import Simulation
        rng = np.random.default_rng(seed)
        ta, ra = tx_array or AntennaArray(1, 2, "V", "omni"), rx_array or AntennaArray(1, 2, "V", "omni")
        tx = np.c_[rng.uniform(-500, 500, n), rng.integers(0, 4, n) * 4.0, np.full(n, 1.6)]
        rx = tx + np.c_[rng.uniform(10, 300, n) * rng.choice([-1, 1], n), np.zeros((n, 2))]
        rx[:, 1] = rng.integers(0, 4, n) * 4.0
        sim = Simulation(scenario, fc=fc, seed=seed)
        ch = [sim.run(Transmitter(a, ta), Receiver(position=b, array=ra, name=f"u{i}")) for i, (a, b) in enumerate(zip(tx, rx))]
        return _pack(entry, ch, tx, rx, bandwidth, subcarriers, scenario=scenario, fc=fc, seed=seed)
    return make


def _link_level(cls_name, model, **kw):
    def make(entry, n, fc, seed, bandwidth, subcarriers, tx_array, rx_array):
        from .. import cdl
        prof = getattr(cdl, cls_name).from_3gpp(model, **kw)
        ta, ra = _arrays(tx_array, rx_array)
        ch = [prof.channel(fc, ta, ra, rng=[seed, i]) if cls_name == "CDL" else
              prof.channel(fc, n_rx=ra.n_ports, n_tx=ta.n_ports, rng=[seed, i]) for i in range(n)]
        return _pack(entry, ch, np.zeros(3), np.zeros(3), bandwidth, subcarriers, model=model, fc=fc, seed=seed, **kw)
    return make


def _tcsl(scenario, r):
    def make(entry, n, fc, seed, bandwidth, subcarriers, tx_array, rx_array):
        from ..tcsl import TCSLModel
        rng = np.random.default_rng(seed)
        ta, ra = _arrays(tx_array, rx_array)
        h = {"UMi": 10.0, "UMa": 25.0, "RMa": 35.0, "InF": 8.0}.get(scenario, 2.5), 1.5
        rx = _ring(rng, n, *r, h[1])
        ch = []
        for i, p in enumerate(rx):                                   # each link in its sector
            path = TCSLModel(scenario, seed=[seed, i]).paths([0, 0, h[0]], p, fc, xpr_db=15.0)
            ch += path.to_channel(ta, ra, tx_orientation=(np.degrees(np.arctan2(p[1], p[0])), 0, 0))
        return _pack(entry, ch, [0, 0, h[0]], rx, bandwidth, subcarriers, scenario=scenario, fc=fc, seed=seed)
    return make


def _cost2100(name):
    """Users that share the clusters of one COST 2100 environment."""
    def make(entry, n, fc, seed, bandwidth, subcarriers, tx_array, rx_array):
        from ..cost2100 import COST2100Model
        from ..layout import Receiver, Transmitter
        rng = np.random.default_rng(seed)
        ta, ra = _arrays(tx_array, rx_array)
        indoor = name.startswith("indoor")
        bs = [0.0, 0.0, 2.0 if indoor else 10.0]
        area = ((2.0, 12.0), (-8.0, 8.0)) if indoor else ((20.0, 120.0), (-50.0, 50.0))
        rx = np.column_stack([rng.uniform(*area[0], n), rng.uniform(*area[1], n), np.full(n, 1.5)])
        model = COST2100Model(name, fc=fc, bs=bs, area=area, seed=seed)
        ch = [model.channel(Receiver(position=p, array=ra, name=f"u{i}"), Transmitter(bs, ta)) for i, p in enumerate(rx)]
        return _pack(entry, ch, bs, rx, bandwidth, subcarriers, scenario=f"COST2100 {name}", fc=fc, seed=seed)
    return make


def _isac(scenario, target, mode):
    def make(entry, n, fc, seed, bandwidth, subcarriers, tx_array, rx_array):
        from .. import __version__
        from ..ai.datasets import Dataset
        from ..isac import ISACSimulation, SensingNode, SensingTarget
        rng = np.random.default_rng(seed)
        h = {"UMa": 25.0, "UMi": 10.0}.get(scenario, 8.0)
        z = (30.0, 120.0) if target.startswith("uav") else 0.0
        pos = _ring(rng, n, 12.0, 150.0 if scenario != "InF-DH" else 40.0, z)
        H, tg, bg, vel = [], [], [], np.zeros((n, 3))
        rx = None
        for i in range(n):
            a, v = rng.uniform(0, 2 * np.pi), {"human": 1.0, "child": 1.0, "agv": 2.0, "agv-5": 2.0}.get(target, 14.0)
            vel[i] = [v * np.cos(a), v * np.sin(a), 0]
            sim = ISACSimulation(scenario, fc=fc, seed=int(rng.integers(2 ** 31)))
            trp = SensingNode([0, 0, h], "trp")
            if mode == "bistatic":
                rx = SensingNode([120.0 if scenario != "InF-DH" else 40.0, 0, h], "trp")
            c = sim.run(trp, rx, [SensingTarget(pos[i], target, velocity=vel[i])])
            H.append(c.frequency_response(bandwidth, subcarriers)[0])
            tg.append(c.power_db(0))
            bg.append(c.power_db(-1))
        return Dataset(entry.id, dict(H=np.array(H).astype(np.complex64), target_position=pos, target_velocity=vel,
                                      target_power_db=np.array(tg), background_power_db=np.array(bg)),
                       dict(kind=entry.id, title=entry.title, references=[entry.source], propagon=__version__,
                            config=dict(scenario=scenario, target=target, mode=mode, fc=fc, bandwidth=bandwidth,
                                        subcarriers=subcarriers, seed=seed)))
    return make


def _indoor(kind):
    def make(entry, n, fc, seed, bandwidth, subcarriers, tx_array, rx_array):
        from ..atlas import special
        from ..raytrace import RayTracer
        L, W, H = (120.0, 50.0, 3.0) if kind == "office" else (120.0, 60.0, 10.0)
        scene = (special.office_scene if kind == "office" else special.factory_scene)(L, W, H, seed=seed)
        rng = np.random.default_rng(seed)
        g = special.floor_grid(scene, L, W, 1.0, 1.0 if kind == "office" else 1.5).positions
        rx = g[rng.permutation(len(g))[:n]]
        ap = special.ceiling_grid(L, W, H, pitch=20.0, drop=0.3 if kind == "office" else 2.0, scene=scene).positions
        ta, ra = _arrays(tx_array, rx_array)
        rt = RayTracer(scene, max_depth=2, wall_model="slab", refraction=True, max_transmissions=4)
        near = np.argmin(np.linalg.norm(rx[:, None, :2] - ap[None, :, :2], axis=-1), axis=1)
        ch = [None] * len(rx)
        for a in np.unique(near):
            sel = np.nonzero(near == a)[0]
            for i, c in zip(sel, rt.trace(ap[a], rx[sel], fc).to_channel(ta, ra, tx_orientation=(0, 90, 0))):
                ch[i] = c
        return _pack(entry, ch, ap[near], rx, bandwidth, subcarriers, scene=kind, fc=fc, seed=seed)
    return make


# --------------------------------------------------------------------------- #
# Multimodal presets
# --------------------------------------------------------------------------- #

def multimodal_preset(name: str, fc=28e9, seed: int = 0, frames: int = 10, dt: float = 0.2, width: int = 320, height: int = 180,
                      vehicles: int = 24, pedestrians: int = 16, rgb: bool = True, **record_kw):
    """A generated street scene with traffic, sensors and channels, as a :class:`Sequence`.

    ``"crossing"``: a roadside unit with camera and LiDAR at a signalled
    junction serves every road user. ``"drive"``: a car with a camera and a
    LiDAR on its roof talks to two roadside units. ``"platoon"``: a car talks
    to the vehicles around it (vehicle to vehicle), with camera and LiDAR.
    ``"drone"``: a base station and a camera hover 50 m above the junction."""
    from ..scene import city_grid
    from .sensors import CameraSensor, Lidar
    from .sequence import record
    from .streets import grid_streets
    from .traffic import simulate_traffic
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; one of {', '.join(PRESETS)}")
    scene = city_grid(4, 4, seed=seed, material="itu-brick")
    net = grid_streets(4, 4)
    tr = simulate_traffic(net, vehicles, pedestrians, duration=(frames - 1) * dt, dt=dt, seed=seed)
    size = dict(width=width, height=height)
    kw = dict(streets=net, carriers=fc, name=name, rgb=rgb, seed=seed)
    kw.update(record_kw)
    if name == "crossing":
        p = (-9.3, -9.3, 6.0)
        return record(scene, tr, {"rsu": p}, "all", cameras=[CameraSensor("camera", p, yaw=45, pitch=18, fov_deg=65, **size)],
                      lidars=[Lidar("lidar", p, channels=32, fov_deg=(-60.0, 5.0))], **kw)
    if name == "drone":
        return record(scene, tr, {"drone": (0, 0, 50.0)}, "all",
                      cameras=[CameraSensor("camera", (0, 0, 49.5), pitch=89.9, fov_deg=60, **size)], **kw)
    stay = [n for i, (n, k) in enumerate(zip(tr.names, tr.kinds)) if k == "car" and tr.present[:, i].all()]
    if not stay:
        raise ValueError("no car stays in the area for the whole sequence; use fewer frames or another seed")
    ego = max(stay, key=lambda n: np.nansum(tr.speed[:, tr.names.index(n)]))
    cams = [CameraSensor("camera", (0.3, 0, 1.6), host=ego, pitch=3, fov_deg=50, **size)]
    lid = [Lidar("lidar", (-0.3, 0, 1.9), host=ego, motion=True)]
    if name == "drive":
        return record(scene, tr, {"rsu 1": (-9.3, -9.3, 6.0), "rsu 2": (70.7, -9.3, 6.0)}, [ego], cameras=cams, lidars=lid, **kw)
    return record(scene, tr, {"ego": ego}, "vehicle", cameras=cams, lidars=lid, **kw)


def city_sequence(scenario, streets=None, vehicles: int = 30, pedestrians: int = 20, frames: int = 10, dt: float = 0.2, seed: int = 0,
                  tx_set: str | None = None, receivers="all", cameras=(), lidars=(), fc=None, **record_kw):
    """Traffic, sensors and channels in a map-based scenario: a file or library
    name of :mod:`propagon.atlas` (``"chicago-loop"``), or an open
    :class:`propagon.atlas.Scenario`.

    The buildings, base stations (``tx_set``, default the first set), carrier
    and ray-tracer settings come from the scenario. ``streets``: a
    :class:`StreetNetwork` in its coordinates, or ``None`` to download them
    from OpenStreetMap around its map origin. ``cameras`` and ``lidars`` may be
    functions of the traffic, to mount them on a road user that is there:
    ``cameras=lambda tr: [CameraSensor(host=tr.names[0], ...)]``."""
    from ..atlas.format import Scenario, _tracer_kwargs, load
    from ..raytrace import RayTracer
    from .sequence import record
    from .streets import fetch_streets
    from .traffic import simulate_traffic
    sc = scenario if isinstance(scenario, Scenario) else load(scenario)
    scene = sc.scene()
    lo, hi = scene.bounds()
    if streets is None:
        if scene.origin is None:
            raise ValueError("this scenario has no map origin; give streets=")
        r = float(np.max(np.abs([lo[:2], hi[:2]])))
        streets = fetch_streets(*scene.origin, r, bbox=(lo[0], lo[1], hi[0], hi[1]))
    tr = simulate_traffic(streets, vehicles, pedestrians, duration=(frames - 1) * dt, dt=dt, seed=seed, scene=scene)
    s = sc.tx_sets[tx_set] if tx_set else next(iter(sc.tx_sets.values()))
    kw = dict(streets=streets, carriers=fc or sc.carriers[0], name=f"{sc.name}-traffic", seed=seed)
    if "tracer" not in record_kw:
        kw["tracer"] = RayTracer(scene, **{**_tracer_kwargs(sc.tracer), "scattering": False})
    kw.update(record_kw)
    out = record(scene, tr, {f"{s.name} {i}": p for i, p in enumerate(s.positions)}, receivers,
                 cameras=cameras(tr) if callable(cameras) else cameras, lidars=lidars(tr) if callable(lidars) else lidars, **kw)
    out.meta["scenario"] = sc.name
    out.meta["attribution"] = [a for a in (sc.meta.get("attribution"), streets.attribution) if a]
    return out


PRESETS = {"crossing": "Roadside unit, camera and LiDAR at a signalled junction",
           "drive": "Car with camera and LiDAR driving past two roadside units",
           "platoon": "Vehicle to vehicle, camera and LiDAR on the car that transmits",
           "drone": "Base station and camera hovering 50 m above a junction"}


def _multimodal(name):
    def make(entry, n, fc, seed, bandwidth, subcarriers, tx_array, rx_array):
        s = multimodal_preset(name, fc=fc, seed=seed, frames=min(n, 10))
        s.meta.update(references=[entry.source], title=entry.title)
        return s
    return make


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #

def scenario_catalog() -> list:
    """Every scenario Propagon has a dataset for, as :class:`CatalogEntry`."""
    from ..cdl import LTE_MODELS, MODELS, V2X_MODELS
    from ..cost2100 import parameter_sets
    from ..scenarios import SCENARIOS
    from ..scenarios.generic import list_families
    from ..scenarios.tr36777 import AERIAL
    out, named = [], set()

    def add(id, title, source, kind, fc, make, mod=CHANNELS):
        out.append(CatalogEntry(id, title, source, kind, fc, mod, make))
    s901 = "3GPP TR 38.901 V19"
    for name, title, h, r, hu, fc in (("UMa", "Urban macro", 25.0, (35, 500), 1.5, 3.5e9), ("UMi", "Urban micro, street canyon", 10.0, (10, 200), 1.5, 28e9),
                                      ("RMa", "Rural macro", 35.0, (35, 1500), 1.5, 0.7e9), ("SMa", "Suburban macro", 35.0, (35, 700), 1.5, 7e9),
                                      ("InH-Office-Mixed", "Indoor office, mixed", 3.0, (2, 40), 1.0, 28e9),
                                      ("InH-Office-Open", "Indoor office, open", 3.0, (2, 40), 1.0, 28e9),
                                      ("InF-SL", "Factory, sparse clutter, low BS", 1.5, (2, 60), 1.5, 3.5e9), ("InF-DL", "Factory, dense clutter, low BS", 1.5, (2, 60), 1.5, 3.5e9),
                                      ("InF-SH", "Factory, sparse clutter, high BS", 8.0, (2, 60), 1.5, 3.5e9), ("InF-DH", "Factory, dense clutter, high BS", 8.0, (2, 60), 1.5, 3.5e9),
                                      ("InF-HH", "Factory, both ends high", 8.0, (2, 60), 8.0, 3.5e9)):
        add(f"38.901/{name}", title, s901, "stochastic", fc, _drop(name, h, r, hu))
    for name in ("SMa-SparseVegetation", "SMa-DenseVegetation"):
        if name in SCENARIOS:
            add(f"38.901/{name}", "Suburban macro, " + ("sparse" if "Sparse" in name else "dense") + " vegetation", s901, "stochastic", 7e9, _drop(name, 35.0, (35, 700), 1.5))
    add("38.901/UMa-near-field", "Urban macro with spherical waves (Rel-19 near field)", s901, "stochastic", 7e9,
        _drop("UMa", 25.0, (35, 300), 1.5, dict(near_field="3gpp")))
    for m in MODELS:
        add(f"38.901/CDL-{m}", f"Clustered delay line {m}", s901, "link-level", 3.5e9, _link_level("CDL", m, delay_spread=100e-9))
        add(f"38.901/TDL-{m}", f"Tapped delay line {m}", s901, "link-level", 3.5e9, _link_level("TDL", m, delay_spread=100e-9))
    for sc, tg, md, fc in (("UMa", "uav-small", "monostatic", 6e9), ("UMi", "human", "monostatic", 30e9), ("UMi", "vehicle", "bistatic", 30e9), ("InF-DH", "agv", "monostatic", 6e9)):
        add(f"38.901-isac/{sc}-{tg}-{md}", f"Sensing a {tg} in {sc}, {md} TRP", "3GPP TR 38.901 V19 Clause 7.9", "sensing", fc, _isac(sc, tg, md))
    for name, h, r in (("UMa", 25.0, (35, 500)), ("UMi", 10.0, (10, 200)), ("RMa", 35.0, (35, 1500))):
        add(f"36.777/{name}-AV", f"Drones above {name}", "3GPP TR 36.777", "stochastic", 2e9,
            _drop((lambda c=AERIAL[name]: c()), h, r, (30.0, 120.0)))
    add("38.760/SMa-AV", "Drones above SMa (6G radio study)", "3GPP TR 38.760-1 V1.0.0 (draft)", "stochastic", 4e9,
        _drop((lambda: AERIAL["SMa"]()), 35.0, (35, 700), (30.0, 120.0)))
    for name, t in (("3D-UMa", "3D urban macro"), ("3D-UMi", "3D urban micro")):
        add(f"36.873/{name}", t, "3GPP TR 36.873", "stochastic", 2e9, _drop(name, 25.0 if "UMa" in name else 10.0, (35, 250) if "UMa" in name else (10, 100), 1.5))
    for name, t in (("V2X-Urban", "Urban sidelink between vehicles"), ("V2X-Highway", "Highway sidelink between vehicles")):
        add(f"37.885/{name}", t, "3GPP TR 37.885", "stochastic", 5.9e9, _v2v(name))
    for m in V2X_MODELS:
        add(f"37.885/CDL-{m}", f"Sidelink CDL, {m}", "3GPP TR 37.885", "link-level", 5.9e9, _link_level("CDL", m))
    for m in LTE_MODELS:
        add(f"36.104/{m}", {"EPA": "Extended pedestrian A", "EVA": "Extended vehicular A", "ETU": "Extended typical urban"}[m] + " delay profile",
            "3GPP TS 36.104", "link-level", 2e9, _link_level("TDL", m))
    for name in SCENARIOS:
        if name.startswith("NTN-"):
            haps = "HAPS" in name
            add(f"38.811/{name[4:]}", f"{'High-altitude platform' if haps else 'LEO satellite'} to {name.split('-')[-1].lower()} users",
                "3GPP TR 38.811", "stochastic", 2e9, _satellite(name, 20e3 if haps else 600e3, 50.0))
    src = "Published 0.5 to 150 GHz measurements (see the statistical model page)"
    add("tcsl/UMi", "Time clusters and spatial lobes, street", src, "measurement-based", 28e9, _tcsl("UMi", (20, 200)))
    add("tcsl/InH", "Time clusters and spatial lobes, office", src, "measurement-based", 142e9, _tcsl("InH", (4, 40)))
    add("tcsl/UMa", "Time clusters and spatial lobes, urban macro", src, "measurement-based", 28e9, _tcsl("UMa", (35, 500)))
    add("tcsl/RMa", "Time clusters and spatial lobes, rural macro", src, "measurement-based", 28e9, _tcsl("RMa", (35, 1500)))
    add("tcsl/InF", "Time clusters and spatial lobes, factory", src, "measurement-based", 142e9, _tcsl("InF", (5, 60)))
    for name, t in (("indoor-los", "Indoor hall, line of sight"), ("outdoor-los", "Outdoor, line of sight"), ("outdoor-nlos", "Outdoor, no line of sight"),
                    ("outdoor-large-array-nlos", "Outdoor, no line of sight, for physically large arrays")):
        add(f"COST2100/{name}", t, "COST 2100, " + parameter_sets()[name]["source"], "stochastic", 2.6e9, _cost2100(name))
    add("ray-traced/office", "Ray-traced office with walls, 120 by 50 m", "Propagon ray tracer, TR 38.901 InH layout, ITU-R P.2040 materials", "ray-traced", 28e9, _indoor("office"))
    add("ray-traced/factory", "Ray-traced factory hall, 120 by 60 m", "Propagon ray tracer, TR 38.901 InF layout, ITU-R P.2040 materials", "ray-traced", 3.5e9, _indoor("factory"))
    for name, t in PRESETS.items():
        add(f"vision/{name}", t, "Propagon ray tracer with traffic, camera and LiDAR", "ray-traced", 28e9, _multimodal(name),
            IMAGES if name != "drone" else tuple(m for m in IMAGES if m != "lidar"))
    winner, imt, magic = "WINNER II D1.1.2", "Report ITU-R M.2135-1", "mmMAGIC D2.2"
    macro, micro, room = (35, 500), (10, 200), (3, 40)
    for name, title, source, h, r, fc in (
            ("WINNER-A1", "Indoor office", winner, 2.0, room, 3.5e9), ("WINNER-B1", "Urban microcell, street grid", winner, 10.0, micro, 3.5e9),
            ("WINNER-B3", "Large indoor hall", winner, 6.0, (5, 60), 3.5e9), ("WINNER-B4", "Urban microcell to indoor", winner, 10.0, micro, 3.5e9),
            ("WINNER-C1", "Suburban macrocell", winner, 25.0, macro, 3.5e9), ("WINNER-C2", "Urban macrocell", winner, 25.0, macro, 3.5e9),
            ("WINNER-C4", "Urban macrocell to indoor", winner, 25.0, macro, 3.5e9), ("WINNER-D1", "Rural macrocell", winner, 32.0, (35, 1500), 3.5e9),
            ("M.2135-InH", "Indoor hotspot", imt, 6.0, room, 3.4e9), ("M.2135-UMi", "Urban micro", imt, 10.0, micro, 2.5e9),
            ("M.2135-UMa", "Urban macro", imt, 25.0, macro, 2e9), ("M.2135-SMa", "Suburban macro", imt, 35.0, macro, 2e9),
            ("M.2135-RMa", "Rural macro", imt, 35.0, (35, 1500), 0.8e9),
            *((f"M.2412-{env}_{m}", f"{t}, model {m}", "Report ITU-R M.2412-0", h, r, f) for env, t, h, r, f in (
                ("InH", "Indoor hotspot", 3.0, room, 4e9), ("UMa", "Dense urban and urban macro", 25.0, macro, 4e9),
                ("UMi", "Urban micro", 10.0, micro, 4e9), ("RMa", "Rural macro", 35.0, (35, 1500), 0.7e9)) for m in "AB"),
            ("mmMAGIC-UMi", "Street canyon and open square", magic, 10.0, micro, 28e9), ("mmMAGIC-Indoor", "Office and airport", magic, 3.0, room, 28e9),
            ("Dresden-UMa", "Urban macro measured in Dresden", "Jaeckel, Ph.D. thesis, 2017", 45.0, macro, 2.53e9),
            ("Berlin-UMa", "Urban macro measured in Berlin", "Jaeckel, Ph.D. thesis, 2017", 65.0, macro, 2.68e9),
            ("D2D-Urban", "Two devices in the street", "3GPP TR 36.843", 1.5, (5, 150), 2e9)):
        if name in SCENARIOS:
            add(name.replace("-", "/", 1), title, source, "measurement-based" if "measured" in title else "stochastic", fc,
                _drop(name, h, r, 1.5, device=name == "D2D-Urban"))
            named.add(name)
    # everything else the installed version knows
    known = {e.id.split("/", 1)[1] for e in out} | named | {"InF", "InH", "InH-Office", "UMi-StreetCanyon"}
    for name, x in SCENARIOS.items():
        if name not in known and not name.startswith("NTN-"):
            indoor, h = getattr(x, "indoor", False), getattr(x, "h_bs_default", 25.0)
            add(f"more/{name}", name, getattr(x, "source", "") or "see propagon.get_scenario", "stochastic", 3.5e9,
                _drop(name, h, room if indoor else macro, 1.5))
    for name in list_families():
        if not name.startswith("3GPP_38.901") and name not in SCENARIOS:
            hall = "Industrial" in name
            if name.startswith("Jaeckel2020_NTN_"):
                env = {"DenseUrban": "dense urban"}.get(name.split("_")[-1], name.split("_")[-1].lower())
                add(f"tables/{name}", f"LEO satellite to {env} users", "arXiv:2010.01002", "stochastic", 2e9, _satellite(name, 600e3, 50.0))
            else:
                add(f"tables/{name}", name.replace("_", " "), "bundled parameter table", "measurement-based", 5.4e9,
                    _drop(name, 4.0 if hall else 25.0, (5, 60) if hall else (35, 300), 2.0 if hall else 1.5))
    return out


def catalog_entry(id: str) -> CatalogEntry:
    """The entry with this ``id`` (or the only one that ends with it)."""
    c = scenario_catalog()
    m = [e for e in c if e.id == id] or [e for e in c if e.id.split("/", 1)[1] == id]
    if len(m) != 1:
        raise KeyError(f"{'no' if not m else 'more than one'} scenario {id!r}; see propagon.multimodal.scenario_catalog()")
    return m[0]


def make_dataset(id: str, n: int = 100, fc: float | None = None, seed: int = 0, bandwidth: float = 100e6, subcarriers: int = 32,
                 tx_array=None, rx_array=None):
    """The dataset of a catalog scenario: ``n`` links (``n`` frames, at most 10,
    for the ``vision/`` scenes; use :func:`multimodal_preset` for longer ones).

    Returns a :class:`propagon.ai.datasets.Dataset` (``save``, ``split``,
    ``to_torch``), or a :class:`Sequence` for ``vision/`` scenes. ``tx_array``
    defaults to a 4 by 4 cross-polarized 3GPP panel and ``rx_array`` to one
    dual-polarized antenna (vehicles: two antennas; satellites: their reflector)."""
    from ..simulation import ExtrapolationWarning
    if n < 1:
        raise ValueError("n must be at least 1")
    e = catalog_entry(id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExtrapolationWarning)
        return e.make(e, int(n), float(fc or e.fc), int(seed), float(bandwidth), int(subcarriers), tx_array, rx_array)


def catalog_table(entries=None) -> str:
    """The coverage table as Markdown."""
    rows = ["| Scenario | What | Source | Kind | Carrier | Data |", "|---|---|---|---|---|---|"]
    for e in entries or scenario_catalog():
        rows.append(f"| `{e.id}` | {e.title} | {e.source} | {e.kind} | {e.fc / 1e9:g} GHz | {', '.join(e.modalities)} |")
    return "\n".join(rows)
