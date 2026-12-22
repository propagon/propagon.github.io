"""Multimodal sequences (3.1): traffic, camera, LiDAR and ray-traced channels of the same moments.

>>> seq = mm.record(scene, traffic, transmitters={"rsu": (-9, -9, 6)}, receivers="vehicle", carriers=28e9,
...                 cameras=[cam], lidars=[lidar], streets=net)
>>> seq.save("crossing.pgq")
>>> t = seq.link_table("rsu")                 # LOS, blocker, gain, Doppler of every user and frame
>>> p = seq.beam_powers("rsu", n_beams=32)    # labels for vision-aided beam prediction

A ``.pgq`` file is a ZIP of a JSON manifest, NumPy arrays, PNG images and the
static scene as a Propagon scenario file (``scene.pgs``), readable without Propagon.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import tempfile
import zipfile
import zlib

import numpy as np

from ..atlas.format import PATH_FIELDS, Scenario, fc_key, flatten_paths, merge_flat, prune_paths, tracer_settings, unflatten_paths
from ..imaging import save_png
from .sensors import CameraSensor, Lidar, View
from .streets import StreetNetwork
from .traffic import VEHICLES, Trajectories

FORMAT_NAME, FORMAT_VERSION, SUFFIX = "propagon-sequence", 1, ".pgq"
FREE, STATIC, NOT_PRESENT = -1, -2, -3               # values of ``blocker``


def antenna_offset(kind: str, dims) -> np.ndarray:
    """Where a road user carries its antenna, in its own frame (m): 0.1 m above
    the roof of a vehicle, in the hand 0.4 m in front of a pedestrian at 0.8 of
    the body height."""
    if kind in VEHICLES:
        # the roof of a car body is flat from 0.25 to 0.60 of its length
        return np.array([-0.075 * dims[0] if kind == "car" else 0.0, 0.0, dims[2] + 0.1])
    return np.array([0.4, 0.0, 0.8 * dims[2]])


def _antenna_tracks(tr: Trajectories, idx) -> tuple:
    """Positions and velocities ``(T, len(idx), 3)`` of the antennas."""
    a = np.radians(tr.heading[:, idx])
    c, s = np.cos(a), np.sin(a)
    off = np.array([antenna_offset(tr.kinds[i], tr.dims[i]) for i in idx]).reshape(-1, 3)
    d = np.stack([c * off[:, 0] - s * off[:, 1], s * off[:, 0] + c * off[:, 1], np.broadcast_to(off[:, 2], c.shape)], -1)
    w = tr.yaw_rate[:, idx]
    v = tr.velocity[:, idx] + np.stack([-w * d[..., 1], w * d[..., 0], np.zeros_like(w)], -1)
    return tr.position[:, idx] + d, v


class Sequence:
    """Recorded frames of one scene. Make one with :func:`record` or :func:`load_sequence`.

    ``times (F,)``; ``traffic`` the road users at those times; ``transmitters``
    (names); ``receivers`` (names); ``tx_positions (F, n_tx, 3)``;
    ``rx_positions (F, n_rx, 3)`` (NaN when absent); ``blocker[tx] (F, n_rx)``:
    what stands in the straight line, -1 nothing, -2 a building or the ground,
    -3 user absent, otherwise the index of the road user in ``traffic``."""

    def __init__(self, name="sequence"):
        self.name = name
        self.times = np.zeros(0)
        self.traffic: Trajectories | None = None
        self.streets: StreetNetwork | None = None
        self.transmitters, self.receivers, self.carriers = [], [], []
        self.arrays: dict = {}
        self.sensors: dict = {}                      # name -> CameraSensor / Lidar
        self.shape = "body"
        self.tracer: dict = {}
        self.meta: dict = {}
        self._frames: dict = {}                      # (sensor, frame) -> data
        self._scene, self._zip, self._checks, self._links = None, None, {}, []

    def __len__(self):
        return len(self.times)

    def __repr__(self):
        return (f"Sequence({self.name!r}, {len(self)} frames, {len(self.transmitters)} transmitters, {len(self.receivers)} receivers, "
                f"{', '.join(fc_key(f) for f in self.carriers) or 'no channels'}, sensors: {', '.join(self.sensors) or 'none'})")

    # ------------------------------------------------------------------ arrays
    def _get(self, name):
        if name in self.arrays:
            return self.arrays[name]
        if self._zip is None or name + ".npy" not in self._zip.namelist():
            raise KeyError(name)
        a = np.load(io.BytesIO(self._read(name + ".npy")), allow_pickle=False)
        self.arrays[name] = a
        return a

    def _read(self, name):
        data = self._zip.read(name)
        c = self._checks.get(name)
        if c and hashlib.sha256(data).hexdigest() != c:
            raise IOError(f"checksum mismatch in {name} (damaged file)")
        return data

    @property
    def tx_positions(self):
        return self._get("tx/positions")

    @property
    def rx_positions(self):
        return self._get("rx/positions")

    @property
    def blocker(self) -> dict:
        return {t: self._get("blocker")[:, k] for k, t in enumerate(self.transmitters)}

    def _tx(self, tx):
        return (self.transmitters.index(tx) if isinstance(tx, str) else int(tx)) if tx is not None else 0

    def _fc(self, fc):
        if fc is None:
            if not self.carriers:
                raise ValueError("this sequence has no channels")
            return self.carriers[0]
        for f in self.carriers:
            if abs(f - fc) < 1e3:
                return f
        raise KeyError(f"carrier {fc_key(fc)} is not in this sequence: {', '.join(map(fc_key, self.carriers))}")

    # ------------------------------------------------------------------ content
    def scene(self, frame: int | None = None):
        """The static scene, or the scene with the road users of ``frame`` in place."""
        if self._scene is None:
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "scene.pgs")
                with open(p, "wb") as fh:
                    fh.write(self._read("scene.pgs"))
                with Scenario.open(p) as s:
                    self._scene = s.scene()
        if frame is None:
            old = [o for o in list(self._scene.objects.values()) if getattr(o, "road_user", False)]
            if old:
                self._scene.remove(*old)
        elif self.traffic is not None:
            self.traffic.place(self._scene, frame, self.shape)
        return self._scene

    def view(self, frame: int) -> View:
        """The :class:`View` of a frame, for more sensors at the same moment."""
        return View(self.scene(frame), self.streets)

    def paths(self, frame: int, tx=None, fc=None):
        """:class:`propagon.Paths` from transmitter ``tx`` to every receiver at ``frame``."""
        k, fc = self._tx(tx), self._fc(fc)
        pre = f"paths/{k}/{fc_key(fc)}/"
        flat = {f: self._get(pre + f) for f in PATH_FIELDS + ("offsets",)}
        return unflatten_paths(flat, self.tx_positions[frame, k], self.rx_positions[frame], fc, frame,
                               tx_velocity=self._get("tx/velocities")[frame, k], rx_velocity=self._get("rx/velocities")[frame])

    def data(self, sensor: str, frame: int) -> dict | None:
        """What a camera or LiDAR recorded at ``frame`` (see
        :meth:`CameraSensor.capture`, :meth:`Lidar.scan`); None while its host is not in the area."""
        if sensor not in self.sensors:
            raise KeyError(f"no sensor {sensor!r}; this sequence has {', '.join(self.sensors) or 'none'}")
        if (sensor, frame) in self._frames:
            return self._frames[sensor, frame]
        if self._zip is None:
            return None
        pre = f"sensors/{sensor}/{frame:06d}/"
        names = [n for n in self._zip.namelist() if n.startswith(pre)]
        if not names:
            return None
        out = {}
        for n in names:
            key, ext = os.path.splitext(n[len(pre):])
            raw = self._read(n)
            if ext == ".png":
                out[key] = _read_png(raw)
            elif ext == ".json":
                out.update({k: (v if k == "boxes" else np.array(v)) for k, v in json.loads(raw).items()})
            else:
                out[key] = np.load(io.BytesIO(raw), allow_pickle=False)
        return out

    # ------------------------------------------------------------------ labels
    def link_table(self, tx=None, fc=None) -> dict:
        """Arrays ``(F, n_rx)`` for every frame and receiver: ``present``,
        ``los`` (the direct path exists), ``blocker`` (see the class),
        ``gain_db`` (all paths, powers added; -inf without a path),
        ``delay_spread`` (s), ``distance`` (m) and ``max_doppler`` (Hz)."""
        k, fc = self._tx(tx), self._fc(fc)
        P = self.rx_positions
        F, R = P.shape[:2]
        out = dict(present=np.isfinite(P[..., 0]) & np.isfinite(self.tx_positions[:, k, None, 0]), los=np.zeros((F, R), bool),
                   gain_db=np.full((F, R), -np.inf), delay_spread=np.full((F, R), np.nan), max_doppler=np.zeros((F, R)),
                   blocker=self.blocker[self.transmitters[k]], distance=np.linalg.norm(P - self.tx_positions[:, k, None], axis=-1))
        for i in range(F):
            p = self.paths(i, k, fc)
            if not p.valid.any():
                continue
            some = p.valid.any(1)
            out["los"][i] = p.los()
            out["gain_db"][i, some] = p.gain_db()[some]
            out["delay_spread"][i, some] = p.delay_spread()[some]
            out["max_doppler"][i] = np.max(np.where(p.valid, np.abs(p.doppler), 0), axis=1)
        return out

    def beam_powers(self, tx=None, fc=None, n_beams: int = 32, az_range=(-60.0, 60.0), orientation=(0.0, 0.0, 0.0),
                    array=None, rx_array=None) -> np.ndarray:
        """Received power ``(F, n_rx, n_beams)`` in dB per 1 W for each beam of a
        transmit codebook: ``n_beams`` azimuths over ``az_range`` around the
        panel's ``orientation`` (bearing, downtilt, slant). ``array``: an
        :class:`propagon.AntennaArray` (default 1 by ``n_beams / 2`` 3GPP
        elements). Path powers are added, the mean over a wide band. The best
        beam is ``argmax`` over the last axis; users without a path are -inf."""
        from ..antenna import AntennaArray
        from ..radiomap import dft_codebook
        k, fc = self._tx(tx), self._fc(fc)
        ant = (array or AntennaArray(1, max(n_beams // 2, 1), "V", "3gpp")).with_fc(fc)
        W = dft_codebook(ant, fc, n_beams, az_range=az_range, orientation=orientation)
        W = W / np.linalg.norm(W, axis=1, keepdims=True)
        out = np.full((len(self), len(self.receivers), n_beams), -np.inf)
        for i in range(len(self)):
            p = self.paths(i, k, fc)
            for r in np.nonzero(p.valid.any(1))[0]:
                c = p.to_channel(ant, rx_array, tx_orientation=orientation, rx_index=[r])[0].coeff[0]
                g = np.sum(np.abs(np.einsum("usp,bs->ubp", c, W)) ** 2, axis=(0, 2))
                out[i, r] = 10 * np.log10(np.maximum(g, 1e-300))
        return out

    def samples(self, tx=None, fc=None, sensor: str | None = None) -> list:
        """``(frame, receiver index)`` of every usable training sample: the user
        is present, has a path, and ``sensor`` has data in that frame."""
        t = self.link_table(tx, fc)
        ok = t["present"] & np.isfinite(t["gain_db"])
        if sensor is not None:
            ok &= np.array([self._has(sensor, i) for i in range(len(self))])[:, None]
        return [(int(a), int(b)) for a, b in zip(*np.nonzero(ok))]

    def _has(self, sensor, i):
        return (sensor, i) in self._frames or (self._zip is not None and any(
            n.startswith(f"sensors/{sensor}/{i:06d}/") for n in self._zip.namelist()))

    def to_torch(self, sensor: str, tx=None, fc=None, target: str = "beam", **beams):
        """A PyTorch map-style dataset of ``(input, position, target)``: the camera
        image ``(3, H, W)`` from 0 to 1 or the LiDAR points ``(N, 4)`` with
        intensity (batch size 1, or your own collate function), the receiver's
        position in the scene, and as ``target`` the best ``"beam"`` index
        (``beams``: arguments of :meth:`beam_powers`), ``"blocked"`` (0 or 1) or
        ``"gain"`` (dB)."""
        import torch
        if target not in ("beam", "blocked", "gain"):
            raise ValueError("target is 'beam', 'blocked' or 'gain'")
        items = self.samples(tx, fc, sensor)
        t = self.link_table(tx, fc)
        y = {"beam": lambda: self.beam_powers(tx, fc, **beams).argmax(-1), "blocked": lambda: (~t["los"]).astype(np.int64),
             "gain": lambda: t["gain_db"].astype(np.float32)}[target]()
        seq = self

        class _Samples(torch.utils.data.Dataset):
            def __len__(self):
                return len(items)

            def __getitem__(self, i):
                f, r = items[i]
                d = seq.data(sensor, f)
                x = (torch.from_numpy(d["rgb"].astype(np.float32) / 255).permute(2, 0, 1) if "rgb" in d else
                     torch.from_numpy(np.c_[d["points"], d["intensity"]].astype(np.float32)))
                return x, torch.from_numpy(seq.rx_positions[f, r].astype(np.float32)), torch.as_tensor(y[f, r])
        return _Samples()

    # ------------------------------------------------------------------ files
    def save(self, path) -> str:
        """Write the sequence (``.pgq``). Returns the path."""
        from .. import __version__
        path = os.fspath(path)
        if not os.path.splitext(path)[1]:
            path += SUFFIX
        checks = {}
        tmp = path + ".part"
        for f in (self._zip.namelist() if self._zip is not None else ()):
            if f.endswith(".npy") and not f.startswith("sensors/"):
                self._get(f[:-4])
        scene = self.scene()
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            def put(name, data, stored=False):
                checks[name] = hashlib.sha256(data).hexdigest()
                z.writestr(name, data, zipfile.ZIP_STORED if stored else None)

            def npy(a):
                b = io.BytesIO()
                np.lib.format.write_array(b, np.ascontiguousarray(a), allow_pickle=False)
                return b.getvalue()
            with tempfile.TemporaryDirectory() as d:
                s = Scenario(self.name)
                s.set_scene(scene)
                put("scene.pgs", open(s.save(os.path.join(d, "scene.pgs")), "rb").read(), True)
                for n, a in sorted(self.arrays.items()):
                    put(n + ".npy", npy(a))
                for name in self.sensors:
                    for i in range(len(self)):
                        x = self.data(name, i)
                        if x is None:
                            continue
                        pre, small = f"sensors/{name}/{i:06d}/", {}
                        for k, v in x.items():
                            if k == "rgb":
                                put(pre + "rgb.png", open(save_png(v, os.path.join(d, "a.png")), "rb").read(), True)
                            elif k == "boxes" or np.size(v) <= 16 and k not in ("points", "world") and np.ndim(v) != 1 or k == "position":
                                small[k] = v if k == "boxes" else np.asarray(v).tolist()
                            else:
                                put(pre + k + ".npy", npy(v))
                        put(pre + "info.json", json.dumps(small).encode())
            t = self.traffic
            man = dict(format=FORMAT_NAME, format_version=FORMAT_VERSION, name=self.name, created_by=f"propagon {__version__}",
                       times=self.times.tolist(), transmitters=self.transmitters, receivers=self.receivers, carriers=self.carriers,
                       traffic=None if t is None else dict(names=t.names, kinds=t.kinds, dims=t.dims.tolist(), info=t.info),
                       streets=None if self.streets is None else self.streets.record(), shape=self.shape, tracer=self.tracer,
                       sensors={k: dict(type="camera" if isinstance(s, CameraSensor) else "lidar", **_plain(s)) for k, s in self.sensors.items()},
                       meta=self.meta, checksums=checks)
            z.writestr("manifest.json", json.dumps(man, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        if self._zip is not None and os.path.exists(path) and os.path.samefile(self._zip.filename, path):
            self._zip.close()
            os.replace(tmp, path)
            self._zip, self._checks = zipfile.ZipFile(path), checks
        else:
            os.replace(tmp, path)
        return path

    def close(self):
        if self._zip is not None:
            self._zip.close()
            self._zip = None


def _plain(s):
    return {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, tuple) else v)
            for k, v in ((f, getattr(s, f)) for f in s.__dataclass_fields__)}


def _read_png(data) -> np.ndarray:
    """Read the unfiltered 8-bit RGB PNGs that :func:`propagon.save_png` writes."""
    pos, raw, w, h = 8, b"", 0, 0
    while pos < len(data):
        n, tag = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if tag == b"IHDR":
            w, h = struct.unpack(">II", body[:8])
        elif tag == b"IDAT":
            raw += body
        pos += 12 + n
    a = np.frombuffer(zlib.decompress(raw), np.uint8).reshape(h, -1)
    if a[:, 0].any():
        raise ValueError("this PNG was not written by Propagon; open it with an imaging library")
    return a[:, 1:].reshape(h, w, -1).copy()


def load_sequence(path) -> Sequence:
    """Open a ``.pgq`` file. Channels and sensor data are read when first used."""
    z = zipfile.ZipFile(os.fspath(path))
    man = json.loads(z.read("manifest.json"))
    if man.get("format") != FORMAT_NAME:
        raise ValueError(f"{path} is not a Propagon sequence")
    if man["format_version"] > FORMAT_VERSION:
        raise ValueError(f"{path} uses sequence format {man['format_version']}; this Propagon reads up to {FORMAT_VERSION}: upgrade Propagon")
    s = Sequence(man["name"])
    s._zip, s._checks = z, man["checksums"]
    s.times = np.array(man["times"], float)
    s.transmitters, s.receivers, s.carriers = man["transmitters"], man["receivers"], man["carriers"]
    s.shape, s.tracer, s.meta = man["shape"], man["tracer"], man["meta"]
    if man["streets"]:
        s.streets = StreetNetwork.from_record(man["streets"])
    t = man["traffic"]
    if t:
        s.traffic = Trajectories(s.times, t["names"], t["kinds"], t["dims"], s._get("traffic/position"), s._get("traffic/heading"),
                                 s._get("traffic/speed"), t["info"])
    for k, d in man["sensors"].items():
        cls = CameraSensor if d.pop("type") == "camera" else Lidar
        s.sensors[k] = cls(**{a: tuple(b) if isinstance(b, list) else b for a, b in d.items()})
    return s


# --------------------------------------------------------------------------- #
# Recording
# --------------------------------------------------------------------------- #

def _pick(spec, tr: Trajectories | None) -> list:
    """Names of the road users that ``spec`` means."""
    if tr is None:
        raise ValueError("road users as receivers need traffic")
    if spec == "all":
        return list(tr.names)
    if isinstance(spec, str) and spec not in tr.names:
        groups = {"vehicle": VEHICLES, "person": ("pedestrian", "child")}.get(spec, (spec,))
        out = [n for n, k in zip(tr.names, tr.kinds) if k in groups]
        if not out:
            raise ValueError(f"no road user {spec!r} in the traffic")
        return out
    return [spec] if isinstance(spec, str) else [x for s in spec for x in _pick(s, tr)]


def record(scene, traffic: Trajectories | None = None, transmitters=None, receivers=None, carriers=(28e9,), cameras=(), lidars=(),
           streets: StreetNetwork | None = None, times=None, tracer=None, shape: str = "body", rgb: bool = True,
           max_paths: int | None = 50, seed: int = 0, name: str = "sequence", progress=None, **tracer_kw) -> Sequence:
    """Play ``traffic`` through ``scene`` and record, at every time, the ray-traced
    paths, the camera images and the LiDAR sweeps.

    ``transmitters``: ``{name: position}`` of base stations or roadside units;
    a road user's name as the value puts the transmitter on it (vehicle to
    vehicle). ``receivers``: ``"vehicle"``, ``"person"``, ``"all"``, a kind such
    as ``"bus"``, names, or ``{name: position}`` for fixed ones (positions and
    road users can be mixed in one dict). Antennas sit as in :func:`antenna_offset`.
    ``times``: seconds in the traffic's clock (default all of its samples).
    ``carriers`` in Hz. ``tracer``: a :class:`propagon.RayTracer` on ``scene``, or
    its keywords (default two reflections with diffraction). Doppler comes
    from the speeds of the users and of everything the paths touch.
    The scene is left as it was."""
    from ..raytrace import RayTracer
    if traffic is None and times is None:
        times = [0.0]
    tr = traffic if times is None else (traffic.resample(times) if traffic is not None else None)
    seq = Sequence(name)
    seq.times = tr.times.copy() if tr is not None else np.atleast_1d(np.asarray(times, float))
    seq.traffic, seq.streets, seq.shape = tr, streets, shape
    seq.sensors = {s.name: s for s in [*cameras, *lidars]}
    if len(seq.sensors) != len(cameras) + len(lidars):
        raise ValueError("every sensor needs its own name")
    F = len(seq.times)

    def resolve(spec):
        if spec is None:
            return [], np.zeros((F, 0, 3)), np.zeros((F, 0, 3)), []
        if not isinstance(spec, dict):
            spec = {n: n for n in dict.fromkeys(_pick(spec, tr))}
        P, V, who = np.zeros((F, len(spec), 3)), np.zeros((F, len(spec), 3)), []
        for j, (n, x) in enumerate(spec.items()):
            if isinstance(x, str):
                if tr is None or x not in tr.names:
                    raise ValueError(f"no road user {x!r} in the traffic")
                i = tr.names.index(x)
                p, v = _antenna_tracks(tr, [i])
                P[:, j], V[:, j] = p[:, 0], v[:, 0]
                who.append(i)
            else:
                P[:, j] = np.asarray(x, float).reshape(3)
                who.append(None)
        return list(spec), P, V, who
    terrain = getattr(scene, "terrain", None)
    gz = float(getattr(scene, "ground_z", 0.0))
    tn, tp, tv, tw = resolve(transmitters)
    rn, rp, rv, rw = resolve(receivers)
    for P, who in ((tp, tw), (rp, rw)):                               # road users stand on the ground, wherever it is
        for j, w in enumerate(who):
            if w is not None:
                if terrain is not None:
                    q = tr.position[:, w]
                    ok = np.isfinite(q[:, 0])
                    P[ok, j, 2] += terrain.height(q[ok, 0], q[ok, 1])
                else:
                    P[:, j, 2] += gz
    seq.transmitters, seq.receivers = tn, rn
    channels = bool(tn and rn)
    seq.carriers = [float(f) for f in np.atleast_1d(carriers)] if channels else []
    seq.arrays = {"tx/positions": tp, "tx/velocities": tv, "rx/positions": rp, "rx/velocities": rv}
    if tr is not None:
        seq.arrays.update({"traffic/position": tr.position, "traffic/heading": tr.heading, "traffic/speed": tr.speed})
    if tracer is None and channels:
        tracer = RayTracer(scene, **{"max_depth": 2, **tracer_kw})
    elif tracer is not None and tracer.scene is not scene:
        raise ValueError("the tracer belongs to another scene")
    seq.tracer = tracer_settings(tracer) if tracer is not None else {}
    flats = {(k, f): [] for k in range(len(tn)) for f in seq.carriers}
    block = np.full((F, len(tn), len(rn)), NOT_PRESENT, np.int32)
    try:
        for i in range(F):
            if tr is not None:
                tr.place(scene, i, shape)
            view = View(scene, streets)
            ids = np.array([tr.names.index(o.name) if tr is not None and o.name in tr.names else STATIC
                            for o in view.objects] + [STATIC])
            for k in range(len(tn)):
                here = np.isfinite(rp[i, :, 0]) & np.isfinite(tp[i, k, 0])
                if tw[k] is not None:
                    here &= np.array([w != tw[k] for w in rw], bool)
                sel = np.nonzero(here)[0]
                if len(sel):
                    d = rp[i, sel] - tp[i, k]
                    L = np.linalg.norm(d, axis=1)
                    h = view.cast(tp[i, k][None], d / L[:, None])
                    hit = h["range"] < L - 1e-3
                    block[i, k, sel] = np.where(hit, ids[h["instance"]], FREE)
                for f in seq.carriers:
                    if len(sel):
                        p = tracer.trace(tp[i, k], rp[i, sel], f, tx_velocity=tv[i, k], rx_velocity=rv[i, sel])
                        fl = flatten_paths([prune_paths(p, max_paths)])
                        cnt = np.zeros(len(rn), np.int64)
                        cnt[sel] = np.diff(fl["offsets"])
                    else:
                        fl, cnt = None, np.zeros(len(rn), np.int64)
                    flats[k, f].append((fl, cnt))
            for s in seq.sensors.values():
                if s.host is not None and s.host not in scene.objects:
                    if tr is None or s.host not in tr.names:
                        raise ValueError(f"sensor {s.name!r} rides on {s.host!r}, which is not in the traffic")
                    continue
                seq._frames[s.name, i] = (s.capture(view, rgb) if isinstance(s, CameraSensor) else
                                          s.scan(view, seed=(seed * 1_000_003 + i)))
            if progress:
                progress(i + 1, F)
    finally:
        old = [o for o in list(scene.objects.values()) if getattr(o, "road_user", False)]
        if old and tr is not None:
            scene.remove(*old)
    if channels:
        seq.arrays["blocker"] = block
    for (k, f), parts in flats.items():
        got = [fl for fl, _ in parts if fl is not None]
        m = merge_flat(got) if got else _no_paths()
        m["offsets"] = np.r_[0, np.cumsum(np.concatenate([c for _, c in parts]))].astype(np.int64)
        for q in PATH_FIELDS + ("offsets",):
            seq.arrays[f"paths/{k}/{fc_key(f)}/{q}"] = m[q]
    seq._scene = scene
    return seq


def _no_paths():
    return dict(a=np.zeros((0, 2, 2), np.complex64), delay=np.zeros(0), dod=np.zeros((0, 3), np.float32), doa=np.zeros((0, 3), np.float32),
                doppler=np.zeros(0, np.float32), kind=np.zeros(0, np.int8), order=np.zeros(0, np.int8),
                interactions=np.zeros((0, 1), np.int8), points=np.zeros((0, 1, 3), np.float32), faces=np.zeros((0, 1), np.int32),
                transmissions=np.zeros(0, np.int8))
