"""A radar that looks at moving bodies in a ray-traced scene: range-Doppler maps and micro-Doppler (7.4).

>>> import propagon as pg
>>> from propagon import movers, radarscene
>>> radar = radarscene.Radar.automotive(position=(0, 0, 0.7))                 # 77 GHz, 3 x 4 antennas
>>> walker = movers.pedestrian(speed=1.4, position=(12, 1, 0), heading=180)
>>> data = radar.record([walker], duration=1.0)                               # raw samples of every chirp
>>> data.range_doppler(frame=5)                                               # power over range and speed
>>> data.spectrogram()                                                        # speed over time: micro-Doppler
>>> data.detections(frame=5)
>>> scene = pg.Scene(ground_material="concrete")
>>> radar.record([walker], duration=1.0, tracer=pg.RayTracer(scene))          # also over the ground and walls

Signal
------
The radar sends chirps whose frequency rises by ``bandwidth`` while it takes
``n_samples`` samples. After mixing with the sent chirp an echo with the delay
``tau`` and the size ``a`` is ``a exp(-j 2 pi f(t) tau(t))``: the channel at the
frequency that the chirp has just reached. Every point of every part of a
:class:`~propagon.movers.Mover` is such an echo, with its own distance at the
time of every chirp, so rolling wheels, swinging legs and rotor blades show
their own speeds. ``a`` follows the radar equation ``Pr = Pt g1 g2 lambda^2 sigma /
((4 pi)^3 R1^2 R2^2)``. Noise is thermal (290 K and the noise figure).

Paths through the scene
-----------------------
With a :class:`~propagon.raytrace.RayTracer` the way from the radar to the body
and back may include reflections and edges. A path over flat surfaces looks to
the body like a wave from a mirrored radar; its place comes from the length
and direction of the traced path, so that every part has its exact distance.
Paths are traced every ``update`` seconds and followed in between. Each way
there combines with each way back: with a ground there are four echoes. The
body does not block paths of the scene, but its parts hide each other.
``clutter=True`` adds the scene's own echoes, which stand still unless the
radar moves.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from .geometry import SPEED_OF_LIGHT, angles_of, phi_hat, rotation_matrix, theta_hat
from .kernels import HAVE_NUMBA
from .movers import Mover, _dot, _fresnel, _permittivity, _turn, _unit

__all__ = ["Radar", "RadarData", "RangeDoppler", "Spectrogram", "radar_cross_section"]

K_B = 1.380649e-23


@dataclass
class RangeDoppler:
    """Power (W) over ``speed (V,)`` (m/s, positive towards the radar) and ``range_m (R,)``; ``noise`` is the mean power of an
    empty cell."""

    power: np.ndarray
    range_m: np.ndarray
    speed: np.ndarray
    noise: float
    time: float

    def db(self, floor: float = -10.0) -> np.ndarray:
        """Signal-to-noise ratio in dB, not below ``floor``."""
        return 10 * np.log10(np.maximum(self.power / self.noise, 10 ** (floor / 10)))


@dataclass
class Spectrogram:
    """Power (W) over ``time (T,)`` and ``speed (V,)`` (positive towards the radar); ``noise`` is the mean power of an
    empty cell, a sum over ``looks`` independent range cells and antennas."""

    power: np.ndarray
    time: np.ndarray
    speed: np.ndarray
    noise: float
    looks: int = 1

    def db(self, floor: float = -10.0) -> np.ndarray:
        """Power over the noise in dB, not less than ``floor``."""
        return 10 * np.log10(np.maximum(self.power / self.noise, 10 ** (floor / 10)))

    def signal(self) -> np.ndarray:
        """Power without the noise; zero where a cell does not stand out of it."""
        least = self.noise * (1 + 5 / np.sqrt(self.looks) + 12 / self.looks)
        return np.where(self.power > least, self.power - self.noise, 0.0)

    def edges(self, share: float = 0.01) -> np.ndarray:
        """Lowest and highest speed ``(T, 2)`` of each column that leave ``share`` of its power outside on each side."""
        p = self.signal()
        c = np.cumsum(p, 1) / np.maximum(p.sum(1, keepdims=True), 1e-300)
        at = lambda q: np.array([np.interp(q, row, self.speed) for row in c + 1e-12 * np.arange(c.shape[1])])       # noqa: E731
        return np.stack([at(share), at(1 - share)], 1)

    def mean_speed(self) -> np.ndarray:
        """Mean speed of the power in each column, ``(T,)``."""
        p = self.signal()
        return (p @ self.speed) / np.maximum(p.sum(1), 1e-300)


@dataclass
class Radar:
    """A chirp-sequence (FMCW) radar.

    ``fc``: centre frequency of the sampled part of a chirp; ``bandwidth``:
    what is swept while sampling; ``chirp_period``: from one chirp to the next;
    ``n_chirps``: per frame and transmitter; ``frame_period``: ``None`` for
    frames without gaps. ``tx``, ``rx``: antenna positions in metres in the
    radar's frame (x ahead, y left, z up). Several transmitters send in turn.
    ``antenna``: one element of any Propagon antenna, for both ways (``None``:
    ``polarization`` ``"V"`` or ``"H"`` and a beam whose widths between the 3 dB points are
    ``beamwidth_deg = (azimuth, elevation)``; without them the same everywhere);
    ``gain_dbi`` is added on each way. ``heading`` and ``downtilt`` in degrees. ``receiver``: position of a
    separate receiver (a bistatic radar)."""

    fc: float = 77e9
    bandwidth: float = 500e6
    n_samples: int = 256
    chirp_period: float = 40e-6
    n_chirps: int = 128
    frame_period: float | None = None
    sampling_share: float = 0.8                                              # part of the chirp period that is sampled
    tx: np.ndarray = field(default_factory=lambda: np.zeros((1, 3)))
    rx: np.ndarray = field(default_factory=lambda: np.zeros((1, 3)))
    power_dbm: float = 12.0
    noise_figure_db: float = 14.0
    antenna: object = None
    gain_dbi: float = 0.0
    beamwidth_deg: tuple | None = None
    polarization: str = "V"
    rx_polarization: str | None = None
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    heading: float = 0.0
    downtilt: float = 0.0
    receiver: np.ndarray | None = None

    def __post_init__(self):
        self.tx, self.rx = np.atleast_2d(np.asarray(self.tx, float)), np.atleast_2d(np.asarray(self.rx, float))
        self.position, self.velocity = np.asarray(self.position, float), np.asarray(self.velocity, float)
        if self.receiver is not None:
            self.receiver = np.asarray(self.receiver, float)
        if self.frame_period is not None and self.frame_period < self.n_chirps * len(self.tx) * self.chirp_period * (1 - 1e-9):
            raise ValueError("the chirps of a frame do not fit in frame_period")

    @classmethod
    def automotive(cls, **kw) -> "Radar":
        """A 77 GHz radar for cars: 3 transmitters and 4 receivers in a row (12 virtual antennas half a
        wavelength apart), 0.3 m and 0.15 m/s resolution, up to 38 m and +/- 9.7 m/s."""
        fc = kw.get("fc", 77e9)
        half = SPEED_OF_LIGHT / fc / 2
        d = dict(fc=fc, bandwidth=500e6, n_samples=128, chirp_period=33.3e-6, n_chirps=128, frame_period=0.05, power_dbm=12.0,
                 noise_figure_db=14.0, gain_dbi=10.0, tx=np.outer(4 * half * np.arange(3), [0, 1.0, 0]),
                 rx=np.outer(half * np.arange(4), [0, 1.0, 0]))
        d.update(kw)
        return cls(**d)

    # ---------------------------------------------------------------- numbers
    @property
    def wavelength(self) -> float:
        return SPEED_OF_LIGHT / self.fc

    @property
    def range_resolution(self) -> float:
        return SPEED_OF_LIGHT / (2 * self.bandwidth)

    @property
    def max_range(self) -> float:
        return self.n_samples * self.range_resolution

    @property
    def max_speed(self) -> float:
        """Largest speed without ambiguity, towards or away (m/s)."""
        return self.wavelength / (4 * self.chirp_period * len(self.tx))

    @property
    def speed_resolution(self) -> float:
        return self.wavelength / (2 * self.n_chirps * len(self.tx) * self.chirp_period)

    @property
    def sample_rate(self) -> float:
        return self.n_samples / (self.sampling_share * self.chirp_period)

    @property
    def noise_power(self) -> float:
        """Noise power of one sample (W)."""
        return K_B * 290 * 10 ** (self.noise_figure_db / 10) * self.sample_rate

    def times(self, frames: int) -> np.ndarray:
        """Time of every chirp ``(frames, n_chirps, transmitters)`` (s)."""
        n = len(self.tx)
        period = self.n_chirps * n * self.chirp_period if self.frame_period is None else self.frame_period
        return (np.arange(frames)[:, None, None] * period + np.arange(self.n_chirps)[:, None] * n * self.chirp_period
                + np.arange(n) * self.chirp_period)

    def snr_db(self, range_m, rcs_dbsm: float = 0.0) -> np.ndarray:
        """SNR of one point in the range-Doppler map of one antenna pair, without windows (radar equation)."""
        P = 10 ** ((self.power_dbm - 30 + 2 * self.gain_dbi + rcs_dbsm) / 10) * self.wavelength ** 2 / (4 * np.pi) ** 3
        return 10 * np.log10(P / np.asarray(range_m, float) ** 4 / self.noise_power * self.n_samples * self.n_chirps)

    # ---------------------------------------------------------------- record
    def record(self, targets, duration: float | None = None, frames: int | None = None, tracer=None, clutter: bool = False,
               noise: bool = True, seed: int = 0, update: float = 0.05, spacing: float = 0.06, start: float = 0.0,
               range_db: float = 40.0) -> "RadarData":
        """Raw samples of ``frames`` frames (or for ``duration`` seconds) with the ``targets`` (one
        :class:`~propagon.movers.Mover` or a list).

        ``tracer``: a :class:`~propagon.raytrace.RayTracer` of the scene; ``update``:
        how often paths are traced (s); ``range_db``: paths weaker than the
        strongest by more than this are left out. ``clutter``: the scene's own
        echoes. ``spacing``: distance of the points of rough surfaces (m)."""
        targets = [targets] if isinstance(targets, Mover) else list(targets)
        period = self.frame_period or self.n_chirps * len(self.tx) * self.chirp_period
        if frames is None:
            frames = 1 if duration is None else max(1, int(round(duration / period)))
        t = self.times(frames)
        rng = np.random.default_rng(seed)
        T, N, Nr = t.size, self.n_samples, len(self.rx)
        grid = np.zeros((T, Nr, 2 * N), np.complex64)
        for m in targets:
            self._add(grid, m, start + t.ravel(), tracer, rng, update, spacing, range_db)
        if clutter:
            if tracer is None:
                raise ValueError("clutter needs the tracer of the scene")
            self._clutter(grid, start + t.ravel(), tracer, update, range_db + 20)
        s = _grid_to_samples(grid, N)
        if noise:
            sd = np.sqrt(self.noise_power / 2)
            s = s + sd * (rng.normal(size=s.shape) + 1j * rng.normal(size=s.shape)).astype(np.complex64)
        s = s.reshape(frames, self.n_chirps, len(self.tx), Nr, N)
        return RadarData(s.astype(np.complex64), self, start + t)

    # -- ends of the paths
    def _ends(self):
        tx = dict(position=self.position, velocity=self.velocity, pol=self.polarization)
        rx = dict(tx, pol=self.rx_polarization or self.polarization)
        if self.receiver is not None:
            rx.update(position=self.receiver, velocity=np.zeros(3))
        same = self.receiver is None and rx["pol"] == tx["pol"]
        return tx, rx, same

    def _rotation(self):
        return rotation_matrix(self.heading, self.downtilt, 0.0)

    def _field(self, u, pol):
        """Field of an antenna towards ``u (..., 3)``: ``(theta, phi)`` parts, gain included."""
        g = 10 ** (self.gain_dbi / 20)
        if self.antenna is None:
            v = pol.upper() == "V"
            o = np.ones(u.shape[:-1])
            if self.beamwidth_deg is not None:
                x, y, z = np.moveaxis(u @ self._rotation(), -1, 0)
                az, el = np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))
                loss = 12 * ((az / self.beamwidth_deg[0]) ** 2 + (el / self.beamwidth_deg[1]) ** 2)
                o = 10 ** (-np.minimum(loss, 30.0) / 20)
            return np.stack([o * v, o * (not v)], -1) * g
        a = self.antenna.with_fc(self.fc) if hasattr(self.antenna, "with_fc") else self.antenna
        turn = 0.0 if pol.upper() == "V" else 90.0
        ft, fp = a.field_gcs(u, (self.heading, self.downtilt, turn))
        return np.stack([ft[..., 0], fp[..., 0]], -1) * g

    def _images(self, end, target, t, tracer, update, range_db):
        """Places from which waves come from one end to the target: each with its position ``(T, 3)``, matrix
        ``(T, 2, 2)`` and direction at the radar ``(T, 3)`` (``None``: towards the target)."""
        own = end["position"] + t[:, None] * end["velocity"]
        direct = dict(position=own, matrix=np.broadcast_to(np.diag([1.0, -1.0]).astype(complex), (len(t), 2, 2)), dod=None)
        if tracer is None:
            return [direct]
        n = max(2, int(np.ceil((t[-1] - t[0]) / update)) + 1)
        tk = np.linspace(t[0], t[-1], n)
        c = target.centre(tk)
        seen, out = {}, []
        for k in range(n):
            p = tracer.trace(end["position"] + tk[k] * end["velocity"], c[k][None], self.fc)
            count = {}
            for i in np.nonzero(p.valid[0])[0]:
                if p.interactions is not None and np.any(p.interactions[0, i] == 3):
                    continue                                                 # diffuse paths have no fixed mirror
                L = p.delay[0, i] * SPEED_OF_LIGHT
                key = "direct" if p.kind[0, i] == 0 else (int(p.kind[0, i]), tuple(np.asarray(p.faces[0, i]).tolist()))
                count[key] = count.get(key, -1) + 1
                e = seen.setdefault((key, count[key]), dict(k=[], x=[], M=[], u=[]))
                e["k"].append(k)
                e["x"].append(c[k] + p.doa[0, i] * L)
                e["M"].append(p.a[0, i] * 4 * np.pi * L / self.wavelength)
                e["u"].append(p.dod[0, i])
        size = {q: max(np.linalg.norm(M) for M in e["M"]) for q, e in seen.items()}
        top = max(size.values(), default=0)
        for q, e in seen.items():
            if size[q] < top * 10 ** (-range_db / 20):
                continue
            at = lambda y: np.stack([np.interp(t, tk[e["k"]], y[:, j]) for j in range(y.shape[1])], 1)         # noqa: B023, E731
            M = np.zeros((n, 4), complex)
            M[e["k"]] = np.array(e["M"]).reshape(-1, 4)
            Mt = np.stack([np.interp(t, tk, M[:, j].real) + 1j * np.interp(t, tk, M[:, j].imag) for j in range(4)], 1).reshape(-1, 2, 2)
            if q[0] == "direct":
                out.append(dict(position=own, matrix=Mt, dod=None))
            else:
                out.append(dict(position=at(np.array(e["x"])), matrix=Mt, dod=_unit(at(np.array(e["u"])))))
        return out

    def _add(self, grid, target, t, tracer, rng, update, spacing, range_db):
        """Echoes of one mover: for every part its highlights and the points of its rough surface."""
        tx, rx, same = self._ends()
        Ia = self._images(tx, target, t, tracer, update, range_db)
        Ib = Ia if same else self._images(rx, target, t, tracer, update, range_db)
        ends = Ia if same else Ia + Ib
        pairs = [(a, b if same else len(Ia) + b) for a in range(len(Ia)) for b in range(len(Ib))]
        way = dict(tx=tx, rx=rx, same=same, ends=ends, pairs=pairs, n_tx=len(Ia))
        dt = 1e-6
        poses, later = target.poses(t), target.poses(t + dt)
        tv = _coarse(t, 2e-3)
        at_tv = target.poses(t[tv])
        for q, part in enumerate(target.parts):
            (R, c), (R2, c2) = poses[q], later[q]
            pose = (R, c, (R2 - R) / dt, (c2 - c) / dt)
            turning = np.linalg.norm(pose[2], axis=(1, 2)).max() > 40         # wheels and rotors
            if part.shape.roughness < 1:
                full = turning or len(tv) > 0.4 * len(t)
                self._smooth(grid, t, tv, way, target, q, pose, at_tv, turning, full)
            if part.shape.roughness > 0:
                self._rough(grid, t, tv, way, target, q, pose, at_tv, turning, rng, spacing)

    def _incident(self, way, e, x, c):
        """Field of one end at the middle of a part: ``(theta, phi)`` parts, and as a vector."""
        d = _unit(x - c[0])
        im = way["ends"][e]
        pol = way["tx" if e < way["n_tx"] else "rx"]["pol"]
        dod = im["dod"] if im["dod"] is None else im["dod"][c[1]]
        m = np.einsum("tij,tj->ti", im["matrix"][c[1]], self._field(-d if dod is None else dod, pol))
        th, ph = angles_of(d)
        return m, theta_hat(th, ph) * m[:, :1] + phi_hat(ph) * m[:, 1:]

    @property
    def _const(self):
        return np.sqrt(10 ** ((self.power_dbm - 30) / 10)) * self.wavelength / (4 * np.pi) ** 1.5

    def _smooth(self, grid, t, tv, way, target, q, pose, at_tv, turning, full):
        shape = target.parts[q].shape
        R, c, dR, dc = pose
        use = slice(None) if full else tv
        Ru, cu = R[use], c[use]
        x = [e["position"][use] for e in way["ends"]]
        fields = [self._incident(way, e, x[e], (cu, use))[1] for e in range(len(x))]
        shade = [self._visible(target, q, at_tv, None, None, e["position"][tv]) for e in way["ends"]] if turning else None
        done = {}
        for ia, ib in way["pairs"]:
            key = (min(ia, ib), max(ia, ib)) if way["same"] else (ia, ib)
            if key not in done:
                src, obs = (np.einsum("tji,tj->ti", Ru, x[z] - cu) for z in key)
                xl, F = shape.glints(src, obs, np.einsum("tji,tj->ti", Ru, fields[key[0]]), self.fc, self.range_resolution)
                amp = np.einsum("tpi,ti->tp", F, np.einsum("tji,tj->ti", Ru, fields[key[1]])) * np.sqrt(1 - shape.roughness ** 2)
                shadow = 1.0
                for z in key:
                    v = shade[z] if turning else self._visible(target, q, at_tv, None, xl[tv] if full else xl, way["ends"][z]["position"][tv])
                    shadow = shadow * v
                if full:
                    amp = amp * (_cubic(t[tv], shadow, t) if len(tv) < len(t) else shadow)
                else:
                    xl, amp = _cubic(t[tv], xl, t), _cubic(t[tv], amp * shadow, t)
                done[key] = (amp, c[:, None] + np.einsum("tij,tpj->tpi", R, xl), dc[:, None] + np.einsum("tij,tpj->tpi", dR, xl))
            amp, xx, vv = done[key]
            a1, a2 = way["ends"][ia]["position"][:, None] - xx, way["ends"][ib]["position"][:, None] - xx
            r1, r2 = np.linalg.norm(a1, axis=2), np.linalg.norm(a2, axis=2)
            self._pair(grid, t, way, ia, ib, self._const * amp / (r1 * r2), a1 / r1[..., None], a2 / r2[..., None], r1 + r2, vv)

    def _pair(self, grid, t, way, ia, ib, A, d1, d2, length, v):
        speed = _dot(d1 + d2, v)
        u1, u2 = (way["ends"][z]["dod"] for z in (ia, ib))
        u1, u2 = -d1 if u1 is None else u1[:, None], -d2 if u2 is None else u2[:, None]
        if np.any(way["tx"]["velocity"]):
            speed = speed + _dot(u1, way["tx"]["velocity"]) + _dot(u2, way["rx"]["velocity"])
        self._deposit(grid, t, A, length, speed, u1, u2)

    def _rough(self, grid, t, tv, way, target, q, pose, at_tv, turning, rng, spacing):
        shape = target.parts[q].shape
        R, c, dR, dc = pose
        xl, nl, dA = shape.surface(max(spacing, np.sqrt(_area(shape) / 250)), rng)
        rs, _ = _fresnel(_permittivity(shape.material, self.fc), np.ones(1))
        size = self._const * shape.roughness * abs(rs[0]) * np.sqrt(4 * dA) * shape._gain()
        x2 = 1 / (1 + 10 ** (shape.cross_db / 10))
        phase = np.sqrt(1 - x2) * np.exp(2j * np.pi * rng.random(len(xl))) * size
        psi = np.sqrt(x2) * np.exp(2j * np.pi * rng.random(len(xl))) * size
        m = [self._incident(way, e, end["position"], (c, slice(None)))[0] for e, end in enumerate(way["ends"])]
        shade = [self._visible(target, q, at_tv, None if turning else xl, None, end["position"][tv]) for end in way["ends"]]
        co = np.array([m[a][:, 0] * m[b][:, 0] + m[a][:, 1] * m[b][:, 1] for a, b in way["pairs"]])
        cross = np.array([m[a][:, 1] * m[b][:, 0] - m[a][:, 0] * m[b][:, 1] for a, b in way["pairs"]])
        if HAVE_NUMBA:
            Q = self._rotation()
            own = np.array([e["dod"] is None for e in way["ends"]])
            dod = np.array([np.zeros((len(t), 3)) if e["dod"] is None else e["dod"] for e in way["ends"]])
            i, w = _steps(t, tv)
            _rough_nb(grid, R.copy(), c.copy(), dR.copy(), dc.copy(), xl, nl, phase, psi, np.array([e["position"] for e in way["ends"]]), own, dod,
                      np.array([np.broadcast_to(v, (len(tv), len(xl))) for v in shade]), i, w, np.array(way["pairs"]), co, cross,
                      (self.tx @ Q.T)[np.arange(len(t)) % len(self.tx)], self.rx @ Q.T, way["tx"]["velocity"], way["rx"]["velocity"],
                      2 * np.pi / self.wavelength, 2 * self.bandwidth / SPEED_OF_LIGHT,
                      2 * self.fc * self.sampling_share * self.chirp_period / SPEED_OF_LIGHT, 2.0 * (self.n_samples - 1), _KB)
            return
        x = c[:, None] + np.einsum("tij,pj->tpi", R, xl)
        v = dc[:, None] + np.einsum("tij,pj->tpi", dR, xl)
        n = np.einsum("tij,pj->tpi", R, nl)
        geo = []
        for e, end in enumerate(way["ends"]):
            a = end["position"][:, None] - x
            r = np.linalg.norm(a, axis=2)
            a /= r[..., None]
            geo.append((a, r, np.sqrt(np.maximum(_dot(a, n), 0)) / r * _between_times(t, tv, shade[e])))
        for z, (ia, ib) in enumerate(way["pairs"]):
            (d1, r1, w1), (d2, r2, w2) = geo[ia], geo[ib]
            self._pair(grid, t, way, ia, ib, (co[z][:, None] * phase + cross[z][:, None] * psi) * w1 * w2, d1, d2, r1 + r2, v)

    def _deposit(self, grid, t, A, length, speed, u1, u2):
        """Add echoes ``A (T, P)`` with path ``length`` (m) that gets shorter by ``speed`` (m/s) to the range grid."""
        Q, k = self._rotation(), 2 * np.pi / self.wavelength
        i = np.arange(len(t)) % len(self.tx)
        A = A * np.exp(-1j * k * length)
        if np.any(self.tx):
            A = A * np.exp(1j * k * np.einsum("tpi,ti->tp", np.broadcast_to(u1, A.shape + (3,)), (self.tx @ Q.T)[i]))
        bins = (self.bandwidth * length - self.fc * speed * self.sampling_share * self.chirp_period) / SPEED_OF_LIGHT
        A = np.where(length * self.bandwidth / SPEED_OF_LIGHT < self.n_samples - 1, A, 0)
        for r, x in enumerate(self.rx @ Q.T):
            B = A if not np.any(x) else A * np.exp(1j * k * np.einsum("...i,i->...", u2, x))
            _spread(grid[:, r], B, 2 * bins)

    def _visible(self, target, own, poses, local, moving, end):
        """Share of the field that passes the other parts between points of a part and one end ``(T, P)``. Points:
        ``local (P, 3)`` fixed on the part, ``moving (T, P, 3)`` in its frame, or its centre."""
        R, c = poses[own]
        x = c[:, None] if moving is None and local is None else c[:, None] + (
            np.einsum("tij,pj->tpi", R, local) if moving is None else np.einsum("tij,tpj->tpi", R, moving))
        v = np.ones(x.shape[:2])
        for j, part in enumerate(target.parts):
            if j != own and part.hides and part.shape.opaque:
                v *= _shade(x, end, poses[j], part.shape, self.wavelength)
        return v

    def _clutter(self, grid, t, tracer, update, range_db):
        tx, rx, _ = self._ends()
        moves = np.any(tx["velocity"])
        step = max(1, int(round(update / max(t[1] - t[0], 1e-12)))) if moves else len(t)
        const = np.sqrt(10 ** ((self.power_dbm - 30) / 10))
        for s in range(0, len(t), step):
            sel = slice(s, min(len(t), s + step))
            t0 = 0.5 * (t[sel][0] + t[sel][-1]) if moves else 0.0
            a, b = tx["position"] + t0 * tx["velocity"], rx["position"] + t0 * rx["velocity"]
            if self.receiver is None:
                b = b + np.array([0, 0, 1e-4])                               # the tracer needs two different points
            p = tracer.trace(a, b[None], self.fc, tx_velocity=tx["velocity"], rx_velocity=rx["velocity"])
            ok = np.nonzero(p.valid[0] & (p.kind[0] != 0))[0] if self.receiver is None else np.nonzero(p.valid[0])[0]
            if not len(ok):
                continue
            g1 = self._field(p.dod[0, ok], tx["pol"])
            g2 = self._field(p.doa[0, ok], rx["pol"])
            A = np.einsum("pi,pij,pj->p", g2, p.a[0, ok], g1) * const
            keep = np.abs(A) > np.abs(A).max() * 10 ** (-range_db / 20)
            ok, A = ok[keep], A[keep]
            L = p.delay[0, ok] * SPEED_OF_LIGHT
            v = p.doppler[0, ok] * self.wavelength if p.doppler is not None else 0 * L
            tt = t[sel]
            sub = np.zeros((len(tt),) + grid.shape[1:], grid.dtype)
            self._deposit(sub, tt, np.broadcast_to(A, (len(tt), len(A))), L - v * (tt[:, None] - t0), np.broadcast_to(v, (len(tt), len(A))),
                          p.dod[0, ok][None], p.doa[0, ok][None])
            grid[sel] += sub

    def copy(self, **kw) -> "Radar":
        new = copy.copy(self)
        for q, v in kw.items():
            if not hasattr(new, q):
                raise AttributeError(q)
            setattr(new, q, v)
        new.__post_init__()
        return new


def _area(shape):
    a, b, c = shape.semi
    return 4 * np.pi * (((a * b) ** 1.6075 + (a * c) ** 1.6075 + (b * c) ** 1.6075) / 3) ** (1 / 1.6075)


def _coarse(t, step):
    """Indices of times at most about ``step`` apart, first and last of every frame included."""
    if len(t) < 3:
        return np.arange(len(t))
    keep = [0]
    d = np.diff(t)
    gap = d > 3 * np.median(d)
    for i in range(1, len(t)):
        if i == len(t) - 1 or gap[i - 1] or gap[i] or t[i] - t[keep[-1]] >= step:
            keep.append(i)
    return np.array(keep)


def _steps(t, tv):
    """Interval and weight for linear interpolation from the times ``t[tv]`` to ``t``."""
    if len(tv) < 2:
        return np.zeros(len(t), int), np.zeros(len(t))
    i = np.clip(np.searchsorted(t[tv], t, side="right") - 1, 0, len(tv) - 2)
    return i, np.clip((t - t[tv[i]]) / (t[tv[i + 1]] - t[tv[i]]), 0, 1)


def _between_times(t, tv, y):
    i, w = _steps(t, tv)
    return y if len(tv) == len(t) else (1 - w)[:, None] * y[i] + w[:, None] * y[np.minimum(i + 1, len(y) - 1)]


def _cubic(tk, y, t):
    """Cubic interpolation of ``y (K, ...)`` from ``tk`` to ``t``, slopes from three points."""
    if len(tk) < 3:
        i, w = _steps(t, np.array([0, len(t) - 1]))
        w = w.reshape((-1,) + (1,) * (y.ndim - 1))
        return (1 - w) * y[0] + w * y[-1]
    h = np.diff(tk)
    s = np.diff(y, axis=0) / h.reshape((-1,) + (1,) * (y.ndim - 1))
    e = (slice(None),) + (None,) * (y.ndim - 1)
    m = np.concatenate([s[:1], (s[:-1] * h[1:][e] + s[1:] * h[:-1][e]) / (h[1:] + h[:-1])[e], s[-1:]])
    m[0], m[-1] = 1.5 * s[0] - 0.5 * m[1], 1.5 * s[-1] - 0.5 * m[-2]
    i = np.clip(np.searchsorted(tk, t, side="right") - 1, 0, len(tk) - 2)
    u, g = ((t - tk[i]) / h[i])[e], h[i][e]
    return ((1 + 2 * u) * (1 - u) ** 2 * y[i] + u * (1 - u) ** 2 * g * m[i] + u ** 2 * (3 - 2 * u) * y[i + 1]
            + u ** 2 * (u - 1) * g * m[i + 1])


def _shade(x, end, pose, shape, lam):
    """Field behind a part: ``x (T, P, 3)`` points, ``end (T, 3)`` the radar; knife edge at its outline (ITU-R P.526)."""
    R, c = pose
    a = np.einsum("tji,tpj->tpi", R, x - c[:, None])
    b = np.einsum("tji,tpj->tpi", R, end[:, None] - x)
    D = np.linalg.norm(b, axis=2)
    u, w = a / shape.semi, b / shape.semi
    s = np.clip(-_dot(u, w) / np.maximum(_dot(w, w), 1e-300), 0, 1)
    if max(shape.power) > 2.01:                                              # outline of a box: search near the closest point
        g0 = np.linalg.norm(u + s[..., None] * w, axis=2)
        near = g0 < 2.0
        if near.any():
            half = 2.5 / np.linalg.norm(w[near], axis=1)
            tt = np.clip(s[near][:, None] + half[:, None] * np.linspace(-1, 1, 25), 0, 1)
            y = np.abs(u[near][:, None] + tt[..., None] * w[near][:, None])
            p, q = shape.power
            g = ((y[..., 0] ** p + y[..., 1] ** p) ** (q / p) + y[..., 2] ** q) ** (1 / q)
            i = g.argmin(1)
            r = np.arange(len(i))
            s[near] = tt[r, i]
            g0[near] = g[r, i]
        g = g0
    else:
        g = np.linalg.norm(u + s[..., None] * w, axis=2)
    clear = (g - 1) * np.linalg.norm((u + s[..., None] * w) * shape.semi, axis=2) / np.maximum(g, 1e-9)
    F = np.sqrt(lam * s * (1 - s) * D)
    v = -np.sqrt(2) * clear / np.maximum(F, 1e-3)
    return np.minimum(1.0, 0.4519 / (np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1 + 1e-12))


# --------------------------------------------------------------------------- #
# sums of tones: spread on a grid of twice the length, then one FFT
# --------------------------------------------------------------------------- #
_W, _BETA = 6, 13.86
_KB = np.i0(_BETA * np.sqrt(np.maximum(1 - np.linspace(0, 1, 2049) ** 2, 0))) / np.i0(_BETA)

if HAVE_NUMBA:
    from numba import njit, prange

    @njit(cache=True, parallel=True, fastmath=True)
    def _spread_nb(grid, A, x, kb):
        T, P = A.shape
        M = grid.shape[1]
        even = M % 4 == 0                                                    # the phase is counted from the middle sample
        for t in prange(T):
            for p in range(P):
                a = A[t, p]
                if a == 0:
                    continue
                y = x[t, p]
                i0 = int(np.ceil(y - 3.0))
                for i in range(6):
                    d = abs(i0 + i - y) * (2048 / 3.0)
                    j = int(d)
                    if j < 2048:
                        w = kb[j] + (d - j) * (kb[j + 1] - kb[j])
                        q = (i0 + i) // M
                        grid[t, i0 + i - q * M] += np.complex64((-w if even and q % 2 else w) * a)


    @njit(cache=True, parallel=True, fastmath=True)
    def _rough_nb(grid, R, c, dR, dc, xl, nl, phase, psi, ends, own, dod, shade, step, weight, pairs, co, cross, tx, rx, vt, vr, k,
                  per_metre, per_speed, last, kb):
        """All points of a rough part: same sums as :meth:`Radar._rough`."""
        T, P, E, Z, Nr, M = R.shape[0], xl.shape[0], ends.shape[0], pairs.shape[0], rx.shape[0], grid.shape[2]
        even = M % 4 == 0
        moving = bool((vt != 0).any() or (vr != 0).any())
        for t in prange(T):
            d, r, w = np.empty((E, 3)), np.empty(E), np.empty(E)
            i, f = step[t], weight[t]
            i2 = min(i + 1, shade.shape[1] - 1)
            for p in range(P):
                x0 = c[t, 0] + R[t, 0, 0] * xl[p, 0] + R[t, 0, 1] * xl[p, 1] + R[t, 0, 2] * xl[p, 2]
                x1 = c[t, 1] + R[t, 1, 0] * xl[p, 0] + R[t, 1, 1] * xl[p, 1] + R[t, 1, 2] * xl[p, 2]
                x2 = c[t, 2] + R[t, 2, 0] * xl[p, 0] + R[t, 2, 1] * xl[p, 1] + R[t, 2, 2] * xl[p, 2]
                n0 = R[t, 0, 0] * nl[p, 0] + R[t, 0, 1] * nl[p, 1] + R[t, 0, 2] * nl[p, 2]
                n1 = R[t, 1, 0] * nl[p, 0] + R[t, 1, 1] * nl[p, 1] + R[t, 1, 2] * nl[p, 2]
                n2 = R[t, 2, 0] * nl[p, 0] + R[t, 2, 1] * nl[p, 1] + R[t, 2, 2] * nl[p, 2]
                lit = False
                for e in range(E):
                    a0, a1, a2 = ends[e, t, 0] - x0, ends[e, t, 1] - x1, ends[e, t, 2] - x2
                    r[e] = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
                    d[e, 0], d[e, 1], d[e, 2] = a0 / r[e], a1 / r[e], a2 / r[e]
                    q = d[e, 0] * n0 + d[e, 1] * n1 + d[e, 2] * n2
                    w[e] = np.sqrt(q) / r[e] * ((1 - f) * shade[e, i, p] + f * shade[e, i2, p]) if q > 0 else 0.0
                    lit = lit or w[e] > 0
                if not lit:
                    continue
                v0 = dc[t, 0] + dR[t, 0, 0] * xl[p, 0] + dR[t, 0, 1] * xl[p, 1] + dR[t, 0, 2] * xl[p, 2]
                v1 = dc[t, 1] + dR[t, 1, 0] * xl[p, 0] + dR[t, 1, 1] * xl[p, 1] + dR[t, 1, 2] * xl[p, 2]
                v2 = dc[t, 2] + dR[t, 2, 0] * xl[p, 0] + dR[t, 2, 1] * xl[p, 1] + dR[t, 2, 2] * xl[p, 2]
                for z in range(Z):
                    a, b = pairs[z, 0], pairs[z, 1]
                    W = w[a] * w[b]
                    L = r[a] + r[b]
                    if W == 0 or 2 * L * per_metre / 2 >= last:
                        continue
                    if own[a]:
                        u0, u1, u2 = -d[a, 0], -d[a, 1], -d[a, 2]
                    else:
                        u0, u1, u2 = dod[a, t, 0], dod[a, t, 1], dod[a, t, 2]
                    if own[b]:
                        s0, s1, s2 = -d[b, 0], -d[b, 1], -d[b, 2]
                    else:
                        s0, s1, s2 = dod[b, t, 0], dod[b, t, 1], dod[b, t, 2]
                    speed = (d[a, 0] + d[b, 0]) * v0 + (d[a, 1] + d[b, 1]) * v1 + (d[a, 2] + d[b, 2]) * v2
                    if moving:
                        speed += u0 * vt[0] + u1 * vt[1] + u2 * vt[2] + s0 * vr[0] + s1 * vr[1] + s2 * vr[2]
                    y = per_metre * L - per_speed * speed
                    first = int(np.ceil(y - 3.0))
                    A = (co[z, t] * phase[p] + cross[z, t] * psi[p]) * W
                    ang = -k * L + k * (u0 * tx[t, 0] + u1 * tx[t, 1] + u2 * tx[t, 2])
                    for q in range(Nr):
                        g = ang + k * (s0 * rx[q, 0] + s1 * rx[q, 1] + s2 * rx[q, 2])
                        B = A * complex(np.cos(g), np.sin(g))
                        for m in range(6):
                            h = abs(first + m - y) * (2048 / 3.0)
                            j = int(h)
                            if j < 2048:
                                g2 = kb[j] + (h - j) * (kb[j + 1] - kb[j])
                                turn = (first + m) // M
                                grid[t, q, first + m - turn * M] += np.complex64((-g2 if even and turn % 2 else g2) * B)


def _spread(grid, A, x):
    """Add ``A (T, P)`` at the positions ``x`` (in cells of ``grid (T, M)``) with a Kaiser-Bessel window."""
    if HAVE_NUMBA:
        _spread_nb(grid, np.ascontiguousarray(A), np.ascontiguousarray(np.broadcast_to(x, A.shape)), _KB)
        return
    T, M = grid.shape
    t, p = np.nonzero(A)
    a, y = A[t, p], np.broadcast_to(x, A.shape)[t, p]
    for u in range(0, len(t), 500_000):
        c = slice(u, u + 500_000)
        i = np.ceil(y[c] - _W / 2).astype(int)[:, None] + np.arange(_W)
        d = np.minimum(np.abs(i - y[c, None]) * (2048 / (_W / 2)), 2047.999)
        j = d.astype(int)
        v = ((_KB[j] + (d - j) * (_KB[j + 1] - _KB[j])) * a[c, None]).ravel()
        first, last = i.min(), i.max() + 1
        n = last - first
        at = (t[c, None] * n + i - first).ravel()
        s = (np.bincount(at, v.real, T * n) + 1j * np.bincount(at, v.imag, T * n)).reshape(T, n)
        for e in range(first // M, (last - 1) // M + 1):                     # turns around the end of the grid
            k = np.arange(max(first, e * M), min(last, (e + 1) * M))
            grid[:, k - e * M] += (-1 if M % 4 == 0 and e % 2 else 1) * s[:, k - first]      # the phase is counted from the middle sample


def _grid_to_samples(grid, N):
    """Samples ``exp(-j 2 pi x (n - (N - 1) / 2) / N)`` of everything on the grid (cells of half a bin)."""
    M = grid.shape[-1]
    n = np.arange(N) - (N - 1) / 2
    f = n / M
    q = np.sqrt(np.maximum(_BETA ** 2 - (np.pi * _W * f) ** 2, 1e-12))
    window = _W * np.sinh(q) / q / np.i0(_BETA)
    shift = np.exp(2j * np.pi * np.arange(M) * (N - 1) / 2 / M).astype(np.complex64)
    return (np.fft.fft(grid * shift, axis=-1)[..., :N] / window).astype(np.complex64)


# --------------------------------------------------------------------------- #
# recorded data
# --------------------------------------------------------------------------- #
@dataclass
class RadarData:
    """Raw samples ``(frames, chirps, transmitters, receivers, samples)`` in square roots of watts, the
    radar and the time of each chirp. Recordings of real radars fit too: see :meth:`from_samples`."""

    samples: np.ndarray
    radar: Radar
    times: np.ndarray

    @classmethod
    def from_samples(cls, samples, radar: Radar, conjugate: bool = False) -> "RadarData":
        """Measured samples in the same order. ``conjugate``: for radars in which a longer way gives a rising
        phase (test: all echoes then lie in the second half of the range axis)."""
        s = np.asarray(samples)
        want = (radar.n_chirps, len(radar.tx), len(radar.rx), radar.n_samples)
        if s.ndim != 5 or s.shape[1:] != want:
            raise ValueError(f"samples must be (frames, {', '.join(map(str, want))})")
        return cls(np.conj(s) if conjugate else s, radar, radar.times(len(s)))

    # ---------------------------------------------------------------- steps
    def ranges(self, frame=None, oversample: int = 1) -> tuple:
        """Range spectrum of every chirp and the range axis (m); Hann window, noise power per cell as in a sample."""
        s = self.samples if frame is None else self.samples[frame]
        N = s.shape[-1]
        w = np.hanning(N + 2)[1:-1]
        w = w / np.sqrt(np.sum(w ** 2))
        M = N * oversample
        R = np.fft.ifft(s * w, M, axis=-1) * M
        return R, np.arange(M) / oversample * self.radar.range_resolution

    def _beam(self, X, azimuth_deg):
        """Sum the antenna pairs (axes -3, -2) towards an azimuth in the radar's frame."""
        q = (self.radar.tx[:, None] + self.radar.rx[None])
        az = np.radians(azimuth_deg)
        k = 2 * np.pi / self.radar.wavelength
        w = np.exp(-1j * k * (q @ np.array([np.cos(az), np.sin(az), 0])))
        return np.einsum("...abn,ab->...n", X, w) / np.sqrt(w.size)

    def _doppler(self, frame, static: bool, oversample: int):
        R, r = self.ranges(frame)
        if static:
            R = R - R.mean(0, keepdims=True)
        C = R.shape[0]
        w = np.hanning(C + 2)[1:-1]
        w = w / np.sqrt(np.sum(w ** 2))
        V = C * oversample
        X = np.fft.fftshift(np.fft.fft(R * w[:, None, None, None], V, axis=0), axes=0)
        fd = np.fft.fftshift(np.fft.fftfreq(V))                              # turns per repetition
        # transmitters send one after the other: undo the phase of the motion in between
        n = X.shape[1]
        X = X * np.exp(-2j * np.pi * fd[:, None] * np.arange(n) / n)[:, :, None, None]
        return X, r, 2 * self.radar.max_speed * fd

    def range_doppler(self, frame: int = 0, azimuth_deg: float | None = None, remove_static: bool = False,
                      oversample: int = 1) -> RangeDoppler:
        """Power over speed and range of one frame: mean of all antenna pairs, or their beam towards
        ``azimuth_deg``. ``remove_static`` subtracts what does not change during the frame."""
        X, r, v = self._doppler(frame, remove_static, oversample)
        P = np.mean(np.abs(X) ** 2, axis=(1, 2)) if azimuth_deg is None else np.abs(self._beam(X, azimuth_deg)) ** 2
        return RangeDoppler(P, r, v, self.radar.noise_power, float(self.times[frame].mean()))

    def range_time(self, remove_static: bool = False) -> tuple:
        """``(power (frames, R), times, ranges)``."""
        R, r = self.ranges()
        if remove_static:
            R = R - R.mean(1, keepdims=True)
        return np.mean(np.abs(R) ** 2, axis=(1, 2, 3)), self.times.mean(axis=(1, 2)), r

    def spectrogram(self, range_m: tuple | None = None, window: int | None = None, hop: int | None = None, remove_static: bool = False,
                    azimuth_deg: float | None = None, oversample: int = 1) -> Spectrogram:
        """Speed over time, summed over the cells within ``range_m = (nearest, farthest)``.

        ``window`` and ``hop`` in chirps of one transmitter (default: a frame,
        and half of it when frames follow without gaps)."""
        R, r = self.ranges()
        ok = np.ones(len(r), bool) if range_m is None else (r >= range_m[0]) & (r <= range_m[1])
        R = R[..., ok]
        F, C = R.shape[:2]
        joined = self.radar.frame_period is None or np.isclose(self.radar.frame_period, C * len(self.radar.tx) * self.radar.chirp_period)
        W = min(window or C, F * C if joined else C)
        H = hop or max(1, W // 2 if joined else W)
        if joined:
            R = R.reshape((1, F * C) + R.shape[2:])
        t = self.times.mean(2).reshape(R.shape[:2])
        w = np.hanning(W + 2)[1:-1]
        w = w / np.sqrt(np.sum(w ** 2))
        V = W * oversample
        P, tt = [], []
        fd = np.fft.fftshift(np.fft.fftfreq(V))
        for f in range(R.shape[0]):
            for s in range(0, R.shape[1] - W + 1, H):
                x = R[f, s:s + W]
                if remove_static:
                    x = x - x.mean(0, keepdims=True)
                X = np.fft.fftshift(np.fft.fft(x * w[:, None, None, None], V, axis=0), axes=0)
                if azimuth_deg is not None:
                    n = X.shape[1]
                    X = self._beam(X * np.exp(-2j * np.pi * fd[:, None] * np.arange(n) / n)[:, :, None, None], azimuth_deg)
                    P.append(np.sum(np.abs(X) ** 2, axis=1))
                else:
                    P.append(np.mean(np.abs(X) ** 2, axis=(1, 2)).sum(1))
                tt.append(t[f, s:s + W].mean())
        pairs = 1 if azimuth_deg is not None else self.samples.shape[2] * self.samples.shape[3]
        n = int(ok.sum())
        alone = n / (1 + 17 / 18 * (n - 1) / max(n, 1))                      # neighbours share noise through the Hann window
        return Spectrogram(np.array(P), np.array(tt), 2 * self.radar.max_speed * fd, self.radar.noise_power * n, max(1, int(alone * pairs)))

    def range_angle(self, frame: int = 0, azimuths_deg=None, remove_static: bool = False) -> tuple:
        """``(power (A, R), azimuths, ranges)``: beams of all antenna pairs over the azimuth, power summed over speed."""
        az = np.arange(-60, 61, 1.0) if azimuths_deg is None else np.asarray(azimuths_deg, float)
        X, r, _ = self._doppler(frame, remove_static, 1)
        return np.array([np.sum(np.abs(self._beam(X, a)) ** 2, 0) for a in az]), az, r

    def detections(self, frame: int = 0, p_fa: float = 1e-6, remove_static: bool = False, max_targets: int = 50) -> list:
        """Peaks above the noise and the neighbours of one frame (CFAR), strongest first: range, speed, azimuth and SNR."""
        from .link.sensing import cfar
        X, r, v = self._doppler(frame, remove_static, 1)
        P = np.mean(np.abs(X) ** 2, axis=(1, 2))
        hit, _ = cfar(P, p_fa, guard=(3, 3), train=(5, 8), n_rx=X.shape[1] * X.shape[2])
        near = np.max([np.roll(P, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b], axis=0)
        peaks = np.argwhere(hit & (P >= near))
        peaks = peaks[np.argsort(-P[peaks[:, 0], peaks[:, 1]])][:max_targets]
        out = []
        az = np.arange(-70, 70.5, 0.5)
        for i, j in peaks:
            def finer(row, x):
                a, b, c = np.log(np.maximum(row, 1e-300))
                q = a - 2 * b + c
                return x if q >= 0 else x + float(np.clip(0.5 * (a - c) / q, -0.5, 0.5))
            jj = finer(P[i, [j - 1, j, (j + 1) % P.shape[1]]], j)
            ii = finer(P[[i - 1, i, (i + 1) % P.shape[0]], j], i)
            d = dict(range_m=float(jj * self.radar.range_resolution), speed=float(v[0] + ii * (v[1] - v[0])),
                     snr_db=float(10 * np.log10(P[i, j] / self.radar.noise_power)))
            if X.shape[1] * X.shape[2] > 1:
                b = [abs(self._beam(X[i][..., j:j + 1], a)[0]) for a in az]
                d["azimuth_deg"] = float(az[int(np.argmax(b))])
            out.append(d)
        return out


class _Swaying(Mover):
    """A body on the spot whose heading differs from look to look."""

    def frame(self, t):
        i = np.floor(np.atleast_1d(np.asarray(t, float)) / 0.037 + 0.5)
        return _turn("z", np.radians(self.info["sway"] * (2 * (i * 0.6180339887498949 % 1) - 1))), np.zeros((len(i), 3))


def radar_cross_section(target: Mover, fc: float = 77e9, azimuth_deg=0.0, elevation_deg: float = 0.0, distance: float = 30.0,
                        looks: int = 200, polarization: str = "V", rx_polarization: str | None = None, sway_deg: float = 1.0,
                        seed: int = 0) -> np.ndarray:
    """Radar cross section (m^2) of a moving body for ``looks`` moments ``(azimuths, looks)``.

    ``azimuth_deg``: direction to the radar from the body's own x axis (0:
    seen from the front). The looks are spread over the motion, 37 ms apart,
    with the body held at its place, and over ``sway_deg`` to both sides of the
    direction; take the mean for the average."""
    body = _Swaying(target.name, target.parts, info=dict(sway=sway_deg))
    out = []
    mid = body.centre(np.zeros(1))[0]
    for i, az in enumerate(np.atleast_1d(np.asarray(azimuth_deg, float))):
        e, a = np.radians(elevation_deg), np.radians(az)
        p = mid + distance * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        r = Radar(fc=fc, bandwidth=1e6, n_samples=8, chirp_period=0.037, n_chirps=looks, power_dbm=30.0, position=p,
                  polarization=polarization, rx_polarization=rx_polarization, sampling_share=1e-3)
        s = r.record(body, frames=1, noise=False, seed=seed + i).samples[0, :, 0, 0]
        out.append(np.mean(np.abs(s) ** 2, 1) * (4 * np.pi) ** 3 * distance ** 4 / r.wavelength ** 2)
    return np.array(out)
