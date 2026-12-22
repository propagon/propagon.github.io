"""The solver inside the ray tracer: objects solved with full-wave accuracy as
part of a traced scene.

A :class:`FullWaveObject` replaces an object of the scene (a person, a pole,
a sign, a car part, a drone) by its exact scattering. The scene is traced
without it, and every traced path to the object is scattered into every path
that leaves it::

    received = paths without the object + sum over (in, out) of  a_out S(in, out) a_in

``S`` holds everything the object does to a wave: reflection, diffraction,
creeping and surface waves, resonance, penetration and, in the forward
direction, its shadow. A person who blocks the direct path therefore needs no
extra rule: the scattered field cancels the direct one behind them.

Left out are waves that go from the object to the scene and back to the object
(several bounces between the two).
"""
from __future__ import annotations

import numpy as np

from ..geometry import SPEED_OF_LIGHT, rotation_matrix
from .mom import ETA0, Model, dipole_wave, plane_wave

__all__ = ["FullWaveObject", "trace_with_objects", "join_echoes", "KIND_OBJECT"]

KIND_OBJECT = 7            # Paths.kind of a path scattered by a full-wave object
INTER_OBJECT = 3           # its interaction type: scattering


class FullWaveObject:
    """An object solved by the method of moments, placed in a scene.

    ``model``: a :class:`~propagon.fullwave.mom.Model` (or bodies) in the
    object's own frame, without ports; ``fc``: frequency (Hz); ``position``,
    ``orientation`` (yaw, pitch, roll in degrees) and ``velocity`` (m/s) as for
    :class:`~propagon.objects.SceneObject`. The system is factorised once;
    moving or turning the object afterwards costs nothing.

    ``reference``: the point of the object frame that paths are traced to
    (default: the centre of its bounding box)."""

    def __init__(self, model, fc: float, position=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0),
                 velocity=(0.0, 0.0, 0.0), name: str = "object", formulation: str = "auto", reference=None):
        self.model = model if isinstance(model, Model) else Model(model)
        if self.model.ground:
            raise ValueError("leave the ground to the ray tracer: build the model without ground=True")
        self.fc = float(fc)
        self.position = np.asarray(position, float)
        self.orientation = tuple(orientation)
        self.velocity = np.asarray(velocity, float)
        self.name = name
        v = np.concatenate([b.vertices for b in self.model.bodies])
        self.reference = (v.min(0) + v.max(0)) / 2 if reference is None else np.asarray(reference, float)
        self.size = 2 * float(np.linalg.norm(v - self.reference, axis=1).max())
        self._factor = self.model.factor(self.fc, formulation)

    @property
    def rotation(self) -> np.ndarray:
        return rotation_matrix(*self.orientation)

    @property
    def centre(self) -> np.ndarray:
        """The traced point in scene coordinates."""
        return self.position + self.rotation @ self.reference

    @property
    def far_distance(self) -> float:
        """``2 D^2 / lambda`` (m): beyond it the waves at the object are plane."""
        return 2 * self.size ** 2 * self.fc / SPEED_OF_LIGHT

    def smatrix(self, incident, scattered, source=None, observer=None) -> np.ndarray:
        """Scattering matrices ``(K, 2, 2)`` for ``K`` pairs of directions in
        scene coordinates, ``|S|^2`` in m^2: the conventions of
        :func:`propagon.radar.rcs`. With ``source`` and ``observer`` points
        ``(K, 3)`` the waves are those of short dipoles there, near field
        included, scaled to their value at the centre of the object."""
        from ..radar import _basis
        ki = np.atleast_2d(np.asarray(incident, float))
        ks = np.atleast_2d(np.asarray(scattered, float))
        ki, ks = np.broadcast_arrays(ki, ks)
        R, k = self.rotation, 2 * np.pi * self.fc / SPEED_OF_LIGHT
        near = source is not None
        src = ki if not near else np.broadcast_to(np.asarray(source, float), ki.shape)
        obs = ks if not near else np.broadcast_to(np.asarray(observer, float), ks.shape)
        lo = lambda p: (p - self.position) @ R                                      # noqa: E731

        def columns(d, pts, reaction):
            """Tested waves for the unique rows of (direction, point)."""
            key = np.round(np.c_[d, pts], 12)
            uni, inv = np.unique(key, axis=0, return_inverse=True)
            first = np.array([np.nonzero(inv.reshape(-1) == i)[0][0] for i in range(len(uni))])
            out = []
            for i in first:
                away = -d[i]                             # from the object towards the source of the wave
                for e in _basis(away) @ R:
                    w = dipole_wave(k, lo(pts[i]), e, self.reference) if near else plane_wave(k, d[i] @ R, e)
                    b = self.model.tested(w, reaction)
                    # phase zero at the traced point
                    ph = k * (np.linalg.norm(pts[i] - self.centre) if near else (d[i] @ R) @ self.reference)
                    out.append(b * np.exp(1j * ph))
            return np.array(out).T.reshape(self.model.n_unknowns, len(uni), 2), inv.reshape(-1)

        B, ib = columns(ki, src, False)
        U, iu = columns(-ks, obs, True)
        X = self._factor.solve(B.reshape(len(B), -1))
        S = (U.reshape(len(U), -1).T @ X).reshape(U.shape[1], 2, B.shape[1], 2)
        return -1j * k * ETA0 / np.sqrt(4 * np.pi) * S[iu, :, ib]

    def rcs(self, incident, scattered=None) -> np.ndarray:
        """Far-field :meth:`smatrix`; back towards the source by default."""
        ki = np.atleast_2d(np.asarray(incident, float))
        ki = ki / np.linalg.norm(ki, axis=1, keepdims=True)
        ks = -ki if scattered is None else np.atleast_2d(np.asarray(scattered, float))
        return self.smatrix(ki, ks / np.linalg.norm(ks, axis=1, keepdims=True))

    def scattering_centres(self, fc: float, near_field="auto") -> list:
        """For :func:`propagon.radar.radar_echoes`."""
        if abs(fc - self.fc) > 1e-6 * fc:
            raise ValueError(f"{self.name} was solved at {self.fc / 1e9:g} GHz, not {fc / 1e9:g} GHz")

        def smat(ki, ks, src, obs, near, shortest):
            return self.smatrix(ki, ks, src, obs) if near else self.smatrix(ki, ks)
        return [dict(position=self.centre, velocity=self.velocity, smat=smat, size=self.size, remove=False,
                     near_below=50 * self.far_distance)]      # the exact waves cost nothing extra


def join_echoes(paths, echoes, target: int = 0):
    """:class:`~propagon.raytrace.Paths` with the echoes of a target
    (:func:`propagon.radar.radar_echoes` with the same transmitter and
    receivers) added as paths of kind 7, so that every tool that takes traced
    paths also sees the object."""
    from ..raytrace import Paths
    N, P = paths.valid.shape
    E = echoes.valid.shape[1]
    one = not isinstance(echoes.paths_in, list)
    pin = [echoes.paths_in] if one else echoes.paths_in
    pout = [echoes.paths_out] if one else echoes.paths_out
    point = np.zeros((N, E), int) if echoes.info.get("point") is None else np.asarray(echoes.info["point"])
    D0 = paths.points.shape[2]
    D = max(D0, max(a.points.shape[2] + b.points.shape[2] for a, b in zip(pin, pout)) + 1)
    zero = np.zeros((N, E))
    dod, doa = np.zeros((N, E, 3)), np.zeros((N, E, 3))
    pts = np.full((N, E, D, 3), np.nan)
    faces, inter = np.full((N, E, D), -1), np.zeros((N, E, D), int)
    order, trans = np.zeros((N, E), int), np.zeros((N, E), int)
    centres = np.asarray(echoes.info["scattering_points"], float)
    for i in range(N):
        for e in np.nonzero(echoes.valid[i])[0]:
            j = max(int(point[i, e]), 0)
            a, b, p, q = pin[j], pout[j], echoes.tx_path[i, e], echoes.rx_path[i, e]
            dod[i, e], doa[i, e] = a.dod[0, p], b.doa[i, q]
            na, nb = int(a.order[0, p]), int(b.order[i, q])
            pts[i, e, :na], pts[i, e, na], pts[i, e, na + 1:na + 1 + nb] = a.points[0, p, :na], centres[j], b.points[i, q, :nb]
            faces[i, e, :na], faces[i, e, na + 1:na + 1 + nb] = a.faces[0, p, :na], b.faces[i, q, :nb]
            if a.interactions is not None:
                inter[i, e, :na], inter[i, e, na + 1:na + 1 + nb] = a.interactions[0, p, :na], b.interactions[i, q, :nb]
                trans[i, e] = a.transmissions[0, p] + b.transmissions[i, q]
            inter[i, e, na] = INTER_OBJECT
            order[i, e] = na + nb + 1

    def widen(x, fill):
        if x is None or x.shape[2] == D:
            return x
        out = np.full(x.shape[:2] + (D,) + x.shape[3:], fill, dtype=x.dtype)
        out[:, :, :x.shape[2]] = x
        return out

    def cat(x, y):
        return None if x is None else np.take_along_axis(
            np.concatenate([x, y], 1), srt.reshape(srt.shape + (1,) * (x.ndim - 2)), 1)
    valid = np.concatenate([paths.valid, echoes.valid], 1)
    delay = np.where(valid, np.concatenate([paths.delay, echoes.delay], 1), np.inf)
    srt = np.argsort(delay, 1, kind="stable")
    keep = max(int(valid.sum(1).max()), 0)
    dop = paths.doppler if paths.doppler is not None else np.zeros((N, P))
    new = Paths(tx=paths.tx, rx=paths.rx, fc=paths.fc, a=cat(paths.a, echoes.a), delay=cat(paths.delay, echoes.delay),
                dod=cat(paths.dod, dod), doa=cat(paths.doa, doa),
                kind=cat(paths.kind, np.where(echoes.valid, KIND_OBJECT, -1)), order=cat(paths.order, order),
                points=cat(widen(paths.points, np.nan), pts), faces=cat(widen(paths.faces, -1), faces),
                valid=cat(paths.valid, echoes.valid), info=dict(paths.info),
                interactions=cat(widen(paths.interactions, 0), inter), transmissions=cat(paths.transmissions, trans),
                doppler=cat(dop, np.where(echoes.valid, echoes.doppler, zero)),
                tx_velocity=paths.tx_velocity, rx_velocity=paths.rx_velocity)
    for k in ("a", "delay", "dod", "doa", "kind", "order", "points", "faces", "valid", "interactions", "transmissions",
              "doppler"):
        x = getattr(new, k)
        if x is not None:
            setattr(new, k, x[:, :keep])
    new.info["objects"] = list(new.info.get("objects", [])) + [echoes.info.get("target", "object")]
    return new


def trace_with_objects(rt, tx, rx, objects, fc: float, tx_velocity=None, rx_velocity=None, near_field="auto",
                       min_gain_db: float | None = None):
    """Paths from ``tx (3,)`` to the receivers ``rx (N, 3)`` through the
    scene of the ray tracer ``rt`` and past ``objects``.

    Each object is a :class:`FullWaveObject`, or anything
    :func:`propagon.radar.radar_echoes` accepts. The direct path stays in the
    result even when an object stands in it: the scattered paths carry the
    shadow, and the two add up coherently (``paths.gain_db(coherent=True)`` or
    ``to_channel``). Waves between two objects are left out."""
    from ..radar import radar_echoes
    rx = np.atleast_2d(np.asarray(rx, float))
    paths = rt.trace(np.asarray(tx, float), rx, fc, tx_velocity=tx_velocity, rx_velocity=rx_velocity)
    for o in (objects if isinstance(objects, (list, tuple)) else [objects]):
        e = radar_echoes(rt, tx, rx, o, fc, tx_velocity=tx_velocity, rx_velocity=rx_velocity, near_field=near_field,
                         min_gain_db=min_gain_db)
        paths = join_echoes(paths, e)
    return paths
