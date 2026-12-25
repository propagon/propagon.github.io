"""Radar targets: radar cross section of any triangle mesh and radar echoes
through a ray-traced scene.

>>> import propagon as pg
>>> car = pg.objects.car(name="car", position=(20, 3.5, 0), velocity=(12, 0, 0))
>>> S = pg.radar.rcs(car, 77e9, incident=[[-1, 0, 0]])                       # monostatic, from +x
>>> pg.radar.rcs_dbsm(S)                                                     # co-polar RCS in dBsm
>>> scene.add_object(car)
>>> echoes = pg.radar.radar_echoes(rt, tx=[0, 0, 1.0], rx=[[0, 0, 1.0]], target="car", fc=77e9)
>>> echoes.range_m, echoes.doppler, echoes.gain_db()

Radar cross section
-------------------
:func:`rcs` uses physical optics (PO): every lit facet of the mesh carries the
current ``J = 2 n x H_i`` of a perfect conductor, and the far field is the
exact integral of that current over each flat triangle (closed form, Gordon
1975). The result is the 2 by 2 complex scattering matrix ``S`` with
``sigma = |S|^2`` in square metres, in the same polarisation bases as
:class:`~propagon.raytrace.Paths` (theta and phi of the arrival direction at the
target for the incident wave, of the departure direction for the scattered
wave), so it chains directly with traced paths. PO is accurate for targets
large compared with the wavelength, near the specular directions. Edge
diffraction, which rules elsewhere, is added with ``edges=True``
(:mod:`propagon.fullwave.edges`). Creeping waves and multiple bounces on the
target (a corner reflector's double and triple bounces) are left out; a target
up to some ten wavelengths is solved exactly by :class:`propagon.fullwave.Model`.
For a non-metal target, ``material`` scales every facet by the mean of the
TE and TM Fresnel reflection magnitudes at its local incidence angle (an
approximation). ``shadowing=True`` also hides facets that the target itself
blocks from the transmitter or receiver (for concave shapes).

Radar echoes
------------
:func:`radar_echoes` treats the target as a point scatterer at its centre
with the mesh's PO scattering matrix: it traces the scene (without the
target) from the transmitter to the target and from the target to every
receiver, and combines every pair of paths with ``S`` for that pair's
incident and scattered directions. The result has the delay, Doppler shift
(transmitter, receiver, target and any other moving object) and the full
polarimetric amplitude of each echo; its power follows the bistatic radar
equation ``Pr/Pt = g1 g2 4 pi sigma / lambda^2`` with the traced path gains
``g1``, ``g2``. Valid when the target is in the far field of both ends
(distance > 2 D^2 / lambda for size D); closer, use the scene's own ray
tracing with the target as a mesh.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import SPEED_OF_LIGHT, angles_of, phi_hat, theta_hat

__all__ = ["rcs", "rcs_dbsm", "monostatic_pattern", "plate_rcs", "sphere_rcs", "PointTarget", "RadarEchoes",
           "radar_echoes"]


def _unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def _basis(d):
    th, ph = angles_of(d)
    return np.stack([theta_hat(th, ph), phi_hat(ph)], axis=-2)        # (..., 2, 3)


def _tri_integral(alpha, beta):
    """F = integral over the unit right triangle of exp(j (alpha u + beta v)) du dv."""
    eps = 1e-4
    a = np.where(np.abs(alpha) < eps, eps, alpha)
    b = np.where(np.abs(beta) < 1.37 * eps, 1.37 * eps, beta)
    b = np.where(np.abs(a - b) < eps, a + 1.91 * eps, b)
    ea, eb = np.exp(1j * a), np.exp(1j * b)
    return -((ea - eb) / (a - b) - (ea - 1) / a) / b


def _fresnel_mag(material, fc, cos_i):
    eps = material.permittivity(fc, warn=False)
    c = np.clip(cos_i, 0.0, 1.0)
    s2 = 1 - c ** 2
    r = np.sqrt(eps - s2 + 0j)
    te = (c - r) / (c + r)
    tm = (eps * c - r) / (eps * c + r)
    return 0.5 * (np.abs(te) + np.abs(tm))


def _outwards(T):
    """``(triangles, two_sided)``: a closed mesh turned outwards, which reflects from its outside only, or an open one."""
    from .fullwave.edges import closed_outwards
    closed = closed_outwards(T)
    return (T, True) if closed is None else (closed, False)


def _body(obj):
    """The same for a scene object. Extruded shapes have no floor in the scene; here they get one."""
    t = obj.local_triangles()
    if obj.footprint is not None:
        roof = t[np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2] > 1e-12]
        floor = roof[:, ::-1].copy()
        floor[..., 2] = obj.base
        t = np.concatenate([t, floor])
    return _outwards((t * obj.scale) @ obj.rotation.T + obj.position)


def rcs(triangles, fc: float, incident=None, scattered=None, material=None, shadowing: bool = False,
        two_sided: bool | None = None, reference=None, source=None, observer=None, chunk: int = 64,
        edges: bool = False, min_bend: float = 28.0) -> np.ndarray:
    """Physical-optics scattering matrix of a mesh.

    ``triangles (F, 3, 3)`` in metres, a tuple ``(vertices, faces)`` or a
    :class:`~propagon.objects.SceneObject`. ``incident (K, 3)``: propagation directions of
    the incident wave (from the transmitter towards the target).
    ``scattered (K, 3)``: directions from the target towards the receiver
    (default ``-incident``: monostatic). ``two_sided``: facets reflect from
    both sides (open or unoriented meshes); ``False`` keeps only the side
    their normals point to. By default closed meshes are turned outwards by
    themselves and reflect from their outside only, open ones from both sides.
    ``reference``: phase reference point (default the mesh centre).

    Near field: give ``source (K, 3)`` and ``observer (K, 3)`` points instead
    of directions. Each facet then sees a spherical wave from ``source`` and
    radiates towards ``observer`` with its own distances, and ``S`` is
    normalised to the distances from ``reference``, so that it still chains
    with paths traced to ``reference``. Facets should be small compared with
    the Fresnel zone ``sqrt(lambda R)`` (see :func:`propagon.mesh.subdivide`).

    ``edges=True`` adds the diffraction at every edge of the mesh (physical
    theory of diffraction, :mod:`propagon.fullwave.edges`; metal only). Closed
    meshes are then turned outwards by themselves, and every lit facet
    radiates in all directions, also behind the body, where its field forms the
    shadow. ``min_bend``: the mesh has an edge where it bends by at least this
    angle (degrees); smaller bends are parts of a round surface.

    Returns ``S (K, 2, 2)`` complex: rows the scattered polarisation (theta,
    phi of the scattered direction), columns the incident one (theta, phi of
    the direction back towards the transmitter); ``|S|^2`` is the RCS in m^2.
    """
    if hasattr(triangles, "world_triangles"):
        T, sheet = _body(triangles)
        two_sided = sheet if two_sided is None else two_sided
    elif isinstance(triangles, tuple):
        v, f = triangles
        T = np.asarray(v, float)[np.asarray(f, int)]
    else:
        T = np.asarray(triangles, float)
    ref = T.reshape(-1, 3).mean(0) if reference is None else np.asarray(reference, float)
    near = source is not None
    if edges:
        if material is not None:
            raise ValueError("edge diffraction is for metal targets: leave material out")
        from .fullwave.edges import edge_fields, wedges
    if edges or two_sided is None:
        T, two_sided = _outwards(T)
    if near:
        src = np.atleast_2d(np.asarray(source, float))
        obs = src if observer is None else np.atleast_2d(np.asarray(observer, float))
        src, obs = np.broadcast_arrays(src, obs)
        ki, ks = _unit(ref - src), _unit(obs - ref)
        R1 = np.linalg.norm(ref - src, axis=1)
        R2 = np.linalg.norm(obs - ref, axis=1)
    else:
        ki = _unit(np.atleast_2d(incident))
        ks = -ki if scattered is None else _unit(np.atleast_2d(scattered))
        ki, ks = np.broadcast_arrays(ki, ks)
    K = len(ki)
    r0 = T[:, 0] - ref
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    cr = np.cross(e1, e2)
    area2 = np.linalg.norm(cr, axis=1)
    keep = area2 > 1e-12
    r0, e1, e2, cr, area2 = r0[keep], e1[keep], e2[keep], cr[keep], area2[keep]
    n = cr / area2[:, None]
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    Bi = _basis(-ki)                                     # (K, 2, 3) incident polarisations
    Bs = _basis(ks)                                      # (K, 2, 3) scattered polarisations
    occl = None
    if shadowing:
        from .scene import Scene
        occl = Scene()
        occl.ground_plane = False
        occl.add_mesh(T[keep].reshape(-1, 3), np.arange(3 * keep.sum()).reshape(-1, 3), material="itu-metal")
        cen = (T[keep].mean(1))
        size = float(np.ptp(T.reshape(-1, 3), axis=0).max()) * 4 + 1.0
    S = np.zeros((K, 2, 2), complex)
    cen_f = (T[keep].mean(1)) - ref                       # facet centres relative to the reference
    for s in range(0, K, chunk):
        sl = slice(s, min(K, s + chunk))
        if near:
            di = cen_f[None] + ref - src[sl, None]           # (k, F, 3) source -> facet
            do = obs[sl, None] - cen_f[None] - ref            # facet -> observer
            Li, Lo = np.linalg.norm(di, axis=2), np.linalg.norm(do, axis=2)
            kin, ksc = di / Li[..., None], do / Lo[..., None]
        else:
            kin = np.broadcast_to(ki[sl, None], (len(ki[sl]), len(n), 3))
            ksc = np.broadcast_to(ks[sl, None], kin.shape)
        cos_i = -np.einsum("kfi,fi->kf", kin, n)         # (k, F): > 0 when the normal faces the source
        sgn = np.sign(cos_i) if two_sided else np.ones_like(cos_i)
        sgn[sgn == 0] = 1.0
        cos_s = np.einsum("kfi,fi->kf", ksc, n) * sgn
        lit = (cos_i * sgn > 1e-9) & ((cos_s > 1e-9) | edges)
        if occl is not None and lit.any():
            kk, ff = np.nonzero(lit)
            ne = n[ff] * sgn[kk, ff][:, None]
            o = cen[ff] + 1e-3 * ne
            t1, _ = occl.cast(o, -kin[kk, ff] * (np.minimum(size, Li[kk, ff])[:, None] if near else size), t_max=1.0)
            t2, _ = occl.cast(o, ksc[kk, ff] * (np.minimum(size, Lo[kk, ff])[:, None] if near else size), t_max=1.0)
            lit[kk, ff] = ~np.isfinite(t1) & (~np.isfinite(t2) | (cos_s[kk, ff] <= 1e-9))
        q = k * (ksc - kin)                              # (k, F, 3) local phase gradient
        alpha = np.einsum("kfi,fi->kf", q, e1)
        beta = np.einsum("kfi,fi->kf", q, e2)
        if near:      # spherical waves: phase and spreading of each facet centre, linear phase across it
            ph = -k * ((Li - R1[sl, None]) + (Lo - R2[sl, None])) + np.einsum("kfi,fi->kf", q, r0 - cen_f)
            amp = (R1[sl, None] * R2[sl, None]) / (Li * Lo)
        else:
            ph = np.einsum("kfi,fi->kf", q, r0)
            amp = 1.0
        I = amp * area2[None] * np.exp(1j * ph) * _tri_integral(alpha, beta)   # (k, F): integral over each facet
        w = np.where(lit, I, 0.0)
        if material is not None:
            w = w * _fresnel_mag(material, fc, np.abs(cos_i))
        ne = n[None] * sgn[..., None]                    # (k, F, 3) lit-side normal
        for c in range(2):
            h = np.cross(kin, Bi[sl, c][:, None, :])     # (k, F, 3): H direction of the incident wave
            V = 2 * np.cross(ne, h)                      # (k, F, 3) surface current direction
            Vs = np.einsum("kf,kfi->ki", w, V)
            S[sl, :, c] = np.einsum("kri,ki->kr", Bs[sl], Vs)
    S = -1j * k / np.sqrt(4 * np.pi) * S
    if edges:
        def blocked(o, d, length):
            t, _ = occl.cast(o, d * np.minimum(size, length)[:, None], t_max=1.0)
            return np.isfinite(t)
        S = S + edge_fields(wedges(T, min_bend), fc, ki, ks, ref, src if near else None, obs if near else None,
                            blocked if shadowing else None, chunk=chunk)
    return S


def rcs_dbsm(S, pol: str = "VV") -> np.ndarray:
    """RCS in dBsm from a scattering matrix ``(..., 2, 2)``: ``pol`` is
    ``"VV"`` (theta to theta), ``"HH"``, ``"HV"`` (H received from V sent),
    ``"VH"`` or ``"total"`` (sum over all four, i.e. averaged over incident
    polarisation times two)."""
    S = np.asarray(S)
    if pol.lower() == "total":
        p = np.sum(np.abs(S) ** 2, axis=(-1, -2))
    else:
        idx = {"V": 0, "H": 1}
        p = np.abs(S[..., idx[pol[0].upper()], idx[pol[1].upper()]]) ** 2
    with np.errstate(divide="ignore"):
        return 10 * np.log10(p)


def monostatic_pattern(triangles, fc: float, azimuth_deg, elevation_deg=0.0, **kw):
    """Monostatic RCS seen from the directions ``(azimuth, elevation)`` (degrees,
    radar positions around the target): returns ``S (K, 2, 2)``."""
    az = np.radians(np.atleast_1d(np.asarray(azimuth_deg, float)))
    el = np.radians(np.broadcast_to(np.asarray(elevation_deg, float), az.shape))
    towards_radar = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    return rcs(triangles, fc, incident=-towards_radar, **kw)


def plate_rcs(width: float, height: float, fc: float, angle_deg=0.0) -> np.ndarray:
    """Textbook PO RCS (m^2) of a flat perfectly conducting rectangular plate,
    monostatic, turned by ``angle_deg`` about its ``height`` axis, with the
    electric field along that axis: ``4 pi A^2 / lambda^2 cos^2 t sinc^2(k w sin t)``."""
    lam = SPEED_OF_LIGHT / fc
    t = np.radians(np.asarray(angle_deg, float))
    x = 2 * np.pi / lam * width * np.sin(t)
    return 4 * np.pi * (width * height) ** 2 / lam ** 2 * np.cos(t) ** 2 * np.sinc(x / np.pi) ** 2


def sphere_rcs(radius: float) -> float:
    """Optical-region RCS of a perfectly conducting sphere, ``pi a^2`` (m^2)."""
    return float(np.pi * radius ** 2)


# ---------------------------------------------------------------------------
# Echoes through a scene
# ---------------------------------------------------------------------------
@dataclass
class RadarEchoes:
    """Radar echoes of one target for ``N`` receivers, padded to ``E`` echoes.

    ``a (N, E, 2, 2)`` complex amplitude from the transmitter's departure
    polarisation (theta, phi; columns) to the receiver's arrival one (rows),
    without the phase ``exp(-j 2 pi f tau)`` (as :class:`Paths.a`);
    ``delay (N, E)`` s; ``doppler (N, E)`` Hz; ``incident``, ``scattered``
    ``(N, E, 3)`` directions at the target; ``tx_path``, ``rx_path`` ``(N, E)``
    indices of the two traced paths; ``valid (N, E)``. ``paths_in`` and
    ``paths_out`` are the traced :class:`~propagon.raytrace.Paths`."""

    a: np.ndarray
    delay: np.ndarray
    doppler: np.ndarray
    incident: np.ndarray
    scattered: np.ndarray
    tx_path: np.ndarray
    rx_path: np.ndarray
    valid: np.ndarray
    fc: float
    target_position: np.ndarray
    paths_in: object = None
    paths_out: object = None
    info: dict = field(default_factory=dict)

    @property
    def range_m(self) -> np.ndarray:
        """Bistatic range ``c tau`` (m); half of it is the monostatic range."""
        return np.where(self.valid, self.delay * SPEED_OF_LIGHT, np.nan)

    @property
    def bistatic_angle_deg(self) -> np.ndarray:
        c = np.clip(np.einsum("nei,nei->ne", -self.incident, self.scattered), -1, 1)
        return np.where(self.valid, np.degrees(np.arccos(c)), np.nan)

    def gain(self, tx_pol: str = "V", rx_pol: str | None = None) -> np.ndarray:
        """Power gain ``Pr/Pt`` of every echo ``(N, E)`` for isotropic antennas
        (``rx_pol=None`` collects both polarisations)."""
        j = 0 if tx_pol.upper() == "V" else 1
        if rx_pol is None:
            g = np.abs(self.a[..., 0, j]) ** 2 + np.abs(self.a[..., 1, j]) ** 2
        else:
            g = np.abs(self.a[..., 0 if rx_pol.upper() == "V" else 1, j]) ** 2
        return np.where(self.valid, g, 0.0)

    def gain_db(self, tx_pol: str = "V", rx_pol: str | None = None) -> np.ndarray:
        """Total echo power gain per receiver in dB (powers added)."""
        with np.errstate(divide="ignore"):
            return 10 * np.log10(self.gain(tx_pol, rx_pol).sum(1))

    def channel(self, freqs, times=None, tx_pol: str = "V", rx_pol: str = "V") -> np.ndarray:
        """Frequency response of the echoes ``(N, T, F)`` at ``freqs`` (Hz,
        absolute) and ``times`` (s, default 0), Doppler included."""
        f = np.atleast_1d(np.asarray(freqs, float))
        t = np.atleast_1d(np.asarray(0.0 if times is None else times, float))
        a = np.where(self.valid, self.a[..., 0 if rx_pol.upper() == "V" else 1, 0 if tx_pol.upper() == "V" else 1], 0)
        ph = np.exp(-2j * np.pi * f[None, None, :] * self.delay[:, :, None])            # (N, E, F)
        dop = np.exp(2j * np.pi * self.doppler[:, :, None] * t[None, None, :])         # (N, E, T)
        return np.einsum("ne,nef,net->ntf", a, ph, dop)


class PointTarget:
    """A target made of scattering points with a given RCS (no mesh), e.g. for
    calibrated or measured targets.

    ``points (P, 3)`` positions in the target frame (default one point at
    the origin); ``rcs``: RCS in m^2 (a number, one per point, or a function
    ``rcs(d_in, d_out) -> m^2`` of unit vectors ``(K, 3)`` in the target
    frame pointing from the point towards where the wave came from and where
    it goes); ``xpr_db``: cross-polarisation ratio of the scattered field
    (``None``: no cross-polarisation); ``position``, ``orientation``
    (bearing, downtilt, slant in degrees) and ``velocity`` place and move it."""

    def __init__(self, position=(0.0, 0.0, 0.0), rcs=1.0, points=None, xpr_db=None,
                 orientation=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0), name="target", seed=0):
        self.position = np.asarray(position, float)
        self.points = np.zeros((1, 3)) if points is None else np.atleast_2d(np.asarray(points, float))
        self.rcs = rcs
        self.xpr_db = xpr_db
        self.orientation = tuple(orientation)
        self.velocity = np.asarray(velocity, float)
        self.name = name
        self.seed = seed

    @property
    def rotation(self):
        from .geometry import rotation_matrix
        return rotation_matrix(*self.orientation)

    def sigma(self, j, d_in, d_out):
        r = self.rcs
        if callable(r):
            return np.asarray(r(d_in, d_out), float)
        r = np.broadcast_to(np.asarray(r, float), (len(self.points),))
        return np.full(len(d_in), float(r[j]))


def _cpm(xpr_db, n, rng):
    """Polarisation matrices (n, 2, 2) with the given XPR and random phases."""
    W = np.zeros((n, 2, 2), complex)
    W[:, 0, 0] = W[:, 1, 1] = 1.0
    if xpr_db is None:
        return W
    b = 10 ** (-float(xpr_db) / 20)
    ph = np.exp(1j * rng.uniform(-np.pi, np.pi, (n, 4)))
    W[:, 0, 0], W[:, 0, 1], W[:, 1, 0], W[:, 1, 1] = ph[:, 0], b * ph[:, 1], b * ph[:, 2], ph[:, 3]
    return W


def _box_hit(a, b, centre, R, half, eps=1e-3):
    """Segments ``a -> b`` (n, 3) that pass through the inside of an oriented box."""
    A = (a - centre) @ R
    B = (b - centre) @ R
    d = B - A
    L = np.linalg.norm(d, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - A) / d
        t2 = (half - A) / d
    lo = np.nanmax(np.where(np.abs(d) < 1e-15, np.where(np.abs(A) <= half, -np.inf, np.inf), np.minimum(t1, t2)), axis=1)
    hi = np.nanmin(np.where(np.abs(d) < 1e-15, np.where(np.abs(A) <= half, np.inf, -np.inf), np.maximum(t1, t2)), axis=1)
    lo = np.maximum(lo, eps / np.maximum(L, 1e-12))
    hi = np.minimum(hi, 1 - eps / np.maximum(L, 1e-12))
    return hi - lo > eps / np.maximum(L, 1e-12)


def _blocked_by_box(paths, start, end, box, skip=None):
    """(N, P) True where a path's chain start -> points -> end crosses the box
    (``skip``: "first" or "last" segment not checked)."""
    centre, R, half = box
    N, P = paths.valid.shape
    out = np.zeros((N, P), bool)
    for i in range(N):
        for p in np.nonzero(paths.valid[i])[0]:
            pts = paths.points[i, p]
            pts = pts[np.all(np.isfinite(pts), axis=1)][: int(paths.order[i, p])]
            e = end[i] if end.ndim == 2 else end
            ch = np.vstack([start, pts, e])
            hit = _box_hit(ch[:-1], ch[1:], centre, R, half)
            if skip == "first":
                hit = hit[1:]
            elif skip == "last":
                hit = hit[:-1]
            out[i, p] = bool(hit.any())
    return out


def _scatterers(scene, target, fc, material, shadowing, near_field, max_facets):
    """Scattering centres of a target: list of dict(position, velocity, smat, remove)."""
    from .objects import SceneObject
    from . import isac
    if isinstance(target, str):
        if target not in scene.objects:
            raise KeyError(f"no object named {target!r} in the scene")
        target = scene.objects[target]
    if hasattr(target, "scattering_centres"):                 # propagon.fullwave.FullWaveObject
        cen = target.scattering_centres(fc, near_field)
        return target.name, cen, dict(model="full wave", unknowns=target.model.n_unknowns)
    if isinstance(target, SceneObject):
        c = target.world_triangles().reshape(-1, 3).mean(0)
        tris, sheet = _body(target)
        if material == "auto":
            from .materials import get_material
            m = get_material(target.material)
            material = None if "metal" in m.name or m.conductivity(fc) > 1e5 else m

        def smat(ki, ks, src, obs, near, shortest):
            if near:
                lam = SPEED_OF_LIGHT / fc
                from .mesh import subdivide
                edge = np.sqrt(lam * shortest) / 3
                v, f = tris.reshape(-1, 3), np.arange(3 * len(tris)).reshape(-1, 3)
                longest = np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max()
                levels = int(np.ceil(np.log2(max(longest / edge, 1.0))))
                if len(f) * 4 ** levels > max_facets:
                    levels = max(int(np.floor(np.log(max_facets / len(f)) / np.log(4))), 0)
                for _ in range(levels):
                    v, f = subdivide(v, f)
                return rcs(v[f], fc, material=material, shadowing=shadowing, two_sided=sheet, reference=c, source=src, observer=obs)
            return rcs(tris, fc, ki, ks, material=material, shadowing=shadowing, two_sided=sheet, reference=c)
        D = float(np.ptp(tris.reshape(-1, 3), axis=0).max())
        return target.name, [dict(position=c, velocity=target.point_velocity(c)[0], smat=smat,
                                  size=D, remove=target.name in scene.objects and scene.objects[target.name] is target,
                                  obj=target)], dict(triangles=len(tris), material=None if material is None else material.name)
    if isinstance(target, isac.SensingTarget):
        pos, sets = target.scattering_points()
        R = target.rotation
        vel = target.point_velocities(len(pos))
        _, _, xcls, _ = isac.TARGET_KINDS[target.kind]
        xpr = isac.tables()["xpr"][xcls]["mu"]
        out = []
        for j, (pj, sj) in enumerate(zip(pos, sets)):
            def smat(ki, ks, src, obs, near, shortest, sj=sj, j=j):
                d_in = (-ki) @ R
                d_out = ks @ R
                sig = 10 ** (isac.rcs_db(target.kind, d_in, d_out, sj) / 10)
                W = _cpm(xpr if near_field != "deterministic" else None, len(ki), np.random.default_rng(j))
                return np.sqrt(sig)[:, None, None] * W
            out.append(dict(position=pj, velocity=vel[j], smat=smat, size=0.0, remove=False,
                            box=(target.position + R @ np.array([0.0, 0.0, target.size[2] / 2]), R,
                                 0.5 * np.asarray(target.size, float))))
        return f"{target.kind}", out, dict(model="TR 38.901 Clause 7.9.2", kind=target.kind, points=len(pos))
    if isinstance(target, PointTarget):
        R = target.rotation
        out = []
        rng = np.random.default_rng(target.seed)
        for j, pl in enumerate(target.points):
            def smat(ki, ks, src, obs, near, shortest, j=j):
                sig = target.sigma(j, (-ki) @ R, ks @ R)
                return np.sqrt(np.maximum(sig, 0))[:, None, None] * _cpm(target.xpr_db, len(ki), rng)
            out.append(dict(position=target.position + R @ pl, velocity=target.velocity, smat=smat, size=0.0, remove=False))
        return target.name, out, dict(points=len(target.points))
    raise TypeError("target is a SceneObject (or its name), a propagon.isac.SensingTarget, a PointTarget or a "
                    "propagon.fullwave.FullWaveObject")


def radar_echoes(rt, tx, rx, target, fc: float, tx_velocity=None, rx_velocity=None,
                 material="auto", shadowing: bool = False, near_field="auto", max_depth: int | None = None,
                 self_blocking=True, min_gain_db: float | None = None, max_facets: int = 200_000) -> RadarEchoes:
    """Echoes of ``target`` from the transmitter ``tx (3,)`` to receivers
    ``rx (N, 3)``, through the ray-traced scene (see the module notes).

    ``target``:

    * a :class:`~propagon.objects.SceneObject` (or its name in ``rt.scene``):
      physical-optics RCS of its mesh. It is taken out of the scene while
      tracing (it does not block its own echoes) and put back after.
      ``material="auto"`` uses the object's own material (a metal: perfect
      conductor);
    * a :class:`propagon.isac.SensingTarget`: the TR 38.901 Clause 7.9.2 RCS
      model with its scattering points (one or five) and the XPR of its class
      (random phases; ``near_field="deterministic"`` drops the
      cross-polarisation). With ``self_blocking=True`` the target's box
      blocks the parts of its echoes that would pass through it after or
      before the scattering point's own segment (as Sionna RT's absorbing
      target body); ``"all"`` also blocks that segment, so a point on the
      far side of the body is hidden; ``False`` blocks nothing;
    * a :class:`PointTarget`: scattering points with any RCS;
    * a :class:`propagon.fullwave.FullWaveObject`: a body solved by the method
      of moments (all bounces, edges and creeping waves on the target).

    ``max_depth``: if given, the largest total number of interactions of an
    echo, the scattering on the target included (as Sionna RT's RCS solver);
    the two traced legs have up to ``rt.max_depth`` each. ``min_gain_db``
    drops echoes weaker than that (power gain).

    ``near_field`` (mesh targets): ``True`` evaluates the target with
    spherical waves from the image source of every incoming path and towards
    the image receiver of every outgoing one (exact for paths of plane
    reflections), after splitting the mesh into facets smaller than a third
    of the Fresnel zone (at most ``max_facets``); ``False`` uses the
    far-field scattering matrix; ``"auto"`` picks the near field when a path
    is shorter than the far-field distance ``2 D^2 / lambda``. Returns
    :class:`RadarEchoes`."""
    scene = rt.scene
    name, centres, info = _scatterers(scene, target, fc, material, shadowing, near_field, max_facets)
    rx = np.atleast_2d(np.asarray(rx, float))
    N = len(rx)
    lam = SPEED_OF_LIGHT / fc
    rows = [[] for _ in range(N)]
    near_used = False
    removed = [c["obj"] for c in centres if c.get("remove")]
    order = list(scene.objects)
    for o in removed:
        scene.remove(o.name)
    traced = []
    try:
        for ci, cen in enumerate(centres):
            c = cen["position"]
            pa = rt.trace(np.asarray(tx, float), c[None], fc, tx_velocity=tx_velocity, rx_velocity=cen["velocity"])
            pb = rt.trace(c, rx, fc, tx_velocity=cen["velocity"], rx_velocity=rx_velocity)
            if cen.get("box") is not None and self_blocking:
                # legs that cross the target's own body are blocked (as by an absorbing box)
                skip = (None, None) if self_blocking == "all" else ("last", "first")
                pa.valid &= ~_blocked_by_box(pa, np.asarray(tx, float), c[None], cen["box"], skip[0])
                pb.valid &= ~_blocked_by_box(pb, c, rx, cen["box"], skip[1])
            traced.append((pa, pb))
    finally:
        for o in removed:
            scene.add_object(o)
        if removed:
            scene.objects = {n: scene.objects[n] for n in order}
            scene._touch(static=False)
    for ci, (cen, (pa, pb)) in enumerate(zip(centres, traced)):
        c = cen["position"]
        A_in = np.nonzero(pa.valid[0])[0]
        L_in = pa.delay[0] * SPEED_OF_LIGHT
        L_out = pb.delay * SPEED_OF_LIGHT
        far = cen.get("near_below", 2 * cen["size"] ** 2 / lam)
        for i in range(N):
            B = np.nonzero(pb.valid[i])[0]
            if not len(A_in) or not len(B):
                continue
            P, Q = np.meshgrid(A_in, B, indexing="ij")
            P, Q = P.ravel(), Q.ravel()
            if max_depth is not None:
                ok = pa.order[0, P] + pb.order[i, Q] + 1 <= max_depth
                P, Q = P[ok], Q[ok]
                if not len(P):
                    continue
            ki = -pa.doa[0, P]                        # propagation direction arriving at the target
            ks = pb.dod[i, Q]
            shortest = float(min(L_in[P].min(), L_out[i, Q].min()))
            near = cen["size"] > 0 and (bool(near_field) if near_field not in ("auto", "deterministic")
                                         else shortest < far)
            near_used |= near
            S = cen["smat"](ki, ks, c + pa.doa[0, P] * L_in[P][:, None], c + ks * L_out[i, Q][:, None], near, shortest)
            a = np.einsum("erk,ekl,els->ers", pb.a[i, Q], S, pa.a[0, P]) * (np.sqrt(4 * np.pi) / lam)
            tau = pa.delay[0, P] + pb.delay[i, Q]
            dop = np.zeros(len(P))
            if pa.doppler is not None:
                dop = dop + pa.doppler[0, P]
            if pb.doppler is not None:
                dop = dop + pb.doppler[i, Q]
            if min_gain_db is not None:
                g = np.sum(np.abs(a) ** 2, axis=(1, 2)) / 2
                keep = 10 * np.log10(np.maximum(g, 1e-300)) >= min_gain_db
                a, tau, dop, ki, ks, P, Q = a[keep], tau[keep], dop[keep], ki[keep], ks[keep], P[keep], Q[keep]
            rows[i].append((a, tau, dop, ki, ks, P, Q, np.full(len(P), ci)))
    E = max([sum(len(r[1]) for r in row) for row in rows] + [1])
    out = dict(a=np.zeros((N, E, 2, 2), complex), delay=np.zeros((N, E)), doppler=np.zeros((N, E)),
               incident=np.full((N, E, 3), np.nan), scattered=np.full((N, E, 3), np.nan),
               tx_path=np.full((N, E), -1), rx_path=np.full((N, E), -1), point=np.full((N, E), -1),
               valid=np.zeros((N, E), bool))
    for i, row in enumerate(rows):
        if not row:
            continue
        cat = [np.concatenate([r[k] for r in row]) for k in range(8)]
        o = np.argsort(cat[1])
        n = len(o)
        for key, k in (("a", 0), ("delay", 1), ("doppler", 2), ("incident", 3), ("scattered", 4),
                       ("tx_path", 5), ("rx_path", 6), ("point", 7)):
            out[key][i, :n] = cat[k][o]
        out["valid"][i, :n] = True
    point = out.pop("point")
    info.update(target=name, near_field=near_used,
                far_field_distance_m=float(max(2 * c["size"] ** 2 / lam for c in centres)), scattering_points=[c["position"].tolist() for c in centres],
                point=point)
    return RadarEchoes(fc=float(fc), target_position=np.mean([c["position"] for c in centres], axis=0),
                       paths_in=[t[0] for t in traced] if len(traced) > 1 else traced[0][0],
                       paths_out=[t[1] for t in traced] if len(traced) > 1 else traced[0][1], info=info, **out)
