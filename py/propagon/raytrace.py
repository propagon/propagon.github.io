"""Deterministic ray tracing on a :class:`~propagon.scene.Scene` (2.0, module 2).

This module finds the propagation paths between a transmitter and many
receivers in a 3D site model and computes their full-polarimetric field
coefficients. It is the deterministic part of the map-based hybrid model of
TR 38.901 Clause 8 (Sec. 8.4 Steps 2-3: ray tracing, then the field of each
ray from the material properties).

Paths
-----
* **Line of sight**, with free-space spreading.
* **Specular reflections** on walls, roofs, mesh faces and the ground, up to
  ``max_depth`` bounces. Paths are exact (image method): candidate face
  sequences are all faces for single bounces, and for higher orders the
  sequences hit by a shoot-and-bounce launch from the transmitter plus every
  wall-ground and ground-wall pair. Every segment is checked for blockage.
  Reflection coefficients are the Fresnel coefficients of the face material
  (TR 38.901 Table 7.6.8-1 / ITU-R P.2040 eq. 31-32) with an optional
  Rayleigh roughness factor ``exp(-2 (k sigma_h cos theta)^2)``.
* **Edge diffraction** on building corners and roof edges with the uniform
  theory of diffraction (Kouyoumjian and Pathak, Proc. IEEE 1974), extended to
  lossy wedges with the heuristic coefficients of Luebbers (IEEE Trans. AP
  1984): the reflection terms are weighted by the Fresnel coefficients of the
  two wedge faces. Single diffraction, TX - edge - RX.
* **Diffuse scattering** (optional): walls are cut into tiles that re-radiate
  a fraction ``S^2`` of the incident power with a Lambertian pattern (the
  effective-roughness model of Degli-Esposti et al., IEEE Trans. AP 2007);
  specular reflections are reduced by ``sqrt(1 - S^2)`` to conserve energy.
  Scattered rays get random phases. This fills street canyons that no
  specular or single-diffraction path reaches.
* **Penetration** (optional): the straight path through walls, attenuated by
  the material slab transmission loss of every crossed wall (ITU-R P.2040).

Every path carries a 2 x 2 polarization transfer matrix in the spherical
(theta, phi) bases of its departure and arrival directions, the convention of
TR 38.901 eq. (7.5-28) (LOS gives diag(1, -1)), so :meth:`Paths.to_channel`
applies any :class:`~propagon.AntennaArray` exactly like the stochastic model.

GPU
---
Blockage tests, the dominant cost, run on the backend selected with
:func:`propagon.set_backend` (NumPy, PyTorch on CUDA/MPS/CPU, or CuPy).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .backend import get_backend
from .geometry import SPEED_OF_LIGHT, angles_of, phi_hat, theta_hat, wavelength
from .scene import Scene

KIND_LOS, KIND_REFLECTION, KIND_DIFFRACTION, KIND_PENETRATION, KIND_SCATTERING = 0, 1, 2, 3, 4
KIND_NAMES = {0: "LOS", 1: "reflection", 2: "diffraction", 3: "penetration", 4: "scattering",
              5: "random cluster", 6: "statistical"}   # 5: propagon.hybrid, 6: propagon.tcsl
GROUND = -2           # face id of the ground plane in path records


# --------------------------------------------------------------------------- #
# Electromagnetic building blocks
# --------------------------------------------------------------------------- #

def fresnel_coefficients(eps, cos_i):
    """Fresnel reflection coefficients ``(Gamma_TE, Gamma_TM)`` of a half-space
    with complex relative permittivity ``eps`` for incidence cosines ``cos_i``
    (ITU-R P.2040-3 eq. 31-32, non-magnetic). TE is the field perpendicular to
    the plane of incidence (s), TM the field in it (p)."""
    eps = np.asarray(eps, dtype=complex)
    c = np.clip(np.abs(np.asarray(cos_i, dtype=float)), 0.0, 1.0)
    root = np.sqrt(eps - (1.0 - c ** 2))
    te = (c - root) / (c + root)
    tm = (eps * c - root) / (eps * c + root)
    return te, tm


_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)


def _fresnel_tail(a):
    """``int_a^inf exp(-j t^2) dt`` for ``a >= 0`` (composite Gauss-Legendre on
    [0, a], total integral sqrt(pi)/2 exp(-j pi/4))."""
    a = np.asarray(a, dtype=float)
    total = 0.5 * np.sqrt(np.pi) * np.exp(-0.25j * np.pi)
    flat = a.ravel()
    n_sub = np.maximum(1, np.ceil(flat ** 2 / 2.0 + flat)).astype(int)
    out = np.empty(flat.shape, dtype=complex)
    for i, (ai, m) in enumerate(zip(flat, n_sub)):
        edges = np.linspace(0.0, ai, m + 1)
        h = (edges[1:] - edges[:-1])[:, None] / 2
        t = (edges[:-1, None] + edges[1:, None]) / 2 + h * _GL_X[None]
        out[i] = total - np.sum(h * _GL_W[None] * np.exp(-1j * t ** 2))
    return out.reshape(a.shape)


def transition_function(X):
    """UTD transition function ``F(X) = 2j sqrt(X) e^{jX} int_{sqrt X}^inf
    e^{-j t^2} dt`` (Kouyoumjian and Pathak 1974), for ``X >= 0``. Numerical
    quadrature for X <= 30 and the asymptotic series beyond."""
    X = np.maximum(np.asarray(X, dtype=float), 0.0)
    out = np.empty(X.shape, dtype=complex)
    big = X > 30.0
    if np.any(big):
        x = X[big]
        out[big] = 1 + 0.5j / x - 0.75 / x ** 2 - 1.875j / x ** 3 + 4.6875 / x ** 4
    small = ~big
    if np.any(small):
        x = X[small]
        out[small] = 2j * np.sqrt(x) * np.exp(1j * x) * _fresnel_tail(np.sqrt(x))
    return out


def _a_pm(beta, n, sign):
    """``a+-(beta) = 2 cos^2((2 n pi N - beta) / 2)`` with the integer N that
    best satisfies ``2 pi n N - beta = +-pi``."""
    N = np.round((beta + sign * np.pi) / (2 * np.pi * n))
    return 2 * np.cos((2 * np.pi * n * N - beta) / 2) ** 2


def utd_coefficients(phi, phi_p, n, k, L, sin_b0, r0=(-1.0, 1.0), rn=(-1.0, 1.0)):
    """Soft and hard UTD wedge diffraction coefficients ``(D_s, D_h)``.

    ``phi``, ``phi_p`` are the observation and incidence angles measured from
    face 0 inside the exterior wedge region ``[0, n pi]``; ``k`` the wave
    number; ``L`` the distance parameter; ``sin_b0`` the sine of the angle
    between the incident ray and the edge. ``r0``, ``rn`` are the (soft, hard)
    reflection coefficients of face 0 and face n (Luebbers 1984); the defaults
    (-1, +1) give the perfectly conducting wedge of Kouyoumjian and Pathak."""
    phi, phi_p = np.asarray(phi, float), np.asarray(phi_p, float)
    pre = -np.exp(-0.25j * np.pi) / (2 * n * np.sqrt(2 * np.pi * k) * np.maximum(sin_b0, 1e-9))
    tiny = 1e-9

    def term(beta, sign):
        # on a shadow or reflection boundary cot -> inf and F -> 0: step off it by a
        # tiny angle so the finite product (half the jump of the geometric field) remains
        sing = np.abs(np.sin((np.pi + sign * beta) / (2 * n))) < tiny
        beta = np.where(sing, beta + 1e-6, beta)
        arg = (np.pi + sign * beta) / (2 * n)
        return (np.cos(arg) / np.sin(arg)) * transition_function(k * L * _a_pm(beta, n, sign))

    t1 = term(phi - phi_p, +1)
    t2 = term(phi - phi_p, -1)
    t3 = term(phi + phi_p, -1)
    t4 = term(phi + phi_p, +1)
    out = []
    for i in range(2):
        out.append(pre * (t1 + t2 + np.asarray(r0[i]) * t3 + np.asarray(rn[i]) * t4))
    return out[0], out[1]


# --------------------------------------------------------------------------- #
# Geometry preparation
# --------------------------------------------------------------------------- #

def _canon_normal(n):
    """Normals with a canonical sign (first clearly nonzero component positive)."""
    s = np.where(np.abs(n[:, 0]) > 1e-9, np.sign(n[:, 0]),
                 np.where(np.abs(n[:, 1]) > 1e-9, np.sign(n[:, 1]), np.sign(n[:, 2])))
    return n * np.where(s == 0, 1, s)[:, None]


@dataclass
class _Faces:
    normal: np.ndarray        # (F, 3) unit
    offset: np.ndarray        # (F,) n . x = offset
    material: np.ndarray      # (F,) index into scene.materials
    tri: np.ndarray           # (F, K) triangle indices, -1 padded
    lo: np.ndarray            # (F, 3) bounding box
    hi: np.ndarray
    tri_face: np.ndarray      # (T,) face of every triangle


def _build_faces(scene: Scene) -> _Faces:
    tris, mats, _, blk = scene.triangles()
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    n = _canon_normal(n)
    off = np.einsum("ij,ij->i", n, tris[:, 0])
    key = np.c_[blk, mats, np.round(n * 1e4), np.round(off * 1e3)].astype(np.int64)
    _, face_of, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    face_of = face_of.ravel()
    F = int(face_of.max()) + 1 if len(face_of) else 0
    K = int(counts.max()) if len(counts) else 1
    tri = np.full((F, K), -1)
    order = np.argsort(face_of, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(face_of, minlength=F))[:-1]]
    pos = np.arange(len(order)) - starts[face_of[order]]
    tri[face_of[order], pos] = order
    first = tri[:, 0]
    pts = tris.reshape(-1, 3, 3)
    lo = np.full((F, 3), np.inf)
    hi = np.full((F, 3), -np.inf)
    np.minimum.at(lo, face_of, pts.min(1))
    np.maximum.at(hi, face_of, pts.max(1))
    return _Faces(normal=n[first], offset=off[first], material=mats[first], tri=tri,
                  lo=lo - 1e-6, hi=hi + 1e-6, tri_face=face_of)


@dataclass
class _Edges:
    p0: np.ndarray          # (E, 3) start point
    e: np.ndarray           # (E, 3) unit direction
    length: np.ndarray      # (E,)
    n: np.ndarray           # (E,) exterior wedge angle / pi
    t0: np.ndarray          # (E, 3) unit vector in face 0, away from the edge
    n0: np.ndarray          # (E, 3) outward normal of face 0
    out: np.ndarray         # (E, 3) unit bisector pointing out of the wedge
    mat0: np.ndarray        # (E,) material index of face 0
    matn: np.ndarray        # (E,) material index of face n
    building: np.ndarray    # (E,)


def _build_edges(scene: Scene) -> _Edges:
    """Diffracting edges of the buildings: convex vertical corners and the
    roof edges (wall-roof wedges, 90 degree interior angle)."""
    rows = []
    for bi, b in enumerate(scene.buildings):
        fp = np.asarray(b.footprint, float)
        if len(fp) > 1 and np.allclose(fp[0], fp[-1]):
            fp = fp[:-1]
        m = len(fp)
        if m < 3:
            continue
        area = 0.5 * np.sum(fp[:, 0] * np.roll(fp[:, 1], -1) - np.roll(fp[:, 0], -1) * fp[:, 1])
        ccw = area > 0
        mw = scene._mat(b.material)
        mr = scene._mat(b.roof_material or b.material)
        base, top = b.base, b.top
        for i in range(m):
            a, c = fp[i], fp[(i + 1) % m]
            d = c - a
            L = float(np.hypot(*d))
            if L < 1e-6:
                continue
            u = d / L
            nout = np.array([u[1], -u[0]]) if ccw else np.array([-u[1], u[0]])   # outward wall normal
            # roof edge along this wall: face 0 = roof, face n = wall
            t0 = np.r_[-nout, 0.0]
            n0 = np.array([0.0, 0.0, 1.0])
            outv = np.r_[nout, 1.0] / np.sqrt(2)
            rows.append((np.r_[a, top], np.r_[u, 0.0], L, 1.5, t0, n0, outv, mr, mw, bi))
            # vertical corner at vertex c (between this wall and the next)
            e2 = fp[(i + 2) % m] - c
            L2 = float(np.hypot(*e2))
            if L2 < 1e-6 or top - base < 1e-6:
                continue
            v_prev = -u                      # from c back along this wall
            v_next = e2 / L2
            cross = v_prev[0] * v_next[1] - v_prev[1] * v_next[0]
            dot = float(np.clip(v_prev @ v_next, -1, 1))
            ang = math.acos(dot)             # angle between the walls at c (interior if convex)
            convex = (cross < 0) if ccw else (cross > 0)
            if not convex or ang > np.pi - 1e-3:
                continue
            n_w = (2 * np.pi - ang) / np.pi
            bis = -(v_prev + v_next)
            bis = bis / max(np.linalg.norm(bis), 1e-12)
            rows.append((np.r_[c, base], np.array([0.0, 0.0, 1.0]), top - base, n_w,
                         np.r_[v_prev, 0.0], np.r_[nout, 0.0], np.r_[bis, 0.0], mw, mw, bi))
    if not rows:
        z = np.zeros((0, 3))
        return _Edges(z, z, np.zeros(0), np.zeros(0), z, z, z, np.zeros(0, int), np.zeros(0, int), np.zeros(0, int))
    cols = list(zip(*rows))
    return _Edges(p0=np.array(cols[0]), e=np.array(cols[1]), length=np.array(cols[2], float),
                  n=np.array(cols[3], float), t0=np.array(cols[4]), n0=np.array(cols[5]),
                  out=np.array(cols[6]), mat0=np.array(cols[7], int), matn=np.array(cols[8], int),
                  building=np.array(cols[9], int))


# --------------------------------------------------------------------------- #
# Blockage on the compute backend
# --------------------------------------------------------------------------- #

class _Blocker:
    """Any-hit segment tests against the scene triangles on the active backend."""

    def __init__(self, scene: Scene):
        self.scene = scene
        self._cache = {}

    def _arrays(self, be):
        key = (be.name, str(be.device), be.precision)
        if key not in self._cache:
            P = self.scene._pack()
            self._cache[key] = dict(T0=be.asarray(P["T"][:, :, 0]), e1=be.asarray(P["e1"]),
                                    e2=be.asarray(P["e2"]), valid=self._bool(be, P["valid"]),
                                    lo=be.asarray(P["lo"] - 1e-6), hi=be.asarray(P["hi"] + 1e-6))
        return self._cache[key]

    @staticmethod
    def _bool(be, a):
        if be.name == "torch":
            import torch
            return torch.as_tensor(np.asarray(a), device=be.device)
        if be.name == "cupy":
            import cupy
            return cupy.asarray(a)
        return np.asarray(a)

    def blocked(self, a, b, margin: float = 1e-3) -> np.ndarray:
        """True where the open segment ``a -> b`` (``margin`` metres trimmed at both
        ends) crosses any triangle of the scene."""
        a = np.atleast_2d(np.asarray(a, float))
        b = np.atleast_2d(np.asarray(b, float))
        a, b = np.broadcast_arrays(a, b)
        N = len(a)
        out = np.zeros(N, bool)
        if N == 0 or not self.scene._blocks:
            return out
        be = get_backend()
        xp = be.xp
        A = self._arrays(be)
        B = A["lo"].shape[0]
        K = A["e1"].shape[1]
        d = b - a
        L = np.linalg.norm(d, axis=1)
        tmin = np.minimum(margin / np.maximum(L, 1e-12), 0.49)
        tmax = 1.0 - tmin
        torch_ = be.name == "torch"
        if torch_:
            import torch
        rows = max(1, be.max_elements // max(B * 8, 1))
        for s in range(0, N, rows):
            sl = slice(s, s + rows)
            o = be.asarray(a[sl])
            dd = be.asarray(d[sl])
            t0 = be.asarray(tmin[sl])
            t1 = be.asarray(tmax[sl])
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = be.asarray(1.0 / np.where(d[sl] == 0, 1e-300, d[sl]))
            p1 = (A["lo"][None] - o[:, None]) * inv[:, None]
            p2 = (A["hi"][None] - o[:, None]) * inv[:, None]
            if torch_:
                tn = torch.minimum(p1, p2).amax(-1)
                tf = torch.maximum(p1, p2).amin(-1)
                cand = (tf >= torch.maximum(tn, t0[:, None])) & (tn <= t1[:, None])
                ri, bi = torch.nonzero(cand, as_tuple=True)
            else:
                tn = xp.minimum(p1, p2).max(-1)
                tf = xp.maximum(p1, p2).min(-1)
                cand = (tf >= xp.maximum(tn, t0[:, None])) & (tn <= t1[:, None])
                ri, bi = xp.nonzero(cand)
            if len(ri) == 0:
                continue
            step = max(1, be.max_elements // (K * 6))
            for c0 in range(0, len(ri), step):
                r, bb = ri[c0:c0 + step], bi[c0:c0 + step]
                e1, e2, v0 = A["e1"][bb], A["e2"][bb], A["T0"][bb]
                dr = dd[r][:, None]
                if torch_:
                    pv = torch.linalg.cross(dr.expand_as(e2), e2, dim=-1)
                    det = (e1 * pv).sum(-1)
                    ok = (det.abs() > 1e-14) & A["valid"][bb]
                    invdet = torch.where(ok, 1.0 / torch.where(ok, det, torch.ones_like(det)), torch.zeros_like(det))
                    tv = o[r][:, None] - v0
                    u = (tv * pv).sum(-1) * invdet
                    qv = torch.linalg.cross(tv, e1, dim=-1)
                    v = (dr * qv).sum(-1) * invdet
                    t = (e2 * qv).sum(-1) * invdet
                else:
                    pv = xp.cross(xp.broadcast_to(dr, e2.shape), e2)
                    det = (e1 * pv).sum(-1)
                    ok = (xp.abs(det) > 1e-14) & A["valid"][bb]
                    invdet = xp.where(ok, 1.0 / xp.where(ok, det, 1.0), 0.0)
                    tv = o[r][:, None] - v0
                    u = (tv * pv).sum(-1) * invdet
                    qv = xp.cross(tv, e1)
                    v = (dr * qv).sum(-1) * invdet
                    t = (e2 * qv).sum(-1) * invdet
                hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > t0[r][:, None]) & (t < t1[r][:, None])
                hit_any = hit.any(-1)
                rr = be.to_numpy(r[hit_any]) if hasattr(r, "shape") else r[hit_any]
                out[np.asarray(rr, dtype=np.int64) + s] = True
        return out


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

@dataclass
class Paths:
    """Traced paths for one transmitter and ``N`` receivers, padded to ``P``
    paths per receiver (``valid`` marks real entries, sorted by delay).

    Attributes
    ----------
    a : complex ``(N, P, 2, 2)`` - field transfer in the (theta, phi) bases of
        the arrival (rows) and departure (columns) directions, including
        spreading and interaction losses, without the propagation phase
        ``exp(-j 2 pi f tau)``. For isotropic antennas the power gain of a path
        is ``|a[..., 0, 0]|^2 + |a[..., 1, 0]|^2`` (vertically polarised TX).
    delay : ``(N, P)`` seconds.
    dod, doa : ``(N, P, 3)`` unit vectors of departure (from TX) and arrival
        (from RX towards the last interaction).
    kind : ``(N, P)`` 0 LOS, 1 reflection, 2 diffraction, 3 penetration.
    order : ``(N, P)`` number of interactions.
    points : ``(N, P, D, 3)`` interaction points (NaN padded).
    faces : ``(N, P, D)`` reflecting face ids (-2 ground, -1 none) or edge ids.
    """

    tx: np.ndarray
    rx: np.ndarray
    fc: float
    a: np.ndarray
    delay: np.ndarray
    dod: np.ndarray
    doa: np.ndarray
    kind: np.ndarray
    order: np.ndarray
    points: np.ndarray
    faces: np.ndarray
    valid: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def n_rx(self):
        return self.a.shape[0]

    @property
    def n_paths(self):
        return self.valid.sum(1)

    def path_gain(self, tx_pol: str = "V") -> np.ndarray:
        """Power gain of every path ``(N, P)`` for isotropic antennas, TX
        polarization ``"V"`` (theta) or ``"H"`` (phi); RX collects both."""
        j = 0 if tx_pol.upper() == "V" else 1
        g = np.abs(self.a[..., 0, j]) ** 2 + np.abs(self.a[..., 1, j]) ** 2
        return np.where(self.valid, g, 0.0)

    def gain_db(self, tx_pol: str = "V", coherent: bool = False) -> np.ndarray:
        """Total path gain per receiver in dB (``-inf`` without paths).
        ``coherent=True`` adds the fields with their phases at ``fc``."""
        j = 0 if tx_pol.upper() == "V" else 1
        if coherent:
            ph = np.exp(-2j * np.pi * self.fc * self.delay)
            e = np.where(self.valid[..., None], self.a[..., :, j] * ph[..., None], 0)
            g = np.sum(np.abs(e.sum(1)) ** 2, -1)
        else:
            g = self.path_gain(tx_pol).sum(1)
        with np.errstate(divide="ignore"):
            return 10 * np.log10(g)

    def delay_spread(self, tx_pol: str = "V") -> np.ndarray:
        """RMS delay spread per receiver (seconds)."""
        p = self.path_gain(tx_pol)
        s = p.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            m1 = (p * self.delay).sum(1) / s
            m2 = (p * self.delay ** 2).sum(1) / s
            return np.sqrt(np.maximum(m2 - m1 ** 2, 0))

    def los(self) -> np.ndarray:
        return np.any(self.valid & (self.kind == KIND_LOS), axis=1)

    def to_channel(self, tx_array=None, rx_array=None, tx_orientation=(0.0, 0.0, 0.0),
                   rx_orientation=(0.0, 0.0, 0.0), rx_index=None) -> list:
        """One :class:`~propagon.Channel` per receiver (or for ``rx_index``),
        coefficients ``(1, n_rx_ports, n_tx_ports, P)`` with the antenna field
        patterns, array phases, the path polarization matrices and the carrier
        phase exp(-j 2 pi fc tau) of each path (``a`` itself excludes it); absolute
        delays. Snapshots of moving users come from tracing each position."""
        from .antenna import AntennaArray
        from .simulation import Channel

        tx_array = (tx_array or AntennaArray.omni()).with_fc(self.fc)
        rx_array = (rx_array or AntennaArray.omni()).with_fc(self.fc)
        k = 2 * np.pi / wavelength(self.fc)
        idx = range(self.n_rx) if rx_index is None else np.atleast_1d(rx_index)
        out = []
        for i in idx:
            v = self.valid[i]
            dod, doa, A = self.dod[i, v], self.doa[i, v], self.a[i, v]
            Ft_t, Ft_p = tx_array.field_gcs(dod, tx_orientation)          # (P, S)
            Fr_t, Fr_p = rx_array.field_gcs(doa, rx_orientation)          # (P, U)
            ph_t = np.exp(1j * k * dod @ tx_array.positions_gcs(tx_orientation).T)
            ph_r = np.exp(1j * k * doa @ rx_array.positions_gcs(rx_orientation).T)
            G = (Fr_t[:, :, None] * (A[:, 0, 0, None, None] * Ft_t[:, None] + A[:, 0, 1, None, None] * Ft_p[:, None])
                 + Fr_p[:, :, None] * (A[:, 1, 0, None, None] * Ft_t[:, None] + A[:, 1, 1, None, None] * Ft_p[:, None]))
            G = G * ph_r[:, :, None] * ph_t[:, None, :]
            G = G * np.exp(-2j * np.pi * self.fc * self.delay[i, v])[:, None, None]   # carrier phase
            coeff = np.transpose(G, (1, 2, 0))[None]                     # (1, U, S, P)
            W_tx, W_rx = tx_array.port_weights(), rx_array.port_weights()
            if W_tx is not None:
                coeff = np.einsum("tusp,sb->tubp", coeff, W_tx)
            if W_rx is not None:
                coeff = np.einsum("tusp,ua->tasp", coeff, W_rx)
            g = self.path_gain()[i, v].sum()
            los = bool(np.any(self.kind[i, v] == KIND_LOS))
            th_d, ph_d = angles_of(dod)
            th_a, ph_a = angles_of(doa)
            info = dict(kind=self.kind[i, v].copy(), order=self.order[i, v].copy(),
                        power=self.path_gain()[i, v], aod=np.rad2deg(ph_d), zod=np.rad2deg(th_d),
                        aoa=np.rad2deg(ph_a), zoa=np.rad2deg(th_a), points=self.points[i, v].copy())
            out.append(Channel(coeff=coeff, delays=self.delay[i, v][None], fc=self.fc, times=np.zeros(1),
                               rx_positions=self.rx[i][None], tx_position=self.tx.copy(),
                               state="LOS" if los else "NLOS", los=los,
                               loss_db=np.array([-10 * np.log10(g) if g > 0 else np.inf]),
                               lsp={"DS": float(self.delay_spread()[i])}, path_info=info,
                               name="ray-traced"))
        return out

    def summary(self) -> dict:
        v = self.valid
        return dict(n_rx=int(self.n_rx), mean_paths=float(v.sum(1).mean()) if self.n_rx else 0.0,
                    los_share=float(self.los().mean()) if self.n_rx else 0.0,
                    by_kind={KIND_NAMES[k]: int(np.sum(v & (self.kind == k))) for k in KIND_NAMES},
                    fc=self.fc)


# --------------------------------------------------------------------------- #
# The tracer
# --------------------------------------------------------------------------- #

def _fibonacci_sphere(n: int):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(np.maximum(0, 1 - z ** 2))
    phi = np.pi * (3 - np.sqrt(5)) * i
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def _rotation_between(a, b):
    """Rotation matrices (S, 3, 3) turning unit vectors ``a`` into ``b`` (Rodrigues)."""
    v = np.cross(a, b)
    c = np.sum(a * b, -1)
    K = np.zeros(a.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    f = 1.0 / np.maximum(1.0 + c, 1e-12)
    R = np.eye(3) + K + np.einsum("...ij,...jk->...ik", K, K) * f[..., None, None]
    flip = c < -1 + 1e-9                     # opposite vectors: rotate by pi about any normal axis
    if np.any(flip):
        ax = _unit(np.cross(a[flip], np.where(np.abs(a[flip][:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])))
        R[flip] = 2 * ax[:, :, None] * ax[:, None, :] - np.eye(3)
    return R


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


class RayTracer:
    """Ray tracer for a :class:`~propagon.scene.Scene`.

    Parameters
    ----------
    scene : the site model (buildings, meshes, ground plane at ``scene.ground_z``).
    max_depth : maximum number of specular reflections per path (0-3).
    los, reflection, diffraction, penetration : path types to compute.
    ground : include the ground plane as a reflector.
    n_rays : rays launched to find reflection sequences of order 2 and higher.
    roughness : surface height standard deviation in metres, one value or a
        dict ``{material name: sigma_h}``; reduces specular reflections by the
        Rayleigh factor ``exp(-2 (k sigma_h cos theta_i)^2)``.
    max_edge_distance : edges further than this from the TX are ignored (m).
    scattering : add diffuse scattering from wall and roof tiles (Lambertian).
    scattering_coefficient : S, one value or ``{material name: S}``
        (Degli-Esposti et al. 2007 report S of about 0.4 for building walls).
    wall_model : ``"half-space"`` (Fresnel coefficients of an infinitely thick
        wall) or ``"slab"`` (walls of ``Material.thickness`` or ``Material.layers``
        with internal multiple reflections, ITU-R P.2040 Sec. 2.2.2). The ground
        is always a half-space.
    tile_size : tile edge length for scattering (m).
    max_tiles : tiles kept per transmitter, the ones with the strongest
        incident power density.
    """

    def __init__(self, scene: Scene, max_depth: int = 2, los: bool = True, reflection: bool = True,
                 diffraction: bool = True, penetration: bool = False, ground: bool = True,
                 n_rays: int = 20000, roughness=0.0, max_edge_distance: float = np.inf,
                 scattering: bool = False, scattering_coefficient=0.4, tile_size: float = 4.0,
                 max_tiles: int = 400, seed: int = 0, wall_model: str = "half-space"):
        if not 0 <= max_depth <= 3:
            raise ValueError("max_depth must be between 0 and 3")
        self.scene = scene
        self.max_depth = int(max_depth)
        self.use_los, self.use_reflection = los, reflection and max_depth > 0
        self.use_diffraction, self.use_penetration = diffraction, penetration
        self.use_ground = ground and getattr(scene, "terrain", None) is None   # terrain replaces the plane
        self.n_rays = int(n_rays)
        self.roughness = roughness
        self.max_edge_distance = float(max_edge_distance)
        self.use_scattering = scattering
        self.scattering_coefficient = scattering_coefficient
        self.tile_size, self.max_tiles, self.seed = float(tile_size), int(max_tiles), seed
        if wall_model not in ("half-space", "slab"):
            raise ValueError("wall_model is 'half-space' or 'slab'")
        self.wall_model = wall_model
        self.faces = _build_faces(scene)
        self.edges = _build_edges(scene)
        self.tris = scene.triangles()[0]
        self.blocker = _Blocker(scene)

    # ------------------------------------------------------------------ #
    def _sigma(self, mat_idx):
        if isinstance(self.roughness, dict):
            return np.array([float(self.roughness.get(self.scene.materials[m].name, 0.0)) if m >= 0
                             else float(self.roughness.get(self.scene.ground_material.name, 0.0))
                             for m in np.atleast_1d(mat_idx)])
        return np.full(np.shape(np.atleast_1d(mat_idx)), float(self.roughness))

    def _scat(self, mat_idx):
        S = self.scattering_coefficient
        mats = np.atleast_1d(mat_idx)
        if not self.use_scattering:
            return np.zeros(mats.shape)
        if isinstance(S, dict):
            return np.array([float(S.get((self.scene.materials[m] if m >= 0 else self.scene.ground_material).name, 0.0))
                             for m in mats])
        return np.where(mats >= 0, float(S), 0.0)       # the ground scatters only if named in a dict

    def _eps(self, mat_idx, fc):
        mats = np.atleast_1d(mat_idx)
        table = {m: (self.scene.materials[m] if m >= 0 else self.scene.ground_material).permittivity(fc, warn=False)
                 for m in np.unique(mats)}
        return np.array([table[m] for m in mats])

    def _face_geom(self, f):
        """Normal, offset and material of face ids (GROUND allowed)."""
        f = np.asarray(f)
        g = f == GROUND
        fi = np.where(g, 0, f)
        if len(self.faces.normal):
            n = np.where(g[:, None], [0.0, 0.0, 1.0], self.faces.normal[fi])
            off = np.where(g, self.scene.ground_z, self.faces.offset[fi])
            mat = np.where(g, -1, self.faces.material[fi])
        else:
            n = np.tile([0.0, 0.0, 1.0], (len(f), 1))
            off = np.full(len(f), self.scene.ground_z)
            mat = np.full(len(f), -1)
        return n, off, mat

    def _inside_face(self, f, P):
        """Point ``P (M, 3)`` lies on face ``f (M,)`` (ground: always)."""
        f = np.asarray(f)
        ok = f == GROUND
        cand = np.nonzero(~ok)[0]
        if not len(cand):
            return ok
        fc_ = f[cand]
        Pc = P[cand]
        box = np.all((Pc >= self.faces.lo[fc_] - 1e-4) & (Pc <= self.faces.hi[fc_] + 1e-4), axis=1)
        cand, fc_, Pc = cand[box], fc_[box], Pc[box]
        if not len(cand):
            return ok
        tri_idx = self.faces.tri[fc_]                    # (M, K)
        T = self.tris[np.maximum(tri_idx, 0)]            # (M, K, 3, 3)
        v0, v1, v2 = T[:, :, 0], T[:, :, 1] - T[:, :, 0], T[:, :, 2] - T[:, :, 0]
        w = Pc[:, None] - v0
        d00 = (v1 * v1).sum(-1)
        d01 = (v1 * v2).sum(-1)
        d11 = (v2 * v2).sum(-1)
        d20 = (w * v1).sum(-1)
        d21 = (w * v2).sum(-1)
        den = d00 * d11 - d01 ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            v = (d11 * d20 - d01 * d21) / den
            u = (d00 * d21 - d01 * d20) / den
        tol = -1e-6
        inside = (v >= tol) & (u >= tol) & (u + v <= 1 - tol) & (tri_idx >= 0) & (np.abs(den) > 1e-18)
        ok[cand] = inside.any(1)
        return ok

    # ------------------------------------------------------------------ #
    def _reflection_sequences(self, tx):
        """Candidate face sequences of order >= 2 from a shoot-and-bounce launch."""
        seqs = set()
        if self.max_depth < 2 or self.n_rays <= 0:
            return seqs
        o = np.repeat(np.asarray(tx, float)[None], self.n_rays, 0)
        d = _fibonacci_sphere(self.n_rays)
        hist = np.full((self.n_rays, self.max_depth), -1)
        alive = np.ones(self.n_rays, bool)
        for depth in range(self.max_depth):
            idx = np.nonzero(alive)[0]
            if not len(idx):
                break
            t, tri = self.scene.cast(o[idx], d[idx])
            if len(self.faces.tri_face):
                face = np.where(tri >= 0, self.faces.tri_face[np.maximum(tri, 0)], -1)
            else:                                                     # empty scene
                face = np.full(len(tri), -1)
            if self.use_ground:
                with np.errstate(divide="ignore", invalid="ignore"):
                    tg = (self.scene.ground_z - o[idx, 2]) / d[idx, 2]
                tg = np.where((tg > 1e-6) & np.isfinite(tg), tg, np.inf)
                g = tg < t
                t = np.where(g, tg, t)
                face = np.where(g, GROUND, face)
            hitm = np.isfinite(t)
            alive[idx[~hitm]] = False
            idx, t, face = idx[hitm], t[hitm], face[hitm]
            hist[idx, depth] = face
            n, _, _ = self._face_geom(face)
            o[idx] = o[idx] + t[:, None] * d[idx]
            dd = d[idx]
            d[idx] = dd - 2 * np.sum(dd * n, 1, keepdims=True) * n
            if depth >= 1:
                for row in np.unique(hist[idx, :depth + 1], axis=0):
                    seqs.add(tuple(int(x) for x in row))
        return seqs

    def _trace_sequence(self, tx, rx, seq, fc, rx_sel=None):
        """Image-method paths for one face sequence to every receiver."""
        m = len(seq)
        N = len(rx)
        sel = np.arange(N) if rx_sel is None else rx_sel
        f = np.array(seq, dtype=int)
        n, off, mat = self._face_geom(f)
        images = [tx]
        for j in range(m):
            I = images[-1]
            images.append(I - 2 * (I @ n[j] - off[j]) * n[j])
        target = rx[sel]
        pts = np.zeros((len(sel), m, 3))
        ok = np.ones(len(sel), bool)
        for j in range(m - 1, -1, -1):
            I = images[j + 1]
            dvec = target - I
            den = dvec @ n[j]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (off[j] - I @ n[j]) / den
            ok &= np.isfinite(t) & (t > 1e-9) & (t < 1 - 1e-9)
            P = I + np.where(ok, t, 0.5)[:, None] * dvec
            ok &= self._inside_face(np.full(len(sel), f[j]), P)
            pts[:, j] = P
            target = P
        if not ok.any():
            return None
        sel, pts = sel[ok], pts[ok]
        chain = np.concatenate([np.repeat(tx[None, None], len(sel), 0), pts, rx[sel][:, None]], 1)
        # every segment free; reflection points must not hit the ground plane from below
        a_seg = chain[:, :-1].reshape(-1, 3)
        b_seg = chain[:, 1:].reshape(-1, 3)
        blk = self.blocker.blocked(a_seg, b_seg).reshape(len(sel), m + 1).any(1)
        above = np.all(chain[:, 1:-1, 2] >= self.scene.ground_z - 1e-6, axis=1)
        good = ~blk & above
        if not good.any():
            return None
        sel, chain = sel[good], chain[good]
        seg = np.diff(chain, axis=1)
        lens = np.linalg.norm(seg, axis=-1)
        kdir = seg / lens[..., None]
        L = lens.sum(1)
        th, ph = angles_of(kdir[:, 0])
        M = np.stack([theta_hat(th, ph), phi_hat(ph)], -1)              # (S, 3, 2)
        k0 = 2 * np.pi * fc / SPEED_OF_LIGHT
        eps = self._eps(mat, fc)
        sig = self._sigma(mat)
        scat = self._scat(mat)
        for j in range(m):
            ki, kr = kdir[:, j], kdir[:, j + 1]
            nn = np.broadcast_to(n[j], ki.shape)
            cos_i = np.abs(np.sum(ki * nn, 1))
            es = np.cross(ki, nn)
            ns = np.linalg.norm(es, axis=1)
            fallback = np.cross(nn, np.where(np.abs(nn[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
            es = np.where(ns[:, None] > 1e-9, es / np.maximum(ns, 1e-15)[:, None], _unit(fallback))
            pi_ = np.cross(es, ki)
            pr = np.cross(es, kr)
            if self.wall_model == "slab" and mat[j] >= 0:
                from .materials import slab_coefficients
                te, tm, _, _ = slab_coefficients(self.scene.materials[mat[j]], fc, cos_i)
            else:
                te, tm = fresnel_coefficients(eps[j], cos_i)
            rough = np.exp(-2 * (k0 * sig[j] * cos_i) ** 2) * np.sqrt(1 - scat[j] ** 2)
            te, tm = te * rough, tm * rough
            Ms = np.einsum("si,sic->sc", es, M)
            Mp = np.einsum("si,sic->sc", pi_, M)
            M = te[:, None, None] * es[:, :, None] * Ms[:, None, :] + tm[:, None, None] * pr[:, :, None] * Mp[:, None, :]
        doa = -kdir[:, -1]
        th_r, ph_r = angles_of(doa)
        Rb = np.stack([theta_hat(th_r, ph_r), phi_hat(ph_r)], 1)        # (S, 2, 3)
        A = np.einsum("sri,sic->src", Rb, M) * (wavelength(fc) / (4 * np.pi * L))[:, None, None]
        return dict(rx=sel, a=A, delay=L / SPEED_OF_LIGHT, dod=kdir[:, 0], doa=doa,
                    kind=np.full(len(sel), KIND_REFLECTION if m else KIND_LOS), order=np.full(len(sel), m),
                    points=chain[:, 1:-1], faces=np.repeat(f[None], len(sel), 0))

    def _los(self, tx, rx, fc):
        free = ~self.blocker.blocked(np.repeat(tx[None], len(rx), 0), rx)
        above = rx[:, 2] >= self.scene.ground_z - 1e-6
        sel = np.nonzero(free & above)[0]
        out = self._trace_sequence(tx, rx, (), fc, rx_sel=sel) if len(sel) else None
        if out is not None:
            out["kind"][:] = KIND_LOS
        return out, free

    def _penetration(self, tx, rx, fc, free):
        from .mesh import penetration_loss

        sel = np.nonzero(~free)[0]
        if not len(sel):
            return None
        loss = penetration_loss(self.scene, tx, rx[sel], fc)
        base = self._trace_sequence(tx, rx, (), fc, rx_sel=sel)
        # _trace_sequence rejects blocked segments: rebuild the free-space field instead
        d = rx[sel] - tx
        L = np.linalg.norm(d, axis=1)
        k = d / L[:, None]
        th, ph = angles_of(k)
        M = np.stack([theta_hat(th, ph), phi_hat(ph)], -1)
        th_r, ph_r = angles_of(-k)
        Rb = np.stack([theta_hat(th_r, ph_r), phi_hat(ph_r)], 1)
        amp = wavelength(fc) / (4 * np.pi * L) * 10 ** (-loss / 20)
        A = np.einsum("sri,sic->src", Rb, M) * amp[:, None, None]
        del base
        return dict(rx=sel, a=A, delay=L / SPEED_OF_LIGHT, dod=k, doa=-k,
                    kind=np.full(len(sel), KIND_PENETRATION), order=np.zeros(len(sel), int),
                    points=np.zeros((len(sel), 0, 3)), faces=np.zeros((len(sel), 0), int))

    def _lit_edges(self, tx):
        E = self.edges
        if not len(E.length):
            return np.zeros(0, int)
        s = np.linspace(0.05, 0.95, 5)
        pts = E.p0[:, None] + (E.length[:, None, None] * s[None, :, None]) * E.e[:, None] + 0.01 * E.out[:, None]
        dist = np.linalg.norm(pts - tx, axis=-1).min(1)
        near = dist <= self.max_edge_distance
        flat = pts.reshape(-1, 3)
        vis = ~self.blocker.blocked(np.repeat(tx[None], len(flat), 0), flat).reshape(len(E.length), len(s))
        return np.nonzero(near & vis.any(1))[0]

    def _diffraction(self, tx, rx, fc, edge_ids):
        E = self.edges
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        lam = wavelength(fc)
        recs = []
        for e in edge_ids:
            p0, ev, Le, nw = E.p0[e], E.e[e], E.length[e], E.n[e]
            # diffraction point: Keller's law of equal angles on the edge line
            s1 = (tx - p0) @ ev
            r1 = np.linalg.norm((tx - p0) - s1 * ev)
            s2 = (rx - p0) @ ev
            r2 = np.linalg.norm((rx - p0) - s2[:, None] * ev, axis=1)
            sq = s1 + (s2 - s1) * r1 / np.maximum(r1 + r2, 1e-12)
            okq = (sq > 1e-3) & (sq < Le - 1e-3) & (r1 > 1e-3) & (r2 > 1e-3)
            if not okq.any():
                continue
            sel = np.nonzero(okq)[0]
            Q = p0 + sq[sel, None] * ev
            # exterior-region angles from face 0
            def ang(v, ev=ev, n0=E.n0[e], t0=E.t0[e]):
                u = v - (v @ ev)[..., None] * ev
                return np.mod(np.arctan2(u @ n0, u @ t0), 2 * np.pi)
            phi_p = ang(tx - Q)
            phi = ang(rx[sel] - Q)
            lim = nw * np.pi
            inside = (phi_p <= lim) & (phi <= lim) & (phi_p >= 0) & (phi >= 0)
            if not inside.any():
                continue
            sel, Q, phi_p, phi = sel[inside], Q[inside], phi_p[inside], phi[inside]
            Qo = Q + 0.01 * E.out[e]
            blk = self.blocker.blocked(np.repeat(tx[None], len(sel), 0), Qo) | self.blocker.blocked(Qo, rx[sel])
            if blk.all():
                continue
            good = ~blk
            sel, Q, phi_p, phi = sel[good], Q[good], phi_p[good], phi[good]
            si = Q - tx
            sp = np.linalg.norm(si, axis=1)
            ki = si / sp[:, None]
            so = rx[sel] - Q
            s = np.linalg.norm(so, axis=1)
            ko = so / s[:, None]
            sin_b0 = np.linalg.norm(np.cross(ki, np.broadcast_to(ev, ki.shape)), axis=1)
            Lp = s * sp / (s + sp) * sin_b0 ** 2
            # Luebbers: Fresnel coefficients of the two faces at the grazing angles
            eps0 = self._eps(np.array([E.mat0[e]]), fc)[0]
            epsn = self._eps(np.array([E.matn[e]]), fc)[0]
            r0 = fresnel_coefficients(eps0, np.sin(phi_p))         # grazing phi' on face 0
            rn = fresnel_coefficients(epsn, np.sin(np.clip(lim - phi, 0, np.pi)))
            Ds, Dh = utd_coefficients(phi + 1e-7, phi_p, nw, k, Lp, sin_b0, r0=r0, rn=rn)
            evb = np.broadcast_to(ev, ki.shape)
            phi_i = -_unit(np.cross(evb, ki))
            beta_i = np.cross(phi_i, ki)
            phi_o = _unit(np.cross(evb, ko))
            beta_o = np.cross(phi_o, ko)
            th, ph = angles_of(ki)
            M0 = np.stack([theta_hat(th, ph), phi_hat(ph)], -1)          # (S, 3, 2)
            Mb = np.einsum("si,sic->sc", beta_i, M0)
            Mf = np.einsum("si,sic->sc", phi_i, M0)
            spread = lam / (4 * np.pi * sp) * np.sqrt(sp / (s * (s + sp)))
            Md = -(Ds[:, None, None] * beta_o[:, :, None] * Mb[:, None, :]
                   + Dh[:, None, None] * phi_o[:, :, None] * Mf[:, None, :]) * spread[:, None, None]
            th_r, ph_r = angles_of(-ko)
            Rb = np.stack([theta_hat(th_r, ph_r), phi_hat(ph_r)], 1)
            A = np.einsum("sri,sic->src", Rb, Md)
            recs.append(dict(rx=sel, a=A, delay=(s + sp) / SPEED_OF_LIGHT, dod=ki, doa=-ko,
                             kind=np.full(len(sel), KIND_DIFFRACTION), order=np.ones(len(sel), int),
                             points=Q[:, None], faces=np.full((len(sel), 1), e)))
        return recs

    def _tiles(self):
        """Tile centres, areas, unit normals and materials of all faces."""
        if getattr(self, "_tile_cache", None) is None:
            tris, mats, _, _ = self.scene.triangles()
            cs, ar, nr, mt = [], [], [], []
            for T, m in zip(tris, mats):
                e1, e2 = T[1] - T[0], T[2] - T[0]
                nv = np.cross(e1, e2)
                area = 0.5 * np.linalg.norm(nv)
                if area < 1e-9:
                    continue
                kk = max(1, int(np.ceil(max(np.linalg.norm(e1), np.linalg.norm(e2), np.linalg.norm(T[2] - T[1]))
                                        / self.tile_size)))
                i, j = np.meshgrid(np.arange(kk), np.arange(kk), indexing="ij")
                up = (i + j) < kk                               # upward sub-triangles
                dn = (i + j) < kk - 1                           # downward sub-triangles
                bu = np.c_[(i[up] + 1 / 3), (j[up] + 1 / 3)] / kk
                bd = np.c_[(i[dn] + 2 / 3), (j[dn] + 2 / 3)] / kk
                b = np.r_[bu, bd]
                cs.append(T[0] + b[:, :1] * e1 + b[:, 1:] * e2)
                ar.append(np.full(len(b), area / kk ** 2))
                nr.append(np.repeat((nv / (2 * area))[None], len(b), 0))
                mt.append(np.full(len(b), m))
            self._tile_cache = (np.concatenate(cs), np.concatenate(ar), np.concatenate(nr), np.concatenate(mt)) \
                if cs else (np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)), np.zeros(0, int))
        return self._tile_cache

    def _scattering(self, tx, rx, fc):
        c, area, nrm, mat = self._tiles()
        S = self._scat(mat)
        keep = S > 0
        c, area, nrm, mat, S = c[keep], area[keep], nrm[keep], mat[keep], S[keep]
        if not len(c):
            return None
        v = tx - c
        ri = np.linalg.norm(v, axis=1)
        side = np.sign(np.sum(v * nrm, 1))
        n_tx = nrm * side[:, None]                            # normal towards the TX
        cos_i = np.abs(np.sum(v * nrm, 1)) / ri
        density = area * cos_i / ri ** 2
        order = np.argsort(-density)
        cand = order[cos_i[order] > 1e-3][: self.max_tiles * 4]
        lit = ~self.blocker.blocked(np.repeat(tx[None], len(cand), 0), c[cand] + 0.01 * n_tx[cand])
        sel_t = cand[lit][: self.max_tiles]
        if not len(sel_t):
            return None
        lam = wavelength(fc)
        rng = np.random.default_rng(self.seed)
        ct = c[sel_t] + 0.01 * n_tx[sel_t]
        w = rx[None] - c[sel_t][:, None]                      # (T, N, 3)
        rs = np.linalg.norm(w, axis=-1)
        cos_s = np.sum(w * n_tx[sel_t][:, None], -1) / np.maximum(rs, 1e-9)
        ti, ni = np.nonzero(cos_s > 1e-3)
        if not len(ti):
            return None
        free = ~self.blocker.blocked(ct[ti], rx[ni])
        ti, ni = ti[free], ni[free]
        if not len(ti):
            return None
        tt = sel_t[ti]
        amp = lam / (4 * np.pi * ri[tt] * rs[ti, ni]) * S[tt]
        amp = amp * np.sqrt(area[tt] * cos_i[tt] * cos_s[ti, ni] / np.pi)
        kd = c[tt] - tx
        kd = kd / ri[tt][:, None]
        ko = rx[ni] - c[tt]
        ko = ko / np.linalg.norm(ko, axis=1)[:, None]
        th, ph = angles_of(kd)
        th_r, ph_r = angles_of(-ko)
        Mt = np.stack([theta_hat(th, ph), phi_hat(ph)], -1)
        Rb = np.stack([theta_hat(th_r, ph_r), phi_hat(ph_r)], 1)
        Mt = np.einsum("sij,sjc->sic", _rotation_between(kd, ko), Mt)   # carry the polarization to ko
        A = np.einsum("sri,sic->src", Rb, Mt)                 # co-polar, power preserving
        A = A * (amp * np.exp(2j * np.pi * rng.random(len(tt))))[:, None, None]
        return dict(rx=ni, a=A, delay=(ri[tt] + np.linalg.norm(rx[ni] - c[tt], axis=1)) / SPEED_OF_LIGHT,
                    dod=kd, doa=-ko, kind=np.full(len(tt), KIND_SCATTERING), order=np.ones(len(tt), int),
                    points=c[tt][:, None], faces=np.full((len(tt), 1), -1))

    # ------------------------------------------------------------------ #
    def trace(self, tx, rx, fc: float) -> Paths:
        """Trace all paths from ``tx`` (3,) to receivers ``rx`` (N, 3) at carrier ``fc`` [Hz]."""
        tx = np.asarray(tx, float).reshape(3)
        rx = np.atleast_2d(np.asarray(rx, float))
        recs = []
        free = np.zeros(len(rx), bool)
        if self.use_los or self.use_penetration:
            rec, free = self._los(tx, rx, fc)
            if self.use_los and rec is not None:
                recs.append(rec)
        if self.use_penetration:
            rec = self._penetration(tx, rx, fc, free)
            if rec is not None:
                recs.append(rec)
        n_seq = 0
        if self.use_reflection:
            first = list(range(len(self.faces.normal)))
            if self.use_ground:
                first.append(GROUND)
            valid_first = []
            for f in first:
                r = self._trace_sequence(tx, rx, (f,), fc)
                if r is not None:
                    recs.append(r)
                    valid_first.append(f)
            n_seq += len(first)
            if self.max_depth >= 2:
                seqs = self._reflection_sequences(tx)
                if self.use_ground:
                    for f in valid_first:
                        if f != GROUND:
                            seqs.add((f, GROUND))
                            seqs.add((GROUND, f))
                seqs = {s for s in seqs if all(s[i] != s[i + 1] for i in range(len(s) - 1))}
                for sq in sorted(seqs):
                    r = self._trace_sequence(tx, rx, sq, fc)
                    if r is not None:
                        recs.append(r)
                n_seq += len(seqs)
        n_edges = 0
        if self.use_diffraction and len(self.edges.length):
            lit = self._lit_edges(tx)
            n_edges = len(lit)
            recs.extend(self._diffraction(tx, rx, fc, lit))
        if self.use_scattering:
            rec = self._scattering(tx, rx, fc)
            if rec is not None:
                recs.append(rec)
        return self._assemble(tx, rx, fc, recs, dict(n_sequences=n_seq, n_lit_edges=n_edges,
                                                     n_faces=len(self.faces.normal),
                                                     n_edges=len(self.edges.length)))

    def _assemble(self, tx, rx, fc, recs, info):
        N = len(rx)
        D = max(self.max_depth, 1)
        if not recs:
            z = np.zeros((N, 0))
            return Paths(tx, rx, fc, np.zeros((N, 0, 2, 2), complex), z, np.zeros((N, 0, 3)), np.zeros((N, 0, 3)),
                         z.astype(int), z.astype(int), np.zeros((N, 0, D, 3)), np.zeros((N, 0, D), int),
                         z.astype(bool), info)
        cat = lambda k: np.concatenate([r[k] for r in recs])     # noqa: E731
        ridx, delay = cat("rx"), cat("delay")
        pts = np.full((len(ridx), D, 3), np.nan)
        fcs = np.full((len(ridx), D), -1)
        o = 0
        for r in recs:
            n, m = len(r["rx"]), r["points"].shape[1]
            pts[o:o + n, :m] = r["points"]
            fcs[o:o + n, :m] = r["faces"]
            o += n
        order = np.lexsort((delay, ridx))
        ridx = ridx[order]
        counts = np.bincount(ridx, minlength=N)
        P = int(counts.max()) if len(counts) else 0
        start = np.r_[0, np.cumsum(counts)[:-1]]
        slot = np.arange(len(ridx)) - start[ridx]

        def pad(x, fill):
            out = np.full((N, P) + x.shape[1:], fill, dtype=x.dtype)
            out[ridx, slot] = x[order]
            return out

        return Paths(tx=tx, rx=rx, fc=fc, a=pad(cat("a"), 0), delay=pad(delay, 0.0),
                     dod=pad(cat("dod"), 0.0), doa=pad(cat("doa"), 0.0), kind=pad(cat("kind"), -1),
                     order=pad(cat("order"), 0), points=pad(pts, np.nan), faces=pad(fcs, -1),
                     valid=pad(np.ones(len(order), bool), False), info=info)

    def coverage(self, tx, x, y, z: float = 1.5, fc: float = 28e9, tx_pol: str = "V",
                 coherent: bool = False) -> dict:
        """Path-gain map over the grid ``x`` (nx,) by ``y`` (ny,) at height ``z``.

        Returns ``gain_db (ny, nx)`` (NaN inside buildings), ``los`` mask,
        ``n_paths``, ``delay_spread`` and the :class:`Paths`."""
        X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
        pts = np.c_[X.ravel(), Y.ravel(), np.full(X.size, float(z))]
        if getattr(self.scene, "terrain", None) is not None:      # z above the terrain
            pts[:, 2] += self.scene.terrain.height(pts[:, 0], pts[:, 1])
        inside = self.scene.inside(pts) >= 0 if self.scene.n_buildings else np.zeros(len(pts), bool)
        out_idx = np.nonzero(~inside)[0]
        paths = self.trace(tx, pts[out_idx], fc)
        g = np.full(len(pts), np.nan)
        g[out_idx] = paths.gain_db(tx_pol, coherent)
        los = np.zeros(len(pts), bool)
        los[out_idx] = paths.los()
        npth = np.zeros(len(pts), int)
        npth[out_idx] = paths.n_paths
        ds = np.full(len(pts), np.nan)
        ds[out_idx] = paths.delay_spread(tx_pol)
        shp = X.shape
        return dict(gain_db=g.reshape(shp), los=los.reshape(shp), n_paths=npth.reshape(shp),
                    delay_spread=ds.reshape(shp), paths=paths, points=pts, outdoor=out_idx)
