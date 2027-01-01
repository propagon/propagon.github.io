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
  a fraction ``S^2`` of the power that a smooth wall would reflect
  (``S^2 |R|^2`` of the incident power) with a Lambertian pattern (the
  effective-roughness model of Degli-Esposti et al., IEEE Trans. AP 2007);
  specular reflections are reduced by ``sqrt(1 - S^2)`` to conserve energy.
  Scattered rays get random phases. This fills street canyons that no
  specular or single-diffraction path reaches. A path scatters once, unless
  ``scattering_depth`` allows more contacts.
* **Penetration** (optional): the straight path through walls, attenuated by
  the material slab transmission loss of every crossed wall (ITU-R P.2040).

Every path carries a 2 x 2 polarization transfer matrix in the spherical
(theta, phi) bases of its departure and arrival directions, the convention of
TR 38.901 eq. (7.5-28) (LOS gives diag(1, -1)), so :meth:`Paths.to_channel`
applies any :class:`~propagon.AntennaArray` exactly like the stochastic model.

Engine and GPU (2.4)
--------------------
Every ray query goes through a bounding volume hierarchy (:mod:`propagon.rtcore`)
traversed by all rays at once on the backend selected with
:func:`propagon.set_backend` (NumPy, PyTorch on CUDA, Apple MPS or CPU, or CuPy):
blockage tests of path segments, the shoot-and-bounce launch that finds reflection
sequences, and the visibility tests of edges and tiles. The image-method
refinement handles all (face sequence, receiver) pairs of one order together, and
diffraction all (edge, receiver) pairs, so a trace costs a few large array
operations instead of one small one per face or edge. :meth:`RayTracer.trace_many`
launches the rays of many transmitters as one batch. ``engine="brute"`` keeps the
2.3 brute-force tests; both engines give the same paths.

Interaction physics (2.5)
-------------------------
``refraction=True`` lets line-of-sight and reflected paths pass through up to
``max_transmissions`` walls, each a thin slab of its material (TE and TM slab
transmission, direction unchanged), so indoor receivers get paths as well. The
rays that look for reflections go on behind walls too (8.0), and up to
``ALL_PAIRS`` pairs of faces, about 60 houses, every pair is tried.
``mixed=True`` adds paths that combine one edge diffraction or one diffuse
scattering with a reflection before and/or after it (R-D, D-R, R-D-R, R-S, S-R,
R-S-R), found by the image method from the reflected source or receiver.
In small scenes (up to ``ALL_FACES`` pairs of an edge and a face, about 25 houses)
the edge paths try every face. Otherwise candidates come from ray fans: faces seen
from the transmitter, from three points on every edge and from every receiver, with
an extra band of low-elevation rays for walls seen at grazing angles down long
streets, and faces with a centre in sight. Diffuse scattering takes a
:mod:`propagon.scattering` pattern (Lambertian, directive, backscattering) per
material and a cross-polarization share; ``diffraction_lit_region=False`` keeps
only diffraction into the shadow. ``Paths.interactions`` gives the type of every
interaction point and ``Paths.transmissions`` the walls crossed.

Whole towns
-----------
``scattering_depth=3`` adds scattered paths with two and three contacts
(:mod:`propagon.bounces`), ``roof_waves=True`` waves over several roofs
(:mod:`propagon.rooftops`), and a scene with a map of its trees
(:meth:`Scene.fetch_tree_map <propagon.scene.Scene.fetch_tree_map>`) weakens every path that
passes through leaves (:mod:`propagon.treemap`). docs/model.md compares them with measurements in London.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

from .backend import get_backend
from .geometry import SPEED_OF_LIGHT, angles_of, phi_hat, theta_hat, wavelength
from .rtcore import BVH
from .scene import Scene

KIND_LOS, KIND_REFLECTION, KIND_DIFFRACTION, KIND_PENETRATION, KIND_SCATTERING = 0, 1, 2, 3, 4
KIND_NAMES = {0: "LOS", 1: "reflection", 2: "diffraction", 3: "penetration", 4: "scattering",
              5: "random cluster", 6: "statistical",   # 5: propagon.hybrid, 6: propagon.tcsl
              7: "object", 8: "grating", 9: "creeping",                # 7 to 9: propagon.fullwave
              10: "volume",                                             # propagon.volumes
              11: "terrain"}                                            # propagon.fullwave.landscape
GROUND = -2           # face id of the ground plane in path records
# interaction types along a path (Paths.interactions, 2.5)
INTER_NONE, INTER_REFLECTION, INTER_DIFFRACTION, INTER_SCATTERING = 0, 1, 2, 3
NO_FACE = -9          # "no reflection here" in mixed-path candidates
ALL_FACES = 30_000    # up to this many pairs of an edge and a face, mixed paths try all of them
EDGE_POINTS = (5, 64)                       # points looked at along an edge, the second number where the first saw nothing
FAR = 3.0             # a transmitter this many scene radii away sends its rays at the scene only
_R3 = 1.2207440846057596 ** -np.arange(1.0, 4.0)   # evenly spread points in a box: the additive sequence of the root of x^4 = x + 1
ALL_PAIRS = 100_000   # up to this many pairs of faces, paths with two reflections try all of them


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
    for m in np.unique(n_sub):                       # same number of sub-intervals: one batch
        w = np.nonzero(n_sub == m)[0]
        ai = flat[w]
        u = np.linspace(0.0, 1.0, m + 1)
        edges = ai[:, None] * u[None]                                  # (n, m+1)
        h = (edges[:, 1:] - edges[:, :-1])[..., None] / 2              # (n, m, 1)
        t = (edges[:, :-1, None] + edges[:, 1:, None]) / 2 + h * _GL_X[None, None]
        out[w] = total - np.sum(h * _GL_W[None, None] * np.exp(-1j * t ** 2), axis=(1, 2))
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


def _kernels_on():
    """Compiled kernels for the geometry that runs on the CPU whatever the backend."""
    from . import rtcore
    return rtcore._use_kernels()


def _contiguous(*arrays):
    return tuple(np.ascontiguousarray(a, float) for a in arrays)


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


def _build_edges(scene: Scene, terrain: bool = True) -> _Edges:
    """Diffracting edges of the buildings: convex vertical corners and the
    roof edges (wall-roof wedges, 90 degree interior angle)."""
    rows = []
    raised = np.r_[scene._raised_buildings(), scene._raised_objects()[[o.is_prism for o in scene.objects.values()]]]
    under = []                               # (row, a point just below and outside or inside) of the edges of undersides
    for bi, (fp, base, height, mat_w, mat_r, _) in enumerate(scene.prisms()):
        fp = np.asarray(fp, float)
        if len(fp) > 1 and np.allclose(fp[0], fp[-1]):
            fp = fp[:-1]
        m = len(fp)
        if m < 3:
            continue
        area = 0.5 * np.sum(fp[:, 0] * np.roll(fp[:, 1], -1) - np.roll(fp[:, 0], -1) * fp[:, 1])
        ccw = area > 0
        mw = scene._mat(mat_w)
        mr = scene._mat(mat_r)
        top = base + height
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
            if raised[bi]:                   # the same edge of the underside
                eu = np.cross(n0, t0)        # n0 x t0 points backwards for the turned normal -n0
                pu = a if eu[:2] @ u > 0 else c
                if bi < len(scene.buildings):
                    under += [(len(rows), np.r_[0.5 * (a + c) + s * nout, base - 0.02]) for s in (0.02, -0.02)]
                rows.append((np.r_[pu, base], eu, L, 1.5, t0, -n0, np.r_[nout, -1.0] / np.sqrt(2), mr, mw, bi))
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
    if under:                                # no edge where the building stands on another one or on the ground
        k, q = np.array([i for i, _ in under]), np.array([p for _, p in under])
        gone = set(k[~scene._above_ground(q[:, :2], q[:, 2] + 0.02)].tolist())
        rows = [r for i, r in enumerate(rows) if i not in gone]
    rows += _mesh_edges(scene, terrain)
    if not rows:
        z = np.zeros((0, 3))
        return _Edges(z, z, np.zeros(0), np.zeros(0), z, z, z, np.zeros(0, int), np.zeros(0, int), np.zeros(0, int))
    cols = list(zip(*rows))
    return _Edges(p0=np.array(cols[0]), e=np.array(cols[1]), length=np.array(cols[2], float),
                  n=np.array(cols[3], float), t0=np.array(cols[4]), n0=np.array(cols[5]),
                  out=np.array(cols[6]), mat0=np.array(cols[7], int), matn=np.array(cols[8], int),
                  building=np.array(cols[9], int))


def _mesh_edges(scene: Scene, terrain: bool = True, tol: float = 1e-4) -> list:
    """Diffracting edges of the static triangle meshes (2.9): edges shared by
    two triangles that meet at a convex angle, and free edges (screens, n = 2).
    Face normals follow the triangles' winding (outward for closed meshes, as
    in Sionna RT); edges on the ground plane are left out, and with
    ``terrain=False`` those of the terrain (8.0). The rim of the terrain is where
    the map ends, not an edge of the ground: it does not diffract."""
    blocks = [b for b in scene._blocks if b["building"] < 0 and (terrain or not b.get("terrain"))]
    if not blocks:
        return []
    tris = np.concatenate([b["tris"] for b in blocks])
    mats = np.concatenate([b["mats"] for b in blocks])
    of_terrain = np.concatenate([np.full(len(b["tris"]), bool(b.get("terrain"))) for b in blocks])
    q = np.round(tris.reshape(-1, 3) / tol).astype(np.int64)
    _, vid = np.unique(q, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    V = tris.reshape(-1, 3)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    good = ln > 1e-12
    _, once = np.unique(np.sort(vid, axis=1), axis=0, return_index=True)
    good &= np.isin(np.arange(len(tris)), once)                       # a triangle that is there twice counts once
    nrm = nrm / np.maximum(ln, 1e-300)[:, None]
    # directed edges (a -> b) of every triangle
    T = np.repeat(np.arange(len(tris)), 3)
    k = np.tile([0, 1, 2], len(tris))
    a = vid[T, k]
    b = vid[T, (k + 1) % 3]
    other = (k + 2) % 3
    keep = good[T] & (a != b)
    T, k, a, b, other = T[keep], k[keep], a[keep], b[keep], other[keep]
    key = np.stack([np.minimum(a, b), np.maximum(a, b)], 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    start = np.r_[0, np.cumsum(cnt)]
    # connected parts: a closed part whose triangles wind inwards (negative volume) is flipped;
    # an open part keeps the winding and its edges are taken as convex (as Sionna RT does)
    parent = np.arange(len(tris))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for g in np.nonzero(cnt == 2)[0]:
        i0, i1 = T[order[start[g]]], T[order[start[g] + 1]]
        r0, r1 = find(i0), find(i1)
        if r0 != r1:
            parent[r1] = r0
    comp = np.array([find(i) for i in range(len(tris))])
    open_tri = np.zeros(len(tris), bool)
    open_tri[T[np.isin(inv, np.nonzero(cnt != 2)[0])]] = True
    vol = np.einsum("ti,ti->t", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])) / 6.0
    comp_ids, comp_inv = np.unique(comp, return_inverse=True)
    comp_vol = np.bincount(comp_inv, weights=vol)
    comp_open = np.bincount(comp_inv, weights=open_tri.astype(float)) > 0
    flip = (~comp_open[comp_inv]) & (comp_vol[comp_inv] < 0)
    nrm[flip] *= -1
    is_open = comp_open[comp_inv]
    gz = scene.ground_z if getattr(scene, "ground_plane", True) else None
    rows = []
    pos = {}
    for g in range(len(cnt)):
        if cnt[g] > 2:
            continue                                      # non-manifold edge: leave it out
        idx = order[start[g]:start[g + 1]]
        t0_, k0 = T[idx[0]], k[idx[0]]
        p0 = tris[t0_, k0]
        p1 = tris[t0_, (k0 + 1) % 3]
        ev = p1 - p0
        L = float(np.linalg.norm(ev))
        if L < 1e-6:
            continue
        e = ev / L
        if gz is not None and abs(p0[2] - gz) < 0.05 and abs(p1[2] - gz) < 0.05:
            continue
        def inward(ti, ki):
            w = tris[ti, (ki + 2) % 3] - tris[ti, ki]
            w = w - (w @ e) * e
            return w / max(np.linalg.norm(w), 1e-300)
        ta = inward(t0_, k0)
        na = nrm[t0_]
        if cnt[g] == 1:
            if of_terrain[t0_]:
                continue
            out = -ta
            rows.append((p0, e, L, 2.0, ta, na, out, int(mats[t0_]), int(mats[t0_]), -1))
            continue
        t1_, k1 = T[idx[1]], k[idx[1]]
        tb = inward(t1_, k1)
        nb = nrm[t1_]
        # consistent winding: the shared edge runs in opposite directions in the two faces
        same_dir = vid[t1_, k1] == vid[t0_, k0]
        if same_dir:
            nb = -nb
        c = float(np.clip(ta @ tb, -1.0, 1.0))
        alpha = math.acos(c)                               # interior angle between the faces
        if alpha > np.pi - 1e-3:                           # flat
            continue
        if is_open[t0_]:                                    # unknown inside: take the convex side
            if na @ tb > 0:
                na = -na
            if nb @ ta > 0:
                nb = -nb
        elif na @ tb >= -1e-9:                              # concave
            continue
        bis = -(ta + tb)
        bis = bis / max(np.linalg.norm(bis), 1e-12)
        fa = (ta, na, int(mats[t0_]))
        fb = (tb, nb, int(mats[t1_]))
        # label the faces as the buildings' prisms do: face 0 is the roof of a roof edge; along the
        # edge direction e, n0 x t0 points backwards (-e); vertical edges point up
        if abs(e[2]) > 0.99:
            if e[2] < 0:
                p0, e = p0 + L * e, -e
            f0, fn = (fa, fb) if np.cross(fa[1], fa[0]) @ e < 0 else (fb, fa)
        else:
            f0, fn = (fa, fb) if abs(fa[1][2]) >= abs(fb[1][2]) else (fb, fa)
            e_new = -np.cross(f0[1], f0[0])
            e_new = e_new / max(np.linalg.norm(e_new), 1e-12)
            if e_new @ e < 0:
                p0 = p0 + L * e
            e = e_new
        rows.append((p0, e, L, (2 * np.pi - alpha) / np.pi, f0[0], f0[1], bis, f0[2], fn[2], -1))
    return rows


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
        if N == 0 or not self.scene._all_blocks():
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
# Doppler of moving scenes (2.6)
# --------------------------------------------------------------------------- #

def _on_triangles(Q, T, tol: float = 2e-3) -> np.ndarray:
    """True where points ``Q (M, 3)`` lie on any triangle of ``T (K, 3, 3)`` (edges included)."""
    if not len(Q) or not len(T):
        return np.zeros(len(Q), bool)
    lo, hi = T.reshape(-1, 3).min(0) - tol, T.reshape(-1, 3).max(0) + tol
    hit = np.zeros(len(Q), bool)
    cand = np.nonzero(np.all((Q >= lo) & (Q <= hi), axis=1))[0]
    if not len(cand):
        return hit
    q = Q[cand][:, None]                                   # (m, 1, 3)
    a, b, c = T[:, 0][None], T[:, 1][None], T[:, 2][None]
    ab, ac, ap = b - a, c - a, q - a
    n = np.cross(ab, ac)
    nn = np.linalg.norm(n, axis=-1)
    dist = np.abs(np.einsum("mkj,mkj->mk", ap, n)) / np.maximum(nn, 1e-15)
    d00, d01, d11 = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    d20, d21 = (ap * ab).sum(-1), (ap * ac).sum(-1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    u = 1 - v - w
    # barycentric tolerance in metres along the triangle's size
    s = tol / np.sqrt(np.maximum(np.maximum(d00, d11), 1e-30))
    on = (dist <= tol) & (u >= -s) & (v >= -s) & (w >= -s)
    hit[cand] = on.any(1)
    return hit


def path_doppler(tx, points, interactions, dod, doa, valid, fc, tx_velocity, rx_velocity, objects,
                 point_velocity=None) -> np.ndarray:
    """Doppler shift ``(N, P)`` in Hz of ray-traced paths.

    The path length ``L`` changes at ``dL/dt = -v_tx . s_0 + v_rx . s_K +
    sum_i v_i . (s_{i-1} - s_i)``, with ``s_i`` the unit direction of segment
    ``i`` (``s_0 = dod``, ``s_K = -doa``) and ``v_i`` the velocity of the
    material point of interaction ``i`` (zero on static geometry). The shift is
    ``-dL/dt / lambda``. Because each path is stationary in its interaction
    points (Fermat), the sliding of a reflection point along a moving face or a
    diffraction point along a moving edge adds nothing to first order, so this
    holds for reflection, diffraction and scattering alike; refraction keeps
    the direction and adds nothing either.

    ``point_velocity (N, P, D, 3)``: velocities of the interaction points when
    the caller knows them; otherwise they are looked up in ``objects``.
    """
    lam = wavelength(fc)
    N, P = valid.shape
    if N == 0 or P == 0:
        return np.zeros((N, P))
    vr = np.broadcast_to(np.asarray(rx_velocity, float), (N, 3))
    f = (dod @ np.asarray(tx_velocity, float)) + np.einsum("npj,nj->np", doa, vr)   # v_tx.s0 - v_rx.sK
    moving = [o for o in objects if o.moving] if point_velocity is None else [None]
    if moving and points is not None and points.shape[2]:
        D = points.shape[2]
        inter = interactions if interactions is not None else (np.isfinite(points[..., 0]).astype(int))
        has = (inter > 0) & valid[..., None]
        V = np.zeros(points.shape) if point_velocity is None else np.asarray(point_velocity, float)
        if point_velocity is None and has.any():
            idx = np.nonzero(has)
            Q = points[idx]
            vq = np.zeros(Q.shape)
            free = np.ones(len(Q), bool)
            for o in moving:
                on = free & (o.holds(Q) if hasattr(o, "holds") else _on_triangles(Q, o.world_triangles()))
                if on.any():
                    vq[on] = o.point_velocity(Q[on])
                    free &= ~on
            V[idx] = vq
        if np.any(V):
            # segment directions: s_0 = dod, s_i = unit(p_{i+1} - p_i), s_K = -doa
            K = has.sum(-1)
            S = np.zeros((N, P, D + 1, 3))
            S[:, :, 0] = dod
            for i in range(1, D + 1):
                last = K == i                                  # segment i ends at the receiver
                if i < D:
                    d = points[:, :, i] - points[:, :, i - 1]
                    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-15)
                    S[:, :, i] = np.where(np.isfinite(d), d, 0.0)
                S[:, :, i] = np.where(last[..., None], -doa, S[:, :, i])
            for i in range(D):
                term = np.einsum("npj,npj->np", V[:, :, i], S[:, :, i + 1] - S[:, :, i])
                f = f + np.where(has[:, :, i], term, 0.0)
    return np.where(valid, f / lam, 0.0)


def _worn(q) -> list:
    """(7.7) ``[(row, antenna), ...]`` of the antennas among the positions ``q`` that a body wears (:class:`~propagon.onbody.Worn`)."""
    items = [q] if hasattr(q, "pose") else q if isinstance(q, (list, tuple)) else ()
    return [(i, w) for i, w in enumerate(items) if hasattr(w, "pose")]


def _moved(q, x, v, t):
    """(7.7) The antennas ``q`` after ``t`` seconds: positions ``x`` move with the velocities ``v``, worn ones follow their body."""
    on = dict(_worn(q))
    return x + v * t if not on else q if hasattr(q, "pose") else [on.get(i, x[i] + v[i] * t) for i in range(len(x))]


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
    interactions : ``(N, P, D)`` (2.5) type of each interaction point: 0 none,
        1 specular reflection, 2 edge diffraction, 3 diffuse scattering. The
        matching ``faces`` entry is a face id, an edge id or -1 (tile).
    transmissions : ``(N, P)`` (2.5) walls the path passes through.
    doppler : ``(N, P)`` (2.6) Doppler shift in Hz from the velocities of the
        transmitter, the receivers and every moving object the path touches
        (zero when nothing moves).
    tx_velocity, rx_velocity : (2.6) ``(3,)`` and ``(N, 3)`` m/s used for ``doppler``.
    tiles : (2.8) ``(N, P, D)`` scattering tile of every scattering interaction
        (index into the tracer's tiles, -1 elsewhere).
    crossings : (2.8) ``(N, P, D + 1, T)`` walls (face ids, -1 padded) each
        segment passes through, in order (refraction).
    scatter_phase : (2.8) ``(N, P, 2)`` random unit phases of the co- and
        cross-polarized scattered field (1 for other paths). With ``tiles_per_user``
        they also carry the square root of each drawn path's weight.
    sway : (7.5) ``(N, P)`` part of ``doppler`` that comes from moving leaves,
        branches and drops (Hz), ``None`` without volumes.
    tx_axes, rx_axes : (7.7) ``(3, 3)`` and ``(N, 3, 3)`` turns of antennas that
        people wear or hold; :meth:`to_channel` uses them unless told otherwise.
    ``tiles``, ``crossings`` and ``scatter_phase`` let :mod:`propagon.difftrace` rebuild every path exactly.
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
    interactions: np.ndarray | None = None
    transmissions: np.ndarray | None = None
    doppler: np.ndarray | None = None
    tx_velocity: np.ndarray | None = None
    rx_velocity: np.ndarray | None = None
    tiles: np.ndarray | None = None
    crossings: np.ndarray | None = None
    scatter_phase: np.ndarray | None = None
    sway: np.ndarray | None = None
    tx_axes: np.ndarray | None = None
    rx_axes: np.ndarray | None = None

    def _turns(self, i, tx_orientation, rx_orientation) -> tuple:
        """Orientations of both antennas for receiver ``i``: as given, as worn, or along the axes of the scene."""
        still = (0.0, 0.0, 0.0)
        a = tx_orientation if tx_orientation is not None else still if self.tx_axes is None else self.tx_axes
        return a, rx_orientation if rx_orientation is not None else still if self.rx_axes is None else self.rx_axes[i]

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

    def gain_interval(self, error, level: float = 0.95, tx_pol: str = "V") -> tuple:
        """``(low, high)`` in dB per receiver: the real path gain lies between with probability ``level``, if the ray
        tracer errs here as ``error`` says (a :class:`~propagon.uncertainty.ModelError`, from a comparison with
        measurements in a similar place). Around :meth:`gain_db` without ``coherent``, the average over small movements.
        A receiver without paths stays at ``-inf``: an error in dB says nothing about it."""
        lo, hi = error.band(self.los(), level)
        g = self.gain_db(tx_pol)
        return g + lo, g + hi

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

    def to_channel(self, tx_array=None, rx_array=None, tx_orientation=None, rx_orientation=None, rx_index=None, times=None) -> list:
        """One :class:`~propagon.Channel` per receiver (or for ``rx_index``),
        coefficients ``(1, n_rx_ports, n_tx_ports, P)`` with the antenna field
        patterns, array phases, the path polarization matrices and the carrier
        phase exp(-j 2 pi fc tau) of each path (``a`` itself excludes it); absolute
        delays.

        ``tx_orientation``, ``rx_orientation``: ``(bearing, downtilt, slant)`` in degrees or a rotation matrix, by
        default along the axes of the scene, for antennas that people wear or hold (7.7) as they wear them.

        ``times`` (2.6, seconds) gives ``T`` snapshots around this trace: each
        path keeps its geometry and turns by its Doppler shift,
        ``exp(j 2 pi f_D t)``, and its delay becomes ``tau - f_D t / fc``. This is
        exact to first order over short times (a fraction of a metre of motion);
        for longer runs re-trace with :meth:`RayTracer.trace_series`."""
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
            turn_t, turn_r = self._turns(i, tx_orientation, rx_orientation)
            Ft_t, Ft_p = tx_array.field_gcs(dod, turn_t)                  # (P, S)
            Fr_t, Fr_p = rx_array.field_gcs(doa, turn_r)                  # (P, U)
            ph_t = np.exp(1j * k * dod @ tx_array.positions_gcs(turn_t).T)
            ph_r = np.exp(1j * k * doa @ rx_array.positions_gcs(turn_r).T)
            G = (Fr_t[:, :, None] * (A[:, 0, 0, None, None] * Ft_t[:, None] + A[:, 0, 1, None, None] * Ft_p[:, None])
                 + Fr_p[:, :, None] * (A[:, 1, 0, None, None] * Ft_t[:, None] + A[:, 1, 1, None, None] * Ft_p[:, None]))
            G = G * ph_r[:, :, None] * ph_t[:, None, :]
            G = G * np.exp(-2j * np.pi * self.fc * self.delay[i, v])[:, None, None]   # carrier phase
            coeff = np.transpose(G, (1, 2, 0))[None]                     # (1, U, S, P)
            tt = np.zeros(1) if times is None else np.atleast_1d(np.asarray(times, float))
            fd = self.doppler[i, v] if self.doppler is not None else np.zeros(int(v.sum()))
            if times is not None:
                coeff = coeff * np.exp(2j * np.pi * fd[None, :] * tt[:, None])[:, None, None, :]
            delays_t = self.delay[i, v][None] - fd[None, :] * tt[:, None] / self.fc
            vr = self.rx_velocity[i] if self.rx_velocity is not None else np.zeros(3)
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
            info["doppler"] = fd.copy()
            out.append(Channel(coeff=coeff, delays=delays_t, fc=self.fc, times=tt.copy(),
                               rx_positions=self.rx[i][None] + tt[:, None] * vr, tx_position=self.tx.copy(),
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


def _select(rec, m):
    """Sub-record of the paths where ``m`` is True (None when empty)."""
    if not np.any(m):
        return None
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in rec.items()}


def _te_basis(ki, nn):
    """Unit TE vector ``ki x n`` (any normal direction when ``ki`` is along ``n``)."""
    es = np.cross(ki, nn)
    ns = np.linalg.norm(es, axis=1)
    fallback = np.cross(nn, np.where(np.abs(nn[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    return np.where(ns[:, None] > 1e-9, es / np.maximum(ns, 1e-15)[:, None], _unit(fallback))


def _reflect_field(M, ki, kr, nn, te, tm):
    """Field vectors ``M (S, 3, 2)`` on a ray ``ki`` after a reflection into ``kr``
    on a surface with normal ``nn``, with TE and TM coefficients ``te, tm``."""
    es = _te_basis(ki, nn)
    pi_ = np.cross(es, ki)
    pr_ = np.cross(es, kr)
    Ms = np.einsum("si,sic->sc", es, M)
    Mp = np.einsum("si,sic->sc", pi_, M)
    return te[:, None, None] * es[:, :, None] * Ms[:, None, :] + tm[:, None, None] * pr_[:, :, None] * Mp[:, None, :]


def _transmit_field(M, k, nn, tte, ttm):
    """Field vectors after passing straight through a slab with normal ``nn``
    (thin-slab refraction: the direction ``k`` does not change)."""
    return _reflect_field(M, k, k, nn, tte, ttm)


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
        incident power density. 400 leave users deep in shadow with too little
        scattered power; use several thousand when they matter (docs/model.md).
        With ``tiles_per_user``, only paths that also reflect (``mixed``) use them.
    tiles_per_user : draw this many tiles at random for each receiver among all the tiles
        the transmitter lights, instead of keeping ``max_tiles`` for all receivers. A tile is
        drawn the more often the more power a quick estimate gives it at that receiver, and each
        drawn path is weighted so that the expected scattered power is that of all lit tiles.
        The draw of a link depends only on the positions of its two ends and ``seed``: a link
        gets the same tiles at every carrier, in every run and whichever receivers are traced with it.
        400 keep users out of sight within 1 dB of all lit tiles on most links (docs/model.md).
    engine : ``"bvh"`` (default, 2.4: bounding volume hierarchy on the compute
        backend) or ``"brute"`` (2.3: every segment against every building box).
        Both give the same paths; ``"bvh"`` is faster, the more so the larger the
        scene. With the BVH, ``n_rays`` in the millions is practical on a GPU.
    refraction : (2.5) let line-of-sight and reflected paths pass through walls
        and roofs. Each crossing is a thin slab of the wall's material
        (``Material.thickness`` or ``layers``, ITU-R P.2040 slab transmission,
        TE and TM, the direction does not change). Receivers inside buildings
        then get paths too. Replaces the ``penetration`` loss model. In towns
        of more than about 60 houses, ``n_rays=200000`` finds almost all paths
        with two reflections behind walls; with the default, about 3 % of the
        links into a house lack more than 1 dB.
    max_transmissions : walls a path may cross in total (default 2: one
        building, in and out).
    mixed : (2.5) add paths that combine one edge diffraction or one diffuse
        scattering with a specular reflection before and/or after it (R-D, D-R,
        R-D-R, R-S, S-R, R-S-R), within ``max_depth`` interactions.
    diffraction_lit_region : (2.5) keep diffracted paths in the lit region of
        an edge (where the direct or reflected wave also arrives). ``False``
        keeps only diffraction into the shadow, as many ray tracers do.
    scattering_box : ``(x0, y0, x1, y1)`` in metres: only tiles inside scatter. Saves time in a scene that
        reaches far beyond its receivers, as for satellites (:mod:`propagon.atlas.sky`).
    scattering_pattern : (2.5) ``"lambertian"`` (default), ``"directive"``,
        ``"backscattering"``, a :mod:`propagon.scattering` pattern, or a dict
        ``{material name: pattern}``.
    scattering_xpd : (2.5) share ``K_x`` of the scattered power that goes into
        the cross polarization (0 keeps the polarization).
    mixed_rays, mixed_band : (2.5) rays per fan (over the sphere) and azimuths of
        the low-elevation band used to find the faces of mixed paths in larger scenes.
    volume_rays, volume_walks : (7.5) rays per receiver and random walks for the waves that trees,
        forests and weather scatter.
    body_rays : (7.7) rays that bend around a person or another body per path, at most; the rest joins the strongest.
        0 keeps the direction of the straight path and gives their sum, which is faster.
    terrain_waves : (8.0) solve the wave equation over the terrain of the scene
        (:class:`~propagon.fullwave.TerrainWave`) instead of using rays that hills reflect and that bend over
        their crests. Rays that meet buildings or other things stay. ``True``, or a dict of the options of
        :func:`propagon.fullwave.landscape.over_terrain`.
    scattering_depth : the most contacts of a scattered path, 1 to 6. With 3, paths with two and three contacts join those that
        scatter once: mirror reflections and scatterings in any order (:mod:`propagon.bounces`). They light the streets
        that no wall in sight of the transmitter reaches. The number of mirror reflections alone stays ``max_depth``.
    scattering_rays, scattering_paths : how these paths are found: rays from the transmitter and from each receiver, and the
        number of paths drawn for each receiver. More of them make the result vary less with the ``seed``.
    roof_waves : add the wave that bends over two or more roofs on the straight way to each receiver, and let roofs just below
        the way over a single edge weaken it (:mod:`propagon.rooftops`).
    """

    def __init__(self, scene: Scene, max_depth: int = 2, los: bool = True, reflection: bool = True,
                 diffraction: bool = True, penetration: bool = False, ground: bool = True,
                 n_rays: int = 20000, roughness=0.0, max_edge_distance: float = np.inf,
                 scattering: bool = False, scattering_coefficient=0.4, tile_size: float = 4.0,
                 max_tiles: int = 400, seed: int = 0, wall_model: str = "half-space",
                 engine: str = "bvh", refraction: bool = False, max_transmissions: int = 2,
                 mixed: bool = False, diffraction_lit_region: bool = True,
                 scattering_pattern="lambertian", scattering_xpd: float = 0.0, mixed_rays: int = 96,
                 mixed_band: int = 360, volume_rays: int = 48, volume_walks: int = 4000, body_rays: int = 6,
                 terrain_waves=False, tiles_per_user: int | None = None, scattering_box=None, roof_waves: bool = False,
                 scattering_depth: int = 1, scattering_rays=(400_000, 1000), scattering_paths: int = 64):
        if not 0 <= max_depth <= 3:
            raise ValueError("max_depth must be between 0 and 3")
        self.scene = scene
        self.max_depth = int(max_depth)
        self.use_los, self.use_reflection = los, reflection and max_depth > 0
        self.use_diffraction, self.use_penetration = diffraction, penetration
        self.use_ground = ground and getattr(scene, "ground_plane", True) and getattr(scene, "terrain", None) is None   # terrain replaces the plane
        self.n_rays = int(n_rays)
        self.roughness = roughness
        self.max_edge_distance = float(max_edge_distance)
        self.use_scattering = scattering
        self.scattering_coefficient = scattering_coefficient
        self.tile_size, self.max_tiles, self.seed = float(tile_size), int(max_tiles), seed
        if tiles_per_user is not None and int(tiles_per_user) < 1:
            raise ValueError("tiles_per_user is a whole number of at least 1, or None")
        self.tiles_per_user = None if tiles_per_user is None else int(tiles_per_user)
        self.scattering_box = None if scattering_box is None else [float(v) for v in scattering_box]
        if self.scattering_box is not None and len(self.scattering_box) != 4:
            raise ValueError("scattering_box is (x0, y0, x1, y1) in metres, or None")
        if wall_model not in ("half-space", "slab"):
            raise ValueError("wall_model is 'half-space' or 'slab'")
        self.wall_model = wall_model
        magnetic = [m.name for m in (*scene.materials, scene.ground_material) if m.permeability != 1.0]
        if magnetic:
            import warnings
            warnings.warn(f"rays treat {', '.join(magnetic)} as not magnetic: permeability counts only in "
                          "Material.transmission_loss_db", stacklevel=2)
        if engine not in ("bvh", "brute"):
            raise ValueError("engine is 'bvh' or 'brute'")
        self.engine = engine
        # 8.0 waves over terrain; the slices already solved are kept
        self.terrain_waves = (dict(terrain_waves) if isinstance(terrain_waves, dict) else dict() if terrain_waves else None) \
            if getattr(scene, "terrain", None) is not None else None
        # scattered paths with several contacts
        self.scattering_depth, self.scattering_rays, self.scattering_paths = int(scattering_depth), tuple(int(v) for v in scattering_rays), int(scattering_paths)
        if not 1 <= self.scattering_depth <= 6 or len(self.scattering_rays) != 2 or min(*self.scattering_rays, self.scattering_paths) < 1:
            raise ValueError("scattering_depth is 1 to 6, scattering_rays two whole numbers (from the transmitter, from each receiver), "
                             "scattering_paths at least 1")
        self._geometry()
        # 2.5 interaction physics
        self.use_refraction = bool(refraction)
        self.max_transmissions = int(max_transmissions)
        self.use_mixed = bool(mixed)
        self.mixed_rays = int(mixed_rays)
        self.mixed_band = int(mixed_band)
        self.diffraction_lit_region = bool(diffraction_lit_region)
        from .scattering import get_pattern
        if isinstance(scattering_pattern, dict):
            self.scattering_pattern = {k: get_pattern(v) for k, v in scattering_pattern.items()}
        else:
            self.scattering_pattern = get_pattern(scattering_pattern)
        if not 0.0 <= scattering_xpd <= 1.0:
            raise ValueError("scattering_xpd is in [0, 1]")
        self.scattering_xpd = float(scattering_xpd)
        # 7.5 volumes: trees, forests, weather
        self.volume_rays, self.volume_walks = int(volume_rays), int(volume_walks)
        # 7.7 people and other bodies
        self.body_rays = int(body_rays)
        # waves over two or more roof edges
        self.roof_waves = bool(roof_waves)
        # 7.6 bands: the band of trace_band and the answers kept between its frequencies
        self._memo = self._band = None
        self._edge_id_of = None                                # ids of edges that lie on top of each other

    _kfaces = _face_size = None                                # what _kernel_arrays and _tris_per_face keep, with the faces they belong to

    # ------------------------------------------------------------------ #
    def _geometry(self):
        """(Re)build faces, edges and the BVH from the scene (2.6: called again
        when the scene was edited or its objects moved)."""
        scene = self.scene
        self.faces = _build_faces(scene)
        self.edges = _build_edges(scene, self.terrain_waves is None)
        self._side = None
        self.tris = scene.triangles()[0]
        self.blocker = _Blocker(scene)
        self.bvh = BVH(self.tris) if self.engine == "bvh" else None
        self._hills = None
        blocks = scene._all_blocks()
        ground = np.concatenate([np.full(len(b["tris"]), bool(b.get("terrain"))) for b in blocks]) if blocks else np.zeros(0, bool)
        self._ground_face = np.zeros(len(self.faces.normal), bool)               # faces that belong to the terrain
        self._ground_face[self.faces.tri_face[ground]] = True
        if self.terrain_waves is not None:
            from .fullwave.landscape import Hills
            self._hills = Hills(self.tris[~ground])
        elif getattr(scene, "terrain", None) is not None and not getattr(scene, "terrain_mesh", True):
            raise ValueError("this scene has a terrain without triangles: use RayTracer(scene, terrain_waves=True)")
        self._edge_fan_cache = None
        self._tile_cache = None
        self._cover_cache = None                               # tiles that lie on another surface, all of them (tiles_per_user)
        self._coplanar = None                                  # pairs of faces that can lie on top of each other
        self._bounce_cache = None                              # scattering_depth: surfaces and rays of the last transmitters
        self._lit_cache = {}                                   # all lit tiles of the last transmitters (tiles_per_user)
        self._sides = {}
        self._scene_version = scene.version

    def update(self):
        """Pick up scene edits now (tracing does it automatically)."""
        if self.scene.version != self._scene_version:
            self._geometry()

    # ------------------------------------------------------------------ #
    def _blocked(self, a, b, margin: float = 1e-3):
        """Any-hit test of segments on the active backend (BVH or brute force)."""
        if self._memo is not None:
            return self._memo("blocked", self._ask_blocked, np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float)), margin)
        return self._ask_blocked(a, b, margin)

    def _keep(self, name, ask, *args):
        """``ask(*args)``, kept between the frequencies of a trace while there is a memo."""
        return ask(*args) if self._memo is None else self._memo(name, ask, *args)

    _SEGMENTS_AT_ONCE = 40_000                                 # visibility tests in pieces: all lit tiles of a city at once need gigabytes

    def _ask_blocked(self, a, b, margin):
        a = np.atleast_2d(np.asarray(a, float))
        b = np.atleast_2d(np.asarray(b, float))
        if len(a) == 0 or len(b) == 0:
            return np.zeros(max(len(a), len(b)) if min(len(a), len(b)) else 0, bool)
        ask = (lambda x, y: self.bvh.any_hit(x, y, margin)) if self.bvh is not None else \
            (lambda x, y: self.blocker.blocked(x, y, margin))
        n = self._SEGMENTS_AT_ONCE
        if max(len(a), len(b)) <= n:
            return ask(a, b)
        a, b = np.broadcast_arrays(a, b)
        return np.concatenate([np.asarray(ask(a[i:i + n], b[i:i + n]), bool) for i in range(0, len(a), n)])

    def _cast(self, o, d, t_max=None):
        """Closest hit ``(t, triangle)`` of rays (unit directions) closer than ``t_max``."""
        if self._memo is not None:
            return self._memo("cast", self._ask_cast, np.asarray(o, float), np.asarray(d, float), t_max)
        return self._ask_cast(o, d, t_max)

    def _ask_cast(self, o, d, t_max):
        if self.bvh is not None:
            return self.bvh.closest_hit(o, d, t_max=t_max)
        return self.scene.cast(o, d, t_max=t_max)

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
        if _kernels_on():
            from . import kernels
            with kernels.threads_for(len(f)):
                return kernels.inside_face_kernel(np.ascontiguousarray(f, np.int64), np.ascontiguousarray(P, float), *self._kernel_arrays()[0][2:], GROUND)
        fc_ = f[cand]
        Pc = P[cand]
        box = np.all((Pc >= self.faces.lo[fc_] - 1e-4) & (Pc <= self.faces.hi[fc_] + 1e-4), axis=1)
        cand, fc_, Pc = cand[box], fc_[box], Pc[box]
        if not len(cand):
            return ok
        # one row per triangle of each face: a face of a round or cut roof can have a hundred times as many as most
        count = self._tris_per_face()[fc_]
        i = np.repeat(np.arange(len(cand)), count)
        T = self.tris[self.faces.tri[fc_[i], np.arange(len(i)) - np.repeat(np.cumsum(count) - count, count)]]
        v0, v1, v2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        w = Pc[i] - v0
        d00 = (v1 * v1).sum(-1)
        d01 = (v1 * v2).sum(-1)
        d11 = (v2 * v2).sum(-1)
        d20 = (w * v1).sum(-1)
        d21 = (w * v2).sum(-1)
        den = d00 * d11 - d01 ** 2
        tol = -1e-6
        with np.errstate(divide="ignore", invalid="ignore"):       # flat triangles (den 0) are left out below
            v = (d11 * d20 - d01 * d21) / den
            u = (d00 * d21 - d01 * d20) / den
            inside = (v >= tol) & (u >= tol) & (u + v <= 1 - tol) & (np.abs(den) > 1e-18)
        ok[cand[i[inside]]] = True
        return ok

    def _tris_per_face(self):
        if self._face_size is None or self._face_size[0] is not self.faces:
            self._face_size = (self.faces, (self.faces.tri >= 0).sum(1))
        return self._face_size[1]

    def _kernel_arrays(self):
        """Faces and edges as the compiled kernels read them, kept until the scene changes."""
        F, E = self.faces, self.edges
        if self._kfaces is None or self._kfaces[0] is not F or self._kfaces[1] is not E:
            self._kfaces = (F, E, (*_contiguous(F.normal, F.offset, F.lo, F.hi), np.ascontiguousarray(F.tri, np.int64), *_contiguous(self.tris)),
                            _contiguous(E.p0, E.e, E.length, E.n0, E.t0, E.n))
        return self._kfaces[2:]

    # ------------------------------------------------------------------ #
    def _reflection_sequences(self, tx):
        """Candidate face sequences of order >= 2 from a shoot-and-bounce launch."""
        tx = np.asarray(tx, float).reshape(1, 3)
        return self._launch(tx)[0] if self._memo is None else self._memo("launch", self._launch, tx)[0]

    def _launch(self, txs):
        """Face sequences (order >= 2) that a wave may take from every transmitter
        in ``txs (M, 3)``, one set per transmitter: the faces that ``n_rays`` rays
        hit one after the other. With ``refraction`` the rays also go on behind up
        to ``max_transmissions`` walls (8.0). In small scenes (up to ``ALL_PAIRS``
        pairs of faces) every pair in reach joins them, which without ``refraction``
        starts at a face in sight (8.0)."""
        M = len(txs)
        out = [set() for _ in range(M)]
        if self.max_depth < 2 or M == 0:
            return out
        txs = np.asarray(txs, float)
        walls = self.max_transmissions if self.use_refraction else 0
        small = (len(self.faces.normal) + 1) ** 2 <= ALL_PAIRS
        first = [set() for _ in range(M)]
        if self.n_rays > 0 and not (small and self.use_refraction and self.max_depth == 2):
            some = M if not walls else 8                              # rays multiply behind walls: fewer transmitters at once
            for m0 in range(0, M, some):
                for i, seq in self._bounce(txs[m0:m0 + some], walls):
                    (out if len(seq) > 1 else first)[m0 + i].add(seq)
        if small:
            for i, tx in enumerate(txs):
                seen = None if self.use_refraction else self._centres_seen(tx[None])[0] | {q[0] for q in first[i]}
                out[i].update(map(tuple, self._pairs_in_reach(tx, seen).tolist()))
        return out

    def _bounce(self, txs, walls: int):
        """Yields ``(transmitter, faces)`` for every sequence of up to
        ``max_depth`` faces that reflects one of ``n_rays`` rays, which cross up to
        ``walls`` walls. All rays of all transmitters share each closest-hit query,
        the step that runs on the compute backend."""
        M, R = len(txs), self.n_rays
        src, o, d = np.repeat(np.arange(M), R), np.repeat(txs, R, 0), np.concatenate([self._launch_directions(tx, R) for tx in txs])
        hist, count, left = np.full((M * R, self.max_depth), NO_FACE), np.zeros(M * R, int), np.full(M * R, walls)
        while len(src):
            tg = np.full(len(src), np.inf)
            if self.use_ground:
                with np.errstate(divide="ignore", invalid="ignore"):
                    tg = (self.scene.ground_z - o[:, 2]) / d[:, 2]
                tg = np.where((tg > 1e-6) & np.isfinite(tg), tg, np.inf)
            # the ground hit bounds the search: boxes beyond it are skipped
            t, tri = self._cast(o, d, t_max=tg)
            face = np.where(tri >= 0, self.faces.tri_face[np.maximum(tri, 0)], NO_FACE) if len(self.faces.tri_face) else np.full(len(tri), NO_FACE)
            if self.use_ground:
                g = tg < t
                t, face = np.where(g, tg, t), np.where(g, GROUND, face)
            hit = np.isfinite(t)
            src, d, hist, count, left, face = (x[hit] for x in (src, d, hist, count, left, face))
            o = o[hit] + t[hit, None] * d
            on = (left > 0) & (face != GROUND)                        # these also go on behind the wall
            if on.any() and self._ground_face.any():
                on[on] = ~self._ground_face[face[on]]
            behind = [x[on] for x in (src, o, d, hist, count, left - 1)]
            hist[np.arange(len(hist)), count] = face
            count += 1
            row = src
            for x in hist.T:                                          # number the different rows, one column after the other
                _, at, row = np.unique(row * (len(self.faces.normal) - NO_FACE) + x - NO_FACE, return_index=True, return_inverse=True)
            for i, seq in zip(src[at].tolist(), hist[at].tolist()):
                yield i, tuple(x for x in seq if x != NO_FACE)
            n, _, _ = self._face_geom(face)
            go = count < self.max_depth
            bounced = [x[go] for x in (src, o, d - 2 * np.sum(d * n, 1, keepdims=True) * n, hist, count, left)]
            src, o, d, hist, count, left = (np.concatenate(x) for x in zip(behind, bounced))

    def _launch_directions(self, tx, n: int):
        """Directions of ``n`` rays launched from ``tx``: evenly over the sphere, or, from far outside the
        scene (a satellite, an aircraft), at points spread evenly over the box around its walls. Rays in all
        directions would pass the scene there, and reflections between two walls stay unseen."""
        F = self.faces
        walls = ~self._ground_face if len(F.normal) else np.zeros(0, bool)
        if walls.any():
            lo, hi = F.lo[walls].min(0), F.hi[walls].max(0)
            if np.linalg.norm(tx - 0.5 * (lo + hi)) > FAR * 0.5 * np.linalg.norm(hi - lo):
                q = np.mod(0.5 + np.arange(1, n + 1)[:, None] * _R3, 1.0)
                return _unit(lo + q * (hi - lo) - tx)
        return _fibonacci_sphere(n)

    def _pairs_in_reach(self, tx, first=None):
        """Pairs of faces ``(K, 2)`` that can reflect a wave of ``tx`` one after
        the other, as far as their boxes tell and whatever stands in between.
        ``first``: only pairs that start at these faces (default: at any)."""
        F = self.faces
        f = np.r_[[GROUND] * bool(self.use_ground), np.arange(len(F.normal))].astype(int)
        ball = np.linalg.norm(0.5 * (F.hi - F.lo), axis=1)
        mid, half = 0.5 * (F.lo + F.hi), 0.5 * (F.hi - F.lo)
        if self.use_ground:
            mid, half = np.r_[[[tx[0], tx[1], self.scene.ground_z]], mid], np.r_[[[1e6, 1e6, 0.0]], half]
            ball = np.r_[1.5e6, ball]
        a = np.arange(len(f)) if first is None else np.nonzero(np.isin(f, list(first)))[0]
        if not len(a) or len(f) < 2:
            return np.zeros((0, 2), int)
        n, off, _ = self._face_geom(f[a])
        height = n @ tx - off
        # the wave leaves the first face on the side of tx: the second one must reach over to this side
        ok = (np.sign(height)[:, None] * (n @ mid.T - off[:, None]) + np.abs(n) @ half.T > 1e-3) & (np.abs(height) > 1e-3)[:, None]
        # and lie in the cone from the mirror image of tx through the first face, not nearer than that face
        image = tx - 2 * height[:, None] * n
        u, v = mid[a] - image, mid[None] - image[:, None]
        du, dv = np.maximum(np.linalg.norm(u, axis=1), 1e-9), np.maximum(np.linalg.norm(v, axis=2), 1e-9)
        wide = [np.where(r >= x, np.pi, np.arcsin(np.minimum(r / x, 1.0))) for r, x in ((ball[a], du), (ball[None], dv))]
        apart = np.arccos(np.clip(np.einsum("ij,ikj->ik", u, v) / (du[:, None] * dv), -1.0, 1.0))
        ok &= (apart <= wide[0][:, None] + wide[1] + 1e-9) & (dv + ball >= (du - ball[a])[:, None]) & (f[a][:, None] != f)
        i, j = np.nonzero(ok)
        return np.c_[f[a[i]], f[j]]

    def _trace_sequence(self, tx, rx, seq, fc, rx_sel=None):
        """Image-method paths for one face sequence to every receiver."""
        return self._trace_sequences(tx, rx, np.array([seq], dtype=int).reshape(1, len(seq)), fc, rx_sel=rx_sel)

    def _trace_sequences(self, tx, rx, seqs, fc, rx_sel=None, max_pairs: int = 200_000):
        """Image-method paths for ``K`` face sequences of one order ``m`` (``seqs``
        is ``(K, m)``) to every receiver, all (sequence, receiver) pairs at once.

        A quick test in blocks of up to ``max_pairs`` finds the pairs whose last
        reflection falls in the box of the face, the exact geometry drops more of
        them, and one blockage query checks every segment of the paths left."""
        seqs = np.asarray(seqs, dtype=int)
        K, m = seqs.shape
        sel_all = np.arange(len(rx)) if rx_sel is None else np.asarray(rx_sel, dtype=int)
        if K == 0 or len(sel_all) == 0:
            return None
        n_f, off_f, mat_f = self._face_geom(seqs.ravel()) if m else (np.zeros((0, 3)), np.zeros(0), np.zeros(0, int))
        n_f, off_f, mat_f = n_f.reshape(K, m, 3), off_f.reshape(K, m), mat_f.reshape(K, m)
        pk, pr, chain, X = self._keep("bounces", self._sequence_points, np.asarray(tx, float), np.asarray(rx, float), seqs, sel_all, max_pairs)
        if not len(pk):
            return None
        X = X if X.size else None
        trans = None if X is None else (lambda M_, j_, k_: self._apply_transmissions(M_, X[:, j_], k_, fc))
        S = len(pk)
        seg = np.diff(chain, axis=1)
        lens = np.linalg.norm(seg, axis=-1)
        kdir = seg / lens[..., None]
        L = lens.sum(1)
        th, ph = angles_of(kdir[:, 0])
        M = np.stack([theta_hat(th, ph), phi_hat(ph)], -1)              # (S, 3, 2)
        k0_ = 2 * np.pi * fc / SPEED_OF_LIGHT
        mats = mat_f[pk]                                                # (S, m)
        if m:
            u_m, inv_m = np.unique(mats, return_inverse=True)
            inv_m = inv_m.reshape(mats.shape)
            eps_u, sig_u, scat_u = self._eps(u_m, fc), self._sigma(u_m), self._scat(u_m)
        for j in range(m):
            ki, kr = kdir[:, j], kdir[:, j + 1]
            if trans is not None:
                M = trans(M, j, kdir[:, j])
            nn = n_f[pk, j]
            cos_i = np.abs(np.sum(ki * nn, 1))
            mj = inv_m[:, j]
            te, tm = fresnel_coefficients(eps_u[mj], cos_i)
            if self.wall_model == "slab":
                from .materials import slab_coefficients
                for ui, mu in enumerate(u_m):
                    if mu < 0:
                        continue
                    w = mj == ui
                    if w.any():
                        te[w], tm[w], _, _ = slab_coefficients(self.scene.materials[mu], fc, cos_i[w])
            rough = np.exp(-2 * (k0_ * sig_u[mj] * cos_i) ** 2) * np.sqrt(1 - scat_u[mj] ** 2)
            te, tm = te * rough, tm * rough
            M = self._through_surfaces(M, ki, seqs[pk, j], fc, "reflected", rough, _reflect_field(M, ki, kr, nn, te, tm))
        if trans is not None:
            M = trans(M, m, kdir[:, m])
        doa = -kdir[:, -1]
        th_r, ph_r = angles_of(doa)
        Rb = np.stack([theta_hat(th_r, ph_r), phi_hat(ph_r)], 1)        # (S, 2, 3)
        A = np.einsum("sri,sic->src", Rb, M) * (wavelength(fc) / (4 * np.pi * L))[:, None, None]
        nt = np.zeros(S, int) if X is None else (X >= 0).sum((1, 2))
        kind = np.full(S, KIND_REFLECTION if m else KIND_LOS)
        if not m:
            kind[nt > 0] = KIND_PENETRATION
        return dict(rx=pr, a=A, delay=L / SPEED_OF_LIGHT, dod=kdir[:, 0], doa=doa,
                    kind=kind, order=np.full(S, m), points=chain[:, 1:-1], faces=seqs[pk],
                    inter=np.full((S, m), INTER_REFLECTION), ntrans=nt,
                    **({} if X is None else {"cross": X}))

    def _sequence_points(self, tx, rx, seqs, sel_all, max_pairs: int = 200_000):
        """The geometry of :meth:`_trace_sequences`, the same at every frequency: sequence, receiver
        and points (both ends included) of every free path, and the walls it crosses (empty: none)."""
        K, m = seqs.shape
        none = (np.zeros(0, int), np.zeros(0, int), np.zeros((0, m + 2, 3)), np.zeros(0, int))
        n_f, off_f, _ = self._face_geom(seqs.ravel()) if m else (np.zeros((0, 3)), np.zeros(0), None)
        n_f, off_f = n_f.reshape(K, m, 3), off_f.reshape(K, m)
        IM = np.empty((K, m + 1, 3))
        IM[:, 0] = tx
        for j in range(m):
            I = IM[:, j]
            IM[:, j + 1] = I - 2 * (np.sum(I * n_f[:, j], 1) - off_f[:, j])[:, None] * n_f[:, j]
        if m:
            step = max(1, (max_pairs if not _kernels_on() else 20 * max_pairs) // len(sel_all))
            pk, pr = (np.concatenate(x) for x in zip(*(self._toward_faces(k0, k0 + step, IM[:, m], n_f[:, -1], off_f[:, -1], seqs[:, -1], rx[sel_all])
                                                       for k0 in range(0, K, step))))
            pr = sel_all[pr]
        else:
            pk, pr = np.zeros(len(sel_all), int), sel_all
        target = rx[pr]
        pts = np.zeros((len(pk), m, 3))
        for j in range(m - 1, -1, -1):
            I = IM[pk, j + 1]
            nn = n_f[pk, j]
            dvec = target - I
            den = np.sum(dvec * nn, 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (off_f[pk, j] - np.sum(I * nn, 1)) / den
            ok = np.isfinite(t) & (t > 1e-9) & (t < 1 - 1e-9)
            P = I[ok] + t[ok, None] * dvec[ok]
            inside = self._inside_face(seqs[pk[ok], j], P)
            keep = np.nonzero(ok)[0][inside]
            pk, pr, pts, target = pk[keep], pr[keep], pts[keep], P[inside]
            pts[:, j] = target
            if not len(pk):
                break
        if not len(pk):
            return none
        chain = np.concatenate([np.repeat(tx[None, None], len(pk), 0), pts, rx[pr][:, None]], 1)
        # every segment free; reflection points must not hit the ground plane from below
        segblk = self._blocked(chain[:, :-1].reshape(-1, 3), chain[:, 1:].reshape(-1, 3)).reshape(len(pk), m + 1)
        X = None
        if self.use_refraction and segblk.any():
            # 2.5 refraction: a blocked segment survives when it crosses at most
            # max_transmissions walls in total; each crossing is a thin slab
            X, ok_t = self._crossings(chain[:, :-1], chain[:, 1:], segblk)
            blk = ~ok_t
        else:
            blk = segblk.any(1)
        above = np.all(chain[:, 1:-1, 2] >= self.scene.ground_z - 1e-6, axis=1)
        good = ~blk & above
        pk, pr, chain = pk[good], pr[good], chain[good]
        # restore the receiver-major order of the one-sequence tracer
        order = np.lexsort((pr, pk))
        pk, pr, chain = pk[order], pr[order], chain[order]
        if X is not None:
            X = X[good][order]
            if not (X >= 0).any():
                X = None
        return pk, pr, chain, none[3] if X is None else X

    def _toward_faces(self, k0, k1, image, n, off, faces, rx, margin: float = 1e-5):
        """Pairs ``(k, r)`` of the rows ``k0 <= k < k1`` where the line from the
        mirror image ``image[k]`` to ``rx[r]`` crosses the plane of ``faces[k]``
        between the two and inside the box of the face, ``margin`` metres wider."""
        image, n, off, f = image[k0:k1], n[k0:k1], off[k0:k1], faces[k0:k1]
        lo, hi = np.full((len(f), 3), -np.inf), np.full((len(f), 3), np.inf)
        w = f != GROUND
        lo[w], hi[w] = self.faces.lo[f[w]] - margin, self.faces.hi[f[w]] + margin
        if _kernels_on():
            from . import kernels
            with kernels.threads_for(len(f) * len(rx) // 10):
                k, r = np.nonzero(kernels.toward_faces_kernel(*_contiguous(image, n, off, lo, hi, rx)))
            return k + k0, r
        h = np.sum(image * n, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (off - h)[:, None] / (n @ rx.T - h[:, None])
            ok = (t > 0) & (t < 1)
            for x in range(3):
                p = image[:, x, None] + t * (rx[:, x] - image[:, x, None])
                ok &= (p >= lo[:, x, None]) & (p <= hi[:, x, None])
        k, r = np.nonzero(ok)
        return k + k0, r

    def _crossings(self, a, b, segblk):
        """Walls crossed by the blocked segments ``a -> b`` of ``P`` paths
        (``a, b (P, m+1, 3)``, ``segblk (P, m+1)``). Returns the crossed face ids
        ``(P, m+1, max_transmissions)`` (-1 padded, in order along each
        segment) and ``ok (P,)``: the path crosses at most ``max_transmissions``
        walls in total."""
        P, K = segblk.shape
        lim = self.max_transmissions
        X = np.full((P, K, max(lim, 1)), -1)
        ok = ~segblk.any(1)
        if lim <= 0:
            return X, ok
        pi, sj = np.nonzero(segblk)
        o = a[pi, sj].copy()
        e = b[pi, sj]
        d = e - o
        rem = np.linalg.norm(d, axis=1)
        u = d / np.maximum(rem, 1e-12)[:, None]
        cnt = np.zeros(len(pi), int)
        act = np.arange(len(pi))
        for r in range(lim + 1):
            if not len(act):
                break
            t, tri = self._cast(o[act], u[act], t_max=rem[act] - 1e-3)
            hit = (tri >= 0) & np.isfinite(t)
            act, t, tri = act[hit], t[hit], tri[hit]
            if r < lim and len(act):
                X[pi[act], sj[act], r] = self.faces.tri_face[tri]
            o[act] = o[act] + t[:, None] * u[act]
            rem[act] = rem[act] - t
            cnt[act] += 1
        tot = np.zeros(P, int)
        np.add.at(tot, pi, cnt)
        over = np.zeros(P, bool)
        over[pi[cnt > lim]] = True
        return X, (tot <= lim) & ~over

    def _apply_transmissions(self, M, Xj, k, fc):
        """Apply the slab transmission of every wall in ``Xj (S, R)`` (face ids,
        -1 none) to the field vectors ``M (S, 3, 2)`` travelling along ``k``."""
        from .materials import slab_coefficients
        for r in range(Xj.shape[1]):
            f = Xj[:, r]
            sel = np.nonzero(f >= 0)[0]
            if not len(sel):
                continue
            nn = self.faces.normal[f[sel]]
            cos_i = np.abs(np.sum(k[sel] * nn, 1))
            mat = self.faces.material[f[sel]]
            tte = np.zeros(len(sel), complex)
            ttm = np.zeros(len(sel), complex)
            for mu in np.unique(mat):
                w = mat == mu
                _, _, tte[w], ttm[w] = slab_coefficients(self.scene.materials[mu], fc, cos_i[w])
            M = M.astype(complex)
            M[sel] = self._through_surfaces(M[sel], k[sel], f[sel], fc, "transmitted", 1.0, _transmit_field(M[sel], k[sel], nn, tte, ttm))
        return M

    def _los(self, tx, rx, fc):
        free = ~self._blocked(np.repeat(tx[None], len(rx), 0), rx)
        above = rx[:, 2] >= self.scene.ground_z - 1e-6
        sel = np.nonzero((free | self.use_refraction) & above)[0]
        out = self._trace_sequence(tx, rx, (), fc, rx_sel=sel) if len(sel) else None
        if out is not None and not self.use_refraction:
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
        """The edges within ``max_edge_distance`` that ``tx`` can see some part of."""
        return self._keep("edges", self._find_lit_edges, np.asarray(tx, float))

    def _find_lit_edges(self, tx):
        E = self.edges
        if not len(E.length):
            return np.zeros(0, int)
        along = np.clip(np.sum((tx - E.p0) * E.e, 1), 0.0, E.length)
        dist = np.linalg.norm(E.p0 + along[:, None] * E.e - tx, axis=1)
        near = np.nonzero((dist <= self.max_edge_distance) & self._outside_wedges(tx[None])[:, 0])[0]
        if len(E.length) * len(self.faces.normal) <= ALL_FACES:       # a small scene: the paths are tested anyway (8.0)
            return near
        lit = np.zeros(len(near), bool)
        for n in EDGE_POINTS:                                         # many points only where few found nothing (9.2)
            dark = np.flatnonzero(~lit)
            i, s = near[dark], (np.arange(n) + 0.5) / n
            flat = (E.p0[i, None] + (E.length[i, None] * s)[..., None] * E.e[i, None] + 0.01 * E.out[i, None]).reshape(-1, 3)
            lit[dark] = ~self._blocked(np.repeat(tx[None], len(flat), 0), flat).reshape(len(i), n).all(1)
        return near[lit]

    def _outside_wedges(self, points, edges=slice(None)):
        """Which ``points (P, 3)`` lie outside the solid wedge of every edge, a
        mask ``(E, P)``. Waves from inside a wedge do not reach its edge."""
        E = self.edges
        p0, n0, t0 = E.p0[edges], E.n0[edges], E.t0[edges]
        y, x = (v @ points.T - np.sum(v * p0, 1)[:, None] for v in (n0, t0))
        return np.mod(np.arctan2(y, x) + 1e-9, 2 * np.pi) <= E.n[edges][:, None] * np.pi + 2e-9

    def _utd_field(self, M, ki, ko, pe, phi, phi_p, sp, s, fc):
        """Field vectors ``M (S, 3, 2)`` arriving along ``ki`` after UTD
        diffraction at edges ``pe`` into ``ko``, with the (unfolded) source and
        observation distances ``sp`` and ``s``; includes the spreading
        ``lambda / (4 pi sp) sqrt(sp / (s (s + sp)))``."""
        E = self.edges
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        ev, nw = E.e[pe], E.n[pe]
        lim = nw * np.pi
        sin_b0 = np.linalg.norm(np.cross(ki, ev), axis=1)
        Lp = s * sp / (s + sp) * sin_b0 ** 2
        # Luebbers: Fresnel coefficients of the two faces, each at the angle of the ray that runs closer to it, the
        # arriving or the leaving one: the loss is then the same in both directions
        close, wide = np.minimum(phi, phi_p), np.maximum(phi, phi_p)
        u0, i0 = np.unique(E.mat0[pe], return_inverse=True)
        un, i_n = np.unique(E.matn[pe], return_inverse=True)
        eps0 = self._eps(u0, fc)[i0]
        epsn = self._eps(un, fc)[i_n]
        r0 = fresnel_coefficients(eps0, np.sin(close))
        rn = fresnel_coefficients(epsn, np.sin(lim - wide))
        Ds, Dh = utd_coefficients(phi + 1e-7, phi_p, nw, k, Lp, sin_b0, r0=r0, rn=rn)
        phi_i = -_unit(np.cross(ev, ki))
        beta_i = np.cross(phi_i, ki)
        phi_o = _unit(np.cross(ev, ko))
        beta_o = np.cross(phi_o, ko)
        Mb = np.einsum("si,sic->sc", beta_i, M)
        Mf = np.einsum("si,sic->sc", phi_i, M)
        spread = wavelength(fc) / (4 * np.pi * sp) * np.sqrt(sp / (s * (s + sp)))
        return -(Ds[:, None, None] * beta_o[:, :, None] * Mb[:, None, :]
                 + Dh[:, None, None] * phi_o[:, :, None] * Mf[:, None, :]) * spread[:, None, None]

    def _diffraction(self, tx, rx, fc, edge_ids, max_pairs: int = 2_000_000):
        """Single UTD edge diffraction TX - edge - RX for all (edge, receiver)
        pairs at once (in chunks of ``max_pairs``)."""
        edge_ids = np.asarray(edge_ids, dtype=int)
        if not len(edge_ids) or not len(rx):
            return []
        pe, pr, Q, phi_p, phi = self._keep("bends", self._diffraction_points, np.asarray(tx, float), np.asarray(rx, float), edge_ids, max_pairs)
        if not len(pe):
            return []
        si = Q - tx
        sp = np.linalg.norm(si, axis=1)
        ki = si / sp[:, None]
        so = rx[pr] - Q
        s = np.linalg.norm(so, axis=1)
        ko = so / s[:, None]
        th, ph = angles_of(ki)
        M0 = np.stack([theta_hat(th, ph), phi_hat(ph)], -1)          # (S, 3, 2)
        Md = self._utd_field(M0, ki, ko, pe, phi, phi_p, sp, s, fc)
        th_r, ph_r = angles_of(-ko)
        Rb = np.stack([theta_hat(th_r, ph_r), phi_hat(ph_r)], 1)
        A = np.einsum("sri,sic->src", Rb, Md)
        return [dict(rx=pr, a=A, delay=(s + sp) / SPEED_OF_LIGHT, dod=ki, doa=-ko,
                     kind=np.full(len(pr), KIND_DIFFRACTION), order=np.ones(len(pr), int),
                     points=Q[:, None], faces=pe[:, None].copy())]

    def _diffraction_points(self, tx, rx, edge_ids, max_pairs: int = 2_000_000):
        """The geometry of :meth:`_diffraction`, the same at every frequency: edge, receiver, point
        on the edge and the angles of the arriving and the leaving ray of every free path."""
        E = self.edges
        N = len(rx)
        fast = _kernels_on()
        ec = max(1, (10 * max_pairs if fast else max_pairs) // N)
        keep_e, keep_r, keep_q, keep_pp, keep_p = [], [], [], [], []
        for c0 in range(0, len(edge_ids), ec):
            ee = edge_ids[c0:c0 + ec]
            if fast:
                from . import kernels
                with kernels.threads_for(len(ee) * N // 10):
                    i, pr = np.nonzero(kernels.near_edges_kernel(*_contiguous(tx, rx), ee.astype(np.int64), *self._kernel_arrays()[1]))
                pe = ee[i]
            else:
                pe = np.repeat(ee, N)
                pr = np.tile(np.arange(N), len(ee))
            p0, ev, Le = E.p0[pe], E.e[pe], E.length[pe]
            # diffraction point: Keller's law of equal angles on the edge line
            s1 = np.sum((tx - p0) * ev, 1)
            r1 = np.linalg.norm((tx - p0) - s1[:, None] * ev, axis=1)
            w = rx[pr] - p0
            s2 = np.sum(w * ev, 1)
            r2 = np.linalg.norm(w - s2[:, None] * ev, axis=1)
            sq = s1 + (s2 - s1) * r1 / np.maximum(r1 + r2, 1e-12)
            ok = (sq > 1e-3) & (sq < Le - 1e-3) & (r1 > 1e-3) & (r2 > 1e-3)
            idx = np.nonzero(ok)[0]
            if not len(idx):
                continue
            pe, pr, ev, p0, sq = pe[idx], pr[idx], ev[idx], p0[idx], sq[idx]
            Q = p0 + sq[:, None] * ev
            n0, t0 = E.n0[pe], E.t0[pe]

            def ang(v):
                u = v - np.sum(v * ev, 1)[:, None] * ev
                return np.mod(np.arctan2(np.sum(u * n0, 1), np.sum(u * t0, 1)), 2 * np.pi)

            phi_p = ang(tx - Q)
            phi = ang(rx[pr] - Q)
            lim = E.n[pe] * np.pi
            inside = (phi_p <= lim) & (phi <= lim) & (phi_p >= 0) & (phi >= 0)
            if not self.diffraction_lit_region:
                inside &= np.abs(phi - phi_p) >= np.pi          # shadow region only
            idx = np.nonzero(inside)[0]
            keep_e.append(pe[idx]), keep_r.append(pr[idx]), keep_q.append(Q[idx])
            keep_pp.append(phi_p[idx]), keep_p.append(phi[idx])
        none = (np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3)), np.zeros(0), np.zeros(0))
        if not keep_e:
            return none
        pe, pr, Q = np.concatenate(keep_e), np.concatenate(keep_r), np.concatenate(keep_q)
        phi_p, phi = np.concatenate(keep_pp), np.concatenate(keep_p)
        if not len(pe):
            return none
        Qo = Q + 0.01 * E.out[pe]
        n_ = len(pe)
        blk = self._blocked(np.r_[np.repeat(tx[None], n_, 0), Qo], np.r_[Qo, rx[pr]])
        good = ~(blk[:n_] | blk[n_:])
        pe, pr, Q, phi_p, phi = pe[good], pr[good], Q[good], phi_p[good], phi[good]
        # edge-major order, receivers ascending (as the edge-by-edge tracer)
        order = np.lexsort((pr, np.searchsorted(np.sort(edge_ids), pe)))
        pe, pr, Q, phi_p, phi = pe[order], pr[order], Q[order], phi_p[order], phi[order]
        return pe, pr, Q, phi_p, phi

    # ------------------------------------------------------------------ #
    # 2.5: reflections combined with one diffraction or one scattering
    # ------------------------------------------------------------------ #
    def _reflection_coefficients(self, mat, cos_i, fc):
        """TE and TM reflection coefficients of the materials ``mat (S,)`` (-1: the
        ground) at the cosines ``cos_i``, with the wall model of the tracer."""
        u_m, inv = np.unique(mat, return_inverse=True)
        te, tm = fresnel_coefficients(self._eps(u_m, fc)[inv], cos_i)
        te, tm = np.asarray(te, complex).copy(), np.asarray(tm, complex).copy()
        if self.wall_model == "slab":
            from .materials import slab_coefficients
            for ui, mu in enumerate(u_m):
                w = inv == ui
                if mu >= 0 and w.any():
                    te[w], tm[w], _, _ = slab_coefficients(self.scene.materials[mu], fc, cos_i[w])
        return te, tm

    def _reflect_at(self, M, ki, kr, faces, fc):
        """Field vectors after a specular reflection on ``faces (S,)`` (GROUND
        allowed), with the wall model, roughness and scattering loss of the
        image-method tracer."""
        nn, _, mat = self._face_geom(faces)
        cos_i = np.abs(np.sum(ki * nn, 1))
        u_m, inv = np.unique(mat, return_inverse=True)
        te, tm = self._reflection_coefficients(mat, cos_i, fc)
        k0_ = 2 * np.pi * fc / SPEED_OF_LIGHT
        rough = np.exp(-2 * (k0_ * self._sigma(u_m)[inv] * cos_i) ** 2) * np.sqrt(1 - self._scat(u_m)[inv] ** 2)
        return self._through_surfaces(M, ki, faces, fc, "reflected", rough, _reflect_field(M, ki, kr, nn, te * rough, tm * rough))

    def _through_surfaces(self, M, ki, faces, fc, side, factor, out):
        """``out`` with the field vectors of ``faces`` that have an inner structure
        (:mod:`propagon.fullwave.walls`, 7.2) in place of those of plain layers."""
        def of(mu):                                                         # layered ground (8.0) always counts
            surf = getattr(self.scene.materials[mu] if mu >= 0 else self.scene.ground_material, "surface", None)
            slab = self.wall_model == "slab" and mu >= 0 or side != "reflected"
            return surf if slab or getattr(surf, "always", False) else None
        if not any(of(mu) is not None for mu in range(-1, len(self.scene.materials))):
            return out
        nn, _, mat = self._face_geom(faces)
        for mu in np.unique(mat):
            surf = of(mu)
            if surf is not None:
                w = mat == mu
                out = out.astype(complex)
                out[w] = surf.apply(M[w], ki[w], nn[w], fc, side, along=self._longest_sides(faces[w]))[0] * np.broadcast_to(factor, len(w))[w][:, None, None]
        return out

    def _longest_sides(self, faces):
        """Unit vectors ``(S, 3)`` along the longest side of each of ``faces``
        (the ground: east), which the inside of roofs and floors follows."""
        out = np.tile([1.0, 0.0, 0.0], (len(faces), 1))
        for f in np.unique(faces[faces >= 0]):
            if f not in self._sides:
                count, tri = {}, self.faces.tri[f]
                for T in self.tris[tri[tri >= 0]]:
                    for a, b in zip(T, np.roll(T, -1, axis=0)):
                        count.setdefault(frozenset((tuple(np.round(a, 4)), tuple(np.round(b, 4)))), []).append(b - a)
                sides = np.array([v[0] for v in count.values() if len(v) == 1] or [[1.0, 0.0, 0.0]])       # not those between two triangles
                size = np.linalg.norm(sides, axis=1)
                k = np.argmax(size > size.max() * (1 - 1e-6))
                self._sides[f] = sides[k] / size[k]
            out[faces == f] = self._sides[f]
        return out

    def _image(self, P, faces):
        """Mirror points ``P (S, 3)`` in the planes of ``faces (S,)``; rows with
        ``faces == NO_FACE`` are returned unchanged."""
        out = P.copy()
        w = faces != NO_FACE
        if w.any():
            nn, off, _ = self._face_geom(faces[w])
            out[w] = P[w] - 2 * (np.sum(P[w] * nn, 1) - off)[:, None] * nn
        return out

    def _plane_point(self, A, B, faces):
        """Where the segment ``A -> B`` crosses the plane of ``faces``: point and
        ``ok`` (strictly inside the segment and on the face)."""
        nn, off, _ = self._face_geom(faces)
        d = B - A
        den = np.sum(d * nn, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (off - np.sum(A * nn, 1)) / den
        ok = np.isfinite(t) & (t > 1e-9) & (t < 1 - 1e-9)
        P = A + np.where(ok, t, 0.5)[:, None] * d
        ok[ok] = self._inside_face(faces[ok], P[ok])
        return P, ok

    def _first_faces(self, tx):
        """Faces (and the ground) hit first by ``n_rays`` rays from ``tx``."""
        d = _fibonacci_sphere(max(self.n_rays, 2000))
        o = np.repeat(np.asarray(tx, float)[None], len(d), 0)
        t, tri = self._cast(o, d)
        f = set(np.unique(self.faces.tri_face[tri[tri >= 0]]).tolist()) if len(self.faces.tri_face) else set()
        if self.use_ground:
            with np.errstate(divide="ignore", invalid="ignore"):
                tg = (self.scene.ground_z - tx[2]) / d[:, 2]
            if np.any((tg > 0) & (tg < t)):
                f.add(GROUND)
        return f

    def _fan_faces(self, origins, normals, n_dir: int, keep=None, band: int = 0):
        """Faces seen from each origin by ``n_dir`` rays in its front half-space
        (``normals``) or in the directions ``keep(i, d)`` allows: a list of sets.
        ``band > 0`` adds ``band`` azimuths at two low elevations (3 and 15
        degrees), which catch walls seen at grazing angles down long streets."""
        d = _fibonacci_sphere(2 * n_dir)
        if band:
            az = np.linspace(0, 2 * np.pi, band, endpoint=False)
            el = np.radians([3.0, 15.0])
            A, El = np.meshgrid(az, el)
            d = np.r_[d, np.c_[np.cos(El.ravel()) * np.cos(A.ravel()), np.cos(El.ravel()) * np.sin(A.ravel()),
                               np.sin(El.ravel())]]
        K = len(origins)
        dd = np.tile(d, (K, 1))
        oi = np.repeat(np.arange(K), len(d))
        front = np.ones(len(dd), bool) if normals is None else np.sum(dd * normals[oi], 1) > 0.05
        if keep is not None:
            front &= keep(oi, dd)
        oi, dd = oi[front], dd[front]
        o = origins[oi]
        t, tri = self._cast(o, dd)
        face = np.where(tri >= 0, self.faces.tri_face[np.maximum(tri, 0)] if len(self.faces.tri_face) else -1, -1)
        if self.use_ground:
            with np.errstate(divide="ignore", invalid="ignore"):
                tg = (self.scene.ground_z - o[:, 2]) / dd[:, 2]
            g = (tg > 1e-6) & (tg < t)
            face = np.where(g, GROUND, face)
        out = [set() for _ in range(K)]
        hit = face != -1
        for i, f in np.unique(np.c_[oi[hit], face[hit]], axis=0):
            out[int(i)].add(int(f))
        return out

    def _centres_seen(self, points, max_pairs: int = 1_000_000):
        """Faces with a centre that each point sees, a list of sets: small ones and those seen at a grazing angle, such
        as the roof of a lower house, which the rays of a fan can miss."""
        out = [set() for _ in range(len(points))]
        F = self.faces
        if not len(F.normal):
            return out
        w = (F.tri >= 0)[:, :, None, None]
        cen = (self.tris[np.maximum(F.tri, 0)] * w).sum((1, 2)) / np.maximum(3 * w.sum((1, 2)), 1)
        step = max(1, max_pairs // len(cen))
        for c0 in range(0, len(points), step):
            p = points[c0:c0 + step]
            side = p @ F.normal.T - np.sum(cen * F.normal, 1)
            i, f = np.nonzero(np.abs(side) > 1e-3)
            seen = ~self._blocked(p[i], cen[f] + 0.01 * np.sign(side[i, f])[:, None] * F.normal[f])
            for a, b in zip(i[seen], f[seen]):
                out[c0 + a].add(int(b))
        return out

    def _edge_fans(self):
        """Faces seen from the middle of every edge (cached, TX independent)."""
        if getattr(self, "_edge_fan_cache", None) is None:
            E = self.edges
            if not len(E.length):
                self._edge_fan_cache = []
                return self._edge_fan_cache
            # three points along every edge, each with its own ray fan
            fr = np.array([0.15, 0.5, 0.85])
            nE = len(E.length)
            eid = np.tile(np.arange(nE), len(fr))
            pts = (E.p0[eid] + (np.repeat(fr, nE) * E.length[eid])[:, None] * E.e[eid] + 0.01 * E.out[eid])

            def keep(i, d):                                   # directions out of the wedge
                e_ = eid[i]
                ev = E.e[e_]
                u = d - np.sum(d * ev, 1)[:, None] * ev
                a = np.mod(np.arctan2(np.sum(u * E.n0[e_], 1), np.sum(u * E.t0[e_], 1)), 2 * np.pi)
                return a <= E.n[e_] * np.pi
            sets = self._fan_faces(pts, None, self.mixed_rays, keep, band=self.mixed_band)
            centres = self._centres_seen(pts)
            fan = [set().union(*(s[k * nE + e] for k in range(len(fr)) for s in (sets, centres))) for e in range(nE)]
            self._edge_fan_cache = fan
        return self._edge_fan_cache

    def _edge_prefilter(self, tx, rx, cc, per_rx):
        """Compiled geometry test of edge candidates (the same tests as the
        array code below, which then runs only on the pairs that pass)."""
        from . import kernels
        fa, ea = self._kernel_arrays()
        return kernels.edge_pairs_kernel(np.asarray(tx, float), np.ascontiguousarray(rx, float),
                                         np.ascontiguousarray(cc, np.int64), bool(per_rx), *fa, *ea,
                                         bool(self.diffraction_lit_region), float(self.scene.ground_z),
                                         GROUND, NO_FACE)

    def _mixed_paths(self, tx, rx, fc, cands, point_kind, tiles=None, max_pairs: int = 1_000_000):
        """Paths TX -[reflection f]- X -[reflection g]- RX for candidate triples
        ``cands (K, 3)`` = (f, x, g): ``x`` an edge (``point_kind="edge"``) or a
        tile index (``"tile"``), ``f``/``g`` a face, GROUND or NO_FACE. All
        (triple, receiver) pairs are tested at once, in chunks."""
        if not len(cands) or not len(rx):
            return None
        E = self.edges
        N = len(rx)
        per_rx = cands.shape[1] == 4                  # (f, x, g, receiver) rows: no cross product
        kc = max_pairs if per_rx else max(1, max_pairs // N)
        keep = []
        for c0 in range(0, len(cands), kc):
            cc = cands[c0:c0 + kc]
            if point_kind == "edge" and _kernels_on() and get_backend().name == "numpy":
                mk = self._edge_prefilter(tx, rx, cc, per_rx)
                kk, rr = np.nonzero(mk)
                if not len(kk):
                    continue
                pk = c0 + kk
                pr = cc[kk, 3] if per_rx else rr
            elif per_rx:
                pk = np.arange(c0, c0 + len(cc))
                pr = cc[:, 3]
            else:
                pk = np.repeat(np.arange(c0, c0 + len(cc)), N)
                pr = np.tile(np.arange(N), len(cc))
            f, x, g = cands[pk, 0], cands[pk, 1], cands[pk, 2]
            src = self._image(np.repeat(tx[None], len(pk), 0), f)
            dst = self._image(rx[pr], g)
            if point_kind == "edge":
                p0, ev, Le = E.p0[x], E.e[x], E.length[x]
                s1 = np.sum((src - p0) * ev, 1)
                r1 = np.linalg.norm((src - p0) - s1[:, None] * ev, axis=1)
                w = dst - p0
                s2 = np.sum(w * ev, 1)
                r2 = np.linalg.norm(w - s2[:, None] * ev, axis=1)
                sq = s1 + (s2 - s1) * r1 / np.maximum(r1 + r2, 1e-12)
                ok = (sq > 1e-3) & (sq < Le - 1e-3) & (r1 > 1e-3) & (r2 > 1e-3)
                Q = p0 + sq[:, None] * ev

                def ang(v):
                    u = v - np.sum(v * ev, 1)[:, None] * ev
                    return np.mod(np.arctan2(np.sum(u * E.n0[x], 1), np.sum(u * E.t0[x], 1)), 2 * np.pi)
                phi_p, phi = ang(src - Q), ang(dst - Q)
                lim = E.n[x] * np.pi
                ok &= (phi_p <= lim) & (phi <= lim)
                if not self.diffraction_lit_region:
                    ok &= np.abs(phi - phi_p) >= np.pi
                Qo = Q + 0.01 * E.out[x]
                aux = np.c_[phi_p, phi]
            else:
                c, area, nrm, mat = tiles
                Q = c[x]
                n_ = nrm[x] * np.sign(np.sum((src - Q) * nrm[x], 1))[:, None]
                ok = (np.sum((src - Q) * n_, 1) > 1e-3) & (np.sum((dst - Q) * n_, 1) > 1e-3)
                Qo = Q + 0.01 * n_
                aux = n_
            P1 = np.full_like(Q, np.nan)
            P2 = np.full_like(Q, np.nan)
            hf, hg = f != NO_FACE, g != NO_FACE
            if hf.any():
                pp, okp = self._plane_point(src[hf], Q[hf], f[hf])
                P1[hf] = pp
                ok[np.nonzero(hf)[0][~okp]] = False
            if hg.any():
                pp, okp = self._plane_point(Q[hg], dst[hg], g[hg])
                P2[hg] = pp
                ok[np.nonzero(hg)[0][~okp]] = False
            idx = np.nonzero(ok)[0]
            if len(idx):
                keep.append((pk[idx], pr[idx], Q[idx], Qo[idx], P1[idx], P2[idx], aux[idx], src[idx], dst[idx]))
        if not keep:
            return None
        pk, pr, Q, Qo, P1, P2, aux, src, dst = (np.concatenate(z) for z in zip(*keep))
        f, x, g = cands[pk, 0], cands[pk, 1], cands[pk, 2]
        hf, hg = f != NO_FACE, g != NO_FACE
        # blockage of every segment: tx-[P1]-Q-[P2]-rx
        A = np.where(hf[:, None], P1, tx[None])
        B = np.where(hg[:, None], P2, rx[pr])
        ones = np.ones(len(pk), bool)
        sa = [np.repeat(tx[None], len(pk), 0), A, Qo, P2]       # tx-P1, (P1|tx)-Q, Q-(P2|rx), P2-rx
        sb = [P1, Qo, B, rx[pr]]
        sm = [hf, ones, ones, hg]
        blocked = np.zeros(len(pk), bool)
        for a_, b_, m_ in zip(sa, sb, sm):                  # later tests skip paths already blocked
            ii = np.nonzero(m_ & ~blocked)[0]
            if len(ii):
                blocked[ii] |= self._blocked(a_[ii], b_[ii])
        above = (~hf | (P1[:, 2] >= self.scene.ground_z - 1e-6)) & (~hg | (P2[:, 2] >= self.scene.ground_z - 1e-6))
        good = ~blocked & above
        if not good.any():
            return None
        sel = lambda z: z[good]                                # noqa: E731
        pk, pr, Q, P1, P2, aux, src, dst, f, x, g, hf, hg, A, B = map(sel, (pk, pr, Q, P1, P2, aux, src, dst, f, x, g,
                                                                            hf, hg, A, B))
        S = len(pk)
        # field along the chain
        k_first = _unit(np.where(hf[:, None], P1, Q) - tx)
        ki = _unit(Q - A)                       # into the interaction point
        ko = _unit(B - Q)                       # out of it
        k_last = _unit(rx[pr] - np.where(hg[:, None], P2, Q))
        th, ph = angles_of(k_first)
        M = np.stack([theta_hat(th, ph), phi_hat(ph)], -1).astype(complex)
        if hf.any():
            M[hf] = self._reflect_at(M[hf], k_first[hf], ki[hf], f[hf], fc)
        sp = np.linalg.norm(Q - src, axis=1)    # unfolded distances
        so = np.linalg.norm(dst - Q, axis=1)
        if point_kind == "edge":
            M = self._utd_field(M, ki, ko, x, aux[:, 1], aux[:, 0], sp, so, fc)
            kind, code = KIND_DIFFRACTION, INTER_DIFFRACTION
            xid = x
        else:
            c, area, nrm, mat = tiles
            M, sph = self._scatter_field(M, ki, ko, aux, area[x], mat[x], sp, so, fc, salt=1, return_phase=True)
            kind, code = KIND_SCATTERING, INTER_SCATTERING
            xid = np.full(S, -1)
        if hg.any():
            M[hg] = self._reflect_at(M[hg], ko[hg], k_last[hg], g[hg], fc)
        th_r, ph_r = angles_of(-k_last)
        Rb = np.stack([theta_hat(th_r, ph_r), phi_hat(ph_r)], 1)
        Aout = np.einsum("sri,sic->src", Rb, M)
        nint = 1 + hf.astype(int) + hg.astype(int)
        D = 3
        pts = np.full((S, D, 3), np.nan)
        fcs = np.full((S, D), -1)
        its = np.zeros((S, D), int)
        tls = np.full((S, D), -1)
        col = np.zeros(S, int)
        for flag, P, fid, cd in ((hf, P1, f, INTER_REFLECTION), (np.ones(S, bool), Q, xid, code), (hg, P2, g, INTER_REFLECTION)):
            ii = np.nonzero(flag)[0]
            pts[ii, col[ii]] = P[ii]
            fcs[ii, col[ii]] = fid[ii]
            its[ii, col[ii]] = cd
            if cd == INTER_SCATTERING:
                tls[ii, col[ii]] = x[ii]
            col[ii] += 1
        L = sp + so
        order = np.lexsort((pr, pk))
        rec = dict(rx=pr, a=Aout, delay=L / SPEED_OF_LIGHT, dod=k_first, doa=-k_last, kind=np.full(S, kind),
                   order=nint, points=pts, faces=fcs, inter=its, ntrans=np.zeros(S, int), tiles=tls)
        if point_kind != "edge":
            rec["sphase"] = sph
        return {k: (v[order] if isinstance(v, np.ndarray) else v) for k, v in rec.items()}

    def _mixed(self, tx, rx, fc, lit_edges, first_valid):
        """All mixed paths for one transmitter (2.5, ``mixed=True``)."""
        recs = []
        if self.max_depth < 2:
            return recs
        near = np.nonzero(np.linalg.norm(self.edges.p0 + 0.5 * self.edges.length[:, None] * self.edges.e - tx,
                                         axis=1) <= self.max_edge_distance)[0] if self.use_diffraction else []
        small = len(near) * len(self.faces.normal) <= ALL_FACES
        if small and len(near):
            # one reflection in a small scene: trying every face takes less time than looking for the ones in sight, and
            # misses none
            f = np.r_[[GROUND] * bool(self.use_ground), np.arange(len(self.faces.normal))].astype(int)
            n, off, _ = self._face_geom(f)
            image = tx - 2 * (n @ tx - off)[:, None] * n
            box = np.stack([self.faces.lo, self.faces.hi])
            corners = np.stack([box[[i, j, k], :, [0, 1, 2]].T for i in (0, 1) for j in (0, 1) for k in (0, 1)], 1).reshape(-1, 3)
            reach = np.ones((len(self.edges.length), len(f)), bool)    # some of the face is outside the wedge of the edge
            reach[:, f != GROUND] = self._outside_wedges(corners).reshape(len(reach), -1, 8).any(2)
            e0, f0 = np.nonzero((reach & self._outside_wedges(image))[near])
            e1, f1 = np.nonzero(reach[lit_edges])
            rows = np.full((len(e0) + len(e1), 3), NO_FACE)
            rows[:len(e0), 0], rows[:len(e0), 1] = f[f0], near[e0]
            rows[len(e0):, 1], rows[len(e0):, 2] = np.asarray(lit_edges)[e1], f[f1]
            r = self._mixed_paths(tx, rx, fc, rows, "edge")
            if r is not None:
                recs.append(r)
        if self.use_scattering or not small or self.max_depth >= 3:
            vis = self._first_faces(tx) | set(first_valid) | self._centres_seen(tx[None])[0]
        if len(near) and (not small or self.max_depth >= 3):
            fans = self._edge_fans()
            lit = set(int(e) for e in lit_edges)
            # reflection before the edge: the face is seen from the TX and from the edge
            pre = {int(e): sorted(fans[e] & vis) for e in near}
            rows = [(a, e, NO_FACE) for e, fl in pre.items() for a in fl] if not small else []
            r = self._mixed_paths(tx, rx, fc, np.array(rows, dtype=int).reshape(-1, 3), "edge") if rows else None
            if r is not None:
                recs.append(r)
            # reflection after the edge: the face is seen from the receiver
            post_rx = [a | b for a, b in zip(self._fan_faces(rx, None, self.mixed_rays, band=self.mixed_band), self._centres_seen(rx))]
            rows = []
            for ri, gs in enumerate(post_rx):
                if not gs:
                    continue
                gl = sorted(gs)
                for e in pre if small else lit:
                    if not small:
                        rows.extend((NO_FACE, e, g_, ri) for g_ in gl)
                    if self.max_depth >= 3:
                        rows.extend((a, e, g_, ri) for a in pre.get(e, ()) for g_ in gl)
            if rows:
                r = self._mixed_paths(tx, rx, fc, np.array(rows, dtype=int), "edge")
                if r is not None:
                    recs.append(r)
        if self.use_scattering and self.scattering_depth == 1:           # otherwise several_bounces has them
            sel = self._scatter_tiles(tx)
            if sel is not None and len(sel):
                tiles = self._tiles()
                c, area, nrm, mat = tiles
                n_tx = nrm[sel] * np.sign(np.sum((tx - c[sel]) * nrm[sel], 1))[:, None]
                fans = self._fan_faces(c[sel] + 0.01 * n_tx, n_tx, self.mixed_rays)
                rows = []
                for t_, fan in zip(sel, fans):
                    rows.extend((NO_FACE, t_, b) for b in sorted(fan))
                    rows.extend((a, t_, NO_FACE) for a in sorted(fan & vis))
                    if self.max_depth >= 3:
                        rows.extend((a, t_, b) for a in sorted(fan & vis) for b in sorted(fan))
                if rows:
                    r = self._mixed_paths(tx, rx, fc, np.array(rows, dtype=int), "tile", tiles=tiles)
                    if r is not None:
                        recs.append(r)
        return recs

    def _tiles(self):
        """Tile centres, areas, unit normals and materials of all faces."""
        if getattr(self, "_tile_cache", None) is None:
            tris, mats, _, _ = self.scene.triangles()
            tris, mats = np.asarray(tris, float).reshape(-1, 3, 3), np.asarray(mats)
            e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
            nv = np.cross(e1, e2)

            def size(v):
                return np.array([math.sqrt(x.dot(x)) for x in v])
            area = 0.5 * size(nv)
            use, box = np.flatnonzero(area >= 1e-9), self.scattering_box
            if box is not None:                                 # triangles that reach into the box
                use = use[np.all(tris[use, :, :2].max(1) >= box[:2], 1) & np.all(tris[use, :, :2].min(1) <= box[2:], 1)]
            longest = np.maximum(np.maximum(size(e1), size(e2)), size(tris[:, 2] - tris[:, 1]))
            side = np.maximum(1, np.ceil(longest / self.tile_size)).astype(int)     # a triangle has side^2 tiles
            start = np.cumsum(side[use] ** 2) - side[use] ** 2
            self._tile_tri = np.repeat(use, side[use] ** 2)
            c = np.empty((len(self._tile_tri), 3))
            for kk in np.unique(side[use]):                     # all triangles of one size together
                i, j = np.meshgrid(np.arange(kk), np.arange(kk), indexing="ij")
                up = (i + j) < kk                               # upward sub-triangles
                dn = (i + j) < kk - 1                           # downward sub-triangles
                bu = np.c_[(i[up] + 1 / 3), (j[up] + 1 / 3)] / kk
                bd = np.c_[(i[dn] + 2 / 3), (j[dn] + 2 / 3)] / kk
                b = np.r_[bu, bd]
                same = np.flatnonzero(side[use] == kk)
                for part in np.array_split(same, max(1, len(same) * len(b) // 1_000_000)):
                    t = use[part]
                    c[start[part][:, None] + np.arange(len(b))] = tris[t, None, 0] + b[:, :1] * e1[t, None] + b[:, 1:] * e2[t, None]
            if box is not None:                                 # and of their tiles the ones inside
                at = np.all((c[:, :2] >= box[:2]) & (c[:, :2] <= box[2:]), 1)
                c, self._tile_tri = c[at], self._tile_tri[at]
            tt = self._tile_tri
            self._tile_cache = (c, (area / side ** 2)[tt], (nv / np.maximum(2 * area, 1e-300)[:, None])[tt], mats[tt].astype(int))
        return self._tile_cache

    def _coplanar_faces(self, max_pairs: int = 4_000_000):
        """Pairs ``(face, lower face)`` that point the same way, or the opposite way, and that have
        touching bounding boxes, sorted: only these can lie on top of each other. Kept until the scene changes."""
        if self._coplanar is None:
            F, pairs, gap = self.faces, [np.zeros((0, 2), int)], 0.01
            order = np.argsort(F.normal[:, 0], kind="stable")
            nx, reach = F.normal[order, 0], 1.5e-3                       # |n x n'| of normals with |n . n'| > 1 - 1e-6
            for sign in (1.0, -1.0):
                a = np.searchsorted(nx, sign * F.normal[:, 0] - reach)
                count = np.searchsorted(nx, sign * F.normal[:, 0] + reach, side="right") - a
                if _kernels_on():
                    from . import kernels
                    pairs.append(kernels.coplanar_kernel(a, a + count, order, *_contiguous(F.normal, F.lo, F.hi), gap))
                    continue
                total, i = np.cumsum(count), 0
                while i < len(count):
                    k = max(i + 1, int(np.searchsorted(total, (total[i - 1] if i else 0) + max_pairs, side="right")))
                    c = count[i:k]
                    f = np.repeat(np.arange(i, k), c)
                    g = order[np.repeat(a[i:k] - np.r_[0, np.cumsum(c)[:-1]], c) + np.arange(len(f))]
                    w = g < f
                    f, g = f[w], g[w]
                    w = np.all((F.lo[f] <= F.hi[g] + gap) & (F.hi[f] >= F.lo[g] - gap), 1)
                    f, g = f[w], g[w]
                    w = np.abs(np.sum(F.normal[f] * F.normal[g], 1)) > 1 - 1e-6
                    pairs.append(np.c_[f[w], g[w]])
                    i = k
            self._coplanar = np.unique(np.concatenate(pairs), axis=0)
        return self._coplanar

    def _tiles_covered(self, t, tol: float = 2e-3, max_checks: int = 500_000):
        """True for the tiles ``t`` whose centre also lies on a coplanar face with a
        lower id, as where the walls of two buildings overlap: such a surface scatters once."""
        c = self._tiles()[0]
        own = self.faces.tri_face[self._tile_tri[t]]
        out = np.zeros(len(t), bool)
        pairs = self._coplanar_faces()
        first = np.searchsorted(pairs[:, 0], own)
        count = np.searchsorted(pairs[:, 0], own, side="right") - first
        some = np.flatnonzero(count)                             # tiles with a face to check, a part at a time
        total, i = np.cumsum(count[some]), 0
        while i < len(some):
            k = max(i + 1, int(np.searchsorted(total, (total[i - 1] if i else 0) + max_checks, side="right")))
            s, n = some[i:k], count[some[i:k]]
            a = np.repeat(s, n)
            f = pairs[np.repeat(first[s] - np.cumsum(n) + n, n) + np.arange(len(a)), 1]
            w = np.abs(np.sum(c[t[a]] * self.faces.normal[f], 1) - self.faces.offset[f]) < tol
            a, f = a[w], f[w]
            out[a[self._inside_face(f, c[t[a]])]] = True
            i = k
        return out

    def _scatter_tiles(self, tx):
        """Tiles lit by ``tx`` with the strongest incident power density (at
        most ``max_tiles``), as indices into :meth:`_tiles`."""
        c, area, nrm, mat = self._tiles()
        S = self._scat(mat)
        keep = np.nonzero(S > 0)[0]
        if not len(keep):
            return None
        c_, area_, nrm_ = c[keep], area[keep], nrm[keep]
        v = tx - c_
        ri = np.linalg.norm(v, axis=1)
        side = np.sign(np.sum(v * nrm_, 1))
        n_tx = nrm_ * side[:, None]
        cos_i = np.abs(np.sum(v * nrm_, 1)) / ri
        density = area_ * cos_i / ri ** 2
        order = np.argsort(-density)
        cand = order[cos_i[order] > 1e-3][: self.max_tiles * 4]
        cand = cand[~self._tiles_covered(keep[cand])]
        lit = ~self._blocked(np.repeat(tx[None], len(cand), 0), c_[cand] + 0.01 * n_tx[cand])
        sel = cand[lit][: self.max_tiles]
        return keep[sel] if len(sel) else None

    def _lit_tiles(self, tx):
        """Every tile that scatters and that ``tx`` lights, as indices into :meth:`_tiles`
        (``tiles_per_user``). Kept for the last few transmitters: finding them takes seconds in a city."""
        key = np.asarray(tx, float).tobytes()
        if key in self._lit_cache:
            return self._lit_cache[key]
        c, _, nrm, mat = self._tiles()
        keep = np.nonzero(self._scat(mat) > 0)[0]
        out = keep[:0]
        if len(keep):
            v = tx - c[keep]
            ri = np.linalg.norm(v, axis=1)
            cos_i = np.abs(np.sum(v * nrm[keep], 1)) / np.maximum(ri, 1e-9)
            cand = keep[cos_i > 1e-3]
            if self._cover_cache is None:                                # the same for every transmitter
                self._cover_cache = self._tiles_covered(np.arange(len(c)))
            cand = cand[~self._cover_cache[cand]]
            n_tx = nrm[cand] * np.sign(np.sum((tx - c[cand]) * nrm[cand], 1))[:, None]
            lit = ~self._blocked(np.repeat(np.asarray(tx, float)[None], len(cand), 0), c[cand] + 0.01 * n_tx)
            out = cand[lit]
        if len(self._lit_cache) >= 8:
            self._lit_cache.pop(next(iter(self._lit_cache)))
        self._lit_cache[key] = out
        return out

    def _draw_tiles(self, tx, rx):
        """``tiles_per_user`` tiles drawn for each receiver among the lit tiles of ``tx``:
        ``(tiles, receivers, weights)`` of the drawn pairs the receiver sees.

        A tile ``i`` is drawn with probability ``p_i`` proportional to the estimate
        ``S^2 A cos(theta_i) cos(theta_s) / (r_i^2 r_s^2)``, by systematic sampling (``K`` evenly
        spaced points with one random offset per link, drawn from the positions of its two ends);
        a tile drawn ``n`` times weighs ``n / (K p_i)``. The expected power of the drawn paths is that
        of every lit tile; tiles the receiver does not see count zero, as they do there."""
        tx = np.asarray(tx, float)
        rx = np.atleast_2d(np.asarray(rx, float))
        none = (np.zeros(0, int), np.zeros(0, int), np.zeros(0))
        lit = self._lit_tiles(tx)
        if not len(lit) or not len(rx):
            return none
        c, area, nrm, mat = self._tiles()
        ct_, n_ = c[lit], nrm[lit]
        v = tx - ct_
        ri = np.linalg.norm(v, axis=1)
        n_tx = n_ * np.sign(np.sum(v * n_, 1))[:, None]
        dens = area[lit] * np.abs(np.sum(v * n_, 1)) / ri ** 3 * self._scat(mat[lit]) ** 2
        K, T = self.tiles_per_user, len(lit)
        # one offset per link from the positions of its two ends (as stored, in single precision) and the seed
        salt = np.asarray(tx, np.float32).tobytes() + int(self.seed or 0).to_bytes(8, "little", signed=True) + K.to_bytes(4, "little")
        off = np.array([int.from_bytes(hashlib.blake2b(salt + r.tobytes(), digest_size=8).digest(), "little") >> 11
                        for r in rx.astype(np.float32)], float) / 2.0 ** 53
        if _kernels_on():
            from . import kernels
            with kernels.threads_for(len(rx) * T // 10):
                t, wt, m = kernels.draw_tiles_kernel(*_contiguous(rx, off, ct_, n_tx, dens), K)
            w = np.arange(K) < m[:, None]
            n, t, wt = np.nonzero(w)[0], t[w], wt[w]
            free = ~self._blocked(ct_[t] + 0.01 * n_tx[t], rx[n])
            return lit[t[free]], n[free], wt[free]
        T_i, N_i, W_i = [], [], []
        B = max(1, int(2_000_000 // T))                                  # receivers at a time: (T, B) estimates
        for lo in range(0, len(rx), B):
            w = rx[lo:lo + B][None] - ct_[:, None]
            rs = np.linalg.norm(w, axis=-1)
            cos_s = np.sum(w * n_tx[:, None], -1) / np.maximum(rs, 1e-9)
            est = np.where(cos_s > 1e-3, dens[:, None] * cos_s / np.maximum(rs, 1e-9) ** 2, 0.0)
            cdf = np.cumsum(est, 0)
            tot = cdf[-1]
            ok = np.flatnonzero(tot > 0)
            last = T - 1 - np.argmax(est[::-1][:, ok] > 0, axis=0)          # the last tile each receiver can draw
            steps = np.arange(K)
            for col, end in zip(ok, last):
                q = (off[lo + col] + steps) / K * tot[col]                    # K evenly spaced points, ascending
                t = np.minimum(np.searchsorted(cdf[:, col], q, side="right"), end)
                first = np.r_[True, t[1:] != t[:-1]]
                t, cnt = t[first], np.diff(np.r_[np.flatnonzero(first), K])
                T_i.append(t)
                N_i.append(np.full(len(t), lo + col))
                W_i.append(cnt / (K * est[t, col] / tot[col]))
        if not T_i:
            return none
        t, n, wt = np.concatenate(T_i), np.concatenate(N_i), np.concatenate(W_i)
        free = ~self._blocked(ct_[t] + 0.01 * n_tx[t], rx[n])
        return lit[t[free]], n[free], wt[free]

    def _drawn_scattering(self, tx, rx, fc):
        """Diffuse scattering from the tiles drawn for each receiver (``tiles_per_user``)."""
        args = (np.asarray(tx, float), np.atleast_2d(np.asarray(rx, float)))
        tt, ni, wt = self._memo("draw", self._draw_tiles, *args) if self._memo is not None else self._draw_tiles(*args)
        if not len(tt):
            return None
        c, _, nrm, _ = self._tiles()
        n_tx = nrm[tt] * np.sign(np.sum((tx - c[tt]) * nrm[tt], 1))[:, None]
        return self._scattered(tx, rx, fc, tt, ni, n_tx, np.sqrt(wt))

    def _pattern_of(self, mat):
        """Scattering pattern value function per path (by material)."""
        P = self.scattering_pattern
        if not isinstance(P, dict):
            return lambda ki, ko, n: P(ki, ko, n)
        from .scattering import LambertianPattern
        default = LambertianPattern()

        def f(ki, ko, n):
            out = np.zeros(len(ki))
            for mu in np.unique(mat):
                w = mat == mu
                name = (self.scene.materials[mu] if mu >= 0 else self.scene.ground_material).name
                out[w] = P.get(name, default)(ki[w], ko[w], n[w])
            return out
        return f

    def _scatter_field(self, M, ki, ko, n_side, area, mat, ri, rs, fc, salt: int = 0, return_phase: bool = False):
        """Field vectors ``M (S, 3, 2)`` arriving along ``ki`` after diffuse
        scattering by tiles (unit normals ``n_side`` towards the incoming wave,
        ``area``, material ``mat``) into ``ko``; ``ri``, ``rs`` are the (unfolded)
        distances before and after the tile. Effective roughness model with the
        tracer's pattern and cross-polarization share ``scattering_xpd``: a tile
        scatters ``S^2`` of the power that a smooth wall would reflect, so the TE and
        TM parts of the incident field are first weighted by ``|R_TE|`` and ``|R_TM|``."""
        lam = wavelength(fc)
        cos_i = np.abs(np.sum(ki * n_side, 1))
        te, tm = self._reflection_coefficients(mat, cos_i, fc)
        M = _reflect_field(M, ki, ki, n_side, np.abs(te), np.abs(tm))    # the direction stays ki
        fpat = self._pattern_of(mat)(ki, ko, n_side)
        amp = lam / (4 * np.pi * ri * rs) * self._scat(mat) * np.sqrt(area * cos_i * fpat)
        rng = np.random.default_rng(self.seed if salt == 0 else (self.seed, salt))
        Mr = np.einsum("sij,sjc->sic", _rotation_between(ki, ko), M)     # co-polar, power preserving
        ph = np.ones((len(ki), 2), complex)
        ph[:, 0] = np.exp(2j * np.pi * rng.random(len(ki)))
        out = Mr * (amp * ph[:, 0])[:, None, None]
        K = self.scattering_xpd
        if K > 0:
            Mx = np.cross(ko[:, :, None], Mr, axis=1)                    # rotated by 90 degrees about ko
            ph[:, 1] = np.exp(2j * np.pi * rng.random(len(ki)))
            out = np.sqrt(1 - K) * out + np.sqrt(K) * Mx * (amp * ph[:, 1])[:, None, None]
        return (out, ph) if return_phase else out

    def _scattering(self, tx, rx, fc):
        if self.tiles_per_user:
            return self._drawn_scattering(tx, rx, fc)
        sel_t = self._scatter_tiles(tx)
        if sel_t is None:
            return None
        c, _, nrm, _ = self._tiles()
        n_tx = nrm[sel_t] * np.sign(np.sum((tx - c[sel_t]) * nrm[sel_t], 1))[:, None]
        ct = c[sel_t] + 0.01 * n_tx
        w = rx[None] - c[sel_t][:, None]                      # (T, N, 3)
        rs = np.linalg.norm(w, axis=-1)
        cos_s = np.sum(w * n_tx[:, None], -1) / np.maximum(rs, 1e-9)
        ti, ni = np.nonzero(cos_s > 1e-3)
        if not len(ti):
            return None
        free = ~self._blocked(ct[ti], rx[ni])
        ti, ni = ti[free], ni[free]
        if not len(ti):
            return None
        return self._scattered(tx, rx, fc, sel_t[ti], ni, n_tx[ti])

    def _scattered(self, tx, rx, fc, tt, ni, n_tx, weight=None):
        """The scattering record of tiles ``tt`` towards receivers ``ni`` (``n_tx``: tile normals towards
        the transmitter); ``weight`` scales the field of each path (drawn tiles)."""
        c, area, _, mat = self._tiles()
        kd = c[tt] - tx
        ri = np.linalg.norm(kd, axis=1)
        kd = kd / ri[:, None]
        ko = rx[ni] - c[tt]
        rso = np.linalg.norm(ko, axis=1)
        ko = ko / rso[:, None]
        th, ph = angles_of(kd)
        M0 = np.stack([theta_hat(th, ph), phi_hat(ph)], -1)
        Ms, sph = self._scatter_field(M0, kd, ko, n_tx, area[tt], mat[tt], ri, rso, fc, return_phase=True)
        th_r, ph_r = angles_of(-ko)
        Rb = np.stack([theta_hat(th_r, ph_r), phi_hat(ph_r)], 1)
        A = np.einsum("sri,sic->src", Rb, Ms)
        if weight is not None:                                 # kept in the phases too: the differentiable tracer rebuilds from them
            A, sph = A * weight[:, None, None], sph * weight[:, None]
        return dict(rx=ni, a=A, delay=(ri + rso) / SPEED_OF_LIGHT,
                    dod=kd, doa=-ko, kind=np.full(len(tt), KIND_SCATTERING), order=np.ones(len(tt), int),
                    points=c[tt][:, None], faces=np.full((len(tt), 1), -1), tiles=tt[:, None].copy(), sphase=sph)

    # ------------------------------------------------------------------ #
    def trace(self, tx, rx, fc: float, tx_velocity=None, rx_velocity=None) -> Paths:
        """Trace all paths from ``tx`` (3,) to receivers ``rx`` (N, 3) at carrier ``fc`` [Hz].

        ``tx_velocity`` (3,) and ``rx_velocity`` (3,) or (N, 3) in m/s, together
        with the velocities of the scene's objects, give :attr:`Paths.doppler`.
        (7.7) Antennas that people wear or hold (:meth:`Body.wear <propagon.bodies.Body.wear>`) can take the place of
        ``tx`` and of ``rx``, also in a list with other positions. They bring their own velocity and turn."""
        p = self._trace_one(tx, rx, fc)
        return self._with_doppler(p, tx_velocity, rx_velocity, tx, rx)

    def trace_band(self, tx, rx, band, tol: float = 0.01, nodes: int | None = None, max_nodes: int = 257,
                   tx_velocity=None, rx_velocity=None):
        """(7.6) Trace once for a whole band ``band = (lowest, highest)`` in Hz.

        The search for paths runs once; materials, edges, walls with an inside, trees and weather answer
        at Chebyshev points of the band, 5 at first and then twice as many until the
        fields in between are known within ``tol`` of the field at a receiver (``nodes`` fixes the number, ``max_nodes`` limits it).
        Returns :class:`~propagon.wideband.BandPaths`: the :class:`Paths` at the middle of the band
        that also gives responses over frequency, received pulses and channels whose paths change over the band."""
        from .wideband import trace_band
        return trace_band(self, tx, rx, band, tol, nodes, max_nodes, tx_velocity, rx_velocity)

    def trace_many(self, txs, rx, fc: float, tx_velocity=None, rx_velocity=None) -> list:
        """Trace from several transmitters ``txs (M, 3)`` at once: one
        :class:`Paths` per transmitter. ``rx`` is one ``(N, 3)`` array shared by
        all transmitters or a list of ``M`` arrays. The shoot-and-bounce launches
        of all transmitters run as one batch of ``M * n_rays`` rays; results equal
        ``[trace(t, rx, fc) for t in txs]``. ``tx_velocity`` is ``(3,)`` or
        ``(M, 3)``; ``rx_velocity`` as in :meth:`trace` (or a list, one per transmitter)."""
        self.update()
        given, txs = txs, np.atleast_2d(np.asarray(txs, float)).reshape(-1, 3)
        rxs = list(rx) if isinstance(rx, (list, tuple)) else [rx] * len(txs)
        if len(rxs) != len(txs):
            raise ValueError("rx must be one array or one array per transmitter")
        vt = np.zeros((len(txs), 3)) if tx_velocity is None else np.broadcast_to(
            np.asarray(tx_velocity, float), (len(txs), 3))
        vr = list(rx_velocity) if isinstance(rx_velocity, (list, tuple)) else [rx_velocity] * len(txs)
        launch = self._launch(txs) if (self.use_reflection and self.max_depth >= 2) else [None] * len(txs)
        on = dict(_worn(given))
        return [self._with_doppler(self._trace_one(t, r, fc, launch=l), v, w, on.get(i), r)
                for i, (t, r, l, v, w) in enumerate(zip(txs, rxs, launch, vt, vr))]

    def trace_series(self, tx, rx, fc: float, times, tx_velocity=None, rx_velocity=None,
                     restore: bool = True) -> list:
        """Re-trace a moving scene at each of ``times`` (s): the objects move
        along their velocities (:meth:`Scene.step`), the transmitter by
        ``tx_velocity`` and the receivers by ``rx_velocity``, all from where they
        are at time 0, antennas that people wear or hold with the arm or leg that carries them. Returns one :class:`Paths` per
        time, each with its Doppler shifts. ``restore`` puts the objects back at the end."""
        times = np.atleast_1d(np.asarray(times, float))
        tx0, rx0 = tx, rx
        tx = np.asarray(tx, float).reshape(3)
        rx = np.atleast_2d(np.asarray(rx, float))
        vt = np.zeros(3) if tx_velocity is None else np.asarray(tx_velocity, float).reshape(3)
        vr = np.zeros(rx.shape) if rx_velocity is None else np.broadcast_to(
            np.asarray(rx_velocity, float), rx.shape)
        saved = {k: (o.position.copy(), o.orientation.copy(), o.velocity.copy())
                 for k, o in self.scene.objects.items()}

        axes = [(p, p.center.copy()) for p in self.scene.pillars.values()]
        clouds = [(v, v.time, v.shift.copy()) for v in self.scene.volumes.values()]
        clocks = [(b, b.time) for b in self.scene.bodies.values()]

        def reset():
            for k, (p, q, v) in saved.items():
                o = self.scene.objects.get(k)
                if o is not None:
                    o.position, o.orientation, o.velocity = p, q, v
            for p, c in axes:
                p.center = c.copy()
            for v, t0, x0 in clouds:
                v.time, v.shift = t0, x0.copy()
            for b, t0 in clocks:
                b.time = t0
        out = []
        self._walk_from = (tx.copy(), rx.copy()) if clouds else None     # keep the leaves where they are while the antennas move
        try:
            for t in times:
                reset()
                self.scene.step(t)
                out.append(self.trace(_moved(tx0, tx, vt, t), _moved(rx0, rx, vr, t), fc, vt, vr))
        finally:
            self._walk_from = None
            if restore:
                reset()
        return out

    def _with_doppler(self, p: Paths, tx_velocity, rx_velocity, tx=None, rx=None) -> Paths:
        """Fill ``p.doppler`` (2.6). ``tx``, ``rx`` as given: antennas that a body wears bring their velocity and turn (7.7)."""
        N = p.n_rx
        vt = np.zeros(3) if tx_velocity is None else np.array(tx_velocity, float).reshape(3)
        vr = np.zeros((N, 3)) if rx_velocity is None else np.broadcast_to(
            np.asarray(rx_velocity, float), (N, 3)).copy()
        for _, w in _worn(tx):
            vt, p.tx_axes = w.velocity, w.orientation
        for i, w in _worn(rx):
            if p.rx_axes is None:
                p.rx_axes = np.repeat(np.eye(3)[None], N, 0)
            vr[i], p.rx_axes[i] = w.velocity, w.orientation
        p.tx_velocity, p.rx_velocity = vt.copy(), vr
        p.doppler = path_doppler(p.tx, p.points, p.interactions, p.dod, p.doa, p.valid, p.fc, vt, vr,
                                 list(self.scene.objects.values()) + list(self.scene.pillars.values()) + list(self.scene.bodies.values()))
        if p.sway is not None:
            p.doppler = p.doppler + p.sway
        return p

    def _single_reflections(self) -> np.ndarray:
        """The faces a path can reflect off first, and the ground: ``(K, 1)`` sequences of one face."""
        first = list(range(len(self.faces.normal))) if self._hills is None else np.nonzero(~self._ground_face)[0].tolist()
        if self.use_ground:
            first.append(GROUND)
        return np.array(first, dtype=int).reshape(-1, 1)

    def _reflecting_faces(self, tx, rx, fc: float) -> list:
        """(9.3.1) The faces (and the ground) that reflect once from ``tx`` towards any receiver of ``rx``.

        A trace also tries each wall among them together with the ground, so the paths of one
        receiver depend on the receivers traced with it. Passed to :meth:`_trace_one` as
        ``first_faces``, those of a group give a few of its receivers the paths of the whole group
        (the check of a scenario file traces some receivers again as :func:`~propagon.atlas.trace_scenario`
        traced them, in groups)."""
        self.update()
        rx = np.atleast_2d(np.asarray(rx, float))
        if not self.use_reflection or not len(rx):
            return []
        r = self._trace_sequences(np.asarray(tx, float).reshape(3), rx, self._single_reflections(), fc)
        return [] if r is None else [int(f) for f in np.unique(r["faces"][:, 0])]

    def _trace_one(self, tx, rx, fc: float, launch=None, first_faces=None) -> Paths:
        self.update()
        tx = np.asarray(tx, float).reshape(3)
        rx = np.atleast_2d(np.asarray(rx, float))
        recs = []
        free = np.zeros(len(rx), bool)
        if self.use_los or self.use_penetration or self.use_refraction:
            rec, free = self._los(tx, rx, fc)
            if rec is not None and not self.use_los:          # keep only the paths through walls
                rec = _select(rec, rec["kind"] == KIND_PENETRATION)
            if rec is not None:
                recs.append(rec)
        if self.use_penetration and not self.use_refraction:
            rec = self._penetration(tx, rx, fc, free)
            if rec is not None:
                recs.append(rec)
        n_seq = 0
        if self.use_reflection:
            first = self._single_reflections()
            r = self._trace_sequences(tx, rx, first, fc)
            valid_first = []
            if r is not None:
                recs.append(r)
                valid_first = [int(f) for f in np.unique(r["faces"][:, 0])]
            if first_faces is not None:                     # those of the receivers traced with rx (9.3.1)
                valid_first = sorted(set(valid_first).union(int(f) for f in first_faces))
            n_seq += len(first)
            if self.max_depth >= 2:
                seqs = self._reflection_sequences(tx) if launch is None else set(launch)
                if self.use_ground:
                    for f in valid_first:
                        if f != GROUND:
                            seqs.add((f, GROUND))
                            seqs.add((GROUND, f))
                seqs = {s for s in seqs if all(s[i] != s[i + 1] for i in range(len(s) - 1))}
                for m in sorted({len(q) for q in seqs}):
                    group = np.array(sorted(q for q in seqs if len(q) == m), dtype=int).reshape(-1, m)
                    r = self._trace_sequences(tx, rx, group, fc)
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
            if self.scattering_depth > 1:
                from .bounces import several_bounces
                rec = several_bounces(self, tx, rx, fc)
                if rec is not None:
                    recs.append(rec)
        if self.wall_model == "slab" and self.use_reflection and any(getattr(m, "surface", None) is not None for m in self.scene.materials):
            from .fullwave.walls import grating_paths
            rec = grating_paths(self, tx, rx, fc)
            if rec is not None:
                recs.append(rec)
        if self.use_mixed and (self.use_diffraction or self.use_scattering):
            lit_m = self._lit_edges(tx) if (self.use_diffraction and len(self.edges.length)) else []
            # mixed paths have no wall transmissions: receivers inside buildings get none
            out_rx = np.nonzero(self.scene.inside(rx) < 0)[0] if self.scene.n_buildings else np.arange(len(rx))
            if len(out_rx):
                for r in self._mixed(tx, rx[out_rx], fc, lit_m, valid_first if self.use_reflection else []):
                    r["rx"] = out_rx[r["rx"]]
                    recs.append(r)
        if self.roof_waves:
            from .rooftops import over_roofs
            recs = over_roofs(self, tx, rx, fc, recs)
        if self._hills is not None:
            from .fullwave.landscape import over_terrain
            recs = over_terrain(self, tx, rx, fc, recs, **self.terrain_waves)
        if self.scene.pillars:
            from .fullwave.creeping import around_pillars
            recs = around_pillars(self, tx, rx, fc, recs)
        if self.scene.bodies:
            from .bodies import around_bodies
            recs = around_bodies(self, tx, rx, fc, recs)
        if self.scene.volumes:
            from .volumes import through
            recs = through(self, tx, rx, fc, recs)
        if self.scene.tree_map is not None:
            from .treemap import through_trees
            recs = through_trees(self, tx, rx, fc, recs)
        return self._assemble(tx, rx, fc, recs, dict(n_sequences=n_seq, n_lit_edges=n_edges,
                                                     n_faces=len(self.faces.normal),
                                                     n_edges=len(self.edges.length)))

    def _absorbing_materials(self):
        """Bool per scene material (and the ground, last) for perfect absorbers."""
        mats = list(self.scene.materials) + [self.scene.ground_material]
        return np.array([bool(getattr(m, "absorber", False)) for m in mats])

    def _drop_absorbed(self, recs):
        """Remove paths that meet a perfect absorber: a reflection, scattering,
        diffraction or wall crossing on an absorbing material ends the path
        (absorbers still block rays like any other geometry)."""
        ab = self._absorbing_materials()
        if not ab.any():
            return recs
        ab_face = np.r_[ab[self.faces.material], False] if len(self.faces.material) else np.zeros(1, bool)
        ab_ground = bool(ab[-1])
        out = []
        for r in recs:
            n = len(r["rx"])
            if not n:
                out.append(r)
                continue
            bad = np.zeros(n, bool)
            f = np.asarray(r["faces"], int)
            if f.size:
                inter = r.get("inter")
                if inter is None:
                    code = {KIND_DIFFRACTION: INTER_DIFFRACTION, KIND_SCATTERING: INTER_SCATTERING}.get(
                        int(r["kind"][0]), INTER_REFLECTION)
                    inter = np.full(f.shape, code)
                refl = inter == INTER_REFLECTION
                fi = np.where(refl & (f >= 0) & (f < len(ab_face) - 1), f, len(ab_face) - 1)
                bad |= (refl & ab_face[fi]).any(1)
                if ab_ground:
                    bad |= (refl & (f == GROUND)).any(1)
                dif = (inter == INTER_DIFFRACTION) & (f >= 0)
                if dif.any() and len(self.edges.length):
                    e = np.clip(f, 0, len(self.edges.length) - 1)
                    m0, mn = self.edges.mat0[e], self.edges.matn[e]
                    hit = ab[np.where(m0 >= 0, m0, -1)] | ab[np.where(mn >= 0, mn, -1)]
                    bad |= (dif & hit).any(1)
            if "tiles" in r and np.size(r["tiles"]):
                tmat = self._tiles()[3]
                t = np.asarray(r["tiles"], int)
                ok = t >= 0
                tm = np.where(ok, tmat[np.clip(t, 0, max(len(tmat) - 1, 0))] if len(tmat) else -1, -1)
                bad |= (ok & ab[np.where(tm >= 0, tm, -1)] & (tm >= 0)).any(1)
            if "cross" in r and np.size(r["cross"]):
                c = np.asarray(r["cross"], int).reshape(n, -1)
                bad |= ((c >= 0) & ab_face[np.where(c >= 0, c, len(ab_face) - 1)]).any(1)
            out.append(_select(r, ~bad) if bad.any() else r)
        return out

    def _edge_ids(self):
        """One id per place of a wedge: edges of overlapping buildings on the same line, with the same
        opening and direction, share the lowest of their ids."""
        if self._edge_id_of is None or self._edge_id_of[0] is not self.edges:
            E = self.edges
            e = _canon_normal(E.e)
            foot = E.p0 - np.sum(E.p0 * e, 1)[:, None] * e
            key = np.c_[np.round(e * 1e4), np.round(foot * 1e2), np.round(E.out * 1e3), np.round(E.n * 1e3)].astype(np.int64)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            self._edge_id_of = (E, first[inv.ravel()])
        return self._edge_id_of[1]

    def _repeated(self, ridx, delay, kind, pts, fcs, its, tls):
        """True for paths that another path repeats: the same receiver, kinds of
        interaction and points (1 mm), found on two surfaces or edges that lie on top of
        each other, as where the outlines of two buildings overlap. The path of the lowest face ids stays."""
        out = np.zeros(len(ridx), bool)
        # only paths whose every point lies on a known surface, edge or tile of the scene: waves around bodies and
        # pillars can share a point and still be different waves
        known = (its == INTER_NONE) | (fcs >= 0) | (fcs == GROUND) | (tls >= 0)
        some = np.nonzero((its > INTER_NONE).any(1) & known.all(1) & np.isin(kind, (KIND_REFLECTION, KIND_DIFFRACTION, KIND_SCATTERING)))[0]
        if len(some) < 2:
            return out
        # paths of equal length to the same receiver are few: only they are compared
        order = some[np.lexsort((*fcs[some].T[::-1], delay[some], ridx[some]))]
        near = (np.diff(ridx[order]) == 0) & (np.diff(delay[order]) * SPEED_OF_LIGHT < 1e-3)
        group = np.r_[0, np.cumsum(~near)]
        order = order[np.isin(group, np.nonzero(np.bincount(group) > 1)[0])]
        if not len(order):
            return out
        edge = (its[order] == INTER_DIFFRACTION) & (fcs[order] >= 0)
        ident = np.where(edge, -1, tls[order])                    # tiles stay apart, faces do not count
        if edge.any():
            ident[edge] = self._edge_ids()[fcs[order][edge]]
        order_ids = np.lexsort(fcs[order].T[::-1])
        order, ident = order[order_ids], ident[order_ids]
        P = np.where(np.isnan(pts[order]), 0.0, pts[order]).reshape(len(order), -1)
        key = np.c_[ridx[order], its[order], ident]
        # two roundings half a step apart, so that no pair falls between two steps
        for shift in (0.0, 0.5):
            left = np.nonzero(~out[order])[0]
            k = np.c_[key[left], np.floor(P[left] * 1e3 + shift).astype(np.int64)]
            _, first = np.unique(k, axis=0, return_index=True)
            drop = np.ones(len(left), bool)
            drop[first] = False
            out[order[left[drop]]] = True
        return out

    def _assemble(self, tx, rx, fc, recs, info):
        recs = [r for r in self._drop_absorbed(recs) if r is not None and len(r["rx"])]
        N = len(rx)
        D = max(self.max_depth, 1)
        if not recs:
            z = np.zeros((N, 0))
            return Paths(tx, rx, fc, np.zeros((N, 0, 2, 2), complex), z, np.zeros((N, 0, 3)), np.zeros((N, 0, 3)),
                         z.astype(int), z.astype(int), np.zeros((N, 0, D, 3)), np.zeros((N, 0, D), int),
                         z.astype(bool), info, np.zeros((N, 0, D), int), z.astype(int))
        default_inter = {KIND_DIFFRACTION: INTER_DIFFRACTION, KIND_SCATTERING: INTER_SCATTERING}
        for r in recs:
            n, m = len(r["rx"]), r["points"].shape[1]
            if "inter" not in r:
                code = default_inter.get(int(r["kind"][0]) if n else 0, INTER_REFLECTION)
                r["inter"] = np.full((n, m), code if m else 0, int)
            if "ntrans" not in r:
                r["ntrans"] = np.zeros(n, int)
            if "sphase" not in r:
                r["sphase"] = np.ones((n, 2), complex)
            if self.scene.volumes and "sway" not in r:
                r["sway"] = np.zeros(n)
        D = max(D, max(r["points"].shape[1] for r in recs))
        T = max([max(self.max_transmissions, 1)] + [r["cross"].shape[2] for r in recs if "cross" in r])
        cat = lambda k: np.concatenate([r[k] for r in recs])     # noqa: E731
        ridx, delay = cat("rx"), cat("delay")
        pts = np.full((len(ridx), D, 3), np.nan)
        fcs = np.full((len(ridx), D), -1)
        its = np.zeros((len(ridx), D), int)
        tls = np.full((len(ridx), D), -1)
        crs = np.full((len(ridx), D + 1, T), -1)
        o = 0
        for r in recs:
            n, m = len(r["rx"]), r["points"].shape[1]
            pts[o:o + n, :m] = r["points"]
            fcs[o:o + n, :m] = r["faces"]
            its[o:o + n, :m] = r["inter"]
            if "tiles" in r:
                tls[o:o + n, :r["tiles"].shape[1]] = r["tiles"]
            if "cross" in r:
                c_ = r["cross"]
                crs[o:o + n, :c_.shape[1], :c_.shape[2]] = c_
            o += n
        order = np.lexsort((delay, ridx))
        order = order[~self._repeated(ridx, delay, cat("kind"), pts, fcs, its, tls)[order]]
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
                     valid=pad(np.ones(len(delay), bool), False), info=info,
                     interactions=pad(its, 0), transmissions=pad(cat("ntrans"), 0),
                     tiles=pad(tls, -1), crossings=pad(crs, -1), scatter_phase=pad(cat("sphase"), 1.0 + 0j),
                     sway=pad(cat("sway"), 0.0) if self.scene.volumes else None)

    @contextlib.contextmanager
    def _map(self, x, y):
        """While a grid ``x, y`` is traced: receivers up to half a cell beside a line share its slice of terrain (8.0)."""
        self.update()
        cell = [float(np.min(np.abs(np.diff(q)))) for q in (np.atleast_1d(x), np.atleast_1d(y)) if len(np.atleast_1d(q)) > 1]
        self._side = 0.5 * min(cell) if cell else None
        try:
            yield
        finally:
            self._side = None

    def coverage(self, tx, x, y, z: float = 1.5, fc: float = 28e9, tx_pol: str = "V",
                 coherent: bool = False) -> dict:
        """Path-gain map over the grid ``x`` (nx,) by ``y`` (ny,) at height ``z`` above the ground.

        Returns ``gain_db (ny, nx)`` (NaN inside buildings), ``los`` mask,
        ``n_paths``, ``delay_spread`` and the :class:`Paths`."""
        X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
        pts = np.c_[X.ravel(), Y.ravel(), np.full(X.size, float(z))]
        ter = getattr(self.scene, "terrain", None)                # z above the ground
        pts[:, 2] += self.scene.ground_z if ter is None else ter.height(pts[:, 0], pts[:, 1])
        inside = self.scene.inside(pts) >= 0 if self.scene.n_buildings else np.zeros(len(pts), bool)
        out_idx = np.nonzero(~inside)[0]
        with self._map(x, y):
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
