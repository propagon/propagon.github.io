"""Edge corrections for bodies too large for the full-wave solver: the physical
theory of diffraction (PTD).

Physical optics (PO, :func:`propagon.radar.rcs`) puts on every lit facet the
current of an infinite plane. Close to an edge the true current differs. The
difference is known in closed form for an infinite wedge, and its radiation is
that of an electric and a magnetic line current on the edge (equivalent edge
currents). They are added for every edge of a mesh:

>>> S = pg.radar.rcs(triangles, 10e9, incident=ki, edges=True)       # PO plus the edges
>>> dS = fw.edge_fields(fw.wedges(triangles), 10e9, incident=ki)     # the edges alone

The line currents are those of Michaeli ("Elimination of infinities in
equivalent edge currents, part I: fringe current components", IEEE Trans.
Antennas Propag. 34(7), 1986), derived here from the exact solution of the
wedge: the current on each face is integrated along the direction of the
grazing diffracted ray, which leaves finite values in all directions but one
(the continuation of a wave that already travels along the face). The code
keeps the current itself instead of a magnetic line current, so that nothing
special happens for a receiver in line with an edge. They hold
for any direction of the receiver, also away from Keller's cone. On the cone
they are Ufimtsev's fringe functions, :func:`fringe_2d`.

What is left out: the wave that runs from one edge to the next (strong for
narrow strips and along the face of a thin plate, where the electric field is
normal to it), tips, and multiple reflections in concave corners.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import SPEED_OF_LIGHT

__all__ = ["Wedges", "wedges", "closed_outwards", "edge_currents", "edge_fields", "fringe_2d"]


@dataclass
class Wedges:
    """Edges of a mesh with the directions of the two faces that meet there.

    ``a``, ``b (E, 3)`` the ends; ``x (E, 2, 3)`` directions in the two faces,
    away from the edge; ``n (E, 2, 3)`` normals on the outside; ``N (E,)``
    outer angle in units of 180 degrees (1.5 for the edge of a box, 2 for the
    rim of a sheet); ``solid (E,)``: the inner side is filled (closed body)."""

    a: np.ndarray
    b: np.ndarray
    x: np.ndarray
    n: np.ndarray
    N: np.ndarray
    solid: np.ndarray

    def __len__(self):
        return len(self.a)

    @property
    def length(self) -> np.ndarray:
        """Length of every edge in metres."""
        return np.linalg.norm(self.b - self.a, axis=1)

    @property
    def outwards(self) -> np.ndarray:
        """Unit vectors ``(E, 3)`` from every edge into the open."""
        u = self.n.sum(1) - self.x.sum(1)
        return u / np.linalg.norm(u, axis=1, keepdims=True)

    def split(self, longest: float) -> "Wedges":
        """The same edges in pieces no longer than ``longest`` metres."""
        n = np.maximum(1, np.ceil(self.length / longest - 1e-9)).astype(int)
        i = np.repeat(np.arange(len(n)), n)
        s = np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n)
        d = (self.b - self.a)[i] / n[i][:, None]
        a = self.a[i] + s[:, None] * d
        return Wedges(a, a + d, self.x[i], self.n[i], self.N[i], self.solid[i])


def _clean(triangles):
    """Welded ``(vertices, faces, closed)`` without degenerate triangles; closed meshes face outwards."""
    from .mom import _weld, orient
    if isinstance(triangles, tuple):
        v, f = np.asarray(triangles[0], float), np.asarray(triangles[1], int)
    else:
        t = np.asarray(triangles, float)
        v, f = t.reshape(-1, 3), np.arange(3 * len(t)).reshape(-1, 3)
    v, f = _weld(v, f, 1e-6 * float(np.ptp(v, axis=0).max()))
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    f = f[area > 1e-12 * area.max()]
    g = orient(v, f)
    return v, (f if g is None else g), g is not None


def closed_outwards(triangles):
    """Triangles ``(F, 3, 3)`` of a closed mesh with all normals outwards; ``None`` for an open one."""
    v, f, closed = _clean(triangles)
    return v[f] if closed else None


def wedges(triangles, min_bend_deg: float = 1.0) -> Wedges:
    """The edges of a mesh where its surface ends or bends outwards.

    ``triangles (F, 3, 3)`` or ``(vertices, faces)``. A closed mesh is solid. An
    open one is a thin sheet with both sides exposed: at a bend, each side
    has its own wedge (one of the two is concave and is left out). Edges that
    bend by less than ``min_bend_deg`` are flat; edges with more than two faces
    are left out."""
    from .mom import _edges
    v, f, solid = _clean(triangles)
    nor = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    nor /= np.linalg.norm(nor, axis=1, keepdims=True)
    uni, tris, _ = _edges(f)
    out = []
    for e, t in zip(uni, tris):
        if len(t) > 2:
            continue
        a, b = v[e[0]], v[e[1]]
        d = (b - a) / np.linalg.norm(b - a)
        x = []
        for q in t:
            c = v[f[q][~np.isin(f[q], e)][0]] - a
            c = c - (c @ d) * d
            x.append(c / np.linalg.norm(c))
        if len(t) == 1:                                        # rim of a sheet
            out.append((a, b, x[0], x[0], nor[t[0]], -nor[t[0]], 2.0, False))
            continue
        n1 = nor[t[0]]
        ang = np.arctan2(x[1] @ n1, x[1] @ x[0]) % (2 * np.pi)  # from face 1 through the side of its normal to face 2
        n2 = np.cross(np.cross(x[0], n1), x[1])                 # normal of face 2 on the same side
        if abs(ang - np.pi) < np.radians(min_bend_deg):
            continue
        if ang > np.pi:
            out.append((a, b, x[0], x[1], n1, -n2, ang / np.pi, solid))
        elif not solid:
            out.append((a, b, x[0], x[1], -n1, n2, 2 - ang / np.pi, False))
    if not out:
        z = np.zeros((0, 3))
        return Wedges(z, z, np.zeros((0, 2, 3)), np.zeros((0, 2, 3)), np.zeros(0), np.zeros(0, bool))
    a, b, x1, x2, n1, n2, N, s = (np.array(q) for q in zip(*out))
    return Wedges(a, b, np.stack([x1, x2], 1), np.stack([n1, n2], 1), N, s)


def fringe_2d(phi, phi0, N):
    """Ufimtsev's functions ``f1`` (electric field along the edge) and ``g1``
    (magnetic field along it): exact diffraction minus physical optics for
    incidence ``phi0`` and observation ``phi`` (radians from face 1) across the
    edge of a wedge of outer angle ``N pi``."""
    phi, phi0 = np.broadcast_arrays(np.asarray(phi, float), np.asarray(phi0, float))
    s = np.sin(np.pi / N) / N
    p = s / (np.cos(np.pi / N) - np.cos((phi - phi0) / N))
    q = s / (np.cos(np.pi / N) - np.cos((phi + phi0) / N))
    f0, g0 = np.zeros(phi.shape), np.zeros(phi.shape)
    for a, a0 in ((phi, phi0), (N * np.pi - phi, N * np.pi - phi0)):
        lit = a0 < np.pi
        d = np.cos(a) + np.cos(a0)
        f0 = f0 + np.where(lit, np.sin(a0) / d, 0)
        g0 = g0 - np.where(lit, np.sin(a) / d, 0)
    return p - q - f0, p + q - g0


def _face(ki, ks, x, n, N, total=False):
    """``(t, X_h, T_h, T_e)`` of one face, without ``2 j / k``: its current integrated
    along the grazing diffracted ray is ``X_h Z0 H_t`` in the direction ``x`` and
    ``T_h Z0 H_t + T_e E_t`` in the direction of the edge ``t = x x n``, for
    the incident fields ``E_t``, ``H_t`` along the edge."""
    t = np.cross(x, n)
    dot = lambda u, w: np.einsum("...i,...i->...", u, w)       # noqa: E731
    cb = dot(ki, t)
    sb2 = np.maximum(1 - cb ** 2, 1e-14)
    sb = np.sqrt(sb2)
    p0 = np.arctan2(-dot(ki, n), -dot(ki, x)) % (2 * np.pi)
    mu = (sb * dot(ks, x) + cb * dot(ks, t) - cb ** 2) / sb2
    near = np.abs(np.cos(p0) + mu) < 1e-5                      # PO and the exact term are both infinite here
    p0 = np.where(near, p0 + np.where(p0 > np.pi / 2, -3e-5, 3e-5), p0)
    al = np.arccos(mu + 1e-13j)
    al = np.where(np.abs(np.sin(al)) < 1e-7, al + 1e-7, al)
    ex = 1 / (N * (np.cos(p0 / N) - np.cos((np.pi - al) / N)))
    X = ex * np.sin((np.pi - al) / N) / np.sin(al)
    rim, Te = 1 / N, ex * np.sin(p0 / N)
    if not total:
        lit = p0 < np.pi
        po = np.where(lit, 1 / (np.cos(p0) + mu), 0)
        X, rim, Te = X - po, rim - lit, Te - po * np.sin(p0)
    return t, X / sb, cb / sb2 * (mu * X - rim), Te / sb2


def edge_currents(w: Wedges, ki, ks, total: bool = False):
    """Radiation of the line currents per metre of every edge, for directions
    ``ki``, ``ks (..., E, 3)`` (propagation of the incident wave, towards the receiver).

    Returns ``D (..., E, 3, 3)``: for an incident field ``e`` the part of ``D e``
    across ``ks`` is the scattered field times ``4 pi r exp(j k r)`` per metre.
    ``total=True`` leaves the PO part in: the exact edge currents of the
    wedge. Edges that the incident wave cannot reach get zero."""
    ki, ks = np.broadcast_arrays(ki, ks)
    x, n, N = w.x, w.n, w.N
    p0 = np.arctan2(-np.einsum("...i,...i->...", ki, n[:, 0]), -np.einsum("...i,...i->...", ki, x[:, 0])) % (2 * np.pi)
    out = np.zeros(ki.shape + (3,), complex)
    ok = p0 < N * np.pi
    if not np.any(ok):
        return out
    at = np.nonzero(ok)
    e = at[-1]
    i, s = ki[at], ks[at]
    D = np.zeros((len(e), 3, 3), complex)
    for q in range(2):
        t, Xh, Th, Te = _face(i, s, x[e, q], n[e, q], N[e], total)
        h = np.cross(t, i)                                     # Z0 H_t = t . (ki x e) = (t x ki) . e
        D += np.einsum("pi,pj->pij", Xh[:, None] * x[e, q] + Th[:, None] * t, h) + np.einsum("pi,pj->pij", Te[:, None] * t, t)
    out[at] = 2 * D                                            # -j k (2 j / k)
    return out


def _seen(w, points, i, o, far, blocked):
    """True where neither the incident ray nor the ray to the receiver hits another part."""
    p = points + 1e-3 * w.outwards
    see = np.ones(i.shape[:2], bool)
    for d, L, back in ((-i, far[0], False), (o, far[1], True)):
        a = np.arctan2(np.einsum("kei,ei->ke", d, w.n[:, 0]), np.einsum("kei,ei->ke", d, w.x[:, 0])) % (2 * np.pi)
        q, e = np.nonzero(see & (a < w.N * np.pi))             # a receiver behind the edge is in the shadow the edge helps to form
        if not back:
            see[a >= w.N * np.pi] = False
        if len(q):
            see[q, e] = ~blocked(p[e], d[q, e], L[q, e])
    return see


def edge_fields(w: Wedges, fc: float, incident=None, scattered=None, reference=(0.0, 0.0, 0.0), source=None, observer=None,
                blocked=None, total: bool = False, chunk: int = 64) -> np.ndarray:
    """Scattering matrices ``(K, 2, 2)`` of the edges alone, in the conventions of
    :meth:`propagon.fullwave.mom.Solution.scattering`.

    ``incident``, ``scattered (K, 3)`` directions or, close to the body,
    ``source``, ``observer (K, 3)`` points (see :func:`propagon.radar.rcs`).
    ``blocked(o, d, length) -> bool (P,)`` tells whether something stands within
    ``length`` metres of the points ``o`` in the directions ``d``."""
    from ..radar import _basis, _unit
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    ref = np.asarray(reference, float)
    near = source is not None
    if near:
        src = np.atleast_2d(np.asarray(source, float))
        obs = src if observer is None else np.atleast_2d(np.asarray(observer, float))
        src, obs = np.broadcast_arrays(src, obs)
        ki, ks = _unit(ref - src), _unit(obs - ref)
        R1, R2 = np.linalg.norm(ref - src, axis=1), np.linalg.norm(obs - ref, axis=1)
        if len(w):
            mid = 0.5 * (w.a + w.b)
            d = min(np.linalg.norm(mid[None] - p[:, None], axis=2).min() for p in (src, obs))
            w = w.split(max(0.3 * np.sqrt(2 * np.pi / k * max(d, 1e-9)), 1e-3 * float(w.length.max())))
    else:
        ki = _unit(np.atleast_2d(incident))
        ks = -ki if scattered is None else _unit(np.atleast_2d(scattered))
        ki, ks = np.broadcast_arrays(ki, ks)
    S = np.zeros((len(ki), 2, 2), complex)
    if not len(w):
        return S
    Bi, Bs = _basis(-ki), _basis(ks)
    mid, half, L = 0.5 * (w.a + w.b) - ref, 0.5 * (w.b - w.a), w.length
    for s in range(0, len(ki), chunk):
        sl = slice(s, min(len(ki), s + chunk))
        if near:
            di, do = mid[None] + ref - src[sl, None], obs[sl, None] - mid[None] - ref
            Li, Lo = np.linalg.norm(di, axis=2), np.linalg.norm(do, axis=2)
            i, o = di / Li[..., None], do / Lo[..., None]
            ph = -k * ((Li - R1[sl, None]) + (Lo - R2[sl, None]))
            amp = R1[sl, None] * R2[sl, None] / (Li * Lo)
        else:
            i, o = np.broadcast_to(ki[sl, None], (sl.stop - s, len(L), 3)), np.broadcast_to(ks[sl, None], (sl.stop - s, len(L), 3))
            ph = k * np.einsum("kei,ei->ke", o - i, mid)
            amp = 1.0
        D = edge_currents(w, i, o, total)
        a = amp * L * np.exp(1j * ph) * np.sinc(k * np.einsum("kei,ei->ke", o - i, half) / np.pi)
        if blocked is not None:
            a = a * _seen(w, mid + ref, i, o, (Li, Lo) if near else (np.full(i.shape[:2], np.inf),) * 2, blocked)
        S[sl] = np.einsum("kri,keij,kcj,ke->krc", Bs[sl], D, Bi[sl], a, optimize=True)
    return S / np.sqrt(4 * np.pi)
