"""Method of moments with triangles (RWG functions).

The unknowns are the electric current ``J`` on every surface and, on
dielectric bodies, the magnetic current ``M``. Each interior edge of the mesh
carries one Rao-Wilton-Glisson function (Rao, Wilton and Glisson,
"Electromagnetic scattering by surfaces of arbitrary shape", IEEE Trans.
Antennas Propag. 30(3), 1982), tested with the same functions (Galerkin):

* perfect conductors, open or closed, wires as narrow strips and junctions of
  several sheets: electric-field integral equation (EFIE);
* closed perfect conductors without ports: combined-field equation (CFIE),
  free of interior resonances;
* closed homogeneous dielectric bodies with loss, next to conductors: the
  PMCHWT equations (Poggio-Miller-Chang-Harrington-Wu-Tsai);
* an infinite conducting ground plane ``z = 0`` by image theory.

Ports are delta gaps: a voltage across one or more edges.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import rtcore
from ..geometry import SPEED_OF_LIGHT, phi_hat, theta_hat, unit_vector
from . import kernels
from .integrals import inner_far, inner_near, triangle_points

__all__ = ["Body", "Port", "Model", "Solution", "Factor", "ETA0"]

ETA0 = 4e-7 * np.pi * SPEED_OF_LIGHT
_MIRROR = np.array([1.0, 1.0, -1.0])


@dataclass
class Body:
    """A surface mesh: ``vertices (V, 3)`` in metres and ``faces (F, 3)``.

    ``material=None`` is a perfect conductor (open or closed). Otherwise the
    body is a closed, homogeneous dielectric: a complex relative permittivity
    (``eps' - j eps''``), a :class:`~propagon.materials.Material` or the name
    of one."""

    vertices: np.ndarray
    faces: np.ndarray
    material: object = None
    name: str = ""

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, float).reshape(-1, 3)
        self.faces = np.asarray(self.faces, int).reshape(-1, 3)

    def permittivity(self, fc: float) -> complex:
        if self.material is None:
            raise ValueError("a perfect conductor has no permittivity")
        if isinstance(self.material, (int, float, complex, np.number)):
            e = complex(self.material)
        else:
            from ..materials import get_material
            m = get_material(self.material) if isinstance(self.material, str) else self.material
            e = complex(m.permittivity(fc, warn=False))
        if e.imag > 0:
            raise ValueError("lossy permittivity is eps' - j eps'' (negative imaginary part)")
        return e

    def moved(self, offset=(0.0, 0.0, 0.0), rotation=None) -> "Body":
        """Copy turned by the matrix ``rotation (3, 3)`` and then shifted."""
        v = self.vertices if rotation is None else self.vertices @ np.asarray(rotation, float).T
        return Body(v + np.asarray(offset, float), self.faces.copy(), self.material, self.name)

    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]


@dataclass
class Port:
    """A delta-gap feed across mesh edges.

    ``edges``: list of point pairs ``(a, b)`` in metres, each an edge of the
    mesh (or, with a ground plane, an edge that stands on it).
    ``direction``: the direction of positive current through the gap."""

    edges: list
    direction: tuple
    name: str = ""

    def moved(self, offset=(0.0, 0.0, 0.0), rotation=None) -> "Port":
        R = np.eye(3) if rotation is None else np.asarray(rotation, float)
        o = np.asarray(offset, float)
        return Port([(R @ np.asarray(a, float) + o, R @ np.asarray(b, float) + o) for a, b in self.edges],
                    tuple(R @ np.asarray(self.direction, float)), self.name)


class Factor:
    """A system matrix ready for many right-hand sides: LU factors with SciPy
    when it is installed, else the inverse."""

    def __init__(self, Z):
        self.n = len(Z)
        try:
            from scipy.linalg import lu_factor
            self._lu, self._inv = lu_factor(Z, check_finite=False), None
        except ImportError:
            self._lu, self._inv = None, np.linalg.inv(Z)

    def solve(self, b):
        if self._lu is None:
            return self._inv @ b
        from scipy.linalg import lu_solve
        return lu_solve(self._lu, b, check_finite=False)


def _weld(v, f, tol):
    key = np.round(v / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return v[first], inv.reshape(-1)[f]


def _edges(f):
    """Unique edges ``(E, 2)`` and, per edge, the list of (triangle, local edge)."""
    e = np.concatenate([f[:, [1, 2]], f[:, [2, 0]], f[:, [0, 1]]])       # local edge i is opposite vertex i
    tri = np.tile(np.arange(len(f)), 3)
    loc = np.repeat(np.arange(3), len(f))
    s = np.sort(e, 1)
    uni, inv = np.unique(s, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    o = np.argsort(inv, kind="stable")
    cuts = np.cumsum(np.bincount(inv, minlength=len(uni)))[:-1]
    return uni, np.split(tri[o], cuts), np.split(loc[o], cuts)


def orient(v, f):
    """Faces of a closed mesh turned so that all normals point outwards, or
    ``None`` when the mesh is not closed."""
    f = f.copy()
    uni, tris, locs = _edges(f)
    if any(len(t) != 2 for t in tris):
        return None
    nb = [[] for _ in f]
    for (a, b), t in zip(uni, tris):
        nb[t[0]].append((t[1], a, b))
        nb[t[1]].append((t[0], a, b))

    def has(t, a, b):
        p = f[t]
        return any(p[i] == a and p[(i + 1) % 3] == b for i in range(3))
    seen = np.zeros(len(f), bool)
    for s in range(len(f)):
        if seen[s]:
            continue
        seen[s] = True
        part, stack = [s], [s]
        while stack:
            t = stack.pop()
            for q, a, b in nb[t]:
                if not seen[q]:
                    if has(t, a, b) == has(q, a, b):
                        f[q] = f[q][::-1]
                    seen[q] = True
                    part.append(q)
                    stack.append(q)
        p = v[f[part]]
        if np.einsum("ti,ti->", p[:, 0], np.cross(p[:, 1], p[:, 2])) < 0:
            f[part] = f[part][:, ::-1]
    return f


class _Surface:
    """RWG functions on one mesh: ``tp``/``tm`` triangles and ``lp``/``lm`` local edges."""

    def __init__(self, v, f, ground, closed_required=False, parts=None):
        self.closed = False
        g = orient(v, f)
        if g is not None:
            f, self.closed = g, True
        elif closed_required:
            raise ValueError("a dielectric body needs a closed mesh")
        self.solid = np.full(len(f), self.closed)        # triangles of closed bodies, their normals point outwards
        if g is None and parts is not None:
            f = f.copy()
            for a, b in zip(parts[:-1], parts[1:]):
                g = orient(v, f[a:b])
                if g is not None:
                    f[a:b], self.solid[a:b] = g, True
        self.v, self.f = v, f
        self.T = v[f]
        c = np.cross(self.T[:, 1] - self.T[:, 0], self.T[:, 2] - self.T[:, 0])
        a2 = np.linalg.norm(c, axis=1)
        if np.any(a2 <= 0):
            raise ValueError("the mesh has a triangle without area")
        self.area, self.n = a2 / 2, c / a2[:, None]
        self.len = np.linalg.norm(self.T[:, [2, 0, 1]] - self.T[:, [1, 2, 0]], axis=2)       # (F, 3)
        size = float(np.ptp(v, axis=0).max())
        uni, tris, locs = _edges(f)
        rows = []
        for e, t, lo in zip(uni, tris, locs):
            for q in range(1, len(t)):                   # a junction of n sheets has n - 1 functions
                rows.append((t[0], lo[0], t[q], lo[q], e[0], e[1]))
            if len(t) == 1 and ground and np.all(np.abs(v[e, 2]) < 1e-9 * size):
                rows.append((t[0], lo[0], -1, 0, e[0], e[1]))         # current that flows into the ground plane
        if not rows:
            raise ValueError("the mesh has no interior edge to carry a current")
        r = np.array(rows, int)
        self.tp, self.lp, self.tm, self.lm = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
        self.edge = r[:, 4:]
        self.elen = np.linalg.norm(v[self.edge[:, 0]] - v[self.edge[:, 1]], axis=1)
        self.N = len(r)

    def gather(self, L):
        """Local matrix ``(..., 3F)`` of triangle functions -> RWG columns ``(..., N)``."""
        out = L[..., 3 * self.tp + self.lp].copy()
        ok = self.tm >= 0
        out[..., ok] -= L[..., 3 * self.tm[ok] + self.lm[ok]]
        return out

    def local(self, x):
        """RWG coefficients ``(N, K)`` -> triangle functions ``(F, 3, K)``."""
        c = np.zeros((len(self.f) * 3, x.shape[1]), complex)
        np.add.at(c, 3 * self.tp + self.lp, x)
        ok = self.tm >= 0
        np.add.at(c, 3 * self.tm[ok] + self.lm[ok], -x[ok])
        return c.reshape(-1, 3, x.shape[1])

    def moments(self, x):
        """Current as ``J(r) = c r - b`` on every triangle: ``c (F, K)``, ``b (F, 3, K)``;
        its divergence is ``2 c``."""
        s = self.local(x) * (self.len / (2 * self.area[:, None]))[..., None]
        return s.sum(1), np.einsum("fik,fic->fck", s, self.T)


def _near_pairs(A: _Surface, TB, factor):
    ca, cb = A.T.mean(1), TB.mean(1)
    ra = np.linalg.norm(A.T - ca[:, None], axis=2).max(1)
    rb = np.linalg.norm(TB - cb[:, None], axis=2).max(1)
    out = []
    for s in range(0, len(ca), 512):
        d = np.linalg.norm(ca[s:s + 512, None] - cb[None], axis=2)
        i, j = np.nonzero(d < factor * (ra[s:s + 512, None] + rb[None]))
        out.append(np.stack([i + s, j]))
    return np.concatenate(out, 1)


def _local_blocks(a, w, TA, nA, lenA, areaA, TB, lenB, areaB, g0, g1, gg, k, kind):
    """Triangle-pair blocks from the inner integrals.

    ``a (P, m, 3)`` test points; inner integrals ``(P, m, Q[, 3])`` (Q = 1 for
    paired near triangles). Returns ``(L, K)``, each ``(P, 3, Q, 3)`` or
    ``None``; ``kind`` holds "L", "K" and/or "nK" (tested with ``f x n``)."""
    pre_a = lenA / 2                                      # l / (2 A) times A of the outer integral
    sb = lenB / (2 * areaB[..., None])
    scale = pre_a[:, :, None, None] * (sb[None, None] if TB.ndim == 3 else sb[:, None])
    L = K = None
    if "L" in kind:
        s = X = Y = t = 0
        for m in range(len(w)):
            am, gm = w[m] * a[:, m, None], g0[:, m]
            s = s + w[m] * gm
            X = X + w[m] * g1[:, m]
            Y = Y + am * gm[..., None]
            t = t + np.sum(am * g1[:, m], -1)
        VX = sum(TA[:, :, None, c] * X[:, None, :, c] for c in range(3))
        L = np.empty(VX.shape + (3,), complex)
        for j in range(3):
            v = TB[..., j, :]                              # (Q, 3) or (P, 1, 3)
            YV = np.sum(Y * v, -1)
            VV = sum(TA[:, :, None, c] * (v[None, None, :, c] if TB.ndim == 3 else v[:, None, :, c]) for c in range(3))
            L[..., j] = scale[..., j] * (1j * k * (t[:, None] - VX - YV[:, None] + s[:, None] * VV)
                                         + (4 / (1j * k)) * s[:, None])
    if "K" in kind or "nK" in kind:
        b = a[:, :, None] - TA[:, None]                   # (P, m, 3, 3)
        if "nK" in kind:
            b = np.cross(b, nA[:, None, None])
        c0 = D = 0
        for m in range(len(w)):
            bm, I = w[m] * b[:, m, :, None], gg[:, m, None]                      # (P, 3, 1, 3), (P, 1, Q, 3)
            x = np.stack([bm[..., (c + 1) % 3] * I[..., (c + 2) % 3] - bm[..., (c + 2) % 3] * I[..., (c + 1) % 3]
                          for c in range(3)], -1)                                # b x I
            D = D + x
            c0 = c0 + np.sum(a[:, m, None, None] * x, -1)                        # I . (a x b) = a . (b x I)
        K = np.empty(c0.shape + (3,), complex)
        for j in range(3):
            v = TB[..., j, :]
            K[..., j] = scale[..., j] * (c0 - np.sum(D * (v if TB.ndim == 3 else v[:, None]), -1))
    return L, K


def _operators(A: _Surface, B: _Surface, k, kind=("L",), mirror=False, near=1.5, block=3_000_000, scale=(None, None)):
    """``L`` and ``K`` between the RWG functions of two surfaces:
    ``L f = j k int G f + (1 / j k) ...`` (so that ``E = -eta L J``) and
    ``K f = int grad G x f`` (principal value). ``scale (F, 3)``: weights of
    both for every edge of every test triangle."""
    TB = B.T * _MIRROR if mirror else B.T
    P, Q = len(A.T), len(TB)
    grad = "K" in kind or "nK" in kind
    npairs = _near_pairs(A, TB, near)
    npairs = npairs[:, np.lexsort((npairs[1], npairs[0]))]
    a3, w3 = triangle_points(A.T, 3)
    a7, w7 = triangle_points(A.T, 7)
    out = [np.zeros((A.N, B.N), complex) if use else None for use in ("L" in kind, grad)]
    fast = kernels.HAVE_NUMBA and rtcore.USE_KERNELS
    if fast:
        bA = a3[:, :, None] - A.T[:, None]
        if "nK" in kind:
            bA = np.cross(bA, A.n[:, None, None])
        ptsB = triangle_points(TB, 3)[0]
        r = np.r_[3 * B.tp + B.lp, (3 * B.tm + B.lm)[B.tm >= 0]]
        col, sgn = np.r_[np.arange(B.N), np.nonzero(B.tm >= 0)[0]], np.r_[np.ones(B.N), -np.ones(int((B.tm >= 0).sum()))]
        o = np.argsort(r, kind="stable")
        col, sgn, start = col[o], sgn[o], np.r_[0, np.cumsum(np.bincount(r, minlength=3 * Q))]
        none = np.zeros((0, 0), complex)
    step = max(1, block // (Q * 9) if not fast else 5 * block // (3 * B.N * (2 if grad else 1)))
    for s in range(0, P, step):
        sl = slice(s, min(P, s + step))
        p = sl.stop - s
        i0, i1 = np.searchsorted(npairs[0], [s, sl.stop])
        if fast:
            rows = [none if Z is None else np.zeros((3 * p, B.N), complex) for Z in out]
            kernels.far_rows(a3[sl], A.T[sl], A.len[sl], bA[sl], ptsB, TB, B.len, B.area, float(np.real(k)),
                             float(np.imag(k)), "L" in kind, grad, col, sgn, start, B.N, npairs[1, i0:i1],
                             np.searchsorted(npairs[0, i0:i1], np.arange(s, sl.stop + 1)), *rows)
        else:
            g0, g1, gg = inner_far(a3[sl].reshape(-1, 3), TB, B.area, k, 3, grad)
            blocks = list(_local_blocks(a3[sl], w3, A.T[sl], A.n[sl], A.len[sl], A.area[sl], TB, B.len, B.area,
                                        g0.reshape(p, 3, Q), g1.reshape(p, 3, Q, 3),
                                        gg.reshape(p, 3, Q, 3) if grad else None, k, kind))
        for c in range(i0, i1, 20000):
            i, j = npairs[:, c:min(c + 20000, i1)]
            h0, h1, hg = inner_near(a7[i], TB[j], B.area[j], k, 7, grad)
            nb = _local_blocks(a7[i], w7, A.T[i], A.n[i], A.len[i], A.area[i], TB[j][:, None], B.len[j][:, None],
                               B.area[j][:, None], h0[:, :, None], h1[:, :, None],
                               hg[:, :, None] if grad else None, k, kind)
            for q, part in enumerate(nb):
                if part is None:
                    continue
                if not fast:
                    blocks[q][i - s, :, j] = part[:, :, 0]
                    continue
                e = (3 * j[:, None] + np.arange(3)).ravel()                      # source (triangle, edge)
                n = start[e + 1] - start[e]
                src = np.repeat(np.arange(len(e)), n)
                pos = start[e][src] + np.arange(len(src)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
                val = np.moveaxis(part[:, :, 0], 1, 2).reshape(-1, 3)[src] * sgn[pos][:, None]          # (entries, 3)
                rr = 3 * (np.repeat(i, 3)[src] - s)[:, None] + np.arange(3)
                np.add.at(rows[q].reshape(-1), rr * B.N + col[pos][:, None], val)
        if not fast:
            rows = [None if loc is None else B.gather(loc.reshape(3 * p, 3 * Q)) for loc in blocks]
        for Z, row, sc in zip(out, rows, scale):
            if Z is None:
                continue
            if sc is not None:
                row *= sc[sl].reshape(-1, 1)
            m = np.nonzero((A.tp >= s) & (A.tp < sl.stop))[0]
            Z[m] += row[3 * (A.tp[m] - s) + A.lp[m]]
            m = np.nonzero((A.tm >= s) & (A.tm < sl.stop))[0]
            Z[m] -= row[3 * (A.tm[m] - s) + A.lm[m]]
    return out


def _add_gram(Z, A: _Surface, scale):
    """Add ``scale int f_m . f_n`` on one surface to ``Z`` in place (``scale``: a number or ``(F, 3)``, one for every test edge)."""
    a, w = triangle_points(A.T, 3)
    b = (a[:, :, None] - A.T[:, None]) * (A.len / (2 * A.area[:, None]))[:, None, :, None]
    g = np.einsum("m,pmic,pmjc,pi->pij", w, b, b, np.broadcast_to(scale, (len(A.f), 3)) * A.area[:, None], optimize=True)
    fn = [[[] for _ in range(3)] for _ in range(len(A.f))]                       # functions of every (triangle, edge)
    for n in range(A.N):
        fn[A.tp[n]][A.lp[n]].append((n, 1.0))
        if A.tm[n] >= 0:
            fn[A.tm[n]][A.lm[n]].append((n, -1.0))
    for t, e in enumerate(fn):
        for i in range(3):
            for m, sm in e[i]:
                for j in range(3):
                    for n, sn in e[j]:
                        Z[m, n] += sm * sn * g[t, i, j]


class Model:
    """Bodies, ports and an optional ground plane, ready to solve.

    ``bodies``: one or more :class:`Body`. All perfect conductors are joined
    into one mesh (vertices closer than ``tol`` metres are merged, so parts
    that share edges are connected); every dielectric body is separate and
    must not touch the others. ``ports``: :class:`Port` list. ``ground=True``
    adds a perfectly conducting plane at ``z = 0``; everything is above it."""

    def __init__(self, bodies, ports=(), ground: bool = False, tol: float | None = None):
        self.bodies = [bodies] if isinstance(bodies, Body) else list(bodies)
        self.ports = [ports] if isinstance(ports, Port) else list(ports)
        self.ground = bool(ground)
        allv = np.concatenate([b.vertices for b in self.bodies])
        self.size = float(np.linalg.norm(np.ptp(allv, axis=0)))
        self.tol = 1e-7 * self.size if tol is None else float(tol)
        self._cfie = 0.0
        if ground and allv[:, 2].min() < -self.tol:
            raise ValueError("with a ground plane every body must be at z >= 0")
        metal = [b for b in self.bodies if b.material is None]
        self.metal = None
        if metal:
            off = np.cumsum([0] + [len(b.vertices) for b in metal])
            v, f = _weld(np.concatenate([b.vertices for b in metal]),
                         np.concatenate([b.faces + o for b, o in zip(metal, off)]), self.tol)
            self.metal = _Surface(v, f, self.ground, parts=np.cumsum([0] + [len(b.faces) for b in metal]))
        self.dielectrics = []
        for b in self.bodies:
            if b.material is not None:
                v, f = _weld(b.vertices, b.faces, self.tol)
                self.dielectrics.append((b, _Surface(v, f, False, closed_required=True)))
        self._gaps = [self._gap(p) for p in self.ports]

    @property
    def n_unknowns(self) -> int:
        return (self.metal.N if self.metal else 0) + 2 * sum(s.N for _, s in self.dielectrics)

    def max_edge(self) -> float:
        """Longest mesh edge in metres (keep it below a tenth of the wavelength)."""
        s = ([self.metal] if self.metal else []) + [x for _, x in self.dielectrics]
        return float(max(x.len.max() for x in s))

    def _gap(self, port):
        S = self.metal
        if S is None:
            raise ValueError("a port needs a conductor")
        d = np.asarray(port.direction, float)
        d = d / np.linalg.norm(d)
        g = np.zeros(S.N)
        for a, b in port.edges:
            ends = np.array([a, b], float)
            dist = np.linalg.norm(S.v[None] - ends[:, None], axis=2)
            ij = np.sort(dist.argmin(1))
            if dist.min(1).max() > max(self.tol * 10, 1e-6 * self.size):
                raise ValueError(f"port edge {np.round(ends, 6).tolist()} is not an edge of the mesh")
            m = np.nonzero((S.edge == ij).all(1))[0]
            if not len(m):
                raise ValueError(f"port edge {np.round(ends, 6).tolist()} is not an interior edge of the mesh")
            mid, e = ends.mean(0), (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])

            def along(t):                                    # how far triangle t leaves the edge in the direction d
                u = S.T[t].mean(0) - mid
                u = u - (u @ e) * e
                return u @ d / np.linalg.norm(u)
            above = 0.9 * max(along(t) for q in m for t in (S.tp[q], S.tm[q]) if t >= 0)
            for q in m:
                up, um = along(S.tp[q]) > above > 0, S.tm[q] >= 0 and along(S.tm[q]) > above > 0
                if up != um:                             # the function crosses the gap
                    g[q] = S.elen[q] * (-1.0 if up else 1.0)
        if not np.any(g):
            raise ValueError("the port direction must cross its edges")
        return g

    def _weights(self, alpha, k):
        """Weight ``(F, 3)`` of the magnetic part in the mixed formulation, for the
        current across every edge of every triangle.

        Both sides of an edge need the same weight, or its line charge would not
        cancel. Where a sheet or a wire touches a closed body the current is
        singular, and the magnetic part converges slowly with the mesh. The
        electric part holds alone there, up to an eighth of a wavelength away."""
        S = self.metal
        if S is None or self.dielectrics:
            raise ValueError("the mixed formulation is for conductors only")
        c = np.zeros((len(S.f), 3))
        _, inv, n = np.unique(S.edge, axis=0, return_inverse=True, return_counts=True)
        joint = n[inv.reshape(-1)] > 1
        on = ~joint & (S.tm >= 0) & S.solid[S.tp] & S.solid[S.tm]
        if joint.any():
            mid = 0.5 * (S.v[S.edge[:, 0]] + S.v[S.edge[:, 1]])
            foot = np.unique(mid[joint], axis=0)
            reach = max(2 * np.pi / k / 8, 2 * float(S.elen.mean()))
            for i in range(0, len(foot), 64):
                at = np.nonzero(on)[0]
                on[at] = np.linalg.norm(mid[at, None] - foot[None, i:i + 64], axis=2).min(1) > reach
        c[S.tp[on], S.lp[on]] = c[S.tm[on], S.lm[on]] = 1 - alpha
        return c

    def matrix(self, fc: float, formulation: str = "auto", alpha: float = 0.8) -> np.ndarray:
        """System matrix at ``fc`` (Hz); see :meth:`solve`."""
        k0 = 2 * np.pi * fc / SPEED_OF_LIGHT
        S, D = self.metal, self.dielectrics
        self._cfie = 0.0
        if formulation == "mixed":
            c = self._weights(alpha, k0)
            Z = 0
            for mirror in ((False, True) if self.ground else (False,)):
                L, K = _operators(S, S, k0, ("L", "nK"), mirror, scale=(1 - c, -c))
                L += K
                Z = Z + (-ETA0 if mirror else ETA0) * L
            _add_gram(Z, S, 0.5 * ETA0 * c)
            self._cfie = c
            return Z
        if formulation == "auto":
            formulation = "cfie" if S is not None and S.closed and not D and not self.ports and not self.ground \
                else "efie"
        if formulation == "cfie":
            if S is None or not S.closed or D or self.ports or self.ground:
                raise ValueError("the combined-field equation needs one closed conductor without ports or ground")
            L, K = _operators(S, S, k0, ("L", "nK"))
            self._cfie = 1 - alpha
            L *= ETA0 * alpha                              # in place: these arrays can take gigabytes
            K *= -ETA0 * (1 - alpha)                       # f . (n x K J) = (f x n) . (K J)
            L += K
            _add_gram(L, S, 0.5 * ETA0 * (1 - alpha))
            return L
        if formulation != "efie":
            raise ValueError("formulation is 'auto', 'efie', 'cfie' or 'mixed'")
        if S is not None and not D and not self.ground:
            Z = _operators(S, S, k0)[0]
            Z *= ETA0
            return Z
        surf = ([S] if S is not None else []) + [s for _, s in D]
        nj = [s.N for s in surf]
        first_d = 0 if S is None else 1
        oj = np.cumsum([0] + nj)
        om = {i: oj[-1] + sum(nj[first_d:i]) for i in range(first_d, len(surf))}
        Z = np.zeros((self.n_unknowns, self.n_unknowns), complex)
        for a, A in enumerate(surf):
            ra = slice(oj[a], oj[a + 1])
            for b, B in enumerate(surf):
                rb = slice(oj[b], oj[b + 1])
                both = a in om or b in om
                for mirror in ((False, True) if self.ground else (False,)):
                    L, K = _operators(A, B, k0, ("L", "K") if both else ("L",), mirror)
                    sj, sm = (-1.0, 1.0) if mirror else (1.0, 1.0)      # images of J and M
                    Z[ra, rb] += sj * ETA0 * L
                    if b in om:
                        Z[ra, slice(om[b], om[b] + B.N)] += sm * ETA0 * K
                    if a in om:
                        rm = slice(om[a], om[a] + A.N)
                        Z[rm, rb] -= sj * ETA0 * K
                        if b in om:
                            Z[rm, slice(om[b], om[b] + B.N)] += sm * ETA0 * L
                if a == b and a in om:                      # inside of the body
                    nr = np.sqrt(D[a - first_d][0].permittivity(fc) + 0j)      # Im <= 0
                    L, K = _operators(A, A, k0 * nr, ("L", "K"))
                    rm = slice(om[a], om[a] + A.N)
                    Z[ra, ra] += ETA0 / nr * L
                    Z[ra, rm] += ETA0 * K
                    Z[rm, ra] -= ETA0 * K
                    Z[rm, rm] += ETA0 * nr * L
        return Z

    def solve(self, fc: float, incident=None, polarization=None, formulation: str = "auto", alpha: float | None = None,
              max_unknowns: int = 12000, factor=None, method: str = "auto", tol: float = 1e-3) -> "Solution":
        """Solve the currents at ``fc`` (Hz).

        With ports, one solution per port for 1 V across it (the others
        shorted). With ``incident (K, 3)`` (propagation directions), two
        solutions per direction: 1 V/m plane waves polarised along theta and
        phi of the direction back to the source, the bases of
        :func:`propagon.radar.rcs`. ``polarization (K, 3)`` instead gives one
        solution per direction with that electric field.

        ``formulation``: ``"efie"``, ``"cfie"`` (closed conductors), ``"mixed"``
        (the combined equation on closed bodies, the electric one on open
        sheets and wires and where these touch a body) or ``"auto"``. ``alpha`` weighs
        the electric part of the combined equation: 0.8 for the direct method;
        0.6 for the fast one, which then needs half as many steps.

        ``method``: ``"direct"`` stores the whole matrix; ``"fast"``
        (:mod:`~propagon.fullwave.fast`, conductors only) needs far less memory
        and solves step by step until the residual is below ``tol``; ``"auto"``
        takes the direct method up to 6,000 unknowns and for dielectric bodies.
        ``factor``: the result of :meth:`factor` at the same frequency, to reuse it."""
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        ki = None
        if incident is None:
            if not self.ports:
                raise ValueError("give a port or an incident direction")
        else:
            ki = np.atleast_2d(np.asarray(incident, float))
            ki = ki / np.linalg.norm(ki, axis=1, keepdims=True)
        Z = None
        if factor is None:
            if self._method(method, max_unknowns) == "fast":
                factor = self.factor(fc, formulation, alpha, "fast", tol)
            elif self.n_unknowns > max_unknowns:
                raise MemoryError(f"{self.n_unknowns} unknowns need {self.n_unknowns ** 2 * 16 / 1e9:.1f} GB; use "
                                  + ("" if self.dielectrics else "method='fast', ") + "a coarser mesh, or raise max_unknowns")
            else:
                Z = self.matrix(fc, formulation, 0.8 if alpha is None else alpha)
        n = self.n_unknowns
        cols, exc = [], []
        if ki is None:
            S = self.metal                                # the gap is tested with the electric part
            w = 1 - np.broadcast_to(self._cfie, (len(S.f), 3))[S.tp, S.lp]
            for g in self._gaps:
                v = np.zeros(n, complex)
                v[:len(g)] = g * w
                cols.append(v)
        else:
            if polarization is None:
                from ..radar import _basis
                exc = [(d, e) for d, B in zip(ki, _basis(-ki)) for e in B]
            else:
                exc = list(zip(ki, np.broadcast_to(np.asarray(polarization, float), ki.shape)))
            cols = [self.tested(plane_wave(k, d, e)) for d, e in exc]
        b = np.array(cols).T
        x = np.linalg.solve(Z, b) if factor is None else factor.solve(b)
        return Solution(self, float(fc), x, exc)

    def _method(self, method, limit=12000):
        if method == "auto":
            if self.dielectrics or self.n_unknowns <= 6000:
                return "direct"
            try:
                import scipy.sparse  # noqa: F401
            except ImportError as e:
                if self.n_unknowns <= limit:
                    return "direct"
                raise ImportError(f"{self.n_unknowns} unknowns need the fast method, and that one needs SciPy: "
                                  f"pip install propagon[fast]") from e
            return "fast"
        if method not in ("direct", "fast"):
            raise ValueError("method is 'auto', 'direct' or 'fast'")
        if method == "fast" and self.dielectrics:
            raise ValueError("the fast method is for conductors only")
        return method

    def factor(self, fc: float, formulation: str = "auto", alpha: float | None = None, method: str = "auto", tol: float = 1e-3, **options):
        """The system at ``fc``, prepared for ``solve(..., factor=)`` with many
        excitations one after the other. ``options`` of the fast method:
        ``spacing``, ``order`` and ``reach`` of its grid."""
        if self._method(method) == "direct":
            return Factor(self.matrix(fc, formulation, 0.8 if alpha is None else alpha))
        from .fast import FastFactor
        if formulation == "cfie" and not self.metal.closed:
            raise ValueError("the combined-field equation needs closed conductors")
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        self._cfie = self._weights(1.0 if formulation == "efie" else 0.6 if alpha is None else alpha, k)
        return FastFactor(self.metal, k, self._cfie, self.ground, tol, ETA0, **options)

    def tested(self, wave, reaction: bool = False) -> np.ndarray:
        """An incident field tested with every function: the right-hand side.

        ``wave(r) -> (E, eta0 H)`` for points ``r (..., 3)``. ``reaction=True``
        gives instead the vector ``u`` whose product with the currents, ``u . x``,
        is the reaction ``int J . E - M . H`` on that wave (reciprocity: what a
        source of the wave receives from the body)."""
        S = self.metal
        parts, mparts = [], []
        surf = ([(S, False)] if S is not None else []) + [(s, True) for _, s in self.dielectrics]
        for A, diel in surf:
            a, w = triangle_points(A.T, 7)
            b = (a[:, :, None] - A.T[:, None]) * (A.len / 2)[:, None, :, None]
            E, H = wave(a)
            if self.ground:                               # the wave reflected by the plane
                E2, H2 = wave(a * _MIRROR)
                E, H = E - E2 * _MIRROR, H + H2 * _MIRROR
            t = np.einsum("m,pmic,pmc->pi", w, b, E, optimize=True)
            if np.any(self._cfie) and not reaction:
                c = self._cfie                            # a number, or one for every edge (F, 3)
                t = (1 - c) * t + c * np.einsum("m,pmic,pmc->pi", w, b, np.cross(A.n[:, None], H), optimize=True)
            parts.append(A.gather(t.reshape(1, -1))[0])
            if diel:
                t = np.einsum("m,pmic,pmc->pi", w, b, H, optimize=True)
                mparts.append(A.gather((-t if reaction else t).reshape(1, -1))[0])
        return np.concatenate(parts + mparts)


def plane_wave(k, direction, e):
    """``wave(r) -> (E, eta0 H)`` of a plane wave of 1 V/m times the vector ``e``."""
    d, e = np.asarray(direction, float), np.asarray(e)

    def wave(r):
        ph = np.exp(-1j * k * (r @ d))[..., None]
        return ph * e, ph * np.cross(d, e)
    return wave


def dipole_wave(k, source, p, reference):
    """``wave(r) -> (E, eta0 H)`` of a short dipole along ``p`` at ``source``,
    scaled to ``p exp(-j k |r - source|) R / |r - source|`` far away, with ``R``
    the distance to ``reference``: 1 V/m there, near field included."""
    s, p = np.asarray(source, float), np.asarray(p, float)
    R0 = np.linalg.norm(np.asarray(reference, float) - s)

    def wave(r):
        d = r - s
        R = np.linalg.norm(d, axis=-1, keepdims=True)
        u = d / R
        q = 1 / (1j * k * R)
        pr = np.sum(u * p, -1, keepdims=True)
        g = R0 * np.exp(-1j * k * R) / R
        E = g * ((p - u * pr) * (1 + q + q * q) - 2 * u * pr * (q + q * q))
        return E, g * (1 + q) * np.cross(u, p)
    return wave


@dataclass
class Solution:
    """Currents of a :class:`Model` at one frequency: ``x (unknowns, K)``, one
    column per port or incident wave."""

    model: Model
    fc: float
    x: np.ndarray
    excitations: list = field(default_factory=list)

    # ------------------------------------------------------------- ports
    @property
    def k(self) -> float:
        return 2 * np.pi * self.fc / SPEED_OF_LIGHT

    def _need_ports(self):
        if self.excitations or not self.model.ports:
            raise ValueError("this solution was not driven by ports")

    def y_matrix(self) -> np.ndarray:
        """Port admittance matrix (S)."""
        self._need_ports()
        G = np.array(self.model._gaps)
        return G @ self.x[:G.shape[1]]

    def z_matrix(self) -> np.ndarray:
        """Port impedance matrix (ohm)."""
        return np.linalg.inv(self.y_matrix())

    def impedance(self) -> complex:
        """Input impedance of a one-port antenna (ohm)."""
        z = self.z_matrix()
        if z.size != 1:
            raise ValueError("more than one port: use z_matrix()")
        return complex(z[0, 0])

    def s_matrix(self, z0: float = 50.0) -> np.ndarray:
        """Scattering matrix for the reference impedance ``z0``."""
        Y = self.y_matrix() * z0
        I = np.eye(len(Y))
        return np.linalg.solve(I + Y, I - Y)

    # ------------------------------------------------------------ fields
    def _sources(self, x):
        """Surfaces with their electric (A/m) and magnetic (V/m) moments."""
        m, o = self.model, 0
        surf = ([m.metal] if m.metal else []) + [s for _, s in m.dielectrics]
        J = []
        for s in surf:
            J.append(s.moments(x[o:o + s.N]))
            o += s.N
        out = []
        for i, s in enumerate(surf):
            M = None
            if i >= (1 if m.metal else 0):
                c, b = s.moments(x[o:o + s.N])
                M = (ETA0 * c, ETA0 * b)
                o += s.N
            out.append((s, J[i], M))
        return out

    def _far_cartesian(self, d, x):
        """Transverse far field ``F (D, 3, K)`` with ``E = F exp(-j k r) / r``."""
        k = self.k
        F = np.zeros((len(d), 3, x.shape[1]), complex)
        for s, J, M in self._sources(x):
            p, w = triangle_points(s.T, 3)
            W = w[None, :] * s.area[:, None]
            cur = [None if c is None else
                   (np.einsum("fk,fmc->fmck", c[0], p) - c[1][:, None]) * W[..., None, None] for c in (J, M)]
            for mirror in ((False, True) if self.model.ground else (False,)):
                q = (p * _MIRROR if mirror else p).reshape(-1, 3)
                fast = kernels.HAVE_NUMBA and rtcore.USE_KERNELS
                step = len(d) if fast else max(1, 20_000_000 // len(q))
                for i in range(0, len(d), step):
                    dd = d[i:i + step]
                    ph = None if fast else np.exp(1j * k * dd @ q.T)
                    for c, kind in zip(cur, "JM"):
                        if c is None:
                            continue
                        f = c.reshape(-1, 3, c.shape[-1])
                        if mirror:
                            f = f * _MIRROR[None, :, None] * (-1.0 if kind == "J" else 1.0)
                        N = kernels.far_sum(dd, q, f, k) if fast else np.einsum("dp,pck->dck", ph, f, optimize=True)
                        if kind == "J":
                            N = N - np.einsum("dc,dek,de->dck", dd, N, dd)
                            F[i:i + step] += -1j * k * ETA0 / (4 * np.pi) * N
                        else:
                            F[i:i + step] += 1j * k / (4 * np.pi) * np.cross(dd[:, :, None], N, axis=1)
        if self.model.ground:
            F[d[:, 2] < -1e-9] = 0
        return F

    def far_field(self, theta, phi, weights=None) -> np.ndarray:
        """Far field ``(..., 2, K)``: theta and phi components of ``r E exp(j k r)``
        (V) at zenith ``theta`` and azimuth ``phi`` (radians). ``weights``
        combines the columns (port voltages, ``(K,)`` or ``(K, C)``)."""
        theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        x = self._combined(weights)
        d = unit_vector(theta.ravel(), phi.ravel())
        F = self._far_cartesian(d, x)
        B = np.stack([theta_hat(theta.ravel(), phi.ravel()), phi_hat(phi.ravel())], 1)
        return np.einsum("dpc,dck->dpk", B, F).reshape(theta.shape + (2, -1))

    def _combined(self, weights):
        if weights is None:
            return self.x
        w = np.asarray(weights, complex)
        return self.x @ (w[:, None] if w.ndim == 1 else w)

    def fields(self, points, weights=None, total: bool = True):
        """Electric (V/m) and magnetic (A/m) field ``(N, 3, K)`` at ``points
        (N, 3)`` outside the bodies; ``total`` adds the incident plane wave."""
        r = np.atleast_2d(np.asarray(points, float))
        x = self._combined(weights)
        k = self.k
        E = np.zeros((len(r), 3, x.shape[1]), complex)
        H = np.zeros_like(E)

        def curl(gg, r, c, b):                            # int grad G x (c r' - b) = gg x (c r - b)
            X = np.einsum("nqc,qk->nck", gg, c, optimize=True)
            return np.cross(X, r[:, :, None], axis=1) - np.stack(
                [np.einsum("nq,qk->nk", gg[:, :, (i + 1) % 3], b[:, (i + 2) % 3], optimize=True)
                 - np.einsum("nq,qk->nk", gg[:, :, (i + 2) % 3], b[:, (i + 1) % 3], optimize=True)
                 for i in range(3)], 1)

        for s, J, M in self._sources(x):
            for mirror in ((False, True) if self.model.ground else (False,)):
                T = s.T * _MIRROR if mirror else s.T
                cen = T.mean(1)
                rad = np.linalg.norm(T - cen[:, None], axis=2).max(1)
                step = max(1, 1_000_000 // len(T))
                for i in range(0, len(r), step):
                    ri = r[i:i + step]
                    g0, g1, gg = inner_far(ri, T, s.area, k, 3, True)
                    a, b = np.nonzero(np.linalg.norm(ri[:, None] - cen[None], axis=2) < 4 * rad)
                    if len(a):
                        h = inner_near(ri[a][:, None], T[b], s.area[b], k, 7, True)
                        g0[a, b], g1[a, b], gg[a, b] = h[0][:, 0], h[1][:, 0], h[2][:, 0]
                    for cur, kind in ((J, "J"), (M, "M")):
                        if cur is None:
                            continue
                        c, bb = cur
                        if mirror:
                            sg = -1.0 if kind == "J" else 1.0
                            c, bb = sg * c, sg * bb * _MIRROR[None, :, None]
                        A = np.einsum("nqc,qk->nck", g1, c, optimize=True) - np.einsum("nq,qck->nck", g0, bb, optimize=True)
                        P = np.einsum("nqc,qk->nck", gg, 2 * c, optimize=True)
                        Lf = 1j * k * A - P / (1j * k)
                        Kf = curl(gg, ri, c, bb)
                        if kind == "J":
                            E[i:i + step] -= ETA0 * Lf
                            H[i:i + step] += Kf
                        else:
                            E[i:i + step] -= Kf
                            H[i:i + step] -= Lf / ETA0
        if total and self.excitations and weights is None:
            for c, (d, e) in enumerate(self.excitations):
                for dd, ee in [(d, e)] + ([(d * _MIRROR, -e * _MIRROR)] if self.model.ground else []):
                    ph = np.exp(-1j * k * (r @ dd))[:, None]
                    E[:, :, c] += ph * ee
                    H[:, :, c] += ph * np.cross(dd, ee) / ETA0
        return E, H

    # ------------------------------------------------------------- power
    def input_power(self, weights=None) -> np.ndarray:
        """Power into the ports (W) for the port voltages in ``weights``."""
        Y = self.y_matrix()
        V = np.eye(len(Y)) if weights is None else np.asarray(weights, complex).reshape(len(Y), -1)
        return 0.5 * np.real(np.einsum("ik,ik->k", V, np.conj(Y @ V)))

    def _sphere(self):
        m = self.model
        v = np.concatenate([b.vertices for b in m.bodies])
        n = int(np.ceil(self.k * np.linalg.norm(v, axis=1).max())) + 8
        u, w = np.polynomial.legendre.leggauss(n)
        if m.ground:                                      # upper half only
            u, w = (u + 1) / 2, w / 2
        ph = np.arange(2 * n) * np.pi / n
        th, p = np.meshgrid(np.arccos(u), ph, indexing="ij")
        return th, p, np.broadcast_to((w * np.pi / n)[:, None], th.shape)

    def radiated_power(self, weights=None) -> np.ndarray:
        """Radiated power (W): the far field integrated over the sphere."""
        th, ph, w = self._sphere()
        F = self.far_field(th, ph, weights)
        return np.einsum("ab,abpk->k", w, np.abs(F) ** 2) / (2 * ETA0)

    def efficiency(self, weights=None) -> np.ndarray:
        """Radiated over input power (loss in the dielectric bodies)."""
        return self.radiated_power(weights) / self.input_power(weights)

    # ---------------------------------------------------- joins to Propagon
    def port_drive(self, z0: float = 50.0) -> np.ndarray:
        """Port voltages when one port at a time is fed by a matched source of
        1 W available power and the others end in ``z0``; ``(ports, ports)``."""
        Y = self.y_matrix()
        return np.linalg.solve(np.eye(len(Y)) + z0 * Y, np.eye(len(Y))) * np.sqrt(8 * z0)

    def pattern_array(self, gain: str = "realized", z0: float = 50.0, res_deg: float = 2.0, origin=(0.0, 0.0, 0.0),
                      name: str = "full-wave"):
        """The antenna as a :class:`~propagon.arrayant.PatternArray`, one
        element per port, for every simulator and ray tracer of Propagon.

        ``gain="realized"``: ``|F|^2`` is the gain over the power available
        from a ``z0`` source, with mismatch and coupling between the ports
        (the others end in ``z0``). ``"gain"``: over the power that enters
        the port, the others open. ``origin``: point the phase refers to; the
        elements are all placed there, the phase differences between them are
        in their patterns."""
        from ..arrayant import PatternArray
        self._need_ports()
        if gain == "realized":
            V, P = self.port_drive(z0), 1.0
        elif gain == "gain":
            V = self.z_matrix()                           # 1 A into one port, the others open
            P = self.input_power(V)
        else:
            raise ValueError("gain is 'realized' or 'gain'")
        x = self._combined(V)
        o = np.asarray(origin, float)
        v = np.concatenate([b.vertices for b in self.model.bodies])
        rho = np.linalg.norm(v[:, :2], axis=1).max()
        n = 2 * (int(np.ceil(self.k * rho)) + 10)          # the pattern is band-limited in azimuth
        el = np.linspace(-90, 90, int(round(180 / res_deg)) + 1)
        az = np.linspace(-180, 180, int(round(360 / res_deg)) + 1)
        n = min(n + (n % 2), len(az) - 1)
        ph = np.arange(n) * 2 * np.pi / n - np.pi
        E, A = np.meshgrid(np.pi / 2 - np.deg2rad(el), ph, indexing="ij")
        F = self._far_cartesian(unit_vector(E.ravel(), A.ravel()), x).reshape(len(el), n, 3, -1)
        c = np.fft.fft(F, axis=1) / n
        order = np.fft.fftfreq(n, 1 / n)
        a = np.deg2rad(az)
        F = np.einsum("am,emck->eack", np.exp(1j * np.outer(a + np.pi, order)), c, optimize=True)
        th, a = np.meshgrid(np.pi / 2 - np.deg2rad(el), a, indexing="ij")
        B = np.stack([theta_hat(th, a), phi_hat(a)], 2)
        F = np.einsum("eapc,eack->eapk", B, F) * np.exp(-1j * self.k * (unit_vector(th, a) @ o))[..., None, None]
        # the factor -j makes the pattern of a short dipole along z real and positive, as in propagon.antenna
        F = -1j * np.moveaxis(F, -1, 0) * np.sqrt(4 * np.pi / (2 * ETA0) / np.broadcast_to(P, (x.shape[1],)))[:, None, None, None]
        return PatternArray(F[..., 0], F[..., 1], np.deg2rad(el), np.deg2rad(az),
                            positions=np.broadcast_to(o, (len(F), 3)), fc=self.fc, name=name)

    def monostatic(self, reference=(0.0, 0.0, 0.0)) -> np.ndarray:
        """Scattering matrices ``(K, 2, 2)`` back towards the source of each
        of the ``K`` incident directions (conventions of :meth:`scattering`)."""
        ki = np.array([d for d, _ in self.excitations])[::2]
        from ..radar import _basis
        B, ref, out = _basis(-ki), np.asarray(reference, float), []
        for i, d in enumerate(ki):
            F = self._far_cartesian(-d[None], self.x[:, 2 * i:2 * i + 2])[0]
            out.append(np.sqrt(4 * np.pi) * (B[i] @ F) * np.exp(2j * self.k * (d @ ref)))
        return np.array(out)

    def scattering(self, scattered, reference=(0.0, 0.0, 0.0)) -> np.ndarray:
        """Scattering matrices ``S (K, D, 2, 2)`` for the ``K`` incident and
        ``D`` scattered directions, ``|S|^2`` in m^2, phase referred to
        ``reference``: same bases as :func:`propagon.radar.rcs`."""
        if not self.excitations or len(self.excitations) % 2:
            raise ValueError("solve with incident directions and no polarization first")
        ks = np.atleast_2d(np.asarray(scattered, float))
        ks = ks / np.linalg.norm(ks, axis=1, keepdims=True)
        from ..radar import _basis
        F = np.einsum("dpc,dck->dpk", _basis(ks), self._far_cartesian(ks, self.x))
        ref = np.asarray(reference, float)
        ki = np.array([d for d, _ in self.excitations])
        F = F * np.exp(1j * self.k * (ki @ ref))[None, None] * np.exp(-1j * self.k * (ks @ ref))[:, None, None]
        S = np.sqrt(4 * np.pi) * F.reshape(len(ks), 2, -1, 2)
        return np.moveaxis(S, 2, 0)
