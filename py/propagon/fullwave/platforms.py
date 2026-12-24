"""Antennas installed on platforms: cars, aircraft, masts and towers.

An antenna on a car roof does not have the pattern of its data sheet: the roof
ends after a few wavelengths, the hood and the trunk shade and reflect, and the
wings of an aircraft or the pole behind a panel do the same. Two ways to get
the installed pattern:

**Exact**, up to some ten wavelengths: antenna and platform in one
:class:`~propagon.fullwave.mom.Model`. :func:`mount` gives the platform's mesh
the edge that an antenna needs to stand on.

>>> car, foot = fw.mount(fw.car_body(0.035), (-0.4, 0, 1.45), width=0.004)
>>> rod, port = fw.monopole(0.08, width=0.004, base=foot.base, axis=foot.normal, across=foot.across)
>>> s = fw.Model([car, rod], port).solve(0.9e9)              # solved step by step, without the full matrix
>>> tx = pg.Transmitter(position=(0, 0, 0), array=s.pattern_array(origin=foot.base))

**High frequencies**, any size: the platform carries the currents of physical
optics, with a correction at every edge (:mod:`propagon.fullwave.edges`), under
the field of the antenna alone. The platform's effect on the impedance of the
antenna is left out.

>>> rod, port = fw.monopole(0.0125, radius=0.0003)
>>> alone = fw.Model(rod, port, ground=True).solve(5.9e9)     # the roof is the ground plane
>>> on_car = fw.Installed(alone, fw.car_body(1.0), position=(-0.4, 0, 1.45))
>>> tx = pg.Transmitter(position=(0, 0, 0), array=on_car.pattern_array())
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .. import rtcore
from ..geometry import SPEED_OF_LIGHT, angles_of, phi_hat, theta_hat, unit_vector
from . import kernels
from .edges import _face, closed_outwards, wedges
from .mom import ETA0, Body, Solution
from .shapes import _elliptic_rings, _sheet, refine

__all__ = ["car_body", "aircraft", "mount", "Foot", "Installed"]


# --------------------------------------------------------------------------- #
# platforms
# --------------------------------------------------------------------------- #

def car_body(h: float, length: float = 4.5, width: float = 1.8, height: float = 1.45, name="car") -> Body:
    """Closed metal body of a passenger car: hood, windshield, roof and trunk,
    without wheels and with the windows taken as metal. It drives towards +x;
    the road is at ``z = 0``, the roof at ``height``, its middle at ``x = -0.1 length``."""
    p = {"A": (-2.25, 0.9, 0.25), "B": (2.25, 0.9, 0.25), "C": (2.25, 0.9, 0.72), "D": (1.0, 0.9, 0.92), "E": (-1.6, 0.9, 0.92),
         "F": (-2.25, 0.9, 0.85), "G": (0.25, 0.6, 1.45), "H": (-1.15, 0.6, 1.45)}
    scale = np.array([length / 4.5, width / 1.8, height / 1.45])
    v = np.array([np.array(q) * s for s in ((1, 1, 1), (1, -1, 1)) for q in p.values()]) * scale
    i = {c: q for q, c in enumerate(p)}
    f = []
    for a, b in ("AB", "BC", "CD", "DG", "GH", "HE", "EF", "FA"):
        a, b = i[a], i[b]
        f += [(a, a + 8, b + 8), (a, b + 8, b)]
    for poly in ("ABCDEF", "DGHE"):
        q = [i[c] for c in poly]
        f += [(q[0], q[j], q[j + 1]) for j in range(1, len(q) - 1)]
        f += [(q[0] + 8, q[j + 1] + 8, q[j] + 8) for j in range(1, len(q) - 1)]
    b = refine(Body(v, np.array(f)), h)
    from .mom import orient
    return Body(b.vertices, orient(b.vertices, b.faces), None, name)


def aircraft(length: float, h: float, span: float | None = None, radius: float | None = None, name="aircraft") -> list:
    """Generic metal aircraft that flies towards +x, centred at the origin: a
    list of bodies, the closed fuselage and thin sheets for wings, tail planes
    and fin. ``span`` defaults to the length, the fuselage ``radius`` to 6 % of it."""
    span = length if span is None else span
    r = 0.06 * length if radius is None else radius
    # half length = 1: pointed tail, straight middle, round nose
    xs = np.linspace(-1, 1, 4001)
    a = np.where(xs < -0.2, 1 - 0.75 * np.clip((-0.2 - xs) / 0.8, 0, 1) ** 1.6, 1.0)
    a = np.where(xs > 0.6, np.sqrt(np.clip(1 - ((xs - 0.6) / 0.4) ** 2, 0, 1)), a)
    a = a * np.clip((xs + 1) / 0.02, 0, 1) ** 0.5
    X, A = xs * length / 2, a * r
    s = np.r_[0, np.cumsum(np.hypot(np.diff(X), np.diff(A)))]
    u = np.linspace(0, s[-1], int(np.ceil(s[-1] / h)) + 1)
    x, a = np.interp(u, s, X), np.interp(u, s, A)
    a[0] = a[-1] = 0.0
    out = [_elliptic_rings(x, a, a, h, 4)]
    out[0].name = "fuselage"

    def wing(lo, hi, tip, chord, normal, name):
        """Sheet from the rings between ``lo`` and ``hi`` (fractions of the half length) to its ``tip``."""
        i = np.nonzero((x >= lo * length / 2) & (x <= hi * length / 2) & (a > 0))[0]
        root = np.c_[x[i], np.outer(a[i], normal)]
        w = np.linspace(0, 1, len(i))[:, None]
        end = np.r_[tip[0], 0, 0] - np.r_[chord, 0, 0] * (1 - w) + np.r_[0, normal] * tip[1]
        n = max(2, int(np.ceil(np.linalg.norm(end - root, axis=1).max() / h)))
        t = np.arange(n + 1)[None, :, None] / n
        return Body(*_sheet((1 - t) * root[:, None] + t * end[:, None]), None, name)
    L = length / 2
    out += [wing(-0.05, 0.4, (0.0 * L, span / 2), 0.2 * L, (s, 0.0), "wing") for s in (1.0, -1.0)]
    out += [wing(-0.92, -0.68, (-0.88 * L, 0.36 * span / 2), 0.12 * L, (s, 0.0), "tail plane") for s in (1.0, -1.0)]
    out.append(wing(-0.92, -0.62, (-0.88 * L, 0.34 * L), 0.14 * L, (0.0, 1.0), "fin"))
    return out


# --------------------------------------------------------------------------- #
# standing on a mesh
# --------------------------------------------------------------------------- #

@dataclass
class Foot:
    """Where an antenna stands: ``base (3,)`` on the surface, ``normal`` out of
    it and ``across``, the direction of the edge under the foot."""

    base: np.ndarray
    normal: np.ndarray
    across: np.ndarray


def mount(platform: Body, base, width: float, across=(0.0, 1.0, 0.0), growth: float = 1.7):
    """Give the mesh of ``platform`` an edge of ``width`` metres at the point of its
    surface next to ``base``, in the direction ``across``: ``(platform, foot)``.

    The triangles around the foot are replaced by rings of new ones that grow by
    ``growth`` from the width of the antenna to the size of the mesh. The new
    points lie on the old surface. An antenna whose foot is that edge
    (:func:`~propagon.fullwave.shapes.monopole`) is then connected."""
    v, f = np.asarray(platform.vertices, float), np.asarray(platform.faces, int)
    base = np.asarray(base, float)
    T = v[f]
    q = _nearest_on_triangles(base, T)
    t0 = int(np.argmin(np.linalg.norm(q - base, axis=1)))
    c = q[t0]
    nor = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    nor /= np.linalg.norm(nor, axis=1, keepdims=True)
    n = nor[t0]
    if (base - c) @ n < -1e-9:
        n = -n
    ex = np.asarray(across, float) - (np.asarray(across, float) @ n) * n
    if np.linalg.norm(ex) < 1e-6:
        raise ValueError("across is normal to the surface")
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    h = float(np.linalg.norm(T[t0] - np.roll(T[t0], 1, axis=0), axis=1).max())
    d = np.linalg.norm(v - c, axis=1)
    for reach in max(h, 2 * width) * np.array([0.9, 1.1, 0.7, 1.4, 0.5]):
        out = d[f].min(1) < reach                                           # triangles with a corner in the disc
        out |= np.linalg.norm(q - c, axis=1) < 0.6 * width                  # and those under the foot
        loop = _boundary_loop(f[out])
        if loop is None:
            continue
        P = v[loop] - c
        ang = np.unwrap(np.arctan2(P @ ey, P @ ex))
        if ang[-1] < ang[0]:
            loop, P, ang = loop[::-1], P[::-1], ang[::-1]
        rad = np.hypot(P @ ex, P @ ey)
        if np.all(np.diff(ang) > 0.02) and ang[-1] - ang[0] < 2 * np.pi - 0.02 and rad.min() > 0.75 * width:
            break
    else:
        raise ValueError("no room for the foot: use a finer mesh around it")
    if np.abs(nor[out] @ n).min() < np.cos(np.radians(35)):
        raise ValueError("the foot is too close to an edge of the platform")

    def lift(xy):                                                           # points of the tangent plane back on the old surface
        o = c + xy[:, :1] * ex + xy[:, 1:] * ey
        A, E1, E2, N = T[out][:, 0], T[out][:, 1] - T[out][:, 0], T[out][:, 2] - T[out][:, 0], nor[out]
        s = np.einsum("fi,pfi->pf", N, A[None] - o[:, None]) / (N @ n)
        w = o[:, None] + s[..., None] * n - A
        M = np.stack([E1, E2, N], 2)
        g = np.einsum("fij,pfj->pfi", np.linalg.inv(M), w)
        miss = np.maximum(0, np.max([-g[..., 0], -g[..., 1], g[..., 0] + g[..., 1] - 1], axis=0))
        j = miss.argmin(1)
        return o + s[np.arange(len(o)), j][:, None] * n
    # rings between the foot and the rim of the hole, in the tangent plane
    half = width / 2
    rim = np.c_[P @ ex, P @ ey]
    size = rad.min()
    first = max(0.75 * width, size / growth ** 9)
    m = max(1, int(np.round(np.log(size / first) / np.log(growth))))
    radii = first * (size / first) ** (np.arange(m) / m)
    pts, rings = [np.array([[-half, 0.0], [half, 0.0]])], []
    for j, r in enumerate(radii):
        k = 6 if j == 0 else 8
        t = 2 * np.pi * (np.arange(k) + 0.5 * (j % 2)) / k
        rings.append((sum(len(p) for p in pts), t))
        pts.append(np.c_[np.sqrt(r ** 2 + half ** 2 * (j == 0)) * np.cos(t), r * np.sin(t)])
    flat = np.concatenate(pts)
    new = []
    o, t = rings[0]                                                         # the foot and the first ring: 0 and 1 are its ends
    k = len(t)
    x = np.cos(t)
    for j in range(k):
        a, b = o + j, o + (j + 1) % k
        mid = np.cos(t[j] + np.pi / k)
        end = 1 if mid > 1e-9 else 0 if mid < -1e-9 else None
        if end is None:                                                     # above and below the edge
            s = np.sin(t[j] + np.pi / k) > 0
            new += [(1, a, b), (1, b, 0)] if s else [(0, a, b), (0, b, 1)]
        else:
            new.append((end, a, b))
    from .shapes import _zip_rings
    for (o0, t0_), (o1, t1) in zip(rings[:-1], rings[1:]):
        new += _zip_rings(o0, t0_, o1, t1)
    top = len(flat)
    t = np.arctan2(rim[:, 1], rim[:, 0])
    new += _zip_rings(rings[-1][0], rings[-1][1], top, t)
    del x
    V = np.concatenate([v, lift(flat)])
    index = np.r_[len(v) + np.arange(top), loop]
    new = index[np.array(new)]
    F = np.concatenate([f[~out], new if nor[t0] @ n > 0 else new[:, ::-1]])       # turned like the old ones
    used, F = np.unique(F, return_inverse=True)
    foot = Foot(V[index[:2]].mean(0), n, ex)
    e = V[index[1]] - V[index[0]]
    foot.across = e / np.linalg.norm(e)
    V[index[:2]] = foot.base + np.outer([-half, half], foot.across)             # across a ridge the lifted edge is a little longer
    foot.normal = n - (n @ foot.across) * foot.across
    foot.normal /= np.linalg.norm(foot.normal)
    return Body(V[used], F.reshape(-1, 3), platform.material, platform.name), foot


def _nearest_on_triangles(p, T):
    """The point of every triangle that is closest to ``p``."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    q = p - np.einsum("fi,fi->f", p - a, n)[:, None] * n
    inside = np.ones(len(T), bool)
    best, dist = q.copy(), np.full(len(T), np.inf)
    for s, e in ((a, b), (b, c), (c, a)):
        inside &= np.einsum("fi,fi->f", np.cross(e - s, q - s), n) >= 0
        t = np.clip(np.einsum("fi,fi->f", p - s, e - s) / np.einsum("fi,fi->f", e - s, e - s), 0, 1)
        r = s + t[:, None] * (e - s)
        d = np.linalg.norm(r - p, axis=1)
        m = d < dist
        best[m], dist[m] = r[m], d[m]
    best[inside] = q[inside]
    return best


def _boundary_loop(f):
    """Vertices around a patch of triangles in order; ``None`` unless its rim is one loop."""
    if len(f) == 0:
        return None
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    u, n = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    rim = u[n == 1]
    nxt = {}
    for a, b in rim.tolist():
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    if any(len(x) != 2 for x in nxt.values()):
        return None
    start = rim[0, 0]
    loop, prev = [int(start)], None
    while True:
        a = loop[-1]
        b = nxt[a][0] if nxt[a][0] != prev else nxt[a][1]
        if b == start:
            break
        loop.append(b)
        prev = a
    return np.array(loop) if len(loop) == len(rim) else None


# --------------------------------------------------------------------------- #
# physical optics with edges
# --------------------------------------------------------------------------- #

class _SolvedSource:
    """An antenna solved by the method of moments; ground-plane antennas without their image."""

    def __init__(self, s: Solution, position, rotation, gain, z0):
        s._need_ports()
        V = s.port_drive(z0) if gain == "realized" else s.z_matrix()
        P = np.ones(V.shape[1]) if gain == "realized" else s.input_power(V)
        if s.model.ground:
            m = copy.copy(s.model)
            m.ground = False
            s = Solution(m, s.fc, s.x, s.excitations)
        self.s, self.R, self.p = s, rotation, position
        self.V = V * (-1j * np.sqrt(4 * np.pi / (2 * ETA0) / P))
        v = np.concatenate([s.model.metal.T.mean(1)] if s.model.metal else [d.T.mean(1) for _, d in s.model.dielectrics])
        self.centre = np.repeat((position + v.mean(0) @ rotation.T)[None], self.V.shape[1], 0)
        self.at = np.repeat(position[None], self.V.shape[1], 0)
        self.size = float(np.linalg.norm(v - v.mean(0), axis=1).max())
        self.coupling = None

    def field(self, r):
        E, H = self.s.fields((r - self.p) @ self.R, self.V, total=False)
        return np.einsum("ij,njk->nik", self.R, E), ETA0 * np.einsum("ij,njk->nik", self.R, H)

    def far(self, d):
        F = self.s._far_cartesian(d @ self.R, self.s._combined(self.V))
        return np.einsum("ij,djk->dik", self.R, F) * np.exp(1j * self.s.k * (d @ self.p))[:, None, None]


class _PatternSource:
    """The elements of any Propagon antenna, each with a spherical wave."""

    def __init__(self, a, position, rotation, k):
        self.a, self.R, self.k = a, rotation, k
        self.centre = self.at = position + np.asarray(a.element_positions(), float).reshape(-1, 3) @ rotation.T
        self.size = 0.0
        self.coupling = a.port_weights()

    def _pattern(self, d):
        """Cartesian field ``(N, 3, K)`` of every element in the directions ``d (N, 3)``."""
        th, ph = angles_of(d @ self.R)
        Ft, Fp = self.a.field_local(th, ph)                                  # (N, K) each, in the antenna's frame
        e = theta_hat(th, ph)[:, :, None] * Ft[:, None] + phi_hat(ph)[:, :, None] * Fp[:, None]
        return np.einsum("ij,njk->nik", self.R, e)

    def field(self, r):
        E, H = np.empty((len(r), 3, len(self.at)), complex), np.empty((len(r), 3, len(self.at)), complex)
        for q, p in enumerate(self.at):
            d = r - p
            R = np.linalg.norm(d, axis=1)
            d = d / R[:, None]
            E[:, :, q] = self._pattern(d)[:, :, q] * (np.exp(-1j * self.k * R) / R)[:, None]
            H[:, :, q] = np.cross(d, E[:, :, q])
        return E, H

    def far(self, d):
        return self._pattern(d) * np.exp(1j * self.k * d @ self.at.T)[:, None]


def _triangles_of(platform):
    from ..objects import SceneObject
    if isinstance(platform, SceneObject):
        platform = [refine(platform, 1e9)]
    if isinstance(platform, Body):
        platform = [platform]
    if isinstance(platform, tuple):
        return np.asarray(platform[0], float)[np.asarray(platform[1], int)]
    if isinstance(platform, list):
        return np.concatenate([_triangles_of(p) if not isinstance(p, Body) else p.triangles() for p in platform])
    return np.asarray(platform, float)


class Installed:
    """An antenna together with a large metal platform, by physical optics with
    edge corrections.

    ``antenna``: a :class:`~propagon.fullwave.mom.Solution` with ports, or any
    antenna array of Propagon (far-field patterns, so the platform should be
    more than a wavelength away). An antenna that stands on the platform is
    solved above a ground plane; the platform takes the place of that plane.
    ``platform``: a :class:`~propagon.fullwave.mom.Body` or a list of them, a
    :class:`~propagon.objects.SceneObject`, or triangles, in its own frame.
    ``position (3,)``, ``rotation (3, 3)``: where the antenna's origin sits on
    it and how it is turned. ``fc``: carrier for antennas without their own.

    ``facet``: largest facet as a fraction of ``sqrt(lambda R)`` at the distance
    ``R`` from the antenna. ``min_bend``: the mesh has an edge where it bends by
    at least this angle (degrees); smaller bends are parts of a round surface."""

    def __init__(self, antenna, platform, position=(0.0, 0.0, 0.0), rotation=None, fc: float | None = None, edges: bool = True,
                 shadowing: bool = True, gain: str = "realized", z0: float = 50.0, facet: float = 0.35, min_bend: float = 28.0):
        self.position = np.asarray(position, float)
        R = np.eye(3) if rotation is None else np.asarray(rotation, float)
        self.fc = float(getattr(antenna, "fc", None) or fc or 0)
        if not self.fc:
            raise ValueError("give the carrier frequency fc")
        self.k = 2 * np.pi * self.fc / SPEED_OF_LIGHT
        self.source = _SolvedSource(antenna, self.position, R, gain, z0) if isinstance(antenna, Solution) \
            else _PatternSource(antenna.with_fc(self.fc), self.position, R, self.k)
        T = _triangles_of(platform)
        self.bvh = rtcore.BVH(T) if shadowing else None
        closed = closed_outwards(T)
        self.closed = closed is not None
        T = closed if self.closed else T
        self.triangles = self._facets(T, facet)
        self._light()
        self.w = None
        if edges:
            self._light_edges(wedges(T, min_bend), facet)

    def _size(self, c, facet):
        """Largest piece at the points ``c``: a share of the Fresnel zone, and small next to the antenna."""
        lam = 2 * np.pi / self.k
        R = np.min([np.linalg.norm(c - o, axis=1) for o in self.source.centre], axis=0)
        return np.maximum(np.minimum(facet * np.sqrt(lam * R), 0.35 * R), lam / 16)

    def _facets(self, T, facet):
        done = []
        for _ in range(60):
            L = np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2)            # side i ends at corner i, begins at i - 1
            c = _nearest_corner_or_centre(T, self.source.centre)
            big = L.max(1) > self._size(c, facet)
            done.append(T[~big])
            if not big.any():
                break
            T, i = T[big], L[big].argmax(1)
            n = np.arange(len(T))
            a, b, o = T[n, i - 1], T[n, i], T[n, (i + 1) % 3]
            m = 0.5 * (a + b)
            T = np.concatenate([np.stack([a, m, o], 1), np.stack([m, b, o], 1)])
        return np.concatenate(done)

    def _see(self, p, out):
        """Which points (moved a little along ``out``) see the centre of each element."""
        if self.bvh is None:
            return np.ones((len(p), len(self.source.centre)), bool)
        q = p + 1e-3 * min(1.0, 0.05 * 2 * np.pi / self.k / 1e-3) * out
        centres, inv = np.unique(self.source.centre.round(9), axis=0, return_inverse=True)
        return np.stack([~self.bvh.any_hit(q, np.broadcast_to(o, q.shape), margin=1e-6) for o in centres], 1)[:, inv.reshape(-1)]

    def _light(self):
        T = self.triangles
        c = T.mean(1)
        cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        area = 0.5 * np.linalg.norm(cr, axis=1)
        n = cr / (2 * area[:, None])
        o = self.source.centre
        d = c[:, None] - o[None]                                             # (F, K, 3) from the antenna
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        side = -np.einsum("fki,fi->fk", d, n)
        if not self.closed:                                                  # sheets are lit on the side of the antenna
            flip = np.sign(side[:, 0]) < 0
            n[flip], side = -n[flip], np.abs(side)
        lit = side > 1e-6
        some = lit.any(1)
        lit[some] &= self._see(c[some], n[some])
        some = lit.any(1)
        T, c, n, area, d, lit = T[some], c[some], n[some], area[some], d[some], lit[some]
        H = self.source.field(c)[1]
        self.facets = dict(c=c, e1=T[:, 1] - T[:, 0], e2=T[:, 2] - T[:, 0], r0=T[:, 0], area=area, d=d,
                           J=2 * np.cross(n[:, :, None], H, axis=1) * lit[:, None])

    def _light_edges(self, w, facet):
        if not len(w):
            return
        for _ in range(40):
            mid = 0.5 * (w.a + w.b)
            big = w.length > self._size(mid, facet)
            if not big.any():
                break
            i = np.r_[np.arange(len(w)), np.nonzero(big)[0]]
            a, b = w.a[i].copy(), w.b[i].copy()
            b[np.nonzero(big)[0]] = mid[big]
            a[len(w):] = mid[big]
            w = type(w)(a, b, w.x[i], w.n[i], w.N[i], w.solid[i])
        mid = 0.5 * (w.a + w.b)
        d = mid[:, None] - self.source.centre[None]
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        p0 = np.arctan2(-np.einsum("eki,ei->ek", d, w.n[:, 0]), -np.einsum("eki,ei->ek", d, w.x[:, 0])) % (2 * np.pi)
        lit = (p0 < w.N[:, None] * np.pi) & self._see(mid, w.outwards)
        some = lit.any(1)
        if not some.any():
            return
        self.w = type(w)(*(getattr(w, q)[some] for q in ("a", "b", "x", "n", "N", "solid")))
        E, H = self.source.field(mid[some])
        self.edge = dict(mid=mid[some], half=0.5 * (w.b - w.a)[some], d=d[some], E=E * lit[some][:, None], H=H * lit[some][:, None])

    # ---------------------------------------------------------------- output
    def field(self, directions, parts: bool = False):
        """Far field ``(D, 3, K)`` towards ``directions (D, 3)`` for each element (or port)
        of the antenna: ``F exp(-j k r) / r``, phase referred to the platform's
        origin, ``|F|^2`` the gain. ``parts=True``: the antenna alone, the
        surfaces and the edges separately ``(3, D, 3, K)``."""
        s = np.atleast_2d(np.asarray(directions, float))
        s = s / np.linalg.norm(s, axis=1, keepdims=True)
        out = np.stack([self.source.far(s), self._surface(s), self._edges(s)])
        return out if parts else out.sum(0)

    def _surface(self, s):
        out = self._surface_sum(s)
        return out - np.einsum("dck,dc,de->dek", out, s, s)

    def _surface_sum(self, s):
        q, k = self.facets, self.k
        K = q["J"].shape[2]
        out = np.zeros((len(s), 3, K), complex)
        if not len(q["c"]):
            return out
        same = np.ptp(self.source.centre, axis=0).max() == 0
        for j in range(1 if same else K):
            J = (q["J"] if same else q["J"][:, :, j:j + 1]) * (2 * q["area"])[:, None, None]
            d = q["d"][:, j]
            if kernels.HAVE_NUMBA and rtcore.USE_KERNELS:
                F = kernels.facet_sum(s, q["c"], q["r0"] - q["c"], q["e1"], q["e2"], d, J, k)
            else:
                from ..radar import _tri_integral
                F = np.empty((len(s), 3, J.shape[2]), complex)
                off, g1, g2 = (np.einsum("fi,fi->f", d, x) for x in (q["r0"] - q["c"], q["e1"], q["e2"]))
                step = max(1, int(1.5e6 // len(d)))
                for i in range(0, len(s), step):
                    si = s[i:i + step]
                    ph = np.exp(1j * k * (si @ q["r0"].T - off))
                    I = ph * _tri_integral(k * (si @ q["e1"].T - g1), k * (si @ q["e2"].T - g2))
                    F[i:i + step] = (I @ J.reshape(len(d), -1)).reshape(-1, 3, J.shape[2])
            out[:, :, slice(None) if same else slice(j, j + 1)] = F
        return -1j * k / (4 * np.pi) * out

    def _surface_grid(self, n):
        """:meth:`_surface_sum` on a grid ``(n + 1, 2 n)`` of zenith and azimuth (from 0)
        with equal steps. The field of currents within a radius ``R`` has no finer detail
        than ``1 / (k R)``: a coarse grid and the Fourier transform give all of it."""
        c0 = 0.5 * (self.triangles.min((0, 1)) + self.triangles.max((0, 1)))
        q = self.facets
        r = np.stack([q["r0"], q["r0"] + q["e1"], q["r0"] + q["e2"]]).reshape(-1, 3)
        if len(r):
            c0 = 0.5 * (r.min(0) + r.max(0))
        kR = self.k * np.linalg.norm(r - c0, axis=1).max() if len(r) else 0.0
        m = int(np.ceil(kR + 5.3 * kR ** (1 / 3) + 3))                       # leaves out less than 1e-5
        grid = lambda n: np.meshgrid(np.pi * np.arange(n + 1) / n, np.pi * np.arange(2 * n) / n, indexing="ij")      # noqa: E731
        fine = unit_vector(*grid(n))
        if m >= n:
            return self._surface_sum(fine.reshape(-1, 3)).reshape(n + 1, 2 * n, 3, -1)
        s = unit_vector(*grid(m)).reshape(-1, 3)
        F = (self._surface_sum(s) * np.exp(-1j * self.k * s @ c0)[:, None, None]).reshape(m + 1, 2 * m, -1)
        out = np.empty((n + 1, 2 * n, F.shape[2]), complex)
        i = np.fft.fftfreq(2 * m, 1 / (2 * m)).astype(int)
        for j in range(F.shape[2]):
            full = np.concatenate([F[..., j], np.roll(F[m - 1:0:-1, :, j], m, axis=1)])     # once around through both poles
            G = np.zeros((2 * n, 2 * n), complex)
            G[np.ix_(i, i)] = np.fft.fft2(full)
            out[..., j] = np.fft.ifft2(G)[:n + 1] * (n / m) ** 2
        out *= np.exp(1j * self.k * fine @ c0)[..., None]
        return out.reshape(n + 1, 2 * n, 3, -1)

    def _edges(self, s):
        K = len(self.source.centre)
        out = np.zeros((len(s), 3, K), complex)
        if self.w is None:
            return out
        w, q, k = self.w, self.edge, self.k
        same = np.ptp(self.source.centre, axis=0).max() == 0
        step = max(1, int(4e5 // len(w)))
        for j in range(1 if same else K):
            cols = slice(None) if same else slice(j, j + 1)
            E, H, d = q["E"][:, :, cols], q["H"][:, :, cols], q["d"][:, j]
            if kernels.HAVE_NUMBA and rtcore.USE_KERNELS:
                out[:, :, cols] = kernels.edge_sum(s, q["mid"], q["half"], d, w.x, w.n, w.N, E, H, k)
                continue
            for i in range(0, len(s), step):
                si = s[i:i + step]
                a = np.exp(1j * k * si @ q["mid"].T) * np.sinc(k * (si @ q["half"].T - np.einsum("ei,ei->e", d, q["half"])) / np.pi)
                a = a * 2 * np.linalg.norm(q["half"], axis=1)
                for c in range(2):
                    x = w.x[:, c]
                    t, Xh, Th, Te = _face(d, si[:, None], x, w.n[:, c], w.N)
                    e, h = np.einsum("ei,eik->ek", t, E), np.einsum("ei,eik->ek", t, H)
                    out[i:i + step, :, cols] += (np.einsum("de,ek,ei->dik", a * Xh, h, x, optimize=True)
                                                 + np.einsum("de,ek,ei->dik", a * Th, h, t, optimize=True)
                                                 + np.einsum("de,ek,ei->dik", a * Te, e, t, optimize=True))
        out -= np.einsum("dck,dc,de->dek", out, s, s)
        return out / (2 * np.pi)

    def far_field(self, theta, phi) -> np.ndarray:
        """Theta and phi components ``(..., 2, K)`` of :meth:`field` at zenith ``theta`` and azimuth ``phi`` (radians)."""
        th, ph = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        F = self.field(unit_vector(th.ravel(), ph.ravel()))
        B = np.stack([theta_hat(th.ravel(), ph.ravel()), phi_hat(ph.ravel())], 1)
        return np.einsum("dpc,dck->dpk", B, F).reshape(th.shape + (2, -1))

    def pattern_array(self, res_deg: float | None = None, name: str = "installed"):
        """The installed antenna as a :class:`~propagon.arrayant.PatternArray` in the
        platform's frame, for every simulator and ray tracer of Propagon.

        Place it at the antenna's point of the platform, turned like the platform.
        ``res_deg`` defaults to a grid that follows the ripples of the lit part of the
        platform, between 0.25 and 2 degrees."""
        from ..arrayant import PatternArray
        src = self.source
        if res_deg is None:
            c = self.facets["c"]
            D = np.linalg.norm(c - self.position, axis=1).max() if len(c) else 0.0
            res_deg = float(np.clip(np.degrees(np.pi / 4 / max(self.k * D, 1e-9)), 0.25, 2.0))
        n = int(np.ceil(180 / res_deg))
        el, az = np.linspace(-np.pi / 2, np.pi / 2, n + 1), np.linspace(-np.pi, np.pi, 2 * n + 1)
        th, ph = np.meshgrid(np.pi / 2 - el, az, indexing="ij")
        d = unit_vector(th, ph)
        V = self._surface_grid(n)[::-1][:, (np.arange(2 * n + 1) + n) % (2 * n)]
        s = d.reshape(-1, 3)
        V += (self.source.far(s) + self._edges(s)).reshape(V.shape)
        F = np.einsum("pcij,ijck->ijpk", np.stack([np.moveaxis(theta_hat(th, ph), -1, 0), np.moveaxis(phi_hat(ph), -1, 0)]), V)
        F = np.moveaxis(F, -1, 0) * np.exp(-1j * self.k * np.moveaxis(d @ src.at.T, -1, 0))[..., None]
        return PatternArray(F[..., 0], F[..., 1], el, az, positions=src.at - self.position, coupling=src.coupling, fc=self.fc,
                            name=name)


def _nearest_corner_or_centre(T, centres):
    """For every triangle the point of it (corner or middle) closest to the antenna."""
    p = np.concatenate([T, T.mean(1, keepdims=True)], 1)
    R = np.min([np.linalg.norm(p - o, axis=2) for o in centres], axis=0)
    return p[np.arange(len(T)), R.argmin(1)]
