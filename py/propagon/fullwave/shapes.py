"""Meshes for the full-wave solver: plates, boxes, spheres, bodies of
revolution, wires (as narrow strips) and ready-made antennas.

Every generator returns a :class:`~propagon.fullwave.mom.Body` (and a
:class:`~propagon.fullwave.mom.Port` for antennas) in metres. ``h`` is the
largest edge length; a tenth of the wavelength in the material is a good start.

A wire of radius ``a`` is a strip of width ``4 a``, which has the same
inductance and capacitance per metre (Butler, "The equivalent radius of a
narrow conducting strip", IEEE Trans. Antennas Propag. 30(4), 1982).
"""
from __future__ import annotations

import numpy as np

from .mom import Body, Port

__all__ = ["grid_lines", "plate", "box", "sphere", "revolve", "cylinder", "almond", "strip", "dipole", "monopole",
           "yagi", "loop", "patch", "refine", "merge"]


def merge(*bodies) -> Body:
    """One conductor (or one dielectric) made of several meshes."""
    bodies = [b for x in bodies for b in (x if isinstance(x, (list, tuple)) else [x])]
    off = np.cumsum([0] + [len(b.vertices) for b in bodies])
    return Body(np.concatenate([b.vertices for b in bodies]),
                np.concatenate([b.faces + o for b, o in zip(bodies, off)]), bodies[0].material, bodies[0].name)


def grid_lines(lo: float, hi: float, h: float, through=(), growth: float = 1.8) -> np.ndarray:
    """Grid lines from ``lo`` to ``hi`` that pass through the points in
    ``through`` and are at most ``h`` apart. Where two of those points are
    close together, the spacing starts small and grows by ``growth``."""
    pts = np.unique(np.round(np.clip(np.r_[lo, hi, np.asarray(through, float).ravel()], lo, hi), 12))
    gaps = np.diff(pts)
    fine = {}                                             # smallest spacing wanted next to every fixed point
    for i, p in enumerate(pts):
        near = [g for j, g in ((i - 1, gaps[i - 1] if i else np.inf), (i, gaps[i] if i < len(gaps) else np.inf))]
        fine[i] = min(h, *near) if 0 < i < len(pts) - 1 else h
    out = [pts[:1]]
    for i, g in enumerate(gaps):
        a, b = min(fine[i] * growth, h), min(fine[i + 1] * growth, h)
        if g <= h * 1.0001 and g <= 1.5 * min(a, b):
            out.append(pts[i + 1:i + 2])
            continue
        left, right = [0.0], [g]                          # grow from both ends until they meet
        while right[-1] - left[-1] > max(a, b):
            if a <= b:
                left.append(left[-1] + a)
                a = min(a * growth, h)
            else:
                right.append(right[-1] - b)
                b = min(b * growth, h)
        rest = right[-1] - left[-1]
        inner = np.array(left[1:] + right[1:][::-1])
        if rest > h:
            n = int(np.ceil(rest / h))
            inner = np.sort(np.r_[inner, left[-1] + rest * np.arange(1, n) / n])
        elif rest < 0.35 * min(a, b) and len(inner) > 1:  # drop one of two lines that nearly meet
            inner = np.delete(inner, int(np.argmin(np.abs(inner - left[-1]))))
        t = np.r_[0.0, np.sort(inner), g]
        out.append(pts[i] + t[1:])
    x = np.concatenate(out)
    x[np.argmin(np.abs(x - hi))] = hi
    big = np.diff(x)
    if big.max() > h * 1.0001:                            # after dropping a line
        x = np.concatenate([[x[0]]] + [x[i] + (x[i + 1] - x[i]) * np.arange(1, n + 1) / n
                                       for i, n in enumerate(np.ceil(big / (h * 1.0001)).astype(int))])
    return x


def _sheet(P):
    """Triangles of a grid of points ``(n, m, 3)``, diagonals alternating."""
    n, m = P.shape[:2]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    a = (i * m + j).ravel()
    b, c, d = a + m, a + m + 1, a + 1                     # a-b along i, a-d along j
    alt = ((i + j) % 2 == 0).ravel()
    f1 = np.where(alt[:, None], np.c_[a, b, c], np.c_[a, b, d])
    f2 = np.where(alt[:, None], np.c_[a, c, d], np.c_[b, c, d])
    return P.reshape(-1, 3), np.concatenate([f1, f2])


def plate(size_x: float, size_y: float, h: float, z: float = 0.0, through_x=(), through_y=(), center=(0.0, 0.0),
          material=None, name="plate") -> Body:
    """Flat rectangular sheet of metal in the plane ``z``."""
    x = grid_lines(center[0] - size_x / 2, center[0] + size_x / 2, h, through_x)
    y = grid_lines(center[1] - size_y / 2, center[1] + size_y / 2, h, through_y)
    X, Y = np.meshgrid(x, y, indexing="ij")
    v, f = _sheet(np.stack([X, Y, np.full(X.shape, float(z))], -1))
    return Body(v, f, material, name)


def box(size, h: float, center=(0.0, 0.0, 0.0), through_x=(), through_y=(), through_z=(), material=None,
        name="box") -> Body:
    """Closed box ``size = (x, y, z)``."""
    c, s = np.asarray(center, float), np.asarray(size, float)
    g = [grid_lines(c[i] - s[i] / 2, c[i] + s[i] / 2, h, t) for i, t in enumerate((through_x, through_y, through_z))]
    parts = []
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        U, W = np.meshgrid(g[u], g[w], indexing="ij")
        for side, x in ((1, g[ax][-1]), (-1, g[ax][0])):
            P = np.empty(U.shape + (3,))
            P[..., ax], P[..., u], P[..., w] = x, U, W
            v, f = _sheet(P)
            parts.append(Body(v, f if side > 0 else f[:, ::-1]))
    b = merge(*parts)
    v, f = _weld_exact(b.vertices, b.faces)
    return Body(v, f, material, name)


def _weld_exact(v, f, tol=None):
    from .mom import _weld
    tol = 1e-9 * float(np.ptp(v, axis=0).max()) if tol is None else tol
    v, f = _weld(v, f, tol)
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    return v, f[ok]


def sphere(radius: float, h: float, center=(0.0, 0.0, 0.0), material=None, name="sphere") -> Body:
    """Closed sphere with the exact volume of the round one."""
    from ..mesh import icosphere
    n = 0
    while 1.0515 * radius / 2 ** n * 1.12 > h and n < 7:     # edge of an icosahedron, stretched on the sphere
        n += 1
    v, f = icosphere(n, radius)
    T = v[f]
    vol = np.einsum("ti,ti->", T[:, 0], np.cross(T[:, 1], T[:, 2])) / 6
    v = v * (4 / 3 * np.pi * radius ** 3 / vol) ** (1 / 3)
    return Body(v + np.asarray(center, float), f, material, name)


def revolve(profile, h: float, center=(0.0, 0.0, 0.0), material=None, name="body of revolution",
            squash: float = 1.0) -> Body:
    """Body made by turning ``profile`` (points ``(radius, z)``) about the z
    axis. Ends with radius zero are closed by a tip; ``squash`` scales the y
    axis (elliptic cross-section)."""
    p = np.asarray(profile, float)
    pts = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / h)))
        pts += [a + (b - a) * i / n for i in range(1, n + 1)]
    p = np.array(pts)
    rmax = p[:, 0].max()
    rings, v = [], []
    for r, z in p:
        k = 1 if r < 1e-9 * rmax else max(6, int(np.ceil(2 * np.pi * r / h)))
        t = 2 * np.pi * np.arange(k) / k + (np.pi / k if len(rings) % 2 else 0.0)
        rings.append((sum(len(x) for x in v), t))
        v.append(np.c_[r * np.cos(t), squash * r * np.sin(t), np.full(k, z)])
    f = []
    for (o0, t0), (o1, t1) in zip(rings[:-1], rings[1:]):
        f += _zip_rings(o0, t0, o1, t1)
    V, F = _weld_exact(np.concatenate(v), np.array(f))
    return Body(V + np.asarray(center, float), _outwards(V, F), material, name)


def _outwards(V, F):
    """The faces ``F``, all turned if they enclose a negative volume."""
    p = V[F]
    return F if np.einsum("ti,ti->", p[:, 0], np.cross(p[:, 1], p[:, 2])) >= 0 else F[:, ::-1]


def _zip_rings(o0, t0, o1, t1):
    """Triangles between two rings with different numbers of points."""
    n0, n1 = len(t0), len(t1)
    if n0 == 1 and n1 == 1:
        return []
    if n0 == 1:
        return [(o0, o1 + j, o1 + (j + 1) % n1) for j in range(n1)]
    if n1 == 1:
        return [(o0 + i, o1, o0 + (i + 1) % n0) for i in range(n0)]
    out, i, j = [], 0, 0
    j0 = int(np.argmin(np.abs(np.angle(np.exp(1j * (t1 - t0[0]))))))
    s = t0[0] + np.angle(np.exp(1j * (t1[j0] - t0[0])))
    while i < n0 or j < n1:
        a = t0[0] + 2 * np.pi * (i + 1) / n0
        b = s + 2 * np.pi * (j + 1) / n1
        if j >= n1 or (i < n0 and a <= b):
            out.append((o0 + i % n0, o1 + (j0 + j) % n1, o0 + (i + 1) % n0))
            i += 1
        else:
            out.append((o0 + i % n0, o1 + (j0 + j) % n1, o1 + (j0 + j + 1) % n1))
            j += 1
    return out


def cylinder(radius: float, height: float, h: float, center=(0.0, 0.0, 0.0), squash: float = 1.0, material=None,
             name="cylinder") -> Body:
    """Closed upright cylinder (elliptic with ``squash``), centred at ``center``."""
    z = height / 2
    return revolve([(0, -z), (radius, -z), (radius, z), (0, z)], h, center, material, name, squash)


def almond(length: float = 9.936 * 0.0254, h: float = 0.01, name="almond") -> Body:
    """The NASA almond, a public radar benchmark (Woo et al., IEEE Antennas
    Propag. Mag. 35(1), 1993), tip along +x."""
    def half_width(t):
        a = 0.193333 * np.sqrt(np.maximum(1 - (t / 0.416667) ** 2, 0))
        b = 4.83345 * (np.sqrt(np.maximum(1 - (t / 2.08335) ** 2, 0)) - 0.96)
        return np.where(t < 0, a, np.maximum(b, 0))
    t = np.linspace(-0.416667, 0.58333, 4001)
    w = half_width(t)
    w[0] = w[-1] = 0.0
    s = np.r_[0, np.cumsum(np.hypot(np.diff(t), np.diff(w)))]
    n = int(np.ceil(s[-1] * length / h))
    u = np.linspace(0, s[-1], n + 1)
    ti, wi = np.interp(u, s, t), np.interp(u, s, w)
    b = _elliptic_rings(ti * length, wi * length, wi * length * (0.064444 / 0.193333), h)
    b.name = name
    return b


def _elliptic_rings(x, a, c, h, multiple=2):
    """Closed body along x with elliptic sections (half axes ``a`` in y, ``c`` in z).
    Each ring has a ``multiple`` of points: with 4, there is one on each half axis."""
    v, rings = [], []
    for i, (xi, ai, ci) in enumerate(zip(x, a, c)):
        if ai < 1e-9 * a.max():
            t = np.zeros(1)
        else:
            tt = np.linspace(0, 2 * np.pi, 721)
            arc = np.r_[0, np.cumsum(np.hypot(np.diff(ai * np.cos(tt)), np.diff(ci * np.sin(tt))))]
            k = multiple * int(np.ceil(max(arc[-1] / h, 5) / multiple))
            t = np.interp(np.arange(k) / k * arc[-1], arc, tt)
        rings.append((sum(len(q) for q in v), t))
        v.append(np.c_[np.full(len(t), xi), ai * np.cos(t), ci * np.sin(t)])
    V = np.concatenate(v)
    f = []
    for (o0, t0), (o1, t1) in zip(rings[:-1], rings[1:]):
        f += _stitch(V, o0, len(t0), o1, len(t1))
    V, F = _weld_exact(V, np.array(f))
    return Body(V, _outwards(V, F))


def _stitch(V, o0, n0, o1, n1):
    """Triangles between two closed rings that both start at the same side,
    taking the shorter diagonal each time."""
    if n0 == 1:
        return [(o0, o1 + j, o1 + (j + 1) % n1) for j in range(n1)]
    if n1 == 1:
        return [(o0 + i, o1, o0 + (i + 1) % n0) for i in range(n0)]
    out, i, j = [], 0, 0
    while i < n0 or j < n1:
        a, b = o0 + i % n0, o1 + j % n1
        a2, b2 = o0 + (i + 1) % n0, o1 + (j + 1) % n1
        if j >= n1 or (i < n0 and np.linalg.norm(V[a2] - V[b]) <= np.linalg.norm(V[b2] - V[a])):
            out.append((a, b, a2))
            i += 1
        else:
            out.append((a, b, b2))
            j += 1
    return out


# --------------------------------------------------------------------------- #
# wires and antennas
# --------------------------------------------------------------------------- #

def _across(axis):
    """A unit vector across ``axis`` (the width direction of a strip)."""
    a = np.asarray(axis, float)
    t = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 * np.linalg.norm(a) else np.array([1.0, 0.0, 0.0])
    t = t - a * (t @ a) / (a @ a)
    return t / np.linalg.norm(t)


def strip(points, width: float, segments, across=None, closed: bool = False, name="strip") -> Body:
    """Narrow metal strip along a polyline ``points (P, 3)``. ``segments``:
    cells per piece (a number, or one per piece); ``across``: the width
    direction."""
    p = np.asarray(points, float)
    if closed:
        p = np.vstack([p, p[:1]])
    n = np.broadcast_to(np.asarray(segments, int), (len(p) - 1,))
    q = np.concatenate([p[:1]] + [a + (b - a) * np.arange(1, m + 1)[:, None] / m
                                  for a, b, m in zip(p[:-1], p[1:], n)])
    t = _across(p[1] - p[0]) if across is None else np.asarray(across, float) / np.linalg.norm(across)
    P = np.stack([q - t * width / 2, q + t * width / 2], 1)
    v, f = _sheet(P)
    if closed:
        v, f = _weld_exact(v, f)
    return Body(v, f, None, name)


def _width(radius, width):
    if (radius is None) == (width is None):
        raise ValueError("give the wire radius or the strip width")
    return 4 * float(radius) if width is None else float(width)


def dipole(length: float, radius: float | None = None, width: float | None = None, segments: int = 20,
           center=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), across=None, fed: bool = True, name="dipole"):
    """Straight wire of ``length`` along ``axis``, fed in the middle:
    ``(body, port)`` (only the body with ``fed=False``)."""
    w = _width(radius, width)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    c = np.asarray(center, float)
    n = 2 * max(1, int(round(segments / 2)))
    t = _across(a) if across is None else np.asarray(across, float) / np.linalg.norm(across)
    b = strip([c - a * length / 2, c, c + a * length / 2], w, n // 2, t, name=name)
    if not fed:
        return b
    return b, Port([(c - t * w / 2, c + t * w / 2)], tuple(a), name)


def monopole(height: float, radius: float | None = None, width: float | None = None, segments: int = 10,
             base=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), across=(1.0, 0.0, 0.0), name="monopole"):
    """Wire that stands on a conductor at ``base``, fed at its foot:
    ``(body, port)``. The conductor is the ground plane of the
    :class:`~propagon.fullwave.mom.Model` or a mesh with an edge under the
    foot: build it with ``through`` lines at the two ends of the foot (``base -/+ across
    width / 2``) and at its own coordinate across them."""
    w = _width(radius, width)
    b0 = np.asarray(base, float)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.asarray(across, float) / np.linalg.norm(across)
    b = strip([b0, b0 + a * height], w, segments, t, name=name)
    return b, Port([(b0 - t * w / 2, b0 + t * w / 2)], tuple(a), name)


def yagi(elements, spacings, radius: float, driven: int = 1, segments: int = 14, center=(0.0, 0.0, 0.0),
         name="yagi"):
    """Yagi-Uda antenna that points to +x with elements along z: ``elements``
    are their lengths from the reflector to the last director, ``spacings``
    the distances between neighbours."""
    x = np.r_[0.0, np.cumsum(np.asarray(spacings, float))]
    if len(x) != len(elements):
        raise ValueError("give one spacing less than elements")
    c = np.asarray(center, float)
    out, port = [], None
    for i, (L, xi) in enumerate(zip(elements, x)):
        r = dipole(L, radius, segments=segments, center=c + [xi, 0, 0], across=(0, 1, 0), fed=i == driven, name=name)
        if i == driven:
            r, port = r
        out.append(r)
    return merge(*out), port


def loop(radius: float, wire_radius: float, segments: int = 32, center=(0.0, 0.0, 0.0), name="loop"):
    """Circular loop in the x-y plane, fed on the +x side: ``(body, port)``."""
    c = np.asarray(center, float)
    w = 4 * wire_radius
    t = 2 * np.pi * np.arange(segments) / segments
    q = c + radius * np.c_[np.cos(t), np.sin(t), 0 * t]
    b = strip(q, w, 1, across=(0, 0, 1), closed=True, name=name)
    e = np.array([0, 0, w / 2])
    return b, Port([(q[0] - e, q[0] + e)], (0.0, 1.0, 0.0), name)


def patch(length: float, width: float, height: float, feed: float, h: float, probe_width: float | None = None,
          ground=None, center=(0.0, 0.0, 0.0), name="patch"):
    """Patch antenna in air above a conductor: a ``length`` (x) by ``width``
    (y) sheet at ``height``, fed by a vertical strip ``feed`` metres from its
    centre along x. ``ground``: ``None`` for the infinite ground plane of the
    :class:`~propagon.fullwave.mom.Model`, or the ``(x, y)`` size of a finite
    one, which is then part of the body. Returns ``(body, port)``."""
    c = np.asarray(center, float)
    w = min(h, width / 8) if probe_width is None else float(probe_width)
    fx, ly = c[0] + feed, (c[1] - w / 2, c[1] + w / 2)
    top = plate(length, width, h, c[2] + height, (fx,), ly, c[:2])
    n = max(1, int(np.ceil(height / h)))
    foot = np.array([fx, c[1], c[2]])
    probe = strip([foot, foot + [0, 0, height]], w, n, across=(0, 1, 0))
    parts = [top, probe]
    if ground is not None:
        parts.append(plate(ground[0], ground[1], h, c[2], (fx,), ly, c[:2]))
    b = merge(*parts)
    b.name = name
    e = np.array([0, w / 2, 0])
    return b, Port([(foot - e, foot + e)], (0.0, 0.0, 1.0), name)


def refine(body, h: float) -> Body:
    """The same surface with every edge split until none is longer than
    ``h``; neighbours stay connected. ``body``: a :class:`Body`, a
    :class:`~propagon.objects.SceneObject` or ``(vertices, faces)``."""
    from ..objects import SceneObject
    if isinstance(body, SceneObject):
        t = body.local_triangles()
        if body.footprint is not None:                    # an extruded shape has walls and a roof: add the floor
            roof = t[np.ptp(t[:, :, 2], axis=1) == 0]
            t = np.concatenate([t, np.where([True, True, False], roof, body.base)[:, ::-1]])
        t = t * body.scale
        metal = "metal" in body.material.name
        body = Body(t.reshape(-1, 3), np.arange(3 * len(t)).reshape(-1, 3), None if metal else body.material, body.name)
    elif not isinstance(body, Body):
        body = Body(*body)
    v, f = _weld_exact(body.vertices, body.faces)
    for _ in range(40):
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        u, inv = np.unique(np.sort(e, 1), axis=0, return_inverse=True)
        inv = inv.reshape(3, -1).T
        ln = np.linalg.norm(v[u[:, 0]] - v[u[:, 1]], axis=1)
        if ln.max() <= h * (1 + 1e-9):
            break
        # split only edges close to the longest one of a triangle: keeps the angles
        lt = ln[inv]
        want = lt >= 0.75 * lt.max(1, keepdims=True)
        split = np.zeros(len(u), bool)
        split[inv[want]] = True
        split &= ln > h * (1 + 1e-9)
        mid = np.full(len(u), -1)
        mid[split] = len(v) + np.arange(split.sum())
        v = np.vstack([v, (v[u[split, 0]] + v[u[split, 1]]) / 2])
        new = []
        for t, m in zip(f, mid[inv]):
            k = int((m >= 0).sum())
            if k == 0:
                new.append(t)
            elif k == 3:
                new += [(t[0], m[0], m[2]), (m[0], t[1], m[1]), (m[2], m[1], t[2]), (m[0], m[1], m[2])]
            elif k == 1:
                i = int(np.argmax(m >= 0))
                a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
                new += [(a, m[i], c), (m[i], b, c)]
            else:
                i = int(np.argmin(m >= 0))                 # the edge that stays
                a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
                p, q = m[(i + 1) % 3], m[(i + 2) % 3]        # on b-c and c-a
                new.append((q, p, c))
                if np.linalg.norm(v[a] - v[p]) <= np.linalg.norm(v[b] - v[q]):
                    new += [(a, b, p), (a, p, q)]
                else:
                    new += [(a, b, q), (b, p, q)]
        f = np.array(new, int)
    return Body(v, f, body.material, body.name)
