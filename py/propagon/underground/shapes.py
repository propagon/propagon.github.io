"""Cross-sections of tunnels, mines, pipes and lava tubes, and the waves that fit into them.

::

    from propagon import underground as ug

    metro = ug.circle(5.6, floor=0.9)                      # a bored tunnel with a track bed
    road = ug.arch(8.6, 6.1, wall=2.0)                     # upright walls under a curved roof
    busy = metro.with_boxes(ug.Box(0.0, 2.8, 3.6))         # beside a train
    metro.modes(300).kt                                    # wavenumbers across the tunnel [rad/m]

A tunnel that is many wavelengths wide guides waves that nearly vanish on its walls:
the modes solve ``laplace(psi) + kt^2 psi = 0`` with ``psi = 0`` on rock, concrete or soil. This module finds
them for any shape whose roof and floor are curves over the width, with elements of high order (``numpy`` only).
What the walls take from each mode follows from its slope at the wall, see :mod:`propagon.underground.line`.

``y`` runs across the tunnel from its middle to the left, ``z`` up from the floor, all in metres.
"""
from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np

__all__ = ["Shape", "Box", "Modes", "rectangle", "arch", "ellipse", "circle"]


@dataclasses.dataclass(frozen=True)
class Box:
    """Something that stands on the floor along a whole piece of tunnel: a train, a lorry, a platform.

    ``y``: its middle across the tunnel, ``width``, ``height`` of its top over the floor (m), and
    ``material``, a name or a complex relative permittivity."""

    y: float
    width: float
    height: float
    material: object = "metal"


@functools.lru_cache(maxsize=64)
def _gll(p):
    """Gauss-Lobatto-Legendre nodes, weights and matrix of derivatives of order ``p``."""
    P = np.polynomial.legendre.Legendre.basis(p)
    x = np.r_[-1.0, np.sort(P.deriv().roots().real), 1.0]
    for _ in range(3):                                                 # polish the inner nodes
        d1, d2 = P.deriv()(x[1:-1]), P.deriv(2)(x[1:-1])
        x[1:-1] -= d1 / d2
    w = 2 / (p * (p + 1) * P(x) ** 2)
    return x, w, _lagrange(p, x, True)[1]


def _lagrange(p, x, derivative=False):
    """Values ``(len(x), p + 1)`` of the nodal polynomials at ``x``, and their derivatives."""
    nodes = _gll_nodes(p)
    c = _bary(p)
    x = np.atleast_1d(np.asarray(x, float))
    d = x[:, None] - nodes
    hit = np.abs(d) < 1e-13
    d = np.where(hit, 1.0, d)
    t = c / d
    L = t / t.sum(1, keepdims=True)
    row = hit.any(1)
    L[row] = hit[row]
    if not derivative:
        return L
    # derivatives of the polynomials at the nodes, then interpolated
    D = nodes[:, None] - nodes
    np.fill_diagonal(D, 1.0)
    D = (c[None] / c[:, None]) / D
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(D, -D.sum(1))
    return L, L @ D


@functools.lru_cache(maxsize=64)
def _gll_nodes(p):
    P = np.polynomial.legendre.Legendre.basis(p)
    x = np.r_[-1.0, np.sort(P.deriv().roots().real), 1.0]
    for _ in range(3):
        x[1:-1] -= P.deriv()(x[1:-1]) / P.deriv(2)(x[1:-1])
    return x


@functools.lru_cache(maxsize=64)
def _bary(p):
    x = _gll_nodes(p)
    d = 2 * (x[:, None] - x)                                           # scaled, thus no overflow
    np.fill_diagonal(d, 1.0)
    return 1 / np.prod(d, 1)


@dataclasses.dataclass(frozen=True)
class Shape:
    """A cross-section between a floor curve and a roof curve. Make one with :func:`rectangle`, :func:`arch`,
    :func:`circle` or :func:`ellipse`. ``boxes`` stand on its floor."""

    kind: str
    width: float
    height: float
    wall: float = 0.0
    floor: float = 0.0
    boxes: tuple = ()

    def __post_init__(self):
        if not (self.width > 0 and self.height > 0):
            raise ValueError("width and height must be positive")
        if self.kind == "arch" and not 0 <= self.wall < self.height:
            raise ValueError("the upright walls must be lower than the whole arch")
        if self.kind == "ellipse" and not 0 <= self.floor < self._full:
            raise ValueError("the filling must be lower than the whole tube")
        for i, b in enumerate(self.boxes):
            lo, hi = self.span(np.linspace(b.y - b.width / 2, b.y + b.width / 2, 33))
            if b.width <= 0 or np.any(np.isnan(lo)) or np.any(b.height <= lo) or np.any(b.height >= hi):
                raise ValueError(f"box {b} does not fit into the tunnel")
            for o in self.boxes[:i]:
                if abs(o.y - b.y) < (o.width + b.width) / 2 - 1e-9:
                    raise ValueError("boxes must not overlap")

    # ---- geometry ---------------------------------------------------------------
    @property
    def _full(self):
        return self.height + self.floor

    def _curve(self, t):
        """``(y, floor, roof)`` along the width; ``t`` runs from 0 (right side) to 1 (left side)."""
        t = np.asarray(t, float)
        if self.kind == "rectangle":
            return self.width * (t - 0.5), 0 * t, 0 * t + self.height
        a = np.pi * t
        if self.kind == "arch":
            return -self.width / 2 * np.cos(a), 0 * t, self.wall + (self.height - self.wall) * np.sin(a)
        b = self._full / 2
        zc = b - self.floor
        if zc < 0:                                                     # less than half of the ellipse is left
            a0 = math.asin(-zc / b)
            a = a0 + (np.pi - 2 * a0) * t
        s = np.sin(a)
        return -self._axis * np.cos(a), np.maximum(zc - b * s, 0.0), np.maximum(zc + b * s, 0.0)

    @property
    def _axis(self):
        """Half the full width of the ellipse; ``width`` is the widest open part."""
        b = self._full / 2
        zc = b - self.floor
        return self.width / 2 if zc >= 0 else self.width / 2 / math.sqrt(1 - (zc / b) ** 2)

    def _breaks(self):
        """Values of ``t`` where the floor or the roof has a kink."""
        if self.kind == "ellipse":
            b = self._full / 2
            zc = b - self.floor
            if 0 < zc < b:
                c = math.asin(zc / b) / math.pi
                return [0.0, c, 1 - c, 1.0]
        return [0.0, 1.0]

    def _t_of_y(self, y):
        y = np.asarray(y, float)
        if self.kind == "rectangle":
            return y / self.width + 0.5
        half = self.width / 2 if self.kind == "arch" else self._axis
        a = np.arccos(np.clip(-y / half, -1, 1))
        if self.kind == "ellipse" and self._full / 2 < self.floor:
            a0 = math.asin((self.floor - self._full / 2) / (self._full / 2))
            return (a - a0) / (np.pi - 2 * a0)
        return a / np.pi

    def span(self, y):
        """Height of the floor and of the roof at ``y`` (NaN outside), without boxes."""
        y = np.asarray(y, float)
        _, lo, hi = self._curve(np.clip(self._t_of_y(y), 0, 1))
        out = np.abs(y) > self.width / 2 * (1 + 1e-12)
        return np.where(out, np.nan, lo), np.where(out, np.nan, hi)

    def contains(self, y, z):
        """Whether points are in the open part of the tunnel."""
        y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
        lo, hi = self.span(y)
        with np.errstate(invalid="ignore"):
            ok = (z > lo) & (z < hi)
        for b in self.boxes:
            ok &= ~((np.abs(y - b.y) <= b.width / 2) & (z <= b.height))
        return ok

    @functools.cached_property
    def area(self) -> float:
        """Open area in m2."""
        x, w = np.polynomial.legendre.leggauss(60)
        out = 0.0
        t = self._breaks()
        for a, b in zip(t, t[1:]):
            s = (a + b) / 2 + (b - a) / 2 * x
            e = 1e-6
            y1, _, _ = self._curve(s + e)
            y0, _, _ = self._curve(s - e)
            _, lo, hi = self._curve(s)
            out += float(np.sum(w * (hi - lo) * (y1 - y0) / (2 * e)) * (b - a) / 2)
        for b in self.boxes:
            y = b.y + b.width / 2 * x
            out -= float(np.sum(w * (b.height - self.span(y)[0])) * b.width / 2)
        return out

    def outline(self, points: int = 96):
        """The wall as a closed line ``(n, 2)`` of ``(y, z)``, without boxes, from the middle of the floor over
        the left side, the roof and the right side."""
        t = np.linspace(0, 1, points // 2 + 1)
        y, lo, hi = self._curve(np.unique(np.r_[t, self._breaks()]))
        low, up = np.c_[y, lo], np.c_[y, hi]
        ring = np.concatenate([low, up[::-1]])
        keep = np.r_[True, np.linalg.norm(np.diff(ring, axis=0), axis=1) > 1e-9]
        ring = ring[keep]
        start = int(np.argmin(np.hypot(ring[:, 0], ring[:, 1])))
        return np.roll(ring, -start, 0)

    def with_boxes(self, *boxes) -> "Shape":
        """The same cross-section with boxes on its floor."""
        return dataclasses.replace(self, boxes=tuple(boxes))

    def equal_rectangle(self) -> "Shape":
        """The rectangle of the same area and the same ratio of width to height."""
        s = math.sqrt(dataclasses.replace(self, boxes=()).area / (self.width * self.height))
        return rectangle(self.width * s, self.height * s)

    # ---- modes --------------------------------------------------------------------
    def modes(self, count: int = 200, free: str = "") -> "Modes":
        """The ``count`` modes that vary least across the tunnel. ``free``: ``"v"`` for an upright and ``"h"`` for
        a level electric field, which do not vanish on the tops and on the sides of metal boxes."""
        if free not in ("", "v", "h"):
            raise ValueError("free must be '', 'v' or 'h'")
        metal = [_is_metal(b.material) for b in self.boxes]
        return _solve(self, int(count), free if any(metal) else "")


def rectangle(width: float, height: float) -> Shape:
    """A corridor, a cut-and-cover tunnel or a mine entry."""
    return Shape("rectangle", float(width), float(height))


def arch(width: float, height: float, wall: float = 0.0) -> Shape:
    """Upright walls of height ``wall`` under a roof with the shape of half an ellipse, ``height`` m high in the middle."""
    return Shape("arch", float(width), float(height), wall=float(wall))


def ellipse(width: float, height: float, floor: float = 0.0) -> Shape:
    """A tube with the full axes ``width`` and ``height`` whose lowest ``floor`` metres are filled, as in a lava tube."""
    b = height / 2
    zc = b - floor
    if not 0 <= floor < height:
        raise ValueError("the filling must be lower than the whole tube")
    open_width = width if zc >= 0 else width * math.sqrt(1 - (zc / b) ** 2)
    return Shape("ellipse", float(open_width), float(height - floor), floor=float(floor))


def circle(diameter: float, floor: float = 0.0) -> Shape:
    """A bored tunnel or a pipe; ``floor``: depth in m of the track bed, the road or the water on its bottom."""
    return ellipse(diameter, diameter, floor)


def _is_metal(m):
    if isinstance(m, str):
        return m in ("metal", "itu-metal")
    if isinstance(m, (int, float, complex)):
        return abs(complex(m)) > 1e4
    return bool(getattr(m, "name", "").endswith("metal"))


# ---- elements of high order --------------------------------------------------------------------
@dataclasses.dataclass
class Edge:
    """The wall as seen by the modes: ``n`` points with weights (m), outward normals, tangents and the part they belong to."""

    y: np.ndarray
    z: np.ndarray
    weight: np.ndarray
    normal: np.ndarray                                                 # (n, 2)
    part: np.ndarray                                                   # 0 wall and roof, 1 floor, 2 + i box i
    slope: np.ndarray                                                  # (n, M) derivative of the modes along the normal
    along: np.ndarray                                                  # (n, M) derivative of the slope along the wall
    segment: np.ndarray                                                # number of the straight or smooth piece of wall
    free: np.ndarray                                                   # (n,) the mode does not vanish here (metal)


@dataclasses.dataclass
class Modes:
    """Modes of one cross-section: ``kt`` (M,) wavenumber across it in rad/m, normalised to ``integral(psi^2) = 1``."""

    shape: Shape
    kt: np.ndarray
    edge: Edge
    y_matrix: np.ndarray                                               # integral(psi_m y psi_n)
    z_matrix: np.ndarray
    _grid: dict = dataclasses.field(repr=False, default=None)

    def __len__(self):
        return len(self.kt)

    def values(self, y, z) -> np.ndarray:
        """The modes ``(n, M)`` at points; zero outside the open part."""
        y, z = (np.asarray(v, float).ravel() for v in np.broadcast_arrays(y, z))
        g = self._grid
        out = np.zeros((len(y), len(self.kt)))
        inside = self.shape.contains(y, z)
        t = np.clip(self.shape._t_of_y(np.where(inside, y, 0.0)), 0, 1)
        col = np.clip(np.searchsorted(g["t"], t, side="right") - 1, 0, len(g["t"]) - 2)
        s = 2 * (t - g["t"][col]) / (g["t"][col + 1] - g["t"][col]) - 1
        p = g["p"]
        for c in np.unique(col[inside]):
            n = np.nonzero(inside & (col == c))[0]
            L = _lagrange(p, s[n])
            Z = L @ g["Z"][c * p:(c + 1) * p + 1]                       # heights of all node lines at these points
            rows = Z[:, ::p]
            r = np.clip(np.sum(rows[:, 1:-1] <= z[n, None], 1), 0, rows.shape[1] - 2)
            lo, hi = rows[np.arange(len(n)), r], rows[np.arange(len(n)), r + 1]
            e = 2 * (z[n] - lo) / np.maximum(hi - lo, 1e-300) - 1
            for k in np.unique(r):
                m = np.nonzero(r == k)[0]
                ids = g["id"][c * p:(c + 1) * p + 1, k * p:(k + 1) * p + 1]
                U = np.where(ids[..., None] >= 0, g["U"][ids], 0.0)
                out[n[m]] = np.einsum("ai,aj,ijm->am", L[m], _lagrange(p, e[m]), U, optimize=True)
        return out


@functools.lru_cache(maxsize=24)
def _solve(shape: Shape, count: int, free: str) -> Modes:
    area = shape.area
    kmax = math.sqrt(4 * math.pi * count / area) + 1.2 * math.pi * (shape.width + shape.height) / area     # Weyl's law with the edge term
    step = 28.0 / kmax                                                 # largest element: 4.5 wavelengths
    # columns: kinks of the curves and sides of the boxes, then pieces of equal length
    cuts = [(t, None) for t in shape._breaks()]
    boxes = sorted(shape.boxes, key=lambda b: b.y)
    for b in boxes:
        cuts += [(float(shape._t_of_y(b.y - b.width / 2)), None), (float(shape._t_of_y(b.y + b.width / 2)), None)]
    ts = np.unique(np.round([c[0] for c in cuts], 12))
    edges_t, size = [0.0], 0.0
    for a, b in zip(ts, ts[1:]):
        fine = np.linspace(a, b, 201)
        y, lo, hi = shape._curve(fine)
        run = np.r_[0.0, np.cumsum(np.maximum(np.hypot(np.diff(y), np.diff(hi)), np.hypot(np.diff(y), np.diff(lo))))]
        n = max(1, math.ceil(run[-1] / step))
        new = np.r_[a, np.interp(run[-1] * np.arange(1, n) / n, run, fine), b]          # equal lengths along the longer curve
        for c, d in zip(new, new[1:]):                                 # beside an upright wall y goes with the square of t: finer there
            most = (d - c) * np.max((np.diff(run) / np.diff(fine))[(fine[1:] > c) & (fine[:-1] < d)])
            m = max(1, math.ceil(most / (1.3 * run[-1] / n)))
            edges_t += list(np.linspace(c, d, m + 1)[1:])
            size = max(size, most / m)
    t = np.array(edges_t)
    C = len(t) - 1
    middle = (t[1:] + t[:-1]) / 2
    ym = shape._curve(middle)[0]
    owner = np.full(C, -1)
    for i, b in enumerate(boxes):
        owner[np.abs(ym - b.y) < b.width / 2] = i
    # the line that splits the columns into an upper and a lower layer passes over the tops of the boxes
    tall = float(np.max(np.diff(shape._curve(np.linspace(0, 1, 65))[1:], axis=0)))
    p = math.ceil(3 + 0.42 * kmax * max(size, tall / math.ceil(tall / step)))   # 2.6 nodes per wavelength and 3 more
    x, wx, D = _gll(p)
    tn = (t[:-1, None] + (x + 1) / 2 * np.diff(t)[:, None])            # (C, p+1)
    Y, lo, hi = shape._curve(tn)
    if boxes:
        node_f = np.full(C + 1, np.nan)
        frac = np.empty_like(Y)
        _, lt, ht = shape._curve(t)
        for c in range(C):
            if owner[c] >= 0:
                node_f[c:c + 2] = [(boxes[owner[c]].height - lt[k]) / (ht[k] - lt[k]) for k in (c, c + 1)]
        known = np.nonzero(~np.isnan(node_f))[0]
        rest = np.isnan(node_f)
        base = np.interp(t, np.r_[0.0, t[known], 1.0], np.r_[0.45, node_f[known], 0.45])
        node_f[rest] = base[rest]
        for c in range(C):
            if owner[c] >= 0:
                frac[c] = (boxes[owner[c]].height - lo[c]) / (hi[c] - lo[c])
            else:
                frac[c] = node_f[c] + (x + 1) / 2 * (node_f[c + 1] - node_f[c])
        below = max(1, math.ceil(np.nanmax(frac * (hi - lo)) / step))
        above = max(1, math.ceil(np.nanmax((1 - frac) * (hi - lo)) / step))
        layers = [(0 * frac, frac)] * 1 + [(frac, 0 * frac + 1)]
        split = (below, above)
    else:
        layers, split = [(np.zeros_like(Y), np.ones_like(Y))], (max(1, math.ceil(np.max(hi - lo) / step)),)
    R = sum(split)
    active = np.ones((C, R), bool)
    if boxes:
        active[owner >= 0, :split[0]] = False
    # heights of the nodes: (C, p+1, R*p+1)
    H = hi - lo
    Zc = np.empty((C, p + 1, R * p + 1))
    row = 0
    for (f0, f1), n in zip(layers, split):
        for r in range(n):
            q = (r + (x + 1) / 2) / n
            Zc[:, :, row * p:(row + 1) * p + 1] = (lo + H * f0)[..., None] + (H * (f1 - f0))[..., None] * q
            row += 1
    nI, nJ = C * p + 1, R * p + 1
    Yn, Zn = np.empty(nI), np.empty((nI, nJ))
    for c in range(C):
        Yn[c * p:(c + 1) * p + 1] = Y[c]
        Zn[c * p:(c + 1) * p + 1] = Zc[c]
    # nodes on the wall are fixed to zero, except on metal that the field meets at a right angle
    held = np.zeros((nI, nJ), bool)
    used = np.zeros((nI, nJ), bool)
    walls = []                                                         # (cell, side, part, free)
    metal = [_is_metal(b.material) for b in boxes]
    index = {id(b): i for i, b in enumerate(shape.boxes)}
    for c in range(C):
        for r in range(R):
            if not active[c, r]:
                continue
            I, J = slice(c * p, (c + 1) * p + 1), slice(r * p, (r + 1) * p + 1)
            used[I, J] = True
            for side in range(4):                                      # 0 below, 1 above, 2 right (small y), 3 left
                cc, rr = c + (side == 3) - (side == 2), r + (side == 1) - (side == 0)
                if 0 <= cc < C and 0 <= rr < R and active[cc, rr]:
                    continue
                part, loose = (1 if side == 0 else 0), False
                if 0 <= cc < C and 0 <= rr < R:                        # the neighbour is a box
                    o = owner[cc]
                    part = 2 + index[id(boxes[o])]
                    loose = metal[o] and ((free == "v" and side < 2) or (free == "h" and side > 1))
                walls.append((c, r, side, part, loose))
                if not loose:
                    if side == 0:
                        held[I, r * p] = True
                    elif side == 1:
                        held[I, (r + 1) * p] = True
                    elif side == 2:
                        held[c * p, J] = True
                    else:
                        held[(c + 1) * p, J] = True
    keep = used & ~held
    ident = np.full((nI, nJ), -1)
    ident[keep] = np.arange(keep.sum())
    N = int(keep.sum())
    # stiffness with Gauss points inside the elements (some elements close to a point at the side), diagonal mass
    g, wg = np.polynomial.legendre.leggauss(p + 3)
    Lg, dLg = _lagrange(p, g, True)
    K, mass, by_wall = np.zeros((N, N)), np.zeros(N), {}
    for c in range(C):
        ys_n = D @ Y[c]
        ys = dLg @ Y[c]                                                # dy/ds at the Gauss points
        for r in range(R):
            if not active[c, r]:
                continue
            Z = Zc[c][:, r * p:(r + 1) * p + 1]
            zs, ze = dLg @ Z @ Lg.T, Lg @ Z @ dLg.T
            Jg = ys[:, None] * ze
            W = np.outer(wg, wg) * Jg
            # d/dy = (d/ds - zs/ze d/de) / ys,   d/dz = d/de / ze
            Bs = np.einsum("ai,bj->abij", dLg, Lg)
            Be = np.einsum("ai,bj->abij", Lg, dLg)
            By = (Bs - (zs / ze)[..., None, None] * Be) / ys[:, None, None, None]
            Bz = Be / ze[..., None, None]
            n2 = (p + 1) ** 2
            By, Bz = By.reshape(-1, n2), Bz.reshape(-1, n2)
            w = W.ravel()[:, None]
            k = By.T @ (w * By) + Bz.T @ (w * Bz)
            ids = ident[c * p:(c + 1) * p + 1, r * p:(r + 1) * p + 1].ravel()
            ok = ids >= 0
            a = ids[ok]
            K[np.ix_(a, a)] += k[np.ix_(ok, ok)]
            if not ok.all():
                by_wall[c, r] = np.nonzero(~ok)[0], a, k[np.ix_(~ok, ok)]
            m = (np.outer(wx, wx) * ys_n[:, None] * (Z @ D.T)).ravel()
            mass[a] += m[ok]
    s = 1 / np.sqrt(mass)
    count = min(count, N // 3)
    lam, V = _lowest(s[:, None] * K * s, count, _mirror(shape, keep, ident))
    U = V * s[:, None]
    yy, zz = np.broadcast_to(Yn[:, None], (nI, nJ))[keep], Zn[keep]
    big = np.abs(U).argmax(0)                                          # a fixed sign makes results repeatable
    U = U * np.sign(U[big, np.arange(count)])
    ymat, zmat = U.T @ ((mass * yy)[:, None] * U), U.T @ ((mass * zz)[:, None] * U)
    # slope at the nodes on the wall, from the balance of the elements there: far more exact than a derivative of the modes
    push, share = np.zeros((nI * nJ, count)), np.zeros(nI * nJ)
    number = np.arange(nI * nJ).reshape(nI, nJ)
    for (c, r), (own, a, k) in by_wall.items():
        push[number[c * p:(c + 1) * p + 1, r * p:(r + 1) * p + 1].ravel()[own]] += k @ U[a]
    for c, r, side, _, loose in walls:
        if not loose:
            Z, ids = Zc[c][:, r * p:(r + 1) * p + 1], number[c * p:(c + 1) * p + 1, r * p:(r + 1) * p + 1]
            if side < 2:
                share[ids[:, side * p]] += wx * np.hypot(D @ Y[c], D @ Z[:, side * p])
            else:
                share[ids[(side - 2) * p]] += wx * np.abs(D @ Z[(side - 2) * p])
    held_by = share > 1e-9 * share.max()                               # no share: a corner between roof and floor, where the slope is zero
    push = np.where(held_by[:, None], push / np.where(held_by, share, 1.0)[:, None], 0.0).reshape(nI, nJ, count)
    edge = _walls(walls, p, Y, Zc, push, g, wg, Lg, dLg)
    full = np.concatenate([U, np.zeros((1, count))])                   # index -1: a node on the wall
    grid = dict(t=t, p=p, Z=Zn, id=ident, U=full, y=yy, z=zz, mass=mass)
    return Modes(shape, np.sqrt(np.maximum(lam, 0.0)), edge, ymat, zmat, grid)


def _mirror(shape, keep, ident):
    """For a tunnel that is its own mirror image: the partner of every node."""
    if any(not any(abs(o.y + b.y) < 1e-9 and o.width == b.width and o.height == b.height for o in shape.boxes) for b in shape.boxes):
        return None
    other = ident[::-1][keep]
    return other if np.all(other >= 0) else None


def _upwards(A):
    """Eigenvalues of ``A``, the lowest first, and their vectors, from the inverse. Where a tunnel ends in a point at its side the
    nodes are so close that ``A`` has entries 1e9 times as large as its low eigenvalues. Their rounding would spoil these."""
    d = 1 / np.sqrt(np.diag(A))
    G = np.linalg.inv(A * d * d[:, None]) * d * d[:, None]
    lam, V = np.linalg.eigh((G + G.T) / 2)
    return 1 / np.maximum(lam[::-1], 1e-300), V[:, ::-1]


def _lowest(A, count, partner):
    """The ``count`` lowest eigenvalues of ``A`` and their vectors; even and odd modes apart when there is a ``partner`` for each node."""
    if partner is None:
        lam, V = _upwards(A)
        return lam[:count], V[:, :count]
    n = np.arange(len(A))
    left, mid = n[n < partner], n[n == partner]
    right = partner[left]
    a, b = A[np.ix_(left, left)], A[np.ix_(left, right)]
    c = math.sqrt(2) * A[np.ix_(left, mid)]
    l1, v1 = _upwards(np.block([[a + b, c], [c.T, A[np.ix_(mid, mid)]]]))
    l2, v2 = _upwards(a - b)
    V = np.zeros((len(A), len(A)))[:, :len(l1) + len(l2)]
    k, h = len(left), math.sqrt(0.5)
    V[left, :len(l1)], V[right, :len(l1)], V[mid, :len(l1)] = h * v1[:k], h * v1[:k], v1[k:]
    V[left, len(l1):], V[right, len(l1):] = h * v2, -h * v2
    order = np.argsort(np.r_[l1, l2])[:count]
    return np.r_[l1, l2][order], V[:, order]


def _walls(walls, p, Y, Zc, push, g, wg, Lg, dLg):
    """The wall at the Gauss points of every element, with the slope of the modes there."""
    cols = {k: [] for k in ("y", "z", "weight", "normal", "part", "slope", "along", "segment", "free")}
    names = {}
    dg = np.linalg.solve(np.vander(g, increasing=True).T, _dvander(g).T).T                 # derivative of values at the Gauss points
    for c, r, side, part, loose in walls:
        Z = Zc[c][:, r * p:(r + 1) * p + 1]
        q = push[c * p:(c + 1) * p + 1, r * p:(r + 1) * p + 1]
        if side < 2:                                                   # floor or roof
            j = side * p
            y, z, ys, zs, q = Lg @ Y[c], Lg @ Z[:, j], dLg @ Y[c], dLg @ Z[:, j], q[:, j]
            length = np.hypot(ys, zs)
            n = np.c_[zs, -ys] / length[:, None] * (1 if side == 0 else -1)
        else:
            i = (side - 2) * p
            y, z, length, q = np.full(len(g), Y[c][i]), Lg @ Z[i], np.abs(dLg @ Z[i]), q[i]
            if np.max(length) < 1e-9:                                  # the tunnel ends in a point here
                continue
            n = np.tile([-1.0 if side == 2 else 1.0, 0.0], (len(g), 1))
        slope = 0.0 * (Lg @ q) if loose else Lg @ q
        key = (part, side) if side > 1 or part != 0 else (part, "roof")
        cols["segment"].append(np.full(len(g), names.setdefault(key, len(names))))
        for k, v in (("y", y), ("z", z), ("weight", wg * length), ("normal", n), ("part", np.full(len(g), part)), ("slope", slope),
                     ("along", (dg @ slope) / length[:, None]), ("free", np.full(len(g), loose))):
            cols[k].append(v)
    return Edge(**{k: np.concatenate(v) for k, v in cols.items()})


def _dvander(g):
    n = len(g)
    return np.arange(n) * np.c_[np.zeros(n), np.vander(g, n - 1, increasing=True)]
