"""People and other moving bodies between, beside and next to the antennas (7.7).

>>> anna = scene.add_person("anna", position=(4, 1.5), heading=90, speed=1.4)     # walks through the scene
>>> rt.trace(tx, rx, 28e9)                                                    # paths are blocked, bend around her, reflect off her
>>> rt.trace_series(tx, rx, 28e9, times)                                      # with moving arms and legs
>>> rt.trace(tx, [anna.hold("browse"), anna.wear("left wrist")], 5.8e9)       # to her phone and her watch

A body does not only cast a shadow. Waves reach the receiver around its
outline, as for a flat screen, and they also follow the round surface and lose
part of their energy there. Both depend on the frequency, the curvature and
the polarization. Bodies are the movers of :mod:`propagon.movers`: people,
cyclists, cars and drones made of smooth convex parts with their own motion.

>>> from propagon import bodies, movers
>>> walker = movers.pedestrian(speed=0, position=(2, 0, 0))
>>> bodies.factor(walker, (0, 0, 1.2), [(4, y, 1.2) for y in (0, 0.3, 0.6)], fc=28e9)     # field / field without the person

Method
------
* **Outline.** Seen from the source, every part has a shadow line: the points
  where a ray grazes it. What other parts hide is cut away, so that the lines
  together are the outline of the whole body.
* **Flat screen.** For a black screen Kirchhoff's integral over the opening is
  equal to an integral along the edge of the shadow (Maggi 1888, Rubinowicz
  1917). With the angle ``phi`` around the line of sight it is
  ``U / U0 = 1 - 1/(2 pi) int [1 - (1 + cos b) / 2 exp(-j k d)] dphi``, with the extra
  length ``d`` of the way over a point of the edge and its bend ``b``. There is no jump
  at the edge of the shadow and no case to tell apart, also not on the axis
  behind a round body, where rays all meet.
* **Round surface.** Every piece of the outline sends its wave on along the
  surface. The regular part of Fock's integral (:func:`~propagon.fullwave.creeping.fock_integral`),
  for the curvature of the body there and the impedance of its skin, turns the edge of a
  screen into the horizon of a smooth surface: creeping waves in the shadow,
  the grazing reflection in the light. The electric field along the outline and
  across it have their own factors.
* **Reflection.** Away from grazing incidence every part reflects like a curved
  mirror (:meth:`propagon.movers.RoundBox.highlight`) with the coefficients of its material.
  ``roughness_m``, the height of folds and hair, takes ``exp(-2 (k h cos i)^2)`` of its field.
* **Rays.** Where the way over the outline is shortest or longest, a ray bends
  around the body. The integral is divided smoothly between these points: each becomes one path
  with its own direction, delay and polarization, and their sum is the whole field.

``tools/check_people.py`` compares it with exact solutions for cylinders and
spheres, the method of moments for a whole body, and published simulations and measurements of people.

Antennas may be as close to the skin as a watch. Then :mod:`propagon.onbody` adds what the skin below them
does: a wave off the skin next to the antenna for places that it sees, and the waves over the skin for those on the other
side of the same body. Valid for curvature radii above about half a wavelength. Waves that
bounce between two parts, and a second bend behind the outline (an arm that shades the back), are left out.
"""
from __future__ import annotations

import copy
import functools
from dataclasses import dataclass, field

import numpy as np

from .fullwave.creeping import fock_field, fock_integral
from .geometry import SPEED_OF_LIGHT, phi_hat, theta_hat
from .movers import Mover, RoundBox, _dot, _permittivity, _reflect, _unit

__all__ = ["Body", "Outline", "outline", "factor"]

PRE = np.exp(-0.25j * np.pi) / (2 * np.sqrt(np.pi))
XI_LOW, XI_MID, XI_HIGH, XI_STEP = -7.0, -2.0, 14.0, 0.04
M_GRID = np.geomspace(0.4, 40.0, 33)


def _mirror_part(xi, q):
    """What geometric optics gives for the Pekeris function in the light, ``xi < 0``; zero in the shadow."""
    x = np.minimum(xi, -1e-9)
    fin = np.isfinite(q)
    q = np.where(fin, q, 0)
    R = np.where(fin, (x + 2j * q) / (x - 2j * q), -1.0)
    return np.where(xi < 0, -R * np.exp(1j * x ** 3 / 12) * np.sqrt(-x) / 2, 0)


@functools.lru_cache(maxsize=4096)
def _fock_column(eps, column: int):
    """Regular part of the Fock integral over ``xi`` for one value of ``m`` and both polarizations. Below ``XI_MID`` without
    the reflection of geometric optics."""
    root = np.inf if eps is None else np.sqrt(eps - 1 + 0j)
    x = np.arange(XI_LOW, XI_HIGH + XI_STEP / 2, XI_STEP)
    out = []
    for lam in (root, 0.0 if eps is None else root / eps):
        q = np.full(len(x), complex(lam) if np.isinf(lam) or lam == 0 else -1j * M_GRID[column] * lam)
        out.append(fock_integral(x, q) - np.where(x < XI_MID - 1e-9, _mirror_part(x, q), 0))
    return np.array(out)


def _similar(eps):
    """A permittivity within 1 % from a coarse grid: neighbouring frequencies share their tables."""
    return None if eps is None else complex(np.exp(0.02 * np.round(np.log(complex(eps)).real / 0.02) + 0.02j * np.round(np.log(complex(eps)).imag / 0.02)))


def surface_wave(xi, m, eps):
    """``(soft, hard)``: the regular part of the Fock integral minus the reflection of geometric optics, from a table."""
    eps = _similar(eps)
    root = np.inf if eps is None else np.sqrt(eps - 1 + 0j)
    v = np.clip(np.log(m / M_GRID[0]) / np.log(M_GRID[1] / M_GRID[0]), 0, len(M_GRID) - 1.001)
    if eps is None:                                                          # metal: no dependence on m
        v = np.zeros(np.shape(m))
    j = v.astype(int)
    v = v - j
    first = int(j.min()) if j.size else 0
    columns = range(first, first + 1 if eps is None or not j.size else int(j.max()) + 2)
    T = np.stack([_fock_column(eps, q) for q in columns], 2)
    j = j - first
    j1 = np.minimum(j + 1, T.shape[2] - 1)
    u = np.clip((xi - XI_LOW) / XI_STEP, 0, T.shape[1] - 1.001)
    i = u.astype(int)
    u = u - i
    # do not mix both sides of XI_MID, where the table changes its meaning
    mid = int(round((XI_MID - XI_LOW) / XI_STEP))
    out = []
    for t, lam in zip(T, (root, 0.0 if eps is None else root / eps)):
        low, high = t[i, j] * (1 - v) + t[i, j1] * v, t[i + 1, j] * (1 - v) + t[i + 1, j1] * v
        edge = i == mid - 1
        if edge.any():
            q = np.full(edge.sum(), np.inf) if np.isinf(lam) else -1j * m[edge] * lam
            high[edge] -= _mirror_part(np.full(edge.sum(), XI_MID), q)
        f = low * (1 - u) + high * u
        near = (xi < 0) & (i >= mid)
        if near.any():
            q = np.full(near.sum(), np.inf) if np.isinf(lam) else -1j * m[near] * lam
            f[near] -= _mirror_part(xi[near], q)
        f = np.where(xi >= XI_HIGH, PRE / np.maximum(xi, 1), f)
        low = np.minimum(xi, XI_LOW)                                         # far in the light the difference to 1 / xi falls with xi^-1.5
        f = np.where(xi <= XI_LOW, PRE / low * (1 + ((t[0, j] * (1 - v) + t[0, j1] * v) * XI_LOW / PRE - 1) * (XI_LOW / low) ** 1.5), f)
        out.append(f)
    return np.array(out)


NEAR_XI = np.r_[-1.5:1.45:0.1, 1.6:3.1:0.3, 3.5:9.1:0.6] + 0.05           # Fock parameters and heights (m l / rho) of the table; the last is far away
NEAR_H = np.array([0.02, 0.3, 0.6, 1.0, 1.4, 1.9, 2.6])


@functools.lru_cache(maxsize=1024)
def _near_column(eps, column: int):
    """What the outline misses for antennas close to a round surface with ``m = M_GRID[column]``, for both polarizations ``(2, A, B, X)``
    over the heights of both ends and the Fock parameter: Fock's field minus that of the elements of a straight edge."""
    m, k, n = M_GRID[column], 2 * np.pi, len(NEAR_H)
    rho, q = m ** 3 / np.pi, np.inf if eps is None else -1j * m * np.sqrt(eps - 1 + 0j)
    A, B, X = np.meshgrid(np.arange(n), np.arange(n), np.arange(len(NEAR_XI)), indexing="ij")
    use = (A >= B) & (B < n - 1) & (NEAR_XI[X] + NEAR_H[A] + NEAR_H[B] > 0.4)
    A, B, X = A[use], B[use], X[use]
    xi, far = NEAR_XI[X], A == n - 1
    a, b = np.where(far, np.inf, NEAR_H[A]), NEAR_H[B]
    near = 1 / (1 + b ** 4 / 4) + np.where(far, 0, 1 / (1 + np.where(far, 0, a) ** 4 / 4))
    exact = np.array([fock_field(xi, a, b, q), fock_field(xi, a, b, 0.0 if eps is None else q / eps, near * np.clip(xi, 0, 1), m)])
    # the same with the elements: source on the tangent of the edge, circle below it
    l1, l2 = np.where(far, 1e4, NEAR_H[A] * rho / m), b * rho / m
    turn, r = xi / m + np.arctan2(l2, rho), np.hypot(rho, l2)
    P = np.c_[r * np.sin(turn), r * np.cos(turn) - rho, 0 * r]
    way, model = rho * xi / m + l1 + l2, np.zeros(exact.shape, complex)
    lit = xi < 0
    for z in range(n):
        on = np.nonzero(A == z)[0]
        if not len(on):
            continue
        S, Q = np.array([-l1[on[0]], 0, 0]), P[on]
        reach = 2.2 * max(np.linalg.norm(Q, axis=1).max(), 1.0 if far[on[0]] else l1[on[0]], 1.0)
        y = np.sinh(np.linspace(0, np.arcsinh(reach / 0.05), 50)) * 0.05     # half of the edge, the other half gives the same
        e = np.arange(len(y) - 1)
        o = Outline(S, np.c_[0 * y, 0 * y, y], np.tile([0, 1.0, 0], (len(y), 1)), np.full(len(y), rho), np.zeros(len(y), int), e, e + 1)
        F = 2 * element_fields(o, Q, k, [eps], near=False)[0].sum(2)
        R0 = np.linalg.norm(Q - S, axis=1)
        T = lit[on] + F
        # reflection: the shortest way over the circle
        c, s, p = np.array([0, -rho]), S[:2], Q[:, :2]
        lo, hi = np.full(len(on), np.arctan2(s[0], s[1] + rho)), np.arctan2(p[:, 0], p[:, 1] + rho)
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            x, tang = c + rho * np.c_[np.sin(mid), np.cos(mid)], np.c_[np.cos(mid), -np.sin(mid)]
            slope = _dot(_unit(x - s), tang) + _dot(_unit(x - p), tang)
            lo, hi = np.where(slope < 0, mid, lo), np.where(slope < 0, hi, mid)
        R1, R2 = np.linalg.norm(x - s, axis=1), np.linalg.norm(x - p, axis=1)
        ci = _dot(_unit(s - x), (x - c) / rho)
        ok = lit[on] & (ci > 0)
        ci = np.maximum(ci, 1e-9)
        focus = 1 / (1 / R1 + 2 / (rho * ci))
        size = np.where(ok, R0 * np.sqrt(focus / ((focus + R2) * R1 * (R1 + R2))), 0) * np.exp(-1j * k * (R1 + R2 - R0))
        if eps is None:
            T = T + np.array([-1.0, 1.0])[:, None] * size
        else:
            root = np.sqrt(eps - 1 + ci ** 2)
            T = T + np.array([(ci - root) / (ci + root), (eps * ci - root) / (eps * ci + root)]) * size
        # in the light everything follows the phase of the straight wave, in the shadow that of the way over the surface
        x = xi[on] + a[on] + b[on]
        if far[on[0]]:
            straight = xi[on] ** 3 / 3 + xi[on] ** 2 * b[on]
        else:
            straight = 2 / 3 * (a[on] ** 3 + b[on] ** 3) - x * (a[on] ** 2 + b[on] ** 2) / 2 + x ** 3 / 12 - (a[on] ** 2 - b[on] ** 2) ** 2 / (4 * x)
        exact[:, on] *= np.where(lit[on], np.exp(-1j * straight), 1)
        model[:, on] = T * np.where(lit[on], 1, np.exp(1j * k * (way[on] - R0)))
    out = np.zeros((2, n, n, len(NEAR_XI)), complex)
    out[:, A, B, X] = exact - model
    out[:, B, A, X] = exact - model
    return out


def _near_surface(xi, a, b, m, eps):
    """The corrections ``(2, N)`` of :func:`_near_column` for nodes with Fock parameters ``xi``, heights ``a, b`` of both ends and ``m``."""
    eps = _similar(eps)
    n = len(NEAR_H)
    v = np.clip(np.log(m / M_GRID[0]) / np.log(M_GRID[1] / M_GRID[0]), 0, len(M_GRID) - 1.001)
    x = np.clip(np.interp(xi, NEAR_XI, np.arange(len(NEAR_XI))), 0, len(NEAR_XI) - 1.001)
    u, w = (np.clip(np.interp(h, NEAR_H, np.arange(n)), 0, n - 1.001) for h in (a, b))
    j, i, p, q = (z.astype(int) for z in (v, x, u, w))
    v, x, u, w = v - j, x - i, u - p, w - q
    first = int(j.min())
    T = np.stack([_near_column(eps, z) for z in range(first, int(j.max()) + 2)])
    out = 0
    for dj, wj in ((0, 1 - v), (1, v)):
        for di, wi in ((0, 1 - x), (1, x)):
            for dp, wp in ((0, 1 - u), (1, u)):
                for dq, wq in ((0, 1 - w), (1, w)):
                    out = out + T[j - first + dj, :, p + dp, q + dq, i + di].T * (wj * wi * wp * wq)
    fade = np.clip((xi - NEAR_XI[0]) / 0.4, 0, 1) * np.clip(NEAR_XI[-1] - xi, 0, 1)
    return out * fade


# --------------------------------------------------------------------------- #
# outline
# --------------------------------------------------------------------------- #
def _solid(shape):
    """Half axes of an ellipsoid with about the same shadow as a box with round sides."""
    p, q = (1 + 0.5 * (2 ** (0.5 - 1 / e) - 1) for e in shape.power)
    return np.asarray(shape.semi) * np.array([p, p, q])


class _Stack(RoundBox):
    """Many shapes at once: row ``i`` of all arguments belongs to the shape ``rows[i]``."""

    def __init__(self, shapes, rows):
        self.semi = np.array([s.semi for s in shapes], float)[rows]
        self.power = tuple(np.array([s.power for s in shapes], float)[rows].T)


def shadow_lines(shapes, S, n: int):
    """Points where rays from ``S (P, 3)`` graze ``P`` round shapes (:class:`~propagon.movers.RoundBox`, each in its own frame), evenly
    along the line and anticlockwise around the ray: ``(x (P, n, 3), normals (P, n, 3))``."""
    P = len(shapes)
    rows = np.repeat(np.arange(P), n)
    stack = _Stack(shapes, rows)
    up = S / np.linalg.norm(S, axis=1)[:, None]
    e1 = _unit(np.cross(up, np.where(np.abs(up[:, 2:]) < 0.9, [0, 0, 1.0], [1.0, 0, 0])))
    e2 = np.cross(up, e1)
    s2 = np.array([_solid(q) for q in shapes])[rows] ** 2
    a, up, src = np.tile(2 * np.pi * np.arange(n) / n, (P, 1)), up[rows], S[rows]
    t, box = None, np.nonzero(np.any(np.array([q.power for q in shapes]) != 2.0, 1)[rows])[0]
    boxes = _Stack(shapes, rows[box])
    for tol in (1e-4, 1e-11):
        e = (np.cos(a)[..., None] * e1[:, None] + np.sin(a)[..., None] * e2[:, None]).reshape(-1, 3)
        # an ellipsoid has a formula, and a box starts from it
        A, B, C, D, E = (_dot(x, y / s2) for x, y in ((e, src), (up, src), (e, e), (e, up), (up, up)))
        h, w = A * B - D, np.maximum(B * B - E, 1e-12)
        near = (np.sqrt(np.maximum(h * h - w * (A * A - C), 0)) - h) / w
        if t is not None:
            near[box] = t[box]
        t = near
        # the gradient of the gauge function along e + t up grows with t: one root of grad . S = 1
        if len(box):
            tt, ee, uu, ss = np.clip(t[box], -59, 59), e[box], up[box], src[box]
            lo, hi = np.full(len(box), -60.0), np.full(len(box), 60.0)
            for _ in range(60):
                _, dg, H = boxes.gauge(ee + tt[:, None] * uu, True)
                f = _dot(dg, ss) - 1
                lo, hi = np.where(f < 0, tt, lo), np.where(f >= 0, tt, hi)
                df = np.einsum("nij,nj,ni->n", H, uu, ss)
                new = tt - f / np.where(df > 1e-12, df, np.inf)
                new = np.where((df > 1e-12) & (new > lo) & (new < hi), new, 0.5 * (lo + hi))
                done = np.abs(new - tt).max() < tol
                tt = new
                if done:
                    break
            t[box] = tt
        v = e + t[:, None] * up
        x = (v / stack.gauge(v)[:, None]).reshape(P, n, 3)
        if tol > 1e-9:                                                       # again with even steps along the line
            t = t.reshape(P, n)
            for i in range(P):
                s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[x[i], x[i, :1]], axis=0), axis=1))]
                b = np.interp(np.arange(n) / n * s[-1], s, np.r_[a[i], 2 * np.pi])
                t[i], a[i] = np.interp(b, np.r_[a[i], 2 * np.pi], np.r_[t[i], t[i, 0]]), b
            t = t.ravel()
    nn = _unit(stack.gauge(x.reshape(-1, 3), slope=True)[1]).reshape(P, n, 3)
    back = np.sum(np.cross(_unit(x - S[:, None]), nn) * (np.roll(x, -1, 1) - x), (1, 2)) < 0
    x[back], nn[back] = x[back, ::-1], nn[back, ::-1]
    return x, nn


def felt_radius(shape, x, d, k, steps: int = 9):
    """Radius of the circle that a wave along ``d (N, 3)`` feels at the points ``x`` of the surface: from the height of the
    tangent over the surface at the distance ``rho / m`` on both sides, ``m = (k rho / 2)^(1/3)``."""
    _, dg, H = shape.gauge(x, True)
    size = np.linalg.norm(dg, axis=1)
    low, high = np.log(1e-3), np.log(1e2)
    z = np.clip(np.log(size / np.maximum(np.einsum("ni,nij,nj->n", d, H, d), 1e-9)), low, high)
    lo, hi, old = np.full(len(x), low), np.full(len(x), high), None
    for _ in range(steps):                                                   # one root over log(rho): flat sides need the slope
        rho = np.exp(z)
        s = rho / np.cbrt(k * rho / 2)
        h = sum((shape.gauge(x + q * s[:, None] * d) - 1) / size for q in (1, -1))
        f = np.clip(np.log(np.maximum(s ** 2 / np.maximum(h, 1e-12) - h / 4, 1e-3)), low, high) - z
        if np.abs(f).max(initial=0) < 1e-3:
            break
        lo, hi = np.where(f > 0, z, lo), np.where(f > 0, hi, z)
        slope = -1.0
        if old is not None:
            dz = z - old[0]
            slope = np.clip(np.where(np.abs(dz) > 1e-9, (f - old[1]) / np.where(np.abs(dz) > 1e-9, dz, 1), -1), -8, -0.2)
        old = z, f
        z = z - f / slope
        z = np.where((z >= lo) & (z <= hi), z, 0.5 * (lo + hi))
    return np.exp(z)


@dataclass
class Outline:
    """Edge of the shadow of a body for one source: nodes ``x (K, 3)`` with outward normals ``n``, curvature radii ``rho``
    along the ray and the ``part`` they lie on; elements between the nodes ``a`` and ``b (E,)``, anticlockwise around the
    ray; ``loops``: the elements in their order around the body."""

    source: np.ndarray
    x: np.ndarray
    n: np.ndarray
    rho: np.ndarray
    part: np.ndarray
    a: np.ndarray
    b: np.ndarray
    loops: list = field(default_factory=list)


def _project(d, axis):
    """Directions ``d`` in a round picture around ``axis``: angle, and tangent of half the angle from the axis."""
    e1 = _unit(np.cross(axis, [0, 0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0, 0]))
    x, y = d @ e1, d @ np.cross(axis, e1)
    return np.arctan2(y, x), np.hypot(x, y) / np.maximum(1 + d @ axis, 1e-9)


def _way_from(parts, p) -> float:
    """About how far the edge of the shadow is from the points ``p (n, 3)``, at least."""
    p = np.atleast_2d(p)
    d = min(float(((shape.gauge((p - c) @ R) - 1) * np.min(shape.semi)).min()) for shape, R, c in parts)
    d = max(d, 1e-3)
    return float(np.sqrt(d * d + 0.2 * d))                                   # the horizon over a radius of 10 cm


def _spacing(parts, source, observers, k: float) -> float:
    """Distance of the nodes of an outline: a small part of the Fresnel zone, at most 3 cm."""
    return min(0.03, float(np.sqrt(0.8 / (k * (1 / _way_from(parts, source) + 1 / _way_from(parts, observers))))))


def outline(parts, source, k: float, spacing: float = 0.03, least: int = 48, most: int = 480) -> Outline:
    """Outline of a body seen from ``source``: ``parts = [(shape, R (3, 3), centre (3,)), ...]``.

    ``k``: wavenumber; ``spacing``: distance of the nodes in metres, between ``least`` and ``most`` nodes per part; they must be
    closer than the Fresnel zone of an antenna near the body. Parts around the source itself are left out."""
    S = np.asarray(source, float)
    use = [i for i, (shape, R, c) in enumerate(parts) if shape.gauge(((S - c) @ R)[None])[0] > 1.0]
    if not use:
        z, e = np.zeros((0, 3)), np.zeros(0, int)
        return Outline(S, z, z, np.zeros(0), e, e, e)
    shapes, R, c = [parts[i][0] for i in use], np.array([parts[i][1] for i in use]), np.array([parts[i][2] for i in use])
    around = 2 * np.pi * max(np.sqrt(np.mean(np.sort(q.semi)[1:] ** 2)) for q in shapes)
    P, n = len(use), int(np.clip(np.ceil(around / spacing), least, most))
    s = np.einsum("pji,pj->pi", R, S - c)
    x, nn = shadow_lines(shapes, s, n)
    d = _unit(x - s[:, None])
    rho = felt_radius(_Stack(shapes, np.repeat(np.arange(P), n)), x.reshape(-1, 3), d.reshape(-1, 3), k)
    x, nn, d = (np.einsum("pij,pnj->pni", R, q) for q in (x, nn, d))
    x = x + c[:, None]
    # what other parts hide is cut away in the picture seen from the source
    axis = _unit(d.mean(1))
    wide = np.arccos(np.clip(np.einsum("pni,pi->pn", d, axis).min(1), -1, 1))
    apart = np.arccos(np.clip(axis @ axis.T, -1, 1))
    lo, hi = np.zeros((P, n)), np.ones((P, n))                               # visible piece of every element
    for j in range(P):
        i = np.nonzero((apart[j] <= wide + wide[j]) & (np.arange(P) != j))[0]
        if not len(i):
            continue
        ph, r = _project(d[j], axis[j])
        o = np.argsort(ph)
        p, q = _project(d[i].reshape(-1, 3), axis[j])
        f = np.minimum(q / np.interp(p, ph[o], r[o], period=2 * np.pi) - 1, 1e3).reshape(len(i), n)         # below 0: hidden by part j
        g = np.roll(f, -1, 1)
        t = np.where(f != g, f / np.where(f != g, f - g, 1), 0)
        both = (f < 0) & (g < 0)
        lo[i] = np.where(both, 1, np.where(f < 0, np.maximum(lo[i], t), lo[i]))
        hi[i] = np.where(both, 0, np.where(g < 0, np.minimum(hi[i], t), hi[i]))
    keep = hi > lo + 1e-9
    a = np.arange(P * n).reshape(P, n)
    b = np.roll(a, -1, 1)
    x, nn, part = x.reshape(-1, 3), nn.reshape(-1, 3), np.repeat(use, n)
    ia, ib, count, more = a.copy(), b.copy(), P * n, []
    for bound, end, full in ((lo, ia, 0.0), (hi, ib, 1.0)):                  # new nodes where another part begins to hide the line
        cut = keep & (np.abs(bound - full) > 1e-9)
        t, p, q = bound[cut][:, None], a[cut], b[cut]
        more.append((x[p] * (1 - t) + x[q] * t, _unit(nn[p] * (1 - t) + nn[q] * t), rho[p] * (1 - t[:, 0]) + rho[q] * t[:, 0], part[p]))
        end[cut] = count + np.arange(len(t))
        count += len(t)
    x, nn, rho, part = (np.concatenate([q] + [w[z] for w in more]) for z, q in enumerate((x, nn, rho, part)))
    ea, eb = ia[keep], ib[keep]
    return Outline(S, x, nn, rho, part, ea, eb, _loops(_unit(x - S), ea, eb))


def _loops(d, a, b) -> list:
    """The elements in their order around the body. A piece that ends where another part begins to hide it goes on with
    the piece of that part that starts nearest in the picture (directions ``d``)."""
    start = {int(q): e for e, q in enumerate(a)}
    after = np.array([start.get(int(q), -1) for q in b], int)
    ends = np.nonzero(after < 0)[0]
    begins = np.setdiff1d(np.arange(len(a)), after[after >= 0])
    if len(ends):
        D = np.linalg.norm(d[b[ends]][:, None] - d[a[begins]][None], axis=2)
        for _ in range(len(ends)):
            i, j = np.unravel_index(np.argmin(D), D.shape)
            after[ends[i]] = begins[j]
            D[i], D[:, j] = np.inf, np.inf
    out, left = [], np.ones(len(a), bool)
    for e in range(len(a)):
        loop = []
        while left[e]:
            left[e] = False
            loop.append(e)
            e = after[e]
        if loop:
            out.append(np.array(loop))
    return out


def element_fields(o: Outline, P, k: float, eps, taper=(0.5, 0.9), near: bool = True, back: bool = True):
    """Contribution of every element of an outline to the field at ``P (M, 3)``, relative to the free field there:
    ``(soft, hard) (2, M, E)`` for an electric field along the outline and across it; the angles ``(M, E)`` that the elements
    span around the line of sight; and a dict with the vectors of the ray at the nodes and the lengths of their ways.
    ``eps``: permittivity of every part (``None``: metal). ``taper``: sines of the angle out of the plane of the ray and
    the normal between which far elements fade; they cancel each other. ``near``: with the corrections for ends close to the surface.
    ``back``: with waves that turn by more than a right angle."""
    P = np.atleast_2d(np.asarray(P, float))
    r = o.x - o.source
    rl = np.linalg.norm(r, axis=1)
    rh = r / rl[:, None]
    n = _unit(o.n - _dot(o.n, rh)[:, None] * rh)
    b = np.cross(rh, n)
    dl = o.x[o.b] - o.x[o.a]
    dlb = 0.5 * (_dot(dl, b[o.a]) + _dot(dl, b[o.b]))
    v0 = P - o.source
    R0 = np.linalg.norm(v0, axis=1)[:, None]
    u = v0 / R0
    w = P[:, None] - o.x
    s = np.linalg.norm(w, axis=2)
    wx, wy, wz = (np.einsum("mni,ni->mn", w, q) for q in (rh, n, b))
    # angle around the line of sight
    d = r[None] - np.einsum("ni,mi->mn", r, u)[..., None] * u[:, None]
    da, db = d[:, o.a], d[:, o.b]
    dphi = np.arctan2(np.einsum("mei,mi->me", np.cross(da, db), u), _dot(da, db))
    # way over the circle that fits the surface, in the plane of the ray and the normal; no larger than the one through the observer
    sxy = np.hypot(wx, wy)
    rho = np.minimum(o.rho, sxy ** 2 / np.maximum(-2 * wy, 1e-12))
    m = np.cbrt(k * rho / 2)
    dist = np.maximum(np.hypot(wx, wy + rho), rho)
    az = np.arctan2(wy + rho, wx)
    az = np.where((wx < 0) & (wy < 0), np.mod(az, 2 * np.pi) - 2 * np.pi, az)
    th = np.pi / 2 - az - np.arccos(np.minimum(rho / dist, 1))
    l2 = np.sqrt(np.maximum(dist ** 2 - rho ** 2, 0))
    cb = sxy / s
    delta = cb * (rho * th + l2 - sxy)
    xi = m * th * np.cbrt(cb)
    alpha = np.arctan2(-wy, wx)
    wide = np.abs(alpha) > 0.3
    safe = np.where(np.abs(th) > 1e-9, th, 1e-9)
    ratio = np.where(np.abs(alpha) < 1e-7, 1.0, 2 / safe * np.tan(np.clip(alpha, -3, 3) / 2))
    t = np.clip((taper[1] - np.abs(wz) / s) / (taper[1] - taper[0]), 0, 1)
    fade = t * t * (3 - 2 * t)
    if not back:
        t = np.clip(wx / s / 0.3, 0, 1)
        fade = fade * t * t * (3 - 2 * t)
    W = fade * np.minimum(np.sqrt(sxy / np.maximum(l2, rho / m)), 3)
    front = R0 / (4 * np.pi * rl * s) * W
    screen = 0.5 * (1 + wx / s) / (2 * np.pi) * W * ratio                    # per angle around the line of sight
    line = front * 2 / np.where(wide, th, 1) * (sxy - wx) / np.maximum(s - wx, 1e-30)      # the same per length, far from the edge
    both = wide[:, o.a] & wide[:, o.b]
    e = np.where(both, 0.5 * (line[:, o.a] + line[:, o.b]) * dlb, 0.5 * (screen[:, o.a] + screen[:, o.b]) * dphi)
    L = rl + s + delta
    pa, pb = -k * (L[:, o.a] - R0), -k * (L[:, o.b] - R0)
    osc = np.sinc((pb - pa) / (2 * np.pi)) * np.exp(0.5j * (pa + pb))
    kinds = sorted(set(eps), key=str)
    if len(kinds) == 1:
        c = surface_wave(xi, m, kinds[0])
    else:
        c = np.zeros((2,) + xi.shape, complex)
        for q in kinds:
            on = np.array([v == q for v in eps])[o.part]
            c[:, :, on] = surface_wave(xi[:, on], m[:, on], q)
    c = -front * 2 * m / PRE * c
    if near:                                                                 # an antenna close to the surface
        a, h = m * rl / rho, m * l2 / rho
        close = (np.minimum(a, h) < NEAR_H[-1]) & (xi > NEAR_XI[0]) & (xi < NEAR_XI[-1]) & (fade > 0)
        if close.any():
            add = np.zeros((2, close.sum()), complex)
            own = np.broadcast_to(o.part, xi.shape)[close]
            for q in kinds:
                on = np.array([v == q for v in eps])[own]
                if on.any():
                    add[:, on] = _near_surface(xi[close][on], a[close][on], h[close][on], m[close][on], q)
            straight = np.exp(1j * k * cb * (rl + rho * th + l2 - np.hypot(rl + wx, wy)))
            c[:, close] += add * (np.where(xi < 0, straight, 1) * np.sqrt(1j * k * R0 / (2 * np.pi * rl * s)) * fade)[close]
    F = (e + 0.5 * (c[..., o.a] + c[..., o.b]) * dlb) * osc
    ct, st = cb * np.cos(th), cb * np.sin(th)
    leave = ct[..., None] * rh - st[..., None] * n + (wz / s)[..., None] * b
    return F, dphi, dict(rh=rh, n=n, b=b, leave=leave, length=L, u=u)


def turned(rh, out, v):
    """Vectors ``v`` across the ray ``rh`` after the shortest rotation of ``rh`` into ``out``."""
    return v - (_dot(v, out) / np.maximum(1 + _dot(rh, out), 1e-9))[..., None] * (rh + out)


def _extremes(x, least: float) -> list:
    """Places of the maxima and minima of a closed sequence that differ from their neighbours by at least ``least``."""
    d = np.diff(np.r_[x, x[0]])
    i = np.nonzero(np.r_[d[-1], d[:-1]] * d < 0)[0].tolist()
    v = [float(x[q]) for q in i]
    while len(i) > 2:
        g = [abs(v[q] - v[(q + 1) % len(v)]) for q in range(len(v))]
        q = min(range(len(g)), key=g.__getitem__)
        if g[q] >= least:
            break
        for z in sorted((q, (q + 1) % len(v)), reverse=True):
            del i[z], v[z]
    if len(i) < 2 or (len(i) == 2 and abs(v[0] - v[1]) < least):
        return [int(np.argmin(x))]
    return i


@dataclass
class Rays:
    """Waves from one source past a body to ``M`` observers.

    ``lit (M,)``: share of the straight wave that arrives, 1 or 0. One row per ray: ``observer``; ``matrix (R, 3, 3)`` from
    the electric field of the straight wave at the source to the field at the observer, relative to the free field there and
    without the phase of the extra length; ``length``; directions ``out`` at the source and ``into`` at the observer; ``point``
    on the body. ``plan``: which elements of the outline belong to each ray."""

    lit: np.ndarray
    observer: np.ndarray
    matrix: np.ndarray
    length: np.ndarray
    out: np.ndarray
    into: np.ndarray
    point: np.ndarray
    plan: list | None = None

    def total(self, S, P, k) -> np.ndarray:
        """The whole field ``(M, 3, 3)`` as one matrix, with all phases relative to the free field."""
        R0 = np.linalg.norm(np.atleast_2d(P) - S, axis=1)
        T = self.lit[:, None, None] * np.eye(3) + 0j
        np.add.at(T, self.observer, self.matrix * np.exp(-1j * k * (self.length - R0[self.observer]))[:, None, None])
        return T


def _no_rays(lit) -> Rays:
    z = np.zeros((0, 3))
    return Rays(lit, np.zeros(0, int), np.zeros((0, 3, 3), complex), np.zeros(0), z, z, z)


def _windows(x, least: float):
    """Smooth shares ``(places, E)`` of a closed sequence of lengths ``x``: one for each place where it is shortest or
    longest by at least ``least``, and these places. The shares of every element sum to one."""
    at = _extremes(x, least)
    W = np.zeros((len(at), len(x)))
    if len(at) == 1:
        W[0] = 1
        return W, at
    for q, start in enumerate(at):
        end = at[(q + 1) % len(at)]
        run = np.arange(start, end if end > start else end + len(x)) % len(x)
        t = np.clip((x[run] - x[start]) / (x[end] - x[start]), 0, 1)
        t = t * t * (3 - 2 * t)
        W[q, run] += 1 - t
        W[(q + 1) % len(at), run] += t
    return W, at


def _blocked(parts, S, P) -> np.ndarray:
    """Which parts touch the straight ways from ``S`` to ``P (M, 3)``: ``(M, parts)``."""
    c, d = np.array([c for *_, c in parts]) - S, P - S
    size = np.array([np.linalg.norm(s.semi) for s, _, _ in parts])
    t = np.clip(d @ c.T / np.maximum(np.sum(d * d, 1), 1e-30)[:, None], 0, 1)
    out = np.sum((t[..., None] * d[:, None] - c) ** 2, -1) < size ** 2      # the way comes close enough
    m, p = np.nonzero(out)
    if len(m):
        R, stack = np.array([R for _, R, _ in parts])[p], _Stack([s for s, _, _ in parts], p)
        a, d = -np.einsum("nji,nj->ni", R, c[p]), np.einsum("nji,nj->ni", R, d[m])
        s = np.array([_solid(s) for s, _, _ in parts])[p]
        lo, hi, low = np.zeros(len(m)), np.ones(len(m)), np.full(len(m), np.inf)
        t = np.clip(-_dot(d / s, a / s) / np.maximum(np.sum((d / s) ** 2, 1), 1e-30), 0, 1)
        for q in range(12):                                                  # lowest value of the gauge function, which is convex, on the way
            g, dg, H = stack.gauge(a + t[:, None] * d, True)
            low = np.minimum(low, g)
            slope = _dot(dg, d)
            lo, hi = np.where(slope < 0, t, lo), np.where(slope > 0, t, hi)
            new = t - slope / np.maximum(np.einsum("ni,nij,nj->n", d, H, d), 1e-12)
            new = np.where((new >= lo) & (new <= hi) & (q % 3 < 2), new, 0.5 * (lo + hi))
            if np.all((low < 1) | (np.abs(new - t) < 1e-7)):
                break
            t = new
        out[m, p] = low <= 1
    return out


def _in_front(parts, S, P) -> np.ndarray:
    """Which of the straight ways from ``S`` to ``P (M, 3)`` do not touch any part."""
    return ~_blocked(parts, S, P).any(1)


def bent_rays(o: Outline, P, k: float, eps, most: int = 6, plan: list | None = None, weak: float = 3e-3, parts=None, back: bool = True) -> Rays:
    """The waves around an outline as single rays, up to ``most`` per observer: one for each place where the way over
    the outline is shortest or longest by more than half a wavelength. Rays weaker than ``weak`` join the strongest one.
    ``most = 0``: only their sum, along the straight direction. ``plan``: the division into rays found at another frequency.
    ``parts`` of the body: needed for observers between the source and the body. ``back``: see :func:`element_fields`."""
    P = np.atleast_2d(np.asarray(P, float))
    M = len(P)
    if not len(o.a):
        return _no_rays(np.ones(M))
    F, dphi, g = element_fields(o, P, k, eps, back=back)
    raw = 1 - dphi.sum(1) / (2 * np.pi)
    raw = np.where(raw > 1.5, raw - 1, raw)                                  # an antenna on the body that looks away from it: the outline lies behind it
    lit = np.where(raw > 0.5, np.round(raw), 0.0)
    if parts is not None:                                                    # the body begins behind the observer
        near = np.nonzero((lit == 0) & (np.linalg.norm(P - o.source, axis=1) < np.linalg.norm(o.x - o.source, axis=1).max()))[0]
        if len(near):
            near = near[_in_front(parts, o.source, P[near])]
            lit[near] += 1
            raw[near] += 1
    rh, n, b = (_unit(0.5 * (g[q][o.a] + g[q][o.b])) for q in ("rh", "n", "b"))
    leave = _unit(0.5 * (g["leave"][:, o.a] + g["leave"][:, o.b]))
    u = g["u"]
    # what leaves for a field across the straight line: (out along b) (in along b) + (out along n) (in along n)
    Q = np.einsum("me,mei,mej->meij", F[0], turned(rh, leave, b), turned(rh, u[:, None], b)) + np.einsum(
        "me,mei,mej->meij", F[1], turned(rh, leave, n), turned(rh, u[:, None], n))
    R0, mid = np.linalg.norm(P - o.source, axis=1), 0.5 * (o.x[o.a] + o.x[o.b])
    if most < 1:
        size = np.abs(F).sum(0)
        A = Q.sum(1) + (raw - lit)[:, None, None] * np.eye(3)
        return Rays(lit, np.arange(M), A, R0, u, u, size @ mid / np.maximum(size.sum(1), 1e-300)[:, None])
    if plan is None:
        L, long = 0.5 * (g["length"][:, o.a] + g["length"][:, o.b]), np.linalg.norm(o.x[o.b] - o.x[o.a], axis=1)
        plan = []
        for i in range(M):
            W, way, out, into, pt = [], [], [], [], []
            for loop in o.loops:
                x = L[i, loop]
                share, at = _windows(x, np.pi / k)
                near = share * long[loop] / (1 + (k * (x - x[at][:, None])) ** 2)
                near = near / near.sum(1, keepdims=True)
                full = np.zeros((len(at), len(o.a)))
                full[:, loop] = share
                W.append(full)
                way.append(near @ x)
                out.append(near @ rh[loop])
                into.append(near @ leave[i, loop])
                pt.append(near @ mid[loop])
            W, way, out, into, pt = np.concatenate(W), np.concatenate(way), _unit(np.concatenate(out)), _unit(np.concatenate(into)), np.concatenate(pt)
            level = np.linalg.norm(np.tensordot(W, Q[i], 1), axis=(1, 2))
            order = np.argsort(-level)
            keep = order[:most][level[order[:most]] > weak]
            if len(keep):
                rest = np.setdiff1d(order, keep)
                W[keep[0]] += W[rest].sum(0)
            plan.append((W[keep], way[keep], out[keep], into[keep], pt[keep]))
    count = np.array([len(q[1]) for q in plan])
    if not count.sum():
        return _no_rays(raw)
    i = np.repeat(np.arange(M), count)
    way, out, into, pt = (np.concatenate([q[z] for q in plan]) for z in (1, 2, 3, 4))
    A = np.concatenate([np.tensordot(q[0], Q[z], 1) for z, q in enumerate(plan)])
    first = np.r_[0, np.cumsum(count)[:-1]][count > 0]
    A[first] += (raw - lit)[count > 0][:, None, None] * np.eye(3)            # small gaps where two parts meet in the picture
    A = A * np.exp(1j * k * (way - R0[i]))[:, None, None]
    return Rays(np.where(count > 0, lit, raw), i, A, way, out, into, pt, plan)


# --------------------------------------------------------------------------- #
# reflection
# --------------------------------------------------------------------------- #
def open_share(parts, a, b, k: float, skip=None) -> np.ndarray:
    """How much of a wave gets from ``a (n, 3)`` to ``b`` past other parts: 1 in the open, 1/2 where the way
    grazes one of them, 0 well behind it. It changes over the width of the Fresnel zone. ``skip (n,)``: a part that does not count."""
    a, b = np.broadcast_arrays(np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float)))
    lam, L = 2 * np.pi / k, np.linalg.norm(b - a, axis=1)
    s, R, c = np.array([_solid(q) for q, _, _ in parts]), np.array([q for _, q, _ in parts]), np.array([q for *_, q in parts])
    A = np.einsum("npi,pij->npj", a[:, None] - c, R) / s
    D = np.einsum("ni,pij->npj", b - a, R) / s
    t = np.clip(-_dot(A, D) / np.maximum(_dot(D, D), 1e-30), 0, 1)
    X = A + t[..., None] * D
    g = np.linalg.norm(X, axis=2)
    size = np.maximum(g, 1e-9) / np.maximum(np.linalg.norm(X / s, axis=2), 1e-9)
    zone = np.sqrt(np.maximum(lam * L[:, None] * t * (1 - t), 0)) + 0.02 * lam
    v = np.clip(1.4 * (g - 1) * size / zone, -60, 60)
    out = np.where(v > 4, 1, np.where(v < -4, 0, 0.5 * (1 + v / np.sqrt(1 + v * v))))
    if skip is not None:
        out[np.arange(len(a)), skip] = 1
    return out.prod(1)


def mirror_rays(parts, S, P, k: float, eps, roughness_m: float = 0.0, weak: float = 1e-3, k0: float | None = None, share=None) -> Rays:
    """The reflection of every part from ``S`` to the observers ``P (M, 3)`` (geometric optics with the curvature of the surface),
    where it is stronger than ``weak`` for a perfect mirror at the wavenumber ``k0`` (default ``k``). ``share (parts, M)``: how much of each counts."""
    S, P = np.asarray(S, float), np.atleast_2d(np.asarray(P, float))
    M, n = len(P), len(parts)
    shapes, R, c = [q for q, _, _ in parts], np.array([q for _, q, _ in parts]), np.array([q for *_, q in parts])
    part, on = np.repeat(np.arange(n), M), np.tile(np.arange(M), n)
    s, p = np.einsum("pji,pj->pi", R, S - c)[part], np.einsum("pji,pmj->pmi", R, P[None] - c[:, None]).reshape(-1, 3)
    stack = _Stack(shapes, part)
    go = (stack.gauge(s) > 1) & (stack.gauge(p) > 1)
    if not go.any():
        return _no_rays(np.zeros(M))
    part, on, s, p = part[go], on[go], s[go], p[go]
    x, nn, d1, d2, R1, R2, H = _Stack(shapes, part).highlight(s, p)
    cos, R0 = 0.5 * _dot(d1 + d2, nn), np.linalg.norm(P - S, axis=1)[on]
    size = np.maximum(cos, 0) / np.sqrt(np.maximum(np.linalg.det(H), 1e-300)) * R0 / (R1 * R2) * np.array([q._gain() for q in shapes])[part]
    if share is not None:
        size = size * share[part, on]
    go = size > weak
    part, on, x, nn, d1, d2, cos, size, way = (q[go] for q in (part, on, x, nn, d1, d2, cos, size, R1 + R2))
    at = np.einsum("nij,nj->ni", R[part], x) + c[part]

    def strength(q):
        return size * np.exp(-2 * (q * roughness_m * cos) ** 2) * open_share(parts, S, at, q, part) * open_share(parts, at, P[on], q, part)
    if len(on):
        go = strength(k0 or k) > weak
        size = strength(k)[go]
        part, on, nn, d1, d2, at, way = (q[go] for q in (part, on, nn, d1, d2, at, way))
    if not len(on):
        return _no_rays(np.zeros(M))
    # the field of the straight wave, turned into the direction of the mirror
    u = np.einsum("nji,nj->ni", R[part], _unit(P[on] - S))
    A = np.zeros((len(on), 3, 3), complex)
    for i in np.unique(part):
        z = part == i
        for q, e in enumerate(np.eye(3)):
            A[z, :, q] = _reflect(eps[i], nn[z], d1[z], turned(u[z], -d1[z], e - _dot(np.broadcast_to(e, u[z].shape), u[z])[:, None] * u[z]))
    B = R[part]
    A = B @ (A * size[:, None, None]) @ B.transpose(0, 2, 1)
    order = np.lexsort((part, on))
    out, into = (np.einsum("nij,nj->ni", B, q) for q in (-d1, d2))
    return Rays(np.zeros(M), on[order], A[order], way[order], out[order], into[order], at[order])


def factor(body, source, observer, fc: float, polarization="V", time: float = 0.0, reflections: bool = True, roughness_m: float = 0.0,
           spacing: float | None = None) -> np.ndarray:
    """Field at the points ``observer (M, 3)`` relative to the field there without the ``body`` (a :class:`Body` or a
    :class:`~propagon.movers.Mover`), complex ``(M,)``, for a small antenna at ``source`` in free space, both away from the body
    (the ray tracer also takes antennas on it).

    ``polarization``: ``"V"``, ``"H"`` or the direction ``(3,)`` of a small dipole; the part of the field along that of the
    free wave is given. ``time``: when the body moves. ``spacing``: distance of the nodes on the outline in metres."""
    body = body if isinstance(body, Body) else Body(body)
    S, P = np.asarray(source, float), np.atleast_2d(np.asarray(observer, float))
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    parts, eps = body.parts(time), body.permittivity(fc)
    u = _unit(P - S)
    if isinstance(polarization, str):
        th, ph = np.arccos(np.clip(u[:, 2], -1, 1)), np.arctan2(u[:, 1], u[:, 0])
        E = theta_hat(th, ph) if polarization.upper() == "V" else phi_hat(ph)
    else:
        E = np.asarray(polarization, float) - (u @ np.asarray(polarization, float))[:, None] * u
        E = _unit(E)
    T = bent_rays(outline(parts, S, k, spacing or _spacing(parts, S, P, k)), P, k, eps, 0, parts=parts).total(S, P, k)
    if reflections:
        T = T + mirror_rays(parts, S, P, k, eps, roughness_m).total(S, P, k)
    return np.einsum("mi,mij,mj->m", E, T, E)


# --------------------------------------------------------------------------- #
# bodies of a scene
# --------------------------------------------------------------------------- #
class Body:
    """A :class:`~propagon.movers.Mover` as part of a scene: it blocks, bends and reflects the paths of the ray tracer.

    ``time``: its own clock in seconds, moved by :meth:`Scene.step <propagon.scene.Scene.step>`. ``roughness_m``: height of folds, hair and
    pockets, which weakens reflections. Only its solid round parts count: thin rods, spokes and blades let waves pass."""

    def __init__(self, mover: Mover, name: str = "", roughness_m: float = 0.0, time: float = 0.0):
        self.mover, self.name, self.roughness_m, self.time = copy.copy(mover), str(name or mover.name), float(roughness_m), float(time)
        self._use, self._known = [i for i, p in enumerate(mover.parts) if p.hides and hasattr(p.shape, "gauge")], {}
        if not self._use:
            raise ValueError("the body has no solid round part")

    def __repr__(self):
        return f"Body({self.name!r}, {len(self._use)} parts, at {np.round(self.centre(), 2).tolist()})"

    def parts(self, time: float | None = None) -> list:
        """``[(shape, R (3, 3), centre (3,)), ...]`` of the solid parts in the scene."""
        t = float(self.time if time is None else time)
        m = self.mover
        key = (t, id(m.parts), m.position.tobytes(), m.velocity.tobytes(), m.heading)
        known = self._known.get(key)
        if known is None:
            poses = m.poses(np.array([t]))
            known = [(m.parts[i].shape, poses[i][0][0], poses[i][1][0]) for i in self._use]
            self._known = {**dict(list(self._known.items())[-3:]), key: known}                          # the last few moments
        return list(known)

    def permittivity(self, fc: float) -> list:
        """Relative permittivity of every solid part (``None``: metal)."""
        return [_permittivity(self.mover.parts[i].shape.material, fc) for i in self._use]

    def centre(self, time: float | None = None) -> np.ndarray:
        """Middle of the solid parts."""
        return np.mean([c for _, _, c in self.parts(time)], axis=0)

    def extent(self) -> tuple:
        """An upright cylinder around the body: ``(axis (2,), radius, lowest, highest)``."""
        parts = self.parts()
        half = np.array([np.sqrt(((R * _solid(s)) ** 2).sum(1)) for s, R, _ in parts])
        c = np.array([q for *_, q in parts])
        lo, hi = (c - half).min(0), (c + half).max(0)
        axis = 0.5 * (lo + hi)[:2]
        return axis, float(max(np.linalg.norm(c[:, :2] - axis, axis=1) + np.linalg.norm(half[:, :2], axis=1) * np.sqrt(0.5))), float(lo[2]), float(hi[2])

    # -------------------------------------------------- antennas on it
    def wear(self, place: str = "belly", height: float = 0.01, axis: str = "up", toward=None, along: float | None = None):
        """An antenna fixed to the body: a :class:`~propagon.onbody.Worn` that the ray tracer takes in the place of a position.

        ``place``: ``"chest"``, ``"back"``, ``"belly"``, ``"lower back"``, ``"forehead"``, ``"top of the head"``, or with ``left`` or
        ``right`` in front ``ear``, ``shoulder``, ``upper arm``, ``wrist``, ``hip``, ``pocket``, ``thigh``, ``knee``, ``ankle``, ``foot``;
        ``height`` over the skin in metres; ``axis``, along which a dipole lies: ``"up"``, ``"across"`` or ``"out"`` of the skin.
        See :func:`propagon.onbody.wear`."""
        from .onbody import wear
        return wear(self, place, height, axis, toward, along)

    def hold(self, pose: str = "browse", side: str = "right", length: float = 0.15):
        """Let a person hold a phone in front of the chest (``"browse"``) or at the ear (``"call"``), and get its antenna.
        See :func:`propagon.onbody.hold`."""
        from .onbody import hold
        return hold(self, pose, side, length)

    # -------------------------------------------------- motion
    @property
    def moving(self) -> bool:
        a, b = (np.concatenate([np.r_[R.ravel(), c] for _, R, c in self.parts(self.time + q)]) for q in (0.0, 1e-3))
        return bool(np.abs(a - b).max() > 1e-9)

    def step(self, dt: float):
        """Let ``dt`` seconds pass."""
        self.time += float(dt)

    def _nearest(self, points):
        """Index of the nearest part of every point, and the distance from its surface."""
        p = np.atleast_2d(np.asarray(points, float))
        D = np.array([np.abs(s.gauge((p - c) @ R) - 1) * float(np.min(s.semi)) for s, R, c in self.parts()])
        i = np.argmin(D, 0)
        return i, D[i, np.arange(len(p))]

    def holds(self, points) -> np.ndarray:
        """Which points ``(N, 3)`` belong to the body: within 4 cm of a surface."""
        return self._nearest(points)[1] < 0.04

    def point_velocity(self, points) -> np.ndarray:
        """Velocity ``(N, 3)`` of the body at the points."""
        p, dt = np.atleast_2d(np.asarray(points, float)), 1e-5
        i, _ = self._nearest(p)
        now, then = self.parts(), self.parts(self.time + dt)
        out = np.zeros(p.shape)
        for j in np.unique(i):
            on = i == j
            (_, R, c), (_, R2, c2) = now[j], then[j]
            out[on] = ((p[on] - c) @ R @ R2.T + c2 - p[on]) / dt
        return out


# --------------------------------------------------------------------------- #
# in the ray tracer
# --------------------------------------------------------------------------- #
REACH = (3.5, 5.0)         # radii of the Fresnel zone between which the effect of a body fades out
GROUNDED = (3.5, 4.5)      # height of a path above the ground, in the same unit, up to which the mirror image of the body counts
WEAK = 10 ** (-25 / 20)    # weaker paths, relative to the strongest of their receiver, only get a soft shadow


def _basis(d):
    """The unit vectors ``theta`` and ``phi`` of the directions ``d (n, 3)`` as columns ``(n, 3, 2)``."""
    th, ph = np.arccos(np.clip(d[:, 2], -1, 1)), np.arctan2(d[:, 1], d[:, 0])
    return np.stack([theta_hat(th, ph), phi_hat(ph)], 2)


def _turn(a, b):
    """The shortest rotation of the directions ``a (n, 3)`` into ``b`` as matrices ``(n, 3, 3)``."""
    c = _dot(a, b)
    s = a + b
    return np.eye(3) - (s / np.maximum(1 + c, 1e-9)[:, None])[:, :, None] * s[:, None] + 2 * b[:, :, None] * a[:, None]


def _mirror(n):
    """Reflection in planes with the normals ``n (m, 3)``."""
    return np.eye(3) - 2 * n[:, :, None] * n[:, None]


def _keep(rt, name, make, *key):
    """The answer of ``make()``; the frequencies of one band share it."""
    memo = getattr(rt, "_memo", None)
    if memo is None:
        return make()
    key = (name,) + tuple(np.round(q, 9).tobytes() if isinstance(q, np.ndarray) else q for q in key)
    if key not in memo.known:
        memo.known[key] = make()
    return memo.known[key]


class _Placed:
    """A body where it is now, with its mirror image in the ground."""

    def __init__(self, body: Body, fc: float, ground):
        self.name, self.rough = body.name, body.roughness_m
        self.parts, self.eps = body.parts(), body.permittivity(fc)
        self.semi = np.array([_solid(s) for s, _, _ in self.parts])
        self.c = np.array([c for *_, c in self.parts])
        self.ground = ground
        self.both = self.parts
        if ground is not None:
            up, flip = np.array([1.0, 1.0, -1.0]), np.diag([1.0, 1.0, -1.0])
            low = [(s, flip @ R @ flip, c * up + [0, 0, 2 * ground]) for s, R, c in self.parts]
            self.both = self.parts + low

    def touches(self, X, k) -> np.ndarray:
        """Which points ``(M, 3)`` are so close to the skin of the body, or of its mirror image, that it is part of an antenna there."""
        from .onbody import close_to
        out = close_to(self.parts, X, k).any(1)
        if self.ground is not None:
            out |= close_to(self.parts, X * [1, 1, -1] + [0, 0, 2 * self.ground], k).any(1)
        return out


def _clearance(parts, a, b, before, after, lam: float, ground=None):
    """Distance of the straight segments ``a - b (n, 3)`` from the parts of a body in radii of the first Fresnel zone, negative inside
    it, and the height of the segments above the ground there in the same unit. ``before``, ``after``: the ways to the
    source and to the observer beyond the ends."""
    n = len(a)
    close, high = np.full(n, np.inf), np.full(n, np.inf)
    L = np.linalg.norm(b - a, axis=1)
    for shape, R, c in parts:
        s = _solid(shape)
        A, D = ((a - c) @ R) / s, ((b - a) @ R) / s
        t = np.clip(-_dot(A, D) / np.maximum(_dot(D, D), 1e-30), 0, 1)
        X = A + t[:, None] * D
        g = np.linalg.norm(X, axis=1)
        size = np.maximum(g, 1e-9) / np.maximum(np.linalg.norm(X / s, axis=1), 1e-9)
        d1, d2 = before + t * L, after + (1 - t) * L
        zone = np.sqrt(np.maximum(lam * d1 * d2 / np.maximum(d1 + d2, 1e-12), (0.02 * lam) ** 2))
        v = (g - 1) * size / zone
        new = v < close
        close = np.where(new, v, close)
        if ground is not None:
            high = np.where(new, np.abs(a[:, 2] + t * (b[:, 2] - a[:, 2]) - ground) / zone, high)
    return close, high


def _fade(x, span):
    """1 below ``span``, 0 above it."""
    t = np.clip((span[1] - x) / (span[1] - span[0]), 0.06, 0.94) / 0.88 - 0.06 / 0.88
    return t * t * (3 - 2 * t)


@dataclass
class _Passage:
    """One straight piece of a path that passes a body: path ``row`` of record ``rec``, piece ``j``, ``body``; the unfolded ends
    ``S`` and ``O``; ``near``: clearance; ``fade``: how much the body counts; ``low``: how much its mirror image counts."""
    rec: np.ndarray
    row: np.ndarray
    j: np.ndarray
    body: np.ndarray
    S: np.ndarray
    O: np.ndarray                                                               # noqa: E741
    near: np.ndarray
    fade: np.ndarray
    low: np.ndarray


def _unfold(r, tx, rx, ground):
    """Straight pieces of the paths of one record: corner points ``V``, lengths and directions of the pieces, and the ways through
    mirrors before and after each piece."""
    n, m = len(r["rx"]), r["points"].shape[1]
    order = np.asarray(r["order"], int)
    inter = r.get("inter")
    if inter is None:
        inter = np.full((n, m), {2: 2, 4: 3}.get(int(r["kind"][0]), 1))
    V = np.concatenate([np.repeat(tx[None, None], n, 0), r["points"], np.full((n, 1, 3), np.nan)], 1)
    V[np.arange(n), order + 1] = rx[r["rx"]]
    d = V[:, 1:] - V[:, :-1]
    length = np.nan_to_num(np.linalg.norm(d, axis=2))
    u = np.nan_to_num(d / np.maximum(length, 1e-12)[..., None])
    before, after = np.zeros((n, m + 1)), np.zeros((n, m + 1))
    for j in range(1, m + 1):
        before[:, j] = np.where(inter[:, j - 1] == 1, before[:, j - 1] + length[:, j - 1], 0)
    for j in range(m - 1, -1, -1):
        after[:, j] = np.where((order > j) & (inter[:, j] == 1), after[:, j + 1] + length[:, j + 1], 0)
    return dict(n=n, m=m, order=order, inter=np.asarray(inter), V=V, length=length, u=u, before=before, after=after)


def around_bodies(rt, tx, rx, fc: float, recs) -> list:
    """The path records of :class:`~propagon.raytrace.RayTracer` with the bodies of its scene.

    A path that passes close to a body gives way to the waves around the outline of the body. The path itself stays while the
    straight way is free. Reflections before and after the body are unfolded, so that all walls stay where they are. Next to several
    bodies the path is divided at the nearest one and weakened by the field behind the others. Then every body adds its reflections."""
    recs = [r for r in recs if r is not None and len(r["rx"])]
    k, band = 2 * np.pi * fc / SPEED_OF_LIGHT, getattr(rt, "_band", None)
    k0 = k if band is None else np.pi * (band[0] + band[1]) / SPEED_OF_LIGHT
    ground = rt.scene.ground_z if rt.use_ground else None
    bodies = [_Placed(b, fc, ground) for b in rt.scene.bodies.values()]
    folds = [_unfold(r, tx, rx, ground) for r in recs]
    level = [np.sqrt(np.sum(np.abs(r["a"]) ** 2, (1, 2))) for r in recs]
    if recs:
        top = np.zeros(len(rx))
        for r, q in zip(recs, level):
            np.maximum.at(top, r["rx"], q)
        name = np.concatenate([np.c_[r["rx"], r["delay"] * 1e9] for r in recs])
        strong = _keep(rt, "strong paths", lambda: np.concatenate([q >= WEAK * top[r["rx"]] for r, q in zip(recs, level)]), name)
        strong = np.split(strong, np.cumsum([len(q) for q in level])[:-1])
        passages, soft = _passages(bodies, recs, folds, strong, 2 * np.pi / k0, ground is not None)
        recs = _pass(rt, bodies, recs, folds, passages, soft, tx, rx, k, k0)
    if rt.use_reflection:
        recs = recs + _off_bodies(rt, bodies, tx, rx, fc, k, k0)
    return recs


def _passages(bodies, recs, folds, strong, lam, grounded):
    """Which pieces of which paths pass near which bodies, and the soft shadow of all weak paths."""
    from .raytrace import GROUND
    found, soft = [], []
    for i, (r, f) in enumerate(zip(recs, folds)):
        shade = np.ones(f["n"])
        for b, body in enumerate(bodies):
            near, high = np.full((f["n"], f["m"] + 1), np.inf), np.full((f["n"], f["m"] + 1), np.inf)
            for j in range(f["m"] + 1):
                on = np.nonzero((f["order"] >= j) & (f["length"][:, j] > 1e-9))[0]
                if len(on):
                    near[on, j], high[on, j] = _clearance(body.parts, f["V"][on, j], f["V"][on, j + 1], f["before"][on, j], f["after"][on, j], lam, body.ground)
            low = _fade(high, GROUNDED) if grounded else np.zeros(near.shape)
            # a bounce on the ground next to the body: one of its two pieces with the mirror image tells all
            for q in range(f["m"]):
                on = (r["faces"][:, q] == GROUND) & (f["order"] > q) & (np.maximum(low[:, q], low[:, q + 1]) > 0)
                far = np.where(near[:, q] <= near[:, q + 1], q + 1, q)
                near[on, far[on]] = np.inf
            row, j = np.nonzero(np.isfinite(near) & strong[i][:, None])
            u = f["u"][row, j]
            S, O = f["V"][row, j] - f["before"][row, j][:, None] * u, f["V"][row, j + 1] + f["after"][row, j][:, None] * u     # noqa: E741
            gap = near[row, j]
            on = (gap < REACH[1]) | body.touches(S, 2 * np.pi / lam) | body.touches(O, 2 * np.pi / lam)
            if on.any():
                row, j, gap = row[on], j[on], gap[on]
                found.append(_Passage(np.full(len(row), i), row, j, np.full(len(row), b), S[on], O[on], gap, _fade(gap, REACH), low[row, j]))
            v = 1.4 * np.clip(near.min(1), -60, 60)
            shade = shade * np.where(strong[i] | (v > 7), 1, 0.5 * (1 + v / np.sqrt(1 + v * v)))
        soft.append(shade)
    if found:
        found = _Passage(*(np.concatenate([getattr(p, q) for p in found]) for q in _Passage.__dataclass_fields__))
    return found, soft


def _solve(rt, bodies, p: _Passage, split, k, k0):
    """The waves of all passages: for each one its share of straight light and the table of its rays."""
    n = len(p.row)
    lit = np.zeros(n)
    # outlines are seen from the end that more passages share
    key_s, key_o = (np.unique(np.round(np.c_[p.body, q], 6), axis=0, return_inverse=True)[1].reshape(-1) for q in (p.S, p.O))
    home = np.unique(np.c_[p.rec, p.j], axis=0, return_inverse=True)[1].reshape(-1)
    swap = np.zeros(n, bool)
    for h in range(int(home.max()) + 1):
        on = home == h
        swap[on] = len(np.unique(key_o[on])) < len(np.unique(key_s[on]))
    here, there = np.where(swap[:, None], p.O, p.S), np.where(swap[:, None], p.S, p.O)
    # an antenna inside a part, as when an arm swings over a pocket, does not see that part
    holds = np.zeros((n, max(len(b.parts) for b in bodies)), bool)
    for b in np.unique(p.body):
        on = np.nonzero(p.body == b)[0]
        for j, (shape, R, c) in enumerate(bodies[b].parts):
            holds[on, j] = (shape.gauge((p.S[on] - c) @ R) < 1) | (shape.gauge((p.O[on] - c) @ R) < 1)
    _, group = np.unique(np.round(np.c_[p.body, here, holds], 6), axis=0, return_inverse=True)
    group = group.reshape(-1)
    rows = []
    for g in range(int(group.max()) + 1):
        mine = np.nonzero(group == g)[0]
        body, S, out = bodies[p.body[mine[0]]], here[mine[0]], tuple(np.nonzero(holds[mine[0]])[0])
        if len(out) == len(body.parts):
            lit[mine] = 1
            continue
        for image in (False, True):
            share = p.low[mine] if image else 1 - p.low[mine]
            for most in (rt.body_rays, 0):
                on = (share > 0) & (split[mine] == (most > 0))
                if not on.any():
                    continue
                q, w = mine[on], share[on]
                parts, eps = (body.both, body.eps * 2) if image else (body.parts, body.eps)
                if out:
                    parts, eps = ([v for j, v in enumerate(q_) if j % len(body.parts) not in out] for q_ in (parts, eps))
                straight, table = _past(rt, parts, eps, S, there[q], p.fade[q], k, k0, most, (body.name, S, image, out))
                lit[q] += w * straight
                i, A, way, leave, into, pt, kind = table
                A, u = A * w[i][:, None, None], _unit(there[q][i] - S)
                turn = swap[q][i]
                A = np.where(turn[:, None, None], _turn(u, leave) @ A.transpose(0, 2, 1) @ _turn(u, into), A)
                rows.append((q[i], A, way, np.where(turn[:, None], -into, leave), np.where(turn[:, None], -leave, into), pt, kind))
    return lit, [np.concatenate(x) for x in zip(*rows)] if rows else None


def _past(rt, parts, eps, S, P, fade, k, k0, most, name):
    """The waves from ``S`` past the parts of one body to the points ``P (M, 3)``: the share of the straight wave ``(M,)`` and a table of rays
    ``(observer, matrix, length, out, into, point, kind)``, of the kind 9 around the body or 1 for the mirror next to an antenna."""
    from .onbody import close_to, find_ways, in_view, ways_around
    M, D = len(P), np.linalg.norm(P - S, axis=1)
    lit, table, rest = np.zeros(M), [], np.ones(M)
    at_s, at_p = close_to(parts, S[None], k0)[0], close_to(parts, P, k0)
    near = np.nonzero(at_s.any() | at_p.any(1))[0]                           # an end close to the skin
    hit, skin = np.zeros(at_p.shape, bool), np.maximum(at_s, at_p)
    if len(near):
        hit[near] = _blocked(parts, S, P[near])
    deep = np.where(hit, skin, 0).max(1)
    on = np.nonzero(deep > 0)[0]
    if len(on):                                                              # in the shadow of that skin: the ways over it
        ways = _keep(rt, "ways", lambda: find_ways(parts, S, P[on], k0), *name, P[on])
        r, found = ways_around(ways, S, P[on], k, eps, 1e-3, parts, at_s, at_p[on])
        if not most:                                                         # one matrix with the phase of the straight way
            r.matrix, r.length = r.matrix * np.exp(-1j * k * (r.length - D[on][r.observer]))[:, None, None], D[on][r.observer]
        rest[on] = 1 - deep[on] * found
        table.append((on[r.observer], r.matrix * (1 - rest[on])[r.observer][:, None, None], r.length, r.out, r.into, r.point, np.full(len(r.observer), 9)))
    # past all other parts, seen from the skin next to the antennas
    off = (skin > 0.5) & ~hit
    off[skin.max(1) == 0] = False
    sets, which = np.unique(off, axis=0, return_inverse=True)
    which = which.reshape(-1)
    for z, gone in enumerate(sets):
        on = np.nonzero((which == z) & (rest > 0))[0]
        if not len(on):
            continue
        some = [q for q, v in zip(parts, gone) if not v]
        kinds = [q for q, v in zip(eps, gone) if not v]
        much = fade[on]
        if gone.any():
            much = _fade(_clearance(some, np.repeat(S[None], len(on), 0), P[on], 0, 0, 2 * np.pi / k0)[0], REACH) if some else np.zeros(len(on))
        r, go = _no_rays(np.ones(len(on))), np.nonzero(much > 0)[0]
        if len(go):
            step = _spacing(some, S, P[on[go]], k0)
            o = _keep(rt, "outline", lambda: outline(some, S, k0, step), *name, tuple(gone), step)
            plan = None if k == k0 or not most else _keep(rt, "rays", lambda: bent_rays(o, P[on[go]], k0, kinds, most, parts=some, back=not gone.any()).plan,
                                                          *name, tuple(gone), P[on[go]])
            r = bent_rays(o, P[on[go]], k, kinds, most, plan, parts=some, back=not gone.any())
            free = np.ones(len(on))
            free[go] = 1 - much[go] * (1 - r.lit)
            r.lit, r.observer = free, go[r.observer]
        i, part = r.observer, rest[on]
        A, leave, into = r.matrix * (much * part)[i][:, None, None], r.out, r.into
        lit[on] += r.lit * part
        end = np.nonzero(np.where(hit[on], 0, skin[on]).max(1) > 0)[0]
        if len(end):
            e = on[end]
            mirrored, first, last = in_view(parts, S, P[e], k, eps, np.where(hit[e], 0, at_s), np.where(hit[e], 0, at_p[e]))
            where = np.full(len(on), -1)
            where[end] = np.arange(len(end))
            b = np.nonzero(where[i] >= 0)[0]
            if len(b):                                                       # the same for the waves around the other parts
                y, turn = where[i[b]], _turn(_unit(P[on[i[b]]] - S), into[b])
                A[b] = turn @ last[y] @ turn.transpose(0, 2, 1) @ A[b] @ first[y]
            j, T, extra, out, to, pt = mirrored
            T = T * (r.lit * part)[end][j][:, None, None]
            if not most:
                T, extra = T * np.exp(-1j * k * extra)[:, None, None], 0 * extra
            table.append((e[j], T, D[e[j]] + extra, out, to, pt, np.full(len(j), 1)))
        table.append((on[i], A, r.length, leave, into, r.point, np.full(len(i), 9)))
    if not table:
        z = np.zeros((0, 3))
        return lit, (np.zeros(0, int), np.zeros((0, 3, 3), complex), np.zeros(0), z, z, z, np.zeros(0, int))
    return lit, tuple(np.concatenate(x) for x in zip(*table))


def _pass(rt, bodies, recs, folds, p, soft, tx, rx, k, k0) -> list:
    """The records with the soft shadows of weak paths, and strong paths divided into the waves around the bodies."""
    recs = [dict(r, a=r["a"] * q[:, None, None]) for r, q in zip(recs, soft)]
    if not isinstance(p, _Passage):
        return recs
    order = np.lexsort((p.near, p.row, p.rec))
    split = np.zeros(len(order), bool)
    split[order[np.r_[True, np.any(np.diff(np.c_[p.rec, p.row][order], axis=0) != 0, 1)]]] = True
    lit, table = _solve(rt, bodies, p, split, k, k0)
    out = []
    for i, (r, f) in enumerate(zip(recs, folds)):
        mine = np.nonzero(p.rec == i)[0]
        if not len(mine):
            out.append(r)
            continue
        n, m, rows = f["n"], f["m"], np.arange(f["n"])
        # mirrors before and after every piece
        turn, before, after = np.zeros((n, m, 3)), np.ones((n, m + 1), bool), np.ones((n, m + 1), bool)
        Hb, Ha = np.tile(np.eye(3), (n, m + 1, 1, 1)), np.tile(np.eye(3), (n, m + 1, 1, 1))
        for q in range(m):
            turn[:, q] = _unit(f["u"][:, q] - f["u"][:, q + 1])
            before[:, q + 1] = before[:, q] & (f["inter"][:, q] == 1)
            Hb[:, q + 1] = _mirror(turn[:, q]) @ Hb[:, q]
        for q in range(m - 1, -1, -1):
            real = f["order"] > q
            after[:, q] = after[:, q + 1] & (~real | (f["inter"][:, q] == 1))
            Ha[:, q] = np.where(real[:, None, None], Ha[:, q + 1] @ _mirror(turn[:, q]), Ha[:, q + 1])
        a = r["a"].astype(complex)
        level = np.abs(a).max((1, 2))
        old_t, old_r = _basis(r["dod"]), _basis(r["doa"])

        def through(e, j, A, dod=None, doa=None, u=None, out=None, into=None):
            """Amplitudes of the paths ``e`` with the matrices ``A`` in their piece ``j``, for new directions at the ends if given."""
            x = a[e]
            last = after[e, j] & ((j > 0) | (f["order"][e] == 0))
            first = before[e, j] & ~last
            new = x * (0.5 * (np.trace(A, axis1=1, axis2=2) - np.einsum("ni,nij,nj->n", f["u"][e, j], A, f["u"][e, j])))[:, None, None]
            for on, side in ((np.nonzero(last)[0], 1), (np.nonzero(first)[0], 0)):
                if not len(on):
                    continue
                z, H = e[on], (Ha if side else Hb)[e[on], j[on]]
                bt, br = old_t[z], old_r[z]
                if dod is None:
                    if side:
                        new[on] = br.transpose(0, 2, 1) @ H @ A[on] @ H.transpose(0, 2, 1) @ br @ x[on]
                    else:
                        new[on] = x[on] @ bt.transpose(0, 2, 1) @ H.transpose(0, 2, 1) @ A[on] @ H @ bt
                    continue
                nt, nr = _basis(dod[on]), _basis(doa[on])
                if side:
                    new[on] = (nr.transpose(0, 2, 1) @ H @ A[on] @ H.transpose(0, 2, 1) @ br @ x[on]
                               @ bt.transpose(0, 2, 1) @ _turn(dod[on], r["dod"][z]) @ nt)
                else:
                    M = _turn(into[on], u[on]) @ A[on] @ _turn(out[on], u[on])
                    new[on] = (nr.transpose(0, 2, 1) @ _turn(r["doa"][z], doa[on]) @ br @ x[on] @ bt.transpose(0, 2, 1)
                               @ H.transpose(0, 2, 1) @ M @ H @ nt)
            return new
        # the field behind all bodies but the nearest
        T = np.zeros((len(p.row), 3, 3), complex)
        whole = ~split[table[0]]
        np.add.at(T, table[0][whole], table[1][whole])
        for q in mine[~split[mine]]:
            e, j = p.row[q:q + 1], p.j[q:q + 1]
            a[e] = through(e, j, (lit[q] * np.eye(3) + T[q])[None])
        # the waves around the nearest one
        ray = np.nonzero((p.rec[table[0]] == i) & split[table[0]])[0]
        w, A, way, leave, into, pt, kind = (x[ray] for x in table)
        for j in np.unique(p.j[w]):
            g = np.nonzero(p.j[w] == j)[0]
            z, e = w[g], p.row[w[g]]
            jj, S, O, u = np.full(len(e), j), p.S[z], p.O[z], f["u"][e, j]          # noqa: E741
            at = pt[g].copy()
            if bodies[0].ground is not None:                                 # points on the mirror image in the ground belong to the real body
                at[:, 2] = bodies[0].ground + np.abs(at[:, 2] - bodies[0].ground)
            dod = np.where(before[e, j][:, None], np.einsum("nji,nj->ni", Hb[e, j], leave[g]), r["dod"][e])
            doa = np.where(after[e, j][:, None], -np.einsum("nij,nj->ni", Ha[e, j], into[g]), r["doa"][e])
            new = through(e, jj, A[g], dod, doa, u, leave[g], into[g])
            pts = np.insert(r["points"][e], j, at, axis=1).astype(float)
            # reflection points move with the ray
            for steps, end, ok in ((range(j - 1, -1, -1), S.copy(), before[e, j]), (range(j, m), O.copy(), after[e, j])):
                x = pt[g]
                for q in steps:
                    v, nn = f["V"][e, q + 1], turn[e, q]
                    down = _dot(x - end, nn)
                    t = np.where(np.abs(down) > 1e-9, _dot(np.nan_to_num(v) - end, nn) / np.where(np.abs(down) > 1e-9, down, 1), -1)
                    go = ok & (t > 0) & (t < 1) & (f["order"][e] > q)
                    x = np.where(go[:, None], end + t[:, None] * (x - end), np.nan_to_num(v))
                    end = end - 2 * _dot(end - np.nan_to_num(v), nn)[:, None] * nn
                    slot = q if q < j else q + 1
                    pts[go, slot] = x[go]
            # not through walls that the straight path misses
            prev = np.repeat(tx[None], len(e), 0) if j == 0 else pts[:, j - 1]
            follow = np.concatenate([pts[:, j + 1:], np.zeros((len(e), 1, 3))], 1)[:, 0] if m > j else np.zeros((len(e), 3))
            follow = np.where((f["order"][e] == j)[:, None], rx[r["rx"][e]], follow)
            solid = np.asarray(r.get("ntrans", np.zeros(n, int)))[e] == 0
            clear = ~(solid & (rt._blocked(prev, at) | rt._blocked(at, follow))) & (np.abs(new).max((1, 2)) > 1e-3 * level[e])
            q = {key: np.asarray(x)[e] for key, x in r.items() if key not in ("points", "faces", "inter", "cross", "tiles")}
            q.update(a=new, delay=r["delay"][e] + (way[g] - np.linalg.norm(O - S, axis=1)) / SPEED_OF_LIGHT, dod=dod, doa=doa,
                     kind=kind[g], order=f["order"][e] + 1, points=pts, faces=np.insert(np.asarray(r["faces"])[e], j, -1, axis=1),
                     inter=np.insert(f["inter"][e], j, np.where(kind[g] == 1, 1, 2), axis=1), ntrans=np.asarray(r.get("ntrans", np.zeros(n, int)))[e])
            out.append({key: x[clear] for key, x in q.items()})
        # the straight path where it is free
        direct = np.ones(n)
        s = mine[split[mine]]
        direct[p.row[s]] = lit[s]
        keep = direct > 0.03
        out.append({key: np.asarray(x)[keep] for key, x in dict(r, a=a * direct[:, None, None]).items()})
    return out


def _off_bodies(rt, bodies, tx, rx, fc, k, k0) -> list:
    """Reflections of every part of every body, also with one bounce on the ground before or after it."""
    from .onbody import close_to
    from .raytrace import GROUND
    out, up = [], np.array([1.0, 1.0, -1.0])
    for b, body in enumerate(bodies):
        zg = body.ground
        above = np.arange(len(rx)) if zg is None else np.nonzero(rx[:, 2] >= zg - 1e-6)[0]
        if not len(above):
            continue
        for low_tx, low_rx in ((0, 0),) if zg is None else ((0, 0), (1, 0), (0, 1)):
            S = tx * up + [0, 0, 2 * zg] if low_tx else tx
            P = rx[above] * up + [0, 0, 2 * zg] if low_rx else rx[above]
            # the best that a mirror of this size could do
            R1 = np.linalg.norm(body.c - S, axis=1)
            R2 = np.linalg.norm(body.c[None] - P[:, None], axis=2)
            best = np.max(0.5 * body.semi.max(1) ** 2 / body.semi.min(1) * np.linalg.norm(P - S, axis=1)[:, None] / np.maximum(R1 * R2, 1e-6), 1)
            go = np.nonzero(best > 2e-3)[0]
            if not len(go):
                continue
            skin = 1 - np.maximum(close_to(body.parts, S[None], k0)[0], close_to(body.parts, P[go], k0)).T                # over the skin: in _past
            r = mirror_rays(body.parts, S, P[go], k, body.eps, body.rough, 2e-3, k0, skin)
            if not len(r.observer):
                continue
            i, x = above[go][r.observer], r.point
            a_, b_ = np.repeat(tx[None], len(i), 0), rx[i]
            straight = _unit(P[go][r.observer] - S)
            legs = [(a_, x), (x, b_)]
            dod, doa = r.out, -r.into
            if low_tx or low_rx:
                p, q = (np.repeat(S[None], len(i), 0), x) if low_tx else (x, P[go][r.observer])
                t = (zg - p[:, 2]) / (q[:, 2] - p[:, 2])
                g = p + t[:, None] * (q - p)
                if low_tx:
                    dod = r.out * up
                    E = rt._reflect_at(_basis(dod).astype(complex), dod, r.out, np.full(len(i), GROUND), fc)
                    legs = [(a_, g), (g, x), (x, b_)]
                    pts, faces = np.stack([g, x], 1), np.array([GROUND, -1])
                else:
                    doa = -r.into * up
                    E = _basis(dod)
                    legs = [(a_, x), (x, g), (g, b_)]
                    pts, faces = np.stack([x, g], 1), np.array([-1, GROUND])
                E = r.matrix @ _turn(r.out, straight) @ E
                if low_rx:
                    E = rt._reflect_at(E.astype(complex), r.into, -doa, np.full(len(i), GROUND), fc)
            else:
                E = r.matrix @ _turn(r.out, straight) @ _basis(dod)
                pts, faces = x[:, None], np.array([-1])
            clear, share = np.ones(len(i), bool), np.ones(len(i))
            for p, q in legs:
                clear &= ~rt._blocked(p, q)
                for c, other in enumerate(bodies):
                    if c != b:
                        share = share * open_share(other.parts, p, q, k)
            R0 = np.linalg.norm(P[go][r.observer] - S, axis=1)
            A = _basis(doa).transpose(0, 2, 1) @ E * (SPEED_OF_LIGHT / fc / (4 * np.pi * R0) * share)[:, None, None]
            m = pts.shape[1]
            q = dict(rx=i, a=A.astype(complex), delay=r.length / SPEED_OF_LIGHT, dod=dod, doa=doa, kind=np.full(len(i), 1), order=np.full(len(i), m),
                     points=pts, faces=np.tile(faces, (len(i), 1)), inter=np.ones((len(i), m), int), ntrans=np.zeros(len(i), int))
            clear &= share > 1e-3
            if clear.any():
                out.append({key: v[clear] for key, v in q.items()})
    return out
