"""Antennas that people wear and hold, and the waves that creep over the body between them (7.7).

>>> anna = scene.add_person("anna", position=(4, 1.5), heading=90, speed=1.4)
>>> watch, belt = anna.wear("left wrist"), anna.wear("belly")
>>> rt.trace(watch, belt, 2.45e9)                                             # from the wrist around the body to the belt
>>> rt.trace_series(watch, belt, 2.45e9, times)                                # while she walks

Two antennas on opposite sides of a body talk over the skin. The wave follows
the shortest ways around, like a rubber band that is pulled tight between both antennas: to the
left, to the right, over a shoulder. :func:`ways_around` finds them. Where both antennas see each other, the skin
next to them is a mirror that can double the field or cancel it: :func:`in_view`.

Method
------
* **Ways.** In every plane through both antennas the tight band around the sections of the parts follows from their
  support functions. Where its length over the angle of the plane is shortest or longest there is a ray.
* **Strength.** Fock's field for the heights of both ends (:func:`~propagon.fullwave.creeping.fock_field`), with the curvature ``kappa``
  along the way: ``xi = int (k / 2)^(1/3) kappa^(2/3) ds``. A wave does not notice how fast the curvature changes within
  ``(2 / (k kappa^2))^(1/3)``, 10 cm on a chest at 2.45 GHz, thus it is averaged over that length. Rays spread
  sideways like geodesics, ``J'' = -K J``, where ``K`` is the product of both curvatures of the surface, the one across the way as the
  wave feels it over its own width, hollow places included. Where many ways meet, as behind a
  sphere, the infinite value of a single ray gives way to its share of the whole ring of rays.
* **Directions.** Far from the skin a wave leaves and arrives along the straight ends of the band. Close to the skin
  it runs along the surface, as the change of Fock's field with the height tells: an antenna that stands up on the skin sends
  far more into it than one that lies flat.
* **In view.** The straight wave stays, and a second one comes off the skin next to an antenna. High over the horizon of the skin
  that is the reflection in a curved mirror. Towards the horizon Fock's field for the heights of both ends tells how much is left of the sum,
  and there it meets the waves in the shadow without a step. Next to several parts, as at an ear over head and neck, the
  waves off all of them add up along the normal of the skin.
* **Narrow limbs.** A wave passes an arm on all sides at once. Where the wave beside a way is wider than the body below it, the
  integral over the outline (:mod:`propagon.bodies`) takes over from single ways.

Valid for bodies wider than about a third of a wavelength. Behind arms and legs, where both methods are at their limit, expect errors
of 3 to 7 dB (``tools/check_people.py person``). A wave that passes between the trunk and an arm that touches it is left out: there the
field behind the arm comes out too strong. Within a wavelength, an antenna that lies along the way to the other one also has a near field
that rays do not carry.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bodies import Rays, _blocked, _no_rays, _Stack, _turn, felt_radius, turned
from .fullwave.creeping import fock_field
from .movers import Part, _between, _dot, _people, _unit

__all__ = ["Ways", "Worn", "close_to", "find_ways", "hold", "in_view", "over_skin", "ways_around", "wear"]

PLANES, TURNS = 24, 49                                                       # half planes around the straight line, directions of the band in each
REACH = (1.9, 2.6)                                                           # height of an antenna (m l / rho) between which these methods fade out
MIRROR = (1.0, 1.8)                                                          # m times the sine of the angle over the skin from which it is a mirror,
TALL = (2.4, 3.2)                                                            # and the height m l / rho of the lower end
NARROW = (0.7, 1.1)                                                          # how narrow a body may be under a way before the outline takes over


class _Sections:
    """The sections of all parts with planes through ``S`` that contain the directions ``u (M, 3)`` and ``e (M, J, 3)``."""

    def __init__(self, parts, S, u, e):
        self.box = [i for i, (s, _, _) in enumerate(parts) if np.any(np.abs(np.array(s.power) - 2) > 1e-9)]
        self.dual = {i: tuple(v / (v - 1) for v in parts[i][0].power) for i in self.box}
        B = np.array([R * s.semi for s, R, _ in parts])
        c = np.array([c for *_, c in parts]) - S
        uu = np.broadcast_to(u[:, None], e.shape)
        N = np.cross(uu, e)
        self.u, self.e, self.N = (np.einsum("pki,mjk->mjpi", B, v) for v in (uu, e, N))
        self.c = np.stack([np.einsum("pk,mjk->mjp", c, v) for v in (uu, e)], -1)
        self.off = np.einsum("pk,mjk->mjp", c, N)
        self.nn = np.sum(self.N ** 2, -1)
        reach = np.sqrt(self.nn)
        for i in self.box:
            reach[..., i] = self._reach(i, self.N[:, :, i])[0]
        self.reach, self.hit = reach, np.abs(self.off) < 0.995 * reach

    def _reach(self, i, m):
        """How far box ``i`` with round sides reaches along ``m (..., 3)``, given in units of its half axes, and the gradient."""
        p, q = self.dual[i]
        a = np.abs(m) + 1e-30
        x, y, z = a[..., 0] ** (p - 1), a[..., 1] ** (p - 1), a[..., 2] ** (q - 1)
        r = (x * a[..., 0] + y * a[..., 1]) ** (1 / p)
        w = r ** (q - 1)
        h = (w * r + z * a[..., 2]) ** (1 / q)
        f = h ** (1 - q)
        g = w * f * r ** (1 - p)
        return h, np.stack([g * x, g * y, f * z], -1) * np.where(m < 0, -1.0, 1.0)

    def support(self, nu):
        """How far every section ``(M, J, P)`` reaches along the directions ``nu (K, 2)`` in the plane."""
        u, e, N, nn = self.u, self.e, self.N, self.nn
        un, en = np.sum(u * N, -1), np.sum(e * N, -1)
        G = np.stack([np.sum(u * u, -1) - un * un / nn, np.sum(u * e, -1) - un * en / nn, np.sum(e * e, -1) - en * en / nn], -1)
        wide = np.sqrt(np.maximum(G @ np.stack([nu[:, 0] ** 2, 2 * nu[:, 0] * nu[:, 1], nu[:, 1] ** 2]), 1e-18))
        h = -(self.off / nn)[..., None] * (np.stack([un, en], -1) @ nu.T) + np.sqrt(np.maximum(1 - self.off ** 2 / nn, 0))[..., None] * wide
        for i in self.box:
            # a section reaches as far as the lowest value of reach(m + z N) + z off over z: convex, with bends where a part of m + z N is zero
            on = self.hit[:, :, i]
            n, off = N[:, :, i][on][:, None], self.off[:, :, i][on][:, None]
            m = nu[:, 0, None] * u[:, :, i][on][:, None] + nu[:, 1, None] * e[:, :, i][on][:, None]
            best = np.full(m.shape[:2], np.inf)

            def slope(z):
                r, g = self._reach(i, m + z[..., None] * n)
                np.minimum(best, r + z * off, out=best)
                return np.sum(g * n, -1) + off
            far = 2 * self._reach(i, m)[0] / np.maximum(self.reach[:, :, i][on][:, None] - np.abs(off), 1e-9)
            lo, hi, a, b = -far, far, off - self.reach[:, :, i][on][:, None], off + self.reach[:, :, i][on][:, None]
            a, b = np.broadcast_to(a, lo.shape), np.broadcast_to(b, lo.shape)
            for q in range(9):
                if q < 3:
                    z = np.clip(-m[..., q] / np.where(np.abs(n[..., q]) > 1e-12, n[..., q], 1e-12), lo, hi)
                else:
                    z = np.where(q % 2, lo + a / np.where(a < b, a - b, 1) * (hi - lo), 0.5 * (lo + hi))
                f = slope(z)
                lo, a, hi, b = np.where(f < 0, z, lo), np.where(f < 0, f, a), np.where(f < 0, hi, z), np.where(f < 0, b, f)
            h[:, :, i][on] = best
        return np.where(self.hit[..., None], h + self.c @ nu.T, -np.inf)


def _band(h, D, om):
    """The tight band around a body with the support function ``h (..., K)`` over the directions ``om`` of the band (falling, evenly spaced), from
    the origin to the point at the distance ``D`` along the first axis: ``(ok, direction where it meets the body, direction
    where it leaves it, length, which directions touch the body, directions of the surface below both ends)``."""
    K, w = len(om), om[0] - om[1]
    far = D[..., None] * np.sin(om)
    idx, at = np.arange(K), lambda f, q: np.take_along_axis(f, q[..., None], -1)[..., 0]
    hp = h + far
    ks, kp = np.argmin(np.where(om > -0.5, h, np.inf), -1), np.argmin(np.where(om < 0.5, hp, np.inf), -1)
    ok = np.isfinite(h[..., 0]) & (at(h, ks) < 0) & (at(hp, kp) < 0)
    i = np.argmax((idx > ks[..., None]) & (h >= 0), -1)                      # first direction on the body, and the last
    j = K - 1 - np.argmax(((idx < kp[..., None]) & (hp >= 0))[..., ::-1], -1)
    ok &= (i > 0) & (j < K - 1) & (i <= j)
    i, j = np.where(ok, i, 1), np.where(ok, j, K - 2)
    h = np.where(np.isfinite(h), h, 0)
    hp = h + far
    a, b = np.maximum(at(h, i), 0), np.maximum(at(hp, j), 0)
    ti, tj = a / np.maximum(a - at(h, i - 1), 1e-15), b / np.maximum(b - at(hp, j + 1), 1e-15)
    ti, tj = np.clip(ti, 0, 1), np.clip(tj, 0, 1)
    first, last = om[i] + ti * w, om[j] - tj * w
    on = (idx >= i[..., None]) & (idx <= j[..., None])
    share = on * 1.0 - 0.5 * (idx == i[..., None]) * (1 - ti[..., None]) - 0.5 * (idx == j[..., None]) * (1 - tj[..., None])
    length = np.sum(h * share, -1) * w - 0.5 * tj * w * D * np.sin(last) + D * np.cos(last)
    return ok, first, last, length, on, om[ks], om[kp]


class _Bands:
    """Tight bands around the true shapes: one row per plane, with the parts ``use (R, P)`` that they touch.

    Every section is a closed line of ``points`` with the direction of its tangent; between them it is an arc."""

    def __init__(self, parts, S, u, e, D, use, points: int = 96):
        self.S, self.u, self.e, self.D, self.N = S, u, e, D, np.cross(u, e)
        self.shapes = [s for s, _, _ in parts]
        self.R, self.c = np.array([R for _, R, _ in parts]), np.array([c for *_, c in parts]) - S
        row, part = np.nonzero(use)
        # in units of the half axes, around the deepest point of the section
        semi = np.array([s.semi for s in self.shapes])[part]
        n, off = np.einsum("tji,tj->ti", self.R[part], self.N[row]) * semi, -_dot(self.N[row], self.c[part])
        unit = _Stack(self.shapes, part)
        unit.semi = np.ones((len(part), 3))
        top = unit.support(n)
        deep = off / _dot(top, n)
        cut = np.abs(deep) < 0.999
        keep = cut | ~np.isin(row, row[cut])                                 # a plane that just misses the body: it touches it
        self.row, self.part, semi, n, top, deep = (v[keep] for v in (row, part, semi, n, top, np.clip(deep, -0.999, 0.999)))
        self.slot = np.concatenate([np.arange(q) for q in np.bincount(self.row, minlength=len(u))]).astype(int)
        T, A = len(self.row), points
        turn, c = self.R[self.part], self.c[self.part]
        n = n / np.linalg.norm(n, axis=1)[:, None]
        e1 = np.cross(n, np.where(np.abs(n[:, 2:]) < 0.9, [0, 0, 1.0], [1.0, 0, 0]))
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        a = 2 * np.pi * np.arange(A) / A
        d = np.cos(a)[:, None] * e1[:, None] + np.sin(a)[:, None] * np.cross(n, e1)[:, None]
        unit = _Stack(self.shapes, np.repeat(self.part, A))
        unit.semi = np.ones((T * A, 3))
        r = (1 + np.abs(deep))[:, None] / unit.gauge(d.reshape(-1, 3)).reshape(T, A)                     # outside: Newton's steps go inwards
        for _ in range(30):
            y = (deep[:, None] * top)[:, None] + r[..., None] * d
            g, dg = unit.gauge(y.reshape(-1, 3), slope=True)
            g, dg = g.reshape(T, A), dg.reshape(T, A, 3)
            step = (g - 1) / np.maximum(np.sum(dg * d, -1), 1e-9)
            if np.abs(step).max() < 1e-11:
                break
            r = r - step
        x = np.einsum("tij,taj->tai", turn, y * semi[:, None]) + c[:, None]
        g = np.einsum("tij,taj->tai", turn, dg / semi[:, None])
        uu, ee = u[self.row][:, None], e[self.row][:, None]
        gu, ge = np.sum(g * uu, -1), np.sum(g * ee, -1)
        self.x = np.stack([np.sum(x * uu, -1), np.sum(x * ee, -1)], -1)       # in the plane
        w = np.unwrap(np.arctan2(-gu, ge), axis=1)                            # direction of the band that touches there, growing
        down = w[:, -1] < w[:, 0]
        self.x[down], w[down] = self.x[down, ::-1], w[down, ::-1]
        w = np.maximum.accumulate(w, 1) + 1e-12 * np.arange(A)
        lift = 2 * np.pi * np.floor((w[:, :1] + np.pi) / (2 * np.pi))
        w = w - lift                                                         # the first one between -pi and pi
        self.w = np.concatenate([w, w[:, :1] + 2 * np.pi], 1)
        self.x = np.concatenate([self.x, self.x[:, :1]], 1)
        self.rows = np.arange(T)[:, None] * 100.0
        self.flat = (self.w + self.rows).ravel()

    def along(self, om):
        """Direction of the band and its outward normal for the angles ``om (R, Q)``."""
        c, s = np.cos(om)[..., None], np.sin(om)[..., None]
        return c * self.u[:, None] + s * self.e[:, None], c * self.e[:, None] - s * self.u[:, None]

    def support(self, om):
        """``(h (R, Q), points (R, Q, 3) relative to S, part (R, Q))`` for the angles ``om (R, Q)`` of the band."""
        T, A, Q = len(self.row), self.w.shape[1], om.shape[1]
        q = om[self.row]
        q = self.w[:, :1] + np.mod(q - self.w[:, :1], 2 * np.pi)
        i = np.clip(np.searchsorted(self.flat, (q + self.rows).ravel(), side="right").reshape(T, Q) - np.arange(T)[:, None] * A - 1, 0, A - 2)
        t = np.arange(T)[:, None]
        w0, w1, x0, x1 = self.w[t, i], self.w[t, i + 1], self.x[t, i], self.x[t, i + 1]
        # an arc from x0 to x1 whose tangent turns from w0 to w1; the way along the growing angle runs against the band
        f = lambda b: np.stack([np.sin(b) - np.sin(w0), np.cos(w0) - np.cos(b)], -1)      # noqa: E731
        whole = f(w1)
        rho = np.sum((x1 - x0) * whole, -1) / np.maximum(np.sum(whole * whole, -1), 1e-30)
        share = (q - w0) / np.maximum(w1 - w0, 1e-15)
        p = x0 + rho[..., None] * f(q) + share[..., None] * (x1 - x0 - rho[..., None] * whole)
        h = -np.sin(q) * p[..., 0] + np.cos(q) * p[..., 1]
        n = self.slot.max() + 1
        H, X, who = np.full((len(om), n, Q), -np.inf), np.zeros((len(om), n, Q, 2)), np.zeros((len(om), n), int)
        H[self.row, self.slot], X[self.row, self.slot], who[self.row, self.slot] = h, p, self.part
        top = np.argmax(H, 1)                                                # (R, Q)
        r, z = np.arange(len(om))[:, None], np.arange(Q)
        X = X[r, top, z]
        return H[r, top, z], X[..., :1] * self.u[:, None] + X[..., 1:] * self.e[:, None], who[r, top]

    def across(self, x, om, use, width):
        """Mean curvature ``(R, Q)`` of the surface of the parts ``use (R, P)`` together across the band at its points ``x (R, Q, 3)``
        and angles ``om (R, Q)``, over the ``width (R,)`` to both sides; negative in a waist."""
        R, Q = om.shape
        share = np.array([0.5, 0.75, 1.0, -0.5, -0.75, -1.0])
        y = share * width[:, None, None]                                     # (R, 1, 6) steps along the normal of the plane
        n = self.along(om)[1]
        start = x[:, :, None] + (y[..., None] * self.N[:, None, None])
        row, part = np.nonzero(use)
        rows = np.repeat(part, Q * len(share))
        turn = self.R[rows]
        stack = _Stack(self.shapes, rows)
        p = np.einsum("nji,nj->ni", turn, start[row].reshape(-1, 3) - self.c[rows])
        d = np.einsum("nji,nj->ni", turn, np.repeat(n[row], len(share), 1).reshape(-1, 3))
        z = (1 + stack.gauge(p)) / stack.gauge(d)                            # outside, on the side of the normal: Newton's steps go inwards
        hit = np.ones(len(z), bool)
        for _ in range(10):
            g, dg = stack.gauge(p + z[:, None] * d, slope=True)
            slope = _dot(dg, d)
            hit &= (slope > 1e-6) | (g < 1)
            move = np.where(hit, (g - 1) / np.where(slope > 1e-6, slope, 1), 0)
            z = z - move
            if np.abs(move).max() < 1e-7:
                break
        slot = np.concatenate([np.arange(q) for q in np.bincount(row, minlength=R)]).astype(int)
        Z = np.full((R, slot.max() + 1, Q, len(share)), -np.inf)
        Z[row, slot] = np.where(hit, z, -np.inf).reshape(-1, Q, len(share))
        y = np.abs(np.broadcast_to(y, (R, Q, len(share))))
        drop = np.clip(-Z.max(1), -0.5 * y, y)                               # how far the surface lies below its tangent
        return np.mean(2 * drop / (drop ** 2 + y ** 2), -1)

    def pull(self, first, last, steps: int = 5):
        """Exact directions in which the band leaves ``S`` and arrives, from first guesses."""
        for _ in range(steps):
            h, x, _ = self.support(np.stack([first, last], 1))
            l1 = np.linalg.norm(x[:, 0], axis=1)
            l2 = np.linalg.norm(x[:, 1] - self.D[:, None] * self.u, axis=1)
            d1, d2 = h[:, 0] / np.maximum(l1, 1e-6), -(h[:, 1] + self.D * np.sin(last)) / np.maximum(l2, 1e-6)
            first, last = first + np.clip(d1, -0.25, 0.25), last + np.clip(d2, -0.25, 0.25)
            if max(np.abs(d1).max(), np.abs(d2).max()) < 1e-7:
                break
        return first, last

    def feet(self, up, down, step, rounds: int = 9):
        """Directions of the surface right below ``S`` and right below the other end, near the guesses ``up`` and ``down``, and the heights over it."""
        def way(om):                                                         # how far the point of the surface lies ahead of the end
            h, x, _ = self.support(om)
            x = x - np.stack([0 * self.u, self.D[:, None] * self.u], 1)
            return np.sum(x * self.along(om)[0], -1), np.stack([-h[:, 0], -h[:, 1] - self.D * np.sin(om[:, 1])], 1)
        mid = np.stack([up, down], 1)
        lo, hi = mid - step, mid + step                                      # the point moves ahead as the direction turns, from hi to lo
        f, g = way(lo)[0], way(hi)[0]
        for _ in range(rounds):
            t = np.where(f * g < 0, f / np.where(f != g, f - g, 1), np.where(np.abs(f) < np.abs(g), 0.0, 1.0))
            new = lo + t * (hi - lo)
            q, height = way(new)
            left = q * f > 0
            g = np.where(left, 0.5 * g, q)
            f = np.where(left, q, 0.5 * f)
            lo, hi = np.where(left, new, lo), np.where(left, hi, new)
            if np.abs(q).max() < 1e-4:
                break
        return new[:, 0], new[:, 1], np.maximum(height, 1e-5)

    def length(self, first, last, nodes: int = 14):
        t, w = np.polynomial.legendre.leggauss(nodes)
        half = 0.5 * (first - last)[:, None]
        h = self.support(0.5 * (first + last)[:, None] + half * t)[0]
        return np.sum(h * half * w, 1) + self.D * np.cos(last)


def _normals(parts, X):
    """Normals ``(N, 3)`` of the surface next to the points ``X (N, 3)``."""
    gap, out = np.full(len(X), np.inf), np.zeros((len(X), 3))
    for s, R, c in parts:
        g, dg = s.gauge((X - c) @ R, slope=True)
        size = np.linalg.norm(dg, axis=1)
        near = (g - 1) / size < gap
        gap[near], out[near] = ((g - 1) / size)[near], (dg / size[:, None] @ R.T)[near]
    return out


# --------------------------------------------------------------------------- #
# antennas close to the skin, in view
# --------------------------------------------------------------------------- #
def close_to(parts, X, k: float) -> np.ndarray:
    """How much the skin of every part counts for antennas at ``X (M, 3)``: ``(M, parts)``, 1 for those as close as a watch, 0 far
    away. The limits are heights ``m l / rho`` of 1.9 and 2.6 over a radius of 10 cm: 2 and 3.6 cm at 28 GHz, 10 and 18 cm at 2.45 GHz."""
    X = np.atleast_2d(np.asarray(X, float))
    h = []
    for shape, R, c in parts:
        g, dg = shape.gauge((X - c) @ R, slope=True)
        h.append(np.abs(g - 1) / np.maximum(np.linalg.norm(dg, axis=1), 1e-9))
    h = np.stack(h, 1)
    t = np.clip((REACH[1] - 1.47 * np.cbrt(k / 2) * np.sqrt(2 * h)) / (REACH[1] - REACH[0]), 0, 1)
    return t * t * (3 - 2 * t)


@dataclass
class Mirrored:
    """What the skin next to antennas at ``X (M, 3)`` adds to the straight waves from points ``Q (M, 3)``: ``matrix (M, 3, 3)`` turns the
    electric field of the straight wave into that of the mirrored one at ``X``, with the phase of its way, which is ``extra`` metres longer
    and touches the skin at ``point``, where ``normal`` is; ``to_x``, ``to_q``: directions from there to both ends. The transposed matrix is for
    an antenna at ``X`` and the field at ``Q``."""

    matrix: np.ndarray
    extra: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    to_x: np.ndarray
    to_q: np.ndarray


def _mirrors(parts, which, X, Q):
    """Where the way from ``Q (M, 3)`` over the parts ``which (M,)`` to ``X`` is shortest: the arrays of
    :meth:`~propagon.movers.RoundBox.highlight` in the frames of the parts."""
    R, c = np.array([R for _, R, _ in parts])[which], np.array([c for *_, c in parts])[which]
    return _Stack([shape for shape, _, _ in parts], which).highlight(np.einsum("mji,mj->mi", R, X - c), np.einsum("mji,mj->mi", R, Q - c))


def over_skin(parts, which, X, Q, k: float, eps, at=None) -> Mirrored:
    """The wave that the parts ``which (M,)`` of a body send from points ``Q (M, 3)`` to points ``X (M, 3)`` close to them, in view of each other.

    High over the skin it is the reflection off a curved mirror. Towards the horizon Fock's field for the heights of both ends takes over: its
    difference to the straight wave, with the curvature that the wave feels along its way, and with that across it as in a mirror.
    ``at``: the answer of :func:`_mirrors` if it is known."""
    M, D = len(X), np.linalg.norm(Q - X, axis=1)
    R, c = np.array([R for _, R, _ in parts])[which], np.array([c for *_, c in parts])[which]
    stack = _Stack([shape for shape, _, _ in parts], which)
    x, n, d1, d2, R1, R2, H = _mirrors(parts, which, X, Q) if at is None else at
    cos = np.maximum(0.5 * _dot(d1 + d2, n), 1e-9)
    size = cos / np.sqrt(np.maximum(np.linalg.det(H), 1e-300)) * D / (R1 * R2)
    t = d2 - d1 - _dot(d2 - d1, n)[:, None] * n
    steep = np.linalg.norm(t, axis=1) < 1e-6                                  # straight up: any direction along the surface
    t[steep] = np.cross(n[steep], np.where(np.abs(n[steep, 2:]) < 0.9, [0, 0, 1.0], [1.0, 0, 0]))
    t = _unit(t)
    rho = felt_radius(stack, x, t, k)
    # the circle that fits the surface, in the plane of the mirrored way
    x1, y1, x2, y2 = -R1 * _dot(d1, t), rho + R1 * _dot(d1, n), R2 * _dot(d2, t), rho + R2 * _dot(d2, n)
    l1, l2 = (np.sqrt(np.maximum(p * p + q * q - rho * rho, 0)) for p, q in ((x1, y1), (x2, y2)))
    m = np.cbrt(k * rho / 2)
    xi = m * (np.arctan2(x1, y1) + np.arctan2(x2, y2) - np.arctan2(l1, rho) - np.arctan2(l2, rho))
    a, b = m * l1 / rho, m * l2 / rho
    tall, low, wide = np.maximum(a, b), np.minimum(a, b), xi + a + b
    delay = np.exp(-1j * k * (R1 + R2 - D))
    F = np.zeros((2, M), complex)
    kinds = sorted(set(eps), key=str)
    kind = np.array([kinds.index(q) for q in eps])[which]
    far = np.clip(np.maximum((m * cos - MIRROR[0]) / (MIRROR[1] - MIRROR[0]), (low - TALL[0]) / (TALL[1] - TALL[0])), 0, 1)
    far = np.where(wide > 0.05, far * far * (3 - 2 * far), 1)
    for q, e in enumerate(kinds):
        on = kind == q
        root = np.inf if e is None else np.sqrt(e - 1 + cos[on] ** 2 + 0j)
        F[:, on] = np.array([-np.ones(on.sum()), np.ones(on.sum())] if e is None else
                            [(cos[on] - root) / (cos[on] + root), (e * cos[on] - root) / (e * cos[on] + root)]) * size[on] * delay[on] * far[on]
        on = np.nonzero(on & (far < 1))[0]
        if not len(on):
            continue
        A, B, X_, x_ = a[on], b[on], wide[on], xi[on]
        skin = [np.full(len(on), np.inf + 0j), np.zeros(len(on), complex)] if e is None else [-1j * m[on] * np.sqrt(e - 1 + 0j) * f for f in (1, 1 / e)]
        ends = [np.where(z > 40, np.inf, z) for z in (A, B)]
        # the next term for small bodies, as for the ways in the shadow, fades out with the height over the horizon
        side, up = 0.5 * np.clip(1 + x_, 0, 1), np.clip(1 + x_ / 2, 0, 1)
        orders = side, side + up * (1 / (1 + A ** 4 / 4) + 1 / (1 + B ** 4 / 4))
        V = fock_field(*(np.tile(z, 2) for z in (x_, *ends)), *(np.concatenate(z) for z in (skin, orders)), np.tile(m[on], 2)).reshape(2, -1)
        V = V * np.where(tall[on] > 40, np.sqrt(X_ / tall[on]), 1)
        straight = np.where(tall[on] > 40, x_ ** 3 / 3 + x_ ** 2 * low[on],
                            2 / 3 * (A ** 3 + B ** 3) - X_ * (A ** 2 + B ** 2) / 2 + X_ ** 3 / 12 - (A ** 2 - B ** 2) ** 2 / (4 * X_))
        focus = 1 / (1 / R1[on] + 2 / (rho[on] * cos[on]))
        flat = D[on] * np.sqrt(focus / ((focus + R2[on]) * R1[on] * (R1[on] + R2[on])))                  # a mirror without curvature across the way
        F[:, on] += (V * np.exp(-1j * straight) - 1) * np.minimum(size[on] / np.maximum(flat, 1e-12), 1) * (1 - far[on])
    x, n, d1, d2, t = (np.einsum("mij,mj->mi", R, q) for q in (x, n, d1, d2, t))
    across = np.cross(t, n)
    here, there = np.cross(d1, across), np.cross(across, d2)                  # field in the plane, of the mirrored wave at both ends
    T = (F[0][:, None] * across)[:, :, None] * across[:, None] + (F[1][:, None] * here)[:, :, None] * there[:, None]
    return Mirrored(T, R1 + R2 - D, x + c, n, d1, d2)


def _off_parts(parts, share, X, Q, k, eps, upright=None, least: float = 0.02):
    """:func:`over_skin` for all parts next to ``X`` with ``share (M, parts) > 0``: ``(rows of X, parts, waves)``. A wave grows with that share.

    The field along the normal of the skin next to ``X`` is the sum of the waves off all parts, each with the free part of its first Fresnel zone.
    Along the skin the shortest wave cancels the straight one, and the others find nothing left. ``upright (M, 3, 3)``: takes the field along the
    normal at ``Q`` if that is next to skin as well."""
    M, (i, j) = len(X), np.nonzero(share > 0)
    at = _mirrors(parts, j, X[i], Q[i])
    R, c = np.array([R for _, R, _ in parts])[j], np.array([c for *_, c in parts])[j]
    x, n = np.einsum("mij,mj->mi", R, at[0]) + c, np.einsum("mij,mj->mi", R, at[1])
    zone, open_, inside = np.sqrt(np.pi / k * at[4] * at[5] / (at[4] + at[5])), np.ones(len(i)), np.zeros(len(i), bool)
    for q, (shape, R, c) in enumerate(parts):
        g, dg = shape.gauge((x - c) @ R, slope=True)
        size = np.linalg.norm(dg, axis=1)
        slant = np.linalg.norm(np.cross(n, dg @ R.T / size[:, None]), axis=1)
        v = (g - 1) / size / np.maximum(slant, 0.05) / np.maximum(zone, 1e-6)                            # way along the skin to where both parts meet
        open_ = open_ * np.where(j == q, 1, 0.5 * (1 + v / np.sqrt(1 + v * v)))
        inside |= (j != q) & (g < 0.999)
    order = np.lexsort((at[4] + at[5], inside, i))
    lead = np.zeros(len(i), bool)
    lead[order[np.r_[True, np.diff(i[order]) > 0]] if len(i) else order] = True
    on = lead | (share[i, j] * open_ > least)
    i, j = i[on], j[on]
    w = over_skin(parts, j, X[i], Q[i], k, eps, tuple(q[on] for q in at))
    n = _normals(parts, X)
    up = n[i, :, None] * np.einsum("mi,mij->mj", n[i], w.matrix)[:, None]
    if upright is not None:
        up = up @ upright[i]
    w.matrix = share[i, j][:, None, None] * (open_[on][:, None, None] * up + lead[on][:, None, None] * (w.matrix - up))
    return i, j, w


def _pairs(a, b):
    """Rows of the sorted ``a`` and ``b`` with equal values, all combinations."""
    low, high = np.searchsorted(b, a), np.searchsorted(b, a, "right")
    n = high - low
    return np.repeat(np.arange(len(a)), n), np.repeat(low - np.cumsum(n) + n, n) + np.arange(n.sum())


def _tilt(W, u, n):
    """Direction ``(M, 3)`` near ``u`` in the plane with ``n`` along which a small antenna sends and hears least: ``W (M, 3, 3)`` is the
    real part of ``T^H T``, the power that arrives for each direction of the antenna. An antenna close to the skin sends along the skin."""
    e = n - _dot(n, u)[:, None] * u
    size = np.linalg.norm(e, axis=1)
    e = e / np.maximum(size, 1e-12)[:, None]
    A, B, C = (np.einsum("mi,mij,mj->m", p, W, q) for p, q in ((e, e), (e, u), (u, u)))
    chi = np.where(size > 1e-6, 0.5 * np.arctan2(2 * B, A - C), 0)
    return np.cos(chi)[:, None] * u - np.sin(chi)[:, None] * e


def in_view(parts, S, P, k: float, eps, at_s, at_p):
    """The waves over the skin next to one end or both when ``S`` and the points ``P (M, 3)`` see each other: a table ``(observer, matrix,
    extra length, out, into, point)`` as in :class:`~propagon.bodies.Rays`, and ``(start, end) (M, 3, 3)``, what the skin does at both ends to
    waves that pass other parts on their way.

    ``at_s (M, parts)``, ``at_p (M, parts)``: from :func:`close_to`."""
    M, S = len(P), np.broadcast_to(np.asarray(S, float), P.shape)
    u, table, free = _unit(P - S), [], np.zeros((M, 3, 3))
    free[:] = np.eye(3) - u[:, :, None] * u[:, None]
    up_s, up_p = (np.eye(3) - close.max(1)[:, None, None] * (np.eye(3) - n[:, :, None] * n[:, None]) for close, n in
                  ((at_s, np.broadcast_to(_normals(parts, S[:1]), S.shape)), (at_p, _normals(parts, P))))
    i1, j1, one = _off_parts(parts, at_s, S, P, k, eps, up_p)
    i2, j2, two = _off_parts(parts, at_p, P, S, k, eps, up_s)
    # both ends over the same part: one wave with the heights of both, which counts for the end next to it
    a, b = _pairs(i1 * len(parts) + j1, i2 * len(parts) + j2)
    first = np.linalg.norm(one.point[a] - S[i1[a]], axis=1) <= np.linalg.norm(two.point[b] - P[i2[b]], axis=1)
    use1, use2 = np.ones(len(i1), bool), np.ones(len(i2), bool)
    use1[a[~first]], use2[b[first]] = False, False
    T1, T2 = one.matrix.transpose(0, 2, 1), two.matrix
    start, end = free.astype(complex), free.astype(complex)
    np.add.at(start, i1[use1], T1[use1])
    np.add.at(end, i2[use2], T2[use2])
    a, b = _pairs(i1, i2)                                                    # off the skin at both ends
    on = use1[a] & use2[b] & (j1[a] != j2[b])
    a, b = a[on], b[on]
    for i, T, extra, out, into, point in ((i1[use1], T1[use1], one.extra[use1], -one.to_x[use1], one.to_q[use1], one.point[use1]),
                                          (i2[use2], T2[use2], two.extra[use2], -two.to_q[use2], two.to_x[use2], two.point[use2]),
                                          (i1[a], T2[b] @ T1[a], one.extra[a] + two.extra[b], -one.to_x[a], two.to_x[b], one.point[a])):
        A = T * np.exp(1j * k * extra)[:, None, None] @ _turn(u[i], out)
        table.append((i, A, extra, out, into, point))
    return [np.concatenate(x) for x in zip(*table)], start, end


@dataclass
class Ways:
    """Tight bands from ``S`` around a body to points ``P (M, 3)``, one row per way: ``observer``; ``length``; directions ``out`` and ``into`` at the
    ends, the normals ``n1, n2`` there and the direction ``b`` across the band; ``skin (R, 2, 3)``: normals of the
    surface below the ends; ``free (R, 2)``: lengths of its straight ends, ``height (R, 2)`` of
    the ends over the surface and angle ``dip`` between them and the surface; ``spread``: how far neighbouring rays have come apart per angle,
    negative behind a focus; the
    surface below the band from one foot to the other in pieces: ``step (R, Q)`` long, turning by ``turn``, on the
    ``part``, ``where``: 0 before the band touches, 1 below it, 2 after it has left; ``ring``: number of ways in all directions, ``whole``: one
    stands for all directions, which are equally long; ``narrow``: half the width of the wave beside the way over the radius of the
    body there; ``point`` in the middle."""

    observer: np.ndarray
    length: np.ndarray
    out: np.ndarray
    into: np.ndarray
    n1: np.ndarray
    n2: np.ndarray
    b: np.ndarray
    skin: np.ndarray
    free: np.ndarray
    height: np.ndarray
    dip: np.ndarray
    spread: np.ndarray
    step: np.ndarray
    turn: np.ndarray
    part: np.ndarray
    where: np.ndarray
    ring: np.ndarray
    whole: np.ndarray
    narrow: np.ndarray
    point: np.ndarray


def find_ways(parts, S, P, k: float, most: int = 6) -> Ways | None:
    """The ways around a body, ``parts = [(shape, R (3, 3), centre (3,)), ...]``, from ``S`` to the points ``P (M, 3)`` that it hides."""
    S, P = np.asarray(S, float), np.atleast_2d(np.asarray(P, float))
    D = np.linalg.norm(P - S, axis=1)
    u = (P - S) / D[:, None]
    e1 = np.cross(u, np.where(np.abs(u[:, 2:]) < 0.9, [0, 0, 1.0], [1.0, 0, 0]))
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(u, e1)
    psi = 2 * np.pi * np.arange(PLANES) / PLANES
    e = np.cos(psi)[:, None] * e1[:, None] + np.sin(psi)[:, None] * e2[:, None]
    om = np.linspace(np.pi, -np.pi, TURNS)
    nu = np.stack([-np.sin(om), np.cos(om)], 1)
    sections = _Sections(parts, S, u, e)
    h = sections.support(nu)                                                 # (M, J, P, K)
    M, J, n, K = h.shape
    # parts in the straight way, then those that the band runs into
    use = np.repeat(_blocked(parts, S, P)[:, None], J, 1) & sections.hit
    DD, ends = np.repeat(D[:, None], J, 1), np.maximum(0, -D[:, None, None] * np.sin(om))
    best = None
    for _ in range(4):
        H = np.where(use[..., None], h, -np.inf).max(2)
        now = _band(H, DD, om)
        if best is None:
            best, used = now, use.copy()
        else:                                                                # a part that swallows an end does not count
            best = tuple(np.where(now[0].reshape(M, J, *[1] * (np.ndim(q) - 2)), p, q) for p, q in zip(now, best))
            used = np.where(now[0][..., None], use, used)
        hull = np.where(now[4], H, ends)
        out = np.any(h > hull[:, :, None] + 1e-3, -1)                         # sticks out of the band
        apart = np.min(np.where(np.isfinite(h), h, 0) + np.roll(np.r_["-1", hull[..., :-1]], (K - 1) // 2, -1)[:, :, None][..., np.r_[0:K - 1, 0]], -1) < 0
        more = out & ~apart & sections.hit & ~use & now[0][..., None]
        if not more.any():
            break
        use = use | more
    ok, first, last, L, _, up, down = best
    L = np.where(ok, L, np.inf)
    before, after = np.roll(L, 1, 1), np.roll(L, -1, 1)
    with np.errstate(invalid="ignore"):
        low, high = ok & (L < before) & (L <= after), ok & (L >= before) & (L > after) & np.isfinite(before) & np.isfinite(after)
    for i in np.nonzero((low | high).sum(1) > 1)[0]:                         # places that hardly differ in length belong to one way
        _merge(L[i], low[i], high[i], 1 / k)
    flat = ok.any(1) & ~low.any(1)
    low[flat, np.argmin(L[flat], 1)] = True
    ring = (low | high).sum(1)
    whole = ok.all(1) & (np.where(ok, L, 0).max(1) - L.min(1) < 1 / k)       # on the axis behind a ball the waves of all directions meet
    rank = np.where(low | high, L, np.inf)
    keep = (low | high) & (np.argsort(np.argsort(rank, 1), 1) < most)
    i, j = np.nonzero(keep)
    if not len(i):
        return None
    # the true shapes, and the plane where the length does not change
    at, du, use = psi[j], psi[1], used[i, j]
    ei = lambda q: np.cos(q)[:, None] * e1[i] + np.sin(q)[:, None] * e2[i]   # noqa: E731
    first, last = first[i, j], last[i, j]
    ways = []
    for q in (at - 0.5 * du, at, at + 0.5 * du):
        B = _Bands(parts, S, u[i], ei(q), D[i], use)
        f, s = B.pull(first, last, 3)
        ways.append(B.length(f, s))
    bend, slope = ways[0] + ways[2] - 2 * ways[1], 0.5 * (ways[2] - ways[0])
    good = np.where(low[i, j], bend > 1e-9, bend < -1e-9)
    at = at + 0.5 * du * np.clip(np.where(good, -slope / np.where(good, bend, 1), 0), -1, 1)
    B = _Bands(parts, S, u[i], ei(at), D[i], use)
    first, last = B.pull(first, last)
    up, down, height = B.feet(up[i, j], down[i, j], om[0] - om[1])
    up, down = np.clip(up, first + 1e-4, first + 1.4), np.clip(down, last - 1.4, last - 1e-4)
    t, w = np.polynomial.legendre.leggauss(20)
    half, ramp = 0.5 * (first - last)[:, None], np.arange(8) / 8
    om = np.concatenate([up[:, None] + (first - up)[:, None] * ramp, first[:, None], 0.5 * (first + last)[:, None] - half * t, last[:, None],
                         last[:, None] + (down - last)[:, None] * (ramp + 1 / 8)], 1)                    # falling: along the way
    H, x, part = B.support(om)
    tangent, normal = B.along(om)
    Q, f, l_ = om.shape[1], len(ramp), len(ramp) + len(t) + 1
    step, turn = np.linalg.norm(np.diff(x, axis=1), axis=2), -np.diff(om, axis=1)
    # over a hollow place between two parts the band is straight: an antenna there has its foot between two of the points
    step[:, 0] = np.maximum(step[:, 0] + _dot(x[:, 0], tangent[:, 0]), 1e-9)
    step[:, -1] = np.maximum(step[:, -1] + _dot(D[i][:, None] * u[i] - x[:, -1], tangent[:, -1]), 1e-9)
    free = np.stack([np.linalg.norm(x[:, f], axis=1), np.linalg.norm(x[:, l_] - D[i][:, None] * u[i], axis=1)], 1)
    L = np.sum(H[:, f + 1:l_] * half * w, 1) + D[i] * np.cos(last)
    # neighbouring rays: straight at both ends, on the surface apart by J'' = -K J with the curvature that the wave feels along the way and
    # over its width across it, where parts next to the way count as well
    reach = np.sqrt(np.pi * L / (4 * k))
    beside = np.any(np.stack([used[i, (j + q) % J] & ok[i, (j + q) % J][:, None] for q in range(-3, 4)]), 0) | use
    along = _felt(np.maximum(step, 1e-9), turn, k)[:, f:l_]
    spots = np.round(np.linspace(f + 1, l_ - 1, 6)).astype(int)
    kappa = B.across(x[:, spots], om[:, spots], beside, reach)
    t = (np.arange(f, l_) + 0.5 - spots[0]) / (spots[-1] - spots[0]) * 5
    q = np.clip(t.astype(int), 0, 4)
    K = along * (kappa[:, q] + (kappa[:, q + 1] - kappa[:, q]) * np.clip(t - q, 0, 1))
    wide, open_ = free[:, 0].copy(), np.ones(len(i))
    for q in range(l_ - f):
        d = step[:, f + q]
        r = np.sqrt(K[:, q] + 1e-9j)
        c, z = np.cos(r * d).real, (np.sin(r * d) / r).real
        wide, open_ = wide * c + open_ * z, open_ * c - wide * K[:, q] * z
    spread = wide + open_ * free[:, 1]
    where = np.repeat([0, 1, 2], [f, l_ - f, Q - 1 - l_])
    s = (free[:, :1] + np.cumsum(step[:, f:l_], 1))[:, np.clip(spots - f, 0, l_ - f - 1)] / L[:, None]
    narrow = np.mean(np.maximum(kappa, 0) * np.sqrt(np.pi * L[:, None] / k * np.clip(s * (1 - s), 0, 1)), 1)
    return Ways(i, L, tangent[:, f], tangent[:, l_], normal[:, f], normal[:, l_], B.N,
                np.stack([np.broadcast_to(_normals(parts, S[None]), (len(i), 3)), _normals(parts, P)[i]], 1), free, height,
                np.stack([up - first, last - down], 1), spread, step, turn, part[:, :-1], np.repeat(where[None], len(i), 0), ring[i], whole[i],
                narrow, x[:, (f + l_) // 2] + S)


def _merge(L, low, high, least):
    """Take out neighbouring shortest and longest places of the closed sequence ``L`` that differ by less than ``least``."""
    at = np.nonzero(low | high)[0].tolist()
    while len(at) > 1:
        n = len(at)
        gap = [abs(L[at[q]] - L[at[(q + 1) % n]]) if low[at[q]] != low[at[(q + 1) % n]] else np.inf for q in range(n)]
        q = int(np.argmin(gap))
        if gap[q] >= least:
            break
        pair = (at[q], at[(q + 1) % n])
        if n == 2:                                                           # the shortest one stays
            pair = [z for z in pair if high[z]]
        for z in pair:
            low[z] = high[z] = False
            at.remove(z)


def _felt(d, t, k, width: float = 0.9):
    """The curvature that a wave feels along pieces of the lengths ``d (R, Q)`` which turn by ``t``: averaged over the length in which waves
    adapt to a round surface."""
    s = np.cumsum(d, 1) - d / 2
    kappa = np.repeat((t.sum(1) / d.sum(1))[:, None], d.shape[1], 1)
    for _ in range(4):
        far = width * np.cbrt(2 / (k * np.maximum(kappa, 1e-3) ** 2))
        K = np.exp(-0.5 * ((s[:, :, None] - s[:, None]) / far[:, :, None]) ** 2)
        kappa = np.einsum("rij,rj->ri", K, t) / np.einsum("rij,rj->ri", K, d)
    return np.maximum(kappa, 1e-3)


def ways_around(ways: Ways | None, S, P, k: float, eps, weak: float = 1e-3, parts=None, at_s=None, at_p=None):
    """The waves over the ways as :class:`~propagon.bodies.Rays`, and how far they hold ``(M,)``: 1 for a wide body, 0 where nothing arrives or
    the body is too narrow for single ways.

    ``parts`` with ``at_s (parts,)``, ``at_p (M, parts)`` from :func:`close_to`: when an end is close to a part that its way does not touch, as a
    watch on an arm beside the trunk, the skin of that part acts on the wave as in :func:`over_skin`."""
    P = np.atleast_2d(np.asarray(P, float))
    M = len(P)
    if ways is None:
        return _no_rays(np.zeros(M)), np.zeros(M, bool)
    w, i = ways, ways.observer
    c, rows = np.cbrt(k / 2), np.arange(len(ways.observer))
    kappa = _felt(np.maximum(w.step, 1e-9), w.turn, k)
    piece = c * kappa ** (2 / 3) * w.step                                    # Fock parameter of every piece
    xi, ends, bends, lows = np.sum(piece * (w.where == 1), 1), [], [], []
    for z, foot, tip in ((0, 0, np.argmax(w.where[0] == 1)), (1, -1, len(w.where[0]) - 1 - np.argmax(w.where[0][::-1] == 1))):
        # close to the surface the height counts, far away the length of the straight end
        q, h = kappa[:, foot], w.height[:, z]
        l_ = np.sqrt(2 * h / q + h * h)
        low = 1 / (1 + (4 * h * q) ** 4)
        ends.append(low * c * q ** (2 / 3) * l_ + (1 - low) * c * kappa[rows, tip] ** (2 / 3) * w.free[:, z])
        xi = xi + low * (np.sum(piece * (w.where == 2 * z), 1) - c * q ** (-1 / 3) * np.arctan(l_ * q))
        bends.append(q ** low * kappa[rows, tip] ** (1 - low))
        lows.append((low, q, h, l_))
    (a, b), kk = ends, bends[0] * bends[1]
    xi = np.maximum(xi, 0.05 - a - b)
    m = c * kappa ** (-1 / 3)
    mean = np.sum(m * piece, 1) / piece.sum(1)
    # the material with the largest share of the way
    kinds = sorted(set(eps), key=str)
    kind = np.array([kinds.index(q) for q in eps])[w.part]
    share = np.array([np.sum(piece * (kind == q), 1) for q in range(len(kinds))])
    kind = np.argmax(share, 0)
    D = np.linalg.norm(P[i] - S, axis=1)
    V, rate = np.zeros((2, len(i)), complex), np.zeros((3, len(i)), complex)
    near = 1 / (1 + a ** 4 / 4), 1 / (1 + b ** 4 / 4)
    for q, e in enumerate(kinds):
        on = kind == q
        if on.any():
            root = np.inf if e is None else np.sqrt(e - 1 + 0j)
            skin = [np.full(on.sum(), np.inf + 0j), np.zeros(on.sum(), complex)] if e is None else [-1j * mean[on] * root, -1j * mean[on] * root / e]
            tall = np.where(a > 40, np.inf, a)[on], np.where(b > 40, np.inf, b)[on]
            V[0, on] = fock_field(xi[on], *tall, skin[0], 0.5, mean[on])
            V[1, on], rate[:, on] = fock_field(xi[on], *tall, skin[1], 0.5 + near[0][on] + near[1][on], mean[on], slopes=True)
    # close to the skin the wave leaves and arrives along it: E_t / E_n = tan(dip) + j d(ln V)/dh / (k cos(dip))
    ends = []
    for z, (low, q, h, l_) in enumerate(lows):
        dip = np.arctan(l_ * q)
        da = c * q ** (2 / 3) * (1 / q + h) / l_                             # of the height parameter with the height, and of xi + a + b
        grow = rate[z] * da + rate[2] * da * np.sin(dip) ** 2
        t = np.arctan(np.clip((np.tan(dip) + 1j * grow / (k * np.cos(dip))).real, 0, np.tan(dip)))
        t = (low * t * np.minimum(w.dip[:, z] / np.maximum(dip, 1e-6), 1) + (1 - low) * w.dip[:, z])[:, None]
        ray, n = (w.out, w.n1) if z == 0 else (-w.into, w.n2)                # away from the antenna
        own = np.cos(w.dip[:, z])[:, None] * n - np.sin(w.dip[:, z])[:, None] * ray                      # normal of the surface in the plane of the band
        n = _unit(low[:, None] * w.skin[:, z] + (1 - low)[:, None] * own)
        ray = _unit(ray - _dot(ray, n)[:, None] * n)
        ends.append((np.cos(t) * ray - np.sin(t) * n, np.cos(t) * n + np.sin(t) * ray))
    (out, n1), (into, n2) = ends
    into = -into
    b1, b2 = np.cross(out, n1), np.cross(into, n2)
    high = np.maximum(a, b)
    V = V * np.where(high > 40, np.sqrt((xi + a + b) / high), 1)
    x = 4 / w.ring ** 2 * k * np.abs(w.spread)
    s = 1 - np.exp(-2 * x)
    V = V * D * np.sqrt(c * np.cbrt(kk) / (xi + a + b)) * (w.spread ** 2 + (w.ring ** 2 / (2 * np.pi * k)) ** 2) ** -0.25
    V = V * np.exp(0.25j * np.pi * np.where(w.spread >= 0, 1 - s, 1 + s))
    V = np.where(w.whole, V.mean(0), V)
    u = (P[i] - S) / D[:, None]
    A = V[0][:, None, None] * b2[:, :, None] * turned(out, u, b1)[:, None] + V[1][:, None, None] * n2[:, :, None] * turned(out, u, n1)[:, None]
    level = np.abs(V).max(0)
    top, lead = np.zeros(M), np.zeros(M, int)
    np.maximum.at(top, i, level)
    order = np.argsort(level)
    lead[i[order]] = order
    # at the edge of the shadow the first way takes over from the straight wave, the others follow
    t = np.clip(xi[lead[i]] / 0.4, 0, 1)
    share = np.where(rows == lead[i], 1, t * t * (3 - 2 * t))
    A, level = A * share[:, None, None], level * share
    keep = level > weak * top[i]
    i, A, out, into, u = i[keep], A[keep], out[keep], into[keep], u[keep]
    if parts is not None and len(i):
        for z, close in ((0, np.broadcast_to(at_s, (M, len(parts)))), (1, at_p)):
            part, near = w.part[keep], w.where[keep] != 2 * (1 - z)
            touched = np.stack([np.any((part == j) & near, 1) for j in range(len(parts))], 1)
            close = close[i]
            on = np.nonzero(close.any(1) & ~np.any(touched & (close > 0.5 * close.max(1, keepdims=True)), 1))[0]
            if not len(on):
                continue
            d = -into[on] if z else out[on]                                  # from the antenna to where the band touches the body
            X = P[i[on]] if z else np.broadcast_to(np.asarray(S, float), (len(on), 3))
            row, _, skin = _off_parts(parts, np.where(touched, 0, close)[on], X, X + np.maximum(w.free[keep][on, z], 0.03)[:, None] * d, k, eps)
            G, normal = np.eye(3) - d[:, :, None] * d[:, None] + 0j, np.zeros((len(on), 3))
            np.add.at(G, row, skin.matrix)
            np.add.at(normal, row, skin.normal * np.linalg.norm(skin.matrix, axis=(1, 2))[:, None])
            new = _tilt((G.conj() @ G.transpose(0, 2, 1)).real, d, normal / np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None])
            if z:
                A[on], into[on] = G @ A[on], -new
            else:
                A[on], out[on] = A[on] @ _turn(d, u[on]) @ G.transpose(0, 2, 1) @ _turn(u[on], new), new
    # waves pass a narrow limb on all sides at once: there the outline is better than single ways
    t = np.clip((NARROW[1] - w.narrow[lead]) / (NARROW[1] - NARROW[0]), 0, 1)
    return Rays(np.zeros(M), i, A, w.length[keep], out, into, w.point[keep]), np.where(top > 0, t * t * (3 - 2 * t), 0)


# --------------------------------------------------------------------------- #
# antennas that people wear and hold
# --------------------------------------------------------------------------- #
# where: part of the body, direction out of it (x forward, y left, z up), place along it (-1 lower end, 1 upper end)
_PLACES = {"chest": ("chest", (1, 0, 0), 0.1), "back": ("chest", (-1, 0, 0), 0.1), "belly": ("waist", (1, 0, 0), 0.0),
           "lower back": ("waist", (-1, 0, 0), 0.0), "forehead": ("head", (1, 0, 0), 0.35), "top of the head": ("head", (0, 0, 1), None)}
_SIDES = {"ear": ("head", (0, 1, 0), 0.0), "shoulder": ("upper arm", (0, 1, 0), 0.8), "upper arm": ("upper arm", (0, 1, 0), 0.0),
          "wrist": ("forearm", (0, 1, 0), None), "hip": ("pelvis", (0, 1, 0), 0.4), "pocket": ("thigh", (1, 0, 0), 0.55),
          "thigh": ("thigh", (0, 1, 0), 0.0), "knee": ("thigh", (1, 0, 0), -0.8), "ankle": ("shank", (0, 1, 0), -0.7), "foot": ("foot", (0, 0, 1), None)}
_TRUNK = ("pelvis", "waist", "chest", "neck")


class Worn:
    """An antenna that moves with a body. The ray tracer takes it wherever it takes a position, and then knows its velocity
    and its turn as well: :meth:`Paths.to_channel <propagon.raytrace.Paths.to_channel>` turns the antenna patterns with the body.

    ``pose(times)`` gives its axes ``(T, 3, 3)`` and positions ``(T, 3)`` in the scene. The axes of a worn antenna: x away from
    the skin (the main direction of patches and panels), z up along the part of the body. For a phone: x out of its back, z towards
    its upper edge. An arm that swings through the antenna, on the hip for example, does not hide it."""

    def __init__(self, body, pose, name: str = "antenna"):
        self.body, self.pose, self.name = body, pose, name

    def __repr__(self):
        return f"Worn({self.name!r} of {self.body.name!r}, at {np.round(self.position, 3).tolist()})"

    def __array__(self, dtype=None, copy=None):
        return np.array(self.position, dtype=dtype or float)

    def __len__(self):                                        # older NumPy asks for a sequence inside a list
        return 3

    def __getitem__(self, i):
        return self.position[i]

    def at(self, time: float) -> np.ndarray:
        """Position (3,) at a time of the body's clock."""
        return self.pose(np.array([time], float))[1][0]

    @property
    def position(self) -> np.ndarray:
        """Position (3,) now, at the time of the body's clock."""
        return self.at(self.body.time)

    @property
    def orientation(self) -> np.ndarray:
        """Axes of the antenna now as columns of a rotation matrix ``(3, 3)``, as ``to_channel`` takes them."""
        return self.pose(np.array([self.body.time]))[0][0]

    @property
    def velocity(self) -> np.ndarray:
        """Velocity (3,) in m/s now."""
        x = self.pose(self.body.time + np.array([-1e-4, 1e-4]))[1]
        return (x[1] - x[0]) / 2e-4


def _lift(parts, x, height, rounds: int = 40):
    """The point near ``x`` that lies ``height`` above the surface of the parts together, and the normal there."""
    x = np.array(x, float)
    for _ in range(rounds):
        gap, normal = np.inf, None
        for s, R, c in parts:
            g, dg = s.gauge(((x - c) @ R)[None], slope=True)
            size = np.linalg.norm(dg[0])
            if (g[0] - 1) / size < gap:
                gap, normal = (g[0] - 1) / size, R @ dg[0] / size
        x = x + np.clip(height - gap, -0.05, 0.05) * normal
        if abs(gap - height) < 1e-6:
            break
    return x, normal


def _frame(out, along, axis: str):
    """Axes of an antenna on a surface with the normal ``out``, for a part of the body that runs ``along``."""
    z = along - (along @ out) * out
    if np.linalg.norm(z) < 0.2:                                              # on top of the head, on a foot: up means forward
        z = np.array([1.0, 0, 0]) - out[0] * out
    z = z / np.linalg.norm(z)
    across = np.cross(z, out)
    x, z = {"up": (out, z), "across": (out, across), "out": (-z, out)}[axis]
    return np.stack([x, np.cross(z, x), z], 1)


def wear(body, place: str = "belly", height: float = 0.01, axis: str = "up", toward=None, along: float | None = None) -> Worn:
    """Fix an antenna to a body (:meth:`Body.wear <propagon.bodies.Body.wear>`).

    ``place``: ``"chest"``, ``"back"``, ``"belly"``, ``"lower back"``, ``"forehead"``, ``"top of the head"``, or with ``left`` or
    ``right`` in front ``ear``, ``shoulder``, ``upper arm``, ``wrist``, ``hip``, ``pocket``, ``thigh``, ``knee``, ``ankle``, ``foot``; or
    the name of any part, with ``toward`` (direction out of it: x forward, y left, z up) and ``along`` (-1 at its lower end to 1 at its
    upper end). ``height`` over the skin in metres. ``axis`` of the antenna, along which a dipole lies: ``"up"`` along the limb,
    ``"across"``, or ``"out"`` of the skin, which reaches the other places of a body best."""
    side, _, rest = str(place).partition(" ")
    names = [p.name for p in body.mover.parts]
    if place in _PLACES:
        part, way, z = _PLACES[place]
    elif side in ("left", "right") and rest in _SIDES:
        part, way, z = _SIDES[rest]
        way = way if side == "left" else (way[0], -way[1], way[2])
        part = part if part in _TRUNK + ("head",) else f"{side} {part}"
    elif place in names:
        part, way, z = place, (1, 0, 0), 0.0
    else:
        raise ValueError(f"no place {place!r}; known are {', '.join(_PLACES)}, left or right {', '.join(_SIDES)}, and the parts of the body")
    if part not in names or axis not in ("up", "out", "across") or not height > 0:
        raise ValueError(f"this body has no {part!r}" if part not in names else "axis is 'up', 'out' or 'across', and height is above zero")
    way = np.asarray(way if toward is None else toward, float)
    way = way / np.linalg.norm(way)
    i = names.index(part)
    shape = body.mover.parts[i].shape
    if along is not None:
        z = float(along)
    elif z is None:
        z = 0.0
        if rest == "wrist":                                                  # between the elbow and the middle of the hand, which end the part
            b = _people()["body"]
            fore, hand = b["radialestylionlength"], b["handlength"]
            z = (0.25 * hand - 0.5 * fore) / (0.5 * (fore + 0.8 * hand))
    poses = body.mover.poses(np.array([body.time]))
    near = [q for q in names if q == part or q in _TRUNK and (part in _TRUNK or q == "pelvis" and part.endswith("thigh"))]
    parts = [(body.mover.parts[j].shape, poses[j][0][0], poses[j][1][0]) for j in map(names.index, near)]
    R, c = poses[i][0][0], poses[i][1][0]
    # from the axis of the part outwards, to the last surface
    start = np.array([0, 0, z * shape.semi[2]]) * (1 - abs(way[2]))
    t = np.linspace(0, 1.5 * shape.semi.max(), 400)
    line = start + t[:, None] * way
    inside = np.array([s.gauge((c + line @ R.T - q) @ r) <= 1 for s, r, q in parts]).any(0)
    x, out = _lift(parts, c + R @ line[np.nonzero(inside)[0].max(initial=0)], float(height))
    spot, turn = R.T @ (x - c), _frame(R.T @ out, np.array([0, 0, 1.0]), axis)

    def pose(times):
        r, m = body.mover.poses(times, [i])[0]
        return r @ turn, m + r @ spot
    return Worn(body, pose, place)


def _bend(a, b, upper, fore, pole):
    """The elbow of an arm from the shoulder ``a (T, 3)`` towards ``b``, bent towards ``pole``, and the hand."""
    d = b - a
    D = np.minimum(np.linalg.norm(d, axis=1), 0.999 * (upper + fore))
    u = _unit(d)
    c = np.clip((upper ** 2 + D ** 2 - fore ** 2) / (2 * upper * D), -1, 1)
    w = _unit(pole - _dot(pole, u)[:, None] * u)
    return a + upper * (c[:, None] * u + np.sqrt(1 - c ** 2)[:, None] * w), a + D[:, None] * u


def hold(body, pose: str = "browse", side: str = "right", length: float = 0.15) -> Worn:
    """Let a person hold a phone (:meth:`Body.hold <propagon.bodies.Body.hold>`): the arm moves there and stays while the person walks.

    ``pose``: ``"browse"``, in front of the chest with the screen towards the eyes, or ``"call"``, at the ear. Returns the
    antenna at the upper edge of the phone, which is ``length`` metres long."""
    mover = body.mover
    joints = mover.joints
    names = [p.name for p in mover.parts]
    if joints is None or side not in ("left", "right") or pose not in ("browse", "call"):
        raise ValueError("only walking or standing people hold phones" if joints is None else "side is 'left' or 'right', pose is 'browse' or 'call'")
    sn, h, b = (1 if side == "left" else -1), mover.info["height"], _people()["body"]
    upper, fore = b["acromionradialelength"] * h, (b["radialestylionlength"] + 0.5 * b["handlength"]) * h
    head, waist = (mover.parts[names.index(n)] for n in ("head", "waist"))

    def phone(times):
        """Axes and middle of the phone, the hand, the shoulder and the direction of the elbow, in the frame of the person."""
        J = joints(times)
        up, st = J["up"], J["shoulders_turn"]
        left = np.stack([-np.sin(st), np.cos(st), 0 * st], 1)
        ahead = _unit(np.cross(left, up))
        R, c = head.pose(times)
        if pose == "browse":
            middle = J["neck"] + 0.19 * h * ahead - 0.09 * h * up + sn * 0.02 * h * left
            back = _unit(middle - (c + 0.05 * h * ahead + 0.01 * h * up))     # away from the eyes
            z = _unit(up - _dot(up, back)[:, None] * back)
            hand, pole = middle - 0.25 * length * z + 0.01 * back, -up + sn * 0.35 * left - 0.2 * ahead
        else:
            back = sn * R[:, :, 1]
            ear = c + back * (head.shape.semi[1] + 0.012)
            z = _unit(0.75 * R[:, :, 2] - 0.65 * R[:, :, 0])                  # from the mouth to the ear and beyond
            middle = ear - 0.35 * length * z + 0.004 * back
            hand, pole = middle - 0.1 * length * z + 0.03 * back, -up + sn * 0.6 * left + 0.4 * ahead
        return np.stack([back, np.cross(z, back), z], -1), middle, hand, J["shoulder", sn], pole

    def arm(which):
        def pose_(times):
            _, _, hand, shoulder, pole = phone(times)
            elbow, end = _bend(shoulder, hand, upper, fore, pole)
            return _between(shoulder, elbow, turn=joints(times)["shoulders_turn"]) if which == "upper arm" else _between(elbow, end)
        return pose_
    parts = list(mover.parts)
    for n in ("upper arm", "forearm"):
        i = names.index(f"{side} {n}")
        parts[i] = Part(parts[i].name, parts[i].shape, arm(n), parts[i].hides)
    mover.parts = parts

    def antenna(times):
        A, middle, *_ = phone(times)
        F, x = mover.frame(times)
        return F @ A, x + np.einsum("tij,tj->ti", F, middle + (0.5 * length - 0.01) * A[:, :, 2] + 0.003 * A[:, :, 0])
    return Worn(body, antenna, f"phone in the {side} hand")
