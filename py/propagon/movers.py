"""Moving bodies made of rigid parts: drones, cars with rolling wheels, people, cyclists (7.4).

>>> from propagon import movers
>>> movers.pedestrian(speed=1.4, position=(20, 0, 0), heading=180)
>>> movers.multirotor(rotors=4, rpm=5500, position=(30, 5, 20))
>>> movers.car(speed=12, position=(40, 3.5, 0), heading=180)
>>> movers.cyclist(speed=5, position=(25, -2, 0), heading=180)

A :class:`Mover` is a set of :class:`Part`. Every part has a rigid
:class:`Shape` and its own motion: arms and legs swing, wheels roll, rotors
turn. :mod:`propagon.radarscene` gives the echoes of all parts to a radar, so
that the speed of every part shows in the signal (micro-Doppler).

Echo of a shape
---------------
* **Highlights.** A smooth surface (:class:`RoundBox`, :class:`Ellipsoid`)
  reflects at the point where its normal halves the angle between the radar's
  transmitter and receiver. The echo is the method of stationary phase applied
  to physical optics, ``|S| = 2 sqrt(pi) cos(theta) / sqrt(det H)``, with ``H``
  the second derivatives of the path length over the surface: curvature of the
  body and of the two spherical waves. It is right from a flat side seen from
  a few metres (the mirror image) to an ellipsoid far away (``sigma = pi rho1
  rho2``). A :class:`Rod` is a round cylinder of any thickness, from its exact
  series. A :class:`Mesh` uses physical optics and the waves from its edges
  (:func:`propagon.radar.rcs`).
* **Rough surface.** Clothes, skin and small details send the power in all
  directions. As in the ray tracer (:mod:`propagon.scattering`) a share ``S^2``
  of the reflected power (``roughness = S``) is scattered with Lambert's law,
  from points that are fixed on the part and have random phases. The highlight
  keeps ``1 - S^2``.

People
------
:func:`pedestrian` walks and runs with the joint angles of ``data/people.json``:
averages of 34 recordings of the Carnegie Mellon motion capture database
between 0.9 and 3.6 m/s, over the phase of the stride and the speed
(``tools/build_people.py``). Sizes follow the US Army survey ANSUR II (2012) for
any body height. Skin has the permittivity that Wu, Rappaport and Collins give
for 28, 60 and 73 GHz from the model of Gabriel (arXiv:1503.05944, Table I).
"""
from __future__ import annotations

import copy
import functools
import json
import os
from dataclasses import dataclass, field

import numpy as np

from .geometry import SPEED_OF_LIGHT

__all__ = ["Shape", "RoundBox", "Ellipsoid", "Rod", "Rods", "Mesh", "Part", "Mover", "mover", "pedestrian", "cyclist", "car", "multirotor",
           "rotor_blade", "skin_permittivity"]

EPS0 = 8.8541878128e-12
G = 9.81


# --------------------------------------------------------------------------- #
# reflection
# --------------------------------------------------------------------------- #
def skin_permittivity(fc: float) -> complex:
    """Relative permittivity of skin: one Debye term and a conductivity fitted to the values
    16.6 - j16.6, 8.0 - j10.9 and 6.8 - j9.3 at 28, 60 and 73 GHz (arXiv:1503.05944, Table I)."""
    w = 2 * np.pi * fc
    return complex(4.100 + 32.863 / (1 + 1j * w * 7.254e-12) + 1.0025 / (1j * w * EPS0))


def _permittivity(material, fc):
    """``None`` for metal, else the complex permittivity."""
    if material is None:
        return None
    if material == "skin":
        return skin_permittivity(fc)
    if callable(material):
        return complex(material(fc))
    if isinstance(material, (int, float, complex)):
        return complex(material)
    from .materials import get_material
    m = get_material(material)
    return None if "metal" in m.name or m.conductivity(fc) > 1e5 else m.permittivity(fc, warn=False)


def _fresnel(eps, c):
    """``(r_s, r_p)`` for the cosine ``c`` of the angle of incidence (metal: -1, 1)."""
    if eps is None:
        return -np.ones_like(c), np.ones_like(c)
    q = np.sqrt(eps - (1 - c ** 2) + 0j)
    return (c - q) / (c + q), (eps * c - q) / (eps * c + q)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def _reflect(eps, n, d1, E):
    """Direction and size of the reflected field on a plane with normal ``n`` for a wave that
    arrives from the direction ``d1`` with the field ``E``."""
    c = np.clip(_dot(n, d1), 0, 1)
    rs, rp = _fresnel(eps, c)
    mirror = -E + 2 * _dot(n, E)[..., None] * n                             # perfect conductor
    s = np.cross(n, d1)
    s2 = _dot(s, s)
    side = _dot(E, s)[..., None] * s / np.maximum(s2, 1e-12)[..., None]
    return rp[..., None] * mirror + (rs + rp)[..., None] * side


# --------------------------------------------------------------------------- #
# shapes
# --------------------------------------------------------------------------- #
class Shape:
    """A rigid shape in its own frame, centred at the origin.

    ``material``: ``None`` (metal), ``"skin"``, any material of
    :mod:`propagon.materials`, a permittivity or a function of the frequency.
    ``roughness``: scattering coefficient ``S`` between 0 (smooth) and 1
    (all power is scattered with Lambert's law). ``loss_db``: extra loss of
    the echo, e.g. for a thin plastic blade that lets most power pass.
    ``cross_db``: how much weaker the scattered field is in the other
    polarization."""

    semi = (0.5, 0.5, 0.5)                                                   # ellipsoid that hides what is behind the shape
    power = (2.0, 2.0)
    opaque = True

    def __init__(self, material=None, roughness: float = 0.0, loss_db: float = 0.0, cross_db: float = 10.0):
        if not 0 <= roughness <= 1:
            raise ValueError("roughness is a scattering coefficient between 0 and 1")
        self.material, self.roughness, self.loss_db, self.cross_db = material, float(roughness), float(loss_db), float(cross_db)

    def glints(self, src, obs, E, fc, cell):
        """Smooth part of the echo: points ``(T, P, 3)`` and the scattered field ``(T, P, 3)`` in
        metres (``|.|^2`` the radar cross section), its phase at the point, for a transmitter at
        ``src (T, 3)``, a receiver at ``obs`` and the incident field direction ``E (T, 3)``."""
        raise NotImplementedError

    def surface(self, spacing: float, rng):
        """``(points, normals, areas)`` spread evenly over the surface."""
        raise NotImplementedError

    def lines(self, m, points: int):
        """Lines that draw the shape: ``[(points (T or 1, N, 3), closed), ...]``; ``m (T, K, 3)`` are the directions
        around the picture, for the outline of a solid body with ``points`` points."""
        raise NotImplementedError

    def mesh(self, n: int = 24):
        """The shape as triangles, to draw it: vertices ``(V, 3)`` and faces ``(F, 3)``, ``n`` corners around."""
        raise NotImplementedError

    def _gain(self):
        return 10 ** (-self.loss_db / 20)


def _strips(rows: int, n: int):
    """Triangles between ``rows`` closed rings of ``n`` points each."""
    i = np.arange((rows - 1) * n).reshape(-1, n)
    j = np.roll(i, -1, 1)
    return np.concatenate([np.stack([i, i + n, j + n], -1), np.stack([i, j + n, j], -1)]).reshape(-1, 3)


def _pnorm(x, y, p, order: int = 2):
    """``(x^p + y^p)^(1/p)`` with its first and, for ``order = 2``, second derivatives, for ``x, y >= 0``."""
    g = np.maximum((x ** p + y ** p) ** (1 / p), 1e-300)
    if order == 0:
        return (g,)
    a, b = x / g, y / g
    ga, gb = a ** (p - 1), b ** (p - 1)
    if order == 1:
        return g, ga, gb
    f = (p - 1) / g
    a2, b2 = np.maximum(a, 1e-9) ** (p - 2), np.maximum(b, 1e-9) ** (p - 2)
    return g, ga, gb, f * a2 * b ** p, f * b2 * a ** p, -f * ga * gb


class RoundBox(Shape):
    """A box with round sides, ``size = (length, width, height)``.

    ``power = (p, q)``: roundness of the horizontal outline ``|x|^p + |y|^p``
    and of the vertical one; 2 is an ellipse, 4 to 8 a box with round edges."""

    def __init__(self, size, power=(4.0, 4.0), **kw):
        super().__init__(**kw)
        self.semi = np.asarray(size, float) / 2
        p = np.broadcast_to(np.asarray(power, float), (2,))
        if np.any(p < 1.5):
            raise ValueError("power must be at least 1.5")
        self.power = tuple(p)

    def gauge(self, x, second=False, slope=False):
        """``g(x)``: 1 on the surface, less inside; with its gradient (``slope``), or its gradient and ``second`` derivatives."""
        u = np.abs(x / self.semi)
        p, q = self.power
        if not second and not slope:
            return _pnorm(_pnorm(u[..., 0], u[..., 1], p, 0)[0], u[..., 2], q, 0)[0]
        s = np.where(x < 0, -1.0, 1.0) / self.semi
        if not second:
            r, ra, rb = _pnorm(u[..., 0], u[..., 1], p, 1)
            g, gr, gc = _pnorm(r, u[..., 2], q, 1)
            return g, np.stack([gr * ra, gr * rb, gc], -1) * s
        r, ra, rb, raa, rbb, rab = _pnorm(u[..., 0], u[..., 1], p)
        g, gr, gc, grr, gcc, grc = _pnorm(r, u[..., 2], q)
        d = np.stack([gr * ra, gr * rb, gc], -1) * s
        H = np.empty(x.shape + (3,))
        H[..., 0, 0] = grr * ra * ra + gr * raa
        H[..., 1, 1] = grr * rb * rb + gr * rbb
        H[..., 2, 2] = gcc
        H[..., 0, 1] = H[..., 1, 0] = grr * ra * rb + gr * rab
        H[..., 0, 2] = H[..., 2, 0] = grc * ra
        H[..., 1, 2] = H[..., 2, 1] = grc * rb
        return g, d, H * s[..., None, :] * s[..., :, None]

    def support(self, m):
        """Point of the surface that lies farthest along the direction ``m (..., 3)``, from the dual exponents."""
        p, q = (k / (k - 1) for k in self.power)
        w = np.abs(m * self.semi)
        r, ra, rb = _pnorm(w[..., 0], w[..., 1], p, 1)
        _, gr, gc = _pnorm(r, w[..., 2], q, 1)
        x = np.where(m < 0, -1.0, 1.0) * self.semi * np.stack([gr * ra, gr * rb, gc], -1)
        return x / self.gauge(x)[..., None]

    def mesh(self, n=24):
        t, z = 2 * np.pi * np.arange(n) / n, np.pi * np.arange(n // 2 + 1) / (n // 2)
        d = np.stack([np.outer(np.sin(z), np.cos(t)), np.outer(np.sin(z), np.sin(t)), np.outer(np.cos(z), np.ones(n))], -1).reshape(-1, 3) * self.semi
        V, F = d / self.gauge(d)[:, None], _strips(n // 2 + 1, n)
        return V, F[np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) > 1e-12]

    def lines(self, m, points):
        x = self.support(m)
        s = np.cumsum(np.linalg.norm(np.diff(x, axis=1, append=x[:, :1]), axis=2), 1)
        i = [np.searchsorted(row, np.arange(points) / points * row[-1]) for row in s]                # evenly along the outline
        return [(np.take_along_axis(x, np.array(i)[..., None], 1), True)]

    def highlight(self, src, obs, steps: int = 12):
        """Point where the path from ``src`` over the surface to ``obs`` is shortest: ``(x, n, d1,
        d2, R1, R2, H)``, ``H (T, 3, 3)`` the second derivatives of its length (1 along ``n``)."""
        def path(x):
            a, b = src - x, obs - x
            R1, R2 = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
            return a, b, R1, R2
        x = self.support(_unit(_unit(src) + _unit(obs) + 1e-12))             # start: farthest point along the half direction
        a, b, R1, R2 = path(x)
        eye = np.eye(3)
        for i in range(steps + 1):
            _, dg, Hg = self.gauge(x, True)
            size = np.linalg.norm(dg, axis=-1)
            n = dg / size[..., None]
            d1, d2 = a / R1[..., None], b / R2[..., None]
            P = eye - n[..., None] * n[..., None, :]
            c2 = _dot(d1 + d2, n)                                            # 2 cos(theta)
            Q = ((eye - d1[..., None] * d1[..., None, :]) / R1[..., None, None]
                 + (eye - d2[..., None] * d2[..., None, :]) / R2[..., None, None])
            H = P @ (Q + (np.maximum(c2, 0) / size)[..., None, None] * Hg) @ P + n[..., None] * n[..., None, :]
            if i == steps:
                break
            t = d1 + d2 - c2[..., None] * n
            if np.abs(t).max(initial=0) < 1e-10:
                break
            d = np.linalg.solve(H, t[..., None])[..., 0]
            step, L = np.ones(len(x)), R1 + R2
            for _ in range(12):                                              # shorter steps where the path would grow
                y = x + step[:, None] * d
                y = y / self.gauge(y)[..., None]
                a, b, r1, r2 = path(y)
                bad = r1 + r2 > L + 1e-12
                if not bad.any():
                    break
                step[bad] *= 0.4
            y = np.where(bad[:, None], x, y)
            x = y
            a, b, R1, R2 = path(x)
        return x, n, d1, d2, R1, R2, H

    def glints(self, src, obs, E, fc, cell):
        x, n, d1, d2, _, _, H = self.highlight(src, obs)
        c = 0.5 * _dot(d1 + d2, n)
        size = 2 * np.sqrt(np.pi) * np.maximum(c, 0) / np.sqrt(np.maximum(np.linalg.det(H), 1e-300))
        size = np.where(self.gauge(src) > 1, size, 0) * np.where(self.gauge(obs) > 1, 1, 0)
        F = _reflect(_permittivity(self.material, fc), n, d1, E) * (size * self._gain())[:, None]
        return x[:, None], F[:, None]

    def surface(self, spacing, rng):
        n = 4000
        i = np.arange(n) + 0.5
        z = 1 - 2 * i / n
        ph = np.pi * (1 + 5 ** 0.5) * i
        v = np.stack([np.sqrt(1 - z ** 2) * np.cos(ph), np.sqrt(1 - z ** 2) * np.sin(ph), z], 1) * self.semi
        x = v / self.gauge(v)[:, None]
        _, dg, _ = self.gauge(x, True)
        nn = _unit(dg)
        # solid angle to area, on the stretched sphere
        r = np.linalg.norm(x, axis=1)
        w = v / self.semi
        stretch = np.prod(self.semi) / np.linalg.norm(w * self.semi, axis=1) ** 3
        dA = 4 * np.pi / n * stretch * r ** 2 / np.maximum(_dot(x / r[:, None], nn), 0.05)
        return _thin(x, nn, dA, spacing, rng)


def _thin(x, n, dA, spacing, rng):
    """Fewer points with the same total area, chosen with a probability that follows the area."""
    m = max(6, int(round(dA.sum() / spacing ** 2)))
    c = np.cumsum(dA) / dA.sum()
    i = np.searchsorted(c, (np.arange(m) + rng.random()) / m).clip(0, len(x) - 1)
    return x[i], n[i], np.full(m, dA.sum() / m)


class Ellipsoid(RoundBox):
    """An ellipsoid with the axes ``size = (length, width, height)``."""

    def __init__(self, size, **kw):
        super().__init__(size, (2.0, 2.0), **kw)


@functools.lru_cache(maxsize=64)
def _cylinder_table(ka: float, eps):
    """Backscatter-side pattern of an infinite cylinder, ``sum_n (e_n) cos(n phi) c_n`` for the
    field along it and across it, on a grid of bistatic angles from 0 (back) to 180 degrees."""
    n = np.arange(0, int(np.ceil(ka + 4.05 * ka ** (1 / 3) + 6)) + 1)
    J, H, dJ, dH = _bessel(n, ka)
    if eps is None:
        cE, cH = J / H, dJ / dH
    else:
        m = np.sqrt(eps)
        r = _log_derivative(n, m * ka)                                      # J'_n / J_n inside
        cE = (m * r * J - dJ) / (m * r * H - dH)
        cH = (r / m * J - dJ) / (r / m * H - dH)
    ph = np.linspace(0, np.pi, 361)
    w = np.where(n == 0, 1.0, 2.0) * (-1.0) ** n
    C = np.cos(np.outer(ph, n)) * w
    return ph, -C @ cE, -C @ cH


def _bessel(n, x):
    """``J_n``, ``H_n^(2)`` and derivatives for integer orders ``n = 0..N`` without SciPy."""
    N = len(n)
    M = int(max(N, x) + 30 + 3 * x ** (1 / 3))
    j = np.zeros(M + 2)
    j[M] = 1e-300
    for k in range(M, 0, -1):                                               # downwards: stable for J
        j[k - 1] = 2 * k / x * j[k] - j[k + 1]
        if abs(j[k - 1]) > 1e250:
            j /= 1e250
    j /= j[0] + 2 * j[2::2].sum()
    # Neumann's series for Y0 and Y1, then upwards
    y = np.zeros(N + 1)
    k = np.arange(1, (M - 1) // 2)
    y[0] = 2 / np.pi * (np.log(x / 2) + 0.5772156649015329) * j[0] - 4 / np.pi * np.sum((-1.0) ** k * j[2 * k] / k)
    k = np.arange(1, (M - 2) // 2)
    y1 = (-2 / (np.pi * x) * j[0] + 2 / np.pi * (np.log(x / 2) + 0.5772156649015329 - 1) * j[1]
          - 2 / np.pi * np.sum((-1.0) ** k * (2 * k + 1) / (k * (k + 1)) * j[2 * k + 1]))
    y[1:2] = y1
    for k in range(1, N):
        y[k + 1] = 2 * k / x * y[k] - y[k - 1]
    J, Y = j[:N], y[:N]
    dJ = np.r_[-j[1], 0.5 * (j[0:N - 1] - j[2:N + 1])] if N > 1 else np.array([-j[1]])
    dY = np.r_[-y[1], 0.5 * (y[0:N - 1] - y[2:N + 1])] if N > 1 else np.array([-y[1]])
    return J, J - 1j * Y, dJ, dJ - 1j * dY


def _log_derivative(n, z):
    """``J'_n(z) / J_n(z)`` for complex ``z``, by the downward recurrence."""
    M = int(max(n[-1], abs(z)) + 30)
    D = 0j
    out = np.zeros(len(n), complex)
    for k in range(M, 0, -1):                                               # D_k -> D_{k-1}
        D = (k - 1) / z - 1 / (D + k / z)
        if k - 1 < len(n):
            out[k - 1] = D
    return out


class Rods(Shape):
    """Round cylinders between the points ``start (N, 3)`` and ``end (N, 3)`` with one ``radius`` of any size:
    spokes, tubes, the arms of a drone.

    Every piece of a rod carries the current of an infinite cylinder. Pieces are
    shorter than the Fresnel zone and radiate with their own distances. Waves
    that run along a thin wire to its end and back are left out."""

    def __init__(self, start, end, radius: float, **kw):
        super().__init__(**kw)
        self.start, self.end = np.atleast_2d(np.asarray(start, float)), np.atleast_2d(np.asarray(end, float))
        self.radius = float(radius)
        self.semi = np.maximum(np.abs(np.r_[self.start, self.end]).max(0), radius)

    def glints(self, src, obs, E, fc, cell):
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        length = np.linalg.norm(self.end - self.start, axis=1)
        far = min(np.linalg.norm(src, axis=1).min(), np.linalg.norm(obs, axis=1).min()) - np.linalg.norm(self.semi)
        n = np.maximum(np.ceil(length / min(0.35 * np.sqrt(2 * np.pi / k * max(far, 0.05)), cell / 2)), 1).astype(int)
        i = np.repeat(np.arange(len(n)), n)
        f = (np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[i]
        z = ((self.end - self.start) / length[:, None])[i]                   # axis of every piece
        x = self.start[i] + f[:, None] * (self.end - self.start)[i]
        dz = (length / n)[i]
        d1, d2 = _unit(src[:, None] - x), _unit(obs[:, None] - x)
        c1, c2 = _dot(d1, z), _dot(d2, z)
        t1, t2 = c1[..., None] * d1 - z, c2[..., None] * d2 - z              # theta directions around the axis
        s1, s2 = np.maximum(np.linalg.norm(t1, axis=-1), 1e-6), np.maximum(np.linalg.norm(t2, axis=-1), 1e-6)
        t1, t2 = t1 / s1[..., None], t2 / s2[..., None]
        p1, p2 = np.cross(d1, t1), np.cross(d2, t2)                          # along phi, up to the same sign
        b = np.arccos(np.clip((_dot(d1, d2) - c1 * c2) / (s1 * s2), -1, 1))
        s = np.sqrt(s1 * s2)
        ka = max(float(f"{k * self.radius * np.median(s):.4g}"), 1e-3)
        ph, fE, fH = _cylinder_table(ka, _permittivity(self.material, fc))
        pick = lambda f: np.interp(b, ph, f.real) + 1j * np.interp(b, ph, f.imag)                      # noqa: E731
        size = 2j / np.sqrt(np.pi) * dz * np.sinc(0.5 * k * dz * (c1 + c2) / np.pi) * s * self._gain()
        E = E[:, None]
        F = (_dot(E, t1) * pick(fE) * size)[..., None] * t2 - (_dot(E, p1) * pick(fH) * size)[..., None] * p2
        return np.broadcast_to(x, (len(src),) + x.shape).copy(), F

    def surface(self, spacing, rng):
        length = np.linalg.norm(self.end - self.start, axis=1)
        area = 2 * np.pi * self.radius * length.sum()
        m = max(6, int(area / spacing ** 2))
        i = rng.choice(len(length), m, p=length / length.sum())
        z = ((self.end - self.start) / length[:, None])[i]
        q = np.where(np.abs(z[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
        x = _unit(np.cross(q, z))
        ph = 2 * np.pi * rng.random((m, 1))
        n = np.cos(ph) * x + np.sin(ph) * np.cross(z, x)
        return self.start[i] + rng.random((m, 1)) * (self.end - self.start)[i] + self.radius * n, n, np.full(m, area / m)

    def mesh(self, n=24):
        m = max(4, n // 4)
        z = _unit(self.end - self.start)
        x = _unit(np.cross(np.where(np.abs(z[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]), z))
        t = 2 * np.pi * np.arange(m) / m
        ring = self.radius * (np.cos(t)[:, None] * x[:, None] + np.sin(t)[:, None] * np.cross(z, x)[:, None])
        V = np.concatenate([self.end[:, None] + ring, self.start[:, None] + ring], 1).reshape(-1, 3)
        return V, (_strips(2, m) + 2 * m * np.arange(len(z))[:, None, None]).reshape(-1, 3)

    def lines(self, m, points):
        return [(np.stack([a, b])[None], False) for a, b in zip(self.start, self.end)]


class Rod(Rods):
    """One round cylinder along z, centred at the origin."""

    def __init__(self, length: float, radius: float, **kw):
        super().__init__([[0, 0, -length / 2]], [[0, 0, length / 2]], radius, **kw)


class Mesh(Shape):
    """Flat triangles (blades, plates, any model): physical optics, with the waves from the edges for metal."""

    def __init__(self, vertices, faces, edges: bool = True, two_sided: bool = True, **kw):
        super().__init__(**kw)
        self.vertices, self.faces = np.asarray(vertices, float).reshape(-1, 3), np.asarray(faces, int).reshape(-1, 3)
        self.edges, self.two_sided = bool(edges), bool(two_sided)
        lo, hi = self.vertices.min(0), self.vertices.max(0)
        self.semi = np.maximum((hi - lo) / 2, 1e-4)
        self.centre = (hi + lo) / 2
        self.opaque = float(self.semi.min()) > 0.02

    def glints(self, src, obs, E, fc, cell):
        from .fullwave.edges import edge_fields, wedges
        from .radar import _basis, rcs
        T = self.vertices[self.faces]
        ax = int(np.argmax(np.ptp(T.reshape(-1, 3), axis=0)))
        c = T.mean(1)[:, ax]
        lam = SPEED_OF_LIGHT / fc
        R = min(np.linalg.norm(src - self.centre, axis=1).min(), np.linalg.norm(obs - self.centre, axis=1).min())
        span = np.ptp(T[..., ax])
        n = int(np.ceil(span / min(cell / 2, 0.5 * np.sqrt(lam * max(R, 0.05)), span)))
        group = np.clip(((c - T[..., ax].min()) / span * n).astype(int), 0, n - 1)
        eps, m = _permittivity(self.material, fc), None
        if eps is not None:
            from .materials import Material
            m = Material("mover", eps.real, 0.0, -eps.imag * 2 * np.pi * fc * 8.8541878128e-12, 0.0)
        w = wedges(T, 28.0) if self.edges and eps is None else None
        pts, out = [], []
        for g in np.unique(group):
            t = T[group == g]
            ref = 0.5 * (t.reshape(-1, 3).min(0) + t.reshape(-1, 3).max(0))
            ki, ks = -_unit(src - ref), _unit(obs - ref)
            S = rcs(t, fc, ki, ks, two_sided=self.two_sided, reference=ref, chunk=max(64, 40000 // len(t)), material=m)
            if w is not None:
                mid = 0.5 * (w.a + w.b)[:, ax]
                sel = np.clip(((mid - T[..., ax].min()) / span * n).astype(int), 0, n - 1) == g
                if sel.any():
                    part = type(w)(*(getattr(w, q)[sel] for q in ("a", "b", "x", "n", "N", "solid")))
                    S = S + edge_fields(part, fc, ki, ks, ref, None, None, None, chunk=max(64, 40000 // len(part)))
            B1, B2 = _basis(-ki), _basis(ks)
            f = np.einsum("tpi,ti->tp", B1, E)
            out.append(np.einsum("tsp,tp,tsi->ti", S, f, B2) * self._gain())
            pts.append(np.broadcast_to(ref, (len(src), 3)))
        return np.stack(pts, 1), np.stack(out, 1)

    def surface(self, spacing, rng):
        T = self.vertices[self.faces]
        cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        A = 0.5 * np.linalg.norm(cr, axis=1)
        m = max(6, int(round(A.sum() / spacing ** 2)))
        i = rng.choice(len(T), m, p=A / A.sum())
        u, v = rng.random((2, m))
        f = u + v > 1
        u[f], v[f] = 1 - u[f], 1 - v[f]
        x = T[i, 0] + u[:, None] * (T[i, 1] - T[i, 0]) + v[:, None] * (T[i, 2] - T[i, 0])
        n = _unit(cr)[i]
        if self.two_sided:
            n = n * rng.choice([-1.0, 1.0], m)[:, None]
        return x, n, np.full(m, A.sum() / m * (2 if self.two_sided else 1))

    def mesh(self, n=24):
        return self.vertices, self.faces

    def lines(self, m, points):
        """The border of every sheet, or the sharp edges of a closed body."""
        e = np.concatenate([self.faces[:, [i, (i + 1) % 3]] for i in range(3)])
        _, first, n = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
        after = {int(a): int(b) for a, b in e[first[n == 1]]}
        if not after:
            from .fullwave.edges import wedges
            w = wedges(self.vertices[self.faces], 28.0)
            return [(np.stack([a, b])[None], False) for a, b in zip(w.a, w.b)]
        out = []
        while after:
            a, loop = next(iter(after)), []
            while a in after:
                loop.append(a)
                a = after.pop(a)
            out.append((self.vertices[loop][None], True))
        return out


# --------------------------------------------------------------------------- #
# parts and movers
# --------------------------------------------------------------------------- #
@dataclass
class Part:
    """One rigid part of a :class:`Mover`: ``pose(t)`` gives its rotation ``(T, 3, 3)`` and centre
    ``(T, 3)`` in the frame of the mover (x forward, y left, z up). ``hides=False``: other parts
    are seen through it."""

    name: str
    shape: Shape
    pose: object
    hides: bool = True


def _turn(axis, angle):
    """Rotation matrices ``(T, 3, 3)`` about x, y or z."""
    c, s = np.cos(angle), np.sin(angle)
    i = "xyz".index(axis)
    j, k = (i + 1) % 3, (i + 2) % 3
    R = np.zeros(np.shape(angle) + (3, 3))
    R[..., i, i] = 1
    R[..., j, j] = R[..., k, k] = c
    R[..., k, j], R[..., j, k] = s, -s
    return R


def fixed(position, rotation=None):
    """Pose of a part that does not move in the frame of its mover."""
    p, R = np.asarray(position, float), np.eye(3) if rotation is None else np.asarray(rotation, float)
    return lambda t: (np.broadcast_to(R, (len(t), 3, 3)), np.broadcast_to(p, (len(t), 3)))


@dataclass
class Mover:
    """A moving body: ``parts`` in a frame (x forward, y left, z up, origin on the ground or at the
    centre) that follows the track.

    ``position``, ``velocity`` and ``heading`` (degrees, 0 along x, 90 along y)
    at time 0; or ``track = (times, points (N, 3))`` for any way through the
    scene, heading along it. ``joints(t)``: shoulders, elbows, hips of a person."""

    name: str
    parts: list
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    heading: float = 0.0
    track: tuple | None = None
    info: dict = field(default_factory=dict)
    joints: object = field(default=None, repr=False)

    def __post_init__(self):
        self.position, self.velocity = np.asarray(self.position, float), np.asarray(self.velocity, float)
        if self.track is not None:
            t, p = np.asarray(self.track[0], float), np.atleast_2d(np.asarray(self.track[1], float))
            self.track = (t, p)
            self._slope = np.gradient(p, t, axis=0)

    def frame(self, t):
        """Rotation ``(T, 3, 3)`` and origin ``(T, 3)`` of the mover's frame at the times ``t`` (s)."""
        t = np.atleast_1d(np.asarray(t, float))
        if self.track is None:
            a = np.full(len(t), np.radians(self.heading))
            return _turn("z", a), self.position + t[:, None] * self.velocity
        tt, p = self.track
        at = lambda y: np.stack([np.interp(t, tt, y[:, i]) for i in range(3)], 1)                       # noqa: E731
        # cubic between the points of the track: speed is continuous
        i = np.clip(np.searchsorted(tt, t, side="right") - 1, 0, len(tt) - 2)
        h = tt[i + 1] - tt[i]
        u = np.clip((t - tt[i]) / h, 0, 1)[:, None]
        h = h[:, None]
        x = ((1 + 2 * u) * (1 - u) ** 2 * p[i] + u * (1 - u) ** 2 * h * self._slope[i]
             + u ** 2 * (3 - 2 * u) * p[i + 1] + u ** 2 * (u - 1) * h * self._slope[i + 1])
        v = at(self._slope)
        a = np.where(np.hypot(v[:, 0], v[:, 1]) > 1e-6, np.arctan2(v[:, 1], v[:, 0]), np.radians(self.heading))
        return _turn("z", a), x

    def poses(self, t, only=None):
        """``[(R (T, 3, 3), centre (T, 3)), ...]`` of all parts in the scene, or of the parts with the numbers ``only``."""
        t = np.atleast_1d(np.asarray(t, float))
        R, x = self.frame(t)
        out = []
        for part in self.parts if only is None else [self.parts[i] for i in only]:
            r, c = part.pose(t)
            out.append((R @ r, x + np.einsum("tij,tj->ti", R, c)))
        return out

    def centre(self, t):
        """Middle of all parts ``(T, 3)``."""
        return np.mean([p for _, p in self.poses(t)], axis=0)

    def lines(self, t, look=(0.0, 1.0, 0.0), points: int = 24):
        """Lines that draw the body at the times ``t``, seen along the direction ``look``: a list of ``(part, x (T, N, 3),
        v (T, N, 3), closed)`` with the points of a line and their velocities in the scene."""
        t = np.atleast_1d(np.asarray(t, float))
        look = _unit(np.asarray(look, float))
        e1 = _unit(np.cross(look, [0, 0, 1.0] if abs(look[2]) < 0.9 else [1.0, 0, 0]))
        a = 2 * np.pi * np.arange(10 * points) / (10 * points)
        m = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * np.cross(e1, look)
        dt, out = 1e-6, []
        for part, (R, c), (R2, c2) in zip(self.parts, self.poses(t), self.poses(t + dt)):
            for x, closed in part.shape.lines(np.einsum("tji,kj->tki", R, m), points):
                x = np.broadcast_to(x, (len(t),) + x.shape[1:])
                y = np.einsum("tij,tkj->tki", R, x) + c[:, None]
                out.append((part.name, y, (np.einsum("tij,tkj->tki", R2, x) + c2[:, None] - y) / dt, closed))
        return out

    def mesh(self, t: float = 0.0, n: int = 24):
        """All parts at the time ``t`` as triangles in the scene: vertices ``(V, 3)`` and faces ``(F, 3)``."""
        V, F, m = [], [], 0
        for part, (R, c) in zip(self.parts, self.poses(np.array([t], float))):
            v, f = part.shape.mesh(n)
            V.append(v @ R[0].T + c[0])
            F.append(f + m)
            m += len(v)
        return np.concatenate(V), np.concatenate(F)

    def scale_echo(self, db: float, parts: str = "") -> "Mover":
        """A copy whose echo is ``db`` stronger, for instance to reach a measured cross section: all parts, or
        those with ``parts`` in their name."""
        out = copy.copy(self)
        out.parts = []
        for p in self.parts:
            if parts in p.name:
                shape = copy.copy(p.shape)
                shape.loss_db -= db
                p = Part(p.name, shape, p.pose, p.hides)
            out.parts.append(p)
        return out


def mover(shape: Shape, position=(0, 0, 0), velocity=(0, 0, 0), heading: float = 0.0, spin=(0, 0, 0), name="body",
          track=None) -> Mover:
    """One rigid shape that moves and turns: ``spin`` in turns per second about its own x, y and z axes
    (one of them)."""
    spin = np.asarray(spin, float)
    if np.count_nonzero(spin) > 1:
        raise ValueError("spin about one axis; build other motions with Part and Mover")
    ax = "xyz"[int(np.argmax(np.abs(spin)))]
    w = 2 * np.pi * spin["xyz".index(ax)]
    pose = lambda t: (_turn(ax, w * t), np.zeros((len(t), 3)))                                          # noqa: E731
    return Mover(name, [Part(name, shape, pose)], position, velocity, heading, track)


# --------------------------------------------------------------------------- #
# people
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=1)
def _people():
    with open(os.path.join(os.path.dirname(__file__), "data", "people.json"), encoding="utf-8") as f:
        return json.load(f)


def _outline_power(a, b, around):
    """Exponent ``p`` for which the outline ``|x/a|^p + |y/b|^p = 1`` has the length ``around``."""
    ph = np.linspace(0, 2 * np.pi, 721)
    c, s = np.cos(ph), np.sin(ph)

    def length(p):
        r = (np.abs(c) ** p + np.abs(s) ** p) ** (-1 / p)
        return np.sum(np.hypot(np.diff(a * r * c), np.diff(b * r * s)))
    lo, hi = 2.0, 12.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if length(mid) < around else (lo, mid)
    return 0.5 * (lo + hi)


class _Gait:
    """Joint positions and directions of a person over the phase of the stride."""

    def __init__(self, speed, height, style=None):
        d = _people()
        b = d["body"]
        self.h = float(height)
        self.leg = (b["trochanterionheight"] - b["lateralmalleolusheight"]) * height
        u = abs(speed) / np.sqrt(G * self.leg)
        self.style = style or ("run" if u > 0.8 else "walk")
        g = d[self.style]
        lo, hi = g["froude"]
        v = np.clip(u, lo, hi)
        self.c = {n: np.array(c[0]) + (v - g["froude0"]) * np.array(c[1]) for n, c in g["angles"].items()}
        # slower than the recordings: smaller steps, down to standing still
        self.small = float(min(1.0, u / lo))
        a, e = g["rate"]
        self.rate = a * max(u, 1e-9) ** e * np.sqrt(G / self.leg) if u > 1e-6 else 0.0          # strides per second
        self.b, self.half = b, d["hip_half_width"] * self.leg
        s = lambda n: b[n] * height                                                                # noqa: E731
        self.thigh, self.shank = (s("trochanterionheight") - s("lateralfemoralepicondyleheight"),
                                  s("lateralfemoralepicondyleheight") - s("lateralmalleolusheight"))
        self.trunk = s("acromialheight") - s("trochanterionheight")
        self.arm, self.fore = s("acromionradialelength"), s("radialestylionlength") + 0.5 * s("handlength")
        self.shoulder = 0.5 * s("biacromialbreadth")
        ph = np.linspace(0, 2 * np.pi, 121)
        self.lift = 0.0
        low = np.minimum(self.joints(ph)["sole", 1], self.joints(ph)["sole", -1])
        self.lift = -float(low.min()) if self.style == "run" else -float(np.median(low))

    def angle(self, n, ph):
        c = self.c[n]
        k = np.arange(1, len(c) // 2 + 1)
        x = np.asarray(ph)[..., None] * k
        return c[0] * (self.small if n not in ("pelvis_up",) else 1.0) + self.small * (np.cos(x) @ c[1::2] + np.sin(x) @ c[2::2])

    def joints(self, ph):
        """Points ``(T, 3)`` and rotations of the body, x forward from the mean position."""
        L, out = self.leg, {}
        out["pelvis"] = p = np.stack([self.angle("pelvis_ahead", ph) * L, self.angle("pelvis_side", ph) * L,
                                      self.angle("pelvis_up", ph) * L + self.lift], -1)
        ht, st = self.angle("hips_turn", ph), self.angle("shoulders_turn", ph)
        ts, tl = self.angle("trunk", ph), self.angle("trunk_side", ph)
        up = _unit(np.stack([np.sin(ts), np.sin(tl), np.cos(ts) * np.cos(tl)], -1))
        out["up"], out["hips_turn"], out["shoulders_turn"] = up, ht, st
        out["neck"] = p + up * self.trunk
        for side in (1, -1):
            q = ph if side == 1 else ph + np.pi
            along = lambda n: _down(self.angle(n, q), side * self.angle(n + "_side", q))               # noqa: B023, E731
            hip = p + side * self.half * np.stack([-np.sin(ht), np.cos(ht), 0 * ht], -1)
            knee = hip + self.thigh * along("thigh")
            ankle = knee + self.shank * along("shank")
            sh = out["neck"] + side * self.shoulder * np.stack([-np.sin(st), np.cos(st), 0 * st], -1)
            el = sh + self.arm * along("upper_arm")
            wr = el + self.fore * along("forearm")
            f = self.angle("foot", q)
            out["foot", side] = (ankle, f)
            toe = ankle + _foot(f, 0.75 * self.b["footlength"] * self.h, -self.b["lateralmalleolusheight"] * self.h)
            heel = ankle + _foot(f, -0.25 * self.b["footlength"] * self.h, -self.b["lateralmalleolusheight"] * self.h)
            out["sole", side] = np.minimum(toe[..., 2], heel[..., 2])
            for n, v in (("hip", hip), ("knee", knee), ("ankle", ankle), ("shoulder", sh), ("elbow", el), ("wrist", wr)):
                out[n, side] = v
        return out


def _down(s, side):
    """Unit vector that hangs down for ``s = 0`` and points forward for ``s = 90`` degrees."""
    c = np.cos(side)
    return np.stack([np.sin(s) * c, np.sin(side), -np.cos(s) * c], -1)


def _foot(pitch, ahead, up):
    """A point of the foot, ``ahead`` and ``up`` from the ankle, for a foot turned by ``pitch`` (toes up positive)."""
    c, s = np.cos(pitch), np.sin(pitch)
    return np.stack([ahead * c - up * s, 0 * c, ahead * s + up * c], -1)


def _between(a, b, turn=None):
    """Pose of a part whose z axis runs from ``b`` up to ``a``, centre in the middle."""
    z = _unit(a - b)
    y = np.broadcast_to(np.array([0, 1.0, 0]), z.shape) if turn is None else np.stack([-np.sin(turn), np.cos(turn), 0 * turn], -1)
    x = _unit(np.cross(y, z))
    return np.stack([x, np.cross(z, x), z], -1), 0.5 * (a + b)


def _body_shapes(h, rough, material="skin"):
    b = _people()["body"]
    s = lambda n: b[n] * h                                                                          # noqa: E731
    kw = dict(material=material, roughness=rough)
    r = lambda c1, c2: 2 / np.pi * (s(c1) + s(c2)) / (2 * np.pi)                                    # noqa: E731  same shadow as the cone
    pw = lambda x, y, c: (_outline_power(s(x) / 2, s(y) / 2, s(c)), 2.5)                            # noqa: E731
    top, rib, hip, crotch = s("suprasternaleheight"), s("tenthribheight"), s("iliocristaleheight"), s("crotchheight")
    thigh, shank = s("trochanterionheight") - s("lateralfemoralepicondyleheight"), s("lateralfemoralepicondyleheight") - s("lateralmalleolusheight")
    face = s("mentonsellionlength") + s("sittingheight") - s("eyeheightsitting")
    return dict(
        chest=(RoundBox((s("chestdepth"), s("chestbreadth"), 1.15 * (top - rib)), pw("chestdepth", "chestbreadth", "chestcircumference"), **kw),
               0.5 * (top + rib)),
        waist=(RoundBox((s("waistdepth"), s("waistbreadth"), 1.6 * (rib + 0.5 * (top - rib) - hip)),
                        pw("waistdepth", "waistbreadth", "waistcircumference"), **kw), 0.5 * (rib + hip)),
        pelvis=(RoundBox((s("buttockdepth"), s("hipbreadth"), 1.3 * (hip - crotch)), pw("buttockdepth", "hipbreadth", "buttockcircumference"), **kw),
                0.5 * (hip + crotch)),
        head=(Ellipsoid((s("headlength"), s("headbreadth"), face), **kw), h - 0.5 * face),
        neck=(Ellipsoid((s("neckcircumference") / np.pi,) * 2 + (0.09 * h,), **kw), s("cervicaleheight")),
        thigh=Ellipsoid((2 * r("thighcircumference", "lowerthighcircumference"),) * 2 + (1.08 * thigh,), **kw),
        shank=Ellipsoid((2 * r("calfcircumference", "anklecircumference"),) * 2 + (1.05 * shank,), **kw),
        foot=RoundBox((s("footlength"), s("footbreadthhorizontal"), s("lateralmalleolusheight")), (2.5, 2.5), **kw),
        upper_arm=Ellipsoid((2 * r("bicepscircumferenceflexed", "forearmcircumferenceflexed"),) * 2 + (1.08 * s("acromionradialelength"),), **kw),
        forearm=Ellipsoid((2 * r("forearmcircumferenceflexed", "wristcircumference"),) * 2 + (s("radialestylionlength") + 0.8 * s("handlength"),), **kw))


def _trunk_parts(shapes, frame, trochanter, h):
    """Chest, waist, pelvis, head and neck on a line from the hips upwards. ``frame(t)`` gives the hip centre,
    the upward direction and the turns of hips and shoulders."""
    parts = []
    for n, share in (("pelvis", 0.0), ("waist", 0.5), ("chest", 1.0), ("neck", 1.0), ("head", 0.3)):
        shape, z = shapes[n]

        def pose(t, z=z, share=share, n=n):
            p, up, hips, sh = frame(t)
            turn = (1 - share) * hips + share * sh
            y = np.stack([-np.sin(turn), np.cos(turn), 0 * turn], -1)
            zz = up if n not in ("head",) else _unit(up + [0, 0, 1.0])
            x = _unit(np.cross(y, zz))
            c = p + up * (z - trochanter)
            return np.stack([x, np.cross(zz, x), zz], -1), c
        parts.append(Part(n, shape, pose))
    return parts


def pedestrian(speed: float = 1.4, height: float = 1.69, position=(0, 0, 0), heading: float = 0.0, track=None, phase: float = 0.0,
               style: str | None = None, roughness: float = 1.0, name: str = "pedestrian") -> Mover:
    """A person who walks or runs at ``speed`` (m/s), 15 parts.

    ``height`` of the body in metres; ``heading`` in degrees; ``track = (times,
    points)`` for another way than a straight line (steps then follow the
    speed along it). ``phase``: where in the stride the person starts (0 to
    1). ``style``: ``"walk"`` or ``"run"``; by default people run above
    ``0.8 sqrt(g leg)``, about 2.3 m/s. ``roughness``: see :class:`Shape`;
    clothes scatter the whole echo (1)."""
    if not 0.5 < height < 2.5:
        raise ValueError("height is the body height in metres")
    v = np.radians(heading)
    if track is not None:
        t0, p0 = np.asarray(track[0], float), np.atleast_2d(np.asarray(track[1], float))
        way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p0[:, :2], axis=0), axis=1))]
        local = np.gradient(way, t0)
        speed = float(np.median(local[local > 0.3 * local.max()])) if way[-1] > 0 else 0.0
    g = _Gait(speed, height, style)

    def ph(t):
        if track is None or speed == 0:
            return 2 * np.pi * (g.rate * t + phase)
        # strides per metre stay those of the usual speed; slower or faster: rate ~ speed^b
        b = _people()[g.style]["rate"][1]
        rate = g.rate * (np.maximum(local, 0) / speed) ** b * (local > 0.05)
        turns = np.r_[0, np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t0))]
        return 2 * np.pi * (np.interp(t, t0, turns) + phase)

    memo = {}

    def J(t):
        key = (len(t), float(t[0]), float(t[-1]))
        if key not in memo:
            memo.clear()
            memo[key] = g.joints(ph(t))
        return memo[key]

    shapes = _body_shapes(height, roughness)
    b = g.b
    parts = _trunk_parts(shapes, lambda t: (J(t)["pelvis"], J(t)["up"], J(t)["hips_turn"], J(t)["shoulders_turn"]),
                         b["trochanterionheight"] * height, height)
    for side, sn in ((1, "left"), (-1, "right")):
        for n, a, e in (("thigh", "hip", "knee"), ("shank", "knee", "ankle"), ("upper_arm", "shoulder", "elbow"),
                        ("forearm", "elbow", "wrist")):
            parts.append(Part(f"{sn} {n.replace('_', ' ')}", shapes[n],
                              lambda t, a=a, e=e, side=side: _between(J(t)[a, side], J(t)[e, side])))

        def foot(t, side=side):
            ankle, f = J(t)["foot", side]
            return _turn("y", -f), ankle + _foot(f, 0.25 * b["footlength"] * height, -0.5 * b["lateralmalleolusheight"] * height)
        parts.append(Part(f"{sn} foot", shapes["foot"], foot))
    vel = (speed * np.cos(v), speed * np.sin(v), 0.0)
    return Mover(name, parts, position, vel, heading, track, dict(kind="pedestrian", speed=speed, style=g.style, strides_per_second=g.rate,
                                                                  height=height), J)


# --------------------------------------------------------------------------- #
# wheels, bicycles, cars
# --------------------------------------------------------------------------- #
def _circle(radius, n, first=0.0):
    a = first + 2 * np.pi * np.arange(n + 1) / n
    return radius * np.stack([np.cos(a), 0 * a, np.sin(a)], 1)


def _rolling(name, shape, centre, radius, speed):
    """A part that turns with a wheel that rolls at ``speed`` without slipping (axis y, forward x)."""
    c = np.asarray(centre, float)
    return Part(name, shape, lambda t: (_turn("y", speed * t / radius), np.broadcast_to(c, (len(t), 3))), hides=False)


def cyclist(speed: float = 5.0, height: float = 1.69, position=(0, 0, 0), heading: float = 0.0, track=None, cadence: float | None = None,
            spokes: int = 32, roughness: float = 1.0, name: str = "cyclist") -> Mover:
    """A person on a bicycle: turning wheels with spokes, legs that pedal, and the frame.

    ``cadence``: turns of the pedals per second (default one turn every 5 m,
    a usual gear)."""
    v = np.radians(heading)
    R, base, crank, bb = 0.34, 1.02, 0.17, 0.28                              # wheel radius, wheelbase, crank, height of the crank axis
    cad = abs(speed) / 5.0 if cadence is None else float(cadence)
    b = _people()["body"]
    s = lambda n: b[n] * height                                                                      # noqa: E731
    shapes = _body_shapes(height, roughness)
    thigh, shank = s("trochanterionheight") - s("lateralfemoralepicondyleheight"), s("lateralfemoralepicondyleheight") - s("lateralmalleolusheight")
    axis = np.array([-0.08, 0.0, bb])                                       # crank axis, x from the middle of the bicycle
    ank = s("lateralmalleolusheight")
    reach = 0.96 * (thigh + shank)                                           # leg nearly straight at the lowest point of the pedal
    hip = axis + np.array([-0.29, 0, 0.957]) * (reach + ank - crank)
    half = _people()["hip_half_width"] * (thigh + shank)
    lean = np.radians(35.0)
    up = np.array([np.sin(lean), 0, np.cos(lean)])
    trunk = s("acromialheight") - s("trochanterionheight")
    neck = hip + up * trunk
    bar = np.array([0.40, 0.0, 0.98 if height > 1.5 else 0.9])

    def leg(t, side):
        a = 2 * np.pi * cad * t + (0 if side == 1 else np.pi)
        pedal = axis + crank * np.stack([np.sin(a), 0 * a, np.cos(a)], -1) + [0, side * 0.12, 0]
        ankle = pedal + [-0.06, 0, ank]
        h = hip + [0, side * half, 0]
        d = ankle - h
        D = np.linalg.norm(d, axis=-1)
        c = np.clip((thigh ** 2 + D ** 2 - shank ** 2) / (2 * thigh * D), -1, 1)
        u = d / D[:, None]
        w = _unit(np.cross(np.broadcast_to([0, -1.0, 0], u.shape), u))
        w = np.where(w[:, :1] < 0, -w, w)                                    # knees point forward
        knee = h + thigh * (c[:, None] * u + np.sqrt(1 - c ** 2)[:, None] * w)
        return np.broadcast_to(h, knee.shape), knee, ankle

    still = lambda t: (np.broadcast_to(hip, (len(t), 3)), np.broadcast_to(up, (len(t), 3)), 0 * t, 0 * t)     # noqa: E731
    parts = _trunk_parts(shapes, still, s("trochanterionheight"), height)
    for side, sn in ((1, "left"), (-1, "right")):
        parts.append(Part(f"{sn} thigh", shapes["thigh"], lambda t, q=side: _between(*leg(t, q)[:2])))
        parts.append(Part(f"{sn} shank", shapes["shank"], lambda t, q=side: _between(*leg(t, q)[1:])))
        parts.append(Part(f"{sn} foot", shapes["foot"], lambda t, q=side: (np.broadcast_to(np.eye(3), (len(t), 3, 3)),
                                                                        leg(t, q)[2] + [0.25 * s("footlength"), 0, -0.5 * ank])))
        sh = neck + [0, side * 0.5 * s("biacromialbreadth"), 0]
        hand = bar + [0, side * 0.24, 0]
        arm, fore = s("acromionradialelength"), s("radialestylionlength") + 0.5 * s("handlength")
        d = hand - sh
        D = min(np.linalg.norm(d), 0.999 * (arm + fore))
        u = d / np.linalg.norm(d)
        c = (arm ** 2 + D ** 2 - fore ** 2) / (2 * arm * D)
        w = np.cross([0, side * 1.0, 0], u)
        w = w / np.linalg.norm(w) * (1 if np.cross([0, side * 1.0, 0], u)[2] < 0 else -1)
        el = sh + arm * (c * u + np.sqrt(max(1 - c ** 2, 0)) * w)
        for n, p, q in (("upper_arm", sh, el), ("forearm", el, sh + D * u)):
            Rp, cp = _between(p[None], q[None])
            parts.append(Part(f"{sn} {n.replace('_', ' ')}", shapes[n], fixed(cp[0], Rp[0])))
    # frame: seat tube, top tube, down tube, fork, chain stay
    seat, head = axis + 0.52 * np.array([-0.29, 0, 0.957]), np.array([0.36, 0, 0.86])
    rear, front = np.array([-base / 2, 0, R]), np.array([base / 2, 0, R])
    for n, p, q, r in (("seat tube", axis, hip - [0, 0, 0.1], 0.015), ("top tube", seat, head, 0.016), ("down tube", axis, head, 0.02),
                       ("fork", head, front, 0.015), ("stay", axis, rear, 0.012), ("handlebar", bar - [0, 0.28, 0], bar + [0, 0.28, 0], 0.012)):
        d = np.asarray(q, float) - p
        z = d / np.linalg.norm(d)
        x = np.cross([0, 1.0, 0] if abs(z[1]) < 0.9 else [1.0, 0, 0], z)
        x /= np.linalg.norm(x)
        parts.append(Part(n, Rod(np.linalg.norm(d), r), fixed(0.5 * (np.asarray(p, float) + q), np.stack([x, np.cross(z, x), z], -1)),
                          hides=False))
    ring, hub = _circle(R - 0.03, 32), _circle(0.02, spokes)
    for n, c in (("rear wheel", rear), ("front wheel", front)):
        parts.append(_rolling(n + " rim", Rods(ring[:-1], ring[1:], 0.01), c, R, speed))
        parts.append(_rolling(n + " spokes", Rods(hub[:-1], _circle(R - 0.03, spokes)[:-1], 0.001), c, R, speed))
    return Mover(name, parts, position, (speed * np.cos(v), speed * np.sin(v), 0), heading, track,
                 dict(kind="cyclist", speed=speed, cadence=cad))


def car(speed: float = 10.0, position=(0, 0, 0), heading: float = 0.0, size=(4.5, 1.8, 1.45), track=None, spokes: int = 5,
        roughness: float = 0.2, name: str = "car") -> Mover:
    """A car: a rounded body and cabin, mirrors, number plates, and four rolling wheels with rims."""
    L, W, H = size
    v = np.radians(heading)
    kw = dict(roughness=roughness)
    parts = [Part("body", RoundBox((L, W, 0.42 * H), (6.0, 3.0), **kw), fixed((0, 0, 0.18 * H + 0.21 * H))),
             Part("hood", RoundBox((0.94 * L, 0.92 * W, 0.30 * H), (5.0, 2.5), **kw), fixed((0, 0, 0.56 * H))),
             Part("cabin", RoundBox((0.55 * L, 0.80 * W, 0.52 * H), (4.0, 2.5), **kw), fixed((-0.04 * L, 0, 0.74 * H)))]
    for s in (1, -1):
        parts.append(Part("mirror", Ellipsoid((0.12, 0.2, 0.14), **kw), fixed((0.14 * L, s * (W / 2 + 0.08), 0.68 * H))))
        w, h = 0.52, 0.11
        x = s * (L / 2 + 0.005)
        V = np.array([[0, -w / 2, -h / 2], [0, w / 2, -h / 2], [0, w / 2, h / 2], [0, -w / 2, h / 2]])
        nx = _grid_plate(V, 6, 2)
        parts.append(Part("number plate", Mesh(*nx, edges=False), fixed((x, 0, 0.32 * H), _turn("y", np.array(-s * np.radians(5.0)))), hides=False))
    R, rim = 0.32, 0.21
    for ax, xc in (("front", 0.30 * L), ("rear", -0.30 * L)):
        for s, sn in ((1, "left"), (-1, "right")):
            c = (xc, s * (W / 2 - 0.11), R)
            V, F, o = [], [], s * np.array([0, 0.09, 0])
            for i in range(spokes):                                          # flat spokes, 45 mm wide
                a = 2 * np.pi * i / spokes
                d, q = np.array([np.cos(a), 0, np.sin(a)]), 0.022 * np.array([-np.sin(a), 0, np.cos(a)])
                x, f = _grid_plate(np.array([0.03 * d - q, 0.03 * d + q, rim * d + q + 0.35 * o, rim * d - q + 0.35 * o]) + 0.8 * o, 2, 6)
                F.append(f + sum(map(len, V)))
                V.append(x)
            ring = _circle(rim, 16) + [0, s * 0.1, 0]
            parts.append(_rolling(f"{ax} {sn} spokes", Mesh(np.concatenate(V), np.concatenate(F), edges=False, roughness=0.5), c, R, speed))
            parts.append(_rolling(f"{ax} {sn} rim", Rods(ring[:-1], ring[1:], 0.006, roughness=0.5), c, R, speed))
            # the tyre itself: black rubber, its outline does not change when it turns
            parts.append(Part(f"{ax} {sn} tyre", RoundBox((2 * R, 0.2, 2 * R), (2.0, 2.0), material=4.0 - 0.4j, roughness=0.9),
                              fixed((xc, s * (W / 2 - 0.12), R)), hides=False))
    return Mover(name, parts, position, (speed * np.cos(v), speed * np.sin(v), 0), heading, track, dict(kind="car", speed=speed))


def _grid_plate(V, nu, nv):
    """A flat plate with corners ``V (4, 3)`` as ``2 nu nv`` triangles."""
    u, w = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    u, w = u.reshape(-1, 1), w.reshape(-1, 1)
    X = (1 - u) * (1 - w) * V[0] + u * (1 - w) * V[1] + u * w * V[2] + (1 - u) * w * V[3]
    i = (np.arange(nu)[:, None] * (nv + 1) + np.arange(nv)).ravel()
    return X, np.r_[np.c_[i, i + nv + 1, i + nv + 2], np.c_[i, i + nv + 2, i + 1]]


# --------------------------------------------------------------------------- #
# rotors
# --------------------------------------------------------------------------- #
def rotor_blade(radius: float, pitch: float = 0.11, chord: float | None = None, root: float = 0.12, pieces: int = 10, **kw) -> Mesh:
    """One twisted blade along x, turning about z: ``pitch`` is the way of one turn in metres (a
    "9 x 4.3 inch" propeller has a radius of 0.114 m and a pitch of 0.109 m), ``chord`` the largest
    width, ``root`` where the blade starts (share of the radius)."""
    chord = 0.17 * radius if chord is None else chord
    r = np.linspace(root, 1.0, pieces + 1) * radius
    x = r / radius
    c = chord * np.interp(x, [0, 0.12, 0.35, 0.75, 1.0], [0.45, 0.5, 1.0, 0.7, 0.35])
    a = np.arctan(pitch / (2 * np.pi * r))
    e = np.stack([0 * a, np.cos(a), np.sin(a)], 1) * c[:, None]
    m = np.stack([r, 0 * r, 0 * r], 1)
    V = np.concatenate([m - 0.4 * e, m + 0.6 * e])
    n = pieces + 1
    i = np.arange(pieces)
    F = np.r_[np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]]
    return Mesh(V, F, **kw)


def multirotor(rotors: int = 4, span: float = 0.35, radius: float = 0.11, pitch: float = 0.109, blades: int = 2, rpm=5500.0,
               position=(0, 0, 0), velocity=(0, 0, 0), heading: float = 0.0, body=(0.21, 0.09, 0.08), arm: float = 0.012,
               motor=(0.024, 0.02), blade_material=3.5 - 0.1j, roughness: float = 1.0, chord: float | None = None, track=None,
               tilt: float = 0.0, seed: int = 0, name: str = "drone") -> Mover:
    """A drone with ``rotors`` propellers on a circle of diameter ``span`` (m).

    ``rpm``: turns per minute, one number or one per rotor (neighbours turn in
    opposite directions). ``body``: size of the battery and electronics, which
    reflect like rough metal through the thin plastic shell. ``motor``:
    diameter and height of the metal cases, which turn with the propellers.
    ``blade_material``: plastic by default, ``None`` for metal; ``roughness``:
    of the body (blades and motors: 0.7 of it). ``tilt``: pitch of the whole
    drone in degrees (nose down positive), which moves with it."""
    rng = np.random.default_rng(seed)
    rpm = np.broadcast_to(np.asarray(rpm, float), (rotors,))
    T = _turn("y", np.radians(tilt))
    turned = lambda pose: (lambda t: (T @ pose(t)[0], pose(t)[1] @ T.T))                              # noqa: E731
    parts = [Part("body", RoundBox(body, (4.0, 3.0), roughness=roughness), turned(fixed((0, 0, 0))))]
    a = 2 * np.pi * (np.arange(rotors) + 0.5) / rotors
    for i in range(rotors):
        at = span / 2 * np.array([np.cos(a[i]), np.sin(a[i]), 0])
        z = at / np.linalg.norm(at)
        x = np.cross([0, 0, 1.0], z)
        parts.append(Part(f"arm {i + 1}", Rod(span / 2, arm, material=3.0 - 0.1j), turned(fixed(at / 2, np.stack([x, np.cross(z, x), z], -1))),
                          hides=False))
        w, p0 = 2 * np.pi * rpm[i] / 60 * (1 if i % 2 == 0 else -1), 2 * np.pi * rng.random()
        spin = lambda t, w=w, p0=p0, at=at, up=0.0: (_turn("z", w * t + p0), np.broadcast_to(at + [0, 0, up], (len(t), 3)))    # noqa: E731
        parts.append(Part(f"motor {i + 1}", Rod(motor[1], motor[0] / 2, roughness=0.7 * roughness),
                          turned(lambda t, f=spin: f(t, up=0.5 * motor[1] + arm)), hides=False))
        shape = rotor_blade(radius, pitch if i % 2 == 0 else -pitch, chord, material=blade_material, roughness=0.7 * roughness)
        for q in range(blades):
            parts.append(Part(f"rotor {i + 1} blade {q + 1}", shape,
                              turned(lambda t, f=spin, p0=p0 + 2 * np.pi * q / blades: f(t, p0=p0, up=motor[1] + arm + 0.005)), hides=False))
    return Mover(name, parts, position, velocity, heading, track, dict(kind="multirotor", rpm=rpm.tolist(), radius=radius, blades=blades,
                                                                       tip_speed=float(2 * np.pi * rpm.max() / 60 * radius)))
