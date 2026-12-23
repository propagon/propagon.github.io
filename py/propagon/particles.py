"""How single particles scatter: raindrops, droplets, snowflakes, leaves, needles, branches.

A cloud of particles weakens the direct wave and sends a part of it into all
other directions. Both follow from the waves scattered by one particle:

* spheres of any size and permittivity: Mie series
  (:mod:`propagon.fullwave.mie`);
* oblate raindrops: the T-matrix of a spheroid by the extended boundary
  condition (Waterman, Phys. Rev. D 3, 1971), with the mean shape measured by
  Brandes, Zhang and Vivekanandan (J. Appl. Meteorol. 41, 2002);
* branches, twigs and needles: the exact series of an infinite dielectric
  cylinder at any incidence, cut to the length of the branch;
* leaves: a thin round sheet with the reflection and transmission of a
  dielectric layer, the fields of which radiate over the area of the leaf.

:class:`Optics` holds the sum over all particles of a cubic metre: the loss and
phase of the direct wave for both polarizations and the directions and
polarization of the scattered power. Media made from them are in
:mod:`propagon.volumes`. Time convention ``exp(+j w t)``, permittivity ``eps' - j eps''``.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np

from .geometry import SPEED_OF_LIGHT

__all__ = ["Optics", "Spheroid", "Drops", "Leaves", "Branches", "drop_axis_ratio", "fall_speed", "marshall_palmer",
           "gamma_spectrum", "spheroid_tmatrix", "cylinder_pattern", "SCATTER_ANGLES"]

#: Scattering angles (radians) of all tables: fine near the forward direction, where leaves and branches send most.
SCATTER_ANGLES = np.deg2rad(np.r_[0.0, np.geomspace(0.05, 2.0, 33), np.arange(2.25, 10, 0.25), np.arange(10, 30, 0.5),
                                  np.arange(30, 180.5, 1.5)])
_ELEVATIONS = np.arange(0.0, 91.0, 15.0)


# --------------------------------------------------------------------------- #
# The result: what one cubic metre does to a wave
# --------------------------------------------------------------------------- #
def _solid(angle, y):
    """Mean over the sphere of ``y (.., A)``, given at the scattering angles."""
    c = np.cos(angle)
    return np.sum(0.5 * (y[..., 1:] + y[..., :-1]) * (c[:-1] - c[1:]), -1) / 2


@dataclass
class Optics:
    """What the particles of one cubic metre do to a wave of the frequency ``fc``.

    ``loss`` and ``phase`` ``(E, 2)``: power lost by the direct wave (1/m) and
    its extra phase (rad/m) for vertical and horizontal polarization at the
    ``elevation`` angles (degrees). ``scatter``: the part of the loss that is
    scattered (1/m); the rest is heat. The scattered power per solid angle at
    the scattering ``angle`` follows ``p2`` and ``p1`` (polarization kept, in
    and across the scattering plane), their correlation ``p12`` and ``px``
    (polarization turned); the mean of ``(p1 + p2) / 2 + px`` over the sphere is 1."""

    fc: float
    loss: np.ndarray
    phase: np.ndarray
    scatter: float
    p2: np.ndarray
    p1: np.ndarray
    p12: np.ndarray
    px: np.ndarray
    elevation: np.ndarray = field(default_factory=lambda: _ELEVATIONS)
    angle: np.ndarray = field(default_factory=lambda: SCATTER_ANGLES)

    @staticmethod
    def of(fc, loss, phase, s2, s1, s12, sx) -> "Optics":
        """From scattering coefficients per solid angle ``(A,)`` in 1/(m sr)."""
        loss = np.broadcast_to(np.asarray(loss, float), (len(_ELEVATIONS), 2)).copy()
        phase = np.broadcast_to(np.asarray(phase, float), (len(_ELEVATIONS), 2)).copy()
        mean = _solid(SCATTER_ANGLES, 0.5 * (s1 + s2) + sx)
        w = 1 / mean if mean > 0 else 0.0
        return Optics(float(fc), loss, phase, 4 * np.pi * float(mean), s2 * w, s1 * w, np.asarray(s12, complex) * w, sx * w)

    def __add__(self, other):
        if not isinstance(other, Optics):
            return NotImplemented
        if self.fc != other.fc:
            raise ValueError("the two media belong to different frequencies")
        s = self.scatter + other.scatter
        a, b = (self.scatter / s, other.scatter / s) if s > 0 else (0.5, 0.5)
        mix = lambda k: a * getattr(self, k) + b * getattr(other, k)     # noqa: E731
        return Optics(self.fc, self.loss + other.loss, self.phase + other.phase, s, mix("p2"), mix("p1"), mix("p12"), mix("px"))

    def scaled(self, factor: float) -> "Optics":
        """The same particles, ``factor`` times as many."""
        return Optics(self.fc, self.loss * factor, self.phase * factor, self.scatter * factor, self.p2, self.p1, self.p12, self.px)

    @property
    def extinction(self) -> float:
        """Loss of the direct wave (1/m), mean of both polarizations at level paths."""
        return float(self.loss[0].mean())

    @property
    def albedo(self) -> float:
        """Share of the lost power that is scattered, not turned into heat (at level paths)."""
        return float(min(self.scatter / max(self.extinction, 1e-300), 1.0))

    @property
    def phase_function(self) -> np.ndarray:
        return 0.5 * (self.p1 + self.p2) + self.px

    @property
    def cross_polar_db(self) -> float:
        """Power that leaves with its polarization turned, relative to the rest, over all directions (dB)."""
        x = _solid(self.angle, self.px)
        return float(10 * np.log10(max(x, 1e-12) / max(1 - x, 1e-12)))

    def loss_db(self, polarization: str = "V", elevation: float = 0.0) -> float:
        """Loss of the direct wave in dB per metre."""
        j = 0 if polarization.upper() == "V" else 1
        c = np.cos(np.deg2rad(self.elevation)) ** 2
        return float(10 / np.log(10) * np.interp(np.cos(np.deg2rad(elevation)) ** 2, c[::-1], self.loss[::-1, j]))

    def forward_share(self, beam: float = 5.0) -> float:
        """Share of the scattered power within ``beam`` degrees of the direct wave."""
        t = np.deg2rad(beam)
        p = np.where(self.angle <= t, self.phase_function, 0.0)
        return float(_solid(self.angle, p))


# --------------------------------------------------------------------------- #
# Special functions that also run without SciPy
# --------------------------------------------------------------------------- #
def _spherical_j(nmax, z):
    """``j_0 .. j_nmax`` at (complex) ``z (Q,)`` -> ``(nmax + 1, Q)``."""
    z = np.asarray(z)
    top = nmax + int(np.ceil(np.abs(z).max())) + 20
    r = np.zeros((nmax + 2, len(z)), z.dtype)
    q = np.zeros_like(z)
    for n in range(top, 0, -1):                                              # j_n / j_(n-1), downwards
        q = 1 / ((2 * n + 1) / z - q)
        if n <= nmax:
            r[n] = q
    j = np.zeros((nmax + 1, len(z)), z.dtype)
    j[0] = np.sin(z) / z
    first = np.sin(z) / z ** 2 - np.cos(z) / z
    j[1] = np.where(np.abs(j[0]) > np.abs(first), j[0] * r[1], first)
    for n in range(2, nmax + 1):
        j[n] = j[n - 1] * r[n]
    return j


def _spherical_y(nmax, x):
    y = np.zeros((nmax + 1, len(x)))
    y[0] = -np.cos(x) / x
    y[1] = -np.cos(x) / x ** 2 - np.sin(x) / x
    for n in range(1, nmax):
        y[n + 1] = (2 * n + 1) / x * y[n] - y[n - 1]
    return y


def _legendre(m, nmax, th):
    """Legendre functions ``p``, ``m p / sin`` and ``dp/dtheta`` for ``n = max(m, 1) .. nmax``,
    scaled so that the mean of ``p^2`` over the sphere is ``1 / (2 n + 1)``."""
    x, s = np.cos(th), np.maximum(np.sin(th), 1e-12)
    P = np.zeros((nmax + 1, len(th)))
    c = 1.0
    for i in range(1, m + 1):
        c *= np.sqrt((2 * i - 1) / (2 * i))
    P[m] = c * s ** m
    for n in range(m, nmax):
        P[n + 1] = ((2 * n + 1) * x * P[n] - (np.sqrt(n * n - m * m) * P[n - 1] if n > m else 0)) / np.sqrt((n + 1) ** 2 - m * m)
    n = np.arange(nmax + 1)[:, None]
    dP = (n * x * P - np.sqrt(np.maximum(n * n - m * m, 0)) * np.r_[np.zeros((1, len(th))), P[:-1]]) / s
    n0 = max(m, 1)
    return P[n0:], m * P[n0:] / s, dP[n0:]


# --------------------------------------------------------------------------- #
# Spheroids: T-matrix
# --------------------------------------------------------------------------- #
def spheroid_tmatrix(x: float, axis_ratio: float, eps_r, extra: int = 2):
    """T-matrix of a spheroid that turns around the vertical axis.

    ``x``: wavenumber times the radius of the sphere of equal volume;
    ``axis_ratio``: height over width (below 1 for a flat drop); ``eps_r``:
    ``eps' - j eps''``. Returns one matrix per order ``m = 0, 1, ..``, for the
    normalised spherical waves ``M`` and ``N`` in the time convention
    ``exp(-i w t)``."""
    q = float(axis_ratio)
    a, b = q ** (-1 / 3), q ** (2 / 3)                                       # half axes in radii of the equal sphere
    m1 = np.conj(np.sqrt(complex(eps_r)))
    big = x * max(a, b)
    nmax = int(np.ceil(big + 4.05 * big ** (1 / 3) + 2)) + extra
    u, w = np.polynomial.legendre.leggauss(2 * nmax + 12 + int(8 * abs(np.log(q)) * big))
    th = np.arccos(u)
    r = 1 / np.sqrt((np.sin(th) / a) ** 2 + (np.cos(th) / b) ** 2)
    slope = -r ** 2 * np.sin(th) * np.cos(th) * (1 / a ** 2 - 1 / b ** 2)     # (dr/dtheta) / r
    kr, ks = x * r, m1 * x * r
    j, y = _spherical_j(nmax, kr), _spherical_y(nmax, kr)
    ji = _spherical_j(nmax, ks)
    n = np.arange(nmax + 1)[:, None]

    def radial(z, s):
        """``z``, ``z / s`` and ``(s z)' / s``"""
        d = np.zeros_like(z)
        d[1:] = z[:-1] - n[1:] * z[1:] / s
        return z, z / s, d
    out = []
    for m in range(0, nmax + 1):
        P, pi, tau = _legendre(m, nmax, th)
        nn = np.arange(max(m, 1), nmax + 1)[:, None]
        g = np.sqrt((2 * nn + 1) / (4 * np.pi * nn * (nn + 1)))

        def waves(z, s, sign):
            f, over, d = (v[max(m, 1):] * g for v in radial(z, s))
            M = np.stack([np.zeros_like(f, complex), 1j * sign * pi * f, -tau * f])
            N = np.stack([nn * (nn + 1) * over * P, tau * d, 1j * sign * pi * d]).astype(complex)
            return M, N
        W = 2 * np.pi * w * r ** 2 * x ** 2                                  # area element, sin(theta) dtheta = du

        def cross(A, B):                                                     # integral of n . (A x B)
            nr, nt = W, -W * slope
            return ((A[1] * nr) @ B[2].T - (A[2] * nr) @ B[1].T + (A[2] * nt) @ B[0].T - (A[0] * nt) @ B[2].T).T
        Mi, Ni = waves(ji, ks, 1)

        def q_matrix(z):
            M, N = waves(z, kr, -1)
            J11, J12, J21, J22 = cross(Mi, M), cross(Mi, N), cross(Ni, M), cross(Ni, N)
            return -1j * np.block([[m1 * J21 + J12, m1 * J11 + J22], [m1 * J22 + J11, m1 * J12 + J21]])
        out.append(-np.linalg.solve(q_matrix(j + 1j * y).T, q_matrix(j).T).T)
    return out


class Spheroid:
    """One drop: its amplitude matrix for any two directions.

    ``radius``: of the sphere of equal volume (m); ``axis_ratio``: height over width."""

    def __init__(self, radius: float, axis_ratio: float, eps_r, fc: float):
        self.k = 2 * np.pi * fc / SPEED_OF_LIGHT
        self.T = spheroid_tmatrix(self.k * radius, axis_ratio, eps_r)
        self.nmax = len(self.T) - 1

    def _coefficients(self, th):
        """Scattered waves for a plane wave towards zenith angle ``th``, for both
        polarizations: per order ``m >= 0`` the arrays ``p``, ``q (n, 2)``."""
        out = []
        for m, T in enumerate(self.T):
            _, pi, tau = _legendre(m, self.nmax, np.array([th]))
            n = np.arange(max(m, 1), self.nmax + 1)
            g = 4 * np.pi * np.sqrt((2 * n + 1) / (4 * np.pi * n * (n + 1)))
            pi, tau = pi[:, 0], tau[:, 0]
            a = (1j ** n * g)[:, None] * np.stack([-1j * pi, -tau.astype(complex)], 1)
            b = (1j ** (n - 1) * g)[:, None] * np.stack([tau.astype(complex), -1j * pi], 1)
            pq = T @ np.r_[a, b]
            out.append((pq[:len(n)], pq[len(n):]))
        return out

    def amplitude(self, theta_in, theta_out, phi):
        """``S (.., 2, 2)`` in metres for waves travelling towards the zenith
        angle ``theta_in`` that leave towards ``theta_out``, turned by the azimuth
        ``phi`` (radians); rows and columns are the theta and phi polarization
        and the scattered field is ``S E exp(-j k r) / r``."""
        th, ph = np.broadcast_arrays(np.atleast_1d(np.asarray(theta_out, float)), np.asarray(phi, float))
        S = np.zeros((th.size, 2, 2), complex)
        for m, (p, q) in enumerate(self._coefficients(float(theta_in))):
            _, pi, tau = _legendre(m, self.nmax, th.ravel())
            n = np.arange(max(m, 1), self.nmax + 1)
            g = np.sqrt((2 * n + 1) / (4 * np.pi * n * (n + 1)))[:, None]
            cm, cn = (-1j) ** (n + 1)[:, None] * g, (-1j) ** n[:, None] * g
            c, s = np.cos(m * ph.ravel()), 1j * np.sin(m * ph.ravel())
            # orders +m and -m together: the parts even and odd in the azimuth
            two = 1.0 if m == 0 else 2.0
            C = np.stack([1j * pi, -tau.astype(complex)])                    # theta, phi component of the M waves
            B = np.stack([tau.astype(complex), 1j * pi])
            F = np.einsum("cnq,ni->qci", C * cm, p) + np.einsum("cnq,ni->qci", B * cn, q)
            mask = np.array([[1, 0], [0, 1]], bool)
            S += two * np.where(mask, F * c[:, None, None], F * s[:, None, None])
        return np.conj(S / self.k).reshape(th.shape + (2, 2))

    def cross_sections(self, theta_in):
        """``(extinction, scattering)`` in m2, each for the two polarizations."""
        S = self.amplitude(theta_in, theta_in, 0.0)[0]
        ext = -4 * np.pi / self.k * np.array([S[0, 0].imag, S[1, 1].imag])
        sca = sum((1 if m == 0 else 2) * ((np.abs(p) ** 2).sum(0) + (np.abs(q) ** 2).sum(0))
                  for m, (p, q) in enumerate(self._coefficients(float(theta_in)))) / self.k ** 2
        return ext, sca


# --------------------------------------------------------------------------- #
# Clouds of drops
# --------------------------------------------------------------------------- #
def drop_axis_ratio(diameter):
    """Mean height over width of falling raindrops with the equivolume
    ``diameter`` in metres, measured from 0.1 to 8.1 mm (Brandes et al., 2002)."""
    d = np.clip(np.asarray(diameter, float) * 1e3, 0.1, 8.1)
    return np.minimum(0.9951 + d * (0.0251 + d * (-0.03644 + d * (0.005303 - d * 0.0002492))), 1.0)


def fall_speed(diameter, air_density: float = 1.2):
    """Speed of falling raindrops (m/s), ``9.65 - 10.3 exp(-0.6 D)`` with ``D`` in mm
    (Atlas, Srivastava and Sekhon, 1973), times ``(1.2 / density)^0.4`` in thinner air."""
    d = np.asarray(diameter, float) * 1e3
    return np.maximum(9.65 - 10.3 * np.exp(-0.6 * d), 0.3 * d) * (1.2 / air_density) ** 0.4


def marshall_palmer(rate: float):
    """Raindrops per m3 and metre of diameter, ``8000 exp(-4.1 R^-0.21 D)``
    per mm, for the rain ``rate`` in mm/h (Marshall and Palmer, 1948)."""
    lam = 4.1 * max(float(rate), 1e-3) ** -0.21
    return lambda d: 8e6 * np.exp(-lam * np.asarray(d, float) * 1e3)


def gamma_spectrum(rate: float, median: float | None = None, shape: float = 3.0):
    """Raindrops per m3 and metre of diameter that follow a gamma law with the
    ``median`` volume diameter (m) and ``shape``, scaled to the rain ``rate``
    (mm/h). Default median: that of the Marshall-Palmer drops of the same rate."""
    d0 = 3.67e-3 / 4.1 * max(float(rate), 1e-3) ** 0.21 if median is None else float(median)
    n = lambda d: (np.asarray(d, float) / d0) ** shape * np.exp(-(3.67 + shape) * np.asarray(d, float) / d0)     # noqa: E731
    d, w = _drop_sizes()
    r = 3.6e6 * np.pi / 6 * np.sum(w * n(d) * d ** 3 * fall_speed(d))
    return lambda d: n(d) * (float(rate) / r)


def _drop_sizes(lo=0.1e-3, hi=8.0e-3, n=40):
    t, w = np.polynomial.legendre.leggauss(n)
    t, w = 0.5 * (t + 1), 0.5 * w
    return lo + (hi - lo) * t ** 2, 2 * t * w * (hi - lo)


@functools.lru_cache(maxsize=4096)
def _one_drop(diameter, ratio, eps, fc):
    """Loss (E, 2), phase (E, 2) and scattering cross-sections (m2) of a drop, and
    ``|S2|^2, |S1|^2, S2 S1*`` (m2/sr) over the scattering angles."""
    from .fullwave.mie import mie_coefficients, sphere_scattering
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    if ratio is None or ratio > 0.999:
        a, b = mie_coefficients(k * diameter / 2, eps)
        n = 2 * np.arange(1, len(a) + 1) + 1
        S0 = np.conj(0.5j / k * np.sum(n * (a + b)))
        S = np.full((len(_ELEVATIONS), 2), S0)
        sca = 2 * np.pi / k ** 2 * np.sum(n * (np.abs(a) ** 2 + np.abs(b) ** 2))
    else:
        drop = Spheroid(diameter / 2, ratio, eps, fc)
        up = np.deg2rad(90 - _ELEVATIONS)
        S = np.array([np.diag(drop.amplitude(t, t, 0.0)[0]) for t in up])
        sca = float(drop.cross_sections(np.pi / 2)[1].mean())
    s1, s2 = sphere_scattering(diameter / 2, fc, SCATTER_ANGLES, eps)
    s = np.stack([np.abs(s2) ** 2, np.abs(s1) ** 2, np.conj(s2) * s1]) / k ** 2
    s = s * (sca / (4 * np.pi * _solid(SCATTER_ANGLES, 0.5 * (s[0] + s[1]).real)))
    return -4 * np.pi / k * S.imag, 2 * np.pi / k * S.real, sca, s


class Drops:
    """A cloud of round or oblate drops.

    ``spectrum``: number per m3 and metre of diameter, a function of the
    diameter (m); ``permittivity``: a function of the frequency or a number;
    ``axis_ratio``: height over width as a function of the diameter, ``None``
    for spheres; ``smallest``, ``largest``: range of diameters (m);
    ``canting_deg``: spread of the tilt of the drops in the wind.
    ``classes``: diameters and widths (m) of the size classes of an instrument that counts
    drops; ``spectrum`` can then be the measured numbers."""

    costly = True                       # worth interpolating over a band

    def __init__(self, spectrum, permittivity, axis_ratio=None, smallest=0.1e-3, largest=8e-3, canting_deg: float = 7.0,
                 sizes: int = 40, classes=None):
        self.spectrum, self.permittivity, self.axis_ratio = spectrum, permittivity, axis_ratio
        self.canting_deg = float(canting_deg)
        if classes is None:
            self.diameter, self.width = _drop_sizes(smallest, largest, sizes)
        else:
            self.diameter, self.width = (np.asarray(c, float) for c in classes)

    def optics(self, fc: float) -> Optics:
        eps = complex(self.permittivity(fc)) if callable(self.permittivity) else complex(self.permittivity)
        n = (self.spectrum(self.diameter) if callable(self.spectrum) else np.asarray(self.spectrum, float)) * self.width
        loss, phase, s = 0.0, 0.0, 0.0
        for d, w in zip(self.diameter, n):
            if not w:
                continue
            q = None if self.axis_ratio is None else float(self.axis_ratio(d))
            a, b, _, e = _one_drop(float(d), q, eps, float(fc))
            loss, phase, s = loss + w * a, phase + w * b, s + w * e
        # tilted drops are a little less different for the two polarizations
        turn = 0.5 * (1 + np.exp(-2 * np.deg2rad(self.canting_deg) ** 2))
        mix = np.array([[turn, 1 - turn], [1 - turn, turn]])
        return Optics.of(fc, loss @ mix, phase @ mix, s[0].real, s[1].real, s[2], np.zeros(len(SCATTER_ANGLES)))


# --------------------------------------------------------------------------- #
# Leaves
# --------------------------------------------------------------------------- #
def _layer(eps, kt, cos_i):
    """Reflection and transmission ``(rE, tE, rM, tM)`` of a layer of thickness ``t``
    with both phases taken at its middle; ``rM`` belongs to the magnetic field."""
    c = np.maximum(np.asarray(cos_i, float), 1e-6)
    s = np.sqrt(eps - (1 - c ** 2) + 0j)
    s = np.where(s.imag > 0, -s, s)
    p = np.exp(-1j * kt * s)
    shift = np.exp(1j * kt * c)
    out = []
    for g in ((c - s) / (c + s), (eps * c - s) / (eps * c + s)):
        den = 1 - g ** 2 * p ** 2
        out += [g * (1 - p ** 2) / den * shift, (1 - g ** 2) * p / den * shift]
    return out


def _bisector_frame(angle):
    """Directions in and out and the vectors in the scattering plane for the
    scattering angles ``(A,)``, with the z axis along their difference and y across the plane."""
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    o = np.zeros_like(c)
    v = lambda x, z: np.stack([x, o, z], -1)     # noqa: E731
    return v(c, s), v(c, -s), v(s, -c), v(-s, -c), s


def _bessel_j1_over(u):
    """``2 J_1(u) / u`` for real ``u >= 0`` (Hart's rational approximations, 1e-7)."""
    u = np.asarray(u, float)
    y = u * u
    small = (72362614232.0 + y * (-7895059235.0 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * -30.16036606))))) / (
        144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y)))))
    x = np.maximum(u, 1e-3)
    z = 8.0 / x
    y = z * z
    a = 1.0 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * -0.240337019e-6)))
    b = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)))
    big = np.sqrt(0.636619772 / x) * (np.cos(x - 2.356194491) * a - z * np.sin(x - 2.356194491) * b) / x
    return 2 * np.where(u < 8, small, big)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


class Leaves:
    """Flat round leaves with random orientation.

    ``radius`` and ``thickness`` in metres; ``number`` per m3 (or give
    ``area``, the one-sided leaf area per m3, the leaf area index divided by the
    depth of the crown); ``permittivity``: a function of the frequency or a number
    (default: :func:`propagon.dielectrics.leaf`)."""

    costly = True                       # worth interpolating over a band

    def __init__(self, radius: float, thickness: float, number: float | None = None, area: float | None = None, permittivity=None):
        from .dielectrics import leaf
        if (number is None) == (area is None):
            raise ValueError("give the number of leaves per m3 or their area per m3")
        self.radius, self.thickness = float(radius), float(thickness)
        self.number = float(number) if area is None else float(area) / (np.pi * self.radius ** 2)
        self.permittivity = leaf if permittivity is None else permittivity

    def amplitude(self, ki, ko, n, basis_in, basis_out, fc):
        """Amplitude matrix ``(.., 2, 2)`` (m) of one leaf with the normal ``n``
        between the polarizations ``basis_in`` and ``basis_out`` ``(.., 2, 3)``."""
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        eps = complex(self.permittivity(fc)) if callable(self.permittivity) else complex(self.permittivity)
        c = _dot(ki, n)
        n = np.where(c[..., None] > 0, -n, n)                                # towards the source
        c = np.abs(c)
        rE, tE, rM, tM = _layer(eps, k * self.thickness, c)
        es = np.cross(n, ki)
        h = np.linalg.norm(es, axis=-1, keepdims=True)
        any_t = np.cross(n, np.where(np.abs(n[..., :1]) < 0.9, [1.0, 0, 0], [0, 1.0, 0]))
        any_t = any_t / np.linalg.norm(any_t, axis=-1, keepdims=True)
        es = np.where(h > 1e-9, es / np.maximum(h, 1e-300), any_t)
        kr = ki + 2 * c[..., None] * n
        pi, pr = np.cross(es, ki), np.cross(es, kr)
        u = k * self.radius * np.linalg.norm((ki - ko) - _dot(ki - ko, n)[..., None] * n, axis=-1)
        size = -0.25j * k / np.pi * np.pi * self.radius ** 2 * _bessel_j1_over(u)
        S = np.empty(c.shape + (2, 2), complex)
        for j in range(2):
            E = basis_in[..., j, :]
            a, b = _dot(E, es)[..., None], _dot(E, pi)[..., None]
            Eu, Ed = rE[..., None] * a * es + rM[..., None] * b * pr, (tE - 1)[..., None] * a * es + (tM - 1)[..., None] * b * pi
            J = np.cross(n, np.cross(kr, Eu) - np.cross(ki, Ed))
            M = -np.cross(n, Eu - Ed)
            F = (J - _dot(J, ko)[..., None] * ko + np.cross(M, ko)) * size[..., None]
            for i in range(2):
                S[..., i, j] = _dot(F, basis_out[..., i, :])
        return S

    def heat(self, fc, n=64):
        """Absorption cross-section (m2), mean over all orientations and polarizations."""
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        eps = complex(self.permittivity(fc)) if callable(self.permittivity) else complex(self.permittivity)
        c, w = np.polynomial.legendre.leggauss(n)
        c, w = 0.5 * (c + 1), 0.5 * w
        rE, tE, rM, tM = _layer(eps, k * self.thickness, c)
        lost = 1 - 0.5 * (np.abs(rE) ** 2 + np.abs(tE) ** 2 + np.abs(rM) ** 2 + np.abs(tM) ** 2)
        return np.pi * self.radius ** 2 * float(np.sum(w * c * lost))

    def optics(self, fc: float) -> Optics:
        ki, ko, pi, po, _ = _bisector_frame(SCATTER_ANGLES)
        x, w = np.polynomial.legendre.leggauss(48)
        x, w = 0.5 * (x + 1), 0.5 * w
        g, wg = np.pi / 2 * x ** 2, np.pi * x * w                            # fine near the mirror direction
        psi = (np.arange(16) + 0.5) * np.pi / 16
        n = np.stack([np.sin(g)[:, None] * np.cos(psi), np.sin(g)[:, None] * np.sin(psi), np.repeat(np.cos(g)[:, None], 16, 1)], -1)
        W = (np.sin(g) * wg)[:, None] / 16
        shape = (len(SCATTER_ANGLES), 48, 16)
        full = lambda v: np.broadcast_to(v[:, None, None], shape + v.shape[1:])     # noqa: E731
        y = np.broadcast_to([0.0, 1.0, 0.0], ki.shape)
        S = self.amplitude(full(ki), full(ko), np.broadcast_to(n, shape + (3,)), full(np.stack([pi, y], 1)), full(np.stack([po, y], 1)), fc)
        m = lambda v: self.number * np.sum(v * W, (1, 2))     # noqa: E731
        s2, s1, s12 = m(np.abs(S[..., 0, 0]) ** 2), m(np.abs(S[..., 1, 1]) ** 2), m(S[..., 0, 0] * np.conj(S[..., 1, 1]))
        sx = m(0.5 * (np.abs(S[..., 0, 1]) ** 2 + np.abs(S[..., 1, 0]) ** 2))
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        scatter = 4 * np.pi * _solid(SCATTER_ANGLES, 0.5 * (s1 + s2) + sx)
        ahead = m(0.5 * (S[..., 0, 0] + S[..., 1, 1]).real)[0]
        return Optics.of(fc, scatter + self.number * self.heat(fc), 2 * np.pi / k * ahead, s2, s1, s12, sx)


# --------------------------------------------------------------------------- #
# Branches
# --------------------------------------------------------------------------- #
def _cylinder_functions(nmax, x):
    """``J_n``, ``H_n^(2)`` and derivatives, ``(nmax + 1, Z)``, for real ``x (Z,)``."""
    from .movers import _bessel
    cols = [_bessel(np.arange(nmax + 1), max(float(v), 1e-6)) for v in x]
    return [np.stack([c[i] for c in cols], 1) for i in range(4)]


def cylinder_pattern(ka: float, eps, zeta, angles):
    """Scattering of a plane wave by an infinite dielectric cylinder.

    ``ka``: circumference over wavelength; ``zeta (Z,)``: angle between the
    wave and the axis (radians); ``angles (P,)``: turn around the axis from the
    direction of the wave to the direction of observation. Returns ``f (Z, P, 2, 2)``
    between the theta (in the plane of the axis) and phi polarization, and the
    coefficients per order ``(N, Z, 2, 2)``. The amplitude of a piece of length
    ``L`` is ``j L / pi f sinc(k L (cos zeta - cos zeta') / 2)``."""
    zeta = np.clip(np.atleast_1d(np.asarray(zeta, float)), 1e-3, np.pi - 1e-3)
    s, cz = np.sin(zeta), np.cos(zeta)
    v, u = ka * s, ka * np.sqrt(complex(eps) - cz ** 2 + 0j)
    top = np.ceil(v + 4.05 * v ** (1 / 3) + 4).astype(int)
    nmax = int(top.max())
    n = np.arange(nmax + 1)[:, None]
    with np.errstate(all="ignore"):
        J, H, dJ, dH = _cylinder_functions(nmax, v)
        big = int(max(nmax, np.abs(u).max()) + 30)
        D, r = np.zeros(len(zeta), complex), np.zeros((nmax + 1, len(zeta)), complex)
        for i in range(big, 0, -1):                                          # J'_n / J_n inside, downwards
            D = (i - 1) / u - 1 / (D + i / u)
            if i - 1 <= nmax:
                r[i - 1] = D
        q = 1j * n * cz * (1 / v ** 2 - 1 / u ** 2)
        a11, a12, a21, a22 = dH / v - eps * r * H / u, q * H, -q * H, dH / v - r * H / u
        e1, h1 = -(dJ / v - eps * r * J / u), q * J                          # wave with the electric field along the axis
        e2, h2 = -q * J, -(dJ / v - r * J / u)
        det = a11 * a22 - a12 * a21
        c = np.stack([np.stack([(a22 * e1 - a12 * h1) / det, -(a22 * e2 - a12 * h2) / det], -1),
                      np.stack([-(a11 * h1 - a21 * e1) / det, (a11 * h2 - a21 * e2) / det], -1)], -2)
    c = np.where((n <= top)[..., None, None] & np.isfinite(c), c, 0)
    w = np.where(n[:, 0] == 0, 1.0, 2.0)
    C, S = np.cos(np.outer(angles, n[:, 0])) * w, 2j * np.sin(np.outer(angles, n[:, 0]))
    f = np.einsum("pn,nzij->zpij", C, c)
    x = np.einsum("pn,nzij->zpij", S, c)
    f[..., 0, 1], f[..., 1, 0] = x[..., 0, 1], x[..., 1, 0]
    return f, c


class Branches:
    """Round branches, twigs or needles.

    ``radius`` and ``length`` in metres; ``number`` per m3; ``tilt_deg``: the
    largest angle to the vertical (90: every orientation), within which all
    directions are equally likely; ``permittivity``: a function of the frequency
    or a number (default: :func:`propagon.dielectrics.wood`)."""

    costly = True                       # worth interpolating over a band

    def __init__(self, radius: float, length: float, number: float, tilt_deg: float = 90.0, permittivity=None):
        from .dielectrics import wood
        self.radius, self.length, self.number, self.tilt_deg = float(radius), float(length), float(number), float(tilt_deg)
        self.permittivity = wood if permittivity is None else permittivity

    def optics(self, fc: float) -> Optics:
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        eps = complex(self.permittivity(fc)) if callable(self.permittivity) else complex(self.permittivity)
        ka = k * self.radius
        zeta = np.deg2rad(np.r_[0.5, 2, 4, np.arange(7, 91, 3.0)])
        step = min(np.pi / 90, np.pi / (8 * (ka + 2)))
        turn = np.linspace(0, np.pi, int(np.ceil(np.pi / step)) + 1)
        f, c = cylinder_pattern(ka, eps, zeta, turn)
        w = np.where(np.arange(len(c)) == 0, 1.0, 2.0)[:, None, None]
        lost = -4 * self.length / k * np.stack([f[:, 0, 0, 0].real, f[:, 0, 1, 1].real], 1)       # optical theorem, (Z, 2)
        sent = 4 * self.length / k * np.sum(w * np.sum(np.abs(c) ** 2, -2), 0)
        delay = 2 * np.pi / k * self.length / np.pi * np.stack([-f[:, 0, 0, 0].imag, -f[:, 0, 1, 1].imag], 1)
        # directions of the scattered power: mean over all axes
        ang = SCATTER_ANGLES
        ki, ko, pi, po, s = _bisector_frame(ang)
        t, wt = np.polynomial.legendre.leggauss(24)
        reach = np.minimum(k * self.length * s, 6 * np.pi)                   # argument of the sinc
        tail = np.where(k * self.length * s > 6 * np.pi, np.pi / 3.0886150, 1.0)     # its square integrates to pi, to 3.0886 up to 6 pi
        x = np.outer(np.maximum(reach, 1e-12), t)
        with np.errstate(divide="ignore", invalid="ignore"):
            uu = np.where((k * self.length * s)[:, None] > 1e-9, x / (k * self.length * s)[:, None], t)
        weight = np.where((k * self.length * s)[:, None] > 1e-9, (reach / np.maximum(k * self.length * s, 1e-300))[:, None], 1.0) * wt / 2
        weight = weight * np.sinc(x / np.pi) ** 2 * tail[:, None]
        npsi = 24
        psi = (np.arange(npsi) + 0.5) * np.pi / npsi                          # the other half is its mirror image
        ring = np.sqrt(np.maximum(1 - uu ** 2, 0))[..., None]
        axis = np.stack(np.broadcast_arrays(ring * np.cos(psi), ring * np.sin(psi), uu[..., None]), -1)      # (A, T, P, 3)
        full = lambda v: np.broadcast_to(v[:, None, None], axis.shape)     # noqa: E731
        Ki, Ko = full(ki), full(ko)
        ci, co = _dot(axis, Ki), _dot(axis, Ko)
        ti, to = ci[..., None] * Ki - axis, co[..., None] * Ko - axis        # theta directions around the axis
        ti /= np.maximum(np.linalg.norm(ti, axis=-1, keepdims=True), 1e-9)
        to /= np.maximum(np.linalg.norm(to, axis=-1, keepdims=True), 1e-9)
        fi, fo = np.cross(Ki, ti), np.cross(Ko, to)                          # phi directions
        across_i, across_o = Ki - ci[..., None] * axis, Ko - co[..., None] * axis
        turned = np.arctan2(_dot(axis, np.cross(across_i, across_o)), _dot(across_i, across_o))
        z = np.arccos(np.clip(0.5 * (ci + co), -1, 1))
        side = np.where(z > np.pi / 2, -1.0, 1.0)                            # the series for zeta and 180 - zeta differ in the cross terms
        z = np.minimum(z, np.pi - z)
        i = np.clip(np.searchsorted(zeta, z) - 1, 0, len(zeta) - 2)
        a = np.clip((z - zeta[i]) / (zeta[i + 1] - zeta[i]), 0, 1)
        y = np.abs(turned) / (turn[1] - turn[0])
        j = np.minimum(y.astype(int), len(turn) - 2)
        b = y - j
        T = ((1 - a) * (1 - b))[..., None, None] * f[i, j] + (a * (1 - b))[..., None, None] * f[i + 1, j] + (
            (1 - a) * b)[..., None, None] * f[i, j + 1] + (a * b)[..., None, None] * f[i + 1, j + 1]
        odd = np.sign(turned) * side
        yy = np.array([0.0, 1.0, 0.0])
        Pi, Po = full(pi), full(po)
        in_ = np.stack([np.stack([_dot(ti, Pi), ti @ yy], -1), np.stack([_dot(fi, Pi), fi @ yy], -1)], -2)
        out = np.stack([np.stack([_dot(to, Po), _dot(fo, Po)], -1), np.stack([to @ yy, fo @ yy], -1)], -2)
        T = T.copy()
        T[..., 0, 1] *= odd
        T[..., 1, 0] *= odd
        S = np.einsum("...ij,...jk,...kl->...il", out, T, in_) * (self.length / np.pi)
        m = lambda v: self.number * np.sum(v * weight[..., None], (1, 2)) / npsi     # noqa: E731
        s2, s1, s12 = m(np.abs(S[..., 0, 0]) ** 2), m(np.abs(S[..., 1, 1]) ** 2), m(S[..., 0, 0] * np.conj(S[..., 1, 1]))
        sx = m(0.5 * (np.abs(S[..., 0, 1]) ** 2 + np.abs(S[..., 1, 0]) ** 2))
        # loss for both polarizations and all elevations, mean over the tilt
        cb = 1 - (np.arange(12) + 0.5) / 12 * (1 - np.cos(np.deg2rad(self.tilt_deg)))
        az = (np.arange(24) + 0.5) * 2 * np.pi / 24
        sb = np.sqrt(1 - cb ** 2)[:, None]
        ax = np.stack(np.broadcast_arrays(sb * np.cos(az), sb * np.sin(az), cb[:, None]), -1).reshape(-1, 3)
        loss, phase, heat = np.zeros((3, len(_ELEVATIONS), 2))
        for e, el in enumerate(np.deg2rad(_ELEVATIONS)):
            d, th = np.array([np.cos(el), 0, np.sin(el)]), np.array([np.sin(el), 0, -np.cos(el)])
            cc = ax @ d
            tt = cc[:, None] * d - ax
            share = (tt @ th) ** 2 / np.maximum(np.sum(tt ** 2, 1), 1e-12)     # of the vertical field along the local theta
            zz = np.arccos(np.abs(cc))
            for table, res in ((lost, loss), (delay, phase), (lost - sent, heat)):
                p, q = np.interp(zz, zeta, table[:, 0]), np.interp(zz, zeta, table[:, 1])
                res[e] = self.number * np.mean(p * share + q * (1 - share)), self.number * np.mean(p * (1 - share) + q * share)
        # where the power goes was summed over all orientations: how much it is follows from the loss of level paths
        full = (loss[0].mean() - heat[0].mean()) / (4 * np.pi * _solid(ang, 0.5 * (s1 + s2) + sx))
        s1, s2, s12, sx = s1 * full, s2 * full, s12 * full, sx * full
        return Optics.of(fc, loss, phase, s2, s1, s12, sx)
