"""Exact scattering of a plane wave by a sphere (Mie series), the reference for
the solvers. Written from Bohren and Huffman, "Absorption and Scattering of
Light by Small Particles" (1983), Chapter 4. :func:`sphere_dipole` is the same
for a small antenna at any distance, from the dyadic Green's function of the
sphere (C.-T. Tai, "Dyadic Green Functions in Electromagnetic Theory", Chapter 10)."""
from __future__ import annotations

import numpy as np

from ..geometry import SPEED_OF_LIGHT

__all__ = ["mie_coefficients", "sphere_scattering", "sphere_rcs", "sphere_dipole"]


def mie_coefficients(x: float, eps_r=None):
    """Series coefficients ``a_n``, ``b_n`` (time convention ``exp(-i w t)``)
    of a sphere of size ``x = k a``; ``eps_r=None`` is a perfect conductor,
    else the relative permittivity ``eps' - j eps''``."""
    x = float(x)
    nmax = int(np.ceil(x + 4 * x ** (1 / 3) + 2)) + 2
    n = np.arange(1, nmax + 1)
    # psi_n = x j_n by downward recursion, chi_n = -x y_n upwards
    top = nmax + int(np.ceil(np.sqrt(60 * nmax))) + 15
    ratio = np.zeros(top + 2)                             # psi_i / psi_(i-1)
    for i in range(top, 0, -1):
        ratio[i] = 1 / ((2 * i + 1) / x - ratio[i + 1])
    psi = np.zeros(nmax + 1)
    chi = np.zeros(nmax + 1)
    psi[0], chi[0] = np.sin(x), np.cos(x)
    chi[1] = np.cos(x) / x + np.sin(x)
    p1 = np.sin(x) / x - np.cos(x)
    if abs(psi[0]) > abs(p1):
        for i in range(1, nmax + 1):
            psi[i] = psi[i - 1] * ratio[i]
    else:
        psi[1] = p1
        for i in range(2, nmax + 1):
            psi[i] = psi[i - 1] * ratio[i]
    for i in range(1, nmax):
        chi[i + 1] = (2 * i + 1) / x * chi[i] - chi[i - 1]
    xi = psi - 1j * chi
    dpsi = psi[:-1] - n * psi[1:] / x
    dxi = xi[:-1] - n * xi[1:] / x
    if eps_r is None:
        return dpsi / dxi, psi[1:] / xi[1:]
    m = np.conj(np.sqrt(complex(eps_r)))
    y = m * x
    big = int(max(nmax, np.ceil(abs(y)))) + 16
    D = np.zeros(big + 1, complex)
    for i in range(big, 0, -1):
        D[i - 1] = i / y - 1 / (D[i] + i / y)
    D = D[1:nmax + 1]
    ca, cb = D / m + n / x, m * D + n / x
    a = (ca * psi[1:] - psi[:-1]) / (ca * xi[1:] - xi[:-1])
    b = (cb * psi[1:] - psi[:-1]) / (cb * xi[1:] - xi[:-1])
    return a, b


def sphere_scattering(radius: float, fc: float, angle, eps_r=None):
    """``S1`` (H-plane) and ``S2`` (E-plane) at the scattering ``angle``
    (radians, 0 = forward, pi = backscatter)."""
    a, b = mie_coefficients(2 * np.pi * fc / SPEED_OF_LIGHT * radius, eps_r)
    mu = np.cos(np.asarray(angle, float))
    p0, p1 = np.zeros_like(mu), np.ones_like(mu)
    S1 = np.zeros(mu.shape, complex)
    S2 = np.zeros(mu.shape, complex)
    for i in range(1, len(a) + 1):
        tau = i * mu * p1 - (i + 1) * p0
        c = (2 * i + 1) / (i * (i + 1))
        S1 += c * (a[i - 1] * p1 + b[i - 1] * tau)
        S2 += c * (a[i - 1] * tau + b[i - 1] * p1)
        p0, p1 = p1, ((2 * i + 1) * mu * p1 - (i + 1) * p0) / i
    return S1, S2


def sphere_rcs(radius: float, fc: float, angle=np.pi, eps_r=None, plane: str = "E"):
    """Exact bistatic RCS (m^2) of a sphere in the ``"E"`` or ``"H"`` plane;
    the default angle is backscatter."""
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    S1, S2 = sphere_scattering(radius, fc, angle, eps_r)
    return 4 * np.pi / k ** 2 * np.abs(S2 if plane.upper() == "E" else S1) ** 2


def _outgoing(z, count: int):
    """``d/dz log(z h_n(z))`` for ``n = 1 ... count`` and outgoing waves (``exp(-i w t)``), ``(count, ...)``."""
    z = np.asarray(z, float)
    out = np.empty((count + 1,) + z.shape, complex)
    out[0] = 1j
    for n in range(1, count + 1):
        out[n] = -n / z + 1 / (n / z - out[n - 1])
    return out[1:]


def _standing(z, count: int):
    """``d/dz log(z j_n(z))`` for ``n = 1 ... count`` and a complex number ``z``."""
    top = max(count, int(np.ceil(abs(z)))) + 60
    out = np.zeros(top + 1, complex)
    for n in range(top, 0, -1):
        out[n - 1] = n / z - 1 / (out[n] + n / z)
    return out[1:count + 1]


def sphere_dipole(radius: float, fc: float, source, observer, moment=(0, 0, 1), eps_r=None, free: bool = True, most: int = 6000):
    """Exact electric field ``(M, 3)`` at the points ``observer (M, 3)`` around a sphere at the origin, from a small dipole antenna
    at ``source (3,)`` outside it, both at any height above the surface.

    ``moment (3,)``: direction of the dipole. The unit is that of the far field without the sphere, ``moment x exp(-j k R) / R`` for
    the part of the moment across the ray. ``eps_r=None`` is a perfect conductor, else ``eps' - j eps''``. ``free=False``: only what
    the sphere adds. ``most``: limit for the number of terms, which grows as both ends come close to the surface."""
    k = 2 * np.pi * fc / SPEED_OF_LIGHT
    S, P, p = np.asarray(source, float), np.atleast_2d(np.asarray(observer, float)), np.asarray(moment, float)
    r0, r = np.linalg.norm(S), np.linalg.norm(P, axis=1)
    if r0 <= radius or np.any(r <= radius):
        raise ValueError("the dipole and the observers must be outside the sphere")
    x = k * radius
    close = float(np.log(r0 * r.min() / radius ** 2))
    count = min(int(np.ceil(x + 4.05 * np.cbrt(x) + 10 + 45 / close)), most)
    # the coefficients times h_n(x)^2 stay finite: psi xi = i / (D3 - D1)
    D3, D1, n = _outgoing(x, count), _standing(complex(x), count), np.arange(1, count + 1)
    size = 1j / (D3 - D1) / x ** 2
    if eps_r is None:
        A, B = size * D1 / D3, size
    else:
        m = np.conj(np.sqrt(complex(eps_r)))
        D = _standing(m * x, count)
        A, B = size * (D / m - D1) / (D / m - D3), size * (m * D - D1) / (m * D - D3)
    up, up0 = P / r[:, None], S / r0
    c = up @ up0
    t, t0, w = up0 - c[:, None] * up, up - c[:, None] * up0, np.cross(up, up0)            # along the arc at both ends, and across it
    pr, pt, pw = p @ up0, t0 @ p, w @ p
    flat = p - (up @ p)[:, None] * up - pr * up0 + (c * pr)[:, None] * up
    turn = c[:, None] * p - up0 * (up @ p)[:, None]
    F, F0 = np.exp(1j * k * (r - radius)) * radius / r, np.exp(1j * k * (r0 - radius)) * radius / r0      # h_n(k r) / h_n(x)
    E = np.zeros((len(r), 3), complex)
    old, L, dold, d, ddold, dd = 0 * c, 1 + 0 * c, 0 * c, 0 * c, 0 * c, 0 * c                 # Legendre polynomials and derivatives
    G, G0 = np.full(len(r), 1j), 1j
    for i in n:
        # xi_n = xi_(n-1) (n / z - D3_(n-1)), and h_n = xi_n / z
        a, b = i / (k * r) - G, i / (k * r0) - G0
        F, F0 = F * a / (i / x - (D3[i - 2] if i > 1 else 1j)), F0 * b / (i / x - (D3[i - 2] if i > 1 else 1j))
        G, G0 = -i / (k * r) + 1 / a, -i / (k * r0) + 1 / b
        old, L = L, ((2 * i - 1) * c * L - (i - 1) * old) / i
        dold, d, ddold, dd = d, dold + (2 * i - 1) * old, dd, ddold + (2 * i - 1) * d
        q, f = i * (i + 1), (2 * i + 1) / (i * (i + 1)) * F * F0
        E += (A[i - 1] * f)[:, None] * ((q * q * L / (k * k * r * r0) * pr + q / (k * r) * G0 * d * pt)[:, None] * up
                                        + (G * q / (k * r0) * d * pr + G * G0 * dd * pt)[:, None] * t + (G * G0 * d)[:, None] * flat)
        E += (B[i - 1] * f)[:, None] * (d[:, None] * turn - (dd * pw)[:, None] * w)
    E = np.conj(-1j * k * E)
    if free:
        v = P - S
        R = np.linalg.norm(v, axis=1)
        v = v / R[:, None]
        g = 1 / (1j * k * R)
        z = v @ p
        E += (np.exp(-1j * k * R) / R)[:, None] * ((1 + g + g * g)[:, None] * (p - z[:, None] * v) - (2 * (g + g * g) * z)[:, None] * v)
    return E
