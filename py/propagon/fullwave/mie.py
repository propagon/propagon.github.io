"""Exact scattering of a plane wave by a sphere (Mie series), the reference for
the solvers. Written from Bohren and Huffman, "Absorption and Scattering of
Light by Small Particles" (1983), Chapter 4."""
from __future__ import annotations

import numpy as np

from ..geometry import SPEED_OF_LIGHT

__all__ = ["mie_coefficients", "sphere_scattering", "sphere_rcs"]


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
