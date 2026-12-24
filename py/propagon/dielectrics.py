"""Permittivity of water, ice, snow and plants.

Complex relative permittivity ``eps' - j eps''`` at one or many frequencies:

* water, ice, dry and wet snow, plants above freezing: Recommendation ITU-R
  P.527-6 (09/2021), §§ 5.1.1, 5.1.3.1, 5.1.4 and 5.3.1;
* leaves and wood as in the tree model of Recommendation ITU-R P.833-10
  (09/2021), eq. (18) and Table 10.

They feed the drops, flakes, leaves and branches of :mod:`propagon.particles`.
"""
from __future__ import annotations

import numpy as np

__all__ = ["water", "ice", "snow", "plant", "leaf", "wood"]


def _debye(f, t_c):
    th = 300.0 / (t_c + 273.15) - 1
    es = 77.66 + 103.3 * th
    e1, ei = 0.0671 * es, 3.52 - 7.52 * th
    f1 = 20.20 - 146.4 * th + 316 * th ** 2
    return es, e1, ei, f1, 39.8 * f1


def water(fc, temperature_c: float = 15.0):
    """Pure water, two relaxations (P.527-6 eq. (6)-(13)), up to 1,000 GHz."""
    f = np.asarray(fc, float) / 1e9
    es, e1, ei, f1, f2 = _debye(f, temperature_c)
    return ei + (es - e1) / (1 + 1j * f / f1) + (e1 - ei) / (1 + 1j * f / f2)


def ice(fc, temperature_c: float = -5.0):
    """Pure ice from -60 to 0 degrees Celsius (P.527-6 eq. (28)-(34))."""
    f, t = np.asarray(fc, float) / 1e9, float(temperature_c)
    tk = t + 273.15
    th = 300.0 / tk - 1
    a = (0.00504 + 0.0062 * th) * np.exp(-22.1 * th)
    q = np.exp(-335.0 / tk)
    b = 0.0207 / tk * q / (q - 1) ** 2 + 1.16e-11 * f ** 2 + np.exp(-9.963 + 0.0372 * t)
    return 3.1884 + 0.00091 * t - 1j * (a / f + b * f)


def snow(fc, density: float = 0.1, wetness: float = 0.0, temperature_c: float = 0.0):
    """Snow of a dry ``density`` (g/cm3) with the volume share ``wetness`` of
    liquid water (P.527-6 eq. (51)-(55)); given there up to 100 GHz."""
    ei = ice(fc, min(temperature_c, 0.0))
    e = 1 + 1.9 * density if density <= 0.5 else 0.51 + 2.88 * density
    loss = 3 * -ei.imag * (density / 0.916) * e ** 2 * (2 * e + 1) / ((ei.real + 2 * e) * (ei.real + 2 * e ** 2))
    dry = e - 1j * loss
    if wetness <= 0:
        return dry
    w = water(fc, max(temperature_c, 0.0))
    b = w - 2 * dry - 3 * wetness * (w - dry)
    r = np.sqrt(b ** 2 + 8 * w * dry)
    r = np.where((-b + r).real > 0, r, -r)
    return (-b + r) / 4


def plant(fc, moisture: float = 0.6, temperature_c: float = 20.0):
    """Leaves and stems with the water share ``moisture`` of their weight
    (0 to 0.7), above freezing (P.527-6 eq. (73)-(77))."""
    f, m = np.asarray(fc, float) / 1e9, float(moisture)
    es, e1, ei, f1, f2 = _debye(f, temperature_c)
    free = m * (0.55 * m - 0.076)
    bound = 4.64 * m ** 2 / (1 + 7.36 * m ** 2)
    salt = ei + (es - e1) / (1 + 1j * f / f1) + (e1 - ei) / (1 + 1j * f / f2) - 22.86j / f
    return 1.7 - 0.74 * m + 6.16 * m ** 2 + free * salt + bound * (2.9 + 55 / (1 + np.sqrt(1j * f / (0.01 * f1))))


def leaf(fc):
    """Leaves in the tree model of P.833-10, eq. (18)."""
    f = np.asarray(fc, float) / 1e9
    return 3.1686 + 28.938 / (1 + 1j * f / 18) - 0.5672j / f


def wood(fc):
    """Living wood with 40 % moisture at 20 degrees Celsius (P.833-10 Table 10),
    linear between 1, 2.4, 5.8 and 30 GHz, constant outside."""
    f = np.asarray(fc, float) / 1e9
    grid = [1.0, 2.4, 5.8, 30.0]
    return np.interp(f, grid, [7.2, 6.2, 6.0, 5.3]) * (1 - 1j * np.interp(f, grid, [0.29, 0.30, 0.37, 0.43]))
