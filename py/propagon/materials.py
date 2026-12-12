"""Electromagnetic material properties for site-specific scenes.

The built-in classes are TR 38.901 V19.5.0 Table 7.6.8-1 (taken from
ITU-R P.2040): the real relative permittivity is ``a * f^b`` and the
conductivity ``c * f^d`` S/m, with ``f`` in GHz (eqs. 7.6-41 and 7.6-42).
The complex relative permittivity is ``eps_r - j sigma / (2 pi f eps0)``
(eq. 7.6-40).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

EPS0 = 8.854187817e-12


@dataclass(frozen=True)
class Material:
    """A material class: ``eps_r = a f^b``, ``sigma = c f^d`` (f in GHz)."""

    name: str
    a: float
    b: float
    c: float
    d: float
    f_range_ghz: tuple = (0.001, 1000.0)
    thickness: float = 0.2       # m, used for transmission through a wall or object
    permeability: float = 1.0    # relative permeability mu_r

    def relative_permittivity(self, fc: float) -> float:
        return float(self.a * (fc / 1e9) ** self.b)

    def conductivity(self, fc: float) -> float:
        return float(self.c * (fc / 1e9) ** self.d)

    def permittivity(self, fc: float, warn: bool = True) -> complex:
        """Complex relative permittivity at ``fc`` [Hz]."""
        f = fc / 1e9
        lo, hi = self.f_range_ghz
        if warn and not lo <= f <= hi:
            warnings.warn(f"{self.name}: Table 7.6.8-1 gives this material for {lo:g}-{hi:g} GHz; "
                          f"{f:g} GHz is extrapolated", stacklevel=2)
        return complex(self.relative_permittivity(fc), -self.conductivity(fc) / (2 * np.pi * fc * EPS0))

    def transmission_loss_db(self, fc: float, thickness: float | None = None,
                             incidence_deg: float = 0.0) -> float:
        """Loss (dB) of a plane wave passing a homogeneous slab of this
        material (ITU-R P.2040 Sec. 3.4 single-layer slab, multiple internal
        reflections included). Normal incidence; ``incidence_deg`` lengthens
        the path through the slab by 1 / cos of the refraction angle."""
        d = self.thickness if thickness is None else thickness
        eps = self.permittivity(fc, warn=False)
        mu = self.permeability
        n = np.sqrt(eps * mu)
        eta = np.sqrt(mu / eps)
        g = (eta - 1) / (eta + 1)
        st = np.sin(np.deg2rad(incidence_deg)) / n
        d_eff = d / np.real(np.sqrt(1 - st ** 2))
        q = 2 * np.pi * fc / 299792458.0 * n * d_eff
        t = (1 - g ** 2) * np.exp(-1j * q) / (1 - g ** 2 * np.exp(-2j * q))
        return float(-20 * np.log10(max(abs(t), 1e-30)))


# TR 38.901 V19.5.0 Table 7.6.8-1
MATERIALS: dict[str, Material] = {m.name: m for m in (
    Material("vacuum", 1.0, 0.0, 0.0, 0.0, (0.001, 1000.0)),
    Material("concrete", 5.31, 0.0, 0.0326, 0.8095, (1.0, 100.0)),
    Material("brick", 3.75, 0.0, 0.038, 0.0, (1.0, 10.0)),
    Material("plasterboard", 2.94, 0.0, 0.0116, 0.7076, (1.0, 100.0)),
    Material("wood", 1.99, 0.0, 0.0047, 1.0718, (0.001, 100.0)),
    Material("floorboard", 3.66, 0.0, 0.0044, 1.3515, (50.0, 100.0)),
    Material("metal", 1.0, 0.0, 1e7, 0.0, (1.0, 100.0)),
    Material("very-dry-ground", 3.0, 0.0, 0.00015, 2.52, (1.0, 10.0)),
    Material("medium-dry-ground", 15.0, -0.1, 0.035, 1.63, (1.0, 10.0)),
    Material("wet-ground", 30.0, -0.4, 0.15, 1.30, (1.0, 10.0)),
)}


def get_material(m) -> Material:
    """Look up a material by name (case-insensitive, spaces or underscores allowed)
    or pass a :class:`Material` through."""
    if isinstance(m, Material):
        return m
    key = str(m).strip().lower().replace(" ", "-").replace("_", "-")
    if key not in MATERIALS:
        raise KeyError(f"unknown material {m!r}; known: {', '.join(MATERIALS)}")
    return MATERIALS[key]


def register_material(material: Material):
    """Add a user-defined material class (e.g. from measurements)."""
    MATERIALS[material.name] = material
    return material
