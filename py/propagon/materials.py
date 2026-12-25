"""Electromagnetic material properties for site-specific scenes.

Two libraries are built in, both with the real relative permittivity
``a * f^b`` and the conductivity ``c * f^d`` S/m (``f`` in GHz) and the complex
relative permittivity ``eps_r - j sigma / (2 pi f eps0)``:

* TR 38.901 V19.5.0 Table 7.6.8-1 (eqs. 7.6-40 to 7.6-42): ``"concrete"``,
  ``"brick"``, ``"plasterboard"``, ``"wood"``, ``"floorboard"``, ``"metal"`` and
  three grounds.
* ITU-R P.2040-4 (09/2025) Table 3, with several frequency bands per class up
  to 450 GHz: names with the prefix ``"itu-"``, e.g. ``"itu-glass"``,
  ``"itu-ceiling-board"``, ``"itu-chipboard"``, ``"itu-plywood"``,
  ``"itu-marble"``, ``"itu-vinyl-tile"``, ``"itu-carpet-tile"``,
  ``"itu-asphalt-concrete"``, ``"itu-clear-acrylic"`` (see :func:`itu_materials`).
  At a given frequency the band whose range contains it is used; where ranges
  overlap, the one centred closest (in log frequency) wins; outside every range
  the closest band is extrapolated with a warning (P.2040 notes that the ranges
  are indicative, except for the grounds).

Walls of finite thickness and multilayer structures (e.g. double glazing):
:func:`slab_coefficients` gives TE/TM reflection and transmission
coefficients of any stack of layers at any angle (ITU-R P.2040 Sec. 2.2.2 and
the ABCD formulation of its Attachment 1), and :meth:`Material.layers`
describes a stack.
"""
from __future__ import annotations

import warnings
from dataclasses import MISSING, dataclass, fields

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
    bands: tuple = ()            # extra (a, b, c, d, f_lo, f_hi) fits for other frequency ranges
    layers: tuple = ()           # ((material name or Material, thickness m), ...) of a layered wall
    source: str = ""
    absorber: bool = False       # perfect absorber: ends every path that meets it (2.13.1)
    surface: object = None       # wall with an inner structure, see propagon.fullwave.walls (7.2)

    def _fit(self, fc: float):
        """Coefficients (a, b, c, d, lo, hi) of the band used at ``fc``."""
        if not self.bands:
            return (self.a, self.b, self.c, self.d) + tuple(self.f_range_ghz)
        f = fc / 1e9
        allb = [(self.a, self.b, self.c, self.d) + tuple(self.f_range_ghz)] + [tuple(b) for b in self.bands]
        inside = [b for b in allb if b[4] <= f <= b[5]]
        cand = inside or allb

        def dist(b):
            mid = 0.5 * (np.log(b[4]) + np.log(b[5]))
            edge = 0.0 if b[4] <= f <= b[5] else min(abs(np.log(f / b[4])), abs(np.log(f / b[5])))
            return (edge, abs(np.log(f) - mid))
        return min(cand, key=dist)

    def relative_permittivity(self, fc: float) -> float:
        a, b = self._fit(fc)[:2]
        return float(a * (fc / 1e9) ** b)

    def conductivity(self, fc: float) -> float:
        c, d = self._fit(fc)[2:4]
        return float(c * (fc / 1e9) ** d)

    def permittivity(self, fc: float, warn: bool = True) -> complex:
        """Complex relative permittivity at ``fc`` [Hz]."""
        f = fc / 1e9
        lo, hi = self._fit(fc)[4:6]
        if warn and not lo <= f <= hi:
            warnings.warn(f"{self.name}: {self.source or 'Table 7.6.8-1'} gives this material for {lo:g}-{hi:g} GHz; "
                          f"{f:g} GHz is extrapolated", stacklevel=2)
        return complex(self.relative_permittivity(fc), -self.conductivity(fc) / (2 * np.pi * fc * EPS0))

    def transmission_loss_db(self, fc: float, thickness: float | None = None,
                             incidence_deg: float = 0.0) -> float:
        """Loss (dB) of a plane wave passing a homogeneous slab of this material
        (or its ``layers``), multiple internal reflections included (ITU-R
        P.2040 Sec. 2.2.2 / 3.4). At oblique ``incidence_deg`` the TE and TM
        powers are averaged."""
        if self.layers and thickness is None:
            lay = self
        else:
            d = self.thickness if thickness is None else thickness
            eps = self.permittivity(fc, warn=False)
            if self.permeability != 1.0:             # magnetic slab: normal-incidence formula
                mu = self.permeability
                n = np.sqrt(eps * mu)
                eta = np.sqrt(mu / eps)
                g = (eta - 1) / (eta + 1)
                q = 2 * np.pi * fc / 299792458.0 * n * d
                t = (1 - g ** 2) * np.exp(-1j * q) / (1 - g ** 2 * np.exp(-2j * q))
                return float(-20 * np.log10(max(abs(t), 1e-30)))
            lay = [(eps, d)]
        _, _, tte, ttm = slab_coefficients(lay, fc, np.array([np.cos(np.deg2rad(incidence_deg))]))
        p = 0.5 * (abs(tte[0]) ** 2 + abs(ttm[0]) ** 2)
        return float(-10 * np.log10(max(p, 1e-300)))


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
    # a perfect absorber: no reflection, transmission, diffraction or scattering;
    # it only casts radio shadows (Sionna RT's absorber-radio-material)
    Material("absorber", 1.0, 0.0, 0.0, 0.0, (0.001, 1000.0), thickness=0.0, absorber=True,
             source="perfect absorber"),
)}


# Default slab thicknesses (m) for transmission through the P.2040 classes.
# P.2040 Table 3 gives no thickness: these are Propagon's typical building values;
# pass ``thickness=`` or use :func:`layered_material` for a specific wall.
ITU_THICKNESS = {
    "itu-glass": 0.01, "itu-clear-acrylic": 0.01, "itu-plasterboard": 0.0125, "itu-ceiling-board": 0.015,
    "itu-chipboard": 0.018, "itu-plywood": 0.018, "itu-floorboard": 0.02, "itu-wood": 0.04,
    "itu-carpet-tile": 0.005, "itu-vinyl-tile": 0.003, "itu-marble": 0.03, "itu-metal": 0.002,
    "itu-brick": 0.2, "itu-concrete": 0.2,
}


def _load_itu():
    import json
    from pathlib import Path

    rows = json.loads((Path(__file__).parent / "data" / "p2040_materials.json").read_text(encoding="utf-8"))["rows"]
    groups: dict[str, list] = {}
    for r in rows:
        key = "itu-" + r["name"].split("(")[0].strip().lower().replace(" ", "-")
        groups.setdefault(key, []).append((r["a"], r["b"], r["c"], r["d"], *r["f_range_ghz"]))
    out = {}
    for key, bands in groups.items():
        first = bands[0]
        out[key] = Material(key, *first[:4], f_range_ghz=tuple(first[4:]), bands=tuple(bands[1:]),
                            thickness=ITU_THICKNESS.get(key, 0.2), source="ITU-R P.2040-4 Table 3")
    return out


ITU_MATERIALS: dict[str, Material] = _load_itu()
MATERIALS.update(ITU_MATERIALS)
BUILT_IN = frozenset(MATERIALS)


def itu_materials() -> dict:
    """The ITU-R P.2040-4 Table 3 classes (name -> :class:`Material`)."""
    return dict(ITU_MATERIALS)


def _layer_list(material, fc):
    m = get_material(material)
    if m.layers:
        return [(get_material(x).permittivity(fc, warn=False), float(t)) for x, t in m.layers]
    return [(m.permittivity(fc, warn=False), float(m.thickness))]


def slab_coefficients(layers, fc: float, cos_i):
    """Reflection and transmission of a stack of homogeneous layers in free space.

    ``layers`` is a :class:`Material` (one slab of ``Material.thickness``, or its
    ``layers``) or a list of ``(material or complex permittivity, thickness m)``.
    ``cos_i`` is the cosine of the incidence angle (array). Returns
    ``(R_TE, R_TM, T_TE, T_TM)`` with the Fresnel sign convention of ITU-R
    P.2040 eq. (31)-(32) (half-space limits equal :func:`fresnel` there), computed
    with the characteristic (ABCD) matrices of the layers (P.2040 Sec. 2.2.2 and
    Attachment 1; transmission referenced to the two faces of the stack)."""
    if isinstance(layers, (Material, str)):
        lay = _layer_list(layers, fc)
    else:
        lay = [((get_material(e).permittivity(fc, warn=False)) if isinstance(e, (str, Material)) else complex(e), float(t))
               for e, t in layers]
    c = np.clip(np.abs(np.asarray(cos_i, dtype=float)), 1e-9, 1.0)
    s2 = 1.0 - c ** 2
    k0 = 2 * np.pi * fc / 299792458.0
    out = []
    for pol in ("te", "tm"):
        y0 = c if pol == "te" else 1.0 / c
        M11 = np.ones_like(c, dtype=complex)
        M12 = np.zeros_like(c, dtype=complex)
        M21 = np.zeros_like(c, dtype=complex)
        M22 = np.ones_like(c, dtype=complex)
        for eps, t in lay:
            root = np.sqrt(eps - s2)
            root = np.where(root.imag > 0, -root, root)          # decaying wave for exp(+j w t)
            ym = root if pol == "te" else eps / root
            dl = k0 * root * t
            dl = dl.real + 1j * np.clip(dl.imag, -300.0, 300.0)   # opaque layers: avoid overflow
            a, b = np.cos(dl), 1j * np.sin(dl) / ym
            cc, dd = 1j * ym * np.sin(dl), np.cos(dl)
            M11, M12, M21, M22 = (M11 * a + M12 * cc, M11 * b + M12 * dd, M21 * a + M22 * cc, M21 * b + M22 * dd)
        den = y0 * M11 + y0 * y0 * M12 + M21 + y0 * M22
        r = (y0 * M11 + y0 * y0 * M12 - M21 - y0 * M22) / den
        tt = 2 * y0 / den
        out.append((r if pol == "te" else -r, tt))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def layered_material(name: str, layers, register: bool = True) -> Material:
    """A wall made of layers, e.g. double glazing
    ``layered_material("double-glazing", [("itu-glass", 0.006), ("vacuum", 0.012), ("itu-glass", 0.006)])``.
    Half-space uses (diffraction, ground) take the first layer's properties."""
    first = get_material(layers[0][0])
    m = Material(name, first.a, first.b, first.c, first.d, first.f_range_ghz,
                 thickness=float(sum(t for _, t in layers)), bands=first.bands,
                 layers=tuple((x if isinstance(x, str) else x.name if x.name in MATERIALS else x, float(t))
                              for x, t in layers), source=first.source)
    if register:
        register_material(m)
    return m


def get_material(m) -> Material:
    """Look up a material by name (case-insensitive, spaces or underscores allowed)
    or pass a :class:`Material` through."""
    if isinstance(m, Material):
        return m
    if m in MATERIALS:
        return MATERIALS[m]
    key = str(m).strip().lower().replace(" ", "-").replace("_", "-")
    if key in ("lunar-regolith", "martian-regolith"):                    # layered ground, made when first used (8.0)
        from .planets import regolith
        return regolith("moon" if key.startswith("lunar") else "mars")
    if key not in MATERIALS:
        raise KeyError(f"unknown material {m!r}; known: {', '.join(MATERIALS)}")
    return MATERIALS[key]


def register_material(material: Material):
    """Add a user-defined material class (e.g. from measurements)."""
    MATERIALS[material.name] = material
    return material


def material_to_dict(m: Material) -> dict:
    """All values of a material for a JSON file (:func:`material_from_dict` reads
    them back), with those of its layers that are not built in. A wall with an
    inner structure (``surface``) cannot be stored: a warning says so."""
    if m.surface is not None:
        warnings.warn(f"the inner structure of the wall {m.name!r} cannot be stored: it becomes a plain wall",
                      stacklevel=3)
    d = {}
    for f in fields(Material):
        v = getattr(m, f.name)
        if f.name in ("surface", "layers") or (f.name not in ("f_range_ghz", "thickness") and f.default is not MISSING
                                               and v == f.default):
            continue
        if f.name == "bands":
            v = [[float(x) for x in b] for b in v]
        elif isinstance(v, (tuple, list)):
            v = [float(x) for x in v]
        elif not isinstance(v, (str, bool)):
            v = float(v)
        d[f.name] = v
    if m.layers:
        d["layers"] = [[x if isinstance(x, str) and x in BUILT_IN else material_to_dict(get_material(x)), float(t)]
                       for x, t in m.layers]
    return d


def material_from_dict(d: dict) -> Material:
    """The material that :func:`material_to_dict` described. Unknown keys are ignored."""
    known = {f.name for f in fields(Material)} - {"surface"}
    kw = {k: v for k, v in d.items() if k in known}
    kw["f_range_ghz"] = tuple(kw.get("f_range_ghz", (0.001, 1000.0)))
    kw["bands"] = tuple(tuple(b) for b in kw.get("bands", ()))
    kw["layers"] = tuple((material_from_dict(x) if isinstance(x, dict) else x, float(t)) for x, t in kw.get("layers", ()))
    return Material(**kw)
