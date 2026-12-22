"""Shapes and materials of road users (3.1): car bodies and people."""
from __future__ import annotations

import numpy as np

from ..materials import EPS0, MATERIALS, Material, register_material
from ..objects import SceneObject

# side view of each body: (x along the length from the rear, z over the height), both 0 to 1.
# Propagon's own simple shapes; the outer dimensions are those of propagon.objects.
_PROFILE = {
    "car": [(0, .17), (1, .17), (1, .50), (.76, .60), (.60, 1), (.25, 1), (.05, .64), (0, .60)],
    "van": [(0, .12), (1, .12), (1, .45), (.87, .55), (.74, 1), (0, 1)],
    "bus": [(0, .10), (1, .10), (1, .90), (.98, 1), (0, 1)],
    "truck": [(0, .25), (.82, .25), (.82, .12), (1, .12), (1, .80), (.97, .88), (.84, .88), (.84, 1), (0, 1)],
}

# 4-Cole-Cole parameters of dry skin (Gabriel, Lau and Gabriel 1996), as tabulated in
# arXiv:2604.06225 Table 1: eps_inf, sigma (S/m), then (delta eps, tau in s, alpha)
_SKIN = (4.0, 2.0e-4, ((32.0, 7.23e-12, 0.0), (1100.0, 32.48e-9, 0.20)))


def skin_permittivity(fc) -> complex:
    """Complex relative permittivity of dry skin at ``fc`` (Hz): the Cole-Cole
    model of Gabriel et al. (1996), measured up to 20 GHz and extrapolated above."""
    w = 2 * np.pi * np.asarray(fc, float)
    e_inf, sig, terms = _SKIN
    e = e_inf + sig / (1j * w * EPS0)
    for d, tau, al in terms:
        e = e + d / (1 + (1j * w * tau) ** (1 - al))
    return complex(e) if np.ndim(fc) == 0 else e


def _fit_skin(edges=(0.5, 1.5, 4, 9, 18, 32, 55, 100)):
    """Power laws ``a f^b``, ``c f^d`` through the model at the ends of each band."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        e = skin_permittivity(np.array([lo, hi]) * 1e9)
        er, sg = e.real, -e.imag * 2 * np.pi * np.array([lo, hi]) * 1e9 * EPS0
        b, d = (np.log(x[1] / x[0]) / np.log(hi / lo) for x in (er, sg))
        out.append((float(er[0] / lo ** b), float(b), float(sg[0] / lo ** d), float(d), float(lo), float(hi)))
    return out


def _skin() -> Material:
    b = _fit_skin()
    return Material("skin", *b[0][:4], f_range_ghz=b[0][4:], thickness=0.25, bands=tuple(b[1:]),
                    source="dry skin, Gabriel et al. 1996 Cole-Cole model (measured to 20 GHz, extrapolated to 100 GHz)")


if "skin" not in MATERIALS:
    register_material(_skin())


def _extrude(profile, L, W, H):
    """Closed mesh of a side view swept over the width."""
    from ..scene import triangulate
    p = np.array(profile, float) * [L, H] - [L / 2, 0]
    n = len(p)
    V = np.vstack([np.c_[p[:, 0], np.full(n, -W / 2), p[:, 1]], np.c_[p[:, 0], np.full(n, W / 2), p[:, 1]]])
    T = np.asarray(triangulate(p), int).reshape(-1, 3)
    F = [*T, *(T[:, ::-1] + n)]
    for i in range(n):
        j = (i + 1) % n
        F += [(i, i + n, j), (j, i + n, j + n)]
    F = np.array(F, int)
    t = V[F]                                                          # outward normals
    if np.einsum("ij,ij->", t[:, 0], np.cross(t[:, 1], t[:, 2])) < 0:
        F = F[:, ::-1]
    return V, F


def road_user(kind: str, name: str | None = None, dims=None, shape: str = "body", **kw) -> SceneObject:
    """A car, van, bus, truck, pedestrian or child as a scene object, its length
    along the local x axis, standing on its position.

    ``shape="body"`` gives vehicles a simple body with bonnet, windscreen and
    roof (a metal mesh); ``"box"`` the plain boxes of :mod:`propagon.objects`.
    People are boxes of the TR 38.901 Rel-19 sensing-target size (0.5 by 0.5
    by 1.75 m, child 0.2 by 0.3 by 1.0 m) of the material ``"skin"``; clothing
    is not modelled."""
    from .traffic import DIMENSIONS
    if kind not in DIMENSIONS:
        raise ValueError(f"unknown road user {kind!r}; one of {', '.join(DIMENSIONS)}")
    if shape not in ("body", "box"):
        raise ValueError("shape is 'body' or 'box'")
    L, W, H = DIMENSIONS[kind] if dims is None else dims
    person = kind in ("pedestrian", "child")
    kw.setdefault("material", "skin" if person else "itu-metal")
    if person or shape == "box":
        fp = [[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]]
        o = SceneObject(name or kind, footprint=fp, height=H, **kw)
    else:
        V, F = _extrude(_PROFILE[kind], L, W, H)
        o = SceneObject(name or kind, vertices=V, faces=F, **kw)
    o.category, o.road_user, o.dims = kind, True, (float(L), float(W), float(H))
    return o
