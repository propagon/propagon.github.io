"""Mesh tools for site-specific scenes: all-hit intersections, in-object
attenuation, diffraction through a Fresnel-zone ray bundle and mesh helpers.

* :func:`intersect` returns every crossing of segments with a
  :class:`~propagon.scene.Scene` (number of hits, first and last
  interaction points, the hit triangles and their positions as fractions of
  the segment), not only the first one.
* :func:`penetration_loss` adds up the material transmission losses
  (:meth:`Material.transmission_loss_db`, ITU-R P.2040 slab) of all
  crossings, or a loss per metre inside objects.
* :func:`diffraction_loss` estimates the loss of a link whose Fresnel
  ellipsoid is partly obstructed. A bundle of rays runs along curves of
  constant Fresnel parameter (nu_x, nu_y) between TX and RX (offset
  ``nu * sqrt(lambda d1 d2 / (2 d))`` from the LOS line); each ray carries
  the complex Huygens-Fresnel weight of its cell, so the received field is
  the paraxial Fresnel-Kirchhoff integral over the unobstructed part: exact
  (up to the cell size) for any opaque screen in one plane, including the
  knife edge of ITU-R P.526, and an approximation for obstacles spread
  along the path. Propagon's own formulation.
* :func:`icosphere`, :func:`subdivide`, :func:`reduce_to_rays`,
  :func:`read_stl`, :func:`weld` (merge duplicate vertices, drop degenerate
  triangles), :func:`split_objects` (connected parts) and :func:`shift`.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .scene import Scene

C0 = 299792458.0


# --------------------------------------------------------------------------- #
# intersections
# --------------------------------------------------------------------------- #

def intersect(scene: Scene, a, b, max_hits: int = 32) -> dict:
    """All crossings of the segments ``a -> b`` (``(3,)`` or ``(N, 3)``) with
    the scene.

    Returns a dict with ``los`` (N,) bool, ``n_hits`` (N,), ``first`` and
    ``last`` (N, 3) interaction points (NaN without hits), ``fractions`` and
    ``triangles``: lists of per-segment arrays with the hit positions as a
    fraction of the segment length (sorted) and the triangle indices.
    """
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    a, b = np.broadcast_arrays(a, b)
    N = len(a)
    d = b - a
    L = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    frac = [[] for _ in range(N)]
    tri = [[] for _ in range(N)]
    start = np.zeros(N)
    active = np.arange(N)
    step = 1e-4 / L  # 0.1 mm beyond each hit
    for _ in range(max_hits):
        if not len(active):
            break
        o = a[active] + start[active, None] * d[active]
        t, idx = scene.cast(o, d[active], t_max=1.0 - start[active] - 1e-6)
        hit = np.isfinite(t)
        for k in np.nonzero(hit)[0]:
            r = active[k]
            f = start[r] + t[k]
            frac[r].append(f)
            tri[r].append(int(idx[k]))
            start[r] = f + step[r]
        active = active[hit]
    fr = [np.asarray(x) for x in frac]
    n_hits = np.array([len(x) for x in fr])
    first = np.full((N, 3), np.nan)
    last = np.full((N, 3), np.nan)
    for i in np.nonzero(n_hits)[0]:
        first[i] = a[i] + fr[i][0] * d[i]
        last[i] = a[i] + fr[i][-1] * d[i]
    return dict(los=n_hits == 0, n_hits=n_hits, first=first, last=last, fractions=fr,
                triangles=[np.asarray(x, int) for x in tri])


def _incidence(tris, idx, d):
    if not len(idx):
        return np.zeros(0)
    t = tris[idx]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    u = d / max(np.linalg.norm(d), 1e-12)
    return np.rad2deg(np.arccos(np.clip(np.abs(n @ u), 0, 1)))


def penetration_loss(scene: Scene, a, b, fc: float, mode: str = "crossings",
                     db_per_m: float | None = None, hits: dict | None = None) -> np.ndarray:
    """Penetration loss (dB) along the segments ``a -> b``.

    ``mode="crossings"``: every crossed face adds half the transmission loss
    of its material slab (entering and leaving an object makes one wall),
    with the incidence angle of the face. ``mode="per_meter"``: ``db_per_m``
    times the length inside objects (between entry and exit pairs).
    """
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    a, b = np.broadcast_arrays(a, b)
    h = hits or intersect(scene, a, b)
    tris, mats, _, _ = scene.triangles()
    out = np.zeros(len(a))
    for i in range(len(a)):
        fr, ti = h["fractions"][i], h["triangles"][i]
        if not len(fr):
            continue
        d = b[i] - a[i]
        if mode == "per_meter":
            if db_per_m is None:
                raise ValueError("give db_per_m for mode='per_meter'")
            inside = np.sum(fr[1::2][: len(fr) // 2] - fr[0::2][: len(fr) // 2]) * np.linalg.norm(d)
            out[i] = db_per_m * inside
        else:
            inc = _incidence(tris, ti, d)
            out[i] = sum(0.5 * scene.materials[mats[t]].transmission_loss_db(fc, incidence_deg=min(g, 80))
                         for t, g in zip(ti, inc))
    return out


# --------------------------------------------------------------------------- #
# Fresnel-bundle diffraction
# --------------------------------------------------------------------------- #

def knife_edge_loss_db(nu):
    """ITU-R P.526-15 eq. (31) approximation of the single knife-edge loss J(nu)."""
    nu = np.asarray(nu, dtype=float)
    j = 6.9 + 20 * np.log10(np.sqrt((nu - 0.1) ** 2 + 1) + nu - 0.1)
    return np.where(nu > -0.78, j, 0.0)


def _fresnel_cells(n: int, nu_max: float, sub: int = 64):
    """Cell centres and complex Huygens-Fresnel weights of ``n`` cells on
    [-nu_max, nu_max]: the integral of exp(-j pi t^2 / 2) over each cell
    divided by its full-line value (1 - j); the two outer cells also carry
    the tails beyond +-nu_max, so the weights sum to 1."""
    edges = np.linspace(-nu_max, nu_max, n + 1)
    t = edges[:-1, None] + (edges[1:] - edges[:-1])[:, None] * (np.arange(sub) + 0.5)[None] / sub
    g = np.exp(-1j * np.pi * t ** 2 / 2).mean(1) * np.diff(edges)
    tail = ((1 - 1j) - g.sum()) / 2
    g[0] += tail
    g[-1] += tail
    return 0.5 * (edges[1:] + edges[:-1]), g / (1 - 1j)


def diffraction_loss(scene: Scene, tx, rx, fc: float, n_rays: int = 32, nu_max: float = 4.0,
                     n_steps: int = 13, transmission: bool = False, return_details: bool = False):
    """Diffraction (and optionally transmission) loss in dB of the links
    ``tx -> rx`` (``(3,)`` or ``(N, 3)``).

    A bundle of ``n_rays`` x ``n_rays`` rays covers the Fresnel parameters
    (nu_x, nu_y) in [-nu_max, nu_max]^2; ray (i, j) follows the curve of
    constant Fresnel parameters from TX to RX (offset ``nu sqrt(lambda d1 d2
    / (2 d))`` from the LOS line along a horizontal and a perpendicular
    axis) as a polyline of ``n_steps`` segments. Its weight is the
    Huygens-Fresnel (Fresnel-Kirchhoff, paraxial) integral over its cell, so
    for an opaque screen in one plane the received field is exact up to the
    cell size: a straight edge gives the knife-edge loss of ITU-R P.526
    (Fresnel integrals) and any screen shape is handled. Obstacles at
    different distances are combined by blocking a ray wherever it is hit,
    which approximates multiple-edge diffraction. With ``transmission``
    blocked rays pass with the material slab losses of the faces they cross.
    0 dB when the whole bundle is free; at most about 60 dB.
    """
    tx = np.atleast_2d(np.asarray(tx, dtype=float))
    rx = np.atleast_2d(np.asarray(rx, dtype=float))
    tx, rx = np.broadcast_arrays(tx, rx)
    lam = C0 / fc
    nu1, w1 = _fresnel_cells(n_rays, nu_max)
    NX, NY = np.meshgrid(nu1, nu1, indexing="ij")
    W = np.outer(w1, w1).ravel()
    nux, nuy = NX.ravel(), NY.ravel()
    s = np.linspace(0, 1, n_steps + 1)
    losses, details = [], []
    for k in range(len(tx)):
        d = rx[k] - tx[k]
        L = np.linalg.norm(d)
        u = d / L
        hx = np.cross([0.0, 0.0, 1.0], u)
        if np.linalg.norm(hx) < 1e-6:
            hx = np.array([1.0, 0.0, 0.0])
        hx /= np.linalg.norm(hx)
        vy = np.cross(u, hx)
        r = np.sqrt(lam * s * (1 - s) * L / 2)                       # metres per unit nu
        pts = (tx[k][None, None] + (s * L)[None, :, None] * u
               + (nux[:, None] * r[None])[..., None] * hx + (nuy[:, None] * r[None])[..., None] * vy)
        a = pts[:, :-1].reshape(-1, 3)
        b = pts[:, 1:].reshape(-1, 3)
        if transmission:
            h = intersect(scene, a, b)
            att = penetration_loss(scene, a, b, fc, hits=h).reshape(len(W), n_steps).sum(1)
            amp = 10 ** (-att / 20)
        else:
            free = np.atleast_1d(scene.is_los(a, b))
            amp = free.reshape(len(W), n_steps).all(1).astype(float)
        A = abs(np.sum(W * amp))
        losses.append(min(-20 * np.log10(max(A, 1e-10)), 60.0))
        details.append(dict(nu_x=nux, nu_y=nuy, weights=W, amplitude=amp))
    out = np.asarray(losses)
    out = out if len(out) > 1 else float(out[0])
    return (out, details) if return_details else out


# --------------------------------------------------------------------------- #
# mesh helpers
# --------------------------------------------------------------------------- #

def icosphere(subdivisions: int = 2, radius: float = 1.0, center=(0.0, 0.0, 0.0)):
    """Geodesic sphere (vertices, faces): an icosahedron whose faces are split
    ``subdivisions`` times, vertices projected to the sphere. Its vertices
    make an almost uniform ray-launching grid (10 * 4^n + 2 points)."""
    t = (1 + np.sqrt(5)) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(int(subdivisions)):
        v, f = subdivide(v, f)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * radius + np.asarray(center, float), f


def subdivide(vertices, faces, max_edge: float | None = None):
    """Split every triangle into four (midpoints shared between neighbours).
    With ``max_edge`` repeat until no edge is longer."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=int)
    while True:
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        ue, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.reshape(3, -1).T
        mid = len(v) + np.arange(len(ue))
        v = np.vstack([v, 0.5 * (v[ue[:, 0]] + v[ue[:, 1]])])
        m01, m12, m20 = mid[inv[:, 0]], mid[inv[:, 1]], mid[inv[:, 2]]
        f = np.vstack([np.c_[f[:, 0], m01, m20], np.c_[m01, f[:, 1], m12],
                       np.c_[m20, m12, f[:, 2]], np.c_[m01, m12, m20]])
        if max_edge is None:
            return v, f
        el = np.linalg.norm(v[f] - v[np.roll(f, 1, axis=1)], axis=2).max()
        if el <= max_edge:
            return v, f


def _scene_from(tris, mats_idx, materials, origin=None):
    s = Scene(origin=origin)
    for m in np.unique(mats_idx):
        t = tris[mats_idx == m]
        v = t.reshape(-1, 3)
        s.add_mesh(v, np.arange(len(v)).reshape(-1, 3), material=materials[m])
    return s


def reduce_to_rays(scene: Scene, a, b, margin: float = 5.0) -> Scene:
    """A copy of the scene with only the triangles that touch the bounding box
    of the segments ``a -> b`` (enlarged by ``margin`` metres): speeds up
    many casts in a small part of a large map."""
    pts = np.vstack([np.atleast_2d(a), np.atleast_2d(b)])
    lo, hi = pts.min(0) - margin, pts.max(0) + margin
    tris, mats, _, _ = scene.triangles()
    keep = np.all(tris.max(1) >= lo, 1) & np.all(tris.min(1) <= hi, 1)
    return _scene_from(tris[keep], mats[keep], scene.materials, scene.origin)


def weld(vertices, faces, tol: float = 1e-6):
    """Merge vertices closer than ``tol`` and drop degenerate or duplicate faces."""
    v = np.asarray(vertices, dtype=float)
    q = np.round(v / tol).astype(np.int64)
    _, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    f = inv.reshape(-1)[np.asarray(faces, int)]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[ok]
    _, keep = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    return v[idx], f[np.sort(keep)]


def split_objects(vertices, faces) -> list:
    """Connected parts of a mesh (faces sharing vertices), as a list of
    ``(vertices, faces)`` pairs."""
    v, f = weld(vertices, faces)
    parent = np.arange(len(v))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in f:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[rc] = ra
    roots = np.array([find(x) for x in range(len(v))])
    out = []
    for r in np.unique(roots[f[:, 0]]):
        sel = f[roots[f[:, 0]] == r]
        used, new = np.unique(sel, return_inverse=True)
        out.append((v[used], new.reshape(-1, 3)))
    return out


def shift(scene: Scene, offset) -> Scene:
    """A copy of the scene moved by ``offset`` (3,) metres."""
    tris, mats, _, _ = scene.triangles()
    return _scene_from(tris + np.asarray(offset, float), mats, scene.materials, scene.origin)


def read_stl(path):
    """Vertices and faces of an ASCII or binary STL file (vertices are welded)."""
    raw = Path(path).read_bytes()
    tris = None
    if len(raw) >= 84:
        n = struct.unpack_from("<I", raw, 80)[0]
        if 84 + 50 * n == len(raw):
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            tris = np.frombuffer(raw, dtype=dt, count=n, offset=84)["v"].astype(float)
    if tris is None:
        vals = [ln.split()[1:4] for ln in raw.decode("ascii", errors="replace").splitlines()
                if ln.strip().startswith("vertex")]
        tris = np.array(vals, float).reshape(-1, 3, 3)
    v = tris.reshape(-1, 3)
    return weld(v, np.arange(len(v)).reshape(-1, 3))
