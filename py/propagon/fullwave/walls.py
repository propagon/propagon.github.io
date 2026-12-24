"""Walls with an inside, in the ray tracer.

The ray tracer knows walls made of flat layers. Hollow bricks, partition walls
on studs, reinforced concrete and windows with a patterned coating are not:
their inside repeats every few centimetres, about as long as the wave. This
module solves one period of such a wall (:class:`~propagon.fullwave.cell.Cell`)
and gives it to the ray tracer as a material::

    wall = fw.wall_material("hollow blocks", fw.hollow_blocks())
    scene.add_box(..., material=wall)                  # or name it anywhere a material goes
    rt = pg.RayTracer(scene, wall_model="slab", refraction=True)

Reflections and wall crossings then use the exact 2 x 2 matrices of the
structure for the direction of every ray. A period longer than half a
wavelength also sends power into other directions than the mirror direction,
like a grating does with light; the tracer adds these as paths of kind 8.

The dimensions in the ready-made walls are examples. Measure your wall.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from ..geometry import SPEED_OF_LIGHT, theta_hat, phi_hat
from .cell import METAL, Cell

__all__ = ["WallSurface", "wall_material", "hollow_blocks", "stud_wall", "reinforced_wall", "coated_window", "corrugated_sheet"]

KIND_GRATING = 8


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


class WallSurface:
    """What a periodic wall does to rays from any direction.

    ``axis``: ``"horizontal"`` when the ``x`` axis of the cell runs along the
    ground and its ``y`` axis up (hollow blocks, studs), ``"vertical"`` when
    ``x`` points up (corrugated sheets with horizontal waves, blinds). On roofs
    and floors "along the ground" is along the longest side. The wave
    always meets the upper face of the cell first. ``detail``: phase step (radians)
    between the directions solved in advance; rays between them are
    interpolated. ``orders=False`` leaves out the extra directions.
    ``order``, ``per_wave`` and ``grade`` go to :meth:`~propagon.fullwave.cell.Cell.solve`.
    """

    def __init__(self, cell: Cell, axis: str = "horizontal", detail: float = 0.3, orders: bool = True, **solver):
        if axis not in ("horizontal", "vertical"):
            raise ValueError("axis is 'horizontal' or 'vertical'")
        self.cell, self.axis, self.detail, self.orders, self.solver = cell, axis, float(detail), orders, solver
        if None in cell.period:
            solver.setdefault("per_wave", 2.2)
        else:                                                                 # a pattern along both axes: many more unknowns
            solver.setdefault("order", 2)
            solver.setdefault("per_wave", 4.0)
        self._store, self._mirror = {}, (cell.mirrored(0), cell.mirrored(1))

    def solution(self, fc, u):
        """:class:`~propagon.fullwave.cell.CellSolution` for a wave along ``u`` (cell axes, ``u[2] < 0``), stored."""
        key = (float(fc), round(float(u[0]), 6), round(float(u[1]), 6))
        if key not in self._store:
            th = np.degrees(np.arctan2(np.hypot(u[0], u[1]), -u[2]))
            self._store[key] = self.cell.solve(fc, min(th, 89.5), np.degrees(np.arctan2(u[1], u[0])), **self.solver)
        return self._store[key]

    def _tensor(self, fc, u, order, side):
        """Matrix for one direction; mirrored directions share a solution when the cell is symmetric."""
        flip = [-1 if m and v < 0 else 1 for m, v in zip(self._mirror, u)]
        s = self.solution(fc, np.array([flip[0] * u[0], flip[1] * u[1], u[2]]))
        T = s.tangential((order[0] * flip[0], order[1] * flip[1]), side)
        return T * np.outer(flip, flip)

    def _steps(self, fc):
        k0, t = 2 * np.pi * fc / SPEED_OF_LIGHT, self.cell.thickness
        return [min(cap, np.degrees(self.detail / (k0 * max(p or 0.0, t)))) for p, cap in zip(self.cell.period, (8.0, 8.0))]

    def tensors(self, fc, u, order=(0, 0), side="reflected"):
        """2 x 2 matrices ``(S, 2, 2)`` from the tangential field ``(E_x, E_y)``
        of waves along ``u (S, 3)`` to that of the outgoing ``order``."""
        u = np.atleast_2d(u)
        get = lambda q: self._tensor(fc, q, order, side)                      # noqa: E731
        a = np.degrees(np.arctan2(u[:, 0], -u[:, 2]))                         # along x, then towards y
        b = np.degrees(np.arcsin(np.clip(u[:, 1], -1, 1)))
        da, db = self._steps(fc)
        ia, ib = np.floor(a / da).astype(int), np.floor(b / db).astype(int)
        corners = {(i + p, j + q) for i, j in set(zip(ia.tolist(), ib.tolist())) for p in (0, 1) for q in (0, 1)}
        near = np.unique(np.round(u, 6), axis=0)
        if len(near) <= len(corners):                                         # few rays: solve their directions
            _, inv = np.unique(np.round(u, 6), axis=0, return_inverse=True)
            return np.array([get(q) for q in near])[inv.ravel()]
        T = {}
        for i, j in corners:
            x, y = np.radians(np.clip([i * da, j * db], -89.0, 89.0))
            T[i, j] = get(np.array([np.cos(y) * np.sin(x), np.sin(y), -np.cos(y) * np.cos(x)]))
        fa, fb = a / da - ia, b / db - ib
        out = np.zeros((len(u), 2, 2), complex)
        for p, wa in ((0, 1 - fa), (1, fa)):
            for q, wb in ((0, 1 - fb), (1, fb)):
                out += (wa * wb)[:, None, None] * np.array([T[i + p, j + q] for i, j in zip(ia.tolist(), ib.tolist())])
        return out

    def frame(self, normal, along=(1.0, 0.0, 0.0)):
        """Axes ``(S, 3, 3)`` (rows x, y, z) of the cell on a wall seen from the
        side of ``normal (S, 3)``; ``along``: the longest side, for level faces."""
        z = np.atleast_2d(normal)
        flat = np.abs(z[:, 2:]) > 0.9
        up = np.where(flat, np.cross([0.0, 0.0, 1.0], np.atleast_2d(along)), [[0.0, 0.0, 1.0]])
        up = _unit(up - np.sum(up * z, 1, keepdims=True) * z)
        if self.axis == "horizontal":
            return np.stack([np.cross(up, z), up, z], 1)
        return np.stack([up, np.cross(z, up), z], 1)

    def shift(self, order, fc):
        """What an order adds to the direction cosines along x and y."""
        lam = SPEED_OF_LIGHT / fc
        return np.array([lam / p * n if p else 0.0 for p, n in zip(self.cell.period, order)])

    def apply(self, M, ki, normal, fc, side="reflected", order=(0, 0), along=(1.0, 0.0, 0.0)):
        """Field vectors ``M (S, 3, C)`` of waves along ``ki (S, 3)`` after the
        wall, and the directions they leave in. ``along``: see :meth:`frame`."""
        n = np.where(np.sum(ki * normal, 1, keepdims=True) > 0, -normal, normal)
        F = self.frame(n, along)
        u = np.einsum("sij,sj->si", F, ki)
        T = self.tensors(fc, u, order, side)
        t = T @ np.einsum("sij,sjc->sic", F[:, :2], M)
        kt = u[:, :2] + self.shift(order, fc)
        kz = np.sqrt(np.maximum(1 - np.sum(kt ** 2, 1), 1e-12)) * (1 if side == "reflected" else -1)
        ez = -np.einsum("si,sic->sc", kt, t) / kz[:, None]
        out = np.einsum("sij,sic->sjc", F[:, :2], t) + F[:, 2, :, None] * ez[:, None]
        return out, np.einsum("sij,si->sj", F, np.c_[kt, kz])


def wall_material(name: str, cell: Cell, base=None, axis: str = "horizontal", register: bool = True, **options):
    """A :class:`~propagon.materials.Material` with the inside of ``cell``.

    ``base``: the plain material used where only a homogeneous one is possible
    (diffraction at edges, ``wall_model="half-space"``); by default the one that
    fills the cell. ``axis`` and ``options``: see :class:`WallSurface`."""
    from ..materials import Material, get_material, register_material
    base = cell.material if base is None else base
    if isinstance(base, (int, float, complex)):
        e = complex(base)
        base = Material(name, e.real, 0.0, max(-e.imag, 0.0) * 2 * np.pi * 1e9 * 8.8541878128e-12, 1.0)
    elif base == METAL:
        base = "itu-metal"
    m = dataclasses.replace(get_material(base), name=name, thickness=cell.thickness, surface=WallSurface(cell, axis, **options))
    return register_material(m) if register else m


def hollow_blocks(length: float = 0.39, thickness: float = 0.19, web: float = 0.03, holes: int = 2, rows: int = 1, material="itu-concrete") -> Cell:
    """A wall of hollow blocks or bricks with upright ``holes`` along the
    ``length`` of a block and ``rows`` of them through its ``thickness``;
    ``web`` is the thickness of the material between them (all in metres)."""
    p = length / holes                                                        # the pattern repeats with every hole
    c = Cell((p, None), thickness, material, name="hollow blocks")
    h = (thickness - (rows + 1) * web) / rows
    for r in range(rows):
        c.box((web / 2, p - web / 2), None, (web + r * (h + web), web + r * (h + web) + h), 1.0)
    return c


def stud_wall(spacing: float = 0.4, depth: float = 0.075, board: float = 0.0125, stud="metal", flange: float = 0.04, gauge: float = 0.001,
              filling=1.0, material="itu-plasterboard") -> Cell:
    """A partition wall: a board on both sides of upright studs. ``stud`` is
    ``"metal"`` for C-shaped sheet-metal studs with ``flange`` and ``gauge`` (sheet
    thickness), or a material for solid ones ``flange`` wide. ``filling``: air or insulation."""
    c = Cell((spacing, None), depth + 2 * board, material, name="stud wall")
    c.box(None, None, (board, board + depth), filling)
    if stud == METAL:
        x = 0.5 * spacing
        c.box((x, x + gauge), None, (board, board + depth), METAL)
        c.box((x, x + flange), None, (board, board + gauge), METAL)
        c.box((x, x + flange), None, (board + depth - gauge, board + depth), METAL)
    else:
        c.box((0.5 * (spacing - flange), 0.5 * (spacing + flange)), None, (board, board + depth), stud)
    return c


def reinforced_wall(thickness: float = 0.2, spacing: float = 0.15, radius: float = 0.006, cover: float = 0.03, layers: int = 2,
                    material="itu-concrete") -> Cell:
    """Concrete with upright steel bars in one or two ``layers``. A real mesh
    also has horizontal bars, which mostly act on horizontal polarisation."""
    c = Cell((spacing, None), thickness, material, name="reinforced wall")
    c.bar((spacing / 2, cover + radius), radius, steps=3)
    if layers > 1:
        c.bar((spacing / 2, thickness - cover - radius), radius, steps=3)
    return c


def coated_window(panes=(0.006, 0.012, 0.006), resistance: float = 4.0, pitch: float | None = None, line: float = 0.0002,
                  glass="itu-glass") -> Cell:
    """Double glazing (``panes``: glass, gap, glass in metres) with an
    energy-saving coating of ``resistance`` ohm per square on the inner side of
    the outer pane. ``pitch``: with a grid of uncoated lines ``line`` wide every
    ``pitch`` metres, as in windows made to let radio through."""
    t = sum(panes)
    c = Cell((pitch, pitch), t, 1.0, name="coated window")
    z = t - panes[0]
    c.box(None, None, (z, t), glass).box(None, None, (0, panes[-1]), glass)
    a = None if pitch is None else (line / 2, pitch - line / 2)
    return c.sheet(a, a, z, resistance)


def corrugated_sheet(period: float = 0.076, depth: float = 0.018, steps: int = 6) -> Cell:
    """Corrugated metal: a sine wave of ``period`` and ``depth`` (crest to trough), in ``steps`` steps per flank."""
    c = Cell((period, None), depth, 1.0, backing=METAL, name="corrugated sheet")
    for i in range(steps):                                                    # step i is filled where the wave is above it
        zm = (i + 0.5) / steps
        half = np.arccos(2 * zm - 1) / np.pi * period / 2
        c.box((period / 2 - half, period / 2 + half), None, (i * depth / steps, (i + 1) * depth / steps), METAL)
    return c


def grating_paths(rt, tx, rx, fc):
    """Paths over the extra directions of periodic walls: one record for the
    tracer, or ``None``. The point on the wall is where
    ``k d1 + k d2 + G . r`` is stationary (``G``: the order's wave vector along
    the wall); the field there spreads with the curvature of that phase."""
    lam, faces = SPEED_OF_LIGHT / fc, rt.faces
    recs = []
    for mu, mat in enumerate(rt.scene.materials):
        surf = getattr(mat, "surface", None)
        if surf is None or not surf.orders:
            continue
        top = [0 if p is None else int(np.floor(2 * p / lam - 1e-9)) for p in surf.cell.period]
        orders = [(m, n) for m in range(-top[0], top[0] + 1) for n in range(-top[1], top[1] + 1) if (m or n)
                  and np.linalg.norm(surf.shift((m, n), fc)) < 2]
        for f in np.nonzero(faces.material == mu)[0]:
            n, off = faces.normal[f], faces.offset[f]
            h1 = tx @ n - off
            if abs(h1) < 1e-6 or not orders:
                continue
            along = rt._longest_sides(np.array([f]))
            F = surf.frame((n * np.sign(h1))[None], along)[0]
            origin = n * off
            corner = np.min((rt.tris[faces.tri[f][faces.tri[f] >= 0]].reshape(-1, 3) - origin) @ F[:2].T, axis=0)
            q1, q2 = (tx - origin) @ F.T, (rx - origin) @ F.T
            for order in orders:
                g = surf.shift(order, fc)
                r, ok = _stationary(q1, q2, g)
                P = origin + r @ F[:2]
                i = np.nonzero(ok)[0]
                i = i[rt._inside_face(np.full(len(i), f), P[i])] if len(i) else i
                i = i[~rt._blocked(np.repeat(tx[None], len(i), 0), P[i])] if len(i) else i
                i = i[~rt._blocked(P[i], rx[i])] if len(i) else i
                if not len(i):
                    continue
                d1, d2 = np.linalg.norm(P[i] - tx, axis=1), np.linalg.norm(rx[i] - P[i], axis=1)
                ki = (P[i] - tx) / d1[:, None]
                th, ph = np.arccos(np.clip(ki[:, 2], -1, 1)), np.arctan2(ki[:, 1], ki[:, 0])
                same = q2[i, 2] > 0
                M = np.zeros((len(i), 3, 2), complex)
                ko = np.zeros((len(i), 3))
                for side, w in (("reflected", same), ("transmitted", ~same)):
                    if w.any() and not (side == "transmitted" and surf.cell.backing == METAL):
                        M0 = np.stack([theta_hat(th[w], ph[w]), phi_hat(ph[w])], -1)
                        M[w], ko[w] = surf.apply(M0, ki[w], np.repeat(n[None], w.sum(), 0), fc, side, order, along)
                t1, t2 = ki @ F[:2].T, ((rx[i] - P[i]) / d2[:, None]) @ F[:2].T
                H = ((np.eye(2) - t1[:, :, None] * t1[:, None]) / d1[:, None, None]
                     + (np.eye(2) - t2[:, :, None] * t2[:, None]) / d2[:, None, None])
                cos_o = np.abs(q2[i, 2]) / d2
                spread = cos_o / (d1 * d2 * np.sqrt(np.linalg.det(H)))
                loss = np.sqrt(1 - rt._scat(np.array([mu]))[0] ** 2)
                phase = np.exp(-2j * np.pi / lam * ((r[i] - corner) @ g))
                doa = -(rx[i] - P[i]) / d2[:, None]
                tr, pr = np.arccos(np.clip(doa[:, 2], -1, 1)), np.arctan2(doa[:, 1], doa[:, 0])
                Rb = np.stack([theta_hat(tr, pr), phi_hat(pr)], 1)
                A = np.einsum("sri,sic->src", Rb, M) * (lam / (4 * np.pi) * spread * loss * phase)[:, None, None]
                keep = np.abs(A).max((1, 2)) > 1e-8 * lam / (4 * np.pi * (d1 + d2))
                k = len(i)
                recs.append({key: v[keep] for key, v in dict(
                    rx=i, a=A, delay=(d1 + d2) / SPEED_OF_LIGHT, dod=ki, doa=doa, kind=np.full(k, KIND_GRATING), order=np.ones(k, int),
                    points=P[i][:, None], faces=np.full((k, 1), f), inter=np.ones((k, 1), int), ntrans=(~same).astype(int)).items()})
    if not recs:
        return None
    return {key: np.concatenate([r[key] for r in recs]) for key in recs[0]}


def _stationary(a, b, g, steps=40):
    """Points ``r (S, 2)`` of the plane that minimise ``|r - a| + |r - b| + g . r``
    for one point ``a (3,)`` and points ``b (S, 3)``; and where they exist."""
    ha, hb = max(abs(a[2]), 1e-9), np.maximum(np.abs(b[:, 2]), 1e-9)
    r = (a[:2] * hb[:, None] + b[:, :2] * ha) / (ha + hb)[:, None]
    val = lambda r: np.sqrt(np.sum((r - a[:2]) ** 2, 1) + ha ** 2) + np.sqrt(np.sum((r - b[:, :2]) ** 2, 1) + hb ** 2) + r @ g     # noqa: E731
    for _ in range(steps):
        d1, d2 = np.sqrt(np.sum((r - a[:2]) ** 2, 1) + ha ** 2)[:, None], np.sqrt(np.sum((r - b[:, :2]) ** 2, 1) + hb ** 2)[:, None]
        t1, t2 = (r - a[:2]) / d1, (r - b[:, :2]) / d2
        grad = t1 + t2 + g
        H = (np.eye(2) - t1[:, :, None] * t1[:, None]) / d1[..., None] + (np.eye(2) - t2[:, :, None] * t2[:, None]) / d2[..., None]
        s = -np.linalg.solve(H, grad[..., None])[..., 0]
        f0, slope, step = val(r), np.sum(grad * s, 1), np.ones(len(r))
        for _ in range(30):
            bad = val(r + step[:, None] * s) > f0 + 1e-4 * step * slope + 1e-12
            if not bad.any():
                break
            step[bad] *= 0.5
        r = r + step[:, None] * s
        r = np.clip(r, -1e6, 1e6)
        if np.abs(grad).max() < 1e-10:
            break
    d1, d2 = np.sqrt(np.sum((r - a[:2]) ** 2, 1) + ha ** 2)[:, None], np.sqrt(np.sum((r - b[:, :2]) ** 2, 1) + hb ** 2)[:, None]
    return r, np.abs((r - a[:2]) / d1 + (r - b[:, :2]) / d2 + g).max(1) < 1e-6
