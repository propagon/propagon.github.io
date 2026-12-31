"""Ready-made places under the ground: metro, road and railway tunnels, mines, caves, fields, and the Moon and Mars.

::

    from propagon import underground as ug

    list(ug.places())                                  # their short names
    metro = ug.place("elizabeth-line")
    print(metro.what, metro.sizes, metro.source)       # what is published, what is assumed, and where it is from
    f = metro.line().solve(metro.fc, tx=metro.tx)
    f.loss(300, *metro.rx)                             # dB after 300 m
    metro.line(train=(200, 0))                         # the same tunnel with a train from 200 m on

    street = ug.place("moon-settlement")
    street.line().solve(2.4e9, tx=street.tx).branch(0, "left").loss(10, 0, 1.5)    # 10 m into the first side street
    ug.roof_loss(450e6, street.rock, street.roof)      # straight up through the rock

    field = ug.place("farm-field")
    field.earth().loss(field.fc, field.points["sensor"], [field.points["mast"]])
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
from pathlib import Path

import numpy as np

from . import shapes
from .earth import Earth, Loop
from .ground import ohmic, soil
from .line import Crossing, Line, Piece, Rough

__all__ = ["Place", "places", "place", "rock"]


def rock(permittivity: float, loss_tangent: float):
    """Dry rock with the same loss tangent at all frequencies, as a material: a complex relative permittivity."""
    if permittivity < 1 or loss_tangent < 0:
        raise ValueError("a permittivity of at least 1 and a loss tangent of at least 0, please")
    return complex(permittivity, -permittivity * loss_tangent)


def _moon(fc):
    # ITU-R P.2170-0, eqs. (C-9) and (C-10), for solid rock of 3.0 g/cm3 with 11 % of iron and titanium oxides, as propagon.planets.rock
    return 1.919 ** 3 * (1 - 1j * 10 ** ((0.0086e-9 * np.asarray(fc, float) + 0.1833) * 3 + 0.038 * 11 - 3.26))


def _material(m):
    if isinstance(m, str):
        if m == "ice":
            from ..dielectrics import ice
            return lambda fc: ice(fc, 0.0)
        return m
    (kind, v), = m.items()
    if kind == "world":
        # Mars: loss tangent 1/70.4 seen by the radar of Perseverance in the volcanic floor of Jezero crater (Eide et al., Geophys. Res. Lett. 50, 2023)
        return _moon if v == "moon" else rock(7.07, 1 / 70.4)
    return {"ohmic": ohmic, "rock": rock, "soil": soil}[kind](*v)


@dataclasses.dataclass(frozen=True)
class Place:
    """One place. ``what`` it is, its ``sizes`` with what is published and what is assumed, ``source`` links.
    ``fc``: the frequency (Hz) that is usual there. Tunnels have ``tx`` and ``rx``, antenna places ``(y, z)``, and maybe a ``roof``, metres of
    rock above; ground has named ``points`` ``(x, y, z)``."""

    id: str
    world: str
    group: str
    name: str
    what: str
    sizes: str
    source: tuple
    fc: float
    data: dict = dataclasses.field(repr=False)

    @property
    def tunnel(self) -> bool:
        """True for tunnels and caves, False for links through soil and rock."""
        return "pieces" in self.data

    @property
    def tx(self) -> tuple:
        return tuple(self.data["tx"])

    @property
    def rx(self) -> tuple:
        return tuple(self.data["rx"])

    @property
    def roof(self):
        return self.data.get("roof")

    @property
    def points(self) -> dict:
        return {k: tuple(v) for k, v in self.data["points"].items()}

    @property
    def rock(self):
        """Material of the walls, or of the uppermost layer of the ground."""
        return _material(self.data["walls"] if self.tunnel else self.data["layers"][0][0])

    @property
    def shape(self) -> shapes.Shape:
        """Cross-section of the first piece."""
        name, *size = self.data["pieces"][0]["shape"]
        return getattr(shapes, name)(*size)

    def line(self, train=None, plain: bool = False) -> Line:
        """The tunnel as a :class:`Line`. ``train``: ``(from, y)``, where the usual train of this place starts (m) and how far
        its middle is left of the middle of the tunnel. ``plain``: take rectangles of the same area, which are solved faster."""
        if not self.tunnel:
            raise ValueError(f"{self.name} is ground without a tunnel: use earth()")
        out = []
        for p in self.data["pieces"]:
            if "crossing" in p:
                out.append(Crossing(*p["crossing"]))
                continue
            s = getattr(shapes, p["shape"][0])(*p["shape"][1:])
            out.append(Piece(p["length"], s.equal_rectangle() if plain else s, p.get("radius", math.inf)))
        if train is not None:
            out = self._with_train(out, *train)
        r = self.data.get("rough")
        return Line(out, walls=self.rock, floor=_material(self.data["floor"]) if "floor" in self.data else None, rough=Rough(*r) if r else None)

    def _with_train(self, pieces, start, y=0.0):
        if "box" not in self.data:
            raise ValueError(f"no train is given for {self.name}: add a Box to a Piece")
        _, w, h, m, length = self.data["box"]
        out, x = [], 0.0
        for p in pieces:
            cuts = [0.0] + [c - x for c in (start, start + length) if 0 < c - x < p.length] + [p.length]
            for a, b in zip(cuts, cuts[1:]):
                inside = start <= x + (a + b) / 2 <= start + length and isinstance(p, Piece)
                out.append(p if len(cuts) == 2 and not inside else
                           dataclasses.replace(p, length=b - a, boxes=(shapes.Box(y, w, h, m),) if inside else p.boxes))
            x += p.length
        return out

    def earth(self) -> Earth:
        """The ground as an :class:`Earth`: that of this place, or a tunnel's rock under the open surface."""
        if self.tunnel:
            return Earth([(self.rock, None)])
        more = {"air": _material(self.data["air"])} if "air" in self.data else {}
        return Earth([(_material(m), t) for m, t in self.data["layers"]], **more)

    def coil(self, point: str) -> Loop:
        """The usual coil of a rescue place, level at one of its :attr:`points`. ``data["power"]`` has its power in W."""
        if "coil" not in self.data:
            raise ValueError(f"no coil is given for {self.name}")
        radius, turns, wire = self.data["coil"]
        return Loop(self.points[point], radius, turns, wire=wire)


@functools.lru_cache(maxsize=1)
def _all():
    rows = json.loads((Path(__file__).parent.parent / "data" / "underground_places.json").read_text(encoding="utf-8"))["places"]
    keys = ("id", "world", "group", "name", "what", "sizes", "fc")
    return {r["id"]: Place(**{k: r[k] for k in keys}, source=tuple(r["source"]), data=r) for r in rows}


def places(world: str | None = None, group: str | None = None) -> dict:
    """All :class:`Place` by their short names; only those of a ``world`` (``"earth"``, ``"moon"``, ``"mars"``) or a ``group`` (``"trains"``,
    ``"roads"``, ``"mines"``, ``"caves"``, ``"science"``, ``"soil"``, ``"rescue"``, ``"worlds"``)."""
    return {k: p for k, p in _all().items() if world in (None, p.world) and group in (None, p.group)}


def place(name: str) -> Place:
    """One :class:`Place` by its short name."""
    if name not in _all():
        raise ValueError(f"no place {name!r}: choose one of {', '.join(_all())}")
    return _all()[name]
