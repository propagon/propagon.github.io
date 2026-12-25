"""Network layouts for system-level simulation (Propagon System 1.0, module 1).

A :class:`Network` is a list of :class:`Cell` objects (one per sector or TRxP)
plus the area where users are dropped and, for hexagonal layouts, the
geographical wrap-around of the 19-site cluster. Layouts come from presets
that follow published evaluation assumptions, from generators, or from real
maps:

    net = Network.preset("M.2412-DenseUrban-C")   # macro + 3 micro sites per macro TRxP
    net = Network.hexagonal(isd=500, scenario="UMa", fc=3.5e9)
    net = Network.from_sites(coverage_sites, area=((-300, 300), (-300, 300)))
    ues = net.drop_ues(10, seed=1)                # 10 UEs per cell

Presets
-------
``"38.901-UMa"``, ``"38.901-UMi"``, ``"38.901-InH"``: the large-scale
calibration of TR 38.901 V19.5.0 Table 7.8-1 (19 sites x 3 sectors with
wrap-around, ISD 500 / 200 m; InH 12 sites on a 120 m x 50 m floor;
(M, N, P) = (10, 1, 1) BS column with 102 / 110 degree electrical tilt,
49 / 44 / 24 dBm, 20 MHz at 6 GHz, UT noise figure 9 dB, 50 % high-loss O2I).

``"M.2412-InH-A|B|C"``, ``"M.2412-DenseUrban-A|B|C"``, ``"M.2412-Rural-A|B|C"``,
``"M.2412-UMa-mMTC-A|B"``, ``"M.2412-UMa-URLLC-A|B"``: the IMT-2020 test
environments of Report ITU-R M.2412-0 Table 5 and Sec. 8.3 (carrier, BS
height, power for the TDD bandwidth, ISD, noise figures, element gains,
indoor / in-car shares, high-loss share, UE heights, 10 UEs per TRxP). For
Dense Urban configuration C the micro layer is 3 micro sites dropped at
random in every macro TRxP area (Sec. 8.3.2; the placement rule, one TRxP
per micro site and the cluster radius are Propagon's choices, as the report
leaves them to the proponent).

Coordinates are metres, x east, y north; azimuths are TR 38.901 bearings
(degrees from east, counter-clockwise); downtilts are degrees below the
horizon.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..antenna import AntennaArray
from ..layout import hex_sites, wraparound_offsets

SQ3 = math.sqrt(3.0)


# --------------------------------------------------------------------------- #
# Cells
# --------------------------------------------------------------------------- #



def _wrap_offsets(isd: float, n_rings: int) -> np.ndarray:
    """Translation vectors of the six mirror clusters of a hexagonal layout of
    ``n_rings`` rings (plus 0): the cluster lattice vector is
    (n + 1) b1 + n b2, of length sqrt(3n^2 + 3n + 1) ISD (19 sites: the
    TR 38.901 wrap-around; 7 sites: the same construction)."""
    if n_rings == 2:
        return wraparound_offsets(isd)
    b1 = np.array([1.0, 0.0]) * isd
    b2 = np.array([0.5, np.sqrt(3) / 2]) * isd
    t = (n_rings + 1) * b1 + n_rings * b2
    out = [np.zeros(2)]
    for k in range(6):
        a = k * np.pi / 3
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        out.append(R @ t)
    return np.array(out)

@dataclass
class Cell:
    """One cell (a sector or TRxP).

    ``antenna`` is a :class:`~propagon.AntennaArray`; its boresight points to
    ``azimuth`` and is tilted down mechanically by ``downtilt`` (an
    electrical tilt is part of the array). ``scenario`` is the TR 38.901
    scenario of every link to this cell (``"UMa"``, ``"UMi"``, ``"RMa"``,
    ``"InH-Office-Open"`` ...). ``power_dbm`` is the total transmit power over
    ``bandwidth``. ``layer`` names the tier (``"macro"``, ``"micro"``,
    ``"indoor"``)."""

    position: np.ndarray
    site: int = 0
    azimuth: float = 0.0
    downtilt: float = 0.0
    antenna: AntennaArray | None = None
    power_dbm: float = 46.0
    fc: float = 3.5e9
    bandwidth: float = 20e6
    scenario: str = "UMa"
    layer: str = "macro"
    noise_figure_db: float = 5.0   # BS receiver (uplink)
    name: str = ""

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=float).reshape(3)

    @property
    def height(self) -> float:
        return float(self.position[2])


def _bs_column(fc, tilt_deg, element_gain_db=8.0, rows=10):
    """TR 38.901 Table 7.8-1 BS: a vertical column of ``rows`` 3GPP elements
    (0.5 wavelength) combined into one port with electrical tilt ``tilt_deg``
    (zenith angle, 90 = horizon)."""
    ant = AntennaArray(rows, 1, "V", "3gpp", v_spacing=0.5, fc=fc, electrical_tilt=tilt_deg)
    if abs(element_gain_db - 8.0) > 1e-9:
        ant = _with_gain_offset(ant, element_gain_db - 8.0)
    return ant


def _with_gain_offset(ant: AntennaArray, offset_db: float) -> AntennaArray:
    """The same array with every element pattern scaled by ``offset_db``
    (Report ITU-R M.2412 uses 5 dBi elements indoors instead of 8 dBi)."""
    from ..antenna import ELEMENT_PATTERNS
    base = ELEMENT_PATTERNS[ant.element] if ant._custom_gain is None else ant._custom_gain
    s = 10 ** (offset_db / 10)

    def gain(theta, phi, _b=base, _s=s):
        return _b(theta, phi) * _s

    return replace(ant, _custom_gain=gain)


# --------------------------------------------------------------------------- #
# UE drop
# --------------------------------------------------------------------------- #

@dataclass
class UEs:
    """Dropped users. ``position (U, 3)``; ``indoor`` / ``in_car`` flags;
    ``high_loss`` picks the O2I model; ``d_in`` is the indoor 2-D distance;
    ``floor`` (1 = ground); ``layer_hint`` is the index of the cell a
    clustered UE was dropped around (-1 otherwise)."""

    position: np.ndarray
    indoor: np.ndarray
    in_car: np.ndarray
    high_loss: np.ndarray
    d_in: np.ndarray
    floor: np.ndarray
    noise_figure_db: float = 7.0
    antenna_gain_db: float = 0.0
    speed_kmh: np.ndarray | None = None
    o2i_model: str | None = None   # "low-A" for SMa; None: high_loss picks low/high
    cluster: np.ndarray | None = None

    def __len__(self):
        return len(self.position)

    @property
    def n(self) -> int:
        return len(self.position)

    @property
    def height(self) -> np.ndarray:
        return self.position[:, 2]

    def subset(self, idx) -> "UEs":
        """The users ``idx`` (indices or a boolean mask), in that order."""
        idx = np.asarray(idx)
        take = lambda a: None if a is None else np.asarray(a)[idx]
        return UEs(self.position[idx], self.indoor[idx], self.in_car[idx], self.high_loss[idx], self.d_in[idx],
                   self.floor[idx], self.noise_figure_db, self.antenna_gain_db, take(self.speed_kmh),
                   self.o2i_model, take(self.cluster))


@dataclass
class DropRule:
    """How users are placed (defaults follow TR 38.901 Table 7.8-1 / TR 36.873).

    ``indoor``: share of indoor UEs; ``in_car``: share of outdoor UEs that are
    in cars; ``high_loss``: share of indoor UEs behind high-loss walls;
    ``floors``: (min, max) of the building height N_fl ~ U(min, max), the UE
    floor is n_fl ~ U(1, N_fl) and its height 3 (n_fl - 1) + h_ut;
    ``h_ut``: outdoor / ground-floor height; ``d_in_max``: maximum indoor
    distance; ``min_distance``: minimum 2-D distance to any site;
    ``cluster_fraction`` / ``cluster_radius``: share of UEs dropped within a
    circle around a random small cell (hotspots); ``speed_kmh``: (indoor,
    outdoor, in-car) speeds."""

    indoor: float = 0.8
    in_car: float = 0.0
    high_loss: float = 0.5
    floors: tuple = (4, 8)
    h_ut: float = 1.5
    d_in_max: float = 25.0
    min_distance: float = 35.0
    cluster_fraction: float = 0.0
    cluster_radius: float = 50.0
    o2i_model: str | None = None
    speed_kmh: tuple = (3.0, 3.0, 30.0)


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #

def require_one_carrier(net: Network, who: str) -> None:
    """Error when the cells differ in carrier or bandwidth: the slot-level
    simulators and their channels put every cell on the same PRBs."""
    if len({(float(c.fc), float(c.bandwidth)) for c in net.cells}) > 1:
        raise ValueError(f"{who} needs the same carrier and bandwidth in every cell; make one Network per carrier and "
                         "simulate each on its own (link_budget and sinr_map take several carriers)")


@dataclass
class Network:
    """Cells, the user area and the wrap-around of a system-level layout.

    ``area`` is ``("hex", site_xy (S, 2), isd)`` for hexagonal layouts (users
    uniformly over the hexagons of all sites) or ``("rect", (x0, x1),
    (y0, y1))``. ``wrap`` holds the translation vectors of the mirror
    clusters (``None``: no wrap-around). ``ue_rule`` is the default
    :class:`DropRule`; ``ues_per_cell`` the default load; ``ue_noise_figure_db``
    and ``ue_antenna_gain_db`` apply to every UE."""

    cells: list
    area: tuple
    wrap: np.ndarray | None = None
    ue_rule: DropRule = field(default_factory=DropRule)
    ues_per_cell: int = 10
    ue_noise_figure_db: float = 9.0
    ue_antenna_gain_db: float = 0.0
    name: str = ""
    info: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def n_sites(self) -> int:
        return len({c.site for c in self.cells})

    @property
    def positions(self) -> np.ndarray:
        return np.array([c.position for c in self.cells]).reshape(-1, 3)

    @property
    def site_of_cell(self) -> np.ndarray:
        return np.array([c.site for c in self.cells], dtype=int)

    @property
    def layers(self) -> list:
        out = []
        for c in self.cells:
            if c.layer not in out:
                out.append(c.layer)
        return out

    def cells_in(self, layer: str) -> np.ndarray:
        return np.array([i for i, c in enumerate(self.cells) if c.layer == layer], dtype=int)

    def copy(self) -> "Network":
        return copy.deepcopy(self)

    def summary(self) -> dict:
        lay = {}
        for c in self.cells:
            d = lay.setdefault(c.layer, dict(cells=0, sites=set(), scenario=c.scenario, fc_ghz=c.fc / 1e9,
                                              power_dbm=c.power_dbm, bandwidth_mhz=c.bandwidth / 1e6,
                                              height_m=c.height))
            d["cells"] += 1
            d["sites"].add(c.site)
        for d in lay.values():
            d["sites"] = len(d["sites"])
        return dict(name=self.name, cells=self.n_cells, sites=self.n_sites, layers=lay,
                    wrap_around=self.wrap is not None, area_km2=round(self.area_m2() / 1e6, 4),
                    ues_per_cell=self.ues_per_cell)

    @property
    def lattice_rotation(self) -> float:
        """Rotation (degrees) of a hexagonal site lattice (see :meth:`hexagonal`)."""
        return float(self.area[3]) if self.area[0] == "hex" and len(self.area) > 3 else 0.0

    def cell_polygon(self, ci: int) -> np.ndarray:
        """Vertices (n, 2), counter-clockwise, of the geographical area of the
        3-sector macro cell ``ci`` of a hexagonal layout: the third of its
        site's hexagon it looks into (lattice rotation 0) or its clover-leaf
        hexagon of radius ISD / 3 (rotation 30)."""
        if self.area[0] != "hex":
            raise ValueError("cell areas are defined for hexagonal layouts")
        isd = float(self.area[2])
        cell = self.cells[ci]
        o = np.asarray(cell.position[:2], float)
        a = math.radians(cell.azimuth)
        rot = self.lattice_rotation % 60.0
        if abs(rot) < 1e-9:
            r = isd / SQ3
            e1 = r * np.array([math.cos(a - math.pi / 3), math.sin(a - math.pi / 3)])
            e2 = r * np.array([math.cos(a + math.pi / 3), math.sin(a + math.pi / 3)])
            return np.array([o, o + e1, o + e1 + e2, o + e2])
        if abs(rot - 30.0) < 1e-9:
            R = isd / 3.0
            ctr = o + R * np.array([math.cos(a), math.sin(a)])
            k = np.arange(6)
            ang = a + math.pi + k * math.pi / 3
            return ctr + R * np.c_[np.cos(ang), np.sin(ang)]
        raise ValueError("cell areas need a lattice rotation of 0 or 30 degrees")

    def area_m2(self) -> float:
        if self.area[0] == "hex":
            isd = self.area[2]
            return len(self.area[1]) * SQ3 / 2 * isd ** 2
        (x0, x1), (y0, y1) = self.area[1], self.area[2]
        return (x1 - x0) * (y1 - y0)

    # ------------------------------------------------------------------ #
    # Generators
    # ------------------------------------------------------------------ #
    @classmethod
    def hexagonal(cls, isd: float = 500.0, n_rings: int = 2, sectors: int = 3, h_bs: float = 25.0,
                  scenario: str = "UMa", fc: float = 3.5e9, bandwidth: float = 20e6,
                  power_dbm: float = 46.0, antenna=None, electrical_tilt: float = 102.0,
                  downtilt: float = 0.0, element_gain_db: float = 8.0, wrap_around: bool | None = None,
                  ue_rule: DropRule | None = None, layer: str = "macro", bs_noise_figure_db: float = 5.0,
                  rotation: float = 0.0, **kw) -> "Network":
        """Hexagonal grid of ``n_rings`` rings (2 rings = 19 sites) with
        ``sectors`` cells per site (azimuths 30, 150, 270 degrees for 3; one
        isotropic-azimuth cell for 1). Wrap-around (default for 19 sites) uses
        the six mirror clusters of the geographical-distance method of
        TR 38.901 Table 7.8-1. ``antenna`` defaults to the Table 7.8-1 column
        of ten 3GPP elements with ``electrical_tilt`` (zenith degrees).

        ``rotation`` (degrees, counter-clockwise) turns the site lattice, not
        the sector azimuths. With 0 the neighbouring sites lie at 0, 60, ...
        degrees, between the sector boresights, and every sector covers a
        third of its site's hexagon (a rhombus). With 30 the sites lie at 30,
        90, ... degrees, every sector points at a neighbouring site and the
        sectors' areas are the hexagons of radius ISD / 3 of the 3GPP
        "clover-leaf" figures (e.g. TR 38.858 Figure A.1.1-2)."""
        sites = hex_sites(n_rings, isd)
        rot = float(rotation) % 360.0
        if rot:
            a = math.radians(rot)
            R2 = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            sites = sites @ R2.T
        if wrap_around is None:
            wrap_around = n_rings == 2
        if antenna is None:
            antenna = _bs_column(fc, electrical_tilt, element_gain_db) if sectors > 1 else \
                AntennaArray(1, 1, "V", "omni", fc=fc)
        az0 = [30.0, 150.0, 270.0] if sectors == 3 else [30.0 + 360.0 / sectors * k for k in range(sectors)]
        cells = []
        for s, xy in enumerate(sites):
            for k in range(sectors):
                cells.append(Cell(np.r_[xy, h_bs], s, az0[k] % 360.0, downtilt, antenna, power_dbm, fc,
                                  bandwidth, scenario, layer, bs_noise_figure_db, f"{layer}-{s}-{k + 1}"))
        rule = ue_rule or DropRule(min_distance=35.0 if h_bs > 15 else 10.0)
        wrap = _wrap_offsets(isd, n_rings) if wrap_around else None
        if wrap is not None and rot:
            wrap = wrap @ R2.T
        area = ("hex", sites, float(isd)) if not rot else ("hex", sites, float(isd), rot)
        return cls(cells, area, wrap, rule, **kw)

    @classmethod
    def indoor(cls, length: float = 120.0, width: float = 50.0, spacing: float = 20.0, n_x: int = 6,
               n_y: int = 2, h_bs: float = 3.0, sectors: int = 1, scenario: str = "InH-Office-Open",
               fc: float = 4e9, bandwidth: float = 20e6, power_dbm: float = 24.0, antenna=None,
               ue_rule: DropRule | None = None, **kw) -> "Network":
        """One floor of ``length`` x ``width`` m with an ``n_x`` x ``n_y`` grid of
        sites ``spacing`` m apart, centred (Report ITU-R M.2412 Fig. 1 and
        TR 38.901 Table 7.2-2: 12 sites, 20 m apart, on 120 m x 50 m).
        ``sectors=1`` gives ceiling cells looking down (TR 38.901 Table 7.8-6:
        mechanical downtilt 180 degrees, i.e. boresight to the floor);
        ``sectors=3`` gives the 30/150/270 degree sectors with 110 degree
        electrical tilt of Table 7.8-1."""
        xs = (np.arange(n_x) - (n_x - 1) / 2) * spacing
        ys = (np.arange(n_y) - (n_y - 1) / 2) * spacing
        cells = []
        s = 0
        for y in ys:
            for x in xs:
                if sectors == 1:
                    ant = antenna or AntennaArray(1, 1, "V", "3gpp", fc=fc)
                    cells.append(Cell([x, y, h_bs], s, 0.0, 90.0, ant, power_dbm, fc, bandwidth, scenario,
                                      "indoor", 5.0, f"indoor-{s}"))
                else:
                    ant = antenna or _bs_column(fc, 110.0)
                    for k, az in enumerate((30.0, 150.0, 270.0)[:sectors]):
                        cells.append(Cell([x, y, h_bs], s, az, 0.0, ant, power_dbm, fc, bandwidth, scenario,
                                          "indoor", 5.0, f"indoor-{s}-{k + 1}"))
                s += 1
        rule = ue_rule or DropRule(indoor=0.0, min_distance=0.0, h_ut=1.0, floors=(1, 1))
        return cls(cells, ("rect", (-length / 2, length / 2), (-width / 2, width / 2)), None, rule, **kw)

    @classmethod
    def from_sites(cls, sites, area=None, scenario: str = "UMi", layer: str = "macro",
                   ue_rule: DropRule | None = None, fc: float | None = None, bandwidth: float = 20e6,
                   **kw) -> "Network":
        """Cells from :class:`~propagon.coverage.Site` objects, for example base
        stations placed on a real map with ``Site.tri_sector`` or
        ``plan_sites``. ``area`` ((x0, x1), (y0, y1)) defaults to the sites'
        bounding box plus 100 m. No wrap-around."""
        cells = []
        pos = []
        for i, s in enumerate(sites):
            key = tuple(np.round(s.position, 3))
            if key not in pos:
                pos.append(key)
            cells.append(Cell(s.position, pos.index(key), s.azimuth_deg, s.downtilt_deg, s.antenna,
                              s.power_dbm, fc or 3.5e9, bandwidth, scenario, layer, 5.0, s.name or f"cell-{i}"))
        if area is None:
            p = np.array([c.position[:2] for c in cells])
            area = ((p[:, 0].min() - 100, p[:, 0].max() + 100), (p[:, 1].min() - 100, p[:, 1].max() + 100))
        rule = ue_rule or DropRule(indoor=0.0, min_distance=10.0, floors=(1, 1))
        return cls(cells, ("rect",) + tuple(tuple(map(float, a)) for a in area), None, rule, **kw)

    def add_small_cells(self, per_cell: int = 3, h_bs: float = 10.0, scenario: str = "UMi",
                        fc: float | None = None, bandwidth: float | None = None, power_dbm: float = 33.0,
                        antenna=None, min_macro_distance: float = 75.0, min_spacing: float = 40.0,
                        radius: float | None = None, seed: int = 0, layer: str = "micro") -> "Network":
        """Drop ``per_cell`` small-cell sites at random in every macro cell's
        area (Report ITU-R M.2412 Sec. 8.3.2: 3 micro sites per macro TRxP).

        Each small cell is one TRxP with an omnidirectional antenna (default:
        5 dBi, the small-cell antenna of TR 36.872). Placement (Propagon's rule): uniform
        in the macro sector's third of the hexagon, at least
        ``min_macro_distance`` from the macro site and ``min_spacing`` from
        other small cells in the same sector (TR 36.872 uses 75 m and 40 m for
        its clustered small cells). Returns a new network."""
        rng = np.random.default_rng(seed)
        net = self.copy()
        if self.area[0] != "hex":
            raise ValueError("small cells are dropped in hexagonal macro layouts")
        isd = self.area[2]
        r_hex = isd / SQ3
        macro = [c for c in self.cells if c.layer == "macro"]
        site_ids = {c.site for c in self.cells}
        next_site = max(site_ids) + 1
        for mc in macro:
            placed = []
            tries = 0
            while len(placed) < per_cell and tries < 10000:
                tries += 1
                # uniform in the rhombus (third of the hexagon) the sector looks into
                a = np.deg2rad(mc.azimuth)
                u, v = rng.random(2)
                e1 = r_hex * np.array([math.cos(a - math.pi / 3), math.sin(a - math.pi / 3)])
                e2 = r_hex * np.array([math.cos(a + math.pi / 3), math.sin(a + math.pi / 3)])
                p = u * e1 + v * e2
                if radius is not None and np.hypot(*p) > radius:
                    continue
                if np.hypot(*p) < min_macro_distance:
                    continue
                if any(np.hypot(*(p - q)) < min_spacing for q in placed):
                    continue
                placed.append(p)
            for p in placed:
                xy = mc.position[:2] + p
                ant = antenna or _with_gain_offset(AntennaArray(1, 1, "V", "omni", fc=fc or mc.fc), 5.0)
                net.cells.append(Cell(np.r_[xy, h_bs], next_site, 0.0, 0.0, ant, power_dbm, fc or mc.fc,
                                      bandwidth or mc.bandwidth, scenario, layer, 5.0, f"{layer}-{next_site}"))
                next_site += 1
        return net

    # ------------------------------------------------------------------ #
    # Presets
    # ------------------------------------------------------------------ #
    PRESETS = ("38.901-UMa", "38.901-UMi", "38.901-InH",
               "M.2412-InH-A", "M.2412-InH-B", "M.2412-InH-C",
               "M.2412-DenseUrban-A", "M.2412-DenseUrban-B", "M.2412-DenseUrban-C",
               "M.2412-Rural-A", "M.2412-Rural-B", "M.2412-Rural-C",
               "M.2412-UMa-mMTC-A", "M.2412-UMa-mMTC-B", "M.2412-UMa-URLLC-A", "M.2412-UMa-URLLC-B")

    @classmethod
    def preset(cls, name: str, fc: float | None = None, seed: int = 0, **kw) -> "Network":
        """A layout from a published evaluation methodology (see the module
        docstring for the list and the sources). ``fc`` overrides the carrier
        of the 38.901 cases (6, 30 or 70 GHz there; default 6 GHz)."""
        n = name.replace("TR", "").replace(" ", "")
        if n.startswith("38.901-"):
            kind = n.split("-", 1)[1]
            f = fc or 6e9
            hi = f > 10e9
            bw = 100e6 if hi else 20e6
            rule38 = dict(indoor=0.8, high_loss=0.5, floors=(4, 8), in_car=0.0)
            if kind == "UMa":
                net = cls.hexagonal(500.0, h_bs=25.0, scenario="UMa", fc=f, bandwidth=bw,
                                    power_dbm=35.0 if hi else 49.0, electrical_tilt=102.0,
                                    ue_rule=DropRule(min_distance=35.0, **rule38), **kw)
            elif kind == "UMi":
                net = cls.hexagonal(200.0, h_bs=10.0, scenario="UMi", fc=f, bandwidth=bw,
                                    power_dbm=35.0 if hi else 44.0, electrical_tilt=102.0,
                                    ue_rule=DropRule(min_distance=10.0, **rule38), **kw)
            elif kind == "InH":
                net = cls.indoor(sectors=3, fc=f, bandwidth=bw, power_dbm=24.0,
                                 ue_rule=DropRule(indoor=0.0, min_distance=0.0, h_ut=1.0, floors=(1, 1)), **kw)
            else:
                raise ValueError(f"unknown preset {name!r}")
            net.ue_noise_figure_db = 9.0
            net.name = name
            net.info["source"] = "TR 38.901 V19.5.0 Table 7.8-1 (large-scale calibration)"
            return net
        if not n.startswith("M.2412-"):
            raise ValueError(f"unknown preset {name!r}; choose from {cls.PRESETS}")
        env, conf = n[len("M.2412-"):].rsplit("-", 1)
        src = "Report ITU-R M.2412-0 Table 5 and Sec. 8.3"
        if env == "InH":
            f, p, nf_bs, nf_ue, g_ue = {"A": (4e9, 24.0, 5.0, 7.0, 0.0), "B": (30e9, 23.0, 7.0, 10.0, 5.0),
                                        "C": (70e9, 21.0, 7.0, 10.0, 5.0)}[conf]
            bw = 20e6 if conf == "A" else 80e6
            ant = _with_gain_offset(AntennaArray(1, 1, "V", "3gpp", fc=f), 5.0 - 8.0)  # 5 dBi element
            net = cls.indoor(sectors=1, fc=f, bandwidth=bw, power_dbm=p, antenna=ant, scenario="InH-Office-Open",
                             ue_rule=DropRule(indoor=0.0, min_distance=0.0, h_ut=1.5, floors=(1, 1),
                                              speed_kmh=(3.0, 3.0, 3.0)), **kw)
            for c in net.cells:
                c.noise_figure_db = nf_bs
            net.ue_noise_figure_db, net.ue_antenna_gain_db = nf_ue, g_ue
        elif env == "DenseUrban":
            f = {"A": 4e9, "B": 30e9, "C": 4e9}[conf]
            hi = f > 10e9
            rule = DropRule(indoor=0.8, in_car=1.0, high_loss=0.2, floors=(4, 8), min_distance=10.0,
                            speed_kmh=(3.0, 3.0, 30.0))
            net = cls.hexagonal(200.0, h_bs=25.0, scenario="UMa", fc=f, bandwidth=80e6 if hi else 20e6,
                                power_dbm=40.0 if hi else 44.0, electrical_tilt=102.0, ue_rule=rule,
                                bs_noise_figure_db=7.0 if hi else 5.0, **kw)
            net.ue_noise_figure_db, net.ue_antenna_gain_db = (10.0, 5.0) if hi else (7.0, 0.0)
            if conf == "C":
                net = net.add_small_cells(3, h_bs=10.0, scenario="UMi", power_dbm=33.0, seed=seed,
                                          min_macro_distance=40.0, min_spacing=20.0)
                net.ue_rule = replace(rule, cluster_fraction=1.0, cluster_radius=40.0, min_distance=10.0)
                src += ("; micro placement, one TRxP per micro site with a 5 dBi omni antenna on the macro carrier, "
                        "40 m UE cluster radius: Propagon choices")
        elif env == "Rural":
            f = {"A": 0.7e9, "B": 4e9, "C": 0.7e9}[conf]
            isd = 6000.0 if conf == "C" else 1732.0
            ind, car = (0.4, 1 / 3) if conf == "C" else (0.5, 1.0)
            rule = DropRule(indoor=ind, in_car=car, high_loss=0.0, floors=(1, 1), min_distance=10.0,
                            d_in_max=10.0, speed_kmh=(3.0, 3.0, 30.0 if conf == "C" else 120.0))
            net = cls.hexagonal(isd, h_bs=35.0, scenario="RMa-LMLC" if conf == "C" else "RMa", fc=f,
                                bandwidth=20e6, power_dbm=49.0, electrical_tilt=96.0 if conf == "C" else 100.0,
                                ue_rule=rule, **kw)
            net.ue_noise_figure_db = 7.0
            src += ("; LMLC NLOS path loss of Table A1-5 for C; electrical tilt and 10 m minimum distance "
                    "from the 3GPP IMT-2020 calibration (RP-180524 Table 3)")
        elif env in ("UMa-mMTC", "UMa-URLLC"):
            mmtc = env == "UMa-mMTC"
            isd = 1732.0 if mmtc and conf == "B" else 500.0
            f = 0.7e9 if mmtc or conf == "B" else 4e9
            if mmtc:     # Table 5d: 80 % indoor, 20 % high loss, 3 km/h
                rule = DropRule(indoor=0.8, in_car=0.0, high_loss=0.2, floors=(1, 1), min_distance=10.0,
                                speed_kmh=(3.0, 3.0, 3.0))
            else:        # Table 5e: 80 % outdoor at 30 km/h, 20 % indoor, low loss
                rule = DropRule(indoor=0.2, in_car=0.0, high_loss=0.0, floors=(1, 1), min_distance=10.0,
                                speed_kmh=(3.0, 30.0, 30.0))
            tilt = 93.0 if mmtc and conf == "B" else 99.0
            net = cls.hexagonal(isd, h_bs=25.0, scenario="UMa", fc=f, bandwidth=20e6, power_dbm=49.0,
                                electrical_tilt=tilt, ue_rule=rule, **kw)
            net.ue_noise_figure_db = 7.0
            src += ("; electrical tilt and 10 m minimum distance from the 3GPP IMT-2020 calibration "
                    "(RP-180524 Tables 4 and 5)")
        else:
            raise ValueError(f"unknown preset {name!r}; choose from {cls.PRESETS}")
        net.name = name
        net.info["source"] = src
        return net

    # ------------------------------------------------------------------ #
    # Users
    # ------------------------------------------------------------------ #
    def drop_ues(self, per_cell: int | None = None, n: int | None = None, seed: int | None = 0,
                 rule: DropRule | None = None, rng=None) -> UEs:
        """Drop users uniformly over the area (``per_cell`` x number of cells,
        or ``n`` in total), following ``rule`` (default ``self.ue_rule``).

        Hexagonal areas: uniform over the hexagons of all sites, at least
        ``rule.min_distance`` from every site (with wrap-around). With
        ``rule.cluster_fraction`` > 0 that share of the users is dropped
        uniformly in a disc of ``cluster_radius`` around a random non-macro
        cell (hotspots)."""
        rng = rng or np.random.default_rng(seed)
        rule = rule or self.ue_rule
        if n is None:
            n = (self.ues_per_cell if per_cell is None else per_cell) * self.n_cells
        n = int(n)
        small = [i for i, c in enumerate(self.cells) if c.layer not in ("macro", "indoor")]
        n_cl = int(round(rule.cluster_fraction * n)) if small else 0
        xy = np.empty((0, 2))
        cl = np.full(n, -1, int)
        if n_cl:
            idx = rng.integers(0, len(small), n_cl)
            r = rule.cluster_radius * np.sqrt(rng.random(n_cl))
            a = rng.uniform(0, 2 * np.pi, n_cl)
            ctr = np.array([self.cells[small[i]].position[:2] for i in idx])
            xy = ctr + np.c_[r * np.cos(a), r * np.sin(a)]
            cl[:n_cl] = np.asarray(small)[idx]
        xy = np.vstack([xy, self._uniform_xy(n - n_cl, rule.min_distance, rng)])
        if n_cl:
            ctr = np.array([self.cells[i].position[:2] for i in cl[:n_cl]])
            for _ in range(100):   # redraw clustered users closer than min_distance in their disc
                bad = np.where(~self._min_dist_ok(xy[:n_cl], rule.min_distance))[0]
                if not len(bad):
                    break
                r = rule.cluster_radius * np.sqrt(rng.random(len(bad)))
                a = rng.uniform(0, 2 * np.pi, len(bad))
                xy[bad] = ctr[bad] + np.c_[r * np.cos(a), r * np.sin(a)]
        indoor = rng.random(n) < rule.indoor
        in_car = ~indoor & (rng.random(n) < rule.in_car)
        high = indoor & (rng.random(n) < rule.high_loss)
        lo, hi = rule.floors
        n_fl = rng.integers(lo, hi + 1, n)
        fl = np.where(indoor, np.floor(rng.random(n) * n_fl) + 1, 1).astype(int)
        h = 3.0 * (fl - 1) + rule.h_ut
        # TR 38.901 Table 7.4.3-2 / 36.873: d_2D-in = min of two U(0, d_in_max)
        d_in = np.where(indoor, np.minimum(rng.random(n), rng.random(n)) * rule.d_in_max, 0.0)
        speed = np.where(indoor, rule.speed_kmh[0], np.where(in_car, rule.speed_kmh[2], rule.speed_kmh[1]))
        return UEs(np.c_[xy, h], indoor, in_car, high, d_in, fl, self.ue_noise_figure_db,
                   self.ue_antenna_gain_db, speed.astype(float), rule.o2i_model, cl)

    def _uniform_xy(self, n, min_d, rng):
        out = np.empty((0, 2))
        while len(out) < n:
            m = max(4 * (n - len(out)), 16)
            if self.area[0] == "hex":
                sites, isd = self.area[1], self.area[2]
                r = isd / SQ3
                c = rng.uniform(-r, r, (m, 2))
                x, y = np.abs(c[:, 0]), np.abs(c[:, 1])
                c = c[(x <= SQ3 / 2 * r) & (y + x / SQ3 <= r)]
                rot = self.lattice_rotation
                if rot:
                    a = math.radians(rot)
                    c = c @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]).T
                c = c + sites[rng.integers(0, len(sites), len(c))]
            else:
                (x0, x1), (y0, y1) = self.area[1], self.area[2]
                c = np.c_[rng.uniform(x0, x1, m), rng.uniform(y0, y1, m)]
            if min_d > 0:
                c = c[self._min_dist_ok(c, min_d)]
            out = np.vstack([out, c])
        return out[:n]

    def _min_dist_ok(self, xy, min_d):
        if min_d <= 0:
            return np.ones(len(xy), bool)
        d = self.distances_2d(xy)
        return d.min(axis=1) >= min_d

    # ------------------------------------------------------------------ #
    # Geometry with wrap-around
    # ------------------------------------------------------------------ #
    def cell_images(self, ue_xy) -> np.ndarray:
        """(U, C, 2) position of the wrap-around image of every cell closest to
        every UE (the cell positions themselves without wrap-around)."""
        ue_xy = np.asarray(ue_xy, float).reshape(-1, 2)
        cxy = self.positions[:, :2]
        if self.wrap is None:
            return np.broadcast_to(cxy[None], (len(ue_xy),) + cxy.shape).copy()
        img = cxy[None, :, None, :] + self.wrap[None, None]          # (1, C, K, 2)
        d = np.linalg.norm(img - ue_xy[:, None, None, :], axis=-1)   # (U, C, K)
        k = np.argmin(d, axis=2)
        return cxy[None] + self.wrap[k]

    def distances_2d(self, ue_xy) -> np.ndarray:
        ue_xy = np.asarray(ue_xy, float).reshape(-1, 2)
        return np.linalg.norm(self.cell_images(ue_xy) - ue_xy[:, None], axis=-1)

    def geometry(self, ue_pos) -> dict:
        """Per UE-cell geometry: ``d2d``, ``d3d``, BS-to-UE ``azimuth`` and
        ``zenith`` (degrees, global), with wrap-around."""
        p = np.asarray(ue_pos, float).reshape(-1, 3)
        img = self.cell_images(p[:, :2])
        v = p[:, None, :2] - img                                     # BS -> UE
        d2d = np.maximum(np.linalg.norm(v, axis=-1), 1e-3)
        dz = p[:, None, 2] - self.positions[None, :, 2]
        return dict(d2d=d2d, d3d=np.sqrt(d2d ** 2 + dz ** 2), azimuth=np.rad2deg(np.arctan2(v[..., 1], v[..., 0])),
                    zenith=np.rad2deg(np.arctan2(d2d, dz)), image=img)
