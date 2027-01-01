"""Loss over short links, indoors (Rec. ITU-R P.1238-13) and outdoors (Rec.
ITU-R P.1411-13), both of September 2025. Written from the text of the
Recommendations; the coefficients in ``data/itu_short_range.json`` are read
from the official Word files by ``tools/extract_itu_short_range.py``.

* :func:`p1238`: any link on one floor of a building, 0.3 to 300 GHz.
  :func:`p1238_floor_loss` and :func:`p1238_power_law` for links through floors.
* :func:`p1411`: any link up to about 1 km in a town, below or above the roofs.
* When the streets are known: :func:`p1411_los` (along a street),
  :func:`p1411_corner` (round a corner), :func:`p1411_street_grid` (devices near
  the ground, one or two corners), :func:`p1411_over_roofs` and
  :func:`p1411_over_roofs_suburban` (a mast above the roofs),
  :func:`p1411_low_terminals` (two devices near the ground, statistical) and
  :func:`p1411_residential` (two devices among houses).

Four places of P.1411-13 need a reading, which is noted where it is used:
equation (14) has lost its minus sign (P.1411-8 still has it), "log" in
equation (30) is taken as log10 as everywhere else, equation (82) gives
kilometres although the text says metres, and equation (65) refers to
Sec. 4.1.1 for the line-of-sight loss where Sec. 4.3.2.1 and (69) name 4.1.2.

Not included: the tables of delay and angular spread, and the loss exponents
measured with particular narrow antennas (P.1238-13 Table 4)."""
from __future__ import annotations

import json
import math
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..empirical import EmpiricalRangeWarning
from .clutter import _norm_ppf

__all__ = ["p1238", "p1238_floor_loss", "p1238_power_law", "p1411", "p1411_los", "p1411_corner", "p1411_street_grid",
           "p1411_over_roofs", "p1411_over_roofs_suburban", "p1411_low_terminals", "p1411_residential"]

C = 299792458.0
#: P.1411-13 Table 4, notes 1 to 3: (above this frequency [GHz], up to this distance [m])
_SHORTER = {("urban-high-rise", "los"): ((82, 500), (159, 250), (255, 155)),
            ("urban-low-rise", "los"): ((82, 500), (159, 250), (255, 155)),
            ("urban-high-rise", "nlos"): ((82, 150),),
            ("urban-low-rise", "nlos"): ((73, 150), (159, 80))}


@lru_cache(maxsize=1)
def _tables():
    return json.loads((Path(__file__).resolve().parents[1] / "data" / "itu_short_range.json").read_text(encoding="utf-8"))


def _check(name, value, lo, hi, unit, level=3):
    v = np.asarray(value, float)
    if np.any(v < lo * (1 - 1e-9)) or np.any(v > hi * (1 + 1e-9)):
        warnings.warn(f"{name} outside {lo:g} to {hi:g} {unit}, the range of this model", EmpiricalRangeWarning,
                      stacklevel=level)


def _out(x):
    x = np.asarray(x, float)
    return x if x.ndim else float(x)


def _free_space(d, lam):
    return 20 * np.log10(4 * math.pi * np.asarray(d, float) / lam)


def _site_general(d_m, fc, row, capped, rng, d_max=None):
    d, f = np.asarray(d_m, float), fc / 1e9
    _check("frequency", f, *row["f_ghz"], "GHz", 4)
    _check("distance", d, row["d_m"][0], min(row["d_m"][1], d_max or np.inf), "m", 4)
    loss = 10 * row["alpha"] * np.log10(d) + row["beta"] + 10 * row["gamma"] * math.log10(f)       # (1)
    if rng is None:
        return _out(loss)
    shadow = row["sigma"] * np.random.default_rng(rng).standard_normal(d.shape)
    if not capped:
        return _out(loss + shadow)
    fs = _free_space(d, C / fc)
    return _out(fs + 10 * np.log10(10 ** (0.1 * (loss - fs + shadow)) + 1))


def _row(table, environment, los):
    state = "los" if los else "nlos"
    if environment not in table:
        raise ValueError(f"environment must be one of {sorted(table)}")
    if state not in table[environment]:
        raise ValueError(f"no values {'with' if los else 'without'} line of sight for {environment!r}")
    return table[environment][state]


# --------------------------------------------------------------------------- #
# indoors
# --------------------------------------------------------------------------- #

def p1238(d_m, fc: float, environment: str = "office", los: bool = True, directional: bool = False, rng=None):
    """Loss [dB] between two points on the same floor of a building, P.1238-13
    Sec. 3.1, eq. (1).

    ``d_m``: distance in space [m]; ``environment``: ``"office"``,
    ``"corridor"``, ``"industrial"`` or ``"conference"`` (conference and lecture
    rooms); ``directional=True``: one antenna with a 40 degree beam (Table 3,
    0.6 to 73 GHz, not for conference rooms). The result is the median;
    ``rng`` (a seed or a generator) draws a random location instead, without line
    of sight never below free space."""
    table = _tables()["P.1238-13"]["loss_directional" if directional else "loss"]
    return _site_general(d_m, fc, _row(table, environment, los), not los, rng)


def p1238_floor_loss(fc: float, floors: int, building: str = "office") -> float:
    """Loss [dB] through ``floors`` floors, P.1238-13 Table 5, at the nearest
    tabulated frequency (0.9 to 5.8 GHz). ``building``: ``"office"``,
    ``"commercial"`` or ``"residential"`` (these two only at 1.8 to 2 GHz)."""
    if building not in ("office", "commercial", "residential"):
        raise ValueError("building must be 'office', 'commercial' or 'residential'")
    if floors != int(floors) or floors < 0:
        raise ValueError("floors must be 0, 1, 2, ...")
    if floors == 0:
        return 0.0
    f = fc / 1e9
    _check("frequency", f, *((0.9, 5.8) if building == "office" else (1.8, 2.0)), "GHz")
    best = None
    for key, row in _tables()["P.1238-13"]["floors"].items():
        band = [float(x) for x in key.split("-")]
        gap = max(band[0] - f, f - band[-1], 0.0)
        if building in row and (best is None or gap < best[0]):
            best = gap, key, row[building]
    _, key, v = best
    if isinstance(v, list):
        return v[0] + v[1] * (int(floors) - 1)
    if str(int(floors)) not in v:
        raise ValueError(f"P.1238-13 gives {building} losses at {key} GHz for up to {max(map(int, v))} floors only")
    return v[str(int(floors))]


def p1238_power_law(d_m, fc: float, coefficient: float = 20.0, floors: int = 0, building: str = "office"):
    """Loss [dB] with your own distance coefficient N, P.1238-13 eq. (2): free
    space at 1 m + N log10(d) + the floors in between. The text names about 18
    for corridors, 20 for large open rooms and up to 40 for paths through walls."""
    d = np.asarray(d_m, float)
    if np.any(d < 1):
        raise ValueError("the model starts at 1 m")
    lf = p1238_floor_loss(fc, floors, building)
    return _out(20 * math.log10(fc / 1e6) - 28 + coefficient * np.log10(d) + lf)


# --------------------------------------------------------------------------- #
# outdoors, general
# --------------------------------------------------------------------------- #

def p1411(d_m, fc: float, environment: str = "urban-high-rise", los: bool = True, above_roof: bool = False, rng=None):
    """Loss [dB] of a short outdoor link in a town, P.1411-13 eq. (1).

    ``environment``: ``"urban-high-rise"``, ``"urban-low-rise"`` (also suburban)
    or ``"residential"`` (without line of sight only). ``above_roof=False``:
    both ends below the roofs (Table 4, 0.45 to 300 GHz); ``True``: one end above
    them (Table 8, 2.2 to 73 GHz; without line of sight for high-rise only).
    The result is the median; ``rng`` (a seed or a generator) draws a
    random location instead, in towns without line of sight never below
    free space."""
    row = _row(_tables()["P.1411-13"]["above_roof" if above_roof else "below_roof"], environment, los)
    d_max = None
    if not above_roof:
        for f, d in _SHORTER.get((environment, "los" if los else "nlos"), ()):
            d_max = d if fc / 1e9 > f else d_max
    return _site_general(d_m, fc, row, not los and environment != "residential", rng, d_max)


def p1411_low_terminals(d_m, fc: float, percent=50.0, area: str = "urban", corner_m: float | None = None,
                        transition_m: float = 20.0):
    """Loss [dB] between two devices 1.9 to 3 m above the ground, not
    exceeded at ``percent`` of the locations, P.1411-13 Sec. 4.3.1 (300 MHz to 3
    GHz, up to 3 km). Up to the corner there is line of sight, behind it there is
    none; the corner is nearer at the worse locations, or at ``corner_m`` if
    you know it. ``area``: ``"suburban"``, ``"urban"`` or ``"dense-urban"``."""
    if area not in (urban := {"suburban": 0.0, "urban": 6.8, "dense-urban": 2.3}):
        raise ValueError(f"area must be one of {sorted(urban)}")
    f, d, p = fc / 1e6, np.asarray(d_m, float), np.asarray(percent, float) / 100
    _check("frequency", f, 300, 3000, "MHz")
    _check("distance", d, 0, 3000, "m")
    q = 7.0 * _norm_ppf(p)                                                                       # (62)
    ray = 1.5624 * 7.0 * (np.sqrt(-2 * np.log(1 - p)) - 1.1774)                                  # (59)
    lg = np.log10(p)
    corner = np.where(p < 0.45, 212 * lg ** 2 - 64 * lg, 79.2 - 70 * p) if corner_m is None else float(corner_m)  # (64)

    def near(x):
        return 32.45 + 20 * math.log10(f) + 20 * np.log10(x / 1000) + ray                        # (58), (60)

    def far(x):
        return 9.5 + 45 * math.log10(f) + 40 * np.log10(x / 1000) + urban[area] + q              # (61), (63)
    a, b = near(corner), far(corner + transition_m)
    between = a + (b - a) * (d - corner) / transition_m
    return _out(np.where(d < corner, near(d), np.where(d > corner + transition_m, far(d), between)))


# --------------------------------------------------------------------------- #
# outdoors, along the streets
# --------------------------------------------------------------------------- #

def p1411_los(d_m, fc: float, h1: float, h2: float, road_height: float = 0.0, bound: str = "median",
              exponent: float = 2.06):
    """Loss [dB] along a street with line of sight, P.1411-13 Sec. 4.1.2.

    Up to 15 GHz two slopes meet at the breakpoint distance, which depends on
    the antenna heights ``h1`` and ``h2`` [m]. ``road_height`` [m] is the effective
    height of the road with its traffic, to be used above 3 GHz: 1.3 to 1.6 m in
    heavy and 0.2 to 0.7 m in light traffic (Tables 5 and 6). An antenna
    below it has no breakpoint, and the loss grows with the cube of the distance
    from 20 m on. ``bound``: ``"median"``, ``"lower"`` or ``"upper"``.
    Above 15 GHz the loss is eq. (13) with ``exponent``: 2.21 between very
    tall and 2.06 between low buildings at 28 GHz, 1.9 at 60 GHz, for antennas
    pointed at each other. Gas and rain come on top."""
    if bound not in (margin := {"median": 6.0, "lower": 0.0, "upper": 20.0}):
        raise ValueError("bound must be 'median', 'lower' or 'upper'")
    d, lam = np.asarray(d_m, float), C / fc
    if fc > 15e9:
        if bound != "median":
            raise ValueError("above 15 GHz the Recommendation gives no bounds")
        return _out(20 * math.log10(fc / 1e6) - 28 + 10 * exponent * np.log10(d))                # (13)
    if min(h1, h2) <= 0:
        raise ValueError("the antennas must be above the ground")
    slope = 25.0 if bound == "upper" else 20.0
    a, b = h1 - road_height, h2 - road_height
    if min(a, b) > 0:
        r, far = 4 * a * b / lam, 40.0                                                           # (3), (7)
        base = abs(20 * math.log10(lam ** 2 / (8 * math.pi * a * b)))                            # (5), (8)
    else:
        r, far = 20.0, 30.0
        base = abs(20 * math.log10(lam / (2 * math.pi * r)))                                     # (11)
    x = np.log10(d / r)
    return _out(base + margin[bound] + np.where(d <= r, slope, far) * x)                         # (2), (4), (6), (9)-(12)


def p1411_corner(x1, x2, fc: float, w1: float, w2: float | None = None, angle_deg: float = 90.0, h1: float = 4.0,
                 h2: float = 1.5, residential: bool = False, chamfered: bool = False, road_height: float = 0.0):
    """Loss [dB] round a street corner with both antennas below the roofs,
    P.1411-13 Sec. 4.1.3.

    ``x1``, ``x2``: distances [m] from the two ends to the middle of the crossing;
    ``w1``, ``w2``: widths [m] of their streets. From 0.8 to 2 GHz reflected and
    diffracted waves are added (needs ``w2``; ``angle_deg`` is the corner angle,
    34 to 180 degrees). From 2 to 38 GHz, right angles only, the loss jumps by
    20 dB behind the corner (30 dB when ``residential``) and then grows quickly;
    ``chamfered``: buildings with cut corners, which reflect into the side street.
    There ``x1`` should be more than 20 m, and the heights ``h1``, ``h2`` and
    ``road_height`` are those of :func:`p1411_los`."""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    if np.any(x1 <= 0) or np.any(x2 < 0):
        raise ValueError("x1 must be positive and x2 not negative")
    f, lam = fc / 1e6, C / fc
    _check("frequency", f, 800, 38000, "MHz")
    if f <= 2000:
        if w2 is None:
            raise ValueError("below 2 GHz the model needs the width w2 of the second street")
        if np.any(x2 <= 0):
            raise ValueError("below 2 GHz x2 must be positive")
        al = math.radians(angle_deg)
        if not 0.6 < al <= math.pi:
            raise ValueError("the corner angle must lie between 34.4 and 180 degrees")
        k = 20 * math.log10(4 * math.pi / lam)
        refl = 20 * np.log10(x1 + x2) + x1 * x2 * 3.86 / al ** 3.5 / (w1 * w2) + k               # (15), (16)
        da = 40 / (2 * math.pi) * (np.arctan(x2 / w2) + np.arctan(x1 / w1) - math.pi / 2)        # (18)
        diff = 10 * np.log10(x1 * x2 * (x1 + x2)) + 2 * da - 0.1 * (90 - angle_deg) + k          # (17)
        return _out(-10 * np.log10(10 ** (-refl / 10) + 10 ** (-diff / 10)))                     # (14), sign of P.1411-8
    if angle_deg != 90:
        raise ValueError("above 2 GHz the model holds for right angles only")
    if chamfered and residential:
        raise ValueError("chamfered buildings: urban environments only")
    corner, dc = (30.0 if residential else 20.0), 30.0
    beta = 4.2 + (1.4 * math.log10(f) - 7.8) * (0.8 * np.log10(x1) - 1.0) if chamfered else 6.0  # (22)
    y = np.maximum(x2 - w1 / 2, 1.0)
    turn = np.where(y <= 1 + dc, corner / math.log10(1 + dc) * np.log10(y), corner)              # (20)
    att = np.where(y > 1 + dc, 10 * beta * np.log10(np.maximum((x1 + x2) / (x1 + w1 / 2 + dc), 1e-9)), 0.0)  # (21)
    return _out(p1411_los(x1, fc, h1, h2, road_height) + turn + att)                             # (19)


def _turns(x, fc, h1, h2, dc, road_height):
    x = [float(v) for v in x]
    if len(x) not in (1, 2, 3) or min(x) < 0 or x[0] == 0:
        raise ValueError("a route has one, two or three street lengths, the first above 0")
    if len(x) == 1:
        return p1411_los(x[0], fc, h1, h2, road_height)
    s1, s2 = 3.45e4 * fc ** -0.46, 0.54 * fc ** 0.076                                            # (66), (70)
    end = max((s1 if len(x) == 2 else s2) ** 2, dc)
    if x[-1] <= end:                                                                             # behind the corner
        a = _turns(x[:-1], fc, h1, h2, dc, road_height)
        if x[-1] == 0:
            return a
        y = x[:-1] + [np.nextafter(end, np.inf)]
        return a + (_turns(y, fc, h1, h2, dc, road_height) - a) * x[-1] / end
    loss = p1411_los(sum(x), fc, h1, h2, road_height) + 10 * math.log10(math.prod(x) / sum(x))
    return loss - 20 * math.log10(s1) - (20 * math.log10(s2) if len(x) == 3 else 0.0)            # (65), (69)


def p1411_street_grid(routes, fc: float, h1: float = 1.5, h2: float = 1.5, corner_m: float = 30.0,
                      road_height: float = 0.0) -> float:
    """Loss [dB] between two devices 1.5 to 4 m above the streets of a
    rectangular grid, P.1411-13 Sec. 4.3.2 (430 MHz to 4.86 GHz, up to 1 km).

    ``routes``: the street lengths [m] of every way from one device to the
    other, such as ``[(80, 120, 60), (40, 120, 100)]``: one length with line of
    sight, two round one corner, three round two corners. The powers of all
    ways are added (68). ``corner_m``: length of the change behind a corner."""
    _check("frequency", fc / 1e6, 430, 4860, "MHz")
    routes = [routes] if np.isscalar(routes[0]) else list(routes)
    _check("route length", [sum(r) for r in routes], 0, 1000, "m")
    loss = np.array([_turns(r, fc, h1, h2, corner_m, road_height) for r in routes])
    return float(-10 * np.log10(np.sum(10 ** (-loss / 10))))


# --------------------------------------------------------------------------- #
# outdoors, over the roofs
# --------------------------------------------------------------------------- #

def p1411_over_roofs(d_m, fc: float, h1: float, h2: float = 1.5, h_roof: float = 15.0, street_width: float | None = None,
                     building_separation: float = 40.0, orientation: float = 90.0, covered_m=None,
                     metropolitan: bool = False):
    """Loss [dB] from a mast at ``h1`` over rows of buildings of about the
    same height ``h_roof`` down into a street, P.1411-13 Sec. 4.2.2.1 (0.8 to 26
    GHz, 20 m to 5 km, mast 4 to 55 m, device ``h2`` at 1 to 3 m).

    ``building_separation`` b [m]: distance between the rows;
    ``street_width``: b / 2 unless given; ``orientation``: angle [deg] between
    the street and the path; ``covered_m``: length [m] of the path over the
    buildings (all of it unless given). ``metropolitan`` counts up to 2 GHz."""
    d, f, lam, b = np.asarray(d_m, float), fc / 1e6, C / fc, float(building_separation)
    _check("frequency", f, 800, 26000, "MHz")
    _check("distance", d, 20, 5000, "m")
    _check("mast height", h1, 4, 55, "m")
    _check("device height", h2, 1, 3, "m")
    if h_roof <= h2:
        raise ValueError("the roofs must be higher than the device")
    if not 0 <= orientation <= 90:
        raise ValueError("orientation must lie between 0 and 90 degrees")
    w = b / 2 if street_width is None else float(street_width)
    cover = d if covered_m is None else np.broadcast_to(np.asarray(covered_m, float), d.shape)
    if np.any(cover <= 0):
        raise ValueError("covered_m must be positive")
    phi, dh = float(orientation), h1 - h_roof                                                    # (29)
    ori = -10 + 0.354 * phi if phi < 35 else 2.5 + 0.075 * (phi - 35) if phi < 55 else 4.0 - 0.114 * (phi - 55)  # (26)
    rts = -8.2 - 10 * math.log10(w) + 10 * math.log10(f) + 20 * math.log10(h_roof - h2) + ori    # (25)

    def screens_1(x):                                                                            # (37)-(41)
        ka = 71.4 if f > 2000 else 54.0
        if dh > 0:
            top, kd = -18 * math.log10(1 + dh) + ka, 18.0
        else:
            ka = 73.0 if f > 2000 else 54.0
            top, kd = ka - np.where(x >= 500, 0.8 * dh, 1.6 * dh * x / 1000), 18 - 15 * dh / h_roof
        kf = -8.0 if f > 2000 else -4 + (1.5 if metropolitan else 0.7) * (f / 925 - 1)
        return top + kd * np.log10(x / 1000) + kf * math.log10(f) - 9 * math.log10(b)

    def screens_2(x):                                                                            # (42)-(47)
        up = 10 ** (-math.log10(math.sqrt(b / lam)) - np.log10(x) / 9 + 10 / 9 * math.log10(b / 2.35))
        low = (0.00023 * b * b - 0.1827 * b - 9.4978) / math.log10(f) ** 2.938 + 0.000781 * b + 0.06923
        if dh < low:
            th = math.atan(dh / b)
            q = b / (2 * math.pi * x) * math.sqrt(lam / math.hypot(dh, b)) * (1 / th - 1 / (2 * math.pi + th))
        else:
            q = np.where(dh > up, 2.35 * (max(dh, 0.0) / x * math.sqrt(b / lam)) ** 0.9, b / x)
        return -10 * np.log10(q ** 2)

    if dh == 0:
        msd = screens_2(d)
    else:
        dbp = abs(dh) * np.sqrt(cover / lam)                                                     # (36)
        upp, lo = screens_1(dbp), screens_2(dbp)                                                 # (34), (35)
        mid, gap = (upp + lo) / 2, upp - lo                                                      # (31), (33)
        t = np.log10(d) - np.log10(dbp)                                                          # "log" read as log10
        settled = cover > lam * d ** 2 / dh ** 2                                                 # (28)
        one, two = screens_1(d), screens_2(d)
        t1, t2 = np.tanh(t / 0.1), np.tanh(t / np.where(gap == 0, 1.0, gap * 0.0417))            # (32)
        msd = np.where(gap > 0, np.where(settled, -t1 * (one - mid) + mid, t1 * (two - mid) + mid),
                       np.where(gap == 0, two, np.where(settled, one - t2 * (upp - mid) - upp + mid,
                                                        two + t2 * (mid - lo) + mid - lo)))       # (30)
    return _out(32.4 + 20 * np.log10(d / 1000) + 20 * math.log10(f) + np.maximum(rts + msd, 0.0))  # (23), (24)


def p1411_over_roofs_suburban(d_m, fc: float, h1: float, h2: float = 1.5, h_roof: float = 7.5,
                              street_width: float = 15.0, orientation: float = 90.0):
    """Loss [dB] from a mast above the roofs into a suburban street, P.1411-13
    Sec. 4.2.2.2 (0.8 to 38 GHz, 10 m to 5 km, mast 1 to 100 m above and device 4 to
    10 m below the roofs, streets 10 to 25 m wide). Close to the mast the direct
    wave counts, then waves reflected more and more often between the
    houses, and far away the wave diffracted over the roof."""
    d, f, lam = np.asarray(d_m, float), fc / 1e9, C / fc
    _check("frequency", f, 0.8, 38, "GHz")
    _check("distance", d, 10, 5000, "m")
    _check("mast above the roofs", h1 - h_roof, 1, 100, "m")
    _check("roofs above the device", h_roof - h2, 4, 10, "m")
    _check("street width", street_width, 10, 25, "m")
    if not h1 > h_roof > h2:
        raise ValueError("the mast must be above and the device below the roofs")
    if not 0 < orientation <= 90:
        raise ValueError("orientation must lie above 0 and up to 90 degrees")
    sin, cos = math.sin(math.radians(orientation)), math.cos(math.radians(orientation))

    def node(k):
        a = street_width * (h1 - h2) * (2 * k + 1) / (2 * (h_roof - h2))                         # (55)
        b = a - k * street_width                                                                 # (56)
        dk = math.hypot(b / sin, h1 - h2)                                                        # (50)
        dkp = math.hypot(a / math.sin(math.atan2(a * sin, b * cos)), h1 - h2)                    # (54), (57)
        return dk, 20 * math.log10(4 * math.pi * dkp / (0.4 ** k * lam))                         # (51)
    nodes = [node(k) for k in range(5)]
    d1, d2, d3, d4 = (n[0] for n in nodes[1:])
    d_rd = (0.25 * d3 + 0.25 * d4 - 0.16 * d1 - 0.35 * d2) * math.log10(f) + 0.25 * d1 + 0.56 * d2 + 0.10 * (d3 + d4)  # (52)
    while nodes[-1][0] < d_rd:
        nodes.append(node(len(nodes)))
    x, y = map(np.array, zip(*nodes))
    l_rd = np.interp(d_rd, x, y)                                                                 # (53)
    return _out(np.where(d < x[0], _free_space(d, lam),
                         np.where(d < d_rd, np.interp(d, x, y), 32.1 * np.log10(d / d_rd) + l_rd)))  # (48), (49)


# --------------------------------------------------------------------------- #
# outdoors, among houses
# --------------------------------------------------------------------------- #

def p1411_residential(d_m: float, fc: float, h1: float = 1.5, h2: float = 1.5, corners=(), buildings_per_km2: float = 1000.0,
                      mean_height: float = 8.0, lowest_height: float = 6.0, three_storey_height: float = 12.0,
                      house1: tuple = (10.0, 8.0), house2: tuple = (10.0, 8.0), parts: bool = False):
    """Loss [dB] between two devices below the roofs among houses, P.1411-13
    Sec. 4.3.3 (2 to 26 GHz, up to 1 km): along the roads, between the houses
    and over the roofs, with their powers added.

    ``d_m``: direct distance; ``corners``: one ``(angle, before, after)`` for every
    bend of the road, with the angle [deg] it turns by and the road lengths [m]
    from the sender to the bend and from there to the receiver;
    ``buildings_per_km2``, ``mean_height`` (of the houses with less than three
    storeys), ``lowest_height`` and ``three_storey_height`` give how far one sees
    between the houses; ``house1``, ``house2``: distance and height [m] of the
    house next to each end on the direct line. ``parts=True`` returns the three
    losses as well. The way between the houses never has less loss than
    free space: the formula was not made for distances shorter than one can see."""
    d, f, lam = float(d_m), fc / 1e9, C / fc
    _check("frequency", f, 2, 26, "GHz")
    _check("distance", d, 0, 1000, "m")
    _check("antenna height", [h1, h2], 1.2, lowest_height, "m")
    (a, hb1), (c, hb2) = house1, house2
    b = d - a - c
    fs = float(_free_space(d, lam))
    road = fs
    for angle, before, after in corners:
        if not 0 < angle <= 90:
            raise ValueError("a bend must turn by more than 0 and up to 90 degrees")
        road += (7.18 * math.log10(angle) + 0.97 * math.log10(f) + 6.1) * (1 - math.exp(-3.72e-5 * angle * before * after))  # (74)
    if not mean_height > lowest_height:
        raise ValueError("mean_height must be above lowest_height")
    g, dl = (three_storey_height - h2) / (mean_height - lowest_height), 1 + 0.18 * (mean_height - lowest_height)  # (84)
    wp = 4 / math.pi * 15.0 * (1 - 0.55 * (1 - math.exp(-dl * g)) / (dl ** 2 * (1 - math.exp(-g))) * math.exp(-0.18 * h2))  # (83), (85)
    see = 1000 * g / (buildings_per_km2 * wp * (1 - math.exp(-g))) * math.exp((h2 - lowest_height) / (mean_height - lowest_height))
    see *= 1000                                                                                  # (82) gives km
    houses = fs + max(30.6 * math.log10(d / see) + 6.88 * math.log10(f) + 5.76, 0.0)             # (75)
    if b > 0:
        def edge(h, x, y):                                                                       # (77)-(80)
            v = h * math.sqrt(2 / lam * (1 / x + 1 / y))
            return 6.9 + 20 * math.log10(math.sqrt((v - 0.1) ** 2 + 1) + v - 0.1) if v > -0.78 else 0.0
        roofs = fs + edge(hb1 - h1, a, b) + edge(hb2 - h2, b, c) + 10 * math.log10((a + b) * (b + c) / (b * (a + b + c)))
    else:
        roofs = math.inf                                                                         # no two houses in between
    total = -10 * math.log10(sum(10 ** (-x / 10) for x in (road, houses, roofs)))                # (71)
    return (total, dict(road=road, houses=houses, roofs=roofs, visible_m=see)) if parts else total
