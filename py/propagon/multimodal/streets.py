"""Street networks for traffic (3.1): generated grids, OpenStreetMap and Overture Maps streets.

A :class:`StreetNetwork` is a set of junctions (``nodes``, metres in the
scene's coordinates) joined by :class:`Street` centre lines, each with a number
of lanes per direction, a lane width, a sidewalk width and a speed limit.
:mod:`propagon.multimodal.traffic` drives vehicles and pedestrians on it, and
:meth:`StreetNetwork.ground_labels` tells the camera and LiDAR which ground
points are road, crosswalk and sidewalk.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..scene import points_in_polygon

GROUND, ROAD, SIDEWALK, CROSSWALK = 1, 2, 3, 4

# OSM highway classes that carry motor traffic: lanes per direction and speed limit (km/h)
# used when a street has no ``lanes`` / ``maxspeed`` tag. Propagon's own defaults.
ROAD_DEFAULTS = {
    "motorway": (2, 100), "motorway_link": (1, 60), "trunk": (2, 80), "trunk_link": (1, 50),
    "primary": (2, 50), "primary_link": (1, 50), "secondary": (1, 50), "secondary_link": (1, 50),
    "tertiary": (1, 50), "tertiary_link": (1, 50), "unclassified": (1, 40), "residential": (1, 40),
    "living_street": (1, 20),
}


@dataclass
class Street:
    """A centre line from node ``a`` to node ``b``. ``lanes_ab`` and
    ``lanes_ba`` are the lanes in each direction (0 = one-way street)."""

    a: int
    b: int
    line: np.ndarray
    lanes_ab: int = 1
    lanes_ba: int = 1
    lane_width: float = 3.25
    sidewalk: float = 3.0
    speed: float = 13.9                 # m/s
    name: str = ""
    info: dict = field(default_factory=dict)

    @property
    def half_width(self) -> float:
        """Half the width of the carriageway (m)."""
        return 0.5 * (self.lanes_ab + self.lanes_ba) * self.lane_width

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.line, axis=0), axis=1).sum())


class StreetNetwork:
    """``nodes (N, 2)`` and a list of :class:`Street`. ``drive_on`` is ``"right"`` or ``"left"``."""

    def __init__(self, nodes, streets, drive_on: str = "right", attribution: str = ""):
        if drive_on not in ("right", "left"):
            raise ValueError("drive_on is 'right' or 'left'")
        self.nodes = np.asarray(nodes, float).reshape(-1, 2)
        self.streets = list(streets)
        self.drive_on = drive_on
        self.attribution = attribution
        for s in self.streets:
            s.line = np.asarray(s.line, float).reshape(-1, 2)

    def __repr__(self):
        return (f"StreetNetwork({len(self.nodes)} nodes, {len(self.streets)} streets, "
                f"{sum(s.length for s in self.streets) / 1e3:.2f} km)")

    @property
    def degree(self) -> np.ndarray:
        d = np.zeros(len(self.nodes), int)
        for s in self.streets:
            d[s.a] += 1
            d[s.b] += 1
        return d

    def ends(self, node: int) -> list:
        """Street ends at ``node``: ``(street index, True if the street starts here,
        heading (rad) out of the junction)``, sorted by heading."""
        return self._ends([(i, s) for i, s in enumerate(self.streets) if node in (s.a, s.b)])[node]

    def _ends(self, streets=None) -> list:
        """:meth:`ends` of every node."""
        out = [[] for _ in self.nodes]
        for i, s in enumerate(self.streets) if streets is None else streets:
            for node, d, start in ((s.a, s.line[1] - s.line[0], True), (s.b, s.line[-2] - s.line[-1], False)):
                out[node].append((i, start, math.atan2(d[1], d[0])))
        return [sorted(e, key=lambda x: x[2]) for e in out]

    def junction_radius(self, node: int) -> float:
        """Distance from the node at which lanes stop: where the kerbs of
        neighbouring streets meet, plus room for a crosswalk and turning."""
        return self._radius(self.ends(node))

    def _radius(self, e, cut: bool = True) -> float:
        """The same from the street ends at the node. ``cut``: less where a street is short."""
        if len(e) < 2:
            return 0.0
        r = 0.0
        for k in range(len(e)):
            i, j = e[k], e[(k + 1) % len(e)]
            ang = (j[2] - i[2]) % (2 * math.pi)
            wi, wj = self.streets[i[0]].half_width, self.streets[j[0]].half_width
            if 1e-3 < ang < math.pi - 0.2:
                # kerb lines at distances wi, wj from the centre lines cross at this distance
                r = max(r, (wj + wi * math.cos(ang)) / math.sin(ang), (wi + wj * math.cos(ang)) / math.sin(ang))
        w = max(self.streets[x[0]].half_width for x in e)
        r = r + 7.0 if len(e) > 2 else max(r, 1.0)
        return float(min(r, 4.0 * w + 10.0, 0.4 * min(self.streets[x[0]].length for x in e) if cut else np.inf))

    def kerbs(self) -> list:
        """The edges of the carriageways as polylines ``(K, 2)``, two per street and
        open at the junctions. A street that lies within its junctions has none."""
        from .traffic import _offset, _trim
        r = [self._radius(e) if len(e) > 2 else 0.0 for e in self._ends()]
        return [_trim(_offset(s.line, side * s.half_width), r[s.a], r[s.b]) for s in self.streets
                if s.length > r[s.a] + r[s.b] + 2.0 for side in (1, -1)]

    def crosswalks(self) -> list:
        """The middle lines ``(2, 2)`` of the crosswalks, from kerb to kerb: one on every
        street at a junction of three or more, just inside the stop line."""
        from .traffic import _offset, _trim
        r = [max(self._radius(e) - 2.0, 0.0) if len(e) > 2 else 0.0 for e in self._ends()]
        out = []
        for s in self.streets:
            side = [_trim(_offset(s.line, k * (s.half_width + s.sidewalk / 2)), r[s.a], r[s.b]) for k in (1, -1)]
            for node, end in ((s.a, 0), (s.b, -1)):
                if r[node]:
                    p, q = side[0][end], side[1][end]         # where people step off the middle of the sidewalk
                    kerb = 0.5 * s.sidewalk / (2 * s.half_width + s.sidewalk) * (q - p)
                    out.append(np.array([p + kerb, q - kerb]))
        return out

    # ------------------------------------------------------------------ #
    def ground_labels(self, xy) -> np.ndarray:
        """Label of each ground point ``(N, 2)``: 1 ground, 2 road, 3 sidewalk, 4 crosswalk."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        out = np.full(len(xy), GROUND, np.uint8)
        if not len(xy):
            return out
        road = np.zeros(len(xy), bool)
        walk = np.zeros(len(xy), bool)
        cross = np.zeros(len(xy), bool)
        deg = self.degree
        for s in self.streets:
            hw = s.half_width
            m = hw + s.sidewalk
            near = np.nonzero(np.all((xy >= s.line.min(0) - m) & (xy <= s.line.max(0) + m), axis=1))[0]
            if not len(near):
                continue
            d, along = _distance(xy[near], s.line)
            road[near] |= d <= hw
            walk[near] |= (d > hw) & (d <= m)
            for node, a in ((s.a, along), (s.b, s.length - along)):
                if deg[node] > 2:
                    r = self.junction_radius(node)
                    cross[near] |= (d <= hw) & (a > r - 3.5) & (a < r - 0.5) & (np.mod(d + 0.3, 1.2) < 0.6)
        out[walk] = SIDEWALK
        out[road] = ROAD
        out[cross] = CROSSWALK
        return out

    def clip(self, x=(-np.inf, np.inf), y=(-np.inf, np.inf), junctions: bool = False) -> StreetNetwork:
        """The part of the network inside a box; streets are cut at its border
        (the cut ends are where vehicles enter and leave). With ``junctions=True``
        those in the box keep their shape: their streets go on beyond the border
        until they are clear of them, and end before the next junction outside."""
        lo, hi = np.array([x[0], y[0]], float), np.array([x[1], y[1]], float)
        if junctions:
            return self._clip(lo, hi)
        pieces = []
        for s in self.streets:
            run = []
            for p, q, t0, te in zip(s.line[:-1], s.line[1:], *_within(s.line, lo, hi)):
                d = q - p
                if t0 >= te:
                    if len(run) > 1:
                        pieces.append((s, run))
                    run = []
                    continue
                if not run or t0 > 0:
                    if len(run) > 1:
                        pieces.append((s, run))
                    run = [p + t0 * d]
                run.append(p + te * d)
                if te < 1:
                    pieces.append((s, run))
                    run = []
            if len(run) > 1:
                pieces.append((s, run))
        return _assemble([(np.array(r), dict(lanes_ab=s.lanes_ab, lanes_ba=s.lanes_ba, lane_width=s.lane_width,
                                             sidewalk=s.sidewalk, speed=s.speed, name=s.name, info=s.info))
                          for s, r in pieces], self.drive_on, self.attribution)

    def _clip(self, lo, hi) -> StreetNetwork:
        """:meth:`clip` with whole junctions."""
        from .traffic import _trim
        within, radius, pieces = ((self.nodes >= lo) & (self.nodes <= hi)).all(1), [self._radius(e) for e in self._ends()], []
        for s in self.streets:
            t0, te = _within(s.line, lo, hi)
            if not np.any(t0 < te):
                continue
            step = np.linalg.norm(np.diff(s.line, axis=0), axis=1)
            at = np.cumsum(step) - step
            cut = []                                          # how much is left out at the start and at the end
            for node, other, far in ((s.a, s.b, np.min((at + t0 * step)[t0 < te])), (s.b, s.a, s.length - np.max((at + te * step)[t0 < te]))):
                clear = s.length - (2.5 * radius[other] + 0.1 if within[other] else 0.0)      # see _radius
                cut.append(0.0 if within[node] else max(min(max(far, radius[node]), clear), 0.0))
            if within[s.a] or within[s.b] or s.length - sum(cut) > 15.0:
                pieces.append((s, _trim(s.line, *cut) if any(cut) else s.line))
        return _assemble([(r, {k: getattr(s, k) for k in s.__dataclass_fields__ if k not in ("a", "b", "line")}) for s, r in pieces],
                         self.drive_on, self.attribution)

    def largest_component(self) -> StreetNetwork:
        """Only the largest connected part of the network (by street length)."""
        comp = np.arange(len(self.nodes))
        for _ in range(len(self.nodes)):
            old = comp.copy()
            for s in self.streets:
                comp[s.a] = comp[s.b] = min(comp[s.a], comp[s.b])
            if np.array_equal(old, comp):
                break
        if not self.streets:
            return self
        tot = {}
        for s in self.streets:
            tot[comp[s.a]] = tot.get(comp[s.a], 0.0) + s.length
        best = max(tot, key=tot.get)
        keep = [s for s in self.streets if comp[s.a] == best]
        used = sorted({n for s in keep for n in (s.a, s.b)})
        m = {n: i for i, n in enumerate(used)}
        return StreetNetwork(self.nodes[used], [_with(s, a=m[s.a], b=m[s.b]) for s in keep], self.drive_on, self.attribution)

    # ------------------------------------------------------------------ #
    def record(self) -> dict:
        """JSON record (stored with a sequence)."""
        return dict(nodes=self.nodes.round(3).tolist(), drive_on=self.drive_on, attribution=self.attribution,
                    streets=[dict(a=s.a, b=s.b, line=s.line.round(3).tolist(), lanes_ab=s.lanes_ab, lanes_ba=s.lanes_ba,
                                  lane_width=s.lane_width, sidewalk=s.sidewalk, speed=s.speed, name=s.name)
                             for s in self.streets])

    @classmethod
    def from_record(cls, r) -> StreetNetwork:
        return cls(r["nodes"], [Street(**s) for s in r["streets"]], r["drive_on"], r.get("attribution", ""))

    def to_sumo(self, folder) -> tuple:
        """Write ``net.nod.xml`` and ``net.edg.xml`` for SUMO's ``netconvert``
        (``netconvert -n net.nod.xml -e net.edg.xml -o net.net.xml``). The two files cannot
        say on which side people drive: add ``--lefthand`` for a network with
        ``drive_on="left"``, which also stands as a comment in ``net.edg.xml``."""
        from pathlib import Path
        from xml.sax.saxutils import quoteattr
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        deg = self.degree
        n = ["<nodes>"] + [f'  <node id="n{i}" x="{p[0]:.3f}" y="{p[1]:.3f}" '
                           f'type="{"traffic_light" if deg[i] > 2 else "priority"}"/>'
                           for i, p in enumerate(self.nodes)] + ["</nodes>"]
        e = ["<edges>"] + (["  <!-- traffic on the left: run netconvert with the option lefthand -->"] if self.drive_on == "left" else [])
        for i, s in enumerate(self.streets):
            for tag, a, b, lanes, line in (("f", s.a, s.b, s.lanes_ab, s.line), ("r", s.b, s.a, s.lanes_ba, s.line[::-1])):
                if lanes:
                    shape = " ".join(f"{x:.3f},{y:.3f}" for x, y in line)
                    one_way = ' spreadType="center"' if not (s.lanes_ab and s.lanes_ba) else ""
                    named = f" name={quoteattr(s.name)}" if s.name else ""
                    e.append(f'  <edge id="{tag}{i}" from="n{a}" to="n{b}" numLanes="{lanes}" speed="{s.speed:.2f}" '
                             f'width="{s.lane_width}" shape="{shape}"{named}{one_way}/>')
        e.append("</edges>")
        a, b = folder / "net.nod.xml", folder / "net.edg.xml"
        a.write_text("\n".join(n), encoding="utf-8")
        b.write_text("\n".join(e), encoding="utf-8")
        return str(a), str(b)


def _with(s: Street, **kw) -> Street:
    d = {k: getattr(s, k) for k in s.__dataclass_fields__}
    d.update(kw)
    return Street(**d)


def _within(line, lo, hi) -> tuple:
    """From where to where each piece of a polyline lies in a box (0 its start, 1 its
    end; it does not where the first of them is not smaller)."""
    p, d = line[:-1], np.diff(line, axis=0)
    inside = (p >= lo) & (p <= hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(d != 0, (lo - p) / d, np.where(inside, -np.inf, np.inf))
        t2 = np.where(d != 0, (hi - p) / d, np.inf)
    return np.maximum(np.minimum(t1, t2).max(1), 0.0), np.minimum(np.maximum(t1, t2).min(1), 1.0)


def _distance(P, line):
    """Distance ``(N,)`` of points to a polyline and arc length of the nearest point."""
    best = np.full(len(P), np.inf)
    along = np.zeros(len(P))
    s0 = 0.0
    for p, q in zip(line[:-1], line[1:]):
        d = q - p
        L = float(np.hypot(*d))
        if L < 1e-9:
            continue
        t = np.clip((P - p) @ d / L ** 2, 0, 1)
        r = np.hypot(*(P - p - t[:, None] * d).T)
        m = r < best
        best[m], along[m] = r[m], s0 + t[m] * L
        s0 += L
    return best, along


def _assemble(lines, drive_on="right", attribution="", snap: float = 0.5) -> StreetNetwork:
    """A network from ``(polyline, street keywords)`` whose end points meet at shared nodes."""
    nodes, key = [], {}

    def node(p):
        k = (round(p[0] / snap), round(p[1] / snap))
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                j = key.get((k[0] + dx, k[1] + dy))
                if j is not None and np.hypot(*(nodes[j] - p)) <= snap:
                    return j
        key[k] = len(nodes)
        nodes.append(np.asarray(p, float))
        return key[k]
    streets = []
    for line, kw in lines:
        line = line[np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-6]]
        if len(line) < 2:
            continue
        a, b = node(line[0]), node(line[-1])
        if a == b and Street(0, 0, line).length < 20.0:
            continue
        line = line.copy()
        line[0], line[-1] = nodes[a], nodes[b]
        streets.append(Street(a, b, line, **kw))
    return _join(StreetNetwork(nodes if nodes else np.zeros((0, 2)), streets, drive_on, attribution))


def _merge_junctions(net: StreetNetwork, closer: float = 20.0) -> StreetNetwork:
    """Join junctions less than ``closer`` metres apart (maps split one real
    junction into several nodes) into one at their middle."""
    while True:
        deg = net.degree
        short = [s for s in net.streets if s.a != s.b and deg[s.a] > 2 and deg[s.b] > 2 and s.length < closer]
        if not short:
            return net
        x = min(short, key=lambda s: s.length)
        a, b = x.a, x.b
        mid = 0.5 * (net.nodes[a] + net.nodes[b])
        out = []
        for s in net.streets:
            if s is x or ({s.a, s.b} == {a, b} and s.length < 2 * closer):
                continue
            line = s.line.copy()
            if s.a in (a, b):
                line[0] = mid
            if s.b in (a, b):
                line[-1] = mid
            out.append(_with(s, line=line))
        net = _assemble([(s.line, {k: getattr(s, k) for k in s.__dataclass_fields__ if k not in ("a", "b", "line")})
                         for s in out], net.drive_on, net.attribution)


def _join(net: StreetNetwork) -> StreetNetwork:
    """Merge the two streets at every node of degree 2 that have the same lanes and speed."""
    streets = list(net.streets)
    at = {}
    for s in streets:
        at.setdefault(s.a, []).append(s)
        at.setdefault(s.b, []).append(s)
    gone = set()
    for n in list(at):
        ss = at[n]
        if len(ss) != 2 or ss[0] is ss[1]:
            continue
        p, q = ss
        # orient p into n and q out of n
        if p.b != n:
            if q.b == n:
                p, q = q, p
            else:
                p = _swap(p, streets, at)
        if q.a != n:
            q = _swap(q, streets, at)
        same = (p.lanes_ab, p.lanes_ba, p.lane_width, p.speed) == (q.lanes_ab, q.lanes_ba, q.lane_width, q.speed)
        if not same or p.a == q.b:
            continue
        m = _with(p, b=q.b, line=np.vstack([p.line, q.line[1:]]), name=p.name or q.name)
        for x in (p, q):
            streets[:] = [y for y in streets if y is not x]
        streets.append(m)
        at[p.a] = [m if y is p else y for y in at[p.a]]
        at[q.b] = [m if y is q else y for y in at[q.b]]
        gone.add(n)
    keep = [i for i in range(len(net.nodes)) if i not in gone and at.get(i)]
    m = {n: i for i, n in enumerate(keep)}
    return StreetNetwork(net.nodes[keep] if keep else np.zeros((0, 2)), [_with(s, a=m[s.a], b=m[s.b]) for s in streets],
                         net.drive_on, net.attribution)


def _swap(s, streets, at):
    r = _with(s, a=s.b, b=s.a, line=s.line[::-1].copy(), lanes_ab=s.lanes_ba, lanes_ba=s.lanes_ab)
    streets[:] = [r if y is s else y for y in streets]
    for n in {s.a, s.b}:
        at[n] = [r if y is s else y for y in at[n]]
    return r


# --------------------------------------------------------------------------- #
# Generated and downloaded streets
# --------------------------------------------------------------------------- #

def grid_streets(n_x: int = 4, n_y: int = 4, block: float = 60.0, street: float = 20.0, lanes: int = 1,
                 lane_width: float = 3.25, speed: float = 13.9, extend: float = 40.0,
                 drive_on: str = "right") -> StreetNetwork:
    """The streets between the blocks of :func:`propagon.city_grid` (same
    arguments), running ``extend`` metres past the outer blocks. The sidewalks
    fill the space between the lanes and the walls."""
    pitch = block + street
    X = (n_x * pitch - street) / 2 + extend
    Y = (n_y * pitch - street) / 2 + extend
    xs = [-(n_x * pitch - street) / 2 + (i + 1) * pitch - street / 2 for i in range(n_x - 1)]
    ys = [-(n_y * pitch - street) / 2 + (j + 1) * pitch - street / 2 for j in range(n_y - 1)]
    walk = street / 2 - lanes * lane_width
    if walk < 1.0:
        raise ValueError(f"{lanes} lane(s) each way of {lane_width} m do not leave room for sidewalks in a {street} m street")
    kw = dict(lanes_ab=lanes, lanes_ba=lanes, lane_width=lane_width, sidewalk=walk - 0.3, speed=speed)
    lines = []
    for i, x in enumerate(xs):
        stops = [-Y, *ys, Y]
        lines += [(np.array([[x, a], [x, b]]), dict(kw, name=f"avenue {i + 1}")) for a, b in zip(stops[:-1], stops[1:])]
    for j, y in enumerate(ys):
        stops = [-X, *xs, X]
        lines += [(np.array([[a, y], [b, y]]), dict(kw, name=f"street {j + 1}")) for a, b in zip(stops[:-1], stops[1:])]
    return _assemble(lines, drive_on)


def _speed(v, default):
    """OSM ``maxspeed`` ("50", "30 mph") or Overture speed to m/s."""
    if v is None:
        return default / 3.6
    s = str(v).split(";")[0].strip().lower()
    try:
        return float(s[:-3]) * 0.44704 if s.endswith("mph") else float(s.replace("km/h", "")) / 3.6
    except ValueError:
        return default / 3.6


def _lanes(tags, cls):
    base = ROAD_DEFAULTS[cls][0]
    one = str(tags.get("oneway", "")).lower() in ("yes", "true", "1", "-1") or cls == "motorway" \
        or tags.get("junction") in ("roundabout", "circular")

    def num(k):
        try:
            return int(float(str(tags[k]).split(";")[0]))
        except (KeyError, ValueError):
            return None
    n = num("lanes")
    if one:
        f, b = (n or base), 0
        if str(tags.get("oneway")) == "-1":
            f, b = 0, f
    else:
        f, b = num("lanes:forward"), num("lanes:backward")
        if f is None or b is None:
            half = max(1, n // 2) if n else base
            f, b = f or half, b or half
    return min(f, 3), min(b, 3)


def streets_from_osm(src, origin=None, bbox=None, drive_on: str = "right", lane_width: float = 3.25,
                     sidewalk: float = 3.0) -> StreetNetwork:
    """Streets of an OpenStreetMap extract (XML or Overpass JSON: a path, text or
    bytes), for the scene that :func:`propagon.from_osm` builds from it. Use the
    scene's ``origin``. ``bbox = (xmin, ymin, xmax, ymax)`` in metres cuts the
    network. Lanes, direction and speed come from the tags, or from
    ``ROAD_DEFAULTS`` where a street has none."""
    from ..scene import ATTRIBUTION, enu_from_latlon, parse_osm
    nodes, ways, _ = parse_osm(src)
    roads = [(w, ids, tags, geom) for w, ids, tags, geom in ways if tags.get("highway") in ROAD_DEFAULTS
             and tags.get("area") != "yes"]
    if not roads:
        raise ValueError("no streets (ways with a 'highway' tag) in this extract")
    ll = {}
    for w, ids, tags, geom in roads:
        if geom is not None:
            ids[:] = ids or [(round(a, 7), round(b, 7)) for a, b in geom]
            ll.update(zip(ids, geom))
        else:
            ll.update({i: nodes[i] for i in ids if i in nodes})
    if origin is None:
        origin = tuple(np.mean(np.array(list(ll.values())), axis=0))
    keys = list(ll)
    E = np.column_stack(enu_from_latlon(np.array([ll[k][0] for k in keys]), np.array([ll[k][1] for k in keys]), origin)[:2])
    xy = dict(zip(keys, E))
    use = {}
    for _, ids, _, _ in roads:
        for i in ids:
            use[i] = use.get(i, 0) + 1
    lines = []
    for w, ids, tags, geom in roads:
        cls = tags["highway"]
        f, b = _lanes(tags, cls)
        kw = dict(lanes_ab=f, lanes_ba=b, lane_width=lane_width, sidewalk=sidewalk,
                  speed=_speed(tags.get("maxspeed"), ROAD_DEFAULTS[cls][1]), name=tags.get("name", ""),
                  info={"osm_id": w, "class": cls})
        ids = [i for i in ids if i in xy]
        cut = [0] + [k for k in range(1, len(ids) - 1) if use[ids[k]] > 1] + [len(ids) - 1]
        for p, q in zip(cut[:-1], cut[1:]):
            if q > p:
                lines.append((np.array([xy[i] for i in ids[p:q + 1]]), kw))
    net = _merge_junctions(_assemble(lines, drive_on, ATTRIBUTION["osm"]))
    if bbox is not None:
        net = net.clip((bbox[0], bbox[2]), (bbox[1], bbox[3])).largest_component()
    return net


def fetch_streets(lat: float, lon: float, radius_m: float = 300.0, url: str | None = None, cache: str | None = None,
                  **kw) -> StreetNetwork:
    """Download the streets around a point from the Overpass API (OpenStreetMap),
    with the origin at that point as in :func:`propagon.fetch_osm`."""
    import urllib.parse
    import urllib.request
    from pathlib import Path

    from ..scene import OVERPASS_URL
    if cache and Path(cache).exists():
        text = Path(cache).read_text(encoding="utf-8")
    else:
        q = (f'[out:json][timeout:60];way["highway"~"^({"|".join(ROAD_DEFAULTS)})$"]'
             f"(around:{radius_m:.0f},{lat:.7f},{lon:.7f});out geom;")
        req = urllib.request.Request(url or OVERPASS_URL, data=urllib.parse.urlencode({"data": q}).encode(),
                                     headers={"User-Agent": "propagon"})
        with urllib.request.urlopen(req, timeout=90) as r:
            text = r.read().decode("utf-8")
        if cache:
            Path(cache).write_text(text, encoding="utf-8")
    kw.setdefault("bbox", (-radius_m, -radius_m, radius_m, radius_m))
    return streets_from_osm(text, origin=(lat, lon), **kw)


# --------------------------------------------------------------------------- #
# Streets of a map that has none
# --------------------------------------------------------------------------- #

def find_streets(scene, area=None, gap: float = 11.0, lane_width: float = 3.25, sidewalk: float = 1.5,
                 speed: float = 11.1, drive_on: str = "right") -> StreetNetwork:
    """Streets for a map that has none: the lines halfway between its blocks.

    A block is a group of buildings with less than ``gap`` metres between
    neighbours. If the whole map is one block, a narrower gap is tried, then a
    ring around it; without buildings, two streets cross in the middle. Every
    street has one lane each way. ``area = ((x0, x1), (y0, y1))``: the part of
    the map, by default all of it. This is a guess from the buildings alone:
    use the real streets (:func:`streets_from_osm`) where you have them."""
    lo, hi = scene.bounds()
    (x0, x1), (y0, y1) = area if area is not None else ((lo[0], hi[0]), (lo[1], hi[1]))
    kw = dict(lanes_ab=1, lanes_ba=1, lane_width=lane_width, sidewalk=sidewalk, speed=speed)
    if min(x1 - x0, y1 - y0) < 60.0:
        raise ValueError("the area is too small for streets (less than 60 m)")
    h = max(1.5, math.sqrt((x1 - x0) * (y1 - y0) / 250_000))
    nx, ny = int(math.ceil((x1 - x0) / h)), int(math.ceil((y1 - y0) / h))
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * h, y0 + (np.arange(ny) + 0.5) * h)
    own, at = _stands(scene, X, Y, h)
    if not (own >= 0).any():
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        ends = [(x0, my), (x1, my), (mx, y0), (mx, y1)]
        return _assemble([(np.array([e, (mx, my)]), dict(kw)) for e in ends], drive_on)
    near = _nearest(own >= 0, at, X, Y)
    d = np.hypot(X - at[..., 0].ravel()[near], Y - at[..., 1].ravel()[near])
    who = own.ravel()[near]
    for g in (gap, 0.75 * gap):
        block = _blocks(who, d, g)
        if (block != block[0, 0]).any():
            break
    else:                                                 # one block: a ring halfway to the edge of the map
        edge = np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y))
        block = np.where(edge < d, -1, block)
    net = _merge_junctions(_assemble([(line, dict(kw)) for line in _borders(block, x0, y0, h)], drive_on))
    return net.largest_component()


def _stands(scene, X, Y, h):
    """What stands in each cell of a raster: ``own`` = number of the building (or
    a number of its own for a cell with another shape in it), -1 for nothing,
    and ``at`` = the point that counts for distances."""
    own, at = np.full(X.shape, -1), np.stack([X, Y], -1)
    x0, y0, (ny, nx) = X[0, 0] - h / 2, Y[0, 0] - h / 2, X.shape
    for k, b in enumerate(scene.buildings):
        if b.base > scene.floor(*b.footprint.mean(0)) + 4.5:
            continue
        q = np.asarray(b.footprint, float)
        i0, j0 = np.maximum(((q.min(0) - (x0, y0)) / h).astype(int), 0)
        i1, j1 = np.minimum(((q.max(0) - (x0, y0)) / h).astype(int) + 1, (nx, ny))
        if i0 < i1 and j0 < j1:
            box = (slice(j0, j1), slice(i0, i1))
            m = points_in_polygon(np.c_[X[box].ravel(), Y[box].ravel()], q).reshape(j1 - j0, i1 - i0)
            own[box] = np.where(m, k, own[box])
        for p, r in zip(q, np.roll(q, -1, 0)):            # the walls, also of what is narrower than a cell
            w = p + np.linspace(0, 1, int(np.hypot(*(r - p)) / (0.5 * h)) + 2)[:, None] * (r - p)
            c = ((w - (x0, y0)) // h).astype(int)
            ok = np.all((c >= 0) & (c < (nx, ny)), 1)
            i, j = c[ok].T
            free = own[j, i] < 0
            own[j[free], i[free]] = k
            at[j[free], i[free]] = w[ok][free]
    if any(b["building"] < 0 for b in scene._all_blocks() if "obj" not in b):       # meshes: look down on them
        top = scene.bounds()[1][2] + 1.0
        P = np.c_[X.ravel(), Y.ravel(), np.full(X.size, top)]
        t, _ = scene.cast(P, np.array([0.0, 0.0, -1.0]))
        m = (top - t.reshape(X.shape) > scene.ground_z + 0.5) & (own < 0)
        own[m] = len(scene.buildings) + np.arange(m.sum())
    return own, at


def _nearest(seed, at, X, Y):
    """For every cell of a raster the (flat) number of the nearest ``seed`` cell:
    jump flooding (Rong and Tan, Symposium on Interactive 3D Graphics, 2006)."""
    ny, nx = seed.shape
    best = np.where(seed, np.arange(seed.size).reshape(seed.shape), -1)
    px, py = at[..., 0].ravel(), at[..., 1].ravel()

    def far(b):
        return np.where(b >= 0, np.hypot(X - px[b], Y - py[b]), np.inf)
    d = far(best)
    k = 1 << max(0, int(math.ceil(math.log2(max(nx, ny)))) - 1)
    steps = [1]
    while k:
        steps.append(k)
        k //= 2
    for k in [*steps, 1]:
        for dy in (-k, 0, k):
            for dx in (-k, 0, k):
                if (dy or dx) and abs(dy) < ny and abs(dx) < nx:
                    c = np.full_like(best, -1)
                    c[max(-dy, 0):ny - max(dy, 0), max(-dx, 0):nx - max(dx, 0)] = \
                        best[max(dy, 0):ny + min(dy, 0), max(dx, 0):nx + min(dx, 0)]
                    e = far(c)
                    m = e < d
                    best[m], d[m] = c[m], e[m]
    return best


def _blocks(who, d, gap):
    """Join what stands less than ``gap`` metres apart: for every cell the number of its block."""
    pairs = []
    for a, b, da, db in ((who[:, 1:], who[:, :-1], d[:, 1:], d[:, :-1]), (who[1:], who[:-1], d[1:], d[:-1])):
        m = (a != b) & (da + db < gap)
        pairs.append(np.c_[np.minimum(a[m], b[m]), np.maximum(a[m], b[m])])
    up = {}

    def root(i):
        while up.get(i, i) != i:
            up[i] = i = up.get(up[i], up[i])
        return i
    for i, j in np.unique(np.concatenate(pairs), axis=0).tolist():
        i, j = root(i), root(j)
        up[max(i, j)] = min(i, j)
    names, back = np.unique(who, return_inverse=True)
    return np.array([root(i) for i in names.tolist()])[back].reshape(who.shape)


def _borders(block, x0, y0, h) -> list:
    """The lines along which the regions of a raster meet, smoothed: from where
    three of them meet, or the edge of the raster, to the next such place."""
    next_to: dict = {}

    def join(a, b):
        next_to.setdefault(a, []).append(b)
        next_to.setdefault(b, []).append(a)
    for j, i in zip(*(x.tolist() for x in np.nonzero(block[:, 1:] != block[:, :-1]))):
        join((i + 1, j), (i + 1, j + 1))
    for j, i in zip(*(x.tolist() for x in np.nonzero(block[1:] != block[:-1]))):
        join((i, j + 1), (i + 1, j + 1))
    used, chains = set(), []

    def follow(a, b):
        chain = [a, b]
        used.add(frozenset((a, b)))
        while len(next_to[chain[-1]]) == 2 and chain[-1] != chain[0]:
            c = next(x for x in next_to[chain[-1]] if x != chain[-2])
            used.add(frozenset((chain[-1], c)))
            chain.append(c)
        chains.append(chain)
    for a in [a for a, to in next_to.items() if len(to) != 2] + list(next_to):        # rings have no such place
        for b in next_to[a]:
            if frozenset((a, b)) not in used:
                follow(a, b)
    out = []
    for chain in chains:
        p = np.array(chain, float)
        p = np.vstack([p[:1], 0.5 * (p[1:] + p[:-1]), p[-1:]])
        n = min(int(round(9.0 / h)), (len(p) - 1) // 2)              # the mean over 9 m to each side, less at the ends
        c = np.vstack([np.zeros(2), np.cumsum(p, 0)])
        i = np.arange(len(p))
        w = np.minimum(np.minimum(i, len(p) - 1 - i), n)
        p = (c[i + w + 1] - c[i - w]) / (2 * w + 1)[:, None]
        out.append(_straighten(p * h + (x0, y0), 1.0))
    return out


def _straighten(p, tol):
    """Fewer points for a line, none of the others more than ``tol`` metres away
    from it (Douglas and Peucker, 1973)."""
    keep, todo = {0, len(p) - 1}, [(0, len(p) - 1)]
    if np.allclose(p[0], p[-1]):
        todo = [(0, len(p) // 2), (len(p) // 2, len(p) - 1)]
        keep.add(len(p) // 2)
    while todo:
        a, b = todo.pop()
        if b - a > 1:
            d = _distance(p[a + 1:b], p[[a, b]])[0]
            k = int(np.argmax(d))
            if d[k] > tol:
                keep.add(a + 1 + k)
                todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return p[sorted(keep)]
