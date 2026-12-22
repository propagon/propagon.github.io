"""Network layouts: many transmitters and receivers, pairing, power maps and
KML import/export.

A :class:`Layout` collects transmitters, receivers (with their tracks and
segments), the scenario of every link, which links to simulate, and an optional
WGS84 reference coordinate for geographic import and export. Channels come from
:meth:`Layout.get_channels`, which runs one :class:`~propagon.simulation.Simulation`
per scenario with shared settings.

KML files follow the conventions of the QuaDRiGa layout format (placemarks named
``tx_<name>``, ``rx_<name>`` and ``seg_<scenario>[:<scenario>...]``, simulation
settings in ``ExtendedData``) so layouts can be drawn and checked in Google
Earth.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from .antenna import AntennaArray
from .geometry import SPEED_OF_LIGHT
from .layout import Receiver, Track, Transmitter, hex_sites

__all__ = ["Layout", "geodetic_to_enu", "enu_to_geodetic"]

_A, _F = 6378137.0, 1 / 298.257223563
_E2 = _F * (2 - _F)
KML_NS = "http://www.opengis.net/kml/2.2"


def _ecef(lat, lon, h):
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    n = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
    return np.stack([(n + h) * np.cos(lat) * np.cos(lon), (n + h) * np.cos(lat) * np.sin(lon),
                     (n * (1 - _E2) + h) * np.sin(lat)], -1)


def _enu_basis(lat0, lon0):
    la, lo = np.deg2rad(lat0), np.deg2rad(lon0)
    return np.array([[-np.sin(lo), np.cos(lo), 0.0],
                     [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                     [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])


def geodetic_to_enu(lat, lon, h, ref):
    """WGS84 latitude/longitude (deg) and height (m) to local east/north/up
    metres around ``ref = (lat0, lon0, h0)``."""
    lat0, lon0, h0 = ref
    d = _ecef(np.asarray(lat, float), np.asarray(lon, float), np.asarray(h, float)) - _ecef(lat0, lon0, h0)
    return d @ _enu_basis(lat0, lon0).T


def enu_to_geodetic(xyz, ref):
    """Inverse of :func:`geodetic_to_enu` (iterative, mm accuracy)."""
    lat0, lon0, h0 = ref
    p = _ecef(lat0, lon0, h0) + np.asarray(xyz, float) @ _enu_basis(lat0, lon0)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    lon = np.arctan2(y, x)
    r = np.hypot(x, y)
    lat = np.arctan2(z, r * (1 - _E2))
    for _ in range(6):
        n = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
        h = r / np.cos(lat) - n
        lat = np.arctan2(z, r * (1 - _E2 * n / (n + h)))
    n = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
    h = r / np.cos(lat) - n
    return np.rad2deg(lat), np.rad2deg(lon), h


@dataclass
class Layout:
    """Transmitters, receivers and the scenario of every link.

    ``scenario`` is one name for all links, a list with one name per receiver,
    or a matrix ``[n_rx][n_tx]``. ``pairing`` (``n_rx x n_tx`` booleans) marks
    the links to simulate (all by default). ``reference`` is the WGS84
    ``(lat, lon, height)`` of the local origin, used for KML files. ``fc`` is the
    carrier frequency in Hz, or a list of several (maps use the first one).
    """

    tx: list = field(default_factory=list)
    rx: list = field(default_factory=list)
    scenario: object = "UMa"
    fc: float | list = 3.5e9
    pairing: np.ndarray | None = None
    reference: tuple = (52.5163, 13.3777, 0.0)
    name: str = "Layout"
    update_rate: float | None = None

    def __post_init__(self):
        if self.pairing is None:
            self.pairing = np.ones((len(self.rx), len(self.tx)), bool)

    # ------------------------------------------------------------ basics
    @property
    def n_tx(self) -> int:
        return len(self.tx)

    @property
    def n_rx(self) -> int:
        return len(self.rx)

    @property
    def n_links(self) -> int:
        return int(np.count_nonzero(self.pairing))

    def link_scenario(self, i: int, j: int):
        sc = self.scenario
        if isinstance(sc, (list, tuple)):
            row = sc[i]
            return row[j] if isinstance(row, (list, tuple)) else row
        return sc

    def set_scenario(self, scenario, rx=None, tx=None, indoor_fraction: float | None = None,
                     los_corr_dist: float | None = None, rng=None) -> np.ndarray:
        """Assign ``scenario`` to the links between the receivers ``rx`` and the transmitters
        ``tx`` (indices; default: all).

        ``indoor_fraction`` puts this share of the receivers ``rx`` indoors at random.
        ``los_corr_dist`` replaces the scenario's correlation distance of the LOS state in
        metres (a small value makes the states of neighbours independent). The LOS states
        follow the scenario's LOS probability; :meth:`los_states` shows them. Returns
        the indoor flag of every receiver."""
        from .scenarios.tr38901 import get_scenario
        ri = range(self.n_rx) if rx is None else [int(i) for i in np.atleast_1d(rx)]
        ti = range(self.n_tx) if tx is None else [int(j) for j in np.atleast_1d(tx)]
        if los_corr_dist is not None:
            import copy as _c
            scenario = _c.copy(get_scenario(scenario))
            scenario.los_corr_dist = max(float(los_corr_dist), 1e-3)
        table = [[self.link_scenario(i, j) for j in range(self.n_tx)] for i in range(self.n_rx)]
        for i in ri:
            for j in ti:
                table[i][j] = scenario
        self.scenario = table
        if indoor_fraction is not None:
            rng = np.random.default_rng(rng)
            for i in ri:
                self.rx[i].indoor = bool(rng.random() < indoor_fraction)
        return np.array([bool(r.indoor) for r in self.rx])

    def los_states(self, **sim_kw) -> np.ndarray:
        """State (``"LOS"``, ``"NLOS"`` or ``"O2I"``) of every link at the start of its track, as
        :meth:`get_channels` with the same arguments draws it; empty for unpaired links."""
        out = np.full((self.n_rx, self.n_tx), "", dtype=object)
        for i, r in enumerate(self.rx):
            for j, t in enumerate(self.tx):
                if self.pairing[i, j]:
                    sim = self._sim(self.link_scenario(i, j), sim_kw)
                    out[i, j] = sim.large_scale(t, r)["state"]
        return out

    def copy(self) -> "Layout":
        import copy as _c
        return _c.deepcopy(self)

    # -------------------------------------------------------- generators
    @classmethod
    def generate(cls, kind: str = "hexagonal", n_sites: int = 7, isd: float = 500.0,
                 height: float = 25.0, sectors: int = 3, array: AntennaArray | None = None,
                 downtilt: float = 0.0, fc: float = 3.5e9, rng=None, area=None, **kw) -> "Layout":
        """Transmitter layouts.

        ``"hexagonal"``/``"regular"``: hexagonal grid of ``n_sites`` sites (1, 7,
        19, 37...) with ``sectors`` sectors (1, 3 or 6; ``"regular6"`` = 6) at
        bearings 30 + k 360/sectors deg; ``"indoor"``: the 12 ceiling sites of
        the TR 38.901 indoor-office layout (120 m x 50 m, 20 m spacing), one
        downward-facing sector each; ``"random"``: ``n_sites`` sites uniform in
        ``area = (x0, x1, y0, y1)``."""
        rng = np.random.default_rng(rng)
        arr = array if array is not None else AntennaArray(1, 1, "V", "3gpp")
        if kind in ("hexagonal", "regular", "regular6"):
            if kind == "regular6":
                sectors = 6
            rings = 0
            while 1 + 3 * rings * (rings + 1) < n_sites:
                rings += 1
            xy = hex_sites(rings, isd)[:n_sites]
            bear = [0.0] if sectors == 1 else [30.0 + k * 360.0 / sectors for k in range(sectors)]
        elif kind == "indoor":
            xs, ys = np.arange(6) * 20.0 - 50.0, np.array([-10.0, 10.0])
            xy = np.array([(x, y) for y in ys for x in xs])
            height = 3.0 if height == 25.0 else height
            bear, downtilt = [0.0], 90.0 if downtilt == 0.0 else downtilt
        elif kind == "random":
            x0, x1, y0, y1 = area or (-isd, isd, -isd, isd)
            xy = np.stack([rng.uniform(x0, x1, n_sites), rng.uniform(y0, y1, n_sites)], 1)
            bear = [0.0] if sectors == 1 else [30.0 + k * 360.0 / sectors for k in range(sectors)]
        else:
            raise ValueError("kind must be 'hexagonal', 'regular', 'regular6', 'indoor' or 'random'")
        txs = []
        for s, (x, y) in enumerate(xy):
            for k, b in enumerate(bear):
                txs.append(Transmitter([x, y, height], array=arr, orientation=(b, downtilt, 0.0),
                                       name=f"BS{s + 1}" + (f"-{k + 1}" if len(bear) > 1 else "")))
        return cls(tx=txs, rx=[], fc=fc, **kw)

    def randomize_rx(self, n: int, radius: float | None = None, center=(0.0, 0.0),
                     height=(1.5, 1.5), track_length: float = 0.0, spacing: float = 0.1,
                     indoor_fraction: float = 0.0, min_distance: float = 10.0,
                     array: AntennaArray | None = None, rng=None) -> "Layout":
        """Drop ``n`` receivers uniformly in a disc of ``radius`` (default: the
        transmitter extent plus 20 %), heights uniform in ``height``, at least
        ``min_distance`` from every transmitter; with ``track_length`` each
        gets a straight track with a random heading. Pairing is reset to all
        links. Returns ``self``."""
        rng = np.random.default_rng(rng)
        if radius is None:
            ext = np.array([np.hypot(*(t.position[:2] - center)) for t in self.tx] or [100.0])
            radius = 1.2 * float(ext.max()) + 50.0
        txp = np.array([t.position[:2] for t in self.tx]) if self.tx else np.zeros((0, 2))
        rxs = []
        while len(rxs) < n:
            r = radius * np.sqrt(rng.random())
            a = rng.uniform(0, 2 * np.pi)
            p = np.array(center, float) + r * np.array([np.cos(a), np.sin(a)])
            if txp.size and np.min(np.linalg.norm(txp - p, axis=1)) < min_distance:
                continue
            h = rng.uniform(*height)
            name = f"MT{len(rxs) + 1}"
            arr = array if array is not None else AntennaArray.omni()
            indoor = bool(rng.random() < indoor_fraction)
            if track_length > 0:
                tr = Track.linear([p[0], p[1], h], heading=float(rng.uniform(-180, 180)),
                                  distance=track_length, spacing=spacing)
                rxs.append(Receiver(track=tr, array=arr, name=name, indoor=indoor))
            else:
                rxs.append(Receiver(position=[p[0], p[1], h], array=arr, name=name, indoor=indoor))
        self.rx = rxs
        self.pairing = np.ones((self.n_rx, self.n_tx), bool)
        return self

    # ----------------------------------------------------------- pairing
    def set_pairing(self, method: str = "all", threshold_db: float = 10.0, sim=None,
                    max_links: int | None = None) -> "Layout":
        """``"all"`` links, or ``"power"``: per receiver keep the transmitters
        whose quick received power (path loss and antenna gain, see
        :meth:`power_map`) is within ``threshold_db`` of the strongest (and
        at most ``max_links``). Returns ``self``."""
        if method == "all":
            self.pairing = np.ones((self.n_rx, self.n_tx), bool)
            return self
        if method != "power":
            raise ValueError("method must be 'all' or 'power'")
        P = np.array([[self._quick_power(t, r.track.positions[0], sim, i, j)
                       for j, t in enumerate(self.tx)] for i, r in enumerate(self.rx)])
        best = P.max(axis=1, keepdims=True)
        pair = P >= best - threshold_db
        if max_links is not None:
            order = np.argsort(-P, axis=1)
            for i in range(self.n_rx):
                pair[i, order[i, max_links:]] = False
        self.pairing = pair
        return self

    def _sim(self, scenario, sim_kw):
        from .simulation import Simulation
        key = repr(scenario)
        cache = self.__dict__.setdefault("_sims", {})
        if key not in cache or cache[key][0] != sim_kw:
            cache[key] = (dict(sim_kw), Simulation(scenario, fc=self.fc, **sim_kw))
        return cache[key][1]

    def _quick_power(self, t: Transmitter, p, sim, i=None, j=None, kind="quick", sim_kw=None):
        from .antenna import array_gain_db
        sc = self.link_scenario(i, j) if i is not None else self.link_scenario(0, 0)
        s = sim if sim is not None else self._sim(sc, sim_kw or {})
        rx = Receiver(position=p)
        d = rx.track.positions[0] - t.position
        th = np.rad2deg(np.arccos(np.clip(d[2] / np.linalg.norm(d), -1, 1)))
        ph = np.rad2deg(np.arctan2(d[1], d[0]))
        g = float(np.max(array_gain_db(t.array.with_fc(s.fc), th, ph, t.orientation)))
        if kind == "detailed":
            ch = s.run(t, rx)
            return float((ch[0] if isinstance(ch, list) else ch).received_power_db()[0])
        ls = s.large_scale(t, rx)
        key = "pathloss_db" if kind == "quick" else "loss_db"   # quick: no shadow fading
        return g - float(np.ravel(ls[key])[0])

    def power_map(self, x, y, z: float = 1.5, kind: str = "quick", tx_power_dbm: float = 0.0,
                  sim_kw: dict | None = None, scenario=None, port=0):
        """Received power [dBm] over a grid for every transmitter, shape
        ``(n_tx, len(y), len(x))``. ``kind``: ``"quick"`` (path loss and the
        transmit antenna gain towards the point), ``"sf"`` (plus spatially
        consistent shadow fading), ``"detailed"`` (full channel, all paths and
        both antenna patterns). ``"phase"`` returns complex amplitudes in sqrt(mW)
        instead: the power of ``"quick"`` with the phase of the direct path, for a vertically
        polarized receiver, so that maps of several transmitters can be added
        coherently. ``port`` is the driven transmit port, or a vector of port weights."""
        if kind not in ("quick", "sf", "detailed", "phase"):
            raise ValueError("kind must be 'quick', 'sf', 'detailed' or 'phase'")
        sc = scenario if scenario is not None else self.link_scenario(0, 0)
        sim = self._sim(sc, sim_kw or {})
        X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
        pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, float(z))], 1)
        if kind == "phase":
            amp = np.stack([self._map_amplitude(t, pts, sim, port) for t in self.tx])
            return 10 ** (tx_power_dbm / 20) * amp.reshape(self.n_tx, len(y), len(x))
        out = np.zeros((self.n_tx, X.size))
        for j, t in enumerate(self.tx):
            if kind == "detailed":
                out[j] = [self._quick_power(t, p, sim, kind="detailed") for p in pts]
            else:
                out[j] = self._map_power(t, pts, sim, kind)
        return tx_power_dbm + out.reshape(self.n_tx, len(y), len(x))

    def _map_amplitude(self, t: Transmitter, pts, sim, port):
        """Complex received amplitude of the direct path for many points."""
        arr = t.array.with_fc(sim.fc)
        d = pts - t.position
        r = np.linalg.norm(d, axis=1)
        u = d / r[:, None]
        k0 = 2 * np.pi * sim.fc / SPEED_OF_LIGHT
        field = arr.field_gcs(u, t.orientation)[0] * np.exp(
            1j * k0 * u @ arr.positions_gcs(t.orientation).T)
        W = arr.port_weights()
        W = np.eye(field.shape[-1]) if W is None else W
        w = W[:, int(port)] if np.ndim(port) == 0 else W @ np.asarray(port)
        return 10 ** (-self._map_loss(t, pts, sim, "quick") / 20) * (field @ w) * np.exp(-1j * k0 * r)

    def _map_power(self, t: Transmitter, pts, sim, kind):
        """Vectorised quick/sf power for many points."""
        from .antenna import array_gain_db
        d = pts - t.position
        th = np.rad2deg(np.arccos(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1)))
        ph = np.rad2deg(np.arctan2(d[:, 1], d[:, 0]))
        return array_gain_db(t.array.with_fc(sim.fc), th, ph, t.orientation) - \
            self._map_loss(t, pts, sim, kind)

    def _map_loss(self, t: Transmitter, pts, sim, kind):
        """Path loss in dB (with shadow fading for ``"sf"``) for many points: per-point LOS state from the
        scenario's LOS probability and the spatially consistent LOS field, path
        loss (and shadow fading) from one large-scale call per state."""
        from .simulation import _norm_cdf
        sc_obj = sim.scenario
        d = pts - t.position
        d2d = np.hypot(d[:, 0], d[:, 1])
        p_los = np.array([float(sc_obj.los_probability(a, b, h_bs=t.position[2]))
                          for a, b in zip(d2d, pts[:, 2])])
        g = np.ravel(sim.fields.get(("los", t.key), sc_obj.los_corr_dist)(pts))
        los = _norm_cdf(g) < p_los
        loss = np.zeros(len(pts))
        key = "pathloss_db" if kind == "quick" else "loss_db"
        for state, m in (("LOS", los), ("NLOS", ~los)):
            if not m.any():
                continue
            idx = np.flatnonzero(m)
            r = Receiver(track=Track(pts[idx]))
            ls = sim.large_scale(t, r, force_state=state)
            loss[idx] = np.broadcast_to(np.asarray(ls[key], float), idx.shape)
        return loss

    # ----------------------------------------------------------- channels
    def get_channels(self, progress: bool = False, **sim_kw) -> dict:
        """Channels of all paired links: ``{(rx_name, tx_name): Channel}`` (lists with one
        channel per carrier when ``fc`` holds several frequencies).
        Keyword arguments go to :class:`~propagon.simulation.Simulation`."""
        out = {}
        for i, r in enumerate(self.rx):
            for j, t in enumerate(self.tx):
                if not self.pairing[i, j]:
                    continue
                sim = self._sim(self.link_scenario(i, j), sim_kw)
                ch = sim.run(t, r)
                for c in ch if isinstance(ch, list) else [ch]:
                    c.name = f"{t.name}_{r.name}"
                out[(r.name, t.name)] = ch
                if progress:
                    print(f"{len(out)}/{self.n_links} {t.name}_{r.name}")
        return out

    def builders(self, split_tx: bool = False, segment_length: float | None = 20.0,
                 overlap: float = 0.5, transition: str = "crossfade", **sim_kw) -> list:
        """Editable :class:`~propagon.builders.Builder` objects for all paired links, one per
        scenario (and per transmitter with ``split_tx``). Links of one builder share
        their random fields. Other keyword arguments go to :class:`~propagon.Simulation`."""
        from .builders import Builder
        groups = {}
        for i in range(len(self.rx)):
            for j in range(len(self.tx)):
                if self.pairing[i, j]:
                    sc = self.link_scenario(i, j)
                    key = (sc if isinstance(sc, str) else id(sc), j if split_tx else 0)
                    groups.setdefault(key, (sc, []))[1].append((j, i))
        return [Builder(self._sim(sc, sim_kw), self.tx, self.rx, pairs, segment_length, overlap,
                        transition) for sc, pairs in groups.values()]

    # ----------------------------------------------------------- KML I/O
    def to_kml(self, path, antennas: bool = False, res_deg: float = 1.0):
        """Write the layout as KML (placemarks for transmitters, receiver
        tracks and segment starts; pairing when not all links are used).

        ``antennas`` embeds the antenna patterns, sampled every ``res_deg`` degrees, as
        QDANT elements in the document, and each placemark refers to its antenna
        by number, so :meth:`from_kml` restores them."""
        ET.register_namespace("", KML_NS)
        k = lambda t: f"{{{KML_NS}}}{t}"   # noqa: E731
        root = ET.Element(k("kml"))
        doc = ET.SubElement(root, k("Document"))
        ET.SubElement(doc, k("name")).text = f"{self.name}.kml"
        ant_id = {}
        if antennas:
            from .arrayant import PatternArray, add_qdant_elements, from_array
            lib, seen = [], {}
            for dev in [*self.tx, *self.rx]:
                key = id(dev.array) if isinstance(dev.array, PatternArray) else repr(dev.array)
                if key not in seen:
                    lib.append(dev.array if isinstance(dev.array, PatternArray)
                               else from_array(dev.array, float(np.ravel(self.fc)[0]), res_deg))
                    seen[key] = len(lib)
                ant_id[id(dev)] = seen[key]
            add_qdant_elements(ET.SubElement(doc, k("ExtendedData")), lib)
        fol = ET.SubElement(doc, k("Folder"))
        ET.SubElement(fol, k("name")).text = self.name
        ext = ET.SubElement(fol, k("ExtendedData"))
        for nm, val in (("CenterFrequency", ",".join(f"{f:.12g}" for f in np.ravel(self.fc))),
                        ("ReferenceCoord", ",".join(f"{v:.9g}" for v in self.reference)),
                        ("UpdateRate", "" if self.update_rate is None else f"{self.update_rate:g}"),
                        ("Pairing", "" if self.pairing.all() else " ".join(
                            f"{j + 1},{i + 1}" for i, j in np.argwhere(self.pairing)))):
            if val:
                d = ET.SubElement(ext, k("Data"), name=nm)
                ET.SubElement(d, k("value")).text = val

        def coords(P):
            lat, lon, h = enu_to_geodetic(np.atleast_2d(P), self.reference)
            return " ".join(f"{b:.9f},{a:.9f},{c:.3f}" for a, b, c in zip(lat, lon, h - self.reference[2]))

        def placemark(name, P, line=False, data=None):
            pm = ET.SubElement(fol, k("Placemark"))
            ET.SubElement(pm, k("name")).text = name
            if data:
                e = ET.SubElement(pm, k("ExtendedData"))
                for nm, val in data.items():
                    d = ET.SubElement(e, k("Data"), name=nm)
                    ET.SubElement(d, k("value")).text = str(val)
            g = ET.SubElement(pm, k("LineString" if line else "Point"))
            ET.SubElement(g, k("altitudeMode")).text = "relativeToGround"
            ET.SubElement(g, k("coordinates")).text = coords(P)

        for t in self.tx:
            placemark(f"tx_{t.name.replace('_', '-')}", t.position,
                      data={"Orientation": ",".join(f"{v:g}" for v in t.orientation)}
                      | ({"Antenna": f":{ant_id[id(t)]}"} if antennas else {}))
        for i, r in enumerate(self.rx):
            tr = r.track
            line = tr.n_snapshots > 1
            data = {"Time": f"{tr.times[-1]:g}"} if line else {}
            if antennas:
                data["Antenna"] = f":{ant_id[id(r)]}"
            placemark(f"rx_{r.name.replace('_', '-')}", tr.positions if line else tr.positions[0],
                      line, data)
            segs = tr.segments or [dict(index=0, scenario=None, state=None)]
            for sgm in segs:
                names = []
                for j in range(self.n_tx):
                    sc = sgm.get("scenario") or self.link_scenario(i, j)
                    sc = sc if isinstance(sc, str) else getattr(sc, "name", "custom")
                    names.append(sc + (f"_{sgm['state']}" if sgm.get("state") else ""))
                placemark("seg_" + ":".join(names), tr.positions[sgm["index"]])
        ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)

    @classmethod
    def from_kml(cls, path, spacing: float = 0.1, reference=None) -> "Layout":
        """Read a KML layout: ``tx_``/``rx_`` placemarks (points or line
        strings) and ``seg_`` placemarks attached to the closest receiver
        position. Scenario names ending in ``_LOS``/``_NLOS`` force the state."""
        root = ET.parse(path).getroot()
        loc = lambda e: e.tag.rsplit("}", 1)[-1]   # noqa: E731
        fc, ref, pairs = 3.5e9, reference, None
        lib = {}
        if any(loc(e) == "arrayant" for e in root.iter()):
            from .arrayant import read_qdant
            ids = [int(e.get("id", n + 1)) for n, e in enumerate(
                e for e in root.iter() if loc(e) == "arrayant")]
            lib = dict(zip(ids, read_qdant(root)[0]))
        files = {}

        def antenna(data):
            """Array of a placemark: ``":2"`` is embedded, ``"file.qdant:2"`` stands next to the KML
            file; lists hold one array per carrier and the first is used."""
            ref_ = (data.get("Antenna") or "").split(",")[0].strip()
            if not ref_:
                return {}
            file, _, num = ref_.rpartition(":") if ":" in ref_ else (ref_, "", "1")
            if not file:
                return {"array": lib[int(num)]}
            from pathlib import Path
            from .arrayant import read_qdant
            if file not in files:
                files[file] = read_qdant(Path(path).parent / Path(file).name)[0]
            return {"array": files[file][int(num) - 1]}
        for d in root.iter():
            if loc(d) == "Data":
                v = next((x.text for x in d if loc(x) == "value"), None)
                if d.get("name") == "CenterFrequency" and v:
                    fc = [float(a) for a in v.split(",")]
                    fc = fc[0] if len(fc) == 1 else fc
                if d.get("name") == "ReferenceCoord" and v and ref is None:
                    ref = tuple(float(a) for a in v.split(","))
                if d.get("name") == "Pairing" and v:
                    pairs = [tuple(int(a) for a in s.split(",")) for s in v.split()]
        pms = []
        for pm in root.iter():
            if loc(pm) != "Placemark":
                continue
            name = next((x.text for x in pm if loc(x) == "name"), "") or ""
            c = next((x.text for x in pm.iter() if loc(x) == "coordinates"), "") or ""
            pts = np.array([[float(a) for a in s.split(",")] for s in c.split()])
            if pts.shape[1] == 2:
                pts = np.hstack([pts, np.zeros((len(pts), 1))])
            data = {d.get("name"): next((x.text for x in d if loc(x) == "value"), None)
                    for d in pm.iter() if loc(d) == "Data"}
            pms.append((name, pts, data))
        if ref is None:
            first = pms[0][1][0]
            ref = (first[1], first[0], 0.0)
        enu = lambda pts: geodetic_to_enu(pts[:, 1], pts[:, 0], pts[:, 2] + ref[2], ref)  # noqa: E731
        txs, rxs, segs = [], [], []
        for name, pts, data in pms:
            P = enu(pts)
            if name.startswith("tx_"):
                ori = tuple(float(v) for v in data.get("Orientation", "0,0,0").split(",")) \
                    if data.get("Orientation") else (0.0, 0.0, 0.0)
                txs.append(Transmitter(P[0], orientation=ori, name=name[3:], **antenna(data)))
            elif name.startswith("rx_"):
                if len(P) > 1:
                    tr = Track.from_waypoints(P, spacing=spacing)
                    if data.get("Time"):
                        tr.set_speed(tr.length / max(float(data["Time"]), 1e-12))
                else:
                    tr = Track.static(P[0])
                rxs.append(Receiver(track=tr, name=name[3:], **antenna(data)))
            elif name.startswith("seg_"):
                segs.append((name[4:].split(":"), P[0]))
        scen = []
        for r in rxs:
            mine = []
            for names, p in segs:
                d = np.linalg.norm(r.track.positions - p, axis=1)
                mine.append((int(np.argmin(d)), float(d.min()), names))
            mine = [m for m in mine if m[1] < 50.0]
            mine.sort()
            row = []
            if mine:
                for j in range(len(txs)):
                    nm = mine[0][2][min(j, len(mine[0][2]) - 1)]
                    row.append(_split_state(nm)[0])
                if len(mine) > 1 or _split_state(mine[0][2][0])[1]:
                    for idx, _, names in mine:
                        sc, st = _split_state(names[0])
                        r.track.add_segment(idx, sc if sc != row[0] else None, st)
            scen.append(row or ["UMa"] * len(txs))
        lay = cls(tx=txs, rx=rxs, scenario=scen, fc=fc, reference=ref)
        if pairs:
            lay.pairing = np.zeros((len(rxs), len(txs)), bool)
            for j, i in pairs:
                lay.pairing[i - 1, j - 1] = True
        return lay


def _split_state(name: str):
    for st in ("NLOS", "LOS"):
        if name.endswith("_" + st):
            return name[: -len(st) - 1], st
    return name, None
