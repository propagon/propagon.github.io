"""Coverage maps and site planning (2.0, module 4).

Coverage, best-server, SINR, delay-spread and angular-spread maps for any
number of base-station sites (sectors), computed either with the ray tracer on
a :class:`~propagon.scene.Scene` or with 3GPP path-loss formulas (with line of
sight taken from the map when a scene is given). Greedy site selection picks
base stations from candidate positions to reach a coverage or SINR target.

    sites = Site.tri_sector([0, 0, 30], power_dbm=46, antenna=pg.AntennaArray(element="3gpp"))
    cov = coverage_map(sites, x, y, fc=3.5e9, scene=scene, method="raytrace")
    cov.sinr_db, cov.best_server, cov.coverage(rx_dbm=-100), cov.summary()
    plan = plan_sites(roof_candidates(scene), x, y, n_sites=4, scene=scene)

Received power is the total power of the carrier at an isotropic receive
antenna (path gain + transmit antenna gain + transmit power); SINR uses the
thermal noise ``-174 dBm/Hz + 10 log10(bandwidth) + noise figure`` and treats
every other site on the same carrier as a full-load interferer.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import numpy as np

from .antenna import AntennaArray, array_gain_db

C0 = 299792458.0


# --------------------------------------------------------------------------- #
# Sites
# --------------------------------------------------------------------------- #

@dataclass
class Site:
    """One transmitter (a cell or sector).

    ``position`` (x, y, z) in scene metres (z above the flat ground, or above
    the terrain with ``coverage_map(..., heights="terrain")``). ``antenna`` is an
    :class:`~propagon.AntennaArray` (``None``: isotropic); its boresight points
    to ``azimuth_deg`` (TR 38.901 bearing: degrees from east, counter-clockwise)
    and ``downtilt_deg`` below the horizon."""

    position: np.ndarray
    power_dbm: float = 46.0
    antenna: AntennaArray | None = None
    azimuth_deg: float = 0.0
    downtilt_deg: float = 0.0
    name: str = ""

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=float).reshape(3)

    @classmethod
    def tri_sector(cls, position, power_dbm: float = 46.0, antenna: AntennaArray | None = None,
                   downtilt_deg: float = 6.0, azimuth0_deg: float = 30.0, name: str = "site"):
        """Three sectors 120 degrees apart (default antenna: the TR 38.901
        Table 7.3-1 element, 65 degree beamwidth, 8 dBi)."""
        ant = antenna if antenna is not None else AntennaArray(element="3gpp")
        return [cls(position, power_dbm, ant, (azimuth0_deg + 120.0 * k) % 360.0, downtilt_deg, f"{name}-{k + 1}")
                for k in range(3)]

    def antenna_gain_db(self, directions, fc: float = 3.5e9) -> np.ndarray:
        """Transmit antenna gain (dBi) towards unit ``directions`` (..., 3);
        ``fc`` sets the element spacing of arrays without a carrier."""
        d = np.asarray(directions, dtype=float)
        if self.antenna is None:
            return np.zeros(d.shape[:-1])
        th = np.rad2deg(np.arccos(np.clip(d[..., 2], -1, 1)))
        ph = np.rad2deg(np.arctan2(d[..., 1], d[..., 0]))
        ant = self.antenna if self.antenna.fc else self.antenna.with_fc(fc)
        return array_gain_db(ant, th, ph, (self.azimuth_deg, self.downtilt_deg, 0.0))


def roof_candidates(scene, min_height: float = 10.0, mast: float = 3.0, max_sites: int | None = None):
    """Candidate base-station positions: the centroid of every roof at least
    ``min_height`` metres high, ``mast`` metres above it (tallest first)."""
    out = []
    for bd in scene.buildings:
        if bd.top < min_height:
            continue
        c = bd.footprint.mean(0)
        out.append((bd.top, [float(c[0]), float(c[1]), float(bd.top + mast)]))
    out.sort(key=lambda t: -t[0])
    pos = [p for _, p in out]
    return np.array(pos[:max_sites] if max_sites else pos).reshape(-1, 3)


def grid_candidates(x, y, z: float, scene=None, spacing: float | None = None):
    """Candidate positions on a regular grid at height ``z``, outside buildings."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if spacing:
        x = np.arange(x.min(), x.max() + 1e-9, spacing)
        y = np.arange(y.min(), y.max() + 1e-9, spacing)
    X, Y = np.meshgrid(x, y)
    p = np.c_[X.ravel(), Y.ravel(), np.full(X.size, float(z))]
    if scene is not None and scene.n_buildings:
        p = p[scene.inside(p) < 0]
    return p


# --------------------------------------------------------------------------- #
# Coverage map
# --------------------------------------------------------------------------- #

def _db(p):
    with np.errstate(divide="ignore"):
        return 10 * np.log10(p)


def noise_dbm(bandwidth: float, noise_figure_db: float = 7.0) -> float:
    """Thermal noise power in dBm: -174 dBm/Hz + 10 log10(B) + NF."""
    return -174.0 + 10 * math.log10(bandwidth) + noise_figure_db


@dataclass
class CoverageMap:
    """Maps for ``S`` sites on the grid ``x`` (nx,) by ``y`` (ny,).

    ``gain_db (S, ny, nx)``: path gain including the transmit antenna (NaN
    inside buildings, ``-inf`` without a path). ``los``, ``delay_spread`` (s)
    and ``angular_spread`` (deg, azimuth of arrival) per site. ``scenario``: the
    3GPP scenario of a map made with ``method="3gpp"``. :meth:`error_bars` says how
    far the real levels can be from the map."""

    x: np.ndarray
    y: np.ndarray
    z: float
    fc: float
    sites: list
    gain_db: np.ndarray
    los: np.ndarray
    delay_spread: np.ndarray
    angular_spread: np.ndarray
    bandwidth: float = 20e6
    noise_figure_db: float = 7.0
    method: str = ""
    info: dict = field(default_factory=dict)
    scenario: object = None

    @property
    def n_sites(self):
        return len(self.sites)

    @property
    def indoor(self):
        return np.all(np.isnan(self.gain_db), axis=0)

    @property
    def rx_dbm(self) -> np.ndarray:
        """Received power (dBm) from every site ``(S, ny, nx)``."""
        p = np.array([s.power_dbm for s in self.sites], float)[:, None, None]
        return self.gain_db + p

    @property
    def noise_dbm(self) -> float:
        return noise_dbm(self.bandwidth, self.noise_figure_db)

    def _lin(self):
        r = self.rx_dbm
        return np.where(np.isfinite(r), 10 ** (np.nan_to_num(r, nan=-400, neginf=-400) / 10), 0.0)

    @property
    def best_server(self) -> np.ndarray:
        """Index of the strongest site (-1 indoors or without signal)."""
        p = self._lin()
        b = np.argmax(p, axis=0)
        return np.where((p.max(0) > 0) & ~self.indoor, b, -1)

    @property
    def best_rx_dbm(self) -> np.ndarray:
        """Received power of the best server (dBm; NaN indoors)."""
        r = _db(self._lin().max(0))
        return np.where(self.indoor, np.nan, r)

    @property
    def sinr_db(self) -> np.ndarray:
        """SINR of the best server with all other sites interfering (dB)."""
        p = self._lin()
        s = p.max(0)
        i = p.sum(0) - s
        n = 10 ** (self.noise_dbm / 10)
        r = _db(s / (i + n))
        return np.where(self.indoor, np.nan, r)

    def spectral_efficiency(self, max_bps_hz: float = 7.4, alpha: float = 0.6) -> np.ndarray:
        """Attenuated Shannon bound ``min(alpha log2(1 + SINR), max)`` (bit/s/Hz)."""
        g = 10 ** (np.nan_to_num(self.sinr_db, nan=-400) / 10)
        se = np.minimum(alpha * np.log2(1 + g), max_bps_hz)
        return np.where(self.indoor, np.nan, se)

    def coverage(self, rx_dbm: float | None = None, sinr_db: float | None = None) -> float:
        """Share of outdoor grid points with best-server power >= ``rx_dbm``
        and/or SINR >= ``sinr_db``."""
        ok = ~self.indoor
        m = ok.copy()
        if rx_dbm is not None:
            m &= np.nan_to_num(self.best_rx_dbm, nan=-np.inf) >= rx_dbm
        if sinr_db is not None:
            m &= np.nan_to_num(self.sinr_db, nan=-np.inf) >= sinr_db
        return float(m.sum() / max(ok.sum(), 1))

    def subset(self, idx) -> "CoverageMap":
        """The same maps for a subset of sites."""
        idx = list(idx)
        return CoverageMap(self.x, self.y, self.z, self.fc, [self.sites[i] for i in idx], self.gain_db[idx],
                           self.los[idx], self.delay_spread[idx], self.angular_spread[idx],
                           self.bandwidth, self.noise_figure_db, self.method, dict(self.info), self.scenario)

    def serving(self, what: str) -> np.ndarray:
        """``delay_spread``, ``angular_spread`` or ``los`` of the best server."""
        a = getattr(self, what)
        b = self.best_server
        out = np.take_along_axis(a, np.maximum(b, 0)[None], 0)[0].astype(float)
        return np.where(b < 0, np.nan, out)

    def error_bars(self, error=None, level: float = 0.95, draws: int | None = None, seed: int = 0):
        """How far the real levels can be from this map: a :class:`~propagon.uncertainty.MapErrorBars` with a band per
        point, the interval of the covered share and the probability of coverage at every point.

        ``error`` is a :class:`~propagon.uncertainty.ModelError`. Maps of a 3GPP path loss (``method="3gpp"``) take the
        shadow fading of their scenario by default. If their line of sight was drawn at random (no scene), it is drawn
        again too. Ray-traced maps need an error from a comparison with measurements
        (:meth:`~propagon.uncertainty.ModelError.from_comparison`): there is no built-in accuracy of the ray tracer.
        ``draws`` possible maps are made (by default 400, on large maps down to 100)."""
        from .uncertainty import ModelError, map_error_bars
        idx = np.flatnonzero(~self.indoor.ravel())
        X, Y = np.meshgrid(self.x, self.y)
        P = np.c_[X.ravel(), Y.ravel()][idx]
        if error is None:
            if self.method != "3gpp":
                raise ValueError(f"a map made with method={self.method!r} has no error of its own: pass a ModelError, for example "
                                 "ModelError.from_comparison(predicted, measured) with measurements of a similar place")
            d = np.min([np.hypot(*(P - s.position[:2]).T) for s in self.sites], axis=0)
            error = ModelError.from_scenario(self.scenario, self.fc, h_bs=self.info["h_bs"], h_ut=self.z,
                                             distance=float(np.median(np.maximum(d, 10.0))) if len(d) else 200.0)
        los = self.los.reshape(self.n_sites, -1)[:, idx]
        redraw = self._los_draw(P, los) if self.info.get("los_from") == "random" else None
        return map_error_bars(self.rx_dbm.reshape(self.n_sites, -1)[:, idx], P, self.noise_dbm, error,
                              [s.position for s in self.sites], los, self.indoor.shape, idx, None, level, draws, seed, redraw)

    def _los_draw(self, P, los):
        """Probability of line of sight of every link and the change of its level when that state flips."""
        p, other = np.zeros(los.shape), np.zeros(los.shape)
        for s, site in enumerate(self.sites):
            pos = site.position
            q = np.c_[P, np.full(len(P), self.z)]
            p[s], pl, alt = _loss_3gpp(self.scenario, pos, q, self.z, self.fc, float(pos[2]), los[s])
            other[s] = pl - alt
        return dict(p=p, other=other, corr_distance_m=float(self.scenario.los_corr_dist))

    def summary(self, rx_dbm: float = -100.0, sinr_db: float = 0.0) -> dict:
        ok = ~self.indoor
        s = self.sinr_db[ok]
        r = self.best_rx_dbm[ok]
        ds = self.serving("delay_spread")[ok]
        return dict(method=self.method, sites=self.n_sites, points=int(ok.sum()),
                    coverage_rx=self.coverage(rx_dbm=rx_dbm), coverage_sinr=self.coverage(sinr_db=sinr_db),
                    median_rx_dbm=float(np.nanmedian(np.where(np.isfinite(r), r, np.nan))) if r.size else float("nan"),
                    median_sinr_db=float(np.nanmedian(np.where(np.isfinite(s), s, np.nan))) if s.size else float("nan"),
                    sinr_5pct_db=float(np.nanpercentile(np.where(np.isfinite(s), s, np.nan), 5)) if s.size else float("nan"),
                    median_delay_spread_ns=float(np.nanmedian(ds) * 1e9) if np.isfinite(ds).any() else float("nan"),
                    los_share=float(np.nanmean(self.serving("los")[ok])) if ok.any() else float("nan"),
                    noise_dbm=self.noise_dbm)


def _angular_spread_deg(p, dirs):
    """Power-weighted circular azimuth spread sqrt(-2 ln R) in degrees."""
    phi = np.arctan2(dirs[..., 1], dirs[..., 0])
    s = p.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.abs((p * np.exp(1j * phi)).sum(-1)) / s
        return np.rad2deg(np.sqrt(-2 * np.log(np.clip(R, 1e-12, 1.0))))


def _grid_points(x, y, z, scene, heights):
    X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
    pts = np.c_[X.ravel(), Y.ravel(), np.full(X.size, float(z))]
    ter = getattr(scene, "terrain", None) if scene is not None else None
    if ter is not None:
        pts[:, 2] += ter.height(pts[:, 0], pts[:, 1])
    elif scene is not None:
        pts[:, 2] += scene.ground_z
    if scene is not None and scene.n_buildings:
        inside = scene.inside(pts) >= 0
    else:
        inside = np.zeros(len(pts), bool)
    return X.shape, pts, inside


def _site_position(site, scene, heights):
    p = site.position.copy()
    ter = getattr(scene, "terrain", None) if scene is not None else None
    if heights == "terrain" and scene is not None:
        p[2] += scene.ground_z if ter is None else float(ter.height(p[0], p[1]))
    return p


def _loss_3gpp(sc, pos, q, z, fc, h_bs, los):
    """``(probability of line of sight, median loss in the state los, loss in the other state)`` of links to ``q``."""
    d = q - pos
    d2 = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1.0)
    d3 = np.maximum(np.linalg.norm(d, axis=1), 1.0)
    h_ut = np.full(len(q), float(z))
    p = np.asarray(sc.los_probability(d2, h_ut, h_bs=h_bs), float)
    pl = [np.asarray(sc.pathloss(d2, d3, h_bs, h_ut, fc / 1e9, v)[0], float) for v in (los, ~los)]
    return p, pl[0], pl[1]


def coverage_map(sites, x, y, z: float = 1.5, fc: float = 3.5e9, scene=None, method: str = "raytrace",
                 tracer=None, scenario="UMa", bandwidth: float = 20e6, noise_figure_db: float = 7.0,
                 tx_pol: str = "V", heights: str = "absolute", seed: int = 0, hybrid=None,
                 **tracer_kw) -> CoverageMap:
    """Coverage maps for ``sites`` (a :class:`Site`, a list of them, or an
    ``(S, 3)`` array of positions with isotropic 46 dBm transmitters).

    ``method``:

    * ``"raytrace"`` - :class:`~propagon.raytrace.RayTracer` on ``scene`` (or
      ``tracer``; extra keywords go to the ray tracer). Sites at the same
      position share one trace; each path is weighted with the sector antenna
      gain towards its departure direction.
    * ``"hybrid"`` - the ray tracer plus the stochastic clusters of TR 38.901
      Clause 8 (:class:`~propagon.hybrid.HybridModel`; pass one as ``hybrid=``
      or a dict of its arguments, default scenario ``scenario``).
    * ``"3gpp"`` - the path-loss formulas of ``scenario`` (TR 38.901 by default,
      UMa) for the median loss. LOS comes from the map (ray cast) when ``scene``
      is given, otherwise from a random draw with the scenario's LOS probability.
      Delay and angular spreads are not computed (NaN).

    ``heights="terrain"`` puts site heights above the terrain of ``scene``;
    the receivers are always ``z`` above the ground or terrain. With
    ``terrain_waves=True`` (8.0) the ray tracer solves the wave equation over that
    terrain: hills, craters and their shadows come out right."""
    if isinstance(sites, Site):
        sites = [sites]
    elif isinstance(sites, np.ndarray) or (len(sites) and not isinstance(sites[0], Site)):
        sites = [Site(p) for p in np.atleast_2d(np.asarray(sites, float))]
    sites = list(sites)
    shp, pts, inside = _grid_points(x, y, z, scene, heights)
    out_idx = np.nonzero(~inside)[0]
    S, N = len(sites), len(pts)
    gain = np.full((S, N), np.nan)
    los = np.zeros((S, N), bool)
    ds = np.full((S, N), np.nan)
    asp = np.full((S, N), np.nan)
    sc = None
    if method in ("raytrace", "hybrid"):
        from .raytrace import RayTracer
        hm = None
        if method == "hybrid":
            from .hybrid import HybridModel
            if isinstance(hybrid, HybridModel):
                hm = hybrid
            else:
                kw_h = dict(hybrid or {})
                kw_h.setdefault("seed", seed)
                hm = HybridModel(kw_h.pop("scenario", scenario), **kw_h)
        if tracer is None:
            if scene is None:
                raise ValueError("method='raytrace' needs a scene or a tracer")
            tracer = RayTracer(scene, **tracer_kw)
        cache = {}
        positions = [_site_position(site, tracer.scene, heights) for site in sites]
        uniq = {}
        for pos in positions:
            uniq.setdefault(tuple(np.round(pos, 6)), pos)
        # all sites in one batch: their ray launches share the backend queries
        with tracer._map(x, y) if hasattr(tracer, "_map") else contextlib.nullcontext():
            traces = tracer.trace_many(np.array(list(uniq.values())), pts[out_idx], fc)
        for key, P in zip(uniq, traces):
            cache[key] = hm.apply(P, scene=tracer.scene) if hm is not None else P
        for s, site in enumerate(sites):
            P = cache[tuple(np.round(positions[s], 6))]
            pg_ = P.path_gain(tx_pol)                                      # (N, P)
            if site.antenna is not None:
                g = site.antenna_gain_db(np.where(P.valid[..., None], P.dod, np.array([1.0, 0, 0])), fc)
                pg_ = pg_ * 10 ** (g / 10)
            tot = pg_.sum(1)
            gain[s, out_idx] = _db(tot)
            los[s, out_idx] = P.los()
            with np.errstate(invalid="ignore", divide="ignore"):
                m1 = (pg_ * P.delay).sum(1) / tot
                m2 = (pg_ * P.delay ** 2).sum(1) / tot
            ds[s, out_idx] = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
            asp[s, out_idx] = _angular_spread_deg(pg_, P.doa)
        info = dict(n_traces=len(cache))
    elif method == "3gpp":
        from .scenarios import get_scenario
        sc = get_scenario(scenario) if isinstance(scenario, str) else scenario
        rng = np.random.default_rng(seed)
        q = pts[out_idx]
        u = rng.random(len(q))
        above = []
        for s, site in enumerate(sites):
            pos = _site_position(site, scene, heights)
            d = q - pos
            d2 = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1.0)
            d3 = np.maximum(np.linalg.norm(d, axis=1), 1.0)
            h_ut = np.full(len(q), float(z))
            h_bs = float(pos[2]) - (scene.floor(pos[0], pos[1]) if scene is not None else 0.0)    # above the ground
            if scene is not None:
                L = np.asarray(scene.is_los(pos, q), bool).reshape(-1) if len(q) else np.zeros(0, bool)
            else:
                L = u < np.asarray(sc.los_probability(d2, h_ut, h_bs=h_bs), float)
            pl, _ = sc.pathloss(d2, d3, h_bs, h_ut, fc / 1e9, L)
            g = -np.asarray(pl, float)
            if site.antenna is not None:
                g = g + site.antenna_gain_db(d / d3[:, None], fc)
            gain[s, out_idx] = g
            los[s, out_idx] = L
            above.append(h_bs)
        info = dict(scenario=getattr(sc, "name", str(scenario)), los_from="random" if scene is None else "map",
                    h_bs=float(np.median(above)) if above else 0.0)
    else:
        raise ValueError("method must be 'raytrace', 'hybrid' or '3gpp'")
    r = lambda a: a.reshape((S,) + shp)                                        # noqa: E731
    return CoverageMap(np.asarray(x, float), np.asarray(y, float), float(z), float(fc), sites, r(gain), r(los),
                       r(ds), r(asp), float(bandwidth), float(noise_figure_db), method, info, sc)


# --------------------------------------------------------------------------- #
# Site planning
# --------------------------------------------------------------------------- #

@dataclass
class SitePlan:
    """Result of :func:`plan_sites`: chosen candidate indices in order, the
    objective after each pick, and the coverage map of the chosen sites."""

    selected: list
    history: list
    objective: str
    coverage: CoverageMap
    candidates: CoverageMap

    @property
    def sites(self):
        return self.coverage.sites


def _objective(cm: CoverageMap, objective, rx_dbm, sinr_db):
    if objective == "coverage":
        return cm.coverage(rx_dbm=rx_dbm)
    if objective == "sinr":
        return cm.coverage(sinr_db=sinr_db)
    if objective == "rate":
        return float(np.nanmean(cm.spectral_efficiency()))
    raise ValueError("objective must be 'coverage', 'sinr' or 'rate'")


def plan_sites(candidates, x, y, n_sites: int = 3, z: float = 1.5, fc: float = 3.5e9, scene=None,
               method: str = "raytrace", objective: str = "coverage", rx_dbm: float = -100.0,
               sinr_db: float = 0.0, existing=(), candidate_map: CoverageMap | None = None,
               **kw) -> SitePlan:
    """Greedy base-station placement.

    ``candidates``: :class:`Site` objects or ``(K, 3)`` positions (isotropic,
    46 dBm). At each step the candidate that raises ``objective`` most is added:
    ``"coverage"`` (share of points with best-server power >= ``rx_dbm``),
    ``"sinr"`` (share with SINR >= ``sinr_db``, interference from every chosen
    site) or ``"rate"`` (mean spectral efficiency). ``existing`` sites are
    always on. For coverage the greedy choice is within ``1 - 1/e`` of the
    best set (the objective is submodular). The candidate maps are computed once
    (or pass ``candidate_map``); other keywords go to :func:`coverage_map`."""
    if not isinstance(candidates, (list, tuple)) or (len(candidates) and not isinstance(candidates[0], Site)):
        candidates = [Site(p, name=f"cand-{i}") for i, p in enumerate(np.atleast_2d(np.asarray(candidates, float)))]
    existing = list(existing)
    allsites = existing + list(candidates)
    cm = candidate_map or coverage_map(allsites, x, y, z=z, fc=fc, scene=scene, method=method, **kw)
    base = list(range(len(existing)))
    chosen, hist = [], []
    pool = list(range(len(existing), len(allsites)))
    for _ in range(min(n_sites, len(pool))):
        best, bv = None, -np.inf
        for c in pool:
            v = _objective(cm.subset(base + chosen + [c]), objective, rx_dbm, sinr_db)
            if v > bv + 1e-12:
                best, bv = c, v
        if best is None:
            break
        chosen.append(best)
        pool.remove(best)
        hist.append(bv)
    sel = [c - len(existing) for c in chosen]
    return SitePlan(sel, hist, objective, cm.subset(base + chosen), cm)
