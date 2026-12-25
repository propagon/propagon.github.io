"""Propagon System digital twin: a radio twin of a real network, calibrated
against measurements and updated as new measurements arrive.

System 3.0, module 3 (System 2.3).

A :class:`RadioTwin` combines

* the real map: a LiDAR digital surface model (:class:`SurfaceModel`, any
  projected GeoTIFF such as the State of Utah DSM; buildings and trees
  included), with the bare ground estimated by a morphological opening;
* real sites: every receiver or base station of the network by name, with
  its position (fixed or, for mobile receivers, per measurement), its
  antenna height from the map and its noise floor measured with no
  transmitter on;
* a site-specific propagation model: distance spreading with a fitted
  slope per site, the ITU-R P.526 Bullington diffraction loss over the surface
  profile between the two antennas (vectorized :func:`bullington_batch`,
  the method of :func:`propagon.terrain.bullington_loss_db`), and the length
  of the direct path that runs inside buildings or trees (clutter); a
  calibration offset per site absorbs the uncalibrated receiver gain;
* the measurements themselves: :meth:`RadioTwin.fit` calibrates the model
  by least squares on the links that are above the noise floor (links at
  the floor are censored), and :meth:`RadioTwin.update` adds new
  measurements as they come in. Their residuals feed a per-site Gaussian
  process (kriging, exponential covariance fitted to the residuals), so
  the twin's prediction near a new measurement follows it: the "live"
  part of the twin.

Predictions are RSS in dBm including the site's noise floor (power sum).
:meth:`RadioTwin.radio_map` gives a site's map on a grid and
:meth:`RadioTwin.localize` a maximum-likelihood transmitter position from
the RSS of many sites. :func:`load_powder` reads the POWDER outdoor RSS
dataset of the University of Utah (Mitchell, Baset, Kasera, Bhaskara,
Zenodo 10.5281/zenodo.10962857, CC BY 4.0) into :class:`RSSData`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["latlon_to_utm", "SurfaceModel", "RSSData", "load_powder", "powder_noise_floors", "RadioTwin",
           "bullington_batch", "TwinFit", "fetch_powder", "POWDER_FILES"]

C0 = 299792458.0


# --------------------------------------------------------------------------- #
# coordinates
# --------------------------------------------------------------------------- #

def latlon_to_utm(lat, lon, zone: int | None = None):
    """WGS84 / NAD83 latitude and longitude (degrees) to UTM easting and
    northing (m) in ``zone`` (default: the zone of the first point), by the
    Krueger series of the transverse Mercator projection (scale 0.9996,
    false easting 500 km; northern hemisphere). Returns (E, N, zone)."""
    lat = np.radians(np.asarray(lat, float))
    lon = np.asarray(lon, float)
    if zone is None:
        zone = int((float(np.ravel(lon)[0]) + 180) // 6) + 1
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    a, f = 6378137.0, 1 / 298.257222101                                 # GRS80 (NAD83; WGS84 within 0.1 mm)
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    al = (n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16, 13 * n ** 2 / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240)
    t = np.sinh(np.arctanh(np.sin(lat)) - 2 * math.sqrt(n) / (1 + n) * np.arctanh(2 * math.sqrt(n) / (1 + n) * np.sin(lat)))
    dl = np.radians(lon) - lon0
    xi = np.arctan2(t, np.cos(dl))
    eta = np.arctanh(np.sin(dl) / np.sqrt(1 + t ** 2))
    E = eta + sum(al[j] * np.cos(2 * (j + 1) * xi) * np.sinh(2 * (j + 1) * eta) for j in range(3))
    N = xi + sum(al[j] * np.sin(2 * (j + 1) * xi) * np.cosh(2 * (j + 1) * eta) for j in range(3))
    return 500000.0 + 0.9996 * A * E, 0.9996 * A * N, zone


# --------------------------------------------------------------------------- #
# the map
# --------------------------------------------------------------------------- #

@dataclass
class SurfaceModel:
    """A surface model on a regular grid in projected metres: ``z (ny, nx)``
    heights (buildings and trees included) at cell centres ``x (nx,)``
    (east) and ``y (ny,)`` (north, increasing); ``ground`` the bare earth
    estimate (morphological opening of ``z`` with a window of
    ``ground_window_m``)."""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    ground_window_m: float = 60.0
    ground: np.ndarray | None = None

    def __post_init__(self):
        self.x = np.asarray(self.x, float)
        self.y = np.asarray(self.y, float)
        self.z = np.asarray(self.z, float)
        if self.ground is None:
            from ..terrain import morphological_opening
            k = max(3, int(round(self.ground_window_m / self.cell)) | 1)
            self.ground = morphological_opening(self.z, k)

    @property
    def cell(self) -> float:
        return float(self.x[1] - self.x[0])

    @classmethod
    def from_geotiff(cls, path, west=None, south=None, east=None, north=None, step: int = 4,
                     ground_window_m: float = 60.0) -> "SurfaceModel":
        """Read a projected GeoTIFF (``west`` .. ``north`` in its own
        coordinates, metres) and keep the highest value of every ``step`` x
        ``step`` block (so thin buildings survive); no-data cells become the
        lowest valid height."""
        from ..terrain import read_geotiff
        if west is None:
            yy, xx, z = read_geotiff(path)
        else:
            yy, xx, z = read_geotiff(path, south=south, west=west, north=north, east=east)
        z = np.where(np.isfinite(z) & (z > -1e4), z, np.nan)
        z = np.where(np.isnan(z), np.nanmin(z), z)
        s = int(step)
        ny, nx = (z.shape[0] // s) * s, (z.shape[1] // s) * s
        zb = z[:ny, :nx].reshape(ny // s, s, nx // s, s).max((1, 3))
        xb = xx[:nx].reshape(-1, s).mean(1)
        yb = yy[:ny].reshape(-1, s).mean(1)
        return cls(xb, yb, zb, ground_window_m)

    def _bilinear(self, grid, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        fx = np.clip((x - self.x[0]) / self.cell, 0, len(self.x) - 1.000001)
        fy = np.clip((y - self.y[0]) / (self.y[1] - self.y[0]), 0, len(self.y) - 1.000001)
        i, j = np.floor(fy).astype(int), np.floor(fx).astype(int)
        a, b = fy - i, fx - j
        g = grid
        return (g[i, j] * (1 - a) * (1 - b) + g[i + 1, j] * a * (1 - b) + g[i, j + 1] * (1 - a) * b
                + g[i + 1, j + 1] * a * b)

    def height(self, x, y):
        """Surface height (m) at ``x``, ``y``."""
        return self._bilinear(self.z, x, y)

    def ground_height(self, x, y):
        """Bare-earth height (m)."""
        return self._bilinear(self.ground, x, y)

    def contains(self, x, y, margin: float = 0.0):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return ((x >= self.x[0] + margin) & (x <= self.x[-1] - margin) & (y >= self.y[0] + margin)
                & (y <= self.y[-1] - margin))


def bullington_batch(d_km, h_m, hts, hrs, fc: float, k_factor: float = 4.0 / 3.0):
    """ITU-R P.526-16 Bullington diffraction loss (dB), eqs. (49)-(57), for
    many profiles at once: ``d_km`` (L, n) distances from the transmitter
    (first column 0, last the receiver), ``h_m`` (L, n) surface heights,
    ``hts`` / ``hrs`` (L,) antenna heights above the same datum. The same
    method as :func:`propagon.terrain.bullington_loss_db`, vectorized."""
    from ..mesh import knife_edge_loss_db
    d_km = np.asarray(d_km, float)
    h = np.asarray(h_m, float)
    hts = np.asarray(hts, float)[:, None]
    hrs = np.asarray(hrs, float)[:, None]
    lam = C0 / fc
    d = d_km[:, -1:]
    di, hi = d_km[:, 1:-1], h[:, 1:-1]
    Ce = 1.0 / (k_factor * 6371.0)
    hc = hi + 500 * Ce * di * (d - di)
    stim = np.max((hc - hts) / di, 1)
    str_ = ((hrs - hts) / d)[:, 0]
    los = stim < str_
    nu_los = np.max((hc - (hts * (d - di) + hrs * di) / d) * np.sqrt(0.002 * d / (lam * di * (d - di))), 1)
    srim = np.max((hc - hrs) / (d - di), 1)
    db = (hrs[:, 0] - hts[:, 0] + srim * d[:, 0]) / (stim + srim)
    D = d[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        nu_th = (hts[:, 0] + stim * db - (hts[:, 0] * (D - db) + hrs[:, 0] * db) / D) * np.sqrt(
            0.002 * D / (lam * db * (D - db)))
    nu = np.where(los, nu_los, np.nan_to_num(nu_th, nan=-1.0))
    luc = knife_edge_loss_db(nu)
    return luc + (1 - np.exp(-luc / 6)) * (10 + 0.02 * D)


# --------------------------------------------------------------------------- #
# measurements
# --------------------------------------------------------------------------- #

@dataclass
class RSSData:
    """Single-transmitter RSS measurements, one row per (sample, receiver)
    link: ``sample`` (L,) sample index, ``key`` (S,) sample ids (time
    stamps), ``tx`` (S, 2) transmitter UTM E / N, ``site`` (L,) receiver
    names, ``rx`` (L, 2) receiver UTM E / N, ``rss`` (L,) dBm, ``month``
    (S,), ``transport`` (S,)."""
    key: np.ndarray
    tx: np.ndarray
    sample: np.ndarray
    site: np.ndarray
    rx: np.ndarray
    rss: np.ndarray
    month: np.ndarray
    transport: np.ndarray
    zone: int = 12

    @property
    def n_samples(self) -> int:
        return len(self.key)

    def subset(self, keys) -> "RSSData":
        """The samples with ids in ``keys`` (order of ``keys`` kept)."""
        pos = {k: i for i, k in enumerate(self.key)}
        idx = np.array([pos[k] for k in keys if k in pos], int)
        remap = -np.ones(self.n_samples, int)
        remap[idx] = np.arange(len(idx))
        keep = remap[self.sample] >= 0
        order = np.argsort(remap[self.sample][keep], kind="stable")
        sel = np.flatnonzero(keep)[order]
        return RSSData(self.key[idx], self.tx[idx], remap[self.sample[sel]], self.site[sel], self.rx[sel],
                       self.rss[sel], self.month[idx], self.transport[idx], self.zone)


POWDER_RECORD = "https://zenodo.org/records/10962857/files/"
POWDER_FILES = {"separated_data.zip": "c99cf6226930d4b22e8827807ed01a0d",
                "corrected_dsm.tif": "4b3cb7722eccd5859c135fa0d0984fe0"}


def fetch_powder(dest, files=tuple(POWDER_FILES)) -> Path:
    """Download the POWDER outdoor RSS dataset (Zenodo record 10962857,
    CC BY 4.0; the surface model is State of Utah LiDAR) into ``dest``:
    ``separated_data.zip`` (9 MB, unpacked to ``separated_data/``) and
    ``corrected_dsm.tif`` (283 MB). Files already there with the right MD5
    are kept. Returns ``dest``."""
    import hashlib
    import urllib.request
    import zipfile
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in files:
        f = dest / name
        md5 = POWDER_FILES[name]

        def ok():
            if not f.exists():
                return False
            h = hashlib.md5()
            with open(f, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 22), b""):
                    h.update(b)
            return h.hexdigest() == md5
        if not ok():
            tmp = f.with_suffix(f.suffix + ".part")
            with urllib.request.urlopen(POWDER_RECORD + name + "?download=1") as r, open(tmp, "wb") as fh:
                for b in iter(lambda: r.read(1 << 22), b""):
                    fh.write(b)
            tmp.replace(f)
            if not ok():
                raise IOError(f"{name}: MD5 mismatch after download")
        if name.endswith(".zip") and not (dest / "separated_data").exists():
            with zipfile.ZipFile(f) as z:
                z.extractall(dest)
    return dest


def _read_json(src):
    if isinstance(src, dict):
        return src
    return json.loads(Path(src).read_text(encoding="utf-8"))


def load_powder(src, zone: int = 12) -> RSSData:
    """The single-transmitter samples of the POWDER RSS dataset (a JSON file
    of the dataset, or its dict) as :class:`RSSData`; receivers without a
    position (0, 0) and RSS of -inf are dropped."""
    d = _read_json(src)
    keys, tx, month, tr = [], [], [], []
    samp, site, rlat, rlon, rss = [], [], [], [], []
    for k in sorted(d):
        s = d[k]
        if len(s.get("tx_coords", [])) != 1:
            continue
        i = len(keys)
        keys.append(k)
        tx.append(s["tx_coords"][0])
        month.append(int(k[5:7]))
        tr.append((s.get("metadata") or [{}])[0].get("transport", ""))
        for r in s["rx_data"]:
            if not (np.isfinite(r[0]) and r[1] and r[2]):
                continue
            samp.append(i)
            rss.append(r[0])
            rlat.append(r[1])
            rlon.append(r[2])
            site.append(r[3])
    tx = np.array(tx, float)
    te, tn, _ = latlon_to_utm(tx[:, 0], tx[:, 1], zone)
    re, rn, _ = latlon_to_utm(np.array(rlat), np.array(rlon), zone)
    return RSSData(np.array(keys), np.stack([te, tn], 1), np.array(samp, int), np.array(site), np.stack([re, rn], 1),
                   np.array(rss, float), np.array(month, int), np.array(tr), zone)


def powder_noise_floors(src) -> dict:
    """Median RSS (dBm) of every receiver over the no-transmitter samples of
    the POWDER dataset (``all_data/no_tx.json``): its noise floor."""
    d = _read_json(src)
    acc = {}
    for s in d.values():
        for r in s["rx_data"]:
            if np.isfinite(r[0]):
                acc.setdefault(r[3], []).append(r[0])
    return {k: float(np.median(v)) for k, v in acc.items()}


# --------------------------------------------------------------------------- #
# the twin
# --------------------------------------------------------------------------- #

@dataclass
class TwinFit:
    """Calibrated parameters: ``offset`` per site (dBm at 1 m), ``slope``
    (dB per decade of distance; the median over sites when each site has
    its own), ``w_diff`` (weight of the Bullington
    loss), ``w_clutter`` (dB per metre of direct path inside buildings /
    trees, up to ``clutter_cap_m``), training RMSE and link counts."""
    offset: dict
    slope: float
    w_diff: float
    w_clutter: float
    clutter_cap_m: float
    rmse_db: float
    n_links: int
    n_censored: int


class RadioTwin:
    """A radio digital twin of one network on a :class:`SurfaceModel`.

    ``fc`` carrier (Hz); ``tx_height`` the transmitter above the bare
    ground (m); ``rx_height`` fixed receivers' antennas above the surface
    model at their position (m; rooftop and wall-mounted receivers sit on
    or at the building the map shows); ``mobile_height`` mobile receivers
    above the ground; ``mobile``: a predicate on site names (default: names
    starting with ``bus-``); ``noise`` noise floor (dBm) per site;
    ``n_profile`` points per terrain profile; ``model``: ``"twin"``
    (distance, diffraction and clutter) or ``"log-distance"`` (per-site
    offset and slope only, the baseline); ``site_slope``: the twin fits a
    distance slope per site (default) or one for all sites."""

    def __init__(self, surface: SurfaceModel, fc: float, noise: dict | None = None, tx_height: float = 1.5,
                 rx_height: float = 2.0, mobile_height: float = 3.0, mobile=None, n_profile: int = 96,
                 model: str = "twin", clutter_cap_m: float = 200.0, site_slope: bool = True):
        self.s = surface
        self.fc = float(fc)
        self.noise = dict(noise or {})
        self.tx_height = float(tx_height)
        self.rx_height = float(rx_height)
        self.mobile_height = float(mobile_height)
        self.mobile = mobile or (lambda name: str(name).startswith("bus-"))
        self.n_profile = int(n_profile)
        if model not in ("twin", "log-distance"):
            raise ValueError("model: 'twin' or 'log-distance'")
        self.model = model
        self.clutter_cap_m = float(clutter_cap_m)
        self.site_slope = bool(site_slope)
        self._site_slope = None
        self.fit_ = None
        self.gp = {}                                         # site -> dict(x (n,2), r (n,), sill, range, nugget)

    # -- geometry --------------------------------------------------------------
    def _heights(self, tx, rx, sites):
        s = self.s
        h_tx = s.ground_height(tx[:, 0], tx[:, 1]) + self.tx_height
        mob = np.array([self.mobile(n) for n in sites], bool)
        h_rx = np.where(mob, s.ground_height(rx[:, 0], rx[:, 1]) + self.mobile_height,
                        s.height(rx[:, 0], rx[:, 1]) + self.rx_height)
        return h_tx, h_rx

    def features(self, tx, rx, sites, chunk: int = 20000) -> dict:
        """Per-link geometry: ``logd`` (log10 of the 3D distance in m),
        ``diff_db`` (Bullington loss over the surface), ``clutter_m``
        (length of the direct ray below the surface)."""
        tx = np.atleast_2d(np.asarray(tx, float))
        rx = np.atleast_2d(np.asarray(rx, float))
        sites = np.asarray(sites)
        L = len(rx)
        tx = np.broadcast_to(tx, (L, 2))
        h_tx, h_rx = self._heights(tx, rx, sites)
        dh = np.hypot(rx[:, 0] - tx[:, 0], rx[:, 1] - tx[:, 1])
        d3 = np.sqrt(dh ** 2 + (h_rx - h_tx) ** 2)
        out = dict(logd=np.log10(np.maximum(d3, 1.0)), diff_db=np.zeros(L), clutter_m=np.zeros(L))
        if self.model == "log-distance":
            return out
        t = np.linspace(0.0, 1.0, self.n_profile)
        for a in range(0, L, chunk):
            b = min(L, a + chunk)
            px = tx[a:b, 0, None] + t[None] * (rx[a:b, 0] - tx[a:b, 0])[:, None]
            py = tx[a:b, 1, None] + t[None] * (rx[a:b, 1] - tx[a:b, 1])[:, None]
            prof = self.s.height(px, py)
            prof[:, 0] = np.minimum(prof[:, 0], h_tx[a:b])
            prof[:, -1] = np.minimum(prof[:, -1], h_rx[a:b])
            dk = t[None] * np.maximum(dh[a:b], 1.0)[:, None] / 1000.0
            out["diff_db"][a:b] = bullington_batch(dk, prof, h_tx[a:b], h_rx[a:b], self.fc)
            ray = h_tx[a:b, None] + t[None] * (h_rx[a:b] - h_tx[a:b])[:, None]
            inside = (prof[:, 1:-1] > ray[:, 1:-1]).mean(1)
            out["clutter_m"][a:b] = np.minimum(inside * dh[a:b], self.clutter_cap_m)
        return out

    # -- model -----------------------------------------------------------------
    def _floor(self, sites):
        return np.array([self.noise.get(n, -np.inf) for n in sites], float)

    def _signal(self, f, sites):
        fit = self.fit_
        if fit is None:
            raise RuntimeError("fit the twin first")
        off = np.array([fit.offset.get(n, np.nan) for n in sites], float)
        return off - fit.slope * f["logd"] - fit.w_diff * f["diff_db"] - fit.w_clutter * f["clutter_m"]

    @staticmethod
    def _psum(a, b):
        return 10 * np.log10(10 ** (a / 10) + 10 ** (b / 10))

    def fit(self, data: RSSData, margin_db: float = 3.0, ridge: float = 1e-6, iters: int = 3,
            features: dict | None = None) -> TwinFit:
        """Calibrate on ``data``: links at least ``margin_db`` above their
        site's noise floor are fitted by least squares (one offset per site,
        and the slope; with ``model="twin"`` also the weights of
        diffraction and clutter; ``"log-distance"`` fits a slope per site);
        links at the floor are censored (they only must not be predicted
        above it, enforced by a few reweighting iterations). Replaces any
        live-update residuals."""
        f = features or self.features(data.tx[data.sample], data.rx, data.site)
        for n in np.unique(data.site):                      # sites without a measured floor: their weakest 1 %
            if str(n) not in self.noise:
                self.noise[str(n)] = float(np.percentile(data.rss[data.site == n], 1))
        floor = self._floor(data.site)
        ok = data.rss >= floor + margin_db
        names = sorted(set(data.site.tolist()))
        ix = {n: i for i, n in enumerate(names)}
        si = np.array([ix[n] for n in data.site])
        S = len(names)
        use = ok.copy()
        y = data.rss.copy()
        for _ in range(int(iters)):
            rows = np.flatnonzero(use)
            if self.model == "twin" and self.site_slope:
                X = np.zeros((len(rows), 2 * S + 2))
                X[np.arange(len(rows)), si[rows]] = 1.0
                X[np.arange(len(rows)), S + si[rows]] = -f["logd"][rows]
                X[:, 2 * S] = -f["diff_db"][rows]
                X[:, 2 * S + 1] = -f["clutter_m"][rows]
            elif self.model == "twin":
                X = np.zeros((len(rows), S + 3))
                X[np.arange(len(rows)), si[rows]] = 1.0
                X[:, S] = -f["logd"][rows]
                X[:, S + 1] = -f["diff_db"][rows]
                X[:, S + 2] = -f["clutter_m"][rows]
            else:                                            # per-site offset and slope
                X = np.zeros((len(rows), 2 * S))
                X[np.arange(len(rows)), si[rows]] = 1.0
                X[np.arange(len(rows)), S + si[rows]] = -f["logd"][rows]
            A = X.T @ X + ridge * np.eye(X.shape[1])
            beta = np.linalg.solve(A, X.T @ y[rows])
            if self.model == "twin" and self.site_slope:
                off = {n: float(beta[i]) for n, i in ix.items()}
                self._site_slope = {n: float(beta[S + i]) for n, i in ix.items()}
                self.fit_ = TwinFit(off, float(np.median(beta[S:2 * S])), float(beta[2 * S]), float(beta[2 * S + 1]),
                                    self.clutter_cap_m, 0.0, int(ok.sum()), int((~ok).sum()))
            elif self.model == "twin":
                off = {n: float(beta[i]) for n, i in ix.items()}
                self.fit_ = TwinFit(off, float(beta[S]), float(beta[S + 1]), float(beta[S + 2]), self.clutter_cap_m,
                                    0.0, int(ok.sum()), int((~ok).sum()))
            else:
                off = {n: float(beta[i]) for n, i in ix.items()}
                self._site_slope = {n: float(beta[S + i]) for n, i in ix.items()}
                self.fit_ = TwinFit(off, float(np.median(beta[S:])), 0.0, 0.0, self.clutter_cap_m, 0.0, int(ok.sum()),
                                    int((~ok).sum()))
            # censored links predicted clearly above the floor join the fit at the floor value
            pred = self._signal_any(f, data.site)
            bad = (~ok) & (pred > floor + margin_db)
            y = np.where(bad, floor, data.rss)
            use = ok | bad
        pred = self._psum(self._signal_any(f, data.site), floor)
        self.fit_.rmse_db = float(np.sqrt(np.mean((pred - data.rss) ** 2)))
        self.gp = {}
        return self.fit_

    def _signal_any(self, f, sites):
        if getattr(self, "_site_slope", None):
            fit = self.fit_
            off = np.array([fit.offset.get(n, np.nan) for n in sites], float)
            sl = np.array([self._site_slope.get(n, fit.slope) for n in sites], float)
            return off - sl * f["logd"] - fit.w_diff * f["diff_db"] - fit.w_clutter * f["clutter_m"]
        return self._signal(f, sites)

    # -- live update: per-site kriging of the residuals --------------------------
    def update(self, data: RSSData, margin_db: float = 3.0, max_points: int = 4000, features: dict | None = None):
        """Add measurements: their residuals (links above the floor) join
        each site's Gaussian process (the newest ``max_points`` kept); the
        covariance (sill, range, nugget) is fitted to each site's residual
        variogram. Returns the number of residuals stored per site."""
        f = features or self.features(data.tx[data.sample], data.rx, data.site)
        fit = self.fit_
        for n in np.unique(data.site):                      # a receiver new to the network joins it
            n = str(n)
            if n in fit.offset:
                continue
            m = data.site == n
            if n not in self.noise:
                self.noise[n] = float(np.percentile(data.rss[m], 1))
            m &= data.rss >= self.noise[n] + margin_db
            if m.sum() >= 20:
                fit.offset[n] = 0.0
                fit.offset[n] = float(np.median(data.rss[m] - self._signal_any({k: v[m] for k, v in f.items()},
                                                                               data.site[m])))
        floor = self._floor(data.site)
        ok = (data.rss >= floor + margin_db) & np.array([str(n) in fit.offset for n in data.site], bool)
        res = data.rss - self._signal_any(f, data.site)
        txy = data.tx[data.sample]
        out = {}
        for n in np.unique(data.site[ok]):
            if self.mobile(n):                               # a moving receiver: no fixed residual field
                continue
            m = ok & (data.site == n)
            g = self.gp.get(n)
            x = txy[m] if g is None else np.concatenate([g["x"], txy[m]])
            r = res[m] if g is None else np.concatenate([g["r"], res[m]])
            x, r = x[-max_points:], r[-max_points:]
            self.gp[n] = dict(x=x, r=r, **_variogram_fit(x, r))
            out[str(n)] = int(len(r))
        return out

    def _krige(self, site, xy, k: int = 32):
        g = self.gp.get(site)
        if g is None or len(g["r"]) < 3:
            return np.zeros(len(xy))
        X, r = g["x"], g["r"]
        mu = float(np.mean(r))
        sill, rng, nug = g["sill"], g["range"], g["nugget"]
        out = np.empty(len(xy))
        kk = min(k, len(r))
        I = np.eye(kk)
        for i0 in range(0, len(xy), 1024):
            q = xy[i0:i0 + 1024]
            d = np.hypot(q[:, None, 0] - X[None, :, 0], q[:, None, 1] - X[None, :, 1])
            nb = np.argpartition(d, kk - 1, 1)[:, :kk]                       # (q, k) nearest residuals
            P = X[nb]
            D = np.hypot(P[:, :, None, 0] - P[:, None, :, 0], P[:, :, None, 1] - P[:, None, :, 1])
            C = sill * np.exp(-D / rng) + nug * I
            c = sill * np.exp(-np.take_along_axis(d, nb, 1) / rng)
            w = np.linalg.solve(C, c[..., None])[..., 0]
            out[i0:i0 + len(q)] = mu + np.sum(w * (r[nb] - mu), 1)
        return out

    # -- prediction --------------------------------------------------------------
    def predict(self, tx, rx, sites, live: bool = True, features: dict | None = None) -> np.ndarray:
        """RSS (dBm) of links from ``tx`` (L, 2) or (2,) to receivers ``rx``
        (L, 2) named ``sites``, including each site's noise floor; with
        ``live`` the kriged residuals of :meth:`update` are added."""
        tx = np.broadcast_to(np.atleast_2d(np.asarray(tx, float)), (len(rx), 2))
        sites = np.asarray(sites)
        f = features or self.features(tx, rx, sites)
        sig = self._signal_any(f, sites)
        if live and self.gp:
            for n in np.unique(sites):
                m = sites == n
                sig[m] += self._krige(n, tx[m])
        return self._psum(sig, self._floor(sites))

    def radio_map(self, site: str, rx_xy, x, y, live: bool = True) -> np.ndarray:
        """Predicted RSS (dBm) at the site ``site`` (position ``rx_xy``) of a
        transmitter at every point of the grid ``x`` by ``y``: (ny, nx)."""
        X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
        tx = np.stack([X.ravel(), Y.ravel()], 1)
        rx = np.broadcast_to(np.asarray(rx_xy, float), tx.shape)
        return self.predict(tx, rx, np.full(len(tx), site), live=live).reshape(X.shape)

    def localize(self, rss: dict, maps: dict, x, y, sigma_db: float = 6.0, top: int | None = None,
                 unknown_power: bool = True) -> tuple:
        """Maximum-likelihood transmitter position from measured RSS
        ``rss`` {site: dBm} and the twin's radio maps {site: (ny, nx)} on
        the grid ``x`` by ``y`` (Gaussian errors of ``sigma_db``; with
        ``top`` only the strongest sites relative to their floor are used).
        With ``unknown_power`` a common offset of all sites (the
        transmitter's power and antenna, unknown) is estimated at every grid
        point. Returns ((E, N), cost map)."""
        names = [n for n in rss if n in maps and np.all(np.isfinite(maps[n]))]
        if top:
            names = sorted(names, key=lambda n: rss[n] - self.noise.get(n, -120.0), reverse=True)[:int(top)]
        if not names:
            raise ValueError("no measured site has a radio map")
        E = np.stack([maps[n] - rss[n] for n in names])
        if unknown_power and len(names) > 1:
            E = E - E.mean(0)
        J = np.sum(E ** 2, 0)
        J /= 2 * sigma_db ** 2
        i, j = np.unravel_index(np.argmin(J), J.shape)
        return (float(np.asarray(x)[j]), float(np.asarray(y)[i])), J


def _variogram_fit(x, r, n_pairs: int = 20000, seed: int = 0):
    """Exponential covariance sill * exp(-d / range) + nugget fitted to the
    empirical semivariogram of residuals ``r`` at points ``x``."""
    n = len(r)
    v = float(np.var(r)) if n > 1 else 1.0
    if n < 20:
        return dict(sill=0.5 * v, range=100.0, nugget=0.5 * v + 1e-6)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    d = np.hypot(*(x[i] - x[j]).T)
    g = 0.5 * (r[i] - r[j]) ** 2
    edges = np.array([0, 5, 10, 20, 40, 80, 160, 320, 640, 1280.0])
    k = np.digitize(d, edges) - 1
    dm, gm, w = [], [], []
    for b in range(len(edges) - 1):
        m = (k == b) & (d > 0)
        if m.sum() >= 20:
            dm.append(d[m].mean())
            gm.append(g[m].mean())
            w.append(m.sum())
    if len(dm) < 3:
        return dict(sill=0.5 * v, range=100.0, nugget=0.5 * v + 1e-6)
    dm, gm, w = map(np.asarray, (dm, gm, w))
    best = None
    for R in np.geomspace(5, 2000, 40):
        basis = np.stack([np.ones_like(dm), 1 - np.exp(-dm / R)], 1)       # gamma = nugget + sill (1 - e^-d/R)
        sol, *_ = np.linalg.lstsq(basis * np.sqrt(w)[:, None], gm * np.sqrt(w), rcond=None)
        nug, sill = max(sol[0], 1e-3), max(sol[1], 1e-3)
        err = float(np.sum(w * (nug + sill * (1 - np.exp(-dm / R)) - gm) ** 2))
        if best is None or err < best[0]:
            best = (err, sill, R, nug)
    return dict(sill=float(best[1]), range=float(best[2]), nugget=float(best[3]))
