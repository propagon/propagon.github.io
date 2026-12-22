"""TR 38.821 Sec. 6.1.1 NTN system-level calibration (single satellite, DL).

A satellite with a 19-beam layout on the UV plane (hexagonal beam grid with
the adjacent beam spacing of Table 6.1.1.1-6, central beam at nadir for LEO
or at 45 deg elevation for GEO), wrapped by two (frequency reuse 1) or four
(reuse > 1) extra tiers of interfering beams. Every beam uses the circular
aperture pattern of TR 38.811 Sec. 6.4.1 with the aperture and maximum gain
of satellite parameter set 1 or 2 (Tables 6.1.1.1-1/-2) and the same EIRP
density. Users are dropped uniformly in the hexagonal (Voronoi) cells of the
inner 19 beams, attach to the strongest beam, and see interference from all
other beams that share their frequency band (and polarization for reuse
option 3). Path loss is free space plus TR 38.811 gaseous absorption at the
user's elevation (clear sky, LOS, no scintillation, as Table 6.1.1.1-5).

Metrics (DL): coupling loss (antenna port to antenna port, positive dB),
geometry SIR and geometry SINR. :func:`reference` returns the company
averages of Table 6.1.1.2-1 at 5/50/95 %.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .absorption import slant_path_loss_db
from .ntn import bessel_j1
from .scenarios.tr38811 import EARTH_RADIUS

DATA = Path(__file__).parent / "data" / "calibration_38821.json"
BOLTZMANN_DBW = -228.6  # 10 log10(k), dBW/K/Hz


def tables() -> dict:
    """The TR 38.811 calibration results bundled with Propagon (a dictionary read from JSON)."""
    return json.loads(DATA.read_text(encoding="utf-8"))


def reference(case: int, metric: str = "coupling_loss", link: str = "dl"):
    """Company-average 5/50/95 % values of Table 6.1.1.2-1 (``link="dl"``) or
    6.1.1.2-2 (``"ul"``) for calibration case ``case`` (1-30); metrics
    ``coupling_loss``, ``sir``, ``sinr``."""
    return np.asarray(tables()[link][str(int(case))][metric])


def hex_grid(n_tiers: int) -> np.ndarray:
    """Integer axial coordinates (i, j) of a hexagonal grid with ``n_tiers``
    rings around the centre (1 + 3 n (n + 1) points), centre first."""
    pts = [(i, j) for i in range(-n_tiers, n_tiers + 1) for j in range(-n_tiers, n_tiers + 1)
           if abs(i + j) <= n_tiers]
    pts.sort(key=lambda p: (max(abs(p[0]), abs(p[1]), abs(p[0] + p[1])), p))
    return np.array(pts)


def beam_colors(ij: np.ndarray, reuse: int) -> np.ndarray:
    """Frequency/polarization colour of each beam: 1 (all equal), 3 (the
    three-colour hexagonal pattern) or 4 (two frequencies x two
    polarizations, reuse option 3)."""
    i, j = ij[:, 0], ij[:, 1]
    if reuse == 1:
        return np.zeros(len(ij), int)
    if reuse == 3:
        return (i - j) % 3
    if reuse == 4:
        return (i % 2) + 2 * (j % 2)
    raise ValueError("reuse must be 1, 3 or 4")


def aperture_gain(cos_offset, aperture_m, fc_hz, max_gain_dbi):
    """TR 38.811 eq. 6.4.1: Gmax * 4 |J1(ka sin t) / (ka sin t)|^2 in dBi."""
    s = np.sqrt(np.clip(1 - cos_offset ** 2, 0, None))
    x = np.pi * aperture_m * fc_hz / 299792458.0 * s
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(x < 1e-9, 1.0, (2 * bessel_j1(x) / np.where(x < 1e-9, 1, x)) ** 2)
    return max_gain_dbi + 10 * np.log10(np.maximum(g, 1e-30))


@dataclass
class NTNCalibrationResult:
    case: int
    coupling_loss: np.ndarray
    sir: np.ndarray
    sinr: np.ndarray
    elevation: np.ndarray
    beam: np.ndarray

    def percentiles(self, metric, q=(5, 50, 95)):
        return np.percentile(getattr(self, metric), q)


def _uv_to_ground(u, v, altitude_m):
    """Slant range and elevation of the Earth point hit by direction (u, v)
    from a satellite at ``altitude_m`` (w axis to the Earth centre)."""
    w = np.sqrt(np.clip(1 - u ** 2 - v ** 2, 0, None))
    rs, r = EARTH_RADIUS + altitude_m, EARTH_RADIUS
    disc = rs ** 2 * w ** 2 - rs ** 2 + r ** 2
    if np.any(disc < 0):
        raise ValueError("a beam direction misses the Earth")
    d = rs * w - np.sqrt(disc)
    # point on the Earth relative to the Earth centre (satellite at (0, 0, -rs))
    p = np.stack([d * u, d * v, d * w - rs], -1)
    up = p / r
    el = np.rad2deg(np.arcsin(np.clip(-np.sum(up * np.stack([u, v, w], -1), -1), -1, 1)))
    return d, el


def run_ntn_calibration(case: int = 6, ue_per_beam: int = 200, seed: int = 0,
                        gaseous: bool = True) -> NTNCalibrationResult:
    """Run TR 38.821 DL calibration case ``case`` (Table 6.1.1.1-9)."""
    tb = tables()
    cs = tb["cases"][str(int(case))]
    orbit, band = cs["orbit"], cs["band"]
    sat = tb["satellite"][cs["set"]][orbit]
    dl = sat["DL"][band]
    term = tb["terminal"][cs["terminal"]]
    scen = "A" if orbit == "GEO" else "C2/D2"
    abs_uv = tb["beams"][scen][band][cs["set"]]
    centre = np.asarray(tb["beams"]["center_uv"][scen], dtype=float)
    fc = 2e9 if band == "S" else 20e9
    alt = sat["altitude_km"] * 1e3
    reuse = {1: 1, 2: 3, 3: 4}[cs["reuse_option"]]
    rng = np.random.default_rng(seed)

    ij = hex_grid(2 + (2 if reuse == 1 else 4))
    e1, e2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])
    bc = centre + abs_uv * (ij[:, :1] * e1 + ij[:, 1:] * e2)              # beam centres (B, 2)
    bw = np.sqrt(np.clip(1 - np.sum(bc ** 2, 1), 0, None))
    bdir = np.column_stack([bc, bw])
    color = beam_colors(ij, reuse)
    n_in = 19

    # users uniform in the hexagonal cell (circumradius ABS / sqrt 3) of each inner beam
    rc = abs_uv / np.sqrt(3)
    n = ue_per_beam * n_in
    pts = np.zeros((0, 2))
    while len(pts) < n:
        c = rng.uniform(-rc, rc, (4 * n, 2))
        # pointy-top hexagon test (vertices along +-y in this lattice)
        ax, ay = np.abs(c[:, 0]), np.abs(c[:, 1])
        ok = (ax <= rc * np.sqrt(3) / 2) & (ay + ax / np.sqrt(3) <= rc)
        pts = np.vstack([pts, c[ok]])
    pts = pts[:n]
    home = np.repeat(np.arange(n_in), ue_per_beam)
    uv = bc[home] + pts
    d, el = _uv_to_ground(uv[:, 0], uv[:, 1], alt)
    udir = np.column_stack([uv, np.sqrt(1 - np.sum(uv ** 2, 1))])

    fspl = 20 * np.log10(d) + 20 * np.log10(fc) - 147.55
    gas = slant_path_loss_db(fc / 1e9, np.maximum(el, 5.0)) if gaseous else 0.0
    g_sat = aperture_gain(udir @ bdir.T, dl["aperture_m"], fc, dl["max_gain_dbi"])   # (U, B)
    g_ue = term["rx_gain_dbi"]
    cl_all = fspl[:, None] + np.asarray(gas).reshape(-1, 1) - g_sat - g_ue          # (U, B) dB
    serving = np.argmin(cl_all, axis=1)
    cl = cl_all[np.arange(n), serving]
    # received power density: EIRP density applies at the beam peak
    rx = dl["eirp_dbw_mhz"] - dl["max_gain_dbi"] - cl_all                           # dBW/MHz
    lin = 10 ** (rx / 10)
    same = color[None, :] == color[serving][:, None]
    s = lin[np.arange(n), serving]
    i = np.sum(np.where(same, lin, 0.0), axis=1) - s
    t_sys = term["antenna_temperature_k"] + 290.0 * (10 ** (term["noise_figure_db"] / 10) - 1)
    noise = 10 ** ((BOLTZMANN_DBW + 10 * np.log10(t_sys) + 60.0) / 10)              # W/MHz
    sir = 10 * np.log10(s / i)
    sinr = 10 * np.log10(s / (i + noise))
    keep = serving < n_in
    return NTNCalibrationResult(int(case), cl[keep], sir[keep], sinr[keep], el[keep],
                                serving[keep])
