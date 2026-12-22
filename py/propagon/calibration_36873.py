"""TR 36.873 Sec. 8.2 calibration of the 3D-UMa / 3D-UMi models.

* Phase 1 (Table 8.2-1, no fast fading): coupling loss and geometry of the
  serving cell from path loss, shadowing, O2I loss and the BS antenna gain in
  the LOS direction, and the CDF of the LOS zenith angle of departure of the
  serving cell. Antennas ``"K1M1"`` (one 3GPP element per sector) or
  ``"K10M10"`` (10 vertical elements on one port, 102 deg electrical tilt).
* Phase 2 (Table 8.2-2, with fast fading, 2 GHz, 10 MHz = 50 PRBs): users
  attach by wideband RSRP of BS port 0, with the fast-fading channel of the
  strongest sites; metrics are the wideband SINR (interference from all 57
  sectors, no noise), ZSD and ZSA of the serving link (omni antennas,
  circular angle spread), the largest and smallest eigenvalue of H H^H per
  PRB at t = 0 (path loss and shadowing removed, antenna gains kept) and
  their ratio, and the coupling loss. BS antennas ``"K1M2"`` (2 x 2
  vertically polarized elements, 0.5 lambda, no tilt; 2-element ULA at the
  UE, 0.5 lambda) or ``"K10M10"`` (two +/-45 deg columns of 10 elements,
  102 deg tilt, 4 ports; co-located 0/90 deg pair at the UE).

Reference curves (5..95 %) are the company mean (phase 1) or median
(phase 2) curves of R1-143469, bundled in ``data/calibration_36873.json``
(``tools/extract_36873_calibration.py``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .antenna import AntennaArray, array_gain_db
from .clusters import generate_clusters
from .layout import drop_in_hexagon, hex_sites, wraparound_offsets
from .metrics import circular_angle_spread
from .scenarios import get_scenario
from .scenarios.tr38901 import LSP_NAMES
from .simulation import psd_sqrt

DATA = Path(__file__).parent / "data" / "calibration_36873.json"
PERCENTILES = np.arange(5, 100, 5)
C0 = 299792458.0


def reference(phase: int, scenario: str, antenna: str, metric: str):
    """Reference percentiles (5..95) or ``None``."""
    ref = json.loads(DATA.read_text(encoding="utf-8"))
    k = f"phase{phase}/{scenario}/{antenna}/{metric}"
    return np.asarray(ref[k]) if k in ref else None


@dataclass
class Calibration36873Result:
    scenario: str
    phase: int
    antenna: str
    metrics: dict = field(default_factory=dict)
    los_fraction: float = 0.0

    def percentiles(self, metric):
        return np.percentile(self.metrics[metric], PERCENTILES)

    def compare(self) -> dict:
        """Median absolute deviation from the reference per metric."""
        out = {}
        for m, v in self.metrics.items():
            ref = reference(self.phase, self.scenario, self.antenna, m)
            if ref is not None:
                out[m] = float(np.median(np.abs(np.percentile(v, PERCENTILES) - ref)))
        return out


def _bs_array(phase, antenna, fc):
    if phase == 1:
        if antenna == "K1M1":
            return AntennaArray(1, 1, "V", "3gpp", fc=fc)
        return AntennaArray(10, 1, "V", "3gpp", v_spacing=0.5, fc=fc, electrical_tilt=102.0)
    if antenna == "K1M2":
        return AntennaArray(2, 2, "V", "3gpp", v_spacing=0.5, h_spacing=0.5, fc=fc)
    return AntennaArray(10, 2, "X", "3gpp", v_spacing=0.5, h_spacing=0.5, fc=fc,
                        electrical_tilt=102.0)


def _ue_array(antenna, fc):
    if antenna == "K1M2":
        return AntennaArray(1, 2, "V", "omni", h_spacing=0.5, fc=fc)
    return AntennaArray(1, 1, "VH", "omni", fc=fc)


def _unit(zen, az):
    z, a = np.deg2rad(zen), np.deg2rad(az)
    return np.stack([np.sin(z) * np.cos(a), np.sin(z) * np.sin(a), np.cos(z)], -1)


def _response(arr, dirs, orientation, k0):
    """Element fields times the array phase: (R, n_el) theta and phi parts."""
    ft, fp = arr.field_gcs(dirs, orientation)
    ph = np.exp(1j * k0 * dirs @ arr.positions_gcs(orientation).T)
    return ft * ph, fp * ph


def _rays(c, la, d3d, k0):
    """Flattened rays: powers, delays, angles and 2x2 polarization matrices."""
    k = c.k_factor
    pw = c.ray_powers().ravel() / (k + 1)
    tau = c.ray_delays.ravel()
    kap = c.xpr.ravel()
    ph = c.phases.reshape(-1, 4)
    J = np.empty((pw.size, 2, 2), complex)
    J[:, 0, 0] = np.exp(1j * ph[:, 0])
    J[:, 0, 1] = np.sqrt(1 / kap) * np.exp(1j * ph[:, 1])
    J[:, 1, 0] = np.sqrt(1 / kap) * np.exp(1j * ph[:, 2])
    J[:, 1, 1] = np.exp(1j * ph[:, 3])
    ang = [a.ravel() for a in (c.aod, c.zod, c.aoa, c.zoa)]
    if k > 0:
        pw = np.r_[k / (k + 1), pw]
        tau = np.r_[0.0, tau]
        Jl = np.array([[[1, 0], [0, -1]]], complex) * np.exp(-1j * k0 * d3d)
        J = np.concatenate([Jl, J])
        ang = [np.r_[la[n], a] for n, a in zip(("aod", "zod", "aoa", "zoa"), ang)]
    return pw, tau, J, ang


def _channel(rays, bs, bs_ori, ue, ue_ori, k0, freqs):
    """H(f) (F, n_ue_ports, n_bs_ports) without path loss."""
    pw, tau, J, (aod, zod, aoa, zoa) = rays
    tt, tp = _response(bs, _unit(zod, aod), bs_ori, k0)
    rt, rp = _response(ue, _unit(zoa, aoa), ue_ori, k0)
    # per ray: sum over pol components
    a = (np.einsum("ri,rj->rij", rt, tt) * J[:, 0, 0, None, None]
         + np.einsum("ri,rj->rij", rt, tp) * J[:, 0, 1, None, None]
         + np.einsum("ri,rj->rij", rp, tt) * J[:, 1, 0, None, None]
         + np.einsum("ri,rj->rij", rp, tp) * J[:, 1, 1, None, None]) * np.sqrt(pw)[:, None, None]
    H = np.einsum("fr,rij->fij", np.exp(-2j * np.pi * freqs[:, None] * tau[None]), a)
    W = bs.port_weights()
    return H if W is None else H @ W


def run_calibration_36873(scenario: str = "3D-UMa", phase: int = 1, antenna: str | None = None,
                          n_ue: int = 1000, seed: int = 0, fc: float = 2e9,
                          n_sites_ff: int = 4) -> Calibration36873Result:
    """Run one TR 36.873 calibration case (see module docstring).

    ``n_sites_ff`` is the number of strongest sites (by phase-1 coupling loss)
    whose sectors get a fast-fading channel in phase 2; the other sectors
    enter the SINR with their LOS-direction coupling loss.
    """
    antenna = antenna or ("K10M10")
    rng = np.random.default_rng(seed)
    sc = get_scenario(scenario)
    f = fc / 1e9
    umi = "UMi" in scenario
    isd, h_bs, min_d = (200.0, 10.0, 10.0) if umi else (500.0, 25.0, 35.0)

    sites = hex_sites(2, isd)
    ue_xy = drop_in_hexagon(n_ue, isd, rng, min_d)
    offs = wraparound_offsets(isd)
    img = sites[None, :, None, :] + offs[None, None]
    dd = np.linalg.norm(img - ue_xy[:, None, None], axis=-1)
    best = np.argmin(dd, axis=2)
    site_xy = np.take_along_axis(img[0][None].repeat(n_ue, 0),
                                 best[..., None, None].repeat(2, -1), axis=2)[:, :, 0]
    indoor = rng.random(n_ue) < 0.8
    n_fl = rng.integers(4, 9, n_ue)
    fl = np.floor(rng.random(n_ue) * n_fl) + 1
    h_ut = np.where(indoor, 3 * (fl - 1) + 1.5, 1.5)
    n_site = sites.shape[0]
    sector_az = np.array([30.0, 150.0, 270.0])

    vec = site_xy - ue_xy[:, None]
    d2d = np.maximum(np.linalg.norm(vec, axis=-1), 1e-3)
    dz = h_bs - h_ut[:, None]
    d3d = np.sqrt(d2d ** 2 + dz ** 2)
    d_in = np.where(indoor, rng.uniform(0, 25.0, n_ue), 0.0)[:, None] * np.ones((1, n_site))
    p_los = sc.los_probability(np.maximum(d2d - d_in, 0), h_ut[:, None], h_bs)
    los = rng.random(d2d.shape) < p_los
    pl, sf_sig = sc.pathloss(d2d, d3d, h_bs, h_ut[:, None], f, los)
    sf_sig = np.where(indoor[:, None], getattr(sc, "o2i_sf_sigma", sf_sig), sf_sig)
    state = np.where(indoor[:, None], 2, np.where(los, 0, 1))
    names = ("LOS", "NLOS", "O2I")
    sq = [psd_sqrt(sc.params(nm, f, 100.0, 1.5, h_bs).corr) for nm in names]
    z = rng.standard_normal(d2d.shape + (len(LSP_NAMES),))
    xs = np.zeros_like(z)
    for k in range(3):
        m = state == k
        xs[m] = z[m] @ sq[k].T
    loss = pl - sf_sig * xs[..., 0] + np.where(indoor[:, None], 20.0 + 0.5 * d_in, 0.0)

    arr = _bs_array(phase, antenna, fc)
    az_bs_ue = np.rad2deg(np.arctan2(-vec[..., 1], -vec[..., 0]))
    zen_bs_ue = np.rad2deg(np.arctan2(d2d, -dz))
    # LOS-direction gain of one port (phase 2: port 0's column or element)
    g_arr = arr if phase == 1 else (AntennaArray(10, 1, "V", "3gpp", v_spacing=0.5, fc=fc,
                                                 electrical_tilt=102.0)
                                    if antenna == "K10M10" else AntennaArray(1, 1, "V", "3gpp", fc=fc))
    gains = np.stack([array_gain_db(g_arr, zen_bs_ue, az_bs_ue - a) for a in sector_az], -1)
    cl = ((-loss)[..., None] + gains).reshape(n_ue, -1)            # (U, 3 S)
    res = Calibration36873Result(scenario, phase, antenna)

    if phase == 1:
        serving = np.argmax(cl, axis=1)
        lin = 10 ** (cl / 10)
        s = lin[np.arange(n_ue), serving]
        res.metrics = {"coupling_loss": cl[np.arange(n_ue), serving],
                       "geometry": 10 * np.log10(s / (lin.sum(1) - s)),
                       "los_zod": zen_bs_ue[np.arange(n_ue), serving // 3]}
        res.los_fraction = float(np.mean(los[np.arange(n_ue), serving // 3] & ~indoor))
        return res

    # ---------------- phase 2 ----------------
    k0 = 2 * np.pi * fc / C0
    freqs = (np.arange(50) - 24.5) * 180e3
    ue_arr = _ue_array(antenna, fc)
    out = {m: [] for m in ("sinr", "zsd", "zsa", "sv_max", "sv_min", "sv_ratio", "coupling_loss")}
    n_los = 0
    for u in range(n_ue):
        ue_ori = (rng.uniform(0, 360), 0.0, 0.0)
        cand = np.argsort(-cl[u].reshape(n_site, 3).max(1))[:n_sites_ff]
        rsrp = 10 ** (cl[u] / 10)                                   # LOS-gain fallback
        chans, link = {}, {}
        for si in cand:
            st = "O2I" if indoor[u] else ("LOS" if los[u, si] else "NLOS")
            p = sc.link_params(st, f, float(d2d[u, si]), float(h_ut[u]), h_bs,
                               outdoor_los=bool(los[u, si]))
            x = xs[u, si]
            lsp = {}
            for i, nme in enumerate(LSP_NAMES[2:], start=2):
                v = 10 ** (p.mu[nme] + p.sigma[nme] * x[i])
                lsp[nme] = min(v, 104.0) if nme in ("ASD", "ASA") else (min(v, 52.0) if nme[0] == "Z" else v)
            lsp["K"] = p.mu["K"] + p.sigma["K"] * x[1] if st == "LOS" else -np.inf
            la = dict(aod=az_bs_ue[u, si], zod=zen_bs_ue[u, si],
                      aoa=az_bs_ue[u, si] + 180.0, zoa=180.0 - zen_bs_ue[u, si])
            c = generate_clusters(p, lsp, st == "LOS", la, st == "O2I", rng)
            rays = _rays(c, la, float(d3d[u, si]), k0)
            link[si] = (rays, st)
            for sec in range(3):
                H = _channel(rays, arr, (sector_az[sec], 0.0, 0.0), ue_arr, ue_ori, k0, freqs)
                chans[3 * si + sec] = H
                rsrp[3 * si + sec] = 10 ** (-loss[u, si] / 10) * np.mean(np.abs(H[:, :, 0]) ** 2)
        serving = int(np.argmax(rsrp))
        if serving not in chans:       # (rare) serving sector outside the candidates
            continue
        s = rsrp[serving]
        out["sinr"].append(10 * np.log10(s / (rsrp.sum() - s)))
        out["coupling_loss"].append(10 * np.log10(s))
        H = chans[serving]
        ev = np.linalg.eigvalsh(H @ np.conj(np.swapaxes(H, 1, 2)))     # (F, n_rx) ascending
        ev = np.maximum(ev, 1e-30)
        out["sv_max"].extend(10 * np.log10(ev[:, -1]))
        out["sv_min"].extend(10 * np.log10(ev[:, 0]))
        out["sv_ratio"].extend(10 * np.log10(ev[:, -1] / ev[:, 0]))
        (pw, tau, J, (aod, zod, aoa, zoa)), st = link[serving // 3]
        out["zsd"].append(circular_angle_spread(zod, pw))
        out["zsa"].append(circular_angle_spread(zoa, pw))
        n_los += st == "LOS"
    res.metrics = {k: np.asarray(v) for k, v in out.items()}
    res.los_fraction = n_los / max(len(out["sinr"]), 1)
    return res
