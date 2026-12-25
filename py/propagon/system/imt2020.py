"""IMT-2020 self-evaluation calibration (Propagon System 1.0, module 5).

Before 3GPP submitted 5G NR to ITU-R as an IMT-2020 technology, the companies
that ran the self-evaluation calibrated their system-level simulators against
each other: the same five test environments of Report ITU-R M.2412-0, the same
antennas, the same user attachment, and two metrics, the coupling gain and
the downlink geometry (wideband SINR with white noise). 12 to 20 companies
reported results per configuration; the summary and the parameters are 3GPP
RP-180524, and the company averages are published in TR 37.910 Annex A.
Propagon bundles the statistics of the company curves (mean, median, min,
max, std per percentile) for all 25 configurations in
``data/calibration_imt2020.json`` (``tools/extract_imt2020_calibration.py``).

:func:`calibrate_imt2020` rebuilds one configuration and returns both CDFs
next to the 3GPP numbers::

    from propagon.system import calibrate_imt2020
    res = calibrate_imt2020("UMa-URLLC-A", drops=2, seed=1)
    print(res.table())             # 5/50/95 % of Propagon, 3GPP mean, 3GPP range
    res.within_spread()            # share of percentiles inside the company range

Cases (channel model B, the TR 38.901 based variant of M.2412; sub-6 GHz):
``"InH-A-12"`` / ``"InH-A-36"`` (Indoor Hotspot-eMBB, 4 GHz, 12 or 36 TRxP),
``"DenseUrban-A"`` (4 GHz macro layer, analog beam selection),
``"Rural-A"`` (700 MHz), ``"Rural-B"`` (4 GHz), ``"Rural-C"`` (700 MHz, 6 km
LMLC), ``"UMa-mMTC-A"`` / ``"UMa-mMTC-B"`` (700 MHz, 500 / 1732 m),
``"UMa-URLLC-A"`` (4 GHz) / ``"UMa-URLLC-B"`` (700 MHz).

Method (RP-180524 Tables 1 to 5 and Appendix 1):

* BS panels of (M, N, P) cross-polarized elements (+/-45 degrees, polarized
  antenna model 2) with the M.2412 element patterns (3-sector 65 degree,
  8 dBi; indoor ceiling 90 degree, 5 dBi), split into TXRU sub-arrays of
  K x L elements with the 2D DFT weights of RP-180524 Appendix 1 (equation 1):
  w = exp(-j k r . u(theta, phi)) / sqrt(K L), i.e. the electronic tilt, or one
  of the analog beams of the Dense Urban beam set.
* Users attach to the TRxP (and beam) with the largest RSRP of port 0, TR
  36.873 eq. 8.1-1: the ray powers through the port pattern summed over all
  rays of the TR 38.901 fast-fading channel and averaged over the UE
  antennas. Coupling gain = that RSRP of the serving TRxP over the transmit
  power. Geometry = serving RSRP / (sum of the other TRxPs' RSRP + noise),
  with the full TRxP power on port 0 (TR 36.873 phase 2: "wideband SINR
  determined from RSRP from CRS port 0") and noise over the 10 MHz band.
  Interfering Dense Urban TRxPs use a random beam per link.
* All sites are explicit (no large-scale-only interferers) unless
  ``n_sites`` limits them; then the other sites add their RSRP from the
  line-of-sight direction (port pattern gain times half the power for the
  polarization mismatch).

Not covered: channel model A (the IMT-Advanced based variant below 6 GHz,
which Propagon does not implement; its 3GPP curves are bundled) and the 30 /
70 GHz configurations (analog beams at both ends and UE panels).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..antenna import AntennaArray, _as_rotation
from ..geometry import SPEED_OF_LIGHT
from .budget import link_budget
from .fading import PortPattern, _port_response, site_rays
from .network import DropRule, Network

DATA = Path(__file__).resolve().parent.parent / "data" / "calibration_imt2020.json"

# M.2412-0 Table 9 (RP-180524 Table 6) and Table 10 (RP-180524 Table 7)
ELEMENTS = {"sector": dict(hpbw=65.0, sla=30.0, am=30.0, gmax=8.0),
            "ceiling": dict(hpbw=90.0, sla=25.0, am=25.0, gmax=5.0)}

_PI = math.pi
# RP-180524 Table 2: beam set of the Dense Urban TRxP (LCS, (phi, theta) = (0, pi/2) is broadside)
DU_BEAMS = tuple((p * _PI / 16, t * _PI / 8) for t in (5, 7) for p in (-5, -3, -1, 1, 3, 5))

_BASE = dict(power_dbm=46.0, h_bs=25.0, bs_nf=5.0, ue_nf=7.0, bandwidth=10e6, element="sector",
             trxp_per_site=3, downtilt=0.0, beams=None, wrap=True, ue_pol="VH")

#: RP-180524 Tables 1 to 5 (channel model B). ``bs``: (M, N, P) elements,
#: ``spacing``: (d_H, d_V) in wavelengths, ``txru``: (M_p, N_p) sub-arrays per
#: polarization, ``tilt``: electronic tilt (zenith degrees, LCS), ``ue``: (M, N, P).
CASES = {
    "InH-A-12": dict(_BASE, env="InH", sheet="InH_4GHz_12TRxP_ModelB", fc=4e9, power_dbm=21.0, h_bs=3.0,
                     bs=(4, 4, 2), spacing=(0.5, 0.5), txru=(4, 4), tilt=90.0, element="ceiling",
                     trxp_per_site=1, downtilt=90.0, ue=(1, 2, 2), wrap=False, scenario="InH-Office-Open",
                     drop=dict(indoor=0.0, in_car=0.0, high_loss=0.0, floors=(1, 1), h_ut=1.5,
                               min_distance=0.0)),
    "InH-A-36": dict(_BASE, env="InH", sheet="InH_4GHz_36TRxP_ModelB", fc=4e9, power_dbm=21.0, h_bs=3.0,
                     bs=(4, 4, 2), spacing=(0.5, 0.5), txru=(4, 4), tilt=90.0, element="ceiling",
                     trxp_per_site=3, downtilt=20.0, ue=(1, 2, 2), wrap=False, scenario="InH-Office-Open",
                     drop=dict(indoor=0.0, in_car=0.0, high_loss=0.0, floors=(1, 1), h_ut=1.5,
                               min_distance=0.0)),
    "DenseUrban-A": dict(_BASE, env="DenseUrban", sheet="DenseUrban_4GHz_ModelB", fc=4e9, power_dbm=41.0,
                         isd=200.0, bs=(8, 8, 2), spacing=(0.5, 0.8), txru=(2, 1), tilt=None, beams=DU_BEAMS,
                         ue=(1, 2, 2), scenario="UMa",
                         drop=dict(indoor=0.8, in_car=1.0, high_loss=0.2, floors=(4, 8), h_ut=1.5,
                                   min_distance=10.0)),
    "Rural-A": dict(_BASE, env="Rural", sheet="Rural_700M_ModelB", fc=0.7e9, isd=1732.0, h_bs=35.0,
                    bs=(8, 4, 2), spacing=(0.5, 0.8), txru=(1, 4), tilt=100.0, ue=(1, 1, 2), scenario="RMa",
                    drop=dict(indoor=0.5, in_car=1.0, high_loss=0.0, floors=(1, 1), h_ut=1.5,
                              min_distance=10.0, d_in_max=10.0)),
    "Rural-B": dict(_BASE, env="Rural", sheet="Rural_4GHz_ModelB", fc=4e9, isd=1732.0, h_bs=35.0,
                    bs=(8, 8, 2), spacing=(0.5, 0.8), txru=(1, 8), tilt=100.0, ue=(1, 2, 2), scenario="RMa",
                    drop=dict(indoor=0.5, in_car=1.0, high_loss=0.0, floors=(1, 1), h_ut=1.5,
                              min_distance=10.0, d_in_max=10.0)),
    "Rural-C": dict(_BASE, env="Rural", sheet="Rural_LMLC_ModelB", fc=0.7e9, isd=6000.0, h_bs=35.0,
                    bs=(8, 4, 2), spacing=(0.5, 0.8), txru=(1, 4), tilt=96.0, ue=(1, 2, 2), scenario="RMa-LMLC",
                    drop=dict(indoor=0.4, in_car=1.0 / 3.0, high_loss=0.0, floors=(1, 1), h_ut=1.5,
                              min_distance=10.0, d_in_max=10.0)),
    "UMa-mMTC-A": dict(_BASE, env="UMa-mMTC", sheet="UMa_mMTC_500m_ModelB", fc=0.7e9, isd=500.0,
                       bs=(8, 1, 2), spacing=(0.5, 0.8), txru=(1, 1), tilt=99.0, ue=(1, 1, 1), ue_pol="V",
                       scenario="UMa",
                       drop=dict(indoor=0.8, in_car=0.0, high_loss=0.2, floors=(1, 1), h_ut=1.5,
                                 min_distance=10.0)),
    "UMa-mMTC-B": dict(_BASE, env="UMa-mMTC", sheet="UMa_mMTC_1732m_ModelB", fc=0.7e9, isd=1732.0,
                       bs=(8, 1, 2), spacing=(0.5, 0.8), txru=(1, 1), tilt=93.0, ue=(1, 1, 1), ue_pol="V",
                       scenario="UMa",
                       drop=dict(indoor=0.8, in_car=0.0, high_loss=0.2, floors=(1, 1), h_ut=1.5,
                                 min_distance=10.0)),
    "UMa-URLLC-A": dict(_BASE, env="UMa-URLLC", sheet="UMa_URLLC_4GHz_ModelB", fc=4e9, isd=500.0,
                        bs=(8, 4, 2), spacing=(0.5, 0.8), txru=(1, 4), tilt=99.0, ue=(1, 2, 2), scenario="UMa",
                        drop=dict(indoor=0.2, in_car=0.0, high_loss=0.0, floors=(1, 1), h_ut=1.5,
                                  min_distance=10.0)),
    "UMa-URLLC-B": dict(_BASE, env="UMa-URLLC", sheet="UMa_URLLC_700MHz_ModelB", fc=0.7e9, isd=500.0,
                        bs=(8, 1, 2), spacing=(0.5, 0.8), txru=(1, 1), tilt=99.0, ue=(1, 1, 2), scenario="UMa",
                        drop=dict(indoor=0.2, in_car=0.0, high_loss=0.0, floors=(1, 1), h_ut=1.5,
                                  min_distance=10.0)),
}

PERCENTILES = np.arange(0, 101)
#: Percentiles compared in errors() and within_spread() (5 %, 10 %, ..., 95 %).
COMPARED = tuple(range(5, 100, 5))
_REF = None


def _load():
    global _REF
    if _REF is None:
        with open(DATA, encoding="utf-8") as f:
            _REF = json.load(f)
    return _REF


def reference_imt2020(case: str, metric: str = "geometry") -> dict:
    """3GPP statistics for ``case`` (a key of :data:`CASES` or a sheet name of
    the RP-180524 workbooks, e.g. ``"Rural_700M_ModelA"``) and ``metric``
    (``"coupling_gain"`` or ``"geometry"``): arrays over the percentiles
    0..100 of the company ``mean``, ``median``, ``min``, ``max``, ``std``,
    the count ``n``, the ``companies`` and ``median_spread_db`` (largest
    company distance from the mean at the median)."""
    sheet = CASES[case]["sheet"] if case in CASES else case
    cases = _load()["cases"]
    if sheet not in cases:
        raise ValueError(f"unknown case {case!r}; choose from {sorted(CASES)} or {sorted(cases)}")
    d = cases[sheet][metric]
    out = {k: (np.asarray(v, float) if k in ("mean", "median", "min", "max", "std") else v)
           for k, v in d.items()}
    out["n"] = np.asarray(d["n"], int)
    return out


def reference_sheets() -> list:
    """All 25 configurations of the 3GPP workbooks (sheet names)."""
    return sorted(_load()["cases"])


# --------------------------------------------------------------------------- #
# Antennas
# --------------------------------------------------------------------------- #

def _txru_index(jm, jn, k, Mp, Np):
    return (k * Np + jn) * Mp + jm


def _case(case):
    return CASES[case] if isinstance(case, str) else case


def bs_array_imt2020(case):
    """BS array of ``case`` (a key of :data:`CASES` or a case dict): a
    :class:`~propagon.arrayant.PatternArray` whose
    ports are the TXRUs (sub-arrays of one polarization with the 2D DFT weight
    of RP-180524 Appendix 1), repeated for every analog beam: port
    ``b * n_txru + q`` is TXRU ``q`` steered to beam ``b``. Port 0 is the top
    left +45 degree sub-array. Returns ``(array, n_beams, n_txru)``."""
    from ..arrayant import _from_fields, _g_3gpp, _panel, _slant
    c = _case(case)
    M, N, P = c["bs"]
    dh, dv = c["spacing"]
    Mp, Np = c["txru"]
    K, L = M // Mp, N // Np
    fc = c["fc"]
    lam = SPEED_OF_LIGHT / fc
    slants = [45.0, -45.0] if P == 2 else [0.0]
    pos, pat = _panel(M, N, slants, dv, dh, lam)
    pos = np.asarray(pos)
    el = ELEMENTS[c["element"]]

    def fields(t, p):
        return _slant(_g_3gpp(t, p, el["hpbw"], el["sla"], el["am"], el["gmax"]), slants)

    arr = _from_fields(fields, 1.0, positions=pos, fc=fc, name=f"imt2020-{c.get('name', case)}",
                       pattern_index=np.asarray(pat), normalize=False)
    beams = c["beams"] or ((0.0, math.radians(c["tilt"])),)
    Q = Mp * Np * P
    W = np.zeros((len(pos), len(beams) * Q), complex)
    k0 = 2 * math.pi / lam
    e = 0
    for n in range(N):               # element order of _panel: column, row, polarization
        for m in range(M):
            for k in range(len(slants)):
                q = _txru_index(m // K, n // L, k, Mp, Np)
                for b, (phi, th) in enumerate(beams):
                    u = np.array([math.sin(th) * math.cos(phi), math.sin(th) * math.sin(phi), math.cos(th)])
                    W[e, b * Q + q] = np.exp(-1j * k0 * (pos[e] @ u)) / math.sqrt(K * L)
                e += 1
    arr.coupling = W
    return arr, len(beams), Q


def ue_array_imt2020(case) -> AntennaArray:
    """UE array of ``case``: (M, N, P) omnidirectional 0 dBi elements, 0 and 90
    degree polarization (mMTC: one vertical element), 0.5 wavelength apart."""
    c = _case(case)
    M, N, P = c["ue"]
    return AntennaArray(M, N, "VH" if P == 2 else c["ue_pol"], "omni", h_spacing=0.5, fc=c["fc"])


def network_imt2020(case) -> Network:
    """The layout of ``case`` (RP-180524): 19 hexagonal sites with wrap-around
    or the 12-site indoor floor; each cell carries the port-0 pattern of its
    array (used by the link budget to rank sites)."""
    c = _case(case)
    rule = DropRule(**{**dict(speed_kmh=(3.0, 3.0, 30.0)), **c["drop"]})
    ant = _port0_array(case)
    if c["env"] == "InH":
        net = Network.indoor(sectors=c["trxp_per_site"], fc=c["fc"], bandwidth=c["bandwidth"],
                             power_dbm=c["power_dbm"], antenna=ant, scenario=c["scenario"], ue_rule=rule,
                             h_bs=c["h_bs"])
        for cell in net.cells:
            cell.downtilt = c["downtilt"]
            cell.noise_figure_db = c["bs_nf"]
    else:
        net = Network.hexagonal(c["isd"], n_rings=2, sectors=3, h_bs=c["h_bs"], scenario=c["scenario"],
                                fc=c["fc"], bandwidth=c["bandwidth"], power_dbm=c["power_dbm"], antenna=ant,
                                downtilt=c["downtilt"], wrap_around=c["wrap"], ue_rule=rule,
                                bs_noise_figure_db=c["bs_nf"])
    net.ue_noise_figure_db = c["ue_nf"]
    net.ue_antenna_gain_db = 0.0
    net.name = f"IMT-2020 calibration {c.get('name', case)}"
    net.info["source"] = "3GPP RP-180524 Tables 1-5 (IMT-2020 self-evaluation calibration), channel model B"
    return net


def _port0_array(case):
    """Port 0 of the BS array (broadside beam for beam sets) as its own array."""
    c = _case(case)
    if c["beams"]:
        arr, _, _ = bs_array_imt2020(dict(c, beams=None, tilt=90.0 + 22.5))   # a mid-range tilt for ranking sites
    else:
        arr, _, _ = bs_array_imt2020(case)
    arr.coupling = arr.coupling[:, :1]
    return arr


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #

@dataclass
class IMT2020Calibration:
    """Result of :func:`calibrate_imt2020`: per-user ``coupling_gain_db`` and
    ``geometry_db`` (pooled over the drops), the serving cell and beam, and
    the 3GPP reference statistics."""

    case: str
    coupling_gain_db: np.ndarray
    geometry_db: np.ndarray
    serving: np.ndarray
    beam: np.ndarray
    n_drops: int
    n_ues: int
    info: dict = field(default_factory=dict)

    def percentiles(self, metric: str = "geometry", q=PERCENTILES) -> np.ndarray:
        v = self.coupling_gain_db if metric == "coupling_gain" else self.geometry_db
        return np.percentile(v, q)

    def reference(self, metric: str = "geometry") -> dict:
        return reference_imt2020(self.case, metric)

    def errors(self, metric: str = "geometry", q=COMPARED) -> np.ndarray:
        """Propagon minus the 3GPP mean at the percentiles ``q``."""
        q = np.asarray(q, int)
        return self.percentiles(metric, q) - self.reference(metric)["mean"][q]

    def within_spread(self, metric: str = "geometry", q=COMPARED) -> float:
        """Share of the percentiles ``q`` where Propagon lies between the
        lowest and the highest company."""
        q = np.asarray(q, int)
        r = self.reference(metric)
        p = self.percentiles(metric, q)
        return float(np.mean((p >= r["min"][q] - 1e-9) & (p <= r["max"][q] + 1e-9)))

    def summary(self) -> dict:
        out = dict(case=self.case, users=int(self.n_ues), drops=int(self.n_drops))
        for m in ("coupling_gain", "geometry"):
            e = self.errors(m)
            r = self.reference(m)
            out[m] = dict(median_db=round(float(self.percentiles(m, 50)), 2),
                          ref_median_db=round(float(r["mean"][50]), 2),
                          median_error_db=round(float(e[9]), 2),
                          max_error_5_95_db=round(float(np.max(np.abs(e))), 2),
                          rms_error_5_95_db=round(float(np.sqrt(np.mean(e ** 2))), 2),
                          within_company_range=round(self.within_spread(m), 2),
                          company_spread_at_median_db=r["median_spread_db"])
        return out

    def table(self, q=(5, 50, 95)) -> str:
        rows = [f"{self.case}: {self.n_ues} users, {self.n_drops} drop(s)",
                f"{'metric':14s} {'pct':>4s} {'Propagon':>9s} {'3GPP mean':>10s} {'companies':>17s}"]
        for m in ("coupling_gain", "geometry"):
            r = self.reference(m)
            p = self.percentiles(m, q)
            for i, qq in enumerate(q):
                rows.append(f"{m:14s} {qq:4d} {p[i]:9.1f} {r['mean'][qq]:10.1f} "
                            f"{r['min'][qq]:8.1f}..{r['max'][qq]:<7.1f}")
        return "\n".join(rows)


def calibrate_imt2020(case: str = "UMa-URLLC-A", drops: int = 1, ues_per_trxp: int = 10, seed: int = 0,
                      n_sites: int | None = None, release: int = 18, keep: bool = False) -> IMT2020Calibration:
    """Coupling gain and DL geometry of an IMT-2020 calibration configuration
    (see the module docstring), pooled over ``drops`` drops of
    ``ues_per_trxp`` users per TRxP. ``n_sites``: explicit sites per user
    (default: all). ``release=18``: the TR 38.901 tables M.2412 channel model
    B was taken from. ``keep``: also keep the per-user RSRP of every cell and
    beam of the last drop in ``info["rsrp_db"]`` (U, C, beams)."""
    if case not in CASES:
        raise ValueError(f"unknown case {case!r}; choose from {sorted(CASES)}")
    c = CASES[case]
    rng = np.random.default_rng(seed)
    net = network_imt2020(case)
    arr, n_beams, n_txru = bs_array_imt2020(case)
    ue_arr = ue_array_imt2020(case)
    lam = SPEED_OF_LIGHT / c["fc"]
    port0 = np.arange(n_beams) * n_txru                          # port 0 of every beam
    arr0 = arr.copy()
    arr0.coupling = arr.coupling[:, port0]                       # RSRP needs port 0 only
    pp = PortPattern(arr0, lam)
    site_of = net.site_of_cell
    n_site_all = int(site_of.max()) + 1
    S = n_site_all if n_sites is None else min(int(n_sites), n_site_all)
    rot = [_as_rotation((cell.azimuth, cell.downtilt, 0.0)) for cell in net.cells]
    cells_of = {int(x): np.flatnonzero(site_of == x) for x in np.unique(site_of)}
    p_tx = 10 ** (np.array([cell.power_dbm for cell in net.cells]) / 10)          # mW
    noise = 10 ** ((-174.0 + 10 * math.log10(c["bandwidth"]) + c["ue_nf"]) / 10)
    cg, geo, srv, bm = [], [], [], []
    for _ in range(drops):
        ues = net.drop_ues(ues_per_trxp, rng=rng)
        lb = link_budget(net, ues, release=release, association="coupling", rng=rng)
        U, C = len(ues), net.n_cells
        ori = np.c_[rng.uniform(0, 360, U), np.zeros(U), np.zeros(U)]
        g_ls = 10 ** ((lb.coupling_db - lb.antenna_gain_db - lb.ues.antenna_gain_db) / 10)   # (U, C) no antennas
        best = np.full((U, n_site_all), -np.inf)
        np.maximum.at(best, (np.arange(U)[:, None].repeat(C, 1), site_of[None].repeat(U, 0)), lb.coupling_db)
        order = np.argsort(-best, axis=1)[:, :S]
        rsrp = np.full((U, C, n_beams), np.nan)                   # port-0 RSRP gain per beam (linear)
        geo_cache = net.geometry(ues.position)
        cache = {}
        for u in range(U):
            rays = [site_rays(lb, u, int(s), rng, release, geo_cache, cache) for s in order[u]]
            a_rx = _port_response(ue_arr, np.vstack([r.d_rx for r in rays]), ori[u], lam)   # (R, Nr, 2)
            pol = np.concatenate([r.pol for r in rays])
            off = np.r_[0, np.cumsum([len(r.tau) for r in rays])]
            idx, dirs, Rm, cells = [], [], [], []
            for i, s in enumerate(order[u]):
                n = off[i + 1] - off[i]
                for cc in cells_of[int(s)]:
                    idx.append(np.arange(off[i], off[i + 1]))
                    dirs.append(rays[i].d_tx)
                    Rm.append(np.broadcast_to(rot[cc], (n, 3, 3)))
                    cells.append(cc)
            idx = np.concatenate(idx)
            a_tx = pp.response(np.vstack(dirs), np.concatenate(Rm))                    # (sum R, B, 2)
            Cf = np.einsum("rni,rij,rbj->rnb", a_rx[idx], pol[idx], a_tx)
            starts = np.r_[0, np.cumsum([len(d) for d in dirs])[:-1]]
            p_link = np.add.reduceat(np.abs(Cf) ** 2, starts, axis=0).mean(1)          # (links, B)
            cells = np.asarray(cells)
            rsrp[u, cells] = p_link * g_ls[u, cells][:, None]
        # sites that are not explicit: LOS-direction port gain, half the power (polarization)
        miss = np.isnan(rsrp[..., 0])
        if miss.any():
            uu, cc = np.nonzero(miss)
            d = np.stack([np.sin(np.deg2rad(geo_cache["zenith"][uu, cc])) *
                          np.cos(np.deg2rad(geo_cache["azimuth"][uu, cc])),
                          np.sin(np.deg2rad(geo_cache["zenith"][uu, cc])) *
                          np.sin(np.deg2rad(geo_cache["azimuth"][uu, cc])),
                          np.cos(np.deg2rad(geo_cache["zenith"][uu, cc]))], -1)
            Rm = np.stack([rot[k] for k in cc])
            a = pp.response(d, Rm)                                          # (n, B, 2)
            rsrp[uu, cc] = 0.5 * (np.abs(a) ** 2).sum(-1) * g_ls[uu, cc][:, None]
        # attachment: TRxP and beam with the largest port-0 RSRP
        pw = rsrp * p_tx[None, :, None]
        flat = pw.reshape(U, -1)
        k = np.argmax(flat, axis=1)
        s_cell, s_beam = k // n_beams, k % n_beams
        S_mw = flat[np.arange(U), k]
        # interference: a random beam of every other TRxP
        rb = rng.integers(0, n_beams, (U, C))
        I_mw = np.take_along_axis(pw, rb[..., None], 2)[..., 0]
        I_mw[np.arange(U), s_cell] = 0.0
        cg.append(10 * np.log10(rsrp[np.arange(U), s_cell, s_beam]))
        geo.append(10 * np.log10(S_mw / (I_mw.sum(1) + noise)))
        srv.append(s_cell)
        bm.append(s_beam)
    res = IMT2020Calibration(case, np.concatenate(cg), np.concatenate(geo), np.concatenate(srv),
                             np.concatenate(bm), drops, int(sum(len(x) for x in cg)),
                             info=dict(n_sites=S, n_beams=n_beams, n_txru=n_txru, release=release,
                                       noise_dbm=10 * math.log10(noise)))
    if keep:
        res.info["rsrp_db"] = 10 * np.log10(rsrp)
        res.info["link_budget"] = lb
    return res
