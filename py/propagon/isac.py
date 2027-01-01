"""Integrated sensing and communication (ISAC) channels, TR 38.901 V19.5.0 Clause 7.9,
with the changes of V19.6.0.

The ISAC channel between a sensing transmitter (STX) and a sensing receiver
(SRX) is the sum of one *target channel* per sensing target (ST) and a
*background channel* (eq. 7.9.4-16):

* every ST is one or more scattering points (SPST) with a radar cross-section
  (RCS model 1 or 2, Clause 7.9.2.1) and a cross-polarisation matrix
  (Clause 7.9.2.2);
* the STX-SPST and SPST-SRX links are ordinary 38.901 links (LOS
  probability, path loss, LSPs, clusters and rays) drawn with the reference
  link models of Table 7.9.3-1, including the TRP-TRP and UE-UE options of
  TR 38.858 Annex A.3; their rays are coupled at the SPST (Step 9, option 1
  or 2), weighted by the RCS (Step 10) and scaled by the two path losses and
  sqrt(4 pi sigma_M / lambda^2) (Step 15);
* the background channel is the STX-SRX link for bistatic sensing, and the
  sum of the links to three reference points (Tables 7.9.4.2-1/2) for
  monostatic sensing;
* type-2 environment objects (walls, Clause 7.9.5.2) add specular rays and
  can block LOS; mobile scatterers follow Clause 7.9.5.4.

The tables come from the spec docx (``tools/extract_isac_tables.py``).
UAV targets use the TRP-UAV and UE-UAV links of Table 7.9.3-2: the TR 36.777
Annex B aerial links (UMa-AV, UMi-AV, RMa-AV) with the Clause B.1.3 fast
fading (:mod:`propagon.scenarios.tr36777`). UAVs over suburbs (SMa) follow the
draft TR 38.760-1 V1.0.0 Clause A.9: SMa-AV links and, for monostatic sensing,
the background of RMa. The draft covers nothing else in SMa: other targets and
the bistatic background there are ordinary SMa links, Propagon's own choice.

Not modelled: aerial UEs as sensing nodes and UAV-UAV links, the
37.885 vehicular links (Highway / Urban grid), spatial consistency between
links (Clause 7.9.5.1), the low-power clusters of Clause 7.9.5.5 and
blockage.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import backend as _backend

from .antenna import AntennaArray
from .clusters import generate_clusters
from .geometry import SPEED_OF_LIGHT, angles_of, rotation_matrix, unit_vector, wavelength
from .scenarios.tr38901 import LSP_NAMES, InF, InH, RMa, SMa, UMa, UMi, get_scenario
from .simulation import psd_sqrt

C = SPEED_OF_LIGHT
_TABLES = None
EPS0 = 8.854187817e-12

# Table 7.6.8-1 (a, b, c, d) for eps_r = a f^b, sigma = c f^d (f in GHz)
MATERIALS = {"concrete": (5.31, 0.0, 0.0326, 0.8095), "brick": (3.75, 0.0, 0.038, 0.0),
             "plasterboard": (2.94, 0.0, 0.0116, 0.7076), "wood": (1.99, 0.0, 0.0047, 1.0718)}

TARGET_KINDS = {
    # kind: (RCS model, RCS table key, XPR class, default size L x W x H [m])
    "human": (1, "human", "human", (0.5, 0.5, 1.75)),
    "child": (1, "human", "human", (0.2, 0.3, 1.0)),
    "human-2": (2, "human-2", "human", (0.5, 0.5, 1.75)),
    "uav-small": (1, "uav-small", "uav", (0.3, 0.4, 0.2)),
    "uav-large": (2, "uav-large", "uav", (1.6, 1.5, 0.7)),
    "vehicle": (2, "vehicle", "vehicle", (5.0, 2.0, 1.6)),
    "vehicle-5": (2, "vehicle-5", "vehicle", (5.0, 2.0, 1.6)),
    "agv": (2, "agv", "agv", (1.0, 0.5, 0.5)),
    "agv-5": (2, "agv-5", "agv", (1.0, 0.5, 0.5)),
}
# k1, k2 of eq. 7.9.2-3
K12 = {"uav-large": (6.05, 1.33), "human-2": (0.5714, 0.1), "vehicle": (6.0, 1.65),
       "vehicle-5": (6.0, 1.65), "agv": (12.0, 1.45), "agv-5": (12.0, 1.45)}
# rays of the monostatic background with ZOA below these are dropped (Sec. 7.9.4.2 Step 4)
_BG_ZOA_MIN = {"UMi": 50.0, "UMa": 80.0, "RMa": 90.0}


def _bg_zoa_min(scenario: str, height: float, rule: str) -> float:
    """Smallest ZOA of the monostatic background: by scenario (TR 38.901 up to
    V19.5.0) or by the height of the sensing node (V19.6.0)."""
    if scenario not in _BG_ZOA_MIN:
        return 0.0
    if rule == "scenario":
        return _BG_ZOA_MIN[scenario]
    return 90.0 if height >= 35.0 else 80.0 if height >= 25.0 else 50.0 if height >= 10.0 else 0.0


def tables() -> dict:
    """The Clause 7.9 tables (RCS, XPR, background reference points, Table 7.6.9-1)."""
    global _TABLES
    if _TABLES is None:
        _TABLES = json.loads((Path(__file__).parent / "data" / "tr38901_isac_tables.json").read_text(encoding="utf-8"))
    return _TABLES


# --------------------------------------------------------------------------- #
# Radar cross-section (Clause 7.9.2.1)
# --------------------------------------------------------------------------- #


def _in_range(x, r, wrap=False):
    lo, hi, closed = r
    if wrap:
        if hi - lo >= 360:
            return np.ones_like(x, dtype=bool)
        d = np.mod(x - lo, 360.0)
        return d < (hi - lo) if not closed else d <= (hi - lo)
    return (x >= lo) & ((x <= hi) if closed else (x < hi))


def _wrap180(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def rcs_db(kind: str, d_in, d_out, set_index=None):
    """sigma_MD_dB = 10 lg(sigma_M sigma_D) in dBsm (eqs. 7.9.2-2 / 7.9.2-3).

    ``d_in``/``d_out`` are unit vectors (..., 3) in the target's local
    coordinates pointing from the scattering point towards the incident ray's
    origin and towards the scattered ray's destination (monostatic:
    ``d_in == d_out``). ``set_index`` picks one parameter set for a target
    split into several scattering points; ``None`` selects the set by the
    bisector angle (single scattering point).
    """
    model, key, _, _ = TARGET_KINDS[kind]
    d_in = np.asarray(d_in, dtype=float)
    d_out = np.asarray(d_out, dtype=float)
    cb = np.clip(np.sum(d_in * d_out, -1), -1.0, 1.0)
    beta = np.rad2deg(np.arccos(cb))
    if model == 1:
        return tables()["rcs_model1"][key]["sigma_m_dbsm"] - 3.0 * np.sin(np.deg2rad(beta) / 2)
    tab = tables()["rcs_model2"][key]
    k1, k2 = K12[key]
    bis = d_in + d_out
    nb = np.linalg.norm(bis, axis=-1, keepdims=True)
    bis = np.where(nb > 1e-9, bis / np.maximum(nb, 1e-12), d_in)  # forward scatter: any set
    th, ph = angles_of(bis)
    th, ph = np.rad2deg(th), np.rad2deg(ph)
    sets = tab["sets"]
    if set_index is None:
        idx = np.full(th.shape, -1)
        for i, s in enumerate(sets):
            ok = _in_range(th, s["theta_range"]) & _in_range(ph, s["phi_range"], wrap=True)
            idx = np.where((idx < 0) & ok, i, idx)
        idx = np.where(idx < 0, 0, idx)
    else:
        idx = np.full(th.shape, int(set_index))
    out = np.empty(th.shape)
    for i, s in enumerate(sets):
        m = idx == i
        if not np.any(m):
            continue
        sv = -np.minimum(12 * ((th[m] - s["theta_center"]) / s["theta_3db"]) ** 2, s["sigma_max"])
        if s["phi_center"] is None:
            sh = 0.0
        else:
            sh = -np.minimum(12 * (_wrap180(ph[m] - s["phi_center"]) / s["phi_3db"]) ** 2,
                             s["sigma_max"])
        b = np.deg2rad(beta[m])
        with np.errstate(divide="ignore"):
            term = (s["g_max"] - np.minimum(-(sv + sh), s["sigma_max"])
                    - k1 * np.sin(k2 * b / 2) + 5 * np.log10(np.maximum(np.cos(b / 2), 0.0)))
        out[m] = np.maximum(term, s["g_max"] - s["sigma_max"])
    return out


def sigma_m_dbsm(kind: str) -> float:
    """First RCS component 10 lg(sigma_M) of a target kind."""
    model, key, _, _ = TARGET_KINDS[kind]
    t = tables()["rcs_model1" if model == 1 else "rcs_model2"][key]
    return float(t["sigma_m_dbsm"])


def sigma_s_std_db(kind: str) -> float:
    """Standard deviation sigma_s (dB) of the radar cross-section of target kind ``kind`` (TR 38.901 Clause 7.9)."""
    model, key, _, _ = TARGET_KINDS[kind]
    t = tables()["rcs_model1" if model == 1 else "rcs_model2"][key]
    return float(t["sigma_s_db"])


# --------------------------------------------------------------------------- #
# Scene objects
# --------------------------------------------------------------------------- #


@dataclass
class SensingNode:
    """A sensing transmitter or receiver: a TRP or a terrestrial UE."""

    position: np.ndarray
    kind: str = "trp"
    array: AntennaArray = field(default_factory=lambda: AntennaArray.omni("VH"))
    orientation: tuple = (0.0, 0.0, 0.0)
    velocity: tuple = (0.0, 0.0, 0.0)
    name: str = ""

    def __post_init__(self):
        if self.kind not in ("trp", "ue"):
            raise ValueError("kind must be 'trp' or 'ue' (aerial UEs are not modelled as sensing nodes)")
        self.position = np.asarray(self.position, dtype=float)
        self.velocity = np.asarray(self.velocity, dtype=float)


@dataclass
class SensingTarget:
    """A sensing target (or type-1 environment object).

    ``position`` is the ground point under a human, vehicle or AGV, and the
    centre of a UAV. ``kind`` is one of ``human``/``child`` (RCS model 1),
    ``human-2`` (model 2), ``uav-small``, ``uav-large``, ``vehicle``,
    ``vehicle-5`` (five scattering points), ``agv``, ``agv-5``. ``size`` is
    length x width x height (length along the heading). ``micro_velocity``
    (P x 3) adds micro motion per scattering point.
    """

    position: np.ndarray
    kind: str = "human"
    velocity: tuple = (0.0, 0.0, 0.0)
    orientation: tuple = (0.0, 0.0, 0.0)  # bearing, downtilt, slant [deg]
    size: tuple | None = None
    micro_velocity: np.ndarray | None = None

    def __post_init__(self):
        if self.kind not in TARGET_KINDS:
            raise ValueError(f"unknown target kind {self.kind!r}; choose from {sorted(TARGET_KINDS)}")
        self.position = np.asarray(self.position, dtype=float)
        self.velocity = np.asarray(self.velocity, dtype=float)
        if self.size is None:
            self.size = TARGET_KINDS[self.kind][3]

    @property
    def aerial(self) -> bool:
        return self.kind.startswith("uav")

    @property
    def rotation(self) -> np.ndarray:
        return rotation_matrix(*self.orientation)

    def scattering_points(self):
        """GCS positions (P, 3) and parameter-set index per point (``None`` = by bisector)."""
        L, W, H = self.size
        if self.kind in ("human", "child", "human-2"):
            loc, sets = [(0.0, 0.0, 1.5 if self.kind != "child" else 0.86 * H)], [None]
        elif self.aerial:
            loc, sets = [(0.0, 0.0, 0.0)], [None]
        elif self.kind.endswith("-5"):
            names = [s["name"].lower() for s in tables()["rcs_model2"][TARGET_KINDS[self.kind][1]]["sets"]]
            off = {"front": (L / 2, 0, H / 2), "left": (0, W / 2, H / 2), "right": (0, -W / 2, H / 2),
                   "back": (-L / 2, 0, H / 2), "roof": (0, 0, H)}
            loc, sets = [off[n] for n in names], list(range(len(names)))
        else:
            loc, sets = [(0.0, 0.0, H / 2)], [None]
        pos = self.position + np.asarray(loc) @ self.rotation.T
        return pos, sets

    def point_velocities(self, n):
        v = np.repeat(self.velocity[None], n, 0)
        if self.micro_velocity is not None:
            v = v + np.asarray(self.micro_velocity, dtype=float).reshape(n, 3)
        return v


@dataclass
class Wall:
    """Type-2 environment object (Clause 7.9.5.2): a vertical rectangle from
    ``start`` to ``end`` (x, y) spanning heights ``z`` = (bottom, top).
    ``material`` is a Table 7.6.8-1 name or a complex relative permittivity."""

    start: tuple
    end: tuple
    z: tuple = (0.0, 20.0)
    material: object = "concrete"

    def __post_init__(self):
        (x0, y0), (x1, y1) = self.start, self.end
        t = np.array([x1 - x0, y1 - y0], dtype=float)
        n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
        self.A, self.B = float(n[0]), float(n[1])
        self.D = self.A * x0 + self.B * y0
        self.xr = (min(x0, x1) - 1e-9, max(x0, x1) + 1e-9)
        self.yr = (min(y0, y1) - 1e-9, max(y0, y1) + 1e-9)

    def permittivity(self, fc):
        if isinstance(self.material, str):
            a, b, c, d = MATERIALS[self.material]
            f = fc / 1e9
            return a * f ** b - 1j * (c * f ** d) / (2 * np.pi * fc * EPS0)
        return complex(self.material)

    def side(self, p):
        return self.A * p[0] + self.B * p[1] - self.D

    def blocks(self, p, q) -> bool:
        """True if the segment p-q crosses the wall."""
        s1, s2 = self.side(p), self.side(q)
        if s1 * s2 >= 0:
            return False
        t = s1 / (s1 - s2)
        x = np.asarray(p) + t * (np.asarray(q) - np.asarray(p))
        return (self.xr[0] <= x[0] <= self.xr[1] and self.yr[0] <= x[1] <= self.yr[1]
                and self.z[0] <= x[2] <= self.z[1])

    def reflect(self, tx, rx, fc):
        """Specular ray tx -> wall -> rx (eqs. 7.9.5-2 .. 7.9.5-13) or ``None``."""
        tx, rx = np.asarray(tx, float), np.asarray(rx, float)
        s_t, s_r = self.side(tx), self.side(rx)
        if s_t * s_r <= 0:
            return None
        A, B, D = self.A, self.B, self.D
        k = 2 * (A * tx[0] + B * tx[1] - D) / (A * A + B * B)
        img = np.array([tx[0] - A * k, tx[1] - B * k, tx[2]])
        den = A * (rx[0] - img[0]) + B * (rx[1] - img[1])
        if abs(den) < 1e-12:
            return None
        t = (D - A * img[0] - B * img[1]) / den
        w = img + t * (rx - img)
        if not (self.xr[0] <= w[0] <= self.xr[1] and self.yr[0] <= w[1] <= self.yr[1]
                and self.z[0] <= w[2] <= self.z[1]):
            return None
        d_eo = float(np.linalg.norm(img - rx))
        v1, v2 = w - tx, rx - w
        th_d, ph_d = angles_of(v1)
        th_a, ph_a = angles_of(w - rx)
        n_pl = np.cross(v1, v2)
        e_td = np.array([np.cos(th_d) * np.cos(ph_d), np.cos(th_d) * np.sin(ph_d), -np.sin(th_d)])
        e_pd = np.array([-np.sin(ph_d), np.cos(ph_d), 0.0])
        e_ta = np.array([np.cos(th_a) * np.cos(ph_a), np.cos(th_a) * np.sin(ph_a), -np.sin(th_a)])
        e_pa = np.array([-np.sin(ph_a), np.cos(ph_a), 0.0])
        g1 = np.arctan2(-e_td @ n_pl, e_pd @ n_pl)
        g2 = np.arctan2(e_ta @ n_pl, -e_pa @ n_pl)
        # incidence angle to the wall normal (7.9.5-11); the normal is taken on the
        # side of the incoming ray so that |R| <= 1 as for the ground in 7.6-38/39
        cos_i = -abs((v1[0] * A + v1[1] * B) / (np.hypot(A, B) * np.linalg.norm(v1)))
        eps = self.permittivity(fc)
        q = np.sqrt(eps - (1 - cos_i ** 2) + 0j)
        r_par = (eps * cos_i + q) / (eps * cos_i - q)
        r_perp = (cos_i + q) / (cos_i - q)
        rot2 = np.array([[np.cos(g2), -np.sin(g2)], [np.sin(g2), np.cos(g2)]])
        rot1 = np.array([[np.cos(g1), np.sin(g1)], [-np.sin(g1), np.cos(g1)]])
        cpm = rot2 @ np.diag([r_par, -r_perp]) @ rot1
        return dict(point=w, d=d_eo, dep=v1 / np.linalg.norm(v1), arr=(w - rx) / np.linalg.norm(w - rx),
                    cpm=cpm)


# --------------------------------------------------------------------------- #
# Channel container
# --------------------------------------------------------------------------- #


@dataclass
class ISACChannel:
    """ISAC channel of one STX-SRX pair.

    ``coeff`` is ``(T, n_rx, n_tx, P)`` with absolute ``delays`` (P,) [s] and
    ``doppler`` (P,) [Hz]; ``component`` (P,) is the target index for target
    paths and -1 for background paths; ``point`` the scattering point (or the
    reference point for the monostatic background).
    """

    coeff: np.ndarray
    delays: np.ndarray
    doppler: np.ndarray
    component: np.ndarray
    point: np.ndarray
    times: np.ndarray
    fc: float
    mode: str
    info: dict = field(default_factory=dict)

    @property
    def n_paths(self):
        return self.coeff.shape[-1]

    def path_powers(self, snapshot: int = 0):
        """Power per path, summed over receive ports and averaged over transmit ports."""
        c = self.coeff[snapshot]
        return np.sum(np.abs(c) ** 2, axis=(0, 1)) / c.shape[1]

    def power_db(self, component=None, snapshot: int = 0):
        """Total power (coupling gain) in dB of all paths, of target ``k`` or of
        the background (``component=-1``)."""
        p = self.path_powers(snapshot)
        if component is not None:
            p = p[self.component == component]
        return float(10 * np.log10(np.sum(p) + 1e-300))

    def frequency_response(self, bandwidth: float, n_subcarriers: int, component=None):
        """Frequency response ``(T, F, n_rx, n_tx)`` with absolute delays (range
        information kept), optionally of one component only."""
        sel = slice(None) if component is None else (self.component == component)
        f = _backend.subcarrier_frequencies(bandwidth, n_subcarriers)
        return _backend.frequency_response(self.coeff[..., sel], self.delays[sel], f)

    def range_doppler(self, bandwidth: float, n_subcarriers: int, port=(0, 0), component=None):
        """Range-Doppler map (|IFFT over subcarriers, FFT over snapshots|^2).

        Returns ``(ranges [m], doppler [Hz], power [T, F] in dB)``; ranges are
        the bistatic range c * tau (monostatic: two-way)."""
        H = self.frequency_response(bandwidth, n_subcarriers, component)[..., port[0], port[1]]
        T = H.shape[0]
        win = np.hanning(n_subcarriers)[None] * (np.hanning(T)[:, None] if T > 1 else 1.0)
        rd = np.fft.fftshift(np.fft.fft(np.fft.ifft(H * win, axis=1), axis=0), axes=0)
        dt = self.times[1] - self.times[0] if T > 1 else 1.0
        dopp = np.fft.fftshift(np.fft.fftfreq(T, dt))
        rng = np.arange(n_subcarriers) / bandwidth * C
        return rng, dopp, 10 * np.log10(np.abs(rd) ** 2 + 1e-300)


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #


@dataclass
class _Rays:
    """Rays of one link, oriented in the propagation direction."""

    p: np.ndarray        # (R,) relative power (LOS K/(K+1), NLOS P_n/M/(K+1), EO ratio)
    t: np.ndarray        # (R,) one-way delay incl. propagation [s]
    dep: np.ndarray      # (R, 3) departure unit vectors at the source
    arr: np.ndarray      # (R, 3) arrival unit vectors at the destination (towards the source)
    cpm: np.ndarray      # (R, 2, 2)
    kind: np.ndarray     # (R,) 0 LOS, 1 stochastic NLOS, 2 type-2 EO
    loss_db: float       # PL - SF of the link
    pl_los_db: float = 0.0
    los: bool = False
    d3d: float = 0.0

    def append(self, other: dict):
        self.p = np.r_[self.p, other["p"]]
        self.t = np.r_[self.t, other["t"]]
        self.dep = np.vstack([self.dep, other["dep"][None]])
        self.arr = np.vstack([self.arr, other["arr"][None]])
        self.cpm = np.concatenate([self.cpm, other["cpm"][None]])
        self.kind = np.r_[self.kind, 2]


def _cpm_nlos(xpr, phases):
    ik = np.sqrt(1.0 / xpr)
    e = np.exp(1j * phases)
    return np.stack([np.stack([e[..., 0], ik * e[..., 1]], -1),
                     np.stack([ik * e[..., 2], e[..., 3]], -1)], -2)


class ISACSimulation:
    """Generate ISAC channels (TR 38.901 Clause 7.9) for a sensing scenario.

    Parameters
    ----------
    scenario: ``"UMa"``, ``"UMi"``, ``"RMa"``, ``"SMa"``, ``"InH"`` or an InF variant
        (e.g. ``"InF-SH"``); the communication scenario the sensing scenario
        is built on.
    fc: carrier frequency [Hz].
    seed: master seed.
    release: 38.901 table release for UMa/UMi/InH (19 default; the 3GPP ISAC
        calibration campaign R1-2509126 used the earlier tables, ``18``).
    coupling: ``"option2"`` (default; NLOS rays coupled one by one at random,
        paths 40 dB below the strongest dropped) or ``"option1"`` (every NLOS
        ray with every NLOS ray, 25 dB threshold) - Step 9 / 10.
    drop_db: override the path-dropping threshold.
    isd: inter-site distance for the TRP-TRP LOS rule of TR 38.858 (UMa:
        75 % LOS up to one ISD).
    walls: type-2 environment objects (:class:`Wall`).
    eo_los_blocking: LOS option 1 of Clause 7.9.5.2 (a wall that blocks the
        direct ray forces NLOS).
    mobile_scatterers: ``(p, v_scatt)`` of Clause 7.9.5.4 (share of moving
        clutter and its maximum speed in m/s) or ``None``.
    room: largest room/hall dimension for the 2L/c bound of the absolute
        delay in InH/InF (defaults 120 m for InH, the hall size for InF).
    background_drop: which steep rays of the monostatic background are left
        out in UMi, UMa, RMa and SMa (Clause 7.9.4.2 Step 4). ``"scenario"``
        (default): the rule up to V19.5.0, a limit per scenario, which is closer
        to the companies' calibration results. ``"height"``: the rule of
        V19.6.0, a limit from the height of the sensing node: 50 degrees from
        10 m, 80 from 25 m, 90 from 35 m, and none below 10 m, as for a UE.
    """

    def __init__(self, scenario="UMa", fc: float = 6e9, seed: int | None = None,
                 release: int | None = None, coupling: str = "option2", drop_db=None,
                 isd: float | None = None, walls=(), eo_los_blocking: bool = True,
                 mobile_scatterers=None, room: float | None = None, background_drop: str = "scenario"):
        if background_drop not in ("scenario", "height"):
            raise ValueError("background_drop must be 'scenario' or 'height'")
        self.background_drop = background_drop
        self.base = get_scenario(scenario, release)
        self.name = self.base.name
        if not isinstance(self.base, (UMa, UMi, RMa, InH, InF)):
            raise ValueError("ISAC is available for UMa, UMi, RMa, SMa, InH and InF")
        self.release = release
        self.fc = float(fc)
        self.lam = wavelength(self.fc)
        if coupling not in ("option1", "option2"):
            raise ValueError("coupling must be 'option1' or 'option2'")
        self.coupling = coupling
        self.drop_db = (40.0 if coupling == "option2" else 25.0) if drop_db is None else abs(drop_db)
        self.isd = isd
        self.walls = list(walls)
        self.eo_los_blocking = eo_los_blocking
        self.mobile_scatterers = mobile_scatterers
        if room is None:
            room = 120.0 if isinstance(self.base, InH) else (
                max(self.base.hall) if isinstance(self.base, InF) else None)
        self.room = room
        self.rng = np.random.default_rng(seed)
        self.cache = None
        self._aerial = None
        self._ue_aerial = None
        ad = tables()["absolute_delay"]
        key = self.name if self.name in ad else self.name.split("-")[0]
        self.abs_delay = ad[key]

    @property
    def fc_ghz(self):
        return self.fc / 1e9

    # ------------------------------------------------------------------ #
    def _model(self, kind_a: str, kind_b: str):
        """Reference link model for a link between ``kind_a`` and ``kind_b``
        (``'trp'``/``'ue'``; targets count as terrestrial UEs). Returns
        (scenario, bs_is_a, mods)."""
        if kind_b == "uav" and kind_a == "ue":  # Case 7: UMi-AV with the UE as the TRP
            if self._ue_aerial is None:
                from .scenarios.tr36777 import UEAerial, aerial_scenario
                aerial_scenario(self.base)  # raises where no aerial model exists
                self._ue_aerial = UEAerial(getattr(self.base, "release", 19), self.name)
            return self._ue_aerial, True, {"abs_delay": "UMi"}
        if kind_b == "uav":  # Table 7.9.3-2 TRP-UAV link: TR 36.777 B.1.3
            if self._aerial is None:
                from .scenarios.tr36777 import aerial_scenario
                self._aerial = aerial_scenario(self.base)
            return self._aerial, True, {}
        if kind_a == "ue" and kind_b == "trp":
            sc, _, mods = self._model("trp", "ue")
            return sc, False, mods
        if kind_a == "trp" and kind_b == "ue":
            return self.base, True, {}
        if kind_a == "trp":  # Case 1: TRP-TRP, TR 38.858 A.3 / 38.901 note 1
            return self.base, True, {"arrival_from_departure": True, "zod_offset": 0.0,
                                     "trp_trp": True}
        # Case 5: UE-UE (TR 38.858 A.3 option 2: UMi street canyon outdoors)
        rel = getattr(self.base, "release", 19)
        sc = UMi(rel) if isinstance(self.base, (UMa, UMi)) else self.base
        return sc, True, {"departure_from_arrival": True}

    def _params(self, sc, mods, state, d2d, h_ut, h_bs):
        p = sc.params(state, min(self.fc_ghz, 100.0), d2d, h_ut, h_bs)
        mu, sg = dict(p.mu), dict(p.sigma)
        rep = {}
        if mods.get("arrival_from_departure"):
            mu["ASA"], sg["ASA"], mu["ZSA"], sg["ZSA"] = mu["ASD"], sg["ASD"], mu["ZSD"], sg["ZSD"]
            rep.update(c_asa=p.c_asd, c_zsa=3.0 / 8.0 * 10 ** mu["ZSD"])
        if mods.get("departure_from_arrival"):
            mu["ASD"], sg["ASD"], mu["ZSD"], sg["ZSD"] = mu["ASA"], sg["ASA"], mu["ZSA"], sg["ZSA"]
            rep.update(c_asd=p.c_asa)
        if "zod_offset" in mods:
            rep["zod_offset"] = mods["zod_offset"]
        return dataclasses.replace(p, mu=mu, sigma=sg, **rep)

    def _draw(self, sc, mods, bs, ut, force_nlos=False, target_ut=False, blocked=False,
              clusters=True):
        """One 38.901 link from ``bs`` (BS side) to ``ut`` positions. With
        :attr:`cache` set (a dict), the large-scale draw of a link is kept and
        reused (e.g. to select sensing pairs before the fast fading)."""
        key = None
        if self.cache is not None:
            key = (tuple(np.round(bs, 3)), tuple(np.round(ut, 3)), sc.name, force_nlos,
                   tuple(sorted(mods)))
            hit = self.cache.get(key)
            if hit is not None:
                if clusters and hit["clusters"] is None:
                    hit["clusters"] = generate_clusters(hit["params"], hit["lsp"], hit["los"], hit["la"],
                                                        False, self.rng)
                return hit
        out = self._draw_new(sc, mods, bs, ut, force_nlos, target_ut, blocked, clusters)
        if key is not None:
            self.cache[key] = out
        return out

    def _draw_new(self, sc, mods, bs, ut, force_nlos, target_ut, blocked, clusters):
        rng = self.rng
        v = ut - bs
        d2d = max(float(np.hypot(v[0], v[1])), 1e-3)
        d3d = max(float(np.linalg.norm(v)), 1e-3)
        h_bs, h_ut = float(bs[2]), float(ut[2])
        if force_nlos or blocked:
            los = False
        else:
            if mods.get("trp_trp") and isinstance(sc, UMa) and self.isd and d2d <= self.isd:
                p_los = 0.75
            else:
                p_los = float(sc.los_probability(d2d, h_ut, h_bs=h_bs))
            los = bool(rng.random() < p_los)
        state = "LOS" if los else "NLOS"
        p = self._params(sc, mods, state, d2d, h_ut, h_bs)
        x = psd_sqrt(p.corr) @ rng.standard_normal(len(LSP_NAMES))
        lsp = {}
        for i, n in enumerate(LSP_NAMES[2:], start=2):
            val = 10 ** (p.mu[n] + p.sigma[n] * x[i])
            lsp[n] = min(val, 104.0) if n in ("ASD", "ASA") else (min(val, 52.0) if n[0] == "Z" else val)
        lsp["K"] = p.mu["K"] + p.sigma["K"] * x[1] if los else -np.inf
        kw = {}
        if target_ut and isinstance(sc, (UMa, UMi)):
            kw["h_bp"] = 1.5
        u_env = rng.random(2)
        pl, sf_sig = sc.pathloss(d2d, d3d, h_bs, h_ut, self.fc_ghz, los, u_env=u_env, **kw)
        pl_los, _ = sc.pathloss(d2d, d3d, h_bs, h_ut, self.fc_ghz, True, u_env=u_env, **kw)
        sf = float(sf_sig) * x[0]
        th = np.arccos(np.clip(v[2] / d3d, -1, 1))
        ph = np.arctan2(v[1], v[0])
        la = dict(aod=np.rad2deg(ph), zod=np.rad2deg(th), aoa=np.rad2deg(ph) + 180.0,
                  zoa=180.0 - np.rad2deg(th))
        cl = generate_clusters(p, lsp, los, la, False, rng) if clusters else None
        return dict(los=los, pl=float(pl), pl_los=float(pl_los), sf=sf, d3d=d3d, la=la,
                    clusters=cl, lsp=lsp, params=p)

    def _rays(self, link, forward: bool, delta_tau: float, nlos_tau_always: bool) -> _Rays:
        """Rays of a drawn link; ``forward`` = BS side is the source."""
        cl = link["clusters"]
        k = cl.k_factor
        n, m = cl.aod.shape
        p = (cl.powers[:, None] / m / (k + 1) * np.ones((1, m))).ravel()
        bs_dir = unit_vector(np.deg2rad(cl.zod), np.deg2rad(cl.aod)).reshape(-1, 3)
        ut_dir = unit_vector(np.deg2rad(cl.zoa), np.deg2rad(cl.aoa)).reshape(-1, 3)
        cpm = _cpm_nlos(cl.xpr, cl.phases).reshape(-1, 2, 2)
        dt = delta_tau if (nlos_tau_always or not link["los"]) else 0.0
        if self.room is not None:
            dt = min(dt, 2 * self.room / C)
        t = cl.ray_delays.ravel() + link["d3d"] / C + dt
        kind = np.ones(p.size, int)
        if link["los"]:
            la = link["la"]
            p = np.r_[k / (k + 1), p]
            t = np.r_[link["d3d"] / C, t]
            bs_dir = np.vstack([unit_vector(np.deg2rad(la["zod"]), np.deg2rad(la["aod"]))[None], bs_dir])
            ut_dir = np.vstack([unit_vector(np.deg2rad(la["zoa"]), np.deg2rad(la["aoa"]))[None], ut_dir])
            cpm = np.concatenate([np.diag([1.0 + 0j, -1.0])[None], cpm])
            kind = np.r_[0, kind]
        if not forward:
            bs_dir, ut_dir = ut_dir, bs_dir
            cpm = np.swapaxes(cpm, -1, -2)
        return _Rays(p=p, t=t, dep=bs_dir, arr=ut_dir, cpm=cpm, kind=kind,
                     loss_db=link["pl"] - link["sf"], pl_los_db=link["pl_los"], los=link["los"],
                     d3d=link["d3d"])

    def _delta_tau(self, key: str | None = None):
        a = tables()["absolute_delay"][key] if key else self.abs_delay
        return 10 ** (a["mu_lg"] + a["sigma_lg"] * self.rng.standard_normal())

    def _add_walls(self, rays: _Rays, src, dst):
        for w in self.walls:
            r = w.reflect(src, dst, self.fc)
            if r is None:
                continue
            g = (rays.d3d / r["d"]) ** 2
            if not rays.los:
                g *= 10 ** ((rays.loss_db - rays.pl_los_db) / 10)  # PL - PL_LOS (SF kept)
            rays.append(dict(p=g, t=r["d"] / C, dep=r["dep"], arr=r["arr"], cpm=r["cpm"]))

    def _blocked(self, a, b):
        return self.eo_los_blocking and any(w.blocks(a, b) for w in self.walls)

    def _mobile(self, kind):
        if self.mobile_scatterers is None:
            return np.zeros(kind.size)
        pm, vs = self.mobile_scatterers
        alpha = (self.rng.random(kind.size) < pm) & (kind == 1)
        return 2 * alpha * self.rng.uniform(-vs, vs, kind.size) / self.lam

    # ------------------------------------------------------------------ #
    def _target_paths(self, stx, srx, target, k, mono):
        rng = self.rng
        pos, sets = target.scattering_points()
        vel = target.point_velocities(len(pos))
        R = target.rotation
        _, _, xpr_cls, _ = TARGET_KINDS[target.kind]
        xpr = tables()["xpr"][xpr_cls]
        sm = sigma_m_dbsm(target.kind)
        ss = sigma_s_std_db(target.kind)
        mu_s = -np.log(10) / 20 * ss ** 2
        cap = 10 ** ((mu_s + 3 * ss) / 10)
        out = []
        for ip, (sp, set_i, v_sp) in enumerate(zip(pos, sets, vel)):
            sc, bs_a, mods = self._model(stx.kind, "uav" if target.aerial else "ue")
            l_tx = self._draw(sc, mods, stx.position, sp, target_ut=True,
                              blocked=self._blocked(stx.position, sp))
            dt_tx = self._delta_tau(mods.get("abs_delay"))
            tx = self._rays(l_tx, True, dt_tx, True)
            self._add_walls(tx, stx.position, sp)
            if mono:
                rx = _Rays(p=tx.p, t=tx.t, dep=tx.arr, arr=tx.dep, cpm=np.swapaxes(tx.cpm, -1, -2),
                           kind=tx.kind, loss_db=tx.loss_db, los=tx.los, d3d=tx.d3d)
            else:
                sc2, _, mods2 = self._model(srx.kind, "uav" if target.aerial else "ue")
                l_rx = self._draw(sc2, mods2, srx.position, sp, target_ut=True,
                                  blocked=self._blocked(srx.position, sp))
                rx = self._rays(l_rx, False, self._delta_tau(mods2.get("abs_delay")), True)
                self._add_walls(rx, sp, srx.position)
            # Step 9: couple rays at the scattering point
            it, jr = self._couple(tx.kind, rx.kind, mono)
            # Step 10: RCS and path power
            d_in = tx.arr[it] @ R  # to target LCS (R^T d)
            d_out = rx.dep[jr] @ R
            smd = rcs_db(target.kind, d_in, d_out, set_i)
            sig_d = 10 ** ((smd - sm) / 10)
            key = np.minimum(it, jr) * 100000 + np.maximum(it, jr) if mono else np.arange(it.size)
            uk, inv = np.unique(key, return_inverse=True)
            sig_s = np.minimum(10 ** ((mu_s + ss * rng.standard_normal(uk.size)) / 10), cap)[inv]
            pw = sig_d * sig_s * rx.p[jr] * tx.p[it]
            keep = (pw >= pw.max() * 10 ** (-self.drop_db / 10)) | ((tx.kind[it] == 0) & (rx.kind[jr] == 0))
            it, jr, pw, key = it[keep], jr[keep], pw[keep], key[keep]
            uk, inv = np.unique(key, return_inverse=True)
            # Step 12-13: target XPR and phases (reciprocal for monostatic)
            kap = 10 ** ((xpr["mu"] + xpr["sigma"] * rng.standard_normal(uk.size)) / 10)[inv]
            phs = rng.uniform(-np.pi, np.pi, (uk.size, 4))[inv]
            if mono:  # reverse path: transposed CPM; a path that returns on its own ray: symmetric
                swap = it > jr
                phs[swap] = phs[swap][:, [0, 2, 1, 3]]
                same = it == jr
                phs[same, 2] = phs[same, 1]
            cpm_t = _cpm_nlos(kap, phs)
            comb = rx.cpm[jr] @ cpm_t @ tx.cpm[it]
            nrm = np.sqrt((np.abs(comb[:, 0, 0]) ** 2 + np.abs(comb[:, 1, 1]) ** 2) / 2)
            comb = comb / np.maximum(nrm, 1e-12)[:, None, None]
            # Step 11: delay; Doppler (7.9.4-5 / 7.9.5-14)
            tau = tx.t[it] + rx.t[jr]
            fd = ((rx.arr[jr] @ srx.velocity + rx.dep[jr] @ v_sp)
                  + (tx.dep[it] @ stx.velocity + tx.arr[it] @ v_sp)) / self.lam
            fd = fd + self._mobile(tx.kind)[it] / 2 + self._mobile(rx.kind)[jr] / 2
            # Step 15: path loss, shadowing, sigma_M
            amp = 10 ** (-(tx.loss_db + rx.loss_db) / 20) * np.sqrt(4 * np.pi * 10 ** (sm / 10) / self.lam ** 2)
            out.append(dict(p=pw * amp ** 2, dep=tx.dep[it], arr=rx.arr[jr], cpm=comb, tau=tau, fd=fd,
                            comp=np.full(it.size, k), point=np.full(it.size, ip),
                            ls=dict(loss_tx=tx.loss_db, loss_rx=rx.loss_db, los_tx=tx.los,
                                    los_rx=rx.los, sigma_m_db=sm)))
        return out

    def _couple(self, kt, kr, mono):
        rng = self.rng
        nt = np.flatnonzero(kt == 1)
        nr = np.flatnonzero(kr == 1)
        st = np.flatnonzero(kt != 1)  # LOS and EO rays couple with everything
        sr = np.flatnonzero(kr != 1)
        ii, jj = [], []
        for a in st:
            ii.append(np.full(kr.size, a))
            jj.append(np.arange(kr.size))
        for b in sr:
            ii.append(nt)
            jj.append(np.full(nt.size, b))
        if self.coupling == "option1":
            ii.append(np.repeat(nt, nr.size))
            jj.append(np.tile(nr, nt.size))
        elif mono:  # random involution: the reverse of every path exists (reciprocity)
            perm = rng.permutation(nt)
            h = nt.size // 2
            a, b = perm[:h], perm[h:2 * h]
            ii.append(np.r_[a, b, perm[2 * h:]])
            jj.append(np.r_[b, a, perm[2 * h:]])
        else:
            m = min(nt.size, nr.size)
            ii.append(rng.permutation(nt)[:m])
            jj.append(rng.permutation(nr)[:m])
        return np.concatenate(ii).astype(int), np.concatenate(jj).astype(int)

    # ------------------------------------------------------------------ #
    def _background(self, stx, srx, mono):
        if not mono:
            sc, bs_is_tx, mods = self._model(stx.kind, srx.kind)
            bs, ut = (stx, srx) if bs_is_tx else (srx, stx)
            link = self._draw(sc, mods, bs.position, ut.position,
                              blocked=self._blocked(stx.position, srx.position))
            r = self._rays(link, bs_is_tx, self._delta_tau(), False)
            self._add_walls(r, stx.position, srx.position)
            extra = np.where(r.kind == 0, np.exp(-2j * np.pi * r.d3d / self.lam), 1.0)
            fd = (r.arr @ srx.velocity + r.dep @ stx.velocity) / self.lam + self._mobile(r.kind)
            return [dict(p=r.p * 10 ** (-r.loss_db / 10), dep=r.dep, arr=r.arr, cpm=r.cpm, tau=r.t, fd=fd,
                         comp=np.full(r.p.size, -1), point=np.zeros(r.p.size, int), extra=extra,
                         ls=dict(loss=r.loss_db, los=r.los))]
        # monostatic: three reference points (Sec. 7.9.4.2 Steps 2-5)
        key = self.name.split("-")[0] if self.name.startswith("InF") else self.name
        rural = isinstance(self.base, SMa)   # draft TR 38.760-1 A.9: the background of RMa-AV
        key = "RMa" if rural else key
        base = RMa() if rural else self.base
        tab = tables()["background_trp_mono" if stx.kind == "trp" else "background_ut_mono"][key]
        rng = self.rng
        d = rng.gamma(tab["alpha_d"], 1 / tab["beta_d"], 3) + tab["c_d"]
        h = rng.gamma(tab["alpha_h"], 1 / tab["beta_h"], 3) + tab["c_h"]
        phi0 = rng.uniform(-np.pi, np.pi)
        d0 = np.hypot(tab["c_d"], tab["c_h"] - stx.position[2])
        out = []
        for r_i in range(3):
            ph = phi0 + r_i * 2 * np.pi / 3
            rp = np.array([stx.position[0] + d[r_i] * np.cos(ph),
                           stx.position[1] + d[r_i] * np.sin(ph), h[r_i]])
            sc, mods = base, {}
            if stx.kind == "trp":
                link = self._draw(sc, mods, stx.position, rp, force_nlos=True)
                ang = link["clusters"].zod, link["clusters"].aod
            else:  # the RP acts as a TRP; ZOD offset 0 (note to Step 4)
                mods = dict(zod_offset=0.0)
                link = self._draw(sc, mods, rp, stx.position, force_nlos=True)
                ang = link["clusters"].zoa, link["clusters"].aoa
            cl = link["clusters"]
            n, m = cl.aod.shape
            p = (cl.powers[:, None] / m * np.ones((1, m))).ravel()
            zen, az = ang[0].ravel(), ang[1].ravel()
            keep = zen >= _bg_zoa_min(sc.name, float(stx.position[2]), self.background_drop)
            dirs = unit_vector(np.deg2rad(zen), np.deg2rad(az))
            cpm = _cpm_nlos(cl.xpr, cl.phases).reshape(-1, 2, 2)
            dtau = self._delta_tau("RMa" if rural else None)
            if self.room is not None:
                dtau = min(dtau, 2 * self.room / C)
            tau = cl.ray_delays.ravel() + max((link["d3d"] - d0) / C, 0.0) + dtau
            loss = link["pl"] - link["sf"]
            kind = np.ones(p.size, int)
            fd = 2 * dirs @ stx.velocity / self.lam + self._mobile(kind)
            out.append(dict(p=(p * 10 ** (-loss / 10))[keep], dep=dirs[keep], arr=dirs[keep], cpm=cpm[keep],
                            tau=tau[keep], fd=fd[keep], comp=np.full(int(keep.sum()), -1),
                            point=np.full(int(keep.sum()), r_i),
                            ls=dict(loss=loss, rp=rp, n_rays=int(keep.sum()))))
        return out

    # ------------------------------------------------------------------ #
    def run(self, stx: SensingNode, srx: SensingNode | None = None, targets=(),
            times=None, background: bool = True) -> ISACChannel:
        """ISAC channel from ``stx`` to ``srx`` (``None`` or the same node:
        monostatic) with the given targets at the given ``times`` [s]."""
        mono = srx is None or srx is stx
        srx = stx if srx is None else srx
        mode = ("TRP" if stx.kind == "trp" else "UE") + ("-mono" if mono else
                                                          f"-{'TRP' if srx.kind == 'trp' else 'UE'}")
        times = np.zeros(1) if times is None else np.asarray(times, dtype=float)
        parts = []
        for k, tg in enumerate(targets):
            parts += self._target_paths(stx, srx, tg, k, mono)
        if background:
            parts += self._background(stx, srx, mono)
        if not parts:
            raise ValueError("nothing to simulate: give targets or background=True")
        cat = {key: np.concatenate([p[key] for p in parts]) for key in ("p", "tau", "fd", "comp", "point")}
        dep = np.concatenate([p["dep"] for p in parts])
        arr = np.concatenate([p["arr"] for p in parts])
        cpm = np.concatenate([p["cpm"] for p in parts])
        extra = np.concatenate([p.get("extra", np.ones(p["p"].size)) for p in parts])
        coeff = self._coefficients(stx, srx, cat["p"], dep, arr, cpm, cat["fd"], extra, times)
        info = dict(links=[p["ls"] for p in parts], dep=dep, arr=arr)
        return ISACChannel(coeff=coeff, delays=cat["tau"], doppler=cat["fd"], component=cat["comp"],
                           point=cat["point"], times=times, fc=self.fc, mode=mode, info=info)

    def _coefficients(self, stx, srx, p, dep, arr, cpm, fd, extra, times):
        k0 = 2 * np.pi / self.lam
        ta = stx.array.with_fc(self.fc)
        ra = srx.array.with_fc(self.fc)
        ft_t, ft_p = ta.field_gcs(dep, stx.orientation)          # (P, S)
        fr_t, fr_p = ra.field_gcs(arr, srx.orientation)          # (P, U)
        ph_t = np.exp(1j * k0 * dep @ ta.positions_gcs(stx.orientation).T)
        ph_r = np.exp(1j * k0 * arr @ ra.positions_gcs(srx.orientation).T)
        a_t = cpm[:, 0, 0, None] * ft_t + cpm[:, 0, 1, None] * ft_p   # theta part at RX
        a_p = cpm[:, 1, 0, None] * ft_t + cpm[:, 1, 1, None] * ft_p
        h = (fr_t[:, :, None] * a_t[:, None, :] + fr_p[:, :, None] * a_p[:, None, :])
        h = h * ph_r[:, :, None] * ph_t[:, None, :] * (np.sqrt(p) * extra)[:, None, None]  # (P, U, S)
        rot = np.exp(2j * np.pi * fd[None, :] * times[:, None])                            # (T, P)
        coeff = np.einsum("pus,tp->tusp", h, rot)
        Wt, Wr = ta.port_weights(), ra.port_weights()
        if Wt is not None:
            coeff = np.einsum("tusp,sb->tubp", coeff, Wt)
        if Wr is not None:
            coeff = np.einsum("tusp,ua->tasp", coeff, Wr)
        return coeff


def target_coupling_loss_db(pl_tx, pl_rx, sf_tx, sf_rx, fc, sigma_m_db):
    """Large-scale coupling loss of a target channel (Table 7.9.6.1-1 row
    "Coupling loss for target channel"); ``sf`` are shadowing gains."""
    return pl_tx + pl_rx + 10 * np.log10(C ** 2 / (4 * np.pi * fc ** 2)) - sigma_m_db - sf_tx - sf_rx
