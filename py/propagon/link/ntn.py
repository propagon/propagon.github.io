"""Non-terrestrial links (Link 3.0 module 4): satellite PUSCH, pre-compensation and TS 38.108.

A satellite link differs from a terrestrial one in three ways that reach the physical layer:
the satellite moves at about 7.5 km/s (low Earth orbit), so the Doppler shift is tens of kHz
and changes by hundreds of Hz per second; the path is hundreds to thousands of km long, so the
round trip takes milliseconds (LEO) to half a second (GEO); and the link budget is tight, so
transport blocks are repeated over several slots.  NR handles the first two at the user
equipment, which knows its own position (GNSS) and the satellite's (ephemeris) and
pre-compensates the Doppler shift and the delay of the service link (TS 38.300 16.14); the
satellite access node then sees a residual frequency error and a residual Doppler spread.

* **TS 38.108 PUSCH requirements** (:func:`pusch_requirements`, :func:`frc`,
  :func:`ntn_channel`, :func:`run`, :func:`validate`): the conducted performance requirements of
  a satellite access node (SAN) in FR1-NTN, clause 8.2 of TS 38.108 V20.0.0 (extracted by
  ``tools/extract_38108_pusch_tables.py`` into ``data/ts38108_pusch.json``): PUSCH with HARQ
  (8.2.1, 70 % of the maximum throughput), PUSCH repetition type A over two slots (8.2.4,
  residual BLER 1 %) and PUSCH with DM-RS bundling over four or eight slots (8.2.5, 70 %), on
  the NTN-TDLA100-200 and NTN-TDLC5-200 channels of Annex D.  They run on the HARQ simulator
  of :mod:`propagon.link.conformance`, with slot aggregation and joint estimation over the
  bundle (:func:`~propagon.link.estimate_bundle`).
* **The service link along a pass** (:func:`service_link`): delay, Doppler shift and Doppler
  rate of a satellite on a circular orbit over a user, from :func:`propagon.ntn.satellite_pass`.
* **Pre-compensation** (:func:`precompensate`): what the user equipment's GNSS and ephemeris
  errors, its update interval and its own motion leave of the Doppler shift and the delay.
* **HARQ over a long round trip** (:func:`harq_round_trip`): the round-trip time, the HARQ
  processes a continuous transmission needs, and the share of slots a user can fill with 16 or
  32 processes (or with HARQ feedback disabled).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .conformance import (
    FRC,
    ThroughputResult,
    ValidationResult,
    _frc,
    _merge,
    pusch_slot,
    run_harq,
)

_DATA = Path(__file__).parent / "data" / "ts38108_pusch.json"
SPEED_OF_LIGHT = 299_792_458.0
#: test parameter of TS 38.108 Tables 8.2.1.1-1, 8.2.4.1-1 and 8.2.5.1-1
MAX_TRANSMISSIONS = 4


@lru_cache(maxsize=1)
def tables() -> dict:
    """The extracted TS 38.108 tables (requirements, FRCs, delay profiles, channels, N_RB)."""
    with open(_DATA, encoding="utf-8") as f:
        return json.load(f)


def frc(name: str) -> FRC:
    """The FR1-NTN PUSCH FRC ``name`` of TS 38.108 Annex A (e.g. ``"G-FR1-NTN-A3-1"``)."""
    ds = tables()["frc"].get(name)
    if not ds:
        raise KeyError(f"no FRC {name}")
    return _frc(ds[0], name)


def frcs() -> list[FRC]:
    """Every FR1-NTN PUSCH FRC with transform precoding disabled (Tables A.3-1, A.3-3, A.3A-1)."""
    return [_frc(d, n) for n, ds in tables()["frc"].items() for d in ds]


def _parameter(clause: str, name: str) -> str:
    for _, p, v in tables()["test_parameters"][clause]:
        if p == name:
            return v
    raise KeyError(f"{name} is not a test parameter of clause {clause}")


def _aggregation(clause: str, scs_khz: int) -> int:
    """PUSCH aggregation factor of the clause's test parameters ("n2", "n4 for 15kHz n8 for 30kHz")."""
    try:
        v = _parameter(clause, "PUSCH aggregation factor")
    except KeyError:
        return 1
    for n, s in re.findall(r"n(\d+)(?:\s*for\s*(\d+)\s*kHz)?", v):
        if not s or int(s) == int(scs_khz):
            return int(n)
    raise ValueError(f"no aggregation factor for {scs_khz} kHz in clause {clause}: {v!r}")


def _rv_sequence(clause: str, aggregation: int) -> tuple:
    """The RV of every transmission occasion: the table's sequence, or with slot aggregation the
    effective sequence of the table's note ("The effective RV sequence is {0, 2, 3, 1} with slot
    aggregation")."""
    if aggregation > 1:
        for g, _, v in tables()["test_parameters"][clause]:
            m = re.search(r"effective RV sequence is \{([0-9, ]+)\}", v) if g == "note" else None
            if m:
                return tuple(int(x) for x in m.group(1).split(","))
        raise ValueError(f"clause {clause} has slot aggregation but no effective RV sequence")
    v = _parameter(clause, "RV sequence")
    return tuple(int(x) for x in re.findall(r"\d+", v.split("[")[0]))


@dataclass(frozen=True)
class NTNRequirement:
    """One row of TS 38.108 Tables 8.2.1.2-1 to -4, 8.2.4.2-1 to -4 or 8.2.5.2-1 to -4."""

    table: str
    clause: str
    kind: str                       # "throughput", "repetition" or "bundling"
    mapping: str
    bandwidth_mhz: int
    scs_khz: int
    carrier_n_rb: int
    n_tx: int
    n_rx: int
    channel: str
    correlation: str
    frc: FRC
    additional_position: int
    snr_db: float
    fraction: int | None = None     # % of the maximum throughput (8.2.1, 8.2.5)
    target_bler: float | None = None   # residual BLER (8.2.4)
    aggregation: int = 1
    bundling: bool = False
    rv_sequence: tuple = (0, 2, 3, 1)

    @property
    def label(self) -> str:
        what = {"throughput": "PUSCH", "repetition": f"repetition x{self.aggregation}",
                "bundling": f"DM-RS bundling x{self.aggregation}"}[self.kind]
        return (f"{what}, {self.n_tx}Tx {self.n_rx}Rx {self.channel}, {self.frc.modulation} "
                f"{self.frc.code_rate_1024:g}/1024, {self.frc.n_rb} RB, type {self.mapping}, "
                f"{self.bandwidth_mhz} MHz {self.scs_khz} kHz")

    @property
    def target(self) -> str:
        return (f"{self.fraction} % throughput" if self.fraction is not None
                else f"{100 * self.target_bler:g} % residual BLER")

    def as_dict(self) -> dict:
        return {"table": self.table, "clause": self.clause, "kind": self.kind, "mapping": self.mapping,
                "bandwidth_mhz": self.bandwidth_mhz, "scs_khz": self.scs_khz, "n_tx": self.n_tx,
                "n_rx": self.n_rx, "channel": self.channel, "frc": self.frc.name, "frc_table": self.frc.table,
                "n_rb": self.frc.n_rb, "modulation": self.frc.modulation,
                "code_rate_1024": self.frc.code_rate_1024, "tbs": self.frc.payload, "snr_db": self.snr_db,
                "fraction": self.fraction, "target_bler": self.target_bler, "aggregation": self.aggregation,
                "bundling": self.bundling, "label": self.label}


def pusch_requirements(table: str | None = None, **match) -> list[NTNRequirement]:
    """The FR1-NTN PUSCH requirements of TS 38.108 clauses 8.2.1, 8.2.4 and 8.2.5, optionally only
    ``table`` (``"8.2.4.2-1"``) and rows whose fields equal ``match`` (``kind="bundling"``,
    ``n_rx=2``, ``channel="NTN-TDLC5-200"``, ``mapping="B"``, ``frc="G-FR1-NTN-A3-1"`` ...)."""
    out = []
    for r in tables()["requirements"]:
        if table is not None and r["table"] != table:
            continue
        if any(r.get(k) != v for k, v in match.items()):
            continue
        agg = _aggregation(r["clause"], r["scs_khz"])
        out.append(NTNRequirement(
            table=r["table"], clause=r["clause"], kind=r["kind"], mapping=r["mapping"],
            bandwidth_mhz=r["bandwidth_mhz"], scs_khz=r["scs_khz"], carrier_n_rb=r["carrier_n_rb"],
            n_tx=r["n_tx"], n_rx=r["n_rx"], channel=r["channel"], correlation=r["correlation"],
            frc=frc(r["frc"]), additional_position=r["additional_position"], snr_db=float(r["snr_db"]),
            fraction=r.get("fraction"), target_bler=r.get("target_bler"), aggregation=agg,
            bundling=r["kind"] == "bundling", rv_sequence=_rv_sequence(r["clause"], agg)))
    return out


def ntn_profile(name: str = "NTN-TDLA100"):
    """A TS 38.108 Table D.2.1.1-2 / -3 delay profile as a :class:`propagon.cdl.TDL` with its absolute
    delays; NTN-TDLC5 has a line-of-sight tap (specular part at delay 0, as TR 38.901's TDL-D)."""
    from ..cdl import TDL

    p = tables()["delay_profiles"][name]
    ds = float(p["ds_ns"]) * 1e-9
    d = np.array([t["delay_ns"] for t in p["taps"]], float) * 1e-9
    return TDL(delays=d / ds, powers_db=[t["power_db"] for t in p["taps"]],
               los=[t["fading"] == "LOS" for t in p["taps"]], delay_spread=ds, name=name)


def ntn_channel(name: str = "NTN-TDLA100-200"):
    """``(TDL, maximum Doppler in Hz)`` of a Table D.2.2-1 combination such as ``"NTN-TDLC5-200"``.

    The Rayleigh parts have the classical Doppler spectrum; TS 38.108 does not give the Doppler
    of NTN-TDLC5's line-of-sight part, which Propagon takes from TR 38.901 7.7.2 (0.7 f_D)."""
    c = tables()["channels"][name]
    tdl = ntn_profile(c["profile"])
    tdl.name = name
    return tdl, float(c["max_doppler_hz"])


def run(req: NTNRequirement, snr_db, n_tb: int = 100, rng=None, **kw) -> ThroughputResult:
    """Throughput and residual BLER of one requirement's PUSCH at ``snr_db`` (per RE of the
    allocation): :func:`~propagon.link.conformance.run_harq` with the FRC, the channel, the
    aggregation factor, the RV sequence and (8.2.5) DM-RS bundling of the requirement."""
    car, ch = pusch_slot(req.frc, mapping=req.mapping)
    args = {"channel": ntn_channel(req.channel), "n_rx": req.n_rx, "rng": rng, "max_transmissions": MAX_TRANSMISSIONS,
                "rv_sequence": req.rv_sequence, "aggregation": req.aggregation, "bundling": req.bundling}
    args.update(kw)
    res = run_harq(car, ch, req.frc.qm, req.frc.rate, snr_db, n_tb=n_tb, **args)
    res.settings["channel"] = req.channel
    return res


def snr_at_bler(res: ThroughputResult, target: float) -> float:
    """SNR (dB) where the residual BLER first falls to ``target``, interpolated on log BLER (the
    BLER at the next SNR is floored at a tenth of a block); -inf if already there at the lowest
    SNR, nan if never."""
    b, s = res.residual_bler, res.snr_db
    floor = 0.1 / max(res.n_tb, 1)
    for i in range(b.size):
        if b[i] <= target:
            if i == 0:
                return -np.inf
            lo, hi = np.log10(max(b[i - 1], floor)), np.log10(max(b[i], floor))
            return float(s[i - 1] + (s[i] - s[i - 1]) * (lo - np.log10(target)) / (lo - hi))
    return float("nan")


@dataclass
class NTNValidation(ValidationResult):
    """A :class:`~propagon.link.conformance.ValidationResult` for a TS 38.108 requirement:
    ``throughput_at_requirement`` holds the residual BLER for the repetition requirements."""

    metric: str = "throughput"

    def as_dict(self) -> dict:
        d = super().as_dict()
        d["metric"] = self.metric
        return d


def validate(req: NTNRequirement, n_tb: int = 100, snr_db=None, coarse_tb: int | None = None, rng=None,
             **kw) -> NTNValidation:
    """Simulate one TS 38.108 requirement and compare with it (``kw`` go to :func:`run`).

    The search follows :func:`propagon.link.conformance.validate`: without ``snr_db``, a coarse
    pass of ``coarse_tb`` blocks at 1 dB steps from 7 dB below the requirement up to it, then
    ``n_tb`` blocks at 0.5 dB steps 1.5 dB either side of the crossing (extended while the
    crossing lies outside), always including the required SNR.  Throughput requirements cross
    at the required fraction, the repetition requirements where the residual BLER reaches 1 %
    (so they need many blocks: a few hundred at least).
    """
    bler = req.target_bler is not None
    target = req.target_bler if bler else req.fraction / 100

    def cross(r):
        return snr_at_bler(r, target) if bler else r.snr_at(target)

    coarse = None
    if snr_db is None:
        nc = min(int(n_tb), max(20, int(n_tb) // 4)) if coarse_tb is None else int(coarse_tb)
        s1 = np.round(req.snr_db + np.arange(-7.0, 0.01, 1.0), 2)
        coarse = run(req, s1, n_tb=nc, rng=rng, **kw)
        x = cross(coarse)
        x = s1[0] if x == -np.inf else (req.snr_db if np.isnan(x) else x)
        snr_db = np.round(np.round(2 * x) / 2 + np.arange(-1.5, 1.51, 0.5), 2)
    snr = np.unique(np.round(np.append(np.asarray(snr_db, float), req.snr_db), 2))
    res = run(req, snr, n_tb=n_tb, rng=rng, **kw)
    for _ in range(4 if coarse is not None else 0):
        x = cross(res)
        if np.isfinite(x):
            break
        lo, hi = res.snr_db.min(), res.snr_db.max()
        more = lo - np.array([1.5, 1.0, 0.5]) if x == -np.inf else hi + np.array([0.5, 1.0, 1.5])
        res = _merge(res, run(req, np.round(more, 2), n_tb=n_tb, rng=rng, **kw))
    if res.tbs != req.frc.payload:
        raise AssertionError(f"TBS {res.tbs} differs from the FRC payload {req.frc.payload}")
    if coarse is not None:
        res.settings["coarse"] = {"snr_db": coarse.snr_db.tolist(), "throughput": coarse.throughput.tolist(),
                                  "residual_bler": coarse.residual_bler.tolist(), "n_tb": coarse.n_tb}
        res.seconds += coarse.seconds
    s = cross(res)
    i = int(np.flatnonzero(np.isclose(res.snr_db, req.snr_db))[0])
    at = float(res.residual_bler[i] if bler else res.throughput[i])
    ok = at <= target if bler else at >= target
    return NTNValidation(req, res, s, float(req.snr_db - s), at, bool(ok),
                         metric="residual_bler" if bler else "throughput")


# ---------------------------------------------------------------------------------------------
# the service link along a pass
# ---------------------------------------------------------------------------------------------
def _orbit(altitude_m, t, max_elevation_deg, heading_deg, ue_position):
    """Position, velocity and acceleration of the satellite of :func:`propagon.ntn.satellite_pass`
    (circular orbit around a spherical Earth, closest approach at t = 0), user's ENU frame."""
    from ..ntn import EARTH_RADIUS, GM_EARTH

    t = np.atleast_1d(np.asarray(t, float))
    R, Rs = EARTH_RADIUS, EARTH_RADIUS + float(altitude_m)
    ue = np.asarray(ue_position, float)
    centre = np.array([ue[0], ue[1], -R])
    eps = np.deg2rad(max_elevation_deg)
    gamma = np.arccos(np.clip(R * np.cos(eps) / Rs, -1, 1)) - eps
    h = np.deg2rad(heading_deg)
    v = np.array([np.cos(h), np.sin(h), 0.0])
    side = np.array([np.sin(h), -np.cos(h), 0.0])
    u = np.sin(gamma) * side + np.cos(gamma) * np.array([0.0, 0.0, 1.0])
    w = np.sqrt(GM_EARTH / Rs ** 3)
    c, s_ = np.cos(w * t)[:, None], np.sin(w * t)[:, None]
    rel = Rs * (c * u + s_ * v)
    return centre + rel, Rs * w * (-s_ * u + c * v), -w ** 2 * rel


@dataclass
class ServiceLink:
    """The service link (user to satellite) along a pass, sampled at ``times`` (s, 0 at the
    closest approach): elevation, distance, its rate and acceleration; the delay, Doppler shift
    and Doppler rate of an uplink carrier ``fc`` follow from them."""

    times: np.ndarray
    elevation_deg: np.ndarray
    distance_m: np.ndarray
    range_rate_mps: np.ndarray
    range_accel_mps2: np.ndarray
    fc: float
    altitude_m: float
    max_elevation_deg: float = 90.0
    heading_deg: float = 0.0
    ue_position: tuple = (0.0, 0.0, 1.5)
    ue_velocity: tuple = (0.0, 0.0, 0.0)

    @property
    def delay_s(self) -> np.ndarray:
        """One-way propagation delay."""
        return self.distance_m / SPEED_OF_LIGHT

    @property
    def rtt_s(self) -> np.ndarray:
        """Round trip of the service link (what the UE's timing advance covers)."""
        return 2 * self.delay_s

    @property
    def doppler_hz(self) -> np.ndarray:
        """Shift of the uplink carrier at the satellite, ``-fc (dr/dt) / c``."""
        return -self.fc * self.range_rate_mps / SPEED_OF_LIGHT

    @property
    def doppler_rate_hz_s(self) -> np.ndarray:
        return -self.fc * self.range_accel_mps2 / SPEED_OF_LIGHT

    def geometry(self, t):
        """``(p, v, q, qd)``: satellite position and velocity, user position and velocity at ``t``."""
        t = np.atleast_1d(np.asarray(t, float))
        p, v, _ = _orbit(self.altitude_m, t, self.max_elevation_deg, self.heading_deg, self.ue_position)
        qd = np.broadcast_to(np.asarray(self.ue_velocity, float), p.shape)
        return p, v, np.asarray(self.ue_position, float) + t[:, None] * qd, qd

    def as_dict(self) -> dict:
        return {"times": self.times.tolist(), "elevation_deg": self.elevation_deg.tolist(),
                "distance_m": self.distance_m.tolist(), "doppler_hz": self.doppler_hz.tolist(),
                "doppler_rate_hz_s": self.doppler_rate_hz_s.tolist(), "rtt_s": self.rtt_s.tolist(),
                "fc": self.fc, "altitude_m": self.altitude_m, "max_elevation_deg": self.max_elevation_deg}


def _range(p, v, a, q, qd):
    """Distance, its rate and acceleration between satellite (p, v, a) and user (q, qd, no acceleration)."""
    d = p - q
    dv = v - qd
    r = np.linalg.norm(d, axis=-1)
    rr = np.sum(d * dv, axis=-1) / r
    ra = (np.sum(dv * dv, axis=-1) + np.sum(d * a, axis=-1) - rr ** 2) / r
    return r, rr, ra


def visible_time(altitude_m: float, max_elevation_deg: float = 90.0, min_elevation_deg: float = 10.0) -> float:
    """Half the time (s) a pass with closest approach at ``max_elevation_deg`` stays above
    ``min_elevation_deg`` (spherical Earth, circular orbit, Earth's rotation left out)."""
    from ..ntn import EARTH_RADIUS, GM_EARTH

    R, Rs = EARTH_RADIUS, EARTH_RADIUS + float(altitude_m)

    def central(e):
        e = np.deg2rad(e)
        return np.arccos(np.clip(R * np.cos(e) / Rs, -1, 1)) - e

    g0, g1 = central(max_elevation_deg), central(min_elevation_deg)
    if g1 < g0:
        return 0.0
    return float(np.arccos(np.clip(np.cos(g1) / np.cos(g0), -1, 1)) / np.sqrt(GM_EARTH / Rs ** 3))


def service_link(altitude_m: float = 600e3, fc: float = 2e9, times=None, max_elevation_deg: float = 90.0,
                 min_elevation_deg: float = 10.0, step_s: float = 1.0, heading_deg: float = 0.0,
                 ue_position=(0.0, 0.0, 1.5), ue_velocity=(0.0, 0.0, 0.0)) -> ServiceLink:
    """The service link along a pass of a satellite on a circular orbit at ``altitude_m``.

    The orbit is the one of :func:`propagon.ntn.satellite_pass` (closest approach at
    ``max_elevation_deg`` at t = 0, heading ``heading_deg``), seen by a user at
    ``ue_position`` moving at ``ue_velocity`` (m/s, east-north-up).  ``times`` default: the
    part of the pass above ``min_elevation_deg`` every ``step_s``.  The Doppler shift is that
    of an uplink carrier at ``fc``, as the satellite receives it (about +-24 ppm of ``fc`` at
    600 km and 10 degrees, the range TS 38.101-5 tests pre-compensation over); the Doppler
    rate and the delay drift follow from the range acceleration and rate, exactly.
    """
    if times is None:
        T = visible_time(altitude_m, max_elevation_deg, min_elevation_deg)
        n = int(np.floor(T / step_s))
        times = np.arange(-n, n + 1) * float(step_s)
    times = np.atleast_1d(np.asarray(times, float))
    link = ServiceLink(times=times, elevation_deg=np.zeros(0), distance_m=np.zeros(0),
                       range_rate_mps=np.zeros(0), range_accel_mps2=np.zeros(0), fc=float(fc),
                       altitude_m=float(altitude_m), max_elevation_deg=float(max_elevation_deg),
                       heading_deg=float(heading_deg), ue_position=tuple(map(float, ue_position)),
                       ue_velocity=tuple(map(float, ue_velocity)))
    p, v, q, qd = link.geometry(times)
    a = _orbit(altitude_m, times, max_elevation_deg, heading_deg, ue_position)[2]
    r, rr, ra = _range(p, v, a, q, qd)
    d = p - q
    link.elevation_deg = np.rad2deg(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    link.distance_m, link.range_rate_mps, link.range_accel_mps2 = r, rr, ra
    return link


@dataclass
class Precompensation:
    """What the user equipment's Doppler and timing pre-compensation leaves along a pass:
    ``residual_cfo_hz`` (the uplink carrier's offset at the satellite) and
    ``residual_timing_s`` (the error of the timing advance, i.e. of the arrival time at the
    satellite), at the link's ``times``."""

    link: ServiceLink
    residual_cfo_hz: np.ndarray
    residual_timing_s: np.ndarray
    applied_hz: np.ndarray
    settings: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {"max_abs_cfo_hz": float(np.max(np.abs(self.residual_cfo_hz))),
                "rms_cfo_hz": float(np.sqrt(np.mean(self.residual_cfo_hz ** 2))),
                "max_abs_timing_us": float(np.max(np.abs(self.residual_timing_s)) * 1e6),
                "max_abs_doppler_hz": float(np.max(np.abs(self.link.doppler_hz))),
                "max_abs_doppler_rate_hz_s": float(np.max(np.abs(self.link.doppler_rate_hz_s)))}


def precompensate(link: ServiceLink, update_interval_s: float = 0.0, hold: str = "zero",
                  gnss_error_m: float = 0.0, ephemeris_error_m: float = 0.0,
                  ephemeris_velocity_error_mps: float = 0.0, frequency_error_ppm: float = 0.0,
                  ue_velocity_known: bool = True, rng=None) -> Precompensation:
    """The user equipment's pre-compensation of the service link (TS 38.300 16.14.2.2).

    The UE computes the Doppler shift and the round trip from its GNSS position and the
    satellite's ephemeris, shifts its uplink carrier by minus that Doppler and sends the
    timing advance of that round trip.  Here it does so every ``update_interval_s`` (0: at
    every instant) and holds the values in between (``hold="zero"``) or extrapolates them with
    the computed Doppler rate and range rate (``"linear"``); the residual at each of the
    link's times is the one just before the next update (the computation is
    ``update_interval_s`` old), the worst case of every interval.  Its position is off by
    ``gnss_error_m`` and the ephemeris by ``ephemeris_error_m`` and
    ``ephemeris_velocity_error_mps`` (3-D RMS values; one Gaussian draw per pass from ``rng``,
    since such errors drift slowly); ``ue_velocity_known=False`` leaves the user's own motion
    out of the computation.  ``frequency_error_ppm`` adds the UE's own carrier error (TS
    38.101-5 6.4.1 allows +-0.1 ppm against the ideally pre-compensated carrier).

    The residual frequency offset is what the satellite access node sees after the Doppler of
    the reference point is removed (that common part, the feeder link and the transponder are
    the network's business, TS 38.300 16.14.2.2); the residual timing is the arrival-time error
    the timing advance leaves (the cyclic prefix is 4.7 us at 15 kHz).
    """
    if hold not in ("zero", "linear"):
        raise ValueError("hold must be 'zero' or 'linear'")
    rng = np.random.default_rng(rng)
    t = link.times
    T = max(float(update_interval_s), 0.0)
    tu = t - T

    def draw(sigma):
        return rng.standard_normal(3) * float(sigma) / np.sqrt(3)

    dq, dp, dv = draw(gnss_error_m), draw(ephemeris_error_m), draw(ephemeris_velocity_error_mps)
    p, v, q, qd = link.geometry(tu)
    a = _orbit(link.altitude_m, tu, link.max_elevation_deg, link.heading_deg, link.ue_position)[2]
    r_e, rr_e, ra_e = _range(p + dp, v + dv, a, q + dq, qd if ue_velocity_known else np.zeros_like(qd))
    dt = t - tu
    if hold == "linear":
        r_ta, rr_pre = r_e + rr_e * dt, rr_e + ra_e * dt
    else:
        r_ta, rr_pre = r_e, rr_e
    applied = -link.fc * rr_pre / SPEED_OF_LIGHT
    cfo = link.doppler_hz - applied + float(frequency_error_ppm) * 1e-6 * link.fc
    timing = 2 * (link.distance_m - r_ta) / SPEED_OF_LIGHT
    return Precompensation(link=link, residual_cfo_hz=cfo, residual_timing_s=timing, applied_hz=applied,
                           settings={"update_interval_s": T, "hold": hold, "gnss_error_m": gnss_error_m,
                                     "ephemeris_error_m": ephemeris_error_m,
                                     "ephemeris_velocity_error_mps": ephemeris_velocity_error_mps,
                                     "frequency_error_ppm": frequency_error_ppm,
                                     "ue_velocity_known": ue_velocity_known})


# ---------------------------------------------------------------------------------------------
# HARQ over a long round trip
# ---------------------------------------------------------------------------------------------
def harq_round_trip(altitude_m: float = 600e3, elevation_deg: float = 30.0, scs_khz: int = 15,
                    payload: str = "transparent", feeder_elevation_deg: float = 10.0,
                    processing_slots: int = 8, n_processes=(16, 32)) -> dict:
    """Round trip of a HARQ process and how many slots one user can fill.

    The round trip is the service link's (user at ``elevation_deg``) and, for a ``payload``
    ``"transparent"`` satellite (the gNB sits behind the gateway), the feeder link's
    (gateway at ``feeder_elevation_deg``, a Propagon assumption), from the slant ranges of
    TR 38.811 eq. (6.6-3); ``"regenerative"`` (gNB on board) has the service link only.  A HARQ
    process can only be reused when its feedback is back, so continuous transmission needs
    ``ceil(rtt / slot) + processing_slots`` processes (``processing_slots``: the terrestrial
    loop, 8 in Propagon's TS 38.104 runs).  With ``N`` processes one user fills
    ``min(1, N / needed)`` of the slots.  NR allows 16 HARQ processes per cell for the
    uplink, or 32 with the UE capability (TS 38.214 6.1); HARQ mode B (uplink) or disabled
    HARQ feedback (downlink) lets a process be reused before its round trip (TS 38.300
    16.14.2.1), at the cost of the retransmission gain.
    """
    from ..ntn import slant_range

    slot = 1e-3 / (scs_khz / 15)
    d_s = float(slant_range(elevation_deg, altitude_m))
    if payload not in ("transparent", "regenerative"):
        raise ValueError("payload must be 'transparent' or 'regenerative'")
    d_f = float(slant_range(feeder_elevation_deg, altitude_m)) if payload == "transparent" else 0.0
    rtt = 2 * (d_s + d_f) / SPEED_OF_LIGHT
    need = int(np.ceil(rtt / slot - 1e-9)) + int(processing_slots)
    return {"rtt_s": rtt, "service_m": d_s, "feeder_m": d_f, "slot_s": slot, "processes_needed": need,
            "share": {int(n): min(1.0, int(n) / need) for n in np.atleast_1d(n_processes)},
            "payload": payload, "altitude_m": float(altitude_m), "elevation_deg": float(elevation_deg)}
