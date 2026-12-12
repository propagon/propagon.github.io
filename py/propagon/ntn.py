"""Non-terrestrial networks (3GPP TR 38.811): satellites and HAPS.

* :class:`NTN` scenarios (dense urban, urban, suburban, rural; satellite or
  HAPS) for the system-level model, built on the 38.901 procedure with the
  38.811 tables (see :mod:`propagon.scenarios.tr38811`).
* :func:`satellite_antenna`: the circular-aperture reflector pattern of
  Sec. 6.4.1, ``G = 4 |J1(ka sin t) / (ka sin t)|^2``.
* :func:`satellite_position` places a platform at a given elevation, azimuth
  and altitude above a user; :func:`satellite_pass` returns the track of a
  circular orbit seen from a user, so Doppler and delay drift come from the
  geometry (Sec. 6.8.1).
* :func:`ntn_tdl` and :func:`ntn_cdl`: the link-level NTN-TDL-A..D and
  NTN-CDL-A..D models of Sec. 6.9, with delay, K-factor and elevation
  scaling and the satellite Doppler shift.

Not modelled: the ITU-R P.681 two-state flat-fading model (Sec. 6.7.1),
whose parameters are not part of TR 38.811, rain and cloud attenuation
(Sec. 6.6.5; the baseline is clear sky) and the Earth's rotation.
"""
from __future__ import annotations

import numpy as np

from .antenna import AntennaArray
from .geometry import SPEED_OF_LIGHT
from .layout import Track, Transmitter
from .scenarios.tr38811 import (  # noqa: F401
    EARTH_RADIUS,
    GM_EARTH,
    NTN,
    NTN_SCENARIOS,
    building_entry_loss_db,
    elevation_index,
    faraday_rotation_deg,
    free_space_loss_db,
    orbital_speed,
    satellite_doppler_hz,
    scintillation_loss_db,
    slant_range,
    tables,
)

# --------------------------------------------------------------------------- #
# Satellite antenna (Sec. 6.4.1)
# --------------------------------------------------------------------------- #

_TAU = np.linspace(0.0, np.pi, 257)


def bessel_j1(x):
    """Bessel function J1 from its integral form (numpy only, |x| < ~150)."""
    x = np.asarray(x, dtype=float)
    f = np.cos(_TAU - x[..., None] * np.sin(_TAU))
    h = _TAU[1] - _TAU[0]  # trapezoid rule (spectrally accurate for this integrand)
    return (f.sum(-1) - 0.5 * (f[..., 0] + f[..., -1])) * h / np.pi


def satellite_gain(off_boresight_deg, radius_wavelengths=10.0):
    """Normalised gain 4 |J1(ka sin t) / (ka sin t)|^2 of Sec. 6.4.1 (1 at
    boresight). ``radius_wavelengths`` is a / lambda, so ka = 2 pi a / lambda."""
    t = np.deg2rad(np.asarray(off_boresight_deg, dtype=float))
    x = 2 * np.pi * radius_wavelengths * np.sin(t)
    small = np.abs(x) < 1e-6
    xs = np.where(small, 1.0, x)
    g = np.where(small, 1.0, 4 * np.abs(bessel_j1(xs) / xs) ** 2)
    return np.where(np.abs(t) <= np.pi / 2, g, 0.0)


def satellite_antenna(radius_wavelengths: float = 10.0, peak_gain_dbi: float | None = None,
                      polarization: str = "V") -> AntennaArray:
    """Single reflector antenna with the Bessel pattern of TR 38.811 Sec. 6.4.1.

    Boresight is the local +x axis. ``peak_gain_dbi`` scales the normalised
    pattern; ``None`` uses the aperture directivity (ka)^2 of a uniformly
    illuminated circular aperture.
    """
    ka = 2 * np.pi * radius_wavelengths
    peak = ka ** 2 if peak_gain_dbi is None else 10 ** (peak_gain_dbi / 10)

    def gain(theta, phi):
        cos_off = np.clip(np.sin(theta) * np.cos(phi), -1.0, 1.0)
        return peak * satellite_gain(np.rad2deg(np.arccos(cos_off)), radius_wavelengths)

    return AntennaArray(1, 1, polarization, "satellite", _custom_gain=gain)


def _pointing(from_pos, to_pos):
    """(bearing, downtilt) that points local +x from ``from_pos`` to ``to_pos``."""
    d = np.asarray(to_pos, dtype=float) - np.asarray(from_pos, dtype=float)
    bearing = np.rad2deg(np.arctan2(d[..., 1], d[..., 0]))
    downtilt = np.rad2deg(np.arctan2(-d[..., 2], np.hypot(d[..., 0], d[..., 1])))
    return bearing, downtilt


# --------------------------------------------------------------------------- #
# Platform placement and orbits
# --------------------------------------------------------------------------- #

def satellite_position(elevation_deg, azimuth_deg=0.0, altitude_m=600e3, ue_position=(0, 0, 1.5)):
    """Position of a platform seen from ``ue_position`` at ``elevation_deg``
    and ``azimuth_deg`` (counter-clockwise from +x), at the slant range of
    eq. (6.6-3) for ``altitude_m``. Local east-north-up frame of the user."""
    d = float(slant_range(elevation_deg, altitude_m))
    e, a = np.deg2rad(elevation_deg), np.deg2rad(azimuth_deg)
    return np.asarray(ue_position, dtype=float) + d * np.array(
        [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def satellite_transmitter(elevation_deg, azimuth_deg=0.0, altitude_m=600e3,
                          ue_position=(0, 0, 1.5), array=None, beam_center=None,
                          name="sat") -> Transmitter:
    """A static platform pointing its boresight at ``beam_center`` (default:
    the user). ``array`` defaults to :func:`satellite_antenna`."""
    pos = satellite_position(elevation_deg, azimuth_deg, altitude_m, ue_position)
    target = ue_position if beam_center is None else beam_center
    b, t = _pointing(pos, target)
    return Transmitter(pos, array if array is not None else satellite_antenna(),
                       (float(b), float(t), 0.0), name=name)


def satellite_pass(altitude_m, times, max_elevation_deg=90.0, heading_deg=0.0,
                   ue_position=(0, 0, 1.5), beam_center=None):
    """Track of a satellite on a circular orbit passing a user.

    The satellite is at its closest approach (``max_elevation_deg``) at
    ``t = 0`` and moves towards azimuth ``heading_deg``. The orbit is
    computed around a spherical Earth (radius 6371 km) and returned in the
    user's local east-north-up frame, with orientations that point the
    antenna boresight at ``beam_center`` (default: the user), i.e. an
    Earth-fixed beam. Use it as ``Transmitter(track=...)`` with a receiver
    track of the same length.
    """
    t = np.asarray(times, dtype=float)
    R, Rs = EARTH_RADIUS, EARTH_RADIUS + altitude_m
    ue = np.asarray(ue_position, dtype=float)
    centre = np.array([ue[0], ue[1], -R])
    eps = np.deg2rad(max_elevation_deg)
    gamma = np.arccos(np.clip(R * np.cos(eps) / Rs, -1, 1)) - eps  # central angle
    h = np.deg2rad(heading_deg)
    v = np.array([np.cos(h), np.sin(h), 0.0])          # direction of motion at t = 0
    side = np.array([np.sin(h), -np.cos(h), 0.0])      # horizontal, perpendicular
    u = np.sin(gamma) * side + np.cos(gamma) * np.array([0.0, 0.0, 1.0])
    w = np.sqrt(GM_EARTH / Rs ** 3)
    pos = centre + Rs * (np.cos(w * t)[:, None] * u + np.sin(w * t)[:, None] * v)
    target = ue if beam_center is None else np.asarray(beam_center, dtype=float)
    b, tl = _pointing(pos, target[None])
    ori = np.stack([b, tl, np.zeros_like(b)], axis=1)
    return Track(pos, t, ori)


def elevation_of(tx_positions, ue_position=(0, 0, 1.5)):
    """Elevation angle(s) in degrees of platform position(s) seen from the user."""
    d = np.atleast_2d(np.asarray(tx_positions, dtype=float)) - np.asarray(ue_position, dtype=float)
    return np.rad2deg(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))


# --------------------------------------------------------------------------- #
# Link-level models (Sec. 6.9)
# --------------------------------------------------------------------------- #

REFERENCE_ELEVATION = 50.0  # the NTN-CDL/TDL tables are given at 50 deg


def _k_scale(powers_db, los_mask, k_desired_db):
    """TR 38.901 Sec. 7.7.6: scale the non-LOS powers to reach K_desired."""
    p = np.asarray(powers_db, dtype=float).copy()
    k_model = p[los_mask][0] - 10 * np.log10(np.sum(10 ** (p[~los_mask] / 10)))
    p[~los_mask] = p[~los_mask] - k_desired_db + k_model
    return p


def _rms_delay(delays, powers_lin):
    pw = powers_lin / powers_lin.sum()
    m = np.sum(pw * delays)
    return float(np.sqrt(np.sum(pw * delays ** 2) - m ** 2))


def _profile(rows, delay_spread, k_factor_db):
    delays = np.array([r["delay"] for r in rows])
    p_db = np.array([r["power_db"] for r in rows])
    los_mask = np.array([r.get("fading", r.get("pas", "")).startswith(("LOS", "Specular"))
                         for r in rows])
    if k_factor_db is not None:
        if not los_mask.any():
            raise ValueError("only the LOS models (C and D) have a K-factor")
        p_db = _k_scale(p_db, los_mask, k_factor_db)
        delays = delays / _rms_delay(delays, 10 ** (p_db / 10))  # re-normalise to DS = 1
    return delays * delay_spread, p_db, los_mask


def ntn_tdl(model: str, delay_spread: float, fc: float = 2e9, times=None, ue_speed: float = 0.0,
            elevation_deg: float = REFERENCE_ELEVATION, altitude_m: float | None = 600e3,
            satellite_speed: float | None = None, k_factor_db: float | None = None,
            n_sinusoids: int = 32, rng=None) -> dict:
    """NTN-TDL-A..D of TR 38.811 Sec. 6.9.2 with time-varying fading.

    Delays are scaled to ``delay_spread`` (seconds, Sec. 7.7.3 of 38.901),
    the K-factor of models C/D can be changed (38.901 Sec. 7.7.6). Rayleigh
    taps have a classical (Jakes) Doppler spectrum with f_D = ue_speed / lambda
    (sum of ``n_sinusoids`` sinusoids); the LOS tap adds a specular component
    at 0.7 f_D. Every tap is shifted by the satellite Doppler
    (v_sat/c) (R/(R+h)) cos(elevation) fc; ``altitude_m=None`` drops it
    (e.g. GEO or HAPS).

    Returns ``dict(delays, powers, coeff, times, doppler_sat, fading)`` with
    ``coeff`` of shape ``(T, n_taps)``; mean tap powers sum to one.
    """
    model = model.upper()[-1]
    rows = tables()["tdl"][model]["taps"]
    rng = np.random.default_rng(rng)
    t = np.zeros(1) if times is None else np.asarray(times, dtype=float)
    delays, p_db, los_mask = _profile(rows, delay_spread, k_factor_db)
    p = 10 ** (p_db / 10)
    p = p / p.sum()
    fd = ue_speed * fc / SPEED_OF_LIGHT
    f_sat = 0.0 if altitude_m is None else float(
        satellite_doppler_hz(fc, elevation_deg, altitude_m, satellite_speed))
    taps = sorted({r["tap"] for r in rows})
    coeff = np.zeros((t.size, len(taps)), dtype=complex)
    tap_delay = np.zeros(len(taps))
    tap_power = np.zeros(len(taps))
    for i, row in enumerate(rows):
        j = taps.index(row["tap"])
        tap_delay[j] = delays[i]
        tap_power[j] += p[i]
        if los_mask[i]:
            g = np.exp(1j * (2 * np.pi * 0.7 * fd * t + rng.uniform(-np.pi, np.pi)))
        else:
            a = rng.uniform(-np.pi, np.pi, n_sinusoids)
            ph = rng.uniform(-np.pi, np.pi, n_sinusoids)
            g = np.exp(1j * (2 * np.pi * fd * np.cos(a)[None] * t[:, None] + ph[None])).sum(1)
            g = g / np.sqrt(n_sinusoids)
        coeff[:, j] += np.sqrt(p[i]) * g
    coeff *= np.exp(1j * 2 * np.pi * f_sat * t)[:, None]
    return dict(delays=tap_delay, powers=tap_power, coeff=coeff, times=t, doppler_sat=f_sat,
                fading=["Ricean" if any(los_mask[k] for k, r in enumerate(rows) if r["tap"] == tp)
                        else "Rayleigh" for tp in taps])


def ntn_cdl(model: str, delay_spread: float, elevation_deg: float = REFERENCE_ELEVATION,
            zsa_deg: float | None = None, mean_zoa_deg: float | None = None,
            k_factor_db: float | None = None) -> dict:
    """NTN-CDL-A..D clusters of TR 38.811 Sec. 6.9.1.

    Delays are scaled to ``delay_spread`` seconds and the K-factor of models
    C/D can be set. ZOD = 90 + elevation (eq. 6.9-1). ZOA follows eq. (6.9-2):
    theta = ZSA_desired/ZSA_model (theta_model - mu_model) + mu_desired - d_alpha
    with d_alpha = elevation - 50 deg; ``zsa_deg`` and ``mean_zoa_deg``
    default to the model's own values. ZSA_model and mu_model are the
    power-weighted rms spread and mean of the cluster ZOAs.

    Returns cluster arrays (``delays`` [s], ``powers`` (linear, sum 1),
    ``aod``, ``aoa``, ``zod``, ``zoa`` [deg], ``los`` mask) and the per-cluster
    spreads ``c_asa``, ``c_zsa`` and ``xpr_db``.
    """
    model = model.upper()[-1]
    tab = tables()["cdl"][model]
    rows = tab["clusters"]
    delays, p_db, los_mask = _profile(rows, delay_spread, k_factor_db)
    p = 10 ** (p_db / 10)
    p = p / p.sum()
    zoa = np.array([r["zoa"] for r in rows])
    mu = float(np.sum(p * zoa))
    spread = float(np.sqrt(np.sum(p * (zoa - mu) ** 2)))
    ratio = 1.0 if zsa_deg is None or spread == 0 else zsa_deg / spread
    mu_d = mu if mean_zoa_deg is None else mean_zoa_deg
    d_alpha = elevation_deg - REFERENCE_ELEVATION
    zoa_s = ratio * (zoa - mu) + mu_d - d_alpha
    zoa_s = np.where(zoa_s > 180, 360 - zoa_s, zoa_s)
    zoa_s = np.where(zoa_s < 0, -zoa_s, zoa_s)
    return dict(delays=delays, powers=p, los=los_mask,
                aod=np.array([r["aod"] for r in rows]), aoa=np.array([r["aoa"] for r in rows]),
                zod=np.full(len(rows), 90.0 + elevation_deg), zoa=zoa_s,
                c_asa=tab["c_asa"], c_zsa=tab["c_zsa"], c_asd=tab["c_asd"],
                c_zsd=tab["c_zsd"], xpr_db=tab["xpr_db"])
