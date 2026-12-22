"""Path-specific terrestrial prediction: ITU-R P.1812-8 and P.452-18.

* :func:`p1812` predicts the wanted signal of a base station over a terrain
  profile (30 MHz to 6 GHz, 0.25 to 3,000 km), for a chosen percentage of time
  and of locations.
* :func:`p452` predicts interference between two stations on the ground
  (100 MHz to 50 GHz) for 0.001 % to 50 % of the time, clear air. Scattering by
  rain (Sec. 5 of P.452-18) is not included.

Both combine line of sight, delta-Bullington diffraction, tropospheric scatter
and ducting. They are written from the text of the Recommendations and checked
against the validation files that ITU-R Study Group 3 publishes
(``tools/validate_itu.py``)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .path_profile import EARTH_RADIUS_KM, PathProfile, delta_bullington, effective_earth_radius, inverse_ccdf

__all__ = ["p1812", "p452", "TerrestrialLoss", "field_strength_dbuvm"]

K_BETA = 3.0


@dataclass
class TerrestrialLoss:
    """Result of :func:`p1812` or :func:`p452`.

    ``loss`` [dB] basic transmission loss not exceeded for the asked
    percentages; ``parts`` the losses of the single mechanisms; ``path`` the
    parameters of the path profile."""
    loss: float
    free_space: float
    parts: dict
    path: dict

    @property
    def mechanism(self) -> str:
        """Name of the strongest mechanism."""
        return min(("line of sight / diffraction", "ducting", "troposcatter"),
                   key=lambda k: {"line of sight / diffraction": self.parts["diffraction"],
                                  "ducting": self.parts["ducting"],
                                  "troposcatter": self.parts["troposcatter"]}[k])


def field_strength_dbuvm(loss_db, fc):
    """Field strength [dB(uV/m)] for 1 kW e.r.p. from a basic transmission
    loss, P.1812-8 eq. (70)."""
    return 199.36 + 20 * np.log10(np.asarray(fc, float) / 1e9) - np.asarray(loss_db, float)


def _ducting_incidence(profile, latitude):
    """beta_0 [%], P.1812-8 eqs. (2)-(5)."""
    dtm, dlm, lat = profile.dtm, profile.dlm, abs(latitude)
    tau = 1 - math.exp(-0.000412 * dlm ** 2.41)
    mu1 = min((10 ** (-dtm / (16 - 6.6 * tau)) + 10 ** (-5 * (0.496 + 0.354 * tau))) ** 0.2, 1.0)
    if lat <= 70:
        mu4 = mu1 ** (-0.935 + 0.0176 * lat)
        return 10 ** (-0.015 * lat + 1.67) * mu1 * mu4, tau
    return 4.17 * mu1 * mu1 ** 0.3, tau


def _ducting(f, p, ae, info, b0, tau, omega, coast):
    """Ducting and layer reflection, P.1812-8 Sec. 4.5, eqs. (46)-(56)."""
    D, dlt, dlr = info["d"], info["d_lt"], info["d_lr"]
    alf = 45.375 - 137.0 * f + 92.5 * f * f if f < 0.5 else 0.0
    shield = coupling = 0.0
    theta_c = 1e3 * D / ae
    for th, dl, h, dc in ((info["theta_t"], dlt, info["hts"], coast[0]), (info["theta_r"], dlr, info["hrs"], coast[1])):
        t2 = th - 0.1 * dl
        if t2 > 0:
            shield += 20 * math.log10(1 + 0.361 * t2 * math.sqrt(f * dl)) + 0.264 * t2 * f ** (1 / 3)
        if omega >= 0.75 and dc <= dl and dc <= 5:
            coupling -= 3 * math.exp(-0.25 * dc * dc) * (1 + math.tanh(0.07 * (50 - h)))
        theta_c += min(th, 0.1 * dl)
    af = 102.45 + 20 * math.log10(f) + 20 * math.log10(dlt + dlr) + alf + shield + coupling
    alpha = max(-0.6 - 3.5e-9 * D ** 3.1 * tau, -3.4)
    mu2 = min((500 / ae * D * D / (math.sqrt(info["hte"]) + math.sqrt(info["hre"])) ** 2) ** alpha, 1.0)
    di = min(D - dlt - dlr, 40.0)
    hm = info["hm"]
    mu3 = math.exp(-4.6e-5 * (hm - 10) * (43 + 6 * di)) if hm > 10 else 1.0
    beta = b0 * mu2 * mu3
    lb = math.log10(beta)
    gamma = 1.076 / (2.0058 - lb) ** 1.012 * math.exp(-(9.51 - 4.8 * lb + 0.198 * lb * lb) * 1e-6 * D ** 1.13)
    ap = -12 + (1.2 + 3.7e-3 * D) * math.log10(p / beta) + 12 * (p / beta) ** gamma
    return af + 5e-5 * ae * f ** (1 / 3) * theta_c + ap


def _predict(profile, f, h_tx, h_rx, p, pol, delta_n, n0, latitude, coast, slope_blend, gas, tropo):
    ae, ab = effective_earth_radius(delta_n), K_BETA * EARTH_RADIUS_KM
    info = profile.analyse(h_tx, h_rx, f, ae)
    D, omega = info["d"], profile.omega
    coast = profile.coast_distance() if coast is None else coast
    b0, tau = _ducting_incidence(profile, latitude)
    dfs = math.hypot(D, (info["hts"] - info["hrs"]) / 1000)
    g_wet, g_dry = gas                                             # [dB/km] with sea-dependent / 3 g/m3 vapour
    lbfs = 92.4 + 20 * math.log10(f) + 20 * math.log10(dfs) + g_wet * dfs                        # (8)
    foc = 2.6 * (1 - math.exp(-0.1 * (info["d_lt"] + info["d_lr"])))
    lb0p = lbfs + foc * math.log10(p / 50)                                                       # (9)-(11)
    lb0b = lbfs + foc * math.log10(b0 / 50)
    d50 = delta_bullington(profile, h_tx, h_rx, f, ae, info, pol)
    ld50 = ldp = d50["total"]
    fi = 0.0
    if p < 50:
        ldb = delta_bullington(profile, h_tx, h_rx, f, ab, info, pol)["total"]
        fi = inverse_ccdf(p / 100) / inverse_ccdf(b0 / 100) if p > b0 else 1.0                   # (40)
        ldp = ld50 + (ldb - ld50) * fi                                                           # (41)
    lbd50, lbd = lbfs + ld50, lb0p + ldp                                                         # (42), (43)
    lbs = tropo(f, D, info["theta"], n0, p) + g_dry * dfs
    lba = _ducting(f, p, ae, info, b0, tau, omega, coast) + g_wet * dfs
    # Blending, Sec. 4.6
    if slope_blend:                                                                              # P.452-18 (58)
        di, hi = profile.d[1:-1], profile.h[1:-1]
        arg = np.max((hi + 500 / ae * di * (D - di) - info["hts"]) / di) - (info["hrs"] - info["hts"]) / D
    else:                                                                                        # P.1812-8 (57)
        arg = info["theta"] - 0.3
    fj = 1 - 0.5 * (1 + math.tanh(3 * 0.8 * arg / 0.3))
    fk = 1 - 0.5 * (1 + math.tanh(3 * 0.5 * (D - 20) / 20))                                      # (58)
    if p >= b0:                                                                                  # (59)
        lmin = lbd50 + (lb0b + (1 - omega) * ldp - lbd50) * fi
    else:
        lmin = lb0p + (1 - omega) * ldp
    lo = min(lba, lb0p)
    lminbap = lo + 2.5 * math.log(math.exp((lba - lo) / 2.5 if lba - lo < 1500 else 600)
                                  + math.exp((lb0p - lo) / 2.5))                                 # (60)
    lbda = lbd if lminbap > lbd else lminbap + (lbd - lminbap) * fk                              # (61)
    lbam = lbda + (lmin - lbda) * fj                                                             # (62)
    m = min(lbs, lbam)
    lbc = m - 5 * math.log10(10 ** (-0.2 * (lbs - m)) + 10 ** (-0.2 * (lbam - m)))               # (63)
    parts = dict(line_of_sight=lb0p, diffraction=lbd, ducting=lba, troposcatter=lbs, median_diffraction=ld50,
                 bullington=d50["actual"], bullington_smooth=d50["smooth"], spherical_earth=d50["spherical"],
                 diffraction_p=ldp, line_of_sight_b0=lb0b)
    info = dict(info, b0=b0, omega=omega, dtm=profile.dtm, dlm=profile.dlm, ae=ae)
    return lbc, lb0p, lbfs, parts, info


def _check(profile, lo, hi, f, name):
    if not isinstance(profile, PathProfile):
        raise TypeError("profile must be a PathProfile")
    if not lo <= f <= hi:
        raise ValueError(f"{name} is valid from {lo:g} to {hi:g} GHz")


def p1812(profile: PathProfile, fc: float, h_tx: float, h_rx: float, time: float = 50.0, locations: float = 50.0,
          pol: str = "V", delta_n: float = 45.0, n0: float = 325.0, latitude: float = 45.0,
          sigma_loc: float | None = None, resolution: float = 100.0, coast=None) -> TerrestrialLoss:
    """Basic transmission loss over terrain, Recommendation ITU-R P.1812-8.

    Parameters
    ----------
    profile : PathProfile
        Terrain (and clutter) between the terminals.
    fc : float
        Carrier frequency [Hz], 30 MHz to 6 GHz.
    h_tx, h_rx : float
        Antenna heights above ground [m].
    time, locations : float
        Percentages of time (1 to 50) and of locations (1 to 99) for which the
        returned loss is not exceeded.
    delta_n, n0 : float
        Refractivity lapse rate [N-units/km] and sea-level refractivity
        [N-units] at the path centre; :func:`propagon.itu.refractivity` reads
        them from the ITU-R world maps.
    latitude : float
        Latitude of the path centre [deg].
    sigma_loc : float, optional
        Standard deviation of the location variability [dB]. By default
        eq. (64) for a square of ``resolution`` metres, reduced with height
        above the clutter at the receiver (eq. 65).
    coast : tuple, optional
        Distances [km] of both terminals from the coast; taken from the zones
        of the profile by default.
    """
    f = fc / 1e9
    _check(profile, 0.03, 6.0, f, "ITU-R P.1812-8")
    if not 1 <= time <= 50 or not 1 <= locations <= 99:
        raise ValueError("time must lie in 1..50 % and locations in 1..99 %")

    def tropo(f, d, theta, n0, p):                                                               # (44)
        lf = 25 * math.log10(f) - 2.5 * math.log10(f / 2) ** 2
        return 190.1 + lf + 20 * math.log10(d) + 0.573 * theta - 0.15 * n0 - 10.125 * math.log10(50 / p) ** 0.7

    lbc, lb0p, lbfs, parts, info = _predict(profile, f, h_tx, h_rx, time, pol, delta_n, n0, latitude, coast,
                                            False, (0.0, 0.0), tropo)
    if sigma_loc is None:
        r = profile.clutter[-1]
        u = 1.0 if h_rx < r else max(1 - (h_rx - r) / 10, 0.0)                                   # (65)
        sigma_loc = u * (0.024 * f + 0.52) * resolution ** 0.28                                  # (64)
    loss = max(lb0p, lbc - inverse_ccdf(locations / 100) * sigma_loc)                            # (69)
    return TerrestrialLoss(loss, lbfs, dict(parts, median_location=lbc, sigma_location=sigma_loc), info)


def p452(profile: PathProfile, fc: float, h_tx: float, h_rx: float, time: float = 50.0, pol: str = "V",
         gain_tx: float = 0.0, gain_rx: float = 0.0, delta_n: float = 45.0, n0: float = 325.0,
         latitude: float = 45.0, pressure: float = 1013.25, temperature: float = 288.15,
         coast=None) -> TerrestrialLoss:
    """Interference between stations on the ground in clear air,
    Recommendation ITU-R P.452-18, Sec. 4.

    ``fc`` [Hz] 100 MHz to 50 GHz, ``time`` percentage of the average year
    (0.001 to 50) for which the returned basic transmission loss is not
    exceeded, ``gain_tx`` / ``gain_rx`` antenna gains towards the horizon
    [dBi] (they only enter the aperture coupling loss of troposcatter).
    ``pressure`` [hPa, dry air] and ``temperature`` [K] set the gaseous
    attenuation (P.676). Clutter within 50 m of a terminal is ignored, as the
    Recommendation asks. Other parameters as in :func:`p1812`."""
    from ..absorption import specific_attenuation
    f = fc / 1e9
    _check(profile, 0.1, 50.0, f, "ITU-R P.452-18")
    if not 0.001 <= time <= 50:
        raise ValueError("time must lie in 0.001..50 %")
    gas = tuple(float(np.squeeze(specific_attenuation(f, pressure + rho * temperature / 216.7, temperature, rho)))
                for rho in (7.5 + 2.5 * profile.omega, 3.0))                                     # (9a)
    lc = 0.051 * math.exp(0.055 * (gain_tx + gain_rx))                                           # (45b)

    def tropo(f, d, theta, n0, p):                                                               # (45)
        lf = 25 * math.log10(f) - 2.5 * math.log10(f / 2) ** 2
        return 190 + lf + 20 * math.log10(d) + 0.573 * theta - 0.15 * n0 + lc - 10.1 * math.log10(50 / p) ** 0.7

    profile = profile.bare_near_ends()
    lbc, _, lbfs, parts, info = _predict(profile, f, h_tx, h_rx, time, pol, delta_n, n0, latitude, coast,
                                         True, gas, tropo)
    return TerrestrialLoss(lbc, lbfs, parts, info)
