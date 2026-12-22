"""Classic empirical path loss models of land mobile radio.

======================  =====================================================
:func:`okumura_hata`    Hata's fit of Okumura's curves, 150 to 1500 MHz
:func:`cost231_hata`    its COST 231 extension, 1500 to 2000 MHz
:func:`extended_hata`   the extended Hata model of ITU-R SM.2028, 30 MHz to
                        3 GHz and 0 to 100 km, with its shadow fading
:func:`walfisch_ikegami`  COST 231 Walfisch-Ikegami: rows of buildings,
                        800 to 2000 MHz, 20 m to 5 km
======================  =====================================================

Distances are horizontal and in metres, frequencies in Hz, heights in metres
and losses in dB between isotropic antennas. A distance, frequency or height
outside the range a model was fitted for raises an
:class:`EmpiricalRangeWarning`; the formula is still evaluated.

Sources: 3GPP TR 43.030 V19.0.0 Annex B (Hata, COST 231-Hata,
Walfisch-Ikegami) and Report ITU-R SM.2028-2 Sec. 6 (extended Hata)."""
from __future__ import annotations

import warnings

import numpy as np

__all__ = ["okumura_hata", "cost231_hata", "extended_hata", "extended_hata_sigma", "walfisch_ikegami",
           "EmpiricalRangeWarning"]


class EmpiricalRangeWarning(UserWarning):
    """An input lies outside the range the model was fitted for."""


def _check(name, value, lo, hi, unit):
    v = np.asarray(value, float)
    if np.any(v < lo * (1 - 1e-9)) or np.any(v > hi * (1 + 1e-9)):
        warnings.warn(f"{name} outside {lo:g} to {hi:g} {unit}, the range of this model", EmpiricalRangeWarning,
                      stacklevel=3)


def _mobile_height_gain(f, hm, large_city=False):
    """a(Hm) of Hata's model; ``f`` in MHz."""
    lf = np.log10(f)
    small = (1.1 * lf - 0.7) * hm - (1.56 * lf - 0.8)
    if not large_city:
        return small
    low = 8.29 * np.log10(1.54 * hm) ** 2 - 1.1
    high = 3.2 * np.log10(11.75 * hm) ** 2 - 4.97
    # the source gives nothing between 200 and 400 MHz: interpolate over log f
    w = np.clip((lf - np.log10(200)) / np.log10(2), 0, 1)
    return (1 - w) * low + w * high


def _area_correction(f, area):
    lf = np.log10(f)
    if area == "urban":
        return 0.0
    if area == "suburban":
        return -2 * np.log10(f / 28) ** 2 - 5.4
    if area == "quasi-open":
        return -4.78 * lf ** 2 + 18.33 * lf - 35.94
    if area == "open":
        return -4.78 * lf ** 2 + 18.33 * lf - 40.94
    raise ValueError("area must be 'urban', 'suburban', 'quasi-open' or 'open'")


def okumura_hata(d_m, fc, h_bs, h_ut, area: str = "urban", large_city: bool = False):
    """Okumura-Hata median path loss [dB] (TR 43.030 Annex B.1).

    Fitted for 150 to 1500 MHz, 1 to 20 km, base stations of 30 to 200 m above
    the roofs around them and mobiles at 1 to 10 m. ``area`` is ``"urban"``,
    ``"suburban"``, ``"quasi-open"`` or ``"open"``; ``large_city`` picks the
    mobile height correction of a large city."""
    d, f = np.asarray(d_m, float) / 1000, np.asarray(fc, float) / 1e6
    _check("frequency", f, 150, 1500, "MHz")
    _check("distance", d, 1, 20, "km")
    _check("base station height", h_bs, 30, 200, "m")
    _check("mobile height", h_ut, 1, 10, "m")
    lh = np.log10(h_bs)
    return (69.55 + 26.16 * np.log10(f) - 13.82 * lh - _mobile_height_gain(f, h_ut, large_city)
            + (44.9 - 6.55 * lh) * np.log10(d) + _area_correction(f, area))


def cost231_hata(d_m, fc, h_bs, h_ut, area: str = "urban", metropolitan: bool = False):
    """COST 231-Hata median path loss [dB] (TR 43.030 Annex B.2).

    Fitted for 1500 to 2000 MHz; distances and heights as
    :func:`okumura_hata`. ``metropolitan`` adds the 3 dB of large city
    centres. The source allows the two open-area corrections up to 2 GHz;
    suburban centres use the urban formula, so ``"suburban"`` is refused."""
    if area == "suburban":
        raise ValueError("COST 231-Hata covers suburban centres with area='urban'")
    d, f = np.asarray(d_m, float) / 1000, np.asarray(fc, float) / 1e6
    _check("frequency", f, 1500, 2000, "MHz")
    _check("distance", d, 1, 20, "km")
    _check("base station height", h_bs, 30, 200, "m")
    _check("mobile height", h_ut, 1, 10, "m")
    lh = np.log10(h_bs)
    return (46.3 + 33.9 * np.log10(f) - 13.82 * lh - _mobile_height_gain(f, h_ut)
            + (44.9 - 6.55 * lh) * np.log10(d) + (3.0 if metropolitan else 0.0) + _area_correction(f, area))


def _free_space(f, d_km, dh=0.0):
    return 32.4 + 20 * np.log10(f) + 10 * np.log10(d_km ** 2 + dh ** 2 / 1e6)


def extended_hata(d_m, fc, h1, h2, area: str = "urban", short_range: bool = False):
    """Extended Hata median path loss [dB] (ITU-R SM.2028-2 Sec. 6.1).

    30 MHz to 3 GHz and up to 100 km (preferably 40 km). The model is
    reciprocal: the lower antenna counts as the mobile. ``area`` is
    ``"urban"``, ``"suburban"`` or ``"open"``. ``short_range`` uses the height
    correction for short-range devices, meant for antennas at 1.5 to 3 m."""
    if area not in ("urban", "suburban", "open"):
        raise ValueError("area must be 'urban', 'suburban' or 'open'")
    d, f = np.broadcast_arrays(np.asarray(d_m, float) / 1000, np.asarray(fc, float) / 1e6)
    _check("frequency", f, 30, 3000, "MHz")
    _check("distance", d, 0, 100, "km")
    hm, hb = np.maximum(np.minimum(h1, h2), 1.0), np.maximum(np.maximum(h1, h2), 1.0)
    lf, lh = np.log10(f), np.log10(np.maximum(30.0, hb))

    def height(h):
        return ((1.1 * lf - 0.7) * np.minimum(10, h) - (1.56 * lf - 0.8) + np.maximum(0, 20 * np.log10(h / 10)))

    b = height(hb) if short_range else np.minimum(0, 20 * np.log10(hb / 30))
    base = np.select(
        [f <= 150, f <= 1500, f <= 2000],
        [69.6 + 26.2 * np.log10(150) - 20 * np.log10(150 / f), 69.6 + 26.2 * lf, 46.3 + 33.9 * lf],
        46.3 + 33.9 * np.log10(2000) + 10 * np.log10(f / 2000))
    fl = np.log10(np.minimum(np.maximum(150, f), 2000))
    corr = {"urban": 0.0, "suburban": -2 * (fl - np.log10(28)) ** 2 - 5.4,
            "open": -4.78 * fl ** 2 + 18.33 * fl - 40.94}[area]

    def far(x):
        lx = np.log10(np.maximum(x, 20) / 20)
        alpha = 1 + (0.14 + 1.87e-4 * f + 1.07e-3 * hb) * lx ** 0.8
        ld = np.log10(x)
        return (base - 13.82 * lh + (44.9 - 6.55 * lh) * np.sign(ld) * np.abs(ld) ** alpha - height(hm) - b + corr)

    near = _free_space(f, np.maximum(d, 1e-6), hb - hm)
    l40, l100 = _free_space(f, 0.04, hb - hm), far(np.full(d.shape, 0.1))
    w = (np.log10(np.clip(d, 0.04, 0.1)) - np.log10(0.04)) / (np.log10(0.1) - np.log10(0.04))
    loss = np.where(d <= 0.04, near, np.where(d < 0.1, l40 + w * (l100 - l40), far(np.maximum(d, 0.1))))
    return np.maximum(loss, near)[()]


def extended_hata_sigma(d_m, above_roof: bool = True):
    """Standard deviation [dB] of the extended Hata model's log-normal
    shadow fading (ITU-R SM.2028-2 Sec. 6.2)."""
    peak = 12.0 if above_roof else 17.0
    return np.interp(np.asarray(d_m, float), [40, 100, 200, 600], [3.5, peak, peak, 9.0])


def walfisch_ikegami(d_m, fc, h_bs, h_ut, h_roof: float = 15.0, street_width: float = 25.0,
                     building_separation: float = 50.0, orientation: float = 90.0, metropolitan: bool = False,
                     los: bool = False):
    """COST 231 Walfisch-Ikegami path loss [dB] (TR 43.030 Annex B.3).

    Over the roofs of rows of buildings (``los=False``): free space, the last
    roof-to-street diffraction and the screens in between. ``orientation`` is
    the angle [deg] between the street and the direct path. ``los=True`` is
    the street canyon with a free line of sight. Fitted for 800 to 2000 MHz,
    20 m to 5 km, base stations at 4 to 50 m and mobiles at 1 to 3 m."""
    d, f = np.asarray(d_m, float) / 1000, np.asarray(fc, float) / 1e6
    _check("frequency", f, 800, 2000, "MHz")
    _check("distance", d, 0.02, 5, "km")
    _check("base station height", h_bs, 4, 50, "m")
    _check("mobile height", h_ut, 1, 3, "m")
    ld, lf = np.log10(d), np.log10(f)
    if los:
        return 42.6 + 26 * ld + 20 * lf
    if h_roof <= h_ut:
        raise ValueError("the roofs must be higher than the mobile")
    phi = float(orientation)
    if not 0 <= phi <= 90:
        raise ValueError("orientation must lie between 0 and 90 degrees")
    if phi < 35:
        ori = -10 + 0.354 * phi
    elif phi < 55:
        ori = 2.5 + 0.075 * (phi - 35)
    else:
        ori = 4.0 - 0.114 * (phi - 55)
    rts = -16.9 - 10 * np.log10(street_width) + 10 * lf + 20 * np.log10(h_roof - h_ut) + ori
    dh = h_bs - h_roof
    if dh > 0:
        bsh, ka, kd = -18 * np.log10(1 + dh), 54.0, 18.0
    else:
        bsh, ka, kd = 0.0, 54 - 0.8 * dh * np.minimum(d / 0.5, 1), 18 - 15 * dh / h_roof
    kf = -4 + (1.5 if metropolitan else 0.7) * (f / 925 - 1)
    msd = bsh + ka + kd * ld + kf * lf - 9 * np.log10(building_separation)
    return 32.4 + 20 * ld + 20 * lf + np.maximum(rts + msd, 0.0)
