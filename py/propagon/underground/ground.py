"""Soils and rocks, and the natural noise that limits radio through the ground.

* :func:`soil` and :data:`SOILS`: moist soil after Mironov et al. (2009) or Recommendation ITU-R P.527-6 (09/2021), section 5.2;
* :func:`ohmic`: rock or soil at low frequencies, from its permittivity and conductivity;
* :func:`noise_figure`, :func:`magnetic_noise`: lightning around the world and machines, after Recommendation ITU-R P.372-15
  (09/2021), figures 1 and 2 and table 1.
"""
from __future__ import annotations

import math

import numpy as np

from ..dielectrics import _debye

__all__ = ["soil", "ohmic", "SOILS", "noise_figure", "magnetic_noise", "loss_per_metre"]

_C = 299792458.0
_EPS0 = 1 / (4e-7 * math.pi * _C ** 2)

#: Share of sand, clay and silt (%), density of the grains and of the dry soil (g/cm3): P.527-6, table 2.
SOILS = {
    "sandy loam": (51.52, 13.42, 35.06, 2.66, 1.6006),
    "loam": (41.96, 8.53, 49.51, 2.70, 1.5781),
    "silty loam": (30.63, 13.48, 55.89, 2.59, 1.5750),
    "silty clay": (5.02, 47.38, 47.60, 2.56, 1.4758),
}


def soil(moisture: float = 0.2, kind="loam", temperature: float | None = None, grains: float = 2.65, density: float | None = None,
         conductivity: float | None = None, model: str = "mironov"):
    """Permittivity of moist soil as a function of the frequency in Hz, for the ``material`` of a layer or a wall.

    ``moisture``: litres of water in a litre of soil (0.03 bone dry, 0.2 a field, 0.4 soaked). ``kind``: a name from
    :data:`SOILS`, or the shares ``(sand, clay)`` in percent, the rest being silt. ``conductivity``: that of the moist soil at
    low frequencies (S/m) where it is known, above all for salty soil; otherwise it follows from the clay.

    ``model="mironov"``: water bound to the grains and free water, set by the share of clay alone, from measurements of 15 soils
    from 45 MHz to 26.5 GHz at 20 to 22 Celsius (V. L. Mironov, L. G. Kosolapova, S. V. Fomin, IEEE Trans. Geoscience and Remote
    Sensing 47, 2059, 2009; numbers as in the emission model CMEM 5.1 of the ECMWF, https://doi.org/10.5281/zenodo.3516115).
    Soils with the same clay differ in their loss: by a factor of about two at 300 MHz, less at higher frequencies.

    ``model="itu"``: Recommendation ITU-R P.527-6, section 5.2, from 100 MHz to 1,000 GHz. It also takes the ``temperature``
    (15 Celsius), the density of the ``grains`` and the ``density`` of the dry soil (g/cm3, by default from the shares, eq. (57)).
    Below about 1 GHz it gives impossible values for sand, loose soil and dry clay, which raise an error here."""
    if isinstance(kind, str):
        if kind not in SOILS:
            raise ValueError(f"no soil {kind!r}: choose one of {', '.join(SOILS)} or give (sand, clay) in percent")
        sand, clay, _, rs, rb = SOILS[kind]
    else:
        sand, clay = kind
        silt, rs = 100.0 - sand - clay, grains
        if min(sand, clay, silt) < 0:
            raise ValueError("sand and clay are shares of the soil in percent")
        rb = 1.07256 + sum(a * math.log(p) for a, p in ((0.078886, sand), (0.038753, clay), (0.032732, silt)) if p >= 1)
    if density is not None:
        rb = density
    mv = float(moisture)
    if mv <= 0:
        raise ValueError("moisture is the water in a litre of soil and more than 0: bone-dry soil holds about 0.03")
    if mv > 1 - rb / rs + 0.12:
        raise ValueError(f"this soil has room for at most {1 - rb / rs:.2f} litres of water per litre")
    if model == "mironov":
        if temperature is not None and not 15 <= temperature <= 25:
            raise ValueError('this model was measured at 20 to 22 Celsius: for another temperature use model="itu"')
        of = _mironov(mv, clay / 100, conductivity)
    elif model == "itu":
        if temperature is not None and temperature < 0:
            raise ValueError("this is a model of thawed soil: a temperature of at least 0 Celsius, please")
        of = _p527(mv, sand, clay, rs, rb, 15.0 if temperature is None else temperature, conductivity)
    else:
        raise ValueError('model is "mironov" or "itu"')
    of.__name__ = f"soil with {100 * mv:.0f} % water"
    return of


def _mironov(mv, c, conductivity):
    dry = 1.634 - 0.539 * c + 0.2748 * c * c - 1j * (0.03952 - 0.04038 * c)      # refractive index of the dry soil
    most = 0.02863 + 0.30673 * c                                       # water that the grains can bind, litres per litre
    bound, free = min(mv, most), max(mv - most, 0.0)
    # static permittivity, relaxation (s) and conductivity (S/m) of bound and of free water
    kinds = [(79.8 - 85.4 * c + 32.7 * c * c, 1.062e-11 + 3.45e-12 * c, 0.3112 + 0.467 * c), (100.0, 8.5e-12, 0.3631 + 1.217 * c)]

    def permittivity(fc):
        w = 2 * np.pi * np.asarray(fc, float)
        n = dry
        for part, (e0, tau, s) in zip((bound, free), kinds):
            ions = s / (w * _EPS0) if conductivity is None else 0.0
            n = n + part * (np.sqrt(4.9 + (e0 - 4.9) / (1 + 1j * w * tau) - 1j * ions) - 1)
        return n * n - (0.0 if conductivity is None else 1j * conductivity / (w * _EPS0))

    return permittivity


def _p527(mv, sand, clay, rs, rb, celsius, conductivity):
    a = 0.65                                                           # eq. (64)
    solid = (1.01 + 0.44 * rs) ** 2 - 0.062
    b1 = 1.2748 - 0.00519 * sand - 0.00152 * clay
    b2 = 1.33797 - 0.00603 * sand - 0.00166 * clay
    s1 = 0.0467 + 0.2204 * rb - 0.004111 * sand - 0.006614 * clay
    s2 = -1.645 + 1.939 * rb - 0.0225622 * sand + 0.01594 * clay
    es, e1, ei, f1, f2 = _debye(None, celsius)

    def permittivity(fc):
        f = np.asarray(fc, float) / 1e9
        x = f / 1.35
        ions = 18 / f * (rs - rb) / (rs * mv)
        w = (es - e1) / (1 + 1j * f / f1) + (e1 - ei) / (1 + 1j * f / f2) + ei
        real, imag = w.real, -w.imag
        if conductivity is None:
            real, imag = real + ions * x * (s1 - s2) / (1 + x * x), imag + ions * (s2 + (s1 - s2) / (1 + x * x))
            if np.any((real <= 0) | (imag <= 0)):
                raise ValueError("ITU-R P.527-6 gives impossible values for this soil at this frequency (water that amplifies, or "
                                 'has a negative permittivity): use model="mironov", or a higher frequency')
        e = (1 + rb / rs * (solid ** a - 1) + mv ** b1 * real ** a - mv) ** (1 / a)
        e = e - 1j * (mv ** b2 * imag ** a) ** (1 / a)
        return e if conductivity is None else e - 1j * conductivity / (2 * np.pi * f * 1e9 * _EPS0)

    return permittivity


def ohmic(permittivity: float, conductivity: float):
    """Ground with a fixed ``permittivity`` and ``conductivity`` (S/m), as a function of the frequency in Hz."""
    if permittivity < 1 or conductivity < 0:
        raise ValueError("a permittivity of at least 1 and a conductivity of at least 0, please")

    def of(fc):
        return permittivity - 1j * conductivity / (2 * np.pi * np.asarray(fc, float) * _EPS0)

    of.__name__ = f"ground with {permittivity:g} and {conductivity:g} S/m"
    return of


def loss_per_metre(material, fc: float) -> float:
    """Loss (dB) of a flat wave per metre of soil or rock."""
    from .line import _permittivity
    k = 2 * math.pi * fc / _C * np.sqrt(_permittivity(material, fc) + 0j)
    return float(20 / math.log(10) * abs(k.imag))


# Rec. ITU-R P.372-15, read from the printed figures 1 (to 10 kHz: curves B and C) and 2 (from 10 kHz: B and A) with
# their grid, within about 1 dB: frequency (Hz), smallest and largest hourly median of Fa (dB) over the Earth and the year
_ATMOSPHERE = np.array([
    [5, 242.0, 247.4], [8, 238.2, 241.5], [10, 235.3, 239.0], [14, 229.6, 233.5], [20, 223.2, 228.5], [30, 216.9, 224.5],
    [50, 211.7, 219.7], [70, 209.2, 218.1], [100, 206.1, 216.1], [140, 200.3, 213.8], [200, 190.2, 211.0], [300, 179.1, 207.7],
    [400, 172.4, 203.9], [500, 167.4, 200.1], [700, 160.0, 192.8], [1000, 151.8, 184.4], [1500, 139.8, 175.3],
    [2000, 131.0, 171.2], [2300, 127.7, 170.5], [3000, 125.7, 171.2], [4000, 123.8, 173.8], [4500, 123.8, 175.0],
    [5000, 125.9, 175.5], [6000, 134.7, 175.6], [7000, 143.0, 175.2], [8000, 147.2, 174.8], [10000, 148.7, 172.9],
    [15e3, 136.7, 167.2], [20e3, 127.5, 163.7], [30e3, 114.2, 158.5], [50e3, 97.1, 150.9], [66e3, 87.6, 147.3],
    [100e3, 74.2, 141.2], [145e3, 59.7, 135.2], [200e3, 47.2, 129.4], [300e3, 31.4, 122.7], [500e3, 14.0, 113.1],
    [700e3, 5.9, 106.9], [1e6, 1.5, 100.1], [1.2e6, 0.8, 96.4], [1.5e6, 2.0, 91.6], [2e6, 6.5, 85.1], [3e6, 15.4, 75.3],
    [5e6, 23.7, 61.8], [8e6, 27.6, 47.5], [10e6, 26.3, 42.1], [12e6, 23.4, 36.0], [15e6, 16.9, 28.6], [20e6, 1.5, 17.2]])
# table 1: Fa = c - d log10(f / MHz); drawn from 25 kHz for a quiet place, else valid from 0.3 to 250 MHz
_MACHINES = {"city": (76.8, 27.7), "residential": (72.5, 27.7), "rural": (67.2, 27.7), "quiet": (53.6, 28.6)}


def noise_figure(fc, lightning: float = 0.5, place: str = "quiet"):
    """Noise at the surface, ``Fa`` in dB over ``k T0 b`` for a short upright antenna, from 5 Hz to 20 MHz.

    ``lightning``: 0 for the calmest hours on Earth, 1 for the noisiest, in between on the straight line in dB. ``place``:
    ``"quiet"``, ``"rural"``, ``"residential"`` or ``"city"`` adds the noise of machines from 25 kHz up; ``None`` leaves it out.
    The hum of the mains and its harmonics is not part of it: near power lines it can be much stronger."""
    f = np.asarray(fc, float)
    if np.any(f < 5) or np.any(f > 20e6):
        raise ValueError("the curves run from 5 Hz to 20 MHz")
    t = _ATMOSPHERE
    x = np.log(f)
    low, high = (np.interp(x, np.log(t[:, 0]), t[:, i]) for i in (1, 2))
    p = 10 ** ((low + float(lightning) * (high - low)) / 10)
    if place is not None:
        c, d = _MACHINES[place]
        p = p + np.where(f >= 25e3, 10 ** ((c - d * np.log10(f / 1e6)) / 10), 0.0)
    return 10 * np.log10(p)


def magnetic_noise(fc, lightning: float = 0.5, place: str = "quiet"):
    """The same noise as a level magnetic field at the surface, in A/m in a band of 1 Hz (P.372-15 eq. (7) with
    ``H = E / 377 ohm``). Upright loops pick it up from the direction of the storms; a level loop on even ground gets less."""
    f = np.asarray(fc, float)
    e = 10 ** ((noise_figure(f, lightning, place) + 20 * np.log10(f / 1e6) - 95.5) / 20) * 1e-6
    return e / (4e-7 * math.pi * _C)
