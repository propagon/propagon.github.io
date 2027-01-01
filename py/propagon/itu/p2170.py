"""Links on the ground of the Moon: Recommendation ITU-R P.2170-0 (September 2025), the irregular lunar model and the ground of the Moon.

::

    from propagon.itu import p2170, p2170_area

    p2170(x, z, fc=2.1e9, h_tx=10, h_rx=2).attenuation        # dB over free space along a line of heights z at x, both in m
    p2170_area(5e3, fc=2.1e9, h_tx=10, h_rx=2, roughness=90)  # from the roughness of an area alone

    from propagon.itu.p2170 import regolith_density, regolith_permittivity, rock_permittivity

    regolith_permittivity(2.1e9, regolith_density(0.3))       # loose ground 30 cm below the surface, Part C
    rock_permittivity(450e6, density=3.0, temperature=250)    # solid rock

The model is that of Longley and Rice for the Earth (:mod:`propagon.longley_rice`) without air. Six places of the printed text do not fit
the rest, the model that it comes from, or measurements, and are choices here:

* the constant A of the distance over a round world is printed as 63.798. The function G(x) of the same text and the model for the Earth both
  need 8.686 / 0.05751 = 151.03, which is the default; ``constant=63.798`` follows the print. Our reading, not confirmed by the ITU: the
  constant holds a fixed reference radius, that of the Earth, and somebody put in the radius of the Moon. (4 R / 3)^(2/3) 47.713^(1/3) / 1000
  is 151.0 for the Earth and 63.5 for the Moon.
* the angle up to the horizon over rough ground, eq. (A-13), has the other sign before the roughness than the model for the Earth. As printed, hills would lower the
  horizon below that of a smooth Moon, and eq. (A-16) then always takes its second term, thus eq. (A-13) would never have an effect. The default of
  :func:`p2170_area` is the sign of the older model; ``printed=True`` follows the print. Near the south pole the real ground speaks for the older one: 10 m masts at two
  places there have a median loss of 74 and 79 dB over free space at 2 km and 2.4 GHz (:class:`~propagon.fullwave.TerrainWave`, 16 lines each). The older sign gives
  75 and 55 dB, the print 10 dB for both. In smoother areas they differ less: 23 dB in the plain of Apollo 11 against 12 and 8 dB, 12 dB in the valley of Apollo 17 against 24
  and 9 dB. Our reading, not confirmed by the ITU.
* ``location``: the text adds sigma times the inverse of the complementary normal distribution, which gives *less* loss for a larger share of
  the places. Here the loss that is not exceeded grows with the share, as the words say.
* Part B leaves out how to get the roughness from the line, and its step 4 gives a length of zero behind a single ridge. The ten steps of
  Part A are used for both.
* the mixture of soil and rock, eq. (C-16): with a share of 1 the printed formula does not give the rock back. With 2 - 3 V in place of
  2 (1 - V) it does, and it is then the usual formula for spheres (Bruggeman's). :func:`mixed_permittivity` uses that; ``printed=True`` follows
  the print. For rock of 8 in soil of 3 the print gives 7 % more at a share of 0.3 and 16 % more at 1.
* the loss of the loose ground, eq. (C-7), rises steeply with frequency: 0.07 at 19 GHz and 0.47 at 37 GHz for 1.7 g/cm3 and 19 % of iron and
  titanium oxides. The microwave radiometer of Chang'E-2 found 0.009 to 0.013 at both (see :func:`propagon.planets.lunar_soil`). Up to about
  8 GHz the two agree within a factor of 3. The functions here follow the print.

The loss over a line is a median over many similar lines. At places in view over rough ground it is often much too high, because the text uses
the height of the antenna over the ground at its foot. ``heights="terrain"`` takes horizons and heights as the model for the Earth does: over a straight line
fitted to the ground, the whole line in view and the part in front of each antenna behind a hill. That is not in the Recommendation. Against
:class:`propagon.fullwave.TerrainWave` along 64 lines of real ground (0.75 to 4.75 km, 10 m mast, 433 MHz and 2.4 GHz) the text is 12 dB too high at places in view
(median; rms 14 dB) and ``"terrain"`` right in the middle (rms 5 dB). At hidden places both are 4 to 5 dB too low, with an rms of 16 dB (``tools/check_planets.py p2170``).
For one given line, :class:`~propagon.fullwave.TerrainWave` is the better tool."""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

__all__ = ["p2170", "p2170_area", "LunarLoss", "regolith_depth", "regolith_density", "regolith_permittivity", "rock_permittivity", "mixed_permittivity"]

C = 299792458.0
MOON_RADIUS = 1737400.0


@dataclass
class LunarLoss:
    """``attenuation`` in dB over free space, ``loss`` in dB between antennas of 0 dBi, ``mode`` (``"line-of-sight"`` or ``"diffraction"``: the
    range of the model, not whether the two ends see each other), ``roughness`` in m, ``horizons`` in m, ``spread``: sigma over locations in dB."""

    attenuation: float
    loss: float
    mode: str
    roughness: float
    horizons: tuple
    spread: float


def _knife(v):
    """Loss in dB at an edge: Fresnel's integral, eq. (B-28)."""
    from scipy.special import erfcx
    q = math.sqrt(math.pi) / 2 * (1 - 1j) * v                                       # erfc(q) = exp(-q^2) erfcx(q), and |exp(-q^2)| = 1
    return -20 * math.log10(abs(erfcx(q)) / 2)


def _g(x):
    return 0.05751 * x - 10 * math.log10(x)


def _f(x, k):
    """Gain of height, eqs. (B-87) to (B-90). The first x in "2.5 x 10^-5 x^2" of (B-90) is a multiplication sign, not the variable."""
    f1 = 40 * math.log10(max(x, 1.0)) - 117
    if x <= 200:
        if k < 1e-5 or x * (-math.log10(k)) ** 3 > 450:
            return f1
        return 2.5e-5 * x * x / k + 20 * math.log10(k) - 15
    if x < 2000:
        return _g(x) + 0.013 * x * math.exp(-x / 200) * (f1 - _g(x))
    return _g(x)


def _rough(s, dh):
    return dh * (1 - 0.8 * math.exp(-s / 5e4))


def _attenuation(d, k, he, hg, dl, angles, zg, dh, constant):
    """Eqs. (B-11) to (B-82): median loss in dB over free space, and the range that it comes from."""
    ae, lam = MOON_RADIUS, 2 * math.pi / k
    dls, dlt = sum(math.sqrt(2 * h * ae) for h in he), sum(dl)
    te = max(sum(angles), -dlt / ae)

    def diffraction(s):
        th = te + s / ae
        nu = [th / 2 * math.sqrt(2 * v * (s - dlt) / (lam * (s - dlt + v))) for v in dl]
        gam = [th / (s - dlt)] + [2 * h / v ** 2 for h, v in zip(he, dl)]
        al = [(k / g) ** (1 / 3) for g in gam]
        kk = [1 / (a * abs(zg)) for a in al]
        x1, x2 = (constant * (1.607 - kk[j]) * al[j] * gam[j] * dl[j - 1] for j in (1, 2))
        x0 = constant * (1.607 - kk[0]) * al[0] * th + x1 + x2
        rounded = _g(x0) - _f(x1, kk[1]) - _f(x2, kk[2]) - 20
        q = min(_rough(s, dh) / lam, 1000.0) * (math.sqrt(he[0] * he[1] / (hg[0] * hg[1])) + (dlt + ae * te) / s)
        w = 1 / (1 + 0.1 * math.sqrt(max(q, 0.0)))
        return (1 - w) * (_knife(nu[0]) + _knife(nu[1])) + w * rounded

    xae = (k / ae ** 2) ** (-1 / 3)
    d3 = max(dls, dlt + 1.3787 * xae)
    d4 = d3 + 2.7574 * xae
    a3, a4 = diffraction(d3), diffraction(d4)
    md = (a4 - a3) / (d4 - d3)
    aed = a3 - md * d3
    if d > dls:
        return aed + md * d, "diffraction"

    def los(s):
        sin = sum(he) / math.hypot(s, sum(he))
        r = _rough(s, dh)
        sigma = r / 1.282 * math.exp(-r ** 0.25 / 2)
        ref = (sin - zg) / (sin + zg) * math.exp(-k * sigma * sin)
        if abs(ref) < max(0.5, math.sqrt(sin)):
            ref *= math.sqrt(sin) / abs(ref)
        delta = 2 * k * he[0] * he[1] / s
        if delta > math.pi / 2:
            delta = math.pi - (math.pi / 2) ** 2 / delta
        w = 1 / (1 + 47.7 * k * dh / max(1e4, dls))
        return (1 - w) * (aed + md * s) - w * 20 * math.log10(max(abs(1 + ref * cmath.exp(1j * delta)), 1e-9))

    d2, a2 = dls, aed + md * dls
    d0 = 1.908 * k * he[0] * he[1]
    if aed >= 0:
        d0 = min(d0, dlt / 2)
        d1 = 0.75 * d0 + dlt / 4
    else:
        d1 = max(-aed / md, dlt / 4)
    k1 = k2 = None
    if d0 < d1:
        a0, a1 = los(d0), los(d1)
        k2 = max(0.0, ((a1 - a0) * (d2 - d0) - (a2 - a0) * (d1 - d0)) / ((d2 - d0) * math.log(d1 / d0) - (d1 - d0) * math.log(d2 / d0)))
        if k2 > 0 or aed >= 0:
            k1 = (a2 - a0 - k2 * math.log(d2 / d0)) / (d2 - d0)
            if k1 < 0:
                k1, k2 = 0.0, (a2 - a0) / math.log(d2 / d0)
                if k2 < 0:
                    k1, k2 = md, 0.0
    if k1 is None:
        k1, k2 = (a2 - los(d1)) / (d2 - d1), 0.0
        if k1 <= 0:
            k1 = md
    return max(0.0, a2 - k1 * d2 + k1 * d + k2 * math.log(d / dls)), "line-of-sight"


def _finish(d, fc, median, mode, dh, dl, location):
    k = 2 * math.pi * fc / C
    spread = 10 * k * _rough(d, dh) / (k * _rough(d, dh) + 13)
    a = median + spread * NormalDist().inv_cdf(location)
    return LunarLoss(a, a + 20 * math.log10(4 * math.pi * d * fc / C), mode, dh, tuple(dl), spread)


def _inputs(fc, h, permittivity, pol, location, fixed):
    if not 20e6 <= fc <= 37e9:
        raise ValueError("P.2170 is for 20 MHz to 37 GHz")
    if not all(0.5 <= v <= 3000 for v in h):
        raise ValueError("P.2170 is for antennas 0.5 m to 3 km high")
    if not 0 < location < 1:
        raise ValueError("location is a share between 0 and 1")
    if pol not in ("vertical", "horizontal"):
        raise ValueError('pol is "vertical" or "horizontal"')
    e = complex(permittivity)
    e = complex(e.real, abs(e.imag))                                                # the sign that belongs to exp(+i delta) in eq. (B-82)
    fixed = (fixed, fixed) if isinstance(fixed, bool) else tuple(fixed)
    return e, fixed


def _impedance(e, sin, pol):
    root = cmath.sqrt(e - 1 + sin * sin)
    return root / e if pol == "vertical" else root


def _raised(hg, fixed, dh):
    """Effective heights, eqs. (B-7) to (B-10)."""
    out = []
    for h, f in zip(hg, fixed):
        b = 9 * math.sin(math.pi / 2 * min(h / 5, 1)) + 1
        out.append(h + b * math.exp(-2 * h / dh) if f and dh > 0 else h)
    return out


def p2170(x, z, fc: float, h_tx: float, h_rx: float, permittivity: complex = 2.0, pol: str = "vertical", location: float = 0.5, fixed=False,
          constant: float = 151.03, heights: str = "ground") -> LunarLoss:
    """Loss between two antennas on the Moon along a line of ground (Part B, point to point).

    ``x`` in m, evenly spaced and at most 100 m apart, and ``z`` the heights in m over the sphere of the Moon, as from
    :func:`propagon.planets.fetch_profile`. ``h_tx``, ``h_rx``: antennas over the ground. ``permittivity`` of the ground (2.0 without better
    knowledge). ``location``: share of similar lines on which the loss is not exceeded. ``fixed``: the ends stand on chosen good places
    (one value or two). ``constant`` and ``heights``: see the top of this module. For 0.1 to 500 km."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    n = len(x)
    if x.ndim != 1 or x.shape != z.shape or n < 5 or not np.allclose(np.diff(x), (x[-1] - x[0]) / (n - 1), rtol=1e-3):
        raise ValueError("x and z are lines of at least 5 evenly spaced points")
    if heights not in ("ground", "terrain"):
        raise ValueError('heights is "ground" or "terrain"')
    x, hg = x - x[0], (float(h_tx), float(h_rx))
    d, step = float(x[-1]), float(x[1])
    if not 100 <= d <= 500e3 or step > 100 * (1 + 1e-6):
        raise ValueError("P.2170 is for lines of 0.1 to 500 km with points at most 100 m apart")
    e, fixed = _inputs(fc, hg, permittivity, pol, location, fixed)
    ends = z[0] + hg[0], z[-1] + hg[1]
    if heights == "terrain":
        from ..longley_rice import _profile_geometry
        angles, dl, he, dh = _profile_geometry(z, step, 1 / MOON_RADIUS, hg)
    else:
        dl, angles, dh = _horizons(x, z, d, ends, hg)
        he = _raised(hg, fixed, dh)
    k = 2 * math.pi * fc / C
    psi = abs(ends[1] - ends[0]) / math.hypot(d, ends[1] - ends[0])
    median, mode = _attenuation(d, k, he, hg, dl, angles, _impedance(e, psi, pol), dh, constant)
    return _finish(d, fc, median, mode, dh, dl, location)


def _horizons(x, z, d, ends, hg):
    """Distances and angles of the two horizons as in step 4 of Part B, and the roughness for long lines as in the ten steps of Part A."""
    dl, angles = [], []
    for y, s, here in ((z[1:-1], x[1:-1], ends[0]), (z[1:-1], d - x[1:-1], ends[1])):
        a = (y - here) / s - s / (2 * MOON_RADIUS)
        i = int(np.argmax(a))
        dl.append(float(s[i]))
        angles.append(float(a[i]))
    cut = [min(15 * h, 0.1 * v) for h, v in zip(hg, dl)]
    use = (x >= cut[0]) & (x <= d - cut[1])
    line = np.polyfit(x[use], z[use], 1)
    left = np.sort(z[use] - np.polyval(line, x[use]))
    drop = int(0.1 * len(left))
    left = left[drop:len(left) - drop]
    length = d - sum(cut)
    dh = float(left[-1] - left[0]) / (1 - 0.8 * math.exp(-length / 5e4))
    return dl, angles, dh if dh >= 1e-6 else 0.0                                     # 0: smooth


def _angles(he, dl, dh, printed=False):
    """Eq. (A-13), with the sign of the model for the Earth or as printed: see the top of this module."""
    s = [math.sqrt(2 * h * MOON_RADIUS) for h in he]
    return [((-0.65 if printed else 0.65) * dh * (a / b - 1) - 2 * h) / a for h, a, b in zip(he, s, dl)]


def p2170_area(distance: float, fc: float, h_tx: float, h_rx: float, roughness: float = 3000.0, permittivity: complex = 2.0, pol: str = "vertical",
               location: float = 0.5, fixed=False, constant: float = 151.03, printed: bool = False) -> LunarLoss:
    """Loss between two antennas ``distance`` m apart on the Moon, from the ``roughness`` of the area in m (Part A, point to area).

    ``roughness``: the span between the lowest and highest tenth of the ground around a fitted line, for long lines. Table 2 of the
    Recommendation gives up to 1,500 m for smooth land, 3,000 m on average, more than 5,000 m for the most rugged. ``printed=True``: with the sign of
    eq. (A-13) as printed (see the top of this module). For 0.5 to 500 km; the other arguments are those of :func:`p2170`."""
    if not 500 <= distance <= 500e3:
        raise ValueError("P.2170 is for 0.5 to 500 km here")
    hg, dh = (float(h_tx), float(h_rx)), float(roughness)
    e, fixed = _inputs(fc, hg, permittivity, pol, location, fixed)
    he = _raised(hg, fixed, dh)
    dl = [math.sqrt(2 * h * MOON_RADIUS) * math.exp(-0.07 * math.sqrt(dh / max(h, 5.0))) for h in he]
    median, mode = _attenuation(float(distance), 2 * math.pi * fc / C, he, hg, dl, _angles(he, dl, dh, printed), _impedance(e, 0.0, pol), dh, constant)
    return _finish(float(distance), fc, median, mode, dh, dl, location)


# ---- Part C: the ground ----------------------------------------------------------------
def regolith_depth(elevation):
    """Depth in m of the loose ground at places ``elevation`` m above the sphere of 1737.4 km, eq. (C-1): 1 m in the lowest plains, 18 m in the
    highlands."""
    return 9.5 + 8.5 * np.tanh((np.asarray(elevation, float) + 1200) / 1632.5)


def regolith_density(depth):
    """Density in g/cm3 of the loose ground ``depth`` m below the surface, eq. (C-4): 1.10 at the top, 1.71 at 10 cm, 1.88 below 2 m."""
    z = np.asarray(depth, float)
    return 1.890 * (0.0169 + z) / (0.0290 + z)


def regolith_permittivity(fc: float, density=1.7, iron_titanium: float = 19.0):
    """Complex relative permittivity of the loose ground at ``fc`` (Hz) between 1 MHz and 37 GHz, eqs. (C-5) to (C-7): ``density`` in g/cm3,
    ``iron_titanium``: FeO and TiO2 together in percent of the weight (19 in the figures of the Recommendation). Losses are a negative imaginary
    part. Above about 8 GHz the loss is far higher than measured, see the top of this module."""
    rho = np.asarray(density, float)
    e = 1.919 ** rho
    return e - 1j * e * 10 ** ((0.0272 * fc / 1e9 + 0.2967) * rho + 0.027 * iron_titanium - 3.058)


def rock_permittivity(fc: float, density=3.0, temperature: float = 250.0, iron_titanium: float = 11.0):
    """Complex relative permittivity of solid rock of the Moon, eqs. (C-8) to (C-11): ``density`` 2 to 3.3 g/cm3, ``temperature`` in K sets
    the conductivity (1e-11 S/m at 250 K), which matters only below about 1 kHz."""
    rho, f = np.asarray(density, float), fc / 1e9
    e = 1.919 ** rho
    sigma = 3e-14 * math.exp(0.0230 * temperature)
    return e - 1j * e * (10 ** ((0.0086 * f + 0.1833) * rho + 0.038 * iron_titanium - 3.26) + 17.984 * sigma / (e * f))


def mixed_permittivity(soil, rock, share, printed: bool = False):
    """Permittivity of loose ground with a ``share`` (0 to 1) of its volume in rocks, taken as spheres, eqs. (C-14) to (C-17).
    ``printed=True``: with eq. (C-16) as printed, which does not give the rock back for a share of 1."""
    soil, rock, v = np.asarray(soil, complex), np.asarray(rock, complex), np.asarray(share, float)
    b = -(2 * (1 - v) if printed else 2 - 3 * v) * soil + (1 - 3 * v) * rock
    return (-b + np.sqrt(b * b + 8 * soil * rock)) / 4
