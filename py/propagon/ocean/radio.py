"""Radio and magnetic links under water, between the water and the air, and along the seabed.

Sea water conducts, thus radio fades within metres: by 55 dB over the depth in which its wave turns once. What is left are links of some metres
to some tens of metres at low frequencies, with loops or with bare electrodes, and very low frequencies from land that reach submarines below
the surface. A field near a loop is not a wave yet, and air above and sand below carry a part of it further than the water does. This module
solves Maxwell's equations for the whole of it: small antennas of any direction in flat layers of air, sea and seabed (Sommerfeld's integrals,
in the form of transmission lines of Michalski and Mosig, IEEE Trans. Antennas Propagat. 45, 508, 1997)::

    sea = ocean.RadioSea(depth=4, conductivity=4.5, seabed=(1.0, 3.5))
    E, H = sea.field(50e3, source=(0, 0, 3.9), receiver=(5, 0, 3.9), magnetic=(0, 0, 1))
    loop = ocean.Loop(radius=0.22, turns=10)
    sea.transfer_db(50e3, loop, loop, source=(0, 0, 3.98), receiver=(5, 0, 3.98))

Places are ``(x, y, depth)`` in m with the depth downward; a negative depth is a height above the water. Time convention ``exp(+j w t)``, thus loss is a
negative imaginary part of the permittivity.

:func:`long_wave` gives the field of a station on land for 10 to 60 kHz over thousands of kilometres, between the sea and the ionosphere, and
:func:`deep_wave` for 40 to 300 Hz, which reach submarines more than 100 m deep. :func:`below_surface` is what is left of them in the water, and
:func:`listen_below` how well a submarine hears them through the noise of the thunderstorms of the world (Recommendation ITU-R P.372-16).

Limits: a flat surface without waves, antennas much smaller than their distance, seabed and water that are the same everywhere.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from ..fullwave.ground import _root, bessel_j012
from .water import conductivity as _sigma
from .water import permittivity as _eps

__all__ = ["RadioSea", "Loop", "Electrodes", "skin_depth", "long_wave", "deep_wave", "below_surface", "thermal_noise_dbm", "storm_noise", "storm_field",
           "listen_below"]

MU0, EPS0 = 4e-7 * math.pi, 8.8541878128e-12
_X, _W = np.polynomial.legendre.leggauss(10)


def _lines(kr, w, eps, edge, zs, zr, s, r):
    """Voltages and currents of the two transmission lines that stand for one plane wave, at ``zr`` in layer ``r`` from sources of 1 A and of 1 V at
    ``zs`` in layer ``s``. Heights upward, layers from the top. In the layer of the source without the wave that comes straight from it. Shape (line, ...)."""
    n = len(eps)
    kz = [_root(w * w * MU0 * EPS0 * e - kr * kr) for e in eps]
    z = [np.stack([q / (w * EPS0 * e), w * MU0 / q]) for q, e in zip(kz, eps)]
    thick = [None] + [edge[j - 1] - edge[j] for j in range(1, n - 1)] + [None]
    up, down = [0.0] * n, [0.0] * n                                                      # reflection at the upper and at the lower edge of every layer
    for j in range(1, n):
        q = (z[j - 1] - z[j]) / (z[j - 1] + z[j])
        t = up[j - 1] * np.exp(-2j * kz[j - 1] * thick[j - 1]) if j > 1 else 0.0
        up[j] = (q + t) / (1 + q * t)
    for j in range(n - 2, -1, -1):
        q = (z[j + 1] - z[j]) / (z[j + 1] + z[j])
        t = down[j + 1] * np.exp(-2j * kz[j + 1] * thick[j + 1]) if j < n - 2 else 0.0
        down[j] = (q + t) / (1 + q * t)
    k, zc = kz[s], z[s]
    above = edge[s - 1] - zs if s > 0 else math.inf
    below = zs - edge[s] if s < n - 1 else math.inf
    ru = up[s] * np.exp(-2j * k * above) if s > 0 else 0.0
    rd = down[s] * np.exp(-2j * k * below) if s < n - 1 else 0.0
    out = []
    for au, ad in ((zc / 2, zc / 2), (0.5, -0.5)):
        many = 1 - ru * rd
        high, low = (au + rd * ad) / many, (ad + ru * au) / many                         # all that runs up above, and down below the source
        if r == s:
            d = zr - zs
            if d >= 0:
                a, b = (high - au) * np.exp(-1j * k * d), up[s] * high * np.exp(-1j * k * (2 * above - d)) if s > 0 else 0.0
            else:
                b, a = (low - ad) * np.exp(1j * k * d), down[s] * low * np.exp(-1j * k * (2 * below + d)) if s < n - 1 else 0.0
            out += [a + b, (a - b) / zc]
        elif r < s:
            v = high * np.exp(-1j * k * above) * (1 + up[s])
            for j in range(s - 1, r - 1, -1):
                back = up[j] * np.exp(-2j * kz[j] * thick[j]) if j > 0 else 0.0
                a = v / (1 + back)
                if j == r:
                    d = zr - edge[j]
                    b = a * up[j] * np.exp(-1j * kz[j] * (2 * thick[j] - d)) if j > 0 else 0.0
                    a = a * np.exp(-1j * kz[j] * d)
                    out += [a + b, (a - b) / z[j]]
                else:
                    v = a * np.exp(-1j * kz[j] * thick[j]) * (1 + up[j])
        else:
            v = low * np.exp(-1j * k * below) * (1 + down[s])
            for j in range(s + 1, r + 1):
                back = down[j] * np.exp(-2j * kz[j] * thick[j]) if j < n - 1 else 0.0
                a = v / (1 + back)
                if j == r:
                    d = edge[j - 1] - zr
                    b = a * down[j] * np.exp(-1j * kz[j] * (2 * thick[j] - d)) if j < n - 1 else 0.0
                    a = a * np.exp(-1j * kz[j] * d)
                    out += [a + b, (b - a) / z[j]]
                else:
                    v = a * np.exp(-1j * kz[j] * thick[j]) * (1 + down[j])
    return out                                                                           # V and I from 1 A, V and I from 1 V


#: row (Ex Ey Ez Hx Hy Hz), column (Jx Jy Jz Mx My Mz), order of the Bessel function; the receiver lies in the direction x
_ENTRIES = ((0, 0, 0), (0, 0, 2), (1, 1, 0), (1, 1, 2), (0, 2, 1), (2, 0, 1), (2, 2, 0), (0, 4, 0), (0, 4, 2), (1, 3, 0), (1, 3, 2), (1, 5, 1), (2, 4, 1),
            (3, 3, 0), (3, 3, 2), (4, 4, 0), (4, 4, 2), (3, 1, 0), (3, 1, 2), (4, 0, 0), (4, 0, 2), (3, 5, 1), (4, 2, 1), (5, 3, 1), (5, 1, 1), (5, 5, 0))


def _integrands(kr, w, eps, edge, zs, zr, s, r):
    vi, ii, vv, iv = _lines(kr, w, eps, edge, zs, zr, s, r)
    e1, e2, m = kr / (w * EPS0 * eps[s]), kr / (w * EPS0 * eps[r]), kr / (w * MU0)
    a, b, c, d, f, g, h, q = vi[0] + vi[1], vi[0] - vi[1], vv[0] + vv[1], vv[0] - vv[1], iv[1] + iv[0], iv[1] - iv[0], ii[1] + ii[0], ii[1] - ii[0]
    j = -1j
    return np.stack([-a / 2, b / 2, -a / 2, -b / 2, j * e1 * vv[0], j * e2 * ii[0], -e1 * e2 * iv[0], -c / 2, d / 2, c / 2, d / 2, -j * m * vi[1],
                     j * e2 * iv[0], -f / 2, g / 2, -f / 2, -g / 2, h / 2, -q / 2, -h / 2, -q / 2, j * m * ii[1], j * e1 * iv[0], j * m * vv[1],
                     -j * m * vi[1], -m * m * vi[1]]) * kr / (2 * np.pi)


_ORDER = np.array([e[2] for e in _ENTRIES])


def _extrapolate(part, x):
    """Limit of the sums over panels whose signs alternate (Sidi's W algorithm). ``part`` (entries, panels), ``x``: ends of the panels."""
    total = np.cumsum(part, 1)
    om, xi = part[:, 1:], x[:-1]
    with np.errstate(all="ignore"):
        m, n = total[:, :-1] / om, 1 / om
        for q in range(1, om.shape[1]):
            d = 1 / xi[q:] - 1 / xi[:-q]
            m, n = np.diff(m, axis=1) / d, np.diff(n, axis=1) / d
        got = (m / n)[:, 0]
    small = np.abs(om).min(1) <= 1e-14 * (np.abs(total).max(1) + 1e-300)
    return np.where(small | ~np.isfinite(got), total[:, -1], got)


def _path(k, rho, fall, end, soft=False):
    """Way through the plane of horizontal wave numbers, above all branch points ``k``, and its weights, from 0 to ``end`` on the real axis. ``rho``: longest
    distance, ``fall``: height over which the waves decay. ``soft``: fade out from half the way on."""
    lift = min(0.5 * max(float(np.abs(k).min()), 1e-9), 2 / max(rho, 1e-9))              # the way runs this far above the real axis
    far = max(rho, 0.25 * fall, 1e-6)
    marks, x = [0.0], 0.0
    while x < end:
        near = float(np.abs(x + 1j * lift - k).min())
        x = min(x + min(0.7 * near, 4 / far), end)
        marks.append(x)
    marks = np.array(marks)
    half = np.diff(marks) / 2
    way = ((marks[:-1] + half)[:, None] + half[:, None] * _X).ravel() + 1j * lift
    wt = (half[:, None] * _W).ravel().astype(complex)
    first, last = 0.5j * lift * (1 + _X), end + 0.5j * lift * (1 - _X)
    if soft:
        t = np.clip((way.real / end - 0.5) / 0.5, 0, 1)
        return np.concatenate([first, way]), np.concatenate([0.5j * lift * _W, wt * (1 - t ** 3 * (10 - 15 * t + 6 * t * t))])
    return np.concatenate([first, way, last]), np.concatenate([0.5j * lift * _W, wt, -0.5j * lift * _W])


def _dyad(w, eps, edge, zs, zr, s, r, rho):
    """Fields (Ex Ey Ez Hx Hy Hz) from unit currents (Jx Jy Jz Mx My Mz), at the distance ``rho`` in the direction x, without the straight wave
    where both ends lie in the same layer."""
    k = np.array([_root(w * w * MU0 * EPS0 * e) for e in eps])
    if s == r:
        gaps = ([2 * edge[s - 1] - zs - zr] if s > 0 else []) + ([zs + zr - 2 * edge[s]] if s < len(eps) - 1 else [])
        fall = max(min(gaps), 0.0) if gaps else 0.0
    else:
        fall = abs(zs - zr)
    end = 1.2 * float(k.real.max()) + 2 * max(float(np.abs(k).min()), 1e-9)
    way, wt = _path(k, rho, fall, end)
    total = np.zeros(len(_ENTRIES), complex)
    for c in range(0, len(way), 40000):
        kr = way[c:c + 40000]
        f, jn = _integrands(kr, w, eps, edge, zs, zr, s, r), np.stack(bessel_j012(kr * rho))
        total += (f * jn[_ORDER] * wt[c:c + 40000]).sum(1)
    step = math.pi / max(rho, 0.25 * fall, 1e-6)                                         # the rest: waves that only reach near places
    need = 40 / fall / step if fall > 0 else math.inf
    count = int(min(max(need, 4), 24))
    ends = end + step * np.arange(count + 1)
    kr = (ends[:-1, None] + step * (_X + 1) / 2).ravel()
    f, jn = _integrands(kr + 0j, w, eps, edge, zs, zr, s, r), np.stack(bessel_j012(kr * rho))
    part = (f * jn[_ORDER]).reshape(len(_ENTRIES), count, -1) @ (step / 2 * _W)
    total += part.sum(1) if need <= 24 else _extrapolate(part, ends[1:])
    out = np.zeros((6, 6), complex)
    for (a, b, _), v in zip(_ENTRIES, total):
        out[a, b] += v
    return out


def _straight(w, eps, d):
    """The same in a medium without edges, ``d``: vector from source to receiver."""
    k = _root(w * w * MU0 * EPS0 * eps)
    r = float(np.linalg.norm(d))
    u, g = d / r, np.exp(-1j * k * r) / (4 * np.pi * r)
    q = k * r
    both = g * ((1 - 1j / q - 1 / q ** 2) * np.eye(3) + (-1 + 3j / q + 3 / q ** 2) * np.outer(u, u))
    cross = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]]) * -g * (1j * k + 1 / r)
    out = np.zeros((6, 6), complex)
    out[:3, :3], out[3:, 3:] = -1j * w * MU0 * both, -1j * w * EPS0 * eps * both
    out[3:, :3], out[:3, 3:] = cross, -cross
    return out


def _fields(fc, eps, edge, source, receiver, electric, magnetic):
    """``eps`` from the top layer down, ``edge``: heights of the edges, places with the height upward."""
    w = 2 * math.pi * fc
    d = np.asarray(receiver, float) - np.asarray(source, float)
    s, r = (int(np.sum(np.asarray(edge) >= p[2])) if len(edge) else 0 for p in (source, receiver))
    rho, phi = math.hypot(d[0], d[1]), math.atan2(d[1], d[0])
    c, q = math.cos(phi), math.sin(phi)
    turn = np.array([[c, q, 0], [-q, c, 0], [0, 0, 1.0]])
    both = np.block([[turn, np.zeros((3, 3))], [np.zeros((3, 3)), turn]])
    g = _dyad(w, eps, edge, source[2], receiver[2], s, r, rho) if len(eps) > 1 else np.zeros((6, 6), complex)
    if s == r:
        if np.linalg.norm(d) == 0:
            raise ValueError("source and receiver are at the same place")
        g = g + _straight(w, eps[s], turn @ d)
    cur = np.concatenate([np.asarray(electric, complex), 1j * w * MU0 * np.asarray(magnetic, complex)])
    f = both.T @ (g @ (both @ cur))
    return f[:3], f[3:]


def skin_depth(fc, conductivity: float = 4.0, permittivity: float = 80.0):
    """Way in m over which a wave in the water falls by 8.7 dB. Good up to about 500 MHz; above, the molecules of the water take up more than its salt,
    see :func:`~propagon.ocean.permittivity`."""
    w = 2 * np.pi * np.asarray(fc, float)
    return -1 / _root(w * w * MU0 * EPS0 * (permittivity - 1j * conductivity / (w * EPS0))).imag


def thermal_noise_dbm(bandwidth: float, noise_figure: float = 0.0, temperature: float = 290.0) -> float:
    """Heat noise in dBm of a receiver. Noise from storms and machines is not in it; near the surface it is stronger below some 100 kHz."""
    return 10 * math.log10(1.380649e-23 * temperature * bandwidth) + 30 + noise_figure


@dataclasses.dataclass(frozen=True)
class Loop:
    """Round coil: ``radius`` in m, ``turns`` of copper wire with the diameter ``wire`` in m, ``bundle``: radius of the bundle of wires in m (default a
    tenth of ``radius``), ``axis``: its direction, (0, 0, 1) for a coil that lies flat. ``tuned``: a capacitor takes out its inductance at the frequency in use."""

    radius: float = 0.2
    turns: int = 10
    wire: float = 1e-3
    bundle: float | None = None
    axis: tuple = (0.0, 0.0, 1.0)
    tuned: bool = False

    @property
    def area(self) -> float:
        """Area of all turns together in m2."""
        return self.turns * math.pi * self.radius ** 2

    @property
    def inductance(self) -> float:
        """In H, for a thin round bundle."""
        return MU0 * self.turns ** 2 * self.radius * (math.log(8 * self.radius / (self.bundle or self.radius / 10)) - 1.75)

    def impedance(self, fc, conductivity: float = 0.0):
        """In ohm, with the copper (its skin effect, not that of the neighbouring turns) and with what the coil loses in water of this ``conductivity``
        around it: ``conductivity (w mu0 A)^2 / (6 pi radius)``, from the field of a small coil outside a ball of its own radius."""
        w = 2 * np.pi * np.asarray(fc, float)
        a, d = self.wire / 2, np.sqrt(2 / (w * MU0 * 5.8e7))
        ring = np.where(d < a, 2 * a * np.minimum(d, a) - np.minimum(d, a) ** 2, a * a) * math.pi
        copper = 2 * math.pi * self.radius * self.turns / (5.8e7 * ring)
        water = conductivity * (w * MU0 * self.area) ** 2 / (6 * math.pi * self.radius)
        return copper + water + (0 if self.tuned else 1j * w * self.inductance)

    def moment(self, current=1.0):
        a = np.asarray(self.axis, float)
        return self.area * current * a / np.linalg.norm(a)


@dataclasses.dataclass(frozen=True)
class Electrodes:
    """Two bare plates in the water, ``length`` in m apart, joined by an insulated wire along ``axis``: current flows through the water itself.
    ``plate``: radius of a ball with the same surface, for the resistance."""

    length: float = 1.0
    plate: float = 0.05
    axis: tuple = (1.0, 0.0, 0.0)

    def impedance(self, fc, conductivity: float = 4.0):
        return np.asarray(1 / (2 * math.pi * conductivity * self.plate) + 0j)

    def moment(self, current=1.0):
        a = np.asarray(self.axis, float)
        return self.length * current * a / np.linalg.norm(a)


class RadioSea:
    """Air above, sea, and seabed below, for antennas in any of them.

    ``depth`` in m, None: without a seabed. Water from ``temperature`` and ``salinity`` (ITU-R P.527-6), or with a given ``conductivity`` in S/m and
    relative ``permittivity``. ``seabed``: its conductivity in S/m and relative permittivity. ``air=False``: water without a surface."""

    def __init__(self, depth: float | None = None, temperature: float = 15.0, salinity: float = 35.0, conductivity: float | None = None,
                 permittivity: float | None = None, seabed=(1.0, 3.5), air: bool = True):
        self.depth, self.temperature, self.salinity, self.seabed, self.air = depth, temperature, salinity, seabed, air
        self.conductivity = float(_sigma(temperature, salinity)) if conductivity is None else conductivity
        self._given = conductivity is not None or permittivity is not None
        self.permittivity = 80.0 if permittivity is None else permittivity

    def water(self, fc) -> complex:
        """Complex relative permittivity of the water."""
        if self._given:
            return complex(self.permittivity, -self.conductivity / (2 * math.pi * fc * EPS0))
        return complex(_eps(fc, self.temperature, self.salinity))

    def _layers(self, fc):
        eps, edge = [self.water(fc)], []
        if self.air:
            eps, edge = [1.0 + 0j] + eps, [0.0]
        if self.depth is not None:
            eps, edge = eps + [complex(self.seabed[1], -self.seabed[0] / (2 * math.pi * fc * EPS0))], edge + [-float(self.depth)]
        return eps, edge

    def field(self, fc, source, receiver, electric=(0, 0, 0), magnetic=(0, 0, 0)):
        """Electric field in V/m and magnetic field in A/m at ``receiver`` from a small antenna at ``source``: ``electric`` moment in A m (current times
        length), ``magnetic`` moment in A m2 (current times area). Vectors have the depth as third part, like places."""
        flip = np.array([1.0, 1.0, -1.0])
        # turned upside down the picture is mirrored, and a magnetic moment changes its sign besides
        ends = (np.asarray(v, float) * flip for v in (source, receiver))
        e, h = _fields(fc, *self._layers(fc), *ends, np.asarray(electric) * flip, -np.asarray(magnetic) * flip)
        return e * flip, -h * flip

    def _here(self, place):
        return 0.0 if place[2] < 0 else self.conductivity if self.depth is None or place[2] <= self.depth else self.seabed[0]

    def transfer_db(self, fc, sender, receiver_antenna, source, receiver, resistance: float = 50.0):
        """Power in a load of ``resistance`` ohm at the receiving antenna, over the power a sender of the same resistance could give at most, in dB."""
        out = []
        for f in np.atleast_1d(fc):
            wheel = 2 * math.pi * float(f)
            kind = dict(magnetic=sender.moment()) if isinstance(sender, Loop) else dict(electric=sender.moment())
            e, h = self.field(float(f), source, receiver, **kind)
            v = -1j * wheel * MU0 * receiver_antenna.moment() @ h if isinstance(receiver_antenna, Loop) else receiver_antenna.moment() @ e
            z1, z2 = sender.impedance(f, self._here(source)), receiver_antenna.impedance(f, self._here(receiver))
            out.append(20 * math.log10(abs(2 * v * resistance / ((resistance + z1) * (resistance + z2)))))
        return np.array(out) if np.ndim(fc) else float(out[0])


def below_surface(fc, depth, temperature: float = 15.0, salinity: float = 35.0, conductivity: float | None = None):
    """What is left of a radio wave that runs along the sea at a ``depth`` in m in the water: horizontal electric field in the water over the vertical field
    in the air above it, in dB. The wave bends straight down at the surface; the horizontal part is smaller than the vertical one by the
    square root of the permittivity."""
    out = []
    for f in np.atleast_1d(fc):
        eps = RadioSea(None, temperature, salinity, conductivity).water(float(f))
        k = _root((2 * math.pi * f) ** 2 * MU0 * EPS0 * eps)
        out.append(-10 * math.log10(abs(eps)) + 20 * math.log10(math.e) * k.imag * np.asarray(depth, float))
    return np.array(out) if np.ndim(fc) else out[0]


@functools.lru_cache(maxsize=1)
def _storms():
    d = json.loads((Path(__file__).parents[1] / "data" / "p372_storms.json").read_text(encoding="utf-8"))
    return np.log(d["frequency_hz"]), np.array(d["loud"]), np.array(d["quiet"])


def storm_noise(fc, hours: float = 50.0):
    """Noise figure in dB (over 290 K) of the thunderstorms of the world at the surface, 32 Hz to 500 kHz, exceeded in this percentage of the ``hours``, all
    places, seasons and times of day together. Figures 1 and 2 of Recommendation ITU-R P.372-16 have a loud and a quiet curve, for 0.5 and 99.5 percent;
    between them we take a normal distribution."""
    f = np.asarray(fc, float)
    x, loud, quiet = _storms()
    if ((np.log(f) < x[0] - 0.01) | (np.log(f) > x[-1] + 0.01)).any():
        raise ValueError("the noise of storms is known here from 32 Hz to 500 kHz")
    a, b = np.interp(np.log(f), x, loud), np.interp(np.log(f), x, quiet)
    return (a + b) / 2 - NormalDist().inv_cdf(min(max(hours, 0.01), 99.99) / 100) * (a - b) / 2 / 2.5758


def storm_field(fc, bandwidth: float, hours: float = 50.0):
    """The same as a vertical electric field in V/m (effective value) in a ``bandwidth`` in Hz, P.372-16 equation (7)."""
    return 10 ** ((storm_noise(fc, hours) + 20 * np.log10(np.asarray(fc, float) / 1e6) + 10 * math.log10(bandwidth) - 95.5 - 120) / 20)


def listen_below(field, fc, depth, bandwidth: float = 200.0, hours: float = 50.0, length: float = 100.0, resistance: float = 10.0,
                 noise_figure: float = 6.0, **water):
    """Signal over noise in dB of a submarine at a ``depth`` in m that listens to a station whose ``field`` in V/m stands above the water there.

    The antenna is a wire of this ``length`` in m, insulated but for its ends, that lies level in the water and points to the station, with a ``resistance`` in ohm
    and a receiver with this ``noise_figure`` in dB. Noise of storms in the given percentage of ``hours`` comes down through the water like the signal,
    thus the depth only matters once the heat noise of the antenna is as strong. ``water``: as in :func:`below_surface`. The noise of the submarine
    itself is not in it."""
    down = 10 ** (below_surface(float(fc), depth, **water) / 20)
    own = 4 * 1.380649e-23 * 290 * resistance * bandwidth * 10 ** (noise_figure / 10)
    return 20 * np.log10(np.asarray(field, float) * down * length) - 10 * np.log10((storm_field(fc, bandwidth, hours) * down * length) ** 2 + own)


def long_wave(fc, distances, power: float = 1000.0, night: bool = False, ground=(5.0, 70.0), beta: float | None = None, height: float | None = None,
              slices: int = 40):
    """Vertical electric field in V/m (effective value) at the surface, ``distances`` in m from a short upright antenna on the ground that
    radiates ``power`` in W, at ``fc`` from about 10 to 60 kHz.

    The wave runs between the ground and the lower edge of the ionosphere. Its conductivity grows with height as in Recommendation
    ITU-R P.684-8, equation (51): ``2.5e5 exp(beta (z - height))``, with ``beta`` 0.3 per km and ``height`` 74 km by day, and by ``night`` 87 km with
    ``beta`` from 0.3 at 10 kHz to 0.8 at 60 kHz. The curve of the Earth goes into the permittivity of the layers. ``ground``: conductivity in S/m and
    relative permittivity, the same on the whole way.

    Limits: no magnetic field of the Earth, which makes waves to the east stronger than waves to the west, no change from day to night on the way."""
    f = float(fc)
    w, a = 2 * math.pi * f, 6371.0
    if beta is None:
        beta = min(max(0.3 + 0.5 * (f / 1e3 - 10) / 50, 0.3), 0.8) if night else 0.3
    if height is None:
        height = 87.0 if night else 74.0
    top = height + 5 / beta                                                              # km; above, the wave has long gone
    low = max(height - 9 / beta, 5.0)
    z = np.concatenate([np.arange(0, low, max(low / 12, 1.0)), np.linspace(low, top, slices)])
    mid = np.append((z[:-1] + z[1:]) / 2, top)
    hits = 1.82e11 * np.exp(-0.15 * mid)                                                 # collisions of an electron per second, equation (50)
    eps = 1 - 1j * 2.5e5 * np.exp(beta * (mid - height)) / w / (1 + 1j * w / hits) + 2 * mid / a
    eps = [complex(e) for e in eps[::-1]] + [complex(ground[1], -ground[0] / (w * EPS0))]
    edge = [float(v) * 1e3 for v in z[::-1]]
    k = w * math.sqrt(MU0 * EPS0)
    moment = math.sqrt(power * 2 / (2 * 376.730313668 * k ** 2 / (12 * math.pi) * 2))    # current times length (peak) of a short antenna on a mirror
    far, zs, zr, s = np.atleast_1d(np.asarray(distances, float)), 1.0, 2.0, len(eps) - 2
    got = np.empty(len(far), complex)
    long = far * k > 60
    if long.any():                                                                       # steep and fading waves no longer count
        way, wt = _path(np.array([_root(w * w * MU0 * EPS0 * e) for e in eps]), float(far.max()), 0.0, 2.5 * k, soft=True)
        f = _integrands(way, w, eps, edge, zs, zr, s, s)[_ENTRIES.index((2, 2, 0))] * wt
        got[long] = [f @ bessel_j012(way * d)[0] for d in far[long]]
    got[~long] = [_dyad(w, eps, edge, zs, zr, s, s, d)[2, 2] for d in far[~long]]
    got = got + [_straight(w, eps[s], np.array([d, 0, zr - zs]))[2, 2] for d in far]
    angle = np.minimum(far / 6.371e6, 3.1)
    out = np.abs(got) * moment / math.sqrt(2) * np.sqrt(angle / np.sin(angle))           # waves on a ball spread less than on a plane
    return out if np.ndim(distances) else float(out[0])


def deep_wave(fc, distances, current: float = 300.0, length: float = 22.5e3, conductivity: float = 2.4e-4, night: bool = False):
    """Field in V/m (effective value) at the surface from a station for deep submarines, 40 to 300 Hz, at ``distances`` from 1,000 to 12,000 km, in m. It is
    376.73 ohm times the level magnetic field, which drives the wave in the water, for :func:`listen_below` with ``bandwidth=1`` and ``length=300``.

    The station is a level wire of this ``length`` in m, both ends in the ground, with an effective ``current`` in A. The worse the ground under it conducts
    (``conductivity`` in S/m), the more it sends. The defaults are one wire of the former station of the US Navy in Wisconsin. The distance counts along the wire;
    at an angle to it the field is weaker by the cosine.

    Waves this long fit between the ground and the ionosphere in one way only. The conductivity of the air grows with height as Bannister (IEEE J. Oceanic Eng. 9,
    179, 1984) takes it: ``2.5e5 exp(0.3 (z - 70))`` by day, ``2.5e5 exp(0.4 (z - 90))`` by night up to 90 km, where a layer with 8e-6 S/m across the
    magnetic field begins. Only one sense of rotation gets into that layer; one that conducts twice as well without a magnetic field takes the same power.
    The way is over sea, and the field of the wire comes from that of an upright antenna by reciprocity (0.6 dB off at 1,000 km, 0.2 dB at 2,000 km).

    Limits: day or night on the whole way, no wave from the other side of the Earth, which mixes in further away."""
    f, far = float(fc), np.atleast_1d(np.asarray(distances, float))
    if not 40 <= f <= 300 or far.min() < 0.999e6 or far.max() > 1.201e7:
        raise ValueError("this model holds from 40 to 300 Hz and from 1,000 to 12,000 km")
    w, (beta, height) = 2 * math.pi * f, (0.4, 90.0) if night else (0.3, 70.0)
    low = height + (math.log(w / 2.5e5) - 5) / beta                                      # km; the air below hardly conducts
    top = 90.0 if night else height + (math.log((3e5 * beta) ** 2 / (4 * w) / 2.5e5) + 5) / beta
    z = np.concatenate([np.linspace(0, low, 12, endpoint=False), np.linspace(low, top, 60)])
    mid = np.append((z[:-1] + z[1:]) / 2, top)
    grows = 2.5e5 * np.exp(beta * (mid - height))
    if night:
        grows[-1] = 2 * 8e-6 / EPS0
    eps = [complex(e) for e in (1 - 1j * grows / w + 2 * mid / 6371.0)[::-1]] + [complex(70.0, -5.0 / (w * EPS0))]
    edge, k, s = [float(v) * 1e3 for v in z[::-1]], w * math.sqrt(MU0 * EPS0), len(eps) - 2
    way, wt = _path(np.array([_root(w * w * MU0 * EPS0 * e) for e in eps]), float(far.max()), 0.0, max(2.5 * k, 60 / float(far.min())), soft=True)
    rows = _integrands(way, w, eps, edge, 1.0, 2.0, s, s)
    rows = [rows[_ENTRIES.index(e)] * wt for e in ((2, 2, 0), (4, 2, 1))]
    out = np.empty(len(far))
    for i, d in enumerate(far):
        jn, near = bessel_j012(way * d), _straight(w, eps[s], np.array([d, 0, 1.0]))
        up, level = rows[0] @ jn[0] + near[2, 2], rows[1] @ jn[1] + near[4, 2]           # fields of an upright antenna of 1 A m
        out[i] = abs(level) ** 2 / abs(up) * math.sqrt(d / 6.371e6 / math.sin(d / 6.371e6))
    out *= current * length * 376.730313668 ** 2 / math.sqrt(abs(complex(10.0, -conductivity / (w * EPS0))))
    return out if np.ndim(distances) else float(out[0])
