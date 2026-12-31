"""Sound between ships, submarines, vehicles and sensors: the paths through the water and off the surface and the seabed.

::

    from propagon import ocean

    sea = ocean.Sea(ocean.WaterColumn([0, 30, 100], [18, 12, 9]), depth=100, bottom="fine sand", wind=6)
    paths = sea.paths(source=20, receiver=60, distance=2000)
    paths.delay, paths.tops, paths.bottoms         # s, reflections at the surface and at the bottom
    paths.loss_db(12e3)                             # transmission loss in dB over 1 m
    paths.response([10e3, 12e3])                    # complex transfer function

Rays bend with the speed of sound (Jensen, Kuperman, Porter and Schmidt, Computational Ocean Acoustics, chapter 3). Every path that joins the
two ends is refined until it hits the receiver, and its strength comes from the spreading of its neighbours. The seabed may rise
and fall, and the water may change along the way. The wave is ``exp(+jwt)``, as everywhere in Propagon.

Limits: a vertical slice, thus no sound that bends sideways; no sound in the shadow behind the last ray, except in ``loss_map``, whose beams
have a width. Below about 10 wavelengths of water depth use :class:`propagon.ocean.LowFrequency`.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .water import WaterColumn, density

__all__ = ["Seabed", "SEABEDS", "bottom_reflection", "surface_loss_db", "Sea", "SoundPaths"]


@dataclasses.dataclass(frozen=True)
class Seabed:
    """Ground under the water: ``density`` over that of water, ``speed`` of sound over that of the water above it, ``attenuation`` in dB per
    wavelength. ``shear``: speed of shear waves in m/s, 0 for sediment that behaves as a liquid, with ``shear_attenuation`` in dB per
    wavelength. ``roughness``: standard deviation of its height in m."""

    density: float
    speed: float
    attenuation: float
    shear: float = 0.0
    shear_attenuation: float = 0.0
    roughness: float = 0.0


def _apl(rho, c, d):                                                    # printed as loss parameter; the ratios are over 1023 kg/m3 and 1528 m/s
    return Seabed(rho, c, d * 40 * math.pi / math.log(10))


# APL-UW High-Frequency Ocean Environmental Acoustic Models Handbook, TR 9407 (1994), IV-6, Table 2
SEABEDS = {
    "rock": _apl(2.5, 2.5, 0.01374), "pebbles": _apl(2.5, 1.8, 0.01374), "sandy gravel": _apl(2.492, 1.3570, 0.01705), "coarse sand": _apl(2.231, 1.2503, 0.01638),
    "medium sand": _apl(1.845, 1.1782, 0.01624), "fine sand": _apl(1.451, 1.1073, 0.01602), "muddy sand": _apl(1.339, 1.0800, 0.01728),
    "silt": _apl(1.149, 0.9885, 0.00676), "clay": _apl(1.145, 0.9800, 0.00148),
}


def _seabed(b) -> Seabed:
    if isinstance(b, Seabed):
        return b
    if b not in SEABEDS:
        raise ValueError(f"unknown seabed {b!r}: use one of {', '.join(SEABEDS)} or ocean.Seabed(...)")
    return SEABEDS[b]


def _tilt(attenuation):
    return attenuation / (40 * math.pi / math.log(10))


def bottom_reflection(grazing, bottom, fc=None, water_speed: float = 1500.0):
    """Complex reflection coefficient of the seabed at the ``grazing`` angle in radians (Brekhovskikh and Lysanov, Fundamentals of Ocean
    Acoustics, sections 3.1 and 4.2, with shear waves where the ground has them). ``fc`` is needed for a rough seabed."""
    b, g = _seabed(bottom), np.asarray(grazing, float)
    cos, sin = np.cos(g), np.maximum(np.sin(g), 1e-12)

    def normal(speed, attenuation):                                     # impedance over that of the water, and sine of the angle in the ground
        n = (1 - 1j * _tilt(attenuation)) / speed
        root = np.sqrt(n ** 2 - cos ** 2 + 0j)
        root = np.where(root.imag > 0, -root, root)                     # exp(+jwt): the wave in the ground dies away downwards
        return b.density / root, root / n
    z1 = 1 / sin
    zp, _ = normal(b.speed, b.attenuation)
    if b.shear > 0:
        zs, sins = normal(b.shear / water_speed, b.shear_attenuation)
        sin2, cos2 = 2 * sins * np.sqrt(1 - sins ** 2 + 0j), 2 * sins ** 2 - 1
        z = zp * cos2 ** 2 + zs * sin2 ** 2
    else:
        z = zp
    r = (z - z1) / (z + z1)
    if b.roughness > 0:
        if fc is None:
            raise ValueError("a rough seabed needs the frequency")
        r = r * np.exp(-2 * (2 * math.pi * np.asarray(fc, float) / water_speed * b.roughness * sin) ** 2)
    return r


def surface_loss_db(fc, grazing, wind: float):
    """Loss of one reflection at the sea surface from the bubbles that breaking waves leave, in dB (APL-UW TR 9407, II-21; 10 to 100 kHz)."""
    f, w = np.asarray(fc, float) / 1e3, float(wind)
    a = 1.26e-3 / np.maximum(np.sin(grazing), 1e-3) * f ** 0.85
    return a * w ** 1.57 if w >= 6 else a * 6 ** 1.57 * np.exp(1.2 * (w - 6))


def _part(rays, which):
    return {k: v[..., which] if k == "y" else v[which] for k, v in rays.items() if isinstance(v, np.ndarray)}


def _join(sets):
    return {k: np.concatenate([v[k] for v in sets], -1 if k == "y" else 0) for k in sets[0]}


class SoundPaths:
    """Paths between a source and a receiver, sorted by delay. Arrays with one value per path: ``delay`` in s, ``spreading`` (pressure over
    that at 1 m, without absorption and reflections), ``turns`` (caustics passed), ``launch`` and ``arrival`` angles in degrees below the
    horizon, ``length`` in m, ``tops`` and ``bottoms``. ``top_angles`` and ``bottom_angles``: grazing angles in radians of every
    reflection, NaN where there is none; ``top_range``: where on the surface, in m from the source."""

    def __init__(self, sea, source, receiver, distance, **arrays):
        self.sea, self.source, self.receiver, self.distance = sea, source, receiver, distance
        self.__dict__.update(arrays)

    def __len__(self):
        return len(self.delay)

    def __repr__(self):
        return f"SoundPaths({len(self)} paths over {self.distance:g} m, from {self.source:g} m to {self.receiver:g} m depth)"

    def _pick(self, which):
        out = SoundPaths(self.sea, self.source, self.receiver, self.distance)
        out.__dict__.update({k: v[which] if isinstance(v, np.ndarray) else v for k, v in self.__dict__.items()})
        return out

    def gains(self, fc, waves: bool = True):
        """Complex pressure of every path over that at 1 m (frequencies, paths), without the phase of its delay. ``waves``: the mean over the
        moving surface, which is weaker than the reflection off a flat one; the rest is scattered (:meth:`moving`)."""
        f = np.atleast_1d(np.asarray(fc, float))[:, None]
        sea = self.sea
        g = self.spreading * np.exp(0.5j * np.pi * self.turns) * 10 ** (-sea._absorption(f, self) * self.length / 20e3)
        g = g * (-1.0) ** self.tops
        if self.bottom_angles.shape[1]:
            r = bottom_reflection(np.nan_to_num(self.bottom_angles, nan=1.0)[None], sea.bottom, f[..., None], sea.water_speed_at_bottom)
            g = g * np.prod(np.where(np.isfinite(self.bottom_angles), r, 1.0), -1)
        if self.top_angles.shape[1]:
            s = np.sin(self.top_angles)[None]
            loss = np.nansum(surface_loss_db(f[..., None], self.top_angles[None], sea.wind), -1) if sea.wind > 0 else 0.0
            if waves and sea.wave_height > 0:
                k = 2 * np.pi * f[..., None] / sea.surface_speed
                loss = loss + np.nansum(8.686 * 2 * (k * sea.wave_height / 4 * s) ** 2, -1)
            g = g * 10 ** (-loss / 20)
        return g

    def response(self, fc, waves: bool = True, absolute: bool = True):
        """Transfer function at the frequencies ``fc``: sum of the paths. ``absolute``: with the delay from the source, else from the first path."""
        f = np.atleast_1d(np.asarray(fc, float))
        t = self.delay if absolute else self.delay - self.delay.min(initial=np.inf)
        h = (self.gains(f, waves) * np.exp(-2j * np.pi * f[:, None] * t)).sum(1)
        return h if np.ndim(fc) else h[0]

    def loss_db(self, fc, coherent: bool = False, waves: bool = False):
        """Transmission loss in dB relative to 1 m. By default the powers of the paths are added, as in the mean over a small area; ``coherent``
        adds their waves."""
        if coherent:
            p = np.abs(np.atleast_1d(self.response(fc, waves))) ** 2
        else:
            p = (np.abs(self.gains(fc, waves)) ** 2).sum(1)
        out = -10 * np.log10(p + 1e-300)
        return out if np.ndim(fc) else float(out[0])

    def delay_spread(self, fc, waves: bool = False) -> float:
        """RMS delay spread in s."""
        p = (np.abs(self.gains(fc, waves)) ** 2).mean(0)
        t = self.delay - self.delay.min()
        m = (p * t).sum() / p.sum()
        return float(np.sqrt((p * (t - m) ** 2).sum() / p.sum()))

    def doppler(self, source_velocity=(0.0, 0.0), receiver_velocity=(0.0, 0.0)):
        """Relative shift of the frequency of every path. Velocities in m/s along the line from the source to the receiver and downwards."""
        a, b = np.radians(self.launch), np.radians(self.arrival)
        out = source_velocity[0] * np.cos(a) + source_velocity[1] * np.sin(a)
        back = receiver_velocity[0] * np.cos(b) + receiver_velocity[1] * np.sin(b)
        return out / self.sea.sound_speed(self.source) - back / self.sea.sound_speed(self.receiver)

    def moving(self, fc, times, seed=0, source_velocity=(0.0, 0.0), receiver_velocity=(0.0, 0.0), direction: float = 0.0, absolute: bool = False):
        """Transfer function (times, frequencies) over a moving sea surface and between moving ends; see :mod:`propagon.ocean.motion`."""
        from .motion import moving
        return moving(self, fc, times, seed, source_velocity, receiver_velocity, direction, absolute)

    def play(self, signal, rate: float, fc: float | None = None, seed=0, source_velocity=(0.0, 0.0), receiver_velocity=(0.0, 0.0), direction: float = 0.0):
        """Send a sound through the channel; see :func:`propagon.ocean.motion.play`."""
        from .motion import play
        return play(self, signal, rate, fc, seed, source_velocity, receiver_velocity, direction)


class Sea:
    """A slice of the sea.

    ``water``: a :class:`WaterColumn`, a speed of sound in m/s, or a list of ``(distance in m, WaterColumn)`` along the way. ``depth``: in m, or
    two arrays with distances and depths. ``bottom``: a name from ``ocean.SEABEDS`` or a :class:`Seabed`. ``wind`` in m/s, 10 m above
    the sea. ``wave_height``: significant height in m; by default that of a sea on which this wind has blown for long.
    """

    def __init__(self, water=1500.0, depth=100.0, bottom="fine sand", wind: float = 0.0, wave_height: float | None = None):
        if np.ndim(depth) == 0:
            self.bx, self.bz = np.array([0.0, 1.0]), np.array([float(depth)] * 2)
        else:
            self.bx, self.bz = (np.asarray(v, float) for v in depth)
            if len(self.bx) != len(self.bz) or len(self.bx) < 2 or (np.diff(self.bx) <= 0).any():
                raise ValueError("depth needs growing distances and as many depths")
        if (self.bz <= 0).any():
            raise ValueError("the sea needs a depth over 0")
        self.max_depth = float(self.bz.max())
        if isinstance(water, (int, float)):
            water = WaterColumn([0.0], [10.0], speed=[float(water)])
        columns = [(0.0, water)] if isinstance(water, WaterColumn) else sorted(water, key=lambda q: q[0])
        self.water_x = np.array([q[0] for q in columns], float)
        self.columns = [q[1] for q in columns]
        self.bottom, self.wind = _seabed(bottom), float(wind)
        if wave_height is None:
            from .waves import significant_height
            wave_height = significant_height(wind) if wind > 0 else 0.0
        self.wave_height = float(wave_height)
        end = self.max_depth * 1.001                                                    # between these depths the speed is a cubic curve in every column
        z = np.unique(np.concatenate([[0.0, end]] + [c.depth[(c.depth > 0) & (c.depth < end)] for c in self.columns]))
        self._z = z[np.concatenate([[True], np.diff(z) > 1e-7 * end])]
        self._h = np.diff(self._z)
        self._c = np.array([c.sound_speed(self._z) for c in self.columns])
        ends, h = np.array([c._pieces(self._z) for c in self.columns]), self._h         # (columns, slope at the upper and the lower end, layers)
        rise = np.diff(self._c, axis=1)
        self._poly = np.stack([self._c[:, :-1], ends[:, 0], (3 * rise / h - 2 * ends[:, 0] - ends[:, 1]) / h, (ends[:, 0] + ends[:, 1] - 2 * rise / h) / h ** 2], 1)
        curve = np.maximum(np.abs(2 * self._poly[:, 2]), np.abs(2 * self._poly[:, 2] + 6 * self._poly[:, 3] * h)).max(0)
        self._reach = 0.25 / np.sqrt(np.maximum(curve / self._c.min(), 1e-12))          # over which a layer hardly focuses
        self._ground = np.array([np.append(self.bx[0], self.bx), np.append(self.bz[0], self.bz), np.concatenate([[0], np.diff(self.bz) / np.diff(self.bx), [0]])])
        self.surface_speed = float(self._c[0, 0])
        self.water_speed_at_bottom = float(self.sound_speed(self.bz[0]))
        t, s = self.columns[0].at(self.max_depth)
        self.water_density = float(density(t, s))

    def sound_speed(self, depth, distance: float = 0.0):
        """Speed of sound in m/s."""
        return self._sound(np.full(np.shape(depth), float(distance)), np.asarray(depth, float))[0]

    def depth(self, distance):
        """Depth of the water in m."""
        return np.interp(distance, self.bx, self.bz)

    def _absorption(self, f, paths):
        z = np.linspace(0, self.max_depth, 9)
        w = np.exp(-0.5 * ((z - paths.mean_depth[:, None]) / (paths.spread_depth[:, None] + self.max_depth / 16)) ** 2)
        a = self.columns[0].absorption(f[..., None], z)                               # (frequencies, 1, depths)
        return (a * w).sum(-1) / w.sum(-1)

    def _sound(self, r, z):
        """Speed of sound, its slopes along and down, and its second derivatives down-down and along-down."""
        i = np.minimum(np.maximum(np.searchsorted(self._z, z, "right") - 1, 0), len(self._h) - 1)
        out = self._curve(r, z, self._layer(r, i))
        return out if len(self.water_x) > 1 else (out[0], 0.0 * out[0], out[2], out[3], 0.0 * out[0])

    def _layer(self, r, i):
        """The curves of the speed in the layers ``i``: their upper ends and coefficients, for two columns of water where it changes along the way."""
        if len(self.water_x) == 1:
            return self._z[i], self._poly[0][:, i]
        k = np.clip(np.searchsorted(self.water_x, r, "right") - 1, 0, len(self.water_x) - 2)
        inside = (r >= self.water_x[0]) & (r < self.water_x[-1])
        share = np.where(inside, 1 / (self.water_x[k + 1] - self.water_x[k]), 0.0)
        return self._z[i], self._poly[k, :, i].T, self._poly[k + 1, :, i].T, self.water_x[k], share, r >= self.water_x[-1]

    @staticmethod
    def _curve(r, z, layer):
        t = z - layer[0]

        def column(a):
            return a[0] + t * (a[1] + t * (a[2] + t * a[3])), a[1] + t * (2 * a[2] + 3 * t * a[3]), 2 * a[2] + 6 * t * a[3]
        if len(layer) == 2:
            c, cz, czz = column(layer[1])
            return c, 0.0, cz, czz, 0.0
        a, b, span = column(layer[1]), column(layer[2]), layer[4]
        v = np.where(layer[5], 1.0, (r - layer[3]) * span)
        c, cz, czz = (p + v * (q - p) for p, q in zip(a, b))
        return c, (b[0] - a[0]) * span, cz, czz, (b[1] - a[1]) * span

    # State of a ray: r, z, tr and tz (unit direction over c), p, q (spreading), t (time). Steps have a length of path.
    def _slope(self, y, layer):
        c, cr, cz, czz, crz = self._curve(y[0], y[1], layer)
        cos, sin, c2, out = c * y[2], c * y[3], c * c, np.empty(y.shape)
        out[0], out[1], out[2], out[3], out[5], out[6] = cos, sin, -cr / c2, -cz / c2, c * y[4], 1 / c
        out[4] = -(czz * cos * cos - 2 * crz * sin * cos) / c2 * y[5]
        return out

    def _step(self, y, h, layer, a):
        """One step of Runge and Kutta inside a ``layer``, with the slope ``a`` at its start."""
        b = self._slope(y + 0.5 * h * a, layer)
        c = self._slope(y + 0.5 * h * b, layer)
        d = self._slope(y + h * c, layer)
        return y + h / 6 * (a + 2 * (b + c) + d)

    def _floor(self, r):
        """Depth of the ground and its slope."""
        x, z, s = self._ground[:, np.searchsorted(self.bx, r, "right")]
        return z + s * (r - x), s

    def _pace(self, y, i, now, longest):
        """Length of the next step: up to the next depth where the curve of the speed changes, and so short that a layer hardly focuses on the way."""
        s, bend = now[1], now[3] * self.surface_speed                                   # sine of the angle, and its change per m

        def meet(gap, s, bend):
            root = s * s + 2 * bend * gap
            den = s + np.sqrt(np.maximum(root, 0))
            return np.where((root >= 0) & (den > 1e-12), 2 * gap / np.maximum(den, 1e-12), np.inf)
        edge = np.minimum(meet(np.maximum(self._z[i + 1] - y[1], 0), s, bend), meet(np.maximum(y[1] - self._z[i], 0), -s, -bend))
        edge = np.maximum(edge + 1e-9 * self.max_depth, 1e-3 * self._h[i])
        return np.minimum(np.minimum(longest, self.max_depth / 12 / np.maximum(np.abs(s), 1 / 12)), np.minimum(edge, self._reach[i]))

    def _trace(self, z0, angles, reach, step=None, most=200, marks=None, limit=None, faint=1e-6):
        """March all rays to ``reach``. Returns the last states and what happened on the way. ``marks``: distances at which to note the states. ``limit``: frequency
        for the reflections at the ground; a ray ends when they leave less than ``faint`` of its pressure."""
        n, touch, tiny = len(angles), 1e-6 * self.max_depth, 1e-9 * self.max_depth
        c0 = self._sound(np.zeros(n), np.full(n, float(z0)))[0]
        y = np.array([np.zeros(n), np.full(n, float(z0)), np.cos(angles) / c0, np.sin(angles) / c0, 1 / c0, np.zeros(n), np.zeros(n)])
        if step is None:
            step = min(self.max_depth, reach / 60)
        steepest, bent = float(np.abs(self._ground[2]).max()), bool(np.diff(self._ground[2]).any())
        end = dict(y=y.copy(), done=np.zeros(n, bool), tops=np.zeros(n, int), bottoms=np.zeros(n, int), turns=np.zeros(n, int), length=np.zeros(n),
                   mean_depth=np.zeros(n), spread_depth=np.zeros(n), damp=np.ones(n))
        ta, tr, ba = (np.full((n, most), np.nan) for _ in range(3))
        notes = None if marks is None else dict(y=np.full((7, n, len(marks)), np.nan), tops=np.zeros((n, len(marks)), int), bottoms=np.zeros((n, len(marks)), int),
                                                turns=np.zeros((n, len(marks)), int), damp=np.zeros((n, len(marks))), length=np.zeros((n, len(marks))))
        if marks is not None:
            step = min(step, 0.999 * float(np.diff(np.concatenate([[0.0], marks])).min()))
        # of the rays that are still on their way: which, reflections, caustics, way, and sums for the mean depth
        who, tops, bots, turns, damp, way = np.arange(n), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.ones(n), np.zeros((3, n))
        floor, slope = self._floor(y[0])

        def finish(k, arrived):
            w, mean = who[k], way[1, k] / np.maximum(way[0, k], 1e-30)
            end["y"][:, w], end["done"][w], end["tops"][w], end["bottoms"][w], end["turns"][w] = y[:, k], arrived, tops[k], bots[k], turns[k]
            end["length"][w], end["mean_depth"][w], end["damp"][w] = way[0, k], mean, damp[k]
            end["spread_depth"][w] = np.sqrt(np.maximum(way[2, k] / np.maximum(way[0, k], 1e-30) - mean ** 2, 0))

        def share(now, before, start):
            """Part of a step up to a wall: the root of a parabola through the distances ``before`` and ``now``, over 0 behind the wall, that changes by
            ``start`` at first. A ray that leaves the wall and bends back to it within the step starts at a distance of 0."""
            before = np.minimum(before, 0)
            a = now - before - start
            root = np.sqrt(np.maximum(start * start - 4 * a * before, 0))
            part = np.where(start > 0, -2 * before / np.maximum(start + root, 1e-30), (root - start) / np.maximum(2 * a, 1e-30))
            return np.where(now > tiny, np.minimum(part, 1), 1.0)
        for _ in range(int(2000 * reach / step) + 100 * most):
            if not len(who):
                break
            i = np.minimum(np.maximum(np.searchsorted(self._z, y[1] + tiny * np.sign(y[3]), "right") - 1, 0), len(self._h) - 1)
            layer = self._layer(y[0], i)
            now = self._slope(y, layer)
            h = self._pace(y, i, now, step)
            if bent:                                                                      # near the ground, a step ends where its slope changes
                j = np.nonzero(floor - y[1] < h * (np.abs(now[1]) + steepest))[0]
                if len(j):
                    r, last = y[0, j], len(self.bx) - 1
                    k = np.where(y[2, j] > 0, np.searchsorted(self.bx, r, "right"), np.searchsorted(self.bx, r - 1e-9 * reach, "left") - 1)
                    gap = np.abs(self.bx[np.minimum(np.maximum(k, 0), last)] - r) + 1e-9 * reach
                    h[j] = np.where((k >= 0) & (k <= last), np.minimum(h[j], gap / np.maximum(np.abs(now[0, j]), 1e-6)), h[j])
            new = self._step(y, h, layer, now)
            f1, s1 = self._floor(new[0])
            j = np.nonzero(np.maximum(np.maximum(-new[1], new[1] - f1), new[0] - reach) > tiny)[0]
            if len(j):                                                                    # shorten steps that leave the water or pass the end
                yj, hj, lj, nj, at = y[:, j], h[j], tuple(v[..., j] for v in layer), now[:, j], new[:, j]
                for _try in range(4):
                    f = np.minimum(share(-at[1], -yj[1], -nj[1] * hj), share(at[0] - reach, yj[0] - reach, nj[0] * hj))
                    f = np.minimum(f, share(at[1] - self._floor(at[0])[0], yj[1] - floor[j], (nj[1] - slope[j] * nj[0]) * hj))
                    if (f >= 1).all():
                        break
                    hj = hj * f
                    at = self._step(yj, hj, lj, nj)
                new[:, j], h[j] = at, hj
                f1[j], s1[j] = self._floor(at[0])
            turns += new[5] * y[5] < 0
            part = h * (y[1] + new[1]) / 2
            way += np.array([h, part, h * (y[1] ** 2 + new[1] ** 2) / 2])
            if marks is not None:
                k = np.where(y[0] <= 0, 0, np.searchsorted(marks, y[0], "right"))
                j = np.nonzero((k < len(marks)) & (new[0] >= marks[np.minimum(k, len(marks) - 1)]) & (new[0] > y[0]))[0]
                if len(j):
                    m, w = k[j], who[j]
                    s = h[j] * (marks[m] - y[0, j]) / (new[0, j] - y[0, j])
                    at = self._step(y[:, j], s, tuple(v[..., j] for v in layer), now[:, j])
                    notes["y"][:, w, m] = at
                    notes["tops"][w, m], notes["bottoms"][w, m], notes["damp"][w, m] = tops[j], bots[j], damp[j]
                    notes["turns"][w, m], notes["length"][w, m] = turns[j] - (at[5] * new[5, j] < 0), way[0, j] - h[j] + s
            y, floor, slope = new, f1, s1
            arrived = y[0] >= reach * (1 - 1e-9) - 1e-9
            j = np.nonzero((y[1] <= touch) & (y[3] < 0) & ~arrived)[0]
            gone = arrived | (y[0] < -1e-6)
            if len(j):
                y[1, j] = 0.0
                w, m = who[j], np.minimum(tops[j], most - 1)
                ta[w, m], tr[w, m] = self._reflect(y, j, 0.0, -1.0), y[0, j]
                tops[j] += 1
                gone[j] |= tops[j] >= most
            j = np.nonzero((y[1] >= floor - touch) & (y[3] > slope * y[2]) & ~arrived)[0]
            if len(j):
                y[1, j] = floor[j]
                normal = np.sqrt(1 + slope[j] ** 2)
                angle = self._reflect(y, j, -slope[j] / normal, 1 / normal)
                ba[who[j], np.minimum(bots[j], most - 1)] = angle
                bots[j] += 1
                gone[j] |= bots[j] >= most
                if limit is not None:
                    damp[j] *= np.abs(bottom_reflection(angle, self.bottom, limit, self.water_speed_at_bottom))
                    gone[j] |= damp[j] < faint
            if gone.any():
                k, keep = np.nonzero(gone)[0], np.nonzero(~gone)[0]
                finish(k, arrived[k])
                who, tops, bots, turns, damp, floor, slope = (v[keep] for v in (who, tops, bots, turns, damp, floor, slope))
                y, way = y[:, keep], way[:, keep]
        if len(who):
            finish(np.arange(len(who)), np.zeros(len(who), bool))
        return end | dict(top_angles=ta, top_range=tr, bottom_angles=ba, c0=c0, notes=notes)

    def _reflect(self, y, j, nr, nz):
        """Turn the rays ``j`` at a plane whose outer normal is (nr, nz); returns the grazing angles."""
        c, cr, cz, _, _ = self._sound(y[0, j], y[1, j])
        tr, tz = y[2, j] * c, y[3, j] * c
        th, along = tr * nr + tz * nz, tr * nz - tz * nr                              # towards the wall, along it
        ur, uz = tr - 2 * th * nr, tz - 2 * th * nz
        # Both waves have the same phase everywhere on the wall, also to second order, in water whose speed changes: this gives the new p/q
        across = -tz * nz - tr * nr                                                   # along the wall, seen from the normal (-tz, tr) of the ray
        slopes = (-tz * cr + tr * cz) + (-uz * cr + ur * cz)
        change = 2 * along / across * slopes / c ** 2 - (along / across) ** 2 * ((ur - tr) * cr + (uz - tz) * cz) / c ** 2
        y[4, j], y[5, j] = -(y[4, j] - y[5, j] * change), -y[5, j]
        y[2, j], y[3, j] = ur / c, uz / c
        return np.arcsin(np.clip(th, 0, 1))

    def _angles(self, z0, distance, steepest, reflections=30):
        """Launch angles, denser near the horizon, where a small step changes the way over a long distance. Steeper than some limit, a ray would
        touch the ground more often than allowed."""
        top = min(steepest, math.atan(3 * (reflections + 3) * self.max_depth / distance) + 0.1)
        n, flat = float(np.clip(18 * distance / self.max_depth + 1200, 1800, 6000)), min(0.35, top)
        near = np.linspace(-flat, flat, int(n * max(flat / 0.35, 0.25)))
        return near if top <= 0.35 else np.unique(np.concatenate([near, np.linspace(-top, top, int(n * top / 1.55))]))

    def _arrivals(self, source, receiver, distance, most, steepest, reflections, weakest):
        """The rays that arrive within 1e-5 of the depth from the receiver, as :meth:`_trace` returns them, with their launch angles."""
        keep = dict(most=reflections, limit=1e3, faint=10 ** (-(weakest + 20) / 20))
        fan = self._angles(source, distance, math.radians(steepest), reflections)
        near, floor = self._trace(source, fan, distance, **keep) | dict(launch=fan), float(self.depth(distance))

        def seen(t, tops, bottoms):
            """How deep below the receiver the rays ``t`` arrive, and how this changes with the launch angle, for a search among the rays with so many
            reflections. A ray with one more or one less is mirrored at the wall, thus the depth goes on smoothly where rays begin to touch it."""
            more, change = np.abs(t["tops"] - tops) + np.abs(t["bottoms"] - bottoms), t["y"][5] / np.cos(np.arctan2(t["y"][3], t["y"][2]))
            wall = np.where(t["bottoms"] != bottoms, 2 * floor, 0.0)
            sign = np.where(t["done"] & (more < 2), 1.0 - 2.0 * more, np.nan)
            return np.where(more == 1, wall, 0.0) + sign * t["y"][1] - receiver, sign * change

        def pairs(lower, upper, last):
            """Neighbours with the receiver between them, among rays of the first one's kind and, if it differs, of the second one's: angles, misses and
            slopes of both, reflections and strength. And which pairs need a ray between them, at what part of the way: where the depth jumps, as at a
            corner of the ground, or turns back, as at a caustic, so that rays between them may reach the receiver."""
            rows, cut, wide = [], np.full(len(lower["launch"]), np.nan), upper["launch"] - lower["launch"]
            for own in (lower, upper):
                (za, sa), (zb, sb) = (seen(t, own["tops"], own["bottoms"]) for t in (lower, upper))
                fresh = own is lower or (lower["tops"] != upper["tops"]) | (lower["bottoms"] != upper["bottoms"])
                with np.errstate(divide="ignore", invalid="ignore"):
                    even = np.abs(zb - za - (sa + sb) / 2 * wide) < 0.5 * np.maximum(np.abs(sa), np.abs(sb)) * wide
                    cross, one, two, turn = za * zb <= 0, -za / (sa * wide), zb / (sb * wide), sa / (sa - sb)
                    back = even & ~cross & (sa * sb < 0) & (1 + sa * wide * turn / 2 / za < 0.1)
                far = lower["done"] & upper["done"] & np.isnan(za + zb)
                rough = ~even & (cross | ((one > 0) & (one < 1.2)) | ((two > 0) & (two < 1.2)) | far)
                i = np.nonzero(fresh & ((cross & (even | last)) | back | rough))[0]
                r = np.abs(bottom_reflection(np.nan_to_num(own["bottom_angles"][i], nan=1.0), self.bottom, 1e3, self.water_speed_at_bottom))
                r = np.prod(np.where(np.isfinite(own["bottom_angles"][i]), r, 1.0), 1)
                guess = np.cos(own["launch"][i]) / np.maximum(np.abs(own["y"][5][i]), 1e-9) * r ** 2
                clean = cross[i] & (even[i] | last)
                rows.append(np.array([lower["launch"][i], za[i], sa[i], upper["launch"][i], zb[i], sb[i], own["tops"][i], own["bottoms"][i], guess])[:, clean])
                strong = i[guess > 10 ** (-(weakest + 15) / 10) * guess.max(initial=0)]
                cut[strong] = np.where(back[strong], turn[strong], np.where(rough[strong], 0.5, cut[strong]))
            return np.concatenate(rows, 1), cut

        lower, upper, side = _part(near, slice(None, -1)), _part(near, slice(1, None)), []
        for turn in range(4):
            rows, cut = pairs(lower, upper, turn == 3)
            side.append(rows)
            j = np.nonzero(np.isfinite(cut))[0]
            if turn == 3 or not len(j):
                break
            lower, upper, cut = _part(lower, j), _part(upper, j), np.stack([cut[j] / 2, cut[j], (1 + cut[j]) / 2])
            fan = (lower["launch"] + cut * (upper["launch"] - lower["launch"])).ravel()
            got = self._trace(source, fan, distance, **keep) | dict(launch=fan)
            got = [_part(got, slice(i * len(j), (i + 1) * len(j))) for i in range(3)]
            lower, upper = _join([lower, *got]), _join([*got, upper])
        side = np.concatenate(side, 1)
        side = side[:, np.argsort(-side[8])[:2 * most]]                                 # leave out the many weak ones before the exact search
        side = side[:, side[8] > side[8].max(initial=0) * 10 ** (-(weakest + 15) / 10)]
        up, down, side, found, left = side[6].astype(int), side[7].astype(int), side[:6].reshape(2, 3, -1).copy(), [], np.arange(side.shape[1])
        for turn in range(16):
            if not len(left):
                break
            (a, za, sa), (b, zb, sb) = side[0][:, left], side[1][:, left]
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                t, wide = za / (za - zb), b - a
                ma, mb = (zb - za) / sa, (zb - za) / sb                                 # a smooth curve of the angle over the depth, from both slopes
                new = a + wide * t * t * (3 - 2 * t) + t * (1 - t) * ((1 - t) * ma - t * mb)
                smooth = (ma * wide > 0) & (mb * wide > 0) & (np.maximum(np.abs(ma), np.abs(mb)) < 3 * np.abs(wide)) & np.isfinite(new)
            new = np.where(smooth, new, a + wide * np.clip(t, 0.1, 0.9)) if turn % 3 < 2 else a + wide / 2
            got = self._trace(source, new, distance, **keep) | dict(launch=new)
            zn, sn = seen(got, up[left], down[left])
            hit = got["done"] & (got["tops"] == up[left]) & (got["bottoms"] == down[left]) & (np.abs(zn) < 1e-5 * self.max_depth)
            if hit.any():
                found.append(_part(got, hit))
            row = np.array([new, np.where(np.isfinite(zn), zn, zb), np.where(np.isfinite(zn), sn, sb)])
            first = row[1] * za > 0                                                     # the receiver lies in the upper part of the pair
            side[0][:, left], side[1][:, left] = np.where(first, row, side[0][:, left]), np.where(first, side[1][:, left], row)
            # what is left after some rounds is mostly a jump between two rays, left and right of a corner, without a path
            steep = np.maximum(np.abs(side[0][2]), np.abs(side[1][2])) * np.abs(side[1][0] - side[0][0])
            left = left[~hit & ((turn < 3) | (np.abs(side[1][1] - side[0][1]) < 8 * steep)[left])]
        return _join(found) if found else _part(near, slice(0))

    def paths(self, source: float, receiver: float, distance: float, most: int = 60, steepest: float = 89.0, reflections: int = 30,
              weakest: float = 60.0) -> SoundPaths:
        """The paths from ``source`` to ``receiver`` (depths in m) over a horizontal ``distance`` in m.

        ``steepest`` launch angle in degrees, ``reflections``: at most so many at the surface and at the bottom. Paths that are ``weakest`` dB
        below the strongest one at 1 kHz are left out, and at most the ``most`` strongest are kept."""
        source, receiver, distance = float(source), float(receiver), float(distance)
        if distance <= 0:
            raise ValueError("the distance must be over 0")
        for z, r, who in ((source, 0.0, "source"), (receiver, distance, "receiver")):
            if not 0 < z < self.depth(r):
                raise ValueError(f"the {who} at {z:g} m is not in the water, which is {float(self.depth(r)):g} m deep there")
        t = self._arrivals(source, receiver, distance, most, steepest, reflections, weakest)
        best, good = t["launch"], np.ones(len(t["launch"]), bool)
        y = t["y"]
        c = self._sound(y[0], y[1])[0] if len(best) else np.zeros(0)
        miss = (y[1] - receiver) * y[3]                                                 # time to the wave front that passes the receiver itself
        with np.errstate(divide="ignore", invalid="ignore"):
            strength = np.sqrt(c * np.cos(best) / (t["c0"] * distance * np.abs(y[5]))) if len(best) else np.zeros(0)
        # at a caustic the ray tube has no width; a wave is never stronger there than about a wavelength allows
        out = dict(delay=y[6] - miss, spreading=np.minimum(strength, 1.0), turns=t["turns"], launch=np.degrees(best), arrival=np.degrees(np.arctan2(y[3], y[2])),
                   length=t["length"], tops=t["tops"], bottoms=t["bottoms"], top_angles=t["top_angles"], top_range=t["top_range"],
                   bottom_angles=t["bottom_angles"], mean_depth=t["mean_depth"], spread_depth=t["spread_depth"])
        nt, nb = (int(out[k][good].max(initial=0)) for k in ("tops", "bottoms"))
        out["top_angles"], out["top_range"], out["bottom_angles"] = out["top_angles"][:, :nt], out["top_range"][:, :nt], out["bottom_angles"][:, :nb]
        p = SoundPaths(self, source, receiver, distance, **out)._pick(np.where(good)[0])
        if not len(p):
            return p
        g = np.abs(p.gains(1e3, waves=False))[0]
        o = np.argsort(-g)
        o = o[g[o] >= g.max() * 10 ** (-weakest / 20)][:most]
        o = o[np.argsort(p.delay[o])]
        first = np.ones(len(o), bool)                                                   # one path found twice, at an angle shared by two brackets
        first[1:] = (np.diff(p.delay[o]) > 1e-9) | (np.abs(np.diff(p.launch[o])) > 1e-5)
        return p._pick(o[first])

    def loss_map(self, source: float, distances, depths, fc: float, coherent: bool = False, rays: int | None = None, steepest: float = 80.0):
        """Transmission loss in dB (depths, distances) relative to 1 m. Every ray carries a beam with the width of its ray tube, at least
        a wavelength times pi, thus some sound also reaches the shadows (Porter and Bucker, J. Acoust. Soc. Am. 82, 1349, 1987).
        ``coherent`` adds waves, else powers. NaN in the ground."""
        x, z = np.asarray(distances, float), np.asarray(depths, float)
        if (x <= 0).any() or (np.diff(x) <= 0).any():
            raise ValueError("the distances must grow and be over 0")
        lam = self.surface_speed / fc
        if rays is None:
            rays = int(np.clip(3 * x[-1] / self.max_depth + 300, 400, 4000))
        top = math.radians(steepest)
        fan = np.linspace(-top, top, rays)
        da = fan[1] - fan[0]
        far = x[-1] * (1 + 1e-6)
        t = self._trace(source, fan, far, marks=x, limit=fc, most=400)
        n = t["notes"]
        total = np.zeros((len(z), len(x)), complex if coherent else float)
        loss_t = np.array([surface_loss_db(fc, a, self.wind) for a in t["top_angles"]]) if self.wind > 0 else np.zeros_like(t["top_angles"])
        if self.wave_height > 0 and coherent:                                         # without coherence the scattered power stays in the water
            loss_t = loss_t + 8.686 * 2 * (2 * math.pi * fc / self.surface_speed * self.wave_height / 4 * np.sin(t["top_angles"])) ** 2
        cum = np.concatenate([np.zeros((rays, 1)), np.nancumsum(loss_t, 1)], 1)
        phase_b = None
        if coherent:
            r = bottom_reflection(np.nan_to_num(t["bottom_angles"], nan=0.5), self.bottom, fc, self.water_speed_at_bottom)
            r = np.where(np.isfinite(t["bottom_angles"]), r / np.maximum(np.abs(r), 1e-30), 1.0)
            phase_b = np.concatenate([np.ones((rays, 1)), np.cumprod(r, 1)], 1)
        mean = SoundPaths(self, source, 0, far, mean_depth=t["mean_depth"], spread_depth=t["spread_depth"])
        a_km = self._absorption(np.array([[fc]]), mean)[0]
        who = np.arange(rays)
        for m in range(len(x)):
            y = n["y"][:, :, m]
            ok = np.isfinite(y[0])
            if not ok.any():
                continue
            y, i = y[:, ok], who[ok]
            c = self._sound(y[0], y[1])[0]
            cosr = np.clip(y[2] * c, 1e-3, None)
            wide = np.abs(y[5]) * da                                       # width of the ray tube across the ray
            w = np.maximum(wide, np.minimum(math.pi * lam, 0.05 * n["length"][i, m]))
            loss = cum[i, np.minimum(n["tops"][i, m], cum.shape[1] - 1)] + a_km[i] * n["length"][i, m] / 1e3
            power = c / t["c0"][i] * np.cos(fan[i]) * da / (x[m] * w) * (n["damp"][i, m] * 10 ** (-loss / 20)) ** 2
            dn = (z[:, None] - y[1]) * cosr
            shape = np.exp(-0.5 * (dn / w) ** 2)
            if coherent:
                ph = -2 * np.pi * fc * (y[6] + (z[:, None] - y[1]) * y[3]) + 0.5 * np.pi * n["turns"][i, m] + np.pi * n["tops"][i, m]
                total[:, m] = (shape * np.sqrt(power * wide / w) * np.exp(1j * ph)
                                * phase_b[i, np.minimum(n["bottoms"][i, m], phase_b.shape[1] - 1)]).sum(1) / math.sqrt(2 * math.pi)
            else:
                total[:, m] = (shape * power).sum(1) / math.sqrt(2 * math.pi)
        p = np.abs(total) ** 2 if coherent else total
        out = -10 * np.log10(p + 1e-30)
        out[z[:, None] > self.depth(x)[None]] = np.nan
        return out
