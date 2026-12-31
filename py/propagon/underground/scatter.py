"""Waves that uneven walls scatter, followed as rays with a power.

The guided waves of :class:`~propagon.underground.Field` lose at every bounce what the bumps of a wall scatter. This power is
not gone: it goes on in other directions, turns into side tunnels and arrives late. :class:`Scatter` follows it by drawing
lots (Monte Carlo). Every ray has its own lots, always the same ones, and what happens to one ray changes nothing for the
others. Thus results repeat, on other computers too.

* The antenna sends rays with the power and the steepness of the waves that fit into the tunnel.
* At a wall a ray is reflected as Fresnel says. With the share that :class:`~propagon.underground.Rough` takes from the guided
  waves it is scattered instead: its wavenumber along the wall changes by a draw from the spectrum of the bumps, once if they are
  low, many times if they are high in wavelengths. The law is the same there and back. The field turns as on a small mirror
  that sends the ray this way.
* Rays drift outwards in curves, bounce off trains and enter side tunnels. What enters one does not come back. Only few rays
  find such a way. Thus eight scouts go along with every ray that comes near a crossing. They look for ways into the side
  tunnels, and only they are counted there; in the main tunnel only the others are.

Only the mean power comes out of this, without phases, and only for walls that have a ``length`` of their bumps. The tunnel is
taken to go on behind the antenna as its first piece, but what the antenna sends backwards is left out.
"""
from __future__ import annotations

import functools
import math

import numpy as np

from .line import Crossing, Rough, _gauss, _permittivity
from .rays import Outline
from .shapes import _is_metal

__all__ = ["Scatter"]

_LOW = 8                                                               # waves across a side of a rectangle whose picture is kept
_SCOUTS = 8                                                            # sent along with every ray that comes to a crossing


def _mixed(x):
    """64 bits that look random from a counter: SplitMix64 (Steele, Lea, Flood, doi:10.1145/2660193.2660195)."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


class _Rays:
    """Place ``p`` (3, n): along, across, up; direction ``d`` and field ``e`` (3, n); power ``w``; way so far; whether bumps
    have scattered the ray; whether it is a scout, which looks only for ways into side tunnels, while all others count only in the
    tunnel itself; the state of its own row of random numbers."""

    __slots__ = ("p", "d", "e", "w", "way", "stray", "scout", "state")

    def __init__(self, *parts):
        self.p, self.d, self.e, self.w, self.way, self.stray, self.scout, self.state = parts

    def __len__(self):
        return len(self.w)

    def split(self, times):
        """``times`` rays in the place of each. They part at the next bump."""
        r = self[np.repeat(np.arange(len(self)), times)]
        r.w, r.state = r.w / times, _mixed(r.state + np.arange(len(r), dtype=np.uint64) % np.uint64(times) + np.uint64(1))
        return r

    def lot(self, i=slice(None)):
        """The next random number, from 0 to 1, of each ray ``i``."""
        self.state[i] += np.uint64(0x9E3779B97F4A7C15)
        return (_mixed(self.state[i]) >> np.uint64(11)) * 2.0 ** -53

    def __getitem__(self, i):
        return _Rays(*(getattr(self, name)[..., i] for name in self.__slots__))

    @classmethod
    def join(cls, parts):
        return parts[0] if len(parts) == 1 else cls(*(np.concatenate([getattr(r, name) for r in parts], -1) for name in cls.__slots__))


class _Zone:
    """A part of piece ``i`` of the line from ``start`` to ``end``, as rays see it. ``near``: the crossings that are close."""

    def __init__(self, line, i, start, end, near, k, fc, basis=None):
        p = line.pieces[i]
        cross = isinstance(p, Crossing)
        q = line.pieces[i - 1] if cross else p
        self.shape = s = q.section
        self.outline, self.k = Outline(s), k
        self.start, self.end, self.number = float(start), float(end), sum(isinstance(p, Crossing) for p in line.pieces[:i])
        self.turn, self.climb = (0.0, 0.0) if cross else (1 / q.radius, 1 / q.climb)
        self.left, self.right, self.shut = (p.left, p.right, not p.ahead) if cross else (False, False, False)
        walls = q.walls or line.walls
        materials = [q.floor or line.floor or walls] + [walls] * 4 + [b.material for b in s.boxes]      # numbered like the parts of the outline
        self.eps = np.array([1 - 1e8j if _is_metal(m) else _permittivity(m, fc) for m in materials])
        rough = q.rough or line.rough
        self.rough = rough if rough and rough.length else None
        if self.rough:
            sine = np.linspace(0.0, 1.0, 501)
            self._lost = [4 * sine * rough.factor(k, sine, floor) for floor in (True, False)]
            self.heights = np.array([rough.height if rough.floor is None else rough.floor, rough.height]) * k
            self.balance = np.stack([_balance(max(float(h), 1e-6), k * rough.length) for h in self.heights], 1)
        sharp = max(abs(self.turn), abs(self.climb))
        self.sides = [side for side, there in ((1, any(c.left for c in near)), (-1, any(c.right for c in near))) if there]
        self.aside = min((0.5 * math.pi / k / max(c.width, s.height) for c in near), default=0.0)
        # straight steps that leave the curve by 2 cm, and so short that no ray turns back at once into the wall that it leaves
        self.stride = min(math.sqrt(8 * 0.02 / sharp), 1.9 * (sharp / k) ** (1 / 3) / sharp) if sharp else math.inf
        # Only certain steepnesses fit between two walls. Of the waves of other shapes only the lowest ones are kept apart.
        self.grid = (math.pi / k / s.width, math.pi / k / s.height) if s.kind == "rectangle" and not s.boxes and not sharp else None
        self.modes = None if self.grid or basis is None else basis.v
        n = min(len(self.modes), 60) if self.modes else 0
        self.kt = self.modes.kt[:n] / k if n else np.array([3.6 * 2 * (s.width + s.height) / (math.pi * s.area) / k])
        self.picture = n if not sharp else 0
        self.classes = (_LOW + 1) ** 2 if self.grid else self.picture + 1

    def lost(self, part, sine):
        """Exponent of the power that bumps take from a wave at this grazing angle."""
        if not self.rough:
            return np.zeros(len(sine))
        at = np.clip(sine, 0.0, 1.0) * 500
        i = np.minimum(at.astype(np.intp), 499)
        at = at - i
        low, high = ((1 - at) * t[i] + at * t[i + 1] for t in self._lost)
        return np.where(part == 0, low, np.where(part < 5, high, 0.0))

    def fit(self, r, old=None, normal=None):
        """Turn rays to the nearest wave that fits into the tunnel. ``old``: their directions before they met the wall with this ``normal``."""
        d = r.d
        if self.grid:
            new = d[1:].copy()
            for i, step in enumerate(self.grid):
                m = np.rint(np.abs(d[1 + i]) / step)
                if old is not None:                                    # a wave that hardly changed this way stays as it was
                    m = np.where((m == 0) & (np.abs(normal[1 + i]) < 0.5), np.rint(np.abs(old[1 + i]) / step), m)
                new[i] = np.where(d[1 + i] < 0, -1, 1) * np.maximum(m, 1) * step
        else:
            t = np.hypot(d[1], d[2])
            new = d[1:] * np.maximum(self.kt[0] / np.maximum(t, 1e-12), 1.0)
        rest = 1 - (new ** 2).sum(0)
        good = rest > 1e-3
        if self.grid is None:
            good &= t < self.kt[0]
        i = np.nonzero(good)[0]
        if len(i):
            n = np.stack([np.where(d[0, i] < 0, -1, 1) * np.sqrt(rest[i]), *new[:, i]])
            e = r.e[:, i] - (r.e[:, i] * n).sum(0) * n
            r.d[:, i], r.e[:, i] = n, e / np.maximum(np.sqrt((np.abs(e) ** 2).sum(0)), 1e-12)

    def leave(self, r, N):
        """Lift rays that go too flat from the outer side of a curve, where the inner normal is ``N``. No wave creeps along it flatter
        than the lowest one that fits there."""
        if self.stride == math.inf:
            return
        bend, wide = N[1] * self.turn + N[2] * self.climb, N[1] * self.turn * self.shape.width + N[2] * self.climb * self.shape.height
        least = np.minimum(1.9 * np.cbrt(np.maximum(bend, 0.0) / self.k), np.sqrt(np.maximum(wide, 0.0) / 2))
        sine = (r.d * N).sum(0)
        j = np.nonzero(sine < least)[0]
        d = r.d[:, j] + (least - sine)[j] * N[:, j]
        d /= np.sqrt((d * d).sum(0))
        e = r.e[:, j] - (r.e[:, j] * d).sum(0) * d
        r.d[:, j], r.e[:, j] = d, e / np.maximum(np.sqrt((np.abs(e) ** 2).sum(0)), 1e-12)

    def sort(self, d):
        """The class of each direction: waves with the same picture across the tunnel."""
        if self.grid:
            m, n = (np.clip(np.rint(np.abs(d[1 + i]) / step), 1, _LOW + 1).astype(np.intp) - 1 for i, step in enumerate(self.grid))
            return m * (_LOW + 1) + n
        if not self.picture:
            return np.zeros(d.shape[1], np.intp)
        t = np.hypot(d[1], d[2])
        return np.searchsorted((self.kt[1:] + self.kt[:-1]) / 2, t) + (t > 1.01 * self.kt[-1])

    def pictures(self, y, z):
        """Power of each class at points over its mean: ``(n, classes)``."""
        if self.grid:
            s, m = self.shape, np.arange(1, _LOW + 1)
            a, b = (np.c_[2 * np.sin(np.pi * m * t[:, None]) ** 2, np.ones(len(t))] for t in (y / s.width + 0.5, z / s.height))
            return (a[:, :, None] * b[:, None]).reshape(len(y), -1)
        if not self.picture:
            return np.ones((len(y), 1))
        return np.c_[self.modes.values(y, z)[:, :self.picture] ** 2 * self.shape.area, np.ones(len(y))]


@functools.lru_cache(maxsize=1)
def _upright():
    """Mean upright wavenumber after a step of a Cauchy spectrum of the width ``10^a``, as a table over ``a`` and the root of the sine."""
    a, s = np.linspace(-5, 3, 65), np.linspace(0, 1, 41)
    u, wu = _gauss(90)
    f, wf = _gauss(50)
    q = np.sqrt(1 / ((u + 1) / 2) ** 2 - 1)
    along = np.sqrt(1 - s ** 4)
    out = np.empty((len(a), len(s)))
    for i, b in enumerate(10 ** a):
        K = along[:, None, None] ** 2 + 2 * along[:, None, None] * b * q[:, None] * np.cos(np.pi / 2 * (f + 1)) + (b * q[:, None]) ** 2
        out[i] = np.einsum("suf,u,f->s", np.sqrt(np.maximum(1 - K, 0.0)), wu / 2, wf / 2)
    return a, s, np.log(np.maximum(out, 1e-12))


def _mean_up(wide, sine):
    a, s, table = _upright()
    x, y = np.clip((np.log10(wide) - a[0]) / (a[1] - a[0]), 0, len(a) - 1.001), np.clip(np.sqrt(sine) * (len(s) - 1), 0, len(s) - 1.001)
    i, j = x.astype(np.intp), y.astype(np.intp)
    x, y = x - i, y - j
    return np.exp((1 - x) * ((1 - y) * table[i, j] + y * table[i, j + 1]) + x * ((1 - y) * table[i + 1, j] + y * table[i + 1, j + 1]))


@functools.lru_cache(maxsize=1)
def _orders():
    """Sum over the orders ``n > 1`` of scattering, Poisson with the mean ``g``, of Cauchy spectra of the width ``n``, over one
    Cauchy spectrum of their mean width: a table over the decades of ``g`` and of the step in mean widths."""
    a, b = np.linspace(-2.5, 3, 56), np.linspace(-3, 3, 61)
    out = np.empty((len(a), len(b)))
    for i, g in enumerate(10 ** a):
        n = np.arange(1, int(g + 12 * math.sqrt(g)) + 20)
        w = np.exp(n * math.log(g) - g - np.cumsum(np.log(n)))[1:]
        n = n[1:]
        w /= w.sum()
        mean = w @ n
        y = 10 ** b[:, None]
        out[i] = (w * n / (n * n + (mean * y) ** 2) ** 1.5).sum(1) * mean ** 2 * (1 + y[:, 0] ** 2) ** 1.5
    return a, b, out


def _spectrum(g, step):
    """Density of the change of the wavenumber along the wall, of the first order and of all higher ones, in units of the width of
    the spectrum of the bumps: ``step`` too."""
    none = np.exp(-g)
    share = np.where(g < 1e-3, g * g * (0.5 - g / 3), 1 - (1 + g) * none)
    mean = np.where(g < 1e-3, 2 + g / 3, -g * np.expm1(-g) / np.maximum(share, 1e-300))
    y = step / mean
    a, b, table = _orders()
    u = np.clip((np.log10(np.maximum(g, 1e-12)) - a[0]) / (a[1] - a[0]), 0, len(a) - 1.001)
    v = np.clip((np.log10(np.maximum(y, 1e-12)) - b[0]) / (b[1] - b[0]), 0, len(b) - 1.001)
    i, j = u.astype(np.intp), v.astype(np.intp)
    u, v = u - i, v - j
    more = (1 - u) * ((1 - v) * table[i, j] + v * table[i, j + 1]) + u * ((1 - v) * table[i + 1, j] + v * table[i + 1, j + 1])
    return g * none / (2 * np.pi * (1 + step * step) ** 1.5), share * more / (2 * np.pi * mean ** 2 * (1 + y * y) ** 1.5)


def _shares(a, b, change):
    """How much of the first order and of the higher orders of a spectrum goes from the sine ``a`` to ``b`` when the wavenumber along
    the wall changes by ``change`` (over that of free space). The first order goes as in the small-slope approximation. The higher
    ones lie between it and small mirrors (Kirchhoff's method), one third of the way in decibels: this fits exact solutions
    between two uneven plates best (``tools/check_underground.py plates``)."""
    small = 4 * a * b / (a + b) ** 2
    return small, np.cbrt(small * (1 + (change / (a + b)) ** 2) ** 2)


def _both(kh, kl, a, b, step):
    """What a wall scatters from the sine ``a`` to ``b`` when the wavenumber along it changes by ``step / kl``, the same as from
    ``b`` to ``a``."""
    first, more = _spectrum((kh * (a + b)) ** 2, step)
    one, many = _shares(a, b, step / kl)
    return one * first + many * more


@functools.lru_cache(maxsize=64)
def _balance(kh, kl):
    """By what to multiply :func:`_both` at each sine, once for the wave that comes and once for the one that goes, for as much
    power to go into all directions together as the guided waves lose. A table over the root of the sine."""
    root = np.linspace(0, 1, 49)
    sine = np.maximum(root, 1e-3) ** 2
    lost = 4 * sine * Rough(kh, kl).factor(1.0, sine)
    wide = _wide(lost) / kl
    t, wt = _gauss(120)
    f, wf = _gauss(48)
    along = np.sqrt(1 - sine ** 2)
    first = 1 / np.sqrt(1 + ((1 + along) / wide) ** 2)
    u = first[:, None] + (1 - first[:, None]) * (t + 1) / 2
    q = wide[:, None] * np.sqrt(1 / u ** 2 - 1)
    K2 = along[:, None, None] ** 2 + 2 * (along[:, None] * q)[:, :, None] * np.cos(np.pi / 2 * (f + 1)) + q[:, :, None] ** 2
    up = np.sqrt(np.maximum(1 - K2, 0.0))
    part = _both(kh, kl, sine[:, None, None], np.maximum(up, 1e-12), q[:, :, None] * kl) * (up > 0) * kl ** 2
    part *= ((1 - first[:, None]) / 2 * wt * 2 * np.pi * wide[:, None] ** 2 / u ** 3)[:, :, None] * wf / 2
    at = np.minimum(np.sqrt(up) * 48, 47.999)
    i = at.astype(np.intp)
    row = np.broadcast_to(np.arange(49)[:, None, None], i.shape) * 49
    M = sum(np.bincount((row + j).ravel(), (part * v).ravel(), 49 * 49) for j, v in ((i, 1 - at + i), (i + 1, at - i))).reshape(49, 49)
    A, T = np.ones(49), -np.expm1(-lost)
    for _ in range(200):
        new = np.sqrt(A * T / (M @ A))
        if np.max(np.abs(new / A - 1)) < 1e-6:
            break
        A = new
    return A


def _wide(lost):
    """Mean order of what is scattered."""
    return np.where(lost > 1e-9, lost / np.maximum(-np.expm1(-lost), 1e-300), 1.0)


def _turned(lot, D, N, sine, lost, kh, kl, balance, flat, low, sides=(), aside=0.0, more=0.0):
    """New directions of rays that bumps scatter, and by what to weigh them. The wavenumber along the wall changes by a step of
    the spectrum of bumps with an exponential correlation, or of several orders of it. The steps are drawn from a Cauchy
    spectrum of the mean order and then weighed. Few rays turn along the tunnel, but only these get far. Thus the share ``flat``
    of them is drawn from such directions, down to a steepness ``low``. ``lot(i)``: the next random number of the rays ``i``.
    ``balance``: table of :func:`_balance` at each ray. The share ``more`` of the others is drawn along side tunnels, down to a
    steepness ``aside``; ``sides``: on which sides they open, 1 left and -1 right."""
    n = len(sine)
    level = np.abs(N[0]) < 0.5
    a = np.where(level, np.array([[1.0], [0.0], [0.0]]), np.array([[0.0], [1.0], [0.0]]))
    b = _cross(N, a)
    along = D + sine * N
    a0, b0 = (along * a).sum(0), (along * b).sum(0)
    widths = np.stack([_wide(lost), _wide((kh * (sine + 0.6)) ** 2)]) / kl      # as flat waves mostly go on, and as steep ones leave
    every = np.arange(n)
    wide = widths[(lot(every) < 0.4).astype(int), every]
    out, todo = np.empty((3, n)), every
    for _ in range(300):
        if not len(todo):
            break
        c, s = wide[todo], sine[todo]
        u, f, near = lot(todo), 2 * np.pi * lot(todo), c < 1
        # The upright wavenumber after a step q = c x is at most s + sqrt(2 q): draw steps with this weight, then correct. The
        # part with the root, x^1.5 / (1 + x^2)^1.5, is drawn from x^1.5 up to 1 and x^-1.5 beyond
        far = lot(todo) * (s + 2.4 * np.sqrt(2 * c)) > s
        x = np.where(far, np.where(u < 1 / 6, (6 * u) ** 0.4, np.maximum(1.2 * (1 - u), 1e-9) ** -2.0), np.sqrt(1 / np.maximum(u, 1e-9) ** 2 - 1))
        q = c * x
        A = np.where(near, a0[todo] + q * np.cos(f), np.sqrt(u) * np.cos(f))       # a wide spectrum: anywhere, then correct
        B = np.where(near, b0[todo] + q * np.sin(f), np.sqrt(u) * np.sin(f))
        up = np.sqrt(np.maximum(1 - A * A - B * B, 0.0))
        less = np.where(far, (1 + np.minimum(x, 1 / np.maximum(x, 1e-9)) ** 2) ** -1.5, 1.0)
        good = np.where(near, less * up / (s + np.sqrt(2 * q)), up * (1 + ((A - a0[todo]) ** 2 + (B - b0[todo]) ** 2) / c ** 2) ** -1.5)
        ok = lot(todo) < good
        j = todo[ok]
        out[:, j] = A[ok] * a[:, j] + B[ok] * b[:, j] + up[ok] * N[:, j]
        todo = todo[~ok]
    out[:, todo] = D[:, todo] + 2 * sine[todo] * N[:, todo]
    flat = np.where(level, flat, 0.0)                                  # not at walls that close the tunnel
    j, span = np.nonzero(lot(every) < flat)[0], math.log(1 / low)
    t, f, back = low ** lot(j), np.pi * (lot(j) - 0.5), lot(j) < 0.2
    out[:, j] = np.where(back, -1, 1) * np.sqrt(1 - t * t) * a[:, j] + t * (np.cos(f) * N[:, j] + np.sin(f) * b[:, j])
    if len(sides):
        # a side wall sends rays only straight across, and only if there is an opening: all around its normal; others half around
        wall, lid = np.abs(N[1]) > 0.5, np.abs(N[0]) > 0.5
        open_ = np.where(wall, sum(N[1] * side > 0 for side in sides), 1.0)
        more = more * open_
        j = np.nonzero(lot(every) < more)[0]
        t, f = aside ** lot(j), np.pi * (lot(j) - 0.5) * np.where(wall[j], 2, 1)
        x, z = np.eye(3)[0][:, None], np.eye(3)[2][:, None]
        out[:, j] = t * (np.cos(f) * np.where(wall[j], z, N[:, j]) + np.sin(f) * np.where(lid[j], z, x))
        out[1, j] = np.where(wall[j], N[1, j], np.asarray(sides)[(lot(j) * len(sides)).astype(int)]) * np.sqrt(1 - t * t)
    up = np.maximum((out * N).sum(0), 1e-12)
    t2, step = np.maximum(1 - out[0] ** 2, 1e-12), np.sqrt(((out - along - up * N) ** 2).sum(0))
    drawn = sum(share * c / (2 * np.pi * (c * c + step * step) ** 1.5) / _mean_up(c, sine) for share, c in zip((0.6, 0.4), widths)) * up
    other = np.where(t2 >= low * low, np.where(out[0] > 0, 0.8, 0.2) * np.abs(out[0]) / (np.pi * t2 * span * up), 0.0)
    mix = (1 - flat) * drawn + flat * other
    if len(sides):
        t2 = np.maximum(1 - out[1] ** 2, 1e-12)
        side = sum(out[1] * v > 0 for v in sides) / np.where(wall, 2, len(sides))
        mix = (1 - more) * mix + more * np.where(t2 >= aside * aside, side * np.abs(out[1]) / (np.pi * t2 * math.log(1 / aside) * up), 0.0)
    wanted = _both(kh, kl, sine, up, step * kl) * kl ** 2 * _at(balance, sine) * _at(balance, up) / -np.expm1(-lost)
    return out, wanted / np.maximum(mix, 1e-300)


def _at(table, sine):
    """Values from a table over the root of the sine, one table ``(49, n)`` for each ray."""
    x = np.minimum(np.sqrt(np.clip(sine, 0, 1)) * 48, 47.999)
    i, n = x.astype(np.intp), np.arange(len(sine))
    return table[i, n] * (1 - x + i) + table[i + 1, n] * (x - i)


def _cross(a, b):
    return np.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


class Scatter:
    """What uneven walls scatter along the line of a ``field``: mean power at every place. ``rays``: how many are followed;
    ``far``: up to this distance (m) from the antenna; ``flat``: shares of the scattered rays that are drawn from directions
    along the tunnel, at a later and at the first bump."""

    def __init__(self, field, rays: int = 24000, seed: int = 1, far: float = 5000.0, flat=(0.1, 0.3)):
        self.field, self.k, self.rays, self.flat = field, field.k, int(rays), flat
        self._start = np.uint64(int(seed) << 40)                       # far apart from the rows of other seeds
        line, x0 = field.line, field.x0
        bases = {id(p.piece): p.basis for p in field.parts if not isinstance(p.piece, Crossing)}
        bases = {i: b for i, b in bases.items() if hasattr(b, "v")}    # those of tunnels that are not plain rectangles
        # the last metres of a tunnel before a crossing are a zone of their own: bumps there send most of what turns into a side tunnel
        self.zones, first = [], []
        for i, p in enumerate(line.pieces):
            a, b = line.starts[i], line.starts[i + 1]
            before, after = (q if isinstance(q, Crossing) else None for q in ((line.pieces[i - 1] if i else None), (*line.pieces, None)[i + 1]))
            if isinstance(p, Crossing):
                parts = [(a, b, [p])]
            else:
                lo, hi = a + p.section.width * (before is not None), b - p.section.width * (after is not None)
                parts = [(a, lo, [before]), (lo, hi, []), (hi, b, [after])] if lo < hi else [(a, b, [c for c in (before, after) if c])]
            first.append(len(self.zones))
            self.zones += [_Zone(line, i, *part, field.k, field.fc, bases.get(id(p))) for part in parts if part[1] > part[0]]
        # cells along the tunnel that grow with the distance
        end = min(line.length, x0 + far)
        cuts = np.unique(np.r_[x0, [s for s in line.starts if x0 < s < end], end])
        edges = [np.array([x0])]
        for a, b in zip(cuts, cuts[1:]):
            x = [a]
            while x[-1] < b:
                x.append(x[-1] + max(0.5, 0.05 * (x[-1] - x0)))
            edges.append(a + (np.array(x[1:]) - a) * (b - a) / (x[-1] - a))
        self.edges = np.concatenate(edges)
        self._zone = np.array(first)[np.clip(np.searchsorted(line.starts, (self.edges[1:] + self.edges[:-1]) / 2) - 1, 0, len(first) - 1)]
        self._room = max(z.classes for z in self.zones)
        self.leaving = {}
        self.power = self._run()

    # ---- rays ---------------------------------------------------------------------------
    def _launch(self, n):
        f = self.field
        if f._from:
            main, crossing, side, _ = f._from
            r = main.scatter.leaving.get((crossing, side))
            if r is None or not len(r):
                return {}
            r = r.split(max(1, round(n / len(r))))
            self.zones[0].fit(r)
            return {0: self._pass(r, None, self.zones[0])}
        y0, z0, pol = f._antenna
        i = max(int(np.searchsorted([z.start for z in self.zones], f.x0, side="right")) - 1, 0)
        zone = self.zones[i]
        low = 0.5 * (min(zone.grid) if zone.grid else zone.kt[0])
        r = _Rays(np.repeat([[f.x0], [y0], [z0]], n, 1).astype(float), None, None, np.zeros(n), np.zeros(n), np.zeros(n, bool),
                  np.zeros(n, bool), _mixed(np.arange(n, dtype=np.uint64) + self._start))
        t = low * (math.pi / 2 / low) ** ((np.arange(n) + r.lot()) / n)      # as many flat rays as steep ones
        w = np.sin(t) * t * math.log(math.pi / 2 / low) / (2 * n)
        a = 2 * np.pi * ((np.arange(n) * 0.6180339887498949 + r.lot()[0]) % 1)
        d = np.stack([np.cos(t), np.sin(t) * np.cos(a), np.sin(t) * np.sin(a)])
        # the waves that fit into the tunnel, each with the power that the antenna gives it at its place
        if zone.grid:
            for c, step, at in ((1, zone.grid[0], y0 / zone.shape.width + 0.5), (2, zone.grid[1], z0 / zone.shape.height)):
                w = w * 2 * np.sin(np.pi * np.rint(np.abs(d[c]) / step) * at) ** 2
        elif zone.modes:
            kt = zone.modes.kt / self.k
            share = zone.modes.values(y0, z0)[0] ** 2 * zone.shape.area
            full, area = zone.shape.area * self.k ** 2 / (4 * math.pi) * kt[-1] ** 2, np.sin(t) ** 2 / kt[-1] ** 2
            j = np.minimum((area * len(kt)).astype(np.intp), len(kt) - 1)
            here = area < 1
            w = np.where(here, w * share[j] * len(kt) / full, w)
            s = np.where(here, kt[j], np.sin(t))
            d = np.stack([np.sqrt(1 - s * s), s * np.cos(a), s * np.sin(a)])
        e = np.array([0.0, *pol])[:, None] - (d[1] * pol[0] + d[2] * pol[1]) * d
        e = e / np.maximum(np.sqrt((e * e).sum(0)), 1e-9)
        r.d, r.e, r.w = d, e.astype(complex), w
        zone.fit(r)
        return {i: self._pass(r[w > 0], None, zone)}

    def _run(self, echo=None):
        """Follow all rays. Returns the power ``(2, 3, cells, classes)``: of rays that no bump and that some bump has scattered,
        along, across, up."""
        zones, x0 = self.zones, self.field.x0
        T, pool, leaving = np.zeros((2, 3, len(self.edges) - 1, self._room)), {i: [r] for i, r in self._launch(self.rays).items()}, {}
        behind = self.field._from is None
        self.events = self.steps = self.lost = 0
        low = 1e-9 / self.rays
        while pool:
            i = max(pool, key=lambda j: sum(map(len, pool[j])))        # always where most rays are
            r, zone = _Rays.join(pool.pop(i)), zones[i]
            r.p, r.d = np.round(r.p, 9), np.round(r.d, 9)              # computers differ in the last digits, which would grow
            self.events, self.steps = self.events + 1, self.steps + len(r)
            wall, normal, part, gate, t = self._ahead(zone, r, i or not behind)
            curved = zone.stride < math.inf
            if curved:                                                 # half of the turn before the step and the rest behind it
                half = t / 2
                self._bend(zone, r, half)
                wall, normal, part, gate, t = self._ahead(zone, r, i or not behind)
            keep = np.isfinite(wall)                                   # else slipped out as it grazed a round wall: a few in 100,000
            self.lost += len(r) - int(np.count_nonzero(keep))
            t, gate = np.where(keep, t, 0.0), np.where(keep, gate, np.inf)
            step = t * r.d[0]
            if curved:                                                 # the inner side of a curve is shorter
                step *= 1 + (r.p[1] + r.d[1] * t / 2) * zone.turn + (r.p[2] + r.d[2] * t / 2 - zone.shape.height / 2) * zone.climb
            self._count(T, zone, r, t, step, echo)
            r.p, r.way = r.p + np.stack([step, t * r.d[1], t * r.d[2]]), r.way + t
            if curved:
                self._bend(zone, r, t - half)
            wall, gate = (wall <= t) & (wall <= gate), (gate <= t) & (gate < wall)
            for side, there, which in (("left", zone.left, 1), ("right", zone.right, 2)):
                j = wall & (part == which) if there else None
                if there and j.any():
                    leaving.setdefault((zone.number, side), []).append(self._aside(r[j & r.scout], zone, side))
                    keep, wall = keep & ~j, wall & ~j
            j = np.nonzero(wall)[0]
            if len(j):
                q, N = r[j], np.concatenate([np.zeros((1, len(j))), normal[:, j]])
                self._bounce(zone, q, N, part[j])
                zone.leave(q, N)
                r.d[:, j], r.e[:, j], r.w[j], r.stray[j], r.state[j] = q.d, q.e, q.w, q.stray, q.state
            for to in (i + 1, i - 1):
                j = np.nonzero(gate & ((r.d[0] > 0) == (to > i)))[0]
                if not len(j):
                    continue
                keep[j], q = False, r[j]
                if 0 <= to < len(zones):
                    ok = zones[to].shape.contains(q.p[1], q.p[2])
                    pool.setdefault(to, []).append(self._pass(q[ok], zone, zones[to]))
                    q = q[~ok]
                elif not (zone.shut and to > i):                       # out of the line
                    continue
                if len(q):                                             # against the end of a train or of the tunnel
                    N = np.zeros((3, len(q)))
                    N[0] = -np.sign(q.d[0])
                    self._bounce(zone, q, N, np.ones(len(q), int))
                    pool.setdefault(i, []).append(q)
            keep &= (r.p[0] > x0 - 60) & (r.p[0] < self.edges[-1])
            weak = np.nonzero(r.w < low)[0]
            keep[weak] &= r.lot(weak) < 0.1
            r.w[weak] *= 10
            if keep.any():
                pool.setdefault(i, []).append(r[keep])
            pool = {j: v for j, v in pool.items() if sum(map(len, v))}
            if self.events > 20000:                                    # never seen: a guard against rays without an end
                self.lost += sum(len(r) for v in pool.values() for r in v)
                break
        self.leaving = {key: _Rays.join(v) for key, v in leaving.items()}
        area = np.array([z.shape.area for z in zones])[self._zone]
        self._scale = np.pi / self.k ** 2 / (area * np.diff(self.edges))   # lambda^2 / (4 pi) over the volume of the cell
        return T * self._scale[:, None]

    @staticmethod
    def _ahead(zone, r, closed):
        """What rays meet next: distance to the wall with its normal and part, to the end of the piece, and to the nearer one."""
        wall, normal, part = zone.outline.hit(r.p[1:], r.d[1:])
        with np.errstate(divide="ignore", invalid="ignore"):
            gate = (np.where(r.d[0] > 0, zone.end, zone.start if closed else -np.inf) - r.p[0]) / r.d[0]
        gate = np.where(np.isfinite(gate), np.maximum(gate, 0.0), np.inf)
        return wall, normal, part, gate, np.minimum(np.minimum(wall, gate), zone.stride)

    def _bounce(self, zone, r, N, part):
        """Reflect or scatter rays at a wall with the inner normal ``N``."""
        D, sine = r.d, np.clip(-(r.d * N).sum(0), 1e-9, 1.0)
        new, lost = D + 2 * sine * N, zone.lost(part, sine)
        share = -np.expm1(-lost)
        # enough scattered rays also from low bumps
        chance = np.where(lost == 0, 0.0, np.maximum(share, np.where(r.scout, 0.5, np.where(r.stray, 0.0, 0.2))))
        hit = r.lot() < chance
        with np.errstate(divide="ignore", invalid="ignore"):
            r.w = r.w * np.where(hit, share / chance, np.where(chance < 1, (1 - share) / (1 - chance), 0.0))
        if hit.any():
            low = 0.5 * (min(zone.grid) if zone.grid else zone.kt[0])
            flat, more, h = np.where(r.scout, 0.0, np.where(r.stray, *self.flat))[hit], np.where(r.scout[hit], 0.75, 0.0), (part[hit] > 0).astype(int)
            which = np.nonzero(hit)[0]
            new[:, hit], weigh = _turned(lambda i: r.lot(which[i]), D[:, hit], N[:, hit], sine[hit], lost[hit], zone.heights[h],
                                         zone.k * zone.rough.length, zone.balance[:, h], flat, low, zone.sides, zone.aside, more)
            r.w[hit] *= weigh
        F = new - D                                                    # normal of the small mirror that turns the ray this way
        size = np.sqrt((F * F).sum(0))
        F = np.where(size > 1e-9, F / np.maximum(size, 1e-9), N)
        s = np.clip(-(D * F).sum(0), 1e-9, 1.0)
        level = _cross(D, F)
        size = np.sqrt((level * level).sum(0))
        level = np.where(size > 1e-9, level / np.maximum(size, 1e-9), np.roll(F, 1, 0))
        eps = zone.eps[part]
        root = np.sqrt(eps - 1 + s * s)
        a = (r.e * level).sum(0) * (s - root) / (s + root)
        b = (r.e * _cross(level, D)).sum(0) * (eps * s - root) / (eps * s + root)
        power = np.abs(a) ** 2 + np.abs(b) ** 2
        r.e = (a * level + b * _cross(level, new)) / np.sqrt(np.maximum(power, 1e-300))
        r.w, r.d = r.w * power, new
        if hit.any():
            q = r[hit]
            zone.fit(q, D[:, hit], N[:, hit])
            r.d[:, hit], r.e[:, hit], r.stray = q.d, q.e, r.stray | hit

    @staticmethod
    def _pass(r, a, b):
        """Rays that go from the zone ``a`` to ``b``. Few would turn into a side tunnel: near a crossing scouts come along."""
        near = a is not None and a.sides
        if b.sides and not near:
            s = r.split(_SCOUTS)
            s.scout[:] = True
            return _Rays.join([r, s])
        return r[~r.scout] if near and not b.sides else r

    @staticmethod
    def _bend(zone, r, t):
        """A curve turns the tunnel under a ray that goes straight."""
        for curve, c in ((zone.turn, 1), (zone.climb, 2)):
            if curve:
                a = curve * r.d[0] * t
                for v in (r.d, r.e):
                    v[0], v[c] = np.cos(a) * v[0] + np.sin(a) * v[c], np.cos(a) * v[c] - np.sin(a) * v[0]

    @staticmethod
    def _aside(r, zone, side):
        """Rays in an opening, as the side tunnel sees them."""
        s = 1 if side == "left" else -1
        look = lambda v: np.stack([s * v[1], -s * v[0], v[2]])         # noqa: E731
        p = np.stack([0 * r.w, -s * (r.p[0] - (zone.start + zone.end) / 2), r.p[2]])
        return _Rays(p, look(r.d), look(r.e), r.w, r.way, r.stray, np.zeros(len(r), bool), r.state)

    # ---- counting ------------------------------------------------------------------------
    def _count(self, T, zone, r, t, step, echo):
        """Add the straight steps of rays to the cells they pass."""
        edges, a, b = self.edges, r.p[0], r.p[0] + step
        lo, hi = np.maximum(np.minimum(a, b), edges[0]), np.minimum(np.maximum(a, b), edges[-1])
        i = np.nonzero((hi >= lo) & ~r.scout & (r.stray | (echo is None)))[0]      # sent back beyond the antenna: not counted
        lo, hi, size = lo[i], hi[i], np.abs(step[i])
        first = np.clip(np.searchsorted(edges, lo, side="right") - 1, 0, len(edges) - 2)
        last = np.clip(np.searchsorted(edges, hi, side="left") - 1, first, len(edges) - 2)
        n = last - first + 1
        at = np.repeat(np.arange(len(n)), n)
        cell = first[at] + np.arange(len(at)) - np.repeat(np.cumsum(n) - n, n)
        low, high = np.maximum(lo[at], edges[cell]), np.minimum(hi[at], edges[cell + 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            part = np.where(size[at] > 1e-9, (high - low) / size[at], 1.0)
        i = i[at]
        w = r.w[i] * t[i] * part
        kind = zone.sort(r.d[:, i])
        if echo:                                                       # by delay too, only for the cells and the field asked for
            rows, pol, span, bins, H = echo
            use = np.nonzero(rows[cell] >= 0)[0]
            i, cell, middle = i[use], cell[use], ((low + high) / 2)[use]
            late = r.way[i] + np.abs(middle - a[i]) / np.maximum(np.abs(step[i]), 1e-9) * t[i] - (middle - self.field.x0)
            key = (rows[cell] * bins + np.rint(late / span).astype(np.intp) % bins) * H.shape[-1] + kind[use]
            w = w[use] * (np.array(pol) ** 2 @ np.abs(r.e[:, i]) ** 2)
            H += np.bincount(key, w, H.size).reshape(H.shape)
            return
        key = (r.stray[i] * T.shape[2] + cell) * T.shape[3] + kind
        for c in range(3):
            T[:, c] += np.bincount(key, w * np.abs(r.e[c, i]) ** 2, T[:, c].size).reshape(T[:, c].shape)

    def gain(self, x, y=0.0, z=1.5, pol=(0.0, 0.0, 1.0), which=1):
        """Mean power gain of the scattered waves at points for an antenna without gain whose field has the direction ``pol``:
        along the tunnel, across, up. ``which=0``: the waves that no bump has scattered yet, for checks."""
        x, y, z = (np.asarray(v, float) for v in np.broadcast_arrays(x, y, z))
        shape, x, y, z = x.shape, x.ravel(), y.ravel(), z.ravel()
        P = np.einsum("cij,c->ij", self.power[which], np.asarray(pol, float) ** 2)
        middle, out = (self.edges[1:] + self.edges[:-1]) / 2, np.zeros(len(x))
        i = np.clip(np.searchsorted(self.edges, x, side="right") - 1, 0, len(middle) - 1)
        for n in np.unique(self._zone[i]):
            s, zone = np.nonzero(self._zone[i] == n)[0], self.zones[n]
            cells = np.nonzero(self._zone == n)[0]
            inside = zone.shape.contains(y[s], z[s])
            yz, which_ = np.unique(np.c_[y[s], z[s]], axis=0, return_inverse=True)
            level = np.log10(np.maximum(P[cells, :zone.classes] @ zone.pictures(*yz.T).T, 1e-40))      # (cells, places)
            at = np.clip(np.interp(x[s], middle[cells], np.arange(len(cells))), 0, len(cells) - 1)
            j = np.minimum(at.astype(int), len(cells) - 1)
            k = np.minimum(j + 1, len(cells) - 1)
            which_ = which_.ravel()
            out[s] = np.where(inside, 10 ** (level[j, which_] * (1 - (at - j)) + level[k, which_] * (at - j)), 0.0)
        return out.reshape(shape)

    def echoes(self, x, y=0.0, z=1.5, pol=(0.0, 0.0, 1.0), span: float = 3.0, bins: int = 100):
        """The same power by delay: ``(..., bins)``. Bin ``i`` holds the ways that are ``i span`` m longer than the straight one
        along the tunnel; later ones fold back."""
        x, y, z = (np.asarray(v, float) for v in np.broadcast_arrays(x, y, z))
        shape, x, y, z = x.shape, x.ravel(), y.ravel(), z.ravel()
        cell = np.clip(np.searchsorted(self.edges, x, side="right") - 1, 0, len(self.edges) - 2)
        asked, row = np.unique(cell, return_inverse=True)
        rows = np.full(len(self.edges) - 1, -1)
        rows[asked] = np.arange(len(asked))
        H = np.zeros((len(asked), int(bins), self._room))
        self._run((rows, pol, float(span), int(bins), H))
        out = np.empty((len(x), int(bins)))
        for i, (c, j) in enumerate(zip(cell, row.ravel())):
            zone = self.zones[self._zone[c]]
            picture = zone.pictures(y[i:i + 1], z[i:i + 1])[0] * zone.shape.contains(y[i], z[i])
            out[i] = H[j][:, :zone.classes] @ picture * self._scale[c]
        return out.reshape(shape + (int(bins),))
