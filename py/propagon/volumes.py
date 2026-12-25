"""Volumes that waves pass through: tree crowns, forests, rain, snow, fog and air.

A :class:`Medium` says what a cubic metre does to a wave (its
:class:`~propagon.particles.Optics`), a :class:`Volume` says where it is. Added to
a scene (:meth:`Scene.add_tree <propagon.scene.Scene.add_tree>`,
:meth:`~propagon.scene.Scene.add_forest`,
:meth:`~propagon.scene.Scene.set_weather`,
:meth:`~propagon.scene.Scene.add_volume`), a volume changes what the ray tracer returns:

* every traced path loses power along its way through the volume, for both
  polarizations, and gets a little more phase;
* the lost power that is not turned into heat comes back as scattered paths
  (``Paths.kind == 10``). They follow the vector radiative transfer equation:
  random walks from the transmitter scatter once, twice or many times on
  the particles, each time with the directions and the polarization that the
  particles give, and send a part to every receiver. A few hundred thousand such
  parts are thinned to a fixed number of paths of the same total power, with the
  right delays, directions and polarization and with random phases.

A leaf that moves in the wind or a drop that falls changes the length of its
paths: :meth:`RayTracer.trace_series <propagon.raytrace.RayTracer.trace_series>` gives the
fading, ``Paths.doppler`` the shifts.
"""
from __future__ import annotations

import copy
import functools
import json
from importlib import resources

import numpy as np

from .geometry import SPEED_OF_LIGHT, phi_hat, theta_hat
from .particles import (_ELEVATIONS, SCATTER_ANGLES, Branches, Drops, Leaves, Optics, _drop_sizes, _solid, drop_axis_ratio,
                        fall_speed, gamma_spectrum)
from .pieces import Pieces, piece

__all__ = ["Medium", "Volume", "Fitted", "Air", "rain", "fog", "snowfall", "air", "foliage", "oak", "conifer", "vegetation",
           "vegetation_species", "get_medium", "ret_loss", "KIND_VOLUME"]

KIND_VOLUME = 10             # Paths.kind of a path scattered inside a volume
_KEEP = 6                    # interaction points kept per scattered path


# --------------------------------------------------------------------------- #
# Media
# --------------------------------------------------------------------------- #
class Medium:
    """A mixture of particles (anything with ``optics(fc)``) that fills a volume.

    ``sway``: metres of random movement per m/s of wind (leaves and branches);
    ``falling``: a function that turns random numbers into fall speeds (drops).
    Media can be added: ``rain(20) + fog(0.1)``."""

    def __init__(self, name: str, *parts, sway: float = 0.0, falling=None):
        self.name, self.parts, self.sway, self.falling = name, list(parts), float(sway), falling
        self._cache = {}
        self._mixed = [self]                 # the media this one was added from: each moves in its own way

    def optics(self, fc: float, band=None) -> Optics:
        """Loss, phase and scattering of a cubic metre at ``fc`` (Hz).

        With a ``band = (lowest, highest)`` the particles that take long are worked out at a few
        frequencies of the band only, and interpolated in between within 1 %."""
        key = float(fc) if band is None else (float(fc), float(band[0]), float(band[1]))
        if key not in self._cache:
            total = None
            for i, p in enumerate(self.parts):
                if band is None or not getattr(p, "costly", False):
                    o = p.optics(float(fc))
                else:
                    name = (i,) + key[1:]
                    if name not in self._cache:
                        self._cache[name] = _Between(p, *key[1:])
                    o = self._cache[name].optics(float(fc))
                total = o if total is None else total + o
            self._cache[key] = total
        return self._cache[key]

    def loss_db(self, fc: float, polarization: str = "V", elevation: float = 0.0) -> float:
        """Loss of the direct wave in dB per metre."""
        return self.optics(fc).loss_db(polarization, elevation)

    def __add__(self, other):
        if not isinstance(other, Medium):
            return NotImplemented
        both = Medium(f"{self.name} + {other.name}", *self.parts, *other.parts, sway=max(self.sway, other.sway),
                      falling=self.falling or other.falling)
        both._mixed = self._mixed + other._mixed
        return both

    def __repr__(self):
        return f"Medium({self.name!r})"


class _Between:
    """The optics of particles over a band, interpolated between a few frequencies."""

    def __init__(self, part, lo, hi, tol: float = 0.03):
        self.lo, self.hi, n = np.log(lo), np.log(hi), 3
        f, O = self._nodes(n), [part.optics(x) for x in self._nodes(n)]
        while True:
            self.x, self.table = np.log(f), self._pack(O)
            f = self._nodes(2 * n - 1)
            new = [part.optics(x) for x in f[1::2]]
            miss = max(self._miss(self.optics(o.fc), o) for o in new)
            both = [None] * len(f)
            both[::2], both[1::2] = O, new
            O, n = both, len(f)
            if miss <= tol or n >= 33:
                break
        self.x, self.table = np.log(f), self._pack(O)

    def _nodes(self, n):
        from .wideband import chebyshev
        return np.exp(chebyshev(self.lo, self.hi, n))

    @staticmethod
    def _miss(a, b):
        w = np.sin(SCATTER_ANGLES)
        return max(np.max(np.abs(a.loss - b.loss) / b.loss),
                   np.sum(w * np.abs(a.scatter * a.phase_function - b.scatter * b.phase_function)) / max(np.sum(w * b.loss.mean() * b.phase_function), 1e-300))

    @staticmethod
    def _pack(O):
        low = lambda x: np.log(np.maximum(x, 1e-14 * np.max(x) + 1e-300))     # noqa: E731
        return dict(loss=np.stack([low(o.loss) for o in O]), phase=np.stack([o.phase / o.fc for o in O]),
                    **{k: np.stack([low(o.scatter * getattr(o, k)) for o in O]) for k in ("p2", "p1", "px")},
                    p12=np.stack([o.p12 / np.sqrt(np.maximum(o.p1 * o.p2, 1e-300)) for o in O]))

    def optics(self, fc):
        from .wideband import interpolation
        w = interpolation(self.x, np.log(fc))[0]
        t = {k: np.einsum("k,k...->...", w, v) for k, v in self.table.items()}
        s2, s1, sx = (np.exp(t[k]) / (4 * np.pi) for k in ("p2", "p1", "px"))
        return Optics.of(fc, np.exp(t["loss"]), t["phase"] * fc, s2, s1, t["p12"] * np.sqrt(s1 * s2), sx)


class Fitted:
    """The phase function of the radiative energy transfer model: a Gaussian
    lobe ahead with the share ``alpha`` and the 3 dB width ``beta_deg`` plus the
    same power in all directions, with the loss ``kappa`` (1/m) and the
    ``albedo``. ``cross_polar_db``: scattered power with turned polarization."""

    def __init__(self, kappa: float, albedo: float, alpha: float, beta_deg: float, cross_polar_db: float = -12.0):
        self.kappa, self.albedo, self.alpha = float(kappa), float(albedo), float(alpha)
        self.beta_deg, self.cross_polar_db = float(beta_deg), float(cross_polar_db)

    def optics(self, fc: float) -> Optics:
        lobe = np.exp(-(SCATTER_ANGLES / np.deg2rad(0.6 * self.beta_deg)) ** 2)
        p = self.alpha * lobe / _solid(SCATTER_ANGLES, lobe) + 1 - self.alpha
        x = 1 / (1 + 10 ** (-self.cross_polar_db / 10))
        p = p * self.kappa * self.albedo / (4 * np.pi)
        return Optics.of(fc, self.kappa, 0.0, p * (1 - x), p * (1 - x), p * (1 - x), p * x)


class Air:
    """Absorption by oxygen and water vapour (ITU-R P.676-12), no scattering."""

    def __init__(self, **atmosphere):
        self.atmosphere = atmosphere

    def optics(self, fc: float) -> Optics:
        from .absorption import specific_attenuation
        g = float(np.sum(specific_attenuation(fc / 1e9, **self.atmosphere))) * np.log(10) / 1e4
        z = np.zeros(len(SCATTER_ANGLES))
        return Optics.of(fc, g, 0.0, z, z, z, z)


def air(pressure_hpa: float = 1013.25, temperature_k: float = 288.15, humidity_gm3: float = 7.5) -> Medium:
    """The gases of the atmosphere."""
    return Medium("air", Air(pressure_hpa=pressure_hpa, temperature_k=temperature_k, humidity_gm3=humidity_gm3))


def rain(rate: float, temperature_c: float = 15.0, spectrum=None) -> Medium:
    """Rain of ``rate`` mm/h: oblate drops with an exponential spread of
    sizes (or ``spectrum``, drops per m3 and metre of diameter)."""
    from .dielectrics import water
    n = gamma_spectrum(rate, shape=0.0) if spectrum is None else spectrum
    drops = Drops(n, functools.partial(water, temperature_c=temperature_c), drop_axis_ratio)

    def falling(u):                                                          # speeds of the drops that scatter: about D^4 to D^6
        d, w = _drop_sizes()
        c = np.cumsum(w * n(d) * d ** 4.5)
        return fall_speed(np.interp(u * c[-1], c, d))
    return Medium(f"rain {rate:g} mm/h", drops, falling=falling)


def fog(water_g_m3: float, temperature_c: float = 8.0) -> Medium:
    """Fog or cloud with ``water_g_m3`` grams of droplets per m3 (0.05: about 300 m
    visibility, 0.5: 50 m, ITU-R P.840-9). The droplets are taken as 0.02 mm wide."""
    from .dielectrics import water
    d = 2e-5
    cloud = _Equal(d, float(water_g_m3) / (1e6 * np.pi / 6 * d ** 3), functools.partial(water, temperature_c=temperature_c))
    return Medium(f"fog {water_g_m3:g} g/m3", cloud, falling=lambda u: np.full(len(u), 0.01))


class _Equal:
    """Equal spheres."""

    def __init__(self, diameter, number, permittivity):
        self.diameter, self.number, self.permittivity = diameter, number, permittivity

    def optics(self, fc):
        from .particles import _one_drop
        e = complex(self.permittivity(fc)) if callable(self.permittivity) else complex(self.permittivity)
        a, b, _, s = _one_drop(self.diameter, None, e, float(fc))
        n = self.number
        return Optics.of(fc, n * a, n * b, n * s[0].real, n * s[1].real, n * s[2], np.zeros(len(SCATTER_ANGLES)))


def foliage(leaves=(), branches=(), name: str = "foliage", sway: float = 7e-4) -> Medium:
    """Leaves and branches of your own (:class:`~propagon.particles.Leaves`,
    :class:`~propagon.particles.Branches`)."""
    one = lambda v: list(v) if isinstance(v, (list, tuple)) else [v]     # noqa: E731
    return Medium(name, *one(leaves), *one(branches), sway=sway)


def oak(in_leaf: bool = True, density: float = 1.0) -> Medium:
    """The crown of an oak: five sizes of branches and the leaves as measured on a
    tree in Boxtel, the Netherlands (ITU-R P.833-10, Table 9). ``density``: more or fewer of all."""
    # radius (cm), length or thickness (cm), number per m3, largest tilt (degrees, Step 4 of the recommendation)
    wood = [(11.4, 131, 0.013, 45), (6.0, 99, 0.073, 45), (2.8, 82, 0.41, 90), (0.7, 54, 5.1, 90), (0.2, 12, 56, 90)]
    parts = [Branches(r / 100, h / 100, n * density, tilt) for r, h, n, tilt in wood]
    if in_leaf:
        parts.append(Leaves(0.037, 0.0002, number=420 * density))
    return Medium("oak in leaf" if in_leaf else "oak out of leaf", *parts, sway=7e-4)


def conifer(needle_area: float = 0.3, needle_length: float = 0.05, needle_width: float = 1e-3, density: float = 1.0) -> Medium:
    """The crown of a pine or cedar: needles with ``needle_area`` square
    metres of width times length per m3, on the thinner branches of :func:`oak`."""
    from .dielectrics import leaf
    needles = Branches(needle_width / 2, needle_length, needle_area * density / (needle_width * needle_length), 90, leaf)
    return Medium("conifer", needles, *(Branches(r / 100, h / 100, n * density) for r, h, n in ((2.8, 82, 0.41), (0.7, 54, 5.1),
                                                                                               (0.2, 12, 56))), sway=7e-4)


@functools.lru_cache(maxsize=1)
def _p833():
    return json.loads(resources.files("propagon").joinpath("data", "p833_ret.json").read_text(encoding="utf-8"))["species"]


def vegetation_species() -> dict:
    """Species and seasons with fitted parameters, with the frequencies in GHz."""
    return {s: {k: [r[0] for r in rows] for k, rows in v.items()} for s, v in _p833().items()}


class _Species:
    def __init__(self, species, season):
        t = _p833()
        if species not in t:
            raise ValueError(f"unknown species {species!r}; choose from {', '.join(t)}")
        if season not in t[species]:
            raise ValueError(f"{species} was measured {' and '.join(t[species])} only")
        self.rows = np.array(t[species][season])

    def parameters(self, fc):
        """``alpha``, ``beta`` (degrees), albedo and loss (1/m), linear in the logarithm of the frequency."""
        x = np.log(self.rows[:, 0])
        return [float(np.interp(np.log(fc / 1e9), x, self.rows[:, i])) for i in (1, 2, 3, 4)]

    def optics(self, fc):
        a, b, w, k = self.parameters(fc)
        return Fitted(k, w, a, b).optics(fc)


def vegetation(species: str, season: str = "in leaf") -> Medium:
    """The crown of one of twelve tree species with the parameters fitted to
    measurements from 1.3 to 61.5 GHz (ITU-R P.833-10, Tables 5 to 8), linear between
    the measured frequencies and constant outside. See :func:`vegetation_species`."""
    return Medium(f"{species}, {season}", _Species(species, season), sway=7e-4)


def get_medium(m) -> Medium:
    """A :class:`Medium` from its name: ``"oak"``, ``"oak out of leaf"``, ``"conifer"``,
    a species such as ``"london plane"``, also with ``", out of leaf"``."""
    if isinstance(m, Medium):
        return m
    return copy.copy(_named(str(m).lower().strip()))                         # the copies share the optics computed so far


@functools.lru_cache(maxsize=64)
def _named(key):
    own = {"oak": oak, "oak in leaf": oak, "oak out of leaf": functools.partial(oak, False), "conifer": conifer}
    if key in own:
        return own[key]()
    species, _, season = key.partition(",")
    return vegetation(species.strip(), season.strip() or "in leaf")


def living_wood():
    """The material of a trunk: :func:`propagon.dielectrics.wood` as a table of materials."""
    from .dielectrics import wood
    from .materials import Material
    f = np.array([1.0, 2.4, 5.8, 30.0, 100.0])
    e = wood(f * 1e9)
    s = -e.imag * 2 * np.pi * f * 1e9 * 8.854187817e-12
    fits = []
    for i in range(len(f) - 1):                                              # one power law between two neighbours
        r = np.log(f[i + 1] / f[i])
        b, d = np.log(e.real[i + 1] / e.real[i]) / r, np.log(s[i + 1] / s[i]) / r
        fits.append((e.real[i] / f[i] ** b, b, s[i] / f[i] ** d, d, f[i], f[i + 1]))
    a, b, c, d, lo, hi = fits[0]
    return Material("living wood", a, b, c, d, (0.1, hi), thickness=0.3, bands=tuple(fits[1:]), source="ITU-R P.833-10, Table 10")


def snowfall(rate: float, wetness: float = 0.0, density: float = 0.1, temperature_c: float = 0.0) -> Medium:
    """Falling snow with the water equivalent ``rate`` in mm/h.

    Flakes are spheres with the dry ``density`` (g/cm3) and the share
    ``wetness`` of melted water by volume; their melted diameters follow the
    spread given by Sekhon and Srivastava (J. Atmos. Sci. 27, 1970)."""
    from .dielectrics import snow
    rho = density + wetness
    grow = rho ** (-1 / 3)                                                   # flake over melted drop
    n0, lam = 2.5e6 * max(rate, 1e-3) ** -0.94, 2.29e3 * max(rate, 1e-3) ** -0.45
    n = lambda d: n0 * np.exp(-lam * np.asarray(d) / grow) / grow     # noqa: E731
    flakes = Drops(n, functools.partial(snow, density=density, wetness=wetness, temperature_c=temperature_c), None,
                   smallest=0.2e-3 * grow, largest=8e-3 * grow)
    return Medium(f"snow {rate:g} mm/h", flakes, falling=lambda u: np.full(len(u), 1.0 + 4.0 * wetness))


def ret_loss(depth, kappa: float, albedo: float, alpha: float, beta_deg: float, beamwidth_deg: float, orders: int = 10,
             directions: int = 21) -> np.ndarray:
    """Loss (dB) after ``depth`` metres of vegetation by the radiative energy
    transfer model of ITU-R P.833-10, eq. (12)-(15).

    The received wave is the direct one plus what small-angle and wide-angle
    scattering bring into the 3 dB ``beamwidth_deg`` of the receive antenna.
    ``kappa``, ``albedo``, ``alpha``, ``beta_deg``: see :class:`Fitted`."""
    N = int(directions) | 1
    w, bs, gr = float(albedo), 0.6 * np.deg2rad(beta_deg), 0.6 * np.deg2rad(beamwidth_deg)
    tau = np.atleast_1d(np.asarray(depth, float)) * kappa
    th = (1 - alpha * w) * tau
    n = np.arange(N + 1)
    P = np.sin(np.pi / N) * np.sin(n * np.pi / N)
    P[0] = P[N] = np.sin(np.pi / (2 * N)) ** 2
    mu = -np.cos(n * np.pi / N)
    q = lambda m: 4 / (gr ** 2 + m * bs ** 2)     # noqa: E731
    ahead, term = np.zeros_like(tau), np.ones_like(tau)
    for m in range(1, orders + 1):
        term = term * alpha * w * tau / m
        ahead += term * (q(m) - q(orders))
    first = np.exp(-tau) + gr ** 2 / 4 * ((np.exp(-th) - np.exp(-tau)) * q(orders) + np.exp(-tau) * ahead)
    ww = (1 - alpha) * w / (1 - alpha * w)
    s = _ret_roots(mu, P, ww)
    k = s[s > 0]
    rows = n[(N + 1) // 2:]
    a = np.linalg.solve(1 / (1 - mu[rows][:, None] / k[None]), np.where(rows == N, 1 / P[N], 0.0))
    wide = -np.exp(-th) / P[N] + np.sum(a * np.exp(-th[:, None] / k) / (1 - mu[N] / k), 1)
    return -10 * np.log10(first + gr ** 2 / 2 * wide)


def _ret_roots(mu, P, w):
    """Attenuation lengths ``s`` of the wide-angle part, by eigenvalues: intensities
    ``mu_n dI_n/dt = -I_n + w/2 sum P_m I_m`` fall as ``exp(-t / s)``."""
    M = (np.eye(len(mu)) - 0.5 * w * P[None, :]) / mu[:, None]
    return 1 / np.sort(np.linalg.eigvals(M).real)


# --------------------------------------------------------------------------- #
# Shapes
# --------------------------------------------------------------------------- #
class Volume:
    """A part of space filled with a :class:`Medium`.

    Make one with :meth:`ellipsoid`, :meth:`cylinder`, :meth:`cone`,
    :meth:`box`, :meth:`block` or :meth:`everywhere`. ``wind`` in m/s moves the
    particles; ``velocity (3,)`` moves the whole volume; ``scatter=False`` leaves
    only the loss."""

    def __init__(self, medium: Medium, pieces, name: str = "", wind=0.0, velocity=(0.0, 0.0, 0.0), scatter: bool = True,
                 outline=None):
        self.medium, self.pieces, self.name = medium, pieces, str(name)
        self.wind = np.asarray(wind, float)
        self.velocity = np.asarray(velocity, float).reshape(3)
        self.scatter, self.outline = bool(scatter), outline
        self.time, self.shift = 0.0, np.zeros(3)

    def __repr__(self):
        return f"Volume({self.name!r}, {self.medium!r})"

    @property
    def moving(self) -> bool:
        return bool(np.any(self.velocity) or np.any(self.wind) or self.medium.falling is not None)

    def step(self, dt: float):
        self.time += float(dt)
        self.shift = self.shift + self.velocity * float(dt)

    @classmethod
    def ellipsoid(cls, medium, center, size, **kw) -> "Volume":
        """An ellipsoid with the full widths ``size (x, y, z)`` around ``center``."""
        r = np.broadcast_to(np.asarray(size, float), (3,)) / 2
        p = piece(center, 1 / r ** 2, ball=(center, float(r.max())))
        return cls(medium, [p], outline=dict(shape="ellipsoid", center=list(map(float, center)), size=list(map(float, 2 * r))), **kw)

    @classmethod
    def cylinder(cls, medium, center, width, base: float, top: float, **kw) -> "Volume":
        """An upright cylinder with the axis at ``center (x, y)`` and the ``width`` across."""
        r = float(width) / 2
        c = np.array([center[0], center[1], (base + top) / 2], float)
        p = piece(c, (1 / r ** 2, 1 / r ** 2, 0), 1.0, [(0, 0, 1, top), (0, 0, -1, -base)], (c, float(np.hypot(r, (top - base) / 2))))
        return cls(medium, [p], outline=dict(shape="cylinder", center=[float(c[0]), float(c[1])], width=2 * r, base=float(base), top=float(top)), **kw)

    @classmethod
    def cone(cls, medium, center, width, base: float, top: float, **kw) -> "Volume":
        """An upright cone, ``width`` across at the ``base`` and its tip at ``top``."""
        r, h = float(width) / 2, float(top) - float(base)
        p = piece((center[0], center[1], top), (1 / r ** 2, 1 / r ** 2, -1 / h ** 2), 0.0, [(0, 0, 1, top), (0, 0, -1, -base)],
                  ((center[0], center[1], (base + top) / 2), float(np.hypot(r, h / 2))))
        return cls(medium, [p], outline=dict(shape="cone", center=[float(center[0]), float(center[1])], width=2 * r, base=float(base), top=float(top)), **kw)

    @classmethod
    def box(cls, medium, low, high, **kw) -> "Volume":
        """The box between the corners ``low`` and ``high``."""
        (x0, y0, z0), (x1, y1, z1) = map(lambda v: tuple(map(float, v)), (low, high))
        return cls.block(medium, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0, z1, **kw)

    @classmethod
    def block(cls, medium, footprint, base: float, top: float, **kw) -> "Volume":
        """Everything above the polygon ``footprint`` between two heights: a forest, a hedge, a rain cell."""
        P = np.asarray(footprint, float).reshape(-1, 2)
        if np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) < 0:
            P = P[::-1]
        d = np.roll(P, -1, 0) - P
        e = np.roll(d, -1, 0)
        convex = np.all(d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0] >= -1e-9)
        parts = [P]
        if not convex:
            from .scene import triangulate
            parts = [P[np.asarray(t)] for t in triangulate(P)]
        pieces = []
        for Q in parts:
            if np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]) < 0:
                Q = Q[::-1]
            d = np.roll(Q, -1, 0) - Q
            n = np.stack([d[:, 1], -d[:, 0]], 1) / np.linalg.norm(d, axis=1)[:, None]
            planes = [(a, b, 0, a * x + b * y) for (a, b), (x, y) in zip(n, Q)] + [(0, 0, 1, top), (0, 0, -1, -base)]
            c = np.r_[(Q.min(0) + Q.max(0)) / 2, (base + top) / 2]
            pieces.append(piece(planes=planes, ball=(c, float(np.sqrt(np.max(np.sum((Q - c[:2]) ** 2, 1)) + ((top - base) / 2) ** 2)))))
        return cls(medium, pieces, outline=dict(shape="block", footprint=P.tolist(), base=float(base), top=float(top)), **kw)

    @classmethod
    def everywhere(cls, medium, base: float = -np.inf, top: float = np.inf, **kw) -> "Volume":
        """All space between two heights: weather."""
        planes = [p for p in ((0, 0, 1, top), (0, 0, -1, -base)) if np.isfinite(p[3])]
        return cls(medium, [piece(planes=planes)], outline=dict(shape="everywhere"), **kw)

    def mesh(self, n: int = 24):
        """The outline as triangles, to draw it: vertices ``(V, 3)`` and faces ``(F, 3)``, ``None``
        for weather that is everywhere."""
        o = self.outline or {}
        kind, t = o.get("shape"), np.arange(n) * 2 * np.pi / n
        circle = np.stack([np.cos(t), np.sin(t)], 1)
        if kind == "ellipsoid":
            z = np.cos(np.linspace(0, np.pi, n // 2 + 1))
            rings = [np.c_[np.sqrt(max(1 - c * c, 0)) * circle, np.full(n, c)] for c in z]
            V = np.concatenate(rings) * np.array(o["size"]) / 2 + o["center"]
        elif kind in ("cylinder", "cone"):
            r = o["width"] / 2 * np.array([0, 1, 1, 0] if kind == "cylinder" else [0, 1, 0])
            z = [o["base"], o["base"], o["top"], o["top"]][:len(r)]
            V = np.concatenate([np.c_[q * circle + o["center"], np.full(n, h)] for q, h in zip(r, z)])
        elif kind == "block":
            from .scene import triangulate
            P = np.asarray(o["footprint"], float)
            m = len(P)
            V = np.concatenate([np.c_[P, np.full(m, o["base"])], np.c_[P, np.full(m, o["top"])]])
            flat = np.asarray(triangulate(P), int).reshape(-1, 3)
            i, j = np.arange(m), np.roll(np.arange(m), -1)
            return V + self.shift, np.concatenate([flat[:, ::-1], flat + m, np.c_[i, j, j + m], np.c_[i, j + m, i + m]])
        else:
            return None
        i = np.arange(len(V) - n).reshape(-1, n)
        j = np.roll(i, -1, 1)
        F = np.concatenate([np.stack([i, i + n, j + n], -1), np.stack([i, j + n, j], -1)]).reshape(-1, 3)
        F = F if kind == "ellipsoid" else F[:, ::-1]                         # its rings go down, those of the others up
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        return V + self.shift, F[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12]

    def depth(self, a, b) -> np.ndarray:
        """Metres of the straight way from ``a`` to ``b`` ``(.., 3)`` inside the volume."""
        a, b = np.broadcast_arrays(np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float)))
        return Pieces(self.pieces, [self.shift] * len(self.pieces)).depth(a, b)


class _Pack(Pieces):
    """All pieces of several volumes with their media at one frequency. ``pillars`` stop every wave."""

    def __init__(self, volumes, fc, pillars=(), band=None):
        P = [(i, p, v.shift) for i, v in enumerate(volumes) for p in v.pieces] + [(-1, p.piece(), np.zeros(3)) for p in pillars]
        super().__init__([p for _, p, _ in P], [x for _, _, x in P])
        self.volumes = list(volumes)
        self.owner = np.array([i for i, _, _ in P], int)
        self.optics = [v.medium.optics(fc, band) for v in volumes]
        L, F = np.array([o.loss for o in self.optics]), np.array([o.phase for o in self.optics])       # (V, E, 2)
        self.even = bool(np.allclose(L[..., 0], L[..., 1]) and np.allclose(F[..., 0], F[..., 1]))
        self.level = bool(np.allclose(L, L[:, :1]) and np.allclose(F, F[:, :1]))
        self.loss = np.concatenate([L, np.full((1,) + L.shape[1:], 1e9)])[self.owner]
        self.phase = np.concatenate([F, np.zeros((1,) + F.shape[1:])])[self.owner]
        self.active = np.array([v.scatter and o.scatter > 0 for v, o in zip(volumes, self.optics)] + [False])[self.owner]
        self.source = np.nonzero(self.active)[0]                             # the pieces that scatter
        self.albedo = np.array([o.albedo for o in self.optics])
        self.scattering = _Scatter(self.optics)

    def rates(self, d, col, table):
        """Loss or phase per metre ``(R, K, 2)`` in the pieces ``col`` along the directions ``d``."""
        if self.level:
            return table[col, 0]
        c = np.cos(np.deg2rad(_ELEVATIONS)) ** 2                              # falls from 1 to 0
        x = 1 - d[:, 2] ** 2
        i = np.clip(np.searchsorted(-c, -x) - 1, 0, len(c) - 2)
        a = ((c[i] - x) / (c[i] - c[i + 1]))[:, None, None]
        return (1 - a) * table[col, i[:, None]] + a * table[col, i[:, None] + 1]

    def scatter_rate(self, d, medium):
        """Scattered power per metre in the volumes ``medium (R,)`` for waves along ``d``."""
        loss = np.array([o.loss for o in self.optics])
        return self.rates(d, medium[:, None], loss)[:, 0].mean(1) * self.albedo[medium]

    def along(self, a, b, phase: bool = True):
        """Loss exponent and phase ``(R, 2)`` of both polarizations on the ways from ``a`` to ``b``."""
        L = np.linalg.norm(b - a, axis=1)
        d = (b - a) / np.maximum(L, 1e-12)[:, None]
        col, t0, t1 = self.hits(a, d, L)
        w = t1 - t0
        return (np.einsum("rk,rkp->rp", w, self.rates(d, col, self.loss)),
                np.einsum("rk,rkp->rp", w, self.rates(d, col, self.phase)) if phase else None)


# --------------------------------------------------------------------------- #
# Joining to the ray tracer
# --------------------------------------------------------------------------- #
def _bases(d):
    """Theta and phi unit vectors ``(.., 2, 3)`` of the directions ``d``."""
    th, ph = np.arccos(np.clip(d[..., 2], -1, 1)), np.arctan2(d[..., 1], d[..., 0])
    return np.stack([theta_hat(th, ph), phi_hat(ph)], -2)


def weaken(pack, tx, rx, r):
    """The traced paths of one record behind and inside the volumes. The way before the
    first bounce acts on the polarizations at the transmitter, the way after the last one on those at the
    receiver; in between both polarizations lose the same."""
    n = len(r["rx"])
    if not n:
        return r
    order = np.asarray(r["order"], int)
    V = np.concatenate([np.repeat(np.asarray(tx, float)[None, None], n, 0), r["points"], np.full((n, 1, 3), np.nan)], 1)
    V[np.arange(n), order + 1] = rx[r["rx"]]
    a = np.array(r["a"], complex)
    for i in range(int(order.max()) + 1):
        on = np.nonzero(i <= order)[0]
        loss, phase = pack.along(V[on, i], V[on, i + 1])
        t = np.exp(-0.5 * loss - 1j * phase)
        if i == 0:
            a[on] *= t[:, None, :]
            continue
        both = np.exp(-0.25 * loss.sum(1) - 0.5j * phase.sum(1))
        a[on] *= np.where((order[on] == i)[:, None, None], t[:, :, None], both[:, None, None])
    return {**r, "a": a}


def _cones(origin, pack):
    """Axes, cosines of the half angle and shares of the cones around all scattering volumes, seen from ``origin``."""
    r = pack.radius[pack.source]
    v = pack.center[pack.source] - origin
    L = np.linalg.norm(v, axis=1)
    far = L > 1.001 * r
    axis = np.where(far[:, None], v / np.maximum(L, 1e-9)[:, None], [0.0, 0.0, 1.0])
    cosine = np.where(far, np.sqrt(np.maximum(1 - np.where(far, r, 0) ** 2 / np.maximum(L, 1e-9) ** 2, 0)), -1.0)
    omega = 2 * np.pi * (1 - cosine)
    return axis, cosine, 0.5 * omega / omega.sum() + 0.5 / len(r)


def _in_cones(cones, n, rng):
    """``n`` directions drawn from the cones."""
    axis, cosine, w = cones
    pick = np.searchsorted(np.cumsum(w), (np.arange(n) + rng.random(n)) / n).clip(0, len(w) - 1)
    u = (np.stack([rng.permutation(n), np.arange(n)], 1) + rng.random((n, 2))) / n
    c = 1 - u[:, 0] * (1 - cosine[pick])
    return _around(axis[pick], c, 2 * np.pi * u[:, 1])


def _around(axis, c, ph):
    """Directions at the angle ``arccos c`` from ``axis (R, 3)``, turned by ``ph`` around it."""
    s = np.sqrt(np.maximum(1 - c ** 2, 0))
    b = _bases(axis)
    d = c[:, None] * axis + s[:, None] * (np.cos(ph)[:, None] * b[:, 0] + np.sin(ph)[:, None] * b[:, 1])
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _density(cones, d):
    """Density per solid angle of the directions ``d`` of :func:`_in_cones`."""
    axis, cosine, w = cones
    return ((d @ axis.T >= cosine - 1e-12) * (w / (2 * np.pi * (1 - cosine)))).sum(1)


def _aim(tx, rx, pack, n, rng):
    """Directions ``(n, 3)`` from ``tx``: one half towards all of the volumes, the other half
    close to the straight ways to the receivers ``rx``. Also returns the cones they come from."""
    axis, cosine, w = _cones(tx, pack)
    if len(rx) > 64:
        rx = rx[np.linspace(0, len(rx) - 1, 64).astype(int)]
    L = np.linalg.norm(rx - tx, axis=1)
    d = (rx - tx) / np.maximum(L, 1e-9)[:, None]
    col, t0, t1 = pack.hits(np.repeat(tx[None], len(d), 0), d, L)
    on = (t1 > t0) & pack.active[col]
    hit = on.any(1) & (L > 1e-6)
    if hit.any():
        end = np.where(on, t1, 0).max(1)[hit]                                # where the way leaves the last volume
        free = 1 / np.maximum(np.where(on, pack.loss.mean((1, 2))[col], 0).max(1)[hit], 1e-6)       # mean way between two particles
        near = [np.cos(np.minimum(np.arctan2(q * free, end), np.pi / 2)) for q in (0.3, 1.0, 4.0)]
        axis, cosine = np.concatenate([axis] + 3 * [d[hit]]), np.concatenate([cosine] + near)
        w = np.r_[0.4 * w, np.full(3 * hit.sum(), 0.6 / (3 * hit.sum()))]
    return _in_cones((axis, cosine, w), n, rng), (axis, cosine, w)


class _Scatter:
    """The scattering of the media, ready to draw from. Media with the same optics count once."""

    def __init__(self, optics):
        first = {}
        self.same = np.array([first.setdefault(id(o), len(first)) for o in optics], int)
        self.o = [optics[int(np.argmax(self.same == i))] for i in range(len(first))]
        self.phase = [o.phase_function for o in self.o]
        c = np.cos(SCATTER_ANGLES)
        self.cdf = []
        for p in self.phase:
            q = np.r_[0, np.cumsum(0.25 * (p[1:] + p[:-1]) * (c[:-1] - c[1:]))]
            self.cdf.append(q / q[-1] if q[-1] > 0 else np.linspace(0, 1, len(q)))

    def _each(self, which):
        """Every kind of optics with the rows of ``which`` that have it."""
        if len(self.o) == 1:
            return [(0, slice(None))] if len(which) else []
        kind = self.same[which]
        return [(i, np.nonzero(kind == i)[0]) for i in np.unique(kind)]

    def draw(self, which, u):
        """Scattering angles for the random numbers ``u`` and ``p / q``: the
        phase function over the density of the draw (both per solid angle)."""
        th, ratio = np.empty(len(u)), np.empty(len(u))
        for i, on in self._each(which):
            F = self.cdf[i]
            j = np.clip(np.searchsorted(F, u[on], side="right") - 1, 0, len(F) - 2)
            step = F[j + 1] - F[j]
            t = SCATTER_ANGLES[j] + (u[on] - F[j]) / np.maximum(step, 1e-300) * (SCATTER_ANGLES[j + 1] - SCATTER_ANGLES[j])
            q = step / (SCATTER_ANGLES[j + 1] - SCATTER_ANGLES[j]) / (2 * np.pi * np.maximum(np.sin(t), 1e-9))
            th[on] = t
            ratio[on] = np.interp(t, SCATTER_ANGLES, self.phase[i]) / (4 * np.pi) / np.maximum(q, 1e-300)
        return th, ratio

    def density(self, medium, th):
        """Density per solid angle of the angles that :meth:`draw` gives for one ``medium``."""
        F = self.cdf[self.same[medium]]
        j = np.clip(np.searchsorted(SCATTER_ANGLES, th, side="right") - 1, 0, len(F) - 2)
        return (F[j + 1] - F[j]) / (SCATTER_ANGLES[j + 1] - SCATTER_ANGLES[j]) / (2 * np.pi * np.maximum(np.sin(th), 1e-9))

    def at(self, which, th):
        """The phase function at the angles ``th``."""
        out = np.empty(len(th))
        for i, on in self._each(which):
            out[on] = np.interp(th[on], SCATTER_ANGLES, self.phase[i])
        return out

    def matrices(self, which, th, turn):
        """The phase function ``(R,)`` at the angles ``th`` and amplitude matrices ``(R, 2, 2)``
        in and across the scattering plane, of mean power 1, with the four random phases ``turn (R, 4)``."""
        p, M = np.empty(len(th)), np.empty((len(th), 2, 2), complex)
        g = np.exp(2j * np.pi * turn)
        for i, on in self._each(which):
            at = lambda y: np.interp(th[on], SCATTER_ANGLES, y)     # noqa: B023, E731
            o = self.o[i]
            p2, p1, px = at(o.p2), at(o.p1), at(o.px)
            mean = np.maximum(0.5 * (p1 + p2) + px, 1e-300)
            a, b = np.sqrt(p2 / mean), np.sqrt(p1 / mean)
            rho = (at(o.p12.real) - 1j * at(o.p12.imag)) / np.maximum(np.sqrt(p1 * p2), 1e-300)
            rho = rho / np.maximum(np.abs(rho), 1.0)
            G = g[on]
            M[on, 0, 0] = a * G[:, 0]
            M[on, 1, 1] = b * (rho * G[:, 0] + np.sqrt(np.maximum(1 - np.abs(rho) ** 2, 0)) * G[:, 1])
            x = np.sqrt(px / mean)
            M[on, 0, 1], M[on, 1, 0] = x * G[:, 2], x * G[:, 3]
            p[on] = mean
        return p, M


def _turn(E, M, d, u):
    """The fields ``E (R, 3, 2)`` of waves along ``d`` scattered towards ``u`` by the matrices ``M``."""
    y = np.cross(d, u)
    h = np.linalg.norm(y, axis=1, keepdims=True)
    y = np.where(h > 1e-7, y / np.maximum(h, 1e-300), _bases(d)[:, 1])
    x0, x1 = np.cross(y, d), np.cross(y, u)
    e = np.stack([np.einsum("ri,rij->rj", x0, E), np.einsum("ri,rij->rj", y, E)], 1)
    f = np.einsum("rij,rjk->rik", M, e)
    return x1[:, :, None] * f[:, None, 0] + y[:, :, None] * f[:, None, 1]


def _dim(E, d, uneven):
    """Fields along ``d`` after the uneven loss ``(R, 2)`` (exponents) of the two polarizations."""
    B = _bases(d)
    e = np.einsum("rpi,rij->rpj", B, E) * uneven[:, :, None]
    return np.einsum("rpi,rpj->rij", B, e)


def _open_way(rt, o, d, reach):
    """Metres from ``o`` along ``d`` to the first wall or the ground, at most ``reach``."""
    far = np.full(len(o), float(reach))
    t, _ = rt._cast(o, d, t_max=far)
    far = np.where(np.isfinite(t), np.minimum(t, far), far)
    if getattr(rt.scene, "ground_plane", True):
        with np.errstate(divide="ignore", invalid="ignore"):
            tz = (rt.scene.ground_z - o[:, 2]) / d[:, 2]
        far = np.where((d[:, 2] < 0) & np.isfinite(tz), np.minimum(far, np.maximum(tz, 0)), far)
    return far


def _meet(rt, pack, o, d, reach, u):
    """Where waves from ``o`` along ``d`` meet a particle, each of them within the volumes.

    ``u (R, 2)``: random numbers. Returns the distance, the piece, the share of the power that
    meets a particle times the loss in volumes without scattering, and the uneven
    loss of the two polarizations on the way (amplitude, ``(R, 2)``)."""
    col, t0, t1 = pack.hits(o, d, _open_way(rt, o, d, reach))
    both = pack.rates(d, col, pack.loss)
    k, on = both.mean(2), pack.active[col]
    ks = np.where(on & (t1 > t0), k, 0)
    tau = np.sum((t1 - t0) * ks, 1)
    share = -np.expm1(-tau)
    goal = -np.log1p(-u[:, 0] * share)
    # the loss grows in steps of constant slope: from one entry or exit to the next
    cut, slope = np.concatenate([t0, t1], 1), np.concatenate([ks, -ks], 1)
    s = np.argsort(cut, 1, kind="stable")
    cut, slope = np.take_along_axis(cut, s, 1), np.cumsum(np.take_along_axis(slope, s, 1), 1)
    filled = np.c_[np.zeros(len(o)), np.cumsum(slope[:, :-1] * np.diff(cut, axis=1), 1)]
    j = np.clip((filled <= goal[:, None]).sum(1) - 1, 0, cut.shape[1] - 1)
    r = np.arange(len(o))
    t = cut[r, j] + np.where(slope[r, j] > 1e-12, (goal - filled[r, j]) / np.maximum(slope[r, j], 1e-12), 0)
    inside = ks * ((t0 <= t[:, None]) & (t[:, None] <= t1))
    total = inside.sum(1)
    pick = (np.cumsum(inside, 1) < (u[:, 1] * total)[:, None]).sum(1).clip(0, col.shape[1] - 1)
    run = np.clip(t[:, None] - t0, 0, t1 - t0)
    share = np.where((tau > 1e-12) & (total > 0), share, 0) * np.exp(-np.sum(run * k * ~on, 1))
    uneven = None
    if not pack.even:
        uneven = np.exp(-0.5 * np.einsum("rm,rmp->rp", run, both - k[..., None])
                        - 1j * np.einsum("rm,rmp->rp", run, pack.rates(d, col, pack.phase)))
    return t, col[r, pick], share, uneven


def _walk(rt, pack, tx, rx, n, reach, max_order=200):
    """Random walks from ``tx`` through the volumes: every place where one scatters,
    the field that arrives there and what it stands for."""
    rng = np.random.default_rng([int(rt.seed or 0), 751])
    d, cones = _aim(tx, rx, pack, n, rng)
    w = 1 / _density(cones, d)
    x, E, L = np.repeat(tx[None], n, 0), np.swapaxes(_bases(d), 1, 2).astype(complex), np.zeros(n)
    start, alive = w.copy(), np.arange(n)
    chain, out = dict(x=[], turn=[], medium=[], noise=[]), []
    for order in range(1, max_order + 1):
        u = rng.random((len(alive), 9))
        t, piece, share, uneven = _meet(rt, pack, x[alive], d[alive], reach, u)
        new = x[alive] + t[:, None] * d[alive]
        if uneven is not None:
            E[alive] = _dim(E[alive], d[alive], uneven)
        medium = pack.owner[piece]
        w[alive] *= share * pack.albedo[medium]
        x[alive] = new
        L[alive] += t if order > 1 else 0                                    # the way between the first and the last particle
        # weak walks end here, some go on with more weight
        weak = w[alive] < 0.05 * start[alive]
        w[alive] = np.where(weak, 4 * w[alive], w[alive])
        ok = (~weak | (u[:, 2] < 0.25)) & (w[alive] > 0)
        keep, medium, u = alive[ok], medium[ok], u[ok]
        if not len(keep):
            break
        blank = lambda shape, fill: np.full((n,) + shape, fill)     # noqa: E731
        for key, shape, fill in (("x", (3,), np.nan), ("turn", (3,), 0.0), ("medium", (), 0), ("noise", (7,), 0.0)):
            chain[key].append(blank(shape, fill))
        chain["x"][-1][keep], chain["medium"][-1][keep] = x[keep], medium
        chain["noise"][-1][:] = np.random.default_rng([int(rt.seed or 0), 752, order]).random((n, 7))
        out.append(dict(walk=keep, x=x[keep], d=d[keep], E=E[keep], w=w[keep] / n, L=L[keep], medium=medium, order=np.full(len(keep), order)))
        th, ratio = pack.scattering.draw(medium, u[:, 3])
        _, M = pack.scattering.matrices(medium, th, u[:, 5:9])
        new_d = _around(d[keep], np.cos(th), 2 * np.pi * u[:, 4])
        E[keep] = _turn(E[keep], M, d[keep], new_d)
        w[keep] *= ratio
        chain["turn"][-1][keep] = d[keep] - new_d
        d[keep] = new_d
        alive = keep
    if not out:
        return None
    return dict({k: np.concatenate([o[k] for o in out]) for k in out[0]}, chain={k: np.stack(v, 1) for k, v in chain.items()}, cones=cones,
                once=len(out[0]["w"]))


class _FromReceiver:
    """Directions from the receiver ``r`` to the particles that scatter a wave once on its way:
    towards the volumes, and around the straight way as the phase function of the medium there."""

    def __init__(self, pack, tx, r):
        self.pack, self.cones = pack, _cones(r, pack)
        L = np.linalg.norm(tx - r)
        self.back = (tx - r) / max(L, 1e-9)
        col, t0, t1 = pack.hits(r[None], self.back[None], np.array([L]))
        way = ((t1 - t0) * pack.active[col] * pack.loss.mean((1, 2))[col])[0]
        self.medium = pack.owner[col[0, int(np.argmax(way))]] if way.max() > 0 else None

    def draw(self, n, rng):
        m = 0 if self.medium is None else n // 2
        d = _in_cones(self.cones, n - m, rng)
        if m:
            th, _ = self.pack.scattering.draw(np.full(m, self.medium), (np.arange(m) + rng.random(m)) / m)
            d = np.r_[_around(np.repeat(self.back[None], m, 0), np.cos(th), 2 * np.pi * rng.random(m)), d]
        return d

    def density(self, d):
        q = _density(self.cones, d)
        if self.medium is None:
            return q
        return 0.5 * q + 0.5 * self.pack.scattering.density(self.medium, np.arccos(np.clip(d @ self.back, -1, 1)))


def _single(rt, pack, tx, r, way, n, reach):
    """Waves scattered once on their way to the receiver ``r``, drawn from its side."""
    rng = np.random.default_rng([int(rt.seed or 0), 755])
    d = way.draw(n, rng)
    pdf = way.density(d)
    o = np.repeat(r[None], n, 0)
    t, piece, share, _ = _meet(rt, pack, o, d, reach, rng.random((n, 2)))
    x = o + t[:, None] * d
    medium = pack.owner[piece]
    v = x - tx
    s = np.maximum(np.linalg.norm(v, axis=1), 1e-9)
    v = v / s[:, None]
    loss, phase = pack.along(np.repeat(tx[None], n, 0), x)
    th = np.arccos(np.clip(-np.sum(v * d, 1), -1, 1))
    g = share * pack.albedo[medium] * pack.scattering.at(medium, th) / pdf / n * np.exp(-loss.mean(1)) * _spread(s)
    ok = g > 0
    ok[ok] = ~rt._blocked(x[ok], np.repeat(tx[None], ok.sum(), 0))
    E = np.swapaxes(_bases(v), 1, 2).astype(complex)
    if not pack.even:                                                        # what differs between the polarizations before the particle
        E = _dim(E, v, np.exp(-0.5 * (loss - loss.mean(1, keepdims=True)) - 1j * phase))
    return dict(g=np.where(ok, g, 0), x=x, d=v, E=E, medium=medium, s=t, loss=loss.mean(1),
                noise=np.random.default_rng([int(rt.seed or 0), 756]).random((n, 7)))


def _spread(s):
    """``1 / s^2``; particles nearer than 0.3 m count as an even cloud of this size."""
    return np.where(s > 0.3, 1 / np.maximum(s, 1e-9) ** 2, 3 / 0.3 ** 2)


def _motion(pack, medium, noise, fc):
    """Displacement (m) and speed (m/s) ``(R, 3)`` of the particles at the time of their volumes."""
    move, speed = np.zeros((len(medium), 3)), np.zeros((len(medium), 3))
    for i in np.unique(medium):
        v = pack.volumes[i]
        every = np.nonzero(medium == i)[0]
        kinds = v.medium._mixed
        u = noise[every, 0]
        share = np.cumsum([m.optics(fc).scatter for m in kinds]) if len(kinds) > 1 else np.ones(1)
        share = np.r_[0.0, share / share[-1]] if share[-1] > 0 else np.linspace(0, 1, len(kinds) + 1)
        which = np.minimum(np.searchsorted(share, u, side="right") - 1, len(kinds) - 1)
        wind = v.wind if v.wind.ndim else np.array([float(v.wind), 0.0, 0.0])
        for j, m in enumerate(kinds):                                       # rain between leaves falls, the leaves do not
            of = which == j
            on = every[of]
            if not len(on):
                continue
            z = noise[on].copy()
            z[:, 0] = (u[of] - share[j]) / max(share[j + 1] - share[j], 1e-300)
            if m.falling is not None:
                s = np.repeat(np.asarray(wind, float)[None], len(on), 0)
                s[:, 2] -= m.falling(z[:, 0])
                move[on], speed[on] = s * v.time + v.shift, s + v.velocity
                continue
            size = m.sway * float(np.linalg.norm(wind))
            move[on], speed[on] = v.shift, v.velocity
            if size > 0:
                f = 2 * np.pi * 0.5 * 10 ** z[:, 0]                              # 0.5 to 5 Hz
                way = size * np.sqrt(2) * np.sqrt(-2 * np.log(1 - z[:, 1:4])) * np.cos(2 * np.pi * z[:, 4:7])
                turn = f * v.time + 2 * np.pi * z[:, 1]
                move[on] += way * np.sin(turn)[:, None]
                speed[on] += way * (f * np.cos(turn))[:, None]
    return move, speed


def _choose(rt, pack, tx, rx, reach):
    """The scattered paths of every receiver: a fixed number of equal power, drawn from
    all places where the random walks scatter and from single scattering."""
    W = _walk(rt, pack, tx, rx, rt.volume_walks, reach)
    m, out = int(rt.volume_rays), []
    offset = np.random.default_rng([int(rt.seed or 0), 754]).random()
    n1 = max(rt.volume_walks // 8, 64)
    nw = 0 if W is None else len(W["w"])
    turn = np.random.default_rng([int(rt.seed or 0), 753]).random((n1 + nw, 4))
    if nw:
        c = slice(0, W["once"])                                              # single scattering: also drawn from the receivers
        v = W["x"][c] - tx
        sent = rt.volume_walks * _density(W["cones"], W["d"][c]) * _spread(np.linalg.norm(v, axis=1)) * np.exp(
            -pack.along(np.repeat(tx[None], W["once"], 0), W["x"][c], phase=False)[0].mean(1))
    for i, r in enumerate(rx):
        way = _FromReceiver(pack, tx, r)
        one = _single(rt, pack, tx, r, way, n1, reach)
        g = one["g"]
        if nw:
            v = r - W["x"]
            s = np.maximum(np.sqrt(np.einsum("ij,ij->i", v, v)), 1e-9)
            v /= s[:, None]
            th = np.arccos(np.clip(np.einsum("ij,ij->i", v, W["d"]), -1, 1))
            loss = pack.along(W["x"], np.repeat(r[None], nw, 0), phase=False)[0].mean(1)
            h = W["w"] * pack.scattering.at(W["medium"], th) * np.exp(-loss) * _spread(s)
            # both ways to draw single scattering share it by their densities (balance heuristic)
            got = n1 * way.density(-v[c]) * _spread(s[c]) * np.exp(-loss[c])
            h[c] *= sent / (sent + got)
            a = rt.volume_walks * _density(W["cones"], one["d"]) * _spread(np.linalg.norm(one["x"] - tx, axis=1)) * np.exp(-one["loss"])
            b = n1 * way.density((one["x"] - r) / np.maximum(one["s"], 1e-9)[:, None]) * _spread(one["s"]) * np.exp(
                -pack.along(np.repeat(r[None], n1, 0), one["x"], phase=False)[0].mean(1))
            g = g * b / np.maximum(a + b, 1e-300)
            strong = np.nonzero(h > 1e-6 * h.max(initial=0))[0]
            clear = np.zeros(nw, bool)
            clear[strong] = ~rt._blocked(W["x"][strong], np.repeat(r[None], len(strong), 0))
            g = np.r_[g, np.where(clear, h, 0)]
        total = g.sum()
        if not total > 0:
            continue
        got, times = np.unique(np.searchsorted(np.cumsum(g) / total, (np.arange(m) + offset) / m).clip(0, len(g) - 1), return_counts=True)
        first = got < n1
        a, b = got[first], got[~first] - n1
        q = {k: (np.concatenate([one[k][a], W[k][b]]) if nw else one[k][a]) for k in ("x", "d", "E", "medium")}
        out.append(dict(q, rx=np.full(len(got), i), size=np.sqrt(times * total / (4 * np.pi * m)), rand=turn[got],
                        order=np.r_[np.ones(len(a), int), W["order"][b]] if nw else np.ones(len(a), int),
                        L=np.r_[np.zeros(len(a)), W["L"][b]] if nw else np.zeros(len(a)),
                        walk=np.r_[np.full(len(a), -1), W["walk"][b]] if nw else np.full(len(a), -1),
                        noise=np.r_[one["noise"][a], np.zeros((len(b), 7))]))
    if not out:
        return None
    R = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    n = len(R["rx"])
    top = int(R["order"].max())
    # every particle on the way, in order
    P, T = np.full((n, top, 3), np.nan), np.zeros((n, top, 3))
    K, Z = np.zeros((n, top), int), np.zeros((n, top, 7))
    many = R["walk"] >= 0
    if many.any():
        c, w = W["chain"], R["walk"][many]
        here = np.arange(top)[None] < R["order"][many][:, None]
        for full, key in ((P, "x"), (T, "turn"), (K, "medium"), (Z, "noise")):
            part = c[key][w, :top].copy()
            part[~here[:, :part.shape[1]]] = np.nan if key == "x" else 0
            full[many, :part.shape[1]] = part
    P[~many, 0], K[~many, 0], Z[~many, 0] = R["x"][~many], R["medium"][~many], R["noise"][~many]
    T[np.arange(n), R["order"] - 1] = 0                                      # the last turn depends on the receiver
    _, M = pack.scattering.matrices(R["medium"], _angle(rx[R["rx"]] - R["x"], R["d"]), R["rand"])
    R.update(P=P, T=T, K=K, Z=Z, M=M)
    R["first"] = P[:, 0]
    r = rx[R["rx"]]
    R["way"] = np.linalg.norm(R["first"] - tx, axis=1), np.linalg.norm(r - R["x"], axis=1)
    R["loss"] = pack.along(np.repeat(tx[None], n, 0), R["first"], phase=False)[0].mean(1), pack.along(R["x"], r, phase=False)[0].mean(1)
    return R


def _other_frequency(pack, drawn, R):
    """Power of the paths ``R``, drawn with the media ``drawn``, in the same media at another frequency (``pack``),
    without the ways to the first and from the last particle and without the last turn: ``(n,)``."""
    n, top = R["P"].shape[:2]
    change = np.zeros(n)
    here = np.arange(top)[None] < R["order"][:, None]
    for q in range(top):
        on = np.nonzero(here[:, q])[0]
        kind = R["K"][on, q]
        if q:                                                                # the way from one particle to the next
            a, b = R["P"][on, q - 1], R["P"][on, q]
            change[on] -= (pack.along(a, b, phase=False)[0] - drawn.along(a, b, phase=False)[0]).mean(1)
            d = b - a
        else:
            d = R["on"][on]
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        both = [p.scatter_rate(d, kind) for p in (pack, drawn)]              # share of the power scattered per metre
        turned = np.nonzero(q + 1 < R["order"][on])[0]
        if len(turned):
            th = 2 * np.arcsin(np.clip(0.5 * np.linalg.norm(R["T"][on[turned], q], axis=1), 0, 1))
            for x, p in zip(both, (pack, drawn)):
                x[turned] *= p.scattering.at(kind[turned], th)
        with np.errstate(divide="ignore", invalid="ignore"):
            change[on] += np.log(np.maximum(both[0], 1e-300) / np.maximum(both[1], 1e-300))
    return np.exp(np.clip(change, -700, 700))


def _angle(a, b):
    return np.arccos(np.clip(np.sum(a * b, 1) / np.maximum(np.linalg.norm(a, axis=1), 1e-9), -1, 1))


def scattered_paths(rt, pack, tx, rx, fc):
    """The record of paths scattered inside the volumes.

    In a series the particles stay where they were at its start: only the ways to the
    first and from the last particle and the movement in the wind change."""
    if not len(pack.source) or not np.any(pack.albedo[pack.owner[pack.source]] > 0):
        return None
    lam = SPEED_OF_LIGHT / fc
    tx0, rx0 = (tx, rx) if getattr(rt, "_walk_from", None) is None else rt._walk_from
    reach = 2.0 * float(np.max(np.linalg.norm(rx0 - tx0, axis=1), initial=0)) + 200.0
    # over a band the walks of its middle serve all frequencies
    band = getattr(rt, "_band", None)
    fw = float(fc if band is None else 0.5 * (band[0] + band[1]))
    drawn = pack if fw == fc else _Pack(pack.volumes, fw, rt.scene.pillars.values(), band)
    if not np.any(drawn.albedo[drawn.owner[drawn.source]] > 0):
        return None
    key = (tx0.tobytes(), rx0.tobytes(), fw, rt.scene.version, rt.volume_walks, rt.volume_rays, rt.seed, tuple(map(id, pack.volumes)))
    if getattr(rt, "_volume_paths", (None,))[0] != key:
        rt._volume_paths = (key, _choose(rt, drawn, tx0, rx0, reach))
    R = rt._volume_paths[1]
    if R is None:
        return None
    i, n = R["rx"], len(R["rx"])
    r = rx[i]
    out, on = r - R["x"], R["first"] - tx
    s0, s1 = np.linalg.norm(on, axis=1), np.linalg.norm(out, axis=1)
    on, u = on / np.maximum(s0, 1e-9)[:, None], out / np.maximum(s1, 1e-9)[:, None]
    size = R["size"] * (np.maximum(R["way"][0], 0.3) / np.maximum(s0, 0.3)) * (np.maximum(R["way"][1], 0.3) / np.maximum(s1, 0.3))
    k0 = pack.along(np.repeat(tx[None], n, 0), R["first"], phase=False)[0].mean(1)
    k1, ph1 = pack.along(R["x"], r)
    size = size * np.exp(-0.5 * (k0 - R["loss"][0] + k1.mean(1) - R["loss"][1]))
    M = R["M"]
    if fw != fc:
        p1, M = pack.scattering.matrices(R["medium"], _angle(out, R["d"]), R["rand"])
        size = size * np.sqrt(_other_frequency(pack, drawn, dict(R, on=on)) * p1 / drawn.scattering.at(R["medium"], _angle(out, R["d"])))
    F = _turn(R["E"], M, R["d"], u)
    if not pack.even:
        F = _dim(F, u, np.exp(-0.5 * (k1 - k1.mean(1, keepdims=True)) - 1j * ph1))
    a = np.einsum("rpi,rij->rpj", _bases(-u), F) * (size * lam / (4 * np.pi))[:, None, None]
    # movement of the particles: longer or shorter ways and Doppler shifts
    T = R["T"].copy()
    T[np.arange(n), R["order"] - 1] = R["d"] - u
    longer, faster = np.zeros(n), np.zeros(n)
    if any(v.moving for v in pack.volumes):
        used = np.nonzero(np.arange(T.shape[1])[None] < R["order"][:, None])
        move, speed = _motion(pack, R["K"][used], R["Z"][used], fc)
        np.add.at(longer, used[0], np.sum(T[used] * move, 1))
        np.add.at(faster, used[0], np.sum(T[used] * speed, 1))
    length = s0 + R["L"] + s1 + longer
    # points of the path: all, or the first and the last few
    kept = np.minimum(R["order"], _KEEP)
    P = np.full((n, int(kept.max()), 3), np.nan)
    for q in range(P.shape[1]):
        here = np.nonzero(q < kept)[0]
        skip = (R["order"][here] > _KEEP) & (q >= _KEEP // 2)
        P[here, q] = R["P"][here, np.where(skip, R["order"][here] - _KEEP + q, q)]
    return dict(rx=i.copy(), a=a, delay=length / SPEED_OF_LIGHT, dod=on, doa=-u, kind=np.full(n, KIND_VOLUME), order=kept, points=P,
                faces=np.full(P.shape[:2], -1), inter=np.where(np.arange(P.shape[1])[None] < kept[:, None], 3, 0),
                ntrans=np.zeros(n, int), sway=-faster / lam)


def through(rt, tx, rx, fc, recs):
    """The path records of a :class:`~propagon.raytrace.RayTracer` with the volumes of its scene."""
    volumes, band = list(rt.scene.volumes.values()), getattr(rt, "_band", None)
    pack = _Pack(volumes, fc, band=band)
    recs = [weaken(pack, tx, rx, r) if r is not None and len(r["rx"]) else r for r in recs]
    if rt.volume_rays > 0:
        if rt.scene.pillars:                                                 # scattered waves end at trunks and masts
            pack = _Pack(volumes, fc, rt.scene.pillars.values(), band)
        new = scattered_paths(rt, pack, tx, rx, fc)
        if new is not None:
            recs.append(new)
    return recs
