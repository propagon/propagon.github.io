"""Radio along a tunnel with curves, junctions, trains and changes of its shape.

::

    from propagon import underground as ug

    metro = ug.Line([ug.Piece(300, ug.circle(5.6, floor=0.9)),
                     ug.Piece(200, ug.circle(5.6, floor=0.9), radius=250),              # a curve to the left
                     ug.Piece(120, ug.circle(5.6, floor=0.9), boxes=[ug.Box(0, 2.8, 3.6)]),   # a train
                     ug.Piece(400, ug.circle(5.6, floor=0.9))], walls="concrete")
    f = metro.solve(900e6, tx=(1.5, 3.8))              # an upright antenna 1.5 m left of the middle, 3.8 m high
    f.loss(700, 0.0, 1.5)                              # path loss in dB between antennas without gain
    ug.attenuation(ug.circle(5.6, floor=0.9), 900e6)   # dB per metre, far from the antenna

Far from the antenna the field is a sum of waves guided by the tunnel, exact in angle and with absolute level: nothing is
fitted. Walls take power from every mode through their Fresnel reflection at small angles. On sloping parts of a wall they
also turn the field, thus an upright antenna gives some level field in an arch. In a curve the modes couple to each other and
press against the outer wall. Where the shape changes, for example at the end of a train, the field is matched over the
opening. Close to the antenna, and at high frequencies, rays over the walls carry the waves that are steeper than all modes
(:mod:`propagon.underground.rays`); in rectangular tunnels these are the images of the antenna.

Uneven walls take power from the guided waves. If the ``length`` of their bumps is known, what they scatter is followed too, as a
mean power (:mod:`propagon.underground.scatter`): it arrives late and lights up side tunnels.

Limits: waves that come back from the end of a train or from a bend are left out. If the antenna stands in a bend or beside a
train, waves steeper than those of the highest mode are missing close to it (:attr:`Field.near` says up to which distance this
matters). The tunnel should be at least three wavelengths wide. ``exp(+j w t)``, losses are a negative imaginary part.
"""
from __future__ import annotations

import copy
import dataclasses
import functools
import math
import warnings

import numpy as np

from .rays import Billiard
from .shapes import Shape, _is_metal, rectangle

__all__ = ["Piece", "Crossing", "Line", "Field", "Rough", "attenuation", "crossing_matrices"]

_C = 299792458.0
_BOUNCES = 14                                                          # of the rays close to the antenna


@dataclasses.dataclass(frozen=True)
class Rough:
    """An uneven wall: standard deviation ``height`` (m) of its surface and the distance ``length`` (m) over which bumps are
    alike: the likeness of two places falls as ``exp(-distance / length)``, as in a scanned mine. Two places much closer than
    ``length`` then differ by ``height sqrt(distance / length)``. ``floor``: height of the bumps of the floor, if it is more even
    than the walls. Short bumps take more power from waves that graze the wall, and what they scatter goes on in other directions.
    Without a ``length`` the bumps are taken as long waves: only the usual factor of Rayleigh is left, and nothing is scattered."""

    height: float
    length: float | None = None
    floor: float | None = None

    def factor(self, k, sine, floor: bool = False):
        """What to add to the loss factor of the wall for waves at the grazing angle with this ``sine``."""
        sine = np.asarray(sine, float)
        height = self.floor if floor and self.floor is not None else self.height
        return (k * height) ** 2 * (sine if self.length is None else _mean_height(k * self.length, sine))


@functools.lru_cache(maxsize=64)
def _gauss(n):
    return np.polynomial.legendre.leggauss(n)


@functools.lru_cache(maxsize=64)
def _height_series(kl):
    """The mean height of :func:`_mean_height` as a series of Chebyshev over the sine."""
    n = 128
    s = (np.cos(np.pi * (np.arange(n) + 0.5) / n) + 1) / 2
    return np.polynomial.chebyshev.chebfit(2 * s - 1, _height_exact(kl, s), n - 1)


def _mean_height(kl, sine):
    """Mean of the upright wavenumber over ``k`` after scattering by bumps whose correlation falls as ``exp(-r / length)``."""
    return np.polynomial.chebyshev.chebval(2 * np.clip(np.asarray(sine, float), 0, 1) - 1, _height_series(float(kl)))


def _height_exact(kl, s):
    along = np.sqrt(np.maximum(1 - s ** 2, 0.0))[:, None, None]
    u, wu = _gauss(200)
    u, wu = (u + 1) / 2, wu / 2                                        # share of the spectrum beyond the change of direction q
    q = np.sqrt(1 / u ** 2 - 1)[:, None] / kl
    a, wa = _gauss(160)
    a, wa = math.pi / 2 * (a + 1), wa / 2
    up = np.sqrt(np.maximum(1 - along ** 2 - 2 * along * q * np.cos(a) - q ** 2, 0.0))
    return np.einsum("sua,u,a->s", up, wu, wa)


@dataclasses.dataclass(frozen=True)
class Piece:
    """``length`` metres of tunnel with one cross-section. ``radius``: of a curve in m, positive to the left, negative
    to the right. ``climb``: radius of a curve in the vertical, positive upwards. ``boxes``: trains or platforms on the
    floor (:class:`~propagon.underground.Box`). ``walls``, ``floor``, ``rough``: instead of those of the line."""

    length: float
    shape: Shape
    radius: float = math.inf
    climb: float = math.inf
    boxes: tuple = ()
    walls: object = None
    floor: object = None
    rough: object = None

    def __post_init__(self):
        if not self.length > 0:
            raise ValueError("a piece needs a length above zero")
        object.__setattr__(self, "boxes", tuple(self.boxes))
        for r, size in ((self.radius, self.shape.width), (self.climb, self.shape.height)):
            if abs(r) < 2 * size:
                raise ValueError("a curve needs a radius of at least twice the size of the tunnel")

    @property
    def section(self) -> Shape:
        return self.shape.with_boxes(*self.shape.boxes, *self.boxes) if self.boxes else self.shape


@dataclasses.dataclass(frozen=True)
class Crossing:
    """A place where a side tunnel of ``width`` m and the same height meets a rectangular tunnel at a right angle.
    ``left``, ``right``: on which sides it opens; ``ahead=False``: the tunnel ends here, and only the sides go on."""

    width: float
    left: bool = True
    right: bool = True
    ahead: bool = True

    def __post_init__(self):
        if not self.width > 0 or not (self.left or self.right):
            raise ValueError("a crossing needs a width and at least one side tunnel")

    @property
    def length(self):
        return self.width


def _permittivity(m, fc):
    from ..materials import Material, get_material
    if isinstance(m, (str, Material)):
        m = get_material(m).permittivity(fc, warn=False)
    elif callable(m):
        m = m(fc)
    e = complex(m)
    if e.imag > 0:
        raise ValueError("losses are a negative imaginary part (exp(+j w t))")
    return e


def _factors(m, fc):
    """Loss factors of a wall for a field along it and for a field across it."""
    e = _permittivity(m, fc)
    n = np.sqrt(e - 1)
    return 1 / n, e / n


def _root(x):
    r = np.sqrt(np.asarray(x, complex))
    return np.where(r.imag > 0, -r, r)


# ---- operators across the tunnel --------------------------------------------------------------------
class _Rail:
    """Waves between two flat walls at 0 and ``size``: exact modes ``sin(q t + d)`` with the Fresnel reflection of both walls,
    and in a curve their mixture. ``walls``: ``(permittivity, across, floor)`` of each wall, None for a perfect mirror."""

    def __init__(self, k, size, walls, count, rough=None, radius=math.inf):
        self.size, self.key = size, object()                           # the key stays when the frequency moves a little
        m = np.arange(1, count + 1)
        q = m * np.pi / size + 0j
        shift = np.zeros((2, count), complex)

        def wall(e, across, floor, q):
            w = (e if across else 1.0) / np.sqrt(e - 1 + (q / k) ** 2)
            turn = np.arctan(1j * w * q / k)
            if rough:                                                  # bumps shrink the reflection by exp(-2 factor q / k)
                turn = turn + 1j * q / k * rough.factor(k, np.clip(np.abs(q.real) / k, 0, 1), floor)
            return turn
        if walls is not None:
            for _ in range(80):
                shift = np.stack([wall(*w, q) for w in walls])
                new = m * np.pi / (size - shift.sum(0) / q)
                done = np.max(np.abs(new - q)) < 1e-12 * k
                q = 0.5 * (q + new) if _ % 7 == 6 else new
                if done:
                    break
            shift = np.stack([wall(*w, q) for w in walls])
        self.q, self.d = q, -shift[0]
        # integral of sin^2(q t + d)
        self.norm = 1 / np.sqrt(size / 2 - (np.sin(2 * (q * size + self.d)) - np.sin(2 * self.d)) / (4 * q))
        self.lam, self.V, self.W = q ** 2, None, None
        if math.isfinite(radius):
            t, w = self.grid(count, count)
            U = self._bare(t)
            g = (t - size / 2) / radius
            P = U.T @ ((w * (2 * g - g * g))[:, None] * U)
            lam, V = np.linalg.eig(np.diag(self.lam) + k * k * (P + P.T) / 2)
            order = np.argsort(lam.real)
            self.lam, self.V = lam[order], V[:, order]
            self.W = np.linalg.inv(self.V)

    def __len__(self):
        return len(self.lam)

    def grid(self, n, m, size=None):
        size = size or self.size
        x, w = _gauss(int(0.9 * (n + m)) + 24)
        return size / 2 * (x + 1), size / 2 * w

    def _bare(self, t):
        t = np.asarray(t, float).ravel()
        v = self.norm * np.sin(np.outer(t, self.q) + self.d)
        return np.where(((t >= 0) & (t <= self.size))[:, None], v, 0.0)

    def values(self, t):
        """The modes at places ``t``."""
        v = self._bare(t)
        return v if self.V is None else v @ self.V

    def amplitudes(self, f, t=None, w=None):
        """Amplitudes of the modes of a field: a point source at ``t`` (``f`` None) or samples ``f (n, ...)`` with weights."""
        a = self._bare(t)
        a = a[0] if f is None else a.T @ (w[:, None] * f)
        return a if self.W is None else self.W @ a


def _transfer(old, new, shift):
    """Matrix from amplitudes of the modes ``old`` to those of ``new``, whose zero lies ``shift`` m further out."""
    if old.size == new.size:                                           # the walls stay: mode by mode
        n = min(len(old), len(new))
        O = np.zeros((len(new), len(old)), complex)
        O[:n] = np.eye(len(old))[:n] if old.V is None else old.V[:n]
        return O if new.W is None else new.W @ O
    t, w = new.grid(len(old), len(new), min(old.size, new.size))
    t0 = max(-shift, 0.0)
    return new.amplitudes(old.values(t + t0), t + t0 + shift, w)


class _Wide:
    """A rectangular tunnel without boxes: modes across and upright apart."""

    def __init__(self, shape, n_across, n_up):
        self.shape, self.size = shape, (int(n_across), int(n_up))
        self.a, self.b = shape.width, shape.height

    def operator(self, k, piece, line, fc, pol):
        """Modes across and upright for the field ``pol``."""
        walls = piece.walls or line.walls
        side = _permittivity(walls, fc)
        low = _permittivity(piece.floor or line.floor or walls, fc)
        if max(abs(side), abs(low)) > 1e4:
            raise ValueError("metal walls are not covered: only boxes in the tunnel can be of metal")
        rough = piece.rough or line.rough
        return (_Rail(k, self.a, ((side, pol == "h", False),) * 2, self.size[0], rough, piece.radius),
                _Rail(k, self.b, ((low, pol == "v", True), (side, pol == "v", False)), self.size[1], rough, piece.climb))


class _Any:
    """Modes of any other cross-section, both directions of the field together."""

    def __init__(self, shape, count):
        self.shape = shape
        self.v = shape.modes(count, "v")
        self.h = shape.modes(count, "h") if any(_is_metal(b.material) for b in shape.boxes) else self.v
        n = min(len(self.v), len(self.h))
        self.n = n

    def operator(self, k, piece, line, fc):
        n = self.n
        ev, eh = self.v.edge, self.h.edge
        walls = piece.walls or line.walls
        mats = [walls, piece.floor or line.floor or walls] + [b.material for b in self.shape.boxes]
        along, across = np.zeros(len(ev.y), complex), np.zeros(len(ev.y), complex)
        for i, m in enumerate(mats):
            sel = ev.part == i
            if not sel.any():
                continue
            if _is_metal(m) and i < 2:
                raise ValueError("metal walls are not covered: only boxes in the tunnel can be of metal")
            along[sel], across[sel] = _factors(m, fc)
        ny2, nz2, nyz = ev.normal[:, 0] ** 2, ev.normal[:, 1] ** 2, ev.normal[:, 0] * ev.normal[:, 1]
        across = np.where(ev.free | eh.free, 0.0, across)              # metal: the field may stand upright on it
        w = ev.weight
        gv, gh = ev.slope[:, :n], eh.slope[:, :n]
        vv = gv.T @ ((w * (across * nz2 + along * ny2))[:, None] * gv)
        hh = gh.T @ ((w * (across * ny2 + along * nz2))[:, None] * gh)
        vh = gv.T @ ((w * (across - along) * nyz)[:, None] * gh)
        rough = piece.rough or line.rough
        if rough:
            vv, hh = vv + self._rough(self.v, k, rough), hh + self._rough(self.h, k, rough)
        free, turn = [], []
        for m in (self.v, self.h):                                     # modes of the curve without losses
            free.append(m.kt[:n] ** 2)
            turn.append(np.eye(n))
            if math.isfinite(piece.radius) or math.isfinite(piece.climb):
                Y, Z = m.y_matrix[:n, :n], m.z_matrix[:n, :n] - self.shape.height / 2 * np.eye(n)
                G = Y / piece.radius + Z / piece.climb
                free[-1], turn[-1] = np.linalg.eigh(np.diag(free[-1]) + k ** 2 * (2 * G - G @ G))
        lam0 = np.concatenate(free)
        loss = np.block([[turn[0].T @ vv @ turn[0], turn[0].T @ vh @ turn[1]], [turn[1].T @ vh.T @ turn[0], turn[1].T @ hh @ turn[1]]]) / k
        # The walls shift the modes a little. This is right to first order between modes that are close to each other. Between
        # distant ones the first order means nothing, and its sum over all modes has no limit: it is faded out.
        size = np.abs(np.diag(loss))
        apart = (lam0[:, None] - lam0[None]) / (6 * np.sqrt(np.outer(size, size)) + 1e-9)
        T = np.diag(lam0) + 1j * loss * np.exp(-apart ** 2)
        if not (math.isfinite(piece.radius) or math.isfinite(piece.climb)):    # second order, as if the walls stood further out
            T += np.diag(0.75 * (1j * np.diag(loss)) ** 2 / lam0)
        lam, V, W = _eig_parts(T)
        full = np.concatenate([turn[0] @ V[:n], turn[1] @ V[n:]])
        back = np.concatenate([W[:, :n] @ turn[0].T, W[:, n:] @ turn[1].T], axis=1)
        return lam, full, back

    def _rough(self, m, k, rough):
        """Loss factor of bumps, with the angle at which each mode meets each part of the wall."""
        n, e = self.n, m.edge
        out = np.zeros((n, n))
        for s in np.unique(e.segment):
            i = (e.segment == s) & (e.part < 2)
            if not i.any():
                continue
            g, a, w = e.slope[i][:, :n], e.along[i][:, :n], e.weight[i]
            total = np.maximum(w @ g ** 2, 1e-300)
            meet = np.sqrt(np.clip(m.kt[:n] ** 2 - (w @ a ** 2) / total, 0.0, None)) / k
            r = np.sqrt(rough.factor(k, np.minimum(meet, 1.0), bool(e.part[i][0] == 1)))
            out += (g * r).T @ (w[:, None] * (g * r))
        return out

    def nodes(self, which="v"):
        """Points and weights to integrate over the open part."""
        g = (self.v if which == "v" else self.h)._grid
        return g["y"], g["z"], g["mass"], g["U"][:-1, :self.n]


def _eig_parts(T):
    """Eigenvalues in rising order, eigenvectors and their inverse. Parts of the matrix that do not touch each other, such
    as the even and odd waves of a tunnel with two equal sides, are solved on their own, which takes a fraction of the time."""
    n = len(T)
    size = np.abs(np.diag(T))
    touch = np.abs(T) > 1e-9 * np.minimum(size[:, None], size[None])
    touch |= touch.T
    part, parts = np.full(n, -1), 0
    for i in range(n):
        if part[i] < 0:
            new = np.zeros(n, bool)
            new[i] = True
            while new.any():
                part[new] = parts
                new = touch[new].any(0) & (part < 0)
            parts += 1
    lam, V, W = np.zeros(n, complex), np.zeros((n, n), complex), np.zeros((n, n), complex)
    for p in range(parts):
        i = np.nonzero(part == p)[0]
        lam[i], v = np.linalg.eig(T[np.ix_(i, i)])
        V[np.ix_(i, i)], W[np.ix_(i, i)] = v, np.linalg.inv(v)
    order = np.argsort(lam.real)
    return lam[order], V[:, order], W[order]


def _beta(k, across, up):
    """Wavenumber along the tunnel of every pair of modes."""
    return _root(k * k - across.lam[:, None] - up.lam[None])


@functools.lru_cache(maxsize=16)
def _any(shape, count):
    return _Any(shape, count)


# ---- junctions ------------------------------------------------------------------------------------------
def crossing_matrices(k, a: float, c: float, n_main: int, n_side: int, left=True, right=True, ahead=True):
    """What a right-angled junction does to the modes of a tunnel of width ``a`` whose side tunnels are ``c`` wide.

    ``k``: wavenumber in the plane of the tunnels (rad/m, with a small negative imaginary part). Returns a dict of
    matrices from the amplitudes of the arriving modes to those of the modes that go on ``ahead``, to the ``left``, to the
    ``right`` (numbered along the tunnel) and ``back``. Solves the wave equation in the open square exactly up to
    the number of modes."""
    m, n = np.arange(1, n_main + 1), np.arange(1, n_side + 1)
    bm, an = np.pi * m / a, np.pi * n / c
    km, gn = _root(k * k - bm ** 2), _root(k * k - an ** 2)
    cot = lambda q, d: 1j * (1 + np.exp(-2j * q * d)) / (1 - np.exp(-2j * q * d))              # noqa: E731
    csc = lambda q, d: 2j * np.exp(-1j * q * d) / (1 - np.exp(-2j * q * d))                    # noqa: E731
    sm, sn = (-1.0) ** (m + 1), (-1.0) ** (n + 1)
    den = 1 / (bm[:, None] ** 2 + an[None] ** 2 - k * k)               # (m, n)
    # unknown fields in the openings: 0 back (x=0), 1 ahead (x=c), 2 right (y=0), 3 left (y=a)
    ports = [0] + ([1] if ahead else []) + ([2] if right else []) + ([3] if left else [])
    size = {0: n_main, 1: n_main, 2: n_side, 3: n_side}
    at = dict(zip(ports, np.cumsum([0] + [size[p] for p in ports])))
    N = sum(size[p] for p in ports)
    M = np.zeros((N, N), complex)

    def put(p, q, block):
        if p in at and q in at:
            M[at[p]:at[p] + size[p], at[q]:at[q] + size[q]] += block
    # slope into the direction of travel at each opening, inside minus outside
    put(0, 0, np.diag(-km * cot(km, c) - 1j * km))
    put(0, 1, np.diag(km * csc(km, c)))
    put(1, 0, np.diag(-km * csc(km, c)))
    put(1, 1, np.diag(km * cot(km, c) + 1j * km))
    f = 2 / a * bm[:, None] * an[None] * den                           # d/dx of the upright series at x=0 on the modes of the tunnel
    put(0, 2, f)
    put(0, 3, f * sm[:, None])
    put(1, 2, -f * sn[None])                                           # cos(n pi) = -(-1)^(n+1)
    put(1, 3, -f * sm[:, None] * sn[None])
    put(2, 2, np.diag(-gn * cot(gn, a) - 1j * gn))
    put(2, 3, np.diag(gn * csc(gn, a)))
    put(3, 2, np.diag(-gn * csc(gn, a)))
    put(3, 3, np.diag(gn * cot(gn, a) + 1j * gn))
    h = (2 / c * bm[:, None] * an[None] * den).T
    put(2, 0, h)
    put(2, 1, h * sn[:, None])
    put(3, 0, -h * sm[None])
    put(3, 1, -h * sn[:, None] * sm[None])
    rhs = np.zeros((N, n_main), complex)
    rhs[:n_main] = np.diag(-2j * km)
    X = np.linalg.solve(M, rhs)
    out = {name: X[at[p]:at[p] + size[p]] for p, name in ((1, "ahead"), (2, "right"), (3, "left")) if p in at}
    out["total"] = X[:n_main]                                          # field in the first opening: arriving and coming back
    out["back"] = X[:n_main] - np.eye(n_main)
    return out


# ---- a line of pieces ------------------------------------------------------------------------------------
@dataclasses.dataclass
class Line:
    """A tunnel made of :class:`Piece` and :class:`Crossing`, one after the other. ``walls`` and ``floor``: material names,
    complex relative permittivities, or functions of the frequency; ``rough``: a :class:`Rough` wall. ``modes``: how many modes
    of shapes that are not plain rectangles are followed; ``rays``: how many rays follow what uneven walls scatter."""

    pieces: list
    walls: object = "concrete"
    floor: object = None
    rough: object = None
    modes: int = 300
    rays: int = 24000

    def __post_init__(self):
        if isinstance(self.pieces, (Piece, Crossing, Shape)):
            self.pieces = [self.pieces]
        self.pieces = [Piece(math.inf, p) if isinstance(p, Shape) else p for p in self.pieces]
        if not self.pieces or not isinstance(self.pieces[0], Piece):
            raise ValueError("a line starts with a Piece")
        if isinstance(self.rough, (int, float)):
            self.rough = Rough(float(self.rough)) if self.rough else None
        for i, p in enumerate(self.pieces):
            if isinstance(p, Crossing):
                a = self.pieces[i - 1]
                if not isinstance(a, Piece) or a.section.kind != "rectangle" or a.section.boxes:
                    raise ValueError("a crossing needs a plain rectangular piece before it")
                if not p.ahead and i + 1 < len(self.pieces):
                    raise ValueError("nothing can follow a crossing that does not go on ahead")
                if p.ahead and i + 1 < len(self.pieces) and (not isinstance(self.pieces[i + 1], Piece) or self.pieces[i + 1].section != a.section):
                    raise ValueError("the piece after a crossing must have the same cross-section as the one before it")
        self.starts = np.r_[0.0, np.cumsum([p.length for p in self.pieces])]

    @property
    def length(self) -> float:
        return float(self.starts[-1])

    def _basis(self, piece, fc, near):
        s = piece.section
        if s.kind == "rectangle" and not s.boxes:
            return _wide(s, fc, near, self, piece)
        # as in _wide: enough modes for the field at ``near`` m, by their usual number below a steepness (Weyl), up to ``modes``
        k = 2 * np.pi * fc / _C
        sine = np.linspace(0.0, 1.0, 101)[1:]
        lost = np.nonzero(8.686 * self._weakest(piece, fc, sine) * sine ** 2 * (1 / s.width + 1 / s.height) * near > 35)[0]
        s2 = max(sine[lost[0]] ** 2 if len(lost) else 1.0, 4.5 * s.width / abs(piece.radius), 4.5 * s.height / abs(piece.climb))
        weyl = 1.1 * s.area * k * k / (4 * np.pi)
        least = weyl * max(s.width / abs(piece.radius), s.height / abs(piece.climb))      # with fewer the loss is wrong by more than 1 dB
        if least > self.modes:
            warnings.warn(f"the curve needs about {20 * math.ceil(least / 20)} modes at {fc / 1e9:g} GHz: use Line(..., modes=...)", stacklevel=4)
        return _any(s, min(self.modes, 20 * math.ceil((int(weyl * min(s2, 1.0)) + 24) / 20)))

    def _bumpy(self, piece, fc):
        """Distance (m) up to which bumps have wiped out most of what the walls reflect. The modes are of no use there."""
        rough = piece.rough or self.rough
        if not rough:
            return 0.0
        sine = np.geomspace(1e-4, 0.5, 200)
        weak = np.nonzero(2 * sine * rough.factor(2 * np.pi * fc / _C, sine) > 1.2)[0]     # reflection below 0.3
        return min(piece.section.width, piece.section.height) / sine[weak[0]] if len(weak) else 0.0

    def _faded(self, piece, fc, sine, loss=15.0):
        """Distance (m) from which waves at angles with this ``sine`` to the tunnel have lost at least ``loss`` dB."""
        s = piece.section
        return float(loss / (8.686 * self._weakest(piece, fc, np.array([sine]))[0] * sine ** 2 * (1 / s.width + 1 / s.height)))

    def _weakest(self, piece, fc, sine):
        """Loss factor of the wall and the field that lose least, with the bumps, at grazing angles with this ``sine``."""
        walls = piece.walls or self.walls
        w = min(f.real for m in (walls, piece.floor or self.floor or walls) for f in _factors(m, fc))
        rough = piece.rough or self.rough
        return w + (np.minimum(*(rough.factor(2 * np.pi * fc / _C, sine, low) for low in (False, True))) if rough else 0.0 * sine)

    def solve(self, fc: float, tx=(0.0, 2.0), pol="v", x: float = 0.0, near: float = 25.0) -> "Field":
        """Field of a small antenna without gain at ``tx = (y, z)`` and ``x`` m into the line, sending ahead.
        ``pol``: direction of its field, ``"v"``, ``"h"`` or ``(across, up)``. ``near``: from which distance (m) plain
        rectangular tunnels should be right; a smaller number costs more time."""
        i = int(np.clip(np.searchsorted(self.starts, x, side="right") - 1, 0, len(self.pieces) - 1))
        piece = self.pieces[i]
        if not isinstance(piece, Piece):
            raise ValueError("the antenna must stand in a piece, not in a crossing")
        y0, z0 = float(tx[0]), float(tx[1])
        if not piece.section.contains(y0, z0):
            raise ValueError("the antenna must be in the open part of the tunnel")
        d = _direction(pol)
        k = 2 * np.pi * fc / _C
        f = Field(self, float(fc), float(x), k)
        f._antenna = (y0, z0, d)
        near = max(min(near, float(self.starts[i + 1]) - x), 0.05)     # the modes must be right where the piece ends
        b = self._basis(piece, fc, near)
        if not (piece.section.boxes or math.isfinite(piece.radius) or math.isfinite(piece.climb)):
            f._tx, f._bumpy = (y0, z0, d), self._bumpy(piece, fc)
            f._close = f._mixed = max(near if isinstance(b, _Wide) else 0.0, f._bumpy)
            if not isinstance(b, _Wide) and b.v.kt[b.n - 1] < 0.95 * k:
                f._top = float(b.v.kt[b.n - 1])                        # rays serve where waves steeper than all modes matter
                f._close = max(f._close, 37 * k / f._top ** 2)
                f._mixed = max(f._close, self._faded(piece, fc, f._top / k))
        lam = _C / fc
        if isinstance(b, _Wide):
            state = {}
            for j, q in enumerate("hv"):
                if d[j] == 0:
                    continue
                Y, Z = f._op(b, piece, q)
                state[q] = d[j] * lam * np.outer(Y.amplitudes(None, y0 + b.a / 2), Z.amplitudes(None, z0)) / (2j * _beta(k, Y, Z))
        else:
            l1, V, W = f._op(b, piece)
            s = np.r_[b.v.values(y0, z0)[0, :b.n] * d[1], b.h.values(y0, z0)[0, :b.n] * d[0]]
            state = lam * (W @ s) / (2j * _root(k * k - l1))
        f._run(i, x, state, near)
        return f

    def attenuation(self, fc: float, pol="v", count: int = 1, piece: int = 0):
        """Loss per metre (dB) of the ``count`` modes of a piece that last longest and carry mostly the field ``pol``."""
        p = self.pieces[piece]
        k = 2 * np.pi * fc / _C
        b = self._basis(p, fc, 100.0)
        if isinstance(b, _Wide):
            beta = _beta(k, *b.operator(k, p, self, fc, pol)).ravel()
        else:
            lam, V, _ = b.operator(k, p, self, fc)
            share = np.sum(np.abs(V[:b.n]) ** 2, 0) / np.sum(np.abs(V) ** 2, 0)
            keep = share >= 0.5 - 1e-6 if pol == "v" else share <= 0.5 + 1e-6
            beta = _root(k * k - lam[keep])
        loss = np.sort(-8.685889638 * beta.imag)
        return float(loss[0]) if count == 1 else loss[:count]


@dataclasses.dataclass
class _Part:
    """One piece as solved: where it starts, its modes, their amplitudes at the start."""

    start: float
    end: float
    piece: object
    basis: object = None
    ops: object = None
    state: object = None
    inside: object = None                                              # fields in the openings of a crossing


class Field:
    """The field of one antenna along a :class:`Line`, from :meth:`Line.solve`. ``x`` is counted from the start of the line,
    ``y`` across from the middle to the left, ``z`` up from the floor. Gains are complex and hold between antennas without gain."""

    def __init__(self, line, fc, x0, k):
        self.line, self.fc, self.x0, self.k = line, fc, x0, k
        self.parts, self._cache = [], {}
        self._base, self._ops, self._from, self._first, self._antenna = None, {}, None, None, None
        # images of the antenna in the walls, or rays, serve up to the distance _close; rays and modes share the field up to _mixed
        self._tx, self._close, self._mixed, self._bumpy, self._top = None, 0.0, 0.0, 0.0, None
        self._far = math.inf                                           # the field is worked out up to the end of the piece that holds this place

    # ---- solving ----------------------------------------------------------------
    def _keep(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def _op(self, basis, piece, pol=None):
        key = (id(basis), piece.radius, piece.climb, str(piece.walls), str(piece.floor), piece.rough, pol)
        more = [pol] if pol else []
        if self._base is None:
            return self._keep(key, lambda: basis.operator(self.k, piece, self.line, self.fc, *more))
        if key not in self._ops:                                       # a frequency close by: the same modes with another speed
            old, k, h = self._base._op(basis, piece, pol), self._base.k, 1e-4

            def slope(a, b):
                if a.W is None:
                    return (b.lam - a.lam) / (k * h)
                return (b.lam[np.argmax(np.abs(a.W @ b.V), 1)] - a.lam) / (k * h)

            def slopes():
                new = basis.operator(k * (1 + h), piece, self.line, self._base.fc * (1 + h), *more)
                if pol:
                    return tuple(slope(a, b) for a, b in zip(old, new))
                return (new[0][np.argmax(np.abs(old[2] @ new[1]), 1)] - old[0]) / (k * h)
            move, step = self._keep(("slope", key), slopes), self.k - k
            if pol:
                now = tuple(copy.copy(r) for r in old)
                for r, m in zip(now, move):
                    r.lam = r.lam + m * step
            else:
                now = (old[0] + move * step, old[1], old[2])
            self._ops[key] = now
        return self._ops[key]

    def _run(self, i, x, state, near):
        line = self.line
        if self._base is None:
            self._first = (i, x, state, near)
        while True:
            piece = line.pieces[i]
            b = line._basis(piece, self.fc, near) if self._base is None else self._base.parts[len(self.parts)].basis
            wide = isinstance(b, _Wide)
            ops = {q: self._op(b, piece, q) for q in state} if wide else self._op(b, piece)
            end = float(line.starts[i + 1])
            part = _Part(x, end, piece, b, ops, state)
            self.parts.append(part)
            i += 1
            if i >= len(line.pieces) or not math.isfinite(end) or end >= self._far:
                return
            seen = len(self.parts) == 1 and end - self.x0 < self._bumpy
            coef = self._from_images(part, end) if seen else self._coefficients(part, end)     # amplitudes at the end
            rails = part.ops if wide else None
            if isinstance(line.pieces[i], Crossing):
                coef, rails = self._cross(part, line.pieces[i], coef, end)
                end += line.pieces[i].width
                i += 1
                if coef is None or i >= len(line.pieces):
                    return
            near = max(near, 0.7 * (end - self.x0))
            new = line._basis(line.pieces[i], self.fc, near) if self._base is None else self._base.parts[len(self.parts)].basis
            x, state = end, self._match(b, coef, new, line.pieces[i], rails)

    def _shifted(self, df, far=math.inf):
        """This field at the frequency ``fc + df``, close to ``fc``, up to ``far`` m."""
        if not df:
            return self
        f = copy.copy(self)
        f.fc, f.k, f._far = self.fc + df, self.k * (1 + df / self.fc), far
        f.parts, f._base, f._ops = [], self, {}
        if self._from is None:
            i, x, state, near = self._first
            c = (self.k / f.k) ** 2                                    # a receiving antenna without gain shrinks with the wave
            f._run(i, x, {q: v * c for q, v in state.items()} if isinstance(state, dict) else state * c, near)
        else:
            main, crossing = self._from[:2]
            f._enter(main._shifted(df, [p for p in main.parts if isinstance(p.piece, Crossing)][crossing].end), *self._from[1:])
        return f

    def _coefficients(self, part, x):
        k = self.k
        if isinstance(part.basis, _Wide):                              # amplitudes of the modes themselves
            return {q: S * np.exp(-1j * _beta(k, *part.ops[q]) * (x - part.start)) for q, S in part.state.items()}
        lam, V, _ = part.ops
        return V @ (part.state * np.exp(-1j * _root(k * k - lam) * (x - part.start)))

    def _from_images(self, part, x):
        """The same amplitudes, from the field of the antenna and its images."""
        b = part.basis
        if not isinstance(b, _Wide):
            y, z, w, U = b.nodes("v")
            E = self._rays(np.full(len(y), x), y, z)
            return np.concatenate([U.T @ (w * E[:, 1]), U.T @ (w * E[:, 0])])
        out = {}
        for q in part.state:
            Y, Z = part.ops[q]
            (y, wy), (z, wz) = Y.grid(len(Y), len(Y)), Z.grid(len(Z), len(Z))
            yy, zz = np.meshgrid(y - b.a / 2, z, indexing="ij")
            E = self._images(np.full(yy.size, x), yy.ravel(), zz.ravel())[:, "hv".index(q)].reshape(yy.shape)
            out[q] = Z.amplitudes(Y.amplitudes(E, y, wy).T, z, wz).T
        return out

    def _mirrors(self):
        """Reflection of the first piece's walls over the sine of the grazing angle: at ``(q, wall)`` for the field ``q``."""
        def make():
            sine, piece = np.linspace(0.0, 1.0, 2001), self.parts[0].piece
            walls, rough = piece.walls or self.line.walls, piece.rough or self.line.rough
            out = {}
            for q in "hv":
                for name, m, across, low in (("side", walls, q == "h", False), ("floor", piece.floor or self.line.floor or walls, q == "v", True), ("roof", walls, q == "v", False)):
                    e = _permittivity(m, self.fc)
                    w = (e if across else 1.0) / np.sqrt(e - 1 + sine ** 2) * sine
                    out[q, name] = -(1 - w) / (1 + w) * (np.exp(-2 * sine * rough.factor(self.k, sine, low)) if rough else 1.0)
            return out
        return self._keep("mirrors", make)

    def _rays(self, x, y, z, steep: bool = False):
        """Direct wave and rays over the walls of a tunnel of any other shape: ``(n, 2)`` like :meth:`at`. ``steep``: only the
        share of the waves that the modes do not carry."""
        part, (ya, za, d) = self.parts[0], self._tx
        s, x = part.piece.section, np.maximum(x - self.x0, 1e-3)
        table = {name: (t, np.append(np.diff(t), 0.0)) for name, t in self._mirrors().items()}
        fc = self.fc if self._base is None else self._base.fc

        def mirror(sine, floor):
            at = np.clip(sine, 0.0, 1.0) * 2000                        # the tables are even
            i = at.astype(np.intp)
            at -= i
            return [t[i] + at * d[i] for t, d in ((table["v", "floor"], table["h", "floor"]) if floor else (table["h", "side"], table["v", "side"]))]
        # as many bounces as it takes until 30 dB are lost
        chord = np.pi * s.area / (2 * (s.width + s.height))
        weakest = float(self.line._weakest(part.piece, fc, np.array([0.1]))[0])
        out, inside = np.zeros((len(x), 2), complex), np.nonzero(s.contains(y, z))[0]
        if not len(inside):
            return out
        need = np.clip(np.ceil(np.sqrt(30 * x[inside] / (11 * weakest * chord))) + 2, 3, _BOUNCES).astype(int)
        for n in np.unique(np.digitize(need, (4, 6, 9), right=True)):      # near points need few bounces
            bounces = (4, 6, 9, _BOUNCES)[n]
            i = inside[np.digitize(need, (4, 6, 9), right=True) == n]
            across, which = np.unique(np.c_[y[i], z[i]], axis=0, return_inverse=True)
            which = which.ravel()
            order = np.argsort(which, kind="stable")
            for j in range(0, len(across), 100):
                yz = across[j:j + 100]
                t = order[np.searchsorted(which[order], j):np.searchsorted(which[order], j + 100)]
                make = functools.partial(_billiard(s, ya, za, bounces).ways, *yz.T)
                ways = self._keep(("ways", bounces, yz.tobytes()), make) if len(across) <= 100 else make()
                out[i[t]] = Billiard.field(ways, which[t] - j, x[i[t]], self.k, d, mirror, (lambda q: 1 - self._share(self.k * q)) if steep else None)
        return out

    def _share(self, kt):
        """Share of the waves with this wavenumber across the tunnel that the modes carry where rays carry the rest."""
        t = np.clip((kt / self._top - 0.65) / 0.35, 0.0, 1.0)
        return 0.5 + 0.5 * np.cos(np.pi * t)

    def _images(self, x, y, z):
        """Direct wave and its images in flat walls around the tunnel, up to those 50 dB down: ``(n, 2)`` like :meth:`at`."""
        part, (ya, za, d) = self.parts[0], self._tx
        s, line, k = part.piece.section, self.line, self.k
        W, H, x = s.width, s.height, np.maximum(x - self.x0, 1e-3)

        tab = self._mirrors()
        far, n = float(x.max()), 1
        fc = self.fc if self._base is None else self._base.fc
        while n < 60:
            r = math.hypot(far, n * min(W, H))
            sine = n * min(W, H) / r
            if 17.4 * n * sine * float(line._weakest(part.piece, fc, np.array([sine]))[0]) + 20 * math.log10(r / far) > 50:
                break
            n += 1
        m = np.arange(-n, n + 1)
        low, high = np.r_[abs(m), np.where(m > 0, m - 1, 1 - m)], np.r_[abs(m), abs(m)]      # bounces on the floor and on the roof
        grid, out = np.linspace(0.0, 1.0, 2001), np.zeros((len(x), 2), complex)

        def bounce(q, name, sine, times):
            t = tab[q, name]
            return (np.interp(sine, grid, t.real) + 1j * np.interp(sine, grid, t.imag)) ** times
        inside = np.nonzero(s.contains(y, z))[0]
        step = max(1, 1_000_000 // len(low) ** 2)
        for i in range(0, len(inside), step):
            t = inside[i:i + step]
            oy, oz = (np.concatenate([2 * m * size + a - b[:, None], 2 * m * size - a - b[:, None]], 1)
                      for size, a, b in ((W, ya + W / 2, y[t] + W / 2), (H, za, z[t])))
            r = np.sqrt(x[t, None, None] ** 2 + oy[:, :, None] ** 2 + oz[:, None, :] ** 2)
            sy, sz, wave = np.abs(oy)[:, :, None] / r, np.abs(oz)[:, None, :] / r, np.exp(-1j * k * r) / r
            for j, q in enumerate("hv"):
                if d[j]:
                    a = bounce(q, "side", sy, (low + high)[None, :, None]) * bounce(q, "floor", sz, low[None, None]) * bounce(q, "roof", sz, high[None, None])
                    out[t, j] = d[j] * np.einsum("pyz,pyz->p", a, wave) / (2 * k)
        return out

    def _match(self, old, coef, new, piece, rails=None):
        """Amplitudes in the modes of the next piece of a field given in the modes of the last one. ``rails``: those of
        the last piece if it was a plain rectangle."""
        if isinstance(new, _Wide):
            state = {}
            for j, q in enumerate("vh"):
                if isinstance(old, _Wide):
                    if q not in coef:
                        continue
                    ops = self._op(new, piece, q)
                    if rails[q] is ops:
                        state[q] = coef[q]
                        continue
                    # both have the same middle, and the same floor
                    A, B = (_transfer(r, s, d) for r, s, d in zip(rails[q], ops, ((ops[0].size - rails[q][0].size) / 2, 0.0)))
                    state[q] = A @ coef[q] @ B.T
                else:
                    ops = self._op(new, piece, q)
                    y, z, w, U = old.nodes(q)
                    E = U @ coef[j * old.n:(j + 1) * old.n]
                    A, B = self._keep(("in", id(old), ops[0].key, ops[1].key), lambda: tuple(
                        r._bare(t) if r.V is None else r._bare(t) @ r.W.T for r, t in zip(ops, (y + new.a / 2, z))))
                    state[q] = (A * (w * E)[:, None]).T @ B
            return state
        if old is new:
            c = coef
        else:
            c = np.zeros(2 * new.n, complex)
            for j, q in enumerate("vh"):
                y, z, w, U = new.nodes(q)
                if isinstance(old, _Wide):
                    if q not in coef:
                        continue
                    A, B = self._keep(("out", rails[q][0].key, rails[q][1].key, id(new)), lambda: (rails[q][0].values(y + old.a / 2), rails[q][1].values(z)))
                    c[j * new.n:(j + 1) * new.n] = U.T @ (w * np.einsum("pn,pn->p", A @ coef[q], B))
                else:
                    O = self._keep(("over", id(old), id(new), q), lambda: U.T @ (
                        w[:, None] * (old.v if q == "v" else old.h).values(y, z)[:, :old.n]))
                    c[j * new.n:(j + 1) * new.n] = O @ coef[j * old.n:(j + 1) * old.n]
        return self._op(new, piece)[2] @ c

    def _cross(self, part, crossing, coef, x):
        """Through a junction: every upright mode on its own."""
        b, k = part.basis, self.k
        a, c = b.a, crossing.width
        nm, ns = int(1.3 * k * a / np.pi) + 10, int(1.3 * k * c / np.pi) + 10
        sines = _Rail(k, a, None, nm)
        inside, out, rails = {}, {}, {}
        for q, C in coef.items():
            Y, Z = part.ops[q]
            I = _transfer(Y, sines, 0.0) @ C                           # sines across, true modes upright
            level = np.abs(I).max(0)
            res = {name: np.zeros((size, I.shape[1]), complex) for name, size in (("total", nm), ("ahead", nm), ("right", ns), ("left", ns))}
            for j in np.nonzero(level > 1e-4 * level.max())[0]:
                X = crossing_matrices(_plane(k, Z.lam[j]), a, c, nm, ns, crossing.left, crossing.right, crossing.ahead)
                for name in res:
                    if name in X:
                        res[name][:, j] = X[name] @ I[:, j]
            inside[q] = (res, Z)
            out[q], rails[q] = res["ahead"], (sines, Z)
        self.parts.append(_Part(x, x + c, crossing, b, None, None, inside))
        return (out, rails) if crossing.ahead else (None, None)

    def branch(self, crossing: int = 0, side: str = "left", line: Line | None = None, near: float = 3.0) -> "Field":
        """The field in a side tunnel, as a :class:`Field` of its own: ``x`` counts from the wall of the main tunnel,
        ``y`` to the left when walking into the side tunnel. ``line``: how the side tunnel goes on (its first piece must fit
        the opening); without it, it is straight with the same walls."""
        found = [p for p in self.parts if isinstance(p.piece, Crossing)]
        if crossing >= len(found) or side not in ("left", "right") or not getattr(found[crossing].piece, side):
            raise ValueError("there is no such side tunnel")
        c, h = found[crossing].piece.width, found[crossing].basis.b
        line = line or Line([Piece(math.inf, rectangle(c, h))], self.line.walls, self.line.floor, self.line.rough, self.line.modes, self.line.rays)
        first = line.pieces[0].section
        if first.kind != "rectangle" or first.boxes or abs(first.width - c) > 1e-6 or abs(first.height - h) > 1e-6:
            raise ValueError("the side tunnel must start with a plain rectangle of the size of the opening")
        f = Field(line, self.fc, 0.0, self.k)
        f._from = (self, crossing, side, near)
        f._enter(*f._from)
        return f

    def _enter(self, main, crossing, side, near):
        p = [p for p in main.parts if isinstance(p.piece, Crossing)][crossing]
        c, line = p.piece.width, self.line
        b = line._basis(line.pieces[0], self.fc, near) if self._base is None else self._base.parts[0].basis
        coef, rails = {}, {}
        for q, (res, Z) in p.inside.items():
            n = np.arange(1, len(res[side]) + 1)
            # the sines are counted along the main tunnel, which is to the right of someone who enters on the left
            coef[q] = res[side] * ((-1.0) ** (n + 1) if side == "left" else 1.0 + 0 * n)[:, None] * math.sqrt(c / p.basis.a)
            rails[q] = (_Rail(self.k, c, None, len(n)), Z)
        self._run(0, 0.0, self._match(b, coef, b, line.pieces[0], rails), near)

    @functools.cached_property
    def scatter(self):
        """What uneven walls scatter: a :class:`~propagon.underground.scatter.Scatter`, worked out when it is first needed."""
        from .scatter import Scatter
        return Scatter(self, self.line.rays) if self._base is None else self._base.scatter

    @property
    def _stray(self):
        """Whether any wall scatters."""
        return any(r and r.length for r in [self.line.rough] + [getattr(p, "rough", None) for p in self.line.pieces])

    # ---- reading --------------------------------------------------------------------
    def at(self, x, y=0.0, z=1.5) -> np.ndarray:
        """Complex gain ``(n, 2)`` at points for a receiving field ``h`` (across) and ``v`` (upright)."""
        x, y, z = (np.asarray(v, float) for v in np.broadcast_arrays(x, y, z))
        shape = x.shape
        x, y, z = x.ravel(), y.ravel(), z.ravel()
        if np.any(x < self.x0) or (math.isfinite(self.parts[-1].end) and np.any(x > self.parts[-1].end + 1e-9)):
            raise ValueError("points must lie ahead of the antenna and within the line")
        out = np.zeros((len(x), 2), complex)
        which = np.clip(np.searchsorted([p.start for p in self.parts], x, side="right") - 1, 0, None)
        for i in np.unique(which):
            s = np.nonzero(which == i)[0]
            if i or not self._tx:
                out[s] = self._read(self.parts[i], x[s], y[s], z[s])
                continue
            way, wide = x[s] - self.x0, isinstance(self.parts[0].basis, _Wide)
            zone = np.where(way < self._close, 0, np.where(way < self._mixed, 1, 2))
            for j in np.unique(zone):
                t = s[zone == j]
                if j == 0:
                    out[t] = self._images(x[t], y[t], z[t]) if wide else self._rays(x[t], y[t], z[t])
                elif j == 1:
                    out[t] = self._read(self._keep_share(), x[t], y[t], z[t]) + self._rays(x[t], y[t], z[t], True)
                else:
                    out[t] = self._read(self.parts[0], x[t], y[t], z[t])
        return out.reshape(shape + (2,))

    def _keep_share(self):
        """The first part with the modes that rays do not replace."""
        p = self.parts[0]
        return dataclasses.replace(p, state=p.state * self._share(np.sqrt(np.maximum(p.ops[0].real, 0.0))))

    def _read(self, p, x, y, z):
        k, out = self.k, np.zeros((len(x), 2), complex)
        if p.inside is not None:
            return self._read_crossing(p, x, y, z)
        d = x - p.start
        yz, iy = np.unique(np.c_[y, z], axis=0, return_inverse=True)
        ux, ix = np.unique(d, return_inverse=True)
        iy, ix = iy.ravel(), ix.ravel()
        if isinstance(p.basis, _Wide):
            for q, S in p.state.items():
                Y, Z = p.ops[q]
                beta = _beta(k, Y, Z)
                col = "hv".index(q)
                if len(ux) <= 4 * len(yz):                              # pictures across, or few distances
                    A, B = Y.values(yz[:, 0] + p.basis.a / 2), Z.values(yz[:, 1])
                    order = np.argsort(ix, kind="stable")
                    cuts = np.r_[0, np.cumsum(np.bincount(ix, minlength=len(ux)))]
                    for j, u in enumerate(ux):
                        sel = order[cuts[j]:cuts[j + 1]]
                        C = S * np.exp(-1j * beta * u)
                        out[sel, col] = np.einsum("pm,pm->p", A[iy[sel]] @ C, B[iy[sel]])
                else:
                    for j in range(len(yz)):
                        sel = np.nonzero(iy == j)[0]
                        w = np.outer(Y.values(yz[j, 0] + p.basis.a / 2)[0], Z.values(yz[j, 1])[0]) * S
                        out[sel, col] = _sum_modes(w.ravel(), beta.ravel(), d[sel])
            return out
        lam, V, _ = p.ops
        beta, n = _root(k * k - lam), p.basis.n
        Pv = p.basis.v.values(yz[:, 0], yz[:, 1])[:, :n] @ V[:n]
        Ph = p.basis.h.values(yz[:, 0], yz[:, 1])[:, :n] @ V[n:]
        for j in range(0, len(ux), 256):
            block = slice(j, j + 256)
            A = p.state[:, None] * np.exp(-1j * beta[:, None] * ux[block])
            sel = np.nonzero((ix >= j) & (ix < j + 256))[0]
            if len(yz) * A.shape[1] <= 4 * len(sel) + 1024:
                out[sel, 1], out[sel, 0] = (Pv @ A)[iy[sel], ix[sel] - j], (Ph @ A)[iy[sel], ix[sel] - j]
            else:
                for m in range(0, len(sel), 4096):
                    t = sel[m:m + 4096]
                    a = A[:, ix[t] - j]
                    out[t, 1], out[t, 0] = np.einsum("pm,mp->p", Pv[iy[t]], a), np.einsum("pm,mp->p", Ph[iy[t]], a)
        return out

    def _read_crossing(self, p, x, y, z):
        k, a, c = self.k, p.basis.a, p.piece.width
        out = np.zeros((len(x), 2), complex)
        u, v = x - p.start, y + a / 2
        inside = (v >= 0) & (v <= a) & (z >= 0) & (z <= p.basis.b)

        def ramp(q, t, d):
            return np.exp(-1j * q * (d - t)) * (1 - np.exp(-2j * q * t)) / (1 - np.exp(-2j * q * d))
        for q, (res, Z) in p.inside.items():
            up = Z.values(z)
            m, n = np.arange(1, len(res["total"]) + 1), np.arange(1, len(res["left"]) + 1)
            sy, sx = np.sin(np.pi / a * np.outer(v, m)), np.sin(np.pi / c * np.outer(u, n))
            for j in np.nonzero(np.abs(res["total"]).max(0) > 0)[0]:
                kn = _plane(k, Z.lam[j])
                km, gn = _root(kn ** 2 - (np.pi * m / a) ** 2), _root(kn ** 2 - (np.pi * n / c) ** 2)
                E = np.sum(sy * (res["total"][:, j] * ramp(km, c - u[:, None], c) + res["ahead"][:, j] * ramp(km, u[:, None], c)), 1)
                E += np.sum(sx * (res["right"][:, j] * ramp(gn, a - v[:, None], a) + res["left"][:, j] * ramp(gn, v[:, None], a)), 1)
                out[:, "hv".index(q)] += E * up[:, j] * math.sqrt(2 / a)
        return np.where(inside[:, None], out, 0.0)

    def gain(self, x, y=0.0, z=1.5, pol="v"):
        """Complex gain at points; ``20 log10|gain|`` is the path gain in dB."""
        g, d = self.at(x, y, z), _direction(pol)
        return g[..., 0] * d[0] + g[..., 1] * d[1]

    def loss(self, x, y=0.0, z=1.5, pol="v"):
        """Path loss (dB) at points, with the interference of all guided waves, but without what uneven walls scatter."""
        with np.errstate(divide="ignore"):
            return -20 * np.log10(np.abs(self.gain(x, y, z, pol)))

    def scattered(self, x, y=0.0, z=1.5, pol="v"):
        """Mean power gain at points of what uneven walls scatter (:mod:`propagon.underground.scatter`); zero if no wall has a
        ``length`` of its bumps. ``pol`` can also be ``"x"``: an antenna along the tunnel."""
        if not self._stray:
            return np.zeros(np.broadcast_shapes(*(np.shape(v) for v in (x, y, z))))
        return self.scatter.gain(x, y, z, (1.0, 0.0, 0.0) if isinstance(pol, str) and pol == "x" else (0.0, *_direction(pol)))

    def response(self, offsets, x, y=0.0, z=1.5, pol="v"):
        """Complex gain ``(..., F)`` at points for the frequencies ``fc + offsets`` (Hz), as a wideband signal sees the tunnel.
        The modes keep their pictures over the band and only their speeds and losses change: good for bands of a few percent
        of the carrier. The part of the walls in this is taken from their values around the carrier."""
        return np.stack([self._shifted(float(d), float(np.max(x))).gain(x, y, z, pol) for d in np.atleast_1d(offsets)], -1)

    def delays(self, x, y=0.0, z=1.5, pol="v", bandwidth: float = 100e6, longest: float = 1e-6, scatter: bool = True):
        """How the power of a pulse of this ``bandwidth`` (Hz) spreads over the delay: ``(delay in s, power (..., D))``. Zero
        is the straight way from the antenna; ``longest``: delays beyond this one fold back. ``scatter``: with what uneven walls scatter."""
        n = int(np.ceil(bandwidth * longest / 2)) * 2
        f = (np.arange(n) - n // 2) * bandwidth / n
        H = self.response(f, x, y, z, pol)
        t0 = (np.asarray(x, float) - (self.x0 if self._from is None else 0.0)) / _C
        H = H * np.exp(2j * np.pi * f * np.asarray(t0)[..., None]) * np.hanning(n + 1)[:n]
        lead = n // 8                                                  # what the window smears to before zero
        p = np.abs(np.roll(np.fft.ifft(np.fft.ifftshift(H, -1), axis=-1), lead, -1)) ** 2
        if scatter and self._stray:
            d = _direction(pol)
            s = np.roll(self.scatter.echoes(x, y, z, (0.0, *d), _C / bandwidth, n), lead, -1)
            p = p + s / 4 + (np.roll(s, 1, -1) + np.roll(s, -1, -1)) / 16      # a pulse with the same window
        return (np.arange(n) - lead) / bandwidth, p

    def delay_spread(self, x, y=0.0, z=1.5, pol="v", bandwidth: float = 100e6, longest: float = 1e-6, floor: float = 30.0, scatter: bool = True):
        """RMS delay spread (s) of what lies less than ``floor`` dB under the strongest delay."""
        t, p = self.delays(x, y, z, pol, bandwidth, longest, scatter)
        p = np.where(p >= p.max(-1, keepdims=True) * 10 ** (-floor / 10), p, 0.0)
        p = p / p.sum(-1, keepdims=True)
        m = (p * t).sum(-1, keepdims=True)
        return np.sqrt((p * (t - m) ** 2).sum(-1))

    def mean_loss(self, x, y=0.0, z=1.5, pol="v", window: float = 10.0, points: int = 41, scatter: bool = True):
        """Path loss (dB) of the mean power over ``window`` metres along the tunnel, with what uneven walls ``scatter``."""
        x, y, z = np.broadcast_arrays(np.asarray(x, float), y, z)
        end = self.parts[-1].end
        t = np.linspace(-0.5, 0.5, points) * window
        xs = np.clip(x[..., None] + t, self.x0 + 0.5, end if math.isfinite(end) else np.inf)
        p = np.abs(self.gain(xs, y[..., None], z[..., None], pol)) ** 2
        if scatter:
            p = p + self.scattered(xs, y[..., None], z[..., None], pol)
        with np.errstate(divide="ignore"):
            return -10 * np.log10(p.mean(-1))

    def reach(self, allowed: float, y=0.0, z=1.5, pol="v", covered: float = 0.95, window: float = 20.0, farthest: float = 5000.0) -> float:
        """How far (m) from the antenna a link works that can lose ``allowed`` dB: up to there at least the share ``covered``
        of the places in every ``window`` metres of the way loses less. Ends at the end of the line or at ``farthest``. What
        uneven walls scatter adds to the guided waves with random phases."""
        end = min(self.parts[-1].end, self.x0 + farthest)
        d, start = np.linspace(0, 1, 81)[1:], self.x0
        rng = np.random.default_rng(1)
        noise = (rng.normal(size=(20, len(d))) + 1j * rng.normal(size=(20, len(d)))) / math.sqrt(2) if self._stray else 0.0
        while start < end - 1e-9:
            stop = min(start + window, end)
            at = np.maximum(start + (stop - start) * d, self.x0 + 0.1)
            good = np.abs(self.gain(at, y, z, pol) + noise * np.sqrt(self.scattered(at, y, z, pol))) ** 2 >= 10 ** (-allowed / 10)
            if good.mean() < covered:
                return start - self.x0
            start = stop
        return float(end - self.x0)

    @property
    def near(self) -> float:
        """Distance (m) from which waves steeper than the highest mode followed have lost 15 dB on the walls, for the first
        piece. Zero if it is straight and without boxes: there its images in the walls, or rays, serve close to the antenna."""
        p = self.parts[0]
        s = p.piece.section
        if self._tx:
            return 0.0
        if isinstance(p.basis, _Wide):
            sine = min(p.basis.size[0] * np.pi / s.width, p.basis.size[1] * np.pi / s.height) / self.k
        else:
            sine = p.basis.v.kt[p.basis.n - 1] / self.k
        return 0.0 if sine >= 0.95 else self.line._faded(p.piece, self.fc, sine)


@functools.lru_cache(maxsize=32)
def _billiard(shape, y0, z0, bounces):
    return Billiard(shape, y0, z0, bounces)


def _plane(k, lam):
    """Wavenumber in the plane of the tunnels for one upright mode, never quite free of losses."""
    kn = complex(_root(k * k - lam))
    return complex(kn.real, min(kn.imag, -1e-5 * kn.real))


def _sum_modes(w, beta, d):
    keep = np.abs(w) * np.exp(beta.imag * d.min()) > 1e-9 * np.max(np.abs(w) * np.exp(beta.imag * d.min()) + 1e-300)
    w, beta = w[keep], beta[keep]
    out = np.empty(len(d), complex)
    step = max(1, 4_000_000 // max(len(w), 1))
    for i in range(0, len(d), step):
        out[i:i + step] = np.exp(-1j * np.outer(d[i:i + step], beta)) @ w
    return out


def attenuation(shape: Shape, fc: float, walls="concrete", pol="v", floor=None, rough=None, radius=math.inf, count: int = 1, modes: int = 120):
    """Loss in dB per metre far from the antenna in a tunnel of one ``shape`` (see :class:`Line`)."""
    return Line([Piece(1.0, shape, radius=radius)], walls, floor, rough, modes).attenuation(fc, pol, count)


@functools.lru_cache(maxsize=64)
def _wide_modes(shape, across, up):
    return _Wide(shape, across, up)


def _wide(s, fc, near, line, piece):
    """Enough sines for the field at ``near`` m: steeper waves have lost 35 dB on the walls, or have the size of the wave itself."""
    k = 2 * np.pi * fc / _C
    out = []
    curve = {0: piece.radius, 1: piece.climb}
    for i, size in enumerate((s.width, s.height)):
        m = np.arange(1, int(k * size / np.pi) + 1)
        sine = m * np.pi / (k * size)
        loss = 8.686 * 2 * line._weakest(piece, fc, sine) * sine ** 2 / size * near / np.sqrt(np.maximum(1 - sine ** 2, 1e-3))
        far = np.nonzero(loss > 35)[0]
        n = int(far[0]) + 1 if len(far) else len(m) + 4
        if math.isfinite(curve[i]):                                    # waves that creep along the outer wall are steeper
            n = max(n, int(1.5 * k * size / np.pi * math.sqrt(2 * size / abs(curve[i]))) + 12)
        out.append(int(np.clip(n, 12, 900)))
    return _wide_modes(s, *out)


def _direction(pol):
    if isinstance(pol, str):
        if pol not in ("v", "h"):
            raise ValueError("pol must be 'v', 'h' or (across, up)")
        return (0.0, 1.0) if pol == "v" else (1.0, 0.0)
    d = np.asarray(pol, float)
    return tuple(d / np.linalg.norm(d))
