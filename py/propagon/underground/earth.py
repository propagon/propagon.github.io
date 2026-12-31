"""Radio and magnetic fields through soil and rock, exact for flat layers.

::

    from propagon import underground as ug

    field = ug.Earth([(ug.soil(moisture=0.2), 0.6), (ug.soil(moisture=0.3), None)])       # from the top down, under air
    field.loss(868e6, tx=(0, 0, -0.4), rx=(50, 0, 2.0))       # a sensor 40 cm deep to a mast of 2 m, 50 m away

    rock = ug.Earth([(ug.ohmic(10, 0.01), None)])             # permittivity 10, 0.01 S/m
    E, H = rock.field(1e3, (0, 0, -200), [[0, 0, 0]], magnetic=(0, 0, 1))       # a loop 200 m deep, seen on the surface

Source and receiver may be in any layer, or in the air. The field of a short wire (``electric``, A m) or a small loop
(``magnetic``, A m2) is the direct wave plus an integral over plane waves that pass and reflect at all layers (Sommerfeld).
It holds at every distance and frequency, from the induction field of a rescue beacon at 1 kHz to a sensor at 5 GHz,
with the wave that leaves the soil and runs along the surface. ``z`` is the height over the surface, negative under ground.
``exp(+j w t)``: losses are a negative imaginary part of the permittivity.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

__all__ = ["Earth", "Loop", "EPS0", "MU0"]

_C = 299792458.0
MU0 = 4e-7 * math.pi
EPS0 = 1 / (MU0 * _C ** 2)


def _root(z):
    r = np.sqrt(np.asarray(z, complex))
    return np.where(r.imag > 0, -r, r)


def _free(k, eps, w, D, p, magnetic):
    """Exact field at offsets ``D (n, 3)`` of a short electric current ``p`` or a magnetic one, in endless material."""
    R = np.linalg.norm(D, axis=1)
    n, x = D / R[:, None], 1 / (k * R)
    g = np.exp(-1j * k * R) / (4 * np.pi * R)
    near = -1j * k * ((g * (1 - 1j * x - x * x))[:, None] * p + (g * (-1 + 3j * x + 3 * x * x) * (n @ p))[:, None] * n)
    turn = (1j * k * g * (1 - 1j * x))[:, None] * np.cross(p, n)
    if magnetic:                                                       # duality: E -> H, H -> -E, mu <-> eps
        return -turn, near * w * EPS0 * eps / k
    return near * w * MU0 / k, turn


@dataclasses.dataclass(frozen=True)
class Loop:
    """A coil: ``radius`` (m), ``turns``, resistance of its wire (ohm, by default copper of ``wire`` m diameter with the skin
    effect), standing at ``position`` with its axis along ``axis``."""

    position: tuple
    radius: float
    turns: int = 1
    axis: tuple = (0, 0, 1)
    wire: float = 1e-3
    resistance: float | None = None

    @property
    def area(self):
        """Area of all turns together (m2)."""
        return math.pi * self.radius ** 2 * self.turns

    @property
    def henry(self):
        """Inductance of a round bundle of all turns."""
        bundle = self.wire / 2 * max(1.0, math.sqrt(self.turns / 0.7))
        return MU0 * self.turns ** 2 * self.radius * (math.log(8 * self.radius / bundle) - 2 + 0.25 / self.turns)

    def ohms(self, fc):
        """Resistance of the wire at ``fc``: direct current, or the skin of the wire when it is thinner. Turns are taken
        as far enough apart not to disturb each other. For what the ground adds see :meth:`Earth.ohms`."""
        if self.resistance is not None:
            return float(self.resistance)
        s = 5.8e7                                                      # copper, S/m
        length, a = 2 * math.pi * self.radius * self.turns, self.wire / 2
        skin = math.sqrt(1 / (math.pi * fc * MU0 * s))
        ring = math.pi * (a ** 2 - max(a - skin, 0.0) ** 2)
        return length / (s * ring)


@dataclasses.dataclass
class Earth:
    """Flat layers under air: ``(material, thickness in m)`` from the surface down, the last with thickness ``None``.
    Materials as in :class:`~propagon.underground.Line`. ``air``: permittivity above the surface; give the first
    rock here when the surface is far away."""

    layers: list
    air: object = 1.0

    def __post_init__(self):
        lay = [(m, t) for m, t in self.layers]
        if not lay or any(t is None or t <= 0 for _, t in lay[:-1]):
            raise ValueError("every layer but the last needs a thickness above zero")
        if lay[-1][1] is not None:
            lay.append((lay[-1][0], None))
        self.layers = lay
        self.depths = np.r_[0.0, np.cumsum([t for _, t in lay[:-1]])]  # of the borders, the surface first

    def permittivity(self, fc: float) -> np.ndarray:
        """Complex relative permittivity of the air and of every layer."""
        from .line import _permittivity
        return np.array([_permittivity(self.air, fc)] + [_permittivity(m, fc) for m, _ in self.layers])

    def layer(self, z: float) -> int:
        """Number of the layer at height ``z``: 0 is the air."""
        return int(np.searchsorted(self.depths, -float(z), side="left")) if z < 0 else 0

    # ---- lines of transmission for one horizontal wavenumber ------------------------------------------
    def _lines(self, kap, w, eps, zs, zo):
        """Voltages and currents at ``zo`` of unit sources at ``zs`` for waves of horizontal wavenumber ``kap``:
        ``out[p][q]`` with ``p`` 0 for upright (TM) and 1 for level (TE) polarization, and ``q`` = Vi, Ii, Vv, Iv.
        In the layer of the source the direct wave is left out."""
        k0 = w / _C
        n = len(eps)
        kz = [_root(k0 * k0 * e - kap * kap) for e in eps]
        top = np.r_[np.inf, -self.depths]                              # height of the upper border of layer i
        bot = np.r_[-self.depths, -np.inf]
        s, o = self.layer(zs), self.layer(zo)
        out = []
        for p in range(2):
            Z = [q / (w * EPS0 * e) if p == 0 else w * MU0 / q for q, e in zip(kz, eps)]
            up, down = [None] * n, [None] * n                          # reflection of the voltage at the upper and lower border
            up[0], down[n - 1] = 0.0, 0.0
            for i in range(1, n):
                r = up[i - 1] * np.exp(-2j * kz[i - 1] * (top[i - 1] - bot[i - 1])) if i > 1 else 0.0
                a = Z[i - 1] * (1 + r) / (1 - r)
                up[i] = (a - Z[i]) / (a + Z[i])
            for i in range(n - 2, -1, -1):
                r = down[i + 1] * np.exp(-2j * kz[i + 1] * (top[i + 1] - bot[i + 1])) if i < n - 2 else 0.0
                a = Z[i + 1] * (1 + r) / (1 - r)
                down[i] = (a - Z[i]) / (a + Z[i])
            q = kz[s]
            a, b = top[s] - zs, zs - bot[s]
            ea = np.exp(-1j * q * a) if np.isfinite(a) else 0.0
            eb = np.exp(-1j * q * b) if np.isfinite(b) else 0.0
            back = 1 - up[s] * down[s] * (ea * eb) ** 2
            res = []
            for first, sign in ((Z[s] / 2, 1.0), (0.5, -1.0)):         # a current source, a voltage source
                pu, pd = first, sign * first
                A = down[s] * (pd * eb + up[s] * pu * ea * ea * eb) / back         # wave going up, at the lower border
                B = up[s] * (pu * ea + down[s] * pd * eb * eb * ea) / back         # wave going down, at the upper border
                if o == s:
                    u = A * np.exp(-1j * q * (zo - bot[s])) if np.isfinite(b) else 0.0
                    d = B * np.exp(-1j * q * (top[s] - zo)) if np.isfinite(a) else 0.0
                    res += [u + d, (u - d) / Z[s]]
                    continue
                if o < s:                                              # further up
                    V = pu * ea + (A * np.exp(-1j * q * (a + b)) if np.isfinite(b) else 0.0) + B
                    for i in range(s - 1, o - 1, -1):
                        t = top[i] - bot[i]
                        r = up[i] * np.exp(-2j * kz[i] * t) if np.isfinite(t) else 0.0
                        if i > o:
                            V = V * (1 + up[i]) * np.exp(-1j * kz[i] * t) / (1 + r)
                        else:
                            h = zo - bot[i]
                            u = np.exp(-1j * kz[i] * h) / (1 + r)
                            d = up[i] * np.exp(-1j * kz[i] * (2 * t - h)) / (1 + r) if np.isfinite(t) else 0.0
                            res += [V * (u + d), V * (u - d) / Z[i]]
                else:
                    V = pd * eb + (B * np.exp(-1j * q * (a + b)) if np.isfinite(a) else 0.0) + A
                    for i in range(s + 1, o + 1):
                        t = top[i] - bot[i]
                        r = down[i] * np.exp(-2j * kz[i] * t) if np.isfinite(t) else 0.0
                        if i < o:
                            V = V * (1 + down[i]) * np.exp(-1j * kz[i] * t) / (1 + r)
                        else:
                            h = top[i] - zo
                            d = np.exp(-1j * kz[i] * h) / (1 + r)
                            u = down[i] * np.exp(-1j * kz[i] * (2 * t - h)) / (1 + r) if np.isfinite(t) else 0.0
                            res += [V * (u + d), V * (u - d) / Z[i]]
            out.append(res)
        return out

    def _way(self, k0, eps, far, s, way=()):
        """Nodes and weights through the plane of horizontal wavenumbers: just above all waves that graze a border.
        ``way``: layer and thickness of all that the wave passes; the integral stops where they have damped it."""
        kmax = float(np.max(np.abs(np.sqrt(eps)))) * k0
        end = math.hypot(kmax, 42.0 / s)
        if way:
            low, high = 0.0, end
            for _ in range(40):
                mid = (low + high) / 2
                gone = sum(-float(_root(k0 * k0 * eps[i] - mid * mid).imag) * t for i, t in way)
                low, high = (mid, high) if gone < 42 and mid < end else (low, mid)
            end = max(high, 1.05 * k0)
        end += 3 / max(far, s)
        lift = min(1.5 / max(far, 1e-9), 0.3 * end)
        step = min(1.6 * math.pi / (far + s), end / 24)
        n = int(np.ceil(end / step))
        # finer where the waves turn: around the wavenumbers of the layers
        edge = np.linspace(0, end, n + 1)
        for q in np.unique(np.round(np.sqrt(eps).real, 9)) * k0:
            fine = min(max(lift, 1e-3 * q), q) * np.r_[0.0, 0.5 * 1.7 ** np.arange(45)]
            fine = fine[fine < 4 * step]
            edge = np.r_[edge, q + fine, q - fine]
        edge = np.unique(np.clip(edge, 0, end))
        edge = edge[np.r_[True, np.diff(edge) > 1e-12 * end]]
        z = edge + 1j * lift * np.minimum(edge / min(0.5 * k0 + 0.1 * lift, end / 4), 1.0)
        x, wx = np.polynomial.legendre.leggauss(8)
        d = np.diff(z)[:, None]
        return (z[:-1, None] + d * (x + 1) / 2).ravel(), (d * wx / 2).ravel()

    def field(self, fc: float, source, points, electric=(0, 0, 0), magnetic=(0, 0, 0), loop: float = 0.0):
        """Electric (V/m) and magnetic (A/m) field ``(n, 3)`` at ``points`` of a short wire with current times length
        ``electric`` (A m) and a small loop with current times area ``magnetic`` (A m2) at ``source``. ``loop``: radius in m of
        a level loop that is not small; only for points outside the layer of the source or below and above its plane."""
        src, pts = np.asarray(source, float), np.atleast_2d(np.asarray(points, float))
        p, m = np.asarray(electric, complex), np.asarray(magnetic, complex)
        w, eps = 2 * math.pi * fc, self.permittivity(fc)
        k0 = w / _C
        M = 1j * w * MU0 * m                                           # as a magnetic current
        D = pts - src
        rho = np.hypot(D[:, 0], D[:, 1])
        c, sn = np.where(rho > 1e-12, D[:, 0] / np.maximum(rho, 1e-300), 1.0), np.where(rho > 1e-12, D[:, 1] / np.maximum(rho, 1e-300), 0.0)
        E, H = np.zeros((len(pts), 3), complex), np.zeros((len(pts), 3), complex)
        s = self.layer(src[2])
        for z in np.unique(pts[:, 2]):
            sel = np.nonzero(pts[:, 2] == z)[0]
            o = self.layer(z)
            if o == s:                                                 # the waves that come back from the nearest borders
                gaps = [(self.depths[i] + z) + (self.depths[i] + src[2]) if below else -(self.depths[i] + z) - (self.depths[i] + src[2])
                        for i, below in ((s, True), (s - 1, False)) if 0 <= i < len(self.depths)]
                gap = min(gaps) if gaps else math.inf
            else:
                gap = abs(z - src[2])
            if not gap > 0:
                raise ValueError("source and point must not both lie on a border")
            left = sel[np.argsort(rho[sel])]
            while len(left) and math.isfinite(gap):                    # distances within a factor of three share a path
                far = rho[left[-1]]
                part = left[rho[left] >= far / 3] if far > 3 * gap else left
                left = left[:len(left) - len(part)]
                e, h = self._integrate(w, k0, eps, src[2], z, rho[part], c[part], sn[part], p, M, gap, loop)
                E[part] += e
                H[part] += h
            if o == s:
                k = complex(k0 * _root(eps[s]))
                if loop and np.any(m):
                    raise ValueError("a wide loop needs points outside its layer")
                for q, mag in ((p, False), (M, True)):
                    if np.any(q):
                        e, h = _free(k, eps[s], w, D[sel], q, mag)
                        E[sel] += e
                        H[sel] += h
        return E, H

    def _integrate(self, w, k0, eps, zs, zo, rho, c, sn, p, M, gap, loop):
        from ..fullwave.ground import bessel_j012
        s, o = self.layer(zs), self.layer(zo)
        way = []
        if s != o:
            top, bot = np.r_[np.inf, -self.depths], np.r_[-self.depths, -np.inf]
            way = [(i, min(top[i], max(zs, zo)) - max(bot[i], min(zs, zo))) for i in range(min(s, o), max(s, o) + 1)]
        kap, W = self._way(k0, eps, float(rho.max()), gap, way)
        (Vie, Iie, Vve, Ive), (Vih, Iih, Vvh, Ivh) = self._lines(kap, w, eps, zs, zo)
        W = W * kap / (2 * np.pi)
        ko, ks, km = kap / (w * EPS0 * eps[o]), kap / (w * EPS0 * eps[s]), kap / (w * MU0)
        pr, pf, pz = p[0] * c + p[1] * sn, -p[0] * sn + p[1] * c, p[2]
        Mr, Mf, Mz = M[0] * c + M[1] * sn, -M[0] * sn + M[1] * c, M[2]
        out = np.zeros((6, len(rho)), complex)                         # E and H along r, f, z
        block = max(1, 300_000 // len(rho))
        for a in range(0, len(kap), block):
            i = slice(a, a + block)
            J0, J1, J2 = bessel_j012(np.outer(rho, kap[i]))
            minus, plus, one = (J0 - J2) / 2, (J0 + J2) / 2, -1j * J1
            cut = lambda f: (f * W)[i]                                 # noqa: E731
            if np.any(p[:2]):
                out[0] -= pr * (minus @ cut(Vie) + plus @ cut(Vih))
                out[1] -= pf * (plus @ cut(Vie) + minus @ cut(Vih))
                out[2] += pr * (one @ cut(ko * Iie))
                out[3] += pf * (minus @ cut(Iih) + plus @ cut(Iie))
                out[4] -= pr * (plus @ cut(Iih) + minus @ cut(Iie))
                out[5] -= pf * (one @ cut(km * Vih))
            if p[2] != 0:
                out[0] += pz * (one @ cut(Vve * ks))
                out[2] -= pz * (J0 @ cut(ko * Ive * ks))
                out[4] += pz * (one @ cut(Ive * ks))
            if np.any(M[:2]):
                out[0] -= Mf * (minus @ cut(Vve) + plus @ cut(Vvh))
                out[1] += Mr * (plus @ cut(Vve) + minus @ cut(Vvh))
                out[2] += Mf * (one @ cut(ko * Ive))
                out[3] -= Mr * (minus @ cut(Ivh) + plus @ cut(Ive))
                out[4] -= Mf * (plus @ cut(Ivh) + minus @ cut(Ive))
                out[5] += Mr * (one @ cut(km * Vvh))
            if M[2] != 0:
                wide = 1.0
                if loop:
                    x = kap * loop
                    wide = 2 * bessel_j012(x)[1] / x
                out[1] -= Mz * (one @ cut(wide * Vih * km))
                out[3] += Mz * (one @ cut(wide * Iih * km))
                out[5] -= Mz * (J0 @ cut(wide * Vih * km * km))
        er, ef, ez, hr, hf, hz = out
        return np.c_[er * c - ef * sn, er * sn + ef * c, ez], np.c_[hr * c - hf * sn, hr * sn + hf * c, hz]

    # ---- links ------------------------------------------------------------------------------------------
    def gain(self, fc: float, tx, rx, tx_axis=(0, 0, 1), rx_axis=(0, 0, 1)) -> np.ndarray:
        """Complex gain between two short antennas along ``tx_axis`` and ``rx_axis``, one at ``tx`` and one at each ``rx``.

        Each is matched to its own surroundings and counted without the gain of its pattern, thus ``20 log10|gain|`` is
        the path gain between isotropic antennas of the same polarization, as elsewhere in Propagon. In a lossy medium
        "matched" means: to the wave resistance of the medium without its losses. What a real antenna loses by
        warming the soil that touches it comes on top."""
        eps = self.permittivity(fc)
        k0 = 2 * math.pi * fc / _C
        a, b = (np.asarray(v, float) / np.linalg.norm(v) for v in (tx_axis, rx_axis))
        rx = np.atleast_2d(np.asarray(rx, float))
        E, _ = self.field(fc, tx, rx, electric=a)
        ns = math.sqrt(eps[self.layer(tx[2])].real)
        no = np.array([math.sqrt(eps[self.layer(z)].real) for z in rx[:, 2]])
        # |E l|^2 / (4 Rt Rr I^2) with R = w mu n k0 l^2 / 6 pi, without the 1.5 of each pattern
        return E @ b / (k0 * _C * MU0 / (4 * np.pi)) / (2 * k0 * np.sqrt(ns * no)) / -1j

    def loss(self, fc: float, tx, rx, tx_axis=(0, 0, 1), rx_axis=(0, 0, 1)) -> np.ndarray:
        """Path loss (dB) between antennas without gain, see :meth:`gain`."""
        return -20 * np.log10(np.abs(self.gain(fc, tx, rx, tx_axis, rx_axis)))

    def ohms(self, fc: float, coil: Loop) -> float:
        """Resistance of a coil in or over the ground: its wire, and the currents that it drives through soil and rock.
        For a coil much smaller than the skin depth, inside the ground, the second part is ``2/3 (w mu0 N)^2 s a^3``. The
        surface and other layers count for a level coil; for an upright one the ground is taken as endless."""
        from ..fullwave.ground import bessel_j012
        w, eps, z, a = 2 * math.pi * fc, self.permittivity(fc), float(coil.position[2]), coil.radius
        k0, s = w / _C, self.layer(z)
        x, wx = np.polynomial.legendre.leggauss(12)
        ks = complex(k0 * _root(eps[s]))
        edge = np.r_[0.0, np.geomspace(1e-3 * min(abs(ks), 1 / a), 300 / a, 90)]
        d = np.diff(edge)[:, None]
        kap, W = (edge[:-1, None] + d * (x + 1) / 2).ravel(), (d * wx / 2).ravel()
        J = bessel_j012(kap * a)[1].real ** 2
        total = 0.0
        if ks.imag:                                                    # in dry air nothing is lost on the spot
            u = 1j * _root(ks * ks - kap ** 2)
            total = 1j * w * MU0 * math.pi * a * a * np.sum(W * J * (kap / u - 1))
        axis = np.asarray(coil.axis, float) / np.linalg.norm(coil.axis)
        if abs(axis[2]) > 0.999:
            Vih = self._lines(kap, w, eps, z, z)[1][0]                 # comes back from the borders
            total = total + 2 * math.pi * a * a * np.sum(W * J * kap * Vih)
        return coil.ohms(fc) + coil.turns ** 2 * float(np.real(total))

    def coupling(self, fc: float, tx: Loop, rx: Loop) -> complex:
        """Voltage in the coil ``rx`` per ampere in the coil ``tx`` (ohm). A receiving coil is taken as small."""
        axis = np.asarray(tx.axis, float) / np.linalg.norm(tx.axis)
        level = abs(axis[2]) > 0.999 and self.layer(tx.position[2]) != self.layer(rx.position[2])
        _, H = self.field(fc, tx.position, [rx.position], magnetic=axis * tx.area, loop=tx.radius if level else 0.0)
        n = np.asarray(rx.axis, float) / np.linalg.norm(rx.axis)
        return complex(-1j * 2 * math.pi * fc * MU0 * rx.area * (H[0] @ n))

    def coil_loss(self, fc: float, tx: Loop, rx: Loop) -> float:
        """Loss (dB) from the power fed into the coil ``tx`` to the most that the coil ``rx`` can hand on, both tuned to
        ``fc``. See :func:`~propagon.underground.chain_loss` for more than two coils."""
        from .links import chain_loss
        return chain_loss(self, fc, [tx, rx])
