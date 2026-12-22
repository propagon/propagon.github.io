"""Radio propagation in straight tunnels, mines and corridors.

Above its cut-off a tunnel guides waves far beyond the range of free space.
Two views of the same physics, for a rectangular cross-section:

* rays: every wall reflection is an image of the transmitter
  (:meth:`Tunnel.trace`), good at all distances, with delays and angles;
* modes: far away only the least attenuated modes survive
  (:meth:`Tunnel.mode_attenuation`), which gives the loss per metre.

A mode is a set of plane waves that hit the walls at fixed grazing angles.
Its attenuation is the reflection loss at that angle times the number of
reflections per metre, so both views use the same Fresnel coefficients and
agree without fitted constants. Walls may be rough: the specular reflection
then drops by the Rayleigh factor ``exp(-2 (k s sin psi)^2)`` for a height
deviation ``s``; the scattered power is not followed.

Curves, junctions, vehicles in the tunnel and arched cross-sections are not
covered: use the rectangle of equal area for an arch, and the ray tracer
(:mod:`propagon.raytrace`) for other shapes."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .materials import get_material

__all__ = ["Tunnel", "TunnelRays"]

_C = 299792458.0


def _reflection(eps, sin_psi, along_wall):
    """Fresnel coefficient at grazing angle psi; field along the wall
    (perpendicular polarisation) or across it (parallel polarisation)."""
    r = np.sqrt(eps - 1 + sin_psi ** 2)
    n = sin_psi if along_wall else eps * sin_psi
    return (n - r) / (n + r)


@dataclass
class TunnelRays:
    """Rays to ``N`` receivers: complex ``gain`` (N, R) between isotropic
    antennas (carrier phase included), ``delay`` [s] (N, R), unit ``departure``
    and ``arrival`` directions (N, R, 3; arrival points back to the source) and
    the number of ``reflections`` (R, 2) on the side walls and floor/ceiling."""

    gain: np.ndarray
    delay: np.ndarray
    departure: np.ndarray
    arrival: np.ndarray
    reflections: np.ndarray
    fc: float

    def loss(self, coherent: bool = True) -> np.ndarray:
        """Path loss [dB]: with the interference of the rays, or their power sum."""
        p = np.abs(self.gain.sum(1)) ** 2 if coherent else (np.abs(self.gain) ** 2).sum(1)
        return -10 * np.log10(p)

    def delay_spread(self) -> np.ndarray:
        """RMS delay spread [s]."""
        p = np.abs(self.gain) ** 2
        p = p / p.sum(1, keepdims=True)
        m = (p * self.delay).sum(1, keepdims=True)
        return np.sqrt((p * (self.delay - m) ** 2).sum(1))

    def doppler(self, velocity) -> np.ndarray:
        """Doppler shift [Hz] of every ray (N, R) for a receiver velocity [m/s]."""
        return self.arrival @ np.asarray(velocity, float) * self.fc / _C

    def frequency_response(self, offsets) -> np.ndarray:
        """Response (N, F) at frequency ``offsets`` [Hz] from the carrier."""
        ph = np.exp(-2j * np.pi * self.delay[..., None] * np.asarray(offsets, float))
        return np.einsum("nr,nrf->nf", self.gain, ph)


@dataclass
class Tunnel:
    """A straight rectangular tunnel along x: ``width`` along y (centred on
    0), ``height`` along z (floor at 0), walls and floor/ceiling of a material
    name or a complex relative permittivity (negative imaginary part = loss),
    ``roughness`` [m] standard deviation of the wall surface."""

    width: float
    height: float
    walls: object = "concrete"
    floor: object = None
    roughness: float = 0.0

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0 or self.roughness < 0:
            raise ValueError("width and height must be positive, roughness not negative")
        if self.floor is None:
            self.floor = self.walls

    def _eps(self, m, fc):
        if isinstance(m, (int, float, complex)):
            e = complex(m)
        else:
            e = complex(get_material(m).permittivity(fc))
        return complex(e.real, -abs(e.imag))

    def _wall(self, fc, sin_psi, side, pol):
        """Reflection coefficient of the side walls or of floor and ceiling."""
        eps = self._eps(self.walls if side else self.floor, fc)
        r = _reflection(eps, sin_psi, along_wall=(pol == "v") == side)
        return r * np.exp(-2 * (2 * np.pi * fc / _C * self.roughness * sin_psi) ** 2)

    def mode_attenuation(self, fc: float, m: int = 1, n: int = 1, pol: str = "v") -> float:
        """Attenuation [dB/m] of the mode with ``m`` half waves across the
        width and ``n`` across the height. For a horizontal field, smooth
        walls and small angles this is the known
        ``4.343 lambda^2 (m^2 e1/(a^3 sqrt(e1-1)) + n^2/(b^3 sqrt(e2-1)))``."""
        if pol not in ("h", "v"):
            raise ValueError("pol must be 'h' or 'v'")
        lam = _C / fc
        sy, sz = m * lam / (2 * self.width), n * lam / (2 * self.height)
        if sy ** 2 + sz ** 2 >= 1:
            return math.inf                              # below cut-off
        cx = math.sqrt(1 - sy ** 2 - sz ** 2)
        out = 0.0
        for s, size, side in ((sy, self.width, True), (sz, self.height, False)):
            out -= 20 * math.log10(abs(self._wall(fc, s, side, pol))) * s / (cx * size)
        return out

    def cutoff(self) -> float:
        """Frequency [Hz] below which no mode propagates."""
        return _C / 2 * math.hypot(1 / self.width, 1 / self.height)

    def _orders(self, tx, rx, fc, pol, floor_db):
        """Reflections on the side walls and on floor and ceiling that are worth following."""
        far = max(float(np.max(np.abs(rx[:, 0] - tx[0]))), self.width, self.height)

        def enough(size, side):
            n = np.arange(1, 401)
            s = n * size / np.hypot(n * size, far)
            db = -20 * n * np.log10(np.maximum(np.abs(self._wall(fc, s, side, pol)), 1e-12)) - 20 * np.log10(np.sqrt(1 - s ** 2))
            hit = np.nonzero(db > floor_db)[0]
            return int(n[hit[0]]) if len(hit) else 400
        return enough(self.width, True), enough(self.height, False)

    def trace(self, tx, rx, fc: float, pol: str = "v", max_reflections=None,
              floor_db: float = 80.0) -> TunnelRays:
        """All rays from ``tx`` (3,) to ``rx`` (N, 3) with up to
        ``max_reflections`` on each pair of walls (a number, or one for the side
        walls and one for floor and ceiling). By default enough are taken
        for the rays left out to lie ``floor_db`` below the direct one at the
        largest distance. ``pol`` is the field direction, ``"v"`` or ``"h"``."""
        if pol not in ("h", "v"):
            raise ValueError("pol must be 'h' or 'v'")
        tx, rx = np.asarray(tx, float), np.atleast_2d(np.asarray(rx, float))
        a, b = self.width, self.height
        for q in (tx[None], rx):
            if np.any(np.abs(q[:, 1]) >= a / 2) or np.any(q[:, 2] <= 0) or np.any(q[:, 2] >= b):
                raise ValueError("terminals must be inside the tunnel")
        M, K = (self._orders(tx, rx, fc, pol, floor_db) if max_reflections is None
                else np.broadcast_to(np.asarray(max_reflections, int), 2))
        m, k = (v.ravel() for v in np.meshgrid(np.arange(-M, M + 1), np.arange(-K, K + 1), indexing="ij"))
        # unfolded coordinates: odd images are mirrored
        y0, z0 = tx[1] + a / 2, tx[2]
        iy = np.where(m % 2 == 0, m * a + y0, (m + 1) * a - y0) - a / 2
        iz = np.where(k % 2 == 0, k * b + z0, (k + 1) * b - z0)
        d = np.stack(np.broadcast_arrays(rx[:, :1] - tx[0], rx[:, 1:2] - iy, rx[:, 2:3] - iz), -1)
        r = np.linalg.norm(d, axis=-1)
        u = d / r[..., None]
        R = (self._wall(fc, np.abs(u[..., 1]), True, pol) ** np.abs(m)
             * self._wall(fc, np.abs(u[..., 2]), False, pol) ** np.abs(k))
        g = _C / fc / (4 * np.pi * r) * R * np.exp(-2j * np.pi * fc / _C * r)
        dep = u * np.stack([np.ones(len(m)), np.where(m % 2 == 0, 1, -1), np.where(k % 2 == 0, 1, -1)], -1)
        return TunnelRays(g, r / _C, dep, -u, np.c_[np.abs(m), np.abs(k)], float(fc))

    def loss(self, tx, rx, fc: float, pol: str = "v", coherent: bool = True, **kw) -> np.ndarray:
        """Path loss [dB] between isotropic antennas (see :meth:`trace`)."""
        rx = np.atleast_2d(np.asarray(rx, float))
        if kw.get("max_reflections") is None:
            kw["max_reflections"] = self._orders(np.asarray(tx, float), rx, fc, pol, kw.get("floor_db", 80.0))
        M, K = np.broadcast_to(np.asarray(kw["max_reflections"], int), 2)
        step = max(1, 1_000_000 // ((2 * M + 1) * (2 * K + 1)))         # receivers at a time, to limit memory
        return np.concatenate([self.trace(tx, rx[i:i + step], fc, pol, **kw).loss(coherent)
                               for i in range(0, len(rx), step)])
