"""Links with blue and green light under water.

* water: absorption and scattering that Petzold measured (1972) off the Bahamas, off California and in San Diego harbour, as used in most later
  work on such links; ``pure sea`` is water without particles. They hold for blue-green light of about 514 to 532 nm;
* one scattering: the phase function of Fournier and Forand (1994) in the form of Fournier and Jonasz (1999), with the refractive index and the
  slope that Mobley, Sundman and Boss (Applied Optics 41, 1035, 2002) fit to Petzold's water;
* many scatterings: photons followed one by one (Monte Carlo). Absorption is a weight on the length of the way, not a lost photon;
* receiver: photons are counted one by one, on-off keying.

Limits: water that is the same everywhere, no walls, seabed or surface within reach of the light, no turbulence, no polarisation, one colour.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

__all__ = ["Water", "WATERS", "phase_function", "LightLink", "surface_transmission", "daylight", "photon_energy"]

C_WATER = 299792458.0 / 1.34


@dataclasses.dataclass(frozen=True)
class Water:
    """``absorption`` and ``scattering`` in 1/m; ``index`` and ``slope`` of the particles for the phase function."""

    absorption: float
    scattering: float
    index: float = 1.10
    slope: float = 3.5835

    @property
    def attenuation(self) -> float:
        return self.absorption + self.scattering


WATERS = {"pure sea": Water(0.0405, 0.0025), "clear ocean": Water(0.114, 0.037), "coastal": Water(0.179, 0.219), "harbour": Water(0.366, 1.824)}


def _water(w) -> Water:
    if isinstance(w, Water):
        return w
    if w not in WATERS:
        raise ValueError(f"unknown water {w!r}: use one of {', '.join(WATERS)} or ocean.Water(...)")
    return WATERS[w]


def phase_function(angle, index: float = 1.10, slope: float = 3.5835):
    """Share of the scattered light per steradian at ``angle`` in radians; 1 over the whole sphere."""
    s2 = np.sin(np.maximum(np.asarray(angle, float), 1e-7) / 2) ** 2
    v, top = (3 - slope) / 2, 4 / (3 * (index - 1) ** 2)
    d = top * s2
    d = np.where(np.abs(d - 1) < 1e-4, 1 + 1e-4, d)
    dv, tv = d ** v, top ** v
    first = (v * (1 - d) - (1 - dv) + (d * (1 - dv) - v * (1 - d)) / s2) / (4 * np.pi * (1 - d) ** 2 * dv)
    return first + (1 - tv) / (16 * np.pi * (top - 1) * tv) * (3 * np.cos(angle) ** 2 - 1)


def _angles(w: Water):
    """Table to draw scattering angles: cumulated share and angle."""
    a = np.concatenate([[0], np.geomspace(1e-7, np.pi, 6000)])
    p = 2 * np.pi * np.sin(a) * phase_function(a, w.index, w.slope)
    c = np.concatenate([[0], np.cumsum((p[1:] + p[:-1]) / 2 * np.diff(a))])
    return c / c[-1], a


def photon_energy(wavelength: float = 520e-9) -> float:
    """Energy of one photon in J."""
    return 6.62607015e-34 * 299792458.0 / wavelength


def daylight(depth, water="clear ocean", sky: float = 1.5):
    """Light from the sky in W/m2 per nm at a ``depth`` in m. ``sky``: at the surface, about 1.5 for green light at noon in full sun. It
    fades with the diffuse attenuation after Kirk (1984), ``K = sqrt(a^2 + 0.256 a b)``, for a sun high in the sky."""
    w = _water(water)
    k = math.sqrt(w.absorption ** 2 + 0.256 * w.absorption * w.scattering)
    return sky * np.exp(-k * np.asarray(depth, float))


def surface_transmission(angle: float = 0.0, wind: float = 5.0, up: bool = True, count: int = 20000, seed=0) -> dict:
    """Light through the waves, ``up`` into the air or down into the water, for a narrow beam at ``angle`` in degrees from the vertical. The
    slopes of the waves are those of Cox and Munk (1954). ``share`` of the power that gets through, and ``spread``: the standard deviation of
    its new direction in degrees, per axis."""
    rng = np.random.default_rng(seed)
    s = rng.normal(0, math.sqrt((0.003 + 5.12e-3 * max(wind, 0)) / 2) if wind > 0 else 0.0, (count, 2))
    n = np.concatenate([-s, np.ones((count, 1))], 1) / np.sqrt(1 + (s ** 2).sum(1, keepdims=True))
    a = math.radians(angle)
    d = np.array([math.sin(a), 0.0, math.cos(a)])
    ratio = 1.34 if up else 1 / 1.34
    cos = n @ d
    seen = np.maximum(cos, 0) / n[:, 2]                                                  # a facet that faces the beam catches more of it
    sin2 = ratio ** 2 * (1 - cos ** 2)
    out = np.sqrt(np.maximum(1 - sin2, 0))
    rs, rp = (ratio * cos - out) / (ratio * cos + out), (cos - ratio * out) / (cos + ratio * out)
    share = np.where((sin2 < 1) & (cos > 0), 1 - (rs ** 2 + rp ** 2) / 2, 0.0) * seen
    v = ratio * d + (out - ratio * cos)[:, None] * n
    w = share / max(share.sum(), 1e-300)
    across = np.degrees(np.arcsin(np.clip(v[:, 1], -1, 1)))
    along = np.degrees(np.arctan2(v[:, 0], v[:, 2]))
    middle = float((w * along).sum())
    spread = tuple(float(np.sqrt((w * v ** 2).sum())) for v in (along - middle, across))
    return dict(share=float(share.sum() / seen.sum()), angle=middle, spread=spread)


class LightLink:
    """A beam of light through water, seen by receivers at one or more ``distances`` in m.

    ``divergence``: half angle of the beam in degrees (even light inside a cone), ``photons``: how many are followed. The photons are followed
    once; aperture, field of view and offset of the receiver can then change without a new run."""

    def __init__(self, water="clear ocean", distances=(10.0,), divergence: float = 0.0, photons: int = 200000, seed=0, scatterings: int = 400):
        self.water, self.distances = _water(water), np.atleast_1d(np.asarray(distances, float))
        if (self.distances <= 0).any() or not 0 <= divergence < 90:
            raise ValueError("distances must be above 0 and the divergence between 0 and 90 degrees")
        self.divergence, self.photons = divergence, int(photons)
        self._hits = self._follow(np.random.default_rng(seed), scatterings)

    def _follow(self, rng, scatterings):
        w, z = self.water, np.sort(self.distances)
        n = self.photons
        table = _angles(w)
        cos = 1 - rng.random(n) * (1 - math.cos(math.radians(self.divergence)))
        turn = rng.random(n) * 2 * np.pi
        sin = np.sqrt(np.maximum(1 - cos ** 2, 0))
        d = np.stack([sin * np.cos(turn), sin * np.sin(turn), cos], 1)
        x, way = np.zeros((n, 3)), np.zeros(n)
        # beyond this length the absorption has taken all but a millionth of what the strongest late light has
        most = z[-1] * 1.5 + 20 / max(w.absorption, 1e-6)
        found = [[] for _ in z]
        for order in range(scatterings + 1):
            step = rng.exponential(1 / w.scattering, len(x)) if w.scattering > 0 else np.full(len(x), most)
            end = x + step[:, None] * d
            for i, zi in enumerate(z):                                                   # photons that cross the plane of a receiver from the front
                hit = np.nonzero((x[:, 2] < zi) & (end[:, 2] >= zi))[0]
                if order and len(hit):                                                   # the light that was never scattered is known exactly
                    along = (zi - x[hit, 2]) / d[hit, 2]
                    at = x[hit, :2] + along[:, None] * d[hit, :2]
                    found[i].append(np.column_stack([at, d[hit], way[hit] + along]))
            x, way = end, way + step
            keep = (way < most) & (x[:, 2] > -z[-1]) & (x[:, 2] < 2 * z[-1])
            x, way, d = x[keep], way[keep], d[keep]
            if not len(x):
                break
            a, turn = np.interp(rng.random(len(x)), *table), rng.random(len(x)) * 2 * np.pi
            s, c = np.sin(a), np.cos(a)
            u, v, q = s * np.cos(turn), s * np.sin(turn), c
            flat = np.sqrt(np.maximum(1 - d[:, 2] ** 2, 1e-24))
            pole = flat < 1e-6
            new = np.stack([(d[:, 0] * d[:, 2] * u - d[:, 1] * v) / flat + d[:, 0] * q, (d[:, 1] * d[:, 2] * u + d[:, 0] * v) / flat + d[:, 1] * q,
                            -flat * u + d[:, 2] * q], 1)
            new[pole] = np.stack([u, v, q * np.sign(d[:, 2])], 1)[pole]
            d = new / np.linalg.norm(new, axis=1, keepdims=True)
        return {float(zi): np.concatenate(f) if f else np.zeros((0, 6)) for zi, f in zip(z, found)}

    def _distance(self, distance):
        z = float(self.distances[-1] if distance is None else distance)
        if z not in self._hits:
            raise ValueError(f"no photons were counted at {z} m: name it in distances")
        return z

    def _direct(self, z, aperture, field_of_view, offset):
        """Share of the light that arrives without a scattering."""
        w, r = self.water, aperture / 2
        spot = z * math.tan(math.radians(self.divergence))
        if spot < 1e-9:
            seen = 1.0 if offset <= r else 0.0
        else:                                                                            # overlap of the disc of the beam and the aperture
            small, big = min(r, spot), max(r, spot)
            if offset >= r + spot:
                area = 0.0
            elif offset <= big - small:
                area = math.pi * small ** 2
            else:
                p = (offset ** 2 + r ** 2 - spot ** 2) / (2 * offset)
                q = offset - p
                area = sum(s ** 2 * math.acos(v / s) - v * math.sqrt(max(s ** 2 - v ** 2, 0)) for v, s in ((p, r), (q, spot)))
            seen = area / (math.pi * spot ** 2)
        if math.degrees(math.atan2(offset, z)) > field_of_view / 2:
            seen = 0.0
        return seen * math.exp(-w.attenuation * z)

    def _seen(self, z, aperture, field_of_view, offset):
        """Weights and delays of the scattered photons in the aperture, and the relative error of their sum. The beam is the same all around, thus a
        photon at any side counts with the part of its circle that the aperture covers. Far away the light is so wide that hardly any photon falls
        into a small aperture. Then photons from a wider ring count, or on the axis the nearest tenth, up to 300, and the way they thin out."""
        h = self._hits[z]
        h = h[h[:, 4] >= math.cos(math.radians(min(field_of_view, 180) / 2)) - 1e-15]
        r, rho, w = aperture / 2, np.hypot(h[:, 0], h[:, 1]), np.exp(-self.water.absorption * h[:, 5]) / self.photons
        least, extra = min(max(len(rho) // 10, 30), 300), 0.0
        near = np.abs(rho - offset) < r
        if offset > 4 * r and near.sum() < least:
            for wide in np.geomspace(r / offset, 0.25, 6):                               # a ring even in the logarithm fits light that falls like a power
                near = np.abs(np.log(np.maximum(rho, 1e-9) / offset)) < wide
                if near.sum() >= least:
                    break
            w, h = w[near] * r ** 2 / (4 * wide * rho[near] ** 2), h[near]
        elif offset > 0:
            w, h = w[near] * np.arccos(np.clip((rho[near] ** 2 + offset ** 2 - r ** 2) / (2 * rho[near] * offset), -1, 1)) / np.pi, h[near]
        else:
            if near.sum() < least <= len(rho):
                near = np.argpartition(rho, least - 1)[:least]
                big = max(rho[near].max(), r)
                slope = min(w[near].sum() / max((w[near] * np.log(big / np.maximum(rho[near], 1e-9))).sum(), 1e-300), 2.0)      # share ~ radius^slope
                w, extra = w * (r / big) ** slope, slope * math.log(big / r)
            w, h = w[near], h[near]
        error = math.sqrt((w ** 2).sum() * (1 + extra ** 2)) / w.sum() if len(w) else 1.0
        return w, (h[:, 5] - z) / C_WATER, error

    def gain(self, distance=None, aperture: float = 0.1, field_of_view: float = 180.0, offset: float = 0.0) -> float:
        """Share of the sent light that the receiver takes in. ``aperture``: its diameter in m, ``field_of_view``: full angle in degrees, ``offset``: how
        far it lies beside the axis of the beam in m."""
        z = self._distance(distance)
        return self._direct(z, aperture, field_of_view, offset) + float(self._seen(z, aperture, field_of_view, offset)[0].sum())

    def loss_db(self, distance=None, **receiver) -> float:
        g = self.gain(distance, **receiver)
        return -10 * math.log10(g) if g > 0 else math.inf

    def error(self, distance=None, aperture: float = 0.1, field_of_view: float = 180.0, offset: float = 0.0) -> float:
        """Standard error of :meth:`gain` from the limited number of photons, over the gain."""
        z = self._distance(distance)
        w, _, error = self._seen(z, aperture, field_of_view, offset)
        g = w.sum() + self._direct(z, aperture, field_of_view, offset)
        return float(error * w.sum() / g) if g > 0 else math.inf

    def impulse_response(self, distance=None, step: float = 1e-10, duration: float = 2e-8, aperture: float = 0.1, field_of_view: float = 180.0, offset: float = 0.0):
        """Times after the first light in s, and the share of the light in every ``step``."""
        z = self._distance(distance)
        w, t, _ = self._seen(z, aperture, field_of_view, offset)
        n = int(round(duration / step))
        h = np.bincount(np.minimum((t / step).astype(int), n), w, n + 1)[:n]
        h[0] += self._direct(z, aperture, field_of_view, offset)
        return np.arange(n) * step, h

    def bandwidth(self, distance=None, **receiver) -> float:
        """Frequency in Hz where the swing of the light is half that of slow changes (the 3 dB point of the optical power)."""
        z = self._distance(distance)
        r = dict(aperture=0.1, field_of_view=180.0, offset=0.0) | receiver
        w, t, _ = self._seen(z, **r)
        direct = self._direct(z, **r)
        f = np.geomspace(1e6, 1e12, 400)
        if len(w) > 4000:                                                                # bins of equal share are enough
            o = np.argsort(t)
            w, t = w[o], t[o]
            group = np.minimum((np.cumsum(w) / w.sum() * 4000).astype(int), 3999)
            s = np.bincount(group, w)
            t = np.bincount(group, w * t)[s > 0] / s[s > 0]
            w = s[s > 0]
        h = np.abs(direct + np.exp(-2j * np.pi * np.outer(f, t)) @ w) / max(direct + w.sum(), 1e-300)
        low = np.nonzero(h < 0.5)[0]
        return float(f[low[0]]) if len(low) else math.inf

    def errors(self, rate: float, power: float, distance=None, wavelength: float = 520e-9, efficiency: float = 0.3, depth: float | None = None,
               sky: float = 1.5, filter_nm: float = 10.0, dark: float = 1e3, **receiver) -> dict:
        """On-off keying with ``rate`` bit/s and a mean ``power`` in W, every photon counted. ``efficiency``: share of the photons that give a count,
        ``dark``: false counts per second, ``depth``: of the receiver, for the light of the sky (without it: night or a deep place), let in through a
        filter of ``filter_nm`` nanometres. Gives ``bit_error_rate`` with the best threshold and ``photons`` counted per bit on average. Echoes
        are not in it: compare ``rate`` with :meth:`bandwidth`."""
        r = dict(aperture=0.1, field_of_view=180.0, offset=0.0) | receiver
        e = photon_energy(wavelength)
        one = 2 * power * self.gain(distance, **r) / e * efficiency / rate
        noise = dark / rate
        if depth is not None:                                                            # the receiver looks to the side: about a tenth of the light from above
            solid = math.sin(math.radians(min(r["field_of_view"], 180) / 2)) ** 2
            noise += 0.1 * daylight(depth, self.water, sky) * filter_nm * math.pi * r["aperture"] ** 2 / 4 * solid / e * efficiency / rate
        return dict(bit_error_rate=_counting(one + noise, noise), photons=one / 2, noise=noise)


def _counting(one, zero):
    """Error rate between two Poisson counts with the best threshold."""
    if one > 5000:                                                                       # both nearly normal
        q = (one - zero) / (math.sqrt(one) + math.sqrt(zero))
        return 0.5 * math.erfc(q / math.sqrt(2))
    n = np.arange(int(one + 12 * math.sqrt(one) + 30))
    lf = np.concatenate([[0], np.cumsum(np.log(np.maximum(n[1:], 1)))])
    p1, p0 = np.exp(n * math.log(max(one, 1e-300)) - one - lf), np.exp(n * math.log(max(zero, 1e-300)) - zero - lf)
    miss = np.concatenate([[0], np.cumsum(p1)])                                          # a one with fewer counts than the threshold
    false = np.concatenate([np.cumsum(p0[::-1])[::-1], [0]])
    return float(min(0.5, ((miss + false) / 2).min()))
