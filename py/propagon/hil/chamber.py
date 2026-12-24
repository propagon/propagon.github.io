"""Over-the-air tests: a phone in a ring of probe antennas.

A phone has no sockets for its antennas, and a cable would leave out what the
antennas do. So 3GPP tests it over the air (TS 38.151): the phone lies in an
anechoic chamber in the middle of 16 probe antennas, and a channel emulator
feeds every probe with its own faded copy of the base station's signal. In the
middle, the waves of all probes add up to the channel of a street.

:class:`Chamber` computes these copies for the two channel models of TS 38.151
(CDL-C UMi and UMa, FR1), checks them against the reference values and limits
of the specification, and gives them to the
:class:`~propagon.hil.ChannelEmulator` or, with
:func:`~propagon.hil.save_taps`, to an emulator in a lab. It can also put a
phone with any antennas into the ring, so the test runs without a chamber::

    from propagon import AntennaArray
    from propagon.hil import Chamber, ChannelEmulator

    c = Chamber("UMi", frequency=3.6e9)
    for x in c.check():
        print(x)
    probes = ChannelEmulator(c.source())                       # 32 outputs, V and H of each probe
    phone = ChannelEmulator(c.source(AntennaArray(1, 2)))      # what two antennas in the ring receive
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..clusters import RAY_OFFSETS
from ..geometry import wavelength

__all__ = ["Chamber", "ChamberCheck", "RaySource"]


@lru_cache(maxsize=1)
def _data() -> dict:
    with open(Path(__file__).parent / "data" / "chamber.json", encoding="utf-8") as f:
        return json.load(f)


class RaySource:
    """Rays of fixed strength whose phases turn with their Doppler shifts.

    ``gains`` ``(n_rx, n_tx, n_paths, n_rays)``, ``delays`` (s)
    ``(n_paths,)`` and ``doppler`` (Hz) ``(n_paths, n_rays)``, or
    ``(n_rx, 1, n_paths, n_rays)`` when it differs between the outputs."""

    def __init__(self, gains, doppler, delays):
        self.gains, self.doppler = np.asarray(gains, complex), np.asarray(doppler, float)
        self.delays = np.asarray(delays, float)
        self.n_rx, self.n_tx = self.gains.shape[:2]
        self.max_doppler = float(np.abs(self.doppler).max(initial=0.0))

    def at(self, t):
        """The coefficients ``(n_rx, n_tx, n_paths)`` at ``t`` (s)."""
        return (self.gains * np.exp(2j * np.pi * self.doppler * t)).sum(-1)


@dataclass
class ChamberCheck:
    """One comparison with TS 38.151. ``worst`` and ``rms``: deviation from
    the reference values, in ``unit``; ``passed``: every value is within the
    limits of clause C.4."""
    name: str
    worst: float
    rms: float
    unit: str
    points: int
    passed: bool

    def __str__(self):
        return (f"{'pass' if self.passed else 'FAIL'}  {self.name}: {self.points} values, "
                f"worst {self.worst:.3g}{self.unit}, rms {self.rms:.3g}{self.unit}")


class Chamber:
    """A ring of ``probes`` antennas that rebuild a street around a phone.

    ``model``: ``"UMi"`` or ``"UMa"``, the CDL-C channels of TS 38.151 Annex
    C, seen through the beams of the base station: one beam in UMi, the two
    strongest in UMa, each with two polarizations, which makes 2 or 4 inputs.
    ``frequency`` (Hz) also chooses the base station: 4 x 8 elements up to
    2.5 GHz, 8 x 8 above. ``speed_kmh``: speed of the phone in the model.
    ``radius`` (m): distance of the probes from the phone; without it, their
    waves arrive as plane waves, as from far away.

    Each cluster of rays is sent by the probes around its direction. The
    share of a probe follows a bell curve with the angular spread of the
    cluster, and each probe has all the Doppler shifts of the cluster, so the
    phone fades as if it moved while it lies still. The probes of a cluster
    must fade independently of each other. For this their rays start with
    random phases, and the Doppler shifts belong to directions that differ by
    up to ``drift`` degrees between the probes. Measured over some 2000
    wavelengths, as TS 38.151 does it, nothing is left of the start phases;
    with ``drift=0`` they stay in the result however long one measures."""

    def __init__(self, model: str = "UMi", frequency: float = 3.6e9, probes: int = 16, speed_kmh: float | None = None,
                 radius: float | None = None, drift: float = 0.5, rng=None):
        d = _data()
        if model not in d["models"]:
            raise ValueError(f"the models are {' and '.join(d['models'])}")
        if not 410e6 <= frequency <= 7.125e9:
            raise ValueError("the chamber models of TS 38.151 Annex C are for 0.41 to 7.125 GHz")
        if probes < 1:
            raise ValueError("a chamber needs probes")
        m, rng = d["models"][model], np.random.default_rng(rng)
        self.model, self.frequency, self.radius = model, float(frequency), radius
        self.speed_kmh = float(m["speed_kmh"] if speed_kmh is None else speed_kmh)
        self.travel, self.beams = m["travel"], [tuple(b) for b in m["beams"]]
        self.low = frequency <= 2.5e9
        self.delays = np.array(m["delay_ns"]) * 1e-9
        # the rays of every cluster, (clusters, 20). The reference values of TS 38.151 follow to the last
        # digit when the offsets are taken from the zenith upwards as an elevation, hence the minus sign
        spread = m["spread"]
        rays = {k: np.array(m[k])[:, None] + sign * spread[k] * RAY_OFFSETS[np.array(d["coupling"][k]) - 1]
                for k, sign in (("aod", 1), ("aoa", 1), ("zod", -1))}
        self.aoa, self.aod, self.zod = rays["aoa"], rays["aod"], rays["zod"]
        self.max_doppler = self.speed_kmh / 3.6 / wavelength(self.frequency)
        self._turn = np.cos(np.radians(self.aoa - self.travel))                        # Doppler shift / largest
        # what the base station sends along each ray: (beams, clusters, 20)
        power = 10 ** (np.array(m["power_db"]) / 10)
        self._beam = np.stack([self._beam_gain(b, d["array"]) for b in self.beams]) * np.sqrt(power / 20)[:, None]
        # fields along theta and phi for the two slants of +-45 deg: (2 fields, 2 slants, 20)
        p, leak = {k: np.exp(1j * np.array(v)) for k, v in d["phases"].items()}, 10 ** (-m["xpr_db"] / 20)
        slant = np.array([1.0, -1.0])[:, None]
        self._field = np.stack([p["tt"] + leak * p["tp"] * slant, leak * p["pt"] + p["pp"] * slant]) / math.sqrt(2)
        # a vertical antenna without direction gets power 1 from an input, on average
        self._scale = 1 / math.sqrt(np.einsum("bnm,psm->", np.abs(self._beam) ** 2, np.abs(self._field) ** 2)
                                    / (4 * len(self.beams)))
        # the probes
        self.probes = np.arange(int(probes)) * 360 / int(probes)
        off = (self.probes - np.array(m["aoa"])[:, None] + 180) % 360 - 180
        w = -0.5 * (off / spread["aoa"]) ** 2
        w = np.exp(w - w.max(1, keepdims=True))
        self.weights = w / w.sum(1, keepdims=True)                                     # (clusters, probes)
        shape, n = self.aoa.shape, len(self.probes)
        self._start = rng.uniform(-np.pi, np.pi, shape)
        self._probe_start = rng.uniform(-np.pi, np.pi, (n, *shape))
        # neighbours, which share a cluster, get directions far apart within +- drift / 2
        step = next(k for k in range(max(int(0.4 * n), 1), 2 * n + 2) if math.gcd(k, n) == 1)
        place = (np.arange(n)[:, None, None] * step + rng.integers(0, n, shape)) % n
        aoa = self.aoa + drift * ((place + 0.5) / n - 0.5)
        self._probe_turn = np.cos(np.radians(aoa - self.travel))                       # (probes, clusters, 20)

    def _beam_gain(self, beam, a):
        """Amplitude of each ray in a beam towards (azimuth, zenith)."""
        rows, cols = a["below_2500_mhz" if self.low else "above_2500_mhz"]
        e = np.minimum(12 * ((self.zod - 90) / a["beamwidth_deg"]) ** 2, a["floor_db"])
        e = e + np.minimum(12 * (self.aod / a["beamwidth_deg"]) ** 2, a["floor_db"])
        element = 10 ** ((a["gain_dbi"] - np.minimum(e, a["floor_db"])) / 20)
        z, az, z0, az0 = (np.radians(v) for v in (self.zod, self.aod, beam[1], beam[0]))
        v = np.pi * (np.cos(z) - np.cos(z0))
        h = np.pi * (np.sin(z) * np.sin(az) - np.sin(z0) * np.sin(az0))
        return (element * np.exp(1j * v[..., None] * np.arange(rows)).sum(-1)
                * np.exp(1j * h[..., None] * np.arange(cols)).sum(-1) / math.sqrt(rows * cols))

    # -- signals --------------------------------------------------------

    @property
    def n_inputs(self) -> int:
        """Signals from the base station: two polarizations of each beam."""
        return 2 * len(self.beams)

    def _probe_gains(self):
        """``(fields, probes, inputs, clusters, 20)``"""
        amp = np.sqrt(self.weights.T)[..., None] * np.exp(1j * self._probe_start)      # (probes, clusters, 20)
        g = np.einsum("knm,bnm,psm->pkbsnm", amp, self._beam, self._field, optimize=True) * self._scale
        return g.reshape(2, len(self.probes), self.n_inputs, *self.aoa.shape)

    def _through_probes(self, seen):
        """Rays that reach places which see the probes with the factors
        ``seen`` ``(places, fields, probes)``: ``(places, inputs, clusters,
        20 x probes)``."""
        g = np.einsum("upk,pkinm->uinmk", seen, self._probe_gains()[:seen.shape[1]], optimize=True)
        return g.reshape(*g.shape[:3], -1)

    def _phone(self, antenna, directions, rotation, distance=None):
        """What the antennas of a phone make of waves from ``directions``
        (azimuth in degrees): ``(ports, fields, directions)``."""
        a = np.radians(np.asarray(directions, float))
        r = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], -1)
        antenna = antenna.with_fc(self.frequency)
        turn = (float(rotation), 0.0, 0.0)
        ft, fp = antenna.field_gcs(r, turn)                                            # (directions, elements)
        lam, pos = wavelength(self.frequency), antenna.positions_gcs(turn)
        if distance is None:
            wave = np.exp(2j * np.pi / lam * r @ pos.T)
        else:
            d = np.linalg.norm(distance * r[:, None] - pos, axis=-1)
            wave = distance / d * np.exp(-2j * np.pi / lam * (d - distance))
        g = np.stack([ft * wave, fp * wave])                                           # (2, directions, elements)
        w = antenna.port_weights()
        return np.moveaxis(g if w is None else g @ w, -1, 0)

    def source(self, phone=None, rotation: float = 0.0, chamber: bool = True) -> RaySource:
        """The channel for a :class:`~propagon.hil.ChannelEmulator`.

        Without a ``phone``: the signals for the probes, first the vertical
        elements of all, then the horizontal ones. With one (a
        :class:`propagon.AntennaArray`): what its antennas receive in the
        middle of the ring, turned by ``rotation`` degrees.
        ``chamber=False`` takes the ring away: the phone receives the rays of
        the model itself, from every direction. The difference is the error of
        the chamber."""
        if not chamber:
            if phone is None:
                raise ValueError("without a chamber there must be a phone")
            g = self._phone(phone, self.aoa.ravel(), rotation).reshape(-1, 2, *self.aoa.shape)
            g = np.einsum("upnm,bnm,psm,nm->ubsnm", g, self._beam, self._field, np.exp(1j * self._start), optimize=True)
            return RaySource(g.reshape(-1, self.n_inputs, *self.aoa.shape) * self._scale,
                             self.max_doppler * self._turn, self.delays)
        if phone is None:
            g = self._probe_gains()
            doppler = self.max_doppler * np.concatenate([self._probe_turn] * 2)[:, None]
            return RaySource(g.reshape(-1, *g.shape[2:]), doppler, self.delays)
        ring = self._phone(phone, self.probes, rotation, self.radius)
        return RaySource(self._through_probes(ring), self.max_doppler * self._ring_turn(), self.delays)

    def _ring_turn(self):
        """``(clusters, 20 x probes)``, in the order of _through_probes."""
        return np.moveaxis(self._probe_turn, 0, -1).reshape(len(self.delays), -1)

    # -- what a test antenna measures -----------------------------------

    def _ray_power(self, beam=None):
        """Power of each ray, all together 1, of one beam or of all."""
        p = np.abs(self._beam) ** 2
        p = p.sum(0) if beam is None else p[beam]
        return p / p.sum()

    def _zone(self, azimuth, radius):
        """Phases ``(places, probes)`` of the probes' waves on a circle."""
        a, k = np.radians(np.asarray(azimuth, float)), np.radians(self.probes)
        lam = wavelength(self.frequency)
        if self.radius is None:
            return np.exp(2j * np.pi / lam * radius * np.cos(a[:, None] - k))
        d = np.sqrt(self.radius ** 2 + radius ** 2 - 2 * self.radius * radius * np.cos(a[:, None] - k))
        return self.radius / d * np.exp(-2j * np.pi / lam * (d - self.radius))

    def spatial_correlation(self, azimuth, radius: float = 0.1, reference: float = 270.0, chamber: bool = True,
                            beam: int | None = None) -> np.ndarray:
        """Correlation of the fading at places on a circle of ``radius`` (m)
        with the fading at the azimuth ``reference`` (degrees), for a vertical
        test antenna. ``chamber=False``: of the model itself."""
        places = np.append(np.atleast_1d(np.asarray(azimuth, float)), reference)
        p = self._ray_power(beam)
        if chamber:
            v, p = self._zone(places, radius), p.sum(1) @ self.weights
        else:
            v = np.exp(2j * np.pi / wavelength(self.frequency) * radius
                       * np.cos(np.radians(places[:, None] - self.aoa.ravel())))
            p = p.ravel()
        power = np.abs(v) ** 2 @ p
        return np.abs((v[:-1] * p) @ v[-1].conj()) / np.sqrt(power[:-1] * power[-1])

    def temporal_correlation(self, wavelengths, beam: int = 0) -> np.ndarray:
        """Correlation of the fading in the middle after the phone has
        travelled so many ``wavelengths``."""
        turn = np.exp(2j * np.pi * np.outer(np.atleast_1d(wavelengths), self._turn))
        return np.abs(turn @ self._ray_power(beam).ravel())

    def _reference(self, what):
        return _data()["reference"][what][self.model]["low" if self.low else "high"]

    def delay_profile(self, beam: int = 0):
        """Delays (ns) and powers (dB, the strongest is 0) in the middle, with
        clusters closer than an analyser of 200 MHz resolves taken together at
        the delays of the reference table."""
        return self._profile(self._ray_power(beam).sum(1), beam)

    def _profile(self, power, beam):
        delays = np.array([r[0] for r in self._reference("delay_profile")[beam]])
        gap = np.abs(self.delays[:, None] * 1e9 - delays)
        near, limit = gap.argmin(1), 10 if self.model == "UMi" else 15
        p = np.array([power[(near == i) & (gap[:, i] <= limit)].sum() for i in range(delays.size)])
        return delays, 10 * np.log10(p / p.max())

    # -- checks ---------------------------------------------------------

    def check(self, snapshots: int = 0) -> list[ChamberCheck]:
        """Compare with the reference values of TS 38.151 clause C.3 and the
        limits of clause C.4: delay profile, temporal correlation, power of
        the two polarizations in the middle, and spatial correlation on the
        edge of the test zone (20 cm wide).

        With ``snapshots`` (the specification takes 1000) the result of
        measuring the fading at so many places, 2.1 wavelengths apart, as a
        lab does it; without, of an endless measurement. The spatial
        correlation has reference values at 617, 722, 836.5, 1575.42, 1880,
        2132.5, 2450, 3600 and 4700 MHz."""
        d, out = _data(), []
        got = self._measure(int(snapshots)) if snapshots else None

        def add(name, value, want, low, high, unit=""):
            value, want = np.atleast_1d(np.asarray(value, float)), np.asarray(want, float)
            # the specification rounds its limits to two or three digits
            ok = bool(np.all((value >= np.asarray(low) - 5e-3) & (value <= np.asarray(high) + 5e-3)))
            e = np.abs(value - want)
            out.append(ChamberCheck(name, float(e.max()), float(np.sqrt(np.mean(e ** 2))), unit, e.size, ok))

        lags = d["reference"]["temporal_correlation"]["wavelengths"]
        for b in range(len(self.beams)):
            name = f"beam {b + 1}, " if len(self.beams) > 1 else ""
            want = np.array([r[1] for r in self._reference("delay_profile")[b]])
            tol = np.array([next(t for lo, hi, t, _ in d["limits"]["delay_profile"] if lo <= -v <= hi) for v in want])
            add(name + "delay profile", (self.delay_profile(b) if got is None else self._profile(got["power"][b], b))[1],
                want, want - tol, want + tol, " dB")
            add(name + "temporal correlation", self.temporal_correlation(lags, b) if got is None else got["temporal"][b],
                *np.array(self._reference("temporal_correlation")[b]).T)
            tol = d["limits"]["cross_polarization_db"]
            add(name + "vertical to horizontal power", 0.0 if got is None else got["ratio"][b], [0.0], -tol, tol, " dB")
        curve = self._curve()
        if curve is not None:
            azimuth, *limits = curve
            r = d["reference"]["spatial_correlation"]["radius_m"]
            add("spatial correlation", self.spatial_correlation(azimuth, r) if got is None else got["spatial"], *limits)
        return out

    def _curve(self):
        """Azimuth, correlation, lowest and highest allowed one."""
        c = _data()["reference"]["spatial_correlation"][self.model].get(f"{self.frequency / 1e6:g}")
        return None if c is None else np.array(c).T

    def _measure(self, n):
        """What ``n`` snapshots of the faded signals give, 2.137 wavelengths
        apart. The mean over the snapshots of the product of two rays is a
        geometric series, so no snapshot has to be computed."""
        ref, curve = _data()["reference"], self._curve()
        lags = np.array(ref["temporal_correlation"]["wavelengths"])
        azimuth = np.append(curve[0] if curve is not None else [], 270.0)
        zone = self._zone(azimuth, ref["spatial_correlation"]["radius_m"])
        both = np.eye(2)[..., None] * np.ones(len(self.probes))                       # the two fields in the middle
        edge, middle = self._through_probes(zone[:, None]), self._through_probes(both)
        power = np.zeros((2, self.n_inputs, len(self.delays)))
        later = np.zeros((self.n_inputs, lags.size), complex)
        cross, own = np.zeros(len(zone), complex), np.zeros(len(zone))
        for c, turn in enumerate(self._ring_turn()):                                   # one cluster after the other
            x = np.pi * 2.137 * (turn[:, None] - turn)
            same = np.abs(np.sin(x)) < 1e-9
            mean = np.exp(1j * (n - 1) * x) * np.where(same, 1.0, np.sin(n * x) / np.where(same, 1.0, n * np.sin(x)))
            m, h = middle[:, :, c], edge[:, :, c]                                      # (.., inputs, rays)
            power[..., c] = ((m @ mean) * m.conj()).sum(-1).real
            later += np.einsum("ir,lr,ri->il", m[0], np.exp(2j * np.pi * np.outer(lags, turn)),
                               mean @ m[0].conj().T, optimize=True)
            cross += np.einsum("air,ri->a", h, mean @ h[-1].conj().T, optimize=True)
            own += ((h @ mean) * h.conj()).sum((1, 2)).real
        beams = len(self.beams)
        power, later = power.reshape(2, beams, 2, -1).sum(2), later.reshape(beams, 2, -1).sum(1)
        return {"power": power[0], "ratio": 10 * np.log10(power[0].sum(-1) / power[1].sum(-1)),
                "temporal": np.abs(later) / np.abs(later[:, :1]),
                "spatial": (np.abs(cross) / np.sqrt(own * own[-1]))[:-1]}
