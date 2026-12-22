"""Land-mobile-satellite fading: the two-state model of Recommendation ITU-R
P.681-11 (Annex 1 Section 6, parameters of Annex 2), 1.5 to 20 GHz.

A moving terminal alternates between GOOD events (clear or lightly shadowed)
and BAD events (shadowed or blocked) of lognormal length. Within an event the
signal follows a Loo distribution: a direct path with lognormal, slowly
varying amplitude plus Rayleigh multipath. Each event draws its own mean
direct level; the spread and multipath power follow from it, and the levels
are interpolated linearly in dB across the transition between two events.

* :class:`LandMobileSatellite` picks the table of an environment, elevation and
  frequency, synthesises series (:meth:`~LandMobileSatellite.simulate`), turns
  them into a :class:`~propagon.simulation.Channel`
  (:meth:`~LandMobileSatellite.channel`) and predicts the fading statistics
  (:meth:`~LandMobileSatellite.cdf`).
* :func:`available` lists the tables.

The model is narrowband (one tap). For wideband satellite channels use the
TR 38.811 scenarios (:mod:`propagon.ntn`).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from importlib import resources

import numpy as np

from .geometry import SPEED_OF_LIGHT

__all__ = ["LandMobileSatellite", "LMSSeries", "available"]

_T = None
_BANDS = ((1.5, 3.0), (3.0, 5.0), (10.0, 20.0))
_erf = np.frompyfunc(math.erf, 1, 1)


def _tables():
    global _T
    if _T is None:
        with resources.files("propagon.data").joinpath("p681_lms.json").open() as fh:
            _T = json.load(fh)["tables"]
    return _T


def available() -> list:
    """The Annex 2 tables as ``(fc_ghz, environment, elevation_deg)`` tuples."""
    return [(t["fc_ghz"], t["environment"], t["elevation"]) for t in _tables()]


def _phi(x):
    return 0.5 * (1.0 + np.asarray(_erf(np.asarray(x, dtype=float) / math.sqrt(2.0)), dtype=float))


def _phi_inv(p):
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _phi(mid) < p else (lo, mid)
    return 0.5 * (lo + hi)


@dataclass
class LMSSeries:
    """A synthesised series: ``distance`` [m], complex envelope ``h`` relative to
    the line of sight, its ``direct`` part, ``state`` (1 GOOD, 0 BAD, also
    during the transition that follows) and the list of ``events``."""

    distance: np.ndarray
    h: np.ndarray
    direct: np.ndarray
    state: np.ndarray
    events: list
    fc: float
    speed: float

    @property
    def times(self):
        """Time of every sample [s]."""
        return self.distance / self.speed

    @property
    def level_db(self):
        """Signal level relative to the line of sight [dB]."""
        return 20 * np.log10(np.maximum(np.abs(self.h), 1e-12))


class LandMobileSatellite:
    """ITU-R P.681 two-state land-mobile-satellite model.

    Parameters
    ----------
    environment: ``"urban"``, ``"suburban"``, ``"village"``, ``"rural-wooded"``,
        ``"residential"`` (1.5-5 GHz), or ``"urban"``, ``"suburban"``,
        ``"rural"``, ``"highway"``, ``"train"`` (10-20 GHz).
    elevation_deg: satellite elevation; the table with the closest elevation of
        the closest frequency is used (Step 0).
    fc: carrier frequency in Hz.
    """

    def __init__(self, environment: str = "urban", elevation_deg: float = 30.0, fc: float = 2.2e9):
        env = environment.lower().replace("_", "-").replace(" ", "-")
        f = float(fc) / 1e9
        if not any(lo <= f <= hi for lo, hi in _BANDS):
            raise ValueError("ITU-R P.681 Annex 2 covers 1.5-5 GHz and 10-20 GHz")
        band = next((lo, hi) for lo, hi in _BANDS if lo <= f <= hi)
        rows = [t for t in _tables() if t["environment"] == env and band[0] <= t["fc_ghz"] <= band[1]]
        if not rows:
            have = sorted({t["environment"] for t in _tables() if band[0] <= t["fc_ghz"] <= band[1]})
            raise ValueError(f"no {environment!r} table at {f:g} GHz; choose from {have}")
        df = min(abs(t["fc_ghz"] - f) for t in rows)
        rows = [t for t in rows if abs(t["fc_ghz"] - f) == df]
        self.table = min(rows, key=lambda t: abs(t["elevation"] - elevation_deg))
        self.environment, self.elevation_deg, self.fc = env, float(elevation_deg), float(fc)

    def __repr__(self):
        t = self.table
        return (f"<LandMobileSatellite {self.environment}, table {t['fc_ghz']:g} GHz / "
                f"{t['elevation']} deg>")

    # ------------------------------------------------------------------ #
    def _ma_range(self, state):
        """Allowed range of the mean direct level M_A [dB] of an event."""
        s, t = self.table[state], self.table
        if state == "good":
            return s["mu_ma"] - 1.645 * s["sigma_ma"], s["mu_ma"] + 1.645 * s["sigma_ma"]
        return (s["mu_ma"] + s["sigma_ma"] * _phi_inv(t["pb_min"]),
                s["mu_ma"] + s["sigma_ma"] * _phi_inv(t["pb_max"]))

    def _event(self, state, rng):
        s = self.table[state]
        while True:
            dur = math.exp(s["mu"] + s["sigma"] * rng.standard_normal())
            if dur >= s["dur_min"]:
                break
        lo, hi = self._ma_range(state)
        ma = s["mu_ma"]
        while s["sigma_ma"] > 0:
            ma = s["mu_ma"] + s["sigma_ma"] * rng.standard_normal()
            if lo <= ma <= hi:
                break
        return dict(state=state, length=dur, ma=float(ma), l_corr=s["l_corr"],
                    sigma_a=max(s["g1"] * ma + s["g2"], 0.0), mp=s["h1"] * ma + s["h2"])

    def simulate(self, distance: float, speed: float = 13.9, spacing: float | None = None,
                 azimuth_deg: float = 90.0, seed: int | None = None, n_waves: int = 64) -> LMSSeries:
        """Synthesise a series over ``distance`` metres (Section 6.2).

        ``spacing`` is the sample spacing in metres (default lambda / 8);
        ``azimuth_deg`` the satellite azimuth relative to the direction of travel,
        which sets the Doppler shift of the direct path (eq. 27); ``n_waves`` the
        number of plane waves of the Jakes-spectrum multipath.
        """
        rng = np.random.default_rng(seed)
        lam = SPEED_OF_LIGHT / self.fc
        dx = lam / 8 if spacing is None else float(spacing)
        x = np.arange(0.0, float(distance) + 0.5 * dx, dx)
        # state series: the first event starts at a random point of its length
        p_good = self.state_probability()[0]
        state = "good" if rng.random() < p_good else "bad"
        events, knots, pos = [], [], None
        while pos is None or pos < x[-1]:
            ev = self._event(state, rng)
            if pos is None:
                pos = -rng.random() * ev["length"]
            else:
                pos += max(self.table["f1"] * abs(ev["ma"] - events[-1]["ma"]) + self.table["f2"], 0.0)
            ev["start"], ev["stop"] = pos, pos + ev["length"]
            knots += [ev["start"], ev["stop"]]
            events.append(ev)
            pos = ev["stop"]
            state = "bad" if state == "good" else "good"
        knots = np.array(knots)

        def level(key):       # constant within events, linear in dB in between
            return np.interp(x, knots, np.repeat([e[key] for e in events], 2))
        ma, sa, mp = level("ma"), level("sigma_a"), level("mp")
        k = np.searchsorted(knots[0::2], x, side="right") - 1
        good = np.array([e["state"] == "good" for e in events])
        # slow direct-path variations: first-order low-pass (eq. 29)
        rho = np.exp(-dx / self.table["good"]["l_corr"])
        w = rng.standard_normal(x.size)
        g = np.empty(x.size)
        acc = w[0]
        q = math.sqrt(1 - rho ** 2)
        for i, wi in enumerate(w.tolist()):
            acc = acc if i == 0 else rho * acc + q * wi
            g[i] = acc
        el, az = np.deg2rad(self.elevation_deg), np.deg2rad(azimuth_deg)
        k0 = 2 * np.pi / lam
        direct = 10 ** ((ma + sa * g) / 20) * np.exp(1j * (k0 * np.cos(az) * np.cos(el) * x
                                                           + rng.uniform(-np.pi, np.pi)))
        # multipath: plane waves from uniformly spread azimuths (Jakes spectrum, eq. 28)
        ang = 2 * np.pi * (np.arange(n_waves) + rng.random(n_waves)) / n_waves
        amp = (rng.standard_normal(n_waves) + 1j * rng.standard_normal(n_waves)) / math.sqrt(2 * n_waves)
        diff = np.zeros(x.size, dtype=complex)
        for a, c in zip(ang, amp):
            diff += c * np.exp(1j * k0 * np.cos(a) * x)
        diff /= np.sqrt(np.sum(np.abs(amp) ** 2))
        h = direct + diff * 10 ** (mp / 20)
        return LMSSeries(distance=x, h=h, direct=direct, state=good[k].astype(int), events=events,
                         fc=self.fc, speed=float(speed))

    def channel(self, distance: float, speed: float = 13.9, altitude_m: float = 600e3, **kw):
        """A series as a single-antenna :class:`~propagon.simulation.Channel` with one
        path: P.681 fading on top of the free-space loss at the slant range of
        ``altitude_m``. Extra arguments go to :meth:`simulate`."""
        from .ntn import satellite_position, slant_range
        from .simulation import Channel
        s = self.simulate(distance, speed, **kw)
        r = float(slant_range(self.elevation_deg, altitude_m))
        fspl = 20 * math.log10(4 * math.pi * r * self.fc / SPEED_OF_LIGHT)
        n = s.h.size
        rx = np.stack([s.distance, np.zeros(n), np.full(n, 1.5)], axis=1)
        az = kw.get("azimuth_deg", 90.0)
        ch = Channel(coeff=(s.h * 10 ** (-fspl / 20))[:, None, None, None],
                     delays=np.full((n, 1), r / SPEED_OF_LIGHT), fc=self.fc, times=s.times,
                     rx_positions=rx, tx_position=satellite_position(self.elevation_deg, az, altitude_m),
                     state="LOS" if s.state[0] else "NLOS", los=bool(s.state[0]),
                     loss_db=fspl - s.level_db, lsp={}, path_info={"lms_state": s.state})
        return ch

    # ------------------------------------------------------------------ #
    def mean_durations(self) -> dict:
        """Average length [m] of GOOD and BAD events and of the transitions (eqs. 17)."""
        out = {}
        for st in ("good", "bad"):
            s = self.table[st]
            u = (math.log(s["dur_min"]) - s["mu"]) / s["sigma"]
            out[st] = (math.exp(s["mu"] + s["sigma"] ** 2 / 2)
                       * (1 - float(_phi(u - s["sigma"]))) / (1 - float(_phi(u))))
        g, b, t = self.table["good"], self.table["bad"], self.table
        lo, hi = _phi_inv(t["pb_min"]), _phi_inv(t["pb_max"])

        def pdf(v):
            return math.exp(-v * v / 2) / math.sqrt(2 * math.pi)
        mean_b = b["mu_ma"] + b["sigma_ma"] * (pdf(lo) - pdf(hi)) / (t["pb_max"] - t["pb_min"])
        out["transition"] = t["f1"] * (g["mu_ma"] - mean_b) + t["f2"]
        return out

    def state_probability(self) -> tuple:
        """Probabilities of the GOOD and the BAD state (eqs. 18 and 19)."""
        d = self.mean_durations()
        tot = d["good"] + d["bad"] + 2 * d["transition"]
        return (d["good"] + d["transition"]) / tot, (d["bad"] + d["transition"]) / tot

    def cdf(self, level_db, state: str | None = None, n_ma: int = 24, n_a: int = 32):
        """Probability that the signal is below ``level_db`` (dB relative to the
        line of sight): Steps 1 to 4 of Section 6.1. ``state`` (``"good"`` or
        ``"bad"``) gives the conditional distribution."""
        lv = np.atleast_1d(np.asarray(level_db, dtype=float))
        if state is None:
            pg, pb = self.state_probability()
            out = pg * self.cdf(lv, "good", n_ma, n_a) + pb * self.cdf(lv, "bad", n_ma, n_a)
            return out if np.ndim(level_db) else float(np.ravel(out)[0])
        s = self.table[state]
        lo, hi = self._ma_range(state)
        if s["sigma_ma"] > 0:         # midpoints of equal-probability slices
            p0, p1 = (float(_phi((v - s["mu_ma"]) / s["sigma_ma"])) for v in (lo, hi))
            u = p0 + (p1 - p0) * (np.arange(n_ma) + 0.5) / n_ma
            mas = [s["mu_ma"] + s["sigma_ma"] * _phi_inv(v) for v in u]
        else:
            mas = [s["mu_ma"]]
        z = np.array([_phi_inv((i + 0.5) / n_a) for i in range(n_a)])
        x0 = 10 ** (lv / 20)
        out = np.zeros(lv.size)
        for ma in mas:
            sa = max(s["g1"] * ma + s["g2"], 0.0)
            a = 10 ** ((ma + sa * z) / 20)
            sig = math.sqrt(10 ** ((s["h1"] * ma + s["h2"]) / 10) / 2)
            out += _rice_cdf(x0[:, None], a[None], sig).mean(axis=1)
        out = out / len(mas)
        return out if np.ndim(level_db) else float(out[0])


def _rice_cdf(x, a, sigma, n: int = 400):
    """CDF of the Rice distribution (direct amplitude ``a``, multipath ``sigma`` per
    quadrature) by integrating over the in-phase component: for a Gaussian I the
    quadrature part must stay within sqrt(x^2 - I^2)."""
    x, a = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(a, dtype=float))
    lo, hi = np.maximum(-x, a - 6 * sigma), np.minimum(x, a + 6 * sigma)
    w = np.maximum(hi - lo, 0.0)
    t = (np.arange(n) + 0.5) / n
    i = lo[..., None] + w[..., None] * t
    q = np.sqrt(np.maximum(x[..., None] ** 2 - i ** 2, 0.0))
    dens = np.exp(-0.5 * ((i - a[..., None]) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
    return np.clip((dens * (2 * _phi(q / sigma) - 1)).mean(axis=-1) * w, 0.0, 1.0)
