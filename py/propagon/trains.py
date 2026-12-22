"""High-speed train channels of 3GPP TS 38.101-4 Annex B.3.

Non-fading profiles used to test receivers at up to 500 km/h, as functions of
the train's position: a single remote radio head (:func:`hst_single_tap`),
the four nearest heads of a single-frequency network (:func:`hst_sfn`) and
switching between heads (:func:`hst_dps`). The parameters of the tests are in
:data:`HST_TESTS`. For fading channels along a line use
:class:`propagon.simulation.Simulation` with the rural scenario and a fast
track, and :mod:`propagon.tunnel` for tunnels.

Source: 3GPP TS 38.101-4 V19.4.0, Annex B.3."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["TrainTaps", "hst_single_tap", "hst_sfn", "hst_dps", "HST_TESTS"]

_C = 299792458.0
#: Test cases: distance between heads ``ds`` [m], track distance ``d_min`` [m],
#: ``speed`` [km/h] and maximum Doppler shift ``fd`` [Hz].
HST_TESTS = {
    "HST-750": dict(profile="single", ds=300.0, d_min=2.0, speed=300.0, fd=750.0),
    "HST-972": dict(profile="single", ds=300.0, d_min=2.0, speed=500.0, fd=972.0),
    "HST-1000": dict(profile="single", ds=300.0, d_min=2.0, speed=300.0, fd=1000.0),
    "HST-1667": dict(profile="single", ds=300.0, d_min=2.0, speed=500.0, fd=1667.0),
    "HST-SFN-870": dict(profile="sfn", ds=700.0, d_min=150.0, speed=500.0, fd=870.0),
    "HST-SFN-1667": dict(profile="sfn", ds=700.0, d_min=150.0, speed=500.0, fd=1667.0),
    "HST-DPS-870": dict(profile="dps", ds=700.0, d_min=150.0, speed=500.0, fd=870.0),
    "HST-DPS-1667": dict(profile="dps", ds=700.0, d_min=150.0, speed=500.0, fd=1667.0),
}


@dataclass
class TrainTaps:
    """Taps at ``T`` instants: ``head`` index, ``power_db`` relative to their
    sum, ``doppler`` [Hz] and ``delay`` [s], each (T, K)."""

    time: np.ndarray
    head: np.ndarray
    power_db: np.ndarray
    doppler: np.ndarray
    delay: np.ndarray

    def coefficients(self) -> np.ndarray:
        """Complex tap gains (T, K). Phases follow the Doppler shift summed
        over ``time``, which must be sampled finely enough for it, and
        start at 0 for every head."""
        heads = np.unique(self.head)
        out = np.zeros(self.head.shape, complex)
        t = self.time
        for h in heads:
            on = self.head == h
            f = np.where(on, self.doppler, 0.0).sum(1)
            ph = 2 * np.pi * np.r_[0.0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(t))]
            out += np.where(on, 10 ** (self.power_db / 20) * np.exp(1j * ph[:, None]), 0)
        return out


def _case(name, profile, kw):
    p = {}
    if name is not None:
        p = dict(HST_TESTS[name])
        if p.pop("profile") != profile:
            raise ValueError(f"{name} is not a {profile} test")
    p.update({k: v for k, v in kw.items() if v is not None})
    missing = {"ds", "d_min", "speed", "fd"} - set(p)
    if missing:
        raise ValueError(f"give a test name or {sorted(missing)}")
    return p["ds"], p["d_min"], p["speed"] / 3.6, p["fd"]


def hst_single_tap(t, test: str | None = "HST-750", ds=None, d_min=None, speed=None, fd=None) -> TrainTaps:
    """One tap (Annex B.3.1): the train starts ``ds/2`` before the head,
    passes it, and returns the same way after ``ds``, over and over."""
    ds, dm, v, fd = _case(test, "single", dict(ds=ds, d_min=d_min, speed=speed, fd=fd))
    t = np.atleast_1d(np.asarray(t, float))
    s = np.mod(v * t, 2 * ds)
    x = np.where(s <= ds, ds / 2 - s, s - 1.5 * ds)                 # (B.3.1.2) to (B.3.1.4)
    one = np.zeros((len(t), 1))
    return TrainTaps(t, one.astype(int), one, (fd * x / np.hypot(x, dm))[:, None], one.copy())


def hst_sfn(t, test: str | None = "HST-SFN-870", ds=None, d_min=None, speed=None, fd=None) -> TrainTaps:
    """Four taps from the four nearest heads (Annex B.3.2). The train passes
    head 0 at ``t = 0``; delays are absolute."""
    ds, dm, v, fd = _case(test, "sfn", dict(ds=ds, d_min=d_min, speed=speed, fd=fd))
    t = np.atleast_1d(np.asarray(t, float))
    first = np.floor(v * t / ds).astype(int) - 1
    head = first[:, None] + np.arange(4)
    x = head * ds - (v * t)[:, None]
    r = np.hypot(x, dm)
    p = 1 / r ** 2
    return TrainTaps(t, head, 10 * np.log10(p / p.sum(1, keepdims=True)), fd * x / r, r / _C)


def hst_dps(t, test: str | None = "HST-DPS-870", ds=None, d_min=None, speed=None, fd=None) -> TrainTaps:
    """One tap from the nearest head, switched half way between two
    (Annex B.3.3). The train passes head 0 at ``t = 0``."""
    ds, dm, v, fd = _case(test, "dps", dict(ds=ds, d_min=d_min, speed=speed, fd=fd))
    t = np.atleast_1d(np.asarray(t, float))
    head = np.floor(v * t / ds + 0.5).astype(int)
    x = head * ds - v * t
    one = np.zeros((len(t), 1))
    return TrainTaps(t, head[:, None], one, (fd * x / np.hypot(x, dm))[:, None], one.copy())
