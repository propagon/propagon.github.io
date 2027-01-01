"""Aerial links of TR 36.777 V15.0.0 Annex B: UMa-AV, UMi-AV and RMa-AV, and
SMa-AV of the 6G radio study (draft TR 38.760-1 V1.0.0 Clause A.9).

TR 38.901 Clause 7.9 (Table 7.9.3-2, TRP-UAV link) and TR 38.765 Table A-1
use these links, with the fast fading of Clause B.1.3 ("Alternative 3"),
for the links between a TRP and a UAV sensing target:

* LOS probability: Table B-1;
* path loss: Table B-2 (``fc`` in GHz, distances in m);
* shadow fading standard deviation: Table B-3;
* fast fading (Clause B.1.3): the TR 38.901 Clause 7.5 model of the
  terrestrial scenario with K = 15 dB; every other parameter is kept (delay
  and angular spreads, cross-correlations, delay scaling factor, XPR,
  number of clusters, cluster spreads, per-cluster shadowing, decorrelation
  distances). Propagon reads "K = 15 dB" as a fixed K-factor (mean 15 dB,
  no spread).

Below the aerial height range (UMa-AV and UMi-AV: h_UT <= 22.5 m, RMa-AV:
h_UT <= 10 m) the tables refer to the terrestrial TR 38.901 models, which the
classes then use unchanged.

SMa-AV, the suburban macro, is not in TR 36.777. TR 38.760-1 V1.0.0 (December
2026, sent to 3GPP RAN for information, so a draft that may still change)
defines it in Tables A.9-1 to A.9-4: SMa of TR 38.901 up to 10 m, and above
that the LOS probability, path loss, shadow fading and fast fading of RMa-AV.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .tr38901 import RMa, SMa, UMa, UMi

K_AERIAL_DB = 15.0


def _lg(x):
    return np.log10(x)


def _p_los(d2d, p1, d1):
    """The Table B-1 form: 1 up to d1, then d1/d + exp(-d/p1) (1 - d1/d)."""
    d = np.maximum(d2d, 1e-3)
    return np.where(d <= d1, 1.0, d1 / d + np.exp(-d / p1) * (1 - d1 / d))


def _fspl(d3d, fc):
    """Free-space path loss in dB (``fc`` in GHz, ``d3d`` in m)."""
    return 20 * _lg(d3d) + 20 * _lg(fc) + 20 * _lg(4 * np.pi * 1e9 / 299_792_458.0)


class _Aerial:
    """Shared parts: K-factor of Alternative 3 above the aerial threshold."""

    h_aerial = 22.5   # heights above this use the aerial tables

    def params(self, state, fc, d2d, h_ut, h_bs):
        p = super().params(state, fc, d2d, h_ut, h_bs)
        if state == "LOS" and float(h_ut) > self.h_aerial:
            mu, sg = dict(p.mu), dict(p.sigma)
            mu["K"], sg["K"] = K_AERIAL_DB, 0.0
            p = dataclasses.replace(p, mu=mu, sigma=sg)
        return p


class UMaAV(_Aerial, UMa):
    """Urban macro with aerial UEs / UAVs (TR 36.777 Annex B, UMa-AV)."""

    name = "UMa-AV"

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        h = np.asarray(h_ut, dtype=float)
        d = np.asarray(d2d_out, dtype=float)
        hc = np.clip(h, 22.5, 100.0)
        p1 = 4300 * _lg(hc) - 3800
        d1 = np.maximum(460 * _lg(hc) - 700, 18.0)
        p_air = np.where(h > 100.0, 1.0, _p_los(d, p1, d1))
        return np.where(h <= 22.5, super().los_probability(d, h, h_bs), p_air)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None, h_bp=None):
        h = np.asarray(h_ut, dtype=float)
        d3 = np.asarray(d3d, dtype=float)
        pl_t, sf_t = super().pathloss(d2d, d3d, h_bs, h_ut, fc, los, u_env=u_env, h_bp=h_bp)
        hc = np.maximum(h, 1.0)
        pl_los = 28.0 + 22 * _lg(d3) + 20 * _lg(fc)
        pl_nlos = -17.5 + (46 - 7 * _lg(hc)) * _lg(d3) + 20 * _lg(40 * np.pi * fc / 3)
        sf_los = 4.64 * np.exp(-0.0066 * h)
        air = h > 22.5
        pl = np.where(air, np.where(los, pl_los, pl_nlos), pl_t)
        sf = np.where(air, np.where(los, sf_los, 6.0), sf_t)
        return pl, sf


class UMiAV(_Aerial, UMi):
    """Urban micro with aerial UEs / UAVs (TR 36.777 Annex B, UMi-AV)."""

    name = "UMi-AV"

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        h = np.asarray(h_ut, dtype=float)
        d = np.asarray(d2d_out, dtype=float)
        hc = np.clip(h, 22.5, 300.0)
        p1 = 233.98 * _lg(hc) - 0.95
        d1 = np.maximum(294.05 * _lg(hc) - 432.94, 18.0)
        return np.where(h <= 22.5, super().los_probability(d, h, h_bs), _p_los(d, p1, d1))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None, h_bp=None):
        h = np.asarray(h_ut, dtype=float)
        d3 = np.asarray(d3d, dtype=float)
        pl_t, sf_t = super().pathloss(d2d, d3d, h_bs, h_ut, fc, los, u_env=u_env, h_bp=h_bp)
        hc = np.maximum(h, 1.0)
        pl_los = np.maximum(_fspl(d3, fc), 30.9 + (22.25 - 0.5 * _lg(hc)) * _lg(d3) + 20 * _lg(fc))
        pl_nlos = np.maximum(pl_los, 32.4 + (43.2 - 7.6 * _lg(hc)) * _lg(d3) + 20 * _lg(fc))
        sf_los = np.maximum(5 * np.exp(-0.01 * h), 2.0)
        air = h > 22.5
        pl = np.where(air, np.where(los, pl_los, pl_nlos), pl_t)
        sf = np.where(air, np.where(los, sf_los, 8.0), sf_t)
        return pl, sf


class RMaAV(_Aerial, RMa):
    """Rural macro with aerial UEs / UAVs (TR 36.777 Annex B, RMa-AV)."""

    name = "RMa-AV"
    h_aerial = 10.0

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        h = np.asarray(h_ut, dtype=float)
        d = np.asarray(d2d_out, dtype=float)
        hc = np.clip(h, 10.0, 40.0)
        p1 = np.maximum(15021 * _lg(hc) - 16053, 1000.0)
        d1 = np.maximum(1350.8 * _lg(hc) - 1602, 18.0)
        p_air = np.where(h > 40.0, 1.0, _p_los(d, p1, d1))
        return np.where(h <= 10.0, super().los_probability(d, h, h_bs), p_air)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None, h_bp=None):
        h = np.asarray(h_ut, dtype=float)
        d3 = np.asarray(d3d, dtype=float)
        pl_t, sf_t = super().pathloss(d2d, d3d, h_bs, h_ut, fc, los, u_env=u_env)
        hc = np.maximum(h, 1.0)
        pl_los = np.maximum(23.9 - 1.8 * _lg(hc), 20.0) * _lg(d3) + 20 * _lg(40 * np.pi * fc / 3)
        pl_nlos = np.maximum(pl_los, -12 + (35 - 5.3 * _lg(hc)) * _lg(d3) + 20 * _lg(40 * np.pi * fc / 3))
        sf_los = 4.2 * np.exp(-0.0046 * h)
        air = h > 10.0
        pl = np.where(air, np.where(los, pl_los, pl_nlos), pl_t)
        sf = np.where(air, np.where(los, sf_los, 6.0), sf_t)
        return pl, sf


class SMaAV(SMa):
    """Suburban macro with aerial UEs / UAVs (draft TR 38.760-1 V1.0.0
    Clause A.9, SMa-AV): SMa up to 10 m, RMa-AV above."""

    name = "SMa-AV"
    h_aerial = 10.0

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._air = RMaAV()

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        h = np.asarray(h_ut, dtype=float)
        ground = super().los_probability(d2d_out, np.minimum(h, self.h_aerial), h_bs)
        return np.where(h <= self.h_aerial, ground, self._air.los_probability(d2d_out, h, h_bs))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None, h_bp=None):
        h = np.asarray(h_ut, dtype=float)
        pl_t, sf_t = super().pathloss(d2d, d3d, h_bs, np.minimum(h, self.h_aerial), fc, los, u_env=u_env)
        pl_a, sf_a = self._air.pathloss(d2d, d3d, h_bs, h, fc, los, u_env=u_env)
        return np.where(h <= self.h_aerial, pl_t, pl_a), np.where(h <= self.h_aerial, sf_t, sf_a)

    def params(self, state, fc, d2d, h_ut, h_bs):
        if float(h_ut) > self.h_aerial:
            return self._air.params(state, fc, d2d, h_ut, h_bs)
        return super().params(state, fc, d2d, h_ut, h_bs)


class UEAerial(UMiAV):
    """Link between a UE on the ground and an aerial UE or UAV (TR 38.901
    V19.6.0 Table 7.9.3-1 Case 7): the TRP link of UMi-AV with the UE in the
    place of the TRP. ``sensing`` is the scenario around it. In RMa the LOS
    probability above 10 m is that of RMa-AV (Table 7.9.3-4). For SMa the
    draft TR 38.760-1 V1.0.0 Clause A.9 names UMi-AV and no other table."""

    h_ue = 1.5   # "by setting h_BS = 1.5 m"

    def __init__(self, release: int = 19, sensing: str = "UMi"):
        super().__init__(release)
        self._rural = RMaAV() if sensing == "RMa" else None

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        p = super().los_probability(d2d_out, h_ut, self.h_ue)
        if self._rural is None:
            return p
        h = np.asarray(h_ut, dtype=float)
        return np.where(h <= 10.0, p, self._rural.los_probability(d2d_out, h))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None, h_bp=None):
        return super().pathloss(d2d, d3d, self.h_ue, h_ut, fc, los, u_env=u_env, h_bp=h_bp)

    def params(self, state, fc, d2d, h_ut, h_bs):
        return super().params(state, fc, d2d, h_ut, self.h_ue)


AERIAL = {"UMa": UMaAV, "UMi": UMiAV, "RMa": RMaAV, "SMa": SMaAV}


def aerial_scenario(base):
    """The aerial counterpart of a terrestrial UMa, UMi, RMa (TR 36.777) or
    SMa (draft TR 38.760-1) scenario object (same table release)."""
    for key, cls in AERIAL.items():
        if base.name == key or base.name.split("-")[0] == key:
            if key == "SMa":
                return cls(base.vegetation, base.h_building, base.street_width)
            sc = cls(getattr(base, "release", 19)) if key != "RMa" else cls()
            if key == "RMa":
                sc.release = getattr(base, "release", 19)
            return sc
    raise NotImplementedError(f"no aerial model for scenario {base.name!r} (UMa, UMi, RMa and SMa only)")
