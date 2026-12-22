"""3GPP TR 37.885 V15.3.0 V2X sidelink (vehicle-to-vehicle) channel model.

Scenarios ``V2X-Urban`` (urban grid) and ``V2X-Highway`` for V2V, V2P and
P2P links between two moving terminals (give the transmitter a ``track`` for
dual mobility). Tables are read from ``data/tr37885_tables.json``
(Table 6.2.3-1, extracted by ``tools/extract_v2x_3d_tables.py``).

* States (Sec. 6.2): LOS, NLOS (different streets, urban only) and NLOSv
  (LOS path blocked by vehicles). Two vehicles in the same street are LOS
  or NLOSv with the probabilities of Table 6.2-1; ``street="different"``
  makes urban links NLOS. NLOSv follows the LOS generation procedure with
  its own parameter column and adds the vehicle blockage loss of Sec. 6.2.1:
  max(0, N(mu, sigma)) dB with mu = 5 (or 9) + max(0, 15 log10(d) - 41) and
  sigma = 4 (or 4.5) dB, zero when both antennas are above the blocking
  vehicle.
* Path loss (Table 6.2.1-1, fc in GHz, d3D in m): LOS/NLOSv highway
  ``32.4 + 20 log10(d) + 20 log10(fc)``, urban ``38.77 + 16.7 log10(d) +
  18.2 log10(fc)``; NLOS ``36.85 + 30 log10(d) + 18.9 log10(fc)``;
  sigma_SF 3 dB (LOS/NLOSv) and 4 dB (NLOS).
* ZOD is generated like ZOA (no ZOD offset) with a cluster ZSD of 7 deg.

The blocker height is drawn from the vehicle types of Sec. 6.1.2 (heights
1.6, 1.6 and 3 m) with the mix ``vehicle_mix`` (type 1, 2, 3 shares; the
default is dropping option A, 100 % type 2).
"""
from __future__ import annotations

import json
from importlib import resources

import numpy as np

from .tr38901 import LinkParams, Scenario, _corr, _lg

_T = None
VEHICLE_HEIGHTS = (1.6, 1.6, 3.0)        # Sec. 6.1.2 types 1-3 [m]
VEHICLE_ANTENNA_HEIGHTS = (0.75, 1.6, 3.0)
DROPPING_OPTIONS = {"A": (0.0, 1.0, 0.0), "B": (0.2, 0.6, 0.2), "C": (0.0, 0.67, 0.33)}


def tables() -> dict:
    """The TR 37.885 (V2X) parameter tables bundled with Propagon."""
    global _T
    if _T is None:
        with resources.files("propagon.data").joinpath("tr37885_tables.json").open() as fh:
            _T = json.load(fh)
    return _T


def _ev(v, l1):
    """Table entry: number or [a, b] meaning a log10(1 + fc) + b."""
    if v is None:
        return None
    return v[0] * l1 + v[1] if isinstance(v, list) else float(v)


def blockage_loss(d, h_tx, h_rx, h_blocker, rng) -> float:
    """Vehicle blockage loss of an NLOSv link (TR 37.885 Sec. 6.2.1), dB."""
    if min(h_tx, h_rx) > h_blocker:
        return 0.0
    extra = max(0.0, 15 * np.log10(max(d, 1.0)) - 41)
    mu, sd = (9.0 + extra, 4.5) if max(h_tx, h_rx) < h_blocker else (5.0 + extra, 4.0)
    return float(max(0.0, mu + sd * rng.standard_normal()))


class V2X(Scenario):
    """TR 37.885 V2V sidelink, ``environment="urban"`` or ``"highway"``."""

    h_bs_default = 1.6
    los_corr_dist = 10.0
    r_min_scatterer = 2.0
    fc_max_lsp = fc_max_pl = 100.0
    release = 15

    def __init__(self, environment: str = "urban", street: str = "same", vehicle_mix="A"):
        env = environment.lower()
        if env not in ("urban", "highway"):
            raise ValueError("environment must be 'urban' or 'highway'")
        self.env = env
        self.name = "V2X-Urban" if env == "urban" else "V2X-Highway"
        if street not in ("same", "different"):
            raise ValueError("street must be 'same' or 'different'")
        if street == "different" and env == "highway":
            raise ValueError("the highway scenario has no NLOS (different-street) state")
        self.street = street
        mix = DROPPING_OPTIONS[vehicle_mix.upper()] if isinstance(vehicle_mix, str) else vehicle_mix
        mix = np.asarray(mix, float)
        self.vehicle_mix = mix / mix.sum()

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        """Same street: the link has a LOS path (LOS or NLOSv, see
        :meth:`los_substate`); different streets (urban): NLOS."""
        d = np.asarray(d2d_out, dtype=float)
        return np.full(d.shape, 0.0 if self.street == "different" else 1.0)

    def p_los(self, d):
        """Table 6.2-1: probability of LOS (vs. NLOSv) for vehicles in the same street."""
        d = np.asarray(d, dtype=float)
        if self.env == "highway":
            a, b, c = 2.1013e-6, -0.002, 1.0193
            return np.where(d <= 475, np.minimum(1.0, a * d ** 2 + b * d + c),
                            np.maximum(0.0, 0.54 - 0.001 * (d - 475)))
        return np.minimum(1.0, 1.05 * np.exp(-0.0114 * d))

    def los_substate(self, d3d, h_rx, h_tx, rng):
        """``("LOS", 0)`` or ``("NLOSv", blockage_loss_dB)`` for a LOS-path link."""
        if rng.random() < float(self.p_los(d3d)):
            return "LOS", 0.0
        hb = VEHICLE_HEIGHTS[int(rng.choice(3, p=self.vehicle_mix))]
        return "NLOSv", blockage_loss(d3d, h_tx, h_rx, hb, rng)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        d3d = np.maximum(np.asarray(d3d, dtype=float), 1.0)
        if self.env == "highway":
            pl_los = 32.4 + 20 * _lg(d3d) + 20 * _lg(fc)
        else:
            pl_los = 38.77 + 16.7 * _lg(d3d) + 18.2 * _lg(fc)
        pl_nlos = 36.85 + 30 * _lg(d3d) + 18.9 * _lg(fc)
        return np.where(los, pl_los, pl_nlos), np.where(los, 3.0, 4.0)

    def params(self, state, fc, d2d, h_ut, h_bs):
        col = {"LOS": "LOS", "NLOS": "NLOS", "NLOSV": "NLOSv", "O2I": "NLOS"}[state.upper()]
        if self.env == "highway" and col == "NLOS":
            col = "NLOSv"
        s = tables()["states"][f"{'Urban' if self.env == 'urban' else 'Highway'}-{col}"]
        l1 = _lg(1 + fc)
        mu = {k: (_ev(v, l1) if v is not None else -np.inf) for k, v in s["mu"].items()}
        sigma = {k: (_ev(v, l1) if v is not None else 0.0) for k, v in s["sigma"].items()}
        sigma["SF"] = 3.0 if col != "NLOS" else 4.0
        if col == "NLOS":
            mu["K"], sigma["K"] = -np.inf, 0.0
        corr = {k: v for k, v in s["corr"].items() if v is not None}
        cd = {k: (v if v is not None else 50.0) for k, v in s["corr_dist"].items()}
        cd.pop("LOS", None)
        lp_state = "LOS" if col in ("LOS", "NLOSv") else "NLOS"
        return LinkParams(
            state=lp_state, mu=mu, sigma=sigma, corr=_corr(**corr), corr_dist=cd,
            r_tau=s["r_tau"], xpr_mu=s["xpr_mu"], xpr_sigma=s["xpr_sigma"],
            n_clusters=int(s["n_clusters"]), n_rays=int(s["n_rays"]),
            c_ds=s["c_ds_ns"] * 1e-9, c_asd=s["c_asd"], c_asa=s["c_asa"], c_zsa=s["c_zsa"],
            zeta=s["zeta"], zod_offset=0.0,
            extra={"c_zsd": s["c_zsd"], "substate": col, "source": "TR 37.885"},
        )


class V2XUrban(V2X):
    """TR 37.885 V2X urban grid scenario; ``street`` is ``"same"`` or ``"different"`` (vehicles on the same street or on different streets)."""
    def __init__(self, street: str = "same", vehicle_mix="A"):
        super().__init__("urban", street, vehicle_mix)


class V2XHighway(V2X):
    """TR 37.885 V2X highway scenario."""
    def __init__(self, vehicle_mix="A"):
        super().__init__("highway", "same", vehicle_mix)


SCENARIOS_37885 = {"V2X-Urban": V2XUrban, "V2X-Highway": V2XHighway}
