"""Urban macro cells measured in Dresden (2.53 GHz) and Berlin (2.68 GHz).

``Dresden-UMa`` and ``Berlin-UMa`` use the parameters of S. Jaeckel,
"Quasi-deterministic channel modeling and experimental validation in cooperative
and massive MIMO deployment topologies", Ph.D. thesis, TU Ilmenau, 2017, Tables
4.2 and 4.3 (``data/measured_uma_tables.json``, extracted by
``tools/extract_measured_uma_tables.py``). They were fitted until the model
reproduced the measured spreads.

* NLOS links keep a weak direct path: their K factor has a median of -10.4 dB
  (Dresden) and -6.3 dB (Berlin).
* Paths are generated so that every link meets its drawn delay and angular
  spreads (Chapter 2 of the thesis, the method mmMAGIC D2.2 also describes); all 20
  sub-paths of a path share its delay.
* The path loss is ``A lg(d / km) + B`` at the measured frequency. Other
  frequencies add 20 lg(f / f0), which is Propagon's extension.
* The LOS probability is the share of the measured track in line of sight: 22 % in
  Dresden and 51 % in Berlin (``p_los`` changes it).

The thesis does not list the per-path shadowing; the 3 dB of WINNER II C2, the model it
extends, is used. The base stations stood 27-55 m (Dresden) and 49-84 m (Berlin) high. Berlin angular
spreads are averages of other campaigns, because its antennas could not resolve angles.
"""
from __future__ import annotations

import json
from importlib import resources

import numpy as np

from .tr38901 import LSP_NAMES, LinkParams, Scenario, _corr

_T = None


def tables() -> dict:
    """The Dresden and Berlin values of the thesis bundled with Propagon."""
    global _T
    if _T is None:
        with resources.files("propagon.data").joinpath("measured_uma_tables.json").open() as fh:
            _T = json.load(fh)
    return _T


class MeasuredUMa(Scenario):
    """Base class of the measured urban macro scenarios."""

    key = ""
    f0 = 2.6                    # measured frequency [GHz]
    release = 0
    p_los = 0.5
    fc_min = 2.0
    fc_max_lsp = fc_max_pl = 3.0

    def __init__(self, p_los: float | None = None):
        if p_los is not None:
            self.p_los = float(p_los)

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        return np.full(np.shape(d2d_out), self.p_los)

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        t = tables()["states"]
        lg = np.log10(np.maximum(np.asarray(d3d, dtype=float), 1.0) / 1000.0)
        a, b = t[self.key + "-LOS"], t[self.key + "-NLOS"]
        pl = np.where(los, a["pl_a"] * lg + a["pl_b"], b["pl_a"] * lg + b["pl_b"])
        return pl + 20 * np.log10(fc / self.f0), np.where(los, a["sigma"]["SF"], b["sigma"]["SF"])

    def params(self, state, fc, d2d, h_ut, h_bs) -> LinkParams:
        if state not in ("LOS", "NLOS"):
            raise ValueError(f"{self.name} was measured outdoors only")
        s = tables()["states"][f"{self.key}-{state}"]
        corr = {k.replace("-", "_").lower(): v for k, v in s["corr"].items()}
        return LinkParams(
            state=state, mu={n: s["mu"][n] for n in LSP_NAMES if n != "SF"},
            sigma={n: s["sigma"][n] for n in LSP_NAMES}, corr=_corr(**corr),
            corr_dist=dict(s["corr_dist"]), r_tau=s["r_tau"], xpr_mu=s["mu"]["XPR"],
            xpr_sigma=s["sigma"]["XPR"], n_clusters=int(s["n_clusters"]), n_rays=20, c_ds=0.0,
            c_asd=s["c_asd"], c_asa=s["c_asa"], c_zsa=s["c_zsa"], zeta=3.0,
            extra=dict(matched=True, nlos_k=True, c_zsd=s["c_zsd"], source="Jaeckel 2017"))


class DresdenUMa(MeasuredUMa):
    """Dresden, 2.53 GHz, three base stations around the university campus."""

    name, key, f0 = "Dresden-UMa", "Dresden", 2.53
    h_bs_default = 45.0
    p_los = 0.22


class BerlinUMa(MeasuredUMa):
    """Berlin, 2.68 GHz, multi-cell testbed."""

    name, key, f0 = "Berlin-UMa", "Berlin", 2.68
    h_bs_default = 65.0
    p_los = 0.51


SCENARIOS_MEASURED = {c.name: c for c in (DresdenUMa, BerlinUMa)}
