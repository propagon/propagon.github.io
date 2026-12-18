"""System-level checks against published calibration results.

:func:`calibrate_layout` runs a TR 38.901 Table 7.8-1 layout preset through
:func:`~propagon.system.link_budget` and compares the coupling loss and
geometry CDFs (5 to 95 percentiles) with the averages of the 3GPP companies
in the original 38.901 calibration campaign (R1-165974 / R1-165975 /
R1-1700990, bundled with Propagon as ``data/calibration_38901.json``).
"""
from __future__ import annotations

import numpy as np

from ..calibration import reference
from .budget import link_budget
from .network import Network

PERCENTILES = np.arange(5, 100, 5)


def reference_cdf(scenario: str, fc_ghz: float, metric: str):
    """3GPP average percentiles (5..95) of ``"coupling_loss"`` (dB, as a gain,
    i.e. negative) or ``"geometry"`` (dB); ``None`` if not published."""
    return reference(scenario, fc_ghz, metric, release=18)


def calibrate_layout(scenario: str = "UMa", fc: float = 6e9, drops: int = 4, ues_per_cell: int = 10,
                     seed: int = 0, release: int = 18) -> dict:
    """Coupling loss and geometry of ``Network.preset("38.901-<scenario>")``
    over ``drops`` independent drops, with the 3GPP references.

    Association follows the calibration ("based on path loss considering the
    LOS angle"), so it uses the coupling loss. ``release=18`` uses the UMa /
    UMi tables the campaign was run with."""
    net = Network.preset(f"38.901-{scenario}", fc=fc)
    rng = np.random.default_rng(seed)
    cl, geo, sinr, los = [], [], [], []
    for _ in range(drops):
        ues = net.drop_ues(ues_per_cell, rng=rng)
        lb = link_budget(net, ues, release=release, association="coupling", rng=rng)
        cl.append(lb.coupling_serving_db)
        geo.append(lb.geometry_db)
        sinr.append(lb.sinr_db())
        los.append(lb.los_serving & ~ues.indoor)
    cl, geo, sinr = np.concatenate(cl), np.concatenate(geo), np.concatenate(sinr)
    f = fc / 1e9
    out = dict(scenario=scenario, fc_ghz=f, n=len(cl), percentiles=PERCENTILES.tolist(),
               los_share=float(np.mean(np.concatenate(los))))
    for name, v in (("coupling_loss", cl), ("geometry", geo), ("sinr", sinr)):
        p = np.percentile(v, PERCENTILES)
        ref = reference_cdf(scenario, f, name) if name != "sinr" else None
        out[name] = dict(propagon=p, ref=ref,
                         median_error_db=None if ref is None else float(p[9] - ref[9]),
                         max_error_db=None if ref is None else float(np.max(np.abs(p - ref))))
    return out
