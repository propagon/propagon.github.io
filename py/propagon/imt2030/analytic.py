"""IMT-2030 requirements that are calculated or inspected (Report ITU-R
M.2577-0 clauses 7.2 and 7.3).

Every function returns ``{requirement id: dict(value=..., how=..., inputs=...)}``
for :class:`~propagon.imt2030.Evaluation`."""
from __future__ import annotations

import math

import numpy as np

from .candidate import Candidate

__all__ = ["peak", "latency", "interruption", "inspection", "user_data_rate", "area_traffic_capacity",
           "energy_unloaded"]


def _item(value, how, **inputs):
    return dict(value=value, how=how, inputs=inputs)


def peak(c: Candidate) -> dict:
    """Peak spectral efficiency and peak data rate (clauses 7.2.1, 7.2.2) by
    the maximum data rate formula of 3GPP TS 38.306 clause 4.1.2, summed over
    the candidate's carriers. The spectral efficiency is that of the best
    carrier."""
    from ..system.imt2030 import peak_rate
    out = {}
    for d, layers, qm in (("DL", c.dl_layers, c.dl_qm), ("UL", c.ul_layers, c.ul_qm)):
        r = [peak_rate(layers, qm, x["bandwidth_hz"], x["scs_hz"], d, x["fr"]) for x in c.carriers]
        inputs = dict(layers=layers, bits_per_symbol=qm, code_rate_max=r[0]["r_max"], overhead=r[0]["overhead"],
                      carriers=len(r), bandwidth_mhz=c.bandwidth_hz / 1e6)
        how = "TS 38.306 clause 4.1.2 formula with its control and reference signal overhead"
        out[f"peak_se/{d}"] = _item(max(x["peak_se"] for x in r), how, **inputs)
        out[f"peak_data_rate/{d}"] = _item(sum(x["rate_gbps"] for x in r), how + ", summed over the carriers", **inputs)
    return out


def latency(c: Candidate) -> dict:
    """User plane latency (clause 7.2.6; the slower of downlink and uplink,
    mean over the arrival time) and control plane latency (clause 7.2.5)."""
    from ..stack.latency import control_plane_latency, user_plane_latency
    kw = dict(c.latency)
    try:
        up = {d: 1e3 * user_plane_latency(d, **kw) for d in ("DL", "UL")}
        cp = 1e3 * control_plane_latency(**c.control_latency)
    except TypeError as e:
        raise ValueError(f"latency or control_latency of the candidate: {e}") from None
    how = "Processing, waiting for the slot, transmission and retransmission, with the steps of 3GPP TR 37.910"
    out = {}
    for s in ("IC", "HRLLC"):
        out[f"user_latency/{s}"] = _item(max(up.values()), how, dl_ms=up["DL"], ul_ms=up["UL"], **kw)
        out[f"control_latency/{s}"] = _item(cp, "Random access and resume from the inactive state, 3GPP TR 37.910",
                                            **c.control_latency)
    return out


def interruption(c: Candidate) -> dict:
    """Mobility interruption time (clause 7.2.7), from the candidate's
    description."""
    x = c.functions.get("interruption")
    return {"interruption": _item(float(x["ms"]), x.get("evidence", ""))} if x else {}


def inspection(c: Candidate) -> dict:
    """Inspected requirements (clause 7.3): bandwidth, AI, resilience."""
    out = {"bandwidth/maximum": _item(c.bandwidth_hz / 1e6, "Aggregated carriers of the candidate",
                                      carriers=len(c.carriers)),
           "bandwidth/scalable": _item(len(set(c.bandwidths_mhz)) > 1, "Channel bandwidths of the candidate",
                                       bandwidths_mhz=list(c.bandwidths_mhz))}
    for k in ("ai", "resilience"):
        if k in c.functions:
            out[k] = _item(bool(c.functions[k]), "; ".join(c.functions[k]))
    return out


def user_data_rate(c: Candidate, p5_se: float) -> dict:
    """5th percentile downlink user data rate = bandwidth x 5th percentile
    spectral efficiency (clause 7.2.3). The spectral efficiency refers to the
    downlink part of a TDD frame; ``tdd_mbps`` in the inputs is the rate over
    all slots."""
    w, f = c.bandwidth_hz, c.frame.upper()
    share = (f.count("D") + f.count("S") * c.special[0] / 14) / len(f)
    return {"user_data_rate/DU-IC/DL": _item(p5_se * w / 1e6, "Bandwidth times 5th percentile spectral efficiency",
                                             p5_se=p5_se, bandwidth_mhz=w / 1e6, tdd_mbps=p5_se * w * share / 1e6)}


def area_traffic_capacity(c: Candidate, average_se: float, trxp: int = 12, area_m2: float = 120.0 * 50.0) -> dict:
    """Area traffic capacity = TRxP density x bandwidth x average spectral
    efficiency (clause 7.2.4) on the indoor hotspot floor."""
    v = trxp / area_m2 * c.bandwidth_hz * average_se / 1e6
    return {"area_traffic_capacity/InH-IC/DL": _item(v, "TRxP density times bandwidth times average spectral efficiency",
                                                     average_se=average_se, trxp=trxp, area_m2=area_m2,
                                                     bandwidth_mhz=c.bandwidth_hz / 1e6)}


def energy_unloaded(c: Candidate, ssb_period_ms: float = 20.0) -> dict:
    """Relative energy without load (clause 7.2.8) for the network (power
    model of 3GPP TR 38.864, a cell that only sends its synchronization
    signals and system information) and the device (TR 38.840 power model,
    idle with one paging occasion every 1.28 s), each relative to 100 %
    use of the resources."""
    from ..stack.drx import PowerModel as Phone
    from ..stack.drx import PDCCH, PDSCH, idle_study
    from ..system.energy import CommonSignals, PowerModel, _zero_run, energy
    m, sig = PowerModel(), CommonSignals(ssb_period_ms=ssb_period_ms)
    z = _zero_run(2000, 1)
    idle = float(energy(z["activity"], z["kinds"], m, sig).mean_power.mean())
    full = dict(z["activity"])
    full["dl_prb"] = np.full_like(full["dl_prb"], full["n_prb"])
    full["ul_prb"] = np.full_like(full["ul_prb"], full["n_prb"])
    busy = float(energy(full, z["kinds"], m, sig).mean_power.mean())
    phone = Phone()
    p_idle = float(idle_study(power=phone).power)
    p_full = float(phone.evaluate(np.full(2000, PDCCH | PDSCH), 0.5e-3).power)
    if not all(math.isfinite(x) and x > 0 for x in (busy, p_full)):
        raise RuntimeError("the power model returned no reference power")
    return {"energy/unloaded": _item(dict(network=idle / busy, device=p_idle / p_full),
                                     "Base station: 3GPP TR 38.864 power model; device: 3GPP TR 38.840 power model",
                                     ssb_period_ms=ssb_period_ms)}
