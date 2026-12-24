"""Link budget tables of a submission (Report ITU-R M.2578-0 clause 5.2.3.2).

:func:`link_budget_table` fills the template of one test environment, item by
item with the formulas the template prints, for downlink and uplink. What
M.2577-0 fixes (heights, powers, noise figures) comes from the test
configuration, the antennas from the candidate; the rest are arguments."""
from __future__ import annotations

import math

import numpy as np

from .candidate import Candidate, nr_reference
from .spec import _load, configuration

__all__ = ["link_budget_table", "shadow_margin", "format_link_budget"]

ENVIRONMENTS = ("InH-IC", "DU-IC", "RU-IC", "UMa-MC", "InF-HRLLC")


def _area_reliability(margin, sigma, exponent):
    """Share of a cell's area with coverage for a fade margin at the edge
    (log-normal shadowing, path loss exponent; Jakes' formula)."""
    a = -margin / (sigma * math.sqrt(2))
    b = 10 * exponent * math.log10(math.e) / (sigma * math.sqrt(2))
    x = (1 - 2 * a * b) / b ** 2
    tail = math.exp(min(x, 700.0)) * math.erfc((1 - a * b) / b) if x < 700 else 0.0
    return 0.5 * (math.erfc(a) + tail)


def shadow_margin(area_reliability: float, sigma_db: float, exponent: float) -> float:
    """Shadow fading margin (dB) at the cell edge that covers
    ``area_reliability`` (0 to 1) of the cell area, for the shadow fading
    standard deviation and the path loss exponent (footnote 1 of the
    template). Zero when the edge needs none."""
    if not 0 < area_reliability < 1:
        raise ValueError("area_reliability must lie between 0 and 1")
    lo, hi = -6.0 * sigma_db, 8.0 * sigma_db
    for _ in range(80):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if _area_reliability(m, sigma_db, exponent) < area_reliability else (lo, m)
    return max(0.0, hi)


def _required(rate, bandwidth, target):
    """Lowest NR MCS (TS 38.214 Table 5.1.3.1-3, which starts lowest) that
    carries ``rate`` in ``bandwidth``: modulation, code rate, spectral
    efficiency and required SNR of the coded link."""
    from ..link.abstraction import L2SModel
    from ..system.abstraction import mcs_table
    want = rate / bandwidth
    rows = [m for m in mcs_table(3) if m.qm * m.rate >= want]
    if not rows:
        raise ValueError(f"{rate:g} bit/s do not fit into {bandwidth:g} Hz with one layer")
    m = rows[0]
    tbs = max(24, int(rate * 1e-3 // 8 * 8))
    return m, L2SModel().threshold(m.qm, m.rate, target=target, tbs=tbs, n_re=max(1, math.ceil(tbs / (m.qm * m.rate))))


def _pathloss(sc, state, d2d, h_ut, h_bs, fc):
    pl, sf = sc.pathloss(np.asarray([d2d]), np.asarray([math.hypot(d2d, h_bs - h_ut)]), h_bs, np.asarray([h_ut]),
                         fc / 1e9, state == "LOS")
    return float(np.ravel(pl)[0]), float(np.ravel(sf)[0])


def link_budget_table(environment: str = "DU-IC", config: str = "A", candidate: Candidate | None = None,
                      state: str = "NLOS", rate_bps=(10e6, 1e6), bandwidth_hz=(20e6, 1.8e6),
                      control_rate_bps=(20e3, 2e3), control_bandwidth_hz=(1.08e6, 180e3), per=(0.1, 0.1),
                      control_per: float = 0.01, area_reliability: float = 0.95, speed_kmh: float = 3.0,
                      feeder_loss_db: float = 0.0, losses_db=(3.0, 1.0), interference_dbm_hz=(-169.3, -165.7),
                      implementation_margin_db: float = 2.0, harq_gain_db=(0.0, 0.5), penetration_db: float = 0.0,
                      other_gains_db: float = 0.0) -> list:
    """The template rows as ``dict(item, label, DL, UL)``. Pairs are
    (downlink, uplink). ``state``: ``"LOS"`` or ``"NLOS"``; for users inside
    buildings give the wall loss in ``penetration_db``. ``losses_db``:
    cable, connector and body losses (base station, phone).
    ``harq_gain_db``: (control, data). The array gain of the transmitter is
    that of its sub-arrays, the combining gain of the receive chains is
    part of item 28. The required SNRs are the thresholds of the NR
    low-density parity-check codes in :mod:`propagon.link` for one antenna
    in white noise; fading is not in them. Defaults of the arguments are
    this package's choices, not values of the ITU-R. The range follows from the
    path loss formula alone and can exceed the building."""
    from ..system.budget import resolve_scenario
    from .simulate import _BASE, case
    if environment not in ENVIRONMENTS:
        raise ValueError(f"M.2578-0 has link budget templates for {', '.join(ENVIRONMENTS)}")
    if state not in ("LOS", "NLOS"):
        raise ValueError("state must be 'LOS' or 'NLOS'")
    from ..system.imt2020 import CASES
    c = case(environment, config, candidate or nr_reference())
    q = configuration(environment, config)
    sc = resolve_scenario(c.get("scenario") or CASES[_BASE[environment]]["scenario"], 19)
    fc, h_bs, h_ut = c["fc"], c["h_bs"], 1.5
    n_bs, n_ue = 2 * math.prod(c["txru"]), math.prod(c["ue"])
    sub = math.prod(c["bs"]) / n_bs
    g_bs, g_ue = q["bs_element_gain_dbi"], q["ue_element_gain_dbi"]
    lossy = {}
    for i, d in enumerate(("DL", "UL")):
        down = d == "DL"
        n_tx, n_rx = (n_bs, n_ue) if down else (n_ue, n_bs)
        total = c["power_dbm"] if down else c["p_max_dbm"]
        g_tx, g_rx = (g_bs, g_ue) if down else (g_ue, g_bs)
        # total power over the simulated band; the share of the occupied resources in the downlink
        ptx = total + (10 * math.log10(min(1.0, bandwidth_hz[0] / c["bandwidth"])) if down else 0.0)
        pctl = total + (10 * math.log10(min(1.0, control_bandwidth_hz[0] / c["bandwidth"])) if down else 0.0)
        tx_gain = 10 * math.log10(sub) if down else 0.0
        rx_gain = 0.0 if down else 10 * math.log10(sub)
        tx_loss = (losses_db[0] + feeder_loss_db) if down else losses_db[1]
        rx_loss = losses_db[1] if down else losses_db[0] + feeder_loss_db
        nf = c["ue_nf"] if down else c["bs_nf"]
        n0 = 10 * math.log10(10 ** ((nf - 174.0) / 10) + 10 ** (interference_dbm_hz[i] / 10))
        m, snr = _required(rate_bps[i], bandwidth_hz[i], per[i])
        mc, snr_c = _required(control_rate_bps[i], control_bandwidth_hz[i], control_per)
        eirp = {"a": pctl + g_tx + tx_gain - tx_loss, "b": ptx + g_tx + tx_gain - tx_loss}
        noise = {"a": n0 + 10 * math.log10(control_bandwidth_hz[i]), "b": n0 + 10 * math.log10(bandwidth_hz[i])}
        sens = {"a": noise["a"] + snr_c + implementation_margin_db - harq_gain_db[0],
                "b": noise["b"] + snr + implementation_margin_db - harq_gain_db[1]}
        hw = {k: eirp[k] + g_rx + rx_gain - sens[k] for k in "ab"}
        gain = other_gains_db + 10 * math.log10(n_rx)
        def reach(k, margin):
            avail = hw[k] - margin - penetration_db + gain - rx_loss
            lo, hi = 1.0, 20e3
            for _ in range(60):
                mid = math.sqrt(lo * hi)
                lo, hi = (mid, hi) if _pathloss(sc, state, mid, h_ut, h_bs, fc)[0] <= avail else (lo, mid)
            return avail, lo
        # the margin depends on the slope of the path loss at the range of the data channel, and that range on it
        d2 = 100.0
        for _ in range(4):
            p1, sigma = _pathloss(sc, state, d2, h_ut, h_bs, fc)
            p2, _ = _pathloss(sc, state, 1.2 * d2, h_ut, h_bs, fc)
            margin = shadow_margin(area_reliability, sigma, max(1.0, (p2 - p1) / (10 * math.log10(1.2))))
            d2 = max(5.0, reach("b", margin)[1])
        avail, rng = {}, {}
        for k in "ab":
            avail[k], rng[k] = reach(k, margin)
        lossy[d] = {
            "Carrier frequency (GHz)": fc / 1e9, "BS antenna heights (m)": h_bs, "UE antenna heights (m)": h_ut,
            "Cell area reliability (%)": 100 * area_reliability,
            "Transmission bit rate for control channel (bit/s)": control_rate_bps[i],
            "Transmission bit rate for data channel (bit/s)": rate_bps[i],
            "Target packet error ratio for the required SNR in item (19a) for control channel": control_per,
            "Target packet error ratio for the required SNR in item (19b) for data channel": per[i],
            "Spectral efficiency (bit/s/Hz)": m.qm * m.rate, "Pathloss model": f"{sc.name} {state}",
            "UE speed (km/h)": speed_kmh, "Feeder loss (dB)": feeder_loss_db,
            "1": n_tx, "2": total - 10 * math.log10(n_tx), "3": ptx, "4": g_tx, "5": tx_gain, "6": pctl - ptx, "7": 0.0,
            "8": tx_loss, "9a": eirp["a"], "9b": eirp["b"], "10": n_rx, "11": g_rx + rx_gain, "12": rx_loss, "13": nf,
            "14": -174.0, "15": interference_dbm_hz[i], "16": n0, "17": bandwidth_hz[i], "18": noise["b"],
            "19a": snr_c, "19b": snr, "20": implementation_margin_db, "21a": harq_gain_db[0], "21b": harq_gain_db[1],
            "22a": sens["a"], "22b": sens["b"], "23a": hw["a"], "23b": hw["b"], "24": sigma, "25": margin, "26": 0.0,
            "27": penetration_db, "28": gain, "29a": avail["a"], "29b": avail["b"], "30a": rng["a"], "30b": rng["b"],
            "31a": math.pi * rng["a"] ** 2, "31b": math.pi * rng["b"] ** 2}
    return [dict(item=r["item"], label=r["label"], **{d: lossy[d][r["item"] or r["label"]] for d in ("DL", "UL")})
            for r in _load()["link_budget"][environment]]


def _cell(v):
    if isinstance(v, str):
        return v
    a = abs(v)
    if v == round(v):
        return f"{v:,.0f}"
    if a >= 1000:                                                    # ranges and areas: three digits are enough
        return f"{float(f'{v:.3g}'):,.0f}"
    return f"{v:.3g}" if a < 0.01 else f"{v:.1f}" if a >= 10 else f"{v:.2f}"


def format_link_budget(rows: list) -> str:
    """The rows of :func:`link_budget_table` as a Markdown table."""
    out = ["| Item | | Downlink | Uplink |", "|---|---|---:|---:|"]
    out += [f"| {'(' + r['item'] + ')' if r['item'] else ''} | {r['label']} | {_cell(r['DL'])} | {_cell(r['UL'])} |" for r in rows]
    return "\n".join(out)
