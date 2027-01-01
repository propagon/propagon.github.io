"""Base station antennas of the 3GPP study on the 6G radio (draft).

The numbers are those of TR 38.760-1 V1.0.0 (December 2026), which 3GPP has
sent out for information only: they may still change. The study ends in 2027
and no 6G radio specification exists yet. ``tools/extract_38760.py`` reads the
tables from the document into ``data/study_38760.json``.

* :func:`bs_antennas_38760`: Tables A.1-1 to A.1-6, the arrays around 700 MHz,
  2, 4, 7, 15 and 30 GHz, indoor and outdoor.
* :func:`bs_array_38760`: one of them as an antenna array whose ports are the
  transceivers.

The same draft gives the base station power model for 7 GHz
(``propagon.system.energy.PowerModel(ref_set=4)``), the traffic of immersive
games and uplink video (``XRTraffic("gaming")`` and ``XRTraffic("UL-video")``)
and the channel of drones over suburbs (:class:`propagon.scenarios.tr36777.SMaAV`).
"""
from __future__ import annotations

import json
from pathlib import Path

__all__ = ["load_38760", "bs_antennas_38760", "bs_array_38760", "CARRIERS_38760"]

DATA = Path(__file__).resolve().parent.parent / "data" / "study_38760.json"
_REF = None

#: nominal frequency (Hz) of the carriers the draft calls "around ..."
CARRIERS_38760 = {"700MHz": 0.7e9, "2GHz": 2e9, "4GHz": 4e9, "7GHz": 7e9, "15GHz": 15e9, "30GHz": 30e9}


def load_38760() -> dict:
    """The numbers read from TR 38.760-1 V1.0.0 (draft)."""
    global _REF
    if _REF is None:
        with open(DATA, encoding="utf-8") as f:
            _REF = json.load(f)
    return _REF


def bs_antennas_38760(carrier: str, place: str = "outdoor") -> dict:
    """The combinations of the draft for ``carrier`` (a key of
    :data:`CARRIERS_38760`) and ``place`` (``"outdoor"`` or ``"indoor"``) by
    their number: ``bs`` (M, N, P) of one panel, ``panels`` (Mg, Ng), ``txru``
    (Mp, Np), ``spacing`` (dH, dV) in wavelengths, ``elements``, ``n_txru``,
    and whether the table calls it ``baseline`` or ``optional``."""
    t = load_38760()["bs_antennas"]
    if carrier not in t:
        raise ValueError(f"unknown carrier {carrier!r}; choose from {list(t)}")
    if place not in t[carrier]:
        raise ValueError(f"the draft has no {place!r} arrays at {carrier}, only {list(t[carrier])}")
    return {int(k): dict(v) for k, v in t[carrier][place].items()}


def bs_array_38760(carrier: str, combination: int, place: str = "outdoor", tilt: float = 90.0, fc: float | None = None):
    """Array of a combination of TR 38.760-1 (draft) with one port per
    transceiver (its sub-array steered to the zenith angle ``tilt`` in degrees,
    90 = broadside). ``fc`` replaces the nominal frequency.

    The element is the one of TR 38.901 Table 7.3-1 (65 degrees, 8 dBi) outdoors
    and the ceiling element of Report ITU-R M.2412 (90 degrees, 5 dBi) indoors;
    the draft leaves the electrical tilt to the companies. Arrays of several
    panels (some at 15 and 30 GHz) raise ``NotImplementedError``, because the
    draft gives no distance between the panels."""
    from .imt2020 import bs_array_imt2020
    combos = bs_antennas_38760(carrier, place)
    if combination not in combos:
        raise ValueError(f"combination must be one of {list(combos)} for {carrier} {place}")
    c = combos[combination]
    if tuple(c["panels"]) != (1, 1):
        raise NotImplementedError("arrays of several panels: the draft gives no distance between the panels")
    case = dict(bs=tuple(c["bs"]), spacing=tuple(c["spacing"]), txru=tuple(c["txru"]), tilt=float(tilt), beams=None,
                fc=float(fc or CARRIERS_38760[carrier]), element="sector" if place == "outdoor" else "ceiling",
                name=f"38.760-1 {carrier} {place} {combination}")
    arr, _, _ = bs_array_imt2020(case)
    return arr
