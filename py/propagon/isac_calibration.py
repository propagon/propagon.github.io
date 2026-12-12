"""ISAC calibration (TR 38.901 V19.5.0 Clause 7.9.6) against 3GPP R1-2509126.

``run_isac_calibration`` drops one sensing target per drop in the 3GPP
calibration layouts (Tables 7.9.6.1-2/4 and 7.9.6.2-2/4), selects the best
N = 4 STX-SRX pairs by the large-scale power scaling factor of the target
channel, and returns the CDFs of the metrics the campaign reports:

* large-scale calibration (``full=False``): coupling loss of the target
  channel (path losses, shadowing, sigma_M) and, for monostatic modes, of the
  background channel between the STX and one reference point;
* full calibration (``full=True``): coupling loss including fast fading with
  single dual-polarised isotropic antennas, delay spread and angle spreads of
  the target channel, and of each background reference point.

Reference curves are the median over companies of R1-2509126, bundled in
``propagon/data/calibration_isac.json`` (``tools/extract_isac_calibration.py``).
Covered cases: Human-UMa, Human-UMi, Human-InH, Human-InF-SH and AGV-InF-SH.
UEs are dropped outdoors (UMa/UMi) and their O2I loss is not modelled.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .antenna import AntennaArray
from .isac import ISACSimulation, SensingNode, SensingTarget, sigma_m_dbsm
from .layout import drop_in_hexagon, hex_sites
from .metrics import circular_angle_spread, rms_delay_spread

DATA = Path(__file__).parent / "data" / "calibration_isac.json"
PERCENTILES = np.arange(5, 100, 5)
MODES = ("TRPmo", "TRP-TRP", "TRP-UE", "UE-UE", "UEmo")

CASES = {
    # scenario, target kind, layout
    "Human-UMa": ("UMa", "human", "UMa"),
    "Human-UMi": ("UMi", "human", "UMi"),
    "Human-InH": ("InH-Office-Open", "human", "InH"),
    "Human-InF-SH": ("InF-SH", "human", "InF"),
    "AGV-InF-SH": ("InF-SH", "agv", "InF"),
}


def reference(case: str, kind: str, sheet: str, metric: str):
    """Reference 5..95 percentiles, e.g. ``reference("Human-UMa", "LS",
    "TRPmo(t)-6GHz", "coupling_loss")``, or ``None``."""
    ref = json.loads(DATA.read_text(encoding="utf-8"))
    v = ref.get(f"{case}/{kind}/{sheet}/{metric}")
    return None if v is None else np.asarray(v)


def _layout(layout, rng):
    """TRP positions (S, 3), UE positions (U, 3), target sampler, min TRP distance."""
    if layout in ("UMa", "UMi"):
        isd, h, dmin = (500.0, 25.0, 35.0) if layout == "UMa" else (200.0, 10.0, 10.0)
        sites = hex_sites(2, isd)
        trp = np.c_[sites, np.full(len(sites), h)]
        ue = np.concatenate([drop_in_hexagon(10, isd, rng, dmin) + s for s in sites])
        ue = np.c_[ue, np.full(len(ue), 1.5)]

        def target():
            return np.r_[drop_in_hexagon(1, isd, rng, dmin)[0], 0.0]
        return trp, ue, target, dmin, isd
    if layout == "InH":
        xs = np.arange(-50, 51, 20.0)
        trp = np.array([(x, y, 3.0) for y in (-10.0, 10.0) for x in xs])
        ue = np.c_[rng.uniform(-60, 60, 20), rng.uniform(-25, 25, 20), np.ones(20)]

        def target():
            return np.array([rng.uniform(-50, 50), rng.uniform(-10, 10), 0.0])
        return trp, ue, target, 0.0, None
    # InF-SH: 300 x 150 x 10 m hall, 18 BSs on a 50 m lattice, 25 m from the walls
    trp = np.array([(x, y, 8.0) for y in (-50.0, 0.0, 50.0) for x in np.arange(-125, 126, 50.0)])
    ue = np.c_[rng.uniform(-150, 150, 30), rng.uniform(-75, 75, 30), np.full(30, 1.5)]

    def target():
        return np.array([rng.uniform(-125, 125), rng.uniform(-50, 50), 0.0])
    return trp, ue, target, 0.0, None


def _spreads(ch, comp, point=None):
    sel = ch.component == comp
    if point is not None:
        sel &= ch.point == point
    p = ch.path_powers()[sel]
    if p.size == 0 or p.sum() <= 0:
        return None
    dep, arr = ch.info["dep"][sel], ch.info["arr"][sel]
    zd, ad = np.rad2deg(np.arccos(np.clip(dep[:, 2], -1, 1))), np.rad2deg(np.arctan2(dep[:, 1], dep[:, 0]))
    za, aa = np.rad2deg(np.arccos(np.clip(arr[:, 2], -1, 1))), np.rad2deg(np.arctan2(arr[:, 1], arr[:, 0]))
    return dict(coupling_loss=10 * np.log10(p.sum()), ds=rms_delay_spread(ch.delays[sel], p) * 1e9,
                asd=circular_angle_spread(ad, p), zsd=circular_angle_spread(zd, p),
                asa=circular_angle_spread(aa, p), zsa=circular_angle_spread(za, p))


def run_isac_calibration(case: str = "Human-UMa", mode: str = "TRPmo", fc: float = 6e9,
                         n_drops: int = 200, full: bool = False, seed: int = 0,
                         release: int = 18, n_best: int = 4) -> dict:
    """Run one ISAC calibration case; returns ``{metric: values}`` for the
    target channel (``"t/<metric>"``) and the monostatic background
    (``"b/<metric>"``). ``release=18`` uses the 38.901 tables that the 3GPP
    campaign was run with."""
    if case not in CASES or mode not in MODES:
        raise ValueError(f"case in {sorted(CASES)}, mode in {MODES}")
    scen, kind, layout = CASES[case]
    rng = np.random.default_rng(seed)
    sm = sigma_m_dbsm(kind)
    # power scaling factor: L = PL1 + PL2 + 10 lg(c^2 / (4 pi f^2)) - 10 lg(sigma_M) - SF1 - SF2
    const = 10 * np.log10((299_792_458.0 / fc) ** 2 / (4 * np.pi)) - sm
    arr = AntennaArray.omni("VH")
    res = {}

    def add(k, v):
        res.setdefault(k, []).append(v)

    for drop in range(n_drops):
        trp, ue, tsample, dmin, isd = _layout(layout, rng)
        sim = ISACSimulation(scen, fc, seed=int(rng.integers(2 ** 31)), release=release, isd=isd)
        sim.cache = {}
        tpos = tsample()
        if mode.startswith("TRP") and dmin > 0:
            while np.min(np.hypot(*(trp[:, :2] - tpos[:2]).T)) < dmin:
                tpos = tsample()
        tg = SensingTarget(tpos, kind)
        sp = tg.scattering_points()[0][0]

        def node(p, k):
            return SensingNode(p, k, array=arr)

        def link_loss(n):
            sc, _, mods = sim._model(n.kind, "ue")
            lk = sim._draw(sc, mods, n.position, sp, target_ut=True, clusters=False)
            return lk["pl"] - lk["sf"]

        trps = [node(p, "trp") for p in trp]
        ues = [node(p, "ue") for p in ue]
        ues = [u for u in ues if np.hypot(*(u.position[:2] - sp[:2])) >= 1.0]
        if mode == "TRPmo":
            pairs = [(t, None) for t in trps]
        elif mode == "UEmo":
            pairs = [(u, None) for u in ues]
        elif mode == "TRP-TRP":
            pairs = list(combinations(trps, 2))
        elif mode == "TRP-UE":
            pairs = [(t, u) for t in trps for u in ues]
        else:
            pairs = list(combinations(ues, 2))
        cache = {}

        def L(n):
            k = id(n)
            if k not in cache:
                cache[k] = link_loss(n)
            return cache[k]
        loss = np.array([2 * L(a) if b is None else L(a) + L(b) for a, b in pairs])
        best = np.argsort(loss)[:n_best]
        for i in best:
            a, b = pairs[i]
            if not full:
                add("t/coupling_loss", -(loss[i] + const))
                continue
            ch = sim.run(a, b, [tg], background=False)
            s = _spreads(ch, 0)
            if s:
                for k, v in s.items():
                    add("t/" + k, v)
        if mode in ("TRPmo", "UEmo"):
            a = pairs[best[0]][0]
            if not full:
                bk = sim._background(a, a, True)
                add("b/coupling_loss", -bk[0]["ls"]["loss"])
            else:
                ch = sim.run(a, None, [], background=True)
                add("b/coupling_loss", ch.power_db(-1))
                for r in range(3):
                    s = _spreads(ch, -1, r)
                    if s:
                        for k, v in s.items():
                            if k != "coupling_loss":
                                add("b/" + k, v)
    return {k: np.asarray(v) for k, v in res.items()}


def sheet_name(mode: str, part: str, fc: float) -> str:
    """R1-2509126 sheet for a mode (``part`` 't' target or 'b' background)."""
    f = f"{fc / 1e9:g}GHz"
    if mode in ("TRPmo", "UEmo"):
        return f"{mode}({part})-{f}"
    return f"{mode}-{f}"
