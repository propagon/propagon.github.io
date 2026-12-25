"""IMT-2020 spectral efficiency of massive MU-MIMO (Propagon System 1.2, System 2.0 module 2).

Before 3GPP submitted 5G NR to ITU-R, the companies of the self-evaluation
simulated the downlink average spectral efficiency (bit/s/Hz/TRxP) and the
5th percentile user spectral efficiency (bit/s/Hz) of the eMBB test
environments of Report ITU-R M.2412-0 with full-buffer traffic. TR 37.910
Clause 5.4 prints the company means; the workbooks of its Annex B.4.1
(attachment ``B.4.1_eMBB_SE.zip``) hold every company's value, their
simulation assumptions and their overhead. Propagon bundles the results in
``data/se_imt2020.json`` (``tools/extract_imt2020_se.py``).

:func:`evaluate_se` rebuilds one TDD massive MU-MIMO configuration with
:class:`~propagon.system.MUMIMOSimulation` and returns both numbers next to
the companies' results::

    from propagon.system import evaluate_se
    res = evaluate_se("DenseUrban-A-32T", drops=1, n_slots=300)
    print(res.table())

Cases (channel model B, TDD 30 kHz, 20 MHz with 51 PRBs, DDDSU with
S = 10 DL : 2 GP : 2 UL symbols, reciprocity precoding from SRS, see
:data:`SE_CASES`): ``"InH-A-12-32T"`` (Indoor Hotspot, 12 TRxP, 32 TXRU),
``"DenseUrban-A-32T"`` / ``"DenseUrban-A-64T"`` (macro layer, 32 or 64
TXRU), ``"Rural-A-8T"`` (700 MHz, 8 TXRU, 2-antenna UEs), ``"Rural-B-32T"``
(4 GHz, 32 TXRU) and ``"Rural-C-8T"`` (700 MHz, 6 km LMLC, 8 TXRU).

Method:

* Layout, users, propagation and attachment as in the IMT-2020 calibration
  (:mod:`propagon.system.imt2020`, RP-180524) with the power of the 20 MHz
  TDD carrier (M.2412-0 Table 5: InH 24 dBm, Dense Urban 44 dBm, Rural
  49 dBm), the speeds of M.2412-0 Table 5 (indoor 3 km/h, in-car 30 km/h or
  120 km/h in Rural A and B) and 10 users per TRxP.
* BS arrays of (M, N, P) cross-polarized elements whose TXRUs are vertical
  sub-arrays with the electronic tilt of the TR 37.910 DL_Para sheets
  (Dense Urban 105 degrees, Rural 100 or 96 degrees, Indoor 90 degrees),
  e.g. (8, 8, 2; 2, 8) = 32 TXRUs of 4 elements; UEs with 4 (Rural A: 2)
  cross-polarized omnidirectional antennas.
* The DL_Para assumptions: up to 12 MU layers (8 with 8 TXRUs), up to 4 SU
  layers (2 with 2 antennas), PRB bundling of 4 PRBs, SRS on all UE
  antennas with 2 symbols every 5 slots, CSI-IM every 5 slots, one codeword
  for up to 4 layers, proportional fair scheduling, MMSE-IRC receivers.
* Spectral efficiency (TR 37.910 Clause 5.1 and the DL_OH sheets): the
  overhead OH is the share of the resource elements of the effective
  bandwidth-time product (51 PRBs, the DL symbols plus half the guard
  period) that carry no data: DM-RS, CSI-RS, CSI-IM, TRS, SSB, two PDCCH
  symbols per DL slot and half the guard period (:func:`nr_overhead`, with
  the DM-RS of the simulated layers: 12 resource elements per PRB for up to
  6 co-scheduled layers, 24 above). With b the delivered bits per data
  resource element of the simulation, SE = b (1 - OH) (1 - GB) 14 / 15,
  where GB = 1 - 51 x 12 x 30 kHz / 20 MHz = 8.2 % is the guard band and
  14 / 15 the OFDM symbols per 1 / SCS of time (the same normalization as
  the companies' "OH2" values). The user SE uses the user's bits.

Results run for ``n_slots`` slots after ``warmup`` slots (the proportional
fair averages settle); the bits are counted when the transport block is
acknowledged.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .budget import link_budget
from .fading import NetworkChannel
from .imt2020 import CASES, bs_array_imt2020, network_imt2020, ue_array_imt2020
from .mimo import MUMIMOSimulation

__all__ = ["SE_CASES", "SEResult", "evaluate_se", "nr_overhead", "reference_se"]

DATA = Path(__file__).resolve().parent.parent / "data" / "se_imt2020.json"
_REF = None

_TDD = dict(bandwidth=20e6, n_prb=51, scs=30e3, frame="DDDSU", special=(10, 2, 2))

#: The configurations (TR 37.910 Annex B.4.1 workbooks, channel model B,
#: TDD 30 kHz DDDSU). ``calibration``: the layout of :data:`CASES` it builds
#: on; ``bs``: (M, N, P), ``txru``: (M_p, N_p) TXRUs per polarization,
#: ``tilt``: electronic tilt (degrees, LCS); ``ue``: (M, N, P); ``workbook`` /
#: ``sheet`` / ``row``: the results row; ``oh_rows``: the DL_OH rows of the
#: same companies (same antenna count and frame); ``max_layers`` /
#: ``su_max_rank``: the DL_Para MU and SU dimensions.
SE_CASES = {
    "InH-A-12-32T": dict(_TDD, calibration="InH-A-12", workbook="InH-eMBB", sheet="Results_4GHz_12TRxP", row=18,
                         power_dbm=24.0, bs=(4, 4, 2), spacing=(0.5, 0.5), txru=(4, 4), tilt=90.0, ue=(1, 2, 2),
                         max_layers=12, su_max_rank=4, oh_rows=(53, 55, 57, 203), speed_kmh=(3.0, 3.0, 3.0)),
    "DenseUrban-A-32T": dict(_TDD, calibration="DenseUrban-A", workbook="DenseUrban-eMBB", sheet="Results_4GHz",
                             row=29, power_dbm=44.0, bs=(8, 8, 2), spacing=(0.5, 0.8), txru=(2, 8), tilt=105.0,
                             ue=(1, 2, 2), max_layers=12, su_max_rank=4, oh_rows=(55, 57, 178),
                             speed_kmh=(3.0, 3.0, 30.0)),
    "DenseUrban-A-64T": dict(_TDD, calibration="DenseUrban-A", workbook="DenseUrban-eMBB", sheet="Results_4GHz",
                             row=35, power_dbm=44.0, bs=(12, 8, 2), spacing=(0.5, 0.8), txru=(4, 8), tilt=105.0,
                             ue=(1, 2, 2), max_layers=12, su_max_rank=4, oh_rows=(56, 58),
                             speed_kmh=(3.0, 3.0, 30.0)),
    "Rural-A-8T": dict(_TDD, calibration="Rural-A", workbook="Rural-eMBB", sheet="Results_700MHz", row=31,
                       power_dbm=49.0, bs=(8, 4, 2), spacing=(0.5, 0.8), txru=(1, 4), tilt=100.0, ue=(1, 1, 2),
                       max_layers=8, su_max_rank=2, oh_rows=(91, 98, 99, 170), speed_kmh=(3.0, 3.0, 120.0)),
    "Rural-B-32T": dict(_TDD, calibration="Rural-B", workbook="Rural-eMBB", sheet="Results_4GHz", row=29,
                        power_dbm=49.0, bs=(8, 8, 2), spacing=(0.5, 0.8), txru=(2, 8), tilt=100.0, ue=(1, 2, 2),
                        max_layers=12, su_max_rank=4, oh_rows=(93, 100, 163, 171), speed_kmh=(3.0, 3.0, 120.0)),
    "Rural-C-8T": dict(_TDD, calibration="Rural-C", workbook="Rural-eMBB", sheet="Results_LMLC", row=25,
                       power_dbm=49.0, bs=(8, 4, 2), spacing=(0.5, 0.8), txru=(1, 4), tilt=96.0, ue=(1, 2, 2),
                       max_layers=8, su_max_rank=4, oh_rows=(94, 98, 101, 170), speed_kmh=(3.0, 3.0, 30.0)),
}


def _load():
    global _REF
    if _REF is None:
        with open(DATA, encoding="utf-8") as f:
            _REF = json.load(f)
    return _REF


def _layout(case: str) -> dict:
    """The calibration case dict with the SE case's carrier, power and arrays."""
    s = _se_case(case)
    c = dict(CASES[s["calibration"]])
    c.update(name=s.get("name", case), power_dbm=s["power_dbm"], bandwidth=s["bandwidth"], bs=s["bs"],
             spacing=s["spacing"], txru=s["txru"], tilt=s["tilt"], beams=None, ue=s["ue"])
    for k in ("fc", "isd", "h_bs", "bs_nf", "ue_nf"):                 # optional overrides (IMT-2030 cases)
        if k in s:
            c[k] = s[k]
    c["drop"] = dict(c["drop"], speed_kmh=tuple(s["speed_kmh"]), **s.get("drop", {}))
    return c


def _se_case(case) -> dict:
    """A case of :data:`SE_CASES` by name, or a case dict of the same form."""
    if isinstance(case, dict):
        return case
    if case not in SE_CASES:
        raise ValueError(f"unknown case {case!r}; choose from {sorted(SE_CASES)}")
    return SE_CASES[case]


# --------------------------------------------------------------------------- #
# Reference values
# --------------------------------------------------------------------------- #

def reference_se(case: str) -> dict:
    """The 3GPP results of ``case``: ``avg`` / ``p5`` dicts with the
    ``companies`` (name: value), ``mean``, ``min``, ``max`` and ``n``;
    ``requirement`` (the ITU-R M.2410 values); ``overhead``: the
    companies' DL overhead rows (``company``, ``antenna``, ``oh2_percent``)
    and their ``min`` / ``mean`` / ``max`` in percent; the row descriptors."""
    if case not in SE_CASES:
        raise ValueError(f"unknown case {case!r}; choose from {sorted(SE_CASES)}")
    s = SE_CASES[case]
    env = _load()["environments"][s["workbook"]]
    row = next(r for r in env["results"][s["sheet"]] if r["row"] == s["row"] and r["link"] == "DL")
    oh = [r for r in env["dl_overhead"] if r["row"] in s["oh_rows"]]
    v = np.array([r["oh2_percent"] for r in oh])
    return dict(avg=row["B"]["avg"], p5=row["B"]["p5"], requirement=row["requirement"],
                antenna=row["antenna"], scheme=row["scheme"], frame=row["frame"], numerology=row["numerology"],
                sheet=s["sheet"], row=s["row"], workbook=s["workbook"],
                overhead=dict(rows=[dict(company=r["company"], antenna=r.get("antenna"),
                                         oh2_percent=round(r["oh2_percent"], 3), row=r["row"]) for r in oh],
                              min=float(v.min()), mean=float(v.mean()), max=float(v.max())))


# --------------------------------------------------------------------------- #
# Overhead
# --------------------------------------------------------------------------- #

def nr_overhead(dmrs_re_per_prb: float = 12.0, n_prb: int = 51, frame: str = "DDDSU", special=(10, 2, 2),
                scs: float = 30e3, csirs_ports: int = 32, csi_period: int = 5, csi_im_re: int = 4,
                trs_re_per_prb: float = 6.0, ssb_re: float = 480.0, pdcch_symbols: int = 2,
                gp_dl_share: float = 0.5, duration_ms: float = 10.0) -> dict:
    """Downlink overhead by the method of the TR 37.910 DL_OH sheets, per
    ``duration_ms``: resource elements of the effective bandwidth-time
    product (``n_prb`` PRBs over the D symbols, the S slot's DL symbols and
    ``gp_dl_share`` of its guard symbols) and those without data: DM-RS
    (``dmrs_re_per_prb`` per PRB and DL slot), CSI-RS (one RE per port and
    PRB every ``csi_period`` slots), CSI-IM (``csi_im_re`` per PRB every
    ``csi_period`` slots), TRS (``trs_re_per_prb`` per PRB), SSB
    (``ssb_re``), PDCCH (``pdcch_symbols`` per D and S slot) and the DL
    share of the guard period. ``special``: (DL, GP, UL) symbols of the S
    slot. The defaults are the assumptions of Huawei's 32T4R Dense Urban row
    (20 MHz, 30 kHz, 10 ms: SSB and TRS every 20 ms), which reproduce its
    34.75 % with that row's 14922 DM-RS resource elements (18.29 per PRB and
    DL slot). Returns ``overhead`` (fraction), ``total_re``, the RE count of
    every part and ``dl_slots``."""
    n_slots = int(round(duration_ms * scs / 15e3))
    f = frame.upper()
    pattern = (f * (n_slots // len(f) + 1))[:n_slots]
    nD, nS = pattern.count("D"), pattern.count("S")
    sd, sg, _ = special
    sc = 12 * n_prb
    total = sc * (14 * nD + nS * (sd + gp_dl_share * sg))
    n_csi = n_slots / float(csi_period)
    parts = dict(dmrs=dmrs_re_per_prb * n_prb * (nD + nS), csirs=csirs_ports * n_prb * n_csi,
                 csi_im=csi_im_re * n_prb * n_csi, trs=trs_re_per_prb * n_prb, ssb=float(ssb_re),
                 pdcch=pdcch_symbols * sc * (nD + nS), gp=gp_dl_share * sg * sc * nS)
    oh = sum(parts.values()) / total
    return dict(overhead=float(oh), total_re=float(total), dl_slots=nD + nS, **{k: float(v) for k, v in parts.items()})


def _normalization(n_prb: int, scs: float, bandwidth: float) -> float:
    """(1 - GB) x 14 / 15: data-carrying REs per second and Hz of the carrier
    per unit of (1 - OH), for normal cyclic prefix."""
    return n_prb * 12 * scs / bandwidth * 14.0 / 15.0


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

@dataclass
class SEResult:
    """Result of :func:`evaluate_se`: ``user_se`` (bit/s/Hz per user,
    pooled over the drops), ``cell_se`` (bit/s/Hz/TRxP of every drop),
    ``overhead`` (fraction, from the simulated DM-RS), the bits per data
    resource element ``b_per_re`` of every drop and run statistics in
    ``info``."""

    case: str
    user_se: np.ndarray
    cell_se: np.ndarray
    overhead: float
    b_per_re: np.ndarray
    n_drops: int
    n_ues: int
    info: dict = field(default_factory=dict)

    @property
    def avg(self) -> float:
        """Average spectral efficiency (bit/s/Hz/TRxP), mean over the drops."""
        return float(np.mean(self.cell_se))

    @property
    def p5(self) -> float:
        """5th percentile user spectral efficiency (bit/s/Hz)."""
        return float(np.percentile(self.user_se, 5))

    def reference(self) -> dict:
        return reference_se(self.case)

    def within_range(self) -> dict:
        """Whether the average and the 5 % value lie between the lowest and
        the highest company."""
        r = self.reference()
        return dict(avg=bool(r["avg"]["min"] - 1e-9 <= self.avg <= r["avg"]["max"] + 1e-9),
                    p5=bool(r["p5"]["min"] - 1e-9 <= self.p5 <= r["p5"]["max"] + 1e-9))

    def summary(self) -> dict:
        r = self.reference()
        out = dict(case=self.case, users=int(self.n_ues), drops=int(self.n_drops),
                   avg_se=round(self.avg, 3), ref_avg_mean=round(r["avg"]["mean"], 3),
                   ref_avg_range=[round(r["avg"]["min"], 3), round(r["avg"]["max"], 3)],
                   avg_error_percent=round(100 * (self.avg / r["avg"]["mean"] - 1), 1),
                   p5_se=round(self.p5, 4), ref_p5_mean=round(r["p5"]["mean"], 4),
                   ref_p5_range=[round(r["p5"]["min"], 4), round(r["p5"]["max"], 4)],
                   p5_error_percent=round(100 * (self.p5 / r["p5"]["mean"] - 1), 1),
                   companies=int(r["avg"]["n"]), within_range=self.within_range(),
                   requirement=r["requirement"],
                   overhead_percent=round(100 * self.overhead, 2),
                   ref_overhead_percent=[round(r["overhead"]["min"], 2), round(r["overhead"]["max"], 2)])
        for k in ("mean_layers", "mean_users", "initial_bler", "dmrs_re_per_prb", "srs_nmse_db", "seconds"):
            if k in self.info:
                out[k] = self.info[k]
        return out

    def table(self) -> str:
        r = self.reference()
        s = self.summary()
        rows = [f"{self.case}: {self.n_ues} users, {self.n_drops} drop(s); overhead {s['overhead_percent']} % "
                f"(companies {s['ref_overhead_percent'][0]}..{s['ref_overhead_percent'][1]} %)",
                f"{'metric':22s} {'Propagon':>9s} {'3GPP mean':>10s} {'companies':>15s} {'n':>3s}"]
        for key, name, val in (("avg", "avg SE [b/s/Hz/TRxP]", self.avg), ("p5", "5% user SE [b/s/Hz]", self.p5)):
            x = r[key]
            rows.append(f"{name:22s} {val:9.3f} {x['mean']:10.3f} {x['min']:7.3f}..{x['max']:<7.3f} {x['n']:3d}")
        return "\n".join(rows)


def evaluate_se(case: str = "DenseUrban-A-32T", drops: int = 1, n_slots: int = 300, warmup: int = 100,
                ues_per_trxp: int = 10, seed: int = 0, n_sites: int = 3, n_links: int = 4, release: int = 18,
                csi: str = "srs", **sim_kw) -> SEResult:
    """Average and 5th percentile user spectral efficiency of ``case`` (a key
    of :data:`SE_CASES`, see the module docstring): ``drops`` independent
    drops of ``ues_per_trxp`` users per TRxP, each simulated for ``warmup``
    + ``n_slots`` slots with full buffers, the bits counted over the last
    ``n_slots``. ``n_sites``: sites with explicit fast fading per user;
    ``n_links``: cells whose precoded interference the receiver sees
    explicitly (the others add white interference of their mean power);
    ``csi``: ``"srs"`` or ``"ideal"``; ``release``: the TR 38.901 tables
    (18 as in the calibration). Other keywords go to
    :class:`~propagon.system.MUMIMOSimulation` (e.g. ``max_layers``,
    ``mu_max_rank``, ``precoder``)."""
    s = _se_case(case)
    c = _layout(case)
    rng = np.random.default_rng(seed)
    net = network_imt2020(c)
    arr, _, n_txru = bs_array_imt2020(c)
    ue_arr = ue_array_imt2020(c)
    norm = _normalization(s["n_prb"], s["scs"], s["bandwidth"])
    kw = dict(max_layers=s["max_layers"], su_max_rank=s["su_max_rank"], frame=s["frame"], csi=csi)
    kw.update(sim_kw)
    user_se, cell_se, bpr, dmrs, ohs, nmse = [], [], [], [], [], []
    layers = users = None
    n_first = n_nack = 0
    t0 = time.time()
    out = None
    for _ in range(int(drops)):
        ues = net.drop_ues(ues_per_trxp, rng=rng)
        lb = link_budget(net, ues, release=release, association="coupling", rng=rng)
        ch = NetworkChannel(lb, n_sites=n_sites, ue_antenna=ue_arr, bs_antenna=arr, scs=s["scs"],
                            n_prb=s["n_prb"], seed=int(rng.integers(1 << 31)), release=release)
        sim = MUMIMOSimulation(lb, channel=ch, n_prb=s["n_prb"], scs=s["scs"], n_slots=int(warmup) + int(n_slots),
                               n_sites=n_sites, n_links=n_links, ue_antenna=ue_arr,
                               seed=int(rng.integers(1 << 31)), **kw)
        out = sim.run()
        tb = out.tb
        late = tb["done"] >= int(warmup)                      # acknowledged (or dropped) after the warm-up
        ok = tb["ok"].astype(bool) & late
        bits = np.bincount(tb["ue"][ok], weights=tb["bits"][ok], minlength=len(ues))
        re_tot = int(sim.dl[int(warmup):].sum()) * s["n_prb"] * out.config["re_per_prb"]   # data REs per cell
        b_user = bits / re_tot
        d = float(out.mimo["dmrs_re_per_prb"])
        oh = nr_overhead(d, n_prb=s["n_prb"], frame=s["frame"], special=s["special"], scs=s["scs"],
                         csirs_ports=min(32, n_txru))
        f = (1.0 - oh["overhead"]) * norm
        cell_se.append(b_user.sum() / net.n_cells * f)
        user_se.append(b_user * f)
        bpr.append(b_user.sum() / net.n_cells)
        dmrs.append(d)
        ohs.append(oh)
        h = np.asarray(out.mimo["layers_hist"], float)
        layers = h if layers is None else layers + h
        hu = np.asarray(out.mimo["users_hist"], float)
        users = hu if users is None else users + hu
        n_first += int(late.sum())
        n_nack += int((late & ((tb["n_tx"] > 1) | ~tb["ok"].astype(bool))).sum())
        if out.mimo["srs_nmse_db"] is not None:
            nmse.append(out.mimo["srs_nmse_db"])
    k = np.arange(len(layers))
    info = dict(mean_layers=round(float((k * layers).sum() / max(layers[1:].sum(), 1)), 2),
                mean_users=round(float((np.arange(len(users)) * users).sum() / max(users[1:].sum(), 1)), 2),
                initial_bler=round(n_nack / max(n_first, 1), 4),
                dmrs_re_per_prb=round(float(np.mean(dmrs)), 2),
                srs_nmse_db=(np.round(np.mean(nmse, axis=0), 2).tolist() if nmse else None),
                seconds=round(time.time() - t0, 1), layers_hist=layers.tolist(), users_hist=users.tolist(),
                overhead_parts={kk: float(np.mean([o[kk] for o in ohs])) for kk in ohs[0]},
                normalization=norm, n_txru=int(n_txru), n_slots=int(n_slots), warmup=int(warmup),
                config=out.config)
    us = np.concatenate(user_se)
    return SEResult(s.get("name", case) if isinstance(case, dict) else case, us, np.array(cell_se), float(np.mean([o["overhead"] for o in ohs])), np.array(bpr),
                    int(drops), int(us.size), info)
