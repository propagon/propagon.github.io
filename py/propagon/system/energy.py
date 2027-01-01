"""Network energy: the base station power model of 3GPP TR 38.864 and the
energy saving techniques of the Rel-18 study (System 3.0, module 1, shipped
as System 2.1).

* :class:`PowerModel`: the BS energy consumption model of TR 38.864
  V18.1.0 clause 5.1, with the values of Tables 5.1-1 (reference
  configurations Set 1: FR1 TDD 100 MHz 64 TxRU 55 dBm, Set 2: FR1 FDD
  20 MHz 32 TxRU 49 dBm, Set 3: FR2 TDD 100 MHz 2 TxRU 33 dBm), 5.1-3
  (relative power of deep sleep, light sleep, micro sleep, active DL and
  active UL for BS Categories 1 and 2), 5.1-4 (total transition time) and
  5.1-5 (additional transition energy), read from
  ``propagon/data/nes_38864.json``. Active DL power scales with the
  fraction of active TxRUs ``sa``, the occupied bandwidth ``sf`` and the
  PSD per TxRU ``sp`` (baseline formula with A = 0.4 and one or two PA
  efficiency values, or the optional formula), active UL power with ``sa``.
  Reference configuration Set 4 (around 7 GHz, 400 MHz, 256 TxRU, 56 dBm)
  and BS Category 2.1 (Category 2 with faster transitions) come from Tables
  A.6-1 to A.6-4 of TR 38.760-1 V1.0.0, the draft study on the 6G radio
  (``data/study_38760.json``): their values may still change.
  :meth:`PowerModel.partial_sleep` is Option 2 of its clause A.6.1.4 (a part
  of the TxRUs sleeps deeper than the rest).
* :class:`CommonSignals`: what a cell sends and listens to without traffic:
  SS/PBCH blocks at the candidate positions of TS 38.213 clause 4.1
  (Case C for 30 kHz, Case D for 120 kHz; TR 38.864 Annex B: 20 ms
  period, up to 8 (FR1) or 64 (FR2) blocks of 4 symbols on 20 RBs),
  optionally SIB1, periodic CSI-RS / TRS and random-access occasions.
* :func:`energy` turns the PRBs a :class:`DuplexSimulation` used in every
  slot (its ``activity``) into symbol-level power: downlink symbols at
  their occupied bandwidth (data plus common signals), uplink symbols with
  PUSCH or PUCCH (HARQ-ACK of the downlink data), and every idle stretch
  in the cheapest sleep state it is long enough for (micro sleep at once,
  light or deep sleep when the stretch covers the total transition time,
  paying the additional transition energy), as TR 38.864 clause 5.2 asks
  (power per symbol, summed per slot; a non-sleep state between two
  sleeps). :class:`EnergyReport` holds energy, mean power, time and energy
  per state per cell; :func:`saving` is the BS energy saving gain of
  clause 5.2 (reduction against a baseline over the same time).
* Techniques: adaptation of SSB number and periodicity (A-1), cell DTX /
  DRX (A-4, :func:`cell_dtx` gives the ``cell_active`` pattern of
  :class:`DuplexSimulation`), adaptation of spatial elements (C-1,
  :func:`txru_subset` gives ``tx_ports``) and of the transmit power (D-1,
  ``dl_power_offset_db``).
* :func:`nes_scenario`: the TR 38.864 Annex B system-level setup (Table B-1,
  Set 1: urban macro, 7 sites x 3 sectors with wrap-around, ISD 500 m,
  4 GHz, 100 MHz at 30 kHz, DDDSU with S = 10D:2G:2U, 64 TxRU (8, 8, 2, 1,
  1, 4, 8), 55 dBm, 80 % indoor users with low-loss walls, 4 Rx UEs);
  :data:`NES_LOADS` the FTP model 3 rates for its load scenarios (Table
  A-1); :func:`compare_38864` puts Propagon's gains next to the company
  results the report tabulates (:func:`reference_38864`).

The sleep states are chosen with knowledge of the whole timeline (the
evaluation practice of post-processing the activity of a system-level run):
traffic that arrives in a sleep is still served at once. UE C-DRX and UE
power are not modelled.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .study6g import load_38760

__all__ = ["NES_RU", "nes_run", "evaluate_38864", "NESEvaluation", "case_values", "PowerModel", "CommonSignals", "EnergyReport", "energy", "saving", "cell_dtx", "txru_subset",
           "nes_scenario", "NES_CASE", "NES_LOADS", "reference_38864", "compare_38864", "STATES",
           "ssb_symbols", "load_ru"]

DATA = Path(__file__).resolve().parent.parent / "data" / "nes_38864.json"
_REF = None

#: power states of TR 38.864 Table 5.1-2 (in the order of :attr:`EnergyReport.time_ms`)
STATES = ("active_dl", "active_ul", "micro_sleep", "light_sleep", "deep_sleep")


def _load():
    global _REF
    if _REF is None:
        with open(DATA, encoding="utf-8") as f:
            _REF = json.load(f)
    return _REF


# --------------------------------------------------------------------------- #
# power model
# --------------------------------------------------------------------------- #

@dataclass
class PowerModel:
    """BS power consumption model of TR 38.864 clause 5.1 for one cell
    (one carrier, one TRP).

    ``category``: BS Category 1 or 2 (Table 5.1-3), or 2.1; ``ref_set``:
    reference configuration 1, 2 or 3 (Table 5.1-1), or 4 (around 7 GHz).
    Category 2.1 and Set 4 are from the draft TR 38.760-1 V1.0.0 and may
    still change; ``static``: ``"baseline"``
    (P_static = P3, the micro sleep power) or ``"optional"`` (1.5 P3);
    ``A``: share of the antenna part in the dynamic DL power (baseline 0.4,
    optional 0.1 or 0.7); ``eta``: ``"one"`` (PA efficiency factor 1) or
    ``"two"`` (0.76 when sf * sp < 0.5); ``formula``: ``"baseline"``
    (P_DL = P_static + sa [A (P4 - P_static) + sf sp / eta (1 - A)(P4 -
    P_static)], P_UL = P_static + sa (P5 - P_static)) or ``"optional"``
    (P_DL = P4 (0.4 + 0.6 sf sp eta)(0.4 + 0.6 sa), P_UL = P5 (0.8 + 0.2
    sf)(0.4 + 0.6 sa)). ``deepest``: the deepest sleep state the BS may
    enter (``"deep_sleep"``, ``"light_sleep"`` or ``"micro_sleep"``, as some
    companies assume). Powers are relative (deep sleep = 1), energies in
    relative power times milliseconds."""
    category: float = 1
    ref_set: int = 1
    static: str = "baseline"
    A: float = 0.4
    eta: str = "one"
    formula: str = "baseline"
    deepest: str = "deep_sleep"

    def __post_init__(self):
        cat = f"{self.category:g}"
        self.draft = cat == "2.1" or self.ref_set == 4
        pm = (load_38760() if self.draft else _load())["power_model"]
        if cat not in pm["states"] or str(self.ref_set) not in pm["reference"]:
            raise ValueError("category must be 1, 2 or 2.1 and ref_set 1, 2, 3 or 4")
        if self.static not in ("baseline", "optional") or self.eta not in ("one", "two") \
                or self.formula not in ("baseline", "optional"):
            raise ValueError("static: 'baseline'/'optional', eta: 'one'/'two', formula: 'baseline'/'optional'")
        if self.deepest not in ("deep_sleep", "light_sleep", "micro_sleep"):
            raise ValueError("deepest: 'deep_sleep', 'light_sleep' or 'micro_sleep'")
        s = pm["states"][cat][str(self.ref_set)]
        self.reference = dict(pm["reference"][str(self.ref_set)])
        self.p = {k: float(v["p"]) for k, v in s.items()}
        self.t_ms = {k: float(s[k]["t_ms"]) for k in ("light_sleep", "deep_sleep")}
        self.e = {k: float(s[k]["e"]) for k in ("light_sleep", "deep_sleep")}
        self.p_static = self.p["micro_sleep"] * (1.5 if self.static == "optional" else 1.0)

    def _eta(self, x):
        return np.where(x < 0.5, 0.76, 1.0) if self.eta == "two" else np.ones_like(x)

    def p_dl(self, sf=1.0, sa=1.0, sp=1.0):
        """Active DL power (relative) at occupied-bandwidth share ``sf``,
        active-TxRU share ``sa`` and PSD-per-TxRU ratio ``sp`` (arrays
        broadcast)."""
        sf, sa, sp = (np.asarray(x, float) for x in (sf, sa, sp))
        x = sf * sp
        if self.formula == "optional":
            et = self._eta(x)
            return self.p["active_dl"] * (0.4 + 0.6 * x * et) * (0.4 + 0.6 * sa)
        dyn = self.p["active_dl"] - self.p_static
        return self.p_static + sa * (self.A * dyn + x / self._eta(x) * (1 - self.A) * dyn)

    def p_ul(self, sa=1.0, sf=1.0):
        """Active UL power (relative) with active-RxRU share ``sa``."""
        sa, sf = np.asarray(sa, float), np.asarray(sf, float)
        if self.formula == "optional":
            return self.p["active_ul"] * (0.8 + 0.2 * sf) * (0.4 + 0.6 * sa)
        return self.p_static + sa * (self.p["active_ul"] - self.p_static)

    def idle(self, gap_ms):
        """Energy (relative power x ms) and state index (2 micro, 3 light, 4
        deep, as in :data:`STATES`) of idle stretches of ``gap_ms``: the
        cheapest state the stretch is long enough for (total transition time
        T), paying the additional transition energy E; during the transition
        the sleep power is consumed (Table 5.1-2)."""
        g = np.asarray(gap_ms, float)
        light = self.deepest != "micro_sleep"
        deep = self.deepest == "deep_sleep"
        cand = np.stack([self.p["micro_sleep"] * g,
                         np.where(light & (g >= self.t_ms["light_sleep"]),
                                  self.p["light_sleep"] * g + self.e["light_sleep"], np.inf),
                         np.where(deep & (g >= self.t_ms["deep_sleep"]),
                                  self.p["deep_sleep"] * g + self.e["deep_sleep"], np.inf)])
        k = np.argmin(cand, axis=0)
        return np.take_along_axis(cand, k[None], 0)[0], k + 2

    def partial_sleep(self, state: str, rest: str, share: float, k: float = 0.8) -> float:
        """Power while the share ``share`` of the TxRUs is in ``state`` and the
        rest in the deeper (or the same) state ``rest``: Option 2 of the draft
        TR 38.760-1 V1.0.0 clause A.6.1.4, P = (1 - k) P_j + k (x_a P_j +
        (1 - x_a) P_i), with x_a the share rounded up to a quarter and ``k``
        one of 0.5, 0.8, 0.9 and 0.99, or any other value between 0 and 1.
        Active TxRUs count as ``"micro_sleep"`` here; their dynamic power comes
        on top. The draft allows it for Set 4 with more than 64 TxRUs, and names
        listening for an uplink wake-up signal as its use."""
        depth = ("micro_sleep", "light_sleep", "deep_sleep")
        if self.ref_set != 4:
            raise ValueError("partial sleep is defined for ref_set=4 only")
        if state not in depth or rest not in depth or depth.index(rest) < depth.index(state):
            raise ValueError("state and rest: 'micro_sleep', 'light_sleep' or 'deep_sleep', rest not lighter than state")
        if not 0 < share <= 1 or not 0 < k < 1:
            raise ValueError("share must lie in (0, 1] and k between 0 and 1")
        xa = math.ceil(4 * share - 1e-9) / 4
        pj, pi = self.p[state], self.p[rest]
        return (1 - k) * pj + k * (xa * pj + (1 - xa) * pi)

    def summary(self) -> dict:
        return dict(category=self.category, ref_set=self.ref_set, static=self.static, A=self.A, eta=self.eta,
                    formula=self.formula, deepest=self.deepest, p=self.p, t_ms=self.t_ms, e=self.e, reference=self.reference)


# --------------------------------------------------------------------------- #
# common signals
# --------------------------------------------------------------------------- #

def ssb_symbols(scs: float, fc: float = 4e9, n_ssb: int = 8, unpaired: bool = True) -> np.ndarray:
    """First symbols (from the start of the half frame) of the ``n_ssb``
    first candidate SS/PBCH blocks, TS 38.213 V19.5.0 clause 4.1: Case C
    (30 kHz) {2, 8} + 14 n, n = 0..3 (unpaired spectrum from 1.88 GHz or
    paired above 3 GHz, else n = 0, 1); Case A (15 kHz) {2, 8} + 14 n;
    Case D (120 kHz) {4, 8, 16, 20} + 28 n, n = 0-3, 5-8, 10-13, 15-18."""
    if abs(scs - 120e3) < 1:
        ns = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18]
        first = [b + 28 * n for n in ns for b in (4, 8, 16, 20)]
    else:
        if abs(scs - 30e3) < 1:
            big = fc >= 1.88e9 if unpaired else fc > 3e9
        else:
            big = fc > 3e9
        ns = range(4 if big else 2)
        first = [b + 14 * n for n in ns for b in (2, 8)]
    if n_ssb > len(first):
        raise ValueError(f"at most {len(first)} SS/PBCH blocks for this case")
    return np.asarray(first[:n_ssb], int)


@dataclass
class CommonSignals:
    """Cell-specific signals that need the cell awake with or without traffic.

    ``ssb_period_ms`` (20 ms in TR 38.864 Annex B), ``n_ssb`` blocks of
    ``ssb_symbols`` symbols on ``ssb_rb`` RBs at the TS 38.213 positions
    (:func:`ssb_symbols`) in the first half frame of each period; ``sib1``:
    None or ``(period_ms, n_rb, n_symbols)``, sent in the slot after the
    last SSB slot of every SIB1 period (PDCCH and PDSCH from symbol 0);
    ``csi_rs``: None or ``(period_ms, n_symbols)``, full-band CSI-RS / TRS
    in the last symbols of the first slot of each period; ``rach``: None or
    ``(period_ms, n_symbols)``: random-access occasions the gNB listens to
    in the last symbols of the first uplink slot of each period;
    ``offset_ms``: shift of all of them (all cells aligned by default)."""
    ssb_period_ms: float = 20.0
    n_ssb: int = 8
    ssb_symbols: int = 4
    ssb_rb: int = 20
    sib1: tuple | None = None
    csi_rs: tuple | None = None
    rach: tuple | None = None
    offset_ms: float = 0.0

    def masks(self, n_slots: int, slot_ms: float, n_prb: int, scs: float, fc: float, kinds_col) -> tuple:
        """(n_slots, 14) arrays: share of the PRBs taken by downlink common
        signals per symbol, and the symbols in which the gNB listens."""
        dl = np.zeros((n_slots, 14))
        ul = np.zeros((n_slots, 14), bool)
        flat = dl.reshape(-1)
        off = int(round(self.offset_ms / slot_ms))
        if self.n_ssb and self.ssb_period_ms:
            per = max(1, int(round(self.ssb_period_ms / slot_ms)))
            first = ssb_symbols(scs, fc, self.n_ssb)
            for s0 in range(off * 14, n_slots * 14, per * 14):
                for f in first:
                    a = s0 + int(f)
                    flat[a:min(a + self.ssb_symbols, flat.size)] += self.ssb_rb / n_prb
            last_slot = int(first.max() // 14)
        else:
            last_slot = 0
        if self.sib1 is not None:
            per_ms, rb, ns = self.sib1
            per = max(1, int(round(per_ms / slot_ms)))
            for n in range(off + last_slot + 1, n_slots, per):
                dl[n, :int(ns)] += rb / n_prb
        if self.csi_rs is not None:
            per_ms, ns = self.csi_rs
            per = max(1, int(round(per_ms / slot_ms)))
            for n in range(off, n_slots, per):
                dl[n, 14 - int(ns):] += 1.0
        if self.rach is not None:
            per_ms, ns = self.rach
            per = max(1, int(round(per_ms / slot_ms)))
            for n0 in range(off, n_slots, per):
                for n in range(n0, min(n0 + per, n_slots)):
                    if kinds_col[n] == "U":
                        ul[n, 14 - int(ns):] = True
                        break
        return np.minimum(dl, 1.0), ul


# --------------------------------------------------------------------------- #
# energy of a run
# --------------------------------------------------------------------------- #

@dataclass
class EnergyReport:
    """Energy of every cell over a run: ``energy`` (C,) in relative power x
    ms, ``mean_power`` (C,), ``time_ms`` and ``energy_by_state`` (C, 5) in
    the order of :data:`STATES`, ``duration_ms``, ``model``
    (:meth:`PowerModel.summary`) and ``signals``."""
    energy: np.ndarray
    mean_power: np.ndarray
    time_ms: np.ndarray
    energy_by_state: np.ndarray
    duration_ms: float
    model: dict = field(default_factory=dict)
    signals: dict = field(default_factory=dict)
    trace: dict | None = None

    @property
    def total(self) -> float:
        return float(self.energy.sum())

    def shares(self) -> dict:
        """Network-wide share of time and of energy per state."""
        t = self.time_ms.sum(0)
        e = self.energy_by_state.sum(0)
        return dict(time={s: float(x) for s, x in zip(STATES, t / max(t.sum(), 1e-12))},
                    energy={s: float(x) for s, x in zip(STATES, e / max(e.sum(), 1e-12))})

    def summary(self) -> dict:
        sh = self.shares()
        return dict(duration_ms=round(self.duration_ms, 3), cells=int(len(self.energy)),
                    mean_power=round(float(self.mean_power.mean()), 3),
                    time_share={k: round(v, 4) for k, v in sh["time"].items()},
                    energy_share={k: round(v, 4) for k, v in sh["energy"].items()})


def _runs(mask):
    """Start indices and lengths of the True runs of a 1-D bool array."""
    m = np.r_[False, mask, False].astype(np.int8)
    d = np.diff(m)
    s = np.flatnonzero(d == 1)
    e = np.flatnonzero(d == -1)
    return s, e - s


def energy(activity: dict, kinds, model: PowerModel | None = None, signals: CommonSignals | None = None,
           fc: float = 4e9, scs: float | None = None, sa: float | None = None, sp: float | None = None,
           pucch_symbols: int = 2, ul_listen: str = "scheduled", cells=None, trace: int | None = None) -> EnergyReport:
    """Symbol-level energy of every cell from a :class:`DuplexResult`'s
    ``activity`` and ``kinds`` (or pass the result itself as ``activity``).

    Downlink: in a D slot all 14 symbols, in an S slot its downlink symbols,
    carry the PRBs the cell used (sf = used share of the carrier); common
    signals add their RBs; a symbol with sf = 0 is idle. Uplink: a U slot
    with PUSCH is received in all 14 symbols; otherwise its last
    ``pucch_symbols`` are received when downlink data went out since the
    previous U slot (HARQ-ACK), plus random-access occasions;
    ``ul_listen="always"`` receives every U slot and the uplink symbols of
    every S slot. ``sa``: share of active TxRUs (default: ports kept /
    ports of the run's array); ``sp``: PSD ratio per TxRU (default: from the
    run's power offset and port power rule). Idle stretches (also across
    slots) go to the cheapest sleep state (:meth:`PowerModel.idle`).
    ``trace``: a cell index whose per-symbol power and state go to
    ``EnergyReport.trace`` (``power``, ``state`` index of :data:`STATES`,
    ``symbol_ms``; transition energies are not spread over the symbols)."""
    if hasattr(activity, "activity"):
        kinds = activity.kinds
        activity = activity.activity
    model = model or PowerModel()
    signals = signals if signals is not None else CommonSignals()
    dl_prb = np.asarray(activity["dl_prb"], float)
    ul_prb = np.asarray(activity["ul_prb"], float)
    kinds = np.asarray(kinds)
    n_slots, C = dl_prb.shape
    n_prb = int(activity["n_prb"])
    slot_ms = float(activity["slot_s"]) * 1e3
    sym_ms = slot_ms / 14
    scs = float(scs or 15e3 * (1e-3 / float(activity["slot_s"])))
    if sa is None:
        sa = float(activity.get("n_ports", 1)) / float(activity.get("n_ports_full", 1))
    if sp is None:
        sp = 10 ** (float(activity.get("dl_power_offset_db", 0.0)) / 10)
    special = activity.get("special") or [[10, 2, 2]] * C
    cells = range(C) if cells is None else cells
    E = np.zeros(C)
    T = np.zeros((C, 5))
    ES = np.zeros((C, 5))
    for c in cells:
        kc = kinds[:, c]
        d_s, _, u_s = special[c]
        dl_sym = np.zeros((n_slots, 14))
        isD = kc == "D"
        isS = kc == "S"
        isU = kc == "U"
        frac = dl_prb[:, c] / n_prb
        dl_sym[isD] = frac[isD, None]
        dl_sym[isS, :d_s] = frac[isS, None]
        com, rach = signals.masks(n_slots, slot_ms, n_prb, scs, fc, kc)
        dl_ok = np.zeros((n_slots, 14), bool)
        dl_ok[isD] = True
        dl_ok[isS, :d_s] = True
        dl_sym = np.minimum(dl_sym + np.where(dl_ok, com, 0.0), 1.0)
        ul_sym = np.zeros((n_slots, 14), bool)
        ul_sym[isU & (ul_prb[:, c] > 0)] = True
        if ul_listen == "always":
            ul_sym[isU] = True
            if u_s:
                ul_sym[isS, 14 - u_s:] = True
        else:
            # HARQ-ACK of the downlink data since the previous U slot
            pending = False
            for n in range(n_slots):
                if dl_prb[n, c] > 0:
                    pending = True
                if isU[n] and pending:
                    ul_sym[n, 14 - pucch_symbols:] = True
                    pending = False
            ul_sym |= rach & isU[:, None]
        dl_f = dl_sym.reshape(-1)
        ul_f = ul_sym.reshape(-1) & (dl_f <= 0)
        dl_on = dl_f > 0
        p_dl = model.p_dl(dl_f[dl_on], sa, sp)
        p_ul = model.p_ul(sa)
        e_dl = float(p_dl.sum() * sym_ms)
        e_ul = float(ul_f.sum() * p_ul * sym_ms)
        idle = ~(dl_on | ul_f)
        st0, ln = _runs(idle)
        e_idle, st = model.idle(ln * sym_ms)
        if trace is not None and c == trace:
            pw = np.zeros(dl_f.size)
            sx = np.zeros(dl_f.size, np.int8)
            pw[dl_on] = p_dl
            pw[ul_f] = p_ul
            sx[ul_f] = 1
            for a, b, k in zip(st0, ln, st):
                pw[a:a + b] = model.p[STATES[k]]
                sx[a:a + b] = k
            tr = dict(power=pw, state=sx, symbol_ms=sym_ms)
        E[c] = e_dl + e_ul + float(e_idle.sum())
        T[c, 0] = dl_on.sum() * sym_ms
        T[c, 1] = ul_f.sum() * sym_ms
        ES[c, 0], ES[c, 1] = e_dl, e_ul
        for k in (2, 3, 4):
            T[c, k] = float((ln[st == k]).sum() * sym_ms)
            ES[c, k] = float(e_idle[st == k].sum())
    dur = n_slots * slot_ms
    rep = EnergyReport(E, E / dur, T, ES, dur, model.summary(), dict(signals.__dict__))
    if trace is not None:
        rep.trace = tr
    return rep


def saving(scheme: EnergyReport, base: EnergyReport) -> float:
    """BS energy saving gain (fraction) of ``scheme`` over ``base`` (same
    duration; TR 38.864 clause 5.2)."""
    return 1.0 - scheme.total / base.total


def load_ru(result) -> float:
    """Mean downlink resource utilization (Type 1: used PRBs over all PRBs
    of all slots) of a :class:`DuplexResult`, the load L of TR 38.864 Table
    A-1 (UE-specific PDSCH share)."""
    return float(np.mean(result.ru["DL"]["type1"]))


# --------------------------------------------------------------------------- #
# techniques
# --------------------------------------------------------------------------- #

def cell_dtx(n_cells: int, cycle_ms: float, on_ms: float, slot_ms: float = 0.5, offset_ms=0.0) -> np.ndarray:
    """``cell_active`` pattern for :class:`DuplexSimulation`: every cell
    schedules only in the first ``on_ms`` of each ``cycle_ms`` (cell DTX /
    DRX, technique A-4); ``offset_ms``: one value or one per cell."""
    per = max(1, int(round(cycle_ms / slot_ms)))
    on = max(1, int(round(on_ms / slot_ms)))
    off = np.broadcast_to(np.asarray(offset_ms, float), (n_cells,))
    pat = np.zeros((n_cells, per), bool)
    for c in range(n_cells):
        s = int(round(off[c] / slot_ms)) % per
        pat[c, (s + np.arange(on)) % per] = True
    return pat


def txru_subset(txru=(4, 8), keep=(4, 4), pol: int = 2) -> np.ndarray:
    """Port indices of the TxRUs kept when a (Mp, Np) grid of TxRUs per
    polarization (port index (k Np + n) Mp + m, as
    :func:`~propagon.system.imt2020.bs_array_imt2020`) is cut to the
    ``keep`` = (rows, columns) in its upper left corner, both polarizations
    (technique C-1: 64 to 32 TxRUs is (4, 8) -> (4, 4))."""
    Mp, Np = txru
    km, kn = keep
    if not (0 < km <= Mp and 0 < kn <= Np):
        raise ValueError("keep must fit in the TxRU grid")
    return np.array([(k * Np + n) * Mp + m for k in range(pol) for n in range(kn) for m in range(km)], int)


# --------------------------------------------------------------------------- #
# the TR 38.864 evaluation
# --------------------------------------------------------------------------- #

#: TR 38.864 Table B-1 (Set 1) with the antenna conventions of TR 38.858 Table C.2-1 (element
#: pattern, electrical tilt) for what Table B-1 leaves open
NES_CASE = dict(env="UMa", name="NES-Set1", fc=4e9, bandwidth=100e6, power_dbm=55.0, isd=500.0, h_bs=25.0,
                bs=(8, 8, 2), spacing=(0.5, 0.8), txru=(4, 8), tilt=102.0, beams=None, element="sector",
                downtilt=0.0, bs_nf=5.0, ue_nf=9.0, ue_power_dbm=23.0, p0_dbm=-80.0, alpha=0.8,
                scenario="UMa", ue_h=1.5, ues=dict(kind="uniform", per_cell=10, min_bs=35.0, min_ue=1.0,
                                                    high_loss=0.0))

#: FTP model 3 (0.5 Mbytes) arrival rates per user and second that put :func:`nes_scenario` (10
#: users per cell, seed 1, 2 s) at the resource utilizations of :data:`NES_RU`, interpolated from
#: trial runs (1, 2, 5, 8 files per user and second gave 4.4, 10.0, 28.0 and 47.3 %)
NES_LOADS = {"very_low": 0.46, "low": 1.55, "light": 4.3, "medium": 7.2}
#: target downlink PDSCH resource utilization of each load: the loads of the Samsung results of
#: TR 38.864 Table 6.1.1.2-2 (2, 7.5, 24 and 42 % RU), inside the scenarios of Table A-1 (low 0 < L
#: <= 15 %, light 15-30 %, medium 30-50 %)
NES_RU = {"very_low": 0.02, "low": 0.075, "light": 0.24, "medium": 0.42}


def nes_scenario(per_cell: int = 10, seed: int | None = 1, n_sites: int = 3) -> dict:
    """Users, link budget and fast-fading channels of the TR 38.864 Annex B
    Set 1 deployment (:data:`NES_CASE`): a dict of keyword arguments for
    :class:`DuplexSimulation` (``lb``, ``channel``, ``ue_antenna``,
    ``p0_dbm``, ``alpha``, ``frame`` DDDSU with S = 10D:2G:2U)."""
    from ..antenna import AntennaArray
    from .budget import link_budget
    from .duplex import network_38858, uniform_drop
    from .duplex_sim import FrameConfig
    from .fading import NetworkChannel
    from .imt2020 import bs_array_imt2020
    c = NES_CASE
    net = network_38858(c)
    net.name = "TR 38.864 Set 1 (urban macro)"
    net.info["source"] = "3GPP TR 38.864 V18.1.0 Table 5.1-1 Set 1, Table B-1"
    net.ue_rule.high_loss = 0.0
    ues = uniform_drop(net, per_cell=per_cell, min_ue=1.0, seed=seed)
    lb = link_budget(net, ues, association="coupling", seed=seed)
    arr = bs_array_imt2020(dict(c))[0]
    ue = AntennaArray(1, 2, "VH", "omni", h_spacing=0.5, fc=c["fc"])
    ch = NetworkChannel(lb, n_sites=n_sites, ue_antenna=ue, bs_antenna=arr, n_prb=273, seed=seed)
    return dict(lb=lb, channel=ch, ue_antenna=ue, p0_dbm=float(c["p0_dbm"]), alpha=float(c["alpha"]),
                frame=FrameConfig.tdd("DDDSU", special=(10, 2, 2)))


def reference_38864(table: str | None = None) -> dict:
    """The company results of TR 38.864 that Propagon compares with: the
    tables of ``nes_38864.json`` (raw rows) and the ``cases`` (one row per
    comparable result, with the configuration read from the row)."""
    d = _load()
    if table is None:
        return dict(tables=d["tables"], cases=d.get("cases", []))
    return d["tables"][table]


def _same_config(a, b) -> bool:
    """Results of the same technique that are compared with each other: the
    same parameter (period, number of SSBs, TxRUs, power offset)."""
    ka = {k: v for k, v in a["config"].items() if k in ("period_ms", "n_ssb", "txru", "offset_db")}
    kb = {k: v for k, v in b["config"].items() if k in ("period_ms", "n_ssb", "txru", "offset_db")}
    return ka == kb


def compare_38864(values: dict, technique: str | None = None) -> list:
    """Propagon's energy saving gains next to the company results.
    ``values``: {case id: gain (fraction) or dict(gain, upt_loss)} for ids
    of ``reference_38864()["cases"]`` (:func:`case_values`); returns one row
    per case with the company value, the spread of all companies' results
    for the same technique, parameter, load scenario and category (``min`` /
    ``max``, ``n``), the difference and the UPT losses. Many results have
    no other company to compare with (``n`` = 1), so ``close`` also marks a
    value within 2 points or 25 % of the company's own result."""
    cases = _load().get("cases", [])
    rows = []
    for cs in cases:
        if technique and cs["technique"] != technique:
            continue
        if cs["id"] not in values:
            continue
        peers = [x["gain"] for x in cases if x["technique"] == cs["technique"] and x["load"] == cs["load"]
                 and x["category"] == cs["category"] and _same_config(x, cs)]
        val = values[cs["id"]]
        v = float(val["gain"] if isinstance(val, dict) else val)
        ul = val.get("upt_loss") if isinstance(val, dict) else None
        rows.append(dict(id=cs["id"], technique=cs["technique"], company=cs["company"], category=cs["category"],
                         load=cs["load"], ru=cs.get("ru"), config=cs.get("config", {}), company_gain=cs["gain"],
                         value=v, diff=v - cs["gain"], min=min(peers), max=max(peers), n=len(peers),
                         within=bool(min(peers) - 1e-9 <= v <= max(peers) + 1e-9),
                         close=bool(abs(v - cs["gain"]) <= max(0.02, 0.25 * abs(cs["gain"])) + 1e-9),
                         company_upt_loss=cs.get("upt_loss"), upt_loss=ul))
    return rows


# --------------------------------------------------------------------------- #
# the evaluation
# --------------------------------------------------------------------------- #

def nes_run(load: str = "low", txru: int = 64, offset_db: float = 0.0, n_slots: int = 4000, seed: int = 1,
            per_cell: int = 10, cell_active=None, rate: float | None = None) -> dict:
    """One downlink FTP model 3 run of :func:`nes_scenario` at ``load`` (a
    key of :data:`NES_LOADS`, or ``"zero"``) with ``txru`` of the 64 TxRUs
    switched on (:func:`txru_subset` of the (4, 8) grid: 48 = (4, 6), 32 =
    (4, 4), 16 = (2, 4), 8 = (2, 2) per polarization, power per TxRU
    unchanged), a downlink power change ``offset_db`` and an optional cell
    DTX pattern; the same users, channels and packets for every variant of
    a seed. Returns a dict with the ``activity`` and ``kinds`` for
    :func:`energy`, the resource utilization ``ru``, the mean / 5 % / 50 %
    Average-UPT (bit/s) and the mean packet latency (s)."""
    from .duplex_sim import DuplexSimulation, ftp3_traffic
    sc = nes_scenario(per_cell=per_cell, seed=seed)
    U = len(sc["lb"].ues)
    r = 0.0 if load == "zero" else float(rate if rate is not None else NES_LOADS[load])
    keep = {64: None, 48: (4, 6), 32: (4, 4), 16: (2, 4), 8: (2, 2)}
    if txru not in keep:
        raise ValueError(f"txru must be one of {sorted(keep)}")
    ports = None if keep[txru] is None else txru_subset((4, 8), keep[txru])
    pk = ftp3_traffic(U, n_slots * 0.5e-3, r, 0.0, seed=seed) if r > 0 else None
    sim = DuplexSimulation(**sc, traffic=pk, n_slots=n_slots, seed=seed, tx_ports=ports,
                           dl_power_offset_db=offset_db, cell_active=cell_active)
    res = sim.run()
    out = dict(load=load, rate=r, txru=txru, offset_db=offset_db, seed=seed, n_slots=n_slots,
               activity=res.activity, kinds=res.kinds, ru=load_ru(res))
    if pk is not None:
        from .duplex_sim import _stats
        u = res.upt("DL")["average"]
        st = _stats(u)
        lat = res.latency("DL")["packet"]
        out.update(upt_mean=st["mean"], upt_p5=st["p5"], upt_p50=st["p50"],
                   latency_mean=float(np.mean(lat)) if len(lat) else float("nan"))
    return out


def _zero_run(n_slots: int = 4000, n_cells: int = 21) -> dict:
    from .duplex_sim import FrameConfig
    f = FrameConfig.tdd("DDDSU", special=(10, 2, 2))
    kinds = np.array([[f.kind(n)] * n_cells for n in range(n_slots)])
    z = np.zeros((n_slots, n_cells), np.int16)
    act = dict(dl_prb=z, ul_prb=z, active=np.ones_like(z, bool), n_prb=273, slot_s=0.5e-3,
               special=[[10, 2, 2]] * n_cells, n_ports=64, n_ports_full=64, dl_power_offset_db=0.0)
    return dict(load="zero", rate=0.0, txru=64, offset_db=0.0, activity=act, kinds=kinds, ru=0.0)


def _nes_job(args):
    return nes_run(*args)


@dataclass
class NESEvaluation:
    """Runs of :func:`evaluate_38864`, keyed ``(load, txru, offset_db)``."""
    runs: dict
    n_slots: int
    seed: int

    def run(self, load, txru=64, offset_db=0.0) -> dict:
        if load == "zero":
            return self.runs.setdefault(("zero", 64, 0.0), _zero_run(self.n_slots))
        return self.runs[(load, int(txru), float(offset_db))]


def _signals(cfg: dict, company: str, scheme: bool, load: str = "low") -> CommonSignals:
    """Baseline and scheme common signals of an SSB adaptation result,
    from the row's notes in TR 38.864 Tables 6.1.1.2-2 and 6.1.1.2-3."""
    per = float(cfg.get("period_ms", 20)) if scheme else 20.0
    n_ssb = int(cfg.get("n_ssb", 8)) if scheme or "base_n_ssb" not in cfg else int(cfg["base_n_ssb"])
    if company == "Samsung":
        return CommonSignals(float(cfg["period_ms"]), n_ssb)
    if company == "Intel":                        # SSB / PRACH 20 ms, SIB1 40 ms, one SSB
        return CommonSignals(per, 1, sib1=(per if scheme else 40.0, 48, 10), rach=(per, 12))
    if company == "Ericsson":                     # 20 ms SSB + 160 ms SIB1 -> both at the period
        return CommonSignals(per, int(cfg["n_ssb"]), sib1=(per if scheme else 160.0, 24, 10))
    if company == "CATT":                         # with users: CSI-RS / TRS every 10 ms in both
        return CommonSignals(per, 8, csi_rs=None if load == "zero" else (10.0, 1))
    sib1 = (per, 24, 10) if cfg.get("sib1") else None
    rach = (per, 12) if cfg.get("rach") else None
    return CommonSignals(per, 8, sib1=sib1, rach=rach)


#: load of every company result: Propagon's run with the nearest resource utilization (rows
#: that give it) or the run of the same load scenario
def _load_key(cs) -> str | None:
    if cs.get("ru") is not None:
        return min(NES_RU, key=lambda k: abs(NES_RU[k] - cs["ru"]))
    return {"zero": "zero", "low": "low", "light": "light", "medium": "medium"}.get(cs["load"])


def evaluate_38864(n_slots: int = 4000, seed: int = 1, loads=("very_low", "low", "light", "medium"),
                   txru=(48, 32, 16, 8), offsets=(-1.25, -3.0, -6.0, -9.0, -12.0, -18.0),
                   processes: int = 1) -> NESEvaluation:
    """All system-level runs the TR 38.864 comparison needs: the baseline
    (64 TxRUs, full power) at every load, and the spatial (``txru``) and
    power (``offsets``) adaptations at the loads of the low, light and medium
    scenarios; ``processes`` > 1 runs them in parallel."""
    jobs = [(ld, 64, 0.0, n_slots, seed) for ld in loads]
    for ld in loads:
        if ld == "very_low":
            continue
        jobs += [(ld, k, 0.0, n_slots, seed) for k in txru]
        jobs += [(ld, 64, float(o), n_slots, seed) for o in offsets]
    if processes > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes) as pool:
            res = pool.map(_nes_job, jobs, chunksize=1)
    else:
        res = [_nes_job(j) for j in jobs]
    runs = {(j[0], int(j[1]), float(j[2])): r for j, r in zip(jobs, res)}
    return NESEvaluation(runs, n_slots, seed)


def case_values(ev: NESEvaluation, technique: str | None = None) -> dict:
    """Propagon's ES gain and UPT loss for every comparable company result
    (:func:`reference_38864` cases): {case id: dict(gain, upt_loss, load,
    ru)}; cases whose load Propagon did not run are left out."""
    out = {}
    for cs in _load().get("cases", []):
        if technique and cs["technique"] != technique:
            continue
        key = _load_key(cs)
        if key is None:
            continue
        cfg = cs["config"]
        model = PowerModel(category=cs["category"], deepest=cfg.get("deepest", "deep_sleep"))
        try:
            base = ev.run(key)
        except KeyError:
            continue
        if cs["technique"] in ("ssb_period", "ssb_number"):
            e0 = energy(base["activity"], base["kinds"], model, _signals(cfg, cs["company"], False, key))
            e1 = energy(base["activity"], base["kinds"], model, _signals(cfg, cs["company"], True, key))
            out[cs["id"]] = dict(gain=saving(e1, e0), upt_loss=None, load=key, ru=base["ru"])
            continue
        try:
            sch = (ev.run(key, txru=cfg["txru"]) if cs["technique"] == "txru"
                   else ev.run(key, offset_db=cfg["offset_db"]))
        except KeyError:
            continue
        e0 = energy(base["activity"], base["kinds"], model)
        e1 = energy(sch["activity"], sch["kinds"], model)
        ul = 1 - sch["upt_mean"] / base["upt_mean"] if base.get("upt_mean") else None
        out[cs["id"]] = dict(gain=saving(e1, e0), upt_loss=ul, load=key, ru=base["ru"])
    return out
