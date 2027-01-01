"""PUSCH performance requirements of TS 38.104 clause 8.2.1, as a validation of the whole link.

A base station passes a PUSCH requirement when, for a fixed reference channel (FRC, Annex A)
over a fading channel of Annex G, its throughput with HARQ reaches the required fraction of the
maximum throughput (70 %, or 30 % in a few tables) at the SNR the table gives.  The tables were
agreed from the link-level simulations of many companies, with an implementation margin on top,
so a good simulated receiver reaches the throughput at a lower SNR than the requirement.

* :func:`pusch_requirements` and :func:`frc` read Tables 8.2.1.2-1 to 8.2.1.2-20 and the FR1
  PUSCH FRCs of Annex A, extracted from the 3GPP Word file by
  ``tools/extract_38104_pusch_tables.py`` (``data/ts38104_pusch.json``);
  :func:`check_frc` recomputes an FRC's TBS, CRCs, code blocks and bits per slot.
* :func:`conformance_channel` gives the tapped delay lines TDLA30, TDLB100 and TDLC300 with the
  maximum Doppler of Table G.2.2-1 (classical Doppler spectrum, independent antennas for the
  "Low" correlation of Table G.2.3.1.2-4).
* :func:`run_harq` simulates the throughput of a PUSCH with HARQ (incremental redundancy, RV
  sequence 0, 2, 3, 1, at most 4 transmissions); :func:`validate` runs it for one requirement
  and reports the SNR at the required throughput and the margin to the requirement.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

_DATA = Path(__file__).parent / "data" / "ts38104_pusch.json"
QM = {"QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8}
SCHEMES = {2: "qpsk", 4: "16qam", 6: "64qam", 8: "256qam"}
#: test parameters of TS 38.104 Table 8.2.1.1-1
MAX_TRANSMISSIONS = 4
RV_SEQUENCE = (0, 2, 3, 1)


@lru_cache(maxsize=1)
def tables() -> dict:
    """The extracted TS 38.104 tables (requirements, FRCs, delay profiles, channels)."""
    with open(_DATA, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------
# fixed reference channels and requirements
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FRC:
    """A fixed reference channel of TS 38.104 Annex A (PUSCH, transform precoding disabled)."""

    name: str
    table: str
    layers: int
    additional_position: int
    scs_khz: int
    n_rb: int
    n_data_symbols: int
    modulation: str
    code_rate_1024: float
    payload: int
    tb_crc: int
    cb_crc: int
    n_code_blocks: int
    k_prime: int
    bits_per_slot: int
    re_per_slot: int
    notes: tuple = ()

    @property
    def qm(self) -> int:
        return QM[self.modulation]

    @property
    def rate(self) -> float:
        return self.code_rate_1024 / 1024

    @property
    def scheme(self) -> str:
        return SCHEMES[self.qm]

    @property
    def n_dmrs_symbols(self) -> int:
        """Single-symbol DM-RS: the first plus the additional positions (no data beside them,
        as both CDM groups are without data)."""
        return 1 + self.additional_position

    @property
    def n_symbols(self) -> int:
        """Allocation length L: 14 for the slot-based FRCs, 2 for the non-slot Table A.3B-1."""
        return self.n_data_symbols + self.n_dmrs_symbols

    @property
    def description(self) -> str:
        r = f"{self.code_rate_1024:g}/1024"
        return f"{self.name}: {self.modulation} {r}, {self.layers} layer{'s' * (self.layers > 1)}, " \
               f"{self.n_rb} RB at {self.scs_khz} kHz, TBS {self.payload}"


def _frc(d: dict, name: str) -> FRC:
    notes = tuple(sorted(d.get("value_notes", {}).items()))
    return FRC(name=name, table=d["table"], layers=d["layers"], additional_position=d["additional_position"],
               scs_khz=d["scs_khz"], n_rb=d["n_rb"], n_data_symbols=d["n_data_symbols"],
               modulation=d["modulation"], code_rate_1024=float(d["code_rate_1024"]), payload=d["payload"],
               tb_crc=d["tb_crc"], cb_crc=d["cb_crc"], n_code_blocks=d["n_code_blocks"], k_prime=d["k_prime"],
               bits_per_slot=d["bits_per_slot"], re_per_slot=d["re_per_slot"], notes=notes)


def frcs() -> list[FRC]:
    """Every FR1 PUSCH FRC (transform precoding disabled) of TS 38.104 Annex A."""
    return [_frc(d, n) for n, ds in tables()["frc"].items() for d in ds]


def frc(name: str, table: str | None = None) -> FRC:
    """The FRC ``name`` (e.g. ``"G-FR1-A3-8"``); ``table`` (e.g. ``"A.4-9"``) picks between the
    few names the spec uses in two tables."""
    ds = [d for d in tables()["frc"].get(name, []) if table is None or d["table"] == table]
    if not ds:
        raise KeyError(f"no FRC {name}" + (f" in Table {table}" if table else ""))
    if len(ds) > 1:
        raise KeyError(f"{name} is in Tables {', '.join(d['table'] for d in ds)}: pass table=")
    return _frc(ds[0], name)


@dataclass(frozen=True)
class Requirement:
    """One row of TS 38.104 Tables 8.2.1.2-1 to 8.2.1.2-20."""

    table: str
    mapping: str
    bandwidth_mhz: int
    scs_khz: int
    fraction: int
    n_tx: int
    n_rx: int
    channel: str
    correlation: str
    frc: FRC
    additional_position: int
    snr_db: float
    frc_mismatch: str | None = None

    @property
    def label(self) -> str:
        return (f"{self.n_tx}Tx {self.n_rx}Rx {self.channel}, {self.frc.modulation} "
                f"{self.frc.code_rate_1024:g}/1024, type {self.mapping}, {self.bandwidth_mhz} MHz "
                f"{self.scs_khz} kHz")

    def as_dict(self) -> dict:
        return {"table": self.table, "mapping": self.mapping, "bandwidth_mhz": self.bandwidth_mhz,
                "scs_khz": self.scs_khz, "fraction": self.fraction, "n_tx": self.n_tx, "n_rx": self.n_rx,
                "channel": self.channel, "frc": self.frc.name, "frc_table": self.frc.table,
                "modulation": self.frc.modulation, "code_rate_1024": self.frc.code_rate_1024,
                "tbs": self.frc.payload, "snr_db": self.snr_db, "label": self.label}


def pusch_requirements(table: str | None = None, **match) -> list[Requirement]:
    """The PUSCH requirements of TS 38.104 Tables 8.2.1.2-1 to 8.2.1.2-20, optionally only
    ``table`` (``"8.2.1.2-1"``) and rows whose fields equal ``match`` (``n_rx=2``,
    ``channel="TDLB100-400"``, ``mapping="A"``, ``frc="G-FR1-A3-8"``...).

    Rows whose FRC does not fit the table (Table 8.2.1.2-20 names 30 kHz FRCs in a 15 kHz table)
    carry ``frc_mismatch``.
    """
    out = []
    for r in tables()["requirements"]:
        if table is not None and r["table"] != table:
            continue
        if any((r["frc"] if k == "frc" else r.get(k)) != v for k, v in match.items()):
            continue
        out.append(Requirement(table=r["table"], mapping=r["mapping"], bandwidth_mhz=r["bandwidth_mhz"],
                               scs_khz=r["scs_khz"], fraction=r["fraction"], n_tx=r["n_tx"], n_rx=r["n_rx"],
                               channel=r["channel"], correlation=r["correlation"],
                               frc=frc(r["frc"], r["frc_table"]), additional_position=r["additional_position"],
                               snr_db=float(r["snr_db"]), frc_mismatch=r.get("frc_mismatch")))
    return out


def pusch_slot(req_or_frc, mapping: str = "A", bandwidth_mhz: int | None = None, cell_id: int = 0):
    """``(carrier, SharedChannel)`` of a requirement or FRC with the test parameters of
    Table 8.2.1.1-1: the FRC's symbols from symbol 0 (14 for the slot-based FRCs), DM-RS type 1,
    single symbol, the FRC's additional positions (l0 = 2 for mapping A, 0 for B), both CDM
    groups without data (PUSCH to DM-RS EPRE -3 dB), ports 0 to layers - 1, N_ID^0 = 0,
    n_SCID = 0, the whole bandwidth, no hopping."""
    from .dmrs import DMRSConfig, SharedChannel
    from .numerology import Carrier

    if isinstance(req_or_frc, Requirement):
        f, mapping, bw = req_or_frc.frc, req_or_frc.mapping, req_or_frc.bandwidth_mhz
    else:
        f, bw = req_or_frc, bandwidth_mhz
        if f.n_symbols < 4:             # mapping type A needs L >= 4 (TS 38.214 Table 6.1.2.1-1)
            mapping = "B"
    car = Carrier(n_rb=f.n_rb, scs_khz=f.scs_khz) if bw is None else Carrier(bandwidth_mhz=bw, scs_khz=f.scs_khz)
    if car.n_rb != f.n_rb:
        raise ValueError(f"{f.name} has {f.n_rb} RB, the {bw} MHz carrier {car.n_rb}")
    dm = DMRSConfig(config_type=1, type_a_position=2, additional_position=f.additional_position, length=1,
                    cdm_groups_without_data=2, scrambling_id=(0, 0), n_scid=0)
    ch = SharedChannel(link="uplink", mapping=mapping, start_symbol=0, n_symbols=f.n_symbols,
                       ports=tuple(range(f.layers)), dmrs=dm, rnti=1, n_id=cell_id)
    return car, ch


def check_frc(f: FRC) -> dict:
    """Recompute an FRC with Propagon Link: TBS (TS 38.214 6.1.4.2), TB CRC, code blocks and
    K' (TS 38.212 5.2.2) and the coded bits per slot G.  Returns ``{field: (spec, propagon)}``."""
    from .dmrs import slot_grid
    from .sch import sch_layout, transport_block_size

    car, ch = pusch_slot(f)
    sg = slot_grid(car, ch)
    tbs = transport_block_size(f.qm, f.rate, f.n_rb, n_symb=f.n_symbols, n_dmrs_prb=12 * f.n_dmrs_symbols,
                               n_layers=f.layers)
    G = sg.n_data_re * f.qm * f.layers
    lay = sch_layout(tbs, f.rate, G, f.qm, f.layers)
    return {"payload": (f.payload, int(tbs)), "tbs_slot_grid": (f.payload, int(sg.tbs(f.qm, f.rate))),
            "tb_crc": (f.tb_crc, 24 if lay.crc == "24A" else 16),
            "n_code_blocks": (f.n_code_blocks, lay.C), "k_prime": (f.k_prime, lay.Kp),
            "cb_crc": (f.cb_crc, 24 if lay.C > 1 else 0),
            "bits_per_slot": (f.bits_per_slot, int(G)),
            "re_per_slot": (f.re_per_slot, int(sg.n_data_re) * f.layers)}


# ---------------------------------------------------------------------------------------------
# propagation conditions (Annex G)
# ---------------------------------------------------------------------------------------------
def delay_profile(name: str):
    """A TS 38.104 Table G.2.1.1-2..4 tapped delay line (``"TDLA30"``, ``"TDLB100"``,
    ``"TDLC300"``) as a :class:`propagon.cdl.TDL` with its absolute delays."""
    from ..cdl import TDL

    p = tables()["delay_profiles"][name]
    t = np.asarray(p["taps_ns_db"], float)
    ds = float(p["ds_ns"]) * 1e-9
    return TDL(delays=t[:, 0] * 1e-9 / ds, powers_db=t[:, 1], los=np.zeros(len(t), bool),
               delay_spread=ds, name=name)


def conformance_channel(name: str = "TDLB100-400"):
    """``(TDL, max Doppler in Hz)`` of a Table G.2.2-1 combination such as ``"TDLC300-100"``."""
    c = tables()["channels"][name]
    return delay_profile(c["profile"]), float(c["max_doppler_hz"])


def _freq_response(coeff, delays, f):
    """(T, n_sc, n_rx, n_tx) from tap gains (T, n_rx, n_tx, L) and delays (L,)."""
    E = np.exp(-2j * np.pi * f[:, None] * delays[None, :])
    return np.einsum("fl,trul->tfru", E, coeff)


# ---------------------------------------------------------------------------------------------
# HARQ throughput
# ---------------------------------------------------------------------------------------------
@dataclass
class ThroughputResult:
    snr_db: np.ndarray
    throughput: np.ndarray          # fraction of the maximum throughput (one TB per slot)
    bler_first: np.ndarray          # BLER of the first transmission
    residual_bler: np.ndarray       # TBs still wrong after the last transmission
    transmissions: np.ndarray       # mean transmissions per TB
    tbs: int
    n_tb: int
    layers: int
    n_rx: int
    G: int
    code_blocks: int
    seconds: float = 0.0
    settings: dict = field(default_factory=dict)
    bler_after: np.ndarray | None = None    # (SNR, transmission k): TBs still wrong after k + 1 transmissions

    def snr_at(self, fraction: float = 0.7) -> float:
        """SNR (dB) where the throughput first reaches ``fraction``, interpolated linearly;
        -inf if already reached at the lowest SNR, nan if never reached."""
        t, s = self.throughput, self.snr_db
        for i in range(t.size):
            if t[i] >= fraction:
                if i == 0:
                    return -np.inf
                return float(s[i - 1] + (s[i] - s[i - 1]) * (fraction - t[i - 1]) / (t[i] - t[i - 1]))
        return float("nan")

    def bler_interval(self, level: float = 0.95, residual: bool = False) -> tuple:
        """``(low, high)`` arrays over the SNRs: the interval of ``bler_first`` (or of ``residual_bler``) from the number
        of transport blocks simulated. Every block has its own channel, thus they are independent trials."""
        from ..uncertainty import proportion_interval
        p = np.asarray(self.residual_bler if residual else self.bler_first)
        return proportion_interval(p * self.n_tb, self.n_tb, level)

    def as_dict(self) -> dict:
        return {"snr_db": self.snr_db.tolist(), "throughput": self.throughput.tolist(),
                "bler_first": self.bler_first.tolist(), "residual_bler": self.residual_bler.tolist(),
                "transmissions": self.transmissions.tolist(), "tbs": self.tbs, "n_tb": self.n_tb,
                "layers": self.layers, "n_rx": self.n_rx, "G": self.G, "code_blocks": self.code_blocks,
                "bler_after": None if self.bler_after is None else np.asarray(self.bler_after).tolist(),
                "seconds": round(self.seconds, 2), "settings": self.settings}


def run_harq(carrier, pusch, qm: int, rate: float, snr_db, channel="TDLB100-400", n_rx: int = 2,
             n_tb: int = 100, max_transmissions: int = MAX_TRANSMISSIONS, rv_sequence=RV_SEQUENCE,
             rtt_slots: int = 8, estimator: str = "lmmse", detector: str = "mmse", rng=None,
             batch: int | None = None, max_iter: int = 20, cell_id: int = 0, aggregation: int = 1,
             bundling: bool = False, cfo_hz=0.0, frequency_offset=None) -> ThroughputResult:
    """Throughput of a PUSCH (or PDSCH) with HARQ over a fading channel, per SNR.

    Each transport block gets its own realisation of ``channel`` (a Table G.2.2-1 name, or a
    ``(TDL, max_doppler_hz)`` pair), with one transmit antenna per layer (identity precoding,
    TPMI 0) and ``n_rx`` receive antennas, all uncorrelated.  Transmission k (rv
    ``rv_sequence[k]``) goes ``k * rtt_slots`` slots after the first, so the fading has moved
    on as far as the Doppler takes it; the receiver estimates the channel from the DM-RS
    (``estimator`` ``"perfect"``, ``"ls"`` or ``"lmmse"``), detects the layers (``detector``),
    and combines the soft bits of all transmissions of the block (incremental redundancy).
    A block stops after its first success or ``max_transmissions``.  ``rv_sequence`` (0, 0, 0,
    0) gives chase combining instead (the same coded bits again, soft bits added).

    Throughput is the fraction of the maximum: successful blocks over transmissions (each
    transmission takes one slot).  SNR is per receive antenna, Es/N0 with the average channel
    gain 1, as TS 38.104 8.1.1 defines it.  Every SNR sees the same blocks, channels and noise
    (scaled), so the curve is smooth in SNR.

    ``aggregation`` K > 1 makes every HARQ transmission K consecutive slots (PUSCH repetition
    type A, slot aggregation) whose redundancy versions run through ``rv_sequence`` from one
    occasion to the next (TS 38.108 8.2.4/8.2.5: the effective sequence 0, 2, 3, 1); the
    receiver combines the K slots and decodes once, and the maximum throughput is one block
    per transmission.  Transmission k starts ``k * max(rtt_slots, K)`` slots after the first.
    ``bundling`` estimates the channel jointly over the K slots of a transmission (DM-RS
    bundling with a time-domain window of K slots, :func:`~propagon.link.estimate_bundle`,
    with the channel's maximum Doppler) instead of slot by slot.

    ``cfo_hz`` is a carrier frequency offset left on the signal (Hz; one value, or one per
    transport block, cycled), such as the residual of a satellite UE's Doppler
    pre-compensation: every tap rotates by ``e^{j 2 pi f t}`` over the block's slots (the
    common phase; the inter-carrier interference, below -20 dB for offsets under 5 % of the
    subcarrier spacing, is left out).  ``frequency_offset`` is what the bundled estimator
    assumes: None (no offset), ``"estimate"`` (from the DM-RS of the bundle,
    :func:`~propagon.link.estimation.estimate_frequency_offset`), ``"known"`` (the true
    offset) or a value in Hz.
    """
    from . import channel as _ch
    from .detection import detect, layer_map
    from .dmrs import slot_grid
    from .estimation import estimate_bundle, estimate_channel
    from .modulation import modulate, random_bits
    from .sch import sch_combine, sch_decode, sch_encode, sch_layout
    from .sequences import descramble, scramble
    from .sim import _precoder

    t0 = time.time()
    rng = np.random.default_rng(rng)
    base = int(rng.integers(0, 1 << 62))
    tdl, fd = conformance_channel(channel) if isinstance(channel, str) else channel
    sg = slot_grid(carrier, pusch, cell_id=cell_id)
    v = sg.n_layers
    sch = SCHEMES[int(qm)]
    G = sg.n_data_re * qm * v
    tbs = int(sg.tbs(qm, rate))
    lay = sch_layout(tbs, rate, G, qm, v)
    W = _precoder(v, v)
    c_init = sg.scrambling_cinit
    snrs = np.atleast_1d(np.asarray(snr_db, float))
    S = snrs.size
    n0s = 10 ** (-snrs / 10)
    nmax = int(max_transmissions)
    K = int(aggregation)
    cfo = np.atleast_1d(np.asarray(cfo_hz, float))
    rvs = [int(rv_sequence[j % len(rv_sequence)]) for j in range(nmax * K)]       # per occasion
    slot_s = 1e-3 / (carrier.scs_khz / 15)
    nsym = carrier.symbols_per_slot
    t_sym = carrier.symbol_times(1, where="centre")
    gap = max(int(rtt_slots), K)
    slot_of = [k * gap + a for k in range(nmax) for a in range(K)]                 # slot of occasion k K + a
    times = np.concatenate([s * slot_s + t_sym for s in slot_of])
    f = carrier.subcarrier_frequencies()
    delays = tdl.taps()[0]
    if batch is None:                  # keep the soft buffers of a batch near 64 MB
        batch = max(1, min(int(n_tb), int(8e6 // max(1, S * lay.C * lay.N))))
    ok = np.zeros(S, int)
    first_err = np.zeros(S, int)
    n_tx = np.zeros(S, int)
    resid = np.zeros(S, int)
    after = np.zeros((S, nmax), int)
    for b0 in range(0, int(n_tb), batch):
        idx = np.arange(b0, min(int(n_tb), b0 + batch))
        m = idx.size
        tb = np.stack([random_bits(tbs, np.random.default_rng([base, int(i)])) for i in idx])
        coeff = [tdl.channel(times=times, max_doppler=fd, n_rx=n_rx, n_tx=v,
                             rng=np.random.default_rng([base, int(i), 1])).coeff for i in idx]
        if np.any(cfo != 0):
            coeff = [c_ * np.exp(2j * np.pi * cfo[int(i) % cfo.size] * times)[:, None, None, None]
                     for c_, i in zip(coeff, idx)]
        need = np.ones((S, m), bool)               # still to deliver
        buf = np.zeros((S, m, lay.C, lay.N))
        for k in range(nmax):
            if not need.any():
                break
            cols = np.flatnonzero(need.any(axis=0))
            occ = [k * K + a for a in range(K)]
            cws = [sch_encode(tb[cols], rate, G, qm, v, rv=rvs[o]) for o in occ]
            pairs, llrs = [], []
            for c_, j in enumerate(cols):
                rxs, Heffs, ws = [], [], []
                for a, o in enumerate(occ):
                    H = _freq_response(coeff[j][o * nsym:(o + 1) * nsym], delays, f)  # (14, K, R, U)
                    Heffs.append(np.einsum("skru,uv->skrv", H, W))
                    grid = sg.map(layer_map(modulate(scramble(cws[a][c_], c_init), sch), v))
                    rxs.append(_ch.apply_channel_freq(np.einsum("uv,vks->uks", W, grid), H))
                    seed = [base, int(idx[j]), 2, k] if K == 1 else [base, int(idx[j]), 2, k, a]
                    w = np.random.default_rng(seed).standard_normal((2,) + rxs[-1].shape)
                    ws.append((w[0] + 1j * w[1]) / np.sqrt(2))
                for s in np.flatnonzero(need[:, j]):
                    ys = [r + np.sqrt(n0s[s]) * w for r, w in zip(rxs, ws)]
                    if estimator == "perfect":
                        est = [(Hx, n0s[s]) for Hx in Heffs]
                    elif bundling and K > 1:
                        fo = cfo[int(idx[j]) % cfo.size] if frequency_offset == "known" else frequency_offset
                        eb = estimate_bundle(ys, sg, [slot_of[o] for o in occ], fd, method=estimator,
                                             frequency_offset=fo)
                        est = [(e.H, e.n0 + float(np.sum(e.err_var))) for e in eb]
                    else:
                        est = []
                        for y in ys:
                            e = estimate_channel(y, sg, method=estimator)
                            est.append((e.H, e.n0 + float(np.sum(e.err_var))))
                    pairs.append((s, j))
                    llrs.append([descramble(detect(sg.extract(y).T, sg.extract_channel(Hr), n0r, sch,
                                                   detector).reshape(-1), c_init)
                                 for y, (Hr, n0r) in zip(ys, est)])
            ss = np.array([p[0] for p in pairs])
            jj = np.array([p[1] for p in pairs])
            L_occ = np.asarray(llrs)                                     # (pairs, K, G)
            soft = buf[ss, jj]
            for a in range(K - 1):                                       # repetitions: combine first
                soft = sch_combine(L_occ[:, a], tbs, rate, qm, v, rv=rvs[occ[a]], buffer=soft)
            res = sch_decode(L_occ[:, K - 1], tbs, rate, qm, v, rv=rvs[occ[-1]], buffer=soft,
                             max_iter=max_iter)
            buf[ss, jj] = res.buffer
            np.add.at(n_tx, ss, 1)
            good = res.tb_ok
            np.add.at(ok, ss[good], 1)
            if k == 0:
                np.add.at(first_err, ss[~good], 1)
            need[ss[good], jj[good]] = False
            after[:, k] += need.sum(axis=1)
        resid += need.sum(axis=1)
    n = int(n_tb)
    return ThroughputResult(snr_db=snrs, throughput=ok / np.maximum(n_tx, 1), bler_first=first_err / n,
                            residual_bler=resid / n, transmissions=n_tx / n, tbs=tbs, n_tb=n, layers=v,
                            bler_after=after / n,
                            n_rx=int(n_rx), G=int(G), code_blocks=lay.C, seconds=time.time() - t0,
                            settings={"channel": channel if isinstance(channel, str) else tdl.name,
                                      "max_doppler_hz": fd, "rtt_slots": rtt_slots, "rv": rvs,
                                      "estimator": estimator, "detector": detector,
                                      "aggregation": K, "bundling": bool(bundling and K > 1),
                                      "cfo_hz": cfo.tolist() if cfo.size > 1 else float(cfo[0]),
                                      "frequency_offset": frequency_offset})


# ---------------------------------------------------------------------------------------------
# validation against the requirements
# ---------------------------------------------------------------------------------------------
@dataclass
class ValidationResult:
    requirement: Requirement
    result: ThroughputResult
    simulated_snr_db: float         # SNR where the simulated throughput reaches the fraction
    margin_db: float                # requirement minus simulated (positive: better than required)
    throughput_at_requirement: float
    passed: bool                    # throughput at the required SNR >= the fraction

    def as_dict(self) -> dict:
        return {"requirement": self.requirement.as_dict(), "result": self.result.as_dict(),
                "simulated_snr_db": self.simulated_snr_db, "margin_db": self.margin_db,
                "throughput_at_requirement": self.throughput_at_requirement, "passed": self.passed}


def _merge(a: ThroughputResult, b: ThroughputResult) -> ThroughputResult:
    """Two runs of the same blocks (same ``rng`` and ``n_tb``) at other SNRs, as one sorted run."""
    snr = np.concatenate([a.snr_db, b.snr_db])
    o = np.argsort(snr, kind="stable")
    keep = o[np.concatenate([[True], np.diff(snr[o]) > 1e-9])]
    cat = {k: np.concatenate([getattr(a, k), getattr(b, k)])[keep]
           for k in ("snr_db", "throughput", "bler_first", "residual_bler", "transmissions")}
    return ThroughputResult(**cat, tbs=a.tbs, n_tb=a.n_tb, layers=a.layers, n_rx=a.n_rx, G=a.G,
                            code_blocks=a.code_blocks, seconds=a.seconds + b.seconds, settings=a.settings)


def validate(req: Requirement, n_tb: int = 100, snr_db=None, coarse_tb: int | None = None, rng=None,
             **kw) -> ValidationResult:
    """Simulate one requirement and compare with it.  ``kw`` go to :func:`run_harq`.

    Without ``snr_db`` the search has two passes over the same blocks (common random numbers):
    ``coarse_tb`` blocks (default ``n_tb // 4``, at least 20) at 1 dB steps from 7 dB below the
    requirement up to it, then ``n_tb`` blocks at 0.5 dB steps 1.5 dB either side of the SNR
    where the coarse pass reached the required throughput, extended 1.5 dB at a time while the
    crossing lies outside.  The required SNR is always run.
    """
    if req.frc_mismatch:
        raise ValueError(f"Table {req.table}: {req.frc_mismatch}")
    car, ch = pusch_slot(req)
    frac = req.fraction / 100
    args = dict(channel=req.channel, n_rx=req.n_rx, rng=rng, **kw)
    coarse = None
    if snr_db is None:
        nc = min(int(n_tb), max(20, int(n_tb) // 4)) if coarse_tb is None else int(coarse_tb)
        s1 = np.round(req.snr_db + np.arange(-7.0, 0.01, 1.0), 2)
        coarse = run_harq(car, ch, req.frc.qm, req.frc.rate, s1, n_tb=nc, **args)
        x = coarse.snr_at(frac)
        x = s1[0] if x == -np.inf else (req.snr_db if np.isnan(x) else x)
        snr_db = np.round(np.round(2 * x) / 2 + np.arange(-1.5, 1.51, 0.5), 2)
    snr = np.unique(np.round(np.append(np.asarray(snr_db, float), req.snr_db), 2))
    res = run_harq(car, ch, req.frc.qm, req.frc.rate, snr, n_tb=n_tb, **args)
    for _ in range(4 if coarse is not None else 0):     # bracket the crossing
        x = res.snr_at(frac)
        if np.isfinite(x):
            break
        lo, hi = res.snr_db.min(), res.snr_db.max()
        more = lo - np.array([1.5, 1.0, 0.5]) if x == -np.inf else hi + np.array([0.5, 1.0, 1.5])
        res = _merge(res, run_harq(car, ch, req.frc.qm, req.frc.rate, np.round(more, 2), n_tb=n_tb, **args))
    if res.tbs != req.frc.payload:
        raise AssertionError(f"TBS {res.tbs} differs from the FRC payload {req.frc.payload}")
    if coarse is not None:
        res.settings["coarse"] = {"snr_db": coarse.snr_db.tolist(), "throughput": coarse.throughput.tolist(),
                                  "n_tb": coarse.n_tb}
        res.seconds += coarse.seconds
    s70 = res.snr_at(frac)
    at = float(res.throughput[np.flatnonzero(np.isclose(res.snr_db, req.snr_db))[0]])
    return ValidationResult(req, res, s70, float(req.snr_db - s70), at, bool(at >= frac))
