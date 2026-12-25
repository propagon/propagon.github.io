"""Uplink and downlink in one slot loop: legacy TDD, subband full duplex
(SBFD) and dynamic TDD with cross-link interference (System 2.0, module 3).

:class:`DuplexSimulation` runs both link directions of a network at once,
slot by slot, with the evaluation methodology of TR 38.858 V18.2.0 Annex A:

* Slot formats (:class:`FrameConfig`): legacy TDD ``DDDSU`` with S =
  [12D:2G:0U]; the SBFD alternatives of Annex A.7 (Alt 1 ``DXXXU``, Alt 2
  ``XXXXU``, Alt 3 ``XXXXU`` against legacy ``DDSUU``, Alt 4 ``XXXXX``),
  where X is an SBFD slot: downlink in two DL subbands, uplink in the UL
  subband between them, guard bands of NG PRBs (subband configuration #1,
  <ND, NU, NG> = <104, 55, 5> on 273 PRBs; <98, 67, 5> for Alt 3), with
  the UL and DL resource ratios of Table A.7-1; dynamic TDD
  with flexible slots ``F`` that every cell turns into D or U from its own
  queues. Every cell can have its own frame (for example SBFD cells next to
  legacy TDD cells).
* Cross-link interference (:class:`CLIConfig`, Annex A.2 with the RF
  parameters of Annex E Tables E.2.3-1 and E.2.4-1 and TR 38.858 Table
  10.2-1): gNB self-interference (A-2) from the ratio of self-interference
  alpha_SI (by default the value that desenses the receiver by 1 dB when the
  DL subbands are fully used); co-site inter-sector CLI (A-3, A-4) with
  spatial and digital isolation and the BS ACLR / ACS; inter-site gNB-gNB
  CLI (A-5) on the large-scale coupling of :func:`gnb_gnb_links`, both
  inter-subband (leakage through 1/ACLR + 1/ACS) and co-channel (dynamic
  TDD, the aggressor's downlink on the victim's uplink PRBs); UE-UE CLI
  (A-8) on the large-scale coupling of :func:`ue_ue_links`: in-band emission
  of TS 38.101-1 Table 6.4.2.3-1 (EVM of Table 6.4.2.1-1 for the
  aggressor's modulation) plus in-channel selectivity, or the full power
  where the aggressor's uplink overlaps the victim's downlink; optionally the
  piecewise BS noise figure of formula (A-14) on the total power at the
  receiver input (receiver blocking above B).
* Both directions use the machinery of :class:`SystemSimulation`: the
  fast-fading channels of every user to its ``n_links`` strongest cells
  (evaluated only for the users that are scheduled or measuring), delayed
  CSI, proportional-fair scheduling on resource block groups aligned with
  the subbands, MCS selection with outer loop, HARQ with chase combining.
  The gNB estimates the uplink interference per resource block group as a
  running average over the past uplink slots of the same kind (legacy U,
  SBFD X, flexible F), since cross-link interference differs between them
  (in the spirit of the two subframe sets of LTE eIMTA).
  SU-MIMO with rank adaptation in both directions (TR 38.858 Table C.2-1
  UEs: 4 receive and 2 transmit ports): eigen-beamforming with equal power
  per layer and up to ``dl_max_rank`` downlink layers from the CSI report
  (the rank with the highest predicted rate, every layer able to carry the
  lowest MCS), up to ``ul_max_rank`` uplink layers precoded from the last
  SRS, open-loop uplink power control spread over the layers, MMSE-IRC
  receivers, one codeword per user.
* Timing: downlink HARQ-ACK in the first uplink-capable slot at least ``k1``
  slots after the data, retransmission ``k3`` slots after the ACK; uplink
  data waits for a scheduling request in an uplink-capable slot, a grant in
  the next downlink-capable slot and the PUSCH ``k2`` slots later; uplink
  retransmissions follow a new grant the same way. These waits are what
  makes uplink opportunities in every slot (SBFD) cut latency.
* Metrics (Annex A.4, :class:`DuplexResult`): Average-, Median- and
  Tail-UPT per user (unfinished packets count their served bits over the
  served time), packet latency and UE-average latency, Type-1 and Type-2
  resource utilization, unfinished packet rate.

Limits: SU-MIMO only (no MU-MIMO, which some companies used), eigen
precoding instead of codebooks, large-scale (white) gNB-gNB and UE-UE CLI
(Annex A.2 options without small-scale fading), no PUCCH / PRACH / SRS
resources, the same antenna panel for downlink and uplink (SBFD antenna
configuration option 2: two panels of the legacy size, both at the same
place), uplink allocations in whole resource block groups.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from ..antenna import AntennaArray
from .abstraction import LinkAbstraction, MIESMAbstraction, rbg_size
from .budget import LinkBudget, link_budget, thermal_noise_dbm
from .duplex import CAL_CASES, drop_38858, gnb_gnb_links, network_38858, sbfd_range, ue_ue_links
from .fading import NetworkChannel
from .network import require_one_carrier
from .scheduler import OuterLoop, make_scheduler
from .simulation import SimulationResult, _Buffers, _ChannelPack, _TB
from .traffic import FTPModel3, Packets

__all__ = ["FrameConfig", "SBFD_ALTS", "CLIConfig", "DuplexSimulation", "DuplexResult", "upt_metrics", "ftp3_traffic",
           "EVM_UE", "ibe_db", "SBFD_LOADS", "sbfd_scenario", "compare_sbfd"]

#: TS 38.101-1 V19.7.0 Table 6.4.2.1-1: PUSCH EVM limits (fraction) by modulation order Q_m
#: (1: pi/2-BPSK, 2: QPSK, 4: 16QAM, 6: 64QAM, 8: 256QAM)
EVM_UE = {1: 0.30, 2: 0.175, 4: 0.125, 6: 0.08, 8: 0.035}

_DL_KINDS = "DSX"
_UL_KINDS = "UX"
# the gNB keeps one uplink interference estimate per kind of uplink slot, since cross-link
# interference differs between them: legacy U slots, SBFD X slots, flexible F slots
_UL_CLASS = {"U": 0, "X": 1, "F": 2}


def _eig_desc(M):
    """Eigenvalues (descending, clipped at 0) and eigenvectors (columns in
    the same order) of the Hermitian matrices M (..., n, n)."""
    lam, vec = np.linalg.eigh(M)
    return np.maximum(lam[..., ::-1], 0.0), vec[..., ::-1]


def _dl_eigen(H, m):
    """The ``m`` dominant right singular vectors (..., Nt, m) and squared
    singular values (..., m) of H (..., Nr, Nt), from the eigenvectors of
    the small Nr x Nr matrix H H^H (H^H u = sigma v)."""
    Hd = H.astype(np.complex128)
    Hh = np.conj(np.swapaxes(Hd, -1, -2))
    lam, Uv = _eig_desc(Hd @ Hh)
    m = int(min(m, lam.shape[-1]))
    V = Hh @ Uv[..., :m]
    V /= np.maximum(np.linalg.norm(V, axis=-2, keepdims=True), 1e-300)
    return V.astype(np.complex64), lam[..., :m]


def _gram_inv(G, R):
    """G^H R^-1 G (..., r, r) for effective channels G (..., N, r) and
    covariances R (..., N, N), in double precision."""
    Gd = G.astype(np.complex128)
    X = np.linalg.solve(R.astype(np.complex128), Gd)
    return np.conj(np.swapaxes(Gd, -1, -2)) @ X


def _mmse_sinr(A, p_layer):
    """Post-MMSE SINR per layer (..., r) from A = G^H R^-1 G (..., r, r) with
    power ``p_layer`` per layer: 1 / [(I + p A)^-1]_ll - 1."""
    r = A.shape[-1]
    M = np.eye(r) + np.asarray(p_layer, float)[..., None, None] * A
    d = np.real(np.diagonal(np.linalg.inv(M), axis1=-2, axis2=-1))
    return np.maximum(1.0 / np.maximum(d, 1e-300) - 1.0, 0.0)


def ibe_db(p_rb_dbm, delta_rb, l_crb: int, n_rb: int = 273, qm: int = 2, scs: float = 30e3):
    """In-band emission of an uplink allocation into one non-allocated RB
    (dBm), TR 38.858 formula (A-8) for FR1 with TS 38.101-1 Table 6.4.2.3-1:
    max(P_rb - 30 dB, General) with General = P_rb + max(-25 - 10 log10(N_RB
    / L_CRB), 20 log10(EVM) - 3 - 5 (|Delta_RB| - 1) / L_CRB, -57 dBm + 10
    log10(SCS / 15 kHz) - P_rb); the IQ-image term is left out (DUD pattern).
    ``p_rb_dbm``: power per allocated RB; ``delta_rb``: offset from the
    allocation (1 = the first RB outside it); ``l_crb``: allocated RBs;
    ``n_rb``: transmission bandwidth configuration; ``qm``: modulation."""
    p = np.asarray(p_rb_dbm, float)
    d = np.maximum(np.abs(np.asarray(delta_rb, float)), 1.0)
    L = max(int(l_crb), 1)
    evm = EVM_UE.get(int(qm), EVM_UE[2])
    gen = p + np.maximum.reduce([np.full(np.broadcast(p, d).shape, -25.0 - 10 * math.log10(n_rb / L)),
                                 20 * math.log10(evm) - 3.0 - 5.0 * (d - 1.0) / L + 0 * p,
                                 -57.0 + 10 * math.log10(scs / 15e3) - p + 0 * d])
    return np.maximum(p - 30.0, gen)


# --------------------------------------------------------------------------- #
# frame structures
# --------------------------------------------------------------------------- #

# TR 38.858 Table A.7-1 (FR1, 273 PRBs): frame structure, simulated slot pattern, legacy TDD
# reference and <ND, NU, NG>. The upper ends of the table's Alt 1 ratios (UL 32.09 %, DL 62.86 %)
# count the D slot before the first SBFD slot with 12 DL symbols and 2 guard symbols (the UL
# subband switches from DL to UL there), so Alt 1 runs as SXXXU; no other guard symbols.
SBFD_ALTS = {1: ("DXXXU", "SXXXU", "DDDSU", (104, 55, 5)), 2: ("XXXXU", "XXXXU", "DDDSU", (104, 55, 5)),
             3: ("XXXXU", "XXXXU", "DDSUU", (98, 67, 5)), 4: ("XXXXX", "XXXXX", "DDDSU", (104, 55, 5))}


@dataclass
class FrameConfig:
    """Slot formats of one TDD period. ``pattern``: one letter per slot, D
    (downlink), S (special: ``special`` = DL, guard, UL symbols; uplink
    symbols are not used), U (uplink), X (SBFD: DL in the DL subbands, UL in
    the UL subband) or F (flexible: the cell picks D or U every slot from its
    queues, dynamic TDD). ``subbands``: <ND, NU, NG> PRBs of the {DUD} SBFD
    subband configuration (needed for X slots); ``name`` for reports."""
    pattern: str = "DDDSU"
    special: tuple = (12, 2, 0)
    subbands: tuple | None = None
    name: str = ""

    def __post_init__(self):
        self.pattern = str(self.pattern).upper()
        if not self.pattern or any(ch not in "DSUXF" for ch in self.pattern):
            raise ValueError("pattern letters must be D, S, U, X or F")
        if "X" in self.pattern and self.subbands is None:
            raise ValueError("X (SBFD) slots need subbands=(ND, NU, NG)")
        if not self.name:
            self.name = self.pattern

    @classmethod
    def tdd(cls, pattern: str = "DDDSU", special=(12, 2, 0)) -> "FrameConfig":
        """Legacy static TDD (TR 38.858 baseline {DDDSU}, S = [12D:2G:0U])."""
        return cls(pattern, tuple(special), None, f"TDD {pattern}")

    @classmethod
    def sbfd(cls, alt: int = 2, subbands=None) -> "FrameConfig":
        """Semi-static SBFD of TR 38.858 Annex A.7: Alt 1 {DXXXU} (run as
        SXXXU, see ``SBFD_ALTS``), Alt 2 and Alt 3 {XXXXU}, Alt 4 {XXXXX}.
        ``subbands`` default: configuration #1 <104, 55, 5> (Note 1 of Table
        A.7-1), <98, 67, 5> for Alt 3 (Note 2). Compare with :meth:`legacy`
        of the same alternative."""
        if int(alt) not in SBFD_ALTS:
            raise ValueError("alt must be 1, 2, 3 or 4 (TR 38.858 Table A.7-1)")
        name, pat, _, sb = SBFD_ALTS[int(alt)]
        return cls(pat, (12, 2, 0), tuple(subbands or sb), f"SBFD Alt {alt} {name}")

    @classmethod
    def legacy(cls, alt: int = 2) -> "FrameConfig":
        """The legacy TDD reference of SBFD alternative ``alt``: {DDDSU}, or
        {DDSUU} for Alt 3 (Table A.7-1), S = [12D:2G:0U]."""
        if int(alt) not in SBFD_ALTS:
            raise ValueError("alt must be 1, 2, 3 or 4 (TR 38.858 Table A.7-1)")
        return cls.tdd(SBFD_ALTS[int(alt)][2])

    @classmethod
    def dynamic(cls, pattern: str = "DFFFU") -> "FrameConfig":
        """Dynamic TDD: the F slots follow each cell's traffic."""
        return cls(pattern, (12, 2, 0), None, f"dynamic TDD {pattern}")

    def kind(self, n: int) -> str:
        return self.pattern[n % len(self.pattern)]

    def ratios(self, n_prb: int = 273) -> dict:
        """UL and DL resource ratios per TDD period (TR 38.858 Table A.7-1):
        RBs of each direction (guard bands and symbols excluded, S slots with
        their DL symbols) over all RBs of the period; F slots count as DL."""
        dl = ul = 0.0
        for ch in self.pattern:
            if ch in "DF":
                dl += n_prb
            elif ch == "S":
                dl += n_prb * self.special[0] / 14
                ul += n_prb * self.special[2] / 14
            elif ch == "U":
                ul += n_prb
            elif ch == "X":
                nd, nu, ng = self.subbands
                ul += nu
                dl += n_prb - nu - 2 * ng
        tot = n_prb * len(self.pattern)
        return dict(ul=ul / tot, dl=dl / tot)


def _rbg_layout(n_prb: int, P: int, subbands):
    """RBG sizes (K,) and the subband of every RBG ('D', 'G' or 'U'); RBGs
    are cut from the start of every subband so none straddles two."""
    if subbands is None:
        K = int(math.ceil(n_prb / P))
        sizes = [P] * (K - 1) + [n_prb - P * (K - 1)]
        return np.array(sizes, int), np.array(["D"] * K)
    nd, nu, ng = (int(x) for x in subbands)
    nd2 = n_prb - nd - nu - 2 * ng
    if nd2 <= 0:
        raise ValueError(f"subbands {subbands} do not fit in {n_prb} PRBs")
    sizes, region = [], []
    for width, reg in ((nd, "D"), (ng, "G"), (nu, "U"), (ng, "G"), (nd2, "D")):
        left = width
        while left > 0:
            s = min(P, left)
            sizes.append(s)
            region.append(reg)
            left -= s
    return np.array(sizes, int), np.array(region)


# --------------------------------------------------------------------------- #
# cross-link interference parameters
# --------------------------------------------------------------------------- #

@dataclass
class CLIConfig:
    """Cross-link interference and receiver model (TR 38.858 V18.2.0).

    ``si_db``: ratio of self-interference alpha_SI (dB, formula (A-1)); None:
    the value at which a fully used downlink raises the uplink noise floor by
    ``si_desense_db`` (Annex A.2.1, 1 dB in Table E.2.3-1).
    ``co_site_spatial_db`` / ``co_site_digital_db``: isolation between the
    sectors of a site (the Annex B workbook options: 75, 93 or 100 dB spatial,
    0 or 10 dB digital; 100 + 10 recommended); alpha_co-site of (A-4) adds
    10 log10(1 / (1/ACLR + 1/ACS)). ``aclr_bs_db`` / ``acs_bs_db``: 45 and 50
    dBc (Table E.2.3-1 baselines). ``ics_ue_db``: UE in-channel selectivity,
    33 dB (Table 10.2-1). ``nf_model``: ``"fixed"`` (the cells' noise figure)
    or ``"piecewise"`` (formula (A-14) with ``nf_piecewise`` = (A, B, C, D):
    FR1 wide area without sub-band filter -43 dBm, -25 dBm, 5 dB, 14 dB) on
    the total received power at the receiver input (wanted and interfering
    uplink, the downlink of other sites and sectors before ACLR / ACS, and
    the own downlink after ``si_lna_isolation_db`` of antenna isolation; 95 dB
    puts a 53 dBm transmitter at the -42 dBm that companies report at the
    LNA input in TR 38.858 Clause 9). Above B the receiver is blocked.
    ``gnb_gnb``, ``ue_ue``, ``self_interference``, ``co_site``: switch the
    terms on or off. ``ue_ue_max_d2d``: UE pairs further apart add no CLI."""
    si_db: float | None = None
    si_desense_db: float = 1.0
    co_site_spatial_db: float = 100.0
    co_site_digital_db: float = 10.0
    aclr_bs_db: float = 45.0
    acs_bs_db: float = 50.0
    ics_ue_db: float = 33.0
    nf_model: str = "fixed"
    nf_piecewise: tuple = (-43.0, -25.0, 5.0, 14.0)
    si_lna_isolation_db: float = 95.0
    gnb_gnb: bool = True
    ue_ue: bool = True
    self_interference: bool = True
    co_site: bool = True
    ue_ue_max_d2d: float = 200.0

    @property
    def leak_bs(self) -> float:
        """1/ACLR + 1/ACS (linear)."""
        return 10 ** (-self.aclr_bs_db / 10) + 10 ** (-self.acs_bs_db / 10)

    def co_site_db(self) -> float:
        """alpha_co-site (dB) of formula (A-4)."""
        return self.co_site_spatial_db + self.co_site_digital_db - 10 * math.log10(self.leak_bs)

    @classmethod
    def none(cls) -> "CLIConfig":
        """No cross-link interference at all (an ideal reference)."""
        return cls(gnb_gnb=False, ue_ue=False, self_interference=False, co_site=False)


def _nf_piecewise(p_dbm, abcd):
    a, b, c, d = abcd
    p = np.asarray(p_dbm, float)
    nf = np.where(p < a, c, (d - c) / (b - a) * (p - a) + c)
    return nf, p >= b


# --------------------------------------------------------------------------- #
# traffic
# --------------------------------------------------------------------------- #

def ftp3_traffic(n_ues: int, duration: float, rate_dl: float, rate_ul: float, dl_bytes: float = 0.5e6,
                 ul_bytes: float = 0.125e6, seed: int | None = 0, rng=None) -> Packets:
    """FTP model 3 in both directions for every user (TR 38.858 Table A.6-1,
    traffic option 2 with the asymmetric packet sizes 0.5 / 0.125 Mbytes):
    Poisson arrivals of ``rate_dl`` / ``rate_ul`` packets per user and second."""
    rng = rng or np.random.default_rng(seed)
    parts = []
    for rate, size, d in ((rate_dl, dl_bytes, "DL"), (rate_ul, ul_bytes, "UL")):
        m = FTPModel3(rate=float(rate), file_bytes=float(size))
        m.direction = d
        p = m.arrivals(n_ues, duration, rng=rng)
        p.names, p.direction, p.flow_dir = [f"FTP3 {d}"], d, [d]
        parts.append(p)
    return Packets.concat(parts)


class _UlBuffers(_Buffers):
    """Uplink buffers: a packet joins the queue the gNB schedules from at its
    release time (after the scheduling request and grant), its UPT and
    latency count from its arrival."""

    def __init__(self, pk, U, release):
        super().__init__(pk, U)
        self.t_rel = np.asarray(release, float)
        order = np.argsort(self.t_rel, kind="stable")
        self._order = order

    def arrive(self, t, drop_expired):
        P, ue, bits = self.P, self.ue, self.bits
        while self.ptr < P and self.t_rel[self._order[self.ptr]] <= t + 1e-12:
            i = int(self._order[self.ptr])
            self.queues[ue[i]].append(i)
            self.unsent[ue[i]] += bits[i]
            self.ptr += 1


class _OneUser:
    """A one-user view of a :class:`NetworkChannel` for a per-user channel pack."""

    def __init__(self, ch, u):
        self.ch, self.u = ch, u
        self.links = [ch.links[u]]

    def user_coefficients(self, i):
        return self.ch.user_coefficients(self.u)


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #

def upt_metrics(packets: dict, t_end: float) -> dict:
    """UPT metrics of TR 38.858 Annex A.4.1 from a result's ``packets``:
    per packet size / delay; unfinished packets their served bits over the
    served time (end - arrival); dropped packets 0. Per user the Average-UPT
    (mean), Median-UPT and Tail-UPT (5 % worst) of its packets; returned
    with the users (``ue``) and per-packet values (``upt``)."""
    if packets is None or not len(packets["t"]):
        return dict(ue=np.zeros(0, int), average=np.zeros(0), median=np.zeros(0), tail=np.zeros(0),
                    upt=np.zeros(0))
    t, bits, done = packets["t"], packets["bits"], packets["done"]
    drop, acked = packets["dropped"], packets["acked_bits"]
    with np.errstate(divide="ignore", invalid="ignore"):
        upt = np.where(np.isfinite(done), bits / np.maximum(done - t, 1e-9),
                       acked / np.maximum(t_end - t, 1e-9))
    upt = np.where(drop, 0.0, upt)
    ue = packets["ue"]
    users = np.unique(ue)
    av, md, tl = [], [], []
    for u in users:
        x = upt[ue == u]
        av.append(x.mean())
        md.append(np.median(x))
        tl.append(np.percentile(x, 5))
    return dict(ue=users, average=np.array(av), median=np.array(md), tail=np.array(tl), upt=upt)


def _stats(x):
    x = np.asarray(x, float)
    if not x.size:
        return dict(mean=float("nan"), p5=float("nan"), p50=float("nan"), p95=float("nan"))
    return dict(mean=float(x.mean()), p5=float(np.percentile(x, 5)), p50=float(np.percentile(x, 50)),
                p95=float(np.percentile(x, 95)))


@dataclass
class DuplexResult:
    """Both directions of a :class:`DuplexSimulation` run: ``dl`` and ``ul``
    (:class:`SimulationResult`), the slot ``kinds`` (n_slots, C) actually used
    (F resolved), Type-1 / Type-2 resource utilization per direction and cell
    (``ru``), uplink noise figure / blocking statistics and the CLI levels
    (``cli``: mean interference per PRB in dBm by type), ``config``;
    ``activity``: PRBs used per slot and cell, ``dl_prb`` and ``ul_prb``
    (n_slots, C), and ``active`` (n_slots, C), the cells that could schedule
    (all, unless ``cell_active`` switched cells off), for the energy model of
    :mod:`propagon.system.energy`."""
    dl: SimulationResult
    ul: SimulationResult
    kinds: np.ndarray
    ru: dict
    cli: dict
    config: dict = field(default_factory=dict)
    activity: dict | None = None

    @property
    def duration(self) -> float:
        return self.dl.duration

    def upt(self, direction: str = "DL") -> dict:
        r = self.dl if direction.upper() == "DL" else self.ul
        return upt_metrics(r.packets, self.duration)

    def latency(self, direction: str = "DL") -> dict:
        """Packet latency (s) of completed packets and UE-average latency
        (Annex A.4.2)."""
        r = self.dl if direction.upper() == "DL" else self.ul
        p = r.packets
        if p is None or not len(p["t"]):
            return dict(packet=np.zeros(0), ue_average=np.zeros(0))
        ok = np.isfinite(p["done"])
        lat = p["done"][ok] - p["t"][ok]
        ue = p["ue"][ok]
        ua = np.array([lat[ue == u].mean() for u in np.unique(ue)]) if ue.size else np.zeros(0)
        return dict(packet=lat, ue_average=ua)

    def summary(self) -> dict:
        out = dict(frame=self.config.get("frames"), slots=self.dl.n_slots, duration_s=round(self.duration, 4))
        for d in ("DL", "UL"):
            u = self.upt(d)
            lat = self.latency(d)
            r = self.dl if d == "DL" else self.ul
            p = r.packets
            n_pk = 0 if p is None else len(p["t"])
            unfinished = 0 if p is None else int(np.sum(~np.isfinite(p["done"])))
            out[d] = dict(users=int(len(u["ue"])), packets=n_pk,
                          unfinished_rate=round(unfinished / max(n_pk, 1), 4),
                          average_upt_mbps={k: round(v / 1e6, 3) for k, v in _stats(u["average"]).items()},
                          median_upt_mbps={k: round(v / 1e6, 3) for k, v in _stats(u["median"]).items()},
                          tail_upt_mbps={k: round(v / 1e6, 3) for k, v in _stats(u["tail"]).items()},
                          latency_ms={k: round(v * 1e3, 3) for k, v in _stats(lat["packet"]).items()},
                          ru_type1=round(float(np.mean(self.ru[d]["type1"])), 4),
                          ru_type2=round(float(np.mean(self.ru[d]["type2"])), 4),
                          initial_bler=round(r.initial_bler(), 4))
        out["cli_dbm_per_prb"] = {k: (None if v is None else round(float(v), 2)) for k, v in self.cli.items()
                                  if k.endswith("_dbm")}
        return out

    def gains(self, ref: "DuplexResult") -> dict:
        """UPT gains (%) over a reference run (usually legacy TDD with the
        same packets), for the mean / 5 / 50 / 95 % Average-UPT per direction,
        and the latency changes (%), as in the TR 38.858 Annex B workbooks."""
        out = {}
        for d in ("DL", "UL"):
            a, b = _stats(self.upt(d)["average"]), _stats(ref.upt(d)["average"])
            la, lb = _stats(self.latency(d)["packet"]), _stats(ref.latency(d)["packet"])
            out[d] = dict(average_upt={k: round(100 * (a[k] / b[k] - 1), 2) if b[k] > 0 else None for k in a},
                          latency={k: round(100 * (la[k] / lb[k] - 1), 2) if lb[k] > 0 else None for k in la})
        return out


# --------------------------------------------------------------------------- #
# the simulator
# --------------------------------------------------------------------------- #

@dataclass(eq=False)
class _DTB(_TB):
    kind: str = "DL"
    qm: int = 2
    ab: object = None
    rank: int = 1
    pred_db: float = 0.0


@dataclass
class DuplexSimulation:
    """Slot-level simulation of downlink and uplink together with
    cross-link interference (see the module docstring).

    ``lb``: link budget of the network and its users (serving cells by the
    large-scale coupling, i.e. port-0 RSRP attachment); ``frame``: a
    :class:`FrameConfig` for every cell, or a list of one per cell;
    ``traffic``: :class:`Packets` with both directions (for example from
    :func:`ftp3_traffic`) or None (no traffic); ``cli``: :class:`CLIConfig`;
    ``gnb_links`` / ``ue_links``: precomputed :class:`GnbLinks` /
    :class:`UeLinks` (default: drawn here with the TR 38.858 models for the
    network's scenario); ``n_prb`` (default 273 for 100 MHz at 30 kHz,
    otherwise 90 % of the bandwidth); ``k1``, ``k2``, ``k3``: HARQ-ACK,
    grant-to-PUSCH and ACK-to-retransmission delays (slots);
    ``flex_group``: who decides the direction of a flexible (dynamic TDD)
    slot: every ``"cell"`` alone, the cells of a ``"site"`` together (no
    co-site CLI) or the whole ``"network"`` (no gNB-gNB CLI): the simplest
    time-domain coordination between gNBs (TR 38.858 clause 8.3.2);
    ``dl_max_rank`` / ``ul_max_rank``: SU-MIMO layers per user (rank
    adaptation with eigen-beamforming in both directions), ``ue_tx_ports``:
    UE ports that transmit (the first ones of ``ue_antenna``; TR 38.858
    Table C.2-1: 2 Tx, 4 Rx, the default ``ue_antenna`` (1, 2, 2) with 0 / 90
    degree polarization); ``ul_interference_window``: slots of the running
    average of the uplink interference, kept separately for every kind of
    uplink slot (U, X, F); network energy saving (System 2.1,
    :mod:`propagon.system.energy`): ``cell_active``: (C, P) bool, the slots
    of a period of P slots (or (C, n_slots)) in which every cell may schedule
    (cell DTX / DRX: no data in the others; retransmissions wait);
    ``tx_ports``: the BS ports (TxRUs) kept, a sequence of port indices
    (spatial adaptation: the others are switched off in every cell, also for
    reception); ``port_power``: ``"per-txru"`` (default: the power per TxRU
    stays, so the total power falls with the share of ports kept) or
    ``"total"`` (the kept ports share the full power);
    ``dl_power_offset_db``: downlink power change of every cell (power
    adaptation); ``buffers``: an object that fills the transport blocks
    instead of ``traffic`` (the protocol stacks of
    :class:`propagon.stack.StackDriver`; its ``attach(simulation)`` returns
    the two transmit buffers); the other parameters as in
    :class:`SystemSimulation`."""
    lb: LinkBudget
    frame: object = None
    traffic: Packets | None = None
    cli: CLIConfig | None = None
    scheduler: object = "pf"
    abstraction: LinkAbstraction | None = None
    n_slots: int = 2000
    scs: float | None = None
    n_prb: int | None = None
    rbg_config: int = 1
    samples_per_rbg: int = 2
    n_sites: int = 3
    n_links: int = 3
    ue_antenna: object = None
    csi_delay: int = 4
    target_bler: float = 0.1
    olla_step_db: float = 0.5
    harq_max_tx: int = 4
    k1: int = 1
    k2: int = 1
    k3: int = 1
    p0_dbm: float = -80.0
    alpha: float = 0.8
    p_max_dbm: float = 23.0
    ul_interference_window: float = 20.0
    ul_phr: str = "rate"
    dl_max_rank: int = 4
    ul_max_rank: int = 2
    ue_tx_ports: int = 2
    flex_group: str = "cell"
    gnb_links: object = None
    ue_links: object = None
    gnb_scenario: str | None = None
    gnb_h_rx: float | None = None
    ue_scenario: str | None = None
    record_cells: tuple = ()
    seed: int | None = 0
    channel: NetworkChannel | None = None
    cell_active: object = None
    tx_ports: object = None
    port_power: str = "per-txru"
    dl_power_offset_db: float = 0.0
    buffers: object = None

    # ------------------------------------------------------------------ #
    def _frames(self, C):
        f = self.frame if self.frame is not None else FrameConfig.tdd()
        frames = list(f) if isinstance(f, (list, tuple)) else [f] * C
        if len(frames) != C:
            raise ValueError(f"frame list has {len(frames)} entries for {C} cells")
        return frames

    def _setup(self):
        lb, net = self.lb, self.lb.network
        self.rng = np.random.default_rng(self.seed)
        U, C = len(lb.ues), net.n_cells
        self.U, self.C = U, C
        require_one_carrier(net, "DuplexSimulation")
        fc = float(net.cells[0].fc)
        bw = float(net.cells[0].bandwidth)
        self.scs_ = float(self.scs or (30e3 if fc < 10e9 else 120e3))
        self.mu = int(round(math.log2(self.scs_ / 15e3)))
        self.slot_s = 1e-3 / 2 ** self.mu
        if self.n_prb:
            self.nprb = int(self.n_prb)
        elif abs(bw - 100e6) < 1 and abs(self.scs_ - 30e3) < 1:
            self.nprb = 273                                            # TS 38.101-1 Table 5.3.2-1
        else:
            self.nprb = max(1, int(bw * 0.9 // (12 * self.scs_)))
        self.frames = self._frames(C)
        if self.flex_group not in ("cell", "site", "network"):
            raise ValueError("flex_group must be 'cell', 'site' or 'network'")
        self.flex_of = {"cell": np.arange(C), "site": np.asarray(net.site_of_cell, int),
                        "network": np.zeros(C, int)}[self.flex_group]
        sbs = {f.subbands for f in self.frames if f.subbands is not None}
        if len(sbs) > 1:
            raise ValueError("all SBFD cells of a carrier need the same subband configuration")
        self.subbands = next(iter(sbs)) if sbs else None
        P = rbg_size(self.nprb, self.rbg_config)
        self.rbg_prb, self.region = _rbg_layout(self.nprb, P, self.subbands)
        self.K = len(self.rbg_prb)
        start = np.r_[0, np.cumsum(self.rbg_prb)[:-1]]
        self.rbg_start = start
        spr = int(self.samples_per_rbg)
        self.spr = spr
        x = np.concatenate([start[k] + (np.arange(spr) + 0.5) * self.rbg_prb[k] / spr - 0.5 for k in range(self.K)])
        self.x_prb = x                                                 # PRB position of every sample
        self.freqs = (x - (self.nprb - 1) / 2) * 12 * self.scs_
        self.rbg_of = np.repeat(np.arange(self.K), spr)
        self.ab = self.abstraction or MIESMAbstraction()
        d_sym = {f.special[0] for f in self.frames if "S" in f.pattern}
        self.ab_s = {s: replace(self.ab, n_symb=max(1, int(s) - 2)) for s in d_sym}
        self.sched = make_scheduler(self.scheduler)
        self.olla = OuterLoop(self.target_bler, self.olla_step_db)
        # channels (per-user packs built when a user is first needed)
        ue_ant = self.ue_antenna or AntennaArray(1, 2, "VH", "omni", h_spacing=0.5, fc=fc)
        ch = self.channel
        if ch is None:
            ch = NetworkChannel(lb, n_sites=self.n_sites, ue_antenna=ue_ant, scs=self.scs_, n_prb=self.nprb,
                                seed=int(self.rng.integers(1 << 31)))
        self.ch = ch
        L = int(min(self.n_links, min(len(x) for x in ch.links)))
        self.serving = lb.serving.copy()
        links = np.zeros((U, L), int)
        for u in range(U):
            cand = np.array([c for c in ch.links[u] if c != self.serving[u]], int)
            cand = cand[np.argsort(-lb.coupling_db[u, cand], kind="stable")][:L - 1]
            links[u] = np.r_[self.serving[u], cand]
        self.links, self.L = links, L
        self.linkpos = np.full((U, C), -1)
        for l in range(L):
            self.linkpos[np.arange(U), links[:, l]] = l
        self._packs = {}
        self._pack(0)                                                  # sets Nr, Nt
        self.Nt_full = self.Nt
        self.ports_ = None
        if self.tx_ports is not None:
            self.ports_ = np.asarray(self.tx_ports, int)
            if self.ports_.size < 1 or self.ports_.min() < 0 or self.ports_.max() >= self.Nt_full:
                raise ValueError(f"tx_ports must index the {self.Nt_full} BS ports")
            self.Nt = int(self.ports_.size)
        self.Rdl = int(max(1, min(self.dl_max_rank, self.Nr, self.Nt)))
        self.tx = int(max(1, min(self.ue_tx_ports, self.Nr)))
        self.Rul = int(max(1, min(self.ul_max_rank, self.tx, self.Nt)))
        # powers per PRB (mW); downlink PSD equal in every slot type (TR 38.858 power option 1)
        self.p_cell = np.array([10 ** (c.power_dbm / 10) for c in net.cells]) / self.nprb
        self.p_cell = self.p_cell * 10 ** (float(self.dl_power_offset_db) / 10)
        if self.ports_ is not None:
            if self.port_power not in ("per-txru", "total"):
                raise ValueError("port_power must be 'per-txru' or 'total'")
            if self.port_power == "per-txru":
                self.p_cell = self.p_cell * self.Nt / self.Nt_full
        self.n_ue = 10 ** (thermal_noise_dbm(12 * self.scs_, lb.ues.noise_figure_db) / 10) * np.ones(U)
        self.nf_bs = np.array([c.noise_figure_db for c in net.cells], float)
        self.kT_prb = 10 ** (thermal_noise_dbm(12 * self.scs_, 0.0) / 10)
        rx = 10 ** (lb.rx_dbm / 10) / self.nprb
        rx[np.arange(U)[:, None], links] = 0.0
        self.rx_res = rx                                               # (U, C) DL residual per PRB
        self.g_lin = 10 ** (lb.coupling_db / 10)                       # (U, C) UL large-scale gain
        self.pl_db = -lb.coupling_serving_db
        # cross-link interference
        self.cli_ = self.cli or CLIConfig()
        self._setup_cli()
        # link-adaptation lookup for the scheduler's rate estimate (one RBG)
        thr = self.ab.thresholds_db(int(self.rbg_prb.max()), self.target_bler)
        self.lut_thr = np.maximum.accumulate(thr)
        self.lut_se = np.array([m.se for m in self.ab.mcs])
        self.lut_floor = float(self.lut_thr[0] - 10 * math.log10(max(int(self.harq_max_tx), 1)) - 1.0)
        self.re_per_prb = self.ab.n_re(1)

    def _setup_cli(self):
        cfg, lb, net = self.cli_, self.lb, self.lb.network
        C, U = self.C, self.U
        case = net.info.get("case") or {}
        site = net.site_of_cell
        co = (site[:, None] == site[None, :]) & ~np.eye(C, dtype=bool)
        # gNB-gNB coupling (linear, a -> c)
        if cfg.gnb_gnb and self.gnb_links is None and C > 1:
            scen = self.gnb_scenario or case.get("gnb_scenario") or net.cells[0].scenario
            h_rx = self.gnb_h_rx if self.gnb_h_rx is not None else case.get("gnb_h_rx")
            p_los = case.get("gnb_los_isd", 0.75 if str(scen).startswith("UMa") else None)
            self.gnb_links = gnb_gnb_links(net, rng=self.rng, scenario=scen, h_rx=h_rx, p_los_isd=p_los)
        CL = np.zeros((C, C))
        if cfg.gnb_gnb and self.gnb_links is not None:
            g = np.nan_to_num(self.gnb_links.cl_db, nan=-np.inf)
            CL = np.where(np.isfinite(g), 10 ** (g / 10), 0.0)
        np.fill_diagonal(CL, 0.0)
        CL[co] = 0.0
        iso_cc = 10 ** (-(cfg.co_site_spatial_db + cfg.co_site_digital_db) / 10)
        # co-channel (same PRBs) and leakage (other PRBs) factors, a (aggressor) x c (victim):
        # other sites through their coupling (A-5), other sectors of the site through alpha_co-site (A-4)
        on = 1.0 if cfg.co_site else 0.0
        self.cc_is, self.lk_is = CL, CL * cfg.leak_bs
        self.cc_co, self.lk_co = iso_cc * co * on, 10 ** (-cfg.co_site_db() / 10) * co * on
        # raw power at the receiver input (piecewise NF): other sites before ACLR / ACS, co-site
        # after spatial isolation, own downlink after the antenna isolation
        self.raw_bs = CL + 10 ** (-cfg.co_site_spatial_db / 10) * co
        self.raw_self = 10 ** (-cfg.si_lna_isolation_db / 10)
        # self-interference: alpha_SI (dB) from the desense when it is not given
        nf0 = self.nf_bs if cfg.nf_model != "piecewise" else np.full(C, cfg.nf_piecewise[2])
        n_prb_mw = self.kT_prb * 10 ** (nf0 / 10)
        if cfg.si_db is None:
            frac = 10 ** (cfg.si_desense_db / 10) - 1.0
            self.alpha_si = self.p_cell / (frac * n_prb_mw)                 # linear, per cell
        else:
            self.alpha_si = np.full(C, 10 ** (cfg.si_db / 10))
        # UE-UE coupling (linear, U x U)
        self.cl_ue = None
        if cfg.ue_ue and U > 1:
            if self.ue_links is None:
                scen = self.ue_scenario or case.get("ue_scenario") or "UMi"
                h = case.get("ue_h", float(np.median(lb.ues.position[:, 2])))
                self.ue_links = ue_ue_links(net, lb.ues, rng=self.rng, max_d2d=cfg.ue_ue_max_d2d,
                                            scenario=scen, h=h)
            self.cl_ue = 10 ** (self.ue_links.matrix(U, fill=-np.inf) / 10)
            np.fill_diagonal(self.cl_ue, 0.0)

    # -- channels ------------------------------------------------------- #
    def _pack(self, u):
        p = self._packs.get(u)
        if p is None:
            p = _ChannelPack(_OneUser(self.ch, u), self.links[u][None], self.freqs)
            self._packs[u] = p
            if not hasattr(self, "Nt_full"):
                self.Nr, self.Nt = p.Nr, p.Nt
        return p

    def _channels(self, users, t):
        """{user: (L, S, Nr, Nt)} channels at time ``t`` (only the kept
        ``tx_ports``)."""
        if self.ports_ is None:
            return {int(u): self._pack(int(u)).at_fast(t)[0] for u in users}
        return {int(u): self._pack(int(u)).at_fast(t)[0][..., self.ports_] for u in users}

    # -- helpers --------------------------------------------------------- #
    def _se(self, db, strict: bool = False):
        """Spectral efficiency per layer (bit/RE) the link adaptation would
        reach at the SINR ``db`` (any shape), from the one-RBG thresholds;
        below the lowest MCS a reduced value that HARQ makes up for, or 0
        with ``strict`` (rank selection: a layer must carry the lowest MCS)."""
        db = np.asarray(db, float)
        i = np.searchsorted(self.lut_thr, db, side="right") - 1
        low = self.lut_se[0] * 10 ** (np.minimum(db - self.lut_thr[0], 0.0) / 10)
        low = np.where((db < self.lut_floor) | strict, 0.0, low)
        return np.where(i >= 0, self.lut_se[np.maximum(i, 0)], low)

    def _rate_est(self, rb_db):
        """Estimated bits per RBG (K,) from the layer SINRs per RBG (K, r)."""
        return self._se(rb_db).sum(-1) * self.re_per_prb * self.rbg_prb

    def _ul_rate_caps(self, users, rb_list, free, rep):
        """Per uplink user the number of RBGs (with its ``rep`` repeated ones) that maximizes its estimated
        rate when its power per PRB falls with the allocation (maximum power
        spread over more PRBs): ``rb_list`` the (K, r) layer SINR estimates
        of every user at the power of one RBG."""
        P = float(self.rbg_prb.max())
        caps = np.ones(len(users), int)
        for i, u in enumerate(users):
            m = np.arange(1, int(free.sum()) + int(rep[i]) + 1)
            sinr1 = 10 * np.log10(np.mean(10 ** (rb_list[i][free] / 10), axis=0))   # (r,)
            dp = self._p_ue_prb_dbm(m * P, int(u)) - self._p_ue_prb_dbm(P, int(u))
            se = self._se(sinr1[None, :] + dp[:, None]).sum(1)
            caps[i] = int(m[int(np.argmax(m * se))])
        return caps

    def _p_ue_prb_dbm(self, m, users=None):
        pl = self.pl_db if users is None else self.pl_db[users]
        return np.minimum(self.p_max_dbm - 10 * np.log10(m), self.p0_dbm + 10 * math.log10(2 ** self.mu)
                          + self.alpha * pl)

    def _next(self, c, n, kinds, horizon=64):
        """First slot >= n in which cell ``c`` can use one of ``kinds``
        (flexible slots count as both directions)."""
        f = self.frames[c]
        for m in range(n, n + horizon * len(f.pattern)):
            k = f.kind(m)
            if k in kinds or k == "F":
                return m
        raise ValueError(f"cell {c}: frame {f.pattern} has no {kinds} slot")

    def _ul_release(self, pk):
        """Slot (as time) from which the gNB can schedule each uplink packet:
        scheduling request in the first uplink-capable slot after the
        arrival, grant in the next downlink-capable slot, PUSCH ``k2`` slots
        later in an uplink-capable slot."""
        rel = np.empty(len(pk))
        for i, (u, t) in enumerate(zip(pk.ue, pk.t)):
            c = int(self.serving[int(u)])
            n0 = int(math.floor(t / self.slot_s)) + 1
            sr = self._next(c, n0, _UL_KINDS)
            gr = self._next(c, sr + 1, _DL_KINDS)
            pusch = self._next(c, gr + self.k2, _UL_KINDS)
            rel[i] = pusch * self.slot_s
        return rel

    # ------------------------------------------------------------------ #
    def run(self) -> DuplexResult:
        self._setup()
        lb, net = self.lb, self.lb.network
        U, C, K, S = self.U, self.C, self.K, len(self.freqs)
        rng, cfg = self.rng, self.cli_
        serving = self.serving
        users_of = [np.flatnonzero(serving == c) for c in range(C)]
        spr = self.spr
        # traffic
        pk = self.traffic
        if pk is None:
            pk = Packets.empty(["none"], "mixed")
        pk_dl = pk.only("DL").sort() if pk.direction == "mixed" or "DL" in (pk.flow_dir or []) else Packets.empty()
        pk_ul = pk.only("UL").sort() if pk.direction == "mixed" or "UL" in (pk.flow_dir or []) else Packets.empty()
        if self.buffers is not None:
            buf = self.buffers.attach(self)
        else:
            buf = {"DL": _Buffers(pk_dl, U), "UL": _UlBuffers(pk_ul, U, self._ul_release(pk_ul))}
        # uplink allocation size: "headroom" = no more RBGs than the UE can fill at its open-loop power
        # per PRB; "rate" (default) = the number of RBGs that maximizes the estimated rate when the UE
        # spreads its maximum power over them; "none" = no limit
        target = self.p0_dbm + 10 * math.log10(2 ** self.mu) + self.alpha * self.pl_db
        m_max = 10 ** ((self.p_max_dbm - target) / 10)
        if self.ul_phr not in ("rate", "headroom", "none", True, False):
            raise ValueError("ul_phr must be 'rate', 'headroom' or 'none'")
        phr = {True: "headroom", False: "none"}.get(self.ul_phr, self.ul_phr)
        ul_cap = (np.maximum(1, np.floor(m_max / self.rbg_prb.max())).astype(int) if phr == "headroom"
                  else np.full(U, K))
        st = {d: dict(avg=np.full(U, 1.0), last=np.full(U, -1), olla=np.zeros(U), delivered=np.zeros(U),
                      served=np.zeros(U, int), first_tx=np.zeros(U, int), first_nack=np.zeros(U, int),
                      used=np.zeros(C), avail=np.zeros(C), slot_bits=np.zeros(self.n_slots),
                      tb_log={k: [] for k in ("ue", "cell", "slot", "mcs", "tbs", "n_prb", "sinr_db", "n_tx",
                                              "ok", "rank", "pred_db")},
                      pending=[], grid={int(c): np.full((self.n_slots, K), -1, np.int32)
                                        for c in self.record_cells})
              for d in ("DL", "UL")}
        beta = 1.0 / getattr(self.sched, "window", 100.0)
        # downlink reports (slot, layer SINR dB (S, r), precoders (S, Nt, Rdl), rank r); uplink: eigenvalues
        # (S, tx) and eigenvectors (S, tx, tx) of the channel at the last SRS
        csi_dl = [deque(maxlen=max(self.csi_delay, 1) + 1) for _ in range(U)]
        csi_ul = [None] * U
        I_est = np.zeros((3, C, S))                 # interference estimate per uplink slot kind (_UL_CLASS)
        I_seen = np.zeros((3, C, S), bool)
        kinds_log = np.empty((self.n_slots, C), dtype="<U1")
        rate_hist = {"DL": np.full(C, 1.0), "UL": np.full(C, 1.0)}
        cli_acc = {k: [0.0, 0] for k in ("si", "co_site", "inter_site", "ue_ue", "ul_interference")}
        nf_acc, blocked_slots, nf_n = 0.0, 0, 0
        dl_total = self.rbg_prb.sum()
        prb_log = {d: np.zeros((self.n_slots, C), np.int16) for d in ("DL", "UL")}
        on_log = np.ones((self.n_slots, C), bool)
        cell_on = None
        if self.cell_active is not None:
            cell_on = np.asarray(self.cell_active, bool)
            if cell_on.ndim != 2 or cell_on.shape[0] != C:
                raise ValueError("cell_active must be (C, P) booleans")
        for n in range(self.n_slots):
            t = n * self.slot_s
            buf["DL"].arrive(t, False)
            buf["UL"].arrive(t, False)
            # ---- slot kinds (flexible slots by queue drain time) ----
            kinds = np.array([f.kind(n) for f in self.frames])
            ul_cls = np.array([_UL_CLASS.get(k, 0) for k in kinds])
            I_avg = self._interference_now(I_est, I_seen, ul_cls)
            flex = np.flatnonzero(kinds == "F")
            if flex.size:
                # queue drain time per direction (waiting bits over the recent rate), summed over the
                # cells that decide together (flex_group); the group takes the direction with more
                drain = {}
                for d in ("DL", "UL"):
                    q = np.bincount(serving, weights=buf[d].unsent, minlength=C).astype(float)
                    for tb in st[d]["pending"]:
                        q[tb.c] += tb.bits
                    drain[d] = q / rate_hist[d]
                for g in np.unique(self.flex_of[flex]):
                    cells = flex[self.flex_of[flex] == g]
                    kinds[cells] = "U" if drain["UL"][cells].sum() > drain["DL"][cells].sum() else "D"
            kinds_log[n] = kinds
            dl_ok = np.zeros((C, K), bool)
            ul_ok = np.zeros((C, K), bool)
            for c in range(C):
                k = kinds[c]
                if k in "DS":
                    dl_ok[c] = True
                elif k == "U":
                    ul_ok[c] = True
                elif k == "X":
                    dl_ok[c] = self.region == "D"
                    ul_ok[c] = self.region == "U"
            if cell_on is not None:
                on = cell_on[:, n % cell_on.shape[1]]
                on_log[n] = on
                dl_ok &= on[:, None]
                ul_ok &= on[:, None]
            for d, ok in (("DL", dl_ok), ("UL", ul_ok)):
                st[d]["avail"] += (ok * self.rbg_prb[None, :]).sum(1)
            # ---- scheduling, both directions ----
            new = {"DL": [], "UL": []}
            owner = {"DL": np.full((C, K), -1), "UL": np.full((C, K), -1)}
            for d, ok in (("DL", dl_ok), ("UL", ul_ok)):
                s = st[d]
                need = buf[d].unsent.copy()
                due = sorted((tb for tb in s["pending"] if tb.due <= n), key=lambda tb: tb.first)
                for tb in due:
                    free = ok[tb.c] & (owner[d][tb.c] < 0)
                    if free.sum() < len(tb.rbgs):
                        tb.due = n + 1
                        continue
                    ks = np.flatnonzero(free)
                    db_u, _ = self._csi_db(d, tb.u, csi_dl, csi_ul, I_avg, n)
                    rb_db = db_u.reshape(K, spr, -1).mean((1, 2))
                    tb.rbgs = np.sort(ks[np.argsort(-rb_db[ks], kind="stable")][:len(tb.rbgs)])
                    owner[d][tb.c, tb.rbgs] = tb.u
                    new[d].append(tb)
                rep = np.zeros(U, int)                      # RBGs of the repeated blocks per user
                for tb in new[d]:
                    rep[tb.u] += len(tb.rbgs)
                self.sched.begin(d)
                for c in range(C):
                    free = ok[c] & (owner[d][c] < 0)
                    if not free.any():
                        continue
                    cand = users_of[c]
                    cand = cand[need[cand] > 0]
                    if not cand.size:
                        continue
                    reps = [self._csi_db(d, int(u), csi_dl, csi_ul, I_avg, n) for u in cand]
                    rb_list = [db_u.reshape(K, spr, -1).mean(1) + s["olla"][int(u)]
                               for (db_u, _), u in zip(reps, cand)]                  # (K, r) each
                    rate = np.array([self._rate_est(rb) for rb in rb_list])
                    cap = None
                    if d == "UL":           # no new block without power left next to the user's repeated blocks
                        cap = (self._ul_rate_caps(cand, rb_list, free, rep[cand]) if phr == "rate" else ul_cap[cand])
                        cap = cap - rep[cand]
                        if not (cap > 0).any():
                            continue
                        keep = np.flatnonzero(cap > 0)
                        cand, cap, rate = cand[keep], cap[keep], rate[keep]
                        reps = [reps[i] for i in keep]
                    alloc = self.sched.allocate(cand, rate, s["avg"][cand], s["last"][cand], need[cand], free, cap)
                    for i in np.unique(alloc[alloc >= 0]):
                        u = int(cand[i])
                        ks = np.flatnonzero(alloc == i)
                        n_prb = int(self.rbg_prb[ks].sum())
                        samples = (ks[:, None] * spr + np.arange(spr)).ravel()
                        ab = self.ab if (d == "UL" or kinds[c] != "S") else self.ab_s[self.frames[c].special[0]]
                        if d == "UL":
                            # rank for this allocation: the maximum power spreads over its PRBs and layers
                            # next to its repeated blocks
                            m_rep = sum(self.rbg_prb[tb.rbgs].sum() for tb in new["UL"] if tb.u == u)
                            ratio = 10 ** ((self._p_ue_prb_dbm(float(n_prb + m_rep), u)
                                            - self._p_ue_prb_dbm(float(self.rbg_prb.max()), u)) / 10)
                            best = None
                            for r in range(1, self.Rul + 1):
                                db_r, _ = self._ul_csi(u, csi_ul, I_avg, n, ratio=ratio, rank=r)
                                m_r, t_r, e_r = ab.select_mcs(10 ** (db_r[samples] / 10), n_prb, self.target_bler,
                                                              s["olla"][u], layers=r, max_bits=need[u])
                                meets = e_r >= ab.thresholds_db(n_prb, self.target_bler, r)[m_r]
                                val = min(t_r, need[u]) * (1.0 if meets else (1e-3 if r == 1 else 0.0))
                                if best is None or val > best[0] * (1 + 1e-9):
                                    best = (val, m_r, t_r, r, e_r)
                            _, mcs, tbs, r, e_db = best
                        else:
                            db_u, r = reps[i]
                            mcs, tbs, e_db = ab.select_mcs(10 ** (db_u[samples] / 10), n_prb, self.target_bler,
                                                           s["olla"][u], layers=r, max_bits=need[u])
                        if tbs <= 0:
                            continue
                        segs, bits = buf[d].fill(u, tbs, need)
                        tb = _DTB(u, c, mcs, tbs, n_prb, ks, segs, bits, n, kind=d, qm=ab.mcs[mcs].qm, ab=ab,
                                  rank=r, pred_db=e_db - s["olla"][u])
                        owner[d][c, ks] = u
                        new[d].append(tb)
            # ---- channels of every user involved in this slot ----
            dl_csi_users = [u for u in np.flatnonzero(buf["DL"].unsent > 0) if dl_ok[serving[u]].any()]
            ul_csi_users = [u for u in np.flatnonzero(buf["UL"].unsent > 0) if ul_ok[serving[u]].any()]
            involved = {tb.u for d in new for tb in new[d]} | set(map(int, dl_csi_users)) | set(map(int, ul_csi_users))
            H = self._channels(sorted(involved), t)
            act_dl = owner["DL"] >= 0                                                 # (C, K)
            act_ul = owner["UL"] >= 0
            for d, act in (("DL", act_dl), ("UL", act_ul)):
                used_now = (act * self.rbg_prb[None, :]).sum(1)
                st[d]["used"] += used_now
                prb_log[d][n] = used_now
                for c, g in st[d]["grid"].items():
                    g[n] = owner[d][c]
            # uplink transmit powers of the scheduled users (per PRB, mW) and their qm
            p_ul = {}
            m_ul = np.zeros(U)                # all blocks of a user (new and repeated) share its maximum power
            for tb in new["UL"]:
                m_ul[tb.u] += self.rbg_prb[tb.rbgs].sum()
            for tb in new["UL"]:
                p_ul[tb.u] = 10 ** (self._p_ue_prb_dbm(m_ul[tb.u], tb.u) / 10)
                if csi_ul[tb.u] is None:
                    csi_ul[tb.u] = self._srs(H[tb.u][0])
                samples = (tb.rbgs[:, None] * spr + np.arange(spr)).ravel()
                tb._V = csi_ul[tb.u][1][samples, :, :tb.rank]                          # (n_s, tx, r)
            # ---- gNB-side CLI per cell and RBG ----
            p_dl = self.p_cell[:, None] * act_dl                                       # (C, K) per PRB
            n_used = (act_dl * self.rbg_prb[None, :]).sum(1).astype(float)           # PRBs in DL per cell
            n_dlrb = np.maximum((dl_ok * self.rbg_prb[None, :]).sum(1).astype(float), 1.0)
            I_bs = np.zeros((C, K))
            if act_dl.any() and ul_ok.any():
                # the aggressor's other used PRBs, as a share of its DL PRBs, per victim RBG
                other = self.p_cell[:, None] * (n_used[:, None] - act_dl * self.rbg_prb[None, :]) / n_dlrb[:, None]
                for name, cc, lk in (("co_site", self.cc_co, self.lk_co), ("inter_site", self.cc_is, self.lk_is)):
                    part = cc.T @ p_dl + lk.T @ other                                  # co-channel + leakage
                    I_bs += part
                    self._acc(cli_acc[name], part[ul_ok])
                if cfg.self_interference:
                    si = self.p_cell * n_used / n_dlrb / self.alpha_si * (kinds == "X")  # per UL PRB (A-2)
                    I_bs += si[:, None]
                    self._acc(cli_acc["si"], si[(kinds == "X") & (n_used > 0)])
            I_bs_s = I_bs[:, self.rbg_of]                                              # (C, S)
            # noise figure per cell (piecewise model on the total input power)
            nf = self.nf_bs.copy()
            blocked = np.zeros(C, bool)
            if cfg.nf_model == "piecewise":
                p_in = (self.raw_bs.T @ (self.p_cell * n_used)) + self.raw_self * self.p_cell * n_used * (kinds == "X")
                for tb in new["UL"]:
                    p_in += p_ul[tb.u] * tb.n_prb * self.g_lin[tb.u]
                nf, blocked = _nf_piecewise(10 * np.log10(np.maximum(p_in, 1e-30)), cfg.nf_piecewise)
                rx_cells = ul_ok.any(1)
                nf_acc += float(nf[rx_cells].sum())
                nf_n += int(rx_cells.sum())
                blocked_slots += int((blocked & rx_cells).sum())
            n_bs = self.kT_prb * 10 ** (nf / 10)                                       # (C,) per PRB
            # ---- UE-side CLI per user and sample ----
            I_ue = None
            if self.cl_ue is not None and new["UL"]:
                agg = new["UL"]
                G = np.zeros((len(agg), S))
                for j, tb in enumerate(agg):
                    G[j] = self._ue_emission(tb, p_ul[tb.u], kinds[tb.c])
                bidx = np.array([tb.u for tb in agg])
                I_ue = (bidx, G)
            # ---- downlink physical layer ----
            dl_users = sorted({tb.u for tb in new["DL"]} | set(map(int, dl_csi_users)))
            Wc = np.zeros((C, S, self.Nt, self.Rdl), np.complex64)                   # per layer, power 1/r
            for tb in new["DL"]:
                samples = (tb.rbgs[:, None] * spr + np.arange(spr)).ravel()
                V = self._csi_precoder(tb.u, csi_dl, n, H)[samples, :, :tb.rank]
                tb._V = V
                Wc[tb.c, samples, :, :tb.rank] = V / np.float32(math.sqrt(tb.rank))
            a_s = act_dl[:, self.rbg_of]                                               # (C, S)
            for u in dl_users:
                Hu = H[u]                                                              # (L, S, Nr, Nt)
                R = self._dl_cov(u, Hu, Wc, a_s, I_ue)
                H0 = Hu[0]
                if dl_ok[serving[u]].any():
                    db, V, r = self._dl_report(H0, R, self.p_cell[serving[u]], st["DL"]["olla"][u])
                    csi_dl[u].append((n, db, V, r))
                for tb in new["DL"]:
                    if tb.u != u:
                        continue
                    samples = (tb.rbgs[:, None] * spr + np.arange(spr)).ravel()
                    A = _gram_inv(H0[samples] @ tb._V, R[samples])
                    tb._sinr = _mmse_sinr(A, self.p_cell[tb.c] / tb.rank)                # (n_s, r)
                    if I_ue is not None:
                        bidx, G = I_ue
                        self._acc(cli_acc["ue_ue"], (self.cl_ue[u, bidx] @ G[:, samples]).mean())
            # ---- uplink physical layer ----
            if new["UL"] or ul_csi_users:
                R_ul, I_ul = self._ul_cov(H, new["UL"], p_ul, ul_ok)
                idx = np.arange(self.Nt)
                tot = R_ul.copy()
                tot[:, :, idx, idx] += (I_bs_s + n_bs[:, None])[:, :, None]
                for tb in new["UL"]:
                    samples = (tb.rbgs[:, None] * spr + np.arange(spr)).ravel()
                    B = H[tb.u][0, samples, :self.tx, :]                                # (n_s, tx, Nt)
                    G = np.swapaxes(B, -1, -2) @ tb._V                                  # (n_s, Nt, r)
                    tb._sinr = (np.zeros((len(samples), tb.rank)) if blocked[tb.c]
                                else _mmse_sinr(_gram_inv(G, tot[tb.c, samples]), p_ul[tb.u] / tb.rank))
                self._acc(cli_acc["ul_interference"], I_ul[ul_ok[:, self.rbg_of]])
                # SRS / interference measurement for the next slots
                a = 1.0 / max(self.ul_interference_window, 1.0)
                meas = I_ul + I_bs_s
                rx = ul_ok[:, self.rbg_of]
                c_all = np.arange(C)
                prev, seen = I_est[ul_cls, c_all], I_seen[ul_cls, c_all]
                I_est[ul_cls, c_all] = np.where(rx, np.where(seen, (1 - a) * prev + a * meas, meas), prev)
                I_seen[ul_cls, c_all] = seen | rx
                self.n_bs_now = n_bs
                for u in ul_csi_users:
                    csi_ul[u] = self._srs(H[u][0])
            self.n_bs_now = n_bs
            # ---- decoding, HARQ, outer loop ----
            for d in ("DL", "UL"):
                s = st[d]
                got = np.zeros(U)
                for tb in new[d]:
                    s_new = np.asarray(tb._sinr, float)
                    tb.acc = s_new if tb.acc is None else tb.acc + s_new
                    tb.tx += 1
                    ab = tb.ab
                    m = ab.mcs[tb.mcs]
                    eff = ab.effective_sinr(tb.acc, m.qm)
                    p_err = float(ab.bler(eff, tb.mcs, tb.tbs, ab.n_re(tb.n_prb) * tb.rank))
                    ack = rng.random() >= p_err
                    u = tb.u
                    if tb.tx == 1:
                        s["first_tx"][u] += 1
                        s["first_nack"][u] += not ack
                        if ack or tb.mcs > ab.mcs[0].index:
                            s["olla"][u] = self.olla.update(s["olla"][u], ack)
                        s["served"][u] += 1
                        s["last"][u] = n
                        tb._eff1 = eff
                    if ack:
                        got[u] += tb.bits
                        buf[d].acked(u, tb.segs, t + self.slot_s)
                        if tb in s["pending"]:
                            s["pending"].remove(tb)
                        self._log(s["tb_log"], tb, eff, True)
                    elif tb.tx >= self.harq_max_tx:
                        buf[d].failed(u, tb.segs)
                        if tb in s["pending"]:
                            s["pending"].remove(tb)
                        self._log(s["tb_log"], tb, eff, False)
                    else:
                        tb.due = self._retx_slot(d, tb.c, n)
                        if tb not in s["pending"]:
                            s["pending"].append(tb)
                s["delivered"] += got
                s["slot_bits"][n] = got.sum()
                s["avg"] = (1 - beta) * s["avg"] + beta * got
                for c in range(C):
                    b = got[users_of[c]].sum()
                    if b > 0:
                        rate_hist[d][c] = 0.9 * rate_hist[d][c] + 0.1 * b
        # ---- results ----
        res = {}
        for d in ("DL", "UL"):
            s = st[d]
            tb = {k: np.array(v) for k, v in s["tb_log"].items()}
            cfgd = dict(direction=d, scheduler=self.sched.name, scs=self.scs_, n_prb=self.nprb, n_rbg=K,
                        n_links=self.L, harq_max_tx=self.harq_max_tx, tb_in_flight=len(s["pending"]))
            rbg_use = s["used"] / np.maximum(s["avail"], 1.0)
            res[d] = SimulationResult(d, self.n_slots, self.slot_s, serving.copy(), s["delivered"], s["served"],
                                      s["first_tx"], s["first_nack"], s["olla"], tb, buf[d].result(), rbg_use,
                                      s["slot_bits"], cfgd, s["grid"], s["used"] / (self.nprb * self.n_slots))
        ru = {d: dict(type1=st[d]["used"] / (self.nprb * self.n_slots),
                      type2=st[d]["used"] / np.maximum(st[d]["avail"], 1.0)) for d in ("DL", "UL")}
        cli = {f"{k}_dbm": (10 * math.log10(v[0] / v[1]) if v[1] and v[0] > 0 else None) for k, v in cli_acc.items()}
        cli["mean_nf_db"] = nf_acc / nf_n if nf_n else float(np.mean(self.nf_bs))
        cli["blocked_cell_slots"] = blocked_slots
        cli["alpha_si_db"] = float(10 * np.log10(np.mean(self.alpha_si)))
        cli["alpha_co_site_db"] = round(cfg.co_site_db(), 2)
        config = dict(frames=sorted({f.name for f in self.frames}), n_prb=self.nprb, rbg_prb=self.rbg_prb.tolist(),
                      region="".join(self.region), slot_s=self.slot_s, k1=self.k1, k2=self.k2, k3=self.k3,
                      csi_delay=self.csi_delay, n_links=self.L, cli=dict(cfg.__dict__))
        activity = dict(dl_prb=prb_log["DL"], ul_prb=prb_log["UL"], active=on_log, n_prb=self.nprb,
                        slot_s=self.slot_s, special=[list(f.special) for f in self.frames],
                        n_ports=int(self.Nt), n_ports_full=int(self.Nt_full),
                        dl_power_offset_db=float(self.dl_power_offset_db))
        return DuplexResult(res["DL"], res["UL"], kinds_log, ru, cli, config, activity)

    # -- pieces of the slot ------------------------------------------- #
    @staticmethod
    def _acc(acc, x):
        x = np.atleast_1d(np.asarray(x, float))
        if x.size:
            acc[0] += float(x.sum())
            acc[1] += int(x.size)

    def _retx_slot(self, d, c, n):
        if d == "DL":
            ack = self._next(c, n + self.k1, _UL_KINDS)
            return self._next(c, ack + self.k3, _DL_KINDS)
        grant = self._next(c, n + 1, _DL_KINDS)
        return self._next(c, grant + self.k2, _UL_KINDS)

    @staticmethod
    def _interference_now(I_est, I_seen, ul_cls):
        """Uplink interference estimate (C, S) for the current slot of every
        cell: the running average over the past uplink slots of the same kind
        (legacy U, SBFD X or flexible F); where that kind has not been
        measured yet, the estimate of another kind (U first)."""
        cc = np.arange(I_est.shape[1])
        v, seen = I_est[ul_cls, cc].copy(), I_seen[ul_cls, cc].copy()
        for q in range(I_est.shape[0]):
            if seen.all():
                break
            fill = ~seen & I_seen[q]
            v[fill] = I_est[q][fill]
            seen |= fill
        return v

    def _csi_db(self, d, u, csi_dl, csi_ul, I_avg, n):
        """CSI the scheduler uses for user ``u``: layer SINRs (dB, (S, r))
        and rank r. Downlink: the report of ``csi_delay`` slots ago (the
        oldest kept when none is that old); uplink: the last SRS over the
        measured interference at the serving cell, at the nominal power of
        one RBG."""
        if d == "DL":
            h = csi_dl[u]
            if not h:
                self._initial_dl_csi(u, csi_dl, n)
            rep = h[0]
            for item in h:
                if item[0] <= n - self.csi_delay:
                    rep = item
            return rep[1], rep[3]
        return self._ul_csi(u, csi_ul, I_avg, n)

    def _srs(self, H0):
        """Uplink CSI from a sounding of the serving link H0 (S, Nr, Nt):
        eigenvalues (S, tx) and eigenvectors (S, tx, tx) of H_ul^H H_ul for
        the uplink channel H_ul = B^T of the ``tx`` transmitting UE ports B."""
        B = H0[:, :self.tx, :].astype(np.complex128)                                  # (S, tx, Nt)
        lam, V = _eig_desc(np.conj(B) @ np.swapaxes(B, -1, -2))
        return lam, V.astype(np.complex64)

    def _ul_csi(self, u, csi_ul, I_avg, n, ratio=1.0, rank=None):
        """Uplink layer SINRs (dB, (S, r)) of user ``u`` from its last SRS:
        the nominal power of one RBG times ``ratio`` split over r layers of
        eigen-precoding, over the measured interference plus noise; the rank
        is ``rank`` or the one with the highest estimated rate."""
        if csi_ul[u] is None:
            csi_ul[u] = self._srs(self._channels([u], n * self.slot_s)[u][0])
        lam = csi_ul[u][0]
        c = self.serving[u]
        p = 10 ** (self._p_ue_prb_dbm(float(self.rbg_prb.max()), u) / 10) * ratio
        n_bs = getattr(self, "n_bs_now", self.kT_prb * 10 ** (self.nf_bs / 10))[c]
        x = lam / (I_avg[c] + n_bs)[:, None]                                          # (S, tx)
        best = None
        for r in ([int(rank)] if rank else range(1, self.Rul + 1)):
            db = 10 * np.log10(np.maximum(p / r * x[:, :r], 1e-30))
            val = float(self._se(db, strict=True).sum())
            if best is None or val > best[0] * (1 + 1e-9):
                best = (val, db, r)
        return best[1], best[2]

    def _dl_report(self, H0, R, p, olla=0.0):
        """Downlink CSI report from the channel H0 (S, Nr, Nt) and the
        interference-plus-noise covariance R (S, Nr, Nr): the rank (1 to
        ``Rdl``) with the highest estimated rate for eigen-beamforming with
        power ``p / r`` per layer and an MMSE receiver, its layer SINRs (dB,
        (S, r)) and the precoders of all ranks (S, Nt, Rdl)."""
        V, _ = _dl_eigen(H0, self.Rdl)
        A = _gram_inv(H0 @ V, R)
        m = V.shape[-1]
        dbs = [10 * np.log10(np.maximum(p * np.real(A[:, :1, 0]), 1e-30))]         # rank 1: p a_11
        for r in range(2, m + 1):
            dbs.append(10 * np.log10(np.maximum(_mmse_sinr(A[..., :r, :r], p / r), 1e-30)))
        se = self._se(np.concatenate(dbs, axis=-1) + olla, strict=True).sum(0)
        ends = np.cumsum(np.arange(1, m + 1))
        vals = np.diff(np.r_[0.0, np.cumsum(se)[ends - 1]])
        r = int(np.flatnonzero(vals > vals.max() * (1 - 1e-9))[0]) + 1 if vals.max() > 0 else 1
        return dbs[r - 1], V, r

    def _initial_dl_csi(self, u, csi_dl, n):
        """First downlink CSI of a user: its channel now, every cell
        transmitting with equal power over its ports (the reports of the next
        slots replace it)."""
        Hu = self._channels([u], n * self.slot_s)[u]
        S = Hu.shape[1]
        R = np.zeros((S, self.Nr, self.Nr), np.complex64)
        if self.L > 1:
            ci = self.links[u, 1:]
            pw = (self.p_cell[ci] / self.Nt).astype(np.float32)
            R += np.einsum("l,lsrt,lsqt->srq", pw, Hu[1:], np.conj(Hu[1:]))
        idx = np.arange(self.Nr)
        R[:, idx, idx] += (self.rx_res[u].sum() + self.n_ue[u])
        db, V, r = self._dl_report(Hu[0], R, self.p_cell[self.serving[u]])
        csi_dl[u].append((n - self.csi_delay, db, V, r))

    def _csi_precoder(self, u, csi_dl, n, H):
        """Precoders of every rank (S, Nt, Rdl) from the report the scheduler used."""
        h = csi_dl[u]
        best = None
        for item in h:
            if item[0] <= n - self.csi_delay:
                best = item[2]
        if best is None:
            best = h[0][2] if h else _dl_eigen(H[u][0], self.Rdl)[0]
        return best

    def _dl_cov(self, u, Hu, Wc, a_s, I_ue):
        """(S, Nr, Nr) interference-plus-noise covariance of downlink user
        ``u``: precoded explicit cells that transmit (all their layers), the
        large-scale power of the other transmitting cells, UE-UE CLI and
        noise (all white but the explicit cells)."""
        S = Hu.shape[1]
        R = np.zeros((S, self.Nr, self.Nr), np.complex64)
        if self.L > 1:
            ci = self.links[u, 1:]
            z = Hu[1:] @ Wc[ci]                                                        # (L-1, S, Nr, Rdl)
            amp = (self.p_cell[ci][:, None] * a_s[ci]).astype(np.float32)              # (L-1, S)
            zz = z @ np.conj(np.swapaxes(z, -1, -2))                                   # (L-1, S, Nr, Nr)
            R += (amp[..., None, None] * zz).sum(0)
        white = self.rx_res[u] @ a_s + self.n_ue[u]
        if I_ue is not None:
            bidx, G = I_ue
            if bidx.size:
                white = white + self.cl_ue[u, bidx] @ G
        idx = np.arange(self.Nr)
        R[:, idx, idx] += white[:, None]
        return R

    def _ul_cov(self, H, tbs, p_ul, ul_ok):
        """(C, S, Nt, Nt) uplink interference covariance at every cell from
        the scheduled users of the other cells (explicit links with their
        precoded channels, other cells their large-scale power, white), and
        the mean interference per port (C, S)."""
        C, S, spr = self.C, len(self.freqs), self.spr
        Nt = self.Nt
        R = np.zeros((C, S, Nt, Nt), np.complex64)
        Ires = np.zeros((C, S))
        for tb in tbs:
            samples = (tb.rbgs[:, None] * spr + np.arange(spr)).ravel()
            B = H[tb.u][:, samples, :self.tx, :]                                      # (L, n_s, tx, Nt)
            Z = np.swapaxes(B, -1, -2) @ tb._V[None]                                  # (L, n_s, Nt, r)
            cells = self.links[tb.u]
            p = p_ul[tb.u]
            pl = np.float32(p / tb.rank)
            for l, c in enumerate(cells):
                if c == tb.c:
                    continue
                R[c, samples] += pl * (Z[l] @ np.conj(np.swapaxes(Z[l], -1, -2)))
            res = p * self.g_lin[tb.u].copy()
            res[cells] = 0.0
            Ires[:, samples] += res[:, None]
        idx = np.arange(Nt)
        R[:, :, idx, idx] += Ires[:, :, None]
        I = np.real(np.trace(R, axis1=2, axis2=3)) / Nt
        return R, I

    def _ue_emission(self, tb, p_rb, kind):
        """(S,) power per PRB an uplink transmission puts into every sample:
        its power on the allocated RBGs, elsewhere the in-band emission plus
        the victim's in-channel selectivity (formula (A-8)), linear mW."""
        cfg = self.cli_
        alloc = np.zeros(self.K, bool)
        alloc[tb.rbgs] = True
        in_alloc = alloc[self.rbg_of]
        prb = np.concatenate([np.arange(self.rbg_start[k], self.rbg_start[k] + self.rbg_prb[k]) for k in tb.rbgs])
        lo, hi = prb.min(), prb.max()
        x = self.x_prb
        delta = np.where(x < lo, lo - x, np.where(x > hi, x - hi, 1.0))
        delta = np.maximum(np.round(delta), 1.0)
        p_dbm = 10 * math.log10(max(p_rb, 1e-30))
        ibe = 10 ** (ibe_db(p_dbm, delta, tb.n_prb, self.nprb, tb.qm, self.scs_) / 10)
        n_ulrb = float(self.rbg_prb[self.region == "U"].sum()) if kind == "X" else float(self.nprb)
        sel = p_rb * tb.n_prb / (10 ** (cfg.ics_ue_db / 10) * n_ulrb)
        return np.where(in_alloc, p_rb, ibe + sel)

    @staticmethod
    def _log(log, tb, eff, ok):
        log["ue"].append(tb.u)
        log["cell"].append(tb.c)
        log["slot"].append(tb.first)
        log["mcs"].append(tb.mcs)
        log["tbs"].append(tb.tbs)
        log["n_prb"].append(tb.n_prb)
        log["sinr_db"].append(10 * math.log10(max(getattr(tb, "_eff1", eff), 1e-30)))
        log["n_tx"].append(tb.tx)
        log["ok"].append(ok)
        log["rank"].append(tb.rank)
        log["pred_db"].append(tb.pred_db)


# --------------------------------------------------------------------------- #
# the TR 38.858 SBFD evaluation
# --------------------------------------------------------------------------- #

#: FTP model 3 arrival rates (packets per UE and second: DL, UL; traffic option 2, packet option 2)
#: that put legacy TDD {DDDSU} at the loads of TR 38.858 Table A.6-1 (Type-2 RU below 10 %, 20-40 %,
#: at least 50 %) in :func:`sbfd_scenario`'s urban macro deployment with 20 UEs per cell, found
#: with trial runs (the companies' medians: 8 / 9 %, 27 / 29 %, 55 / 57 % DL / UL)
SBFD_LOADS = {"UMa-FR1": {"low": (0.5, 0.07), "medium": (1.6, 0.2), "high": (3.4, 0.55)}}


def sbfd_scenario(case: str = "UMa-FR1", per_cell: int | None = None, seed: int | None = 1,
                  n_sites: int = 3) -> dict:
    """Users, link budget and fast-fading channels of the TR 38.858
    deployment ``case`` (``"UMa-FR1"`` or ``"InH-FR1"``: Annex A.1 layout
    and UE distribution, Table C.2-1 antennas, UEs with 4 receive and 2
    transmit ports at 0 / 90 degree polarization): a dict with ``lb``,
    ``channel``, ``ue_antenna`` and the case's uplink power control ``p0_dbm``
    and ``alpha``, the keyword arguments of :class:`DuplexSimulation` (pass
    them with ``**``) apart from ``case``."""
    from .imt2020 import bs_array_imt2020
    if case not in CAL_CASES:
        raise ValueError(f"unknown case {case!r}; choose from {sorted(CAL_CASES)}")
    c = CAL_CASES[case]
    net = network_38858(case)
    ues = drop_38858(net, case, seed=seed, per_cell=per_cell)
    lb = link_budget(net, ues, association="coupling", seed=seed)
    arr = bs_array_imt2020(dict(c, name=case))[0]
    ue = AntennaArray(1, 2, "VH", "omni", h_spacing=0.5, fc=c["fc"])
    ch = NetworkChannel(lb, n_sites=n_sites, ue_antenna=ue, bs_antenna=arr, n_prb=273, seed=seed)
    return dict(lb=lb, channel=ch, ue_antenna=ue, p0_dbm=float(c["p0_dbm"]), alpha=float(c["alpha"]))


def compare_sbfd(tdd: DuplexResult, sbfd: DuplexResult, case: str = "UMa-FR1", alt: int = 2,
                 load: str = "low", packet: int = 2) -> list:
    """Propagon's SBFD-over-legacy-TDD gains next to the spread of the
    companies' results of TR 38.858 Annex B.2 for the same ``case``,
    alternative, load and packet option: one row per metric (Average-UPT
    gain of each direction at the mean, 5 %, 50 % and 95 % point, mean
    packet latency change, mean legacy-TDD UPT) with ``value`` (fractions for
    gains, Mbit/s for UPT), the companies' ``min``, ``median``, ``max``,
    ``n`` and ``within`` (min <= value <= max)."""
    g = sbfd.gains(tdd)
    s = tdd.summary()
    rows = []

    def add(name, value, metric, stat, kind):
        rg = sbfd_range(case, metric, stat, kind, alt=alt, load=load, packet=packet)
        ok = rg["n"] > 0 and value is not None and rg["min"] <= value <= rg["max"]
        rows.append(dict(metric=name, stat=stat, value=value, min=rg["min"], median=rg["median"],
                         max=rg["max"], n=rg["n"], within=bool(ok)))

    for d in ("DL", "UL"):
        for st in ("mean", "p5", "p50", "p95"):
            v = g[d]["average_upt"][st]
            add(f"{d} UPT gain", None if v is None else v / 100, f"{d.lower()}_upt", st, "gain")
    for d in ("DL", "UL"):
        v = g[d]["latency"]["mean"]
        add(f"{d} latency change", None if v is None else v / 100, f"{d.lower()}_latency", "mean", "gain")
    for d in ("DL", "UL"):
        add(f"{d} legacy TDD UPT", s[d]["average_upt_mbps"]["mean"], f"{d.lower()}_upt", "mean", "tdd")
    return rows
