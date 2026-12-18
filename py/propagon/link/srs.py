"""Sounding reference signals (TS 38.211 V19.5.0 6.4.1.4) for 1, 2, 4 or 8 ports.

The SRS-Resource fields modelled: nrofSRS-Ports, transmissionComb (K_TC, comb offset, cyclic
shift), resourceMapping (start position, symbols, repetition factor), freqDomainPosition,
freqDomainShift, freqHopping (c-SRS, b-SRS, b-hop), groupOrSequenceHopping, sequenceId and a
periodic / aperiodic resource type.  Not modelled: the positioning SRS (SRS-PosResource, Tx
hopping, k_offset), partial frequency sounding (P_F > 1), cyclic-shift and comb-offset
hopping, and the 8-port TDM option.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .numerology import Carrier
from .sequences import gold_sequence, low_papr_sequence
from .tables import rs_tables


@dataclass(frozen=True)
class SRSConfig:
    """One SRS resource.

    * ``n_ports`` - 1, 2, 4 or 8; ``comb`` K_TC (2, 4 or 8), ``comb_offset`` k̄_TC,
      ``cyclic_shift`` n_SRS^cs;
    * ``n_symbols`` - N_symb^SRS (1, 2, 4, 8, 10, 12 or 14), ``start_position`` l_offset
      (symbols counted back from the end of the slot), ``repetition`` R (None: N_symb^SRS);
    * ``c_srs``, ``b_srs``, ``b_hop`` - row and branches of Table 6.4.1.4.3-1, hopping branch;
    * ``freq_position`` n_RRC, ``freq_shift`` n_shift (in RB);
    * ``sequence_id`` n_ID^SRS; ``hopping`` 'neither', 'groupHopping' or 'sequenceHopping';
    * ``periodicity`` T_SRS in slots and ``offset`` T_offset (None periodicity: aperiodic);
    * ``power`` β_SRS.
    """

    n_ports: int = 1
    comb: int = 2
    comb_offset: int = 0
    cyclic_shift: int = 0
    n_symbols: int = 1
    start_position: int = 0
    repetition: int | None = None
    c_srs: int = 0
    b_srs: int = 0
    b_hop: int = 0
    freq_position: int = 0
    freq_shift: int = 0
    sequence_id: int = 0
    hopping: str = "neither"
    periodicity: int | None = None
    offset: int = 0
    power: float = 1.0

    def __post_init__(self):
        if self.n_ports not in (1, 2, 4, 8):
            raise ValueError("n_ports must be 1, 2, 4 or 8")
        if self.comb not in (2, 4, 8):
            raise ValueError("comb (K_TC) must be 2, 4 or 8")
        if not 0 <= self.comb_offset < self.comb:
            raise ValueError("comb_offset must be 0 .. K_TC - 1")
        if not 0 <= self.cyclic_shift < self.n_cs_max:
            raise ValueError(f"cyclic_shift must be 0 .. {self.n_cs_max - 1}")
        if self.n_symbols not in (1, 2, 4, 8, 10, 12, 14):
            raise ValueError("n_symbols must be 1, 2, 4, 8, 10, 12 or 14")
        if not self.n_symbols - 1 <= self.start_position <= 13:
            raise ValueError("start_position (l_offset) must be N_symb^SRS - 1 .. 13")
        R = self.n_symbols if self.repetition is None else self.repetition
        if R < 1 or self.n_symbols % R:
            raise ValueError("repetition must divide n_symbols")
        if not 0 <= self.c_srs < 64 or self.b_srs not in (0, 1, 2, 3) or self.b_hop not in (0, 1, 2, 3):
            raise ValueError("c_srs must be 0..63, b_srs and b_hop 0..3")
        if self.hopping not in ("neither", "groupHopping", "sequenceHopping"):
            raise ValueError("hopping must be 'neither', 'groupHopping' or 'sequenceHopping'")
        if not 0 <= self.sequence_id < 65536:
            raise ValueError("sequence_id must be 0..65535")

    @property
    def n_cs_max(self) -> int:
        return int(rs_tables()["srs"]["n_cs_max"][str(self.comb)])

    @property
    def R(self) -> int:
        return self.n_symbols if self.repetition is None else int(self.repetition)

    def bandwidth_row(self) -> list:
        """[C_SRS, m_SRS,0, N_0, m_SRS,1, N_1, m_SRS,2, N_2, m_SRS,3, N_3] of Table 6.4.1.4.3-1."""
        return rs_tables()["srs"]["bandwidth"][int(self.c_srs)]

    @property
    def m_srs(self) -> int:
        """m_SRS,B_SRS: RBs sounded per symbol."""
        return int(self.bandwidth_row()[1 + 2 * self.b_srs])

    @property
    def sequence_length(self) -> int:
        """M_sc,b^SRS = m_SRS,b N_sc^RB / K_TC (P_F = 1)."""
        return self.m_srs * 12 // self.comb


@dataclass
class SRS:
    """An SRS transmission in a slot: ``values`` (ports, n_sc, n_symbols), ``re`` per port
    ``(ports, n_sc, n_symbols)``, and per SRS symbol l' the start k0 (per port), the hopping
    indices n_b, the sequence group u and number v.  ``values`` is all zero in a slot without
    SRS (periodic resources)."""

    config: SRSConfig
    values: np.ndarray
    re: np.ndarray
    symbols: list
    k0: list
    n_b: list
    u: list
    v: list
    n_srs: list
    transmitted: bool

    @property
    def ports(self) -> list:
        return [1000 + i for i in range(self.config.n_ports)]


def _n_cs(cfg: SRSConfig, i: int) -> int:
    n, nmax, N = cfg.cyclic_shift, cfg.n_cs_max, cfg.n_ports
    if N == 8 and nmax == 6:
        return (n + nmax * (i // 4) // (N // 4)) % nmax
    if (N == 4 and nmax == 6) or (N == 8 and nmax == 12):
        return (n + nmax * (i // 2) // (N // 2)) % nmax
    return (n + nmax * i // N) % nmax


def _k_tc(cfg: SRSConfig, i: int) -> int:
    kt, K, N, nmax, n = cfg.comb_offset, cfg.comb, cfg.n_ports, cfg.n_cs_max, cfg.cyclic_shift
    p = 1000 + i
    if N == 8 and nmax == 6:
        if p in (1003, 1007):
            return (kt + 3 * K // 4) % K
        if p in (1002, 1006):
            return (kt + K // 2) % K
        if p in (1001, 1005):
            return (kt + K // 4) % K
    if N == 8 and p in (1001, 1003, 1005, 1007) and (nmax == 12 or (nmax == 8 and n >= nmax // 2)):
        return (kt + K // 2) % K
    if N == 4 and p in (1001, 1003) and (nmax == 6 or (nmax in (8, 12) and n >= nmax // 2)):
        return (kt + K // 2) % K
    return kt


def _F_b(b: int, b_hop: int, N: list, n_srs: int) -> int:
    """F_b(n_SRS) of 6.4.1.4.3, with N_bhop = 1."""
    Nb = [1 if bb == b_hop else N[bb] for bb in range(len(N))]
    prod_b = int(np.prod(Nb[b_hop:b + 1]))
    prod_b1 = int(np.prod(Nb[b_hop:b]))
    if N[b] % 2 == 0:
        return (N[b] // 2) * ((n_srs % prod_b) // prod_b1) + (n_srs % prod_b) // (2 * prod_b1)
    return (N[b] // 2) * (n_srs // prod_b1)


def srs(carrier: Carrier, cfg: SRSConfig | None = None, slot: int = 0, frame: int = 0) -> SRS:
    """SRS REs and values in slot ``slot`` of frame ``frame`` (TS 38.211 6.4.1.4.2 and 6.4.1.4.3)."""
    cfg = SRSConfig() if cfg is None else cfg
    K, NS = carrier.n_sc, carrier.symbols_per_slot
    row = cfg.bandwidth_row()
    m = [int(row[1 + 2 * b]) for b in range(4)]
    N = [int(row[2 + 2 * b]) for b in range(4)]
    M = cfg.sequence_length
    l0 = NS - 1 - cfg.start_position
    values = np.zeros((cfg.n_ports, K, NS), complex)
    re = np.zeros((cfg.n_ports, K, NS), bool)
    out = SRS(config=cfg, values=values, re=re, symbols=[], k0=[], n_b=[], u=[], v=[], n_srs=[], transmitted=False)
    slots_per_frame = carrier.slots_per_frame
    if cfg.periodicity is not None:
        count = slots_per_frame * int(frame) + int(slot) - int(cfg.offset)
        if count % int(cfg.periodicity):
            return out
        base = (count // int(cfg.periodicity)) * (cfg.n_symbols // cfg.R)
    else:
        base = 0
    out.transmitted = True
    # reference point: CRB 0 when N_BWP^start <= n_shift, else the carrier's first subcarrier
    ref = 12 * carrier.n_start if carrier.n_start <= cfg.freq_shift else 0
    c_gh = gold_sequence(cfg.sequence_id, 8 * (NS * slots_per_frame) + 8) if cfg.hopping != "neither" else None
    for lp in range(cfg.n_symbols):
        sym = l0 + lp
        n_srs = base + lp // cfg.R
        nb = []
        for b in range(cfg.b_srs + 1):
            fixed = (4 * cfg.freq_position // m[b]) % N[b]
            if cfg.b_hop >= cfg.b_srs or b <= cfg.b_hop:
                nb.append(fixed)
            else:
                nb.append((_F_b(b, cfg.b_hop, N, n_srs) + 4 * cfg.freq_position // m[b]) % N[b])
        offset_fh = sum(m[b] * 12 * nb[b] for b in range(cfg.b_srs + 1))
        idx = NS * int(slot) + l0 + lp
        if cfg.hopping == "groupHopping":
            f_gh = int(np.sum(c_gh[8 * idx:8 * idx + 8].astype(int) << np.arange(8))) % 30
            v = 0
        elif cfg.hopping == "sequenceHopping":
            f_gh = 0
            v = int(c_gh[idx]) if M >= 6 * 12 else 0
        else:
            f_gh, v = 0, 0
        u = (f_gh + cfg.sequence_id) % 30
        k0s = []
        for i in range(cfg.n_ports):
            alpha = 2 * np.pi * _n_cs(cfg, i) / cfg.n_cs_max
            r = low_papr_sequence(u, v, M, alpha)
            k0 = cfg.freq_shift * 12 + _k_tc(cfg, i) % cfg.comb + offset_fh
            k = cfg.comb * np.arange(M) + k0 - ref
            if k.min() < 0 or k.max() >= K:
                raise ValueError(f"SRS subcarriers {k.min() + ref}..{k.max() + ref} fall outside the carrier")
            values[i, k, sym] = cfg.power / np.sqrt(cfg.n_ports) * r
            re[i, k, sym] = True
            k0s.append(int(k0))
        out.symbols.append(int(sym))
        out.k0.append(k0s)
        out.n_b.append(nb)
        out.u.append(int(u))
        out.v.append(int(v))
        out.n_srs.append(int(n_srs))
    return out
