"""DM-RS and PT-RS of the shared channels, and the resource grid of a PDSCH / PUSCH slot.

TS 38.211 V19.5.0: PDSCH DM-RS 7.4.1.1, PUSCH DM-RS without transform precoding 6.4.1.1,
PDSCH PT-RS 7.4.1.2, resource mapping 7.3.1.5 / 6.3.1.6.  TS 38.214 V19.5.0: power ratios
(Tables 4.1-1, 4.1-2, 4.1-2A, 6.2.2-1), CDM groups without data for DCI formats 1_0 and 0_0
(5.1.6.2, 6.2.2), PT-RS density (5.1.6.3) and the TBS overhead N_DMRS^PRB (5.1.3.2).

Ports are numbered as in the specification minus the base: ``ports=(0, 1)`` are PDSCH ports
1000 and 1001, or PUSCH ports 0 and 1.  Each port is one layer.  Subcarrier indices k count
from subcarrier 0 of common resource block 0, so a carrier with ``n_start > 0`` sees the
sequence values a UE would see at that position.

Not modelled here: PUSCH with transform precoding (its DM-RS is a low-PAPR sequence, see
:func:`propagon.link.sequences.low_papr_sequence`), intra-slot frequency hopping, the CORESET
collision shift of type-B DM-RS and uplink PT-RS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import numpy as np

from .numerology import Carrier
from .sequences import qpsk_sequence
from .tables import rs_tables

LINKS = ("downlink", "uplink")
_BASE = {"downlink": 1000, "uplink": 0}
_SIGN = {"1": 1, "-1": -1, "j": 1j, "-j": -1j}


@dataclass(frozen=True)
class DMRSConfig:
    """DM-RS of a PDSCH or PUSCH (the DMRS-DownlinkConfig / DMRS-UplinkConfig fields).

    * ``config_type`` - dmrs-Type, 1 or 2;
    * ``type_a_position`` - dmrs-TypeA-Position, 2 or 3 (l0 of mapping type A);
    * ``additional_position`` - dmrs-AdditionalPosition, 0..3 (pos0..pos3);
    * ``length`` - 1 for single-symbol, 2 for double-symbol DM-RS;
    * ``enhanced`` - dmrs-TypeEnh: 8 (type 1) or 12 (type 2) ports per symbol pair;
    * ``scrambling_id`` - (N_ID^0, N_ID^1), each None for the cell ID;
    * ``n_scid`` - the DM-RS sequence initialisation n_SCID, 0 or 1;
    * ``cdm_group_scrambling`` - dmrs-Downlink / dmrs-Uplink present: n̄_SCID and λ̄ follow
      the CDM group;
    * ``cdm_groups_without_data`` - 1..3; None applies the DCI format 1_0 / 0_0 rule
      (TS 38.214 5.1.6.2 / 6.2.2), raised if needed to cover the ports' CDM groups;
    * ``lte_crs_l1`` - l1 = 12 instead of 11 (the LTE-CRS case of 7.4.1.1.2).
    """

    config_type: int = 1
    type_a_position: int = 2
    additional_position: int = 1
    length: int = 1
    enhanced: bool = False
    scrambling_id: tuple = (None, None)
    n_scid: int = 0
    cdm_group_scrambling: bool = False
    cdm_groups_without_data: int | None = None
    lte_crs_l1: bool = False

    def __post_init__(self):
        if self.config_type not in (1, 2):
            raise ValueError("config_type must be 1 or 2")
        if self.type_a_position not in (2, 3):
            raise ValueError("type_a_position must be 2 or 3")
        if self.additional_position not in (0, 1, 2, 3):
            raise ValueError("additional_position must be 0..3")
        if self.length not in (1, 2):
            raise ValueError("length must be 1 (single-symbol) or 2 (double-symbol)")
        if self.n_scid not in (0, 1):
            raise ValueError("n_scid must be 0 or 1")
        if self.cdm_groups_without_data not in (None, 1, 2, 3):
            raise ValueError("cdm_groups_without_data must be 1, 2 or 3")
        if self.cdm_groups_without_data == 3 and self.config_type == 1:
            raise ValueError("configuration type 1 has two CDM groups")


@dataclass(frozen=True)
class PTRSConfig:
    """PDSCH PT-RS (PTRS-DownlinkConfig).

    ``time_density`` L_PT-RS (1, 2 or 4 symbols), ``frequency_density`` K_PT-RS (2 or 4 RB),
    ``re_offset`` resourceElementOffset ('00', '01', '10' or '11'), ``epre_ratio`` (0 or 1),
    ``port`` the associated DM-RS port (None: the lowest port of the PDSCH, TS 38.214 5.1.6.3).
    """

    time_density: int = 1
    frequency_density: int = 2
    re_offset: str = "00"
    epre_ratio: int = 0
    port: int | None = None

    def __post_init__(self):
        if self.time_density not in (1, 2, 4):
            raise ValueError("time_density must be 1, 2 or 4")
        if self.frequency_density not in (2, 4):
            raise ValueError("frequency_density must be 2 or 4")
        if self.re_offset not in ("00", "01", "10", "11"):
            raise ValueError("re_offset must be '00', '01', '10' or '11'")
        if self.epre_ratio not in (0, 1):
            raise ValueError("epre_ratio must be 0 or 1")


@dataclass(frozen=True)
class SharedChannel:
    """A PDSCH or PUSCH (CP-OFDM) in one slot: allocation, layers, DM-RS, PT-RS, scrambling.

    ``start_symbol`` S and ``n_symbols`` L (default: to the end of the slot) follow TS 38.214
    5.1.2.1 / 6.1.2.1; ``rb_start`` and ``n_rb`` place the allocation in the carrier (default:
    all of it); ``ports`` are the DM-RS ports, one per layer; ``rnti`` and ``n_id`` set the
    scrambling (n_ID None: the cell ID) and ``rnti`` also the PT-RS RB offset.
    """

    link: str = "downlink"
    mapping: str = "A"
    start_symbol: int = 0
    n_symbols: int | None = None
    rb_start: int = 0
    n_rb: int | None = None
    ports: tuple = (0,)
    dmrs: DMRSConfig = field(default_factory=DMRSConfig)
    ptrs: PTRSConfig | None = None
    rnti: int = 1
    n_id: int | None = None

    def __post_init__(self):
        if self.link not in LINKS:
            raise ValueError("link must be 'downlink' or 'uplink'")
        if self.mapping not in ("A", "B"):
            raise ValueError("mapping must be 'A' or 'B'")
        if len(set(self.ports)) != len(self.ports) or not self.ports:
            raise ValueError("ports must be distinct and at least one")
        if self.ptrs is not None and self.link == "uplink":
            raise NotImplementedError("uplink PT-RS is not modelled yet")

    @property
    def n_layers(self) -> int:
        return len(self.ports)

    @property
    def codeword_layers(self) -> tuple:
        return codeword_layers(self.n_layers, self.link)


#: most layers of one PDSCH (two codewords) and one PUSCH (one codeword), TS 38.211 7.3.1.3 / 6.3.1.3
MAX_LAYERS = {"downlink": 8, "uplink": 4}


def codeword_layers(n_layers: int, link: str = "downlink") -> tuple:
    """Layers of each codeword for ``n_layers`` layers (TS 38.211 Table 7.3.1.3-1).

    Up to four layers carry one codeword; five to eight PDSCH layers carry two, codeword 0 on
    the first floor(v/2) layers and codeword 1 on the other ceil(v/2): (2, 3), (3, 3), (3, 4),
    (4, 4).  A PUSCH carries one codeword on up to four layers (6.3.1.3).  A slot may hold more
    DM-RS ports than that (ports of co-scheduled users); only its TBS needs this split.
    """
    v, top = int(n_layers), MAX_LAYERS[link]
    if not 1 <= v <= top:
        raise ValueError(f"a {'PDSCH' if link == 'downlink' else 'PUSCH'} carries 1 to {top} layers "
                         f"(TS 38.211 {'7.3.1.3' if link == 'downlink' else '6.3.1.3'}), not {v}")
    return (v,) if v <= 4 else (v // 2, v - v // 2)


# ---------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------
def _key(link):
    return "pdsch_dmrs" if link == "downlink" else "pusch_dmrs"


@cache
def dmrs_parameters(link: str = "downlink", config_type: int = 1) -> dict:
    """``{port: (λ, Δ, w_f[4], w_t[2])}`` of Table 7.4.1.1.2-1/-2 (downlink) or 6.4.1.1.3-1/-2."""
    rows = rs_tables()[_key(link)][f"type{config_type}"]
    return {p - _BASE[link]: (lam, delta, np.array([_SIGN[x] for x in wf]), np.array([_SIGN[x] for x in wt], float))
            for p, lam, delta, wf, wt in rows}


def supported_ports(dmrs: DMRSConfig, link: str = "downlink") -> list[int]:
    """Ports allowed by Table 7.4.1.1.2-5 / 6.4.1.1.3-5 (counted from the base port)."""
    t = rs_tables()[_key(link)]["ports"]["enhanced" if dmrs.enhanced else "basic"]
    t = t["single" if dmrs.length == 1 else "double"]
    return [p - _BASE[link] for p in t[f"type{dmrs.config_type}"]]


def _n_symbols(ch: SharedChannel, symbols_per_slot: int) -> int:
    n = symbols_per_slot - ch.start_symbol if ch.n_symbols is None else int(ch.n_symbols)
    if ch.start_symbol < 0 or n < 1 or ch.start_symbol + n > symbols_per_slot:
        raise ValueError(f"symbols {ch.start_symbol}..{ch.start_symbol + n - 1} do not fit in a slot")
    return n


def dmrs_positions(ch: SharedChannel, symbols_per_slot: int = 14) -> list[int]:
    """l̄ of each DM-RS occasion, as symbol indices in the slot (Tables 7.4.1.1.2-3/-4, 6.4.1.1.3-3/-4).

    A double-symbol occasion also covers l̄ + 1.
    """
    cfg = ch.dmrs
    S, L = ch.start_symbol, _n_symbols(ch, symbols_per_slot)
    tab = rs_tables()[_key(ch.link)]["positions"]["single" if cfg.length == 1 else "double"][ch.mapping]
    if ch.mapping == "A":
        ld, l0, ref = S + L, cfg.type_a_position, 0
        if cfg.additional_position == 3 and cfg.type_a_position != 2:
            raise ValueError("dmrs-AdditionalPosition pos3 needs dmrs-TypeA-Position pos2")
        short = 3 if (ch.link == "downlink" and cfg.length == 1) else 4
        if ld == short and cfg.type_a_position != 2 and (ch.link == "downlink" or cfg.length == 2):
            raise ValueError(f"l_d = {short} needs dmrs-TypeA-Position pos2")
    else:
        ld, l0, ref = L, 0, S
    key = str(ld) if str(ld) in tab else ("<4" if ld < 4 and "<4" in tab else None)
    row = tab.get(key) if key else None
    entry = row[cfg.additional_position] if row and cfg.additional_position < len(row) else None
    if entry is None:
        raise ValueError(f"no DM-RS position for mapping type {ch.mapping}, l_d = {ld}, "
                         f"{'single' if cfg.length == 1 else 'double'}-symbol, pos{cfg.additional_position}")
    l1 = 12 if cfg.lte_crs_l1 else 11
    out = [ref + (l0 if t == "l0" else l1 if t == "l1" else int(t)) for t in entry]
    last = out[-1] + cfg.length - 1
    if out[0] < S or last >= S + L:
        raise ValueError(f"DM-RS symbols {out} fall outside the allocation {S}..{S + L - 1}")
    return out


def dmrs_cinit(slot: int, symbol: int, n_id: int, n_scid: int, lam_bar: int = 0, symbols_per_slot: int = 14) -> int:
    """c_init of the CP-OFDM DM-RS sequence (TS 38.211 7.4.1.1.1 / 6.4.1.1.1.1), with N_ID^n̄_SCID = ``n_id``."""
    return ((1 << 17) * (symbols_per_slot * int(slot) + int(symbol) + 1) * (2 * int(n_id) + 1)
            + (1 << 17) * (int(lam_bar) // 2) + 2 * int(n_id) + int(n_scid)) % (1 << 31)


def _scid(cfg: DMRSConfig, lam: int, cell_id: int):
    """(N_ID, n̄_SCID, λ̄) for CDM group ``lam``."""
    if cfg.cdm_group_scrambling:
        nbar = 1 - cfg.n_scid if lam == 1 else cfg.n_scid
        lbar = lam
    else:
        nbar, lbar = cfg.n_scid, 0
    nid = cfg.scrambling_id[nbar]
    return (cell_id if nid is None else int(nid)), nbar, lbar


def _dmrs_res(cfg: DMRSConfig, delta: int, k_lo: int, k_hi: int):
    """Subcarriers k in [k_lo, k_hi) of the comb with offset Δ, their k' and sequence index."""
    if not cfg.enhanced:
        step = 4 if cfg.config_type == 1 else 6
        kp = np.arange(2)
        n = np.arange(max(0, k_lo // step - 1), k_hi // step + 2)[:, None]
        k = step * n + (2 * kp if cfg.config_type == 1 else kp) + delta
        m = 2 * n + kp
    else:
        kp = np.arange(4)
        if cfg.config_type == 1:
            n = np.arange(max(0, k_lo // 8 - 1), k_hi // 8 + 2)[:, None]
            k = 8 * n + 2 * kp + delta
        else:
            n = np.arange(max(0, k_lo // 12 - 1), k_hi // 12 + 2)[:, None]
            k = 12 * n + kp + delta + 4 * (kp >= 2)
        m = 4 * n + kp
    kp = np.broadcast_to(kp, k.shape)
    sel = (k >= k_lo) & (k < k_hi)
    return k[sel], kp[sel], m[sel]


def ptrs_symbols(time_density: int, occasions, n_symbols: int) -> list[int]:
    """PT-RS symbols relative to the start of the allocation (TS 38.211 7.4.1.2.2, steps 1 to 5).

    ``occasions`` are the DM-RS occasions as (first, last) symbol, relative to the same start.
    """
    out, i, lref, L = [], 0, 0, int(time_density)
    while lref + i * L < n_symbols:
        lo, hi = max(lref + (i - 1) * L + 1, lref), lref + i * L
        hit = [b for a, b in occasions if a <= hi and b >= lo]
        if hit:
            i, lref = 1, max(hit)
            continue
        out.append(lref + i * L)
        i += 1
    return out


def ptrs_density(mcs_index: int, n_rb: int, mcs_thresholds=None, nrb_thresholds=None, table: str = "qam64"):
    """(L_PT-RS, K_PT-RS) of a PDSCH, or None when PT-RS is absent (TS 38.214 5.1.6.3).

    ``mcs_thresholds`` = (ptrs-MCS1, ptrs-MCS2, ptrs-MCS3) and ``nrb_thresholds`` = (N_RB0,
    N_RB1) are the timeDensity / frequencyDensity fields.  Without both, PT-RS is present with
    L = 1 and K = 2 except for low MCS (below 10, 5, 15, 3 for the 'qam64', 'qam256',
    'qam64LowSE', 'qam1024' tables) or fewer than 3 RB.  MCS indices from ptrs-MCS4 up (reserved
    rates) keep the last row, L = 1.
    """
    i, n = int(mcs_index), int(n_rb)
    key = str(table).lower()
    if mcs_thresholds is None and nrb_thresholds is None:
        low = {"qam64": 10, "qam256": 5, "qam64lowse": 15, "qam1024": 3}[key]
        return None if (i < low or n < 3) else (1, 2)
    L, K = 1, 2
    if mcs_thresholds is not None:
        m1, m2, m3 = (int(x) for x in mcs_thresholds)
        L = None if i < m1 else 4 if i < m2 else 2 if i < m3 else 1
    if nrb_thresholds is not None:
        n0, n1 = (int(x) for x in nrb_thresholds)
        K = None if n < n0 else 2 if n < n1 else 4
    return None if L is None or K is None else (L, K)


# ---------------------------------------------------------------------------------------------
# slot grid
# ---------------------------------------------------------------------------------------------
@dataclass
class SlotGrid:
    """Resource elements of one PDSCH / PUSCH slot.

    Arrays are ``(n_sc, n_symbols)`` of the carrier (``(layers, n_sc, n_symbols)`` for values):

    * ``dmrs``, ``ptrs`` - reference-signal values per layer, power scaling included;
    * ``data`` - REs carrying data (all layers);
    * ``dmrs_group`` - 1 + CDM group of every DM-RS RE of the CDM groups without data, else 0;
    * ``ptrs_re`` - PT-RS REs;
    * ``reserved`` - REs the PDSCH / PUSCH is rate-matched around (CSI-RS, others);
    * ``n_dmrs_prb`` - N_DMRS^PRB of the TBS (DM-RS REs per PRB incl. CDM groups without data).
    """

    carrier: Carrier
    channel: SharedChannel
    slot: int
    dmrs: np.ndarray
    ptrs: np.ndarray
    data: np.ndarray
    dmrs_group: np.ndarray
    ptrs_re: np.ndarray
    reserved: np.ndarray
    dmrs_symbols: list
    ptrs_symbols: list
    ptrs_layer: int | None
    n_dmrs_prb: int
    cdm_groups_without_data: int
    beta_dmrs: float
    beta_ptrs: float
    rb: tuple
    n_id: int = 0

    @property
    def n_data_re(self) -> int:
        return int(self.data.sum())

    @property
    def n_layers(self) -> int:
        return self.dmrs.shape[0]

    @property
    def scrambling_cinit(self) -> int:
        from .sequences import scrambling_cinit
        return scrambling_cinit(self.channel.rnti, self.n_id)

    @property
    def codeword_layers(self) -> tuple:
        """Layers of each codeword (TS 38.211 Table 7.3.1.3-1): (v,) up to 4 layers, else two codewords."""
        return codeword_layers(self.n_layers, self.channel.link)

    def tbs(self, Qm: int, R, n_oh_prb: int = 0, scaling=1, codeword: int | None = None) -> int:
        """TBS of TS 38.214 5.1.3.2 / 6.1.4.2 for this allocation.

        With five to eight layers the PDSCH carries two transport blocks, each with its own MCS
        and with the layers of its codeword (Table 7.3.1.3-1): pass ``codeword`` 0 or 1 together
        with that codeword's ``Qm`` and ``R``.
        """
        from .sch import transport_block_size
        cw = self.codeword_layers
        if codeword is None:
            if len(cw) > 1:
                raise ValueError(f"{self.n_layers} layers carry two codewords {cw}: pass codeword=0 or 1")
            codeword = 0
        if codeword not in range(len(cw)):
            raise ValueError(f"codeword must be in 0..{len(cw) - 1}")
        return transport_block_size(Qm, R, self.rb[1], n_symb=self.n_symbols, n_dmrs_prb=self.n_dmrs_prb,
                                    n_oh_prb=n_oh_prb, n_layers=cw[codeword], scaling=scaling)

    @property
    def n_symbols(self) -> int:
        return _n_symbols(self.channel, self.carrier.symbols_per_slot)

    def _order(self):
        ll, kk = np.nonzero(self.data.T)        # k first, then l (TS 38.211 7.3.1.5 / 6.3.1.6)
        return kk, ll

    def map(self, symbols) -> np.ndarray:
        """Grid ``(layers, n_sc, n_symbols)``: data symbols ``(layers, n_data_re)`` plus DM-RS and PT-RS."""
        x = np.asarray(symbols)
        x = x.reshape(self.n_layers, -1)
        if x.shape[1] != self.n_data_re:
            raise ValueError(f"need {self.n_data_re} symbols per layer, got {x.shape[1]}")
        g = self.dmrs + self.ptrs
        kk, ll = self._order()
        g[:, kk, ll] = x
        return g

    def extract(self, grid) -> np.ndarray:
        """The data REs of a grid ``(..., n_sc, n_symbols)`` in mapping order: ``(..., n_data_re)``."""
        kk, ll = self._order()
        return np.asarray(grid)[..., kk, ll]

    def extract_channel(self, H) -> np.ndarray:
        """The channel ``H (n_symbols, n_sc, n_rx, n_layers)`` on the data REs: ``(n_data_re, n_rx, n_layers)``."""
        kk, ll = self._order()
        return np.asarray(H)[ll, kk]

    def kinds(self) -> np.ndarray:
        """RE categories ``(n_sc, n_symbols)``: 0 empty, 1 data, 2 + λ DM-RS of CDM group λ, 5 PT-RS,
        6 reserved (rate-matched around)."""
        out = np.zeros(self.data.shape, np.int8)
        out[self.data] = 1
        g = self.dmrs_group > 0
        out[g] = 1 + self.dmrs_group[g]
        out[self.ptrs_re] = 5
        out[self.reserved & ~self.data & ~g & ~self.ptrs_re] = 6
        return out


def slot_grid(carrier: Carrier, ch: SharedChannel | None = None, slot: int = 0, cell_id: int = 0,
              reserved=None) -> SlotGrid:
    """DM-RS, PT-RS and data REs of a PDSCH / PUSCH in slot ``slot`` of a frame.

    ``reserved`` is a boolean ``(n_sc, n_symbols)`` mask of REs the data avoids (CSI-RS,
    others; from :func:`propagon.link.csi_rs` ``.re``).  PT-RS REs that fall on reserved REs
    are dropped, as 7.4.1.2.2 requires.
    """
    ch = SharedChannel() if ch is None else ch
    cfg = ch.dmrs
    K, NS = carrier.n_sc, carrier.symbols_per_slot
    S, L = ch.start_symbol, _n_symbols(ch, NS)
    n_rb = carrier.n_rb - ch.rb_start if ch.n_rb is None else int(ch.n_rb)
    if ch.rb_start < 0 or n_rb < 1 or ch.rb_start + n_rb > carrier.n_rb:
        raise ValueError(f"RBs {ch.rb_start}..{ch.rb_start + n_rb - 1} do not fit in {carrier.n_rb} RB")
    params = dmrs_parameters(ch.link, cfg.config_type)
    ok = supported_ports(cfg, ch.link)
    bad = [p for p in ch.ports if p not in ok]
    if bad:
        raise ValueError(f"ports {bad} are not supported with this DM-RS (allowed: {ok})")
    lams = [params[p][0] for p in ch.ports]
    n_nodata = cfg.cdm_groups_without_data
    if n_nodata is None:
        short = (L == 2) if ch.link == "downlink" else (L <= 2)
        n_nodata = max(1 if short else 2, max(lams) + 1)
    if max(lams) >= n_nodata:
        raise ValueError(f"the ports use CDM group {max(lams)}: cdm_groups_without_data must be at least {max(lams) + 1}")
    eprekey = "pdsch_dmrs" if ch.link == "downlink" else "pusch_dmrs"
    beta_db = rs_tables()["epre_db"][eprekey][str(n_nodata)][cfg.config_type - 1]
    beta = 10 ** (-beta_db / 20)

    occ = dmrs_positions(ch, NS)
    lprimes = list(range(cfg.length))
    k0 = 12 * (carrier.n_start + ch.rb_start)
    k1 = k0 + 12 * n_rb
    off = 12 * carrier.n_start
    dmrs = np.zeros((ch.n_layers, K, NS), complex)
    group = np.zeros((K, NS), np.int8)
    deltas = {}
    for p, (lam, delta, _, _) in params.items():
        deltas.setdefault(lam, delta)
    for lam in range(n_nodata):
        k, _, _ = _dmrs_res(cfg, deltas[lam], k0, k1)
        for lb in occ:
            for lp in lprimes:
                group[k - off, lb + lp] = lam + 1
    for j, p in enumerate(ch.ports):
        lam, delta, wf, wt = params[p]
        nid, nbar, lbar = _scid(cfg, lam, cell_id)
        k, kp, m = _dmrs_res(cfg, delta, k0, k1)
        lo = int(m.min())
        for lb in occ:
            for lp in lprimes:
                l_seq = lb if ch.link == "uplink" else lb + lp
                r = qpsk_sequence(dmrs_cinit(slot, l_seq, nid, nbar, lbar, NS), int(m.max()) - lo + 1, lo)
                dmrs[j, k - off, lb + lp] = beta * wf[kp] * wt[lp] * r[m - lo]

    res = np.zeros((K, NS), bool) if reserved is None else np.asarray(reserved, bool).copy()
    if res.shape != (K, NS):
        raise ValueError(f"reserved must be ({K}, {NS})")
    if np.any(res & (group > 0)):
        raise ValueError("reserved REs (CSI-RS) overlap the DM-RS (TS 38.211 7.4.1.5.3 rules this out)")
    ptrs = np.zeros_like(dmrs)
    ptrs_re = np.zeros((K, NS), bool)
    p_syms, p_layer, beta_p = [], None, 0.0
    if ch.ptrs is not None:
        pc = ch.ptrs
        port = min(ch.ports) if pc.port is None else int(pc.port)
        if port not in ch.ports:
            raise ValueError("the PT-RS port must be one of the PDSCH DM-RS ports")
        p_layer = ch.ports.index(port)
        tab = rs_tables()["ptrs_k_ref_re"][f"type{cfg.config_type}"].get(str(port + 1000))
        if tab is None:
            raise ValueError(f"DM-RS port {port + 1000} has no PT-RS offset in Table 7.4.1.2.2-1")
        k_re = tab[["00", "01", "10", "11"].index(pc.re_offset)]
        Kp = pc.frequency_density
        k_rb = ch.rnti % Kp if n_rb % Kp == 0 else ch.rnti % (n_rb % Kp)
        rbs = np.arange(k_rb, n_rb, Kp)
        ks = k0 + 12 * rbs + k_re
        rel = [(lb - S, lb - S + cfg.length - 1) for lb in occ]
        p_syms = [S + x for x in ptrs_symbols(pc.time_density, rel, L)]
        ekey = "ptrs_enhanced" if cfg.enhanced else "ptrs"
        rho = rs_tables()["epre_db"][ekey][str(pc.epre_ratio)]
        if ch.n_layers > len(rho):
            raise ValueError(f"TS 38.214 Table {'4.1-2A' if cfg.enhanced else '4.1-2'} has no PT-RS power ratio for {ch.n_layers} layers "
                             f"(it covers up to {len(rho)}): turn PT-RS off or use fewer layers")
        beta_p = 10 ** (rho[ch.n_layers - 1] / 20)
        lam, delta, _, _ = params[port]
        nid, nbar, lbar = _scid(cfg, lam, cell_id)
        k, kp, m = _dmrs_res(cfg, delta, k0, k1)
        seq_index = dict(zip(k.tolist(), m.tolist()))
        if not all(int(x) in seq_index for x in ks):
            raise ValueError("PT-RS subcarriers must lie on the associated DM-RS comb")
        mi = np.array([seq_index[int(x)] for x in ks])
        lo = int(mi.min())
        r = qpsk_sequence(dmrs_cinit(slot, occ[0], nid, nbar, lbar, NS), int(mi.max()) - lo + 1, lo)[mi - lo]
        for ls in p_syms:
            free = ~res[ks - off, ls]
            ptrs[p_layer, ks[free] - off, ls] = beta_p * r[free]
            ptrs_re[ks[free] - off, ls] = True

    alloc = np.zeros((K, NS), bool)
    alloc[k0 - off:k1 - off, S:S + L] = True
    data = alloc & (group == 0) & ~ptrs_re & ~res
    n_dmrs_prb = int(np.count_nonzero(group[k0 - off:k1 - off])) // n_rb
    out = SlotGrid(carrier=carrier, channel=ch, slot=int(slot), dmrs=dmrs, ptrs=ptrs, data=data,
                   dmrs_group=group, ptrs_re=ptrs_re, reserved=res & alloc, dmrs_symbols=[lb + lp for lb in occ for lp in lprimes],
                   ptrs_symbols=p_syms, ptrs_layer=p_layer, n_dmrs_prb=n_dmrs_prb, cdm_groups_without_data=n_nodata,
                   beta_dmrs=float(beta), beta_ptrs=float(beta_p), rb=(ch.rb_start, n_rb),
                   n_id=cell_id if ch.n_id is None else int(ch.n_id))
    return out
