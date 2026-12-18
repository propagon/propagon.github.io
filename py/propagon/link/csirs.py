"""CSI reference signals (TS 38.211 V19.5.0 7.4.1.5): NZP and ZP CSI-RS of rows 1 to 18.

The resource is given as in the CSI-RS-ResourceMapping IE: the row of Table 7.4.1.5.3-1, the
frequencyDomainAllocation bitmap (or the k_i directly), firstOFDMSymbolInTimeDomain (l0) and
firstOFDMSymbolInTimeDomain2 (l1), the density, the band and scramblingID.  Ports are
3000 + p' with p' = s + jL (s the CDM sequence index, j the CDM group); aggregated resources
of 48 to 128 ports are not modelled.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .numerology import Carrier
from .sequences import qpsk_sequence
from .tables import rs_tables

CDM_SIZE = {"noCDM": 1, "fd-CDM2": 2, "cdm4-FD2-TD2": 4, "cdm8-FD2-TD4": 8}


@dataclass(frozen=True)
class CSIRSConfig:
    """One CSI-RS resource.

    * ``row`` - row of Table 7.4.1.5.3-1 (1..18), which sets the ports, CDM type and pattern;
    * ``bitmap`` - frequencyDomainAllocation as a string of bits [b_n-1 ... b_0] (4 bits for
      row 1, 12 for row 2, 3 for row 4, 6 otherwise) or ``k`` the k_i directly;
    * ``l0``, ``l1`` - first symbols (firstOFDMSymbolInTimeDomain, ...2);
    * ``density`` - ρ: 3 (row 1), 1 or 0.5; ``odd_prbs`` picks the odd PRBs at ρ = 0.5;
    * ``rb_start``, ``n_rb`` - the band in common resource blocks (None: the whole carrier);
    * ``scrambling_id`` - n_ID; ``power`` - β_CSIRS; ``zero_power`` - a ZP CSI-RS (pattern only).
    """

    row: int = 3
    bitmap: str | None = "000001"
    k: tuple | None = None
    l0: int = 13
    l1: int = 8
    density: float = 1.0
    odd_prbs: bool = False
    rb_start: int | None = None
    n_rb: int | None = None
    scrambling_id: int = 0
    power: float = 1.0
    zero_power: bool = False

    @property
    def spec(self) -> dict:
        if not 1 <= int(self.row) <= 18:
            raise ValueError("row must be 1..18")
        return rs_tables()["csi_rs"]["rows"][int(self.row) - 1]

    @property
    def n_ports(self) -> int:
        return int(self.spec["ports"])

    def k_values(self) -> list[int]:
        """k_0, k_1, ... of the row from the bitmap (7.4.1.5.3): k_(i-1) = f(i), 4 f(i) or 2 f(i)."""
        spec = self.spec
        need = 1 + max(loc[0] for loc in spec["locations"])
        if self.k is not None:
            ks = [int(x) for x in self.k]
        else:
            nbits, scale = {1: (4, 1), 2: (12, 1), 4: (3, 4)}.get(int(self.row), (6, 2))
            b = str(self.bitmap)
            if len(b) != nbits or set(b) - {"0", "1"}:
                raise ValueError(f"row {self.row} needs a bitmap of {nbits} bits [b{nbits - 1} ... b0]")
            ks = [scale * i for i in range(nbits) if b[nbits - 1 - i] == "1"]
        if len(ks) != need:
            raise ValueError(f"row {self.row} needs {need} frequency positions k_i, got {len(ks)}")
        return ks


@dataclass
class CSIRS:
    """A CSI-RS resource in a slot: ``values`` (ports, n_sc, n_symbols), ``re`` the RE mask,
    ``cdm_group`` 1 + CDM group per RE (0 elsewhere) and the ports 3000 + p'."""

    config: CSIRSConfig
    values: np.ndarray
    re: np.ndarray
    cdm_group: np.ndarray
    ports: list

    @property
    def n_re(self) -> int:
        return int(self.re.sum())


def csi_rs(carrier: Carrier, cfg: CSIRSConfig | None = None, slot: int = 0) -> CSIRS:
    """REs and values of a CSI-RS resource (TS 38.211 7.4.1.5.2 and 7.4.1.5.3)."""
    cfg = CSIRSConfig() if cfg is None else cfg
    spec = cfg.spec
    N, rho = int(spec["ports"]), float(cfg.density)
    if rho not in spec["density"]:
        raise ValueError(f"row {cfg.row} supports density {spec['density']}, not {rho}")
    cdm = spec["cdm"]
    Lc = CDM_SIZE[cdm]
    w = rs_tables()["csi_rs"]["cdm"][cdm]
    wf, wt = np.array(w["w_f"], float), np.array(w["w_t"], float)
    ks = cfg.k_values()
    ls = (int(cfg.l0), int(cfg.l1))
    K, NS = carrier.n_sc, carrier.symbols_per_slot
    first = carrier.n_start if cfg.rb_start is None else int(cfg.rb_start)
    n_rb = carrier.n_start + carrier.n_rb - first if cfg.n_rb is None else int(cfg.n_rb)
    if first < carrier.n_start or first + n_rb > carrier.n_start + carrier.n_rb or n_rb < 1:
        raise ValueError("the CSI-RS band must lie inside the carrier")
    rbs = np.arange(first, first + n_rb)
    if rho == 0.5:
        rbs = rbs[rbs % 2 == (1 if cfg.odd_prbs else 0)]
    alpha = rho if N == 1 else 2 * rho
    kp = np.array(spec["k_prime"])
    lp = np.array(spec["l_prime"])
    values = np.zeros((N, K, NS), complex)
    re = np.zeros((K, NS), bool)
    group = np.zeros((K, NS), np.int16)
    for (ki, kd, li, ld), j in zip(spec["locations"], spec["cdm_group"]):
        kbar, lbar = ks[ki] + kd, ls[li] + ld
        for b in lp:
            sym = int(lbar + b)  # a Python int: numpy's default int is 32-bit in Pyodide
            if not 0 <= sym < NS:
                raise ValueError(f"CSI-RS symbol {sym} is outside the slot")
            m = np.floor(rbs * alpha).astype(int)[:, None] + kp[None, :] + int(np.floor(kbar * rho / 12))
            k = 12 * rbs[:, None] + kbar + kp[None, :] - 12 * carrier.n_start
            if re[k, sym].any():
                raise ValueError("CSI-RS CDM groups overlap: check the bitmap and symbols")
            re[k, sym] = True
            group[k, sym] = j + 1
            if cfg.zero_power:
                continue
            c_init = ((1 << 10) * (NS * int(slot) + sym + 1) * (2 * int(cfg.scrambling_id) + 1)
                      + int(cfg.scrambling_id)) % (1 << 31)
            lo = int(m.min())
            r = qpsk_sequence(c_init, int(m.max()) - lo + 1, lo)[m - lo]
            for s in range(Lc):
                p = s + j * Lc
                values[p, k, sym] = cfg.power * wf[s][kp][None, :] * wt[s][b] * r
    return CSIRS(config=cfg, values=values, re=re, cdm_group=group, ports=[3000 + p for p in range(N)])
