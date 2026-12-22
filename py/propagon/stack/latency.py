"""User plane latency of a single packet, analytically: the evaluation of
TR 37.910 V19.0.0 Clause 5.7.1 for the IMT-2020 submission, for any TDD
pattern, numerology, UE capability and mini-slot length.

A packet that arrives at a random time waits for the transmitter (half of
the PUSCH preparation time N2, TS 38.214), for the next start of a
transmission time interval (TTI) that fits in symbols of the right
direction, for the TTI itself and for the receiver (half of the PDSCH
processing time N1). With probability ``p`` the first transmission fails:
feedback (or, in the uplink, a new grant) takes one symbol of the other
direction after the receiver's processing time, and the packet is sent
again. The uplink is grant free, as in the TR; ``grant="dynamic"`` adds a
scheduling request and a grant first (not part of the TR).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .tables import l2_tables

__all__ = ["processing_symbols", "tdd_masks", "user_plane_latency", "latency_samples", "compare_tr37910"]

T_SYMBOL = 2192 / 30.72e6                       # one symbol at 15 kHz with its normal cyclic prefix (s)
_PATTERNS = {"DUDU": "DU"}


def processing_symbols(scs_khz: float = 30, capability: int = 1) -> tuple[float, float]:
    """(N1, N2) in symbols: PDSCH processing time (TS 38.214 Tables 5.3-1
    and 5.3-2, front-loaded DMRS) and PUSCH preparation time (Tables 6.4-1
    and 6.4-2) of a UE with processing ``capability`` 1 or 2."""
    mu = str(int(round(math.log2(scs_khz / 15))))
    p = l2_tables()["processing"]
    try:
        return p[f"N1_cap{capability}"][mu], p[f"N2_cap{capability}"][mu]
    except KeyError:
        raise ValueError(f"no processing capability {capability} at {scs_khz:g} kHz") from None


def tdd_masks(pattern: str = "FDD", special=(11, 1, 2)) -> tuple[np.ndarray, np.ndarray]:
    """Downlink and uplink symbols of one period: ``"FDD"`` or letters D, S,
    U per slot, S with ``special`` = DL, guard and UL symbols."""
    if pattern.upper() == "FDD":
        return np.ones(14, bool), np.ones(14, bool)
    dl, ul = [], []
    for ch in _PATTERNS.get(pattern.upper(), pattern.upper()):
        if ch not in "DSU":
            raise ValueError("a pattern is 'FDD' or letters D, S and U")
        d, g, u = {"D": (14, 0, 0), "U": (0, 0, 14), "S": tuple(special)}[ch]
        if d + g + u != 14:
            raise ValueError("special = (DL, guard, UL) symbols, 14 in all")
        dl += [1] * d + [0] * (g + u)
        ul += [0] * (d + g) + [1] * u
    return np.array(dl, bool), np.array(ul, bool)


def _d11(mapping: str, start: np.ndarray, length: np.ndarray, capability: int) -> np.ndarray:
    """Extra PDSCH symbols d_1,1 (TS 38.214 Clause 5.3) with one symbol of
    overlap between PDCCH and PDSCH."""
    if mapping == "A":
        last = start % 14 + length - 1
        return np.where(last < 7, 7 - last, 0)
    if capability == 1:
        return np.where(length >= 7, 0, np.where(length >= 4, 7 - length, 4))
    return np.where(length >= 7, 0, 1)


@lru_cache(maxsize=256)
def _next_start(mask: tuple, symbols: int, starts: tuple) -> tuple[np.ndarray, np.ndarray]:
    """For every symbol of the period the wait until the next TTI may start
    and that TTI's length. A slot-long TTI may use the 7 or more symbols that
    a special slot has."""
    P = len(mask)
    wait, length = np.zeros(P, int), np.zeros(P, int)
    for s in range(P):
        for w in range(2 * P + 1):
            k = (s + w) % 14
            if k not in starts or k + symbols > 14:
                continue
            run = 0
            while run < symbols and mask[(s + w + run) % P]:
                run += 1
            if run == symbols or (symbols == 14 and run >= 7):
                wait[s], length[s] = w, run
                break
        else:
            raise ValueError("no TTI of this length fits in the pattern")
    return wait, length


class _Link:
    def __init__(self, direction, pattern, scs_khz, capability, mapping, symbols, special):
        d = direction.upper()
        if d not in ("DL", "UL") or mapping not in ("A", "B"):
            raise ValueError("direction is 'DL' or 'UL', mapping 'A' or 'B'")
        dl, ul = tdd_masks(pattern, special)
        self.data, self.other = (dl, ul) if d == "DL" else (ul, dl)
        self.P = len(dl)
        self.n1, self.n2 = processing_symbols(scs_khz, capability)
        self.mapping, self.symbols, self.capability = mapping, int(symbols), capability
        if mapping == "A" and d == "UL" or symbols == 14:
            self.starts = (0,)
        elif d == "UL":
            self.starts = {2: tuple(range(0, 14, 2)), 4: (0, 7), 7: (0, 7)}.get(self.symbols)
            if self.starts is None:
                raise ValueError("uplink mini-slots have 2, 4, 7 or 14 symbols")
        else:
            self.starts = (0, 1, 2, 3) if mapping == "A" else tuple(range(14))
        self.t_symbol = T_SYMBOL / (scs_khz / 15)

    def _find(self, ready, mask, symbols, starts):
        s = np.ceil(ready - 1e-9).astype(int)
        wait, length = _next_start(tuple(mask.tolist()), symbols, starts)
        return s + wait[s % self.P], length[s % self.P]

    def send(self, ready):
        """(time the receiver is done, its processing time) of a packet that
        is ready at ``ready`` (symbols)."""
        s, n = self._find(ready + self.n2 / 2, self.data, self.symbols, self.starts)
        h = (self.n1 + _d11(self.mapping, s, n, self.capability)) / 2
        return s + n + h, h

    def control(self, ready, mask):
        """End of the first single symbol of ``mask`` from ``ready`` on."""
        return self._find(ready, mask, 1, tuple(range(14)))[0] + 1


def latency_samples(direction: str = "DL", pattern: str = "FDD", scs_khz: float = 30, capability: int = 1,
                    mapping: str = "A", symbols: int = 14, special=(11, 1, 2), transmissions: int = 1,
                    grant: str = "configured", per_symbol: int = 8) -> np.ndarray:
    """Latency (s) of packets that arrive uniformly over one TDD period
    (``per_symbol`` arrivals in each symbol) and need ``transmissions``
    transmissions. ``symbols``: TTI length (2, 4, 7 or 14); ``mapping``:
    PDSCH/PUSCH mapping type; ``grant`` (uplink): ``"configured"`` or
    ``"dynamic"`` (scheduling request in the next uplink symbol, grant in
    the next downlink symbol after the network's processing, then the UE's
    preparation time)."""
    k = _Link(direction, pattern, scs_khz, capability, mapping, symbols, special)
    t0 = (np.arange(k.P * per_symbol) + 0.5) / per_symbol
    ready = t0
    if grant == "dynamic":
        if direction.upper() != "UL":
            raise ValueError("a dynamic grant applies to the uplink")
        got = k.control(k.control(t0 + k.n2 / 2, k.data) + k.n1, k.other)
        ready = got + k.n2 / 2                                        # send() adds the other half of N2
    end, h = k.send(ready)
    for _ in range(int(transmissions) - 1):
        end, h = k.send(k.control(end + h, k.other) + k.n2 / 2)
    return (end - t0) * k.t_symbol


def user_plane_latency(direction: str = "DL", pattern: str = "FDD", scs_khz: float = 30, capability: int = 1,
                       mapping: str = "A", symbols: int = 14, p: float = 0.0, special=(11, 1, 2),
                       grant: str = "configured") -> float:
    """Mean user plane latency (s) with first-transmission error rate ``p``
    (at most one retransmission, as in TR 37.910)."""
    kw = dict(direction=direction, pattern=pattern, scs_khz=scs_khz, capability=capability, mapping=mapping,
              symbols=symbols, special=special, grant=grant)
    t = float(latency_samples(**kw).mean())
    return t + p * (float(latency_samples(transmissions=2, **kw).mean()) - t) if p else t


def compare_tr37910() -> list[dict]:
    """Every value of TR 37.910 Tables 5.7.1.1.1-2 to -5 and 5.7.1.1.2-2 to
    -5 (NR user plane latency, ms) next to :func:`user_plane_latency`."""
    d = l2_tables()
    out = []
    for row in d["latency"]:
        r = dict(zip(d["latency_columns"], row))
        v = 1e3 * user_plane_latency(r["link"], r["pattern"], r["scs_khz"], r["capability"], r["mapping"],
                                     r["symbols"], r["p"])
        out.append(dict(r, propagon_ms=v))
    return out
