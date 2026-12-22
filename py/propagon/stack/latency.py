"""User plane latency of a single packet and control plane latency of a
connection that is resumed, analytically: the evaluation of TR 37.910
V19.0.0 Clause 5.7 for the IMT-2020 submission, for any TDD pattern,
numerology, UE capability and mini-slot length.

User plane: a packet that arrives at a random time waits for the transmitter (half of
the PUSCH preparation time N2, TS 38.214), for the next start of a
transmission time interval (TTI) that fits in symbols of the right
direction, for the TTI itself and for the receiver (half of the PDSCH
processing time N1). With probability ``p`` the first transmission fails:
feedback (or, in the uplink, a new grant) takes one symbol of the other
direction after the receiver's processing time, and the packet is sent
again. The uplink is grant free, as in the TR; ``grant="dynamic"`` adds a
scheduling request and a grant first (not part of the TR).

Control plane: the time from the start of a preamble to the first uplink
data of a phone that was in RRC_INACTIVE, with a preamble possible in every
uplink slot. :class:`~propagon.stack.ProtocolBench` and
:class:`~propagon.stack.DriveTest` run the same procedure message by message
with a real random access configuration.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .tables import l2_tables, l3_tables

__all__ = ["processing_symbols", "tdd_masks", "user_plane_latency", "latency_samples", "compare_tr37910",
           "control_plane_latency", "compare_tr37910_control"]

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


def control_plane_latency(pattern: str = "FDD", scs_khz: float = 30, capability: int = 1, mapping: str = "A",
                          symbols: int = 14, prach_symbols: int | None = 2, special=(11, 1, 2),
                          network: float = 3e-3, phone: float = 7e-3, any_slot: bool = False) -> float:
    """Mean time (s) from RRC_INACTIVE to uplink data, with the steps of
    TR 37.910 Table 5.7.2.1-1: preamble (``prach_symbols``, None: 1 ms),
    N2 symbols until the response, response, N1 + N2 symbols + 0.5 ms until
    RRCResumeRequest (TS 38.213 Clause 8.3), request, ``network`` seconds of
    processing, RRCResume, ``phone`` seconds of processing. The response,
    the request and RRCResume take ``symbols`` symbols each and start where
    ``mapping`` allows; nothing crosses the end of a slot.

    The mean is over the symbols of the uplink slots in which a preamble can
    start. With ``any_slot`` the procedure starts in any slot and first waits
    for an uplink slot."""
    if mapping not in ("A", "B"):
        raise ValueError("mapping is 'A' or 'B'")
    dl, ul = tdd_masks(pattern, special)
    P, k = len(dl), int(round(scs_khz / 15))
    ms = 14 * k                                                       # symbols; all symbols of a slot equally long here
    if prach_symbols is None:
        n, every = ms, ms                                             # aligned with the subframe
    else:
        n, every = int(prach_symbols), 1
    start = np.array([s for s in range(0, math.lcm(P, every), every) if (n > 14 or s % 14 + n <= 14)
                      and ul[np.arange(s - s % 14, s - s % 14 + 14 * -(-n // 14)) % P].all()], int)
    if not len(start):
        raise ValueError("this preamble does not fit in the uplink of the pattern")

    def send(ready, mask, starts):
        s = np.ceil(ready - 1e-9).astype(int)
        wait, length = _next_start(tuple(mask.tolist()), int(symbols), (0,) if symbols == 14 else starts)
        return s + wait[s % P] + length[s % P]

    down, up = ((0, 1, 2, 3), (0,)) if mapping == "A" else (tuple(range(14)),) * 2
    n2 = processing_symbols(scs_khz, 1)[1]
    n1 = l3_tables()["n1_additional"][str(int(round(math.log2(k))))]
    t = send(start + n + processing_symbols(scs_khz, capability)[1], dl, down)
    t = send(t + n1 + n2 + 0.5 * ms, ul, up)
    t = send(t + 1e3 * network * ms, dl, down) + 1e3 * phone * ms
    waiting = 0.0
    if any_slot:
        fits = np.unique(start // 14)
        N = math.lcm(P, every) // 14
        waiting = 14 * np.mean([((fits - s) % N).min() for s in range(N)])
    return float(((t - start).mean() + waiting) * 1e-3 / ms)


def compare_tr37910_control() -> list[dict]:
    """Every value of TR 37.910 Tables 5.7.2.1-2 to -5 (NR control plane
    latency, ms) next to :func:`control_plane_latency`. The table for DDDSU
    only fits when the wait for the uplink slot counts, the others only when
    it does not."""
    d = l3_tables()
    out = []
    for row in d["control_latency"]:
        r = dict(zip(d["control_latency_columns"], row))
        v = 1e3 * control_plane_latency(r["pattern"], r["scs_khz"], r["capability"], r["mapping"], r["symbols"],
                                        r["prach_symbols"] or None, any_slot=r["pattern"] == "DDDSU")
        out.append(dict(r, propagon_ms=v))
    return out
