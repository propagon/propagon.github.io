"""Tables of the 3GPP documents: layer 2 (``data/l2_tables.json``, built by
``tools/extract_l2_tables.py``), connection control
(``data/l3_tables.json``, built by ``tools/extract_l3_tables.py``), direct
links between devices (``data/sl_tables.json``, built by
``tools/extract_sl_tables.py``) and servers at the edge of the network
(``data/edge_tables.json``, built by ``tools/extract_edge_tables.py``)."""
from __future__ import annotations

import json
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

__all__ = ["l2_tables", "l3_tables", "sl_tables", "edge_tables", "FiveQI", "five_qi", "pqi", "bsr_index", "bsr_value"]


@lru_cache(maxsize=1)
def l2_tables() -> dict:
    """All extracted tables, with their sources under ``"sources"``."""
    return json.loads((Path(__file__).parent / "data" / "l2_tables.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def l3_tables() -> dict:
    """The tables for random access, connection control and sleep, with their
    sources under ``"sources"``."""
    return json.loads((Path(__file__).parent / "data" / "l3_tables.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def sl_tables() -> dict:
    """The tables for direct links between devices (sidelink), with their
    sources under ``"sources"``."""
    return json.loads((Path(__file__).parent / "data" / "sl_tables.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def edge_tables() -> dict:
    """The tables for servers at the edge of the network, with their sources
    under ``"sources"``."""
    return json.loads((Path(__file__).parent / "data" / "edge_tables.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class FiveQI:
    """QoS characteristics of a standardized 5QI (TS 23.501 Table 5.7.4-1).

    ``pdb_s``: packet delay budget between the UE and the user plane function
    (s); ``per``: packet error rate; ``priority``: default priority level
    (lower is more urgent)."""
    value: int
    type: str
    priority: int
    pdb_s: float
    per: float
    max_burst_bytes: int | None
    service: str

    @property
    def gbr(self) -> bool:
        return self.type != "Non-GBR"


def _qos(rows: dict, value: int, name: str) -> FiveQI:
    if str(value) not in rows:
        raise ValueError(f"{name} {value} is not standardized; choose from {sorted(int(k) for k in rows)}")
    r = rows[str(value)]
    return FiveQI(int(value), r["type"], r["priority"], r["pdb_ms"] * 1e-3, r["per"], r["max_burst_bytes"],
                  r["service"])


@lru_cache(maxsize=None)
def five_qi(value: int) -> FiveQI:
    """The standardized 5QI ``value``."""
    return _qos(l2_tables()["five_qi"], value, "5QI")


@lru_cache(maxsize=None)
def pqi(value: int) -> FiveQI:
    """The standardized PC5 QoS identifier ``value`` of a direct link
    (TS 23.287 Table 5.4.4-1): the fields of a 5QI, where the delay budget
    counts from one device to the other and the priority goes from 1 (most
    urgent) to 8."""
    return _qos(sl_tables()["pqi"], value, "PQI")


@lru_cache(maxsize=2)
def _levels(bits: int) -> tuple:
    if bits not in (5, 8):
        raise ValueError("buffer size fields have 5 or 8 bits")
    return tuple(l2_tables()[f"bsr{bits}"][:-1])          # the last level is open


def bsr_index(n_bytes: int, bits: int = 8) -> int:
    """Buffer Size index for ``n_bytes`` (TS 38.321 Table 6.1.3.1-1 for 5
    bits, Table 6.1.3.1-2 for 8 bits)."""
    return bisect_left(_levels(bits), n_bytes)


def bsr_value(index: int, bits: int = 8) -> int:
    """Upper edge (bytes) of a Buffer Size level; the open last level gives
    the edge below it."""
    lv = _levels(bits)
    return lv[min(index, len(lv) - 1)]
