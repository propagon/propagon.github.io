"""Bundled 3GPP tables of Propagon Link, loaded on first use.

* ``ts38212_coding.json`` - TS 38.212 V19.4.0: polar sequence and interleavers, LDPC lifting
  sizes and base graphs, Reed-Muller basis, n_PRB,LBRM (``tools/extract_38212_tables.py``);
* ``ts38214_mcs.json`` - TS 38.214 V19.5.0: MCS index tables and the TBS table
  (``tools/extract_38214_tables.py``);
* ``ts38211_rs.json`` - TS 38.211 V19.5.0 reference-signal tables (low-PAPR phases, DM-RS,
  PT-RS, CSI-RS, SRS) and the TS 38.214 V19.5.0 DM-RS / PT-RS power ratios
  (``tools/extract_38211_rs_tables.py``);
* ``ts38214_csi.json`` - TS 38.214 V19.5.0 CSI tables: subband sizes, the (N1, N2) / (O1, O2)
  port layouts, Type II K^(2), enhanced Type II paramCombination and amplitudes
  (``tools/extract_38214_csi_tables.py``);
* ``ts38104_pusch.json`` - TS 38.104 V20.1.0 PUSCH requirements and fixed reference channels
  (``tools/extract_38104_pusch_tables.py``).
"""
import json
import os
from functools import cache

_DIR = os.path.join(os.path.dirname(__file__), "data")


def _load(name):
    with open(os.path.join(_DIR, name)) as f:
        return json.load(f)


@cache
def coding_tables() -> dict:
    return _load("ts38212_coding.json")


@cache
def mcs_tables() -> dict:
    return _load("ts38214_mcs.json")


@cache
def rs_tables() -> dict:
    return _load("ts38211_rs.json")
