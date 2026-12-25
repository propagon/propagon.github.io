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
  (``tools/extract_38104_pusch_tables.py``);
* ``beam_management.json`` - SS/PBCH block resources (TS 38.211 V19.5.0), candidate block
  positions (TS 38.213 V19.5.0), L1-RSRP report mapping (TS 38.133 V20.1.0), frequency ranges
  (TS 38.104 V20.1.0), the PBCH payload interleaver (TS 38.212 V19.4.0) and the MIB fields
  (TS 38.331 V19.4.0) (``tools/extract_beam_tables.py``);
* ``link_adaptation.json`` - CQI tables, CSI reference resource, redundancy versions and N1
  (TS 38.214 V19.5.0), DCI 1_1 HARQ fields (TS 38.212 V19.4.0), K1 (TS 38.213 V19.5.0), report
  periodicities and dl-DataToUL-ACK (TS 38.331 V19.4.0) (``tools/extract_adaptation_tables.py``);
* ``link_awgn.json`` - AWGN block error curves of every MCS and CQI entry, simulated with
  this package (``tools/calibrate_awgn.py``);
* ``impairments.json`` - phase noise models (TR 38.803 V14.5.0, TR 38.808 V17.0.0), PA models
  (TR 38.803 Annex A.1), BS RF requirements and EVM windows (TS 38.104 V20.1.0) and UE RF
  requirements (TS 38.101-1 V20.1.0) (``tools/extract_impairment_tables.py``);
* ``ts36212_coding.json`` - TS 36.212 V19.3.0: LTE turbo interleaver parameters and the sub-block
  interleaver column permutations (``tools/extract_36212_tables.py``).
"""
import json
import os
from functools import cache

_DIR = os.path.join(os.path.dirname(__file__), "data")


def _load(name):
    with open(os.path.join(_DIR, name), encoding="utf-8") as f:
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


@cache
def beam_tables() -> dict:
    return _load("beam_management.json")


@cache
def adaptation_tables() -> dict:
    return _load("link_adaptation.json")


@cache
def impairment_tables() -> dict:
    return _load("impairments.json")


@cache
def lte_coding_tables() -> dict:
    return _load("ts36212_coding.json")
