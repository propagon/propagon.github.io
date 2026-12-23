"""Radio resource control messages (TS 38.331 V19.5.0): what a cell
broadcasts, how radio bearers are configured, and the messages that set up,
move, suspend and release a connection.

* :class:`NrCell`: a cell as its master information block and SIB1 describe
  it; :meth:`NrCell.mib` and :meth:`NrCell.sib1` give the bytes and
  :meth:`NrCell.read` turns them back into a cell, as a phone does;
* :class:`RadioBearer` with :func:`bearer_config`, :func:`cell_group` and
  :func:`read_bearers`: the settings of PDCP, RLC and MAC on their way to the
  phone;
* :func:`rrc_message` and :func:`read_message`: a complete message of a
  logical channel, from and to Python values.

The encoding is in :mod:`propagon.stack.asn1`; who sends what and when is in
:mod:`propagon.stack.connection`; the messages of the core network that
travel along are in :mod:`propagon.stack.nas`.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .asn1 import rrc_asn1, rrc_decode, rrc_encode
from .bearers import RadioBearer
from .drx import DrxConfig
from .latency import tdd_masks
from .mac import UeMacConfig
from .pdcp import PdcpConfig
from .random_access import PrachConfig, RaConfig, prach_for
from .rlc import RlcConfig
from .security import nia2
from .tables import l3_tables

__all__ = ["NrCell", "PagingConfig", "RadioBearer", "RlfTimers", "arfcn", "bearer_config", "cell_group", "choose",
           "enum_number", "measurement_config", "read_bearers", "read_cell_group", "read_measurements", "read_message",
           "rrc_message", "rsrp_dbm", "rsrp_index", "short_mac_i", "signalling_bearer"]


# ------------------------------------------------------------ enumerated values
_UNITS = {"ms": 1e-3, "s": 1.0, "sf": 1e-3, "rf": 1e-2, "kB": 1e3, "mB": 1e6, "kBps": 1e3, "min": 60.0}
_WORDS = {"oneEighth": 0.125, "oneFourth": 0.25, "oneHalf": 0.5, "one": 1, "two": 2, "four": 4, "eight": 8,
          "sixteen": 16, "infinity": math.inf}


def enum_number(name: str) -> float:
    """The number in the name of an enumeration value of TS 38.331: times in
    seconds (``"ms2p5"`` -> 0.0025, ``"sf10"``, ``"rf128"``), sizes in bytes
    (``"kB125"``), rates in bytes/s (``"kBps8"``), everything else as it
    stands (``"n4"``, ``"t32"``, ``"sl20"``, ``"kHz30"``, ``"infinity"``)."""
    if name in _WORDS:
        return _WORDS[name]
    m = re.match(r"([A-Za-z]*?)(-?\d+)(?:(?:p|dot)(\d+))?(?:[a-z]*)(?:-[rv]\d+)?$", name)
    if not m:
        raise ValueError(f"no number in {name!r}")
    return float(f"{m[2]}.{m[3] or 0}") * _UNITS.get(m[1], 1.0)


def choose(value: float, *path) -> str:
    """The name of the smallest value >= ``value`` of the enumeration at
    ``path`` (type name, then field names); the largest one when all are
    smaller."""
    names = rrc_asn1().enumeration(*path)
    ok = [n for n in names if enum_number(n) >= value - 1e-9 * abs(value)] if value < math.inf else [
        n for n in names if n == "infinity"]
    return min(ok, key=enum_number) if ok else max(names, key=enum_number)


def _bits(value: int, n: int) -> str:
    if not 0 <= value < 1 << n:
        raise ValueError(f"{value} does not fit in {n} bits")
    return f"{value:0{n}b}"


# ----------------------------------------------------------------------- the cell
def arfcn(frequency: float) -> int:
    """NR-ARFCN of the raster point next to a frequency in Hz (TS 38.104
    V19.6.0 Clause 5.4.2.1)."""
    f = frequency / 1e6
    for low, high, step, offset, number in l3_tables()["raster"]:
        if low <= f < high:
            return number + round((f - offset) * 1e3 / step)
    raise ValueError("the NR raster ends at 100 GHz")


def raster_frequency(number: int) -> float:
    """Frequency (Hz) of an NR-ARFCN."""
    rows = [r for r in l3_tables()["raster"] if r[4] <= number]
    if not rows:
        raise ValueError(f"{number} is not an NR-ARFCN")
    _, _, step, offset, first = max(rows, key=lambda r: r[4])
    return 1e6 * offset + 1e3 * step * (number - first)


@dataclass(frozen=True)
class PagingConfig:
    """When a cell pages (PCCH-Config, TS 38.304 V19.3.0 Clause 7.1):
    ``cycle``: default paging cycle T (s: 0.32, 0.64, 1.28 or 2.56);
    ``frames``: paging frames N per cycle as a share of T (1, 1/2, 1/4, 1/8 or
    1/16); ``offset``: PF_offset in frames; ``occasions``: Ns, paging
    occasions per paging frame (1, 2 or 4)."""
    cycle: float = 1.28
    frames: float = 1.0
    offset: int = 0
    occasions: int = 1

    def occasion(self, ue_id: int, cycle: float | None = None) -> tuple[int, int, int]:
        """(T, first paging frame, index i_s of the paging occasion in it) of
        a phone with ``ue_id`` = 5G-S-TMSI mod 1024; paging frames repeat
        every T frames. ``cycle``: a shorter cycle of the phone (s)."""
        t = round((self.cycle if cycle is None else min(cycle, self.cycle)) / 0.010)
        n = max(int(t * self.frames), 1)
        frame = (t // n * (ue_id % n) - self.offset) % t
        return t, frame, ue_id // n % self.occasions


@dataclass
class NrCell:
    """A cell and what its broadcast says about it.

    ``pci``: physical cell identity (0 to 1007); ``identity``: 36-bit cell
    identity, which begins with the 32 bits of its base station; ``fc``:
    carrier frequency (Hz); ``prbs`` / ``scs_khz``: width of the carrier;
    ``pattern`` / ``special``: ``"FDD"`` or a TDD pattern, as in
    :class:`propagon.stack.ProtocolBench`; ``band``: operating band (None: the
    first one of TS 38.104 that holds ``fc``); ``plmn``: country and network
    code; ``area``: tracking area code; ``beams``: SS/PBCH blocks;
    ``access``: :class:`RaConfig` (None: one PRACH occasion every 5 ms, 56
    preambles for everybody and 8 for handovers); ``paging``:
    :class:`PagingConfig`; ``timers``: T300, T301, T310, T311 and T319 (s) and
    the counters N310 and N311; ``barring``: (factor, time in s) of unified
    access control for data, or None; ``ssb_power_dbm``: power per resource
    element; ``min_level_dbm``: lowest RSRP to camp on the cell;
    ``ssb_period`` (s)."""
    pci: int = 1
    identity: int = 0x10
    fc: float = 3.5e9
    prbs: int = 273
    scs_khz: float = 30
    pattern: str = "DDDSU"
    special: tuple = (11, 1, 2)
    band: int | None = None
    plmn: str = "00101"
    area: int = 1
    beams: int = 1
    access: RaConfig | None = None
    paging: PagingConfig = field(default_factory=PagingConfig)
    timers: dict = field(default_factory=lambda: dict(t300=1.0, t301=0.4, t310=1.0, n310=1, t311=3.0, n311=1, t319=1.0))
    barring: tuple | None = None
    ssb_power_dbm: int = 18
    min_level_dbm: int = -120
    ssb_period: float = 0.020

    def __post_init__(self):
        f = self.fc / 1e6
        if self.band is None:
            fdd = self.pattern.upper() == "FDD"
            of = [int(b) for b, (mode, _, dl) in l3_tables()["bands"].items() if dl[0] <= f <= dl[1]
                  and (mode == "FDD") == fdd]
            if not of:
                raise ValueError(f"no {'FDD' if fdd else 'TDD'} band of TS 38.104 holds {f:g} MHz; give band=")
            self.band = of[-1] if 78 not in of else 78
        if self.access is None:
            fdd = self.pattern.upper() == "FDD"
            ul = None if fdd else tdd_masks(self.pattern, self.special)[1]
            self.access = RaConfig(prach_for(ul, self.scs_khz, fr2=self.fc > 24e9), preambles=56)

    @property
    def station(self) -> int:
        """Identity of the base station (gNB) to which the cell belongs."""
        return self.identity >> 4

    @property
    def ssb_scs(self) -> str:
        return "kHz120" if self.fc > 24e9 else "kHz15" if self.scs_khz == 15 else "kHz30"

    @property
    def point_a(self) -> int:
        """NR-ARFCN of the lowest subcarrier of the carrier."""
        return arfcn(self.fc - 6 * self.prbs * self.scs_khz * 1e3)

    @property
    def arfcn_dl(self) -> int:
        """NR-ARFCN of the SS/PBCH block, here in the middle of the carrier;
        it goes into the keys of a handover."""
        return arfcn(self.fc)

    def rnti(self, name: str) -> int:
        """Value of a fixed RNTI, for example ``"P-RNTI"``."""
        return l3_tables()["rnti"][name]

    # -- pieces of the messages ------------------------------------------------
    def _tdd(self) -> dict | None:
        """tdd-UL-DL-ConfigurationCommon: one pattern, or two when an uplink
        part is followed by downlink slots before the period ends."""
        if self.pattern.upper() == "FDD":
            return None
        s = {"DUDU": "DU"}.get(self.pattern.upper(), self.pattern.upper())
        m = re.fullmatch(r"(D*)(S?)(U*)(?:(D*)(S?)(U*))?", s)
        if not m:
            raise ValueError(f"the TDD pattern {self.pattern} cannot be written in a system information block")
        out = dict([("referenceSubcarrierSpacing", f"kHz{self.scs_khz:g}")])
        for k in (1, 2):
            d, sp, u = m.groups()[3 * k - 3:3 * k]
            n = len(d + sp + u)
            if not n:
                break
            ms = n * 15 / self.scs_khz
            name = next(iter([x for x in rrc_asn1().enumeration("TDD-UL-DL-Pattern", "dl-UL-TransmissionPeriodicity")
                              if abs(enum_number(x) - ms * 1e-3) < 1e-9]), None)
            extra = {}
            if name is None:
                name = "ms5"                                           # the added value counts
                extra = {"dl-UL-TransmissionPeriodicity-v1530": f"ms{ms:g}"}
            out[f"pattern{k}"] = {"dl-UL-TransmissionPeriodicity": name, "nrofDownlinkSlots": len(d),
                                  "nrofDownlinkSymbols": self.special[0] if sp else 0, "nrofUplinkSlots": len(u),
                                  "nrofUplinkSymbols": self.special[2] if sp else 0, **extra}
        return out

    @staticmethod
    def _read_tdd(v: dict | None) -> tuple[str, tuple]:
        if v is None:
            return "FDD", (11, 1, 2)
        scs = enum_number(v["referenceSubcarrierSpacing"])
        out, special = "", (11, 1, 2)
        for k in (1, 2):
            p = v.get(f"pattern{k}")
            if p is None:
                break
            ms = 1e3 * enum_number(p.get("dl-UL-TransmissionPeriodicity-v1530", p["dl-UL-TransmissionPeriodicity"]))
            n = round(ms * scs / 15)
            d, u = p["nrofDownlinkSlots"], p["nrofUplinkSlots"]
            if n > d + u:
                a, b = p["nrofDownlinkSymbols"], p["nrofUplinkSymbols"]
                special = (a, 14 - a - b, b)
            out += "D" * d + "S" * (n - d - u) + "U" * u
        return out, special

    def _rach(self) -> dict:
        a, long = self.access, self.access.prach.long
        out = {"rach-ConfigGeneric": {
            "prach-ConfigurationIndex": a.prach.index,
            "msg1-FDM": choose(a.prach.fdm, "RACH-ConfigGeneric", "msg1-FDM"),
            "msg1-FrequencyStart": 0, "zeroCorrelationZoneConfig": 0,
            "preambleReceivedTargetPower": round(a.target_power_dbm),
            "preambleTransMax": choose(a.max_transmissions, "RACH-ConfigGeneric", "preambleTransMax"),
            "powerRampingStep": choose(a.ramping_db, "RACH-ConfigGeneric", "powerRampingStep"),
            "ra-ResponseWindow": choose(a.window, "RACH-ConfigGeneric", "ra-ResponseWindow")},
            "ssb-perRACH-OccasionAndCB-PreamblesPerSSB": {"one": choose(
                a.preambles, "RACH-ConfigCommon", "ssb-perRACH-OccasionAndCB-PreamblesPerSSB", "one")},
            "ra-ContentionResolutionTimer": choose(a.contention_timer, "RACH-ConfigCommon",
                                                   "ra-ContentionResolutionTimer"),
            "prach-RootSequenceIndex": {"l839": self.pci % 838} if long else {"l139": self.pci % 138},
            "restrictedSetConfig": "unrestrictedSet"}
        if not long:
            out["msg1-SubcarrierSpacing"] = f"kHz{a.prach.scs_khz:g}"
        return out

    def _read_rach(self, v: dict, table: str) -> RaConfig:
        g = v["rach-ConfigGeneric"]
        scs = enum_number(v["msg1-SubcarrierSpacing"]) if "msg1-SubcarrierSpacing" in v else min(self.scs_khz, 30)
        n = v["ssb-perRACH-OccasionAndCB-PreamblesPerSSB"]["one"]
        return RaConfig(PrachConfig(g["prach-ConfigurationIndex"], table, scs, int(enum_number(g["msg1-FDM"]))),
                        int(enum_number(n)), float(g["preambleReceivedTargetPower"]),
                        enum_number(g["powerRampingStep"]), int(enum_number(g["preambleTransMax"])),
                        int(enum_number(g["ra-ResponseWindow"])),
                        enum_number(v["ra-ContentionResolutionTimer"]))

    def _bwp(self) -> dict:
        n = self.prbs                                                  # resource indication value for all blocks from 0
        riv = 275 * (n - 1) if n - 1 <= 137 else 275 * (275 - n + 1) + 274
        return {"locationAndBandwidth": riv, "subcarrierSpacing": f"kHz{self.scs_khz:g}"}

    def _carrier(self) -> list:
        return [{"offsetToCarrier": 0, "subcarrierSpacing": f"kHz{self.scs_khz:g}", "carrierBandwidth": self.prbs}]

    def _downlink_bwp(self) -> dict:
        return {"genericParameters": self._bwp(), "pdcch-ConfigCommon": {"setup": {
            "controlResourceSetZero": 10, "searchSpaceZero": 0,
            "commonSearchSpaceList": [{
                "searchSpaceId": 1, "controlResourceSetId": 0, "monitoringSlotPeriodicityAndOffset": {"sl1": None},
                "monitoringSymbolsWithinSlot": "10000000000000",
                "nrofCandidates": {f"aggregationLevel{k}": n for k, n in
                                   ((1, "n0"), (2, "n0"), (4, "n4"), (8, "n2"), (16, "n1"))},
                "searchSpaceType": {"common": {"dci-Format0-0-AndFormat1-0": {}}}}],
            "searchSpaceSIB1": 0, "searchSpaceOtherSystemInformation": 1, "pagingSearchSpace": 1, "ra-SearchSpace": 1}}}

    def _uplink_bwp(self) -> dict:
        return {"genericParameters": self._bwp(), "rach-ConfigCommon": {"setup": self._rach()}}

    def _timers(self) -> dict:
        return {k: choose(v, "UE-TimersAndConstants", k) for k, v in self.timers.items()}

    # -- what is broadcast ----------------------------------------------------
    def mib(self, sfn: int = 0) -> bytes:
        """The master information block (BCCH-BCH-Message) of frame ``sfn``."""
        return rrc_encode("BCCH-BCH-Message", {"message": {"mib": {
            "systemFrameNumber": _bits(sfn % 1024 >> 4, 6),
            "subCarrierSpacingCommon": "scs15or60" if self.scs_khz in (15, 60) else "scs30or120",
            "ssb-SubcarrierOffset": 0, "dmrs-TypeA-Position": "pos2",
            "pdcch-ConfigSIB1": {"controlResourceSetZero": 10, "searchSpaceZero": 0}, "cellBarred": "notBarred",
            "intraFreqReselection": "allowed", "spare": "0"}}})

    def sib1(self) -> bytes:
        """System information block 1 (BCCH-DL-SCH-Message)."""
        p, tdd = self.paging, self._tdd()
        share = {1: "oneT", 2: "halfT", 4: "quarterT", 8: "oneEighthT", 16: "oneSixteenthT"}[round(1 / p.frames)]
        mcc, mnc = self.plmn[:3], self.plmn[3:]
        serving = {
            "downlinkConfigCommon": {
                "frequencyInfoDL": {"frequencyBandList": [{"freqBandIndicatorNR": self.band}], "offsetToPointA": 0,
                                    "scs-SpecificCarrierList": self._carrier()},
                "initialDownlinkBWP": self._downlink_bwp(), "bcch-Config": {"modificationPeriodCoeff": "n4"},
                "pcch-Config": {"defaultPagingCycle": choose(p.cycle, "PagingCycle"),
                                "nAndPagingFrameOffset": {share: None if share == "oneT" else p.offset},
                                "ns": {1: "one", 2: "two", 4: "four"}[p.occasions]}},
            "uplinkConfigCommon": {
                "frequencyInfoUL": {"scs-SpecificCarrierList": self._carrier()},
                "initialUplinkBWP": self._uplink_bwp(), "timeAlignmentTimerCommon": "infinity"},
            "ssb-PositionsInBurst": {"inOneGroup": "1" * min(self.beams, 8) + "0" * (8 - min(self.beams, 8))},
            "ssb-PeriodicityServingCell": choose(self.ssb_period, "ServingCellConfigCommonSIB",
                                                 "ssb-PeriodicityServingCell"),
            "ss-PBCH-BlockPower": int(self.ssb_power_dbm)}
        if self.beams > 8:
            serving["ssb-PositionsInBurst"]["groupPresence"] = f"{'1' * (self.beams // 8):0<8}"
        if tdd:
            serving["tdd-UL-DL-ConfigurationCommon"] = tdd
        v = {"cellSelectionInfo": {"q-RxLevMin": round(self.min_level_dbm / 2)},
             "cellAccessRelatedInfo": {"plmn-IdentityInfoList": [{
                 "plmn-IdentityList": [{"mcc": [int(c) for c in mcc], "mnc": [int(c) for c in mnc]}],
                 "trackingAreaCode": _bits(self.area, 24), "cellIdentity": _bits(self.identity, 36),
                 "cellReservedForOperatorUse": "notReserved"}]},
             "servingCellConfigCommon": serving, "ue-TimersAndConstants": self._timers()}
        if self.barring:
            f, t = self.barring
            v["uac-BarringInfo"] = {
                "uac-BarringForCommon": [{"accessCategory": 7, "uac-barringInfoSetIndex": 1}],
                "uac-BarringInfoSetList": [{
                    "uac-BarringFactor": f"p{100 * f:02.0f}",
                    "uac-BarringTime": choose(t, "UAC-BarringInfoSet", "uac-BarringTime"),
                    "uac-BarringForAccessIdentity": "0000000"}]}
        return rrc_encode("BCCH-DL-SCH-Message", {"message": {"c1": {"systemInformationBlockType1": v}}})

    def common(self) -> dict:
        """ServingCellConfigCommon: the cell as a handover command describes
        it to a phone that has not read its SIB1."""
        tdd = self._tdd()
        ssb = "1" * self.beams
        v = {"physCellId": self.pci,
             "downlinkConfigCommon": {
                 "frequencyInfoDL": {"absoluteFrequencySSB": self.arfcn_dl, "frequencyBandList": [self.band],
                                     "absoluteFrequencyPointA": self.point_a,
                                     "scs-SpecificCarrierList": self._carrier()},
                 "initialDownlinkBWP": self._downlink_bwp()},
             "uplinkConfigCommon": {"frequencyInfoUL": {"scs-SpecificCarrierList": self._carrier()},
                                    "initialUplinkBWP": self._uplink_bwp(), "dummy": "infinity"},
             "ssb-PositionsInBurst": ({"mediumBitmap": f"{ssb:0<8}"} if self.beams <= 8
                                      else {"longBitmap": f"{ssb:0<64}"}),
             "ssb-periodicityServingCell": choose(self.ssb_period, "ServingCellConfigCommon",
                                                  "ssb-periodicityServingCell"),
             "dmrs-TypeA-Position": "pos2", "ssbSubcarrierSpacing": self.ssb_scs,
             "ss-PBCH-BlockPower": int(self.ssb_power_dbm)}
        if tdd:
            v["tdd-UL-DL-ConfigurationCommon"] = tdd
        return v

    @classmethod
    def read(cls, sib1: bytes, pci: int, fc: float) -> "NrCell":
        """The cell a phone knows after it found the synchronisation signals
        of cell ``pci`` at ``fc`` and read SIB1."""
        v = rrc_decode("BCCH-DL-SCH-Message", sib1)["message"]["c1"]["systemInformationBlockType1"]
        s = v["servingCellConfigCommon"]
        dl, ul = s["downlinkConfigCommon"], s["uplinkConfigCommon"]
        info = v["cellAccessRelatedInfo"]["plmn-IdentityInfoList"][0]
        plmn = info["plmn-IdentityList"][0]
        pc = dl["pcch-Config"]
        (share, offset), = pc["nAndPagingFrameOffset"].items()
        t = v["ue-TimersAndConstants"]
        burst = s["ssb-PositionsInBurst"]
        f = dl["frequencyInfoDL"]
        cell = cls._from_parts(s.get("tdd-UL-DL-ConfigurationCommon"), f["scs-SpecificCarrierList"][0],
                               ul["initialUplinkBWP"], f["frequencyBandList"][0]["freqBandIndicatorNR"], fc)
        cell.pci, cell.identity = pci, int(info["cellIdentity"], 2)
        cell.plmn = "".join(map(str, plmn["mcc"] + plmn["mnc"]))
        cell.area = int(info["trackingAreaCode"], 2)
        cell.beams = burst["inOneGroup"].count("1") * burst.get("groupPresence", "1").count("1")
        cell.paging = PagingConfig(enum_number(pc["defaultPagingCycle"]),
                                   {"oneT": 1, "halfT": 1 / 2, "quarterT": 1 / 4, "oneEighthT": 1 / 8,
                                    "oneSixteenthT": 1 / 16}[share], offset or 0, int(enum_number(pc["ns"])))
        cell.timers = {k: enum_number(x) if k[0] == "t" else int(enum_number(x)) for k, x in t.items()}
        if "uac-BarringInfo" in v:
            b = v["uac-BarringInfo"]["uac-BarringInfoSetList"][0]
            cell.barring = (enum_number(b["uac-BarringFactor"]) / 100, enum_number(b["uac-BarringTime"]))
        cell.ssb_power_dbm = s["ss-PBCH-BlockPower"]
        cell.min_level_dbm = 2 * v["cellSelectionInfo"]["q-RxLevMin"]
        cell.ssb_period = enum_number(s["ssb-PeriodicityServingCell"])
        return cell

    @classmethod
    def _from_parts(cls, tdd, carrier, uplink_bwp, band, fc) -> "NrCell":
        pattern, special = cls._read_tdd(tdd)
        table = "fr2" if fc > 24e9 else "paired" if tdd is None else "unpaired"
        cell = cls(fc=fc, prbs=carrier["carrierBandwidth"], scs_khz=enum_number(carrier["subcarrierSpacing"]),
                   pattern=pattern, special=special, band=band, access=RaConfig())
        cell.access = cell._read_rach(uplink_bwp["rach-ConfigCommon"]["setup"], table)
        return cell

    @classmethod
    def read_common(cls, v: dict) -> "NrCell":
        """The target cell of a handover command (ServingCellConfigCommon);
        what only SIB1 tells stays at the defaults."""
        info = v["downlinkConfigCommon"]["frequencyInfoDL"]
        cell = cls._from_parts(v.get("tdd-UL-DL-ConfigurationCommon"), info["scs-SpecificCarrierList"][0],
                               v["uplinkConfigCommon"]["initialUplinkBWP"], info["frequencyBandList"][0],
                               raster_frequency(info["absoluteFrequencySSB"]))
        cell.pci, cell.ssb_power_dbm = v["physCellId"], v["ss-PBCH-BlockPower"]
        cell.beams = next(iter(v["ssb-PositionsInBurst"].values())).count("1")
        cell.ssb_period = enum_number(v["ssb-periodicityServingCell"])
        return cell


# ------------------------------------------------------------------- radio bearers
def signalling_bearer(identity: int) -> RadioBearer:
    """SRB1 or SRB2 with the default configuration of TS 38.331 Clause
    9.2.1."""
    d = l3_tables()["defaults"]["srb"]
    ul, dl = d["ul-AM-RLC"], d["dl-AM-RLC"]
    rlc = _read_rlc({"am": {"ul-AM-RLC": ul, "dl-AM-RLC": dl}})
    return RadioBearer("SRB", identity, int(d["logicalChannelIdentity"][identity - 1]), rlc,
                       PdcpConfig(srb=True, t_reordering=enum_number(d["PDCP-Config"]["t-Reordering"])),
                       int(d["priority"][identity - 1]), enum_number(d["prioritisedBitRate"]), 0.1,
                       int(d["logicalChannelGroup"]), sdap=False)


def _size(bits: int, of: str) -> str:
    return choose(bits, of)


def _rlc_config(c: RlcConfig) -> dict:
    if c.mode == "AM":
        up, down = "UL-AM-RLC", "DL-AM-RLC"
        n = _size(c.sn_bits, "SN-FieldLengthAM")
        return {"am": {
            "ul-AM-RLC": {"sn-FieldLength": n, "t-PollRetransmit": choose(c.t_poll_retransmit, up, "t-PollRetransmit"),
                          "pollPDU": choose(c.poll_pdu, up, "pollPDU"), "pollByte": choose(c.poll_byte, up, "pollByte"),
                          "maxRetxThreshold": choose(c.max_retx, up, "maxRetxThreshold")},
            "dl-AM-RLC": {"sn-FieldLength": n, "t-Reassembly": choose(c.t_reassembly, down, "t-Reassembly"),
                          "t-StatusProhibit": choose(c.t_status_prohibit, down, "t-StatusProhibit")}}}
    n = _size(c.sn_bits, "SN-FieldLengthUM")
    return {"um-Bi-Directional": {"ul-UM-RLC": {"sn-FieldLength": n}, "dl-UM-RLC": {
        "sn-FieldLength": n, "t-Reassembly": choose(c.t_reassembly, "DL-UM-RLC", "t-Reassembly")}}}


def _read_rlc(v: dict) -> RlcConfig:
    (mode, x), = v.items()
    if mode == "am":
        ul, dl = x["ul-AM-RLC"], x["dl-AM-RLC"]
        return RlcConfig("AM", int(enum_number(ul["sn-FieldLength"])), enum_number(dl["t-Reassembly"]),
                         enum_number(ul["t-PollRetransmit"]), enum_number(dl["t-StatusProhibit"]),
                         enum_number(ul["pollPDU"]), enum_number(ul["pollByte"]),
                         int(enum_number(ul["maxRetxThreshold"])))
    if mode != "um-Bi-Directional":
        raise ValueError(f"RLC configuration {mode} is not supported")
    dl = x["dl-UM-RLC"]
    return RlcConfig("UM", int(enum_number(dl["sn-FieldLength"])), enum_number(dl["t-Reassembly"]))


def _pdcp_config(b: RadioBearer) -> dict:
    c = b.pdcp
    n = f"len{c.sn_bits}bits"
    drb = {"discardTimer": choose(c.discard_timer, "PDCP-Config", "drb", "discardTimer"), "pdcp-SN-SizeUL": n,
           "pdcp-SN-SizeDL": n, "headerCompression": {"notUsed": None}}
    out = {"drb": drb, "t-Reordering": choose(c.t_reordering, "PDCP-Config", "t-Reordering")}
    if b.integrity:
        drb["integrityProtection"] = "enabled"
    if b.rlc.mode == "AM":
        drb["statusReportRequired"] = "true"
    if c.out_of_order:
        drb["outOfOrderDelivery"] = "true"
    if not b.ciphered:
        out["cipheringDisabled"] = "true"
    if c.discard_timer < 0.01:                                         # the extension replaces the first value
        drb["discardTimer"] = "ms10"
        out["discardTimerExt-r16"] = {"setup": choose(c.discard_timer, "PDCP-Config", "discardTimerExt-r16")}
    return out


def bearer_config(bearers, flags=None, security=None) -> dict:
    """RadioBearerConfig for a list of :class:`RadioBearer`. ``flags``:
    further fields for every bearer (``reestablishPDCP``, ``recoverPDCP``);
    ``security``: (ciphering, integrity) algorithm names."""
    out: dict = {}
    srb = [{"srb-Identity": b.identity, **(flags or {})} for b in bearers if b.kind == "SRB"]
    drb = [{"cnAssociation": {"sdap-Config": {
        "pdu-Session": b.session, "sdap-HeaderDL": "present" if b.sdap else "absent",
        "sdap-HeaderUL": "present" if b.sdap else "absent", "defaultDRB": i == 0,
        "mappedQoS-FlowsToAdd": list(b.flows)}},
        "drb-Identity": b.identity, **(flags or {}), "pdcp-Config": _pdcp_config(b)}
        for i, b in enumerate([b for b in bearers if b.kind == "DRB"])]
    if srb:
        out["srb-ToAddModList"] = srb
    if drb:
        out["drb-ToAddModList"] = drb
    if security:
        out["securityConfig"] = {"securityAlgorithmConfig": {
            "cipheringAlgorithm": security[0], "integrityProtAlgorithm": security[1]}, "keyToUse": "master"}
    return out


@dataclass
class RlfTimers:
    """Radio link failure in a connected phone (RLF-TimersAndConstants):
    ``n310`` out-of-sync indications start T310 (s), ``n311`` in-sync
    indications stop it; after a failure the phone looks for a cell for at
    most T311 (s)."""
    t310: float = 1.0
    n310: int = 1
    n311: int = 1
    t311: float = 3.0


def cell_group(bearers=(), mac: UeMacConfig | None = None, drx=None, sync: dict | None = None,
               rlf: RlfTimers | None = None, reestablish: bool = False, secondary: bool = False) -> dict:
    """CellGroupConfig: RLC and logical channel of every bearer, the MAC
    settings, ``drx`` (:class:`propagon.stack.DrxConfig`, or ``False`` to
    release it), ``sync``: reconfigurationWithSync, ``rlf`` timers;
    ``reestablish``: the RLC entities start again (reestablishRLC);
    ``secondary``: this is the group of a second base station."""
    out: dict = {"cellGroupId": int(secondary)}
    if bearers:
        rows = []
        for b in bearers:
            r = {"logicalChannelIdentity": b.lcid,
                 "servedRadioBearer": {"srb-Identity" if b.kind == "SRB" else "drb-Identity": b.identity}}
            if reestablish:
                r["reestablishRLC"] = "true"
            r["rlc-Config"] = _rlc_config(b.rlc)
            of = ("LogicalChannelConfig", "ul-SpecificParameters")
            r["mac-LogicalChannelConfig"] = {"ul-SpecificParameters": {
                "priority": b.priority, "prioritisedBitRate": choose(b.pbr, *of, "prioritisedBitRate"),
                "bucketSizeDuration": choose(b.bsd, *of, "bucketSizeDuration"),
                "logicalChannelGroup": b.group, "schedulingRequestID": 0, "logicalChannelSR-Mask": False,
                "logicalChannelSR-DelayTimerApplied": False}}
            rows.append(r)
        out["rlc-BearerToAddModList"] = rows
    if mac is not None or drx is not None:
        m: dict = {}
        if drx is not None:
            m["drx-Config"] = {"setup": drx.message()} if drx else {"release": None}
            ext = drx.extension() if drx else None
            if ext:
                m["drx-ConfigExt2-v1800"] = {"setup": ext}
        if mac is not None:
            sr = {"schedulingRequestId": 0, "sr-TransMax": choose(
                mac.sr_trans_max, "SchedulingRequestToAddMod", "sr-TransMax")}
            if mac.sr_prohibit_timer:
                sr["sr-ProhibitTimer"] = choose(mac.sr_prohibit_timer, "SchedulingRequestToAddMod", "sr-ProhibitTimer")
            m["schedulingRequestConfig"] = {"schedulingRequestToAddModList": [sr]}
            m["bsr-Config"] = {"periodicBSR-Timer": choose(mac.periodic_bsr_timer, "BSR-Config", "periodicBSR-Timer"),
                               "retxBSR-Timer": choose(mac.retx_bsr_timer, "BSR-Config", "retxBSR-Timer")}
            m["tag-Config"] = {"tag-ToAddModList": [{"tag-Id": 0, "timeAlignmentTimer": "infinity"}]}
            if mac.data_inactivity_timer < math.inf:
                m["dataInactivityTimer"] = {"setup": choose(mac.data_inactivity_timer, "DataInactivityTimer")}
        m["skipUplinkTxDynamic"] = False
        out["mac-CellGroupConfig"] = m
        if mac is not None:
            out["physicalCellGroupConfig"] = {"pdsch-HARQ-ACK-Codebook": "dynamic"}
    sp: dict = {"servCellIndex": 1} if secondary else {}
    if sync is not None:
        sp["reconfigurationWithSync"] = sync
    if rlf is not None:
        sp["rlf-TimersAndConstants"] = {"setup": {k: choose(getattr(rlf, k), "RLF-TimersAndConstants", k)
                                                  for k in ("t310", "n310", "n311", "t311")}}
    if sp:
        out["spCellConfig"] = sp
    return out


def read_cell_group(v: dict) -> dict:
    """The MAC settings in a CellGroupConfig: ``mac`` (:class:`UeMacConfig`),
    ``drx`` (:class:`propagon.stack.DrxConfig`, False when it is released),
    ``rlf`` (:class:`RlfTimers`), ``sync``; None for what is absent."""
    m, sp = v.get("mac-CellGroupConfig", {}), v.get("spCellConfig", {})
    out: dict = dict(mac=None, drx=None, rlf=None, sync=sp.get("reconfigurationWithSync"))
    if "schedulingRequestConfig" in m:
        sr, bsr = m["schedulingRequestConfig"]["schedulingRequestToAddModList"][0], m["bsr-Config"]
        out["mac"] = UeMacConfig(enum_number(bsr["periodicBSR-Timer"]), enum_number(bsr["retxBSR-Timer"]),
                                 sr_prohibit_timer=enum_number(sr.get("sr-ProhibitTimer", "ms0")),
                                 sr_trans_max=int(enum_number(sr["sr-TransMax"])),
                                 data_inactivity_timer=enum_number(m.get("dataInactivityTimer", {}).get(
                                     "setup", "infinity")))
    if "drx-Config" in m:
        d, ext = m["drx-Config"], m.get("drx-ConfigExt2-v1800", {})
        out["drx"] = DrxConfig.read(d["setup"], ext.get("setup")) if "setup" in d else False
    if "rlf-TimersAndConstants" in sp:
        r = sp["rlf-TimersAndConstants"]["setup"]
        out["rlf"] = RlfTimers(enum_number(r["t310"]), int(enum_number(r["n310"])), int(enum_number(r["n311"])),
                               enum_number(r["t311"]))
    return out


def read_channel(b: RadioBearer, r: dict) -> RadioBearer:
    """Bearer ``b`` with the RLC entity and the logical channel that an entry
    of rlc-BearerToAddModList gives it."""
    if "rlc-Config" in r:
        b.rlc = _read_rlc(r["rlc-Config"])
    if "mac-LogicalChannelConfig" in r:
        p = r["mac-LogicalChannelConfig"]["ul-SpecificParameters"]
        b.priority, b.pbr = p["priority"], enum_number(p["prioritisedBitRate"])
        b.bsd, b.group = enum_number(p["bucketSizeDuration"]), p.get("logicalChannelGroup", 0)
    b.lcid = r["logicalChannelIdentity"]
    return b


def read_bearers(config: dict | None, group: dict | None, known=()) -> list[RadioBearer]:
    """The bearers that a RadioBearerConfig and a CellGroupConfig add to the
    ``known`` ones (names); fields that are left out for a signalling bearer
    have their default values."""
    rows = {}
    for r in (group or {}).get("rlc-BearerToAddModList", []):
        for kind, i in r.get("servedRadioBearer", {}).items():
            rows[kind[:3].upper(), i] = r
    out = []
    for x in (config or {}).get("srb-ToAddModList", []):
        b = signalling_bearer(x["srb-Identity"])
        if b.name in known:
            continue
        out.append(read_channel(b, rows.get(("SRB", b.identity), {"logicalChannelIdentity": b.lcid})))
    for x in (config or {}).get("drb-ToAddModList", []):
        if ("DRB", x["drb-Identity"]) not in rows or f"DRB{x['drb-Identity']}" in known:
            continue
        p, s = x["pdcp-Config"], x["cnAssociation"]["sdap-Config"]
        d = p["drb"]
        discard = p["discardTimerExt-r16"]["setup"] if "discardTimerExt-r16" in p else d["discardTimer"]
        sdap = s["sdap-HeaderDL"] == "present"
        pdcp = PdcpConfig(int(enum_number(d["pdcp-SN-SizeDL"])), enum_number(discard), enum_number(p["t-Reordering"]),
                          "outOfOrderDelivery" in d, sdap_header=int(sdap))
        b = RadioBearer("DRB", x["drb-Identity"], 0, RlcConfig(), pdcp, flows=tuple(s["mappedQoS-FlowsToAdd"]),
                        session=s["pdu-Session"], sdap=sdap, ciphered="cipheringDisabled" not in p,
                        integrity="integrityProtection" in d)
        out.append(read_channel(b, rows["DRB", b.identity]))
    return out


_REPORTS = {"rsType": "ssb", "reportInterval": "ms240", "reportAmount": "infinity",
            "reportQuantityCell": {"rsrp": True, "rsrq": False, "sinr": False}, "maxReportCells": 4,
            "includeBeamMeasurements": False}


A2_IDENTITY = 63                                                      # measurement identity of event A2


def _event_rule(hysteresis_db: float, ttt: float) -> dict:
    return {"reportOnLeave": False, "hysteresis": round(2 * hysteresis_db),
            "timeToTrigger": choose(ttt, "TimeToTrigger"), "useAllowedCellList": False}


def _measurement_object(number: int, c: NrCell, extra: dict | None = None) -> dict:
    """The carrier of cell ``c``."""
    return {"measObjectId": number, "measObject": {"measObjectNR": {
        "ssbFrequency": c.arfcn_dl, "ssbSubcarrierSpacing": c.ssb_scs,
        "smtc1": {"periodicityAndOffset": {f"sf{1e3 * c.ssb_period:g}": 0}, "duration": "sf5"},
        "referenceSignalConfig": {"ssb-ConfigMobility": {"deriveSSB-IndexFromCell": True}},
        "quantityConfigIndex": 1, "offsetMO": {}, **(extra or {})}}}


def _filter(k: int) -> dict:
    return {"quantityConfigNR-List": [{"quantityConfigCell": {
        "ssb-FilterConfig": {"filterCoefficientRSRP": f"fc{k}"}, "csi-RS-FilterConfig": {}}}]}


def measurement_config(cell: NrCell, offset_db: float = 3.0, hysteresis_db: float = 0.0, ttt: float = 0.16,
                       filter_k: int = 4, others=(), a5_dbm: tuple = (-112.0, -108.0), offsets: dict | None = None,
                       period: float | None = None, a2_dbm: float | None = None) -> dict:
    """MeasConfig for a phone in ``cell``: report when a neighbour is
    ``offset_db`` better than the serving cell for ``ttt`` seconds (event A3
    of Clause 5.5.4.4).

    ``others``: cells on other carriers. They are reported when the serving
    cell is worse than ``a5_dbm[0]`` and one of them better than
    ``a5_dbm[1]`` (event A5 of Clause 5.5.4.6). ``offsets``: physical cell
    identity -> cell individual offset (dB, from -24 to 24), which counts as
    if that cell had a stronger signal; ``period``: all cells are reported
    this often, too (s, 0.12 to 40.96); ``a2_dbm``: report, with the
    measurement identity 63, when the serving cell is worse than this (event
    A2 of Clause 5.5.4.3).

    The carriers have the same numbers in every message: carrier k, in the
    order of frequency, is measurement object k + 1 with the measurement
    identities 2 k + 1 for its event and 2 k + 2 for periodic reports. A
    message for the next cell can therefore replace the one before."""
    carriers = {c.arfcn_dl: c for c in (*others, cell)}
    of = {}
    for pci, x in (offsets or {}).items():
        f = next((c.arfcn_dl for c in others if c.pci == pci), cell.arfcn_dl)
        of.setdefault(f, []).append({"physCellId": pci, "cellIndividualOffset": {
            "rsrpOffsetSSB": choose(x, "Q-OffsetRange")}})
    common, rule = _REPORTS, _event_rule(hysteresis_db, ttt)
    reports = [{"eventTriggered": {"eventId": {"eventA3": {"a3-Offset": {"rsrp": round(2 * offset_db)}, **rule}},
                                   **common}}]
    if len(carriers) > 1:
        reports.append({"eventTriggered": {"eventId": {"eventA5": {
            "a5-Threshold1": {"rsrp": round(a5_dbm[0]) + 156}, "a5-Threshold2": {"rsrp": round(a5_dbm[1]) + 156},
            **rule}}, **common}})
    if period:
        reports.append({"periodical": {**common, "reportInterval": choose(period, "ReportInterval"),
                                       "maxReportCells": 8, "useAllowedCellList": False}})
    if a2_dbm is not None:
        rule = {k: x for k, x in rule.items() if k != "useAllowedCellList"}
        reports.append({"eventTriggered": {"eventId": {"eventA2": {"a2-Threshold": {"rsrp": round(a2_dbm) + 156},
                                                                   **rule}}, **common}})
    objects, ids = [], []
    for k, (f, c) in enumerate(sorted(carriers.items())):
        objects.append(_measurement_object(k + 1, c, {"cellsToAddModList": of[f]} if f in of else {}))
        ids.append({"measId": 2 * k + 1, "measObjectId": k + 1, "reportConfigId": 1 if f == cell.arfcn_dl else 2})
        if period:
            ids.append({"measId": 2 * k + 2, "measObjectId": k + 1,
                        "reportConfigId": len(reports) - (a2_dbm is not None)})
        if a2_dbm is not None and f == cell.arfcn_dl:
            ids.append({"measId": A2_IDENTITY, "measObjectId": k + 1, "reportConfigId": len(reports)})
    return {"measObjectToAddModList": objects,
            "reportConfigToAddModList": [{"reportConfigId": k + 1, "reportConfig": {"reportConfigNR": {
                "reportType": r}}} for k, r in enumerate(reports)],
            "measIdToAddModList": ids, "quantityConfig": _filter(filter_k)}


def watch_config(cells, threshold_dbm: float = -108.0, hysteresis_db: float = 0.0, ttt: float = 0.16,
                 filter_k: int = 4) -> dict:
    """MeasConfig for a phone without a serving cell on the carriers of
    ``cells``: report the cells there that are better than ``threshold_dbm``
    for ``ttt`` seconds (event A4 of Clause 5.5.4.5)."""
    carriers = {c.arfcn_dl: c for c in cells}
    return {"measObjectToAddModList": [_measurement_object(k + 1, c) for k, (_, c) in enumerate(
                sorted(carriers.items()))],
            "reportConfigToAddModList": [{"reportConfigId": 1, "reportConfig": {"reportConfigNR": {"reportType": {
                "eventTriggered": {"eventId": {"eventA4": {
                    "a4-Threshold": {"rsrp": round(threshold_dbm) + 156}, **_event_rule(hysteresis_db, ttt)}},
                    **_REPORTS}}}}}],
            "measIdToAddModList": [{"measId": 2 * k + 1, "measObjectId": k + 1, "reportConfigId": 1}
                                   for k in range(len(carriers))],
            "quantityConfig": _filter(filter_k)}


def read_measurements(config: dict, before: dict | None = None) -> dict:
    """What a phone keeps of a MeasConfig, on top of what it had
    ``before`` (Clause 5.5.2), in dB, dBm and seconds: ``objects``: number ->
    ``arfcn`` and ``offsets`` (physical cell identity -> dB); ``reports``:
    number -> ``event`` (``"A2"`` to ``"A5"``, or None: periodic), its
    values, ``interval`` and ``cells``; ``ids``: measurement identity ->
    (object, report); ``filter_k``."""
    old = before or dict(objects={}, reports={}, ids={}, filter_k=4)
    out = dict(objects=dict(old["objects"]), reports=dict(old["reports"]), ids=dict(old["ids"]),
               filter_k=old["filter_k"])
    for x in config.get("measObjectToAddModList", ()):
        nr = x["measObject"]["measObjectNR"]
        have = out["objects"].get(x["measObjectId"], dict(offsets={}))["offsets"]
        out["objects"][x["measObjectId"]] = dict(arfcn=nr["ssbFrequency"], offsets={**have, **{
            c["physCellId"]: enum_number(c["cellIndividualOffset"].get("rsrpOffsetSSB", "dB0"))
            for c in nr.get("cellsToAddModList", ())}})
    for x in config.get("reportConfigToAddModList", ()):
        (kind, r), = x["reportConfig"]["reportConfigNR"]["reportType"].items()
        row = dict(event=None, interval=enum_number(r["reportInterval"]), cells=r["maxReportCells"])
        if kind == "eventTriggered":
            (name, e), = r["eventId"].items()
            row.update(event=name[5:], hysteresis=e["hysteresis"] / 2, ttt=enum_number(e["timeToTrigger"]))
            if name == "eventA3":
                row["offset"] = e["a3-Offset"]["rsrp"] / 2
            elif name in ("eventA2", "eventA4"):
                row["thresholds"] = (e[f"a{name[-1]}-Threshold"]["rsrp"] - 156,)
            else:
                row["thresholds"] = tuple(e[f"a5-Threshold{k}"]["rsrp"] - 156 for k in (1, 2))
        out["reports"][x["reportConfigId"]] = row
    for i in config.get("measIdToRemoveList", ()):
        out["ids"].pop(i, None)
    for x in config.get("measIdToAddModList", ()):
        out["ids"][x["measId"]] = (x["measObjectId"], x["reportConfigId"])
    if "quantityConfig" in config:
        f = config["quantityConfig"]["quantityConfigNR-List"][0]["quantityConfigCell"]["ssb-FilterConfig"]
        out["filter_k"] = int(f["filterCoefficientRSRP"][2:])
    return out


def rsrp_index(dbm: float) -> int:
    """The number that stands for an RSRP in a report, 0 to 126 (TS 38.133
    Table 10.1.6.1-1)."""
    return min(max(math.floor(dbm) + 157, 0), 126)


def rsrp_dbm(index: int) -> float:
    """The middle of the 1 dB range of a reported RSRP (dBm)."""
    return index - 156.5


# ------------------------------------------------------------------------ messages
def rrc_message(channel: str, name: str, value: dict | None = None, transaction: int | None = None) -> bytes:
    """A complete message: ``channel`` is ``"BCCH-BCH"``, ``"PCCH"``,
    ``"DL-CCCH"``, ``"UL-CCCH"``, ``"UL-CCCH1"``, ``"DL-DCCH"``,
    ``"UL-DCCH"`` or, from device to device, ``"SCCH"``; ``name`` the field
    of the message there, for example
    ``"rrcSetupRequest"``; ``value`` its information elements;
    ``transaction``: the transaction identifier (0 to 3) of messages that have
    one."""
    a = rrc_asn1()
    top = a.member(channel + "-Message", "message", "c1", name)
    fields = [m[0] for m in a.types[top][1]] if isinstance(top, str) else []
    if "criticalExtensions" in fields:
        inner = rrc_asn1().types[a.member(top, "criticalExtensions")][1] if isinstance(
            a.member(top, "criticalExtensions"), str) else a.member(top, "criticalExtensions")[1]
        value = value or {}
        value = {"criticalExtensions": {inner[0][0]: {name: value} if inner[0][0] == "c1" else value}}
        if transaction is not None:
            value[fields[0]] = transaction
    elif len(fields) == 1 and name != "paging":
        value = {fields[0]: value or {}}
    return rrc_encode(channel + "-Message", {"message": {"c1": {name: value or {}}}})


def read_message(channel: str, data: bytes) -> tuple[str, dict, int | None]:
    """(name, information elements, transaction identifier or None) of a
    message; the inverse of :func:`rrc_message`."""
    (name, v), = rrc_decode(channel + "-Message", data)["message"]["c1"].items()
    transaction = v.get("rrc-TransactionIdentifier", v.get("rrc-TransactionIdentifier-r16"))
    if "criticalExtensions" in v:
        (kind, v), = v["criticalExtensions"].items()
        v = v[name] if kind == "c1" else v
    elif len(v) == 1 and name in v:
        v = v[name]
    return name, v, transaction


def short_mac_i(key_int: bytes, pci: int, c_rnti: int, identity: int, resume: bool = False) -> str:
    """The 16 bits that prove who asks to go on with a connection in another
    cell (shortMAC-I of Clause 5.3.7.4, or resumeMAC-I of Clause 5.3.13.3):
    the end of the message authentication code over the physical identity
    ``pci`` of the old cell, the C-RNTI there and the ``identity`` of the new
    cell, with the integrity key of the old connection."""
    text = rrc_encode("VarResumeMAC-Input" if resume else "VarShortMAC-Input", {
        "sourcePhysCellId": pci, "targetCellIdentity": _bits(identity, 36), "source-c-RNTI": c_rnti})
    mac = nia2(key_int, 0xFFFFFFFF, 31, 1, text)                       # COUNT, BEARER and DIRECTION are all ones
    return _bits(int.from_bytes(mac[-2:], "big"), 16)
