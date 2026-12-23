"""Direct links between devices (NR sidelink, reference point PC5): what the
devices tell each other below the radio bearers.

* :class:`ResourcePool`: the slots and sub-channels that the devices share,
  with the settings of TS 38.331; which bytes fit in a transmission, and the
  RRC message that configures the pool;
* :class:`Sci1` and :class:`Sci2`: sidelink control information in its two
  stages (TS 38.212 V20.0.0 Clauses 8.3.1.1, 8.4.1.1 and 8.4.1.2). Every
  device reads the first stage, which says what is sent and which resources
  are reserved for later; the second stage says from whom to whom;
* :func:`encode_sl_pdu` and :func:`decode_sl_pdu`: the MAC PDU of the
  sidelink shared channel (TS 38.321 V19.5.0 Clause 6.1.6);
* :meth:`ResourcePool.feedback`: where on the feedback channel (PSFCH) the
  answer to a transmission belongs (TS 38.213 V19.6.0 Clause 16.3);
* :func:`zone_id` and :func:`zone_distance`: positions as a zone of the
  world, for messages that count within a range only (TS 38.331 V19.5.0
  Clause 5.8.11);
* :func:`bearer_message`, :func:`read_bearer_message`: the PC5-RRC message
  with which a device tells another how its radio bearers are set up.

Which resources a device takes is in :mod:`propagon.stack.mode2`, the
simulation in :mod:`propagon.stack.sidelink`. Not implemented: resources
given by a base station (Mode 1), synchronization signals, positioning,
operation in unlicensed bands, and inter-UE coordination (SCI 2-C).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, lru_cache

import numpy as np

from ..link.sch import mcs, transport_block_size
from .bearers import RadioBearer
from .mac import LCID, _subheader
from .pdcp import PdcpConfig
from .rlc import RlcConfig
from .rrc import enum_number, read_message, rrc_message
from .tables import sl_tables

__all__ = ["ResourcePool", "TxSettings", "Sci1", "Sci2", "Feedback", "encode_sl_pdu", "decode_sl_pdu", "zone_id",
           "zone_distance", "sidelink_config", "read_sidelink", "bearer_message", "read_bearer_message"]

FRAME_MS = 10240                                                      # slots of a pool are counted in this time
RANGES = (20, 50, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450, 500, 700, 1000)
_TABLES = {"qam64": "qam64", "qam256": "qam256", "qam64LowSE": "qam64LowSE"}
_CASTS = ("broadcast", "groupcast", "unicast", "nack only")           # values of the cast type indicator
_FIXED = {61: 0, 62: 1}                                               # bytes of the fixed-size control elements


def _per_priority(value, priority: int):
    """The entry of a setting that is one number or one per priority."""
    return value[priority - 1] if isinstance(value, (tuple, list)) else value


@lru_cache(maxsize=None)
def _period_slots(cycle: int, period_ms: float) -> int:
    return math.ceil(cycle * Fraction(str(period_ms)) / FRAME_MS)


def _field(value: int, bits: int, name: str) -> str:
    if not 0 <= value < 1 << bits:
        raise ValueError(f"{name}: {value} does not fit in {bits} bits")
    return f"{value:0{bits}b}" if bits else ""


# ----------------------------------------------------------------------- the pool
@dataclass(frozen=True)
class Feedback:
    """A resource of the feedback channel: ``slot`` (of the pool), ``prb``
    (counted from the start of the pool) and the cyclic ``shift`` m0 of the
    pair; the answer adds 6 to it for ACK (TS 38.213 Tables 16.3-1 to -3)."""
    slot: int
    prb: int
    shift: int


@dataclass(frozen=True)
class ResourcePool:
    """A resource pool of the sidelink (SL-ResourcePool of TS 38.331).

    ``scs_khz``; ``subchannels`` of ``subchannel_prb`` resource blocks each,
    from ``first_prb`` of the carrier; ``symbols``: symbols of a slot for the
    sidelink, with the first one (a copy of the second, for the gain control
    of the receiver) and the last one (a gap); ``pscch``: (symbols, resource
    blocks) of the first control stage; ``dmrs``: numbers of symbols with
    reference signals among which a device may choose; ``tables``: MCS tables,
    ``"qam64"`` first; ``beta``: four offsets for the size of the second
    control stage (indexes of TS 38.213 Table 9.3-2) and ``scaling``, its
    largest share of the resource elements; ``overhead``: resource elements
    per block that count as lost (0, 3, 6 or 9); ``reserved_bits``: zeros at
    the end of the first control stage.

    Choice of resources: ``max_reserve``: resources that one control message
    may name (2 or 3); ``periods_ms``: times after which a reservation may
    repeat, empty when repeated reservations are not allowed; ``sensing_ms``:
    how far a device looks back (100 or 1100); ``threshold_dbm``: received
    power (RSRP) above which a reservation of another device counts, one
    number or 64 (for priority i of the other and j of the own message at
    i - 1 + 8 (j - 1)); ``percentage``: share of the candidates that must
    remain (20, 35 or 50), ``window``: smallest end of the selection window
    (1, 5, 10 or 20 ms), each one number or eight, one per priority;
    ``sensing_rs``: which reference signals are measured (``"pscch"`` or
    ``"pssch"``); ``preemption``: None, 0 (``enabled``: a more urgent message
    of another device takes a reserved resource away) or a priority level 1
    to 8 below which the other message must lie.

    Feedback: ``psfch_period``: a feedback channel in every n-th slot (0:
    none, 1, 2 or 4); ``psfch_prb``: blocks for it from the start of the pool
    (None: as many as divide evenly); ``psfch_gap``: slots from a message to
    its answer (2 or 3); ``psfch_shifts``: pairs of cyclic shifts (1, 2, 3 or
    6); ``psfch_candidates``: ``"startSubCH"`` or ``"allocSubCH"``.

    ``bitmap``: which slots belong to the pool, a string of 10 to 160 zeros
    and ones that repeats (None: all); ``busy_dbm``: received power (RSSI)
    above which a sub-channel counts as busy; ``cbr_slots`` / ``cr_slots``:
    True counts the busy ratio over 100 slots and the own share over 1000
    slots, False over 100 ms and 1000 ms; ``ranges``: sixteen communication
    ranges (m) and ``zone_m``: length of a zone, for messages that count
    within a range."""
    scs_khz: int = 30
    subchannels: int = 5
    subchannel_prb: int = 10
    first_prb: int = 0
    symbols: int = 14
    pscch: tuple = (2, 10)
    dmrs: tuple = (2, 3, 4)
    tables: tuple = ("qam64",)
    beta: tuple = (3, 7, 11, 13)
    scaling: float = 1.0
    overhead: int = 0
    reserved_bits: int = 2
    max_reserve: int = 3
    periods_ms: tuple = (0, 100)
    sensing_ms: int = 1100
    threshold_dbm: float | tuple = -128.0
    percentage: int | tuple = 20
    window: int | tuple = 1
    sensing_rs: str = "pscch"
    preemption: int | None = None
    psfch_period: int = 0
    psfch_prb: int | None = None
    psfch_gap: int = 3
    psfch_shifts: int = 6
    psfch_candidates: str = "startSubCH"
    bitmap: str | None = None
    busy_dbm: float = -94.0
    cbr_slots: bool = False
    cr_slots: bool = False
    ranges: tuple = RANGES
    zone_m: int = 20

    def __post_init__(self):
        allowed = dict(scs_khz=(15, 30, 60, 120), subchannel_prb=(10, 12, 15, 20, 25, 50, 75, 100),
                       symbols=range(7, 15), scaling=(0.5, 0.65, 0.8, 1), overhead=(0, 3, 6, 9),
                       reserved_bits=(2, 3, 4), max_reserve=(2, 3), sensing_ms=(100, 1100),
                       sensing_rs=("pscch", "pssch"), preemption=(None, *range(9)), psfch_period=(0, 1, 2, 4),
                       psfch_gap=(2, 3), psfch_shifts=(1, 2, 3, 6), psfch_candidates=("startSubCH", "allocSubCH"),
                       subchannels=range(1, 28), zone_m=(5, 10, 20, 30, 40, 50))
        for name, values in allowed.items():
            if getattr(self, name) not in values:
                raise ValueError(f"{name} can be {', '.join(str(v) for v in values)}, not {getattr(self, name)}")
        if self.pscch[0] not in (2, 3) or self.pscch[1] not in (10, 12, 15, 20, 25):
            raise ValueError("the control channel has 2 or 3 symbols and 10, 12, 15, 20 or 25 resource blocks")
        if self.pscch[1] > self.subchannel_prb:
            raise ValueError("the control channel must fit in one sub-channel")
        if self.tables[0] != "qam64" or any(t not in _TABLES for t in self.tables) or len(self.tables) > 3:
            raise ValueError('MCS tables: "qam64", then "qam256" and/or "qam64LowSE"')
        if self.bitmap is not None and (not 10 <= len(self.bitmap) <= 160 or set(self.bitmap) - {"0", "1"}):
            raise ValueError("the bitmap has 10 to 160 zeros and ones")
        if len(self.periods_ms) > 16 or any(not (0 <= p < 100 or p in range(100, 1001, 100)) for p in self.periods_ms):
            raise ValueError("up to 16 periods of 0 to 99 ms or 100, 200, ... 1000 ms")
        if self.symbols - 2 - 3 * (self.psfch_period > 0) - self.pscch[0] < 2:
            raise ValueError("no symbols are left for data")

    # -- slots -----------------------------------------------------------------
    @property
    def mu(self) -> int:
        return int(math.log2(self.scs_khz / 15))

    @property
    def slot_s(self) -> float:
        """Duration of a slot (s)."""
        return 15e-3 / self.scs_khz

    @property
    def n_prb(self) -> int:
        """Resource blocks of the pool."""
        return self.subchannels * self.subchannel_prb

    def slots(self) -> np.ndarray:
        """The slots of 10240 ms that belong to the pool (TS 38.214 V19.5.0
        Clause 8): all, or those where the repeated bitmap has a one after the
        slots that do not fill a whole bitmap are taken out."""
        n = FRAME_MS << self.mu
        if self.bitmap is None:
            return np.arange(n)
        size = len(self.bitmap)
        out = n % size
        keep = np.ones(n, bool)
        if out:
            keep[[m * n // out for m in range(out)]] = False
        left = np.flatnonzero(keep)
        return left[np.array([c == "1" for c in self.bitmap])[np.arange(len(left)) % size]]

    @cached_property
    def slots_per_cycle(self) -> int:
        """Slots of the pool in 10240 ms, T'max."""
        return FRAME_MS << self.mu if self.bitmap is None else len(self.slots())

    def period_slots(self, period_ms: float) -> int:
        """A reservation period in slots of the pool, P' (Clause 8.1.7)."""
        return _period_slots(self.slots_per_cycle, period_ms)

    # -- sizes -----------------------------------------------------------------
    def frequency_bits(self) -> int:
        """Bits of the frequency resource assignment in SCI 1-A."""
        n = self.subchannels
        return math.ceil(math.log2(n * (n + 1) / 2 if self.max_reserve == 2 else n * (n + 1) * (2 * n + 1) / 6))

    @property
    def sci1_bits(self) -> int:
        """Size of the first control stage without its CRC of 24 bits."""
        period = math.ceil(math.log2(len(self.periods_ms))) if self.periods_ms else 0
        return (3 + self.frequency_bits() + (5 if self.max_reserve == 2 else 9) + period + math.ceil(math.log2(len(
            self.dmrs))) + 2 + 2 + 1 + 5 + len(self.tables) - 1 + (self.psfch_period in (2, 4)) + self.reserved_bits)

    @property
    def sci1_coded(self) -> int:
        """Coded bits of the first control stage: QPSK on three quarters of
        its resource elements, the rest are reference signals."""
        return self.pscch[0] * self.pscch[1] * 9 * 2

    def has_psfch(self, slot: int) -> bool:
        """Whether slot ``slot`` of the pool ends with a feedback channel."""
        return self.psfch_period > 0 and slot % self.psfch_period == 0

    def _symbols(self, psfch: bool) -> int:
        return self.symbols - 2 - (3 if psfch else 0)

    def sci2_symbols(self, index: int, length: int, table: str = "qam64", bits: int = 35, beta: int = 0,
                     psfch: bool | None = None) -> int:
        """Resource elements of the second control stage with ``bits`` bits
        (TS 38.212 Clause 8.4.4 with gamma = 0) next to data with MCS
        ``index`` on ``length`` sub-channels."""
        psfch = self.psfch_period == 1 if psfch is None else psfch
        _, rate = mcs(index, table)
        prb, (n, width) = length * self.subchannel_prb, self.pscch
        room = 12 * (prb * self._symbols(psfch) - n * width)
        want = (bits + 24) * Fraction(str(sl_tables()["beta_offset"][self.beta[beta]])) / (2 * rate)
        return min(math.ceil(want), math.ceil(Fraction(str(self.scaling)) * room))

    def block_bytes(self, index: int, length: int, table: str = "qam64", bits: int = 35, beta: int = 0,
                    psfch: bool | None = None) -> int:
        """Transport block size (bytes) with MCS ``index`` on ``length``
        sub-channels (TS 38.214 Clause 8.1.3.2). ``bits``: size of the second
        control stage (35 or 48); ``psfch``: the PSFCH overhead indication of
        the control message, which stays the same for all attempts of a
        block."""
        psfch = self.psfch_period == 1 if psfch is None else psfch
        qm, rate = mcs(index, table)
        rs = sl_tables()["dmrs_re"][",".join(str(d) for d in sorted(self.dmrs))]
        prb = length * self.subchannel_prb
        n_re = ((12 * self._symbols(psfch) - self.overhead - rs) * prb - 12 * self.pscch[0] * self.pscch[1]
                - self.sci2_symbols(index, length, table, bits, beta, psfch))
        return transport_block_size(qm, rate, n_re=n_re) // 8 if n_re > 0 else 0

    def data_re(self, index: int, length: int, psfch: bool, dmrs: int, table: str = "qam64", bits: int = 35,
                beta: int = 0) -> int:
        """Resource elements that carry the transport block in a slot:
        ``psfch`` says whether this slot has a feedback channel, ``dmrs`` how
        many symbols have reference signals (fewer in a short slot, TS 38.211
        V19.6.0 Table 8.4.1.1.2-1)."""
        n = self._symbols(psfch)
        dmrs = min(dmrs, 4 if n + 1 >= 11 else 3 if n + 1 >= 9 else 2)
        prb = length * self.subchannel_prb
        return ((12 * n - 6 * dmrs) * prb - 12 * self.pscch[0] * self.pscch[1]
                - self.sci2_symbols(index, length, table, bits, beta, psfch))

    # -- feedback --------------------------------------------------------------
    @property
    def psfch_blocks(self) -> int:
        """Resource blocks of the feedback channel, a multiple of sub-channels
        times period."""
        unit = self.subchannels * max(self.psfch_period, 1)
        n = (self.n_prb if self.psfch_prb is None else min(self.psfch_prb, self.n_prb)) // unit * unit
        if n == 0:
            raise ValueError(f"the feedback channel needs at least {unit} resource blocks")
        return n

    def feedback(self, slot: int, subchannel: int, length: int, source: int, member: int = 0) -> Feedback:
        """The feedback resource for a message in ``slot`` of the pool on
        ``length`` sub-channels from ``subchannel`` (TS 38.213 Clause 16.3).
        ``source``: the source identity of the control message (8 bits);
        ``member``: number of the receiver in its group when every member
        answers, otherwise 0."""
        n = self.psfch_period
        if not n:
            raise ValueError("this pool has no feedback channel")
        at = -(-(slot + self.psfch_gap) // n) * n                       # first slot with a feedback channel
        m = self.psfch_blocks // (self.subchannels * n)                 # blocks per sub-channel and slot
        # the period slots up to at - gap belong to this feedback channel
        i = slot - (at - self.psfch_gap - n + 1)
        kinds = length if self.psfch_candidates == "allocSubCH" else 1
        prbs = [(i + (subchannel + k) * n) * m + b for k in range(kinds) for b in range(m)]
        q = (source + member) % (len(prbs) * self.psfch_shifts)
        shifts = sl_tables()["shift_pairs"][str(self.psfch_shifts)]
        return Feedback(at, prbs[q % len(prbs)], shifts[q // len(prbs)])

    # -- the message -----------------------------------------------------------
    def message(self) -> dict:
        """The pool as a value of SL-ResourcePool-r16."""
        def every(value, name, unit):
            return [{"sl-Priority-r16": p, name: f"{unit}{_per_priority(value, p)}"} for p in range(1, 9)]

        th = self.threshold_dbm
        th = [self._threshold_index(x) for x in (th if isinstance(th, (tuple, list)) else [th] * 64)]
        sel = {"sl-Thres-RSRP-List-r16": th, "sl-MaxNumPerReserve-r16": f"n{self.max_reserve}",
               "sl-SensingWindow-r16": f"ms{self.sensing_ms}",
               "sl-SelectionWindowList-r16": every(self.window, "sl-SelectionWindow-r16", "n"),
               "sl-RS-ForSensing-r16": self.sensing_rs}
        if self.periods_ms:
            sel["sl-MultiReserveResource-r16"] = "enabled"
            sel["sl-ResourceReservePeriodList-r16"] = [
                {"sl-ResourceReservePeriod1-r16": f"ms{p}"} if p % 100 == 0 else {"sl-ResourceReservePeriod2-r16": p}
                for p in self.periods_ms]
        out = {
            "sl-PSCCH-Config-r16": {"setup": {
                "sl-TimeResourcePSCCH-r16": f"n{self.pscch[0]}", "sl-FreqResourcePSCCH-r16": f"n{self.pscch[1]}",
                "sl-DMRS-ScrambleID-r16": 0, "sl-NumReservedBits-r16": self.reserved_bits}},
            "sl-PSSCH-Config-r16": {"setup": {
                "sl-PSSCH-DMRS-TimePatternList-r16": list(self.dmrs), "sl-BetaOffsets2ndSCI-r16": list(self.beta),
                "sl-Scaling-r16": "f" + f"{self.scaling:g}".replace(".", "p")}},
            "sl-SubchannelSize-r16": f"n{self.subchannel_prb}", "sl-StartRB-Subchannel-r16": self.first_prb,
            "sl-NumSubchannel-r16": self.subchannels,
            "sl-ThreshS-RSSI-CBR-r16": round((self.busy_dbm + 112) / 2),
            "sl-TimeWindowSizeCBR-r16": "slot100" if self.cbr_slots else "ms100",
            "sl-TimeWindowSizeCR-r16": "slot1000" if self.cr_slots else "ms1000",
            "sl-UE-SelectedConfigRP-r16": sel,
            "sl-ZoneConfigMCR-List-r16": [
                {"sl-ZoneConfigMCR-Index-r16": i, "sl-TransRange-r16": f"m{r}",
                 "sl-ZoneConfig-r16": {"sl-ZoneLength-r16": f"m{self.zone_m}"}} for i, r in enumerate(self.ranges)],
            "sl-RB-Number-r16": self.n_prb, "sl-X-Overhead-r16": f"n{self.overhead}",
            "sl-TxPercentageList-r16": every(self.percentage, "sl-TxPercentage-r16", "p"),
            "sl-TimeResource-r16": self.bitmap or "1" * 10}
        if len(self.tables) > 1:
            out["sl-Additional-MCS-Table-r16"] = "-".join(self.tables[1:])
        if self.preemption is not None:
            out["sl-PreemptionEnable-r16"] = f"pl{self.preemption}" if self.preemption else "enabled"
        if self.psfch_period:
            n = self.psfch_blocks
            out["sl-PSFCH-Config-r16"] = {"setup": {
                "sl-PSFCH-Period-r16": f"sl{self.psfch_period}",
                "sl-PSFCH-RB-Set-r16": "1" * n + "0" * (self.n_prb - n),
                "sl-NumMuxCS-Pair-r16": f"n{self.psfch_shifts}", "sl-MinTimeGapPSFCH-r16": f"sl{self.psfch_gap}",
                "sl-PSFCH-HopID-r16": 0, "sl-PSFCH-CandidateResourceType-r16": self.psfch_candidates}}
        return out

    @staticmethod
    def _threshold_index(dbm: float) -> int:
        """Field value of a received power limit: 0 is minus infinity, 66 is
        infinity, n in between -128 + 2 (n - 1) dBm (TS 38.331,
        SL-Thres-RSRP-List)."""
        return 0 if dbm == -math.inf else 66 if dbm == math.inf else min(max(round((dbm + 128) / 2) + 1, 1), 65)

    def threshold(self, theirs: int, own: int) -> float:
        """Received power (dBm) above which a reservation with priority
        ``theirs`` counts for an own message with priority ``own``."""
        th = self.threshold_dbm
        return th[theirs - 1 + 8 * (own - 1)] if isinstance(th, (tuple, list)) else th

    @classmethod
    def read(cls, v: dict, scs_khz: int = 30, symbols: int = 14) -> "ResourcePool":
        """The pool of a value of SL-ResourcePool-r16; the subcarrier spacing
        and the symbols of a slot belong to the bandwidth part around it."""
        n = lambda d, k: int(enum_number(d[k]))  # noqa: E731
        c, d = v["sl-PSCCH-Config-r16"]["setup"], v["sl-PSSCH-Config-r16"]["setup"]
        s = v["sl-UE-SelectedConfigRP-r16"]
        periods = tuple(next(iter(p.values())) for p in s.get("sl-ResourceReservePeriodList-r16", ()))
        periods = tuple(p if isinstance(p, int) else int(p[2:]) for p in periods)
        th = tuple(-math.inf if x == 0 else math.inf if x == 66 else -130.0 + 2 * x
                   for x in s["sl-Thres-RSRP-List-r16"])

        def every(rows, name):
            x = tuple(int(enum_number(r[name])) for r in sorted(rows, key=lambda r: r["sl-Priority-r16"]))
            return x[0] if len(set(x)) == 1 else x

        zones = v["sl-ZoneConfigMCR-List-r16"]
        bitmap, pre = v["sl-TimeResource-r16"], v.get("sl-PreemptionEnable-r16")
        out = dict(
            scs_khz=scs_khz, symbols=symbols, subchannels=v["sl-NumSubchannel-r16"],
            subchannel_prb=n(v, "sl-SubchannelSize-r16"), first_prb=v["sl-StartRB-Subchannel-r16"],
            pscch=(n(c, "sl-TimeResourcePSCCH-r16"), n(c, "sl-FreqResourcePSCCH-r16")),
            reserved_bits=c["sl-NumReservedBits-r16"], dmrs=tuple(d["sl-PSSCH-DMRS-TimePatternList-r16"]),
            beta=tuple(d["sl-BetaOffsets2ndSCI-r16"]), scaling=enum_number(d["sl-Scaling-r16"]),
            overhead=n(v, "sl-X-Overhead-r16"),
            tables=("qam64", *(x for x in v.get("sl-Additional-MCS-Table-r16", "").split("-") if x)),
            max_reserve=n(s, "sl-MaxNumPerReserve-r16"), periods_ms=periods,
            sensing_ms=int(s["sl-SensingWindow-r16"][2:]),
            threshold_dbm=th[0] if len(set(th)) == 1 else th,
            percentage=every(v["sl-TxPercentageList-r16"], "sl-TxPercentage-r16"),
            window=every(s["sl-SelectionWindowList-r16"], "sl-SelectionWindow-r16"),
            sensing_rs=s["sl-RS-ForSensing-r16"],
            preemption=None if pre is None else 0 if pre == "enabled" else int(pre[2:]),
            bitmap=None if set(bitmap) == {"1"} else bitmap, busy_dbm=-112.0 + 2 * v["sl-ThreshS-RSSI-CBR-r16"],
            cbr_slots=v["sl-TimeWindowSizeCBR-r16"] == "slot100", cr_slots=v["sl-TimeWindowSizeCR-r16"] == "slot1000",
            ranges=tuple(n(z, "sl-TransRange-r16") for z in zones),
            zone_m=n(zones[0]["sl-ZoneConfig-r16"], "sl-ZoneLength-r16"))
        if "sl-PSFCH-Config-r16" in v:
            f = v["sl-PSFCH-Config-r16"]["setup"]
            out.update(psfch_period=n(f, "sl-PSFCH-Period-r16"), psfch_prb=f["sl-PSFCH-RB-Set-r16"].count("1"),
                       psfch_shifts=n(f, "sl-NumMuxCS-Pair-r16"), psfch_gap=n(f, "sl-MinTimeGapPSFCH-r16"),
                       psfch_candidates=f["sl-PSFCH-CandidateResourceType-r16"])
        return cls(**out)


# ------------------------------------------------------------- control information
def _riv(n: int, starts, length: int) -> int:
    """Frequency resource assignment of TS 38.214 Clause 8.1.5: ``starts``:
    first sub-channels of the later resources, one with ``max_reserve`` 2 and
    two with 3."""
    if len(starts) == 1:
        return starts[0] + sum(n + 1 - i for i in range(1, length))
    return starts[0] + starts[1] * (n + 1 - length) + sum((n + 1 - i) ** 2 for i in range(1, length))


def _read_riv(n: int, value: int, later: int) -> tuple[tuple, int]:
    length = 1
    while value >= (n + 1 - length) ** later:
        value -= (n + 1 - length) ** later
        length += 1
        if length > n:
            raise ValueError("the frequency assignment is not valid")
    w = n + 1 - length
    return tuple(value // w ** k % w for k in range(later)), length


@dataclass(frozen=True)
class Sci1:
    """First control stage, SCI format 1-A. ``priority``: 1 (most urgent) to
    8; ``subchannel``: first sub-channel of the message, which the receiver
    knows from where it found the control channel; ``length``: sub-channels;
    ``more``: up to two later resources of the same block, each (slots later,
    first sub-channel); ``period_ms``: all of them repeat after this time (0:
    they do not); ``mcs`` in ``table``; ``dmrs``: symbols with reference
    signals; ``second``: format of the second stage, ``"2-A"`` or ``"2-B"``;
    ``beta``: which of the four offsets sets its size; ``layers``: 1 or 2;
    ``psfch``: the block size leaves room for a feedback channel."""
    priority: int
    subchannel: int
    length: int
    more: tuple = ()
    period_ms: int = 0
    mcs: int = 0
    table: str = "qam64"
    dmrs: int = 4
    second: str = "2-A"
    beta: int = 0
    layers: int = 1
    psfch: bool = False

    def encode(self, pool: ResourcePool) -> str:
        """The bits of the message, most significant bit of a field first."""
        n, later = pool.subchannels, pool.max_reserve - 1
        if not 1 <= self.length <= n or not 0 <= self.subchannel <= n - self.length:
            raise ValueError("the message lies outside the pool")
        gaps = [t for t, _ in self.more]
        if len(gaps) > later or gaps != sorted(set(gaps)) or any(not 0 < t < 32 for t in gaps):
            raise ValueError(f"up to {later} later resources within 31 slots, in the order of time")
        starts = [s for _, s in self.more] + [0] * (later - len(self.more))
        if any(not 0 <= s <= n - self.length for s in starts):
            raise ValueError("a later resource lies outside the pool")
        if len(gaps) < 2:
            when = gaps[0] if gaps else 0
        else:
            a, b = gaps
            when = 30 * (b - a - 1) + a + 31 if b - a - 1 <= 15 else 30 * (31 - b + a) + 62 - a
        bits = (_field(self.priority - 1, 3, "priority") + _field(_riv(n, starts, self.length), pool.frequency_bits(),
                                                                  "frequency assignment")
                + _field(when, 5 if later == 1 else 9, "time assignment"))
        if pool.periods_ms:
            bits += _field(pool.periods_ms.index(self.period_ms), math.ceil(math.log2(len(pool.periods_ms))), "period")
        elif self.period_ms:
            raise ValueError("the pool does not allow repeated reservations")
        bits += _field(pool.dmrs.index(self.dmrs), math.ceil(math.log2(len(pool.dmrs))), "reference signals")
        bits += _field(("2-A", "2-B").index(self.second), 2, "second stage") + _field(self.beta, 2, "offset")
        bits += _field(self.layers - 1, 1, "layers") + _field(self.mcs, 5, "MCS")
        t = pool.tables.index(self.table)
        bits += ("", f"{t:b}", f"{t:02b}")[len(pool.tables) - 1]
        if pool.psfch_period in (2, 4):
            bits += str(int(self.psfch))
        return bits + "0" * pool.reserved_bits

    @classmethod
    def decode(cls, bits: str, subchannel: int, pool: ResourcePool) -> "Sci1":
        """The message with these bits, found in sub-channel ``subchannel``."""
        if len(bits) != pool.sci1_bits:
            raise ValueError(f"SCI 1-A of this pool has {pool.sci1_bits} bits, not {len(bits)}")
        at = 0

        def take(n):
            nonlocal at
            at += n
            return int(bits[at - n:at] or "0", 2)

        later = pool.max_reserve - 1
        priority = take(3) + 1
        starts, length = _read_riv(pool.subchannels, take(pool.frequency_bits()), later)
        when = take(5 if later == 1 else 9)
        if when < 32:
            gaps = (when,) if when else ()
        else:
            a, d = (when - 32) % 30 + 1, (when - 32) // 30             # their sum tells the two forms apart
            gaps = (a, a + d + 1) if a + d + 1 <= 31 else (31 - a, 62 - a - d)
            if not 0 < gaps[0] < gaps[1] < 32:
                raise ValueError("the time assignment is not valid")
        out = dict(priority=priority, subchannel=subchannel, length=length, more=tuple(zip(gaps, starts)))
        if pool.periods_ms:
            out["period_ms"] = pool.periods_ms[take(math.ceil(math.log2(len(pool.periods_ms))))]
        out["dmrs"] = pool.dmrs[take(math.ceil(math.log2(len(pool.dmrs))))]
        out.update(second=("2-A", "2-B", "2-C", "2-D")[take(2)], beta=take(2), layers=take(1) + 1, mcs=take(5),
                   table=pool.tables[take(len(pool.tables) - 1)])
        if pool.psfch_period in (2, 4):
            out["psfch"] = bool(take(1))
        return cls(**out)


@dataclass(frozen=True)
class Sci2:
    """Second control stage, SCI format 2-A or, with a ``zone``, 2-B.
    ``process``: HARQ process (0 to 15); ``ndi``: new data indicator, which
    flips with every new block; ``rv``: redundancy version; ``source``: last 8
    bits of the sender's Layer-2 identity; ``destination``: last 16 bits of
    the destination's; ``feedback``: the sender wants an answer on the
    feedback channel; ``cast``: ``"broadcast"``, ``"groupcast"`` (every member
    answers), ``"unicast"`` or ``"nack only"`` (a group where only those
    answer that got the control but not the data); ``csi_request``: the sender
    asks how good the channel is; ``zone`` and ``range_index``: zone of the
    sender and entry of :attr:`ResourcePool.ranges`, for groups where only
    receivers within the range answer."""
    process: int
    ndi: int
    rv: int
    source: int
    destination: int
    feedback: bool = False
    cast: str = "broadcast"
    csi_request: bool = False
    zone: int | None = None
    range_index: int = 0

    @property
    def format(self) -> str:
        return "2-A" if self.zone is None else "2-B"

    def encode(self) -> str:
        """The bits: 35 in format 2-A, 48 in format 2-B."""
        bits = (_field(self.process, 4, "HARQ process") + _field(self.ndi, 1, "new data")
                + _field(self.rv, 2, "version") + _field(self.source, 8, "source")
                + _field(self.destination, 16, "destination") + str(int(self.feedback)))
        if self.zone is None:
            return bits + _field(_CASTS.index(self.cast), 2, "cast type") + str(int(self.csi_request))
        return bits + _field(self.zone, 12, "zone") + _field(self.range_index, 4, "range")

    @classmethod
    def decode(cls, bits: str) -> "Sci2":
        if len(bits) not in (35, 48):
            raise ValueError("SCI 2-A has 35 bits and SCI 2-B 48")
        cut = [0, 4, 5, 7, 15, 31, 32]
        process, ndi, rv, source, destination, fb = (int(bits[a:b], 2) for a, b in zip(cut, cut[1:]))
        head = (process, ndi, rv, source, destination, bool(fb))
        if len(bits) == 35:
            return cls(*head, cast=_CASTS[int(bits[32:34], 2)], csi_request=bits[34] == "1")
        return cls(*head, cast="nack only", zone=int(bits[32:44], 2), range_index=int(bits[44:], 2))


# ------------------------------------------------------------------- the MAC PDU
def encode_sl_pdu(size: int, source: int, destination: int, sdus=(), ces=()) -> bytes:
    """MAC PDU of exactly ``size`` bytes: subheader with the first 16 of the
    24 bits of the sender's Layer-2 identity ``source`` and the first 8 of the
    ``destination``; the control information carries the rest. ``sdus``:
    (LCID, bytes), then ``ces``: (LCID, bytes) control elements, then
    padding."""
    out = [bytes([0]), (source >> 8 & 0xFFFF).to_bytes(2, "big"), bytes([destination >> 16 & 0xFF])]
    for lcid, s in sdus:
        out += [_subheader(lcid, len(s)), s]
    for lcid, s in ces:
        if lcid in _FIXED and len(s) != _FIXED[lcid]:
            raise ValueError(f"control element {lcid} has {_FIXED[lcid]} bytes")
        out += [_subheader(lcid, len(s), _FIXED), s]
    pdu = b"".join(out)
    left = size - len(pdu)
    if left < 0:
        raise ValueError(f"{len(pdu)} bytes do not fit in a transport block of {size}")
    return pdu + (bytes([LCID.PADDING]) + bytes(left - 1) if left else b"")


def decode_sl_pdu(pdu: bytes) -> tuple[int, int, list, list, int]:
    """(first 16 bits of the source, first 8 bits of the destination, SDUs,
    control elements, padding bytes); SDUs and control elements as (LCID,
    bytes). ValueError when the PDU is malformed."""
    if len(pdu) < 4:
        raise ValueError("a sidelink MAC PDU begins with four octets")
    if pdu[0] >> 4:
        raise ValueError(f"version {pdu[0] >> 4} of the subheader is not known")
    sdus, ces, pos, n = [], [], 4, len(pdu)
    while pos < n:
        lcid, long = pdu[pos] & 0x3F, pdu[pos] & 0x40
        if lcid == LCID.PADDING:
            break
        if lcid in _FIXED:
            size, pos = _FIXED[lcid], pos + 1
        else:
            head = 3 if long else 2
            if pos + head > n:
                raise ValueError("truncated MAC subheader")
            size, pos = int.from_bytes(pdu[pos + 1:pos + head], "big"), pos + head
        if pos + size > n:
            raise ValueError("a MAC subPDU runs past the end of the PDU")
        (sdus if lcid <= 38 or 55 <= lcid <= 58 else ces).append((lcid, pdu[pos:pos + size]))
        pos += size
    return int.from_bytes(pdu[1:3], "big"), pdu[3], sdus, ces, n - pos


# --------------------------------------------------------------------------- zones
def zone_id(x: float, y: float, length: float) -> int:
    """Zone of a position (m) when the world is cut into squares with sides of
    ``length`` m; the numbers repeat after 64 squares (TS 38.331 Clause
    5.8.11)."""
    return int(y // length) % 64 * 64 + int(x // length) % 64


def zone_distance(x, y, zone, length: float):
    """Distance (m) from a position to the centre of the nearest zone with
    number ``zone`` (TS 38.321 Clause 5.22.2.2.2); works on arrays."""
    side = 64 * length
    dx = (np.asarray(zone) % 64 + 0.5) * length - np.asarray(x)
    dy = (np.asarray(zone) // 64 + 0.5) * length - np.asarray(y)
    return np.hypot(dx - side * np.round(dx / side), dy - side * np.round(dy / side))


# -------------------------------------------------- how a device uses the pool
@dataclass(frozen=True)
class TxSettings:
    """How a device may send (SL-UE-SelectedConfig and SL-PSSCH-TxParameters
    of TS 38.331): ``mcs``: lowest and highest MCS; ``subchannels``: fewest
    and most; ``attempts``: most transmissions of a block, the first one
    included (1 to 32); ``keep``: probability that a device goes on with its
    resources when its counter ends (0, 0.2, 0.4, 0.6 or 0.8);
    ``reselect_after``: unused occasions in a row after which it gives them up
    (1 to 9, None: never); ``cbr``: upper edges of the busy levels (0 to 1),
    and ``cr_limit``: for each level the largest share of the pool that a
    device may take, or None without a limit."""
    mcs: tuple = (0, 27)
    subchannels: tuple = (1, 27)
    attempts: int = 1
    keep: float = 0.0
    reselect_after: int | None = None
    cbr: tuple = ()
    cr_limit: tuple | None = None

    def __post_init__(self):
        if not 1 <= self.attempts <= 32 or self.keep not in (0, 0.2, 0.4, 0.6, 0.8):
            raise ValueError("1 to 32 attempts; keep can be 0, 0.2, 0.4, 0.6 or 0.8")
        if self.cr_limit is not None and len(self.cr_limit) != len(self.cbr):
            raise ValueError("cr_limit needs one entry per busy level")

    def limit(self, busy: float) -> float:
        """Largest share of the pool at the busy ratio ``busy``."""
        if self.cr_limit is None:
            return math.inf
        return next((c for edge, c in zip(self.cbr, self.cr_limit) if busy <= edge), self.cr_limit[-1])

    def _parameters(self) -> dict:
        return {"sl-MinMCS-PSSCH-r16": self.mcs[0], "sl-MaxMCS-PSSCH-r16": self.mcs[1],
                "sl-MinSubChannelNumPSSCH-r16": self.subchannels[0],
                "sl-MaxSubchannelNumPSSCH-r16": self.subchannels[1],
                "sl-MaxTxTransNumPSSCH-r16": self.attempts}

    def message(self) -> dict:
        """The settings as a value of SL-UE-SelectedConfig-r16."""
        out = {"sl-PSSCH-TxConfigList-r16": [{
            "sl-ThresUE-Speed-r16": "kmph200", "sl-ParametersAboveThres-r16": self._parameters(),
            "sl-ParametersBelowThres-r16": self._parameters()}],
            "sl-ProbResourceKeep-r16": "v0" + (f"dot{round(10 * self.keep)}" if self.keep else "")}
        if self.reselect_after is not None:
            out["sl-ReselectAfter-r16"] = f"n{self.reselect_after}"
        if self.cr_limit is not None:
            out["sl-CBR-CommonTxConfigList-r16"] = {
                "sl-CBR-RangeConfigList-r16": [[round(100 * c) for c in self.cbr]],
                "sl-CBR-PSSCH-TxConfigList-r16": [{"sl-CR-Limit-r16": round(1e4 * min(c, 1)),
                                                   "sl-TxParameters-r16": self._parameters()} for c in self.cr_limit]}
        return out

    @classmethod
    def read(cls, v: dict) -> "TxSettings":
        p = v["sl-PSSCH-TxConfigList-r16"][0]["sl-ParametersBelowThres-r16"]
        c = v.get("sl-CBR-CommonTxConfigList-r16")
        after = v.get("sl-ReselectAfter-r16")
        return cls((p["sl-MinMCS-PSSCH-r16"], p["sl-MaxMCS-PSSCH-r16"]),
                   (p["sl-MinSubChannelNumPSSCH-r16"], p["sl-MaxSubchannelNumPSSCH-r16"]),
                   p["sl-MaxTxTransNumPSSCH-r16"], enum_number(v["sl-ProbResourceKeep-r16"]),
                   None if after is None else int(after[1:]),
                   *(((tuple(x / 100 for x in c["sl-CBR-RangeConfigList-r16"][0])),
                      tuple(x["sl-CR-Limit-r16"] / 1e4 for x in c["sl-CBR-PSSCH-TxConfigList-r16"])) if c else ()))


def sidelink_config(pool: ResourcePool, settings: TxSettings | None = None, arfcn: int = 0,
                    prbs: int | None = None) -> dict:
    """Value of SL-ConfigDedicatedNR-r16 with one frequency, one bandwidth
    part and one pool in which the device chooses its resources itself.
    ``arfcn``: NR-ARFCN of the lowest subcarrier; ``prbs``: width of the
    carrier (None: the pool)."""
    n = pool.first_prb + pool.n_prb if prbs is None else prbs
    riv = 275 * (n - 1) if n - 1 <= 137 else 275 * (275 - n + 1) + 274
    scs = f"kHz{pool.scs_khz}"
    return {"sl-PHY-MAC-RLC-Config-r16": {
        "sl-UE-SelectedConfig-r16": {"setup": (settings or TxSettings()).message()},
        "sl-FreqInfoToAddModList-r16": [{
            "sl-Freq-Id-r16": 1,
            "sl-SCS-SpecificCarrierList-r16": [{"offsetToCarrier": 0, "subcarrierSpacing": scs, "carrierBandwidth": n}],
            "sl-AbsoluteFrequencyPointA-r16": arfcn, "valueN-r16": 0,
            "sl-BWP-ToAddModList-r16": [{
                "sl-BWP-Id": 1, "sl-BWP-Generic-r16": {
                    "sl-BWP-r16": {"locationAndBandwidth": riv, "subcarrierSpacing": scs},
                    "sl-LengthSymbols-r16": f"sym{pool.symbols}", "sl-StartSymbol-r16": "sym0"},
                "sl-BWP-PoolConfig-r16": {
                    "sl-RxPool-r16": [pool.message()],
                    "sl-TxPoolSelectedNormal-r16": {"sl-PoolToAddModList-r16": [
                        {"sl-ResourcePoolID-r16": 1, "sl-ResourcePool-r16": pool.message()}]}}}]}]}}


def read_sidelink(v: dict) -> tuple[ResourcePool, TxSettings]:
    """Pool and settings of a value of SL-ConfigDedicatedNR-r16 as
    :func:`sidelink_config` writes it."""
    phy = v["sl-PHY-MAC-RLC-Config-r16"]
    part = phy["sl-FreqInfoToAddModList-r16"][0]["sl-BWP-ToAddModList-r16"][0]
    g = part["sl-BWP-Generic-r16"]
    row = part["sl-BWP-PoolConfig-r16"]["sl-TxPoolSelectedNormal-r16"]["sl-PoolToAddModList-r16"][0]
    pool = ResourcePool.read(row["sl-ResourcePool-r16"], int(g["sl-BWP-r16"]["subcarrierSpacing"][3:]),
                             int(g["sl-LengthSymbols-r16"][3:]))
    return pool, TxSettings.read(phy["sl-UE-SelectedConfig-r16"]["setup"])


# ------------------------------------------------- radio bearers between devices
_RLC = {("AM", True): "sl-AM-RLC-r16", ("UM", True): "sl-UM-Bi-Directional-RLC-r16",
        ("UM", False): "sl-UM-Uni-Directional-RLC-r16"}


def bearer_message(bearers, transaction: int = 0, csi_latency: int | None = None, both_ways: bool = True) -> bytes:
    """RRCReconfigurationSidelink: a device tells the other one how to
    receive its data. ``bearers``: list of :class:`RadioBearer` (data bearers
    on logical channels 4 to 19); ``both_ways``: the other device answers on
    the same bearers; ``csi_latency``: slots within which a report about the
    channel must come (3 to 160)."""
    rows = []
    for b in bearers:
        kind = _RLC[b.rlc.mode, both_ways or b.rlc.mode == "AM"]
        size = "sl-SN-FieldLengthAM-r16" if b.rlc.mode == "AM" else "sl-SN-FieldLengthUM-r16"
        rows.append({
            "slrb-PC5-ConfigIndex-r16": b.identity,
            "sl-SDAP-ConfigPC5-r16": {"sl-MappedQoS-FlowsToAddList-r16": list(b.flows),
                                      "sl-SDAP-Header-r16": "present" if b.sdap else "absent"},
            "sl-PDCP-ConfigPC5-r16": {"sl-PDCP-SN-Size-r16": f"len{b.pdcp.sn_bits}bits",
                                      **({"sl-OutOfOrderDelivery-r16": "true"} if b.pdcp.out_of_order else {})},
            "sl-RLC-ConfigPC5-r16": {kind: {size: f"size{b.rlc.sn_bits}"}},
            "sl-MAC-LogicalChannelConfigPC5-r16": {"sl-LogicalChannelIdentity-r16": b.lcid}})
    v: dict = {"slrb-ConfigToAddModList-r16": rows}
    if csi_latency is not None:
        v["sl-LatencyBoundCSI-Report-r16"] = csi_latency
    return rrc_message("SCCH", "rrcReconfigurationSidelink", v, transaction)


def read_bearer_message(message: bytes) -> tuple[list[RadioBearer], int | None, int]:
    """(bearers, ``csi_latency``, transaction identifier) of a message of
    :func:`bearer_message`. The message holds what both ends must know; the
    timers of a bearer are the choice of each device."""
    name, v, transaction = read_message("SCCH", message)
    if name != "rrcReconfigurationSidelink":
        raise ValueError(f"{name} does not set up bearers")
    out = []
    for r in v.get("slrb-ConfigToAddModList-r16", ()):
        (kind, c), = r["sl-RLC-ConfigPC5-r16"].items()
        size, = (int(enum_number(x)) for x in c.values())
        sdap, pdcp = r["sl-SDAP-ConfigPC5-r16"], r["sl-PDCP-ConfigPC5-r16"]
        lcid = r["sl-MAC-LogicalChannelConfigPC5-r16"]["sl-LogicalChannelIdentity-r16"]
        out.append(RadioBearer(
            "DRB", r["slrb-PC5-ConfigIndex-r16"], lcid, RlcConfig("AM" if kind == "sl-AM-RLC-r16" else "UM", size),
            PdcpConfig(int(enum_number(pdcp["sl-PDCP-SN-Size-r16"])),
                       out_of_order="sl-OutOfOrderDelivery-r16" in pdcp),
            flows=tuple(sdap.get("sl-MappedQoS-FlowsToAddList-r16", ())), sdap=sdap["sl-SDAP-Header-r16"] == "present"))
    return out, v.get("sl-LatencyBoundCSI-Report-r16"), transaction
