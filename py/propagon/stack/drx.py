"""Sleep of a phone: discontinuous reception (DRX) and the battery it saves.

* :class:`DrxConfig`: the settings, to and from the RRC message DRX-Config
  of TS 38.331 V19.5.0, with the cycles of 60, 90 or 120 frames per second
  that Release 18 added for video;
* :class:`Drx`: the timers of TS 38.321 V19.5.0 Clause 5.7, which say at any
  time whether the phone listens to the control channel;
* :class:`PowerModel`: relative power of a phone in every slot, and the
  sleep depth that each gap allows (TR 38.840 V16.0.0 Clause 8.1);
* :func:`sleep_study`: one phone, its packets and its DRX settings: how long
  packets wait and what the phone consumes;
* :func:`idle_study`: a phone without a connection that wakes up for paging;
* :func:`compare_tr38840`: the calibration of TR 38.840 Clause 8.2.

Not implemented: the secondary DRX group, wake-up signals (DCP and LP-WUS)
and the timers of sidelink, multicast and satellite links.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .asn1 import rrc_asn1
from .tables import l3_tables

__all__ = ["Drx", "DrxConfig", "PowerModel", "PowerResult", "SleepResult", "compare_tr38840", "idle_study",
           "sleep_study"]

_EPS = 1e-9
_HYPER = 10240                                                        # subframes until the system frame number wraps


def _milliseconds(seconds: float) -> Fraction:
    """A cycle in ms without rounding error: 1/60 s is 50/3 ms."""
    return Fraction(seconds).limit_denominator(240_000) * 1000


def _name(ms: Fraction) -> str:
    return f"ms{ms.numerator}" if ms.denominator == 1 else f"ms{ms.numerator}over{ms.denominator}"


def _value(name: str) -> float:
    a, _, b = name[2:].partition("over")
    return float(Fraction(int(a), int(b or 1)) / 1000)


@dataclass(frozen=True)
class DrxConfig:
    """Settings of discontinuous reception in connected mode; times in
    seconds.

    ``cycle``: the long cycle, 10 ms to 10.24 s, or the length of a video
    frame such as ``1 / 60``; ``on_duration``: listening time at the start of
    a cycle; ``inactivity``: listening time after a grant or assignment for
    new data; ``start``: offset of the cycle in ms (drx-StartOffset);
    ``slot_offset``: delay of the on-duration within its subframe (s);
    ``short_cycle``: a shorter cycle to use first, for ``short_cycles`` of
    its cycles (1 to 16), or None; ``rtt_dl`` / ``rtt_ul``: symbols during
    which no retransmission is expected; ``retransmission_dl`` /
    ``retransmission_ul``: slots during which the phone then listens for
    one."""
    cycle: float = 0.160
    on_duration: float = 0.008
    inactivity: float = 0.100
    start: int = 0
    slot_offset: float = 0.0
    short_cycle: float | None = None
    short_cycles: int = 2
    rtt_dl: int = 56
    rtt_ul: int = 56
    retransmission_dl: int = 24
    retransmission_ul: int = 24

    def __post_init__(self):
        c = self.short_cycle or self.cycle
        if not 0 < self.on_duration <= c + _EPS:
            raise ValueError("the on-duration must be positive and fit in a cycle")
        if self.short_cycle and _milliseconds(self.cycle) % _milliseconds(self.short_cycle):
            raise ValueError("the long cycle must be a multiple of the short cycle")
        if not 0 <= self.start < 1e3 * self.cycle:
            raise ValueError("the start offset must lie in the cycle")

    def message(self) -> dict:
        """The values of DRX-Config. A cycle that is not a whole number of
        milliseconds also needs :meth:`extension`."""
        a, ms = rrc_asn1(), _milliseconds(self.cycle)

        def pick(value, *path):
            names = [n for n in a.enumeration("DRX-Config", *path) if abs(_value(n) - value) < 1e-7]
            if not names:
                raise ValueError(f"{path[0]} cannot be {1e3 * value:g} ms")
            return names[0]

        on = self.on_duration * 32e3
        if ms.denominator == 1:
            cycles = {m[0] for m in a.member("DRX-Config", "drx-LongCycleStartOffset")[1]}
            if _name(ms) not in cycles:
                raise ValueError(f"drx-LongCycle cannot be {float(ms):g} ms")
            long = {_name(ms): int(self.start)}
        else:
            long = {"ms10": 0}                                         # ignored next to the extension
        out = {"drx-onDurationTimer": {"subMilliSeconds": round(on)} if on < 31.5 else {
            "milliSeconds": pick(self.on_duration, "drx-onDurationTimer", "milliSeconds")},
            "drx-InactivityTimer": pick(self.inactivity, "drx-InactivityTimer"),
            "drx-HARQ-RTT-TimerDL": self.rtt_dl, "drx-HARQ-RTT-TimerUL": self.rtt_ul,
            "drx-RetransmissionTimerDL": f"sl{self.retransmission_dl}",
            "drx-RetransmissionTimerUL": f"sl{self.retransmission_ul}",
            "drx-LongCycleStartOffset": long, "drx-SlotOffset": round(self.slot_offset * 32e3)}
        if self.short_cycle and _milliseconds(self.short_cycle).denominator == 1:
            out["shortDRX"] = {"drx-ShortCycle": pick(self.short_cycle, "shortDRX", "drx-ShortCycle"),
                               "drx-ShortCycleTimer": self.short_cycles}
        return out

    def extension(self) -> dict | None:
        """The values of DRX-ConfigExt2 (Release 18) for cycles that are not
        a whole number of milliseconds, or None."""
        a, ms, short = rrc_asn1(), _milliseconds(self.cycle), _milliseconds(self.short_cycle or 0)
        out: dict = {}
        if ms.denominator > 1:
            choices = a.member("DRX-ConfigExt2-v1800", "drx-NonIntegerLongCycleStartOffset-r18")[1]
            if _name(ms) not in {m[0] for m in choices}:
                raise ValueError(f"no DRX cycle of {float(ms):g} ms")
            out["drx-NonIntegerLongCycleStartOffset-r18"] = {_name(ms): int(self.start)}
        if short.denominator > 1:
            out["shortDRX-r18"] = {"drx-NonIntegerShortCycle-r18": _name(short),
                                   "drx-ShortCycleTimer-r18": self.short_cycles}
        return out or None

    @classmethod
    def read(cls, v: dict, extension: dict | None = None) -> "DrxConfig":
        """The settings in a DRX-Config and its extension."""
        ext = extension or {}
        (cycle, start), = ext.get("drx-NonIntegerLongCycleStartOffset-r18", v["drx-LongCycleStartOffset"]).items()
        (kind, on), = v["drx-onDurationTimer"].items()
        kw: dict = {}
        if "shortDRX" in v:
            s = v["shortDRX"]
            kw = dict(short_cycle=_value(s["drx-ShortCycle"]), short_cycles=s["drx-ShortCycleTimer"])
        elif "shortDRX-r18" in ext:
            s = ext["shortDRX-r18"]
            kw = dict(short_cycle=_value(s["drx-NonIntegerShortCycle-r18"]), short_cycles=s["drx-ShortCycleTimer-r18"])
        return cls(_value(cycle), on / 32e3 if kind == "subMilliSeconds" else _value(on),
                   _value(v["drx-InactivityTimer"]), start, v["drx-SlotOffset"] / 32e3,
                   rtt_dl=v["drx-HARQ-RTT-TimerDL"], rtt_ul=v["drx-HARQ-RTT-TimerUL"],
                   retransmission_dl=int(v["drx-RetransmissionTimerDL"][2:]),
                   retransmission_ul=int(v["drx-RetransmissionTimerUL"][2:]), **kw)


class _Starts:
    """The subframes in which a cycle begins: [(SFN x 10) + subframe] modulo
    cycle = offset, counted anew when the system frame number wraps; cycles
    that are not whole milliseconds run on over the wrap."""

    def __init__(self, cycle: Fraction, offset: int):
        self.cycle, self.whole = cycle, cycle.denominator == 1
        self.offset = int(offset % cycle) if self.whole else offset
        if self.whole:
            self.cycle = int(cycle)

    def last(self, m: int) -> int:
        """The last start at or before subframe ``m``."""
        c, o = self.cycle, self.offset
        if self.whole:
            h, r = divmod(m, _HYPER)
            return h * _HYPER + r - (r - o) % c if r >= o else (h * _HYPER - 1) - (_HYPER - 1 - o) % c
        k = math.floor(Fraction(m - o) / c)
        while math.ceil(k * c) + o > m:
            k -= 1
        return math.ceil(k * c) + o

    def next(self, m: int) -> int:
        """The first start at or after subframe ``m``."""
        n = self.last(m)
        if n == m:
            return m
        c, o = self.cycle, self.offset
        if self.whole:
            h, r = divmod(m, _HYPER)
            r += (o - r) % c
            return h * _HYPER + r if r < _HYPER else (h + 1) * _HYPER + o
        return math.ceil((math.floor(Fraction(n - o) / c) + 1) * c) + o


class Drx:
    """The DRX timers of one phone. Times are seconds from the start of
    system frame 0; ``scs_khz`` sets the length of slots and symbols;
    ``since``: when the settings took effect.

    Tell it what happens (:meth:`new_transmission`, :meth:`harq`,
    :meth:`command`) and ask for the :meth:`state`. Reasons to stay awake that
    have no timer, such as a pending scheduling request, are names in the set
    ``awake``."""

    def __init__(self, config: DrxConfig, scs_khz: float = 30, since: float = 0.0):
        self.config = config
        self.slot = 1e-3 * 15 / scs_khz
        self.symbol = self.slot / 14
        self.since = since
        self.awake: set = set()
        self.inactivity_end = -math.inf
        self._stopped = -math.inf
        self._long = _Starts(_milliseconds(config.cycle), config.start)
        self._short = _Starts(_milliseconds(config.short_cycle), config.start) if config.short_cycle else None
        self._spans: list = []                                         # when the short cycle is in use
        self._windows: dict = {}                                       # retransmission timers: (start, end)

    # -- events -----------------------------------------------------------------
    def new_transmission(self, t: float) -> None:
        """A PDCCH for new data (either direction) ended at ``t``: the
        inactivity timer starts again."""
        c = self.config
        if t + c.inactivity <= self.inactivity_end:                   # a grant that is older than the last one
            return
        self.inactivity_end = e = t + c.inactivity
        if self._short:                                                # its expiry starts the short cycle
            self._spans = [s for s in self._spans if s[0] <= t and s[1] > t - c.on_duration - 1e-3]
            self._spans.append((e, e + c.short_cycles * c.short_cycle))

    def harq(self, direction: str, process: int, t: float, ok: bool = True) -> None:
        """A transport block was scheduled in HARQ ``process``. ``t``: end of
        its feedback (``"DL"``) or of the transmission itself (``"UL"``); after
        the round trip timer the phone listens for a retransmission, in the
        downlink only when decoding failed (``ok=False``)."""
        c = self.config
        dl = direction == "DL"
        a = t + (c.rtt_dl if dl else c.rtt_ul) * self.symbol
        if dl and ok:
            self._windows.pop((direction, process), None)
        else:
            n = c.retransmission_dl if dl else c.retransmission_ul
            self._windows[direction, process] = (a, a + n * self.slot)

    def acknowledged(self, process: int) -> None:
        """The network confirmed an uplink process: stop listening for its
        retransmission."""
        self._windows.pop(("UL", process), None)

    def command(self, t: float, long: bool = False) -> None:
        """A DRX command (or, with ``long``, a Long DRX command) was received
        at ``t``: go to sleep at once."""
        self._stopped = t
        self.inactivity_end = min(self.inactivity_end, t)
        self._spans = [(a, min(b, t)) for a, b in self._spans if a < t]
        if self._short and not long:
            self._spans.append((t, t + self.config.short_cycles * self.config.short_cycle))

    def reset(self, t: float) -> None:
        """MAC reset (Clause 5.12) at ``t``: stop all timers."""
        self.command(t, long=True)
        self._spans, self._windows = [], {}
        self.awake.clear()

    # -- state ------------------------------------------------------------------
    def _uses_short(self, t: float) -> bool:
        return any(a - _EPS <= t < b - _EPS for a, b in self._spans)

    def _on_end(self, t: float) -> float:
        """End of the on-duration timer that runs at ``t``, or -inf."""
        c = self.config
        m = math.floor((t - c.slot_offset) * 1e3 + 1e-6)
        out = -math.inf
        for starts, short in ((self._long, False), (self._short, True)):
            if starts is None:
                continue
            s = 1e-3 * starts.last(m)
            a = s + c.slot_offset
            if self._uses_short(s) == short and a > self._stopped and s >= self.since - _EPS:
                out = max(out, a + c.on_duration)
        return out if out > t + _EPS else -math.inf

    def _next_on(self, t: float) -> float:
        """The next start of an on-duration after ``t``."""
        o = self.config.slot_offset
        m = math.floor((max(t, self.since - 1e-3) - o) * 1e3 + 1e-6) + 1
        n = 1e-3 * self._long.next(m)                                  # also a start of the short cycle
        for a, b in self._spans:
            s = 1e-3 * self._short.next(max(m, math.ceil(a * 1e3 - 1e-6)))
            if s < b - _EPS:
                n = min(n, s)
        return n + o

    def state(self, t: float) -> tuple[bool, float]:
        """(is the phone in Active Time, that is: does it listen to the
        control channel?, time until which this holds at least when nothing
        happens)."""
        if self.awake:
            return True, math.inf
        end = max(self._on_end(t), self.inactivity_end)
        later = math.inf
        for key, (a, b) in list(self._windows.items()):
            if b <= t + _EPS:
                del self._windows[key]
            elif a <= t + _EPS:
                end = max(end, b)
            else:
                later = min(later, a)
        if end > t + _EPS:
            return True, end
        return False, min(later, self._next_on(t))

    def active(self, t: float) -> bool:
        """Does the phone listen to the control channel at ``t``?"""
        return self.state(t)[0]


# ------------------------------------------------------------------------- power
#: What a phone does in a slot, as bits of a number; 0 is sleep.
PDCCH, PDSCH, SSB, PUSCH, PUCCH = 1, 2, 4, 8, 16
_LABELS = ("deep sleep", "light sleep", "micro sleep", "PDCCH only", "PDCCH + PDSCH", "SSB", "uplink")


@dataclass
class PowerResult:
    """``power``: mean relative power (deep sleep = 1); ``share``: part of
    the time in every power state; ``gaps``: (first slot, slots, sleep type)
    of every sleep."""
    power: float
    share: dict
    gaps: tuple = field(repr=False, default=())


@dataclass
class PowerModel:
    """Relative power of a phone, slot by slot (TR 38.840 Tables 18 to 21).

    ``fr``: frequency range 1 (30 kHz, 100 MHz, 4 receive antennas) or 2
    (120 kHz, 100 MHz, 2 antennas); ``tx_dbm``: transmit power in the uplink
    (FR1). The report has values for 0 and 23 dBm; between them the power
    grows here in proportion to the transmit power in watts; ``ssb``:
    SS/PBCH blocks measured in a slot (1 or 2)."""
    fr: int = 1
    tx_dbm: float = 0.0
    ssb: int = 2

    def __post_init__(self):
        p = l3_tables()["power"]
        v = {**p["fr1"], **(p["fr2"] if self.fr == 2 else {})}
        if self.ssb == 1:
            v["ssb"] *= p["scaling"]["one_ssb"]
        if self.fr == 1:
            x = (10 ** (min(max(self.tx_dbm, 0.0), 23.0) / 10) - 1) / (10 ** 2.3 - 1)
            v["ul"] += x * (v["ul_23dbm"] - v["ul"])
        self.values = v
        s = p["scaling"]
        table = np.zeros(32)
        for f in range(1, 32):
            if f & PDSCH:                                              # with a short PUCCH or an SSB: the same
                dl = v["pdsch"] if f & PDCCH else s["pdsch_only"][self.fr - 1]
            else:
                on = [v[k] for k, bit in (("pdcch", PDCCH), ("ssb", SSB)) if f & bit]
                dl = sum(on) * (s["pdcch_and_ssb"] if len(on) == 2 else 1.0)
            ul = v["ul"] if f & PUSCH else s["short_pucch"] * v["ul"] if f & PUCCH and not f & PDSCH else 0.0
            table[f] = dl + ul
        self.table = table
        self.sleep = [(k, v[k], *p["transition"][k]) for k in ("deep", "light", "micro")]

    def evaluate(self, activity, slot_s: float = 0.5e-3) -> PowerResult:
        """Mean power of a phone. ``activity``: one number per slot, the sum
        of ``PDCCH``, ``PDSCH``, ``SSB``, ``PUSCH`` and ``PUCCH``; 0 when it
        does nothing. Every gap is spent in the sleep state that costs least
        among those whose transition fits into it."""
        a = np.asarray(activity)
        n = max(len(a), 1)
        edge = np.flatnonzero(np.diff(np.concatenate(([False], a == 0, [False]))))
        first, count = edge[::2], edge[1::2] - edge[::2]
        gap = 1e3 * slot_s * count                                     # ms
        cost = np.array([np.where((gap > t) | (t == 0), e + p * gap, np.inf) for _, p, e, t in self.sleep])
        kind = np.argmin(cost, 0) if len(gap) else np.zeros(0, int)
        energy = self.table[a[a > 0]].sum() * 1e3 * slot_s + (cost.min(0).sum() if len(gap) else 0.0)
        pdsch, up = a & PDSCH > 0, a & (PUSCH | PUCCH) > 0
        control, ssb = (a > 0) & ~pdsch & ~up, a & SSB > 0
        slots = [count[kind == k].sum() for k in range(3)]
        slots += [(control & ~ssb).sum(), pdsch.sum(), (control & ssb).sum(), (up & ~pdsch).sum()]
        names = [k for k, *_ in self.sleep]
        return PowerResult(float(energy / (n * 1e3 * slot_s)), {k: float(s / n) for k, s in zip(_LABELS, slots)},
                           tuple(zip(first.tolist(), count.tolist(), [names[k] for k in kind])))


# ----------------------------------------------------------------------- studies
@dataclass
class SleepResult(PowerResult):
    """A phone under DRX: :class:`PowerResult` with the ``activity`` of every
    slot and, per packet, ``arrival`` (s) and ``delay`` until it is received
    (s, NaN when the time ran out)."""
    activity: np.ndarray = field(repr=False, default=None)
    arrival: np.ndarray = field(repr=False, default=None)
    delay: np.ndarray = field(repr=False, default=None)
    slot_s: float = 0.5e-3


def sleep_study(config: DrxConfig | None, arrivals, duration: float, size_bytes=100_000.0, capacity: float = 868584 / 8,
                bundle: int | None = None, scs_khz: float = 30, power: PowerModel | None = None,
                sync: float | None = None) -> SleepResult:
    """One phone alone in its cell receives packets under DRX; every packet
    is decoded at once, as in the calibration of TR 38.840.

    ``config``: None keeps the phone awake; ``arrivals``: packet times (s,
    sorted); ``size_bytes``: size of all packets or one value for each;
    ``capacity``: bytes that a slot carries; ``bundle``: at most this many
    packets in a slot; ``sync``: also measure an SS/PBCH block this long (s)
    before the on-duration, once per cycle but not more often than every
    160 ms."""
    slot = 1e-3 * 15 / scs_khz
    n_slots = int(round(duration / slot))
    arrivals = np.asarray(arrivals, float)
    left = np.broadcast_to(np.asarray(size_bytes, float), arrivals.shape).tolist()
    due = np.ceil(arrivals / slot - 1e-6).astype(int).tolist() + [n_slots]     # first slot that can carry the packet
    activity, delay = np.zeros(n_slots, np.uint8), np.full(len(arrivals), np.nan)
    drx = Drx(config, scs_khz) if config else None
    n = q = 0
    end = len(arrivals)
    while n < n_slots:
        t = n * slot
        active, until = drx.state(t) if drx else (True, math.inf)
        stop = n_slots if until >= duration else min(max(math.ceil(until / slot - 1e-6), n + 1), n_slots)
        if not active:
            n = stop
        elif due[q] > n:
            stop = min(stop, due[q])
            activity[n:stop] = PDCCH
            n = stop
        else:
            room, k = capacity, 0
            while q < end and due[q] <= n and room > 0 and (bundle is None or k < bundle):
                x = min(left[q], room)
                room -= x
                left[q] -= x
                k += 1
                if left[q] <= 1e-9:
                    delay[q] = (n + 1) * slot - arrivals[q]
                    q += 1
            activity[n] = PDCCH | PDSCH
            if drx:
                drx.new_transmission(t + 2 * drx.symbol)
            n += 1
    if sync is not None and config:
        every = math.ceil(0.160 / config.cycle - 1e-9) if config.cycle < 0.160 else 1
        t, k = drx._next_on(-1e-3), 0
        while t < duration:
            m = int(round((t - sync) / slot))
            if k % every == 0 and m >= 0:
                activity[m] |= SSB
            t, k = 1e-3 * drx._long.next(int(round((t - config.slot_offset) * 1e3)) + 1) + config.slot_offset, k + 1
    r = (power or PowerModel()).evaluate(activity, slot)
    return SleepResult(r.power, r.share, r.gaps, activity, arrivals, delay, slot)


def idle_study(cycle: float = 1.28, paged: float = 0.1, sync: float = 0.010, blocks: int = 1, scs_khz: float = 30,
               power: PowerModel | None = None) -> PowerResult:
    """A phone without a connection: every paging ``cycle`` (s) it measures
    ``blocks`` SS/PBCH blocks, 20 ms apart and the last one ``sync`` seconds
    before its paging occasion, looks for a paging message and goes back to
    sleep. ``paged``: probability that there is one for its group, which costs
    a slot of data reception."""
    slot = 1e-3 * 15 / scs_khz
    n = int(round(cycle / slot))
    a = np.zeros(n, np.uint8)
    lead = int(round((sync + 0.020 * (blocks - 1)) / slot))
    if not 0 < lead < n:
        raise ValueError("the measurements must fit between two paging occasions")
    a[[int(round(0.020 * k / slot)) for k in range(blocks)]] = SSB
    a[lead] = PDCCH
    model, out = power or PowerModel(), []
    for bits in (PDCCH, PDCCH | PDSCH):
        a[lead] = bits
        out.append(model.evaluate(a, slot))
    quiet, called = out
    share = {k: (1 - paged) * v + paged * called.share[k] for k, v in quiet.share.items()}
    return PowerResult((1 - paged) * quiet.power + paged * called.power, share, quiet.gaps)


def compare_tr38840(users: int = 60, duration: float = 60.0, seed: int = 0) -> list[dict]:
    """The calibration of TR 38.840 Clause 8.2: share of the time in every
    power state for file downloads (FTP model 3, 0.1 Mbytes every 200 ms,
    DRX 160 / 100 / 8 ms) and voice (DRX 40 / 10 / 4 ms), with and without
    DRX. Per row the ``case``, the ``state``, the values of the companies
    (``low``, ``median``, ``high``, in %) and ``propagon``, from ``users``
    phones over ``duration`` seconds each."""
    from ..system.traffic import FTPModel3, VoIPTraffic
    table = l3_tables()["power"]["calibration"]
    cases = {"FTP": (FTPModel3(rate=5.0, file_bytes=1e5), DrxConfig(0.160, 0.008, 0.100), 1),
             "VoIP": (VoIPTraffic(), DrxConfig(0.040, 0.004, 0.010), 2)}
    names = {"Micro sleep": "micro sleep", "Light sleep": "light sleep", "Deep sleep": "deep sleep",
             "PDCCH only": "PDCCH only", "PDCCH+PDSCH": "PDCCH + PDSCH"}
    got = {}
    for name, (traffic, config, bundle) in cases.items():
        p = traffic.arrivals(users, duration, seed)
        for label, c in (("w/o C-DRX", None), ("w/ C-DRX", config)):
            r = [sleep_study(c, p.t[p.ue == u], duration, p.bits[p.ue == u] / 8, bundle=bundle) for u in range(users)]
            got[f"{name}, {label}"] = {k: 100 * float(np.mean([x.share[k] for x in r])) for k in names.values()}
    out = []
    for case, state, values in table:
        v = [x for x in values if x is not None]
        out.append(dict(case=case, state=state, low=min(v), median=float(np.median(v)), high=max(v), companies=len(v),
                        propagon=got[case][names[state]]))
    return out
