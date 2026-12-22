"""Random access of 5G NR: how a phone without uplink resources reaches a
cell.

* :class:`PrachConfig` and :class:`PrachOccasions`: when preambles may be
  sent (random access configurations of TS 38.211 V19.6.0 Clause 6.3.3.2,
  validity in TDD and the mapping of beams to occasions of TS 38.213
  V19.6.0 Clause 8.1);
* :func:`encode_rar` / :func:`decode_rar`: the random access response, byte
  for byte (TS 38.321 V19.5.0 Clauses 6.1.5, 6.2.2 and 6.2.3, uplink grant
  of TS 38.213 Table 8.2-1);
* :class:`RandomAccess`: the procedure in the phone, contention based and
  contention free (TS 38.321 Clause 5.1).

The many-user study is in :mod:`propagon.stack.rach_load`. Not implemented:
the two-step procedure, msg1 repetition, supplementary uplink and subcarrier
spacings of 480 and 960 kHz.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass, field, replace

import numpy as np

from ..system.abstraction import mcs_table, tbs
from .tables import l3_tables

__all__ = ["PrachConfig", "Occasion", "PrachOccasions", "prach_for", "RarGrant", "Rar", "encode_rar", "decode_rar",
           "msg3_offsets", "RaConfig", "RandomAccess", "ra_rnti"]

_FRAME = 0.010
_PATTERN = 16                                                         # frames after which everything repeats


# ------------------------------------------------------------- when and where
def ra_rnti(s_id: int, t_id: int, f_id: int = 0, ul_carrier_id: int = 0) -> int:
    """RA-RNTI of a PRACH occasion (TS 38.321 Clause 5.1.3): first symbol
    ``s_id`` (0 to 13), first slot ``t_id`` in the system frame (0 to 79),
    frequency index ``f_id`` (0 to 7)."""
    return 1 + s_id + 14 * t_id + 14 * 80 * f_id + 14 * 80 * 8 * ul_carrier_id


@dataclass(frozen=True)
class PrachConfig:
    """A random access configuration. ``index``: prach-ConfigurationIndex;
    ``table``: ``"paired"`` (FDD, FR1), ``"unpaired"`` (TDD, FR1) or
    ``"fr2"``, which select Table 6.3.3.2-2, -3 or -4 of TS 38.211;
    ``scs_khz``: subcarrier spacing of the short preamble formats
    (msg1-SubcarrierSpacing: 15 or 30 in FR1, 60 or 120 in FR2; the long
    formats 0 to 3 have their own); ``fdm``: occasions side by side in
    frequency (msg1-FDM: 1, 2, 4 or 8)."""
    index: int = 162
    table: str = "unpaired"
    scs_khz: float = 30
    fdm: int = 1

    def __post_init__(self):
        rows = l3_tables()["prach"].get(self.table)
        if rows is None:
            raise ValueError("table is 'paired', 'unpaired' or 'fr2'")
        if not 0 <= self.index < len(rows):
            raise ValueError(f"the table has the configurations 0 to {len(rows) - 1}")
        if self.scs_khz not in ((60, 120) if self.table == "fr2" else (15, 30)):
            raise ValueError("msg1-SubcarrierSpacing is 15 or 30 kHz in FR1 and 60 or 120 kHz in FR2")
        if self.fdm not in (1, 2, 4, 8):
            raise ValueError("msg1-FDM is 1, 2, 4 or 8")

    @property
    def row(self) -> dict:
        """The table row: ``format``, ``x`` and ``y`` (frames with n mod x in
        y), ``subframes`` (60 kHz slots in FR2), ``start`` symbol, PRACH
        ``slots`` per subframe, occasions ``per_slot``, ``duration`` in
        symbols (0 for the long formats)."""
        t = l3_tables()
        return dict(zip(t["prach_columns"], t["prach"][self.table][self.index]))

    @property
    def format(self) -> str:
        return self.row["format"]

    @property
    def long(self) -> bool:
        """Long preambles (839 symbols of 1.25 or 5 kHz)."""
        return self.format in l3_tables()["prach_formats"]

    @property
    def duration(self) -> float:
        """Length of one preamble with its cyclic prefix (s)."""
        if self.long:
            _, _, n_u, n_cp = l3_tables()["prach_formats"][self.format]
            return (n_u + n_cp) / 30.72e6
        return self.row["duration"] * 1e-3 / (self.scs_khz / 15) / 14

    def delta_preamble_db(self) -> float:
        """DELTA_PREAMBLE of TS 38.321 Tables 7.3-1 and 7.3-2 (dB)."""
        a, b = l3_tables()["delta_preamble"][self.format.split("/")[0]]
        return a + b * math.log2(self.scs_khz / 15)

    def frame(self, sfn: int) -> list:
        """The occasions of system frame ``sfn`` (:class:`Occasion`, times
        from the start of the frame), before the TDD check."""
        r, out = self.row, []
        if sfn % r["x"] not in r["y"]:
            return out
        mu = 0 if self.long else round(math.log2(self.scs_khz / 15))
        unit = 0.25e-3 if self.table == "fr2" else 1e-3               # the table counts 60 kHz slots or subframes
        per_unit = 2 ** mu // (4 if self.table == "fr2" else 1)       # PRACH slots in that time
        symbol = 1e-3 / 2 ** mu / 14
        slots = [0]
        if self.scs_khz in (30, 120) and not self.long:
            slots = [1] if r["slots"] == 1 else [0, 1]
        for sf in r["subframes"]:
            for ns in slots:
                for k in range(r["per_slot"] or 1):
                    n = r["start"] + k * r["duration"] + 14 * ns
                    t = sf * unit + n * symbol
                    out += [Occasion(t, t + self.duration, n % 14, sf * per_unit + n // 14, f) for f in range(self.fdm)]
        return out


@dataclass(frozen=True)
class Occasion:
    """A PRACH occasion: ``start`` and ``end`` (s), first symbol ``s_id``,
    slot in the frame ``t_id``, frequency index ``f_id`` and the beams
    (``ssb``: SS/PBCH block indexes) it serves."""
    start: float
    end: float
    s_id: int
    t_id: int
    f_id: int = 0
    ssb: tuple = (0,)

    @property
    def rnti(self) -> int:
        return ra_rnti(self.s_id, self.t_id, self.f_id)


class PrachOccasions:
    """The valid PRACH occasions of a cell in time order.

    ``ul`` and ``symbol_s``: mask of the uplink symbols of a TDD period
    (:func:`propagon.stack.tdd_masks`) and the length of its symbols; an
    occasion outside them is not valid. ``n_ssb``: beams of the cell;
    ``ssb_per_occasion`` (1/8 to 16): ssb-perRACH-Occasion. A phone uses the
    occasions of its beam."""

    def __init__(self, config: PrachConfig, ul=None, symbol_s: float | None = None, n_ssb: int = 1,
                 ssb_per_occasion: float = 1):
        self.config, self.n_ssb = config, int(n_ssb)
        every = [[replace(o, start=o.start + n * _FRAME, end=o.end + n * _FRAME) for o in config.frame(n)]
                 for n in range(_PATTERN)]
        if ul is not None:
            ul = np.asarray(ul, bool)
            every = [[o for o in f if self._inside(o, ul, symbol_s)] for f in every]
        if not any(every):
            raise ValueError("no PRACH occasion of this configuration lies in the uplink symbols of the TDD pattern")
        # beams: each association period (a multiple of the configuration period) maps every beam at least once
        period = config.row["x"]
        while True:
            groups = [[o for f in every[k:k + period] for o in f] for k in range(0, _PATTERN, period)]
            need = max(math.ceil(self.n_ssb / ssb_per_occasion), 1)
            if min(len(g) for g in groups) >= need:
                break
            if period == _PATTERN:
                raise ValueError(f"{self.n_ssb} beams need {need} occasions in 160 ms")
            period *= 2
        self.list: list[Occasion] = []
        for g in groups:
            for k, o in enumerate(g[:len(g) // need * need]):
                if ssb_per_occasion >= 1:
                    a = int(k % need * ssb_per_occasion)
                    ssb = tuple(i for i in range(a, a + int(ssb_per_occasion)) if i < self.n_ssb)
                else:
                    ssb = (int(k % need * ssb_per_occasion),)
                if ssb:
                    self.list.append(replace(o, ssb=ssb))
        self.list.sort(key=lambda o: (o.start, o.f_id))
        self.period = _PATTERN * _FRAME
        self._of = {s: [o for o in self.list if s in o.ssb] for s in range(self.n_ssb)}
        self._starts = {s: [o.start for o in v] for s, v in self._of.items()}

    @staticmethod
    def _inside(o: Occasion, ul, symbol_s) -> bool:
        a, b = math.floor(o.start / symbol_s + 1e-6), math.ceil(o.end / symbol_s - 1e-6)
        return all(ul[k % len(ul)] for k in range(a, b))

    def next(self, t: float, ssb: int = 0) -> list:
        """The occasions (one per frequency index) of beam ``ssb`` that start
        first at time ``t`` or later."""
        occ, starts = self._of[ssb], self._starts[ssb]
        n = math.floor(t / self.period + 1e-9)
        i = bisect_left(starts, t - n * self.period - 1e-9)
        if i == len(occ):
            n, i = n + 1, 0
        shift, out = n * self.period, []
        for o in occ[i:]:
            if o.start > starts[i] + 1e-9:
                break
            out.append(replace(o, start=o.start + shift, end=o.end + shift))
        return out


def prach_for(ul=None, scs_khz: float = 30, every_s: float = 0.005, fr2: bool = False,
              formats=("B4", "C2", "A3", "A2", "A1")) -> PrachConfig:
    """The first random access configuration of the 3GPP table with one of
    the ``formats`` (in that order) and one starting time per ``every_s`` in
    the uplink symbols ``ul`` of a TDD period (None: paired spectrum, where
    format 0 is taken). ``scs_khz``: subcarrier spacing of the cell."""
    table = "paired" if ul is None and not fr2 else "fr2" if fr2 else "unpaired"
    prach_scs = min(max(scs_khz, 60), 120) if fr2 else min(scs_khz, 30)
    want = max(round(_FRAME / every_s), 1)
    for f in ("0",) if table == "paired" else formats:
        for i, r in enumerate(l3_tables()["prach"][table]):
            if r[0] != f or r[1] != 1 or (r[6] or 1) != 1:
                continue
            c = PrachConfig(i, table, prach_scs)
            try:
                o = PrachOccasions(c, ul, 1e-3 / (scs_khz / 15) / 14)
            except ValueError:
                continue
            if len(o.list) == want * _PATTERN:
                return c
    raise ValueError("no configuration fits; give a PrachConfig")


# -------------------------------------------------------- random access response
@dataclass
class RarGrant:
    """Uplink grant of a random access response (TS 38.213 Table 8.2-1,
    licensed spectrum): hopping flag, frequency allocation (14 bits), row of
    the time allocation table (4 bits), MCS index (4 bits), TPC command
    (3 bits: -6 dB to 8 dB in steps of 2 dB) and CSI request."""
    hopping: int = 0
    frequency: int = 0
    time: int = 0
    mcs: int = 0
    tpc: int = 3
    csi: int = 0

    _BITS = (("hopping", 1), ("frequency", 14), ("time", 4), ("mcs", 4), ("tpc", 3), ("csi", 1))

    def pack(self) -> int:
        v = 0
        for name, n in self._BITS:
            x = getattr(self, name)
            if not 0 <= x < 1 << n:
                raise ValueError(f"{name} has {n} bits")
            v = v << n | x
        return v

    @classmethod
    def unpack(cls, v: int) -> "RarGrant":
        out, pos = {}, 27
        for name, n in cls._BITS:
            pos -= n
            out[name] = v >> pos & ((1 << n) - 1)
        return cls(**out)

    @classmethod
    def for_bytes(cls, n_bytes: int, prbs: int, time: int = 0, mcs: int = 0, start: int = 0) -> "RarGrant":
        """The smallest grant for ``n_bytes`` in a bandwidth part of ``prbs``
        resource blocks, from block ``start`` on (type 1 allocation, at most
        half of the blocks and one); a higher MCS than ``mcs`` only when
        this is not enough."""
        for m in range(mcs, 16):
            for n in range(1, min(prbs // 2 + 1, prbs - start, ((1 << 14) - 1 - start) // prbs + 1) + 1):
                g = cls(frequency=prbs * (n - 1) + start, time=time, mcs=m)
                if g.bytes(prbs) >= n_bytes:
                    return g
        raise ValueError(f"no grant of a random access response holds {n_bytes} bytes")

    def bytes(self, prbs: int) -> int:
        """Transport block size of Msg3 in bytes: a whole slot with three
        DM-RS symbols (the default before a phone has a configuration)."""
        m = mcs_table(1)[self.mcs]
        return tbs(m.qm, m.rate, self.frequency // prbs + 1, 14, 36) // 8


@dataclass
class Rar:
    """One response: ``preamble`` index (RAPID), timing advance command
    ``ta`` (12 bits), ``grant`` and temporary C-RNTI ``tc_rnti``."""
    preamble: int
    ta: int = 0
    grant: RarGrant = field(default_factory=RarGrant)
    tc_rnti: int = 0


def encode_rar(responses, backoff: int | None = None, size: int | None = None) -> bytes:
    """MAC PDU of a random access response: an optional backoff indicator
    (index into Table 7.2-1), then one subPDU per :class:`Rar`, padded to
    ``size`` bytes."""
    parts = [] if backoff is None else [(backoff & 15, b"")]
    for r in responses:
        body = (r.ta & 0xFFF) << 43 | r.grant.pack() << 16 | r.tc_rnti
        parts.append((0x40 | r.preamble, body.to_bytes(7, "big")))
    if not parts:
        raise ValueError("a random access response has a backoff indicator or responses")
    out = b"".join(bytes([h | (0x80 if i + 1 < len(parts) else 0)]) + b for i, (h, b) in enumerate(parts))
    if size is not None and size < len(out):
        raise ValueError(f"{len(out)} bytes do not fit in {size}")
    return out + bytes((size or len(out)) - len(out))


def decode_rar(pdu: bytes) -> tuple[list, int | None]:
    """(responses, backoff index or None) of a random access response."""
    out, backoff, pos, more = [], None, 0, True
    while more:
        if pos >= len(pdu):
            raise ValueError("truncated random access response")
        h, pos = pdu[pos], pos + 1
        more = bool(h & 0x80)
        if not h & 0x40:
            backoff = h & 15
            continue
        if pos + 7 > len(pdu):
            raise ValueError("truncated random access response")
        v, pos = int.from_bytes(pdu[pos:pos + 7], "big"), pos + 7
        out.append(Rar(h & 63, v >> 43 & 0xFFF, RarGrant.unpack(v >> 16 & ((1 << 27) - 1)), v & 0xFFFF))
    return out, backoff


def msg3_offsets(scs_khz: float) -> list:
    """(row, slots from the response to Msg3) of the default PUSCH time
    allocations that fill a slot: K2 + Delta of TS 38.214 Tables 6.1.2.1.1-2,
    -4 and -5. ``row`` is the value of the grant's time field."""
    t = l3_tables()
    mu = str(round(math.log2(scs_khz / 15)))
    if mu not in t["pusch_j"]:
        raise ValueError(f"no default allocation at {scs_khz:g} kHz")
    return [(i, t["pusch_j"][mu] + k + t["msg3_delta"][mu])
            for i, (_, k, start, length) in enumerate(t["pusch_default"]) if (start, length) == (0, 14)]


# ------------------------------------------------------------------ the procedure
@dataclass
class RaConfig:
    """Parameters of the procedure (names of RACH-ConfigCommon). ``prach``;
    ``preambles``: contention-based preambles per occasion and beam;
    ``target_power_dbm``: preambleReceivedTargetPower; ``ramping_db``:
    powerRampingStep; ``max_transmissions``: preambleTransMax; ``window``:
    ra-ResponseWindow (slots); ``contention_timer``:
    ra-ContentionResolutionTimer (s)."""
    prach: PrachConfig = field(default_factory=PrachConfig)
    preambles: int = 64
    target_power_dbm: float = -104.0
    ramping_db: float = 2.0
    max_transmissions: int = 10
    window: int = 20
    contention_timer: float = 0.064


class RandomAccess:
    """One random access procedure of a phone (TS 38.321 Clause 5.1).

    ``slot_s``: slot length of the cell; ``preamble``: a dedicated preamble
    makes it contention free. The caller moves it through its states:

    * ``"select"``: a preamble may go out in an occasion from time
      ``ready`` on: :meth:`transmit`;
    * ``"response"``: waits for a response until ``deadline``:
      :meth:`response`;
    * ``"msg3"``: has a grant; :meth:`msg3_sent` starts the contention
      resolution timer;
    * ``"contention"``: until ``deadline``: :meth:`resolved` or
      :meth:`collided`;
    * ``"done"``.

    :meth:`tick` lets the timers act. After ``max_transmissions`` preambles
    ``problem`` is set once and the procedure goes on, as in the standard:
    RRC decides what happens."""

    def __init__(self, config: RaConfig, slot_s: float, now: float = 0.0, rng=None, preamble: int | None = None):
        self.cfg, self.slot_s, self.dedicated = config, slot_s, preamble
        self.rng = np.random.default_rng(rng)
        self.started = now
        self.state = "select"
        self.ready = now
        self.deadline = math.inf
        self.counter = 1                                              # PREAMBLE_TRANSMISSION_COUNTER
        self.ramping = 1                                              # PREAMBLE_POWER_RAMPING_COUNTER
        self.backoff = 0.0                                            # PREAMBLE_BACKOFF (s)
        self.preamble: int | None = None
        self.occasion: Occasion | None = None
        self.beam: int | None = None
        self.tc_rnti: int | None = None
        self.grant: RarGrant | None = None
        self.problem = False
        self.sent = 0

    def transmit(self, occasions, beam: int = 0) -> tuple[Occasion, int]:
        """Send a preamble in one of ``occasions`` (equal start, chosen at
        random as Clause 5.1.2 asks); returns (occasion, preamble index)."""
        if self.state != "select":
            raise ValueError(f"no preamble can be sent in state {self.state!r}")
        o = occasions[int(self.rng.integers(len(occasions)))] if len(occasions) > 1 else occasions[0]
        if self.sent and beam == self.beam:
            self.ramping += 1
        self.beam, self.occasion = beam, o
        self.preamble = int(self.rng.integers(self.cfg.preambles)) if self.dedicated is None else self.dedicated
        self.sent += 1
        self.state = "response"
        # the window opens with the first control channel at least a symbol after the preamble
        first = math.ceil((o.end + self.slot_s / 14) / self.slot_s - 1e-6)
        self.window = (first * self.slot_s, (first + self.cfg.window) * self.slot_s)
        self.deadline = self.window[1]
        return o, self.preamble

    def target_power_dbm(self) -> float:
        """PREAMBLE_RECEIVED_TARGET_POWER of the last preamble (dBm)."""
        return self.cfg.target_power_dbm + self.cfg.prach.delta_preamble_db() + (self.ramping - 1) * self.cfg.ramping_db

    def response(self, pdu: bytes, rnti: int, now: float) -> Rar | None:
        """A random access response with RA-RNTI ``rnti``; returns the part
        meant for this phone, or None."""
        if self.state != "response" or rnti != self.occasion.rnti or now > self.deadline + 1e-9:
            return None
        responses, bi = decode_rar(pdu)
        self.backoff = 0.0 if bi is None else l3_tables()["backoff_ms"][bi] * 1e-3
        mine = next((r for r in responses if r.preamble == self.preamble), None)
        if mine is None:
            return None
        self.grant, self.deadline = mine.grant, math.inf
        if self.dedicated is not None:
            self.state = "done"
        else:
            self.tc_rnti, self.state = mine.tc_rnti, "msg3"
        return mine

    def msg3_sent(self, end: float):
        """Msg3 (or a retransmission of it) ended at ``end``: the contention
        resolution timer starts again."""
        self.state, self.deadline = "contention", end + self.cfg.contention_timer

    def resolved(self):
        """Msg4 carried this phone's identity, or its C-RNTI got a grant."""
        self.state, self.deadline = "done", math.inf

    def collided(self, now: float):
        """Msg4 was for another phone that used the same preamble."""
        self._again(now)

    def tick(self, now: float):
        if self.state in ("response", "contention") and now >= self.deadline - 1e-9:
            self._again(now)

    def _again(self, now: float):
        self.tc_rnti, self.grant, self.deadline = None, None, math.inf
        self.counter += 1
        if self.counter == self.cfg.max_transmissions + 1:
            self.problem = True
        self.state = "select"
        self.ready = now + (self.rng.uniform(0.0, self.backoff) if self.dedicated is None else 0.0)
