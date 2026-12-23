"""Medium access control (TS 38.321 V19.5.0): MAC PDUs with their subheaders
and control elements, logical channel prioritization, buffer status reports
and scheduling requests, and the network's view of the uplink buffers.

HARQ is part of the radio below (:class:`propagon.system.SystemSimulation`
or :class:`propagon.stack.ProtocolBench`). Random access is in
:mod:`propagon.stack.random_access`, discontinuous reception in
:mod:`propagon.stack.drx`. Configured grants, power headroom reports and
extended logical channel identities are not implemented.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .tables import bsr_index, bsr_value

__all__ = ["LogicalChannel", "LCID", "encode_mac_pdu", "decode_mac_pdu", "encode_bsr", "decode_bsr", "prioritize",
           "UeMacConfig", "UeMac", "UplinkView"]


class LCID:
    """LCID values used here (TS 38.321 Tables 6.2.1-1 and 6.2.1-2). In the
    uplink the common control channel has one value per message size."""
    SHORT_TRUNCATED_BSR, LONG_TRUNCATED_BSR, SHORT_BSR, LONG_BSR, PADDING = 59, 60, 61, 62, 63
    CCCH, CCCH_48, C_RNTI = 0, 52, 58
    LONG_DRX, DRX, TIMING_ADVANCE, CONTENTION_RESOLUTION = 59, 60, 61, 62          # downlink control elements
    DUPLICATION = 56                                                  # one octet, a bit per bearer (Clause 6.1.3.11)


# payload bytes of the fixed-size control elements a parser may meet
_FIXED_UL = {52: 6, 0: 8, 53: 2, 55: 0, 57: 2, 58: 2, 59: 1, 61: 1}
_FIXED_DL = {47: 2, 56: 1, 59: 0, 60: 0, 61: 1, 62: 6}


@dataclass(eq=False)
class LogicalChannel:
    """A logical channel: ``lcid`` 1 to 32, ``group`` (LCG 0 to 7),
    ``priority`` 1 (highest) to 16, prioritised bit rate ``pbr`` (bytes/s,
    ``inf`` allowed), bucket size duration ``bsd`` (s), and its ``rlc``
    entity (which may pull from a PDCP entity)."""
    lcid: int
    rlc: object
    group: int = 0
    priority: int = 8
    pbr: float = 0.0
    bsd: float = 0.1
    bucket: float = 0.0
    updated: float = 0.0

    def volume(self, now: float) -> int:
        """Bytes waiting in RLC and PDCP."""
        src = self.rlc.source
        return self.rlc.data_volume(now) + (src.data_volume() if src is not None else 0)

    def demand(self, now: float) -> int:
        """Bytes of a MAC PDU that would take everything that may be sent
        now: the waiting data with room for their PDCP, RLC and MAC
        headers."""
        v = self.rlc.data_volume(now) + 8 * self.rlc.pieces(now)
        src = self.rlc.source
        if src is not None and src.waiting() and not self.rlc.stalled():
            v += src.room()
        return v

    def refill(self, now: float):
        """Bring the token bucket Bj up to date (Clause 5.4.3.1.1)."""
        if self.pbr == math.inf:
            self.bucket = math.inf
        else:
            self.bucket = min(self.bucket + self.pbr * (now - self.updated), self.pbr * self.bsd)
        self.updated = now


# ------------------------------------------------------------------ MAC PDUs
def _subheader(lcid: int, size: int, fixed=()) -> bytes:
    if lcid in fixed:
        return bytes([lcid])
    return bytes([lcid, size]) if size < 256 else bytes([0x40 | lcid, size >> 8, size & 255])


def sdu_room(room: int) -> int:
    """Largest MAC SDU that fits with its subheader in ``room`` bytes."""
    return min(room - 2, 255) if room < 259 else min(room - 3, 0xFFFF)


def encode_mac_pdu(size: int, sdus=(), ces=(), uplink: bool = False) -> bytes:
    """MAC PDU of exactly ``size`` bytes. ``sdus``: (LCID, bytes); ``ces``:
    (LCID, bytes) control elements, placed before the SDUs in the downlink
    and after them in the uplink (Clause 6.1.2); padding fills the rest."""
    fixed = _FIXED_UL if uplink else _FIXED_DL
    ce = []
    for lcid, body in ces:
        if lcid in fixed and len(body) != fixed[lcid]:
            raise ValueError(f"control element {lcid} has {fixed[lcid]} bytes")
        ce += [_subheader(lcid, len(body), fixed), body]
    data = [x for lcid, s in sdus for x in (_subheader(lcid, len(s), fixed), s)]
    pdu = b"".join(data + ce if uplink else ce + data)
    left = size - len(pdu)
    if left < 0:
        raise ValueError(f"{len(pdu)} bytes do not fit in a transport block of {size}")
    return pdu + (bytes([LCID.PADDING]) + bytes(left - 1) if left else b"")


def decode_mac_pdu(pdu: bytes, uplink: bool = False) -> tuple[list, list, int]:
    """(SDUs, control elements, padding bytes) of a MAC PDU, the first two as
    (LCID, bytes) lists; ValueError when it is malformed."""
    fixed = _FIXED_UL if uplink else _FIXED_DL
    sdus, ces, pos, n = [], [], 0, len(pdu)
    while pos < n:
        lcid, f = pdu[pos] & 0x3F, pdu[pos] & 0x40
        if lcid == LCID.PADDING:
            return sdus, ces, n - pos
        if lcid in fixed:
            size, pos = fixed[lcid], pos + 1
        elif lcid <= 32 or (uplink and lcid in (LCID.LONG_BSR, LCID.LONG_TRUNCATED_BSR)):
            head = 3 if f else 2
            if pos + head > n:
                raise ValueError("truncated MAC subheader")
            size = int.from_bytes(pdu[pos + 1:pos + head], "big")
            pos += head
        else:
            raise ValueError(f"LCID {lcid} is not supported")
        if pos + size > n:
            raise ValueError("a MAC subPDU runs past the end of the PDU")
        (sdus if lcid <= 32 or (uplink and lcid == LCID.CCCH_48) else ces).append((lcid, pdu[pos:pos + size]))
        pos += size
    return sdus, ces, 0


# ------------------------------------------------------- buffer status reports
def encode_bsr(lcid: int, sizes: dict, present=None) -> bytes:
    """Body of a BSR control element (Figures 6.1.3.1-1 and 6.1.3.1-2).
    ``sizes``: LCG -> bytes; ``present`` (long truncated BSR): the groups
    with data, of which only those in ``sizes`` are reported, in the order
    of ``sizes``."""
    if lcid in (LCID.SHORT_BSR, LCID.SHORT_TRUNCATED_BSR):
        (g, v), = sizes.items()
        return bytes([g << 5 | bsr_index(v, 5)])
    groups = sizes if present is None else present
    order = sorted(sizes) if present is None else list(sizes)
    return bytes([sum(1 << g for g in groups)] + [bsr_index(sizes[g], 8) for g in order])


def decode_bsr(lcid: int, body: bytes) -> dict:
    """LCG -> upper edge of the reported buffer level in bytes. Groups that a
    truncated report only marks as having data are given as None."""
    if lcid in (LCID.SHORT_BSR, LCID.SHORT_TRUNCATED_BSR):
        return {body[0] >> 5: bsr_value(body[0] & 31, 5)}
    groups = [g for g in range(8) if body[0] >> g & 1]
    if lcid == LCID.LONG_BSR:
        return {g: bsr_value(v, 8) for g, v in zip(groups, body[1:])}
    return {g: None for g in groups}


# ------------------------------------------------ logical channel prioritization
def prioritize(channels, room: int, now: float) -> tuple[list, int]:
    """Logical channel prioritization (Clause 5.4.3.1): fill ``room`` bytes.
    First every channel with tokens in its bucket, in priority order, up to
    its prioritised bit rate; then strict priority, channels of equal
    priority in turn. Returns ([(LCID, MAC SDU)], bytes left)."""
    order = sorted(channels, key=lambda c: c.priority)
    out = []

    def serve(ch) -> bool:
        nonlocal room
        n = sdu_room(room)
        sdu = ch.rlc.pull(n, now) if n > 0 else None
        if sdu is None:
            return False
        out.append((ch.lcid, sdu))
        room -= len(sdu) + (2 if len(sdu) < 256 else 3)
        ch.bucket -= len(sdu)
        return True

    for ch in order:
        ch.refill(now)
    for ch in order:
        while ch.bucket > 0 and serve(ch):
            pass
    i = 0
    while i < len(order):
        same = [c for c in order[i:] if c.priority == order[i].priority]
        i += len(same)
        while same:
            same = [c for c in same if serve(c)]
    return out, room


# ------------------------------------------------------------------------ UE MAC
@dataclass
class UeMacConfig:
    """BSR and SR parameters (names of TS 38.331): timers in seconds, the SR
    period in slots. ``data_inactivity_timer``: a phone that has had no data
    for this time takes its connection for lost (``inf``: never)."""
    periodic_bsr_timer: float = 0.010
    retx_bsr_timer: float = 0.080
    sr_period: int = 10
    sr_prohibit_timer: float = 0.0
    sr_trans_max: int = 64
    data_inactivity_timer: float = math.inf


class UeMac:
    """Uplink MAC of a UE: triggers buffer status reports and scheduling
    requests and builds the MAC PDU for a grant."""

    def __init__(self, channels, config: UeMacConfig | None = None):
        self.channels = channels if isinstance(channels, list) else list(channels)     # a list may still grow
        self.cfg = config or UeMacConfig()
        self.on_sr_failure = None                                     # called when requests stay without an answer
        self.content: list = []                                       # (LCID, MAC SDU) of the last PDU
        self.reset()
        self.stats = dict(sr=0, sr_failures=0, bsr_regular=0, bsr_periodic=0, bsr_padding=0, pdus=0, padding_bytes=0,
                          sdu_bytes=0)

    def reset(self):
        """MAC reset (Clause 5.12): empty the token buckets, stop the timers,
        forget triggered reports and requests."""
        for c in self.channels:
            c.bucket = 0.0
        self.bsr: str | None = None                                   # "regular" or "periodic" when triggered
        self.sr_pending = False
        self.sr_counter = 0
        self.t_periodic = self.t_retx = math.inf
        self.t_prohibit = -math.inf
        self._had: set = set()                                        # channels with data at the last check

    def _volumes(self, now) -> dict:
        return {c.lcid: c.volume(now) for c in self.channels}

    def _groups(self, vol) -> dict:
        g: dict = {}
        for c in self.channels:
            if vol[c.lcid]:
                g[c.group] = g.get(c.group, 0) + vol[c.lcid]
        return g

    def tick(self, now: float):
        """Look for new data and expired timers; call once per slot before
        :meth:`scheduling_request`."""
        vol = self._volumes(now)
        have = {k for k, v in vol.items() if v}
        prio = {c.lcid: c.priority for c in self.channels}
        new = have - self._had
        best = min((prio[k] for k in self._had & have), default=math.inf)
        regular = any(prio[k] < best for k in new)
        if now >= self.t_retx - 1e-9:
            self.t_retx = math.inf
            regular = regular or bool(have)
        if regular:
            self.bsr = "regular"
            if not self.sr_pending:
                self.sr_pending, self.sr_counter = True, 0
        if now >= self.t_periodic - 1e-9:
            self.t_periodic = math.inf
            self.bsr = self.bsr or "periodic"
        self._had = have

    def scheduling_request(self, now: float) -> bool:
        """At an SR occasion: True when the UE sends a scheduling request."""
        if not self.sr_pending or now < self.t_prohibit - 1e-9:
            return False
        if self.sr_counter >= self.cfg.sr_trans_max:                  # random access follows
            self.stats["sr_failures"] += 1
            self.sr_counter = 0
            if self.on_sr_failure is not None:
                self.sr_pending = False
                self.on_sr_failure()
                return False
        self.sr_counter += 1
        self.t_prohibit = now + self.cfg.sr_prohibit_timer
        self.stats["sr"] += 1
        return True

    def build(self, size: int, now: float, first=()) -> bytes:
        """The MAC PDU for a grant of ``size`` bytes. ``first``: (LCID, bytes)
        control elements that go before everything else."""
        cfg = self.cfg
        total, size = size, size - sum(1 + len(body) for _, body in first)
        groups = self._groups(self._volumes(now))
        n = len(groups)
        need = 0
        if self.bsr and n:
            need = 2 if n == 1 else 3 + n
            if need > size:
                need = 0
        elif self.bsr == "periodic":
            self.bsr = None                                           # nothing to report: padding BSR below
        sdus, room = prioritize(self.channels, size - need, now)
        after = self._groups(self._volumes(now))
        ces, kind = [], None
        if need:
            sizes = {g: after.get(g, 0) for g in groups}
            lcid = LCID.SHORT_BSR if n == 1 else LCID.LONG_BSR
            ces, kind = [(lcid, encode_bsr(lcid, sizes))], self.bsr
        elif room >= 2:
            lcid, body = self._padding_bsr(after, room, now)
            ces, kind = [(lcid, body)], "padding"
            room -= (1 if lcid in (LCID.SHORT_BSR, LCID.SHORT_TRUNCATED_BSR) else 2) + len(body)
        self.t_retx = now + cfg.retx_bsr_timer if after else math.inf
        if ces:
            self.stats["bsr_" + kind] += 1
            if ces[0][0] in (LCID.SHORT_BSR, LCID.LONG_BSR):
                self.t_periodic = now + cfg.periodic_bsr_timer
                self.bsr = None
                self.sr_pending = False
                self.t_prohibit = -math.inf
        if not after:                                                 # everything fitted: nothing left to report
            self.bsr, self.sr_pending = None, False
        self._had = {k for k, v in self._volumes(now).items() if v}
        self.stats["pdus"] += 1
        self.stats["padding_bytes"] += room
        self.stats["sdu_bytes"] += sum(len(s) for _, s in sdus)
        self.content = sdus
        return encode_mac_pdu(total, sdus, [*first, *ces], uplink=True)

    def _padding_bsr(self, groups: dict, room: int, now: float) -> tuple[int, bytes]:
        """Padding BSR for ``room`` >= 2 spare bytes (Clause 5.4.5)."""
        n = len(groups)
        if room >= 3 + n:
            return LCID.LONG_BSR, encode_bsr(LCID.LONG_BSR, groups)
        if n <= 1:
            return LCID.SHORT_BSR, encode_bsr(LCID.SHORT_BSR, groups or {
                self.channels[0].group if self.channels else 0: 0})
        prio = {g: min(c.priority for c in self.channels if c.group == g) for g in groups}
        order = sorted(groups, key=lambda g: (prio[g], g))
        if room == 2:
            vol = [c for c in sorted(self.channels, key=lambda c: c.priority) if c.volume(now) and c.group in groups]
            g = vol[0].group if vol else order[0]
            return LCID.SHORT_TRUNCATED_BSR, encode_bsr(LCID.SHORT_TRUNCATED_BSR, {g: groups[g]})
        return LCID.LONG_TRUNCATED_BSR, encode_bsr(LCID.LONG_TRUNCATED_BSR, {g: groups[g] for g in order[:room - 3]},
                                                   present=sorted(groups))


class UplinkView:
    """What the scheduler knows about one UE's uplink buffer: the last
    report minus the grants given since then. ``sr_grant``: bytes granted
    after a scheduling request; ``margin``: share added to a reported size
    for the headers that a BSR does not count."""

    def __init__(self, sr_grant: int = 200, margin: float = 0.03):
        self.sr_grant, self.margin = sr_grant, margin
        self.bytes = 0.0
        self.groups: dict = {}                                        # LCG -> bytes of the last report
        self.since: float | None = None                               # when data was first reported
        self._built: list = []                                        # (order, bytes) of PDUs not reported on yet
        self._order, self._last = 0, -1

    def request(self, now: float = 0.0):
        """A scheduling request arrived."""
        self.bytes = max(self.bytes, float(self.sr_grant))
        if self.since is None:
            self.since = now

    def granted(self, size: int) -> int:
        """A grant of ``size`` bytes was used; returns the PDU's order."""
        self._order += 1
        self._built.append((self._order, size))
        self.bytes = max(self.bytes - size, 0.0)
        return self._order

    def report(self, order: int, sizes: dict, now: float = 0.0):
        """The BSR of PDU number ``order``: LCG -> bytes (None: some). PDUs
        built later are taken off; reports older than the last one (HARQ
        reorders PDUs) are ignored."""
        if order < self._last:
            return
        self._last = order
        self._built = [b for b in self._built if b[0] > order]
        self.groups = {g: v for g, v in sizes.items() if v is None or v > 0}
        total = sum(self.sr_grant if v is None else v for v in self.groups.values())
        if total:
            total += self.margin * total + 16
            self.since = now if self.since is None else self.since
        else:
            self.since = None
        self.bytes = max(total - sum(b for _, b in self._built), 0.0)

    def full(self, order: int, now: float = 0.0):
        """PDU number ``order`` came without a BSR, so it had no padding and
        the UE may have more data. When nothing else is known a small grant
        follows, so the UE can report: new data that joins waiting data
        triggers neither a BSR nor a scheduling request, and without this
        the UE would stay silent until its retxBSR-Timer expires."""
        if order >= self._order and order > self._last and self.bytes == 0:
            self.request(now)
