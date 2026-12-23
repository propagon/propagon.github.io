"""Radio link control (TS 38.322 V19.3.0): transparent, unacknowledged and
acknowledged mode entities that exchange byte-exact PDUs.

An entity takes RLC SDUs from above (:meth:`submit`, or pulled one by one
from ``source``, usually a :class:`propagon.stack.pdcp.PdcpEntity`, when the
transmitter needs them), gives RLC PDUs of a
requested size to the MAC (:meth:`pull`) and turns received PDUs into SDUs
(:meth:`receive`). Times are in seconds; :meth:`tick` lets expired timers
act and must be called at least once per slot.

Sequence numbers are kept as unbounded integers and wrapped to 6, 12 or 18
bits on the air. Not implemented: t-RxDiscard, stopReTxDiscardedSDU and the
remaining-time triggers of Rel-19, and the sidelink variants.
"""
from __future__ import annotations

import math
from bisect import insort
from collections import deque
from dataclasses import dataclass

__all__ = ["RlcConfig", "RlcTM", "RlcUM", "RlcAM", "Nack", "encode_status", "decode_status", "decode_header",
           "make_rlc"]

SO_END = 0xFFFF                 # special SOend: up to the last byte of the SDU


@dataclass
class RlcConfig:
    """Parameters of one RLC entity (names of TS 38.331 RLC-Config).

    ``mode``: ``"AM"``, ``"UM"`` or ``"TM"``; ``sn_bits``: 12 or 18 (AM), 6
    or 12 (UM); timers in seconds; ``poll_pdu`` / ``poll_byte``: poll after
    that many PDUs or bytes (``inf`` = never); ``max_retx``:
    maxRetxThreshold."""
    mode: str = "AM"
    sn_bits: int = 12
    t_reassembly: float = 0.035
    t_poll_retransmit: float = 0.045
    t_status_prohibit: float = 0.0
    poll_pdu: float = math.inf
    poll_byte: float = math.inf
    max_retx: int = 32

    def __post_init__(self):
        ok = {"AM": (12, 18), "UM": (6, 12), "TM": (self.sn_bits,)}
        if self.mode not in ok:
            raise ValueError("mode is 'AM', 'UM' or 'TM'")
        if self.sn_bits not in ok[self.mode]:
            raise ValueError(f"RLC {self.mode} has {ok[self.mode]} SN bits")


def _nearest(sn: int, low: int, bits: int) -> int:
    """The unbounded number >= ``low`` whose low ``bits`` bits are ``sn``."""
    return low + ((sn - low) & ((1 << bits) - 1))


# ---------------------------------------------------------------- PDU formats
@dataclass
class Nack:
    """One NACK_SN entry of a STATUS PDU: ``n`` consecutive SDUs from ``sn``
    (NACK range); ``start`` / ``end``: first missing byte of the first SDU
    and last missing byte of the last one (``end = 65535``: to its end), or
    None when whole SDUs are missing."""
    sn: int
    n: int = 1
    start: int | None = None
    end: int | None = None


class _Bits:
    def __init__(self):
        self.v = self.n = 0

    def put(self, value: int, width: int):
        self.v = (self.v << width) | (value & ((1 << width) - 1))
        self.n += width

    def bytes(self) -> bytes:
        pad = -self.n % 8
        return (self.v << pad).to_bytes((self.n + pad) // 8, "big")


def _nack_size(nack: Nack, sn_bits: int) -> int:
    return (2 if sn_bits == 12 else 3) + (4 if nack.start is not None else 0) + (1 if nack.n > 1 else 0)


def encode_status(ack_sn: int, nacks, sn_bits: int) -> bytes:
    """STATUS PDU (Figures 6.2.2.5-1 and 6.2.2.5-2)."""
    b = _Bits()
    b.put(0, 4)                                                       # D/C = control, CPT = 000
    b.put(ack_sn, sn_bits)
    b.put(bool(nacks), 1)
    b.put(0, 7 if sn_bits == 12 else 1)
    for i, k in enumerate(nacks):
        b.put(k.sn, sn_bits)
        b.put(i + 1 < len(nacks), 1)
        b.put(k.start is not None, 1)
        b.put(k.n > 1, 1)
        b.put(0, 1 if sn_bits == 12 else 3)
        if k.start is not None:
            b.put(k.start, 16)
            b.put(k.end, 16)
        if k.n > 1:
            b.put(k.n, 8)
    return b.bytes()


def decode_status(pdu: bytes, sn_bits: int) -> tuple[int, list]:
    """(ACK_SN, [:class:`Nack`, ...]) of a STATUS PDU; ValueError when it is
    malformed."""
    v, total, pos = int.from_bytes(pdu, "big"), 8 * len(pdu), 0

    def get(width):
        nonlocal pos
        pos += width
        if pos > total:
            raise ValueError("truncated STATUS PDU")
        return (v >> (total - pos)) & ((1 << width) - 1)

    if get(4):
        raise ValueError("not a STATUS PDU")
    ack, more, nacks = get(sn_bits), get(1), []
    get(7 if sn_bits == 12 else 1)
    while more:
        k = Nack(get(sn_bits))
        more, e2, e3 = get(1), get(1), get(1)
        get(1 if sn_bits == 12 else 3)
        if e2:
            k.start, k.end = get(16), get(16)
        if e3:
            k.n = get(8)
        nacks.append(k)
    return ack, nacks


def decode_header(pdu: bytes, mode: str, sn_bits: int) -> dict:
    """Header fields of an RLC data PDU: ``si``, ``sn`` (None when the UM PDU
    holds a whole SDU), ``so``, ``poll`` and ``size`` (header bytes)."""
    if mode == "UM":
        si = pdu[0] >> 6
        if si == 0:
            return dict(si=0, sn=None, so=0, poll=0, size=1)
        sn, n = (pdu[0] & 0x3F, 1) if sn_bits == 6 else (((pdu[0] & 0x0F) << 8) | pdu[1], 2)
        poll = 0
    else:
        si, poll = (pdu[0] >> 4) & 3, (pdu[0] >> 6) & 1
        sn, n = ((((pdu[0] & 0x0F) << 8) | pdu[1], 2) if sn_bits == 12
                 else (((pdu[0] & 0x03) << 16) | (pdu[1] << 8) | pdu[2], 3))
    so = 0
    if si & 2:
        so = (pdu[n] << 8) | pdu[n + 1]
        n += 2
    return dict(si=si, sn=sn, so=so, poll=poll, size=n)


# ------------------------------------------------------------------- reassembly
class _Assembly:
    """Received bytes of one SDU: sorted, non-overlapping segments;
    ``since``: when the first of them arrived."""
    __slots__ = ("segs", "total", "since")

    def __init__(self, since: float):
        self.segs: list = []                                          # (start, bytes)
        self.total: int | None = None
        self.since = since

    def add(self, start: int, data, last: bool) -> bool:
        """Store a segment, dropping duplicate bytes; False when all of it
        was received before."""
        end = start + len(data)
        if last:
            self.total = end
        new, p = [], start
        for s, d in self.segs:
            e = s + len(d)
            if e <= p:
                continue
            if s >= end:
                break
            if s > p:
                new.append((p, data[p - start:s - start]))
            p = max(p, e)
        if p < end:
            new.append((p, data[p - start:]))
        for x in new:
            insort(self.segs, x, key=lambda y: y[0])
        return bool(new)

    def gaps(self) -> list:
        """Missing byte ranges (first, last) with last = SO_END for an open
        end."""
        out, p = [], 0
        for s, d in self.segs:
            if s > p:
                out.append((p, s - 1))
            p = s + len(d)
        if self.total is None:
            out.append((p, SO_END))
        return out

    def hole(self) -> bool:
        """A byte is missing before the last byte received."""
        p = 0
        for s, d in self.segs:
            if s > p:
                return True
            p = s + len(d)
        return False

    def complete(self) -> bool:
        return self.total is not None and not self.hole()

    def join(self) -> bytes:
        return bytes(self.segs[0][1]) if len(self.segs) == 1 else b"".join(d for _, d in self.segs)


class _Entity:
    """Common part: the transmission buffer and the statistics. ``watch``:
    an object that is told about every SDU, or None; ``sent(arrival, now)``
    when the last part of a new one was given to the MAC, ``joined(seconds)``
    when a received one is complete, that long after its first part."""

    def __init__(self, config: RlcConfig, source=None):
        self.cfg = config
        self.source = source
        self.queue: deque = deque()                                   # SDUs not yet in any PDU
        self.queued = 0
        self.watch = self.born = None                                 # when the SDU in work arrived
        self.stats = dict(tx_pdus=0, tx_bytes=0, retx_pdus=0, retx_bytes=0, status_tx=0, status_rx=0,
                          rx_pdus=0, rx_duplicates=0, rx_sdus=0, rx_discarded=0, polls=0)

    def submit(self, sdu: bytes):
        """An SDU from the upper layer joins the transmission buffer."""
        self.queue.append(sdu)
        self.queued += len(sdu)

    def pieces(self, now: float = math.inf) -> int:
        """PDUs that the waiting data need at least."""
        return len(self.queue)

    def fresh(self) -> int:
        """Bytes that wait for their first transmission."""
        return self.queued

    def holds(self) -> bool:
        """SDUs, or parts of them, wait for their (re)transmission."""
        return bool(self.queue)

    def stalled(self) -> bool:
        """New data have to wait for a full transmitting window (AM)."""
        return False

    def reestablish(self):
        """Start again (Clause 5.1.2): drop all data, stop the timers and
        count from 0; the statistics go on."""
        stats, watch = self.stats, self.watch
        self._again()
        self.stats, self.watch = stats, watch

    def _again(self):
        self.__init__(self.cfg, self.source)

    def _next_sdu(self, now: float):
        if self.queue:
            s = self.queue.popleft()
            self.queued -= len(s)
            self.born = None
            return s
        if self.source is None:
            return None
        s = self.source.next_pdu(now)
        self.born = getattr(self.source, "born", None)
        return s

    def tick(self, now: float) -> list:
        """Act on expired timers; returns SDUs delivered by that."""
        return []


class RlcTM(_Entity):
    """Transparent mode: SDUs pass unchanged and are never segmented."""

    def data_volume(self, now: float = 0.0) -> int:
        """Bytes waiting (TS 38.322 Clause 5.5)."""
        return self.queued

    def pull(self, size: int, now: float) -> bytes | None:
        """The next PDU when it fits in ``size`` bytes."""
        if not self.queue or len(self.queue[0]) > size:
            return None
        self.stats["tx_pdus"] += 1
        return self._next_sdu(now)

    def receive(self, pdu: bytes, now: float) -> list:
        """SDUs delivered by a received PDU."""
        self.stats["rx_pdus"] += 1
        self.stats["rx_sdus"] += 1
        return [pdu]


class RlcUM(_Entity):
    """Unacknowledged mode: segmentation and reassembly without
    retransmission (Clauses 5.2.2 and 6.2.2.3)."""

    def __init__(self, config: RlcConfig, source=None):
        super().__init__(config, source)
        self.sn_size = 1 if config.sn_bits == 6 else 2
        self.window = 1 << (config.sn_bits - 1)
        self.tx_next = 0
        self.cur, self.so = None, 0                                   # SDU being segmented, bytes sent
        self.rx: dict[int, _Assembly] = {}
        self.done: set = set()                                        # reassembled SNs >= rx_next_reassembly
        self.rx_next_reassembly = self.rx_next_highest = self.rx_timer_trigger = 0
        self.t_reassembly = math.inf

    def data_volume(self, now: float = 0.0) -> int:
        """Bytes waiting (TS 38.322 Clause 5.5)."""
        return self.fresh()

    def fresh(self) -> int:
        return self.queued + (len(self.cur) - self.so if self.cur is not None else 0)

    def pieces(self, now: float = math.inf) -> int:
        """PDUs that the waiting data need at least."""
        return len(self.queue) + (self.cur is not None)

    def holds(self) -> bool:
        return bool(self.queue) or self.cur is not None

    def pull(self, size: int, now: float) -> bytes | None:
        """The next UMD PDU of at most ``size`` bytes, or None."""
        if self.cur is None:
            if size < 2:
                return None
            self.cur, self.so = self._next_sdu(now), 0
            if self.cur is None:
                return None
        sdu, so = self.cur, self.so
        left = len(sdu) - so
        if so == 0 and left + 1 <= size:
            pdu, self.cur = b"\0" + sdu, None
        else:
            head = self.sn_size + (2 if so else 0)
            n = min(left, size - head)
            if n < 1:
                return None
            last = n == left
            si = 2 if last else (3 if so else 1)
            sn = self.tx_next & ((1 << self.cfg.sn_bits) - 1)
            h = bytes([si << 6 | sn]) if self.sn_size == 1 else bytes([si << 6 | sn >> 8, sn & 255])
            if so:
                h += so.to_bytes(2, "big")
            pdu = h + sdu[so:so + n]
            self.so += n
            if last:
                self.cur = None
                self.tx_next += 1
        if self.cur is None and self.watch is not None:
            self.watch.sent(self.born, now)
        self.stats["tx_pdus"] += 1
        self.stats["tx_bytes"] += len(pdu)
        return pdu

    # -- receiver ---------------------------------------------------------
    def _first_missing(self, sn: int) -> int:
        while sn in self.done:
            sn += 1
        return sn

    def _needs_timer(self) -> bool:
        a, h = self.rx_next_reassembly, self.rx_next_highest
        return h > a + 1 or (h == a + 1 and a in self.rx and self.rx[a].hole())

    def _advance(self, sn: int):
        self.rx_next_reassembly = sn
        for k in [k for k in self.rx if k < sn]:
            del self.rx[k]
            self.stats["rx_discarded"] += 1
        self.done = {k for k in self.done if k >= sn}

    def receive(self, pdu: bytes, now: float) -> list:
        """SDUs delivered by a received PDU."""
        c, out = self.cfg, []
        self.stats["rx_pdus"] += 1
        try:
            h = decode_header(pdu, "UM", c.sn_bits)
        except IndexError:
            return out
        if len(pdu) <= h["size"]:
            return out
        if h["sn"] is None:
            self.stats["rx_sdus"] += 1
            if self.watch is not None:
                self.watch.joined(0.0)
            return [pdu[1:]]
        x = _nearest(h["sn"], self.rx_next_highest - self.window, c.sn_bits)
        if x < self.rx_next_reassembly or x in self.done:
            self.stats["rx_duplicates"] += 1
            return out
        a = self.rx.get(x)
        if a is None:
            a = self.rx[x] = _Assembly(now)
        if not a.add(h["so"], pdu[h["size"]:], h["si"] == 2):
            self.stats["rx_duplicates"] += 1
        if a.complete():
            out.append(a.join())
            self.stats["rx_sdus"] += 1
            if self.watch is not None:
                self.watch.joined(now - a.since)
            del self.rx[x]
            self.done.add(x)
        if x >= self.rx_next_highest:
            self.rx_next_highest = x + 1
        low = max(self.rx_next_reassembly, self.rx_next_highest - self.window)
        self._advance(self._first_missing(low))
        if self.t_reassembly < math.inf:
            t = self.rx_timer_trigger
            if (t <= self.rx_next_reassembly or (t < self.rx_next_highest - self.window)
                    or not self._needs_timer()):
                self.t_reassembly = math.inf
        self._start(now)
        return out

    def _start(self, now):
        if self.t_reassembly == math.inf and self._needs_timer():
            self.t_reassembly = now + self.cfg.t_reassembly
            self.rx_timer_trigger = self.rx_next_highest

    def tick(self, now: float) -> list:
        """Act on an expired t-Reassembly."""
        if now >= self.t_reassembly - 1e-9:
            self.t_reassembly = math.inf
            self._advance(self._first_missing(self.rx_timer_trigger))
            self._start(now)
        return []


class _TxSdu:
    __slots__ = ("data", "retx", "acked")

    def __init__(self, data):
        self.data, self.retx, self.acked = data, -1, False


class RlcAM(_Entity):
    """Acknowledged mode: segmentation, ARQ with polling and STATUS PDUs
    (Clauses 5.2.3, 5.3, 6.2.2.4 and 6.2.2.5). One entity holds both the
    transmitting and the receiving side.

    ``on_ack``: called with every SDU the peer acknowledged; ``on_failure``:
    called when an SDU reaches ``max_retx`` retransmissions
    (radio link failure is left to the RRC)."""

    def __init__(self, config: RlcConfig, source=None, on_ack=None, on_failure=None):
        super().__init__(config, source)
        self.on_ack, self.on_failure = on_ack, on_failure
        self.sn_size = 2 if config.sn_bits == 12 else 3
        self.mask = (1 << config.sn_bits) - 1
        self.window = 1 << (config.sn_bits - 1)
        # transmitter
        self.tx_next = self.tx_next_ack = self.poll_sn = 0
        self.sent: dict[int, _TxSdu] = {}                             # submitted at least in part, not acknowledged
        self.cur, self.so = None, 0                                   # SN of the SDU being sent, bytes sent
        self.retx: list = []                                          # sorted (SN, first byte, end)
        self.highest = -1                                             # highest SN submitted to the MAC
        self.pdu_without_poll = self.byte_without_poll = 0
        self.force_poll = False
        self.t_poll = math.inf
        self.failed = False
        # receiver
        self.rx: dict[int, _Assembly] = {}
        self.done: set = set()
        self.rx_next = self.rx_next_highest = self.rx_highest_status = self.rx_next_status_trigger = 0
        self.t_reassembly = math.inf
        self.t_prohibit = -math.inf
        self.status_pending = False
        self.delayed_poll: int | None = None

    def _again(self):
        self.__init__(self.cfg, self.source, self.on_ack, self.on_failure)

    # -- transmitter --------------------------------------------------------
    def _status_ready(self, now) -> bool:
        return self.status_pending and now >= self.t_prohibit - 1e-9

    def data_volume(self, now: float = 0.0) -> int:
        """Bytes waiting (TS 38.322 Clause 5.5): new data, retransmissions
        and a STATUS PDU that may be sent now."""
        v = self.fresh() + sum(e - s for _, s, e in self.retx)
        if self._status_ready(now):
            v += len(self._status(1 << 30, now, dry=True))
        return v

    def fresh(self) -> int:
        return self.queued + (len(self.sent[self.cur].data) - self.so if self.cur is not None else 0)

    def pieces(self, now: float = math.inf) -> int:
        """PDUs that the waiting data need at least, with a STATUS PDU that
        may be sent at ``now`` (default: at any time)."""
        return len(self.queue) + len(self.retx) + (self.cur is not None) + self._status_ready(now)

    def holds(self) -> bool:
        return bool(self.queue or self.retx) or self.cur is not None

    def stalled(self) -> bool:
        """The transmitting window is full."""
        return self.tx_next >= self.tx_next_ack + self.window

    def pull(self, size: int, now: float) -> bytes | None:
        """The next PDU of at most ``size`` bytes, or None: a STATUS PDU
        first, then retransmissions, then new data."""
        if self._status_ready(now) and size >= 3:
            pdu = self._status(size, now)
            self.stats["status_tx"] += 1
            self.stats["tx_bytes"] += len(pdu)
            return pdu
        if self.retx:
            sn, start, end = self.retx[0]
            fresh = False
        else:
            if self.cur is None:
                if size < self.sn_size + 1 or self.stalled():
                    return None
                sdu = self._next_sdu(now)
                if sdu is None:
                    return None
                self.sent[self.tx_next] = _TxSdu(sdu)
                self.cur, self.so = self.tx_next, 0
                self.tx_next += 1
            sn, start, fresh = self.cur, self.so, True
            end = len(self.sent[sn].data)
        data = self.sent[sn].data
        head = self.sn_size + (2 if start else 0)
        n = min(end - start, size - head)
        if n < 1:
            return None
        stop = start + n
        if fresh:
            self.so = stop
            if stop == end:
                self.cur = None
                if self.watch is not None:
                    self.watch.sent(self.born, now)
            self.pdu_without_poll += 1
            self.byte_without_poll += n
        elif stop == end:
            self.retx.pop(0)
        else:
            self.retx[0] = (sn, stop, end)
        self.highest = max(self.highest, sn)
        poll = (self.force_poll or self.pdu_without_poll >= self.cfg.poll_pdu
                or self.byte_without_poll >= self.cfg.poll_byte or not self._more(now))
        if poll:
            self.pdu_without_poll = self.byte_without_poll = 0
            self.force_poll = False
            self.poll_sn = self.highest
            self.t_poll = now + self.cfg.t_poll_retransmit
            self.stats["polls"] += 1
        si = (0 if start == 0 else 2) if stop == len(data) else (1 if start == 0 else 3)
        w, b0 = sn & self.mask, 0x80 | poll << 6 | si << 4
        h = bytes([b0 | w >> 8, w & 255]) if self.sn_size == 2 else bytes([b0 | w >> 16, (w >> 8) & 255, w & 255])
        if start:
            h += start.to_bytes(2, "big")
        pdu = h + data[start:stop]
        self.stats["tx_pdus" if fresh else "retx_pdus"] += 1
        self.stats["tx_bytes" if fresh else "retx_bytes"] += len(pdu)
        return pdu

    def _more(self, now) -> bool:
        """Data that can still be sent after this PDU (Clause 5.3.3.2); an
        SDU waiting in the upper layer counts, as its note recommends."""
        if self.retx or self.cur is not None:
            return True
        if self.stalled():
            return False
        return bool(self.queue) or (self.source is not None and self.source.waiting())

    def _retransmit(self, sn, start, end, counted: set):
        s = self.sent.get(sn)
        if s is None:
            return
        if sn == self.cur:
            end = min(end, self.so)
        end = min(end, len(s.data))
        # bytes already pending for retransmission are not queued twice
        parts = [(start, end)]
        for k, a, b in self.retx:
            if k == sn:
                parts = [q for x, y in parts for q in ((x, min(y, a)), (max(x, b), y)) if q[0] < q[1]]
        parts = [q for q in parts if q[0] < q[1]]
        if not parts:
            return
        if sn not in counted:
            counted.add(sn)
            s.retx += 1
            if s.retx == self.cfg.max_retx:
                self.failed = True
                if self.on_failure is not None:
                    self.on_failure(sn)
        for x, y in parts:
            insort(self.retx, (sn, x, y))

    def _on_status(self, pdu: bytes):
        try:
            ack, nacks = decode_status(pdu, self.cfg.sn_bits)
        except ValueError:
            return
        self.stats["status_rx"] += 1
        low = self.tx_next_ack
        ack = _nearest(ack, low, self.cfg.sn_bits)
        if ack > self.tx_next:                                        # outside of what was sent
            return
        missing, counted = set(), set()
        for k in nacks:
            sn0 = _nearest(k.sn, low, self.cfg.sn_bits)
            for i in range(k.n):
                sn = sn0 + i
                missing.add(sn)
                if sn > self.highest:
                    continue
                a = k.start if (i == 0 and k.start is not None) else 0
                b = k.end + 1 if (i == k.n - 1 and k.end not in (None, SO_END)) else 1 << 30
                self._retransmit(sn, a, b, counted)
        if self.t_poll < math.inf and (self.poll_sn < ack or self.poll_sn in missing):
            self.t_poll = math.inf
        gone = [sn for sn in self.sent if sn < ack and sn not in missing and sn != self.cur]
        for sn in gone:
            s = self.sent.pop(sn)
            if self.on_ack is not None:
                self.on_ack(s.data)
        if gone:
            g = set(gone)
            self.retx = [r for r in self.retx if r[0] not in g]
        self.tx_next_ack = next(iter(self.sent), self.tx_next)        # dicts keep the SN order

    # -- receiver -------------------------------------------------------------
    def _first_missing(self, sn: int) -> int:
        while sn in self.done:
            sn += 1
        return sn

    def _gap_after(self, sn: int) -> bool:
        h = self.rx_next_highest
        return h > sn + 1 or (h == sn + 1 and sn in self.rx and self.rx[sn].hole())

    def receive(self, pdu: bytes, now: float) -> list:
        """SDUs delivered (in order of completion, as in NR) by a received
        PDU; STATUS PDUs act on the transmitting side."""
        c, out = self.cfg, []
        self.stats["rx_pdus"] += 1
        if not pdu:
            return out
        if not pdu[0] & 0x80:
            self._on_status(pdu)
            return out
        try:
            h = decode_header(pdu, "AM", c.sn_bits)
        except IndexError:
            return out
        if len(pdu) <= h["size"]:
            return out
        x = _nearest(h["sn"], self.rx_next, c.sn_bits)
        inside = x < self.rx_next + self.window
        fresh = False
        if inside and x not in self.done:
            a = self.rx.get(x)
            if a is None:
                a = self.rx[x] = _Assembly(now)
            fresh = a.add(h["so"], pdu[h["size"]:], h["si"] in (0, 2))
        if not fresh:
            self.stats["rx_duplicates"] += 1
            if h["poll"]:
                self.status_pending = True
            return out
        self.rx_next_highest = max(self.rx_next_highest, x + 1)
        if a.complete():
            out.append(a.join())
            self.stats["rx_sdus"] += 1
            if self.watch is not None:
                self.watch.joined(now - a.since)
            del self.rx[x]
            self.done.add(x)
            if x == self.rx_highest_status:
                self.rx_highest_status = self._first_missing(x)
            if x == self.rx_next:
                self.rx_next = self._first_missing(x)
                self.done = {k for k in self.done if k > self.rx_next}
        if self.t_reassembly < math.inf:
            t = self.rx_next_status_trigger
            part = self.rx.get(self.rx_next)
            if (t <= self.rx_next or t > self.rx_next + self.window
                    or (t == self.rx_next + 1 and part is not None and not part.hole())):
                self.t_reassembly = math.inf
        if self.t_reassembly == math.inf and self._gap_after(self.rx_next):
            self.t_reassembly = now + c.t_reassembly
            self.rx_next_status_trigger = self.rx_next_highest
        if h["poll"]:
            if x < self.rx_highest_status or x >= self.rx_next + self.window:
                self.status_pending = True
            else:
                self.delayed_poll = x if self.delayed_poll is None else max(x, self.delayed_poll)
        self._check_delayed()
        return out

    def _check_delayed(self):
        x = self.delayed_poll
        if x is not None and (x < self.rx_highest_status or x >= self.rx_next + self.window):
            self.status_pending = True
            self.delayed_poll = None

    def _status(self, size: int, now: float, dry: bool = False) -> bytes:
        """Construct the STATUS PDU that fits in ``size`` bytes (Clause
        5.3.4)."""
        nacks, room, ack = [], size - 3, self.rx_highest_status
        sn = self.rx_next
        while sn < self.rx_highest_status:
            if sn in self.done:
                sn += 1
                continue
            if sn in self.rx:
                new = [Nack(sn, 1, a, b) for a, b in self.rx[sn].gaps()]
                step = 1
            else:
                step = 1
                while (step < 255 and sn + step < self.rx_highest_status and sn + step not in self.done
                       and sn + step not in self.rx):
                    step += 1
                new = [Nack(sn, step)]
            need = sum(_nack_size(k, self.cfg.sn_bits) for k in new)
            if need > room:
                ack = sn
                break
            room -= need
            nacks += new
            sn += step
        if not dry:
            self.status_pending = False
            self.t_prohibit = now + self.cfg.t_status_prohibit
        return encode_status(ack, nacks, self.cfg.sn_bits)

    def tick(self, now: float) -> list:
        """Act on expired t-Reassembly and t-PollRetransmit."""
        if now >= self.t_reassembly - 1e-9:
            self.t_reassembly = math.inf
            self.rx_highest_status = self._first_missing(self.rx_next_status_trigger)
            if self._gap_after(self.rx_highest_status):
                self.t_reassembly = now + self.cfg.t_reassembly
                self.rx_next_status_trigger = self.rx_next_highest
            self.status_pending = True
            self._check_delayed()
        if now >= self.t_poll - 1e-9:
            self.t_poll = math.inf
            if self.sent and not self._more(now):
                self._retransmit(max(k for k in self.sent if k <= self.highest), 0, 1 << 30, set())
            self.force_poll = True
        return []


def make_rlc(config: RlcConfig, source=None, **kw):
    """The RLC entity of ``config.mode``."""
    if config.mode == "AM":
        return RlcAM(config, source, **kw)
    return (RlcUM if config.mode == "UM" else RlcTM)(config, source)
