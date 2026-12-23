"""Packet data convergence protocol (TS 38.323 V19.1.0) of a data or
signalling radio bearer: numbering, optional ciphering and integrity
protection, discard timer, reordering, duplicate detection, status report,
data recovery, and the re-establishment with new keys when a phone changes
its cell.

SDUs wait in the entity until the RLC transmitter asks for the next PDU, so
that a packet that expires leaves no gap in the numbering (Clause 5.3 NOTE
2). Bearers that use two base stations are in :mod:`propagon.stack.dual`.
Not implemented: ROHC, EHC and UDC compression, PDU sets and the Rel-19 SN
gap report.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

from .aqm import BearerQueue, QueueConfig
from .security import nea2, nia2

__all__ = ["PdcpConfig", "Security", "PdcpEntity"]

MAX_SDU = 9000                  # maximum PDCP SDU size (Clause 4.3.1)


@dataclass
class Security:
    """Keys of a bearer. ``bearer``: radio bearer identity minus one;
    ``ciphering`` / ``integrity`` switch 128-NEA2 and 128-NIA2 on."""
    key_enc: bytes = bytes(16)
    key_int: bytes = bytes(16)
    bearer: int = 0
    ciphering: bool = True
    integrity: bool = True


@dataclass
class PdcpConfig:
    """Parameters of one PDCP entity (names of TS 38.331 PDCP-Config).

    ``sn_bits``: 12 or 18; ``discard_timer`` and ``t_reordering`` in seconds
    (``inf`` = never; ``t_reordering = 0`` delivers at once);
    ``out_of_order``: outOfOrderDelivery; ``srb``: signalling bearer (12-bit
    SN, always a MAC-I, no D/C bit); ``sdap_header``: bytes of SDAP header
    that are left out of the ciphering; ``queue``: limit and management of
    the queue in front of the transmitter (:class:`QueueConfig`)."""
    sn_bits: int = 18
    discard_timer: float = math.inf
    t_reordering: float = 0.1
    out_of_order: bool = False
    srb: bool = False
    security: Security | None = None
    sdap_header: int = 0
    queue: QueueConfig | None = None

    def __post_init__(self):
        if self.srb:
            self.sn_bits = 12
        if self.sn_bits not in (12, 18):
            raise ValueError("the PDCP SN has 12 or 18 bits")


class PdcpEntity:
    """Transmitting and receiving PDCP entity of one bearer at one end.

    ``uplink``: this end transmits in the uplink (the UE); it sets the
    DIRECTION input of the security algorithms. ``acknowledged``: the bearer
    uses RLC AM, so SDUs are kept until :meth:`acknowledge`."""
    always_mac = True                                                 # a signalling bearer: a MAC-I also without keys

    def __init__(self, config: PdcpConfig, uplink: bool = False, acknowledged: bool = False):
        self.cfg, self.uplink, self.acknowledged = config, uplink, acknowledged
        self.window = 1 << (config.sn_bits - 1)
        self.header = 2 if config.sn_bits == 12 else 3
        self._use(config.security)
        # transmitter
        self.queue: deque = deque()                                   # (SDU, arrival time)
        self.queued = 0
        self.manager = None if config.queue is None else BearerQueue(config.queue, config.sdap_header)
        self.control: deque = deque()                                 # control PDUs go first
        self.again: deque = deque()                                   # then the PDUs to send again: (COUNT, PDU)
        self.tx_next = 0
        self.unacked: dict[int, bytes] = {}                           # COUNT -> PDU
        self.on_discard = None                                        # called with (SDU, time) for expired SDUs
        self.on_lost = None                                           # called with the number of missing SDUs
        self.on_confirmed = None                                      # called with the COUNT of a delivered PDU
        self.born: float | None = None                                # when the SDU of the last PDU arrived
        # receiver
        self.rx: dict[int, bytes] = {}
        self.rx_next = self.rx_deliv = self.rx_reord = 0
        self.t_reordering = math.inf
        self._early: set = set()                                      # delivered out of order
        self.last: tuple | None = None                                # (COUNT, PDU) received last on an SRB
        self.stats = dict(tx_pdus=0, discarded=0, rx_pdus=0, rx_duplicates=0, integrity_failures=0,
                          reordering_expiries=0, lost=0)

    # -- security -------------------------------------------------------------
    def _use(self, security: Security | None):
        """The same keys for every COUNT in both directions."""
        self._tx_keys = [(0, security)]                               # (first COUNT, keys)
        self._rx_keys = [(0, security)]
        self.overhead = self.header + (4 if self._has_mac(security) else 0)

    def _has_mac(self, security: Security | None) -> bool:
        return self.cfg.srb and self.always_mac or security is not None and security.integrity

    @staticmethod
    def _keys(stages, count: int) -> Security | None:
        if count >= stages[-1][0]:
            return stages[-1][1]
        return next(s for first, s in reversed(stages) if count >= first)

    def activate(self, security: Security, sent: int = 0, received: int = 0):
        """Start the security of a signalling bearer. The next ``sent`` and
        ``received`` messages are integrity protected but not ciphered, as
        the first ones after a SecurityModeCommand and the
        RRCReestablishment are (TS 38.331 Clauses 5.3.4 and 5.3.7);
        everything after them is both."""
        plain = replace(security, ciphering=False)
        tx, rx = self.tx_next + len(self.queue), self.rx_next
        self._tx_keys += [(tx, plain), (tx + sent, security)]
        self._rx_keys += [(rx, plain), (rx + received, security)]

    def verify(self, security: Security) -> bool:
        """Check the message received last, which arrived before the keys
        were known, with the integrity key of ``security``."""
        return self.last is not None and self._open(*self.last, replace(security, ciphering=False)) is not None

    # -- re-establishment -------------------------------------------------------
    def reestablish(self, security: Security | None = None) -> list:
        """Go on with new keys after a change of the cell (Clause 5.1.2). A
        signalling bearer drops what it holds; an unacknowledged bearer
        starts counting at 0 and hands over the SDUs that wait for
        reordering (the return value); an acknowledged data bearer keeps its
        COUNT values and sends every SDU again whose delivery was not
        confirmed."""
        srb, out = self.cfg.srb, []
        again = {} if srb else {c: self._sdu(c, p) for c, p in sorted(self.unacked.items())}
        self.control.clear()
        self.again.clear()
        self.unacked.clear()
        if srb:
            self.queue.clear()
            self.queued = 0
        if srb or not self.acknowledged:
            out = self._restart()
        self._use(security)
        for c, sdu in again.items():
            self.unacked[c] = self._build(c, sdu)
        self.recover()
        return out

    def held(self) -> list:
        """The SDUs whose delivery is not confirmed, oldest first."""
        return [self._sdu(c, p) for c, p in sorted(self.unacked.items())] + [sdu for sdu, _ in self.queue]

    def suspend(self, now: float = 0.0) -> list:
        """The connection goes to sleep (Clause 5.1.4): counting starts at 0
        again; SDUs whose delivery was not confirmed go back to the head of
        the queue. Returns the received SDUs that waited for reordering."""
        back = [(self._sdu(c, p), now) for c, p in sorted(self.unacked.items())]
        self.queue.extendleft(reversed(back))
        self.queued += sum(len(sdu) for sdu, _ in back)
        self.control.clear()
        self.again.clear()
        self.unacked.clear()
        return self._restart()

    def _restart(self) -> list:
        """Initial values of the state variables; returns the stored SDUs of
        a data bearer."""
        out = [] if self.cfg.srb else [self.rx[c] for c in sorted(self.rx)]
        self.tx_next = self.rx_next = self.rx_deliv = self.rx_reord = 0
        self.rx.clear()
        self._early.clear()
        self.t_reordering = math.inf
        self.last = None
        return out

    # -- transmitter ----------------------------------------------------------
    def submit(self, sdu: bytes, now: float = 0.0):
        """An SDU from the upper layer; its discardTimer starts."""
        if len(sdu) > MAX_SDU:
            raise ValueError(f"a PDCP SDU has at most {MAX_SDU} bytes")
        if self.manager is not None and not self.manager.admit(len(sdu), self.queued):
            return self._dropped(sdu, now)
        self.queue.append((sdu, now))
        self.queued += len(sdu)
        return None

    def _dropped(self, sdu: bytes, now: float):
        self.stats["discarded"] += 1
        if self.on_discard is not None:
            self.on_discard(sdu, now)

    def _drop_expired(self, now: float):
        q, wait = self.queue, self.cfg.discard_timer
        while q and now >= q[0][1] + wait - 1e-9:
            sdu, _ = q.popleft()
            self.queued -= len(sdu)
            self._dropped(sdu, now)

    def head_time(self) -> float | None:
        """Arrival time of the oldest SDU that waits, or None."""
        return self.queue[0][1] if self.queue else None

    def waiting(self, control: bool = True) -> bool:
        """Something waits for the RLC entity and may be sent; without
        ``control``, control PDUs do not count, here and below."""
        return bool(self.again or (control and self.control)) or (bool(self.queue) and not self._blocked())

    def busy(self) -> bool:
        """Something waits, or t-Reordering runs."""
        return bool(self.queue or self.control or self.again) or self.t_reordering < math.inf

    def _blocked(self) -> bool:
        return self.acknowledged and self.tx_next - next(iter(self.unacked), self.tx_next) >= self.window

    def data_volume(self, control: bool = True) -> int:
        """Bytes waiting (Clause 5.6)."""
        return self.queued + sum(len(p) for _, p in self.again) + (sum(map(len, self.control)) if control else 0)

    def room(self, control: bool = True) -> int:
        """The same with room for the PDCP, RLC and MAC headers."""
        return (self.data_volume(control) + 6 * (len(self.again) + (len(self.control) if control else 0))
                + (6 + self.overhead) * len(self.queue))

    def next_pdu(self, now: float) -> bytes | None:
        """The next PDU for the RLC entity, or None."""
        if self.control:
            self._drop_expired(now)
            self.born = None
            return self.control.popleft()
        x = self.next_data(now)
        return None if x is None else x[1]

    def next_data(self, now: float) -> tuple | None:
        """(COUNT, PDU) of the next data PDU, or None. The transmitter never
        has more than half of the SN space outstanding (Clause 5.2.1)."""
        self._drop_expired(now)
        self.born = None
        if self.again:
            return self.again.popleft()
        while True:
            if not self.queue or self._blocked():
                return None
            sdu, arrival = self.queue.popleft()
            self.queued -= len(sdu)
            if self.manager is None:
                break
            out = self.manager.judge(sdu, arrival, now, self.queued)
            if out is not None:
                sdu = out
                break
            self._dropped(sdu, now)
        count, self.born = self.tx_next, arrival
        self.tx_next += 1
        pdu = self._build(count, sdu)
        if self.acknowledged:
            self.unacked[count] = pdu
        self.stats["tx_pdus"] += 1
        return count, pdu

    def _head(self, count: int) -> bytes:
        sn = count & ((1 << self.cfg.sn_bits) - 1)
        dc = 0 if self.cfg.srb else 0x80
        return bytes([dc | sn >> 8, sn & 255]) if self.cfg.sn_bits == 12 else (
            bytes([dc | sn >> 16, (sn >> 8) & 255, sn & 255]))

    def _build(self, count: int, sdu: bytes) -> bytes:
        h, s = self._head(count), self._keys(self._tx_keys, count)
        d = 0 if self.uplink else 1
        mac = b""
        if s is not None and s.integrity:
            mac = nia2(s.key_int, count, s.bearer, d, h + sdu)
        elif self._has_mac(s):
            mac = bytes(4)
        if s is not None and s.ciphering:
            k = self.cfg.sdap_header
            return h + sdu[:k] + nea2(s.key_enc, count, s.bearer, d, sdu[k:] + mac)
        return h + sdu + mac

    def _split(self, count: int, pdu: bytes, s: Security | None, d: int) -> tuple[bytes, bytes]:
        """(SDU, MAC-I or nothing) of a PDU of direction ``d``."""
        body = pdu[self.header:]
        if s is not None and s.ciphering:
            k = self.cfg.sdap_header
            body = body[:k] + nea2(s.key_enc, count, s.bearer, d, body[k:])
        if self._has_mac(s):
            return body[:-4], body[-4:]
        return body, b""

    def _sdu(self, count: int, pdu: bytes) -> bytes:
        """The SDU in one of this entity's own PDUs."""
        return self._split(count, pdu, self._keys(self._tx_keys, count), 0 if self.uplink else 1)[0]

    def _count(self, pdu: bytes) -> int | None:
        """COUNT of one of this entity's unacknowledged data PDUs."""
        if not self.cfg.srb and not pdu[0] & 0x80:
            return None
        sn = self._sn(pdu)
        low = next(iter(self.unacked), self.tx_next)          # oldest first
        return low + ((sn - low) & ((1 << self.cfg.sn_bits) - 1))

    def _sn(self, pdu: bytes) -> int:
        return ((pdu[0] & 15) << 8 | pdu[1]) if self.cfg.sn_bits == 12 else ((pdu[0] & 3) << 16 | pdu[1] << 8 | pdu[2])

    def acknowledge(self, pdu: bytes):
        """The RLC AM entity confirmed the delivery of ``pdu``."""
        self.confirm(self._count(pdu))

    def confirm(self, count: int | None):
        """The receiver has the PDU with this COUNT."""
        if self.unacked.pop(count, None) is not None and self.on_confirmed is not None:
            self.on_confirmed(count)

    def recover(self, counts=None):
        """Data recovery (Clause 5.5): send every PDU again whose delivery
        was not confirmed, in ascending COUNT order. ``counts``: only these,
        which were given to an RLC entity that is no longer there."""
        waits = {c for c, _ in self.again}
        more = [c for c in (self.unacked if counts is None else counts) if c in self.unacked and c not in waits]
        self.again = deque(sorted([*self.again, *((c, self.unacked[c]) for c in more)]))

    # -- receiver ---------------------------------------------------------------
    def receive(self, pdu: bytes, now: float) -> list:
        """SDUs delivered to the upper layer by a received PDU."""
        if not pdu or (len(pdu) <= self.header and (self.cfg.srb or pdu[0] & 0x80)):
            return []
        if not self.cfg.srb and not pdu[0] & 0x80:
            self._control(pdu)
            return []
        self.stats["rx_pdus"] += 1
        bits, w = self.cfg.sn_bits, self.window
        sn, hfn, ref = self._sn(pdu), self.rx_deliv >> self.cfg.sn_bits, self.rx_deliv & ((1 << bits) - 1)
        if sn < ref - w:
            hfn += 1
        elif sn >= ref + w:
            hfn -= 1
        count = (hfn << bits) | sn if hfn >= 0 else -1
        if count < 0:
            return []
        if self.cfg.srb:
            self.last = (count, pdu)
        sdu = self._open(count, pdu, self._keys(self._rx_keys, count))
        if sdu is None:
            self.stats["integrity_failures"] += 1
            return []
        if count < self.rx_deliv or count in self.rx or count in self._early:
            self.stats["rx_duplicates"] += 1
            return []
        out = []
        self.rx_next = max(self.rx_next, count + 1)
        if self.cfg.out_of_order:
            out.append(sdu)
            self._early.add(count)
        else:
            self.rx[count] = sdu
        if count == self.rx_deliv:
            out += self._deliver(count)
        if self.t_reordering < math.inf and self.rx_deliv >= self.rx_reord:
            self.t_reordering = math.inf
        out += self._start(now)
        return out

    def _open(self, count: int, pdu: bytes, s: Security | None) -> bytes | None:
        """The SDU in a received PDU, None when its MAC-I is wrong."""
        d = 1 if self.uplink else 0                                   # the peer's direction
        sdu, mac = self._split(count, pdu, s, d)
        if s is not None and s.integrity:
            return sdu if nia2(s.key_int, count, s.bearer, d, pdu[:self.header] + sdu) == mac else None
        return sdu

    def _deliver(self, count: int) -> list:
        """The consecutive SDUs from ``count``; RX_DELIV moves past them."""
        out = []
        while count in self.rx or count in self._early:
            if count in self.rx:
                out.append(self.rx.pop(count))
            self._early.discard(count)
            count += 1
        self.rx_deliv = count
        return out

    def _start(self, now: float) -> list:
        if self.t_reordering < math.inf or self.rx_deliv >= self.rx_next:
            return []
        self.rx_reord = self.rx_next
        if self.cfg.t_reordering == 0:
            return self._expire()
        self.t_reordering = now + self.cfg.t_reordering
        return []

    def _expire(self) -> list:
        """Expiry of t-Reordering (Clause 5.2.2.2)."""
        low = sorted(c for c in self.rx if c < self.rx_reord)
        early = sum(c < self.rx_reord for c in self._early)
        lost = self.rx_reord - self.rx_deliv - len(low) - early
        self.stats["lost"] += lost
        if lost and self.on_lost is not None:
            self.on_lost(lost)
        out = [self.rx.pop(c) for c in low]
        self._early = {c for c in self._early if c >= self.rx_reord}
        return out + self._deliver(self.rx_reord)

    def tick(self, now: float) -> list:
        """Act on expired timers; returns the SDUs that t-Reordering
        releases."""
        self._drop_expired(now)
        if now < self.t_reordering - 1e-9:
            return []
        self.t_reordering = math.inf
        self.stats["reordering_expiries"] += 1
        return self._expire() + self._start(now)

    # -- status report ------------------------------------------------------------
    def status_report(self) -> bytes:
        """PDCP status report (Clause 5.4.1, Figure 6.2.3.1-1): first missing
        COUNT and the bitmap of what was received after it."""
        bits = "".join("1" if c in self.rx or c in self._early else "0"
                       for c in range(self.rx_deliv + 1, self.rx_next))[:8 * (MAX_SDU - 5)]
        bits += "0" * (-len(bits) % 8)
        body = int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""
        return b"\0" + (self.rx_deliv & 0xFFFFFFFF).to_bytes(4, "big") + body

    def send_status_report(self):
        """Queue a status report as the first PDU to transmit."""
        self.control.appendleft(self.status_report())

    def _control(self, pdu: bytes):
        """A control PDU; a status report confirms delivered SDUs (Clause
        5.4.2)."""
        if (pdu[0] >> 4) & 7 or len(pdu) < 5:
            return
        fmc = int.from_bytes(pdu[1:5], "big")
        got = {fmc + 1 + 8 * i + j for i, b in enumerate(pdu[5:]) for j in range(8) if b & (0x80 >> j)}
        gone = {c for c in self.unacked if c < fmc or c in got}
        for c in gone:
            self.confirm(c)
        self.again = deque(x for x in self.again if x[0] not in gone)
