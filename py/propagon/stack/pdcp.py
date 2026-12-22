"""Packet data convergence protocol (TS 38.323 V19.1.0) of a data or
signalling radio bearer: numbering, optional ciphering and integrity
protection, discard timer, reordering, duplicate detection, status report
and data recovery.

SDUs wait in the entity until the RLC transmitter asks for the next PDU, so
that a packet that expires leaves no gap in the numbering (Clause 5.3 NOTE
2). Not implemented: ROHC, EHC and UDC compression, duplication, split
bearers, PDU sets and the Rel-19 SN gap report.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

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
    that are left out of the ciphering."""
    sn_bits: int = 18
    discard_timer: float = math.inf
    t_reordering: float = 0.1
    out_of_order: bool = False
    srb: bool = False
    security: Security | None = None
    sdap_header: int = 0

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

    def __init__(self, config: PdcpConfig, uplink: bool = False, acknowledged: bool = False):
        self.cfg, self.uplink, self.acknowledged = config, uplink, acknowledged
        self.window = 1 << (config.sn_bits - 1)
        self.header = 2 if config.sn_bits == 12 else 3
        s = config.security
        self.overhead = self.header + (4 if config.srb or (s is not None and s.integrity) else 0)
        # transmitter
        self.queue: deque = deque()                                   # (SDU, arrival time)
        self.queued = 0
        self.control: deque = deque()                                 # control and recovered PDUs go first
        self.tx_next = 0
        self.unacked: dict[int, bytes] = {}                           # COUNT -> PDU
        self.on_discard = None                                        # called with (SDU, time) for expired SDUs
        # receiver
        self.rx: dict[int, bytes] = {}
        self.rx_next = self.rx_deliv = self.rx_reord = 0
        self.t_reordering = math.inf
        self._early: set = set()                                      # delivered out of order
        self.stats = dict(tx_pdus=0, discarded=0, rx_pdus=0, rx_duplicates=0, integrity_failures=0,
                          reordering_expiries=0, lost=0)

    # -- transmitter ----------------------------------------------------------
    def submit(self, sdu: bytes, now: float = 0.0):
        """An SDU from the upper layer; its discardTimer starts."""
        if len(sdu) > MAX_SDU:
            raise ValueError(f"a PDCP SDU has at most {MAX_SDU} bytes")
        self.queue.append((sdu, now))
        self.queued += len(sdu)

    def _drop_expired(self, now: float):
        q, wait = self.queue, self.cfg.discard_timer
        while q and now >= q[0][1] + wait - 1e-9:
            sdu, _ = q.popleft()
            self.queued -= len(sdu)
            self.stats["discarded"] += 1
            if self.on_discard is not None:
                self.on_discard(sdu, now)

    def head_time(self) -> float | None:
        """Arrival time of the oldest SDU that waits, or None."""
        return self.queue[0][1] if self.queue else None

    def waiting(self) -> bool:
        """Something waits for the RLC entity and may be sent."""
        return bool(self.control) or (bool(self.queue) and not self._blocked())

    def _blocked(self) -> bool:
        return self.acknowledged and self.tx_next - next(iter(self.unacked), self.tx_next) >= self.window

    def data_volume(self) -> int:
        """Bytes waiting (Clause 5.6)."""
        return self.queued + sum(map(len, self.control))

    def next_pdu(self, now: float) -> bytes | None:
        """The next PDU for the RLC entity, or None. The transmitter never
        has more than half of the SN space outstanding (Clause 5.2.1)."""
        self._drop_expired(now)
        if self.control:
            return self.control.popleft()
        if not self.queue or self._blocked():
            return None
        sdu, _ = self.queue.popleft()
        self.queued -= len(sdu)
        count = self.tx_next
        self.tx_next += 1
        pdu = self._build(count, sdu)
        if self.acknowledged:
            self.unacked[count] = pdu
        self.stats["tx_pdus"] += 1
        return pdu

    def _head(self, count: int) -> bytes:
        sn = count & ((1 << self.cfg.sn_bits) - 1)
        dc = 0 if self.cfg.srb else 0x80
        return bytes([dc | sn >> 8, sn & 255]) if self.header == 2 else bytes([dc | sn >> 16, (sn >> 8) & 255, sn & 255])

    def _build(self, count: int, sdu: bytes) -> bytes:
        h, s = self._head(count), self.cfg.security
        d = 0 if self.uplink else 1
        mac = b""
        if s is not None and s.integrity:
            mac = nia2(s.key_int, count, s.bearer, d, h + sdu)
        elif self.cfg.srb:
            mac = bytes(4)
        if s is not None and s.ciphering:
            k = self.cfg.sdap_header
            return h + sdu[:k] + nea2(s.key_enc, count, s.bearer, d, sdu[k:] + mac)
        return h + sdu + mac

    def _count(self, pdu: bytes) -> int | None:
        """COUNT of one of this entity's unacknowledged data PDUs."""
        if not self.cfg.srb and not pdu[0] & 0x80:
            return None
        sn = self._sn(pdu)
        low = next(iter(self.unacked), self.tx_next)          # oldest first
        return low + ((sn - low) & ((1 << self.cfg.sn_bits) - 1))

    def _sn(self, pdu: bytes) -> int:
        return ((pdu[0] & 0x0F) << 8 | pdu[1]) if self.header == 2 else ((pdu[0] & 3) << 16 | pdu[1] << 8 | pdu[2])

    def acknowledge(self, pdu: bytes):
        """The RLC AM entity confirmed the delivery of ``pdu``."""
        self.unacked.pop(self._count(pdu), None)

    def recover(self):
        """Data recovery (Clause 5.5): send every PDU again whose delivery
        was not confirmed, in ascending COUNT order."""
        self.control.extend(self.unacked[c] for c in sorted(self.unacked))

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
        sdu = self._open(count, pdu)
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

    def _open(self, count: int, pdu: bytes) -> bytes | None:
        s, h = self.cfg.security, self.header
        d = 1 if self.uplink else 0                                   # the peer's direction
        body = pdu[h:]
        if s is not None and s.ciphering:
            k = self.cfg.sdap_header
            body = body[:k] + nea2(s.key_enc, count, s.bearer, d, body[k:])
        if s is not None and s.integrity:
            body, mac = body[:-4], body[-4:]
            return body if nia2(s.key_int, count, s.bearer, d, pdu[:h] + body) == mac else None
        return body[:-4] if self.cfg.srb else body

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
        self.stats["lost"] += self.rx_reord - self.rx_deliv - len(low) - early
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
        drop = {self.unacked.pop(c) for c in gone}
        self.control = deque(p for p in self.control if p not in drop)
