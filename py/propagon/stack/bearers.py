"""Radio bearers and the two protocol ends of a user.

:func:`bearer_for` turns a standardized 5QI into a radio bearer: RLC mode,
timers and logical channel settings. 3GPP leaves this mapping to the
network, so the rules here are Propagon's own; pass a
:class:`BearerConfig` to use others. :class:`UserStack` holds the network
and the UE end of all bearers of one user and turns IP packets into
transport blocks and back.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, replace

from .mac import LCID, LogicalChannel, UeMac, UeMacConfig, decode_bsr, decode_mac_pdu, encode_mac_pdu, prioritize
from .pdcp import PdcpConfig, PdcpEntity
from .rlc import RlcConfig, make_rlc
from .sdap import SdapEntity
from .tables import FiveQI, five_qi

__all__ = ["BearerConfig", "bearer_for", "UserStack", "ip_packets", "ip_tag"]


@dataclass
class BearerConfig:
    """A data radio bearer. ``qos``: its 5QI characteristics (``pdb_s`` and
    ``per`` drive the statistics and the QoS scheduler); ``priority``,
    ``pbr`` (bytes/s), ``bsd`` (s) and ``group``: logical channel settings.
    The bearer's LCID is given by :class:`UserStack` (4 for the first)."""
    qos: FiveQI
    rlc: RlcConfig
    pdcp: PdcpConfig
    priority: int | None = None
    pbr: float = 0.0
    bsd: float = 0.1
    group: int | None = None

    @property
    def mode(self) -> str:
        return self.rlc.mode


def bearer_for(qi: int | FiveQI, harq_s: float = 0.010, **rlc_kw) -> BearerConfig:
    """Radio bearer for a 5QI (Propagon's own rules).

    Acknowledged mode (18-bit SN) when the 5QI asks for an error rate of
    1e-6 or less and leaves at least 50 ms for it; otherwise unacknowledged
    mode, whose packets are discarded at the delay budget. ``harq_s``:
    longest time HARQ needs for one transport block; t-Reassembly must
    outlast it, and the other timers follow: t-Reassembly 2x, t-StatusProhibit
    1x, t-PollRetransmit 4x, t-Reordering 2x (UM) or 30x (AM: a packet
    that RLC still repeats when it expires would be thrown away). GBR flows
    get an infinite prioritised bit rate, the others 8 kbyte/s. ``rlc_kw``
    replaces RLC parameters."""
    q = qi if isinstance(qi, FiveQI) else five_qi(qi)
    if q.per <= 1.01e-6 and q.pdb_s >= 0.05:
        rlc = RlcConfig("AM", 18, t_reassembly=2 * harq_s, t_poll_retransmit=4 * harq_s, t_status_prohibit=harq_s,
                        poll_pdu=64, poll_byte=125_000)
        pdcp = PdcpConfig(18, t_reordering=30 * harq_s)
    else:
        rlc = RlcConfig("UM", 12, t_reassembly=2 * harq_s)
        pdcp = PdcpConfig(12, discard_timer=q.pdb_s, t_reordering=2 * harq_s)
    return BearerConfig(q, replace(rlc, **rlc_kw), pdcp, pbr=math.inf if q.gbr else 8000.0)


# ------------------------------------------------------------------- IP packets
def _ip_header(size: int, ident: int, src: bytes, dst: bytes, sport: int, dport: int) -> bytes:
    h = struct.pack(">BBHHHBBH4s4s", 0x45, 0, size, ident & 0xFFFF, 0x4000, 64, 17, 0, src, dst)
    s = sum(struct.unpack(">10H", h))
    s = (s & 0xFFFF) + (s >> 16)
    s = ~((s & 0xFFFF) + (s >> 16)) & 0xFFFF
    return h[:10] + s.to_bytes(2, "big") + h[12:] + struct.pack(">HHHH", sport, dport, size - 20, 0)


def ip_packets(n_bytes: int, tag: int, mtu: int = 1500, user: int = 0, flow: int = 0, uplink: bool = False) -> list:
    """Split ``n_bytes`` of traffic into IP packets of at most ``mtu`` bytes
    (their headers are part of ``n_bytes``). Packets of 32 bytes or more are
    IPv4/UDP datagrams. The last four bytes of packet i carry ``tag + i``,
    which :func:`ip_tag` reads back."""
    n_bytes = max(int(n_bytes), 4)
    sizes = [mtu] * (n_bytes // mtu) + ([n_bytes % mtu] if n_bytes % mtu else [])
    if len(sizes) > 1 and sizes[-1] < 4:
        sizes[-2], sizes[-1] = sizes[-2] - 4, sizes[-1] + 4
    ue, net = bytes([10, 45, (user >> 8) & 255, user & 255]), bytes([10, 0, 0, 1 + flow % 250])
    src, dst = (ue, net) if uplink else (net, ue)
    out = []
    for i, n in enumerate(sizes):
        t = (tag + i).to_bytes(4, "big")
        if n >= 32:
            out.append(_ip_header(n, tag + i, src, dst, 5000 + flow, 5000 + flow) + bytes(n - 32) + t)
        else:
            out.append(bytes(n - 4) + t)
    return out


def ip_tag(packet: bytes) -> int:
    """The tag of a packet made by :func:`ip_packets`."""
    return int.from_bytes(packet[-4:], "big")


# ------------------------------------------------------------------ both ends
class UserStack:
    """The protocol entities of one user at the network and at the UE.

    ``bearers``: list of :class:`BearerConfig`; flow i has the QoS flow
    identifier i + 1 and by default its own bearer i; ``flow_bearer`` maps
    several flows to one bearer. ``sdap``: bearers carry the one-byte SDAP
    header. ``deliver``: called with (direction, packet, time) for every IP
    packet that leaves the stack at the other end. Directions are ``"DL"``
    and ``"UL"``."""

    def __init__(self, bearers, flow_bearer=None, mac: UeMacConfig | None = None, deliver=None, sdap: bool = True):
        self.bearers = list(bearers)
        fb = list(range(len(self.bearers))) if flow_bearer is None else list(flow_bearer)
        mapping = {f + 1: 4 + b for f, b in enumerate(fb)}
        self.sdap = {"DL": SdapEntity(mapping, headers=sdap),                              # by transmitting end
                     "UL": SdapEntity(mapping, headers=sdap, uplink=True)}
        self.pdcp: dict = {"DL": {}, "UL": {}}
        self.rlc: dict = {"DL": {}, "UL": {}}
        self.channels: dict = {"DL": [], "UL": []}
        order = sorted({b.qos.priority for b in self.bearers})
        for i, b in enumerate(self.bearers):
            lcid = 4 + i
            prio = b.priority if b.priority is not None else min(4 + order.index(b.qos.priority), 16)
            group = b.group if b.group is not None else min(1 + order.index(b.qos.priority), 7)
            cfg = replace(b.pdcp, sdap_header=int(sdap))
            for d in ("DL", "UL"):
                p = PdcpEntity(cfg, uplink=d == "UL", acknowledged=b.mode == "AM")
                kw = dict(on_ack=p.acknowledge) if b.mode == "AM" else {}
                r = make_rlc(b.rlc, p, **kw)
                self.pdcp[d][lcid], self.rlc[d][lcid] = p, r
                self.channels[d].append(LogicalChannel(lcid, r, group, prio, b.pbr, b.bsd))
        self.ue_mac = UeMac(self.channels["UL"], mac)
        self.deliver = deliver or (lambda d, packet, now: None)
        self.stats = dict(dl_pdus=0, dl_padding_bytes=0, dl_bytes=0, ul_bytes=0, malformed=0)
        self._all = [e for d in ("DL", "UL") for e in self.rlc[d].values()]
        self._rx = {d: [(k, self.pdcp["UL" if d == "DL" else "DL"][k]) for k in self.pdcp[d]] for d in ("DL", "UL")}

    # -- transmit ---------------------------------------------------------
    def send(self, d: str, flow: int, packet: bytes, now: float):
        """An IP packet of ``flow`` enters the stack in direction ``d``."""
        lcid, pdu = self.sdap[d].pack(flow + 1, packet)
        self.pdcp[d][lcid].submit(pdu, now)

    def demand(self, d: str, now: float) -> int:
        """Transport block bytes that would empty the buffers of ``d``."""
        return sum(c.demand(now) for c in self.channels[d])

    def build(self, d: str, size: int, now: float) -> tuple[bytes, int]:
        """(MAC PDU of ``size`` bytes, bytes of it that are not padding)."""
        if d == "UL":
            pad = self.ue_mac.stats["padding_bytes"]
            pdu = self.ue_mac.build(size, now)
            self.stats["ul_bytes"] += size
            return pdu, size - (self.ue_mac.stats["padding_bytes"] - pad)
        sdus, room = prioritize(self.channels["DL"], size, now)
        self.stats["dl_pdus"] += 1
        self.stats["dl_padding_bytes"] += room
        self.stats["dl_bytes"] += size
        return encode_mac_pdu(size, sdus), size - room

    # -- receive ------------------------------------------------------------
    def receive(self, d: str, pdu: bytes, now: float) -> dict | None:
        """A MAC PDU of direction ``d`` arrived at the other end; returns the
        buffer sizes of a BSR in it (LCG -> bytes), or None."""
        try:
            sdus, ces, _ = decode_mac_pdu(pdu, uplink=d == "UL")
        except ValueError:
            self.stats["malformed"] += 1
            return None
        other = "UL" if d == "DL" else "DL"                           # the receiving end's entities
        for lcid, s in sdus:
            r = self.rlc[other].get(lcid)
            if r is None:
                self.stats["malformed"] += 1
                continue
            for x in r.receive(s, now):
                self._up(d, lcid, self.pdcp[other][lcid].receive(x, now), now)
        for lcid, body in ces:
            if d == "UL" and LCID.SHORT_TRUNCATED_BSR <= lcid <= LCID.LONG_BSR:
                return decode_bsr(lcid, body)
        return None

    def _up(self, d, lcid, sdus, now):
        sdap = self.sdap["UL" if d == "DL" else "DL"]
        for x in sdus:
            _, packet = sdap.unpack(lcid, x)
            if packet is not None:
                self.deliver(d, packet, now)

    def tick(self, now: float):
        """Let every expired timer act; call once per slot."""
        for e in self._all:
            e.tick(now)
        for d in ("DL", "UL"):
            for lcid, p in self._rx[d]:
                out = p.tick(now)
                if out:
                    self._up(d, lcid, out, now)
        self.ue_mac.tick(now)

    def idle(self) -> bool:
        """Nothing is buffered and no timer runs, so :meth:`tick` would do
        nothing."""
        inf = math.inf
        for d in ("DL", "UL"):
            for p in self.pdcp[d].values():
                if p.queue or p.control or p.t_reordering < inf:
                    return False
            for r in self.rlc[d].values():
                if r.pieces() or getattr(r, "t_reassembly", inf) < inf or getattr(r, "t_poll", inf) < inf:
                    return False
        m = self.ue_mac
        return not (m._had or m.sr_pending or m.t_periodic < inf or m.t_retx < inf)

    def head_delay(self, d: str, now: float) -> list:
        """(bearer, waiting time of its oldest packet) for every bearer with
        waiting data in direction ``d``."""
        out = []
        for b, p in zip(self.bearers, self.pdcp[d].values()):
            t = p.head_time()
            if t is not None:
                out.append((b, now - t))
        return out

    def totals(self) -> dict:
        """Statistics summed over the bearers: ``rlc`` and ``pdcp`` by
        transmitting direction, ``mac``."""
        out = dict(mac=dict(self.stats, **{"ue_" + k: v for k, v in self.ue_mac.stats.items()}))
        for name in ("rlc", "pdcp"):
            for d in ("DL", "UL"):
                t: dict = {}
                for e in getattr(self, name)[d].values():
                    for k, v in e.stats.items():
                        t[k] = t.get(k, 0) + v
                out[f"{name}_{d.lower()}"] = t
        return out
