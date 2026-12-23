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
from collections import deque
from dataclasses import dataclass, replace

from .aqm import QueueConfig
from .mac import LCID, LogicalChannel, UeMac, UeMacConfig, decode_bsr, decode_mac_pdu, encode_mac_pdu, prioritize
from .pdcp import PdcpConfig, PdcpEntity, Security
from .rlc import RlcConfig, RlcTM, make_rlc
from .sdap import SdapEntity
from .slices import Slice
from .tables import FiveQI, five_qi

__all__ = ["BearerConfig", "RadioBearer", "UserStack", "bearer_for", "ip_packets", "ip_tag", "radio_bearers"]


@dataclass
class BearerConfig:
    """A data radio bearer. ``qos``: its 5QI characteristics (``pdb_s`` and
    ``per`` drive the statistics and the QoS scheduler); ``priority``,
    ``pbr`` (bytes/s), ``bsd`` (s) and ``group``: logical channel settings;
    ``slice``: the network slice (:class:`Slice`) of its PDU session.
    The bearer's LCID is given by :class:`UserStack` (4 for the first)."""
    qos: FiveQI
    rlc: RlcConfig
    pdcp: PdcpConfig
    priority: int | None = None
    pbr: float = 0.0
    bsd: float = 0.1
    group: int | None = None
    slice: Slice = Slice()

    @property
    def mode(self) -> str:
        return self.rlc.mode


@dataclass
class RadioBearer:
    """A radio bearer as RRC configures it at both ends. ``kind``: ``"SRB"``
    or ``"DRB"``; ``identity``; ``lcid``; ``rlc`` and ``pdcp`` settings;
    logical channel ``priority``, ``pbr`` (bytes/s), ``bsd`` (s) and
    ``group``; ``flows``: QoS flow identifiers (DRB); ``session``: PDU session;
    ``sdap``: SDAP headers are present; ``ciphered`` and ``integrity``: the
    user data of a DRB are ciphered and integrity protected (signalling
    bearers always are, once security is active)."""
    kind: str
    identity: int
    lcid: int
    rlc: RlcConfig
    pdcp: PdcpConfig
    priority: int = 8
    pbr: float = math.inf
    bsd: float = 0.1
    group: int = 0
    flows: tuple = ()
    session: int = 1
    sdap: bool = True
    ciphered: bool = True
    integrity: bool = False

    @property
    def name(self) -> str:
        """``"SRB1"``, ``"DRB2"`` ..."""
        return f"{self.kind}{self.identity}"


def radio_bearers(bearers, flow_bearer=None, sdap: bool = True) -> list[RadioBearer]:
    """The data radio bearers for a list of :class:`BearerConfig`: DRB i + 1
    on logical channel 4 + i, with priorities from 4 on and logical channel
    groups from 1 on in the order of the 5QI priority levels unless a bearer
    sets its own. Every slice is a PDU session with logical channel groups of
    its own. ``flow_bearer``: bearer index of every traffic flow (flow f has
    the QoS flow identifier f + 1); default one bearer per flow."""
    fb = list(range(len(bearers))) if flow_bearer is None else list(flow_bearer)
    order = sorted({b.qos.priority for b in bearers})
    slices = list(dict.fromkeys(b.slice for b in bearers))
    groups = sorted({(slices.index(b.slice), b.qos.priority) for b in bearers})
    return [RadioBearer(
        "DRB", i + 1, 4 + i, b.rlc, replace(b.pdcp, sdap_header=int(sdap)),
        b.priority if b.priority is not None else min(4 + order.index(b.qos.priority), 16), b.pbr, b.bsd,
        b.group if b.group is not None else min(1 + groups.index((slices.index(b.slice), b.qos.priority)), 7),
        tuple(f + 1 for f, k in enumerate(fb) if k == i), slices.index(b.slice) + 1, sdap=sdap, ciphered=False)
        for i, b in enumerate(bearers)]


def bearer_for(qi: int | FiveQI, harq_s: float = 0.010, queue: QueueConfig | None = None,
               slice: Slice | None = None, **rlc_kw) -> BearerConfig:
    """Radio bearer for a 5QI (Propagon's own rules).

    Acknowledged mode (18-bit SN) when the 5QI asks for an error rate of
    1e-6 or less and leaves at least 50 ms for it; otherwise unacknowledged
    mode, whose packets are discarded at the delay budget. ``harq_s``:
    longest time HARQ needs for one transport block; t-Reassembly must
    outlast it, and the other timers follow: t-Reassembly 2x, t-StatusProhibit
    1x, t-PollRetransmit 4x, t-Reordering 2x (UM) or 30x (AM: a packet
    that RLC still repeats when it expires would be thrown away). GBR flows
    get an infinite prioritised bit rate, the others 8 kbyte/s. ``queue``:
    limit and management of the queue at the transmitting end, by default it
    takes everything; ``slice``: its network slice; ``rlc_kw`` replaces RLC
    parameters."""
    q = qi if isinstance(qi, FiveQI) else five_qi(qi)
    if q.per <= 1.01e-6 and q.pdb_s >= 0.05:
        rlc = RlcConfig("AM", 18, t_reassembly=2 * harq_s, t_poll_retransmit=4 * harq_s, t_status_prohibit=harq_s,
                        poll_pdu=64, poll_byte=125_000)
        pdcp = PdcpConfig(18, t_reordering=30 * harq_s)
    else:
        rlc = RlcConfig("UM", 12, t_reassembly=2 * harq_s)
        pdcp = PdcpConfig(12, discard_timer=q.pdb_s, t_reordering=2 * harq_s)
    pdcp.queue = queue
    return BearerConfig(q, replace(rlc, **rlc_kw), pdcp, pbr=math.inf if q.gbr else 8000.0, slice=slice or Slice())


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
_OTHER = {"DL": "UL", "UL": "DL"}


class UserStack:
    """The protocol entities of one user at the network and at the UE.

    ``bearers``: list of :class:`BearerConfig`; flow i has the QoS flow
    identifier i + 1 and by default its own bearer i; ``flow_bearer`` maps
    several flows to one bearer. ``sdap``: bearers carry the one-byte SDAP
    header. ``deliver``: called with (direction, packet, time) for every IP
    packet that leaves the stack at the other end. Directions are ``"DL"``
    and ``"UL"``.

    With ``connect=False`` the user starts without bearers. Connection
    control then sets up each end on its own (:meth:`configure`,
    :meth:`release`); an end is named by the direction in which it transmits,
    ``"DL"`` for the network and ``"UL"`` for the phone. ``control`` is
    called with (direction, logical channel, message, time) for messages that
    arrive on the common control channel (0) and the signalling bearers (1 to
    3), ``element`` with (direction, LCID, body, time) for MAC control
    elements other than buffer status reports."""
    pdcp_entity = PdcpEntity

    def __init__(self, bearers, flow_bearer=None, mac: UeMacConfig | None = None, deliver=None, sdap: bool = True,
                 connect: bool = True, control=None, element=None):
        self.bearers = list(bearers)
        self.slices = {4 + i: b.slice for i, b in enumerate(self.bearers)}
        self.sdap = {"DL": SdapEntity(headers=set()), "UL": SdapEntity(headers=set(), uplink=True)}
        self.pdcp: dict = {"DL": {}, "UL": {}}
        self.rlc: dict = {"DL": {}, "UL": {}}
        self.channels: dict = {"DL": [], "UL": []}
        self._paused: dict = {"DL": [], "UL": []}
        self.elements: deque = deque()                                # downlink MAC control elements to send
        self.ue_mac = UeMac(self.channels["UL"], mac)
        ignore = lambda *_: None                                      # noqa: E731
        self.deliver, self.control, self.element = deliver or ignore, control or ignore, element or ignore
        self.stats = dict(dl_pdus=0, dl_padding_bytes=0, dl_bytes=0, ul_bytes=0, malformed=0)
        self._past: list = []                                         # (layer, direction, statistics) of the released
        self._all, self._rx = [], {"DL": [], "UL": []}
        self.content: list = []                                       # (LCID, MAC SDU) of the last downlink PDU
        self.meter, self.user = None, 0                               # who counts, see propagon.stack.meter
        self.on_discard = None                                        # called with (packet, time) for discarded packets
        if connect:
            for b in radio_bearers(self.bearers, flow_bearer, sdap):
                for d in ("DL", "UL"):
                    self.configure(d, b)

    # -- bearers ------------------------------------------------------------
    def configure(self, end: str, b: RadioBearer, security: Security | None = None, on_failure=None, upper=None):
        """Set up a bearer at one ``end``. ``on_failure``: called when an
        SDU reached the largest number of RLC retransmissions; ``upper``:
        takes the place of the PDCP entity, for a bearer whose PDCP entity is
        in another base station."""
        if b.lcid in self.rlc[end]:
            raise ValueError(f"logical channel {b.lcid} is in use")
        am = b.rlc.mode == "AM"
        cfg = replace(b.pdcp, sdap_header=int(b.sdap and b.kind == "DRB"), security=security or b.pdcp.security)
        p = upper or self.pdcp_entity(cfg, uplink=end == "UL", acknowledged=am)
        r = make_rlc(b.rlc, p, **(dict(on_ack=p.acknowledge, on_failure=on_failure) if am else {}))
        self.pdcp[end][b.lcid], self.rlc[end][b.lcid] = p, r
        self.channels[end].append(LogicalChannel(b.lcid, r, b.group, b.priority, b.pbr, b.bsd))
        if b.kind == "DRB" and upper is None:
            head = int(b.sdap)
            p.on_discard = lambda sdu, now: self._discarded(sdu[head:], now)
            s = self.sdap[end]
            s.mapping.update({q: b.lcid for q in b.flows})
            if b.sdap:
                s.headers.add(b.lcid)
        if self.meter is not None:
            self.meter.watch(self.user, end, b.lcid)
        self._index()

    def release(self, end: str, lcids=None, now: float = 0.0):
        """Remove bearers (default: all) and the common control channel at
        one ``end``; what they hold is lost."""
        for k in list(self.rlc[end]) if lcids is None else lcids:
            if k in self.pdcp[end]:
                p = self.pdcp[end].pop(k)
                self._past.append(("pdcp", end, p.stats))
                if k >= 4:
                    head = int(k in self.sdap[end].headers)
                    for sdu in p.held():
                        self._discarded(sdu[head:], now)
            self._past.append(("rlc", end, self.rlc[end].pop(k).stats))
            s = self.sdap[end]
            s.mapping = {q: x for q, x in s.mapping.items() if x != k}
            s.headers.discard(k)
        self.channels[end][:] = [c for c in self.channels[end] if c.lcid in self.rlc[end]]
        self._paused[end] = [c for c in self._paused[end] if c.lcid in self.rlc[end]]
        if end == "DL":
            self.elements.clear()
        self._index()

    def pause(self, end: str, keep=()):
        """Suspend the bearers of one ``end``, except the logical channels in
        ``keep`` and the common one: they take data but send nothing."""
        out = [c for c in self.channels[end] if c.lcid and c.lcid not in keep]
        self._paused[end] += out
        self.channels[end][:] = [c for c in self.channels[end] if c not in out]

    def resume(self, end: str, lcids=None):
        """Let suspended bearers (default: all) go on."""
        out = [c for c in self._paused[end] if lcids is None or c.lcid in lcids]
        self._paused[end] = [c for c in self._paused[end] if c not in out]
        self.channels[end][:] = sorted(self.channels[end] + out, key=lambda c: c.lcid)

    def renew(self, end: str, lcid: int, security: Security | None, now: float):
        """Re-establish RLC and PDCP of a bearer at one ``end`` with new
        keys. An acknowledged data bearer reports at once what it has."""
        self.rlc[end][lcid].reestablish()
        p = self.pdcp[end][lcid]
        self._up(_OTHER[end], lcid, p.reestablish(security), now)
        if p.acknowledged and lcid >= 4:
            p.send_status_report()

    def suspend(self, end: str, now: float):
        """The connection goes to sleep: suspend every bearer and keep the
        packets that were not sent."""
        for lcid, p in self.pdcp[end].items():
            self.rlc[end][lcid].reestablish()
            self._up(_OTHER[end], lcid, p.reestablish() if lcid < 4 else p.suspend(now), now)
        self.pause(end)

    def common(self, message: bytes):
        """Queue a downlink message on the common control channel (SRB0,
        transparent mode)."""
        if 0 not in self.rlc["DL"]:
            self.rlc["DL"][0] = r = RlcTM(RlcConfig("TM"))
            self.channels["DL"].append(LogicalChannel(0, r, 0, 0))
            self._index()
        self.rlc["DL"][0].submit(message)

    def quiet(self):
        """Forget what waits outside the bearers: downlink control elements
        and messages on the common control channel."""
        self.elements.clear()
        if 0 in self.rlc["DL"]:
            self.rlc["DL"][0].reestablish()

    def _index(self):
        self._all = [e for d in ("DL", "UL") for e in self.rlc[d].values()]
        self._rx = {d: list(self.pdcp[_OTHER[d]].items()) for d in ("DL", "UL")}

    def _discarded(self, sdu: bytes, now: float):
        if self.on_discard is not None:
            self.on_discard(sdu, now)

    # -- transmit ---------------------------------------------------------
    def send(self, d: str, flow: int, packet: bytes, now: float):
        """An IP packet of ``flow`` enters the stack in direction ``d``."""
        lcid, pdu = self.sdap[d].pack(flow + 1, packet)
        if self.meter is not None and d == "DL":
            self.meter.entered(self.user, lcid, len(pdu))
        self.pdcp[d][lcid].submit(pdu, now)

    def signalling(self, d: str) -> bool:
        """Does signalling wait for its transmission in direction ``d``?"""
        return bool(self.elements and d == "DL") or any(
            c.lcid < 4 and (c.rlc.pieces() or (c.rlc.source is not None and c.rlc.source.waiting()))
            for c in self.channels[d])

    def demand(self, d: str, now: float) -> int:
        """Transport block bytes that would empty the buffers of ``d``."""
        n = sum(c.demand(now) for c in self.channels[d])
        return n + sum(1 + len(body) for _, body in self.elements) if d == "DL" and self.elements else n

    def waiting(self, d: str, now: float) -> dict:
        """Like :meth:`demand`, by network slice; None: signalling."""
        out: dict = {}
        for c in self.channels[d]:
            n = c.demand(now)
            if n:
                s = self.slices.get(c.lcid)
                out[s] = out.get(s, 0) + n
        if d == "DL" and self.elements:
            out[None] = out.get(None, 0) + sum(1 + len(body) for _, body in self.elements)
        return out

    def build(self, d: str, size: int, now: float, first=(), parts=None) -> tuple[bytes, int]:
        """(MAC PDU of ``size`` bytes, bytes of it that are not padding).
        ``first``: control elements that must be in an uplink PDU;
        ``parts``: slice -> share of a downlink PDU that it may fill."""
        if d == "UL":
            pad = self.ue_mac.stats["padding_bytes"]
            pdu = self.ue_mac.build(size, now, first)
            self.stats["ul_bytes"] += size
            return pdu, size - (self.ue_mac.stats["padding_bytes"] - pad)
        ces, room = [], size
        while self.elements and room > len(self.elements[0][1]):
            ces.append(self.elements.popleft())
            room -= 1 + len(ces[-1][1])
        sdus, room = prioritize(self.channels["DL"], room, now) if parts is None else self._portions(parts, room, now)
        self.content = sdus
        self.stats["dl_pdus"] += 1
        self.stats["dl_padding_bytes"] += room
        self.stats["dl_bytes"] += size
        return encode_mac_pdu(size, sdus, ces), size - room

    def _portions(self, parts: dict, room: int, now: float) -> tuple[list, int]:
        """Fill ``room`` bytes: signalling, the share of every slice, and
        with what is left anything."""
        out, total = [], room
        for s, share in [(None, 1.0), *((s, x) for s, x in parts.items() if s is not None)]:
            most = min(int(total * share), room)
            sdus, left = prioritize([c for c in self.channels["DL"] if self.slices.get(c.lcid) == s], most, now)
            out += sdus
            room -= most - left
        sdus, room = prioritize(self.channels["DL"], room, now)
        return out + sdus, room

    # -- receive ------------------------------------------------------------
    def receive(self, d: str, pdu: bytes, now: float) -> dict | None:
        """A MAC PDU of direction ``d`` arrived at the other end; returns the
        buffer sizes of a BSR in it (LCG -> bytes), or None."""
        try:
            sdus, ces, _ = decode_mac_pdu(pdu, uplink=d == "UL")
        except ValueError:
            self.stats["malformed"] += 1
            return None
        bsr = None
        for lcid, body in ces:
            if d == "UL" and LCID.SHORT_TRUNCATED_BSR <= lcid <= LCID.LONG_BSR:
                bsr = decode_bsr(lcid, body)
            else:
                self.element(d, lcid, body, now)
        for lcid, s in sdus:
            if lcid in (LCID.CCCH, LCID.CCCH_48):
                self.control(d, 0, s, now)
            else:
                self._take(d, lcid, s, now)
        return bsr

    def _take(self, d: str, lcid: int, sdu: bytes, now: float):
        """A MAC SDU of direction ``d`` goes up at the other end."""
        end = _OTHER[d]
        r = self.rlc[end].get(lcid)
        if r is None:
            self.stats["malformed"] += 1
            return
        for x in r.receive(sdu, now):
            p = self.pdcp[end].get(lcid)                               # a message before may have released it
            if p is not None:
                self._up(d, lcid, p.receive(x, now), now)

    def _up(self, d, lcid, sdus, now):
        if lcid < 4:
            for x in sdus:
                self.control(d, lcid, x, now)
            return
        if self.meter is not None and d == "UL":
            self.meter.left(self.user, lcid, sdus)
        sdap = self.sdap[_OTHER[d]]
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
        if self.ue_mac is not None:
            self.ue_mac.tick(now)

    def idle(self) -> bool:
        """Nothing is buffered and no timer runs, so :meth:`tick` would do
        nothing."""
        inf = math.inf
        if self.elements:
            return False
        for d in ("DL", "UL"):
            if any(p.busy() for p in self.pdcp[d].values()):
                return False
            for r in self.rlc[d].values():
                if r.pieces() or getattr(r, "t_reassembly", inf) < inf or getattr(r, "t_poll", inf) < inf:
                    return False
        m = self.ue_mac
        return m is None or not (m._had or m.sr_pending or m.t_periodic < inf or m.t_retx < inf)

    def head_delay(self, d: str, now: float) -> list:
        """(bearer, waiting time of its oldest packet) for every data bearer
        with waiting data in direction ``d``."""
        out = []
        for lcid, p in self.pdcp[d].items():
            t = p.head_time() if lcid >= 4 else None
            if t is not None:
                out.append((self.bearers[lcid - 4], now - t))
        return out

    def totals(self) -> dict:
        """Statistics summed over the bearers: ``rlc`` and ``pdcp`` by
        transmitting direction, ``mac``."""
        ue = {} if self.ue_mac is None else self.ue_mac.stats
        out = dict(mac=dict(self.stats, **{"ue_" + k: v for k, v in ue.items()}))
        for name in ("rlc", "pdcp"):
            for d in ("DL", "UL"):
                t: dict = {}
                for stats in ([e.stats for e in getattr(self, name)[d].values()]
                              + [x for layer, way, x in self._past if (layer, way) == (name, d)]):
                    for k, v in stats.items():
                        t[k] = t.get(k, 0) + v
                out[f"{name}_{d.lower()}"] = t
        return out
