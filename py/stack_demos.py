"""Functions behind the network stack demos on propagon.github.io/stack/.

Each returns plain Python lists/dicts for the page. They run the real
``propagon.stack`` package in the browser (Pyodide); nothing is precomputed.
"""
import ast
import contextlib
import io
import math
import struct
import time
import traceback

import numpy as np

import propagon
from propagon import oran
from propagon import stack as st
from propagon.cosim import CoSimulation, LiveCells
from propagon.realtime import Pacer, WallClock
from propagon.scenarios import get_scenario
from propagon.stack import ip
from propagon.stack.cli import bench_for
from propagon.stack.tables import l2_tables
from propagon.system import FTPModel3, Network, Packets, PeriodicTraffic, VoIPTraffic, XRTraffic
from propagon.system.mobility import NetworkPropagation


def _f(x, nd=3):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in np.asarray(x, float).ravel()]


def _cdf(v, share=1.0, n=80):
    """Points of the CDF of ``v``; it ends at ``share`` (delivered)."""
    v = np.sort(np.asarray(v, float))
    if not v.size:
        return dict(x=[0.0], y=[0.0])
    q = np.linspace(0, 1, n)
    return dict(x=_f(np.quantile(v, q)), y=_f(q * share))


# ---------------------------------------------------------- one packet, byte by byte
_CE = {st.LCID.SHORT_BSR: "Short BSR", st.LCID.LONG_BSR: "Long BSR", st.LCID.SHORT_TRUNCATED_BSR: "Short truncated BSR",
       st.LCID.LONG_TRUNCATED_BSR: "Long truncated BSR"}


def _hex(b, n=24):
    return b[:n].hex(" ") + (" ..." if len(b) > n else "")


def _part(layer, data, text):
    return dict(layer=layer, n=len(data), hex=_hex(data), text=text)


def _sdu_parts(body, so, bearer, uplink):
    """The bytes ``so`` .. of a PDCP PDU by layer: PDCP and SDAP header,
    IP/UDP header, data."""
    h = 2 if bearer.pdcp.sn_bits == 12 else 3
    edges = [("PDCP", h), ("SDAP", h + 1), ("IP", h + 1 + 28), ("data", 1 << 30)]
    out, low = [], 0
    for layer, high in edges:
        a, b = max(so, low), min(so + len(body), high)
        if a < b:
            x = body[a - so:b - so]
            whole = a == low and b == high
            if layer == "PDCP":
                sn = int.from_bytes(x, "big") & ((1 << bearer.pdcp.sn_bits) - 1)
                text = f"data, sequence number {sn}" if whole else "part of the header"
            elif layer == "SDAP":
                text = f"QoS flow {x[0] & 0x3F}"
            elif layer == "IP":
                text = "IPv4 and UDP headers" if whole else "part of the IPv4 and UDP headers"
            else:
                text = f"bytes {a - low} to {b - low - 1} of the application data"
            out.append(_part(layer, x, text))
        low = high
    return out


def dissect(pdu, bearer, uplink):
    """The parts of a MAC PDU in their order on the air."""
    out, pos = [], 0
    sdus, ces, pad = st.decode_mac_pdu(pdu, uplink)
    for lcid, s in sdus:
        n = 2 if len(s) < 256 else 3
        out.append(_part("MAC", pdu[pos:pos + n], f"logical channel {lcid}, length {len(s)}"))
        pos += n
        if bearer.mode == "AM" and not s[0] & 0x80:
            ack, nacks = st.decode_status(s, bearer.rlc.sn_bits)
            text = f"status report: all received before number {ack}" if not nacks else \
                f"status report up to number {ack}, missing: " + ", ".join(
                    f"{k.sn}" + (f" (bytes {k.start} to {'the end' if k.end == 65535 else k.end})" if k.start is not None
                                 else "") for k in nacks)
            out.append(_part("RLC", s, text))
        else:
            h = st.decode_header(s, bearer.mode, bearer.rlc.sn_bits)
            kind = ("whole packet", "first segment", "last segment", "middle segment")[h["si"]]
            text = kind + ("" if h["sn"] is None else f", number {h['sn']}") + (f", from byte {h['so']}" if h["so"] else "")
            out.append(_part("RLC", s[:h["size"]], text + (", poll" if h["poll"] else "")))
            out += _sdu_parts(s[h["size"]:], h["so"], bearer, uplink)
        pos += len(s)
    for lcid, body in ces:
        n = len(pdu) - pad - pos
        got = st.decode_bsr(lcid, body)
        text = _CE.get(lcid, f"control element {lcid}") + ": " + (", ".join(
            f"group {g} has " + ("data" if v is None else f"up to {v} bytes") for g, v in got.items() if v != 0)
            or "nothing waits")
        out.append(_part("CE", pdu[pos:pos + n], text))
        pos += n
    if pad:
        out.append(_part("pad", pdu[len(pdu) - pad:], "padding"))
    return out


def journey(direction="UL", qi=9, packets=2, size=300, block=250, lose=2, max_ms=400):
    """Follow a few IP packets through the stack of one user. A transport
    block can go out every millisecond; the ``lose``-th block with data is
    lost on the air (0: none)."""
    t0 = time.time()
    d, back = direction, "DL" if direction == "UL" else "UL"
    bearer = st.bearer_for(int(qi))
    ev, now = [], [0.0]
    got = {}

    def deliver(way, packet, t):
        k = st.ip_tag(packet)
        got[k] = t
        ev.append(dict(t=round(1e3 * t, 2), kind="deliver", dir=way, text=f"packet {k} arrives ({len(packet)} bytes)"))

    user = st.UserStack([bearer], deliver=deliver)
    view = st.UplinkView(sr_grant=int(block))
    sent = []
    for i in range(int(packets)):
        sent.append(st.ip_packets(int(size), tag=i + 1, mtu=9000, uplink=d == "UL")[0])
        user.send(d, 0, sent[-1], 0.0)
    ev.append(dict(t=0.0, kind="packet", dir=d, text=f"{len(sent)} IP packet{'s' if len(sent) > 1 else ''} of "
                                                     f"{len(sent[0])} bytes for a 5QI {int(qi)} bearer"))
    lcid = 4
    entities = [("receiver", user.rlc[back][lcid]), ("transmitter", user.rlc[d][lcid])]
    grants, air, count, quiet = [], [], 0, 0
    lost_kind = None
    step = 1e-3
    while now[0] < max_ms * 1e-3:
        t = now[0]
        busy = False
        # transport blocks decoded by now
        for x in [x for x in air if x[0] <= t + 1e-9]:
            air.remove(x)
            _, way, pdu, order = x
            bsr = user.receive(way, pdu, t)
            if way == "UL" and order is not None:
                view.report(order, bsr, t) if bsr is not None else view.full(order, t)
        # timers
        before = [(n, getattr(e, "t_reassembly", math.inf), getattr(e, "t_poll", math.inf)) for n, e in entities]
        exp = user.pdcp[back][lcid].stats["reordering_expiries"]
        disc = user.pdcp[d][lcid].stats["discarded"]
        silent = d == "UL" and t >= user.ue_mac.t_retx - 1e-9
        mark = len(ev)
        user.tick(t)
        after, ev[mark:] = ev[mark:], []                  # packets that an expired timer lets go come after it
        if silent and user.ue_mac.sr_pending:
            ev.append(dict(t=round(1e3 * t, 2), kind="timer", dir=d,
                           text="retxBSR-Timer expires: the user has data and got no grant for them"))
        for n, reas, poll in before:
            if t >= reas - 1e-9:
                ev.append(dict(t=round(1e3 * t, 2), kind="timer", dir=d, text="t-Reassembly expires: the receiver reports what is missing"
                               if bearer.mode == "AM" else "t-Reassembly expires: the receiver gives the packet up"))
            if t >= poll - 1e-9:
                ev.append(dict(t=round(1e3 * t, 2), kind="timer", dir=d,
                               text="t-PollRetransmit expires: the transmitter asks again"))
        if user.pdcp[back][lcid].stats["reordering_expiries"] > exp:
            ev.append(dict(t=round(1e3 * t, 2), kind="timer", dir=d,
                           text="PDCP t-Reordering expires: later packets go up without the missing one"))
        if user.pdcp[d][lcid].stats["discarded"] > disc:
            ev.append(dict(t=round(1e3 * t, 2), kind="timer", dir=d, text="discardTimer expires: the packet is too old"))
        ev += after
        # what goes out in this millisecond
        for way in (d, back):
            need = user.demand(way, t)
            if way == "UL":
                if user.ue_mac.scheduling_request(t) if view.bytes == 0 and not grants else False:
                    ev.append(dict(t=round(1e3 * t, 2), kind="sr", dir="UL", text="scheduling request"))
                    grants.append(t + step)
                    busy = True
                    continue
                if grants and grants[0] <= t + 1e-9:
                    grants.pop(0)
                    view.request(t)
                    ev.append(dict(t=round(1e3 * t, 2), kind="grant", dir="DL", text=f"grant of {int(block)} bytes"))
                    busy = True
                    continue
                if view.bytes <= 0:
                    continue
                n = int(min(block, math.ceil(view.bytes)))
            elif need <= 0:
                continue
            else:
                n = int(min(block, need))
            n = max(n, 16)
            pdu, used = user.build(way, n, t)
            order = view.granted(n) if way == "UL" else None
            data = way == d and any(bearer.mode == "UM" or s[0] & 0x80 for _, s in st.decode_mac_pdu(pdu, way == "UL")[0])
            count += data
            gone = bool(data and count == int(lose))
            parts = dissect(pdu, bearer, way == "UL")
            ev.append(dict(t=round(1e3 * t, 2), kind="lost" if gone else "block", dir=way, size=n, parts=parts,
                           text=f"transport block of {n} bytes" + (", lost" if gone else "")))
            if gone:
                lost_kind = bearer.mode
            else:
                air.append((t + step, way, pdu, order))
            busy = True
        quiet = 0 if busy or air or grants else quiet + 1
        if (len(got) == len(sent) or bearer.mode == "UM") and user.idle() and not air and not grants and quiet > 2:
            break
        now[0] = round(t + step, 6)
    lat = [1e3 * v for v in got.values()]
    blocks = [e for e in ev if e["kind"] in ("block", "lost")]
    total = sum(e["size"] for e in blocks)
    return dict(events=ev, mode=bearer.mode, service=bearer.qos.service, sent=len(sent), delivered=len(got),
                last_ms=round(max(lat), 1) if lat else None, blocks=len(blocks), bytes=total,
                user_bytes=sum(map(len, sent)), lost=lost_kind, ms=round(1e3 * (time.time() - t0)),
                version=propagon.__version__)


# ------------------------------------------------------------------- latency
def latency(direction="UL", pattern="DDDSU", scs=30, capability=1, symbols=14, p=0.0, access="configured", sr_period=10,
            seconds=8.0, seed=0):
    """Latency of single packets: the analysis of TR 37.910 and the
    simulated stack."""
    t0 = time.time()
    scs, capability, symbols = int(scs), int(capability), int(symbols)
    grant = access if direction == "UL" else "configured"
    mapping = "A" if symbols == 14 or (symbols == 7 and direction == "DL") else "B"
    kw = dict(direction=direction, pattern=pattern, scs_khz=scs, capability=capability, mapping=mapping, symbols=symbols,
              grant=grant)
    one = 1e3 * st.latency_samples(**kw)
    two = 1e3 * st.latency_samples(transmissions=2, **kw)
    n = 200
    v = np.r_[np.quantile(one, (np.arange(n) + 0.5) / n), np.quantile(two, (np.arange(n) + 0.5) / n)]
    w = np.r_[np.full(n, (1 - p) / n), np.full(n, p / n)]
    k = np.argsort(v, kind="stable")
    keep = w[k] > 0
    cx, cy = v[k][keep], np.cumsum(w[k][keep])
    slot = 15.0 / scs
    out = dict(mean_ms=round(1e3 * st.user_plane_latency(p=p, **kw), 3), cdf=dict(x=_f(cx[::4]), y=_f(cy[::4])),
               arrival=dict(x=_f((np.arange(one.size) + 0.5) / one.size * (one.size / 8 / 14) * slot), y=_f(one)),
               slot_ms=slot, mapping=mapping, simulated=None, tr=None)
    d = l2_tables()
    for row in d["latency"]:
        r = dict(zip(d["latency_columns"], row))
        if (r["link"], r["pattern"], r["scs_khz"], r["capability"], r["mapping"], r["symbols"], r["p"]) == (
                direction, pattern, scs, capability, mapping, symbols, p) and grant == "configured":
            out["tr"] = r["ms"]
    if symbols == 14:
        rng = np.random.default_rng(int(seed))
        m = 1500
        pk = Packets(np.zeros(m, int), np.sort(rng.uniform(0, seconds - 0.1, m)), np.full(m, 800.0), np.full(m, np.inf),
                     np.zeros(m, int), ["x"], direction)
        b = st.bearer_for(85)
        b.pdcp.out_of_order = True                     # every packet on its own, as in the analysis
        r = st.ProtocolBench(pk, {"x": b}, pattern=pattern, scs_khz=scs, capability=capability, duration=seconds, bler=p,
                             retx_gain=1e12, seed=int(seed), stack=dict(grant=grant, sr_period=int(sr_period))).run()
        lat = 1e3 * r.ip_latency("x")
        ok = lat[np.isfinite(lat)]
        out["simulated"] = dict(mean_ms=round(float(ok.mean()), 3), p99_ms=round(float(np.quantile(ok, 0.99)), 3),
                                cdf=_cdf(ok, ok.size / lat.size), packets=int(lat.size))
        mac = r.driver.totals()["mac"]
        out["sr"] = int(mac["ue_sr"])
    out.update(ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)
    return out


# ------------------------------------------------------------------ deadlines
def deadlines(users=10, video_mbps=15.0, files=4.0, bler=0.1, seconds=1.0, seed=1):
    """Headsets with video and head pose next to file downloads, with a
    proportional fair and with a QoS-aware scheduler."""
    t0 = time.time()
    U, T = int(users), float(seconds)
    parts = [XRTraffic("VR", rate_mbps=float(video_mbps)).arrivals(U, T, seed=int(seed)).named("video"),
             PeriodicTraffic.pose_ul().arrivals(U, T, seed=int(seed) + 1).named("pose")]
    flows = dict(video=80, pose=3)
    if files > 0:
        parts.append(FTPModel3(float(files), 1e6).arrivals(U, T, seed=int(seed) + 2).named("files"))
        flows["files"] = 9
    pk = Packets.concat(parts)
    out = dict(runs=[])
    for name, sched in (("Proportional fair", "pf"), ("QoS-aware", "qos")):
        r = st.ProtocolBench(pk, flows, n_users=U, duration=T, scheduler=sched, bler=float(bler), seed=int(seed),
                             dl_bits=np.linspace(12000, 40000, U), ul_bits=8000).run()
        f = r.flows()
        pack = r.packets("DL")
        k = pack["flow"] == pack["names"].index("video")
        k &= pack["t"] + 0.010 <= T
        lat = 1e3 * (pack["done"] - pack["t"])[k]
        ok = np.isfinite(lat)
        tot = r.driver.totals()
        o = r.overhead()
        out["runs"].append(dict(
            name=name, load=round(100 * r.use["DL"], 1), video_in_time=round(100 * f["video"]["in_time"], 2),
            video_p99_ms=round(f["video"]["p99_ms"], 2), pose_in_time=round(100 * f["pose"]["in_time"], 2),
            files_mbps=round(f["files"]["goodput_mbps"], 1) if "files" in f else None,
            files_ms=round(f["files"]["p50_ms"], 1) if "files" in f else None, cdf=_cdf(lat[ok], ok.mean()),
            overhead={d: {a: round(100 * b, 1) for a, b in x.items()} for d, x in o.items()}, sr=int(tot["mac"]["ue_sr"]),
            bsr=int(sum(tot["mac"]["ue_bsr_" + x] for x in ("regular", "periodic", "padding"))),
            discarded=int(tot["pdcp_dl"]["discarded"]), retx=int(tot["rlc_dl"]["retx_pdus"]),
            status=int(tot["rlc_dl"]["status_rx"]), lost_blocks=int(tot["lost_blocks"]["DL"])))
    out.update(users=U, budget_ms=10, ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)
    return out


# ------------------------------------------------------------ connect a phone
def _packets(t, n_bytes, name, direction, budget=math.inf):
    """Packets of one phone at the times ``t`` (s)."""
    t = np.atleast_1d(np.asarray(t, float))
    n = len(t)
    return Packets(np.zeros(n, int), t, np.broadcast_to(8.0 * np.asarray(n_bytes, float), (n,)).copy(), np.full(n, budget),
                   np.zeros(n, int), [name], direction)


def _tree(v, depth=0, out=None, most=400):
    """A decoded message as indented lines."""
    out = [] if out is None else out
    pad = "  " * depth
    items = v.items() if isinstance(v, dict) else ((f"[{i}]", x) for i, x in enumerate(v))
    for k, x in items:
        if len(out) >= most:
            break
        if isinstance(x, (dict, list)) and len(x):
            digits = isinstance(x, list) and all(isinstance(q, int) and 0 <= q < 10 for q in x)      # country codes
            if digits:
                out.append(f"{pad}{k}: " + "".join(map(str, x)))
                continue
            out.append(f"{pad}{k}")
            _tree(x, depth + 1, out, most)
        else:
            if isinstance(x, (bytes, bytearray)):
                x = x.hex(" ")
            elif isinstance(x, str) and len(x) > 8 and set(x) <= {"0", "1"}:                         # a bit string
                x = f"0x{int(x, 2):0{-(-len(x) // 4)}x} ({len(x)} bits)"
            out.append(f"{pad}{k}" + ("" if x is None or x == {} else f": {x}"))
    return out


_MESSAGES = {
    "paging": "calls the phone by its temporary identity",
    "rrcSetupRequest": "who asks, and why",
    "rrcResumeRequest": "the number of the stored connection, and a code that proves whose it is",
    "rrcSetup": "a first channel for messages. The block repeats the request, which ends the random access",
    "rrcResume": "the stored connection goes on. The block repeats the request, which ends the random access",
    "rrcSetupComplete": "with the phone's service request to the core network inside",
    "rrcResumeComplete": "the connection is back",
    "securityModeCommand": "which ciphering and integrity protection to use",
    "securityModeComplete": "from now on every message is protected",
    "rrcReconfiguration": "the bearer for the data, what to measure, how to sleep",
    "rrcReconfigurationComplete": "ready for data"}
_CHANNEL = {("DL", "PCCH"): "PCCH", ("UL", "CCCH"): "UL-CCCH", ("DL", "CCCH"): "DL-CCCH", ("UL", "DCCH"): "UL-DCCH",
            ("DL", "DCCH"): "DL-DCCH"}


class _WatchedBench(st.ProtocolBench):
    """A bench without block errors that loses the first ``lose`` preambles
    sent after ``begin`` and notes what the random access does."""
    lose, begin = 0, 0.0

    def _loop(self, drv):
        self.drv, self.seen = drv, []
        return super()._loop(drv)

    def chance(self, u, cell, what, **how):
        d, ok = self.drv, True
        if d.now < self.begin or what not in ("preamble", "response"):
            return 1.0
        c, ra = d.cells[cell], d.links[u].ra
        if what == "preamble":
            ok = sum(e["what"] == "preamble" for e in self.seen) >= self.lose
            end = d.now - c.n2 * c.symbol
            self.seen.append(dict(what=what, t=end, ok=ok, preamble=ra.preamble, power=how["power"],
                                  start=end - c.cell.access.prach.duration))
        else:
            self.seen.append(dict(what=what, t=d.now, ok=True))
        return float(ok)


def _connect(start, suspended, pattern, cycle, lose, seed):
    """One phone that gets a connection for a packet of 200 bytes."""
    rng = np.random.default_rng(int(seed))
    t0 = 2.0 + float(rng.uniform(0, cycle))
    parts = [_packets([t0], 200, "packet", start)]
    flows = dict(packet=9)
    if suspended:                                                     # an earlier packet, then half a second of silence
        parts.append(_packets([0.05], 200, "before", "UL"))
        flows["before"] = 9
    b = _WatchedBench(Packets.concat(parts), flows, duration=t0 + 2 * cycle + 1.0, pattern=pattern, bler=0.0,
                      seed=int(seed), scs_khz=15 if pattern == "FDD" else 30, stack=dict(record=True),
                      control=st.ControlConfig(paging_cycle=cycle, inactivity=0.5))
    b.lose, b.begin = int(lose), t0
    r = b.run()
    d, link = r.driver, r.driver.links[0]
    ms = lambda t: round(1e3 * (t - t0), 2)  # noqa: E731
    c = next(c for c in r.connections() if c.asked >= t0)
    done = c.first
    ev = [dict(t=0.0, kind="packet", dir=start, text="a packet of 200 bytes waits " +
               ("in the network" if start == "DL" else "in the phone"))]
    sent = [e for e in b.seen if e["what"] == "preamble"]
    for i, e in enumerate(sent):
        ev.append(dict(t=ms(e["t"]), kind="preamble" if e["ok"] else "lost", dir="UL",
                       text=f"preamble {e['preamble']}" + ("" if e["ok"] else ", not heard"),
                       note="a short signal that needs no permission" if i == 0 else
                       "no answer came, so the phone tries again with more power"))
    for t, way, u, h, n, pdu, kind, rnti, ue in d.log:
        if kind == 2 and t0 <= t < done:
            (rar,), _ = st.decode_rar(pdu)
            ev.append(dict(t=ms(t + d.clock.slot_s), kind="response", dir="DL", size=len(pdu), hex=_hex(pdu, 60),
                           text="random access response",
                           note=f"heard preamble {rar.preamble}. The phone gets the temporary number {rar.tc_rnti:#06x} and "
                                "an uplink slot",
                           tree=[f"preamble: {rar.preamble}", f"timing advance: {rar.ta}",
                                 f"uplink grant: {rar.grant.bytes(b.cell.prbs)} bytes, MCS {rar.grant.mcs}",
                                 f"temporary C-RNTI: {rar.tc_rnti:#06x}"]))
    n_bytes = msgs = 0
    for m in r.messages():
        if m.received is None or not t0 <= m.received <= done + 1e-3 or m.name == "rrcRelease":
            continue
        name, value, _ = st.read_message(_CHANNEL[m.direction, m.channel], m.data)
        ev.append(dict(t=ms(m.received), kind="message", dir=m.direction, size=len(m.data), hex=_hex(m.data, 120),
                       text=name[:3].upper() + name[3:] if name.startswith("rrc") else name[0].upper() + name[1:],
                       note=_MESSAGES.get(name, ""), tree=_tree(value) if isinstance(value, dict) else []))
        n_bytes, msgs = n_bytes + len(m.data), msgs + 1
    ev.append(dict(t=ms(done), kind="deliver", dir=start, text="the packet arrives " +
                   ("at the phone" if start == "DL" else "in the network")))
    order = dict(packet=0, message=1, response=1, preamble=1, lost=1, deliver=2)
    ev.sort(key=lambda e: (e["t"], order[e["kind"]]))
    # what the time went for
    got = {m.name: m.received for m in r.messages() if m.received is not None and m.received >= t0}
    called = got.get("paging", t0)
    reached = next(t for t, _ in link.arrivals if t >= t0)
    marks = [("Waiting for the call", t0, called), ("Random access", called, reached)]
    if "securityModeComplete" in got:
        safe = got["securityModeComplete"]
        marks += [("Connection", reached, c.connected), ("Core network and security", c.connected, safe),
                  ("Data bearer and packet", safe, done)]
    else:
        marks += [("Connection", reached, c.connected), ("Data bearer and packet", c.connected, done)]
    return dict(events=ev, phases=[dict(name=k, ms=round(1e3 * (y - x), 1)) for k, x, y in marks], total_ms=ms(done),
                called_ms=ms(called), busy_ms=round(1e3 * (done - called), 1), messages=msgs, bytes=n_bytes,
                preambles=c.preambles, kind=c.kind)


def connect(start="DL", state="idle", pattern="DDDSU", cycle=1.28, lose=0, seed=1):
    """The messages that bring a phone from idle mode, or from a suspended
    connection, to its first packet; both ways for comparison."""
    t0 = time.time()
    runs = {k: _connect(start, k == "suspended", pattern, float(cycle), lose, seed) for k in ("idle", "suspended")}
    keep = ("phases", "total_ms", "busy_ms", "messages", "bytes")
    out = dict(runs[state], runs={k: {q: v[q] for q in keep} for k, v in runs.items()})
    out.update(cycle=float(cycle), ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)
    return out


# ------------------------------------------------------------- crowded access
def crowded(devices=30000, cell="nr", barring="0.5", seed=1):
    """Devices that wake up within 10 s and share one random access channel,
    without and with access barring (factor ``barring``, 4 s)."""
    t0 = time.time()
    n = int(devices)
    start = st.beta_arrivals(n, 10.0, int(seed))
    runs, edge = [], None
    for factor in [None] + ([float(barring)] if float(barring) > 0 else []):
        bar = None if factor is None else (factor, 4.0)
        load = st.RachLoad.nr(barring=bar) if cell == "nr" else st.RachLoad.study_37868("fdd", barring=bar)
        r = load.run(start, int(seed))
        s, ok = r.summary(), np.isfinite(r.delay)
        done = np.sort((r.start + r.delay)[ok])
        if edge is None or done.size:
            edge = max(edge or 12.0, min(60.0, float(np.quantile(done, 0.995)) if done.size else 12.0))
        runs.append(dict(factor=factor, success=round(100 * s["success"], 1), preambles=round(s["preambles"]["mean"], 2),
                         collisions=round(100 * s["collision_probability"], 1), delay_ms=round(s["delay_ms"]["mean"], 1),
                         wait_s=round(float(r.barred_s.mean()), 1), last_s=round(float(done[-1]), 1), done=done, r=r))
    edge = float(math.ceil(edge / 4) * 4)
    x = np.linspace(0, edge, 121)
    bins = np.linspace(0, edge, 61)
    for q in runs:
        r, done = q.pop("r"), q.pop("done")
        q["through"] = _f(100 * np.searchsorted(done, x, "right") / n, 2)
        m = load.preambles * (r.used * 0 + 1)
        a, b = np.histogram(r.t, bins, weights=r.collided)[0], np.histogram(r.t, bins, weights=m)[0]
        q["collided"] = _f(100 * a / np.maximum(b, 1), 2)
    tr = None
    if cell == "lte":
        k = st.l3_tables()["rach_study"]["fdd"]
        if n in k["devices"]:
            tr = next(v[k["devices"].index(n)] for m, name, v in k["results"]
                      if m == 2 and name == "Access Success Probability")
    return dict(runs=runs, x=_f(x), awake=_f(100 * np.searchsorted(start, x, "right") / n, 2),
                mid=_f((bins[1:] + bins[:-1]) / 2), per_second=round(float(load.prach.sum() / (len(load.prach) * load.slot_s))), preambles=int(load.preambles),
                devices=n, tr=tr, ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)


# ------------------------------------------------------------ sleep and delay
_AWAKE: dict = {}                                                     # runs without sleep, by application and seed


def _application(app, seed):
    """(packets, 5QI, budget in s, seconds, start of the count)"""
    rng = np.random.default_rng(int(seed))
    if app == "video":                                                # 60 frames per second with the jitter of TR 38.838
        n = 4 * 60
        t = 1.010 + np.arange(n) / 60 + np.clip(rng.normal(0, 2e-3, n), -4e-3, 4e-3)
        size = np.round(30e6 / 60 / 8 * np.clip(rng.normal(1, 0.105, n), 0.5, 1.5))
        return _packets(t, size, app, "DL"), 80, 0.015, 5.1
    if app == "voice":
        p = VoIPTraffic().arrivals(1, 9.0, seed=int(seed) + 3)
        return _packets(1.0 + p.t, p.bits / 8, app, "DL"), 1, 0.100, 10.2
    n = 15                                                            # a message every 2 s
    return _packets(1.0 + np.sort(rng.uniform(0, 30.0, n)), 1000, app, "DL"), 9, 0.300, 31.5


def _sleep_run(app, drx, seed):
    p, qi, budget, seconds = _application(app, seed)
    traffic = Packets.concat([p, _packets([0.05], 100, "first", "UL")])                 # the phone connects first
    r = st.ProtocolBench(traffic, {app: qi, "first": 9}, duration=seconds, bler=0.1, seed=int(seed),
                         control=st.ControlConfig(drx=drx, inactivity=math.inf)).run()
    q, slot = r.packets("DL"), r.driver.clock.slot_s
    delay = np.where(np.isnan(q["done"]), np.inf, q["done"] - q["t"])
    a, b = round(1.0 / slot), round((seconds - 0.2) / slot)
    model = st.PowerModel()
    return dict(t=q["t"], done=q["done"], delay=delay, slot=slot, activity=r.driver.activity[0], model=model, budget=budget,
                first=a, power=model.evaluate(r.driver.activity[0][a:b], slot))


def sleeping(app="video", cycle="frame", on=8, start=6, stay=4, seed=1):
    """A phone that sleeps between packets (DRX) against one that is always
    awake: delay, power and what it does slot by slot."""
    t0 = time.time()
    drx = None
    if cycle != "none":
        length = 1 / 60 if cycle == "frame" else 1e-3 * float(cycle)
        drx = st.DrxConfig(length, min(float(on) * 1e-3, length), float(stay) * 1e-3,
                           start=int(start) % math.ceil(1e3 * length))
    if (app, seed) not in _AWAKE:
        _AWAKE[app, seed] = _sleep_run(app, None, seed)
    awake = _AWAKE[app, seed]
    this = _sleep_run(app, drx, seed) if drx else awake
    out = dict(runs=[])
    for name, x in (("always awake", awake), ("with sleep", this)):
        ok, s = x["delay"][np.isfinite(x["delay"])], x["power"].share
        out["runs"].append(dict(
            name=name, power=round(x["power"].power, 1), in_time=round(100 * float(np.mean(x["delay"] <= x["budget"])), 1),
            arrived=round(100 * len(ok) / len(x["delay"]), 1), median_ms=round(1e3 * float(np.median(ok)), 1),
            p95_ms=round(1e3 * float(np.quantile(ok, 0.95)), 1),
            cdf=_cdf(1e3 * ok, len(ok) / len(x["delay"])), share={k: round(100 * v, 1) for k, v in s.items()}))
    # some cycles in detail
    span = {"video": 0.100, "voice": 0.200, "chat": 2.0}[app]
    if drx:
        span = min(max(span, 3 * drx.cycle), 2.0)
    k = np.flatnonzero(this["t"] > 1.0 + (0.8 if app != "chat" else 0.0))[0]
    a = max(this["t"][k] - 0.15 * span, 1.0)
    slot, act = this["slot"], this["activity"]
    i, j = round(a / slot), min(round((a + span) / slot), len(act))
    part, model = act[i:j], this["model"]
    names = ("sleep", "listen", "receive", "send")
    kind = np.where(part == 0, 0, np.where(part & st.drx.PDSCH > 0, 2, np.where(part & (st.drx.PUSCH | st.drx.PUCCH) > 0, 3, 1)))
    level = model.table[part].astype(float)
    whole = model.evaluate(act[this["first"]:], slot)
    depth = {k: p for k, p, *_ in model.sleep}
    for first, count, how in whole.gaps:
        x = first + this["first"] - i
        if x + count > 0 and x < len(level):
            level[max(x, 0):x + count] = depth[how]
    runs, at = [], 0                                                  # [kind, slots, power units]
    for q in range(1, len(part) + 1):
        if q == len(part) or kind[q] != kind[at] or level[q] != level[at]:
            runs.append([names[kind[at]], q - at, round(float(level[at]), 1)])
            at = q
    t = this["t"]
    w = (t < i * slot + span) & (np.where(np.isfinite(this["done"]), this["done"], np.inf) > i * slot)
    shown = [[round(1e3 * (x - i * slot), 2), None if np.isnan(y) else round(1e3 * (y - i * slot), 2),
              bool(z > this["budget"])] for x, y, z in zip(t[w], this["done"][w], this["delay"][w])]
    out.update(span_ms=round(1e3 * (j - i) * slot, 2), slot_ms=1e3 * slot, timeline=runs, packets=shown,
               budget_ms=round(1e3 * awake["budget"]), app=app, count=len(t),
               cycle_ms=None if drx is None else round(1e3 * drx.cycle, 2),
               ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)
    return out


# ----------------------------------------------------- handover during a call
def _levels_on_the_way(speed, seconds, start, shadow_db, seed):
    """RSRP (dBm) every 10 ms of two sites that are 500 m apart, on a road
    30 m beside them: UMa path loss without line of sight at 3.5 GHz, 18 dBm
    per subcarrier, 8 dBi, shadow fading with a correlation distance of 50 m."""
    x = start + speed / 3.6 * np.arange(round(100 * seconds)) / 100
    d = np.stack([np.hypot(x - site, 30.0) for site in (0.0, 500.0)], 1)
    loss, _ = get_scenario("UMa").pathloss(d, np.hypot(d, 23.5), 25.0, 1.5, 3.5, np.zeros(d.shape, bool))
    level = 18.0 + 8.0 - loss
    if shadow_db > 0:
        a = math.exp(-(speed / 3.6 / 100) / 50.0)
        z = np.random.default_rng([int(seed), 7]).standard_normal(level.shape)
        s = np.empty_like(z)
        s[0] = z[0]
        for i in range(1, len(z)):
            s[i] = a * s[i - 1] + math.sqrt(1 - a * a) * z[i]
        level = level + shadow_db * s
    return level


def _dbm(index):
    return index - 156                                                # TS 38.133 Table 10.1.6.1-1


def moving(speed=90, offset=3.0, ttt=160, shadow=0.0, dedicated=True, seed=1):
    """A phone in a call passes the border between two cells."""
    t0 = time.time()
    speed, names = float(speed), {10: "A", 20: "B"}
    v = speed / 3.6
    way = max(min(340.0 / v, 12.0), 120.0 / v, 4.5)                    # seconds of the call, one second before it
    seconds = round(way + 1.0, 1)
    level = _levels_on_the_way(speed, seconds, 250.0 - v * (0.35 * way + 1.0), float(shadow), seed)
    at = np.arange(1.0, seconds - 0.1, 0.020)
    call = Packets.concat([_packets(at, 160, "down", "DL"), _packets(at + 0.010, 160, "up", "UL")])
    cells = [st.NrCell(pci=10, identity=0x100), st.NrCell(pci=20, identity=0x200)]
    r = st.DriveTest(cells, call, {"down": 1, "up": 1}, duration=seconds, traces=[st.RadioTrace(level)], seed=int(seed),
                     control=st.ControlConfig(inactivity=math.inf, offset_db=float(offset), ttt=1e-3 * float(ttt),
                                              dedicated=bool(dedicated))).run()
    t, heard = r.rsrp_dbm(0)
    ev, ordered = [], False
    for m in r.messages():
        name, v, _ = st.read_message(_CHANNEL[m.direction, m.channel], m.data)
        text, tree = None, _tree(v) if isinstance(v, dict) else []
        if name == "measurementReport":
            q = v["measResults"]
            near = q["measResultNeighCells"]["measResultListNR"][0]
            own, other = (x["measResult"]["cellResults"]["resultsSSB-Cell"]["rsrp"]
                          for x in (q["measResultServingMOList"][0]["measResultServingCell"], near))
            b = names[near["physCellId"]]
            text = f"Report: cell {b} at {_dbm(other)} dBm, cell {'A' if b == 'B' else 'B'} at {_dbm(own)} dBm"
        elif name == "rrcReconfiguration" and any("reconfigurationWithSync" in x for x in tree):
            own = any("ra-PreambleIndex" in x for x in tree)
            text = "Handover command" + (", with a preamble for this phone alone" if own else "")
            ordered = m.received is not None
        elif name == "rrcReconfigurationComplete" and ordered:
            text, ordered = "Handover complete", False
        elif name == "rrcReestablishmentRequest":
            text, ordered = "Request to go on with the old connection", False
        elif name == "rrcReestablishment":
            text = "The connection goes on, with new keys"
        if text:
            when = m.sent if name == "measurementReport" else m.received or m.sent
            ev.append(dict(t=round(when, 3), dir=m.direction, text=text, lost=m.received is None, size=len(m.data),
                           hex=_hex(m.data, 120), tree=tree))
    moves = []
    for m in r.moves():
        a, b = names[m.source], None if m.target is None else names[m.target]
        moves.append(dict(kind=m.kind, source=a, target=b, left=round(m.left, 3),
                          arrived=None if m.arrived is None else round(m.arrived, 3),
                          ms=None if m.arrived is None else round(1e3 * m.interruption, 1)))
        ev.append(dict(t=round(m.left, 3), dir=None, text=f"The phone leaves cell {a}" if m.kind == "handover"
                       else f"The link to cell {a} is lost"))
        if m.arrived is not None:
            ev.append(dict(t=round(m.arrived, 3), dir=None, text=f"The phone is in cell {b}"))
    ev.sort(key=lambda e: e["t"])
    # packets: time in the network, and those that never arrived
    late, lost, total, worst = {}, 0, 0, 0.0
    first = r.moves()[0] if r.moves() else None
    lo, hi = (0.0, seconds)
    if first is not None:
        lo, hi = max(first.left - 0.4, 0.0), min((first.arrived or first.left + 0.5) + 0.4, seconds)
    for d in ("DL", "UL"):
        q = r.packets(d)
        delay = 1e3 * (q["done"] - q["t"])
        miss = np.isnan(delay) & (q["t"] < seconds - 0.2)
        lost, total = lost + int(miss.sum()), total + len(delay)
        worst = max(worst, float(np.nanmax(delay)) if np.isfinite(delay).any() else 0.0)
        k = (q["t"] >= lo) & (q["t"] <= hi)
        late[d] = dict(t=_f(q["t"][k]), ms=_f(delay[k], 2), lost=_f(q["t"][k & miss]))
    n = max(1, len(t) // 300)
    return dict(t=_f(t[::n], 2), a=_f(heard[0][::n], 1), b=_f(heard[1][::n], 1), seconds=seconds,
                zoom=[round(lo, 3), round(hi, 3)], moves=moves, events=ev, packets=late, lost=lost, total=total, worst_ms=round(worst, 1),
                failures=[[round(a, 3), why] for a, _, why in r.failures()], ms=round(1e3 * (time.time() - t0)),
                version=propagon.__version__)


# ------------------------------------------------- web pages, downloads, video
_PAGES = {"small": (10_000, [8_000] * 5), "usual": (30_000, [20_000] * 20), "heavy": (80_000, [40_000] * 60)}


def _bench(apps, seconds, mbps, **kw):
    """One cell (30 kHz, DDDSU) that carries ``mbps`` Mbit/s in the downlink
    and half of it in the uplink; 10 % of the blocks fail at first."""
    bits = mbps * 1e6 * 0.5e-3 / 17 / (53 / 70) * 1.11                # 17 groups, 53 of 70 symbols, 1.11 transmissions
    return st.ProtocolBench(apps=apps, duration=seconds, dl_bits=bits, ul_bits=bits / 2, scheduler="qos", **kw)


def _cell(apps, seconds, mbps, **kw):
    return _bench(apps, seconds, mbps, **kw).run()


def _page(page, http, km, mbps, idle=False, twice=False, capture=False):
    main, objects = _PAGES[page]
    way = st.Internet(km)
    seconds = 3.0 + 3 * 8 * (main + sum(objects)) / (mbps * 1e6) + 40 * (0.02 + 2 * way.delay)
    app = st.WebPage(main=main, objects=objects, http=int(http), pages=2 if twice else 1, reading=0.3, start=0.5)
    r = _cell([app], seconds, mbps, internet=way, control=st.ControlConfig() if idle else None, stack=dict(capture=capture))
    return r, r.apps["web"]


def webpage(page="usual", http=2, km=500, mbps=50, idle=False):
    """One web page, object by object, and what would make it faster."""
    t0 = time.time()
    km, mbps, http = float(km), float(mbps), int(http)
    r, w = _page(page, http, km, mbps, idle, capture=True)
    ms = lambda v: None if v is None else round(1e3 * v, 1)           # noqa: E731
    rows = [dict(name=x["object"], size=x["size"], **{k: ms(x[k]) for k in (
        "wanted", "found", "open", "secure", "request", "first", "done")}) for x in w.rows]
    log = [(t - w.start, p) for t, where, p in r.driver.gateway.log if where == "phone"]
    phone = w.phone.address
    down = [(t, len(p)) for t, p in log if st.read_packet(p).dst == phone]
    t, size = np.array([x for x, _ in down]), np.cumsum([n for _, n in down])
    grid = np.linspace(0, w.load_time, 160)
    got = np.r_[0, size][np.searchsorted(t, grid, "right")] / 1e3
    others = [("As set", w.load_time)]
    for name, how in (("The server at the edge of the network", dict(km=0)), ("A cell ten times as fast", dict(mbps=10 * mbps)),
                      ("HTTP/1.1, up to six connections" if http == 2 else "HTTP/2, one connection", dict(http=3 - http)),
                      ("The next page of this site", dict(twice=True)), ("The phone was connected", dict(idle=False))):
        if (name.startswith("The server") and km == 0) or (name.startswith("The phone") and not idle):
            continue
        q = _page(**{**dict(page=page, http=http, km=km, mbps=mbps, idle=idle), **how})[1]
        others.append((name, q.loads[-1]))
    trip = [x["open"] - x["found"] for x in w.rows if x["open"] is not None and x["found"] is not None]
    return dict(rows=rows, load_ms=ms(w.load_time), mos=round(w.mos, 2), connections=len(w.sessions),
                packets=[len(down), len(log) - len(down)], kbytes=round(float(size[-1]) / 1e3), trip_ms=ms(trip[0]) if trip else None,
                kb=dict(t=_f(1e3 * grid, 1), y=_f(got, 1)), others=[dict(name=n, ms=ms(v)) for n, v in others],
                parsing_ms=ms(w.parsing), ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)


def sharing(beside="call", control="cubic", queue="none", bearer="same", mbps=20, km=500, seed=1):
    """A call or a game, and a download that starts after two seconds in the
    same cell."""
    t0 = time.time()
    begin, seconds, mbps, seed = 3.0, 10.0, float(mbps), int(seed)
    b = {"none": None, "limit": st.QueueConfig(limit=int(mbps * 1e6 / 8 * 0.1)), "codel": st.QueueConfig(aqm="codel"),
         "l4s": st.QueueConfig(aqm="l4s")}[queue]
    b = st.bearer_for(9, queue=b)
    own = {"call": 1, "game": 7}[beside] if bearer == "own" else b
    app = (st.Call(qos=own, seed=seed) if beside == "call" else st.Game(qos=own, rate=0.3e6 * mbps, seed=seed))
    r = _cell([app, st.Download(qos=b, start=begin, tcp=st.TcpConfig(control, trace=True))], seconds, mbps,
              internet=st.Internet(float(km)), seed=seed)
    a, d = r.apps[beside], r.apps["download"]
    if beside == "call":
        h = a.heard("DL")
        sent, delay, late = h["sent"], h["arrived"] - h["sent"], h["late"] | np.isnan(h["arrived"])
        play = h["planned"] - h["sent"]
        ways = {k: a.quality("DL", *k) for k in ((0.0, begin), (begin, seconds))}
        q = [dict(mos=round(x["mos"], 2), ms=round(1e3 * x["delay"]), bad=round(100 * (x["late"] + x["lost"]), 1)) for x in ways.values()]
    else:
        f = [x for x in a.frames if x[0] < seconds - 1.0]
        sent = np.array([x[0] for x in f])
        done = np.array([np.nan if x[2] is None else x[2] for x in f], float)
        delay, late, play = done - sent, np.array([not x[3] for x in f]), None
        ways = {k: a.quality(*k) for k in ((0.3, begin), (begin, seconds))}
        q = [dict(mos=round(x["mos"], 2), ms=round(1e3 * (x["up"] + x["down"])), bad=round(100 * (1 - min(x["shown"] / 60, 1)), 1))
             for x in ways.values()]
    tr = d.sender.trace
    t = np.array([x[0] for x in tr])
    grid = np.linspace(begin, seconds, 240)
    k = np.clip(np.searchsorted(t, grid, "right") - 1, 0, None)
    flight = np.array([x[2] for x in tr], float)[k] * d.sender.mss / 1e3
    least = d.sender.min_rtt
    edges, rate = d.rate(0.25)
    return dict(sent=_f(sent, 3), delay=_f(1e3 * delay, 1), late=[bool(x) for x in late],
                play=None if play is None else _f(1e3 * play, 1), quality=q, begin=begin, seconds=seconds,
                flight=dict(t=_f(grid, 3), y=_f(np.where(grid < t[0], np.nan, flight), 1)),
                pipe=round(d.goodput(seconds - 4, seconds) / 8 * least / 1e3, 1), speed=dict(t=_f(edges, 3), y=_f(rate / 1e6, 2)),
                mbps=round(d.goodput(begin + 1, seconds) / 1e6, 1), again=d.sender.stats["retransmissions"],
                ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)


_VIDEO = (0.4e6, 0.8e6, 1.5e6, 3e6, 5e6)


def streaming(dip=60, lasts=15, ahead=15, segment=4, control="cubic", seed=1):
    """A video on a phone that passes a place with poor signal: 10 MHz at
    800 MHz, one cell."""
    t0 = time.time()
    dip, lasts, begin, fall = float(dip), float(lasts), 10.0, 3.0
    seconds = begin + 2 * fall + lasts + 9.0
    t = np.arange(round(100 * seconds)) / 100
    level = -85.0 - dip * np.clip(np.minimum(t - begin, begin + 2 * fall + lasts - t) / fall, 0, 1)
    cell = st.NrCell(pci=10, identity=0x100, fc=0.8e9, scs_khz=15, pattern="FDD", prbs=52)
    r = st.DriveTest([cell], duration=seconds, traces=[st.RadioTrace(level[:, None])], seed=int(seed),
                     apps=[st.Video(ahead=float(ahead), segment=float(segment), enough=float(segment), ladder=_VIDEO,
                                    tcp=st.TcpConfig(control))], control=st.ControlConfig(inactivity=math.inf)).run()
    v = r.apps["video"]
    grid = np.linspace(0, seconds, 300)
    # what is on the screen: (from, to, quality), the stops between them
    shown, at, left = [], 0, float(segment)
    for a, b in v.plays:
        now, b = a, min(b, seconds)
        while now < b - 1e-9 and at < len(v.segments):
            n = min(left, b - now)
            shown.append([round(now, 2), round(now + n, 2), _VIDEO.index(v.segments[at]["rate"])])
            now, left = now + n, left - n
            if left < 1e-9:
                at, left = at + 1, float(segment)
    return dict(loads=[[round(s["asked"], 2), round(s["done"], 2), _VIDEO.index(s["rate"]), round(s["speed"] / 1e6, 1)] for s in v.segments],
                shown=shown, stalls=[[round(a, 2), round(a + n, 2)] for a, n in v.stalls], startup=None if v.startup is None else round(v.startup, 2),
                stalled=round(sum(n for _, n in v.stalls), 1), rate=round(v.average_rate / 1e6, 2), switches=v.switches,
                ladder=[x / 1e6 for x in _VIDEO], seconds=seconds, level=dict(t=_f(t[::10], 1), y=_f(level[::10], 1)),
                store=dict(t=_f(grid, 2), y=_f(np.maximum(v.buffer(grid), 0), 2)), moves=len(r.moves()),
                again=sum(s.server.stats["retransmissions"] for s in v.sessions.values() if s.server is not None),
                ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)


# ------------------------------------------------------------------- O-RAN
_WORK = [st.Slice(2, i) for i in (1, 2, 3)]                           # network slices of customers
_PUBLIC = st.Slice(1, 1)
_VOLUME, _BLOCKS = "DRB.MacSduTransmittedVolumeDL", "RRU.PrbUsedDl"
_NAMES = {"E2setupRequest": "says who it is and what it can measure and do",
          "E2setupResponse": "welcomes the base station",
          "RICsubscriptionRequest": "wants reports",
          "RICsubscriptionResponse": "agrees",
          "RICsubscriptionFailure": "does not agree, and says why",
          "RICindication": "reports what it has measured",
          "RICcontrolRequest": "gives an order",
          "RICcontrolAcknowledge": "has done it",
          "RICcontrolFailure": "could not do it, and says why"}
# what the service models put inside: element -> its type in the measurement model, and in Propagon's control model
_INSIDE = {"ranFunctionDefinition": ("E2SM-KPM-RANfunction-Description", "Control-Function"),
           "ricEventTriggerDefinition": ("E2SM-KPM-EventTriggerDefinition", "Event-Trigger"),
           "ricActionDefinition": ("E2SM-KPM-ActionDefinition", "Action-Definition"),
           "RICindicationHeader": ("E2SM-KPM-IndicationHeader", "Indication-Header"),
           "RICindicationMessage": ("E2SM-KPM-IndicationMessage", "Indication-Message"),
           "RICcontrolHeader": (None, "Control-Header"), "RICcontrolMessage": (None, "Control-Message"),
           "RICcontrolOutcome": (None, "Control-Outcome")}


def _opened(v, function=None):
    """The elements of an E2 message with the parts of the service models decoded."""
    if isinstance(v, dict):
        function = v.get("RANfunctionID", v.get("ranFunctionID", function))
        out = {}
        for k, x in v.items():
            name = _INSIDE[k][function - 1] if k in _INSIDE and function in (1, 2) else None
            if name:
                x = (oran.e2sm_decode if function == 1 else oran.control_asn1().decode)(name, x)
            out[k] = x if name else _opened(x, function)
        return out
    return [_opened(x, function) for x in v] if isinstance(v, list) else v


def _e2(ric, n):
    """The first ``n`` messages between the base station and the controller."""
    return [dict(t=round(1e3 * m.sent, 1), kind="message", dir="UL" if m.up else "DL", text=m.name, size=len(m.data),
                 hex=_hex(m.data, 120), note=("the base station " if m.up else "the controller ") +
                 _NAMES.get(m.name, "sends a message"), tree=_tree(_opened(m.message.elements), most=150))
            for m in ric.log[:n]]


class _Rounds(ast.NodeTransformer):
    """Counts the rounds of all loops, so that an endless one ends."""

    def visit_loop(self, node):
        self.generic_visit(node)
        node.body.insert(0, ast.copy_location(ast.Expr(ast.Call(ast.Name("_round", ast.Load()), [], [])), node.body[0]))
        return node

    visit_While = visit_For = visit_loop


def _read_xapps(code):
    """The xApps of a script: its ``xapps``, or one of every class in it."""
    rounds = [0]

    def count():
        rounds[0] += 1
        if rounds[0] > 2_000_000:
            raise RuntimeError("a loop does not come to an end")
    space = {"__name__": "yours", "_round": count}
    tree = ast.fix_missing_locations(_Rounds().visit(ast.parse(code, "yours")))
    exec(compile(tree, "yours", "exec"), space)
    if "xapps" in space:
        return list(space["xapps"])
    return [x() for x in space.values() if isinstance(x, type) and issubclass(x, oran.XApp) and x.__module__ == "yours"]


_WITHOUT = {}                                                         # results without an xApp, by scenario


def _video_glasses(xapps, downloads, mbps, delay, seconds):
    """Two people with video glasses next to ``downloads`` phones that load files."""
    video = XRTraffic("VR", rate_mbps=mbps).arrivals(2, seconds, seed=1).named("video")
    ric, meter = oran.Ric(xapps, delay=delay), st.Meter()
    r = st.ProtocolBench(video, dict(video=(2, _WORK[0])), n_users=2 + downloads, duration=seconds, rbgs=16, rbg_prbs=4,
                         dl_bits=1250.0, meter=meter, ric=ric,
                         apps=[st.Download(user=2 + i, qos=(9, _PUBLIC)) for i in range(downloads)]).run()
    p = r.packets()
    d, late = 1e3 * (p["done"] - p["t"]), p["t"] > 1.0
    t, used = meter.series("RRU.PrbDl", slice=_WORK[0])
    out = dict(t=_f(p["t"]), delay=_f(d, 1), complete=round(100 * float(np.isfinite(d[late]).mean()), 1),
               p50_ms=round(float(np.median(d[late & np.isfinite(d)])), 1) if np.isfinite(d[late]).any() else None,
               used=dict(t=_f(t), y=_f([0 if x is None else x for x in used])),
               downloads=round(sum(a.goodput(1.0) for a in r.apps.values()) / 1e6, 1))
    return out, ric


def xapp(code, downloads=4, mbps=8, delay_ms=2, seconds=4.0):
    """Runs the xApp of a script in a cell with video glasses and downloads, and the same cell without it."""
    t0, said = time.time(), io.StringIO()
    case = (int(downloads), float(mbps), float(seconds))
    try:
        with contextlib.redirect_stdout(said):
            mine = _read_xapps(code)
            if not mine:
                raise ValueError("there is no class with XApp as its base, and no list called xapps")
            with_it, ric = _video_glasses(mine, case[0], case[1], 1e-3 * float(delay_ms), case[2])
    except Exception as e:
        lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "yours"]
        line = lines[-1] if lines else getattr(e, "lineno", None)
        return dict(error=f"{type(e).__name__}: {e.msg if isinstance(e, SyntaxError) else e}", line=line,
                    said=said.getvalue()[-6000:])
    if case not in _WITHOUT:
        _WITHOUT[case] = _video_glasses([], case[0], case[1], 0.002, case[2])[0]
    shares = [(a.time, r.minimum, r.maximum) for a in ric.actions if a.kind == "shares" and a.outcome == "done"
              for s, r in a.what["shares"].items() if s == _WORK[0]]
    return dict(runs=[_WITHOUT[case], with_it], said=said.getvalue()[-6000:], shares=[[round(float(v), 3) for v in x] for x in shares],
                orders=[len(ric.actions), sum(a.outcome == "done" for a in ric.actions)],
                refused=next((a.reason for a in ric.actions if a.outcome in ("failed", "refused")), ""),
                messages=_e2(ric, 10), traffic=[len(ric.log), sum(len(m.data) for m in ric.log)], seconds=case[2],
                ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)


class _Weaker(st.ProtocolBench):
    """A cell in which the channel of a phone can change."""

    def weaken(self, user, factor):
        self._rate["DL"] = np.where(np.arange(self.n_users) == user, factor, 1.0) * self._rate["DL"]


def promises(first=15, second=10, third=5, rule="soft", every=0.1, event="wall", seconds=6.0):
    """Three customers with a promised speed each in a cell that carries 22 Mbit/s."""
    t0 = time.time()
    promise = [float(first), float(second), float(third)]
    seen = oran.Monitor({x: [oran.Label(slice=s) for s in _WORK] for x in (_VOLUME, _BLOCKS)}, every=0.1)
    guard = [oran.SliceAssurance({s: 1e6 * p for s, p in zip(_WORK, promise)}, rule, every=float(every))] if rule != "none" else []
    half = seconds / 2
    bench = _Weaker(apps=[st.Download(user=u, qos=(9, _WORK[u]), until=half if (event, u) == ("stop", 0) else math.inf)
                          for u in range(3)], n_users=3, duration=seconds, rbgs=16, rbg_prbs=4,
                    dl_bits=np.array([1020.0, 970.0, 920.0]), ric=oran.Ric([seen, *guard]),
                    actions=[(half, lambda b: b.weaken(0, 0.5))] if event == "wall" else [])
    ric = bench.ric
    bench.run()
    rate = [np.nan_to_num(seen.series(_VOLUME, slice=s)[1]) / 100 for s in _WORK]
    used = [np.nan_to_num(seen.series(_BLOCKS, slice=s)[1]) / 64 * 100 for s in _WORK]
    t = seen.series(_VOLUME, slice=_WORK[0])[0]
    smooth = [np.convolve(np.r_[np.full(2, x[0]), x, np.full(2, x[-1])], np.ones(5) / 5, "valid") for x in rate]
    rows = []
    for a, b in ((1.0, half), (half + 0.6, seconds)):                 # before and after the event, without the first moments
        k = (t > a + 0.05) & (t < b + 0.05)
        got = [float(x[k].mean()) for x in rate]
        need = [0.0 if (event, u, a > half) == ("stop", 0, True) else p for u, p in enumerate(promise)]
        rows.append(dict(got=_f(got, 1), missing=round(sum(max(p - x, 0) for p, x in zip(need, got)), 1),
                         kept=[bool(x > 0.95 * p) if p else None for p, x in zip(need, got)], sum=round(sum(got), 1)))
    return dict(t=_f(t), rate=[_f(x, 2) for x in smooth], used=[_f(x, 1) for x in used], promise=promise, rows=rows, half=half,
                orders=sum(a.outcome == "done" for a in ric.actions), traffic=[len(ric.log), sum(len(m.data) for m in ric.log)],
                seconds=seconds, ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)


def _three_carriers(few, more, rush, seconds, xapps):
    """A base station with three carriers; ``more`` phones begin a video call after ``rush`` s."""
    n, cells = few + more, [st.NrCell(pci=i + 1, identity=1600 + i, prbs=24, fc=3.5e9 + i * 50e6) for i in range(3)]
    level = np.sort(np.random.default_rng(4).uniform(-106, -92, (24, 3)), 1)[:, ::-1]
    level = np.array([np.roll(x, u) for u, x in enumerate(level)])[:n]                          # every phone prefers another one
    calls = []
    for k, u, begin in ((few, 0, 0.0), (more, few, rush)):
        if k:
            calls.append(XRTraffic("CG", rate_mbps=1.5, fps=30).arrivals(k, seconds - begin, seed=u + 1).named("video"))
            calls[-1].ue, calls[-1].t = calls[-1].ue + u, calls[-1].t + begin
    ric, meter = oran.Ric(xapps), st.Meter(watts=1.0)                 # power in the units of TR 38.864
    r = st.DriveTest(cells, Packets.concat(calls) if n else None, dict(video=(2, _PUBLIC)) if n else None, n_users=max(n, 1), duration=seconds, load=0.0,
                     scheduler="pf", ric=ric, meter=meter, control=st.ControlConfig(paging_cycle=0.32),
                     traces=[st.RadioTrace(np.tile(x, (int(100 * seconds), 1))) for x in (level if n else [[-90.0] * 3])]).run()
    pairs = lambda v: np.asarray(v, float).reshape(-1, 2).mean(1)  # noqa: E731
    out = dict(blocks=[_f(100 / 24 * pairs(meter.series(_BLOCKS, cell=c)[1]), 1) for c in range(3)],
               power=_f(pairs(sum(meter.series("PEE.AvgPower", cell=c)[1] for c in range(3))), 1),
               on=[[bool(x) for x in r.switched_on[10::20, c]] for c in range(3)], late=None)
    if n:
        p = r.packets()
        d, k = p["done"] - p["t"], p["t"] > np.where(p["ue"] < few, 1.0, rush + 1.0)                      # connected by then
        out["late"] = round(100 * float(np.mean(~(d[k] <= 0.1))), 1)
    return out, ric


def carriers(few=4, more=12, xapps="saver", sleep_below=30, wake_above=60, seconds=10.0):
    """Cells that sleep while others can carry their load, and a rush after 4 s."""
    t0, rush = time.time(), 4.0
    few, more = int(few), int(more)
    if (few, more) not in _WITHOUT:
        _WITHOUT[few, more] = _three_carriers(few, more, rush, seconds, [])[0]
    base = _WITHOUT[few, more]
    mine = [oran.EnergySaver(sleep_below=sleep_below / 100, wake_above=wake_above / 100, patience=1.0, stay_on=5.0, every=0.5)]
    if xapps == "both":
        mine.append(oran.LoadBalancer(high=wake_above / 100, low=wake_above / 100, patience=0.5, every=0.5))
    run, ric = _three_carriers(few, more, rush, seconds, mine)
    events = []
    for a in ric.actions:
        w = a.what
        if a.kind == "power":
            text = f"EnergySaver switches cell {w['cell']} {'on' if w['on'] else 'off'}" + (
                f", {a.moved} phone{'s' * (a.moved != 1)} had to move" if a.moved else "")
        elif a.kind == "handover":
            text = f"{a.xapp} sends phone {w['phone'] + 1} to cell {w['target']}"
        else:
            continue
        events.append(dict(t=round(a.time, 1), text=text + ("" if a.outcome == "done" else f" ({a.outcome}: {a.reason})")))
    return dict(t=_f((np.arange(len(run["power"])) + 0.5) * 0.2, 2), runs=[base, run], rush=rush, events=events,
                saved=round(100 * (1 - sum(run["power"]) / sum(base["power"])), 1), seconds=seconds,
                ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)


# ----------------------------------------------------- two base stations at once
def _say(t, direction, data, text, note="", tree=None, **more):
    """A message as the lists of the page show it; ``t``: ms."""
    return dict(t=round(t, 1), kind="message", dir=direction, size=len(data), hex=_hex(data, 120), text=text, note=note,
                tree=_tree(tree) if isinstance(tree, dict) else [], **more)


def two_stations(mode="split", delay=5, wide=10, event="none", seconds=3.6):
    """A download through a wide cell while the phone passes a small one."""
    t0 = time.time()
    t = np.arange(round(100 * seconds)) / 100
    level = np.interp(t, (0, 0.9, 2.3, 3.0), (-125, -80, -80, -125))
    hand = (1.5, 2.0) if event == "hand" else None                    # it takes 45 dB
    if hand:
        level[(t >= hand[0]) & (t < hand[1])] -= 45
    first = _bench([st.Download()], seconds, float(wide), internet=st.Internet(100), seed=1)
    second = st.DriveTest([st.NrCell(pci=7, fc=28e9, scs_khz=60, prbs=12)], traces=[st.RadioTrace(level[:, None])],
                          duration=seconds, load=0.0, seed=2)
    step, seen = 0.05, []

    def look(net):                                                    # packets that came to the phone over each radio
        seen.append([sum(e.stats["rx_sdus"] for e in d.stacks[0].rlc["UL"].values()) for d in (net.first, net.second)])
    at = np.arange(round(seconds / step) + 1) * step
    at[-1] -= 1e-3
    r = st.DualConnectivity(first, second, path=st.BearerPath(mode), xn=st.XnLink(delay=1e-3 * float(delay)),
                            actions=[(x, look) for x in at]).run()
    a = r.apps["download"]
    each = np.diff(np.array(seen), axis=0).T * (a.sender.mss + 52) * 8e-6 / step
    came = np.array([x[0] for x in a.arrivals])
    pause = np.diff(came[came > 0.3])
    ev = []
    for m in r.messages():
        name, v, _ = st.read_message(_CHANNEL[m.direction, m.channel], m.data)
        tree = _tree(v) if isinstance(v, dict) else []
        text, note = {"rrcReconfiguration": ("What to look for", "a second cell with at least -108 dBm"),
                      "rrcReconfigurationComplete": ("Done", ""),
                      "ulInformationTransferMRDC": ("Report for the second base station",
                                                    "its cell has become too weak"),
                      "scgFailureInformation": ("The second link is lost", "")}.get(name, (name, ""))
        if name == "measurementReport":
            best = v["measResults"]["measResultNeighCells"]["measResultListNR"][0]
            text = f"Report: a cell at {_dbm(best['measResult']['cellResults']['resultsSSB-Cell']['rsrp'])} dBm"
        elif any("secondaryCellGroup" in x for x in tree):
            text, note = "Use a second base station as well", "its whole configuration, in a message of the first one"
        elif any(x.strip().startswith("release") for x in tree):
            text, note = "Go on without the second base station", ""
        ev.append(_say(1e3 * (m.received or m.sent), m.direction, m.data, text, note, v))
    near = None
    for m in r.moves():
        if m.arrived is not None:
            near = near or m.arrived
            ev.append(dict(t=round(1e3 * m.arrived, 1), kind="phone",
                           text="The phone has reached the second base station"))
    gone = next((x for x, what in r.states() if what == "alone" and near and x > near), None)
    ev += [dict(t=round(1e3 * x, 1), kind="phone", bad=True, text="The phone has lost the second base station")
           for x, _, _ in r.failures()]
    ev.sort(key=lambda e: e["t"])
    mean = lambda x, y: round(a.goodput(x, y) / 1e6, 1)  # noqa: E731
    across = r.xn()["to secondary"]
    return dict(t=_f(at[:-1] + step / 2, 3), one=_f(each[0], 1), two=_f(each[1], 1),
                app=[mean(x, x + step) for x in at[:-1]], level=dict(t=_f(t[::3], 2), y=_f(level[::3], 1)),
                alone=mean(0.3, 0.8), both=mean(near + 0.15, 1.45) if near else None, joins=near and round(near, 3),
                leaves=gone and round(gone, 3), hand=hand, covered=mean(*hand) if hand else None,
                pause=round(1e3 * float(pause.max())), events=ev, across=[across["packets"], across["bytes"]],
                again=a.summary()["retransmissions"], seconds=seconds, ms=round(1e3 * (time.time() - t0)),
                version=propagon.__version__)


# --------------------------------------------------------- cars that warn each other
def highway(choice="sensing", size=300, every=100, repeat=1, receiver="mrc", speed=140, seconds=2.0, seed=1):
    """Cars on 2 km of the highway of TR 37.885 send messages to everybody."""
    t0 = time.time()
    road, period = st.Highway(speed_kmh=float(speed)), 1e-3 * float(every)
    cars = st.HighwayChannel(road, seed=int(seed))
    x, v = cars.x.copy(), cars.v[:, 0]
    r = st.Sidelink(cars, st.Messages(size=int(size), period=period, attempts=int(repeat)),
                    st.ResourcePool(periods_ms=(0, int(every))), radio=st.SidelinkRadio(receiver=receiver), mode=choice,
                    seed=int(seed)).run(float(seconds))
    # the messages of the car in the middle, and who hears them
    who, side, shown = int(np.argmin(abs(cars.x - road.length / 2))), road.length / 2, []
    for k in np.flatnonzero(r.sender == who)[:20]:
        now = x + v * cars.step * math.floor(r.born[k] / cars.step + 1e-9)
        at = (now - now[who] + side) % road.length - side
        shown.append(dict(t=round(float(r.born[k]), 3), x=[round(float(q)) for q in at],
                          what=[int(c) for c in r.cause[k]]))
    # what happens to a message over the distance
    edges = np.arange(0.0, 701.0, 25.0)
    meant = r.cause < 255
    d, c = r.distance[meant], r.cause[meant]
    n = np.maximum(np.histogram(d, edges)[0], 1)
    share = lambda *what: 100 * np.histogram(d[np.isin(c, what)], edges)[0] / n  # noqa: E731
    got, mid = share(0), edges[:-1] + 12.5
    low = np.flatnonzero(got < 90)
    reach = None if not len(low) else 0.0 if not low[0] else float(np.interp(-90, -got[[low[0] - 1, low[0]]],
                                                                             mid[[low[0] - 1, low[0]]]))
    return dict(cars=cars.n, half=side, lane=_f(cars.y, 1), way=[int(s) for s in np.sign(v)], who=who, shown=shown,
                x=_f(mid, 1), got=_f(got, 2), collided=_f(share(2), 2), weak=_f(share(3), 2),
                sending=_f(share(1, 4), 2), near=round(100 * r.ratio(300.0), 1), reach=reach and round(reach),
                messages=len(r.born), busy=round(100 * float(r.busy.mean()), 1),
                delay_ms=round(1e3 * float(np.median(r.delays(300.0))), 1),
                gap_ms=round(1e3 * float(np.quantile(r.gaps(300.0), 0.99))), ms=round(1e3 * (time.time() - t0)),
                version=propagon.__version__)


# ------------------------------------------------------------------ phone to phone
_AGREE = {"rrcReconfigurationSidelink": "the bearers and flows that one phone wants to use",
          "rrcReconfigurationCompleteSidelink": "the other phone agrees, and data can go"}
_CARRIER = {10: (2, 12), 20: (5, 10)}                                 # MHz -> sub-channels, their resource blocks


def phones(metres=40, app="download", mhz=10, wall=0.5, seconds=2.6):
    """An app between two phones without a base station; for ``wall`` seconds
    something stands between them."""
    t0 = time.time()
    begin, wall, again = 0.8, float(wall), 0.3
    channel = st.DeviceChannel([0.0, float(metres)], k_db=10.0)
    if wall:
        channel.block(0, 1, begin, begin + wall, 80.0)
    n, prb = _CARRIER[int(mhz)]
    pool = st.ResourcePool(scs_khz=30, subchannels=n, subchannel_prb=prb, psfch_period=1,
                           periods_ms=(0, 2, 5, 10, 20, 50, 100))
    main = st.Download(user=0, peer=1) if app == "download" else st.Game(user=0, peer=1, rate=5e6)
    r = st.Sidelink(channel, apps=[main, st.Ping(user=0, peer=1, interval=0.01, qos=1)], pool=pool, seed=1,
                    peers=st.PeerConfig(again=again)).run(float(seconds))
    a, ping, link = r.apps[app], r.apps["ping"], r.links[0]
    ev = [_say(1e3 * t, "UL" if who == 0 else "DL", data, "RRC" + name[3:], _AGREE.get(name, ""),
               st.read_message("SCCH", data)[1]) for t, who, name, data in link.signals]
    for t, who, what in link.log:
        if what != "opens":
            ev.append(dict(t=round(1e3 * t, 1), kind="phone" if who == 0 else "far", bad=what != "connected",
                           text=f"Phone {'AB'[who]}: " + what.replace("lost: ", "connection lost, ")))
    ev.sort(key=lambda e: e["t"])
    step = 0.05
    edges = np.arange(round(seconds / step)) * step
    speed = [round(a.goodput(x, x + step) / 1e6, 1) for x in edges] if app == "download" else None
    # without a connection: from the last thing that arrived to the first one after it
    sent, rtt = np.array(ping.sent), np.array(ping.rtt)
    back = np.sort((sent + rtt)[np.isfinite(rtt)])
    hole = float(np.diff(back).max()) if len(back) > 1 else float(seconds)
    usual = rtt[np.isfinite(rtt) & (sent > 0.1)]
    out = dict(events=ev, setup_ms=None if math.isnan(link.setup) else round(1e3 * link.setup, 1),
               t=_f(edges + step / 2, 3), speed=speed, ping=dict(t=_f(sent, 3), ms=_f(1e3 * rtt, 1)),
               ping_ms=round(1e3 * float(np.median(usual)), 1) if len(usual) else None, hole_ms=round(1e3 * hole),
               lost=int((np.isnan(rtt) & (sent < seconds - 0.1)).sum()), wall=[begin, begin + wall] if wall else None,
               seconds=seconds)
    if app == "download":
        out.update(mbps=round(a.goodput(0.2, begin) / 1e6, 1))
    else:
        q = a.quality(0.2, begin)
        out.update(mos=round(q["mos"], 1), game_ms=round(1e3 * (q["up"] + q["down"])),
                   frames=dict(t=_f([x[0] for x in a.frames], 3),
                               ms=_f([1e3 * (x[2] - x[0]) if x[2] is not None else math.nan for x in a.frames], 1)))
    return dict(out, ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)


# ------------------------------------------------------- a server that follows a phone
def follow(how="rediscover", between=10, megabytes=10, seconds=3.0):
    """A phone drives from the cell of one server to the cell of another."""
    t0 = time.time()
    t = np.arange(round(100 * seconds)) / 100
    f = np.clip((t - 0.5) / 1.4, 0, 1)                                # on the way between 0.5 and 1.9 s
    level = np.stack([-80 - 25 * f, -105 + 25 * f], 1)
    cells = [st.NrCell(pci=11 * (i + 1), identity=0x110 * (i + 1), fc=3.5e9, scs_khz=30, prbs=24) for i in range(2)]
    r = st.DriveTest(cells, duration=float(seconds), traces=[st.RadioTrace(level)], load=0.0, seed=1, p0_dbm=-90.0,
                     apps=[st.Ping(interval=0.01, start=0.2, qos=1)], stack=dict(capture=True),
                     internet=st.EdgeNetwork([st.EdgeSite("A", cells=(0,)), st.EdgeSite("B", cells=(1,))],
                                             between=1e-3 * float(between), follow=how,
                                             context=1e6 * float(megabytes))).run()
    ping, move = r.apps["ping"], r.moves()[0]
    c = ping.changes[0] if ping.changes else None
    ev = [dict(t=1e3 * move.left, kind="phone", text="The phone leaves the cell of server A"),
          dict(t=1e3 * move.arrived, kind="phone", text="The phone is in the cell of server B")]
    for m in r.messages():
        name, v, _ = st.read_message(_CHANNEL[m.direction, m.channel], m.data)
        if name.endswith("InformationTransfer"):
            nas = v["dedicatedNAS-Message"]
            say = st.read_session_message(nas)
            tree = {k: x for k, x in say.items() if k not in ("name", "servers")}
            if say.get("servers"):
                tree["servers that have moved"] = [" to ".join(map(st.ip_text, x)) for x in say["servers"]]
            ev.append(_say(1e3 * m.received, m.direction, nas, say["name"],
                           "the core network: ask for the address of your server again" if m.direction == "DL" else "",
                           tree))
        elif m.sent > move.left - 0.1:
            text = {"measurementReport": "Report: the other cell is stronger", "rrcReconfiguration": "Handover command",
                    "rrcReconfigurationComplete": "Handover complete"}[name]
            ev.append(_say(1e3 * m.received, m.direction, m.data, text, tree=v))
    if c is not None:
        ev.append(dict(t=1e3 * c.opened, kind="far", text="The network opens a way to server B"))
        if c.stopped is not None:
            ev += [dict(t=1e3 * c.stopped, kind="far", bad=True,
                        text=f"Server A stops, and what it knows goes to server B: {megabytes:g} MB"),
                   dict(t=1e3 * c.ready, kind="far", text="Server B goes on in its place. The network changes the "
                                                          "address in every packet, and the phone does not notice")]
        else:
            for when, at, data in r.driver.gateway.log:               # the question for the address, and its answer
                p = st.read_packet(data)
                if when > move.arrived and p.protocol == 17 and 53 in (p.sport, p.dport) and at == "phone":
                    asks = p.dport == 53
                    ev.append(_say(1e3 * when, "UL" if asks else "DL", p.payload, "Where is my server?" if asks else
                                   f"At {st.ip_text(int.from_bytes(p.payload[-4:], 'big'))}, next to you",
                                   "a question to the name server" if asks else ""))
            ev.append(dict(t=1e3 * c.used, kind="far", text="Server B gets the first packet"))
    ev.sort(key=lambda e: e["t"])
    for e in ev:
        e["t"] = round(e["t"], 1)
    sent, rtt = np.array(ping.sent), 1e3 * np.array(ping.rtt)
    k = sent < seconds - 0.1
    typical = lambda x, y: round(float(np.nanmedian(rtt[(sent >= x) & (sent < y)])), 1)  # noqa: E731
    end = c.used if c is not None and c.used else move.arrived
    return dict(t=_f(sent[k], 3), ping=_f(rtt[k], 1), before=typical(0.4, move.left - 0.1),
                after=typical(end + 0.05, seconds - 0.1),
                left=round(move.left, 3), arrived=round(move.arrived, 3), used=c and round(c.used, 3),
                still_ms=round(1e3 * c.interruption, 1) if c is not None else 0.0, lost=int(np.isnan(rtt[k]).sum()),
                cells=dict(t=_f(t[::5], 2), a=_f(level[::5, 0], 1), b=_f(level[::5, 1], 1)), events=ev, seconds=seconds,
                ms=round(1e3 * (time.time() - t0)), version=propagon.__version__)


# ---------------------------------------------------- a neural network for two computers
def shared(network="AlexNet", up=10, phone=10, load=0, transport="tls"):
    """Who computes which layers? One run for every way to share the task,
    and one in which the phone finds out by itself."""
    t0 = time.time()
    ways, up, chip, rows = st.network_splits(network), float(up), 1e9 * float(phone), []
    guess = {s.name: s.device / chip + s.size * 8e-6 / up + 0.01 for s in ways}

    def run(use, seconds):
        site = st.EdgeSite("near", computer=st.Processor(1e12, load=1e-2 * float(load)))
        app = st.Offload(splits=ways, use=use, period=0.02, window=1, start=0.05, transport=transport,
                         device=st.Processor(chip))
        r = st.ProtocolBench(apps=[app], duration=seconds, ul_bits=1e6 * up * 2.5e-3 / 17, dl_bits=3000.0, bler=0.0,
                             seed=1, internet=st.EdgeNetwork([site])).run()
        return [x for x in r.apps["offload"].rows if x["done"] == x["done"]]
    steps = ("made", "sent", "arrived", "started", "computed", "done")
    for s in ways:
        n = 3 if guess[s.name] > 0.5 else 8
        done = run(s.name, 0.15 + n * (1.1 * guess[s.name] + 0.02))[1:]
        times = np.array([[x[b] - x[a] for a, b in zip(steps, steps[1:])] if s.size else
                          [x["done"] - x["made"], 0.0, 0.0, 0.0, 0.0] for x in done])
        rows.append(dict(name=s.name, parts=_f(1e3 * times.mean(0), 1), ms=round(1e3 * float(times.sum(1).mean()), 1),
                         kb=round(s.size / 1e3), share=round(100 * s.device / (s.device + s.server)), tasks=len(done)))
    # it begins alone, then tries the way with the fewest bytes
    least, quick = min((s for s in ways if s.size), key=lambda s: s.size), min(r["ms"] for r in rows) / 1e3
    tries = run("auto", 0.15 + 1.1 * (guess["phone"] + guess[least.name]) + 12 * (quick + 0.02))
    tries = [dict(name=x["split"], ms=round(1e3 * (x["done"] - x["made"]), 1)) for x in tries[:14]]
    return dict(rows=rows, tries=tries, work=round(ways[0].server / 1e9, 1), ms=round(1e3 * (time.time() - t0)),
                version=propagon.__version__)


# ------------------------------------------------ v4.6: the visitor's pointer crosses the network
class _Tap(st.App):
    """A download that the visitor turns on and off while the network runs."""
    kind = "download"

    def begin(self):
        self.got, self.sender = 0, None
        self.server.listen(80, self._accept, self.tcp)

    def _accept(self, end):
        self.sender = end
        end.on_data = lambda _: end.write(1 << 40)

    def _count(self, data):
        self.got += len(data)

    def turn(self, on: bool):
        if on:
            near = self.phone.connect(self.server.address, 80, self.tcp, on_data=self._count, on_open=lambda: near.write(100))
        elif self.sender is not None:
            self.sender.drop()                                        # what is on its way still arrives
            self.sender.close()


class _Pointer:
    """Every position of the pointer is a UDP packet from the phone to a
    server and back, at the speed of the visitor's clock."""
    PORT, SECONDS = 5004, 120.0
    QUEUE = 0.4                                                       # s at the highest rate, more is dropped

    def __init__(self, down: float):
        self.radio = bench_for(down, max(down / 4, 1.0), errors=0.1, seconds=self.SECONDS)
        self.radio.scheduler = "qos"
        self.radio.internet = st.Internet(distance_km=0.0, core_delay=0.001)
        shared = st.bearer_for(9, queue=st.QueueConfig(limit=self.QUEUE * down * 1e6 / 8))
        self.radio.apps = [_Tap(name="download", qos=shared)]
        self.net = st.Outside(self.radio, {"same": shared, "own": 1}, on_packet=self._arrives)
        self.tap = self.net.driver.gateway.apps["download"]
        self.phone, self.server = ip.ip_address("10.45.0.2"), ip.ip_address("10.45.0.1")
        self.clock = WallClock()
        self.pace = Pacer(self.clock, limit=0.25)                     # a hidden page stops: do not catch up
        self.n, self.back, self.sent, self.flow, self.way = 0, [], {}, "same", 0.001
        self.loading, self.busy = False, 0.0

    def _arrives(self, user, direction, packet, time, delay):
        p = ip.read_packet(packet)
        n, x, y = struct.unpack("!Iff", p.payload)
        if direction == "UL":                                         # the server sends the position back
            answer = ip.udp_packet(self.server, self.PORT, self.phone, p.sport, p.payload, ident=n & 0xFFFF)
            self.net.send(user, "DL", answer, self.flow, at=time + 2 * self.way)
        else:
            t = self.sent.pop(n, None)
            if t is not None:
                self.back.append([round(x, 4), round(y, 4), round(t, 4), round(1e3 * (time - t), 1)])

    def step(self, x: float, y: float, own: bool, load: bool, wall: bool, km: float) -> dict:
        """The network catches up with the clock, then the phone sends the
        position; returns what has come back."""
        a = time.perf_counter()
        self.flow, self.way = "own" if own else "same", st.Internet(distance_km=km, core_delay=0.001).delay
        self.radio.block(0, wall)
        if load != self.loading:
            self.loading = load
            self.net.driver.at(self.net.now, lambda: self.tap.turn(load))
        if self.net.next_slot < math.inf:
            self.pace.begin(self.net.next_slot)
        t = min(self.clock.now(), self.SECONDS)
        self.net.advance(t)
        self.n += 1
        self.sent[self.n] = t
        data = struct.pack("!Iff", self.n, x, y)
        self.net.send(0, "UL", ip.udp_packet(self.phone, 40000, self.server, self.PORT, data, ident=self.n & 0xFFFF),
                      self.flow)
        back, self.back = self.back, []
        self.busy += time.perf_counter() - a
        return dict(t=round(t, 4), back=back, sent=self.n, bytes=self.tap.got, busy=round(self.busy, 4),
                    slipped=round(self.pace.slipped, 2), over=t >= self.SECONDS)


_pointer = None


def pointer_start(down=4.0):
    """A new network for the pointer; its clock starts now."""
    global _pointer
    _pointer = _Pointer(float(down))
    return dict(slot_ms=1e3 * _pointer.radio.slot_s, queue_kb=round(_pointer.QUEUE * down * 125), version=propagon.__version__)


def pointer_step(**kw):
    return _pointer.step(**kw)


# ------------------------------------------------ v5.0: a simulator in the page leads, Propagon follows
_partner = None


def partner_start(seconds=180.0, step=10.0, seed=1):
    """A 5G network for the simulator in the page, which is written in
    JavaScript, and a map of its signal (dBm, rows from south to north)."""
    global _partner
    net = Network.hexagonal(300.0, n_rings=0, scenario="UMi", h_bs=10.0, bandwidth=20e6, power_dbm=41.0)
    signal = NetworkPropagation(net, seed=seed)
    cells = LiveCells(net=net, duration=seconds, seed=seed, radio={"propagation": signal})
    _partner = CoSimulation(network=cells, flows={"camera": 9, "control": 3})
    x, y = np.meshgrid(np.arange(-20.0, 281.0, step), np.arange(-20.0, 181.0, step))
    sent = net.cells[0].power_dbm - 10 * math.log10(0.9 * net.cells[0].bandwidth / (1e3 * cells.scs_khz))
    level = signal.coupling_db(np.c_[x.ravel(), y.ravel()]).max(1) + sent
    return dict(west=-20.0, south=-20.0, step=step, wide=x.shape[1], high=x.shape[0], dbm=_f(level, 1),
                version=propagon.__version__)


def partner_answer(kind, body):
    """One message of the other simulator, as if it came over the socket;
    the answer begins with its kind."""
    kind, answer = _partner.answer(kind, bytes(body.to_py()))
    return bytes([kind]) + answer
