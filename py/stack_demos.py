"""Functions behind the network stack demos on propagon.github.io/stack/.

Each returns plain Python lists/dicts for the page. They run the real
``propagon.stack`` package in the browser (Pyodide); nothing is precomputed.
"""
import math
import time

import numpy as np

import propagon
from propagon import stack as st
from propagon.stack.tables import l2_tables
from propagon.system import FTPModel3, Packets, PeriodicTraffic, XRTraffic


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
