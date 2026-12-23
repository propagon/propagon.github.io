"""The command ``propagon emulate``: real programs on a simulated phone.

    propagon emulate --proxy 1080 --down 50 --up 10
    propagon emulate --server "python3 -m http.server 80" --phone "curl -O http://10.45.0.1/file"
    propagon emulate --radio my_drive.py --phone "ping -c 20 10.45.0.1"
"""
from __future__ import annotations

import runpy
import shlex
import subprocess
import sys
import time

from .bench import ProtocolBench
from .connection import ControlConfig
from .emulate import Emulation, PacketFilter
from .internet import Internet
from .proxy import Proxy
from .tunnel import NetworkSpace

__all__ = ["add_parser", "bench_for", "read_filter", "run"]


def add_parser(sub):
    """Add ``emulate`` to the commands of ``propagon``."""
    p = sub.add_parser("emulate", help="run real programs over a simulated 5G network, in real time",
                       description="Real programs on a simulated phone, in real time. Either a proxy for a browser "
                                   "(every system), or programs in network namespaces (Linux): the phone is "
                                   "10.45.0.2, the server 10.45.0.1.")
    g = p.add_argument_group("programs")
    g.add_argument("--proxy", type=int, metavar="PORT", help="offer a SOCKS5 and HTTP proxy to the real Internet")
    g.add_argument("--listen", default="127.0.0.1", metavar="ADDRESS",
                   help="address for the proxy; 0.0.0.0 lets everybody in your network use it")
    g.add_argument("--phone", metavar="COMMAND", help="run this on the phone; the emulation ends with it")
    g.add_argument("--server", metavar="COMMAND", help="run this on the server")
    g = p.add_argument_group("network")
    g.add_argument("--down", type=float, default=40.0, metavar="MBIT", help="peak rate to the phone (Mbit/s)")
    g.add_argument("--up", type=float, default=10.0, metavar="MBIT", help="peak rate from the phone (Mbit/s)")
    g.add_argument("--errors", type=float, default=0.1, metavar="SHARE",
                   help="share of transport blocks that need another try")
    g.add_argument("--km", type=float, default=0.0, help="distance to the server (km)")
    g.add_argument("--connect", action="store_true", help="the phone starts without a connection, and sleeps")
    g.add_argument("--radio", metavar="FILE.py", help="Python file that sets 'radio' to a ProtocolBench or DriveTest")
    g.add_argument("--filter", action="append", default=[], metavar="5QI,PROTOCOL,PORT",
                   help="a bearer for some packets, for example 1,udp,5004 (repeatable)")
    p.add_argument("--seconds", type=float, default=600.0, help="end after this time")
    p.add_argument("--pcap", metavar="FILE", help="write the packets at the phone for Wireshark")
    return p


def bench_for(down: float, up: float, errors: float = 0.1, seconds: float = 600.0, control=None) -> ProtocolBench:
    """A cell with the given peak rates of the transport blocks (Mbit/s)."""
    b = ProtocolBench()
    slots = {"DL": b.pat.count("D") + b.pat.count("S") * b.special[0] / 14, "UL": b.pat.count("U")}
    bits = {d: x * 1e6 * len(b.pat) * b.slot_s / (slots[d] * b.rbgs) for d, x in (("DL", down), ("UL", up))}
    if min(bits.values()) < 24:
        raise ValueError("the rates are too low for this cell")
    return ProtocolBench(duration=seconds, dl_bits=bits["DL"], ul_bits=bits["UL"], bler=errors, control=control)


def read_filter(text: str) -> PacketFilter:
    """``"1,udp,5004"`` or ``"2,tcp,8000-8010"``."""
    qos, protocol, port = (*text.split(","), "", "")[:3]
    a, _, b = port.partition("-")
    return PacketFilter(int(qos), protocol or None, (int(a), int(b or a)) if a else None)


def _status(e: Emulation, before: dict, seconds: float) -> str:
    out = [f"{e.net.now:7.1f} s"]
    for d, name in (("DL", "down"), ("UL", "up")):
        c = e.counts[0, d]
        rate = 8e-6 * (c.arrived_bytes - before.get(d, 0)) / seconds
        before[d] = c.arrived_bytes
        out.append(f"{name} {rate:6.2f} Mbit/s, {1e3 * c.delay.percentile(50):5.1f} ms")
    late = e.pace.late
    out.append(f"slots {1e3 * late.percentile(99):.1f} ms late (99 %)" + (f", {len(e.pace.slips)} slips"
                                                                          if e.pace.slips else ""))
    return "  ".join(out)


def _watch(e: Emulation, over):
    """Show what happens until ``over()``."""
    before, t, shown = {}, time.monotonic(), sys.stderr.isatty()
    while not over() and e.result is None and e.error is None:
        time.sleep(0.1)
        now = time.monotonic()
        if shown and now - t >= 1.0:
            print("\r" + _status(e, before, now - t), end="\x1b[K", file=sys.stderr, flush=True)
            t = now
    if shown:
        print(file=sys.stderr)


def run(a) -> int:
    """Do what the arguments of :func:`add_parser` say; returns the exit
    code, that of the program on the phone if there is one."""
    if (a.proxy is None) == (a.phone is None):
        print("say what shall use the network: --proxy PORT or --phone COMMAND", file=sys.stderr)
        return 2
    if a.radio:
        radio = runpy.run_path(a.radio)["radio"]
    else:
        radio = bench_for(a.down, a.up, a.errors, a.seconds, ControlConfig() if a.connect else None)
    options = dict(filters=[read_filter(x) for x in a.filter], capture=bool(a.pcap),
                   internet=Internet(distance_km=a.km, core_delay=0.001))
    code, spaces = 0, []
    end = time.monotonic() + a.seconds
    try:
        if a.proxy is not None:
            proxy = Proxy(a.proxy, listen=a.listen)
            e = Emulation(radio, proxy.phones, proxy.server, **options)
            with e:
                print("SOCKS5 and HTTP proxy at %s, port %d; Ctrl+C ends it" % proxy.addresses[0], file=sys.stderr)
                try:
                    _watch(e, lambda: time.monotonic() > end)
                except KeyboardInterrupt:
                    pass
        else:
            spaces += [NetworkSpace("10.45.0.2"), NetworkSpace("10.45.0.1")]
            phone, server = spaces
            e = Emulation(radio, [phone.port], server.port, **options)
            with e:
                if a.server:
                    server.popen(shlex.split(a.server), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    time.sleep(1.0)                                   # until it listens
                p = phone.popen(shlex.split(a.phone))
                try:
                    _watch(e, lambda: p.poll() is not None or time.monotonic() > end)
                except KeyboardInterrupt:
                    pass
                code = p.poll()
    except (OSError, ValueError) as x:
        print(f"propagon emulate: {x}", file=sys.stderr)
        return 1
    finally:
        for s in spaces:
            s.close()
    s = e.summary()
    for u, row in s["phones"].items():
        for d, name in (("DL", "to"), ("UL", "from")):
            c = row[d]
            print(f"{name} phone {u}: {c['arrived']} of {c['packets']} packets, {c['arrived_bytes'] / 1e6:.2f} MB, "
                  f"{c['p50_ms']:.1f} ms in the radio network (99 %: {c['p99_ms']:.1f} ms)", file=sys.stderr)
    print(f"slots started {s['slots']['p50_ms']:.2f} ms late (99 %: {s['slots']['p99_ms']:.2f} ms), "
          f"{s['slipped_s']:.2f} s lost to a slow computer", file=sys.stderr)
    if a.pcap:
        print(f"{e.write_pcap(a.pcap)} packets in {a.pcap}", file=sys.stderr)
    return 1 if code is None else code
