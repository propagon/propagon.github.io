"""Propagon as a partner of another simulator.

ns-3, OMNeT++ or any other program simulates its part, and asks Propagon
whenever it needs a channel or has a packet for the radio network. The other
simulator leads: its clock counts, and Propagon follows to the times it names.
"""
from __future__ import annotations

import contextlib
import math
import os
import signal
import socket
import struct
import subprocess
import threading
import time as _time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field

import numpy as np

from ..stack.outside import Outside
from ..system.mobility import DT
from . import wire
from .cells import LiveCells
from .channel import LiveChannel
from .wire import Kind, ProtocolError, Stream, pack_text, unpack_text

__all__ = ["CoSimulation", "CoSimulationResult"]

#: What has become of a packet from outside, see :attr:`CoSimulationResult.packets`.
RECORD = np.dtype([("time", "<f8"), ("delay", "<f8"), ("phone", "<u4"), ("size", "<u4"), ("flow", "<u2"),
                   ("uplink", "?"), ("dropped", "?")])
_RECORD = struct.Struct("<ddIIH??")
_NAMES = {Kind.GAINS: "gains", Kind.RAYS: "rays", Kind.ADVANCE: "steps", Kind.STATE: "states"}


class _Network:
    """Packets and phones of the other simulator in a simulated network."""

    def __init__(self, radio, flows: dict | None, patience: float):
        self.radio, self.flows, self.patience = radio, {"data": 9} if flows is None else dict(flows), patience
        self.moves, self.net, self.events = isinstance(radio, LiveCells), None, []
        self._way = [(OrderedDict(), OrderedDict()) for _ in range(radio.n_users)]
        self._clean, self.record = 1.0, bytearray()

    def begin(self, places):
        if self.moves:
            first = np.full((self.radio.n_users, 3), np.nan)
            first[places["phone"]] = places["at"]
            lost = np.flatnonzero(np.isnan(first).any(1))
            if lost.size:
                raise ValueError(f"where is phone {lost[0]}? The network has {len(first)} phones, and all of them "
                                 "need a position at the start")
            self.radio.begin(first)
        self.net = Outside(self.radio, self.flows, self._arrives, self._dropped)

    def _out(self, user, direction, packet, time, delay, what):
        ul = direction == "UL"
        way, k = self._way[user][ul], Outside._key(packet)
        number, _, tos, flow = way[k].popleft()
        if not way[k]:
            del way[k]
        marked = what == 0 and packet[1] & 3 == 3 and tos & 3 != 3
        self.events.append((number, time, delay, user, ul, 1 if marked else what))
        self.record += _RECORD.pack(time, delay, user, len(packet), flow, ul, what == 2)

    def _arrives(self, user, direction, packet, time, delay):
        self._out(user, direction, packet, time, delay, 0)

    def _dropped(self, user, direction, packet, time, delay):
        self._out(user, direction, packet, time, delay, 2)

    def advance(self, time: float, places, packets) -> tuple[float, list]:
        """Hand over positions and packets, simulate up to ``time``; returns
        when the next exchange is due and the events."""
        if self.net is None:
            self.begin(places)
        net, end = self.net, self.radio.duration
        if time > end * (1 + 1e-9):
            raise ValueError(f"the network simulates {end:g} s at most (its duration), the other simulator is at "
                             f"{time:g} s")
        if self.moves:
            self.radio.place(min(time, end), dict(zip(places["phone"].tolist(), places["at"])))
        for number, at, user, ul, flow, packet in packets:
            if len(packet) < 20:
                raise ValueError("a packet needs an IP header of at least 20 bytes")
            if not 0 <= user < len(self._way):
                raise ValueError(f"there is no phone {user}, the network has {len(self._way)}")
            self._way[user][ul].setdefault(Outside._key(packet), deque()).append((number, at, packet[1], flow))
            net.send(user, "UL" if ul else "DL", packet, net.flows[flow], max(at, net.now))
        net.advance(time)
        if time >= self._clean:
            self._forget(time - self.patience, time)
            self._clean = time + 1.0
        out, self.events = self.events, []
        due = net.next_time if any(way for ways in self._way for way in ways) else math.inf
        if self.moves:                                                # the network measures its phones every 10 ms
            due = min(due, (math.floor(time / DT + 1e-6) + 1) * DT)
        return due, out

    def _forget(self, before: float, now: float):
        """Packets that the radio has lost, on bearers that do not repeat
        them."""
        for u, ways in enumerate(self._way):
            for ul, way in enumerate(ways):
                while way:
                    k = next(iter(way))
                    if way[k][-1][1] >= before:
                        break
                    size = int.from_bytes(k[:2], "big")
                    for number, at, _, flow in way.pop(k):
                        self.events.append((number, now, now - at, u, ul, 2))
                        self.record += _RECORD.pack(now, now - at, u, size, flow, ul, True)
        self.net.forget(before)

    def state(self) -> np.ndarray:
        """Cell, RSRP and SINR of every phone now."""
        r, out = self.radio, np.zeros(self.radio.n_users, wire.STATE)
        out["rsrp_dbm"] = out["sinr_db"] = np.nan
        if self.net is None:
            out["cell"] = -1
            return out
        drv = self.net.driver
        links = getattr(drv, "links", None)
        for u in range(len(out)):
            here = int(drv.group[u]) if links is None else -1 if links[u].tuned is None else links[u].tuned.index
            out["cell"][u] = here
            got = None if here < 0 else r._reception(u, here)
            if got is not None:
                out["rsrp_dbm"][u], out["sinr_db"][u] = got
        return out


@dataclass
class CoSimulationResult:
    """What came out of a :class:`CoSimulation`. ``program``: name of the
    other simulator; ``time``: up to when the network was simulated (s);
    ``asked``: how often it asked for what; ``seconds``: how long the whole
    run took, and how much of it Propagon needed for its answers;
    ``packets``: the packets of the other simulator that have left the
    network, an array with ``time`` and ``delay`` (s), ``phone``, ``size``
    (bytes), ``flow`` (its number), ``uplink`` and ``dropped``;
    ``network``: the result of the network, such as
    :class:`propagon.stack.StackResult`; ``output``: what the other
    simulator printed; ``returncode``: of its process."""
    program: str = ""
    time: float = 0.0
    asked: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)
    network: object = None
    output: str = ""
    returncode: int | None = None
    packets: np.ndarray = field(default_factory=lambda: np.zeros(0, RECORD), repr=False)
    flow_names: list = field(default_factory=list)

    def flows(self) -> dict:
        """For every flow and direction of the other simulator: number of
        packets that have ``arrived`` and were ``dropped``, rate of the
        arrivals (``mbits``, Mbit/s over the simulated time) and their delay
        in the network (``mean_ms``, ``p50_ms``, ``p99_ms``, ``max_ms``)."""
        out, p = {}, self.packets
        for f, name in enumerate(self.flow_names):
            for ul, way in enumerate(("DL", "UL")):
                x = p[(p["flow"] == f) & (p["uplink"] == bool(ul))]
                if not len(x):
                    continue
                good, row = x[~x["dropped"]], {}
                if len(good):
                    ms = 1e3 * good["delay"]
                    row = {"mbits": 8e-6 * float(good["size"].sum()) / self.time, "mean_ms": float(ms.mean()),
                           "p50_ms": float(np.median(ms)), "p99_ms": float(np.quantile(ms, 0.99)),
                           "max_ms": float(ms.max())}
                out.setdefault(name, {})[way] = {"arrived": len(good), "dropped": len(x) - len(good), **row}
        return out


class CoSimulation:
    """Propagon together with another simulator.

    ``channel``: what the other simulator gets when it asks for the channel
    between two of its nodes: a :class:`propagon.cosim.RayTracedChannel`,
    :class:`propagon.cosim.StatisticalChannel` or
    :class:`propagon.cosim.FunctionChannel`. ``network``: what carries its IP
    packets between a gateway and phones, a 5G network with all its
    protocols: :class:`propagon.stack.ProtocolBench`,
    :class:`propagon.stack.DriveTest` or :class:`propagon.cosim.LiveCells`,
    whose phones are where the other simulator moves them; its ``duration``
    is the longest time it can simulate. ``flows``: name -> 5QI or
    :class:`propagon.stack.BearerConfig` of the packets, by default one flow
    with 5QI 9. ``patience``: a packet that has not come out after this time
    (s) counts as lost.

    :meth:`run` starts the other simulator and works for it until it ends,
    :meth:`serve` waits for one that is started by hand. A simulator in the
    same process can call :meth:`answer`, which takes and gives messages
    (:mod:`propagon.cosim.wire`), for example through
    ``Client(exchange=cosim.answer)``."""

    def __init__(self, channel: LiveChannel | None = None, network=None, flows: dict | None = None,
                 patience: float = 10.0):
        if channel is None and network is None:
            raise ValueError("give a channel, a network or both")
        self.channel = channel
        self._network = None if network is None else _Network(network, flows, float(patience))
        self._asked, self._busy, self._ended = Counter(), 0.0, False
        self.program, self.error = "", None

    # -- answers --------------------------------------------------------------------
    def answer(self, kind: int, body: bytes) -> tuple[int, bytes]:
        """The answer to one message."""
        start = _time.perf_counter()
        try:
            handler = {Kind.HELLO: self._hello, Kind.GAINS: self._gains, Kind.RAYS: self._rays,
                       Kind.ADVANCE: self._advance, Kind.STATE: self._state, Kind.BYE: self._bye}.get(kind)
            if handler is None:
                raise ProtocolError(f"Propagon does not know messages of kind {kind}")
            self._asked[kind] += 1
            return kind, handler(body)
        except Exception as e:                                        # the other simulator has to know
            self.error = e
            return Kind.ERROR, pack_text(f"{type(e).__name__}: {e}")
        finally:
            self._busy += _time.perf_counter() - start

    def _hello(self, body):
        from .. import __version__
        magic, version = struct.unpack_from("<IH", body)
        if magic != wire.MAGIC:
            raise ProtocolError("this is not a client of Propagon")
        if version != wire.VERSION:
            raise ProtocolError(f"the client speaks version {version} of the protocol, this Propagon version "
                                f"{wire.VERSION}: write the connector again with this Propagon")
        self.program, _ = unpack_text(body, 6)
        c, n = self.channel, self._network
        what = (wire.CHANNEL if c else 0) | (wire.NETWORK if n else 0) | (wire.POSITIONS if n and n.moves else 0)
        r, flows = n and n.radio, list(n.flows) if n else []
        return struct.pack("<H", wire.VERSION) + pack_text(__version__) + struct.pack(
            "<BdddddIIH", what, c.fc if c else 0.0, c.step if c else 0.0, c.period if c else math.inf,
            r.slot_s if n else 0.0, r.duration if n else 0.0, r.n_users if n else 0, r.n_cells if n else 0,
            len(flows)) + b"".join(pack_text(f) for f in flows)

    def _links(self, body):
        if self.channel is None:
            raise ValueError("this co-simulation has a network, but no channel")
        time, fc, n = struct.unpack_from("<ddI", body)
        return time, fc or self.channel.fc, np.frombuffer(body, wire.LINK, n, 20)

    def _gains(self, body):
        time, fc, links = self._links(body)
        out = np.asarray(self.channel.gains(time, fc, links), "<f8")
        if np.isnan(out).any():
            raise ValueError("the channel gave a gain that is not a number")
        return out.tobytes()

    def _rays(self, body):
        time, fc, links = self._links(body)
        rays = self.channel.rays(time, fc, links[0])
        return struct.pack("<I", len(rays)) + rays.tobytes()

    def _advance(self, body):
        if self._network is None:
            raise ValueError("this co-simulation has a channel, but no network")
        time, n = struct.unpack_from("<dI", body)
        places = np.frombuffer(body, wire.PLACE, n, 12)
        at = 12 + places.nbytes
        n, = struct.unpack_from("<I", body, at)
        at, packets, head = at + 4, [], wire.PACKET
        for _ in range(n):
            number, t, user, ul, flow, size = head.unpack_from(body, at)
            at += head.size
            packets.append((number, t, user, ul, flow, body[at:at + size]))
            at += size
        due, events = self._network.advance(time, places, packets)
        return struct.pack("<dI", due, len(events)) + b"".join(wire.EVENT.pack(*e) for e in events)

    def _state(self, _):
        if self._network is None:
            raise ValueError("this co-simulation has a channel, but no network")
        x = self._network.state()
        return struct.pack("<I", len(x)) + x.tobytes()

    def _bye(self, _):
        self._ended = True
        return b""

    # -- the other simulator ----------------------------------------------------------
    def _work(self, sock: socket.socket):
        """Answer until the other side hangs up."""
        stream = Stream(sock)
        try:
            while not self._ended:
                got = stream.read()
                if got is None:
                    break
                stream.write(*self.answer(*got))
                if self.error is not None:
                    break
        except ConnectionError:                                       # it has ended while Propagon was working
            pass
        finally:
            stream.close()

    @staticmethod
    def _stop(proc: subprocess.Popen):
        """Stop a program and what it has started, such as the simulation
        behind ``./ns3 run``."""
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except AttributeError:                                        # Windows has no groups of processes
            proc.kill()
        except ProcessLookupError:
            pass
        except PermissionError:                                       # macOS says so when all of them have just ended
            if proc.poll() is None:
                raise

    def result(self, **more) -> CoSimulationResult:
        """Ends the simulation of the network and sums up."""
        n = self._network
        net = n and n.net
        return CoSimulationResult(self.program, net.now if net else 0.0,
                                  {name: self._asked[k] for k, name in _NAMES.items() if self._asked[k]},
                                  network=net.finish() if net else None,
                                  packets=np.frombuffer(bytes(n.record), RECORD) if n else np.zeros(0, RECORD),
                                  flow_names=list(n.flows) if n else [], **more)

    @staticmethod
    def _listen(address: str) -> socket.socket:
        host, _, port = address.rpartition(":")
        return socket.create_server((host or "127.0.0.1", int(port)))

    def serve(self, address: str = "127.0.0.1:0", ready=None) -> CoSimulationResult:
        """Wait for a simulator at ``address`` (host and port, 0: any free
        port) and work for it until it ends. ``ready`` is called with the
        address when Propagon listens there; the other simulator needs it in
        its environment as ``PROPAGON_COSIM``."""
        with self._listen(address) as door:
            host, port = door.getsockname()[:2]
            (ready or (lambda a: print(f"PROPAGON_COSIM={a}", flush=True)))(f"{host}:{port}")
            sock, _ = door.accept()
            door.close()                                              # one co-simulation is one run
            start = _time.perf_counter()
            self._work(sock)
        if self.error is not None:
            raise self.error
        out = self.result()
        out.seconds = {"all": _time.perf_counter() - start, "propagon": self._busy}
        return out

    def run(self, command, cwd=None, env: dict | None = None, echo: bool = False,
            timeout: float | None = None) -> CoSimulationResult:
        """Start the other simulator with ``command`` (a list of strings) in
        the folder ``cwd`` and work for it until it ends. ``env``: more
        variables for its environment; ``echo``: print its output while it
        comes; ``timeout``: stop it after this time (s). One co-simulation is
        one run: make a new one for the next."""
        start, lines, late, sock = _time.perf_counter(), [], threading.Event(), None
        with self._listen("127.0.0.1:0") as door:
            address = f"127.0.0.1:{door.getsockname()[1]}"
            proc = subprocess.Popen([str(c) for c in command], cwd=cwd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True,
                                    env={**os.environ, **(env or {}), "PROPAGON_COSIM": address})

            def read():
                for line in proc.stdout:
                    lines.append(line)
                    if echo:
                        print(line, end="", flush=True)

            def stop():
                late.set()
                self._stop(proc)
                if sock is not None:                                  # what is left on Windows ends when it asks
                    with contextlib.suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)

            reader = threading.Thread(target=read, daemon=True)
            reader.start()
            watch = None if timeout is None else threading.Timer(timeout, stop)
            if watch is not None:
                watch.daemon = True
                watch.start()
            try:
                door.settimeout(0.05)
                while sock is None and proc.poll() is None:
                    try:
                        sock, _ = door.accept()
                    except TimeoutError:
                        pass
                door.close()                                          # one co-simulation is one run
                if sock is not None:
                    sock.settimeout(None)
                    try:
                        self._work(sock)
                    except (OSError, ProtocolError):                  # cut in the middle of a message or an answer?
                        if not late.is_set():
                            raise
                proc.wait(10 if self.error is not None else None)
            except subprocess.TimeoutExpired:
                pass
            finally:
                if watch is not None:
                    watch.cancel()
                if proc.poll() is None:
                    self._stop(proc)
                proc.wait()
                reader.join(5)
                proc.stdout.close()
        output = "".join(lines)
        if self.error is not None:
            raise self.error
        if late.is_set():
            raise TimeoutError(f"the other simulator was stopped after {timeout:g} s:\n{output[-2000:]}")
        if proc.returncode:
            raise RuntimeError(f"the other simulator ended with code {proc.returncode}:\n{output[-2000:]}")
        if sock is None:
            raise RuntimeError(f"the other simulator ended without asking Propagon:\n{output[-2000:]}")
        out = self.result(output=output, returncode=proc.returncode)
        out.seconds = {"all": _time.perf_counter() - start, "propagon": self._busy}
        return out
