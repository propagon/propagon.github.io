"""Real 5G software over Propagon channels.

OpenAirInterface and srsRAN run a complete base station and phone in
software, and both can exchange their IQ samples over the network instead of
a radio. The bridges in this module stand in the middle and put a
:class:`~propagon.hil.ChannelEmulator` on the way down and one on the way up:

* :class:`RfsimBridge`: the RF simulator of OpenAirInterface;
* :class:`ZmqBridge`: the ZeroMQ radio of srsRAN and OpenAirInterface. The
  two ends may come from different projects.

Nothing in the stacks has to be changed or compiled again, and Propagon holds
no code of theirs: the formats were found out by looking at what running
programs send. These stacks have licences of their own, which bind who uses
them.

Time in the simulated world runs as fast as the stacks and the bridge can
compute; the samples and their numbers stay right however long that takes.
"""
from __future__ import annotations

import socket
import struct
import threading
from dataclasses import dataclass

import numpy as np

from .emulator import ChannelEmulator

__all__ = ["BridgeStats", "RfsimBridge", "ZmqBridge"]


@dataclass
class BridgeStats:
    """What went through one direction: blocks, samples per antenna, seconds
    of signal, mean power of the samples before and after the channel (dB of
    full scale), samples cut off at full scale."""
    blocks: int = 0
    samples: int = 0
    seconds: float = 0.0
    clipped: int = 0
    _in: float = 0.0
    _out: float = 0.0
    _heard: int = 0

    def add(self, x, y, rate):
        """Count one block."""
        self.blocks += 1
        self.samples += x.shape[1]
        self.seconds += x.shape[1] / rate
        p = float(np.vdot(x, x).real)
        if p > 0:                                                     # silence between bursts does not count
            self._in += p / x.shape[0]
            self._out += float(np.vdot(y, y).real) / y.shape[0]
            self._heard += x.shape[1]

    @staticmethod
    def _db(p, n):
        return 10 * np.log10(p / n) if p > 0 else -np.inf

    @property
    def power_in(self) -> float:
        """dBFS, while there was a signal."""
        return self._db(self._in, self._heard)

    @property
    def power_out(self) -> float:
        """dBFS, during the same blocks."""
        return self._db(self._out, self._heard)


class _Bridge:
    """Two directions, each with a thread."""

    def __init__(self, down, up, tap):
        self.down, self.up, self.tap = down, up, tap
        self.stats = {"down": BridgeStats(), "up": BridgeStats()}
        self.error: BaseException | None = None
        self.stopped = threading.Event()
        self._threads: list = []

    def _through(self, way, x, at):
        emulator = self.down if way == "down" else self.up
        y = x if emulator is None else emulator.process(x, at)
        self.stats[way].add(x, y, self.sample_rate)
        if self.tap is not None:
            new = self.tap(way, at, x, y)
            y = y if new is None else new
        return y

    def _guard(self, f, *args):
        try:
            f(*args)
        except BaseException as e:  # noqa: BLE001                    # a thread must not die in silence
            if not self.stopped.is_set():
                self.error = e
        finally:
            self.stopped.set()

    def _spawn(self, f, *args):
        t = threading.Thread(target=self._guard, args=(f, *args), daemon=True)
        t.start()
        self._threads.append(t)

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until one side hangs up, at most ``timeout`` s. True when it
        did."""
        done = self.stopped.wait(timeout)
        if self.error is not None and not isinstance(self.error, (ConnectionError, EOFError)):
            raise self.error
        return done

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()


class RfsimBridge(_Bridge):
    """A channel between the gNB and the UE of OpenAirInterface.

    Start the gNB as usual, as the server (``--rfsim
    --rfsimulator.[0].serveraddr server``), then this bridge, then the UE with
    the port of the bridge (``--rfsimulator.[0].serverport 4044``)::

        down = ChannelEmulator("A", 61.44e6)
        with RfsimBridge(down, ChannelEmulator("A", 61.44e6)) as bridge:
            bridge.wait()

    ``down`` and ``up``: emulators, or None for a cable; their sample rate
    must be the one that the stack prints. ``gnb``: where the gNB is,
    ``listen``: where the UE will connect. The samples of the stack are 16-bit
    integers; one stands for ``1 / 32768`` here.

    ``tap(way, at, x, y)`` is called with every block: ``way`` is ``"down"``
    or ``"up"``, ``at`` the number of its first sample, ``x`` before and ``y``
    after the channel. When it returns an array, that is sent instead of
    ``y``."""
    #: samples per antenna, antennas, number of the first sample, two options; then 4 bytes for every antenna and
    #: the samples of one antenna after the other
    HEADER = struct.Struct("<IIQII")

    def __init__(self, down: ChannelEmulator | None = None, up: ChannelEmulator | None = None,
                 gnb=("127.0.0.1", 4043), listen=("127.0.0.1", 4044), tap=None, sample_rate: float | None = None):
        super().__init__(down, up, tap)
        rates = {e.sample_rate for e in (down, up) if e is not None} | ({sample_rate} if sample_rate else set())
        if len(rates) > 1:
            raise ValueError("both directions need the same sample rate")
        self.sample_rate = rates.pop() if rates else 61.44e6
        self.gnb, self.listen = gnb, listen
        self._sockets: list = []

    def start(self):
        """Listen for the UE. The gNB is called when the UE has come."""
        self._server = socket.create_server(self.listen)
        self.listen = self._server.getsockname()
        self._sockets.append(self._server)
        self._spawn(self._connect)
        return self

    def _connect(self):
        ue, _ = self._server.accept()
        self._sockets.append(ue)
        gnb = socket.create_connection(self.gnb)
        self._sockets.append(gnb)
        for s in (ue, gnb):
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._spawn(self._pump, "down", gnb, ue)
        self._spawn(self._pump, "up", ue, gnb)
        self.stopped.wait()

    @staticmethod
    def _read(s, n):
        b = bytearray(n)
        view, have = memoryview(b), 0
        while have < n:
            k = s.recv_into(view[have:])
            if k == 0:
                raise EOFError("the connection was closed")
            have += k
        return b

    def _pump(self, way, a, b):
        H = self.HEADER
        while not self.stopped.is_set():
            head = self._read(a, H.size)
            size, antennas, at, *rest = H.unpack(head)
            each = self._read(a, 4 * antennas)
            data = self._read(a, 4 * size * antennas)
            if size > 1:                                              # one sample only tells the time
                v = np.frombuffer(data, "<i2").astype(np.float32).reshape(antennas, 2 * size) / 32768
                y = self._through(way, v.view(np.complex64), at)
                w = np.ascontiguousarray(y).view(np.float32) * 32768
                over = np.abs(w) > 32767
                self.stats[way].clipped += int(over.sum())
                data = np.round(np.clip(w, -32768, 32767)).astype("<i2").tobytes()
                head = H.pack(size, y.shape[0], at, *rest)
                each = bytes(each)[:4] * y.shape[0]
            b.sendall(bytes(head) + bytes(each) + bytes(data))

    def stop(self):
        """Hang up."""
        self.stopped.set()
        for s in self._sockets:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            s.close()
        for t in self._threads:
            t.join(2)


class ZmqBridge(_Bridge):
    """A channel between two programs that speak over the ZeroMQ radio.

    Each program answers at its transmit ports and asks at its receive ports.
    ``gnb_tx`` and ``ue_tx``: the addresses at which the gNB and the UE give
    their samples, one per antenna, for example ``"tcp://localhost:2000"``.
    ``ue_rx`` and ``gnb_rx``: the addresses at which the bridge answers, and
    to which the receive ports of the two programs must point::

        gNB  tx_port=tcp://*:2000    rx_port=tcp://localhost:2101
        UE   tx_port=tcp://*:2001    rx_port=tcp://localhost:2100

        ZmqBridge(down, up, gnb_tx="tcp://localhost:2000", ue_rx="tcp://*:2100",
                  ue_tx="tcp://localhost:2001", gnb_rx="tcp://*:2101")

    ``tap`` as in :class:`RfsimBridge`. Both programs must use the sample rate
    of the emulators."""

    def __init__(self, down=None, up=None, gnb_tx="tcp://localhost:2000", ue_rx="tcp://*:2100",
                 ue_tx="tcp://localhost:2001", gnb_rx="tcp://*:2101", tap=None, sample_rate: float | None = None,
                 timeout: float = 60.0):
        super().__init__(down, up, tap)
        rates = {e.sample_rate for e in (down, up) if e is not None} | ({sample_rate} if sample_rate else set())
        if len(rates) > 1:
            raise ValueError("both directions need the same sample rate")
        self.sample_rate = rates.pop() if rates else 23.04e6
        self._ports = {"down": (gnb_tx, ue_rx), "up": (ue_tx, gnb_rx)}
        self._timeout = timeout
        self._radios: list = []

    def start(self):
        """Open the sockets and begin."""
        from .radio import ZmqRadio
        for way, (source, sink) in self._ports.items():
            r = ZmqRadio(tx=sink, rx=source, sample_rate=self.sample_rate, timeout=0.25)
            self._radios.append(r)
            self._spawn(self._pump, way, r)
        return self

    def _patient(self, f, *args):
        """Try until the other side answers, or this bridge is stopped."""
        waited = 0.0
        while not self.stopped.is_set():
            try:
                return f(*args)
            except TimeoutError:
                waited += 0.25
                if waited > self._timeout:
                    raise
        raise EOFError("stopped")

    def _pump(self, way, r):
        try:
            while not self.stopped.is_set():
                x, at = self._patient(r.receive)
                y = self._through(way, x, at)
                self._patient(r.transmit, y)
        finally:
            r.close()

    def stop(self):
        """Close the sockets."""
        self.stopped.set()
        for t in self._threads:
            t.join(2)
