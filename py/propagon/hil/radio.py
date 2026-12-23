"""Radios: where IQ samples come from and go to.

Every radio has the same few methods, so that a program written with a
software radio runs on real hardware by changing one line:

* ``transmit(x, at=None)``: send ``(n_tx, n)`` samples, now or when the
  counter of the radio is at ``at``;
* ``receive(n, at=None)``: ``(x, first)``: the next ``n`` samples
  ``(n_rx, n)``, or those from number ``at`` on, and the number of the first;
* ``now()``: the counter of the radio, in samples;
* ``close()``; radios work in ``with`` blocks.

Samples are complex64 with full scale at 1.

========================  ===================================================
:class:`LoopbackRadio`    no hardware: what is sent comes back through a
                          :class:`~propagon.hil.ChannelEmulator`
:class:`FileRadio`        plays a recording and records what is sent
:class:`ZmqRadio`         the network radio of srsRAN and OpenAirInterface
:class:`SoapyRadio`       real hardware that SoapySDR has a driver for: USRP,
                          bladeRF, LimeSDR, HackRF, Pluto, RTL-SDR and others
========================  ===================================================

:class:`SoapyRadio` was written from the documentation of SoapySDR and tested
with a stand-in for its Python module. It has not been run on a real radio.
"""
from __future__ import annotations

import numpy as np

from .emulator import ChannelEmulator

__all__ = ["FileRadio", "LoopbackRadio", "Radio", "SoapyRadio", "ZmqRadio", "find_radios"]


def _rows(x, n, what="signal"):
    x = np.atleast_2d(np.asarray(x)).astype(np.complex64, copy=False)
    if x.shape[0] != n:
        raise ValueError(f"the {what} has {x.shape[0]} antennas, the radio {n}")
    return x


class Radio:
    """What all radios have in common."""
    sample_rate: float
    n_tx: int
    n_rx: int

    def transmit(self, x, at: int | None = None):
        """Send samples ``(n_tx, n)``."""
        raise NotImplementedError

    def receive(self, n: int, at: int | None = None):
        """``(samples (n_rx, n), number of the first)``."""
        raise NotImplementedError

    def now(self) -> int:
        """The counter of the radio (samples)."""
        raise NotImplementedError

    def close(self):
        """Give the radio back."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class LoopbackRadio(Radio):
    """A radio without hardware. Whatever it sends goes through ``channel``
    (see :func:`~propagon.hil.as_source`) and comes back at its receiver.

    ``delay``: samples between the transmitter and the receiver, as in the
    electronics of a real radio. The other arguments go to
    :class:`~propagon.hil.ChannelEmulator`: ``gain_db``, ``noise_power``,
    ``cfo`` (the two oscillators of a real link never agree) and so on.
    Time only passes when samples are received."""

    def __init__(self, channel=None, sample_rate: float = 30.72e6, delay: int = 0, **emulator):
        self.emulator = ChannelEmulator(channel, sample_rate, **emulator)
        self.sample_rate, self.delay = float(sample_rate), int(delay)
        self.n_tx, self.n_rx = self.emulator.n_tx, self.emulator.n_rx
        self._time = 0
        self._bursts: list = []

    def now(self):
        return self._time

    def transmit(self, x, at=None):
        x = _rows(x, self.n_tx)
        start = self._time if at is None else int(at)
        if start < self._time:
            raise ValueError(f"too late: sample {start} is over, it is {self._time}")
        if at is None and self._bursts:                               # one after the other
            start = max(start, max(a + b.shape[1] for a, b in self._bursts))
        self._bursts.append((start, x.copy()))
        return start

    def _air(self, n):
        """The next n samples that leave the transmitter."""
        a = self._time
        x = np.zeros((self.n_tx, n), np.complex64)
        for start, b in self._bursts:
            i, j = max(start, a), min(start + b.shape[1], a + n)
            if i < j:
                x[:, i - a:j - a] += b[:, i - start:j - start]
        self._bursts = [(s, b) for s, b in self._bursts if s + b.shape[1] > a + n]
        self._time += n
        return self.emulator.process(x)

    def receive(self, n, at=None):
        if self.delay and not hasattr(self, "_line"):                  # the receiver sees the past
            self._line = np.zeros((self.n_rx, self.delay), np.complex64)
        if at is not None:
            if at < self._time:
                raise ValueError(f"too late: sample {at} is over, it is {self._time}")
            while self._time < at:
                self.receive(min(at - self._time, 2 ** 16))
        first = self._time
        y = self._air(int(n))
        if self.delay:
            y = np.concatenate([self._line, y], axis=1)
            self._line, y = y[:, y.shape[1] - self.delay:], y[:, :y.shape[1] - self.delay]
        return y, first


class FileRadio(Radio):
    """Plays the recording ``rx`` as if it came from an antenna, and stores
    what is sent in the file ``tx``. Both in any format of
    :func:`~propagon.hil.load_iq`; an array works too. ``repeat``: start
    again at the end of the recording, else it is followed by silence."""

    def __init__(self, rx=None, tx=None, sample_rate: float | None = None, repeat: bool = False, n_tx: int = 1):
        from .files import load_iq
        self._x, rate = np.zeros((1, 0), np.complex64), None
        if rx is not None:
            if isinstance(rx, np.ndarray):
                self._x = np.atleast_2d(rx).astype(np.complex64)
            else:
                rec = load_iq(rx)
                self._x, rate = rec.samples, rec.sample_rate
        if sample_rate is None and rate is None:
            raise ValueError("the sample rate is not in the recording; give it")
        self.sample_rate = float(sample_rate or rate)
        self.n_rx, self.n_tx, self.repeat = self._x.shape[0], int(n_tx), bool(repeat)
        self._tx, self._sent, self._time = tx, [], 0

    def now(self):
        return self._time

    def transmit(self, x, at=None):
        x = _rows(x, self.n_tx)
        end = max((a + b.shape[1] for a, b in self._sent), default=0)
        start = end if at is None else int(at)
        if start < end:
            raise ValueError("a file is written from front to back")
        self._sent.append((start, x.copy()))
        return start

    def receive(self, n, at=None):
        first = self._time if at is None else int(at)
        i = np.arange(first, first + n)
        size = self._x.shape[1]
        if self.repeat and size:
            y = self._x[:, i % size]
        else:
            y = np.zeros((self.n_rx, n), np.complex64)
            ok = i < size
            y[:, ok] = self._x[:, i[ok]]
        self._time = first + n
        return y, first

    @property
    def sent(self) -> np.ndarray:
        """Everything that was transmitted so far."""
        n = max((a + b.shape[1] for a, b in self._sent), default=0)
        x = np.zeros((self.n_tx, n), np.complex64)
        for a, b in self._sent:
            x[:, a:a + b.shape[1]] = b
        return x

    def close(self):
        if self._tx is not None and self._sent:
            from .files import save_iq
            save_iq(self._tx, self.sent, self.sample_rate)
            self._tx = None


class ZmqRadio(Radio):
    """The network radio that srsRAN and OpenAirInterface use instead of
    hardware (needs ``pip install pyzmq``). Every antenna has its own socket:
    who wants samples sends one byte, and the other side answers with
    complex64 samples.

    ``tx`` and ``rx``: addresses, one per antenna. Our transmitter answers at
    ``tx``, for example ``"tcp://*:2101"``; ``rx`` is where the other side
    answers, ``"tcp://localhost:2100"``. ``timeout`` in s."""

    def __init__(self, tx=(), rx=(), sample_rate: float = 23.04e6, timeout: float = 10.0):
        try:
            import zmq
        except ImportError as e:
            raise ImportError("ZmqRadio needs pyzmq: pip install pyzmq") from e
        tx, rx = ([a] if isinstance(a, str) else list(a) for a in (tx, rx))
        self.sample_rate, self.n_tx, self.n_rx = float(sample_rate), len(tx), len(rx)
        self._zmq, self._context = zmq, zmq.Context()
        self._out, self._in = [], []
        for address in tx:
            self._out.append(self._socket(zmq.REP, timeout))
            self._out[-1].bind(address)
        for address in rx:
            self._in.append(self._socket(zmq.REQ, timeout))
            self._in[-1].connect(address)
        self._asked = [False] * self.n_rx
        self._have = [np.zeros(0, np.complex64) for _ in rx]
        self._time = self._sent = 0

    def _socket(self, kind, timeout):
        s = self._context.socket(kind)
        s.setsockopt(self._zmq.LINGER, 0)
        s.setsockopt(self._zmq.RCVTIMEO, int(timeout * 1e3))
        s.setsockopt(self._zmq.SNDTIMEO, int(timeout * 1e3))
        return s

    def _get(self, s, what):
        try:
            return s.recv()
        except self._zmq.Again as e:
            raise TimeoutError(f"no {what} from the other side") from e

    def now(self):
        return self._time

    def transmit(self, x, at=None):
        """Send samples; waits until the other side asks for them. ``at``
        fills the time until then with zeros."""
        x = _rows(x, self.n_tx)
        if at is not None and at != self._sent:
            if at < self._sent:
                raise ValueError(f"too late: sample {at} is over, it is {self._sent}")
            x = np.concatenate([np.zeros((self.n_tx, at - self._sent), np.complex64), x], axis=1)
        start = self._sent
        for s, row in zip(self._out, x):
            self._get(s, "request")
            s.send(np.ascontiguousarray(row).tobytes())
        self._sent += x.shape[1]
        return start

    def ask(self):
        """Ask for the next samples without waiting for them."""
        for i, s in enumerate(self._in):
            if not self._asked[i]:
                s.send(b"\xff")
                self._asked[i] = True

    def receive(self, n=None, at=None):
        """``n`` samples, or without ``n`` as many as the other side sends in
        one message."""
        if at is not None and at > self._time:
            self.receive(at - self._time)
        first = self._time
        need = 1 if n is None else int(n)
        while self.n_rx and min(h.size for h in self._have) < need:
            self.ask()
            for i, s in enumerate(self._in):
                new = np.frombuffer(self._get(s, "samples"), np.complex64)
                self._asked[i] = False
                self._have[i] = np.concatenate([self._have[i], new]) if self._have[i].size else new
        n = min(h.size for h in self._have) if n is None else need
        y = np.stack([h[:n] for h in self._have])
        self._have = [h[n:] for h in self._have]
        self._time += n
        return y, first

    def close(self):
        for s in self._in + self._out:
            s.close()
        self._context.term()


def _soapy():
    try:
        import SoapySDR
    except ImportError as e:
        raise ImportError("real radios need SoapySDR and the driver of the radio, for example with conda: "
                          "conda install -c conda-forge soapysdr soapysdr-module-uhd") from e
    return SoapySDR


def find_radios() -> list[dict]:
    """The radios that SoapySDR sees on this computer."""
    return [dict(d) for d in _soapy().Device.enumerate()]


class SoapyRadio(Radio):
    """A software-defined radio with a SoapySDR driver.

    ``device``: which one, as SoapySDR writes it (``"driver=uhd"``); see
    :func:`find_radios`. Frequencies in Hz, gains in dB. ``tx`` and ``rx``:
    the numbers of the channels. ``clock`` and ``time``: names of the sources
    (``"external"``, ``"gpsdo"``), which two radios must share for coherent
    measurements.

    Nothing is transmitted before :meth:`transmit` is called. Transmitting on
    the air needs a licence for the band almost everywhere: use a cable with
    an attenuator of at least 30 dB, or a shielded box.

    Not yet tested on a real radio."""

    def __init__(self, device="", sample_rate: float = 30.72e6, frequency: float = 3.5e9, tx=(0,), rx=(0,),
                 tx_gain: float = 0.0, rx_gain: float = 30.0, tx_antenna: str | None = None,
                 rx_antenna: str | None = None, bandwidth: float | None = None, clock: str | None = None,
                 time: str | None = None, timeout: float = 1.0):
        S = self._S = _soapy()
        self._tx, self._rx = list(tx), list(rx)
        self.n_tx, self.n_rx, self.timeout = len(self._tx), len(self._rx), float(timeout)
        self.device = S.Device(device)
        if clock:
            self.device.setClockSource(clock)
        if time:
            self.device.setTimeSource(time)
        for way, channels, gain, antenna in ((S.SOAPY_SDR_TX, self._tx, tx_gain, tx_antenna),
                                             (S.SOAPY_SDR_RX, self._rx, rx_gain, rx_antenna)):
            for c in channels:
                self.device.setSampleRate(way, c, sample_rate)
                if bandwidth:
                    self.device.setBandwidth(way, c, bandwidth)
                if antenna:
                    self.device.setAntenna(way, c, antenna)
                self.device.setGain(way, c, gain)
                self.device.setFrequency(way, c, frequency)
        some = (S.SOAPY_SDR_RX, self._rx[0]) if self._rx else (S.SOAPY_SDR_TX, self._tx[0])
        self.sample_rate = float(self.device.getSampleRate(*some))    # a radio takes the nearest it can do
        self.frequency = float(self.device.getFrequency(*some))
        self._out = self._in = None
        self._next = None
        self.overflows = self.underflows = 0

    def _ns(self, sample):
        return round(sample * 1e9 / self.sample_rate)

    def _count(self, ns):
        return round(ns * self.sample_rate / 1e9)

    def now(self):
        return self._count(self.device.getHardwareTime())

    def _start(self, at=None):
        S = self._S
        self._in = self.device.setupStream(S.SOAPY_SDR_RX, S.SOAPY_SDR_CF32, self._rx)
        if at is None:
            self.device.activateStream(self._in)
        else:
            self.device.activateStream(self._in, S.SOAPY_SDR_HAS_TIME, self._ns(at))

    def receive(self, n, at=None):
        S, n = self._S, int(n)
        if self._in is None:
            self._start(at)
        y = np.zeros((self.n_rx, n), np.complex64)
        first, have = None, 0
        while have < n:
            r = self.device.readStream(self._in, list(y[:, have:]), n - have,
                                       timeoutUs=int(self.timeout * 1e6))
            if r.ret == S.SOAPY_SDR_OVERFLOW:                          # samples were lost: start again behind the hole
                self.overflows += 1
                first, have, self._next = None, 0, None
                continue
            if r.ret == S.SOAPY_SDR_TIMEOUT:
                raise TimeoutError("the radio sends no samples")
            if r.ret < 0:
                raise OSError(f"the radio says {S.errToStr(r.ret)}")
            t = self._count(r.timeNs) if r.flags & S.SOAPY_SDR_HAS_TIME else self._next
            t = 0 if t is None else t
            self._next = t + r.ret
            if at is not None and first is None and t < at:           # throw away what is too early
                skip = min(at - t, r.ret)
                keep = r.ret - skip
                y[:, :keep] = y[:, skip:r.ret].copy()
                first, have = (at, keep) if keep else (None, 0)
                continue
            first = t if first is None else first
            have += r.ret
        return y, first

    def transmit(self, x, at=None):
        S, x = self._S, np.ascontiguousarray(_rows(x, self.n_tx))
        if self._out is None:
            self._out = self.device.setupStream(S.SOAPY_SDR_TX, S.SOAPY_SDR_CF32, self._tx)
            self.device.activateStream(self._out)
        sent, most = 0, max(int(self.device.getStreamMTU(self._out)), 1)
        while sent < x.shape[1]:
            m, flags, ns = min(x.shape[1] - sent, most), 0, 0
            if at is not None and sent == 0:
                flags, ns = S.SOAPY_SDR_HAS_TIME, self._ns(at)
            if at is not None and sent + m == x.shape[1]:             # only the last piece ends the burst
                flags |= S.SOAPY_SDR_END_BURST
            r = self.device.writeStream(self._out, list(x[:, sent:sent + m]), m, flags, ns,
                                        timeoutUs=int(self.timeout * 1e6))
            if r.ret == S.SOAPY_SDR_UNDERFLOW:
                self.underflows += 1
                continue
            if r.ret == S.SOAPY_SDR_TIMEOUT:
                raise TimeoutError("the radio takes no samples")
            if r.ret < 0:
                raise OSError(f"the radio says {S.errToStr(r.ret)}")
            sent += r.ret
        return at

    def close(self):
        for s in (self._in, self._out):
            if s is not None:
                self.device.deactivateStream(s)
                self.device.closeStream(s)
        self._in = self._out = None
