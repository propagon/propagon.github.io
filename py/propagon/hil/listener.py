"""Propagon's receivers on the signals of a running 5G network.

:class:`DataChannel` says where a PDSCH or PUSCH lies and how it is coded. It
turns bits into the samples of a slot and the samples of a slot into bits,
with the classical receiver of Propagon Link or a trained one.

:class:`Listener` does that to everything that crosses a bridge
(:mod:`propagon.hil.stacks`): it decodes each block before and after the
channel, so it knows which ones a receiver gets wrong. With ``help=True`` it
hands the stack a clean copy of every block that it could decode. A trained
receiver then works for a real gNB or UE, without a change in the stack::

    pusch = DataChannel(carrier, SharedChannel(link="uplink", ...), mcs=13, frequency=3619.2e6)
    ear = Listener(pusch, load_receiver("16qam"), help=True)
    RfsimBridge(down, up, tap=ear.tap("up"))

The place and the format of the channel must be known, as they are in the test
modes of the stacks: the listener does not read the control channel.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..link.detection import detect
from ..link.dmrs import SharedChannel, slot_grid
from ..link.estimation import estimate_channel
from ..link.modulation import modulate, scheme_name
from ..link.numerology import Carrier
from ..link.ofdm import ofdm_demodulate, ofdm_modulate, phase_compensation
from ..link.sch import mcs, sch_decode, sch_encode, tbs_lbrm
from ..link.sequences import descramble, scramble, scrambling_cinit

__all__ = ["Block", "DataChannel", "Listener"]

_SCHEMES = {1: "pi/2-bpsk", 2: "qpsk", 4: "16qam", 6: "64qam", 8: "256qam", 10: "1024qam"}


@dataclass
class Block:
    """One transport block: ``ok`` (its CRC), ``bits``, redundancy version
    ``rv``, the signal-to-noise ratio ``snr_db`` measured on the reference
    symbols (all antennas together) and the ``slot`` it came in."""
    ok: bool
    bits: np.ndarray
    rv: int
    snr_db: float
    slot: int = 0

    @property
    def data(self) -> bytes:
        """The bits as bytes."""
        return np.packbits(self.bits).tobytes()


@dataclass
class DataChannel:
    """A PDSCH or PUSCH with one codeword.

    ``carrier`` and ``channel``: :class:`propagon.link.Carrier` and
    :class:`propagon.link.SharedChannel` (resource blocks, symbols, reference
    symbols, RNTI). ``mcs`` with ``table`` as in :func:`propagon.link.mcs`, or
    the bits per symbol and the code rate, ``(4, 490 / 1024)``.
    ``frequency``: the centre of the carrier (Hz), for the phase that real
    transmitters put on every symbol; None when there is none. ``slots``:
    numbers of the slots in a frame that may hold the channel, None for all.
    ``advance``: samples by which the sender is ahead of the slots, as a UE
    is in the uplink. ``max_layers`` and ``max_qm``: the most that the cell
    allows, which limit the soft buffer (TS 38.212 5.4.2.1); None for no
    limit."""
    carrier: Carrier
    channel: SharedChannel
    mcs: int | tuple = 0
    table: str = "qam64"
    frequency: float | None = None
    cell_id: int = 0
    slots: tuple | None = None
    advance: int = 0
    max_layers: int | None = None
    max_qm: int = 6
    _grids: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.qm, self.rate = self.mcs if isinstance(self.mcs, tuple) else mcs(self.mcs, self.table)
        self.scheme = scheme_name(_SCHEMES[self.qm])
        if self.channel.n_layers > 4:
            raise ValueError("one codeword has at most four layers")

    def grid(self, slot: int = 0):
        """The :class:`propagon.link.SlotGrid` of slot ``slot`` of a frame."""
        slot = int(slot) % self.carrier.slots_per_frame
        if slot not in self._grids:
            self._grids[slot] = slot_grid(self.carrier, self.channel, slot=slot, cell_id=self.cell_id)
        return self._grids[slot]

    @property
    def tbs(self) -> int:
        """Bits in a transport block."""
        return self.grid(0).tbs(self.qm, self.rate)

    @property
    def slot_samples(self) -> int:
        """Samples in a slot."""
        return self.carrier.slot_samples(1)

    @property
    def _limit(self):
        if self.max_layers is None:
            return None
        return tbs_lbrm(self.grid(0).rb[1] if self.channel.n_rb is None else self.carrier.n_rb, self.max_layers,
                        self.max_qm)

    # -- sending --------------------------------------------------------

    def symbols(self, bits, slot: int = 0, rv: int = 0) -> np.ndarray:
        """The resource grid ``(n_layers, n_sc, n_symbols)`` that carries
        ``bits``, with reference symbols."""
        sg = self.grid(slot)
        n = sg.n_layers
        cw = sch_encode(np.asarray(bits, np.int8), self.rate, sg.n_data_re * self.qm * n, self.qm, n, rv, self._limit)
        d = modulate(scramble(cw, scrambling_cinit(self.channel.rnti, sg.n_id)), self.scheme)
        return sg.map(np.asarray(d).reshape(-1, n).T)

    def waveform(self, bits=None, slot: int = 0, rv: int = 0, rng=None) -> np.ndarray:
        """The samples ``(n_layers, n)`` of a slot. Without ``bits`` they are
        random."""
        if bits is None:
            bits = np.random.default_rng(rng).integers(0, 2, self.tbs)
        g = self.symbols(bits, slot, rv)
        if self.frequency is not None:
            g = g * phase_compensation(self.carrier, self.frequency, 1, slot)
        return ofdm_modulate(g, self.carrier, first_slot=slot).astype(np.complex64)

    # -- receiving ------------------------------------------------------

    def demodulate(self, samples, slot: int = 0) -> np.ndarray:
        """The resource grid ``(n_rx, n_sc, n_symbols)`` of the samples of a
        slot."""
        y = ofdm_demodulate(np.atleast_2d(np.asarray(samples)), self.carrier, 1, first_slot=slot)
        if self.frequency is not None:
            y = y * np.conj(phase_compensation(self.carrier, self.frequency, 1, slot))
        return y

    def llr(self, y, slot: int = 0, receiver=None, estimator: str = "lmmse", detector: str = "mmse"):
        """``(LLRs of the codeword, SNR in dB)`` of a received grid ``y``.

        ``receiver``: a trained one (:class:`propagon.link.NeuralReceiver`),
        or None for ``estimator`` and ``detector`` of Propagon Link."""
        sg = self.grid(slot)
        y = np.asarray(y)
        scale = np.sqrt(np.mean(np.abs(sg.extract(y)) ** 2))
        if not scale > 0:
            return np.zeros(sg.n_data_re * self.qm * sg.n_layers), -np.inf
        y = y / scale                                                 # a radio may give any level
        # A signal without any noise makes the estimators divide by zero.
        est = estimate_channel(y, sg, method=estimator)
        n0 = max(float(est.n0), 1e-6)
        snr = 10 * np.log10(max(np.mean(np.abs(est.H) ** 2) * sg.n_layers * y.shape[0] / n0, 1e-12))
        if receiver is not None:
            soft = np.asarray(receiver.llr(y, sg, n0))
        else:
            soft = detect(sg.extract(y).T, sg.extract_channel(est.H), n0 + float(np.sum(est.err_var)), self.scheme,
                          detector)
        soft = descramble(np.clip(soft, -1e3, 1e3).reshape(-1), scrambling_cinit(self.channel.rnti, sg.n_id))
        return soft, float(snr)

    def decode(self, samples, slot: int = 0, receiver=None, rvs=(0, 2, 3, 1), estimator: str = "lmmse",
               detector: str = "mmse", max_iter: int = 20) -> Block:
        """The transport block in the samples ``(n_rx, n)`` of a slot. The
        redundancy versions ``rvs`` are tried in this order."""
        return self.decode_grid(self.demodulate(samples, slot), slot, receiver, rvs, estimator, detector, max_iter)

    def decode_grid(self, y, slot: int = 0, receiver=None, rvs=(0, 2, 3, 1), estimator: str = "lmmse",
                    detector: str = "mmse", max_iter: int = 20) -> Block:
        """Like :meth:`decode`, from the resource grid ``(n_rx, n_sc,
        n_symbols)``."""
        soft, snr = self.llr(y, slot, receiver, estimator, detector)
        first = None
        for rv in np.atleast_1d(rvs):
            r = sch_decode(soft, self.tbs, self.rate, self.qm, self.channel.n_layers, rv=int(rv), tbs_lbrm=self._limit,
                           max_iter=max_iter)
            b = Block(bool(r.tb_ok), np.asarray(r.bits, np.int8), int(rv), snr, int(slot))
            if b.ok:
                return b
            first = b if first is None else first
        return first


class Listener:
    """Decodes a :class:`DataChannel` in a stream of samples.

    ``receiver``: a trained receiver, or None for the classical one.
    ``truth``: decode the signal before the channel too. Then the listener
    knows what was sent, ``errors`` counts the blocks that were lost, and
    slots in which the stack sent nothing do not count.

    ``help``: give the stack a clean copy of every block that was decoded, at
    ``clean_snr`` dB above the noise, in place of what came through the
    channel; everything else in the slot stays as it was received.
    ``every``: look at one of so many slots only.

    ``sent``, ``decoded`` and ``errors`` count blocks, ``first`` those that
    were sent for the first time (redundancy version 0) and ``first_errors``
    the lost ones among them. ``repeated``: how many of the ``first`` were
    sent again with the same bits, because the receiver of the stack had lost
    them (needs ``truth``). ``blocks`` keeps the last 1000 received
    blocks."""

    def __init__(self, channel: DataChannel, receiver=None, truth: bool = True, help: bool = False,
                 clean_snr: float = 30.0, every: int = 1, max_iter: int = 20, rng=0):
        self.channel, self.receiver, self.truth, self.help = channel, receiver, bool(truth), bool(help)
        self.clean_snr, self.every, self.max_iter = float(clean_snr), int(every), int(max_iter)
        self.rng = np.random.default_rng(rng)
        self.sent = self.decoded = self.errors = self.first = self.first_errors = self.replaced = self.split = 0
        self.repeated = 0
        self._open: dict = {}                                          # bits of the last blocks sent for the first time
        self.blocks: list = []
        self._seen = 0

    @property
    def bler(self) -> float:
        """Share of the blocks that were lost."""
        return self.errors / self.sent if self.sent else float("nan")

    @property
    def first_bler(self) -> float:
        """The same for blocks that were sent for the first time."""
        return self.first_errors / self.first if self.first else float("nan")

    def tap(self, way: str):
        """The function to give a bridge as its ``tap``: listens to the
        direction ``"down"`` or ``"up"``."""
        if way not in ("down", "up"):
            raise ValueError("the direction is 'down' or 'up'")

        def listen(direction, at, x, y):
            return self.hear(at, x, y) if direction == way else None
        return listen

    def hear(self, at: int, x, y):
        """Samples ``x`` before and ``y`` after the channel, the first of them
        with number ``at``; ``x`` may be None without ``truth``. Returns what
        the stack should get instead of ``y``, or None."""
        c = self.channel
        n = c.slot_samples
        out = None
        slot = -(-(at + c.advance) // n)                              # the first that begins in this block
        a = slot * n - c.advance - at
        if a >= y.shape[1] or a + n > y.shape[1]:
            self.split += a < y.shape[1]                              # it does not end here
        while a + n <= y.shape[1]:
            number = slot % c.carrier.slots_per_frame
            if c.slots is None or number in c.slots:
                new = self._slot(None if x is None else x[:, a:a + n], y[:, a:a + n], number)
                if new is not None:
                    out = np.array(y) if out is None else out
                    out[:, a:a + n] = new
            slot, a = slot + 1, a + n
        return out

    def _slot(self, x, y, slot):
        c = self.channel
        known = None
        if self.truth:
            if not np.any(x):
                return None
            known = c.decode(x[:c.channel.n_layers], slot, max_iter=self.max_iter)
            if not known.ok:                                          # another channel, or none
                return None
            bits = known.bits.tobytes()
            if known.rv == 0:
                self._open.pop(bits, None)
                self._open[bits] = True
                if len(self._open) > 64:                              # more than there are HARQ processes
                    del self._open[next(iter(self._open))]
            elif self._open.pop(bits, None):
                self.repeated += 1
        self._seen += 1
        if (self._seen - 1) % self.every:
            return None
        g = c.demodulate(y, slot)
        got = c.decode_grid(g, slot, self.receiver, (known.rv,) if known else (0, 2, 3, 1), max_iter=self.max_iter)
        right = got.ok and (known is None or np.array_equal(got.bits, known.bits))
        self.sent += 1
        self.decoded += right
        self.errors += not right
        if got.rv == 0:
            self.first += 1
            self.first_errors += not right
        self.blocks = self.blocks[-999:] + [got]
        if not (self.help and right):
            return None
        self.replaced += 1
        return self._clean(g, got, slot)

    def _clean(self, g, block, slot):
        """The received grid with the block as if it came over a cable."""
        c, sg = self.channel, self.channel.grid(slot)
        s = c.symbols(block.bits, slot, block.rv).sum(0)
        ours = sg.data | (sg.dmrs_group > 0) | (np.abs(s) > 0)
        level = np.sqrt(np.mean(np.abs(g[:, ours]) ** 2) / max(np.mean(np.abs(s[ours]) ** 2), 1e-30))
        w = self.rng.normal(size=(2, g.shape[0], int(ours.sum())))
        g = g.copy()
        g[:, ours] = level * (s[ours] + 10 ** (-self.clean_snr / 20) / np.sqrt(2) * (w[0] + 1j * w[1]))
        if c.frequency is not None:
            g = g * phase_compensation(c.carrier, c.frequency, 1, slot)
        return ofdm_modulate(g, c.carrier, first_slot=slot).astype(np.complex64)
