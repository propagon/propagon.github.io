"""Standard test waveforms: NR test models and reference channels.

:func:`test_model` makes the signals with which 3GPP tests the transmitter of
a base station, NR-FR1-TM1.1 to TM3.3 (TS 38.141-1 clause 4.9.2) and
NR-FR2-TM1.1 to TM3.1a (TS 38.141-2 clause 4.9.2), for every channel bandwidth
and subcarrier spacing, FDD and TDD. :func:`reference_channel` makes the
uplink signals with which it tests the receiver, the fixed reference channels
of TS 38.104 Annex A. Play them with a radio (:mod:`propagon.hil.radio`) or
save them for a signal generator (:func:`~propagon.hil.save_iq`)::

    w = test_model("NR-FR1-TM3.1", bandwidth_mhz=20, scs_khz=30)
    w.save("tm31.wv")

:func:`measure` does what a signal analyser does with a recording of one of
them: frequency error, clock error, and the error vector magnitude (EVM) as
Annex H of TS 38.141-1 defines it, next to the limit.

The numbers come from the documents (``tools/extract_38141_test_models.py``).
Not included: the test models for subband full duplex and for NB-IoT inside
the band.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from ..link.dmrs import DMRSConfig, PTRSConfig, SharedChannel, dmrs_cinit, slot_grid
from ..link.modulation import modulate, scheme_name
from ..link.numerology import Carrier
from ..link.ofdm import ofdm_modulate, phase_compensation
from ..link.sequences import qpsk_sequence, scramble, scrambling_cinit

__all__ = ["Part", "Quality", "TestWaveform", "measure", "pn23", "reference_channel", "reference_channels",
           "test_model", "test_models"]

_QM = {"qpsk": 2, "16qam": 4, "64qam": 6, "256qam": 8, "1024qam": 10}


@lru_cache(None)
def _data() -> dict:
    with open(Path(__file__).with_name("data") / "test_models.json", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(None)
def _group_sizes() -> list:
    with open(Path(__file__).parents[1] / "data" / "nr_38214_tables.json", encoding="utf-8") as f:
        return json.load(f)["rbg_size"]["rows"]


def pn23(n: int, start: int = 0) -> np.ndarray:
    """Bits ``start`` to ``start + n - 1`` of the PN23 sequence of ITU-T O.150,
    x^23 + x^18 + 1, from a register full of ones."""
    total = start + n
    out = np.ones(max(total, 23), np.uint8)
    have = 23
    while have < total:                                               # x^(23 s) + x^(18 s) + 1 for s = 2^k holds too
        s = 1
        while 46 * s <= have:
            s *= 2
        m = min(18 * s, total - have)
        out[have:have + m] = out[have - 23 * s:have - 23 * s + m] ^ out[have - 18 * s:have - 18 * s + m]
        have += m
    return out[start:total]


@dataclass
class Part:
    """One channel of a test waveform. ``data`` and ``dmrs``: masks
    ``(n_sc, n_symbols)`` of its resource elements; ``measured``: its EVM
    counts for the test."""
    name: str
    scheme: str
    level_db: float
    measured: bool
    data: np.ndarray = field(repr=False)
    dmrs: np.ndarray = field(repr=False)


@dataclass
class TestWaveform:
    """A signal that is known sample by sample.

    ``grid``: the resource grid ``(ports, n_sc, n_symbols)`` with 0 dB for a
    resource element without boost; ``parts``: the channels in it;
    ``frequency``: the carrier frequency (Hz) whose phase the symbols carry
    (TS 38.211 clause 5.4), or None. The signal repeats after its end without
    a break. A reference channel also has ``channel``, the
    :class:`~propagon.hil.DataChannel` that decodes it, and ``blocks``,
    ``{slot: bits}``."""
    __test__ = False                                                  # not a test, whatever pytest thinks
    name: str
    carrier: Carrier
    grid: np.ndarray = field(repr=False)
    parts: list = field(repr=False)
    duplex: str = "FDD"
    frequency: float | None = None
    period: int = 0
    limits: dict = field(default_factory=dict, repr=False)
    channel: object = field(default=None, repr=False)
    blocks: dict = field(default_factory=dict, repr=False)

    @property
    def sample_rate(self) -> float:
        return self.carrier.sample_rate

    @property
    def n_slots(self) -> int:
        return self.grid.shape[2] // self.carrier.symbols_per_slot

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return self.samples.shape[1] / self.sample_rate

    @cached_property
    def samples(self) -> np.ndarray:
        """The signal ``(ports, n)``, complex64."""
        return self.waveform()

    def waveform(self, window: int = 0) -> np.ndarray:
        """The signal with ``window`` samples of overlap between the symbols,
        which lowers what it sends beside its band."""
        g = self.grid
        if self.frequency is not None:
            g = g * phase_compensation(self.carrier, self.frequency, self.n_slots)
        return ofdm_modulate(g, self.carrier, window=window).astype(np.complex64)

    def save(self, path, **kw):
        """Write the signal to a file, see :func:`propagon.hil.save_iq`."""
        from .files import save_iq
        kw.setdefault("description", self.name)
        return save_iq(path, self.samples, self.sample_rate, **kw)


def test_models() -> dict:
    """``{name: what the documents use it for}``"""
    return {k: list(v["uses"]) for k, v in _data()["models"].items()}


test_models.__test__ = False


def _pattern(table: dict, scs: float, duplex: str, slots: int):
    """Downlink and uplink symbols ``(first, how many)`` of every slot."""
    if duplex.upper() == "FDD":
        return [(0, 14)] * slots, [(0, 14)] * slots
    if duplex.upper() != "TDD":
        raise ValueError("duplex must be 'FDD' or 'TDD'")
    key = f"{scs:g}"
    if key not in table:
        raise ValueError(f"no TDD pattern for a subcarrier spacing of {key} kHz: {', '.join(table)}")
    ms, d, ds, u, us = table[key]
    n = round(ms * scs / 15)
    down = [14 if s < d else ds if s == d else 0 for s in range(n)]
    up = [14 if s >= n - u else us if s == n - u - 1 else 0 for s in range(n)]
    return [(0, down[s % n]) for s in range(slots)], [(14 - up[s % n], up[s % n]) for s in range(slots)]


def _groups(n_rb: int, fraction: float) -> list:
    """Numbers of the resource blocks in the groups that are boosted or
    lowered (Tables 4.9.2.2.2-1, 4.9.2.2.7-1 and 4.9.2.2.8-1)."""
    size = n_rb - 3
    P = next(r[2] for r in _group_sizes() if r[0] <= size <= r[1])
    full = (size + 3 % P - P) // P
    count = min(math.floor(fraction * size / P + 1e-9), (full - full % 2) // 2 + 1)
    where = [(size + 3 % P) // P - 1]
    if count > 1:
        where += list(range(1, 2 * (count - 2) + 2, 2))
    first = 3 // P                                                    # group 0 begins at block 3, inside this one
    out = []
    for g in where[:max(count, 0)]:
        out += [b for b in range((first + g) * P, (first + g + 1) * P) if 3 <= b < n_rb]
    return sorted(out)


def _pdcch(carrier, cfg, slot, cell_id, bits):
    """Values and masks of a PDCCH of one control channel element."""
    K, L = carrier.n_sc, cfg["symbols"]
    g = np.zeros((K, 14), complex)
    dm, data = np.zeros((K, 14), bool), np.zeros((K, 14), bool)
    k0 = 12 * cfg["rb_start"]
    k = np.arange(k0, k0 + 12 * cfg["n_rb"])
    pilot = k[k % 4 == 1]
    for l in range(L):
        first = 3 * (carrier.n_start + cfg["rb_start"])
        g[pilot, l] = qpsk_sequence(dmrs_cinit(slot, l, cell_id, 0), pilot.size, first)
        dm[pilot, l] = True
        data[k, l] = True
    data &= ~dm
    ll, kk = np.nonzero(data.T)
    g[kk, ll] = modulate(scramble(bits, cell_id), "qpsk")
    return g, data, dm


def _pdsch(carrier, cfg, slot, cell_id, user, blocks, start, length, layers):
    """The :class:`~propagon.link.SlotGrid` of a PDSCH and the masks of its
    data and reference symbols."""
    whole = len(blocks) == blocks[-1] - blocks[0] + 1
    ptrs = PTRSConfig(**cfg["ptrs"]) if "ptrs" in cfg else None
    ch = SharedChannel(mapping="A", start_symbol=start, n_symbols=length, rb_start=blocks[0] if whole else 0,
                       n_rb=len(blocks) if whole else None, ports=tuple(range(layers)), ptrs=ptrs,
                       dmrs=DMRSConfig(additional_position=cfg["additional_position"],
                                       type_a_position=cfg["type_a_position"], cdm_groups_without_data=1),
                       rnti=user, n_id=cell_id)
    sg = slot_grid(carrier, ch, slot=slot, cell_id=cell_id)
    keep = np.zeros(carrier.n_rb, bool)
    keep[blocks] = True
    keep = np.repeat(keep, 12)[:, None]
    return sg, sg.data & keep, (sg.dmrs_group > 0) & keep


def test_model(name: str = "NR-FR1-TM3.1", bandwidth_mhz: float = 20, scs_khz: float | None = None,
               duplex: str = "TDD", scheme: str | None = None, layers: int = 1, cell_id: int = 1,
               periods: int | None = None, frequency: float | None = None, nfft: int | None = None,
               fr: str | None = None) -> TestWaveform:
    """An NR test model. ``name`` may leave out ``NR-FR1-``.

    ``scs_khz``: 30 kHz in FR1 and 120 kHz in FR2 unless given. ``scheme``:
    the modulation where the model leaves a choice (NR-FR2-TM2 and TM3.1).
    ``layers=2``: TM1.1 with two layers, one for each antenna connector, for
    the test of the time alignment. ``cell_id``: 1 for the lowest carrier of a
    test, 2 for the next. ``periods``: how many frames (blocks of 80 slots in
    FR2-2); the documents say one for FDD and two for TDD, and all are the
    same. ``fr``: ``"FR2-2"`` for a bandwidth that FR2-1 has too."""
    if not name.startswith("NR-"):
        name = "NR-FR1-" + name
    if name not in _data()["models"]:
        raise ValueError(f"unknown test model {name}: {', '.join(_data()['models'])}")
    m, band = _data()["models"][name], name[3:6]
    cfg = _data()[band]
    if scs_khz is None:
        scs_khz = 30 if band == "FR1" else 120
    carrier = Carrier(bandwidth_mhz=bandwidth_mhz, scs_khz=scs_khz, nfft=nfft,
                      fr=fr or ("FR1" if band == "FR1" else None if scs_khz > 60 else "FR2-1"))
    N = carrier.n_rb
    main = scheme_name(scheme) if scheme else m.get("scheme")
    if scheme and main not in m.get("schemes", [m.get("scheme")]):
        raise ValueError(f"{name} has {' or '.join(m.get('schemes', [m.get('scheme') or 'a fixed set']))}, not {scheme}")
    if layers not in (1, 2) or (layers == 2 and not name.endswith("TM1.1")):
        raise ValueError("two layers are for TM1.1 only")
    late = band == "FR2" and (scs_khz > 120 or (fr or "").upper() == "FR2-2" or bandwidth_mhz > 400)
    slots = 80 if late else carrier.slots_per_frame
    if periods is None:
        periods = 1 if duplex.upper() == "FDD" else 2
    down, _ = _pattern(cfg["tdd"], scs_khz, duplex, slots)
    users = {int(k): v for k, v in cfg["pdsch"]["users"].items()}

    # (user, scheme, level, measured, blocks) of the shared channels
    if m["kind"] == "full":
        shares = [(0, main, 0.0, True, range(3, N)), (2, main, 0.0, True, range(3))]
    elif m["kind"] == "groups":
        some = _groups(N, m["fraction"])
        rest = sorted(set(range(3, N)) - set(some))
        lift = 10 ** (m["level_db"] / 10)
        left = 10 * math.log10((N - 3 - lift * len(some)) / len(rest))
        shares = [(m["groups_user"], m["groups_scheme"], m["level_db"], m["groups_user"] in m["measured"], some),
                  (m["rest_user"], m["rest_scheme"], left, m["rest_user"] in m["measured"], rest),
                  (2, "qpsk", 0.0, False, range(3))]
    else:
        shares = [(2, main, 0.0, True, None)]                         # one block, which moves from slot to slot

    K, T = carrier.n_sc, 14 * slots
    build = periods if late else 1                                    # in FR2-2 the reference symbols go on
    grid = np.zeros((layers, K, build * T), np.complex64)
    parts = [Part("PDCCH", "qpsk", 0.0, False, np.zeros((K, build * T), bool), np.zeros((K, build * T), bool))]
    parts += [Part(f"PDSCH {u}", s, level, on, np.zeros((K, build * T), bool), np.zeros((K, build * T), bool))
              for u, s, level, on, _ in shares]
    for period in range(build):
        used = dict.fromkeys(["PDCCH", *(u for u, *_ in shares)], 0)
        for s in range(slots):
            n = down[s][1]
            if n == 0:
                continue
            number = (period * slots + s) % carrier.slots_per_frame
            at = slice(period * T + 14 * s, period * T + 14 * (s + 1))
            g, data, dm = _pdcch(carrier, cfg["pdcch"], number, cell_id, pn23(108, used["PDCCH"]))
            used["PDCCH"] += 108
            grid[0, :, at] += g
            parts[0].data[:, at], parts[0].dmrs[:, at] = data, dm
            for part, (user, mod, level, _, blocks) in zip(parts[1:], shares):
                if blocks is None:
                    blocks = [(0, N // 2, N - 1)[s % 3]]
                first = users[user]["start_symbol"]
                sg, data, dm = _pdsch(carrier, cfg["pdsch"], number, cell_id, user, list(blocks), first, n - first, layers)
                ll, kk = np.nonzero(data.T)
                bits = pn23(kk.size * _QM[mod] * layers, used[user])
                used[user] += bits.size
                d = modulate(scramble(bits, scrambling_cinit(user, cell_id)), mod).reshape(-1, layers).T
                here = dm | (sg.ptrs_re & np.repeat(np.isin(np.arange(N), blocks), 12)[:, None])
                g = np.where(here, sg.dmrs + sg.ptrs, 0)
                g[:, kk, ll] = d
                grid[:, :, at] += 10 ** (level / 20) * g
                part.data[:, at], part.dmrs[:, at] = data, dm
    if build < periods:
        grid = np.tile(grid, (1, 1, periods))
        for p in parts:
            p.data, p.dmrs = np.tile(p.data, periods), np.tile(p.dmrs, periods)
    limits = {}
    for p in parts:
        if p.measured:
            v = cfg["evm_percent"][p.scheme]
            limits[p.scheme] = v[1 if frequency and frequency > 4.2e9 else 0] if isinstance(v, list) else v
    return TestWaveform(name, carrier, grid, parts, duplex.upper(), frequency, slots, limits)


test_model.__test__ = False


def reference_channels() -> dict:
    """``{name: description}`` of the uplink reference channels: sensitivity
    (A1), dynamic range (A2) and performance (A3 and above)."""
    from ..link.conformance import _frc, frcs
    out = {n: _frc(d, n).description for n, d in _data()["frc"].items()}
    for f in frcs():
        out.setdefault(f.name, f.description)
    return out


def reference_channel(name: str = "G-FR1-A1-5", bandwidth_mhz: float | None = None, rb_start: int = 0,
                      duplex: str = "TDD", mapping: str = "A", table: str | None = None, cell_id: int = 0,
                      rnti: int = 1, bits=None, frequency: float | None = None,
                      nfft: int | None = None) -> TestWaveform:
    """One frame of an uplink reference channel (TS 38.104 Annex A) with
    CP-OFDM, redundancy version 0, in the uplink slots of ``duplex``.

    ``bandwidth_mhz``: put it in a wider carrier, from the resource block
    ``rb_start``. ``mapping`` and ``table`` as in
    :func:`propagon.link.conformance.pusch_slot` and
    :func:`propagon.link.conformance.frc`. ``bits``:
    ``{slot: bits}`` of the transport blocks, or None for PN23. What it
    returns can decode a recording: ``w.channel.decode(samples of a slot,
    slot)``."""
    from dataclasses import replace

    from ..link.conformance import _frc, frc, pusch_slot
    from .listener import DataChannel
    own = _data()["frc"].get(name)
    f = _frc(own, name) if own else frc(name, table)
    _, ch = pusch_slot(f, mapping, cell_id=cell_id)
    size = {"n_rb": f.n_rb} if bandwidth_mhz is None else {"bandwidth_mhz": bandwidth_mhz}
    carrier = Carrier(scs_khz=f.scs_khz, nfft=nfft, **size)
    ch = replace(ch, rb_start=rb_start, n_rb=f.n_rb, rnti=rnti)
    dc = DataChannel(carrier, ch, mcs=(f.qm, f.rate), frequency=frequency, cell_id=cell_id)
    slots = carrier.slots_per_frame
    _, up = _pattern(_data()["FR1" if f.scs_khz <= 60 and "FR1" in name else "FR2"]["tdd"], f.scs_khz, duplex, slots)
    use = [s for s in range(slots) if up[s][1] == 14]
    dc.slots = tuple(use)
    if bits is None:
        stream = pn23(len(use) * dc.tbs)
        bits = {s: stream[i * dc.tbs:(i + 1) * dc.tbs] for i, s in enumerate(use)}
    grid = np.zeros((f.layers, carrier.n_sc, 14 * slots), np.complex64)
    data, dm = np.zeros((2, carrier.n_sc, 14 * slots), bool)
    for s in use:
        at = slice(14 * s, 14 * (s + 1))
        grid[:, :, at] = dc.symbols(bits[s], s)
        data[:, at], dm[:, at] = dc.grid(s).data, np.any(dc.grid(s).dmrs != 0, 0)
    part = Part("PUSCH", scheme_name(f.scheme), 0.0, True, data, dm)
    return TestWaveform(name, carrier, grid, [part], duplex.upper(), frequency, slots, {}, dc,
                        {s: np.asarray(bits[s], np.int8) for s in use})


# -- measuring ----------------------------------------------------------------


@dataclass
class Quality:
    """What :func:`measure` found. ``evm``: percent for every modulation;
    ``limits``: what the test allows; ``frequency_error`` in Hz;
    ``clock_error`` in ppm (both of the recording against the waveform);
    ``delay``: samples from the start of the recording to the start of the
    waveform; ``power_db``: mean power of a resource element without boost, in
    dB of the unit of the samples; ``constellation``: ``{scheme: received data
    symbols}`` after the equaliser."""
    evm: dict
    limits: dict
    frequency_error: float
    clock_error: float
    delay: int
    power_db: float
    equalizer: np.ndarray = field(repr=False)
    constellation: dict = field(repr=False)

    @property
    def passed(self) -> bool | None:
        """Is every EVM inside its limit? None without a limit."""
        if not self.limits:
            return None
        return all(self.evm[k] <= v for k, v in self.limits.items() if k in self.evm)

    def __str__(self):
        evm = ", ".join(f"{k.upper()} {v:.2f} %" + (f" (limit {self.limits[k]:g} %)" if k in self.limits else "")
                        for k, v in self.evm.items())
        return f"EVM {evm}; frequency error {self.frequency_error:.1f} Hz; clock error {self.clock_error:.3f} ppm"


def _align(x, ref, carrier, loop, widest):
    """``(delay, frequency offset)`` of a known signal in a recording."""
    N, fs = carrier.nfft, carrier.sample_rate
    # The product of samples N apart does not turn with the frequency offset; its phase tells the offset, up to
    # whole subcarrier spacings.
    u, v = x[N:] * np.conj(x[:-N]), (np.roll(ref, -N) if loop else np.append(ref[N:], np.zeros(N))) * np.conj(ref)
    size = 1 << math.ceil(math.log2(u.size + v.size))
    c = np.fft.ifft(np.fft.fft(u, size) * np.conj(np.fft.fft(v, size)))
    if loop:                                                          # a lag and the lag one length later are the same
        lags = np.concatenate([c[size - ref.size:], c[:u.size]])
        c = np.concatenate([lags, np.zeros(-lags.size % ref.size)]).reshape(-1, ref.size).sum(0)
    delay = int(np.argmax(np.abs(c)))
    turn = np.angle(c[delay]) / (2 * np.pi)
    if not loop and delay >= u.size:
        delay -= size

    # The rest from some strong slots.
    n = carrier.slot_samples(1)
    reach = min(n // 4, 2 * N)
    begins = [q for q in range(0, ref.size - n + 1, n) if delay + q - reach >= 0 and delay + q + n + reach <= x.size]
    if loop:
        begins += [q for q in range(ref.size, ref.size + x.size, n) if delay + q + n + reach <= x.size]
    begins = sorted(begins, key=lambda q: -np.sum(np.abs(ref[q % ref.size:][:n]) ** 2))[:9]
    size = 1 << math.ceil(math.log2(2 * n + 2 * reach))
    best = (0.0, delay, turn * fs / N)
    for m in range(-widest, widest + 1):
        f = (turn + m) / N
        w = np.exp(-2j * np.pi * f * np.arange(n + 2 * reach))
        p = np.zeros(2 * reach + 1)
        for q in begins:
            seg = np.fft.fft(x[delay + q - reach:delay + q + n + reach] * w, size)
            p += np.abs(np.fft.ifft(seg * np.conj(np.fft.fft(ref[q % ref.size:][:n], size)))[:2 * reach + 1]) ** 2
        e = int(np.argmax(p))
        if p[e] > best[0]:
            best = p[e], delay + e - reach, f * fs
    return best[1:]


def _spectra(x, carrier, starts, offsets, lead):
    """FFT of the symbols whose cyclic prefix begins at ``starts``, with the
    window ``offsets`` samples later, as if it had begun ``lead`` samples
    after that."""
    N = carrier.nfft
    F = np.fft.fft(x[(starts + offsets)[:, None] + np.arange(N)], axis=1)[:, carrier.fft_bins()].T / math.sqrt(N)
    if np.ptp(lead) == 0:
        return F * np.exp(2j * np.pi * lead[0] / N * np.arange(-(carrier.n_sc // 2), carrier.n_sc - carrier.n_sc // 2))[:, None]
    return F * np.exp(2j * np.pi / N * np.outer(np.arange(-(carrier.n_sc // 2), carrier.n_sc - carrier.n_sc // 2), lead))


def measure(samples, waveform: TestWaveform, loop: bool = False, smoothing: int = 19,
            subcarriers: int = 3) -> Quality:
    """Find ``waveform`` in a recording and measure its quality (TS 38.141-1
    Annex H).

    ``samples``: one antenna, at the sample rate of the waveform. ``loop``:
    the transmitter repeats the waveform without a break, so the recording may
    begin anywhere in it. ``smoothing``: how many reference subcarriers the
    equaliser averages, 19 in the test; use 1 when the signal came through a
    channel with echoes. ``subcarriers``: search for frequency offsets of up
    to so many subcarrier spacings."""
    from ..link.impairments import _smooth, evm_window
    w, c = waveform, waveform.carrier
    x = np.asarray(samples)
    if x.ndim == 2 and x.shape[0] == 1:
        x = x[0]
    if x.ndim != 1:
        raise ValueError("measure() takes the signal of one antenna")
    if x.size < c.slot_samples(2):
        raise ValueError("the recording is shorter than two slots")
    x = x.astype(complex)
    fs, N, L = c.sample_rate, c.nfft, c.symbols_per_slot
    ref, ideal = w.samples.sum(0), w.grid.sum(0)
    delay, offset = _align(x, ref, c, loop, subcarriers)
    if w.frequency is not None:
        ideal = ideal * phase_compensation(c, w.frequency, w.n_slots)

    # The symbols that lie inside the recording, and their place in the waveform.
    cps, st = c.cp_lengths(w.n_slots), c.symbol_starts(w.n_slots)
    turns = range(-1, x.size // ref.size + 1) if loop else (0,)
    starts = np.concatenate([delay + k * ref.size + st for k in turns])
    which = np.concatenate([np.arange(st.size) for _ in turns])
    used = np.any(ideal != 0, 0)
    ok = (starts >= 0) & (starts + cps[which] + N <= x.size) & used[which]
    starts, which = starts[ok], which[ok]
    if starts.size < L:
        raise ValueError("less than a slot of the waveform lies in the recording")
    cp, I = cps[which], ideal[:, which]
    t = (starts + cp + N / 2) / fs
    middle = t.mean()
    k = c.subcarrier_frequencies()

    # Frequency and clock error: the phase of the symbols, and how it leans over the band as time goes by.
    n = np.arange(x.size) / fs
    x = x * np.exp(-2j * np.pi * offset * (n - middle))
    R = _spectra(x, c, starts, cp // 2, cp - cp // 2) * np.conj(I)
    fine = drift = 0.0
    step = np.diff(t)
    near = step < 1.5 * (N + cp.max()) / fs
    early, late = t < middle, t >= middle
    gap = t[late].mean() - t[early].mean()
    for _ in range(4):
        a = (R * np.exp(2j * np.pi * drift * np.outer(k, t - middle))).sum(0) * np.exp(-2j * np.pi * fine * (t - middle))
        for _ in range(3):                                            # neighbours first, then a line through all
            slope = np.angle(np.sum(a[1:] * np.conj(a[:-1]) * near)) / (2 * np.pi * np.median(step[near]))
            a = a * np.exp(-2j * np.pi * slope * (t - middle))
            fine += slope
        fine += np.polyfit(t - middle, np.unwrap(np.angle(a)), 1, w=np.sqrt(np.abs(a)))[0] / (2 * np.pi)
        turned = R * np.exp(-2j * np.pi * (fine * (t - middle) - drift * np.outer(k, t - middle)))
        D = turned[:, late].sum(1) * np.conj(turned[:, early].sum(1))
        W = np.abs(D)
        D = D * np.exp(-1j * np.angle(D.sum()))
        kc = np.sum(W * k) / W.sum()
        drift -= np.sum(W * (k - kc) * np.angle(D)) / np.sum(W * (k - kc) ** 2) / (2 * np.pi * gap)

    x = x * np.exp(-2j * np.pi * fine * (n - middle))
    offset += fine
    lean = np.exp(2j * np.pi * drift * np.outer(k, t - middle))
    try:
        width = evm_window(c)["w"]
    except ValueError:                                                # a size that the tables do not have
        width = int(cp.min()) // 2
    centre = np.where(cp > cps.min(), cp - cps.min() // 2, cps.min() // 2)
    parts = [p for p in w.parts if p.measured] or w.parts[1:]         # TM1.2 is not made for this
    dm = np.any([p.dmrs for p in parts], 0)[:, which] & (I != 0)
    data = {p.name: p.data[:, which] & (I != 0) for p in parts}
    # Intervals of 10 ms from the first symbol on; a rest of less than half of one belongs to the one before.
    number = which + L * w.n_slots * ((starts - delay - st[which]) // ref.size)
    number, whole = number - number[0], L * w.period
    part = np.minimum(number // whole, max(round((number[-1] + 1) / whole), 1) - 1)
    results = []
    for shift in (-(width // 2), width // 2):
        begin = centre + shift
        Y = _spectra(x, c, starts, begin, cp - begin) * lean
        err, points, eq_first = {}, {}, None
        for q in np.unique(part):
            here = part == q
            mask = dm[:, here]
            some = np.flatnonzero(mask.any(1))
            ratio = np.where(mask, Y[:, here], 0)[some] / np.where(mask, I[:, here], 1)[some]
            count = mask[some].sum(1)
            size = np.abs(ratio).sum(1) / count
            mean = ratio.sum(1)
            angle = np.angle(mean) + np.where(mask[some], np.angle(ratio * np.exp(-1j * np.angle(mean))[:, None]), 0
                                              ).sum(1) / count
            eq = np.zeros(c.n_sc, complex)
            edges = np.flatnonzero(np.diff(some) > 2) + 1             # sets of blocks that touch
            for i in np.split(np.arange(some.size), edges):
                s = some[i]
                g, a = size[i], np.unwrap(angle[i])
                if smoothing > 1:
                    g, a = _smooth(g, smoothing), _smooth(a, smoothing)
                a0, a1 = s[0] // 12 * 12, s[-1] // 12 * 12 + 12
                j = np.arange(a0, a1)
                eq[a0:a1] = np.interp(j, s, g) * np.exp(1j * np.interp(j, s, a))
            eq_first = eq if eq_first is None else eq_first
            for p in parts:
                m = data[p.name][:, here] & (eq != 0)[:, None]
                rows = np.broadcast_to(eq[:, None], m.shape)[m]
                got = Y[:, here][m] / rows
                want = I[:, here][m]
                e = err.setdefault(p.scheme, [0.0, 0.0])
                # the document sums over blocks with the same number of elements in a slot
                e[0] += float(np.sum(np.abs(got - want) ** 2) / 10 ** (p.level_db / 10))
                e[1] += float(np.sum(np.abs(want) ** 2) / 10 ** (p.level_db / 10))
                points.setdefault(p.scheme, []).append(got / 10 ** (p.level_db / 20))
        results.append(({s: 100 * math.sqrt(a / b) for s, (a, b) in err.items() if b}, eq_first, points))
    worst = {s: max(r[0][s] for r in results) for s in results[0][0]}
    eq = results[0][1]
    level = 10 * np.log10(np.mean(np.abs(eq[eq != 0]) ** 2))
    return Quality(worst, dict(w.limits), float(offset), float(drift * 1e6), int(delay), float(level), eq,
                   {s: np.concatenate(v) for s, v in results[0][2].items()})
