"""The radio of direct links between devices: how well they hear each other,
and what a receiver gets out of a slot in which several of them send.

* :class:`DeviceChannel`: links between devices at any places;
  :class:`HighwayChannel`: cars on the highway of TR 37.885 V15.3.0, with
  its lines of sight, blockage by other cars, shadowing and fading;
* :class:`SidelinkRadio`: power, antennas and receiver of the devices;
* :func:`emission_levels`: how much of a transmission leaks into the
  resource blocks next to it, when a device just meets the limits of
  TS 38.101-1 V20.1.0 Clause 6.4E.2.4;
* :class:`Air`: all transmissions of a slot at all devices, with fading over
  time, frequency and antennas, interference and leakage;
* :func:`control_error` and :func:`block_error`: from there to the error
  probability of the control information (polar code) and of a transport
  block after several attempts (LDPC code), with the normal approximation of
  Polyanskiy, Poor and Verdu (IEEE Trans. Inf. Theory 56(5), 2010).

Ideal are the synchronization in time and frequency, the gain control and the
channel estimation. Interference between subcarriers from Doppler shifts is
left out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..link.ldpc import _selection
from ..link.sch import mcs as _mcs
from ..link.sch import sch_layout
from ..system.abstraction import _SNR_DB, _bicm_curves, _bicm_inverse_grid, _qfunc
from ..system.sidelink import Highway, drop_vehicles, los_probability_highway, v2v_pathloss
from .pc5 import ResourcePool
from .tables import sl_tables

__all__ = ["Air", "DeviceChannel", "Highway", "HighwayChannel", "Reception", "SidelinkRadio", "block_error",
           "control_error", "effective_sinr", "emission_levels"]

LIGHT = 299_792_458.0
mcs = lru_cache(maxsize=None)(_mcs)


# ------------------------------------------------------------------ the channel
class DeviceChannel:
    """Links between ``n`` devices.

    ``x``, ``y``: positions (m); ``fc``: carrier frequency (Hz); ``loss``:
    path loss (dB), a function of the distance in m, or an array [sender,
    receiver] of fixed losses; default free space. ``velocity``: (n, 2) in
    m/s; ``shadow_db``: standard deviation of the shadowing, which changes
    over ``decorrelation_m``; ``k_db``: Rice factor (minus infinity: Rayleigh
    fading); ``spread_s``: delay spread; ``step``: time between two updates
    of the positions (s).

    :meth:`advance` moves the devices. ``gain_db``, ``distance``, ``rice``
    (linear) and ``across`` are arrays [sender, receiver]; ``across`` is the
    sine of the direction in which the receiver sees the sender, against the
    direction in which the receiver drives. :meth:`block` puts something
    between two devices for a while."""

    def __init__(self, x, y=None, fc: float = 5.9e9, loss=None, velocity=None, shadow_db: float = 0.0,
                 decorrelation_m: float = 25.0, k_db: float = -math.inf, spread_s: float = 0.0, step: float = 0.1,
                 seed=0):
        self.x = np.array(x, float, ndmin=1)
        self.n = len(self.x)
        self.y = np.zeros(self.n) if y is None else np.array(y, float, ndmin=1)
        self.v = np.zeros((self.n, 2)) if velocity is None else np.array(velocity, float).reshape(self.n, 2)
        self.fc, self.loss, self.shadow_db, self.decorrelation_m = fc, loss, shadow_db, decorrelation_m
        self.k_db, self.spreads, self.step = k_db, [spread_s], step
        self.rng = np.random.default_rng([*np.atleast_1d(seed), 1])
        self.speed = np.hypot(*self.v.T)
        heading = np.where(self.speed > 0, np.arctan2(self.v[:, 1], self.v[:, 0]), 0.0)
        self._cos, self._sin = np.cos(heading), np.sin(heading)
        self.time, self.updates = 0.0, 0
        self._blocks: list = []                                       # [devices, from (s), until (s), loss (dB), now?]
        self._shadow = self._pairs() if shadow_db else 0.0
        self._update()

    def _pairs(self) -> np.ndarray:
        """Standard normal numbers, the same in both directions of a link."""
        a = np.triu(self.rng.standard_normal((self.n, self.n)), 1)
        return a + a.T

    def _offsets(self) -> tuple:
        """From every sender to every receiver (m)."""
        return self.x[None] - self.x[:, None], self.y[None] - self.y[:, None]

    def _links(self):
        """Losses (dB), Rice factors and kind of delay spread of all links."""
        d = self.distance
        if self.loss is None:
            loss = 20 * np.log10(4 * math.pi * np.maximum(d, 1.0) * self.fc / LIGHT)
        else:
            loss = self.loss(np.maximum(d, 1e-9)) if callable(self.loss) else np.asarray(self.loss, float)
        return loss, np.full_like(d, 10 ** (self.k_db / 10)), np.zeros((self.n, self.n), np.int8)

    def _update(self):
        dx, dy = self._offsets()
        old, self.distance = getattr(self, "distance", None), np.hypot(dx, dy)
        if old is not None and self.shadow_db:
            r = np.exp(-np.abs(self.distance - old) / self.decorrelation_m)
            self._shadow = r * self._shadow + np.sqrt(1 - r * r) * self._pairs()
        loss, self.rice, self.kind = self._links()
        self.gain_db = np.array(self.shadow_db * self._shadow - loss, float)
        np.fill_diagonal(self.gain_db, -np.inf)
        for pair, _, _, wall, now in self._blocks:
            if now:
                self.gain_db[pair] -= wall
        self.across = (dy * self._cos - dx * self._sin) / np.maximum(self.distance, 1e-9)
        self.updates += 1

    def _move(self):
        self.x, self.y = self.x + self.v[:, 0] * self.step, self.y + self.v[:, 1] * self.step

    def block(self, first: int, second: int, start: float, stop: float, loss_db: float = 40.0):
        """Something stands between two devices from ``start`` to ``stop``
        (s): it takes ``loss_db`` from the signals in both directions."""
        self._blocks.append([(np.array([first, second]), np.array([second, first])), start, stop, loss_db, False])

    def advance(self, t: float):
        """Go on to time ``t`` (s)."""
        while self.time + self.step <= t + 1e-9:
            self.time += self.step
            if self.speed.any():
                self._move()
                self._update()
        for b in self._blocks:
            pair, start, stop, wall, now = b
            if now != (start <= t < stop):
                b[4] = not now
                self.gain_db[pair] += wall if now else -wall
                self.updates += 1


class HighwayChannel(DeviceChannel):
    """Cars on the highway of TR 37.885 V15.3.0: ``highway``
    (:class:`propagon.system.sidelink.Highway`, also ``propagon.stack.Highway``:
    its length, lanes and speed), whose ends are joined; ``cars``: what
    :func:`propagon.system.sidelink.drop_vehicles` returns, None draws them.

    A link has a line of sight with the probability of Table 6.2-1, or other
    cars block it (state NLOSv) and it loses max{0, N(5 + max(0, 15 log10 d -
    41), 4)} dB more (cars and antennas of the same height); every link keeps
    its random numbers while the distance changes. Path loss 32.4 + 20 log10
    d + 20 log10 fc, shadowing 3 dB, Rice factor and delay spread by Table
    6.2.3-1. Positions change every 100 ms."""

    def __init__(self, highway: Highway | None = None, fc: float = 5.9e9, cars: dict | None = None, seed=0):
        self.highway = hw = highway or Highway()
        rng = np.random.default_rng([*np.atleast_1d(seed), 2])
        c = cars or drop_vehicles(hw, rng)
        n = len(c["x"])
        draws = [np.triu(rng.standard_normal((n, n)), 1) for _ in range(2)]
        self._blockage, self._rice = (a + a.T for a in draws)
        u = np.triu(rng.random((n, n)), 1)
        self._sight = u + u.T
        v = np.stack([np.asarray(c["direction"], float) * c["speed"], np.zeros(n)], 1)
        self._states = [sl_tables()["fading"][f"highway {s}"] for s in ("LOS", "NLOSv")]
        super().__init__(c["x"], c["y"], fc, velocity=v, shadow_db=3.0, seed=seed)
        lg = math.log10(1 + fc / 1e9)
        self.spreads = [10 ** (s["lg_ds"][0] * lg + s["lg_ds"][1]) for s in self._states]

    def _offsets(self):
        dx, dy = super()._offsets()
        side = self.highway.length
        return (dx + side / 2) % side - side / 2, dy

    def _move(self):
        super()._move()
        self.x %= self.highway.length

    def _links(self):
        d = self.distance
        self.los = self._sight < los_probability_highway(d)
        mean = 5.0 + np.maximum(0.0, 15 * np.log10(np.maximum(d, 1.0)) - 41.0)
        blocked = np.where(self.los, 0.0, np.maximum(0.0, mean + 4.0 * self._blockage))
        clear, behind = self._states
        k_db = np.where(self.los, clear["k_db"] + clear["k_std"] * self._rice,
                        behind["k_db"] + behind["k_std"] * self._rice)
        return v2v_pathloss(d, self.fc) + blocked, 10 ** (k_db / 10), np.where(self.los, 0, 1).astype(np.int8)


# -------------------------------------------------------------------- the device
@dataclass(frozen=True)
class SidelinkRadio:
    """The radio of a device: transmit power ``power_dbm``, antenna gain
    ``gain_dbi`` at both ends, ``noise_figure_db``; ``antennas``: (columns
    half a wavelength apart, across the direction of travel; polarizations):
    a sender splits its power between two polarizations, and a receiver has
    columns times polarizations antennas. ``receiver``: ``"irc"`` weighs its
    antennas so that interference cancels as far as possible (MMSE-IRC),
    ``"mrc"`` as if the interference were noise. ``emissions``: None sends
    nothing outside the own resource blocks, a number stays that many dB
    below the limits. ``loss_db``: distance of the decoders from the bound,
    for control information and data."""
    power_dbm: float = 23.0
    gain_dbi: float = 3.0
    noise_figure_db: float = 9.0
    antennas: tuple = (2, 2)
    receiver: str = "irc"
    emissions: float | None = 0.0
    loss_db: tuple = (0.3, 1.0)

    def __post_init__(self):
        if self.receiver not in ("irc", "mrc") or self.antennas[1] not in (1, 2):
            raise ValueError('receiver is "irc" or "mrc", and there are one or two polarizations')

    @property
    def branches(self) -> int:
        """Antennas of a receiver."""
        return self.antennas[0] * self.antennas[1]


@lru_cache(maxsize=1024)
def emission_levels(blocks: int, first: int, length: int, block_dbm: float, scs_khz: int, evm_percent: float,
                    margin_db: float = 0.0) -> np.ndarray:
    """Power that a device may send in every one of the ``blocks`` resource
    blocks of the carrier, relative to its power in an allocated one
    (linear): 1 in the ``length`` blocks from ``first`` on, elsewhere the
    limits of TS 38.101-1 Table 6.4.2.3-1 less ``margin_db``: the general
    one, the image on the other side of the carrier and, in the middle, the
    carrier leakage. ``block_dbm``: power in an allocated block;
    ``evm_percent``: largest error vector magnitude of the modulation."""
    k = np.arange(blocks)
    gap = np.where(k < first, first - k, k - (first + length - 1))
    general = np.maximum(-25 - 10 * math.log10(blocks / length),
                         20 * math.log10(evm_percent / 100) - 3 - 5 * (gap - 1) / length)
    general = np.maximum(general, -57 + 10 * math.log10(scs_khz / 15) - block_dbm)
    total = 10 ** (general / 10)
    leak = 10 ** (sl_tables()["image_db"] / 10)
    mirror = blocks - 1 - k
    total = total + leak * ((mirror >= first) & (mirror < first + length))
    middle = np.abs(k - (blocks - 1) / 2) <= 0.5
    total = total + leak * length / middle.sum() * middle
    out = np.maximum(total, 1e-3) * 10 ** (-margin_db / 10)
    out[first:first + length] = 1.0
    return out


# ------------------------------------------------------------- what is received
def _j0(x) -> np.ndarray:
    """Bessel function J0 up to its first zero, then 0."""
    t = np.sin((np.arange(16) + 0.5) * math.pi / 32)
    return np.where(x < 2.4048, np.cos(np.multiply.outer(np.minimum(x, 2.4048), t)).mean(-1), 0.0)


@dataclass
class Reception:
    """The transmissions of a slot at every device. ``sinr`` and ``snr``:
    [transmission, device, sub-channel], after the antennas have been
    combined, with and without interference (0 outside the own sub-channels);
    ``rsrp_dbm``: [transmission, device], of the reference signals;
    ``rssi_mw``: [sub-channel, device], everything in the sub-channel."""
    sinr: np.ndarray
    snr: np.ndarray
    rsrp_dbm: np.ndarray
    rssi_mw: np.ndarray


class Air:
    """The radio channel of all devices, slot by slot.

    The fading has a line of sight and, for every antenna, scattered waves:
    correlated over frequency as an exponential power delay profile with the
    delay spread of the link prescribes, and over time as between two moving
    ends, J0(2 pi v1 t / lambda) J0(2 pi v2 t / lambda) (A. S. Akki and F.
    Haber, IEEE Trans. Veh. Technol. 35(1), 1986) until its first zero, 0
    from there on."""

    def __init__(self, channel: DeviceChannel, pool: ResourcePool, radio: SidelinkRadio | None = None, seed=0):
        self.channel, self.pool, self.radio = channel, pool, radio or SidelinkRadio()
        self.rng = np.random.default_rng([*np.atleast_1d(seed), 3])
        n, s, a = channel.n, pool.subchannels, self.radio.branches
        self._scatter = np.zeros((n, n, s, a), np.complex64)
        self._when = np.full(n, -math.inf)
        width = 12e3 * pool.scs_khz
        self.noise_mw = 10 ** ((-174 + 10 * math.log10(width) + self.radio.noise_figure_db) / 10)     # per block
        f = np.arange(s) * pool.subchannel_prb * width
        self._mix = [np.linalg.cholesky(1 / (1 + 2j * math.pi * (f[:, None] - f[None]) * d) + 1e-9 * np.eye(s))
                     .astype(np.complex64) for d in channel.spreads]
        self._seen = -1

    # -- the channel -----------------------------------------------------------
    def _refresh(self):
        """Amplitudes and lines of sight after a move."""
        ch, (columns, pols) = self.channel, self.radio.antennas
        self._seen = ch.updates
        amp = 10 ** ((ch.gain_db + 2 * self.radio.gain_dbi) / 20) / math.sqrt(pols)
        self._diffuse = (amp / np.sqrt(1 + ch.rice)).astype(np.float32)
        plane = np.exp(1j * math.pi * ch.across[..., None] * np.arange(columns))
        plane = (plane[..., None] * np.array([1, -1])[:pols]).reshape(ch.n, ch.n, -1)
        self._direct = (plane * (amp * np.sqrt(ch.rice / (1 + ch.rice)))[..., None]).astype(np.complex64)

    def row(self, sender: int, t: float) -> np.ndarray:
        """Amplitudes [device, sub-channel, antenna] from ``sender`` at time
        ``t`` (s) for a transmit power of 1."""
        ch = self.channel
        if self._seen != ch.updates:
            self._refresh()
        w, dt = self._scatter[sender], t - self._when[sender]
        if dt > 0:
            z = self.rng.standard_normal((*w.shape, 2), np.float32).view(np.complex64)[..., 0] * np.float32(0.5 ** 0.5)
            if dt < 0.5:
                k = 2 * math.pi * dt * ch.fc / LIGHT
                r = (_j0(k * ch.speed[sender]) * _j0(k * ch.speed)).astype(np.float32)
                w[...] = r[:, None, None] * w + np.sqrt(1 - r * r)[:, None, None] * z
            else:
                w[...] = z
            self._when[sender] = t
        if len(self._mix) == 1:
            h = np.matmul(self._mix[0], w)
        else:
            h = np.empty_like(w)
            for i, m in enumerate(self._mix):
                k = ch.kind[sender] == i
                h[k] = np.matmul(m, w[k])
        return self._direct[sender][:, None] + self._diffuse[sender][:, None, None] * h

    def levels(self, subchannel: int, length: int, evm_percent: float) -> np.ndarray:
        """Power (mW per resource block) that a device sends in every
        sub-channel."""
        p, r = self.pool, self.radio
        dbm = r.power_dbm - 10 * math.log10(length * p.subchannel_prb)
        if r.emissions is None:
            x = np.zeros(p.subchannels)
            x[subchannel:subchannel + length] = 1.0
        else:
            x = emission_levels(p.first_prb + p.n_prb, p.first_prb + subchannel * p.subchannel_prb,
                                length * p.subchannel_prb, dbm, p.scs_khz, evm_percent, r.emissions)
            x = x[p.first_prb:].reshape(p.subchannels, -1).mean(1)
        return x * 10 ** (dbm / 10)

    # -- a slot ------------------------------------------------------------------
    def slot(self, t: float, sends) -> Reception:
        """``sends``: a list of (device, first sub-channel, length, largest
        error vector magnitude in percent). Devices that send in this slot
        receive nothing."""
        p, n = self.pool, self.channel.n
        g = np.empty((len(sends), n, p.subchannels, self.radio.branches), np.complex64)
        inside = np.zeros((len(sends), 1, p.subchannels), bool)
        for i, (u, start, length, evm) in enumerate(sends):
            level = np.sqrt(self.levels(start, length, evm) / self.noise_mw)
            g[i] = self.row(u, t) * level[:, None].astype(np.float32)
            inside[i, 0, start:start + length] = True
        if len(sends) > 1:                                            # interference can be far above the noise
            g = g.astype(np.complex128)
        power = g.real ** 2 + g.imag ** 2                             # against the noise of a resource block
        snr = power.sum(-1).astype(float)
        sinr = snr if len(sends) == 1 else self._combine(g, snr)
        senders = [s[0] for s in sends]
        rsrp = np.empty((len(sends), n))
        for i, (_, start, length, _) in enumerate(sends):
            part = power[i, :, start] if p.sensing_rs == "pscch" else power[i, :, start:start + length].mean(1)
            rsrp[i] = part.max(-1)
        rssi = (power.sum(0).max(-1) + 1.0).T * (self.noise_mw * p.subchannel_prb)
        deaf = np.zeros(n, bool)
        deaf[senders] = True
        off = ~inside | deaf[None, :, None]
        with np.errstate(divide="ignore"):
            rsrp = 10 * np.log10(rsrp * self.noise_mw / 12)
        return Reception(np.where(off, 0.0, sinr), np.where(off, 0.0, snr), rsrp, rssi)

    def _combine(self, g, snr) -> np.ndarray:
        """Signal to interference and noise after the receiver has combined
        its antennas: 1 / [(I + G^H G)^-1]_ii - 1 for MMSE, with the channels
        of all transmissions, divided by the noise, in the columns of G."""
        t = len(g)
        if self.radio.receiver == "mrc":
            cross = np.zeros_like(snr)
            for i in range(t):
                for j in range(i):
                    c = np.abs((g[i].conj() * g[j]).sum(-1)) ** 2
                    cross[i] += c
                    cross[j] += c
            return snr ** 2 / np.maximum(snr + cross, 1e-30)
        if t == 2:
            c = np.abs((g[0].conj() * g[1]).sum(-1)) ** 2
            return np.maximum(np.stack([snr[0] - c / (1 + snr[1]), snr[1] - c / (1 + snr[0])]), 0.0)
        gram = np.einsum("insa,jnsa->nsij", g.conj(), g) + np.eye(t)
        d = np.linalg.inv(gram)[..., np.arange(t), np.arange(t)].real
        return np.maximum(np.moveaxis(1 / d - 1, -1, 0), 0.0)

    # -- the feedback channel ------------------------------------------------------
    def answers(self, t: float, sends, ears) -> list:
        """The feedback channel. ``sends``: (device, resource block of the
        pool, cyclic shift, power in dBm); ``ears``: (device, resource block,
        cyclic shifts to look for). Returns the energy of every shift for
        each ear, where noise alone has a mean of 1 per antenna. A sequence
        has 12 elements, all shifts of a resource block are orthogonal."""
        p, r, out = self.pool, self.radio, []
        rows = {u: self.row(u, t) for u in {s[0] for s in sends}}
        for v, prb, shifts in ears:
            noise = self.noise_mw
            for u, q, _, dbm in sends:
                if q != prb and u != v and r.emissions is not None:
                    x = emission_levels(p.first_prb + p.n_prb, p.first_prb + q, 1, dbm, p.scs_khz, 17.5, r.emissions)
                    h = rows[u][v, prb // p.subchannel_prb]
                    noise = noise + x[p.first_prb + prb] * 10 ** (dbm / 10) * float((np.abs(h) ** 2).mean())
            energy = []
            for shift in shifts:
                c = (self.rng.standard_normal(r.branches) + 1j * self.rng.standard_normal(r.branches)) * 0.5 ** 0.5
                for u, q, s, dbm in sends:
                    if q == prb and s == shift and u != v:
                        turn = np.exp(2j * math.pi * self.rng.random())
                        c = c + turn * rows[u][v, prb // p.subchannel_prb] * math.sqrt(12 * 10 ** (dbm / 10) / noise)
                energy.append(float((np.abs(c) ** 2).sum()))
            out.append(energy)
        return out

    def feedback_threshold(self, false_alarm: float = 0.01) -> float:
        """Energy that noise alone exceeds with this probability."""
        a, lo, hi = self.radio.branches, 0.0, 200.0
        for _ in range(60):
            mid = (lo + hi) / 2
            tail = math.exp(-mid) * sum(mid ** k / math.factorial(k) for k in range(a))
            lo, hi = (mid, hi) if tail > false_alarm else (lo, mid)
        return hi


# ---------------------------------------------------------------------- decoding
@lru_cache(maxsize=256)
def _control_curve(bits: int, coded: int, loss_db: float) -> np.ndarray:
    c, v = (np.interp(_SNR_DB - loss_db, _SNR_DB, a) for a in _bicm_curves(2))
    return _qfunc((coded * c - (bits + 24) + 0.5 * math.log2(coded)) / np.sqrt(coded * v))


def control_error(sinr, bits: int, coded: int, loss_db: float = 0.3) -> np.ndarray:
    """Probability that control information of ``bits`` bits and a CRC of 24
    bits is lost, sent as ``coded`` bits in QPSK at ``sinr`` (linear). The
    default loss fits the polar code of :mod:`propagon.link` with a list of
    eight within 0.3 dB."""
    x = 10 * np.log10(np.maximum(sinr, 1e-30))
    return np.interp(x, _SNR_DB, _control_curve(bits, coded, loss_db))


def effective_sinr(sinr, qm: int) -> np.ndarray:
    """The SINR (linear) of a flat channel with the same mutual information as
    the values along the last axis of ``sinr``, for a modulation with ``qm``
    bits per symbol."""
    c, _ = _bicm_curves(int(qm))
    x = np.interp(10 * np.log10(np.maximum(sinr, 1e-30)), _SNR_DB, c).mean(-1)
    known, db = _bicm_inverse_grid(int(qm))
    return np.where(x <= known[0], 0.0, 10 ** (np.interp(x, known, db) / 10))


@lru_cache(maxsize=4096)
def _pieces(size: int, index: int, table: str, coded: tuple, versions: tuple):
    """What several attempts bring of a code block: how many coded bits come
    how often from which attempt (``counts`` [piece, attempt], ``bits``),
    ``data``: which pieces are data bits and their number, information bits
    and code blocks."""
    qm, rate = mcs(index, table)
    a = sch_layout(size, rate, coded[0] // qm * qm, qm)
    rows = []
    for e, rv in zip(coded, versions):
        lay = sch_layout(size, rate, e // qm * qm, qm)
        pos, _ = _selection(lay.E[0], rv, a.bg, a.Z, a.n_filler, a.ncb)
        rows.append(np.bincount(pos, minlength=a.ncb))
    systematic = np.arange(a.ncb) < a.K - 2 * a.Z                     # the first 2 Z data bits are never sent
    kinds, bits = np.unique(np.stack([*rows, systematic], 1), axis=0, return_counts=True)
    use = kinds[:, :-1].any(1)
    return kinds[use, :-1], bits[use], kinds[use, -1] > 0, a.Kp - 2 * a.Z, a.Kp, a.C


def block_error(sinr, size: int, index: int, table: str, coded, versions, loss_db: float = 1.0) -> np.ndarray:
    """Probability that a transport block is not decoded after one or more
    attempts.

    ``sinr``: effective SINR (linear) of every attempt along the last axis, 0
    for attempts that the receiver did not hear; ``size``: bits of the block;
    ``index``: MCS in ``table``; ``coded``: coded bits and ``versions``:
    redundancy version of each attempt. Coded bits that several attempts
    repeat add their SINR, the others their information. The LDPC decoder
    needs data bits to begin with, which versions 1 and 2 hold only at low
    code rates: below a third of them the block is lost."""
    x = np.atleast_2d(np.asarray(sinr, float))
    counts, bits, data, n_data, k, blocks = _pieces(int(size), int(index), table, tuple(coded), tuple(versions))
    qm, _ = mcs(index, table)
    c, v = _bicm_curves(int(qm))
    db = 10 * np.log10(np.maximum(x @ counts.T, 1e-30)) - loss_db      # [receiver, piece]
    heard = (x > 0) @ counts.T > 0
    info = (np.interp(db, _SNR_DB, c) * heard) @ bits
    spread = (np.interp(db, _SNR_DB, v) * heard) @ bits
    n = np.maximum(heard @ bits, 1.0)
    p = _qfunc((info - k + 0.5 * np.log2(n)) / np.sqrt(np.maximum(spread, 1e-9)))
    begin = (heard & data) @ bits >= n_data / 3
    out = np.where(begin, 1 - (1 - p) ** blocks, 1.0)
    return out if np.ndim(sinr) > 1 else float(out[0])
